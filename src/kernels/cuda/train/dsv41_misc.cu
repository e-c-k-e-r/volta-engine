// Training forms of DeepSeek-V4.1-Flash operations: the Engram gate, the sqrt-softplus MoE routing and the routed experts' SwiGLU with the
// clamp before the SiLU, each forward with its backward (engine/train/dsv41_misc.h)
#include "engine/train/dsv41_misc.h"
#include "engine/config.h"
#include <cuda_runtime.h>
#include <cmath>

namespace engine::train::dsv41 {

namespace {

#define DSM_LOOP( i, n ) for ( size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < ( n ); i += (size_t) gridDim.x * blockDim.x )

constexpr int kStreams = 4;
constexpr int kMaxK = 16;
constexpr float kRouteEps = 1e-20f;
constexpr int kEngramThreads = 256;

unsigned blocks_for( size_t n ) { return static_cast<unsigned>( ( n + 255 ) / 256 < 65535u * 8u ? ( n + 255 ) / 256 : 65535u * 8u ); }

cudaStream_t cu( backend::stream_t s ) { return static_cast<cudaStream_t>( s ); }

__host__ __device__ __forceinline__ const float4* f4( const float* p ) { return reinterpret_cast<const float4*>( p ); }
__host__ __device__ __forceinline__ float4* f4( float* p ) { return reinterpret_cast<float4*>( p ); }

__device__ __forceinline__ float sigmoidf_( float x ) { return 1.0f / ( 1.0f + expf( -x ) ); }
__device__ __forceinline__ float4 mul4( float4 a, float4 b ) { return make_float4( a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w ); }

// ---- Engram gate ----
// N sums over the block (blockDim kEngramThreads), every thread gets the totals
template <int N>
__device__ __forceinline__ void block_sums( float ( &v )[N] ) {
	__shared__ float s_part[kEngramThreads / 32][N];
	for ( int i = 0; i < N; ++i )
		for ( int o = 16; o > 0; o >>= 1 ) v[i] += __shfl_xor_sync( 0xffffffffu, v[i], o );
	if ( ( threadIdx.x & 31 ) == 0 )
		for ( int i = 0; i < N; ++i ) s_part[threadIdx.x >> 5][i] = v[i];
	__syncthreads();
	for ( int i = 0; i < N; ++i ) {
		float t = 0.0f;
		for ( int wp = 0; wp < kEngramThreads / 32; ++wp ) t += s_part[wp][i];
		v[i] = t;
	}
	__syncthreads();
}

// A block per ( row, stream): the sums of X^2, key^2 and X w key, the gate, Y = X + gate value
__global__ void k_engram_fwd( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, int H, float eps, float clamp,
	float* Y, float* dot_out, float* gate_out ) {
	const int r = blockIdx.x / kStreams, h = blockIdx.x % kStreams;
	const size_t off = static_cast<size_t>( blockIdx.x ) * H;
	const float *x = X + off, *kk = key + off, *wh = w + static_cast<size_t>( h ) * H, *v = value + static_cast<size_t>( r ) * H;
	float sums[3] = { 0.0f, 0.0f, 0.0f };
	for ( int d = threadIdx.x; d < H; d += blockDim.x ) {
		const float xd = x[d], kd = kk[d];
		sums[0] += xd * xd;
		sums[1] += kd * kd;
		sums[2] += xd * wh[d] * kd;
	}
	block_sums( sums );
	const float rstd = rsqrtf( sums[0] / H + eps ) * rsqrtf( sums[1] / H + eps );
	const float dot = sums[2] * rstd * rsqrtf( static_cast<float>( H ) );
	float gate = sigmoidf_( copysignf( sqrtf( fmaxf( fabsf( dot ), clamp ) ), dot ) );
	if ( skip && skip[r] ) gate = 0.0f;
	if ( threadIdx.x == 0 ) {
		if ( dot_out ) dot_out[blockIdx.x] = dot;
		if ( gate_out ) gate_out[blockIdx.x] = gate;
	}
	float* y = Y + off;
	for ( int d = threadIdx.x; d < H; d += blockDim.x ) y[d] = x[d] + gate * v[d];
}

// A block per ( row, stream): with a = mean( X^2 ) + eps, P = sum( X w key ), c = rsqrt( a ) rsqrt( mean( key^2 ) + eps ) / sqrt( H ):
// d dot / d X_d = c ( w_d key_d - P X_d / ( H a ) ); dgate = dY . value; d gate / d dot = gate ( 1 - gate ) / ( 2 sqrt( |dot| ) ) at
// |dot| >= clamp, else 0
__global__ void k_engram_bwd( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, const float* dY, int H, float eps,
	float clamp, float* dX ) {
	const int r = blockIdx.x / kStreams, h = blockIdx.x % kStreams;
	const size_t off = static_cast<size_t>( blockIdx.x ) * H;
	const float *x = X + off, *kk = key + off, *wh = w + static_cast<size_t>( h ) * H, *v = value + static_cast<size_t>( r ) * H, *dy = dY + off;
	float* dx = dX + off;
	if ( skip && skip[r] ) {
		for ( int d = threadIdx.x; d < H; d += blockDim.x ) dx[d] = dy[d];
		return;
	}
	float sums[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
	for ( int d = threadIdx.x; d < H; d += blockDim.x ) {
		const float xd = x[d], kd = kk[d];
		sums[0] += xd * xd;
		sums[1] += kd * kd;
		sums[2] += xd * wh[d] * kd;
		sums[3] += dy[d] * v[d];
	}
	block_sums( sums );
	const float a = sums[0] / H + eps;
	const float c = rsqrtf( a ) * rsqrtf( sums[1] / H + eps ) * rsqrtf( static_cast<float>( H ) );
	const float dot = sums[2] * c, ad = fabsf( dot );
	const float gate = sigmoidf_( copysignf( sqrtf( fmaxf( ad, clamp ) ), dot ) );
	const float ddot = ad >= clamp ? sums[3] * gate * ( 1.0f - gate ) * 0.5f * rsqrtf( ad ) : 0.0f;   // dL / d dot
	const float cg = ddot * c, px = sums[2] / ( H * a );
	for ( int d = threadIdx.x; d < H; d += blockDim.x ) dx[d] = dy[d] + cg * ( wh[d] * kk[d] - px * x[d] );
}

// ---- sqrt-softplus routing ----
// Below -20, softplus( x ) = e - e^2 / 2 and sigmoid( x ) = e - e^2 (e = exp( x ) < 2.1e-9): s = exp( x / 2 ) and ds/dx = s / 2 to
// within e, where the direct forms go denormal (x < -87) and then to 0 (sigmoid at x < -88 through expf( -x ) overflowing)
constexpr float kTail = -20.0f;

__device__ __forceinline__ float softplusf_( float x ) { return fmaxf( x, 0.0f ) + log1pf( expf( -fabsf( x ) ) ); }
__device__ __forceinline__ float ds_score( float x ) { return x < kTail ? expf( 0.5f * x ) : sqrtf( softplusf_( x ) ); }

// d s / d x = sigmoid( x ) / ( 2 s )
__device__ __forceinline__ float ds_score_grad( float x, float s ) { return x < kTail ? 0.5f * s : sigmoidf_( x ) / ( 2.0f * s ); }

// One block per row, a thread per expert: k rounds of a block argmax of s + bias (ties to the lowest index), the selected s kept for the
// weights, summed in selection order
__global__ void k_ds_route( const float* logits, const float* bias, int experts, int k, float scale, int* ids, float* w ) {
	__shared__ float s_v[32];
	__shared__ int s_i[32];
	__shared__ float s_s[kMaxK];
	const int r = blockIdx.x, e = threadIdx.x;
	const float s = e < experts ? ds_score( logits[static_cast<size_t>( r ) * experts + e] ) : 0.0f;
	const float key = e < experts ? s + ( bias ? bias[e] : 0.0f ) : -INFINITY;
	bool taken = e >= experts;
	for ( int j = 0; j < k; ++j ) {
		float v = taken ? -INFINITY : key;
		int idx = taken ? 0x7fffffff : e;
		for ( int o = 16; o > 0; o >>= 1 ) {
			const float ov = __shfl_xor_sync( 0xffffffffu, v, o );
			const int oi = __shfl_xor_sync( 0xffffffffu, idx, o );
			if ( ov > v || ( ov == v && oi < idx ) ) { v = ov; idx = oi; }
		}
		if ( ( e & 31 ) == 0 ) { s_v[e >> 5] = v; s_i[e >> 5] = idx; }
		__syncthreads();
		if ( e == 0 ) {
			float bv = s_v[0];
			int bi = s_i[0];
			for ( int i = 1; i < ( blockDim.x >> 5 ); ++i ) if ( s_v[i] > bv || ( s_v[i] == bv && s_i[i] < bi ) ) { bv = s_v[i]; bi = s_i[i]; }
			ids[static_cast<size_t>( r ) * k + j] = bi;
			s_i[0] = bi;
		}
		__syncthreads();
		if ( e == s_i[0] ) { taken = true; s_s[j] = s; }
		__syncthreads();
	}
	if ( e == 0 ) {
		float total = 0.0f;
		for ( int j = 0; j < k; ++j ) total += s_s[j];
		const float inv = scale / ( total + kRouteEps );
		for ( int j = 0; j < k; ++j ) w[static_cast<size_t>( r ) * k + j] = s_s[j] * inv;
	}
}

// A thread per row: the weights at the given selection (the forward's arithmetic)
__global__ void k_ds_route_given( const float* logits, const int* ids, int rows, int experts, int k, float scale, float* w ) {
	DSM_LOOP( r, (size_t) rows ) {
		float s[kMaxK], total = 0.0f;
		for ( int j = 0; j < k; ++j ) {
			s[j] = ds_score( logits[r * experts + ids[r * k + j]] );
			total += s[j];
		}
		const float inv = scale / ( total + kRouteEps );
		for ( int j = 0; j < k; ++j ) w[r * k + j] = s[j] * inv;
	}
}

// A thread per row: dL/ds_j = ( scale dw_j - sum_j' w_j' dw_j' ) / S, formed as scale ( sum_j' s_j' ( dw_j - dw_j' ) + 1e-20 dw_j ) / S^2
// (S = sum_j' s_j' + 1e-20): free of the cancellation of the direct form when one score holds nearly all of S (k = 1: only the 1e-20 term),
// times ds/dlogit
__global__ void k_ds_route_bwd( const float* logits, const int* ids, int rows, int experts, int k, float scale, const float* dw, float* dlogit ) {
	DSM_LOOP( r, (size_t) rows ) {
		float x[kMaxK], s[kMaxK], g[kMaxK], total = 0.0f;
		for ( int j = 0; j < k; ++j ) {
			x[j] = logits[r * experts + ids[r * k + j]];
			s[j] = ds_score( x[j] );
			g[j] = dw[r * k + j];
			total += s[j];
		}
		const float S = total + kRouteEps, c = scale / S;
		for ( int j = 0; j < k; ++j ) {
			float t = kRouteEps * g[j];
			for ( int i = 0; i < k; ++i ) t += s[i] * ( g[j] - g[i] );
			dlogit[r * k + j] = ds_score_grad( x[j], s[j] ) * c * ( t / S );
		}
	}
}

// ---- SwiGLU, clamp before the SiLU (grad.h's swiglu form) ----
__device__ __forceinline__ float act_before( float g, float u, float limit ) {
	if ( limit > 0.0f ) {
		g = fminf( g, limit );
		u = fminf( fmaxf( u, -limit ), limit );
	}
	return g * sigmoidf_( g ) * u;
}

__device__ __forceinline__ void act_before_grad( float g, float u, float da, float limit, float& dg, float& du ) {
	float gx = 1.0f, gy = 1.0f;
	if ( limit > 0.0f ) {
		if ( g >= limit ) g = limit, gx = 0.0f;
		if ( u >= limit ) u = limit, gy = 0.0f;
		if ( u <= -limit ) u = -limit, gy = 0.0f;
	}
	const float s = sigmoidf_( g );
	dg = da * u * s * ( 1.0f + g * ( 1.0f - s ) ) * gx;
	du = da * g * s * gy;
}

// Grouped routes, rows in float4s (cols4 = cols / 4)
__global__ void k_ds_route_swiglu( const float4* Zg, const float4* Zu, const int* gexp, int m, const float* const* svg, const float* const* svu, int P,
	int cols4, float limit, float4* G, float4* U, float4* A ) {
	DSM_LOOP( i, (size_t) P * cols4 ) {
		const int e = gexp[i / cols4 / m];
		const size_t c = i % cols4;
		const float4 g = mul4( Zg[i], f4( svg[e] )[c] ), u = mul4( Zu[i], f4( svu[e] )[c] );
		G[i] = g;
		U[i] = u;
		A[i] = make_float4( act_before( g.x, u.x, limit ), act_before( g.y, u.y, limit ), act_before( g.z, u.z, limit ), act_before( g.w, u.w, limit ) );
	}
}

__global__ void k_ds_route_swiglu_bwd( const float4* dAk, const float4* G, const float4* U, const int* gexp, int m, const float* const* sud, int P,
	int cols4, float limit, float4* dG, float4* dU ) {
	DSM_LOOP( i, (size_t) P * cols4 ) {
		const int e = gexp[i / cols4 / m];
		const size_t c = i % cols4;
		const float4 da = mul4( dAk[i], f4( sud[e] )[c] ), g = G[i], u = U[i];
		float4 dg, du;
		act_before_grad( g.x, u.x, da.x, limit, dg.x, du.x );
		act_before_grad( g.y, u.y, da.y, limit, dg.y, du.y );
		act_before_grad( g.z, u.z, da.z, limit, dg.z, du.z );
		act_before_grad( g.w, u.w, da.w, limit, dg.w, du.w );
		dG[i] = dg;
		dU[i] = du;
	}
}

} // namespace

void engram_forward( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, int rows, int H, float eps, float clamp,
	float* Y, float* dot, float* gate, backend::stream_t stream ) {
	if ( rows > 0 )
		k_engram_fwd<<<rows * kStreams, kEngramThreads, 0, cu( stream )>>>( X, key, value, w, skip, H, eps, clamp, Y, dot, gate );
}

void engram_backward( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, const float* dY, int rows, int H, float eps,
	float clamp, float* dX, backend::stream_t stream ) {
	if ( rows > 0 ) k_engram_bwd<<<rows * kStreams, kEngramThreads, 0, cu( stream )>>>( X, key, value, w, skip, dY, H, eps, clamp, dX );
}

void ds_route_forward( const float* logits, const float* bias, int rows, int experts, int k, float scale, int* ids, float* w, backend::stream_t stream ) {
	ENGINE_ASSERT( experts <= 1024 && k <= kMaxK && k <= experts, "ds_route_forward: up to 1024 experts and 16 routes" );
	if ( rows > 0 ) k_ds_route<<<rows, ( experts + 31 ) / 32 * 32, 0, cu( stream )>>>( logits, bias, experts, k, scale, ids, w );
}

void ds_route_given( const float* logits, const int* ids, int rows, int experts, int k, float scale, float* w, backend::stream_t stream ) {
	ENGINE_ASSERT( k <= kMaxK, "ds_route_given: up to 16 routes" );
	if ( rows > 0 ) k_ds_route_given<<<blocks_for( rows ), 256, 0, cu( stream )>>>( logits, ids, rows, experts, k, scale, w );
}

void ds_route_backward( const float* logits, const int* ids, int rows, int experts, int k, float scale, const float* dw, float* dlogit,
	backend::stream_t stream ) {
	ENGINE_ASSERT( k <= kMaxK, "ds_route_backward: up to 16 routes" );
	if ( rows > 0 ) k_ds_route_bwd<<<blocks_for( rows ), 256, 0, cu( stream )>>>( logits, ids, rows, experts, k, scale, dw, dlogit );
}

void ds_route_swiglu( const float* Zg, const float* Zu, const int* gexp, int m, const float* const* svg, const float* const* svu, int P, int cols, float limit,
	float* G, float* U, float* A, backend::stream_t stream ) {
	ENGINE_ASSERT( cols % 4 == 0, "ds_route_swiglu: route rows must be float4 multiples" );
	if ( P > 0 )
		k_ds_route_swiglu<<<blocks_for( (size_t) P * cols / 4 ), 256, 0, cu( stream )>>>( f4( Zg ), f4( Zu ), gexp, m, svg, svu, P, cols / 4, limit, f4( G ),
			f4( U ), f4( A ) );
}

void ds_route_swiglu_backward( const float* dAk, const float* G, const float* U, const int* gexp, int m, const float* const* sud, int P, int cols, float limit,
	float* dG, float* dU, backend::stream_t stream ) {
	ENGINE_ASSERT( cols % 4 == 0, "ds_route_swiglu_backward: route rows must be float4 multiples" );
	if ( P > 0 )
		k_ds_route_swiglu_bwd<<<blocks_for( (size_t) P * cols / 4 ), 256, 0, cu( stream )>>>( f4( dAk ), f4( G ), f4( U ), gexp, m, sud, P, cols / 4, limit,
			f4( dG ), f4( dU ) );
}

} // namespace engine::train::dsv41
