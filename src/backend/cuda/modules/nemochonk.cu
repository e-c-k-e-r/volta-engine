// NemoChonk's own operations (engine/modules/nemochonk.h): the wide residual, the Gated DeltaProduct gates / recurrence / gated norm, the clamped
// squared ReLU and the token-level DSA indexer.
#include "engine/modules/nemochonk.h"
#include "engine/backend/runtime.h"
#include "engine/backend/cuda/activation.cuh"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/modules/gemm.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace engine::modules {

namespace {

using engine::math::warp_sum;
using engine::math::block_sum;

constexpr int kReadThreads = 256;
constexpr int kReadPer = 24;   // values a thread holds: hidden up to 6144
constexpr int kSiteThreads = 256;
constexpr int kSiteMaxPer = 8;   // wide_site_kernel's 4-column chunks a thread: hidden up to 8192

__global__ void wide_init_kernel( const half* __restrict__ emb, float* __restrict__ streams, int hidden, int ns ) {
	const int r = blockIdx.y;
	for ( int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden; i += gridDim.x * blockDim.x ) {
		const float v = __half2float( emb[static_cast<size_t>( r ) * hidden + i] );
		for ( int s = 0; s < ns; ++s ) streams[( static_cast<size_t>( r ) * ns + s ) * hidden + i] = v;
	}
}

// One block a row, a thread the 4-column chunks tid, tid + 256, ..: the write's new streams (when upd is given) stored and kept in registers, then
// both reads' mixes and their norms (when out is given)
template <int PER>
__global__ __launch_bounds__( kSiteThreads ) void wide_site_kernel( float* __restrict__ streams, NemoChonk::WideWrite wr, const half* __restrict__ upd, int upd_stride,
	const half* __restrict__ upd2, int upd2_stride, NemoChonk::WideRead rd, const half* __restrict__ w, half* __restrict__ out, NemoChonk::WideRead rd2,
	const half* __restrict__ w2, half* __restrict__ out2, int hidden, int ns, float eps ) {
	constexpr int S = NemoChonk::kMaxStreams;
	const int r = blockIdx.x, tid = threadIdx.x, h4 = hidden / 4;
	float4* row = reinterpret_cast<float4*>( streams + static_cast<size_t>( r ) * ns * hidden );
	const bool two = out2 != nullptr;
	float4 a[PER], b[PER];
	float sa = 0.0f, sb = 0.0f;
	#pragma unroll
	for ( int p = 0; p < PER; ++p ) {
		const int g = tid + p * kSiteThreads;
		a[p] = b[p] = make_float4( 0.0f, 0.0f, 0.0f, 0.0f );
		if ( g >= h4 ) continue;
		float4 x[S];
		#pragma unroll
		for ( int s = 0; s < S; ++s )
			if ( s < ns ) x[s] = row[static_cast<size_t>( s ) * h4 + g];
		if ( upd != nullptr ) {
			const uint2 uv = *reinterpret_cast<const uint2*>( upd + static_cast<size_t>( r ) * upd_stride + 4 * g );
			const float2 u01 = __half22float2( *reinterpret_cast<const half2*>( &uv.x ) ), u23 = __half22float2( *reinterpret_cast<const half2*>( &uv.y ) );
			float u[4] = { u01.x, u01.y, u23.x, u23.y };
			if ( upd2 != nullptr ) {
				const uint2 vv = *reinterpret_cast<const uint2*>( upd2 + static_cast<size_t>( r ) * upd2_stride + 4 * g );
				const float2 v01 = __half22float2( *reinterpret_cast<const half2*>( &vv.x ) ), v23 = __half22float2( *reinterpret_cast<const half2*>( &vv.y ) );
				u[0] += v01.x;
				u[1] += v01.y;
				u[2] += v23.x;
				u[3] += v23.y;
			}
			#pragma unroll
			for ( int s = 0; s < S; ++s ) {
				if ( s >= ns ) continue;
				x[s].x = fmaf( wr.put[s], u[0], x[s].x * wr.keep[s] );
				x[s].y = fmaf( wr.put[s], u[1], x[s].y * wr.keep[s] );
				x[s].z = fmaf( wr.put[s], u[2], x[s].z * wr.keep[s] );
				x[s].w = fmaf( wr.put[s], u[3], x[s].w * wr.keep[s] );
				row[static_cast<size_t>( s ) * h4 + g] = x[s];
			}
		}
		if ( out == nullptr ) continue;
		#pragma unroll
		for ( int s = 0; s < S; ++s ) {
			if ( s >= ns ) continue;
			a[p].x = fmaf( rd.f[s], x[s].x, a[p].x );
			a[p].y = fmaf( rd.f[s], x[s].y, a[p].y );
			a[p].z = fmaf( rd.f[s], x[s].z, a[p].z );
			a[p].w = fmaf( rd.f[s], x[s].w, a[p].w );
			if ( two ) {
				b[p].x = fmaf( rd2.f[s], x[s].x, b[p].x );
				b[p].y = fmaf( rd2.f[s], x[s].y, b[p].y );
				b[p].z = fmaf( rd2.f[s], x[s].z, b[p].z );
				b[p].w = fmaf( rd2.f[s], x[s].w, b[p].w );
			}
		}
		sa = fmaf( a[p].x, a[p].x, sa );
		sa = fmaf( a[p].y, a[p].y, sa );
		sa = fmaf( a[p].z, a[p].z, sa );
		sa = fmaf( a[p].w, a[p].w, sa );
		sb = fmaf( b[p].x, b[p].x, sb );
		sb = fmaf( b[p].y, b[p].y, sb );
		sb = fmaf( b[p].z, b[p].z, sb );
		sb = fmaf( b[p].w, b[p].w, sb );
	}
	if ( out == nullptr ) return;   // uniform over the block
	const float ia = rsqrtf( block_sum<kSiteThreads / 32>( sa ) / static_cast<float>( hidden ) + eps );
	float ib = 0.0f;
	if ( two ) {
		__syncthreads();   // block_sum's shared totals are reused
		ib = rsqrtf( block_sum<kSiteThreads / 32>( sb ) / static_cast<float>( hidden ) + eps );
	}
	#pragma unroll
	for ( int p = 0; p < PER; ++p ) {
		const int g = tid + p * kSiteThreads;
		if ( g >= h4 ) continue;
		const uint2 wv = *reinterpret_cast<const uint2*>( w + 4 * g );
		const float2 w01 = __half22float2( *reinterpret_cast<const half2*>( &wv.x ) ), w23 = __half22float2( *reinterpret_cast<const half2*>( &wv.y ) );
		half2 o[2] = { __floats2half2_rn( a[p].x * ia * w01.x, a[p].y * ia * w01.y ), __floats2half2_rn( a[p].z * ia * w23.x, a[p].w * ia * w23.y ) };
		*reinterpret_cast<uint2*>( out + static_cast<size_t>( r ) * hidden + 4 * g ) = *reinterpret_cast<const uint2*>( o );
		if ( two ) {
			const uint2 xv = *reinterpret_cast<const uint2*>( w2 + 4 * g );
			const float2 x01 = __half22float2( *reinterpret_cast<const half2*>( &xv.x ) ), x23 = __half22float2( *reinterpret_cast<const half2*>( &xv.y ) );
			half2 q[2] = { __floats2half2_rn( b[p].x * ib * x01.x, b[p].y * ib * x01.y ), __floats2half2_rn( b[p].z * ib * x23.x, b[p].w * ib * x23.y ) };
			*reinterpret_cast<uint2*>( out2 + static_cast<size_t>( r ) * hidden + 4 * g ) = *reinterpret_cast<const uint2*>( q );
		}
	}
}

// One warp an output (a head's decay or one of its betas) of a row: the dot product of x's row with the weight row
__global__ void gdp_gates_kernel( const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ A_log, const half* __restrict__ dt_bias, float lower,
	float* __restrict__ g, float* __restrict__ beta, int heads, int nh, int hidden ) {
	const int outs = heads * ( 1 + nh );
	const int o = blockIdx.x * ( blockDim.x >> 5 ) + ( threadIdx.x >> 5 ), lane = threadIdx.x & 31, r = blockIdx.y;
	if ( o >= outs ) return;
	const half* xr = x + static_cast<size_t>( r ) * hidden;
	const half* wr = w + static_cast<size_t>( o ) * hidden;
	float acc = 0.0f;
	for ( int i = lane * 8; i < hidden; i += 256 ) {
		const uint4 xv = *reinterpret_cast<const uint4*>( xr + i );
		const uint4 wv = *reinterpret_cast<const uint4*>( wr + i );
		const half2* xh = reinterpret_cast<const half2*>( &xv );
		const half2* wh = reinterpret_cast<const half2*>( &wv );
		#pragma unroll
		for ( int k = 0; k < 4; ++k ) {
			const float2 a = __half22float2( xh[k] ), b = __half22float2( wh[k] );
			acc = fmaf( a.x, b.x, acc );
			acc = fmaf( a.y, b.y, acc );
		}
	}
	acc = warp_sum( acc );
	if ( lane != 0 ) return;
	if ( o < heads ) {
		const float xx = acc + __half2float( dt_bias[o] );
		const float sp = xx <= 20.0f ? log1pf( __expf( xx ) ) : xx;
		g[static_cast<size_t>( r ) * heads + o] = fmaxf( -__expf( __half2float( A_log[o] ) ) * sp, lower );
	}
	else beta[static_cast<size_t>( r ) * heads * nh + ( o - heads )] = engine::math::sigmoid( acc );
}

// One warp a value row i of head h: the row's 128 state values in registers (lane l holds k = l + 32 c), the rows of the call walked in order
template <int NH>
__global__ __launch_bounds__( 128 ) void gdp_rows_kernel( float* __restrict__ state, const half* __restrict__ qkv, size_t qkv_stride, const float* __restrict__ g,
	const float* __restrict__ beta, half* __restrict__ out, int heads, int nh_rt, int dv, int rows, const pod::BatchRows* __restrict__ d_rows, size_t slot_stride,
	float* __restrict__ snap, size_t snap_stride, int snap_rows, const int* __restrict__ snap_on ) {
	constexpr int DK = 128;
	const int nh = NH > 0 ? NH : nh_rt;
	const int h = blockIdx.x, i = blockIdx.y * 4 + ( threadIdx.x >> 5 ), lane = threadIdx.x & 31;
	if ( i >= dv ) return;
	const size_t row_off = ( static_cast<size_t>( h ) * dv + i ) * DK;
	const bool snapping = snap != nullptr && snap_on != nullptr && *snap_on != 0;
	const float qs = rsqrtf( static_cast<float>( DK ) );
	float S[4];
	int cur = -1;
	for ( int r = 0; r < rows; ++r ) {
		const int slot = d_rows->slot[r];
		if ( slot != cur ) {
			if ( cur >= 0 ) {
				float* p = state + static_cast<size_t>( cur ) * slot_stride + row_off;
				#pragma unroll
				for ( int c = 0; c < 4; ++c ) p[lane + 32 * c] = S[c];
			}
			const float* p = state + static_cast<size_t>( slot ) * slot_stride + row_off;
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) S[c] = p[lane + 32 * c];
			cur = slot;
		}
		const half* qr = qkv + static_cast<size_t>( r ) * qkv_stride;
		const half* kr = qr + static_cast<size_t>( heads ) * DK + static_cast<size_t>( h ) * nh * DK;
		const half* vr = qr + static_cast<size_t>( heads ) * DK + static_cast<size_t>( heads ) * nh * DK + static_cast<size_t>( h ) * nh * dv;
		const float decay = __expf( g[static_cast<size_t>( r ) * heads + h] );
		#pragma unroll
		for ( int c = 0; c < 4; ++c ) S[c] *= decay;
		for ( int j = 0; j < nh; ++j ) {
			float k[4];
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) k[c] = __half2float( kr[j * DK + lane + 32 * c] );
			float pred = 0.0f;
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) pred = fmaf( S[c], k[c], pred );
			pred = warp_sum( pred );
			const float delta = beta[( static_cast<size_t>( r ) * heads + h ) * nh + j] * ( __half2float( vr[j * dv + i] ) - pred );
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) S[c] = fmaf( delta, k[c], S[c] );
		}
		float o = 0.0f;
		#pragma unroll
		for ( int c = 0; c < 4; ++c ) o = fmaf( S[c], __half2float( qr[static_cast<size_t>( h ) * DK + lane + 32 * c] ), o );
		o = warp_sum( o );
		if ( lane == 0 ) out[static_cast<size_t>( r ) * heads * dv + static_cast<size_t>( h ) * dv + i] = __float2half_rn( o * qs );
		if ( snapping && r < snap_rows ) {
			float* p = snap + static_cast<size_t>( r ) * snap_stride + row_off;
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) p[lane + 32 * c] = S[c];
		}
	}
	if ( cur >= 0 ) {
		float* p = state + static_cast<size_t>( cur ) * slot_stride + row_off;
		#pragma unroll
		for ( int c = 0; c < 4; ++c ) p[lane + 32 * c] = S[c];
	}
}

// A block a (head, row): dv threads
__global__ void gdp_gated_norm_kernel( half* __restrict__ o, const half* __restrict__ z, const half* __restrict__ w, int heads, int dv, float eps ) {
	const int h = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
	const size_t at = static_cast<size_t>( r ) * heads * dv + static_cast<size_t>( h ) * dv + t;
	float v = 0.0f;
	if ( t < dv ) v = __half2float( o[at] ) * engine::math::silu( __half2float( z[at] ) );
	const float inv = rsqrtf( block_sum<4>( v * v ) / static_cast<float>( dv ) + eps );
	if ( t < dv ) o[at] = __float2half_rn( v * inv * __half2float( w[static_cast<size_t>( h ) * dv + t] ) );
}

__global__ void relu2_kernel( half* __restrict__ x, size_t n, float c ) {
	const float ic = 1.0f / c;
	for ( size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>( gridDim.x ) * blockDim.x ) {
		const float t = fmaxf( c * tanhf( __half2float( x[i] ) * ic ), 0.0f );
		x[i] = __float2half_rn( t * t );
	}
}

__global__ void vision_swiglu_kernel( const half* __restrict__ gate, const half* __restrict__ up, half* out, size_t n, float scale ) {
	for ( size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>( gridDim.x ) * blockDim.x ) {
		const float g = __half2float( gate[i] );
		out[i] = __float2half_rn( g / ( 1.0f + __expf( -g ) ) * __half2float( up[i] ) * scale );
	}
}

// relu2_kernel's activation of in [rows, cols] into columns 0 .. cols - 1 of out [rows, out_stride]
__global__ void relu2_rows_kernel( const half* __restrict__ in, half* __restrict__ out, int cols, int out_stride, float c ) {
	const float ic = 1.0f / c;
	const int r = blockIdx.y;
	for ( int i = blockIdx.x * blockDim.x + threadIdx.x; i < cols; i += gridDim.x * blockDim.x ) {
		const float t = fmaxf( c * tanhf( __half2float( in[static_cast<size_t>( r ) * cols + i] ) * ic ), 0.0f );
		out[static_cast<size_t>( r ) * out_stride + i] = __float2half_rn( t * t );
	}
}

// A row of the module RMSNorm (rms_norm_kernel's thread layout and sums: element i to thread i % 256, the squares in ascending order, the same
// bits), keeping columns c0 .. c0 + n - 1 at out's row
__global__ __launch_bounds__( 256 ) void rms_norm_slice_kernel( const half* __restrict__ x, const half* __restrict__ w, half* __restrict__ out, int cols, int c0, int n,
	int out_stride, float eps ) {
	constexpr int kPer = 24;
	const int r = blockIdx.x, tid = threadIdx.x;
	const half* row = x + static_cast<size_t>( r ) * cols;
	float v[kPer];
	#pragma unroll
	for ( int k = 0; k < kPer; ++k ) {
		const int i = tid + k * 256;
		v[k] = i < cols ? __half2float( row[i] ) : 0.0f;
	}
	float sq = 0.0f;
	#pragma unroll
	for ( int k = 0; k < kPer; ++k )
		if ( tid + k * 256 < cols ) sq = fmaf( v[k], v[k], sq );
	const float inv = rsqrtf( block_sum<8>( sq ) / static_cast<float>( cols ) + eps );
	#pragma unroll
	for ( int k = 0; k < kPer; ++k ) {
		const int i = tid + k * 256;
		if ( i >= c0 && i < c0 + n ) out[static_cast<size_t>( r ) * out_stride + ( i - c0 )] = __float2half_rn( v[k] * __half2float( w[i] ) * inv );
	}
}

// A block a row: mean and variance in fp32 over the row held in registers
__global__ __launch_bounds__( kReadThreads ) void layer_norm_kernel( const half* __restrict__ x, const half* __restrict__ w, const half* __restrict__ b, half* __restrict__ out,
	int cols, float eps ) {
	const int r = blockIdx.x, tid = threadIdx.x;
	const half* row = x + static_cast<size_t>( r ) * cols;
	float v[kReadPer];
	float s = 0.0f;
	#pragma unroll
	for ( int k = 0; k < kReadPer; ++k ) {
		const int i = tid + k * kReadThreads;
		v[k] = i < cols ? __half2float( row[i] ) : 0.0f;
		s += v[k];
	}
	const float mean = block_sum<8>( s ) / static_cast<float>( cols );
	__syncthreads();   // block_sum's shared totals are reused
	float q = 0.0f;
	#pragma unroll
	for ( int k = 0; k < kReadPer; ++k ) {
		const int i = tid + k * kReadThreads;
		const float d = i < cols ? v[k] - mean : 0.0f;
		q = fmaf( d, d, q );
	}
	const float inv = rsqrtf( block_sum<8>( q ) / static_cast<float>( cols ) + eps );
	#pragma unroll
	for ( int k = 0; k < kReadPer; ++k ) {
		const int i = tid + k * kReadThreads;
		if ( i < cols ) out[static_cast<size_t>( r ) * cols + i] = __float2half_rn( ( v[k] - mean ) * inv * __half2float( w[i] ) + __half2float( b[i] ) );
	}
}

// ---- DSA indexer ----

__global__ void index_keys_kernel( const half* __restrict__ k, const half* __restrict__ w, const half* __restrict__ b, float eps, half* __restrict__ keys,
	size_t slot_stride, int dim, const pod::BatchRows* __restrict__ d_rows ) {
	const int r = blockIdx.x, t = threadIdx.x;
	const float v = t < dim ? __half2float( k[static_cast<size_t>( r ) * dim + t] ) : 0.0f;
	const float mean = block_sum<4>( v ) / static_cast<float>( dim );
	__syncthreads();   // block_sum's shared totals are reused
	const float d = t < dim ? v - mean : 0.0f;
	const float inv = rsqrtf( block_sum<4>( d * d ) / static_cast<float>( dim ) + eps );
	if ( t < dim ) {
		half* dst = keys + static_cast<size_t>( d_rows->slot[r] ) * slot_stride + static_cast<size_t>( d_rows->pos[r] ) * dim;
		dst[t] = __float2half_rn( d * inv * __half2float( w[t] ) + __half2float( b[t] ) );
	}
}

// A block 256 positions of a row (blocks past the row's position exit): a thread a position, the heads' queries and weights in shared memory
constexpr int kScoreBlock = 256;
constexpr int kIdxMaxHeads = 16;
constexpr int kIdxDim = 128;
__global__ __launch_bounds__( kScoreBlock ) void index_scores_kernel( const half* __restrict__ q, const half* __restrict__ wts, const half* __restrict__ keys,
	size_t slot_stride, int heads, float scale, float* __restrict__ scores, int score_stride, int row0, const pod::BatchRows* __restrict__ d_rows ) {
	const int lr = blockIdx.y, r = row0 + lr;
	const int n = d_rows->pos[r] + 1;
	const int p0 = blockIdx.x * kScoreBlock;
	if ( p0 >= n ) return;
	__shared__ float sq[kIdxMaxHeads][kIdxDim];
	__shared__ float sw[kIdxMaxHeads];
	for ( int u = threadIdx.x; u < heads * kIdxDim; u += kScoreBlock ) sq[u / kIdxDim][u % kIdxDim] = __half2float( q[static_cast<size_t>( r ) * heads * kIdxDim + u] );
	if ( threadIdx.x < heads ) sw[threadIdx.x] = __half2float( wts[static_cast<size_t>( r ) * heads + threadIdx.x] ) * scale;
	__syncthreads();
	const int p = p0 + threadIdx.x;
	if ( p >= n ) return;
	const half* key = keys + static_cast<size_t>( d_rows->slot[r] ) * slot_stride + static_cast<size_t>( p ) * kIdxDim;
	float acc[kIdxMaxHeads];
	#pragma unroll
	for ( int hh = 0; hh < kIdxMaxHeads; ++hh ) acc[hh] = 0.0f;
	for ( int d0 = 0; d0 < kIdxDim; d0 += 8 ) {
		const uint4 kv = *reinterpret_cast<const uint4*>( key + d0 );
		const half2* kh = reinterpret_cast<const half2*>( &kv );
		float kf[8];
		#pragma unroll
		for ( int e = 0; e < 4; ++e ) {
			const float2 f = __half22float2( kh[e] );
			kf[2 * e] = f.x;
			kf[2 * e + 1] = f.y;
		}
		#pragma unroll
		for ( int hh = 0; hh < kIdxMaxHeads; ++hh ) {
			if ( hh >= heads ) break;
			#pragma unroll
			for ( int e = 0; e < 8; ++e ) acc[hh] = fmaf( sq[hh][d0 + e], kf[e], acc[hh] );
		}
	}
	float s = 0.0f;
	#pragma unroll
	for ( int hh = 0; hh < kIdxMaxHeads; ++hh ) {
		if ( hh >= heads ) break;
		s = fmaf( sw[hh], fmaxf( acc[hh], 0.0f ), s );
	}
	scores[static_cast<size_t>( lr ) * score_stride + p] = s;
}

// Orderable key of a float: larger floats give larger unsigned keys
__device__ __forceinline__ uint32_t float_key( float f ) {
	const uint32_t u = __float_as_uint( f );
	return ( u & 0x80000000u ) ? ~u : ( u | 0x80000000u );
}

// A block a row: the top `topk` keys by a 4-pass radix select (8 bits a pass from the top), then the positions in ascending order: those above the
// threshold key and, of those equal to it, the lowest positions until topk are taken
constexpr int kSelThreads = 1024;
__global__ __launch_bounds__( kSelThreads ) void index_select_kernel( const float* __restrict__ scores, int score_stride, int topk, int* __restrict__ idx, int idx_stride,
	int* __restrict__ nkeys, int row0, const pod::BatchRows* __restrict__ d_rows ) {
	const int lr = blockIdx.x, r = row0 + lr, tid = threadIdx.x;
	const int n = d_rows->pos[r] + 1;
	if ( n <= topk ) {
		if ( tid == 0 ) nkeys[r] = -1;
		return;
	}
	const float* row = scores + static_cast<size_t>( lr ) * score_stride;
	__shared__ int hist[256];
	__shared__ uint32_t s_prefix;
	__shared__ int s_need;
	if ( tid == 0 ) {
		s_prefix = 0u;
		s_need = topk;   // keys still to take at or below the current prefix
	}
	uint32_t mask = 0u;
	for ( int pass = 0; pass < 4; ++pass ) {
		const int shift = 24 - 8 * pass;
		for ( int u = tid; u < 256; u += kSelThreads ) hist[u] = 0;
		__syncthreads();
		const uint32_t prefix = s_prefix;
		for ( int p = tid; p < n; p += kSelThreads ) {
			const uint32_t key = float_key( row[p] );
			if ( ( key & mask ) == prefix ) atomicAdd( &hist[( key >> shift ) & 0xffu], 1 );
		}
		__syncthreads();
		if ( tid == 0 ) {
			int need = s_need, b = 255;
			for ( ; b > 0; --b ) {
				if ( hist[b] >= need ) break;
				need -= hist[b];
			}
			s_need = need;
			s_prefix = prefix | ( static_cast<uint32_t>( b ) << shift );
		}
		__syncthreads();
		mask |= 0xffu << shift;
	}
	const uint32_t thr = s_prefix;
	const int ties = s_need;   // keys equal to thr to take (the lowest positions first)
	// ascending positions: a block-wide scan of the taken flags per chunk of kSelThreads positions
	__shared__ int warp_cnt[2][kSelThreads / 32];
	__shared__ int s_base, s_tie;
	if ( tid == 0 ) {
		s_base = 0;
		s_tie = 0;
	}
	__syncthreads();
	const int lane = tid & 31, warp = tid >> 5;
	for ( int p0 = 0; p0 < n; p0 += kSelThreads ) {
		const int p = p0 + tid;
		const uint32_t key = p < n ? float_key( row[p] ) : 0u;
		const int above = p < n && key > thr ? 1 : 0;
		const int tie = p < n && key == thr ? 1 : 0;
		const unsigned ba = __ballot_sync( 0xffffffffu, above ), bt = __ballot_sync( 0xffffffffu, tie );
		if ( lane == 0 ) {
			warp_cnt[0][warp] = __popc( ba );
			warp_cnt[1][warp] = __popc( bt );
		}
		__syncthreads();
		int off_a = 0, off_t = 0, tot_a = 0, tot_t = 0;
		for ( int w = 0; w < kSelThreads / 32; ++w ) {
			if ( w < warp ) {
				off_a += warp_cnt[0][w];
				off_t += warp_cnt[1][w];
			}
			tot_a += warp_cnt[0][w];
			tot_t += warp_cnt[1][w];
		}
		const unsigned below = ( 1u << lane ) - 1u;
		const int my_tie = s_tie + off_t + __popc( bt & below );   // ties before this one (all chunks)
		const int take_tie = tie && my_tie < ties ? 1 : 0;
		const unsigned bk = __ballot_sync( 0xffffffffu, above || take_tie );
		__syncthreads();
		if ( lane == 0 ) warp_cnt[0][warp] = __popc( bk );
		__syncthreads();
		int off_k = 0, tot_k = 0;
		for ( int w = 0; w < kSelThreads / 32; ++w ) {
			if ( w < warp ) off_k += warp_cnt[0][w];
			tot_k += warp_cnt[0][w];
		}
		if ( above || take_tie ) idx[static_cast<size_t>( r ) * idx_stride + s_base + off_k + __popc( bk & below )] = p;
		__syncthreads();
		if ( tid == 0 ) {
			s_base += tot_k;
			s_tie += tot_t;
		}
		( void ) tot_a;
		( void ) off_a;
		__syncthreads();
	}
	if ( tid == 0 ) nkeys[r] = s_base;
}

} // namespace

void NemoChonk::wide_init( const half* emb, float* streams, int rows, int hidden, int ns, cudaStream_t stream ) {
	ENGINE_ASSERT( ns >= 1 && ns <= kMaxStreams, "NemoChonk::wide_init: streams out of range" );
	wide_init_kernel<<<dim3( ( hidden + 255 ) / 256, rows ), 256, 0, stream>>>( emb, streams, hidden, ns );
}

void NemoChonk::wide_site( float* streams, const WideWrite& wr, const half* upd, int upd_stride, const half* upd2, int upd2_stride, const WideRead& rd, const half* w,
	half* out, const WideRead& rd2, const half* w2, half* out2, int rows, int hidden, int ns, float eps, cudaStream_t stream ) {
	ENGINE_ASSERT( hidden % 4 == 0 && hidden <= kSiteThreads * 4 * kSiteMaxPer && ns >= 1 && ns <= kMaxStreams, "NemoChonk::wide_site: hidden or streams out of range" );
	ENGINE_ASSERT( upd == nullptr || ( upd_stride % 4 == 0 && ( upd2 == nullptr || upd2_stride % 4 == 0 ) ), "NemoChonk::wide_site: update strides must be multiples of 4" );
	ENGINE_ASSERT( out != nullptr || out2 == nullptr, "NemoChonk::wide_site: the second read needs the first" );
	if ( upd == nullptr && out == nullptr ) return;
	const int per = ( hidden / 4 + kSiteThreads - 1 ) / kSiteThreads;
	auto k = per <= 1 ? wide_site_kernel<1> : per == 2 ? wide_site_kernel<2> : per == 3 ? wide_site_kernel<3> : per == 4 ? wide_site_kernel<4> : per <= 6 ? wide_site_kernel<6>
		: wide_site_kernel<8>;
	k<<<rows, kSiteThreads, 0, stream>>>( streams, wr, upd, upd_stride, upd2, upd2_stride, rd, w, out, rd2, w2, out2, hidden, ns, eps );
}

void NemoChonk::wide_read( const float* streams, const WideRead& rd, const half* w, half* out, const WideRead& rd2, const half* w2, half* out2, int rows, int hidden,
	int ns, float eps, cudaStream_t stream ) {
	wide_site( const_cast<float*>( streams ), WideWrite{}, nullptr, 0, nullptr, 0, rd, w, out, rd2, w2, out2, rows, hidden, ns, eps, stream );
}

void NemoChonk::gdp_gates( const half* x, const half* w, const half* A_log, const half* dt_bias, float lower, float* g, float* beta, int heads, int nh, int hidden,
	int rows, cudaStream_t stream ) {
	ENGINE_ASSERT( hidden % 256 == 0, "NemoChonk::gdp_gates: hidden must be a multiple of 256" );
	const int outs = heads * ( 1 + nh );
	gdp_gates_kernel<<<dim3( ( outs + 3 ) / 4, rows ), 128, 0, stream>>>( x, w, A_log, dt_bias, lower, g, beta, heads, nh, hidden );
}

void NemoChonk::gdp_rows( float* state, const half* qkv, size_t qkv_stride, const float* g, const float* beta, half* out, int heads, int nh, int dk, int dv, int rows,
	const pod::BatchRows* d_rows, size_t slot_stride, float* snap, size_t snap_stride, int snap_rows, const int* snap_on, cudaStream_t stream ) {
	ENGINE_ASSERT( dk == 128 && dv % 4 == 0 && nh >= 1, "NemoChonk::gdp_rows: dk must be 128, dv a multiple of 4" );
	const dim3 grid( heads, dv / 4 );
	if ( nh == 3 ) gdp_rows_kernel<3><<<grid, 128, 0, stream>>>( state, qkv, qkv_stride, g, beta, out, heads, nh, dv, rows, d_rows, slot_stride, snap, snap_stride, snap_rows, snap_on );
	else gdp_rows_kernel<0><<<grid, 128, 0, stream>>>( state, qkv, qkv_stride, g, beta, out, heads, nh, dv, rows, d_rows, slot_stride, snap, snap_stride, snap_rows, snap_on );
}

void NemoChonk::gdp_gated_norm( half* o, const half* z, const half* w, int heads, int dv, float eps, int rows, cudaStream_t stream ) {
	ENGINE_ASSERT( dv <= 128, "NemoChonk::gdp_gated_norm: dv at most 128" );
	gdp_gated_norm_kernel<<<dim3( heads, rows ), 128, 0, stream>>>( o, z, w, heads, dv, eps );
}

void NemoChonk::relu2( half* x, size_t n, float c, cudaStream_t stream ) {
	if ( n == 0 ) return;
	const int blocks = static_cast<int>( std::min<size_t>( ( n + 255 ) / 256, 4096 ) );
	relu2_kernel<<<blocks, 256, 0, stream>>>( x, n, c );
}

void NemoChonk::gemm_f32( const half* a, const half* w, float* out, int m, int n, int k, float beta, cudaStream_t stream ) {
	Gemm::tn( a, k, w, k, out, n, true, m, n, k, beta, stream );
}

void NemoChonk::vision_swiglu( const half* gate, const half* up, half* out, size_t n, float scale, cudaStream_t stream ) {
	if ( n == 0 ) return;
	const int blocks = static_cast<int>( std::min<size_t>( ( n + 255 ) / 256, 8192 ) );
	vision_swiglu_kernel<<<blocks, 256, 0, stream>>>( gate, up, out, n, scale );
}

void NemoChonk::relu2_rows( const half* in, half* out, int rows, int cols, int out_stride, float c, cudaStream_t stream ) {
	if ( rows <= 0 || cols <= 0 ) return;
	relu2_rows_kernel<<<dim3( ( cols + 255 ) / 256, rows ), 256, 0, stream>>>( in, out, cols, out_stride, c );
}

void NemoChonk::rms_norm_slice( const half* x, const half* w, half* out, int rows, int cols, int c0, int n, int out_stride, float eps, cudaStream_t stream ) {
	ENGINE_ASSERT( cols <= 256 * 24 && c0 >= 0 && n >= 0 && c0 + n <= cols, "NemoChonk::rms_norm_slice: columns out of range" );
	if ( rows <= 0 || n == 0 ) return;
	rms_norm_slice_kernel<<<rows, 256, 0, stream>>>( x, w, out, cols, c0, n, out_stride, eps );
}

void NemoChonk::index_keys( const half* k, const half* w, const half* b, float eps, half* keys, size_t slot_stride, int dim, int rows, const pod::BatchRows* d_rows,
	cudaStream_t stream ) {
	ENGINE_ASSERT( dim == kIdxDim, "NemoChonk::index_keys: dim must be 128" );
	index_keys_kernel<<<rows, 128, 0, stream>>>( k, w, b, eps, keys, slot_stride, dim, d_rows );
}

void NemoChonk::index_scores( const half* q, const half* wts, const half* keys, size_t slot_stride, int heads, int dim, float scale, float* scores, int score_stride,
	int row0, int rows, const pod::BatchRows* d_rows, cudaStream_t stream ) {
	ENGINE_ASSERT( dim == kIdxDim && heads >= 1 && heads <= kIdxMaxHeads, "NemoChonk::index_scores: dim 128, heads at most 16" );
	index_scores_kernel<<<dim3( ( score_stride + kScoreBlock - 1 ) / kScoreBlock, rows ), kScoreBlock, 0, stream>>>( q, wts, keys, slot_stride, heads, scale, scores,
		score_stride, row0, d_rows );
}

void NemoChonk::index_select( const float* scores, int score_stride, int topk, int* idx, int idx_stride, int* nkeys, int row0, int rows, const pod::BatchRows* d_rows,
	cudaStream_t stream ) {
	ENGINE_ASSERT( idx_stride >= topk, "NemoChonk::index_select: idx_stride below topk" );
	index_select_kernel<<<rows, kSelThreads, 0, stream>>>( scores, score_stride, topk, idx, idx_stride, nkeys, row0, d_rows );
}

void NemoChonk::layer_norm( const half* x, const half* w, const half* b, half* out, int rows, int cols, float eps, cudaStream_t stream ) {
	ENGINE_ASSERT( cols <= kReadThreads * kReadPer, "NemoChonk::layer_norm: cols out of range" );
	layer_norm_kernel<<<rows, kReadThreads, 0, stream>>>( x, w, b, out, cols, eps );
}

} // namespace engine::modules
