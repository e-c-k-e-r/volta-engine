// Training forms of DeepSeek-V4.1-Flash's mHC sites (engine/train/dsv41_mhc.h). The site's forward is the mix product (Blas), a block per row
// for rmr and the pre / post gates and a thread per row for the Sinkhorn; its backward a thread per row for the gates' and the Sinkhorn's
// backward (the iterates kept in the scratch, step-major so that a warp's rows are coalesced), the products back through fn (Blas) and rmr's
// term into the streams. The collapse is a block per row forward and backward, the norm weight's gradient a thread per column. The Sinkhorn
// and gate helpers are glm5_mhc.cu's (file-local there), repeated here so that the GLM file stays as it is.
#include "engine/train/dsv41_mhc.h"
#include "engine/config.h"
#include <cuda_runtime.h>
#include <algorithm>

namespace engine::train::dsv41 {

namespace {

#define DSV41_MHC_LOOP( i, n ) for ( size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < ( n ); i += (size_t) gridDim.x * blockDim.x )

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kRowThreads = 32;   // the thread-per-row kernels: one warp a block, so that the rows spread over the SMs

unsigned blocks_for( size_t n ) { return static_cast<unsigned>( ( n + 255 ) / 256 < 65535u * 8u ? ( n + 255 ) / 256 : 65535u * 8u ); }

cudaStream_t cu( backend::stream_t s ) { return static_cast<cudaStream_t>( s ); }

__device__ __forceinline__ float sigmoidf_( float x ) { return 1.0f / ( 1.0f + expf( -x ) ); }

// N sums over a block of kThreads threads, every thread getting them
template <int N>
__device__ __forceinline__ void block_sums( float ( &v )[N] ) {
	__shared__ float sh[N][kWarps];
#pragma unroll
	for ( int i = 0; i < N; ++i ) for ( int o = 16; o > 0; o >>= 1 ) v[i] += __shfl_xor_sync( 0xffffffffu, v[i], o );
	const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	__syncthreads();   // a previous call's reads done
	if ( l == 0 ) {
#pragma unroll
		for ( int i = 0; i < N; ++i ) sh[i][w] = v[i];
	}
	__syncthreads();
#pragma unroll
	for ( int i = 0; i < N; ++i ) {
		float t = 0.0f;
		for ( int j = 0; j < kWarps; ++j ) t += sh[i][j];
		v[i] = t;
	}
}

// ---- Sinkhorn ----

// The rows' softmax of e [4][4] (g-major)
__device__ __forceinline__ void sk_softmax( const float ( &e )[kHcComb], float ( &p )[kHcComb] ) {
#pragma unroll
	for ( int g = 0; g < kHc; ++g ) {
		const float m = fmaxf( fmaxf( e[g * 4], e[g * 4 + 1] ), fmaxf( e[g * 4 + 2], e[g * 4 + 3] ) );
		float x[kHc], s = 0.0f;
#pragma unroll
		for ( int k = 0; k < kHc; ++k ) {
			x[k] = expf( e[g * 4 + k] - m );
			s += x[k];
		}
#pragma unroll
		for ( int k = 0; k < kHc; ++k ) p[g * 4 + k] = x[k] / s;
	}
}

// One normalization of v: each row (COL false) or column over ( its sum + eps )
template <bool COL>
__device__ __forceinline__ void sk_norm( float ( &v )[kHcComb], float eps ) {
#pragma unroll
	for ( int a = 0; a < kHc; ++a ) {
		float s = 0.0f;
#pragma unroll
		for ( int b = 0; b < kHc; ++b ) s += v[COL ? b * 4 + a : a * 4 + b];
		const float d = s + eps;
#pragma unroll
		for ( int b = 0; b < kHc; ++b ) v[COL ? b * 4 + a : a * 4 + b] /= d;
	}
}

// Its backward at the input x: y = x / d, d = sum( x ) + eps per group, so dx = ( dy - sum( dy y ) ) / d; dv holds dy in, dx out
template <bool COL>
__device__ __forceinline__ void sk_norm_bwd( const float ( &x )[kHcComb], float ( &dv )[kHcComb], float eps ) {
#pragma unroll
	for ( int a = 0; a < kHc; ++a ) {
		float s = 0.0f;
#pragma unroll
		for ( int b = 0; b < kHc; ++b ) s += x[COL ? b * 4 + a : a * 4 + b];
		const float d = s + eps;
		float t = 0.0f;
#pragma unroll
		for ( int b = 0; b < kHc; ++b ) {
			const int i = COL ? b * 4 + a : a * 4 + b;
			t += dv[i] * ( x[i] / d );
		}
#pragma unroll
		for ( int b = 0; b < kHc; ++b ) {
			const int i = COL ? b * 4 + a : a * 4 + b;
			dv[i] = ( dv[i] - t ) / d;
		}
	}
}

// The comb v of a row from its logits e. With st, the input of every normalization n (2 iters - 1 of them: n even a column one, odd a row
// one) is kept at st[( n * kHcComb + i ) * stride]
__device__ __forceinline__ void sinkhorn( const float ( &e )[kHcComb], int iters, float eps, float ( &v )[kHcComb], float* st, size_t stride ) {
	sk_softmax( e, v );
#pragma unroll
	for ( int i = 0; i < kHcComb; ++i ) v[i] += eps;
	size_t n = 0;
	auto keep = [&]() {
		if ( st != nullptr ) {
#pragma unroll
			for ( int i = 0; i < kHcComb; ++i ) st[( n * kHcComb + i ) * stride] = v[i];
		}
		++n;
	};
	keep();
	sk_norm<true>( v, eps );
	for ( int it = 1; it < iters; ++it ) {
		keep();
		sk_norm<false>( v, eps );
		keep();
		sk_norm<true>( v, eps );
	}
}

// The logits' gradient de from the comb's dcomb: the forward run again keeping its iterates in st, then every normalization backward from
// the last, then the softmax's (the + eps passes the gradient through)
__device__ __forceinline__ void sinkhorn_bwd( const float ( &e )[kHcComb], const float* dcomb, int iters, float eps, float* st, size_t stride,
	float ( &de )[kHcComb] ) {
	float v[kHcComb];
	sinkhorn( e, iters, eps, v, st, stride );
	float dv[kHcComb];
#pragma unroll
	for ( int i = 0; i < kHcComb; ++i ) dv[i] = dcomb[i];
	for ( int n = 2 * iters - 2; n >= 0; --n ) {
		float x[kHcComb];
#pragma unroll
		for ( int i = 0; i < kHcComb; ++i ) x[i] = st[( static_cast<size_t>( n ) * kHcComb + i ) * stride];
		if ( n % 2 == 0 ) sk_norm_bwd<true>( x, dv, eps );
		else sk_norm_bwd<false>( x, dv, eps );
	}
	float p[kHcComb];
	sk_softmax( e, p );
#pragma unroll
	for ( int g = 0; g < kHc; ++g ) {
		float t = 0.0f;
#pragma unroll
		for ( int k = 0; k < kHc; ++k ) t += p[g * 4 + k] * dv[g * 4 + k];
#pragma unroll
		for ( int k = 0; k < kHc; ++k ) de[g * 4 + k] = p[g * 4 + k] * ( dv[g * 4 + k] - t );
	}
}

// The comb logits of a row: E_i = l_{8+i} scale[2] + base[8+i]
__device__ __forceinline__ void comb_logits( const float* mix, float rr, const float* base, const float* scale, float ( &e )[kHcComb] ) {
	const float s2 = scale[2];
#pragma unroll
	for ( int i = 0; i < kHcComb; ++i ) e[i] = mix[2 * kHc + i] * rr * s2 + base[2 * kHc + i];
}

// ---- site forward ----

// Block per row: rmr, pre and post from the mix logits
__global__ void k_site_gates( const float* X, const float* mix, const float* base, const float* scale, int hidden, float rms_eps, float hc_eps, float* rmr,
	float* pre, float* post ) {
	const int r = blockIdx.x, n = kHc * hidden;
	const float* x = X + static_cast<size_t>( r ) * n;
	float s[1] = { 0.0f };
	for ( int i = threadIdx.x; i < n; i += kThreads ) s[0] += x[i] * x[i];
	block_sums( s );
	const float rr = 1.0f / sqrtf( s[0] / n + rms_eps );
	if ( threadIdx.x == 0 ) rmr[r] = rr;
	const int t = threadIdx.x;
	if ( t < kHc ) pre[r * kHc + t] = sigmoidf_( mix[r * kHcMix + t] * rr * scale[0] + base[t] ) + hc_eps;
	else if ( t < 2 * kHc ) post[r * kHc + t - kHc] = 2.0f * sigmoidf_( mix[r * kHcMix + t] * rr * scale[1] + base[t] );
}

// Thread per row: comb
__global__ void k_site_comb( const float* mix, const float* rmr, const float* base, const float* scale, int rows, int iters, float hc_eps, float* comb ) {
	const int r = blockIdx.x * blockDim.x + threadIdx.x;
	if ( r >= rows ) return;
	float e[kHcComb], v[kHcComb];
	comb_logits( mix + static_cast<size_t>( r ) * kHcMix, rmr[r], base, scale, e );
	sinkhorn( e, iters, hc_eps, v, nullptr, 0 );
#pragma unroll
	for ( int i = 0; i < kHcComb; ++i ) comb[static_cast<size_t>( r ) * kHcComb + i] = v[i];
}

// ---- site backward ----

// Thread per row: the logits' gradients dz (pre and post through their sigmoids, comb through the Sinkhorn), dl = dz scale, dmix = dl rmr for
// the products, and the row coefficient crow = -( dl . mix ) rmr^3 / ( kHc hidden ) of rmr's gradient into X (d rmr / dx = -rmr^3 x / n)
__global__ void k_site_bwd_gates( const float* mix, const float* rmr, const float* base, const float* scale, const float* dpre, const float* dpost,
	const float* dcomb, int rows, int hidden, int iters, float hc_eps, float* dz, float* dmix, float* crow, float* st ) {
	const int r = blockIdx.x * blockDim.x + threadIdx.x;
	if ( r >= rows ) return;
	const float* m = mix + static_cast<size_t>( r ) * kHcMix;
	const float rr = rmr[r];
	float z[kHcMix];
#pragma unroll
	for ( int h = 0; h < kHc; ++h ) {
		const float sp = sigmoidf_( m[h] * rr * scale[0] + base[h] );
		z[h] = dpre != nullptr ? dpre[r * kHc + h] * sp * ( 1.0f - sp ) : 0.0f;
		const float sq = sigmoidf_( m[kHc + h] * rr * scale[1] + base[kHc + h] );
		z[kHc + h] = dpost != nullptr ? dpost[r * kHc + h] * 2.0f * sq * ( 1.0f - sq ) : 0.0f;
	}
	if ( dcomb != nullptr ) {
		float e[kHcComb], de[kHcComb];
		comb_logits( m, rr, base, scale, e );
		sinkhorn_bwd( e, dcomb + static_cast<size_t>( r ) * kHcComb, iters, hc_eps, st + r, rows, de );
#pragma unroll
		for ( int i = 0; i < kHcComb; ++i ) z[2 * kHc + i] = de[i];
	}
	else {
#pragma unroll
		for ( int i = 0; i < kHcComb; ++i ) z[2 * kHc + i] = 0.0f;
	}
	float drmr = 0.0f;
#pragma unroll
	for ( int j = 0; j < kHcMix; ++j ) {
		const float dl = z[j] * scale[j < kHc ? 0 : j < 2 * kHc ? 1 : 2];
		dz[static_cast<size_t>( r ) * kHcMix + j] = z[j];
		dmix[static_cast<size_t>( r ) * kHcMix + j] = dl * rr;
		drmr += dl * m[j];
	}
	crow[r] = -drmr * rr * rr * rr / ( kHc * hidden );
}

// dX[r, i] += crow[r] X[r, i] (rmr's term)
__global__ void k_site_bwd_rmr( const float* X, const float* crow, int rows, int n, float* dX ) {
	DSV41_MHC_LOOP( i, (size_t) rows * n ) dX[i] += crow[i / n] * X[i];
}

// Block per output: gbase[j] += sum_r dz[r, j] (blocks 0 .. kHcMix - 1), gscale[t] += sum_r sum_{j of t} dz[r, j] l[r, j] (the next three)
__global__ void k_site_bwd_bias( const float* dz, const float* mix, const float* rmr, int rows, float* gbase, float* gscale ) {
	const int o = blockIdx.x;
	if ( o < kHcMix ? gbase == nullptr : gscale == nullptr ) return;
	float s[1] = { 0.0f };
	if ( o < kHcMix ) {
		for ( int r = threadIdx.x; r < rows; r += kThreads ) s[0] += dz[static_cast<size_t>( r ) * kHcMix + o];
	}
	else {
		const int t = o - kHcMix, j0 = t == 0 ? 0 : t == 1 ? kHc : 2 * kHc, j1 = t == 0 ? kHc : t == 1 ? 2 * kHc : kHcMix;
		for ( int r = threadIdx.x; r < rows; r += kThreads ) {
			const float rr = rmr[r];
			for ( int j = j0; j < j1; ++j ) s[0] += dz[static_cast<size_t>( r ) * kHcMix + j] * mix[static_cast<size_t>( r ) * kHcMix + j] * rr;
		}
	}
	block_sums( s );
	if ( threadIdx.x == 0 ) {
		if ( o < kHcMix ) gbase[o] += s[0];
		else gscale[o - kHcMix] += s[0];
	}
}

// ---- collapse ----

// Block per row: u = sum_h pre_h X_h and a = u inv norm_w (u recomputed in the second pass)
__global__ void k_collapse( const float* X, const float* pre, const float* w, int hidden, float norm_eps, float* inv, float* a ) {
	const int r = blockIdx.x;
	const float* x = X + static_cast<size_t>( r ) * kHc * hidden;
	float p[kHc];
#pragma unroll
	for ( int h = 0; h < kHc; ++h ) p[h] = pre[r * kHc + h];
	float s[1] = { 0.0f };
	for ( int d = threadIdx.x; d < hidden; d += kThreads ) {
		float u = 0.0f;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) u += p[h] * x[h * hidden + d];
		s[0] += u * u;
	}
	block_sums( s );
	const float iv = 1.0f / sqrtf( s[0] / hidden + norm_eps );
	if ( threadIdx.x == 0 ) inv[r] = iv;
	for ( int d = threadIdx.x; d < hidden; d += kThreads ) {
		float u = 0.0f;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) u += p[h] * x[h * hidden + d];
		a[static_cast<size_t>( r ) * hidden + d] = u * iv * w[d];
	}
}

// Block per row: with g = da norm_w and s = g . u, du = inv g - u inv^3 s / hidden, so dpre_h = du . X_h = inv ( g . X_h ) - inv^3 s / hidden
// ( u . X_h ), and dX_h += pre_h du in a second pass (u recomputed)
__global__ void k_collapse_bwd( const float* X, const float* da, const float* w, const float* pre, const float* inv, int hidden, float* dX, float* dpre ) {
	const int r = blockIdx.x;
	const size_t xb = static_cast<size_t>( r ) * kHc * hidden;
	const float* g = da + static_cast<size_t>( r ) * hidden;
	float p[kHc];
#pragma unroll
	for ( int h = 0; h < kHc; ++h ) p[h] = pre[r * kHc + h];
	float v[1 + 2 * kHc];   // s, g . X_h, u . X_h
#pragma unroll
	for ( int i = 0; i < 1 + 2 * kHc; ++i ) v[i] = 0.0f;
	for ( int d = threadIdx.x; d < hidden; d += kThreads ) {
		float xh[kHc], u = 0.0f;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) {
			xh[h] = X[xb + static_cast<size_t>( h ) * hidden + d];
			u += p[h] * xh[h];
		}
		const float gd = g[d] * w[d];
		v[0] += gd * u;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) {
			v[1 + h] += gd * xh[h];
			v[1 + kHc + h] += u * xh[h];
		}
	}
	block_sums( v );
	const float iv = inv[r], c3 = iv * iv * iv * v[0] / hidden;
	if ( dpre != nullptr && threadIdx.x == 0 ) {
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) dpre[r * kHc + h] = iv * v[1 + h] - c3 * v[1 + kHc + h];
	}
	for ( int d = threadIdx.x; d < hidden; d += kThreads ) {
		float xh[kHc], u = 0.0f;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) {
			xh[h] = X[xb + static_cast<size_t>( h ) * hidden + d];
			u += p[h] * xh[h];
		}
		const float du = iv * g[d] * w[d] - u * c3;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) dX[xb + static_cast<size_t>( h ) * hidden + d] += p[h] * du;
	}
}

// Thread per column d over a chunk of rows: gnorm[d] += sum_r da u inv (the chunks' sums added atomically)
__global__ void k_collapse_bwd_gnorm( const float* X, const float* da, const float* pre, const float* inv, int rows, int hidden, int per_chunk,
	float* gnorm ) {
	const int d = blockIdx.x * blockDim.x + threadIdx.x;
	if ( d >= hidden ) return;
	const int r0 = blockIdx.y * per_chunk, r1 = min( rows, r0 + per_chunk );
	float acc = 0.0f;
	for ( int r = r0; r < r1; ++r ) {
		const size_t xb = static_cast<size_t>( r ) * kHc * hidden + d;
		float u = 0.0f;
#pragma unroll
		for ( int h = 0; h < kHc; ++h ) u += pre[r * kHc + h] * X[xb + static_cast<size_t>( h ) * hidden];
		acc += da[static_cast<size_t>( r ) * hidden + d] * u * inv[r];
	}
	atomicAdd( &gnorm[d], acc );
}

} // namespace

MhcSiteCache mhc_site_cache( float* buf, int rows ) {
	MhcSiteCache c;
	c.mix = buf;
	c.rmr = c.mix + static_cast<size_t>( rows ) * kHcMix;
	return c;
}

void mhc_site_forward( Blas& b, const MhcSite& s, const float* X, int rows, const MhcSiteCache& c, float* pre, float* post, float* comb ) {
	ENGINE_ASSERT( s.hidden > 0 && s.iters >= 1, "mhc_site_forward: bad site" );
	if ( rows <= 0 ) return;
	const cudaStream_t st = cu( b.stream() );
	const int n = kHc * s.hidden;
	b.gemm( false, true, rows, kHcMix, n, 1.0f, X, s.fn, 0.0f, c.mix );
	k_site_gates<<<rows, kThreads, 0, st>>>( X, c.mix, s.base, s.scale, s.hidden, s.rms_eps, s.hc_eps, c.rmr, pre, post );
	k_site_comb<<<( rows + kRowThreads - 1 ) / kRowThreads, kRowThreads, 0, st>>>( c.mix, c.rmr, s.base, s.scale, rows, s.iters, s.hc_eps, comb );
}

size_t mhc_site_scratch_floats( const MhcSite& s, int rows ) {
	return static_cast<size_t>( rows ) * ( 1 + 2 * kHcMix + static_cast<size_t>( 2 * s.iters - 1 ) * kHcComb );
}

void mhc_site_backward( Blas& b, const MhcSite& s, const float* X, int rows, const MhcSiteCache& c, const float* dpre, const float* dpost,
	const float* dcomb, float* dX, float* scratch ) {
	ENGINE_ASSERT( s.hidden > 0 && s.iters >= 1, "mhc_site_backward: bad site" );
	if ( rows <= 0 ) return;
	const cudaStream_t st = cu( b.stream() );
	const int n = kHc * s.hidden;
	float* crow = scratch;
	float* dz = crow + rows;
	float* dmix = dz + static_cast<size_t>( rows ) * kHcMix;
	float* iter = dmix + static_cast<size_t>( rows ) * kHcMix;
	k_site_bwd_gates<<<( rows + kRowThreads - 1 ) / kRowThreads, kRowThreads, 0, st>>>( c.mix, c.rmr, s.base, s.scale, dpre, dpost, dcomb, rows, s.hidden,
		s.iters, s.hc_eps, dz, dmix, crow, iter );
	b.gemm( false, false, rows, n, kHcMix, 1.0f, dmix, s.fn, 1.0f, dX );                // mix = X fn^T
	if ( s.gfn ) b.gemm( true, false, kHcMix, n, rows, 1.0f, dmix, X, 1.0f, s.gfn );
	k_site_bwd_rmr<<<blocks_for( (size_t) rows * n ), 256, 0, st>>>( X, crow, rows, n, dX );
	if ( s.gbase || s.gscale ) k_site_bwd_bias<<<kHcMix + 3, kThreads, 0, st>>>( dz, c.mix, c.rmr, rows, s.gbase, s.gscale );
}

void mhc_collapse_forward( const float* X, const float* pre, const float* norm_w, int rows, int hidden, float norm_eps, float* inv, float* a,
	backend::stream_t stream ) {
	ENGINE_ASSERT( hidden > 0, "mhc_collapse_forward: bad hidden" );
	if ( rows <= 0 ) return;
	k_collapse<<<rows, kThreads, 0, cu( stream )>>>( X, pre, norm_w, hidden, norm_eps, inv, a );
}

void mhc_collapse_backward( const float* X, const float* pre, const float* norm_w, const float* inv, const float* da, int rows, int hidden, float* dX,
	float* dpre, float* gnorm, backend::stream_t stream ) {
	ENGINE_ASSERT( hidden > 0 && da != nullptr, "mhc_collapse_backward: bad hidden or no da" );
	if ( rows <= 0 ) return;
	const cudaStream_t st = cu( stream );
	k_collapse_bwd<<<rows, kThreads, 0, st>>>( X, da, norm_w, pre, inv, hidden, dX, dpre );
	if ( gnorm != nullptr ) {
		const int chunks = std::max( 1, std::min( 64, rows / 64 ) ), per_chunk = ( rows + chunks - 1 ) / chunks;
		k_collapse_bwd_gnorm<<<dim3( ( hidden + kThreads - 1 ) / kThreads, chunks ), kThreads, 0, st>>>( X, da, pre, inv, rows, hidden, per_chunk, gnorm );
	}
}

} // namespace engine::train::dsv41
