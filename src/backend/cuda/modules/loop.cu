#include "engine/modules/loop.h"
#include "engine/backend/cuda/reduce.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

namespace engine::modules {

namespace {

constexpr int kRT = 4;   // rows a skinny_mm block accumulates at once

// T[M, N] = X[M, K] @ W[K, N] (N <= 128, W row stride ldw): grid (row tiles of kRT, k splits), 256 threads laid out as (k slice) x (output column); the slices'
// partial sums meet in shared memory. X is fp16 or fp32, the accumulation fp32. With k splits the block writes its partial rows to t + split * M * N and
// skinny_reduce sums them in split order (decode-sized M would otherwise leave one block reading the whole weight)
template<typename TX>
__global__ __launch_bounds__( 256 )
void skinny_mm_kernel( const TX* __restrict__ x, const float* __restrict__ w, float* __restrict__ t, int M, int K, int N, int ldw, int np, int kchunk ) {
	extern __shared__ float part[];   // [slices][kRT][np]
	const int slices = 256 / np;
	const int n = threadIdx.x % np, ks = threadIdx.x / np;
	const int row0 = blockIdx.x * kRT;
	const int k0 = blockIdx.y * kchunk, k1 = min( K, k0 + kchunk );
	t += static_cast<size_t>( blockIdx.y ) * M * N;
	float acc[kRT] = {};
	if ( n < N ) {
		// eight weight rows in flight per thread: the loop is latency bound at decode-sized M
		constexpr int U = 8;
		for ( int k = k0 + ks; k < k1; k += slices * U ) {
			float wv[U];
			#pragma unroll
			for ( int u = 0; u < U; ++u ) {
				const int kk = k + u * slices;
				wv[u] = kk < k1 ? w[static_cast<size_t>( kk ) * ldw + n] : 0.0f;
			}
			#pragma unroll
			for ( int u = 0; u < U; ++u ) {
				const int kk = k + u * slices;
				if ( kk < k1 ) {
					#pragma unroll
					for ( int r = 0; r < kRT; ++r )
						if ( row0 + r < M ) acc[r] += static_cast<float>( x[static_cast<size_t>( row0 + r ) * K + kk] ) * wv[u];
				}
			}
		}
	}
	#pragma unroll
	for ( int r = 0; r < kRT; ++r ) part[( ks * kRT + r ) * np + n] = acc[r];
	__syncthreads();
	if ( threadIdx.x < np ) {
		#pragma unroll
		for ( int r = 0; r < kRT; ++r ) {
			float s = 0.0f;
			for ( int q = 0; q < slices; ++q ) s += part[( q * kRT + r ) * np + threadIdx.x];
			if ( threadIdx.x < N && row0 + r < M ) t[static_cast<size_t>( row0 + r ) * N + threadIdx.x] = s;
		}
	}
}

__global__ void skinny_reduce_kernel( const float* __restrict__ part, float* __restrict__ t, int count, int splits ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= count ) return;
	float s = 0.0f;
	for ( int q = 0; q < splits; ++q ) s += part[static_cast<size_t>( q ) * count + i];
	t[i] = s;
}

// scratch_part: room for Loop::kPartialRows rows of N floats (the splits' partial sums), t: M x N
template<typename TX>
void skinny_mm( const TX* x, const float* w, float* t, float* scratch_part, int M, int K, int N, int ldw, cudaStream_t stream ) {
	int np = 16;
	while ( np < N ) np <<= 1;
	const int slices = 256 / np;
	const int tiles = ( M + kRT - 1 ) / kRT;
	int splits = std::max( 1, 160 / tiles );
	splits = std::min( { splits, std::max( 1, K / 256 ), std::max( 1, Loop::kPartialRows / M ) } );
	const int kchunk = ( K + splits - 1 ) / splits;
	splits = ( K + kchunk - 1 ) / kchunk;
	const size_t smem = static_cast<size_t>( slices ) * kRT * np * sizeof( float );
	if ( splits == 1 ) {
		skinny_mm_kernel<TX><<<dim3( tiles, 1 ), 256, smem, stream>>>( x, w, t, M, K, N, ldw, np, kchunk );
		return;
	}
	skinny_mm_kernel<TX><<<dim3( tiles, splits ), 256, smem, stream>>>( x, w, scratch_part, M, K, N, ldw, np, kchunk );
	skinny_reduce_kernel<<<( M * N + 255 ) / 256, 256, 0, stream>>>( scratch_part, t, M * N, splits );
}

// y[r, o] = half( y + half( sum_j t[r, j] * b[j, o] ) ), grid (ceil(out / 256), rows)
__global__ void lora_out_kernel( const float* __restrict__ t, const float* __restrict__ b, half* __restrict__ y, int rank, int out ) {
	__shared__ float tr[128];
	const int r = blockIdx.y;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[static_cast<size_t>( r ) * rank + threadIdx.x];
	__syncthreads();
	const int o = blockIdx.x * blockDim.x + threadIdx.x;
	if ( o >= out ) return;
	float s = 0.0f;
	for ( int j = 0; j < rank; ++j ) s += tr[j] * b[static_cast<size_t>( j ) * out + o];
	half* p = y + static_cast<size_t>( r ) * out + o;
	*p = __float2half( __half2float( *p ) + __half2float( __float2half( s ) ) );
}

// cat[(r * 4 + s) * 2H ..] = [s / rms(s), a / rms(a)] for the tile's rows, and kf[r * 4 + s] = rms(a) / rms(ns), the scale of s_hat; grid (rows, 4), 256 threads
__global__ __launch_bounds__( 256 )
void entry_norm_kernel( const float* __restrict__ anchor, const float* __restrict__ sp, float* __restrict__ cat, float* __restrict__ kf, int hidden, float eps ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const float* a = anchor + ( static_cast<size_t>( r ) * 4 + s ) * hidden;
	const float* p = sp + ( static_cast<size_t>( r ) * 4 + s ) * hidden;
	float* c = cat + ( static_cast<size_t>( r ) * 4 + s ) * 2 * hidden;
	float sa = 0.0f, ss = 0.0f, sn = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { sa += a[i] * a[i]; ss += p[i] * p[i]; }
	sa = engine::math::block_sum<8>( sa );
	__syncthreads();
	ss = engine::math::block_sum<8>( ss );
	__syncthreads();
	const float ia = rsqrtf( sa / hidden + eps ), is = rsqrtf( ss / hidden + eps );
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		const float nv = p[i] * is;
		c[i] = nv;
		c[hidden + i] = a[i] * ia;
		sn += nv * nv;
	}
	sn = engine::math::block_sum<8>( sn );
	if ( threadIdx.x == 0 ) kf[static_cast<size_t>( r ) * 4 + s] = sqrtf( sa / hidden + eps ) / sqrtf( sn / hidden + eps );
}

// 64 outputs x 4 slices of the rank per block (shared-memory meeting): the dot of a row's rank vector with B's columns
__device__ __forceinline__ float rank_dot( const float* tr, const float* __restrict__ b, size_t ldb, int g, int rank, float part[4][64] ) {
	const int gl = threadIdx.x & 63, sl = threadIdx.x >> 6;
	float d = 0.0f;
	for ( int j = sl; j < rank; j += 4 ) d += tr[j] * b[static_cast<size_t>( j ) * ldb + g];
	part[sl][gl] = d;
	__syncthreads();
	return part[0][gl] + part[1][gl] + part[2][gl] + part[3][gl];
}

// out = a + gs * (ns * kf - a) + gm * delta, delta = t[row, stream] @ B; grid (rows * 4, ceil(hidden / 64)), 256 threads
__global__ __launch_bounds__( 256 )
void entry_out_kernel( const float* __restrict__ anchor, const float* __restrict__ cat, const float* __restrict__ t, const float* __restrict__ kf, const float* __restrict__ b,
	const float* __restrict__ gs, const float* __restrict__ gm, float* __restrict__ out, int hidden, int rank ) {
	__shared__ float tr[128];
	__shared__ float part[4][64];
	const size_t row = blockIdx.x;   // r * 4 + s
	const int s = static_cast<int>( row & 3 );
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[row * rank + threadIdx.x];
	__syncthreads();
	const int i = blockIdx.y * 64 + ( threadIdx.x & 63 );
	const float d = rank_dot( tr, b, hidden, i < hidden ? i : 0, rank, part );
	if ( threadIdx.x < 64 && i < hidden ) {
		const float av = anchor[row * hidden + i];
		const int gi = s * hidden + i;
		out[row * hidden + i] = av + gs[gi] * ( cat[row * 2 * hidden + i] * kf[row] - av ) + gm[gi] * d;
	}
}

// grid (rows, groups), 256 threads: the RMS match over one span of a row
__global__ __launch_bounds__( 256 )
void loop_cd_kernel( float* __restrict__ f, const float* __restrict__ ref, float omega, int span, float eps ) {
	const size_t off = static_cast<size_t>( blockIdx.x ) * gridDim.y * span + static_cast<size_t>( blockIdx.y ) * span;
	float* m = f + off;
	const float* q = ref + off;
	float sm = 0.0f, sp = 0.0f;
	for ( int i = threadIdx.x; i < span; i += blockDim.x ) {
		const float push = m[i] + omega * ( m[i] - q[i] );
		sm += m[i] * m[i];
		sp += push * push;
	}
	sm = engine::math::block_sum<8>( sm );
	__syncthreads();
	sp = engine::math::block_sum<8>( sp );
	__syncthreads();
	const float k = sqrtf( sm / span + eps ) / sqrtf( sp / span + eps );
	for ( int i = threadIdx.x; i < span; i += blockDim.x ) m[i] = ( m[i] + omega * ( m[i] - q[i] ) ) * k;
}

// Flash-Next entry: cat[r] = [ns (hc * H), na (hc * H)] with weighted per-stream norms, ra[r * hc + s] = rms(a) of the stream and kf the scale of s_hat:
// rms(a), or rms(a) / rms(ns) when s_hat is RMS matched; grid (rows, hc)
__global__ __launch_bounds__( 256 )
void entry_flat_norm_kernel( const float* __restrict__ anchor, const float* __restrict__ sp, const float* __restrict__ ws, const float* __restrict__ wa, float* __restrict__ cat,
	float* __restrict__ kf, float* __restrict__ ra, int hc, int hidden, float eps, int s_hat_rms_match ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t D = static_cast<size_t>( hc ) * hidden;
	const float* a = anchor + r * D + s * hidden;
	const float* p = sp + r * D + s * hidden;
	float* c = cat + r * 2 * D + s * hidden;
	float sa = 0.0f, ss = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { sa += a[i] * a[i]; ss += p[i] * p[i]; }
	sa = engine::math::block_sum<8>( sa );
	__syncthreads();
	ss = engine::math::block_sum<8>( ss );
	__syncthreads();
	const float ia = rsqrtf( sa / hidden + eps ), is = rsqrtf( ss / hidden + eps );
	float sn = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		const float nv = p[i] * is * ( 1.0f + ws[s * hidden + i] );
		c[i] = nv;
		c[D + i] = a[i] * ia * ( 1.0f + wa[s * hidden + i] );
		sn += nv * nv;
	}
	if ( s_hat_rms_match ) sn = engine::math::block_sum<8>( sn );
	if ( threadIdx.x == 0 ) {
		const float rms_a = sqrtf( sa / hidden + eps );
		kf[r * hc + s] = s_hat_rms_match ? rms_a / sqrtf( sn / hidden + eps ) : rms_a;
		ra[r * hc + s] = rms_a;
	}
}

// dst[r * ld + g] = sum_j t[r, j] B[j, g], g < D: a row's low-rank delta; grid (rows, ceil(D / 64)), 256 threads
__global__ __launch_bounds__( 256 )
void lowrank_delta_kernel( const float* __restrict__ t, const float* __restrict__ b, float* __restrict__ dst, size_t ld, int D, int rank ) {
	__shared__ float tr[128];
	__shared__ float part[4][64];
	const int r = blockIdx.x;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[static_cast<size_t>( r ) * rank + threadIdx.x];
	__syncthreads();
	const int g = blockIdx.y * 64 + ( threadIdx.x & 63 );
	const float d = rank_dot( tr, b, D, g < D ? g : 0, rank, part );
	if ( threadIdx.x < 64 && g < D ) dst[r * ld + g] = d;
}

// delta_rms_match entry: out = a + gs * (ns * kf - a) + gm * delta * (rms(a) / rms(delta)) per stream, delta in cat's na half; grid (rows, hc)
__global__ __launch_bounds__( 256 )
void entry_flat_apply_kernel( const float* __restrict__ anchor, const float* __restrict__ cat, const float* __restrict__ kf, const float* __restrict__ ra,
	const float* __restrict__ gs, const float* __restrict__ gm, float* __restrict__ out, int hc, int hidden, float eps ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t D = static_cast<size_t>( hc ) * hidden;
	const float* c = cat + r * 2 * D + s * hidden;
	const float* dl = c + D;
	float sd = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) sd += dl[i] * dl[i];
	sd = engine::math::block_sum<8>( sd );
	const float k = ra[r * hc + s] / sqrtf( sd / hidden + eps ), ks = kf[r * hc + s];
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		const size_t g = static_cast<size_t>( s ) * hidden + i;
		const float av = anchor[r * D + g];
		out[r * D + g] = av + gs[g] * ( c[i] * ks - av ) + gm[g] * dl[i] * k;
	}
}

// out = a + gs * (ns * rms(a) - a) + gm * delta, delta[g] = sum_j t[r, j] B[j, g]; grid (rows, ceil(hc * hidden / 64)), 256 threads
__global__ __launch_bounds__( 256 )
void entry_flat_out_kernel( const float* __restrict__ anchor, const float* __restrict__ cat, const float* __restrict__ t, const float* __restrict__ kf, const float* __restrict__ b,
	const float* __restrict__ gs, const float* __restrict__ gm, float* __restrict__ out, int hc, int hidden, int rank ) {
	__shared__ float tr[128];
	__shared__ float part[4][64];
	const int r = blockIdx.x;
	const size_t D = static_cast<size_t>( hc ) * hidden;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[static_cast<size_t>( r ) * rank + threadIdx.x];
	__syncthreads();
	const int g = blockIdx.y * 64 + ( threadIdx.x & 63 );
	const float d = rank_dot( tr, b, D, g < static_cast<int>( D ) ? g : 0, rank, part );
	if ( threadIdx.x < 64 && g < static_cast<int>( D ) ) {
		const float av = anchor[r * D + g];
		out[r * D + g] = av + gs[g] * ( cat[r * 2 * D + g] * kf[r * hc + g / hidden] - av ) + gm[g] * d;
	}
}

// u[r] = weighted per-stream norm of m[r]; grid (rows, hc)
__global__ __launch_bounds__( 256 )
void mixer_norm_kernel( const float* __restrict__ m, const float* __restrict__ w, float* __restrict__ u, int hc, int hidden, float eps ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t D = static_cast<size_t>( hc ) * hidden;
	const float* x = m + r * D + s * hidden;
	float* o = u + r * D + s * hidden;
	float ss = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) ss += x[i] * x[i];
	ss = engine::math::block_sum<8>( ss );
	const float inv = rsqrtf( ss / hidden + eps );
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) o[i] = x[i] * inv * ( 1.0f + w[s * hidden + i] );
}

// delta_rms_match mixer, in place: x = opk * x + gamma * delta * (rms(x) / rms(delta)) per stream, delta [rows, D]; grid (rows, hc)
__global__ __launch_bounds__( 256 )
void mixer_apply_kernel( float* __restrict__ x, const float* __restrict__ delta, const float* __restrict__ gamma, const float* __restrict__ opk, int hc, int hidden, float eps ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t D = static_cast<size_t>( hc ) * hidden, off = r * D + static_cast<size_t>( s ) * hidden;
	float* xs = x + off;
	const float* dl = delta + off;
	float sx = 0.0f, sd = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { sx += xs[i] * xs[i]; sd += dl[i] * dl[i]; }
	sx = engine::math::block_sum<8>( sx );
	__syncthreads();
	sd = engine::math::block_sum<8>( sd );
	const float k = sqrtf( sx / hidden + eps ) / sqrtf( sd / hidden + eps );
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		const int g = s * hidden + i;
		xs[i] = opk[g] * xs[i] + gamma[g] * dl[i] * k;
	}
}

// x = opk * x + gamma * delta, in place; grid (rows, ceil(D / 64)), 256 threads = 64 outputs x 4 slices of the rank (about 160 blocks per decode row, the
// weight read coalesced over 64 floats a row); the slices meet in shared memory
__global__ __launch_bounds__( 256 )
void mixer_out_kernel( float* __restrict__ x, const float* __restrict__ t, const float* __restrict__ b, const float* __restrict__ gamma, const float* __restrict__ opk, int D, int rank ) {
	__shared__ float tr[128];
	__shared__ float part[4][64];
	const int r = blockIdx.x;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[static_cast<size_t>( r ) * rank + threadIdx.x];
	__syncthreads();
	const int gl = threadIdx.x & 63, sl = threadIdx.x >> 6;
	const int g = blockIdx.y * 64 + gl;
	float d = 0.0f;
	if ( g < D )
		for ( int j = sl; j < rank; j += 4 ) d += tr[j] * b[static_cast<size_t>( j ) * D + g];
	part[sl][gl] = d;
	__syncthreads();
	if ( sl == 0 && g < D ) {
		const float dd = part[0][gl] + part[1][gl] + part[2][gl] + part[3][gl];
		float* p = x + static_cast<size_t>( r ) * D + g;
		*p = opk[g] * *p + gamma[g] * dd;
	}
}

} // namespace

void Loop::lora_add( const half* x, const float* a, const float* b, half* y, float* scratch, int rows, int in, int rank, int out, cudaStream_t stream ) {
	skinny_mm<half>( x, a, scratch, scratch + static_cast<size_t>( rows ) * rank, rows, in, rank, rank, stream );
	lora_out_kernel<<<dim3( ( out + 255 ) / 256, rows ), 256, 0, stream>>>( scratch, b, y, rank, out );
}

void Loop::entry( const float* anchor, const float* s_prev, float* out, const float* a, const float* b, const float* gs_tanh, const float* gm, float* scratch, int rows, int hidden,
	int rank, float eps, cudaStream_t stream ) {
	float* cat = scratch;
	float* kf = scratch + static_cast<size_t>( kEntryTile ) * 4 * 2 * hidden;
	float* t = kf + static_cast<size_t>( kEntryTile ) * 4;
	for ( int r0 = 0; r0 < rows; r0 += kEntryTile ) {
		const int n = std::min( kEntryTile, rows - r0 );
		const size_t off = static_cast<size_t>( r0 ) * 4 * hidden;
		entry_norm_kernel<<<dim3( n, 4 ), 256, 0, stream>>>( anchor + off, s_prev + off, cat, kf, hidden, eps );
		skinny_mm<float>( cat, a, t, t + static_cast<size_t>( n ) * 4 * rank, n * 4, 2 * hidden, rank, rank, stream );
		entry_out_kernel<<<dim3( n * 4, ( hidden + 63 ) / 64 ), 256, 0, stream>>>( anchor + off, cat, t, kf, b, gs_tanh, gm, out + off, hidden, rank );
	}
}

void Loop::entry_flat( const float* anchor, const float* s_prev, float* out, const float* norm_s, const float* norm_a, const float* a, const float* b, const float* gs_tanh, const float* gm,
	float* scratch, int rows, int hc, int hidden, int rank, float eps, bool s_hat_rms_match, bool delta_rms_match, cudaStream_t stream ) {
	const size_t D = static_cast<size_t>( hc ) * hidden;
	float* cat = scratch;
	float* kf = scratch + static_cast<size_t>( kEntryTile ) * 2 * D;
	float* ra = kf + static_cast<size_t>( kEntryTile ) * hc;
	float* t = ra + static_cast<size_t>( kEntryTile ) * hc;
	const unsigned cols = static_cast<unsigned>( ( D + 63 ) / 64 );
	for ( int r0 = 0; r0 < rows; r0 += kEntryTile ) {
		const int n = std::min( kEntryTile, rows - r0 );
		entry_flat_norm_kernel<<<dim3( n, hc ), 256, 0, stream>>>( anchor + r0 * D, s_prev + r0 * D, norm_s, norm_a, cat, kf, ra, hc, hidden, eps, s_hat_rms_match ? 1 : 0 );
		skinny_mm<float>( cat, a, t, t + static_cast<size_t>( n ) * rank, n, static_cast<int>( 2 * D ), rank, rank, stream );
		if ( !delta_rms_match ) {
			entry_flat_out_kernel<<<dim3( n, cols ), 256, 0, stream>>>( anchor + r0 * D, cat, t, kf, b, gs_tanh, gm, out + r0 * D, hc, hidden, rank );
			continue;
		}
		// the delta goes where na was (skinny_mm has read it), then one block a stream matches its RMS
		lowrank_delta_kernel<<<dim3( n, cols ), 256, 0, stream>>>( t, b, cat + D, 2 * D, static_cast<int>( D ), rank );
		entry_flat_apply_kernel<<<dim3( n, hc ), 256, 0, stream>>>( anchor + r0 * D, cat, kf, ra, gs_tanh, gm, out + r0 * D, hc, hidden, eps );
	}
}

void Loop::mixer( float* x, const float* m_src, const float* norm, const float* a, const float* b, const float* gamma, const float* one_plus_dkappa, float* scratch, int rows, int hc,
	int hidden, int rank, float eps, bool delta_rms_match, cudaStream_t stream ) {
	const size_t D = static_cast<size_t>( hc ) * hidden;
	float* u = scratch;
	float* t = scratch + static_cast<size_t>( kEntryTile ) * D;
	const unsigned cols = static_cast<unsigned>( ( D + 63 ) / 64 );
	for ( int r0 = 0; r0 < rows; r0 += kEntryTile ) {
		const int n = std::min( kEntryTile, rows - r0 );
		mixer_norm_kernel<<<dim3( n, hc ), 256, 0, stream>>>( m_src + r0 * D, norm, u, hc, hidden, eps );
		skinny_mm<float>( u, a, t, t + static_cast<size_t>( n ) * rank, n, static_cast<int>( D ), rank, rank, stream );
		if ( !delta_rms_match ) {
			mixer_out_kernel<<<dim3( n, cols ), 256, 0, stream>>>( x + r0 * D, t, b, gamma, one_plus_dkappa, static_cast<int>( D ), rank );
			continue;
		}
		lowrank_delta_kernel<<<dim3( n, cols ), 256, 0, stream>>>( t, b, u, D, static_cast<int>( D ), rank );   // u is free once skinny_mm read it
		mixer_apply_kernel<<<dim3( n, hc ), 256, 0, stream>>>( x + r0 * D, u, gamma, one_plus_dkappa, hc, hidden, eps );
	}
}

void Loop::loop_cd( float* f, const float* ref, float omega, int rows, int span, int groups, float eps, cudaStream_t stream ) {
	loop_cd_kernel<<<dim3( rows, groups ), 256, 0, stream>>>( f, ref, omega, span, eps );
}

} // namespace engine::modules
