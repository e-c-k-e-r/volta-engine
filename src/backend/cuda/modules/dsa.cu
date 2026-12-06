#include "engine/modules/dsa.h"
#include "engine/core/log.h"
#include "engine/backend/cuda/reduce.cuh"
#include "trellis_context.h"
#include "engine/modules/gemm.h"
#include <cmath>
#include <mma.h>

namespace engine::modules {

namespace wmma = nvcuda::wmma;

namespace {

constexpr int D = DSA::DIM;
constexpr int H = DSA::HEADS;
constexpr int P = DSA::POOL;

// out[r][j] = sum_k w[j][k] x[r][k]: one warp per output, all rows, 128-bit weight loads (rows <= 16)
__global__ __launch_bounds__( 256 )
void project_small_kernel( const half* __restrict__ w, const half* __restrict__ x, half* __restrict__ out, int rows, int n, int k ) {
	const int j = blockIdx.x * 8 + ( threadIdx.x >> 5 );
	const int lane = threadIdx.x & 31;
	if ( j >= n ) return;
	float acc[16];
	#pragma unroll
	for ( int r = 0; r < 16; ++r ) acc[r] = 0.0f;
	for ( int c = lane * 8; c < k; c += 256 ) {
		const uint4 wr = *reinterpret_cast<const uint4*>( w + static_cast<size_t>( j ) * k + c );
		const half2* w2 = reinterpret_cast<const half2*>( &wr );
		float wf[8];
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			const float2 f = __half22float2( w2[i] );
			wf[2 * i] = f.x;
			wf[2 * i + 1] = f.y;
		}
		#pragma unroll
		for ( int r = 0; r < 16; ++r ) {
			if ( r >= rows ) break;
			const uint4 xr = *reinterpret_cast<const uint4*>( x + static_cast<size_t>( r ) * k + c );
			const half2* x2 = reinterpret_cast<const half2*>( &xr );
			#pragma unroll
			for ( int i = 0; i < 4; ++i ) {
				const float2 f = __half22float2( x2[i] );
				acc[r] = fmaf( wf[2 * i], f.x, acc[r] );
				acc[r] = fmaf( wf[2 * i + 1], f.y, acc[r] );
			}
		}
	}
	#pragma unroll
	for ( int r = 0; r < 16; ++r ) {
		if ( r >= rows ) break;
		float v = acc[r];
		v = engine::math::warp_sum( v );
		if ( lane == 0 ) out[static_cast<size_t>( r ) * n + j] = __float2half_rn( v );
	}
}

// One block per row, 128 threads (one per key dimension)
__global__ __launch_bounds__( 128 )
void prep_kernel( const half* __restrict__ proj, const half* __restrict__ ln_w, const half* __restrict__ ln_b, half* __restrict__ plane,
	half* __restrict__ w_out, int layer, int max_seq, const pod::BatchRows* __restrict__ rows, size_t plane_slot_stride ) {
	__shared__ float red[8];
	const int r = blockIdx.x, d = threadIdx.x;
	const half* pr = proj + static_cast<size_t>( r ) * DSA::PROJ;
	const float kv = __half2float( pr[d] );
	// mean and variance over the 128 key dimensions (two-pass, fp32)
	float s = kv;
	s = engine::math::warp_sum( s );
	if ( ( d & 31 ) == 0 ) red[d >> 5] = s;
	__syncthreads();
	const float mean = ( red[0] + red[1] + red[2] + red[3] ) * ( 1.0f / D );
	__syncthreads();
	const float dv = kv - mean;
	float v = dv * dv;
	v = engine::math::warp_sum( v );
	if ( ( d & 31 ) == 0 ) red[4 + ( d >> 5 )] = v;
	__syncthreads();
	const float var = ( red[4] + red[5] + red[6] + red[7] ) * ( 1.0f / D );
	const float kn = dv * rsqrtf( var + 1e-6f ) * __half2float( ln_w[d] ) + __half2float( ln_b[d] );
	const int pos = rows->pos[r];
	half* dst = plane + static_cast<size_t>( rows->slot[r] ) * plane_slot_stride + ( static_cast<size_t>( layer ) * DSA::PLANE_CAP + ( pos & ( DSA::PLANE_CAP - 1 ) ) ) * DSA::PLANE;
	dst[d] = __float2half_rn( kn );
	dst[D + d] = pr[DSA::DIM + H + d];
	if ( d < H ) w_out[static_cast<size_t>( r ) * H + d] = pr[DSA::DIM + d];
}

// kv_shard: token index of (slot, pos) in the arrays of the rank that holds its page
__device__ __forceinline__ size_t shard_token( const pod::KVPages& pg, int slot, int pos ) {
	return ( static_cast<size_t>( pg.shard_table[static_cast<size_t>( slot ) * pg.per_slot + ( pos >> pg.shift )] ) << pg.shift ) + ( pos & ( ( 1 << pg.shift ) - 1 ) );
}

// One block per row, 128 threads; only the row that completes a pool does work
__global__ __launch_bounds__( 128 )
void pool_kernel( const half* __restrict__ plane, half* __restrict__ pool_plane, const half* __restrict__ ape, int layer, int max_seq,
	const pod::BatchRows* __restrict__ rows, size_t plane_slot_stride, size_t pool_slot_stride, pod::KVPages pg ) {
	const int r = blockIdx.x, d = threadIdx.x;
	const int pos = rows->pos[r];
	if ( ( pos & ( P - 1 ) ) != P - 1 ) return;
	const int slot = rows->slot[r];
	// kv_shard: the pool belongs to the rank that holds its page
	if ( pg.ranks > 0 && ( ( pos - ( P - 1 ) ) >> pg.shift ) % pg.ranks != pg.rank ) return;
	const half* base = plane + static_cast<size_t>( slot ) * plane_slot_stride + static_cast<size_t>( layer ) * DSA::PLANE_CAP * DSA::PLANE;
	float k[P], g[P];
	float mx = -1e30f;
	#pragma unroll
	for ( int j = 0; j < P; ++j ) {
		const half* src = base + static_cast<size_t>( ( pos - ( P - 1 ) + j ) & ( DSA::PLANE_CAP - 1 ) ) * DSA::PLANE;
		k[j] = __half2float( src[d] );
		g[j] = __half2float( src[D + d] ) + __half2float( ape[j * D + d] );
		mx = fmaxf( mx, g[j] );
	}
	float sum = 0.0f, acc = 0.0f;
	#pragma unroll
	for ( int j = 0; j < P; ++j ) {
		const float e = __expf( g[j] - mx );
		sum += e;
		acc += e * k[j];
	}
	// The pooled key of tokens [pool * P, pool * P + P): the page holding them is that of the pool's first token
	const size_t at = pg.ranks > 0 ? static_cast<size_t>( layer ) * ( pg.shard_pool_tokens / P ) + shard_token( pg, slot, pos - ( P - 1 ) ) / P
	                : pg.table ? static_cast<size_t>( layer ) * ( pg.pool_tokens / P ) + pg.token( slot, pos - ( P - 1 ) ) / P
	                           : static_cast<size_t>( layer ) * ( max_seq / P ) + pos / P;
	pool_plane[( pg.table ? 0 : static_cast<size_t>( slot ) * pool_slot_stride ) + at * D + d] = __float2half_rn( acc / sum );
}

// Block = (row, tile of 128 pools), 4 warps of 2 column tiles of 16 pools. logits[h][p] = q[h] . key[p] is a 32 x 128 x 16 GEMM per
// column tile on wmma m16n16k16 (fp16 operands, fp32 accumulate: products are exact as in the scalar form), then ReLU, head weight and
// head sum from shared memory
__global__ __launch_bounds__( 128 )
void score_kernel( const half* __restrict__ q_idx, const half* __restrict__ w, const half* __restrict__ pool_plane, half* __restrict__ scores,
	int score_stride, int layer, int max_seq, const pod::BatchRows* __restrict__ rows, size_t pool_slot_stride, pod::KVPages pg ) {
	__shared__ __align__( 32 ) half sq[H * D];
	__shared__ __align__( 32 ) float sl[4][H * 16];
	__shared__ float sw[H];
	const int r = blockIdx.x;
	const int pos = rows->pos[r];
	const int bound = ( pos + 1 ) / P;
	// kv_shard: block y scores page y * ranks + rank (a tile of 128 pools is one page) into the rank's columns [y * 128, y * 128 + 128)
	const int tile = pg.ranks > 0 ? static_cast<int>( blockIdx.y ) * pg.ranks + pg.rank : static_cast<int>( blockIdx.y );
	if ( bound <= DSA::SEL_POOLS || tile * 128 >= bound ) return; // dense row, or tile past the visible pools
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	for ( int i = threadIdx.x; i < H * D / 8; i += 128 ) reinterpret_cast<uint4*>( sq )[i] = reinterpret_cast<const uint4*>( q_idx + static_cast<size_t>( r ) * H * D )[i];
	if ( threadIdx.x < H ) sw[threadIdx.x] = __half2float( w[static_cast<size_t>( r ) * H + threadIdx.x] );
	__syncthreads();
	const int slot = rows->slot[r];
	const half* keys = pg.ranks > 0 ? pool_plane + static_cast<size_t>( layer ) * ( pg.shard_pool_tokens / P ) * D
	                 : pg.table ? pool_plane + static_cast<size_t>( layer ) * ( pg.pool_tokens / P ) * D
	                            : pool_plane + static_cast<size_t>( slot ) * pool_slot_stride + static_cast<size_t>( layer ) * ( max_seq / P ) * D;
	const int col0 = pg.ranks > 0 ? static_cast<int>( blockIdx.y ) * 128 - tile * 128 : 0;   // score column of pool p: col0 + p
	for ( int c = 0; c < 2; ++c ) {
		const int p0 = tile * 128 + ( warp * 2 + c ) * 16;
		if ( p0 >= bound ) break;
		// A 16-pool tile is 64 tokens, inside one page
		const half* kt = keys + ( pg.ranks > 0 ? shard_token( pg, slot, p0 * P ) / P : pg.table ? pg.token( slot, p0 * P ) / P : static_cast<size_t>( p0 ) ) * D;
		wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
		wmma::fill_fragment( acc0, 0.0f );
		wmma::fill_fragment( acc1, 0.0f );
		#pragma unroll
		for ( int k = 0; k < D; k += 16 ) {
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
			wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
			wmma::load_matrix_sync( fb, kt + k, D );
			wmma::load_matrix_sync( fa, sq + k, D );
			wmma::mma_sync( acc0, fa, fb, acc0 );
			wmma::load_matrix_sync( fa, sq + 16 * D + k, D );
			wmma::mma_sync( acc1, fa, fb, acc1 );
		}
		wmma::store_matrix_sync( sl[warp], acc0, 16, wmma::mem_row_major );
		wmma::store_matrix_sync( sl[warp] + 16 * 16, acc1, 16, wmma::mem_row_major );
		__syncwarp();
		const int pl = lane & 15, h0 = ( lane >> 4 ) * 16;
		float acc = 0.0f;
		#pragma unroll
		for ( int h = 0; h < 16; ++h ) acc = fmaf( fmaxf( sl[warp][( h0 + h ) * 16 + pl], 0.0f ), sw[h0 + h], acc );
		acc += __shfl_xor_sync( 0xffffffffu, acc, 16 );
		if ( lane < 16 && p0 + pl < bound ) scores[static_cast<size_t>( r ) * score_stride + col0 + p0 + pl] = __float2half_rn( acc * rsqrtf( static_cast<float>( D * H ) ) );
		__syncwarp();
	}
}

// score_kernel for G = 4 rows a block: a key tile read once serves the 4 rows (score_kernel reads every key once per row), each row's two head
// fragments through the same m16n16k16 MMAs in the same k order and the same epilogue, so every score is bit-identical to score_kernel's.
// Grid (row groups, tiles); rows of a group from different slots (joint verify blocks) take one pass per slot
__global__ __launch_bounds__( 128 )
void score_rows_kernel( const half* __restrict__ q_idx, const half* __restrict__ w, const half* __restrict__ pool_plane, half* __restrict__ scores,
	int score_stride, int layer, int max_seq, const pod::BatchRows* __restrict__ rows, int nrows, size_t pool_slot_stride, pod::KVPages pg ) {
	constexpr int G = 4;
	__shared__ __align__( 32 ) half sq[G * H * D];   // 32 KB
	__shared__ __align__( 32 ) float sl[4][H * 16];
	__shared__ float sw[G][H];
	__shared__ int s_bound[G], s_slot[G];
	const int r0 = blockIdx.x * G;
	const int tile = pg.ranks > 0 ? static_cast<int>( blockIdx.y ) * pg.ranks + pg.rank : static_cast<int>( blockIdx.y );
	if ( threadIdx.x < G ) {
		const int r = r0 + threadIdx.x;
		const int bound = r < nrows ? ( rows->pos[r] + 1 ) / P : 0;
		s_bound[threadIdx.x] = bound > DSA::SEL_POOLS && tile * 128 < bound ? bound : 0;   // 0: nothing to score here
		s_slot[threadIdx.x] = r < nrows ? rows->slot[r] : -1;
	}
	__syncthreads();
	if ( s_bound[0] == 0 && s_bound[1] == 0 && s_bound[2] == 0 && s_bound[3] == 0 ) return;
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	for ( int i = threadIdx.x; i < G * H * D / 8; i += 128 ) {
		const int rr = i / ( H * D / 8 );
		uint4 v = make_uint4( 0u, 0u, 0u, 0u );
		if ( s_bound[rr] > 0 ) v = reinterpret_cast<const uint4*>( q_idx + static_cast<size_t>( r0 ) * H * D )[i];
		reinterpret_cast<uint4*>( sq )[i] = v;
	}
	for ( int i = threadIdx.x; i < G * H; i += 128 ) {
		const int rr = i / H;
		sw[rr][i % H] = s_bound[rr] > 0 ? __half2float( w[static_cast<size_t>( r0 + rr ) * H + i % H] ) : 0.0f;
	}
	__syncthreads();
	const int col0 = pg.ranks > 0 ? static_cast<int>( blockIdx.y ) * 128 - tile * 128 : 0;   // score column of pool p: col0 + p
	for ( int si = 0; si < G; ++si ) {
		if ( s_bound[si] == 0 ) continue;
		const int slot = s_slot[si];
		bool first = true;   // one pass per distinct slot among the group's rows
		for ( int sj = 0; sj < si; ++sj ) first = first && !( s_bound[sj] > 0 && s_slot[sj] == slot );
		if ( !first ) continue;
		int bmax = 0;
		for ( int rr = 0; rr < G; ++rr ) if ( s_bound[rr] > 0 && s_slot[rr] == slot ) bmax = max( bmax, s_bound[rr] );
		const half* keys = pg.ranks > 0 ? pool_plane + static_cast<size_t>( layer ) * ( pg.shard_pool_tokens / P ) * D
		                 : pg.table ? pool_plane + static_cast<size_t>( layer ) * ( pg.pool_tokens / P ) * D
		                            : pool_plane + static_cast<size_t>( slot ) * pool_slot_stride + static_cast<size_t>( layer ) * ( max_seq / P ) * D;
		for ( int c = 0; c < 2; ++c ) {
			const int p0 = tile * 128 + ( warp * 2 + c ) * 16;
			if ( p0 >= bmax ) break;
			const half* kt = keys + ( pg.ranks > 0 ? shard_token( pg, slot, p0 * P ) / P : pg.table ? pg.token( slot, p0 * P ) / P : static_cast<size_t>( p0 ) ) * D;
			wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[G][2];
			#pragma unroll
			for ( int rr = 0; rr < G; ++rr ) { wmma::fill_fragment( acc[rr][0], 0.0f ); wmma::fill_fragment( acc[rr][1], 0.0f ); }
			#pragma unroll
			for ( int k = 0; k < D; k += 16 ) {
				wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
				wmma::load_matrix_sync( fb, kt + k, D );
				#pragma unroll
				for ( int rr = 0; rr < G; ++rr ) {
					wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
					wmma::load_matrix_sync( fa, sq + rr * H * D + k, D );
					wmma::mma_sync( acc[rr][0], fa, fb, acc[rr][0] );
					wmma::load_matrix_sync( fa, sq + rr * H * D + 16 * D + k, D );
					wmma::mma_sync( acc[rr][1], fa, fb, acc[rr][1] );
				}
			}
			#pragma unroll
			for ( int rr = 0; rr < G; ++rr ) {
				wmma::store_matrix_sync( sl[warp], acc[rr][0], 16, wmma::mem_row_major );
				wmma::store_matrix_sync( sl[warp] + 16 * 16, acc[rr][1], 16, wmma::mem_row_major );
				__syncwarp();
				const int pl = lane & 15, h0 = ( lane >> 4 ) * 16;
				float a = 0.0f;
				#pragma unroll
				for ( int h = 0; h < 16; ++h ) a = fmaf( fmaxf( sl[warp][( h0 + h ) * 16 + pl], 0.0f ), sw[rr][h0 + h], a );
				a += __shfl_xor_sync( 0xffffffffu, a, 16 );
				if ( lane < 16 && s_bound[rr] > 0 && s_slot[rr] == slot && p0 + pl < s_bound[rr] )
					scores[static_cast<size_t>( r0 + rr ) * score_stride + col0 + p0 + pl] = __float2half_rn( a * rsqrtf( static_cast<float>( D * H ) ) );
				__syncwarp();
			}
		}
	}
}

__device__ __forceinline__ unsigned score_key( half s ) {
	const unsigned b = __half_as_ushort( s );
	return ( b & 0x8000u ) ? ( ~b & 0xFFFFu ) : ( b | 0x8000u );
}

// Block of 1024 threads: radix select of the K best of n entries by key (two 8-bit passes), ties at the threshold taken in entry order.
// get( i ) gives entry i's (key, id). s_sel[0 .. K): the ids, strictly better entries first, then the ties, each in entry order; s_key
// (when set) their keys. n > K
// The largest bin b >= 1 whose count, added to the counts of the bins above it, reaches need (else b = 0), and the count above it: warp 0,
// eight bins a lane from the top (the serial scan's result)
__device__ __forceinline__ void hist_cut( const int* hist, int need, int* s_b, int* s_above ) {
	const int lane = threadIdx.x & 31;
	int c[8], sum = 0;
	#pragma unroll
	for ( int j = 0; j < 8; ++j ) { c[j] = hist[255 - lane * 8 - j]; sum += c[j]; }
	int above = sum;   // exclusive prefix over the lanes before (higher bins)
	#pragma unroll
	for ( int o = 1; o < 32; o <<= 1 ) {
		const int v = __shfl_up_sync( 0xffffffffu, above, o );
		if ( lane >= o ) above += v;
	}
	above -= sum;
	int hit = -1, hit_above = 0, cum = above;
	#pragma unroll
	for ( int j = 0; j < 8; ++j ) {
		const int b = 255 - lane * 8 - j;
		if ( hit < 0 && b > 0 && cum + c[j] >= need ) { hit = b; hit_above = cum; }
		cum += c[j];
	}
	const unsigned any = __ballot_sync( 0xffffffffu, hit >= 0 );
	if ( any == 0u ) {
		if ( lane == 31 ) { *s_b = 0; *s_above = cum - c[7]; }   // every bin from 255 down to 1
	}
	else if ( lane == __ffs( any ) - 1 ) { *s_b = hit; *s_above = hit_above; }
}

// Block of 1024 threads: radix select of the K best of n entries by key (two 8-bit passes), ties at the threshold taken in entry order.
// get( i ) gives entry i's (key, id). s_sel[0 .. K): the ids, strictly better entries first, then the ties, each in entry order; s_key
// (when set) their keys. n > K. The histograms add one atomic per distinct bin of a warp (scores cluster in a few bins), the cuts are a warp
// scan, and the compaction carries its running counts in registers
template <typename Get>
__device__ void select_top( int n, int K, Get get, int* s_sel, unsigned short* s_key ) {
	__shared__ int hist[256];
	__shared__ int s_b1, s_above1, s_b2, s_above2, s_wsum[2][32];
	const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
	if ( t < 256 ) hist[t] = 0;
	__syncthreads();
	for ( int i = t; i < n; i += 1024 ) {
		const unsigned b = get( i ).x >> 8;
		const unsigned peers = __match_any_sync( __activemask(), b );
		if ( lane == __ffs( peers ) - 1 ) atomicAdd( &hist[b], __popc( peers ) );
	}
	__syncthreads();
	if ( warp == 0 ) hist_cut( hist, K, &s_b1, &s_above1 );
	__syncthreads();
	const unsigned b1 = static_cast<unsigned>( s_b1 );
	const int above1 = s_above1;
	__syncthreads();
	if ( t < 256 ) hist[t] = 0;
	__syncthreads();
	for ( int i = t; i < n; i += 1024 ) {
		const unsigned key = get( i ).x;
		const bool in = ( key >> 8 ) == b1;
		const unsigned m_in = __ballot_sync( __activemask(), in );
		if ( in ) {
			const unsigned peers = __match_any_sync( m_in, key & 255u );
			if ( lane == __ffs( peers ) - 1 ) atomicAdd( &hist[key & 255u], __popc( peers ) );
		}
	}
	__syncthreads();
	const int rem = K - above1;
	if ( warp == 0 ) hist_cut( hist, rem, &s_b2, &s_above2 );
	__syncthreads();
	const unsigned thr = ( b1 << 8 ) | static_cast<unsigned>( s_b2 );
	const int need_eq = rem - s_above2;   // entries tied at the threshold that still fit
	const int total_gt = K - need_eq;
	// Compaction in entry order: strictly better entries first-come into [0, total_gt), ties into [total_gt, K). A warp's count of each is
	// packed as gt | eq << 16 (at most 1024 a pass)
	int carry_gt = 0, carry_eq = 0;
	for ( int base = 0, pass = 0; base < n; base += 1024, pass ^= 1 ) {
		const int i = base + t;
		uint2 e = make_uint2( 0u, 0u );
		if ( i < n ) e = get( i );
		const unsigned key = e.x;
		const bool gt = i < n && key > thr, eq = i < n && key == thr;
		const unsigned lane_mask = ( 1u << lane ) - 1u;
		const unsigned bg = __ballot_sync( 0xffffffff, gt ), be = __ballot_sync( 0xffffffff, eq );
		if ( lane == 0 ) s_wsum[pass][warp] = __popc( bg ) | ( __popc( be ) << 16 );
		__syncthreads();
		const int w = s_wsum[pass][lane];
		int before = lane < warp ? w : 0, all = w;
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) {
			before += __shfl_xor_sync( 0xffffffffu, before, o );
			all += __shfl_xor_sync( 0xffffffffu, all, o );
		}
		const int pos_gt = carry_gt + ( before & 0xFFFF ) + __popc( bg & lane_mask );
		const int pos_eq = carry_eq + ( before >> 16 ) + __popc( be & lane_mask );
		if ( gt && pos_gt < total_gt ) {
			s_sel[pos_gt] = static_cast<int>( e.y );
			if ( s_key ) s_key[pos_gt] = static_cast<unsigned short>( key );
		}
		if ( eq && pos_eq < need_eq ) {
			s_sel[total_gt + pos_eq] = static_cast<int>( e.y );
			if ( s_key ) s_key[total_gt + pos_eq] = static_cast<unsigned short>( key );
		}
		carry_gt += all & 0xFFFF;
		carry_eq += all >> 16;
		if ( carry_gt >= total_gt && carry_eq >= need_eq ) break;   // every slot filled (the same for every thread)
	}
}

// Row r's list: the selected pools' tokens, then the raw tail of its incomplete pool
__device__ void expand_selection( int r, int vis, const int* s_sel, int* __restrict__ idx, int* __restrict__ nkeys ) {
	const int t = threadIdx.x, K = DSA::SEL_POOLS;
	int* out = idx + static_cast<size_t>( r ) * DSA::KPAD;
	for ( int i = t; i < K * P; i += 1024 ) out[i] = s_sel[i / P] * P + ( i % P );
	const int tail = vis % P;
	if ( t < P - 1 && t < tail ) out[K * P + t] = vis - tail + t;
	if ( t == 0 ) nkeys[r] = K * P + tail;
}

// Block per row: the SEL_POOLS best pools by fp16 score, ties at the threshold taken in pool order, expanded to token indices and the raw tail
__global__ __launch_bounds__( 1024 )
void select_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ idx, int* __restrict__ nkeys,
	const pod::BatchRows* __restrict__ rows ) {
	__shared__ int s_sel[DSA::SEL_POOLS];
	const int r = blockIdx.x;
	const int vis = rows->pos[r] + 1;
	const int bound = vis / P;
	if ( bound <= DSA::SEL_POOLS ) {
		if ( threadIdx.x == 0 ) nkeys[r] = -1;
		return;
	}
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	select_top( bound, DSA::SEL_POOLS, [&]( int p ) { return make_uint2( score_key( sc[p] ), static_cast<unsigned>( p ) ); }, s_sel, nullptr );
	__syncthreads();
	expand_selection( r, vis, s_sel, idx, nkeys );
}

// kv_shard, block per row: the rank's own pools (pages rank, rank + ranks, ..., at columns (page / ranks) * 128 + pool in page), its best
// SEL_POOLS of them by (score, lowest pool) as candidates, or all of them when it has no more
__global__ __launch_bounds__( 1024 )
void select_local_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ cand_id, unsigned short* __restrict__ cand_key,
	int* __restrict__ cand_n, const pod::BatchRows* __restrict__ rows, int ranks, int rank ) {
	__shared__ int s_sel[DSA::SEL_POOLS];
	__shared__ unsigned short s_key[DSA::SEL_POOLS];
	const int r = blockIdx.x, t = threadIdx.x, K = DSA::SEL_POOLS;
	const int bound = ( rows->pos[r] + 1 ) / P;
	if ( bound <= K ) {
		if ( t == 0 ) cand_n[r] = -1;
		return;
	}
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	// The rank's pools below bound: its whole pages, then the page bound falls in when it is the rank's
	const int full = bound / 128, rem = bound % 128;
	const int n = ( full > rank ? ( full - rank + ranks - 1 ) / ranks : 0 ) * 128 + ( rem > 0 && full % ranks == rank ? rem : 0 );
	auto get = [&]( int c ) { return make_uint2( score_key( sc[c] ), static_cast<unsigned>( ( ( c >> 7 ) * ranks + rank ) * 128 + ( c & 127 ) ) ); };
	int* out_id = cand_id + static_cast<size_t>( r ) * K;
	unsigned short* out_key = cand_key + static_cast<size_t>( r ) * K;
	if ( n <= K ) {
		for ( int c = t; c < n; c += 1024 ) {
			const uint2 e = get( c );
			out_id[c] = static_cast<int>( e.y );
			out_key[c] = static_cast<unsigned short>( e.x );
		}
		if ( t == 0 ) cand_n[r] = n;
		return;
	}
	select_top( n, K, get, s_sel, s_key );
	__syncthreads();
	for ( int i = t; i < K; i += 1024 ) {
		out_id[i] = s_sel[i];
		out_key[i] = s_key[i];
	}
	if ( t == 0 ) cand_n[r] = K;
}

// kv_shard, block per row: every rank's candidates (they hold the best SEL_POOLS of all the pools: each of those is among its own rank's
// best by the same order), sorted by pool, then the selection select_kernel makes over all the pools, in its order
__global__ __launch_bounds__( 1024 )
void select_merge_kernel( void* const* __restrict__ cand_ptrs, int ranks, int* __restrict__ idx, int* __restrict__ nkeys,
	const pod::BatchRows* __restrict__ rows ) {
	constexpr int CAP = ENGINE_NUM_GPUS * DSA::SEL_POOLS;
	__shared__ int s_id[CAP];
	__shared__ unsigned short s_k[CAP];
	__shared__ int s_sel[DSA::SEL_POOLS];
	__shared__ int s_off[ENGINE_NUM_GPUS + 1];
	const int r = blockIdx.x, t = threadIdx.x, K = DSA::SEL_POOLS;
	const int vis = rows->pos[r] + 1;
	if ( vis / P <= K ) {
		if ( t == 0 ) nkeys[r] = -1;
		return;
	}
	if ( t == 0 ) {
		s_off[0] = 0;
		for ( int o = 0; o < ranks; ++o ) s_off[o + 1] = s_off[o] + max( 0, static_cast<const int*>( cand_ptrs[2 * ranks + o] )[r] );
	}
	__syncthreads();
	for ( int o = 0; o < ranks; ++o ) {
		const int* id = static_cast<const int*>( cand_ptrs[o] ) + static_cast<size_t>( r ) * K;
		const unsigned short* key = static_cast<const unsigned short*>( cand_ptrs[ranks + o] ) + static_cast<size_t>( r ) * K;
		for ( int i = t; i < s_off[o + 1] - s_off[o]; i += 1024 ) {
			s_id[s_off[o] + i] = id[i];
			s_k[s_off[o] + i] = key[i];
		}
	}
	const int n = s_off[ranks];
	for ( int i = n + t; i < CAP; i += 1024 ) s_id[i] = 0x7fffffff;
	__syncthreads();
	// Bitonic sort by pool (distinct)
	for ( int size = 2; size <= CAP; size <<= 1 ) {
		for ( int stride = size >> 1; stride > 0; stride >>= 1 ) {
			for ( int i = t; i < CAP / 2; i += 1024 ) {
				const int lo = 2 * i - ( i & ( stride - 1 ) ), hi = lo + stride;
				const bool up = ( lo & size ) == 0;
				if ( ( s_id[lo] > s_id[hi] ) == up ) {
					const int a = s_id[lo];
					s_id[lo] = s_id[hi];
					s_id[hi] = a;
					const unsigned short b = s_k[lo];
					s_k[lo] = s_k[hi];
					s_k[hi] = b;
				}
			}
			__syncthreads();
		}
	}
	select_top( n, K, [&]( int i ) { return make_uint2( s_k[i], static_cast<unsigned>( s_id[i] ) ); }, s_sel, nullptr );
	__syncthreads();
	expand_selection( r, vis, s_sel, idx, nkeys );
}

// select_wide: the same selection as select_kernel, spread over the blocks of a row's span of pools (SPAN pools a block), so a decode row's
// radix select no longer runs on one SM. Five passes over the scratch [rows][hist1 256 | hist2 256 | counts 2 * blocks | sel SEL_POOLS]:
// both histograms summed over the blocks, the threshold and the tie quota each block derives from them as select_top does, then every
// block's strictly-better and tied counts, and a compaction that places a block's entries after those of the blocks before it, so the
// list is select_kernel's: strictly better pools in pool order, then the ties in pool order
constexpr int WIDE_SPAN = 4096;
constexpr int WIDE_THREADS = 256;

__device__ __forceinline__ int wide_bound( const pod::BatchRows* rows, int r ) { return ( rows->pos[r] + 1 ) / P; }

__global__ __launch_bounds__( WIDE_THREADS )
void wide_zero_kernel( int* __restrict__ scratch, int n ) {
	const int i = blockIdx.x * WIDE_THREADS + threadIdx.x;
	if ( i < n ) scratch[i] = 0;
}

// threshold scan of a 256-bin histogram from the top, as select_top: the bin where the running count reaches need, the count above it
__device__ __forceinline__ void wide_scan( const int* hist, int need, int& bin, int& above ) {
	int cum = 0, b = 255;
	for ( ; b > 0; --b ) {
		if ( cum + hist[b] >= need ) break;
		cum += hist[b];
	}
	bin = b;
	above = cum;
}

__global__ __launch_bounds__( WIDE_THREADS )
void select_wide_hist1_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ scratch, int scratch_row, const pod::BatchRows* __restrict__ rows ) {
	__shared__ int h[256];
	const int r = blockIdx.y, n = wide_bound( rows, r ), p0 = blockIdx.x * WIDE_SPAN;
	if ( n <= DSA::SEL_POOLS || p0 >= n ) return;
	for ( int i = threadIdx.x; i < 256; i += WIDE_THREADS ) h[i] = 0;
	__syncthreads();
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	const int p1 = min( n, p0 + WIDE_SPAN );
	for ( int p = p0 + threadIdx.x; p < p1; p += WIDE_THREADS ) atomicAdd( &h[score_key( sc[p] ) >> 8], 1 );
	__syncthreads();
	int* g = scratch + static_cast<size_t>( r ) * scratch_row;
	for ( int i = threadIdx.x; i < 256; i += WIDE_THREADS ) if ( h[i] ) atomicAdd( &g[i], h[i] );
}

__global__ __launch_bounds__( WIDE_THREADS )
void select_wide_hist2_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ scratch, int scratch_row, const pod::BatchRows* __restrict__ rows ) {
	__shared__ int h[256];
	__shared__ int s_b1;
	const int r = blockIdx.y, n = wide_bound( rows, r ), p0 = blockIdx.x * WIDE_SPAN;
	if ( n <= DSA::SEL_POOLS || p0 >= n ) return;
	int* g = scratch + static_cast<size_t>( r ) * scratch_row;
	for ( int i = threadIdx.x; i < 256; i += WIDE_THREADS ) h[i] = 0;
	if ( threadIdx.x == 0 ) {
		int b1, above1;
		wide_scan( g, DSA::SEL_POOLS, b1, above1 );
		s_b1 = b1;
	}
	__syncthreads();
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	const int p1 = min( n, p0 + WIDE_SPAN );
	for ( int p = p0 + threadIdx.x; p < p1; p += WIDE_THREADS ) {
		const unsigned key = score_key( sc[p] );
		if ( ( key >> 8 ) == static_cast<unsigned>( s_b1 ) ) atomicAdd( &h[key & 255u], 1 );
	}
	__syncthreads();
	for ( int i = threadIdx.x; i < 256; i += WIDE_THREADS ) if ( h[i] ) atomicAdd( &g[256 + i], h[i] );
}

// the threshold key and the tie quota, from both summed histograms (every block derives the same)
__device__ __forceinline__ void wide_threshold( const int* g, unsigned& thr, int& need_eq ) {
	int b1, above1, b2, above2;
	wide_scan( g, DSA::SEL_POOLS, b1, above1 );
	wide_scan( g + 256, DSA::SEL_POOLS - above1, b2, above2 );
	thr = ( static_cast<unsigned>( b1 ) << 8 ) | static_cast<unsigned>( b2 );
	need_eq = DSA::SEL_POOLS - above1 - above2;
}

__global__ __launch_bounds__( WIDE_THREADS )
void select_wide_count_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ scratch, int scratch_row, const pod::BatchRows* __restrict__ rows ) {
	__shared__ unsigned s_thr;
	__shared__ int s_gt, s_eq;
	const int r = blockIdx.y, n = wide_bound( rows, r ), p0 = blockIdx.x * WIDE_SPAN;
	if ( n <= DSA::SEL_POOLS || p0 >= n ) return;
	int* g = scratch + static_cast<size_t>( r ) * scratch_row;
	if ( threadIdx.x == 0 ) {
		int need_eq;
		unsigned thr;
		wide_threshold( g, thr, need_eq );
		s_thr = thr;
		s_gt = 0;
		s_eq = 0;
	}
	__syncthreads();
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	const int p1 = min( n, p0 + WIDE_SPAN );
	int gt = 0, eq = 0;
	for ( int p = p0 + threadIdx.x; p < p1; p += WIDE_THREADS ) {
		const unsigned key = score_key( sc[p] );
		gt += key > s_thr;
		eq += key == s_thr;
	}
	#pragma unroll
	for ( int o = 16; o > 0; o >>= 1 ) {
		gt += __shfl_xor_sync( 0xffffffffu, gt, o );
		eq += __shfl_xor_sync( 0xffffffffu, eq, o );
	}
	if ( ( threadIdx.x & 31 ) == 0 ) {
		atomicAdd( &s_gt, gt );
		atomicAdd( &s_eq, eq );
	}
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		g[512 + 2 * blockIdx.x] = s_gt;
		g[512 + 2 * blockIdx.x + 1] = s_eq;
	}
}

__global__ __launch_bounds__( WIDE_THREADS )
void select_wide_compact_kernel( const half* __restrict__ scores, int score_stride, int* __restrict__ scratch, int scratch_row, int max_blocks,
	const pod::BatchRows* __restrict__ rows ) {
	__shared__ unsigned s_thr;
	__shared__ int s_need_eq, s_off_gt, s_off_eq, s_wsum[WIDE_THREADS / 32], s_carry_gt, s_carry_eq;
	const int r = blockIdx.y, n = wide_bound( rows, r ), p0 = blockIdx.x * WIDE_SPAN;
	if ( n <= DSA::SEL_POOLS || p0 >= n ) return;
	int* g = scratch + static_cast<size_t>( r ) * scratch_row;
	int* sel = g + 512 + 2 * max_blocks;
	const int t = threadIdx.x;
	if ( t == 0 ) {
		unsigned thr;
		int need_eq;
		wide_threshold( g, thr, need_eq );
		s_thr = thr;
		s_need_eq = need_eq;
		int og = 0, oe = 0;
		for ( int b = 0; b < static_cast<int>( blockIdx.x ); ++b ) {
			og += g[512 + 2 * b];
			oe += g[512 + 2 * b + 1];
		}
		s_off_gt = og;
		s_off_eq = oe;
		s_carry_gt = 0;
		s_carry_eq = 0;
	}
	__syncthreads();
	const unsigned thr = s_thr;
	const int need_eq = s_need_eq, total_gt = DSA::SEL_POOLS - need_eq;
	const half* sc = scores + static_cast<size_t>( r ) * score_stride;
	const int p1 = min( n, p0 + WIDE_SPAN );
	for ( int base = p0; base < p1; base += WIDE_THREADS ) {
		const int p = base + t;
		const unsigned key = p < p1 ? score_key( sc[p] ) : 0u;
		const bool gt = p < p1 && key > thr, eq = p < p1 && key == thr;
		const unsigned lane_mask = ( 1u << ( t & 31 ) ) - 1u;
		const unsigned bg = __ballot_sync( 0xffffffff, gt ), be = __ballot_sync( 0xffffffff, eq );
		if ( ( t & 31 ) == 0 ) s_wsum[t >> 5] = __popc( bg ) | ( __popc( be ) << 16 );
		__syncthreads();
		int wg = 0, we = 0;
		for ( int w2 = 0; w2 < ( t >> 5 ); ++w2 ) {
			wg += s_wsum[w2] & 0xFFFF;
			we += s_wsum[w2] >> 16;
		}
		const int pos_gt = s_off_gt + s_carry_gt + wg + __popc( bg & lane_mask );
		const int pos_eq = s_off_eq + s_carry_eq + we + __popc( be & lane_mask );
		if ( gt ) sel[pos_gt] = p;
		if ( eq && pos_eq < need_eq ) sel[total_gt + pos_eq] = p;
		__syncthreads();
		if ( t == 0 ) {
			int sg = 0, se = 0;
			for ( int w2 = 0; w2 < WIDE_THREADS / 32; ++w2 ) {
				sg += s_wsum[w2] & 0xFFFF;
				se += s_wsum[w2] >> 16;
			}
			s_carry_gt += sg;
			s_carry_eq += se;
		}
		__syncthreads();
	}
}

__global__ __launch_bounds__( 1024 )
void select_wide_expand_kernel( const int* __restrict__ scratch, int scratch_row, int max_blocks, int* __restrict__ idx, int* __restrict__ nkeys,
	const pod::BatchRows* __restrict__ rows ) {
	__shared__ int s_sel[DSA::SEL_POOLS];
	const int r = blockIdx.x;
	const int vis = rows->pos[r] + 1;
	if ( vis / P <= DSA::SEL_POOLS ) {
		if ( threadIdx.x == 0 ) nkeys[r] = -1;
		return;
	}
	const int* sel = scratch + static_cast<size_t>( r ) * scratch_row + 512 + 2 * max_blocks;
	for ( int i = threadIdx.x; i < DSA::SEL_POOLS; i += 1024 ) s_sel[i] = sel[i];
	__syncthreads();
	expand_selection( r, vis, s_sel, idx, nkeys );
}

} // namespace

void DSA::project_small( const half* w, const half* x, half* proj, int rows, int n, int k, cudaStream_t stream ) {
	ENGINE_ASSERT( rows >= 1 && rows <= 16 && k % 256 == 0, "DSA::project_small: up to 16 rows, k a multiple of 256" );
	project_small_kernel<<<dim3( ( n + 7 ) / 8 ), dim3( 256 ), 0, stream>>>( w, x, proj, rows, n, k );
}

void DSA::project_large( const half* w, const half* x, half* proj, int rows, int n, int k, cudaStream_t stream ) {
	Gemm::tn( x, k, w, k, proj, n, false, rows, n, k, 0.0f, stream );
}

void DSA::prep( const half* proj, const half* ln_w, const half* ln_b, half* plane, half* w_out, int layer, int max_seq, int rows,
	const pod::BatchRows* d_rows, size_t plane_slot_stride, cudaStream_t stream ) {
	prep_kernel<<<dim3( rows ), dim3( 128 ), 0, stream>>>( proj, ln_w, ln_b, plane, w_out, layer, max_seq, d_rows, plane_slot_stride );
}

void DSA::pool_update( const half* plane, half* pool_plane, const half* ape, int layer, int max_seq, int rows,
	const pod::BatchRows* d_rows, size_t plane_slot_stride, size_t pool_slot_stride, cudaStream_t stream, const pod::KVPages& pages ) {
	pool_kernel<<<dim3( rows ), dim3( 128 ), 0, stream>>>( plane, pool_plane, ape, layer, max_seq, d_rows, plane_slot_stride, pool_slot_stride, pages );
}

void DSA::score( const half* q_idx, const half* w, const half* pool_plane, half* scores, int score_stride, int layer, int max_seq, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, cudaStream_t stream, const pod::KVPages& pages ) {
	ENGINE_ASSERT( max_seq % 64 == 0, "DSA score: max_seq must be a multiple of 64" );
	ENGINE_ASSERT( pages.ranks == 0 || ( pages.shift == 9 && score_stride >= shard_score_stride( max_seq, pages.ranks ) ),
		"DSA score: kv_shard needs pages of 512 tokens (a 128-pool tile per page) and the rank's score columns" );
	const int tiles = ( max_seq / P + 127 ) / 128;
	const int ytiles = pages.ranks > 0 ? ( tiles + pages.ranks - 1 ) / pages.ranks : tiles;
	// several rows: four to a block, each key tile read once for them (bit-identical scores; bench_qsa BENCH_DSA=1: a 512-row chunk at 32K
	// 3.49 -> 2.76 ms, at 512K 47.2 -> 43.9 ms a layer, where the MMAs and the head-sum epilogue bound it)
	if ( rows > 1 ) {
		score_rows_kernel<<<dim3( ( rows + 3 ) / 4, ytiles ), dim3( 128 ), 0, stream>>>( q_idx, w, pool_plane, scores, score_stride, layer, max_seq, d_rows, rows,
			pool_slot_stride, pages );
		return;
	}
	score_kernel<<<dim3( rows, ytiles ), dim3( 128 ), 0, stream>>>( q_idx, w, pool_plane, scores,
		score_stride, layer, max_seq, d_rows, pool_slot_stride, pages );
}

void DSA::select( const half* scores, int score_stride, int* idx, int* nkeys, int rows, const pod::BatchRows* d_rows, cudaStream_t stream ) {
	select_kernel<<<dim3( rows ), dim3( 1024 ), 0, stream>>>( scores, score_stride, idx, nkeys, d_rows );
}

size_t DSA::select_wide_scratch_ints( int rows, int max_pools ) {
	const int blocks = ( max_pools + WIDE_SPAN - 1 ) / WIDE_SPAN;
	return static_cast<size_t>( rows ) * ( 512 + 2 * blocks + SEL_POOLS );
}

void DSA::select_wide( const half* scores, int score_stride, int* idx, int* nkeys, int rows, const pod::BatchRows* d_rows, int max_pools, int* scratch,
	cudaStream_t stream ) {
	const int blocks = ( max_pools + WIDE_SPAN - 1 ) / WIDE_SPAN;
	const int row_ints = 512 + 2 * blocks + SEL_POOLS;
	wide_zero_kernel<<<dim3( ( rows * row_ints + WIDE_THREADS - 1 ) / WIDE_THREADS ), WIDE_THREADS, 0, stream>>>( scratch, rows * row_ints );   // a kernel: a memset node crashed nsys's graph node trace
	const dim3 grid( blocks, rows );
	select_wide_hist1_kernel<<<grid, WIDE_THREADS, 0, stream>>>( scores, score_stride, scratch, row_ints, d_rows );
	select_wide_hist2_kernel<<<grid, WIDE_THREADS, 0, stream>>>( scores, score_stride, scratch, row_ints, d_rows );
	select_wide_count_kernel<<<grid, WIDE_THREADS, 0, stream>>>( scores, score_stride, scratch, row_ints, d_rows );
	select_wide_compact_kernel<<<grid, WIDE_THREADS, 0, stream>>>( scores, score_stride, scratch, row_ints, blocks, d_rows );
	select_wide_expand_kernel<<<dim3( rows ), 1024, 0, stream>>>( scratch, row_ints, blocks, idx, nkeys, d_rows );
}

void DSA::select_local( const half* scores, int score_stride, int* cand_id, unsigned short* cand_key, int* cand_n, int rows, const pod::BatchRows* d_rows,
	const pod::KVPages& pages, cudaStream_t stream ) {
	ENGINE_ASSERT( pages.ranks > 0, "DSA::select_local: kv_shard only" );
	select_local_kernel<<<dim3( rows ), dim3( 1024 ), 0, stream>>>( scores, score_stride, cand_id, cand_key, cand_n, d_rows, pages.ranks, pages.rank );
}

void DSA::select_merge( void* const* cand_ptrs, int ranks, int* idx, int* nkeys, int rows, const pod::BatchRows* d_rows, cudaStream_t stream ) {
	ENGINE_ASSERT( ranks >= 1 && ranks <= ENGINE_NUM_GPUS, "DSA::select_merge: ranks" );
	select_merge_kernel<<<dim3( rows ), dim3( 1024 ), 0, stream>>>( cand_ptrs, ranks, idx, nkeys, d_rows );
}

} // namespace engine::modules
