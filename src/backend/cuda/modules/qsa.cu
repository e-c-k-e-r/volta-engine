#include "engine/modules/qsa.h"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/modules/dsa.h"
#include "engine/backend/cuda/rope_math.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <cmath>

namespace engine::modules {

namespace {

constexpr int D = QSA::DIM;

// 128 threads; two calls in a row, hence the opening barrier
__device__ __forceinline__ float block_sum128( float v ) {
	__syncthreads();
	return engine::math::block_sum_ordered<4>( v );
}

// Rotate-half rope on the first rot_dim dims of a 128-wide vector held one element per thread
__device__ __forceinline__ float rope_elem( float x, float partner_x, int d, int pos, int rot_dim, float theta ) {
	const int half_rot = rot_dim / 2;
	if ( d >= rot_dim ) return x;
	const int i = d % half_rot;
	float s, c;
	engine::math::rope_cos_sin<false>( pos, i, rot_dim, theta, c, s );
	return d < half_rot ? x * c - partner_x * s : x * c + partner_x * s;
}

// One block (128 threads) per (row, head): rmsnorm * (1 + w), rope; head HEADS is the raw key, stored as is
__global__ __launch_bounds__( 128 )
void qsa_prep_kernel( const half* __restrict__ qk, const half* __restrict__ qw, half* __restrict__ q_out, half* __restrict__ ring, int layer,
	const pod::BatchRows* __restrict__ rows, size_t ring_slot_stride, int rot_dim, float theta, float eps ) {
	const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
	const half* src = qk + static_cast<size_t>( r ) * QSA::PROJ + h * D;
	const int pos = rows->pos[r];
	if ( h == QSA::HEADS ) {
		half* dst = ring + static_cast<size_t>( rows->slot[r] ) * ring_slot_stride + ( static_cast<size_t>( layer ) * QSA::RING + ( pos % QSA::RING ) ) * D;
		dst[d] = src[d];
		return;
	}
	__shared__ float xs[D];
	const float x = __half2float( src[d] );
	xs[d] = x;
	const float ms = block_sum128( x * x ) / D;
	const float xn = __half2float( __float2half_rn( x * rsqrtf( ms + eps ) * ( 1.0f + __half2float( qw[d] ) ) ) );   // rounded to the key dtype before the rope
	xs[d] = xn;
	__syncthreads();
	const int half_rot = rot_dim / 2;
	const float partner = ( d < rot_dim ) ? xs[d < half_rot ? d + half_rot : d - half_rot] : 0.0f;
	q_out[( static_cast<size_t>( r ) * QSA::HEADS + h ) * D + d] = __float2half_rn( rope_elem( xn, partner, d, pos, rot_dim, theta ) );
}

// One block per row: only rows that complete a pool work
__global__ __launch_bounds__( 128 )
void qsa_pool_kernel( const half* __restrict__ ring, half* __restrict__ pool_plane, const half* __restrict__ kw, int layer, const pod::BatchRows* __restrict__ rows,
	size_t ring_slot_stride, size_t pool_slot_stride, int max_pools, int rot_dim, float theta, float eps ) {
	const int r = blockIdx.x, d = threadIdx.x;
	const int pos = rows->pos[r];
	if ( pos % QSA::POOL != QSA::POOL - 1 ) return;
	const int slot = rows->slot[r], pool = pos / QSA::POOL;
	const half* rk = ring + static_cast<size_t>( slot ) * ring_slot_stride + static_cast<size_t>( layer ) * QSA::RING * D;
	float acc = 0.0f;
	#pragma unroll
	for ( int j = 0; j < QSA::POOL; ++j ) acc += __half2float( rk[static_cast<size_t>( ( pool * QSA::POOL + j ) % QSA::RING ) * D + d] );
	// mean in fp32, rounded to the key dtype before the norm, as the reference does
	const float mean = __half2float( __float2half_rn( acc / QSA::POOL ) );
	__shared__ float xs[D];
	const float ms = block_sum128( mean * mean ) / D;
	const float xn = __half2float( __float2half_rn( mean * rsqrtf( ms + eps ) * ( 1.0f + __half2float( kw[d] ) ) ) );
	xs[d] = xn;
	__syncthreads();
	const int half_rot = rot_dim / 2;
	const float partner = ( d < rot_dim ) ? xs[d < half_rot ? d + half_rot : d - half_rot] : 0.0f;
	half* out = pool_plane + static_cast<size_t>( slot ) * pool_slot_stride + ( static_cast<size_t>( layer ) * max_pools + pool ) * D;
	out[d] = __float2half_rn( rope_elem( xn, partner, d, pool * QSA::POOL, rot_dim, theta ) );
}

// Grid (pool tiles of 128, rows): a thread scores one pool against the row's HEADS queries (held in shared memory)
__global__ __launch_bounds__( 128 )
void qsa_score_kernel( const half* __restrict__ q, const half* __restrict__ pool_plane, half* __restrict__ scores, int score_stride, int layer, int max_pools,
	const pod::BatchRows* __restrict__ rows, size_t pool_slot_stride, float scale ) {
	const int r = blockIdx.y;
	const int pos = rows->pos[r];
	const int bound = ( pos + 1 ) / QSA::POOL;
	if ( bound <= DSA::SEL_POOLS ) return;
	const int p = blockIdx.x * 128 + threadIdx.x;
	__shared__ float qs[QSA::HEADS * D];
	for ( int i = threadIdx.x; i < QSA::HEADS * D; i += 128 ) qs[i] = __half2float( q[static_cast<size_t>( r ) * QSA::HEADS * D + i] );
	__syncthreads();
	if ( p >= bound ) return;
	const half* key = pool_plane + static_cast<size_t>( rows->slot[r] ) * pool_slot_stride + ( static_cast<size_t>( layer ) * max_pools + p ) * D;
	float s[QSA::HEADS] = { 0.0f, 0.0f, 0.0f, 0.0f };
	#pragma unroll 4
	for ( int d = 0; d < D; d += 8 ) {
		const uint4 raw = *reinterpret_cast<const uint4*>( key + d );
		const half2* k2 = reinterpret_cast<const half2*>( &raw );
		float kf[8];
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) { const float2 f = __half22float2( k2[i] ); kf[2 * i] = f.x; kf[2 * i + 1] = f.y; }
		#pragma unroll
		for ( int h = 0; h < QSA::HEADS; ++h ) {
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) s[h] = fmaf( qs[h * D + d + i], kf[i], s[h] );
		}
	}
	float total = 0.0f;
	#pragma unroll
	for ( int h = 0; h < QSA::HEADS; ++h ) total += fmaxf( s[h], 0.0f );
	scores[static_cast<size_t>( r ) * score_stride + p] = __float2half_rn( total * scale );
}

namespace wmma = nvcuda::wmma;

// Tensor-core form of qsa_score_kernel. Block = (tile of 128 pools, group of 4 consecutive rows), 4 warps of 2 column tiles of 16 pools. The
// group's queries are a 16 x 128 matrix in shared memory (row 4 * i + h: row i's head h; rows past the call or dense are zeros), so a key tile
// read from memory serves 4 rows (the scalar kernel reads every key once per row); logits = q . key on wmma m16n16k16 (fp16 operands, fp32
// accumulate), then ReLU and the sum over a row's 4 heads in head order. A row's scores do not depend on the other rows of its group (each
// output is one fragment element), so a decode row scores exactly as the same row in a prefill chunk. Rows of a group from different slots
// (joint verify blocks) take one pass per slot.
__global__ __launch_bounds__( 128 )
void qsa_score_tc_kernel( const half* __restrict__ q, const half* __restrict__ pool_plane, half* __restrict__ scores, int score_stride, int layer,
	int max_pools, const pod::BatchRows* __restrict__ rows, int nrows, size_t pool_slot_stride, float scale ) {
	constexpr int G = 4;
	__shared__ __align__( 32 ) half sq[G * QSA::HEADS * D];
	__shared__ __align__( 32 ) float sl[4][16 * 16];
	__shared__ int s_bound[G], s_slot[G];
	const int r0 = blockIdx.y * G, tile = blockIdx.x;
	if ( threadIdx.x < G ) {
		const int r = r0 + threadIdx.x;
		const int bound = r < nrows ? ( rows->pos[r] + 1 ) / QSA::POOL : 0;
		s_bound[threadIdx.x] = bound > DSA::SEL_POOLS ? bound : 0;   // 0: nothing to score (past the call, or a dense row)
		s_slot[threadIdx.x] = r < nrows ? rows->slot[r] : -1;
	}
	__syncthreads();
	const int bmax = max( max( s_bound[0], s_bound[1] ), max( s_bound[2], s_bound[3] ) );
	if ( tile * 128 >= bmax ) return;
	for ( int i = threadIdx.x; i < G * QSA::HEADS * D / 8; i += 128 ) {
		const int rr = i / ( QSA::HEADS * D / 8 );
		uint4 v = make_uint4( 0u, 0u, 0u, 0u );
		if ( s_bound[rr] > 0 ) v = reinterpret_cast<const uint4*>( q + static_cast<size_t>( r0 ) * QSA::HEADS * D )[i];
		reinterpret_cast<uint4*>( sq )[i] = v;
	}
	__syncthreads();
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	for ( int si = 0; si < G; ++si ) {
		const int slot = s_slot[si];
		if ( s_bound[si] == 0 ) continue;
		bool first = true;   // one pass per distinct slot among the group's rows
		for ( int sj = 0; sj < si; ++sj ) first = first && !( s_bound[sj] > 0 && s_slot[sj] == slot );
		if ( !first ) continue;
		const half* keys = pool_plane + static_cast<size_t>( slot ) * pool_slot_stride + static_cast<size_t>( layer ) * max_pools * D;
		for ( int c = 0; c < 2; ++c ) {
			const int p0 = tile * 128 + ( warp * 2 + c ) * 16;
			if ( p0 >= bmax ) break;
			// pools past max_pools are not read: a 16-pool tile never crosses it (max_pools is a multiple of 16 here)
			wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
			wmma::fill_fragment( acc, 0.0f );
			#pragma unroll
			for ( int k = 0; k < D; k += 16 ) {
				wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
				wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
				wmma::load_matrix_sync( fb, keys + static_cast<size_t>( p0 ) * D + k, D );
				wmma::load_matrix_sync( fa, sq + k, D );
				wmma::mma_sync( acc, fa, fb, acc );
			}
			wmma::store_matrix_sync( sl[warp], acc, 16, wmma::mem_row_major );
			__syncwarp();
			for ( int o = lane; o < G * 16; o += 32 ) {
				const int rr = o >> 4, j = o & 15;
				if ( s_bound[rr] == 0 || s_slot[rr] != slot || p0 + j >= s_bound[rr] ) continue;
				float total = 0.0f;
				#pragma unroll
				for ( int h = 0; h < QSA::HEADS; ++h ) total += fmaxf( sl[warp][( rr * QSA::HEADS + h ) * 16 + j], 0.0f );
				scores[static_cast<size_t>( r0 + rr ) * score_stride + p0 + j] = __float2half_rn( total * scale );
			}
			__syncwarp();
		}
	}
}

} // namespace

void QSA::score_tc( const backend::half_t* q, const backend::half_t* pool_plane, backend::half_t* scores, int score_stride, int layer, int max_pools, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, backend::stream_t stream ) {
	ENGINE_ASSERT( max_pools % 16 == 0, "QSA::score_tc: max_pools must be a multiple of 16" );
	qsa_score_tc_kernel<<<dim3( ( max_pools + 127 ) / 128, ( rows + 3 ) / 4 ), 128, 0, stream>>>( reinterpret_cast<const half*>( q ),
		reinterpret_cast<const half*>( pool_plane ), reinterpret_cast<half*>( scores ), score_stride, layer, max_pools, d_rows, rows, pool_slot_stride,
		1.0f / sqrtf( static_cast<float>( D ) ) );
}

void QSA::prep( const backend::half_t* qk, const backend::half_t* q_norm_w, backend::half_t* q_out, backend::half_t* ring, int layer, int rows,
	const pod::BatchRows* d_rows, size_t ring_slot_stride, int rot_dim, float theta, float eps, backend::stream_t stream ) {
	qsa_prep_kernel<<<dim3( rows, HEADS + 1 ), 128, 0, stream>>>( reinterpret_cast<const half*>( qk ), reinterpret_cast<const half*>( q_norm_w ), reinterpret_cast<half*>( q_out ),
		reinterpret_cast<half*>( ring ), layer, d_rows, ring_slot_stride, rot_dim, theta, eps );
}

void QSA::pool_update( const backend::half_t* ring, backend::half_t* pool_plane, const backend::half_t* k_norm_w, int layer, int rows,
	const pod::BatchRows* d_rows, size_t ring_slot_stride, size_t pool_slot_stride, int max_pools, int rot_dim, float theta, float eps, backend::stream_t stream ) {
	qsa_pool_kernel<<<rows, 128, 0, stream>>>( reinterpret_cast<const half*>( ring ), reinterpret_cast<half*>( pool_plane ), reinterpret_cast<const half*>( k_norm_w ), layer, d_rows,
		ring_slot_stride, pool_slot_stride, max_pools, rot_dim, theta, eps );
}

void QSA::score( const backend::half_t* q, const backend::half_t* pool_plane, backend::half_t* scores, int score_stride, int layer, int max_pools, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, backend::stream_t stream ) {
	qsa_score_kernel<<<dim3( ( max_pools + 127 ) / 128, rows ), 128, 0, stream>>>( reinterpret_cast<const half*>( q ), reinterpret_cast<const half*>( pool_plane ), reinterpret_cast<half*>( scores ),
		score_stride, layer, max_pools, d_rows, pool_slot_stride, 1.0f / sqrtf( static_cast<float>( D ) ) );
}

} // namespace engine::modules
