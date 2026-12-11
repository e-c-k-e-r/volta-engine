#include "engine/core/scratch.h"
#include "engine/runtime/options.h"
#include "engine/modules/attention.h"
#include "engine/modules/norm.h"
#include "engine/modules/rope.h"
#include "engine/backend/cuda/activation.cuh"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/backend/cuda/rope_math.cuh"
#include "kv_quant.cuh"
#include "../../../kernels/cuda/mma_sm80.cuh"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#if defined(USE_ROCM)
#include "../../../kernels/rocm/wmma.cuh"
#endif

namespace engine::modules {

namespace {

#define ATTN_PAGE_SIZE 256
#define ATTN_MAX_CHUNKS 128
#define ATTN_MAX_HEAD_DIM 512   // the partials' stride (Gemma 4's full-attention layers: 512)
#define ATTN_MAX_ROW_HEADS ( pod::MAX_BATCH * 16 )

// The split-KV partials of the decode and prefill kernels, sized for the bounds the launches assert, from the device's arena
float* attn_workspace_ptr() {
	return static_cast<float*>( engine::core::scratch( "attention.partials",
		static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS * ( ATTN_MAX_HEAD_DIM + 2 ) * sizeof( float ) ) );
}

__global__ void unpack_q_gate_kernel(
	const half* __restrict__ q_gate,
	half* __restrict__ q,
	half* __restrict__ gate,
	int num_q_heads,
	int head_dim,
	int M
) {
	int head = blockIdx.x;
	int m = blockIdx.y;
	int tid = threadIdx.x;
	if ( head >= num_q_heads || m >= M || tid >= head_dim ) return;

	size_t src_offset = ( static_cast<size_t>( m ) * num_q_heads + head ) * 2 * head_dim;
	size_t dst_offset = ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim + tid;

	q[dst_offset] = q_gate[src_offset + tid];
	gate[dst_offset] = q_gate[src_offset + head_dim + tid];
}

// One thread quantizes one unit (element, 16- or 64-element group) of one row's K or V into its slot/layer/position.
template <KVQ Q>
__global__ void kv_store_kernel(
	void* __restrict__ data,
	void* __restrict__ scales,
	const half* __restrict__ src,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int count,
	int total_elems,
	int max_seq,
	int ring
) {
	constexpr int U = kv_unit<Q>();
	const int units_per_row = total_elems / U;
	const int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if ( tid >= units_per_row * count ) return;
	const int m = tid / units_per_row;
	const int u = tid % units_per_row;
	const size_t idx0 = static_cast<size_t>( rows->slot[m] ) * slot_stride
		+ ( static_cast<size_t>( layer_idx ) * max_seq + ( ring > 0 ? rows->pos[m] % ring : rows->pos[m] ) ) * total_elems + static_cast<size_t>( u ) * U;
	kv_store_unit<Q>( data, scales, idx0, src + static_cast<size_t>( m ) * total_elems + static_cast<size_t>( u ) * U );
}

// Block-wide orthonormal 64-point Walsh-Hadamard transform of one value per thread (blockDim a multiple of 64);
// s holds blockDim floats. Its own inverse, used to undo the rotation applied to Q4 values on store.
__device__ __forceinline__ float kv_fwht64_block( float v, int tid, float* s ) {
	s[tid] = v;
	__syncthreads();
	for ( int h = 1; h < 64; h <<= 1 ) {
		const float a = s[tid], b = s[tid ^ h];
		__syncthreads();
		s[tid] = ( tid & h ) ? b - a : a + b;
		__syncthreads();
	}
	const float r = s[tid] * 0.125f;
	__syncthreads();
	return r;
}

template <KVQ KQ, KVQ VQ>
__global__ void attn_chunked_paged_kernel(
	const half* __restrict__ q,
	const pod::KVRef kv,
	const half* __restrict__ gate,
	half* __restrict__ out,
	float* __restrict__ workspace,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	int n_chunks,
	int chunk_len,
	int row0,
	float scale,
	int window
) {
	int head = blockIdx.x;
	int m = blockIdx.y;
	int chunk = blockIdx.z;
	int tid = threadIdx.x;
	if ( head >= num_q_heads || tid >= head_dim ) return;

	int heads_per_kv = num_q_heads / num_kv_heads;
	if ( heads_per_kv < 1 ) heads_per_kv = 1;
	int kv_head = head / heads_per_kv;

	// Chunks past this row's context write an empty (l = 0) partial that the reduce skips, so
	// the grid can be sized by max_seq and stay valid across positions (graph replay)
	int cur_pos = rows->pos[row0 + m];
	const int ring = kv.ring;
	// keys below key_end: the row's own position, or the end of its image (bidirectional image rows)
	const int key_end = ( rows->bidir && window > 0 ) ? rows->key_end[row0 + m] : cur_pos + 1;
	int total_tokens = ring > 0 ? key_end : min( key_end, max_seq );
	const size_t slot_off = static_cast<size_t>( rows->slot[row0 + m] ) * slot_stride;

	// a sliding window keeps the last `window` positions (the row's own included). In a ring cache the chunks tile the window from the
	// chunk boundary below it (rows mod ring), so they are the absolute chunks a full-length cache would use and sum alike
	const int kv_lo = window > 0 ? max( 0, cur_pos + 1 - window ) : 0;
	const int chunk0 = ring > 0 ? ( kv_lo / chunk_len ) * chunk_len : 0;
	int kv_start = max( chunk0 + chunk * chunk_len, kv_lo );
	int kv_end = min( chunk0 + chunk * chunk_len + chunk_len, total_tokens );

	const half* q_head = q + ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim;
	half* out_head = out + ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim;

	float my_q = __half2float( q_head[tid] );

	__shared__ float s_warp_sums[16];
	__shared__ float s_score;

	int warp_id = tid >> 5;
	int lane_id = tid & 31;
	int num_warps = ( head_dim + 31 ) >> 5;

	float m_reg = -1e30f;
	float l_reg = 0.0f;
	float o_dim = 0.0f;

	if ( kv_start < total_tokens ) {
		for ( int t = kv_start; t < kv_end; ++t ) {
			size_t kv_offset = slot_off + ( static_cast<size_t>( layer_idx ) * max_seq + ( ring > 0 ? t % ring : t ) ) * ( num_kv_heads * head_dim ) + kv_head * head_dim + tid;
			float my_k = kv_load1<KQ>( kv.k, kv.ks, kv_offset );
			float dot = my_q * my_k;

			dot = engine::math::warp_sum( dot );

			if ( lane_id == 0 ) {
				s_warp_sums[warp_id] = dot;
			}
			__syncthreads();

			if ( warp_id == 0 ) {
				float b_sum = ( lane_id < num_warps ) ? s_warp_sums[lane_id] : 0.0f;
				b_sum = engine::math::warp_sum<8>( b_sum );   // up to 16 warps (head_dim 512); the lanes past num_warps add exact zeros
				if ( lane_id == 0 ) {
					s_score = b_sum * scale;
				}
			}
			__syncthreads();

			float my_v = kv_load1<VQ>( kv.v, kv.vs, kv_offset );
			float score = s_score;

			float m_new = fmaxf( m_reg, score );
			float alpha = expf( m_reg - m_new );
			float exp_s = expf( score - m_new );
			o_dim = alpha * o_dim + exp_s * my_v;
			l_reg = alpha * l_reg + exp_s;
			m_reg = m_new;
		}
	}

	if ( n_chunks == 1 ) {
		float inv_l = ( l_reg > 0.0f ) ? ( 1.0f / l_reg ) : 0.0f;
		float val = o_dim * inv_l;
		if constexpr ( VQ == KVQ::Q4 ) {
			__shared__ float s_rot[ATTN_MAX_HEAD_DIM];
			val = kv_fwht64_block( val, tid, s_rot );
		}
		float sig = 1.0f;
		if ( gate != nullptr ) {
			size_t g_off = ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim + tid;
			float g_val = __half2float( gate[g_off] );
			sig = engine::math::sigmoid( g_val );
		}
		out_head[tid] = __float2half_rn( val * sig );
	}
	else {
		float* ws = workspace + ( ( static_cast<size_t>( m ) * num_q_heads + head ) * n_chunks + chunk ) * ( ATTN_MAX_HEAD_DIM + 2 );
		if ( tid == 0 ) {
			ws[0] = m_reg;
			ws[1] = l_reg;
		}
		ws[2 + tid] = o_dim;
	}
}

// Sparse variant of attn_chunked_paged_kernel: the keys of row r are idx[r][0 .. nkeys[r]) (or all of 0 .. pos when nkeys[r] < 0),
// split over chunks of chunk_len list entries
template <KVQ KQ, KVQ VQ>
__global__ void attn_sparse_kernel(
	const half* __restrict__ q,
	const pod::KVRef kv,
	const half* __restrict__ gate,
	half* __restrict__ out,
	float* __restrict__ workspace,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	int n_chunks,
	int chunk_len,
	int row0,
	float scale,
	const int* __restrict__ idx,
	const int* __restrict__ nkeys,
	int idx_stride
) {
	const int head = blockIdx.x;
	const int m = blockIdx.y;
	const int chunk = blockIdx.z;
	const int tid = threadIdx.x;
	if ( head >= num_q_heads || tid >= head_dim ) return;
	const int heads_per_kv = max( num_q_heads / num_kv_heads, 1 );
	const int kv_head = head / heads_per_kv;
	const int r = row0 + m;
	const int pos = rows->pos[r];
	const int nk = nkeys[r];
	const int total = nk >= 0 ? nk : min( pos + 1, max_seq );
	const size_t slot_off = static_cast<size_t>( rows->slot[r] ) * slot_stride;
	const int start = chunk * chunk_len;
	const int end = min( start + chunk_len, total );

	const half* q_head = q + ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim;
	half* out_head = out + ( static_cast<size_t>( m ) * num_q_heads + head ) * head_dim;
	const float my_q = __half2float( q_head[tid] );

	__shared__ float s_warp_sums[8];
	__shared__ float s_score;
	const int warp_id = tid >> 5;
	const int lane_id = tid & 31;
	const int num_warps = ( head_dim + 31 ) >> 5;

	float m_reg = -1e30f, l_reg = 0.0f, o_dim = 0.0f;
	for ( int i = start; i < end; ++i ) {
		const int t = nk >= 0 ? idx[static_cast<size_t>( r ) * idx_stride + i] : i;
		const size_t kv_offset = slot_off + ( static_cast<size_t>( layer_idx ) * max_seq + t ) * ( num_kv_heads * head_dim ) + kv_head * head_dim + tid;
		float dot = my_q * kv_load1<KQ>( kv.k, kv.ks, kv_offset );
		dot = engine::math::warp_sum( dot );
		if ( lane_id == 0 ) s_warp_sums[warp_id] = dot;
		__syncthreads();
		if ( warp_id == 0 ) {
			float b_sum = ( lane_id < num_warps ) ? s_warp_sums[lane_id] : 0.0f;
			b_sum = engine::math::warp_sum<4>( b_sum );
			if ( lane_id == 0 ) s_score = b_sum * scale;
		}
		__syncthreads();
		const float my_v = kv_load1<VQ>( kv.v, kv.vs, kv_offset );
		const float score = s_score;
		const float m_new = fmaxf( m_reg, score );
		const float alpha = expf( m_reg - m_new );
		const float exp_s = expf( score - m_new );
		o_dim = alpha * o_dim + exp_s * my_v;
		l_reg = alpha * l_reg + exp_s;
		m_reg = m_new;
	}
	float* ws = workspace + ( ( static_cast<size_t>( m ) * num_q_heads + head ) * n_chunks + chunk ) * ( ATTN_MAX_HEAD_DIM + 2 );
	if ( tid == 0 ) {
		ws[0] = m_reg;
		ws[1] = l_reg;
	}
	ws[2 + tid] = o_dim;
}

// Warp-per-key variant of attn_sparse_kernel for head_dim 256: a warp owns a key at a time (lane i holds the 8 dimensions at 8 i, so a key row is one 16-byte
// load per lane), the dot product is a shuffle reduction and every warp keeps its own online-softmax state over its keys (start + warp, + 8, ...), so there is no
// block barrier per key (the serial kernel spent ~1 us per key on two barriers). Two keys are in flight per step. The 8 warps' states are merged at the end into
// the same (m, l, o) workspace entry the serial kernel writes, so attn_reduce_kernel is unchanged.
template <KVQ KQ, KVQ VQ>
__global__ __launch_bounds__( 256 )
void attn_sparse_warp_kernel(
	const half* __restrict__ q,
	const pod::KVRef kv,
	float* __restrict__ workspace,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int num_q_heads,
	int num_kv_heads,
	int max_seq,
	int n_chunks,
	int chunk_len,
	int row0,
	float scale,
	const int* __restrict__ idx,
	const int* __restrict__ nkeys,
	int idx_stride
) {
	constexpr int HD = 256;
	const int head = blockIdx.x, m = blockIdx.y, chunk = blockIdx.z;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int heads_per_kv = max( num_q_heads / num_kv_heads, 1 );
	const int kv_head = head / heads_per_kv;
	const int r = row0 + m;
	const int pos = rows->pos[r];
	const int nk = nkeys[r];
	const int total = nk >= 0 ? nk : min( pos + 1, max_seq );
	const size_t slot_off = static_cast<size_t>( rows->slot[r] ) * slot_stride;
	const int start = chunk * chunk_len;
	const int end = min( start + chunk_len, total );

	const half* q_head = q + ( static_cast<size_t>( m ) * num_q_heads + head ) * HD;
	float qv[8];
	{
		const uint4 raw = *reinterpret_cast<const uint4*>( q_head + lane * 8 );
		const half2* h2 = reinterpret_cast<const half2*>( &raw );
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			const float2 f = __half22float2( h2[i] );
			qv[2 * i] = f.x * scale;
			qv[2 * i + 1] = f.y * scale;
		}
	}
	const size_t row_stride = static_cast<size_t>( num_kv_heads ) * HD;
	const size_t layer_base = slot_off + static_cast<size_t>( layer_idx ) * max_seq * row_stride + static_cast<size_t>( kv_head ) * HD + lane * 8;

	float m_reg = -1e30f, l_reg = 0.0f, o[8];
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) o[i] = 0.0f;
	constexpr int U = 2;
	for ( int i0 = start + warp; i0 < end; i0 += 8 * U ) {
		float kf[U][8], vf[U][8];
		bool ok[U];
		#pragma unroll
		for ( int u = 0; u < U; ++u ) {
			const int i = i0 + u * 8;
			ok[u] = i < end;
			if ( ok[u] ) {
				const int t = nk >= 0 ? idx[static_cast<size_t>( r ) * idx_stride + i] : i;
				const size_t off = layer_base + static_cast<size_t>( t ) * row_stride;
				kv_load8<KQ>( kv.k, kv.ks, off, kf[u] );
				kv_load8<VQ>( kv.v, kv.vs, off, vf[u] );
			}
		}
		#pragma unroll
		for ( int u = 0; u < U; ++u ) {
			if ( !ok[u] ) continue;
			float dot = 0.0f;
			#pragma unroll
			for ( int j = 0; j < 8; ++j ) dot = fmaf( qv[j], kf[u][j], dot );
			dot = engine::math::warp_sum( dot );
			const float m_new = fmaxf( m_reg, dot );
			const float alpha = expf( m_reg - m_new );
			const float p = expf( dot - m_new );
			#pragma unroll
			for ( int j = 0; j < 8; ++j ) o[j] = alpha * o[j] + p * vf[u][j];
			l_reg = alpha * l_reg + p;
			m_reg = m_new;
		}
	}
	// merge the 8 warps' states: M = max m, o = sum exp( m_w - M ) o_w, l likewise
	__shared__ float s_m[8], s_l[8];
	__shared__ __align__( 16 ) float s_o[8][HD];
	if ( lane == 0 ) {
		s_m[warp] = m_reg;
		s_l[warp] = l_reg;
	}
	#pragma unroll
	for ( int j = 0; j < 8; j += 4 ) *reinterpret_cast<float4*>( &s_o[warp][lane * 8 + j] ) = make_float4( o[j], o[j + 1], o[j + 2], o[j + 3] );
	__syncthreads();
	float M = s_m[0];
	#pragma unroll
	for ( int w = 1; w < 8; ++w ) M = fmaxf( M, s_m[w] );
	float acc = 0.0f, lsum = 0.0f;
	#pragma unroll
	for ( int w = 0; w < 8; ++w ) {
		const float e = expf( s_m[w] - M );
		acc += e * s_o[w][tid];
		lsum += e * s_l[w];
	}
	float* ws = workspace + ( ( static_cast<size_t>( m ) * num_q_heads + head ) * n_chunks + chunk ) * ( ATTN_MAX_HEAD_DIM + 2 );
	if ( tid == 0 ) {
		ws[0] = M;
		ws[1] = lsum;
	}
	ws[2 + tid] = acc;
}

// Tensor-core prefill attention (Volta mma.m8n8k4, FP32 accumulate). A block owns 32 queries (row, head pairs) of one
// kv head and walks the keys in tiles of 64. S = Q K^T: warp (qg, kg) computes a 16 x 16 tile over the full head_dim, the
// four quad-pairs of each mma being its four 8 x 8 tiles. The softmax runs on S staged through shared memory (8 lanes per
// query row), P is written as FP16, and O += P V gives each warp 32 head dimensions (interleaved: d = 32w + dn + 4c so the
// transposed V rows are bank conflict free) for all 32 queries. V is staged transposed so a B fragment (4 consecutive
// keys of one dimension) is one 8-byte load. head_dim 256 only; keys past a query's own position are masked.
// SM_80+ (MMA_SM80): the same tiles and staging on mma.m16n8k16 read from the same shared buffers. S: warp (qg, kg) is one 16-row A
// tile of Q against two 8-key B tiles of K. PV: each warp's 32 dimensions are 32w + 8j + n (j = 0..3), the 32 queries two 16-row tiles.
#define PA_BQ 32
#define PA_BK 64
#define PA_KS 260
#define PA_VS 68
#define PA_SS 68
#define PA_OFF_VT ( PA_BK * PA_KS * 2 )
#define PA_OFF_Q ( PA_OFF_VT + 256 * PA_VS * 2 )
#define PA_OFF_S ( PA_OFF_Q + PA_BQ * PA_KS * 2 )
#define PA_OFF_P ( PA_OFF_S + PA_BQ * PA_SS * 4 )
#define PA_OFF_A ( PA_OFF_P + PA_BQ * PA_VS * 2 )
#define PA_SMEM ( PA_OFF_A + PA_BQ * 12 )

template <KVQ KQ, KVQ VQ, int SP>
__global__ __launch_bounds__( 256 )
void attn_prefill_tc_kernel(
	const half* __restrict__ q,
	const pod::KVRef kv,
	const half* __restrict__ gate,
	half* __restrict__ out,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int count,
	int num_q_heads,
	int num_kv_heads,
	int max_seq,
	float scale,
	float* __restrict__ workspace,
	int nsplit,
	int tile_q, // query slots a block owns: PA_BQ, or G to give every row its own block (rows of distinct slots)
	const int* __restrict__ idx,   // SP: the keys of row r are idx[r * idx_stride + i], i < nkeys[r] (all 0 .. pos when nkeys[r] < 0); tile_q == G
	const int* __restrict__ nkeys,
	int idx_stride,
	int window = 0,   // > 0: a row attends to its last `window` positions only (the row's own included)
	int ring = 0,     // > 0: position p is cache row p % ring (a sliding-window cache of max_seq == ring rows)
	const uint8_t* __restrict__ umask = nullptr   // SP 2: the rows of a block (consecutive rows, one slot) walk their union list idx[blockIdx.y * idx_stride + i],
	                                              // i < nkeys[blockIdx.y]; key i counts for the block's row j when bit j of umask[blockIdx.y * idx_stride + i] is set
) {
	constexpr int HD = 256;
	extern __shared__ __align__( 16 ) unsigned char pa_smem[];
	half* sK = reinterpret_cast<half*>( pa_smem );
	half* sVt = reinterpret_cast<half*>( pa_smem + PA_OFF_VT );
	half* sQ = reinterpret_cast<half*>( pa_smem + PA_OFF_Q );
	float* sS = reinterpret_cast<float*>( pa_smem + PA_OFF_S );
	half* sP = reinterpret_cast<half*>( pa_smem + PA_OFF_P );
	float* sA = reinterpret_cast<float*>( pa_smem + PA_OFF_A );
	float* sM = sA + PA_BQ;
	float* sL = sM + PA_BQ;
	float* sO = reinterpret_cast<float*>( pa_smem );

	const int G = num_q_heads / num_kv_heads;
	const int kvh = blockIdx.x;
	const int q_base = blockIdx.y * tile_q;
	const int q_end = min( q_base + tile_q, count * G );
	const int tid = threadIdx.x;
	const int warp = tid >> 5;
	const int lane = tid & 31;
	const int t = lane & 3;
	const int hi = lane >> 4;
	const int e = t + 4 * hi;
	const int qp = ( lane >> 2 ) & 3;

	const int last_row = ( q_end - 1 ) / G;
	int max_pos = 0, min_pos = 0x7fffffff;
	// SP: max_pos is the last entry of the row's key list (the list position, not the token position)
	const int sp_nk = SP == 1 ? nkeys[q_base / G] : SP == 2 ? nkeys[blockIdx.y] : 0;
	if constexpr ( SP == 1 ) max_pos = ( sp_nk >= 0 ? sp_nk : min( rows->pos[q_base / G] + 1, max_seq ) ) - 1;
	else if constexpr ( SP == 2 ) max_pos = sp_nk - 1;
	else {
		for ( int r = q_base / G; r <= last_row; ++r ) {
			max_pos = max( max_pos, ( rows->bidir && window > 0 ) ? rows->key_end[r] - 1 : rows->pos[r] );
			min_pos = min( min_pos, rows->pos[r] );
		}
		if ( ring == 0 ) max_pos = min( max_pos, max_seq - 1 );
	}
	// The block's keys start at the tile below its earliest row's window
	const int key_lo = ( SP == 0 && window > 0 ) ? ( max( 0, min_pos - window + 1 ) / PA_BK ) * PA_BK : 0;
	const size_t slot_off = static_cast<size_t>( rows->slot[q_base / G] ) * slot_stride;
	const size_t kv_stride = static_cast<size_t>( num_kv_heads ) * HD;
	const size_t kv_base = slot_off + static_cast<size_t>( layer_idx ) * max_seq * kv_stride + static_cast<size_t>( kvh ) * HD;

	// Softmax role: 8 lanes per query row
	const int srow = tid >> 3;
	const int sub = tid & 7;
	const int sqi = q_base + srow;
	const bool svalid = sqi < q_end;
	const int spos = svalid ? ( SP != 0 ? max_pos : ( rows->bidir && window > 0 ) ? rows->key_end[sqi / G] - 1 : rows->pos[sqi / G] ) : -1;   // the row's last key
	const int sp0 = svalid && SP == 0 ? rows->pos[sqi / G] : spos;   // its position (the window counts back from it)
	const int srow_bit = SP == 2 && svalid ? 1 << ( sqi / G - q_base / G ) : 0;   // SP 2: the query's row within the block
	float m_run = -1e30f, l_run = 0.0f;

	for ( int u = tid; u < PA_BQ * ( HD / 8 ); u += 256 ) {
		const int qq = u >> 5, c = u & 31;
		const int qi = q_base + qq;
		uint4 raw = make_uint4( 0, 0, 0, 0 );
		if ( qi < q_end ) {
			raw = *reinterpret_cast<const uint4*>( q + ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * HD + c * 8 );
		}
		uint2* dst = reinterpret_cast<uint2*>( sQ + qq * PA_KS + c * 8 );
		dst[0] = make_uint2( raw.x, raw.y );
		dst[1] = make_uint2( raw.z, raw.w );
	}

	const int s_qg = warp >> 2, s_kg = warp & 3;
	const half* s_arow = sQ + ( s_qg * 16 + 8 * ( qp >> 1 ) + e ) * PA_KS;
	const half* s_brow = sK + ( s_kg * 16 + 8 * ( qp & 1 ) + e ) * PA_KS;
	const half* v_row = sVt + ( 32 * warp + qp + 4 * e ) * PA_VS;
	const half* p_row = sP + e * PA_VS;

#if MMA_SM80
	float acc[2][4][4];   // [query tile][dimension tile][frag_c]
	#pragma unroll
	for ( int i = 0; i < 2; ++i ) {
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			#pragma unroll
			for ( int r = 0; r < 4; ++r ) acc[i][j][r] = 0.0f;
		}
	}
	(void) s_arow; (void) s_brow; (void) v_row; (void) p_row;
#else
	float acc[4][8];
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		#pragma unroll
		for ( int r = 0; r < 8; ++r ) acc[i][r] = 0.0f;
	}
#endif

	// Each thread stages two keys (2 kp) x a 32-byte pair of chunks, twice; the next tile is fetched into registers while
	// the current one is computed on, and V is written transposed two keys at a time
	const int st_kp = tid & 31;
	KVRaw8 pk[2][2][2], pv[2][2][2];
	auto fetch = [&]( int kb ) {
		#pragma unroll
		for ( int ui = 0; ui < 2; ++ui ) {
			#pragma unroll
			for ( int kk = 0; kk < 2; ++kk ) {
				const int key = 2 * st_kp + kk;
				#pragma unroll
				for ( int cc = 0; cc < 2; ++cc ) {
					KVRaw8 k4 = {}, v4 = {};
					if ( kb + key <= max_pos ) {
						const int c = ( ( tid >> 5 ) + 8 * ui ) * 2 + cc;
						int tok = kb + key;
						if constexpr ( SP == 1 ) { if ( sp_nk >= 0 ) tok = idx[static_cast<size_t>( q_base / G ) * idx_stride + kb + key]; }
						else if constexpr ( SP == 2 ) tok = idx[static_cast<size_t>( blockIdx.y ) * idx_stride + kb + key];
						if ( ring > 0 ) tok %= ring;
						const size_t at = kv_base + static_cast<size_t>( tok ) * kv_stride + c * 8;
						k4 = kv_fetch8<KQ>( kv.k, kv.ks, at );
						v4 = kv_fetch8<VQ>( kv.v, kv.vs, at );
					}
					pk[ui][kk][cc] = k4;
					pv[ui][kk][cc] = v4;
				}
			}
		}
	};
	// Split the key tiles over blockIdx.z; a split with no tiles leaves an empty partial for the merge
	const int ntiles = ( max_pos - key_lo + PA_BK ) / PA_BK;
	const int kb0 = key_lo + ( blockIdx.z * ntiles / nsplit ) * PA_BK;
	const int kb1 = key_lo + ( ( blockIdx.z + 1 ) * ntiles / nsplit ) * PA_BK;
	if ( kb0 < kb1 ) fetch( kb0 );

	for ( int kb = kb0; kb < kb1; kb += PA_BK ) {
		#pragma unroll
		for ( int ui = 0; ui < 2; ++ui ) {
			#pragma unroll
			for ( int cc = 0; cc < 2; ++cc ) {
				const int c = ( ( tid >> 5 ) + 8 * ui ) * 2 + cc;
				#pragma unroll
				for ( int kk = 0; kk < 2; ++kk ) {
					const uint4 kh = kv_decode8_h<KQ>( pk[ui][kk][cc] );
					uint2* kd = reinterpret_cast<uint2*>( sK + ( 2 * st_kp + kk ) * PA_KS + c * 8 );
					kd[0] = make_uint2( kh.x, kh.y );
					kd[1] = make_uint2( kh.z, kh.w );
				}
				const uint4 va = kv_decode8_h<VQ>( pv[ui][0][cc] ), vb = kv_decode8_h<VQ>( pv[ui][1][cc] );
				const half* v0 = reinterpret_cast<const half*>( &va );
				const half* v1 = reinterpret_cast<const half*>( &vb );
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					*reinterpret_cast<half2*>( sVt + ( c * 8 + i ) * PA_VS + 2 * st_kp ) = __halves2half2( v0[i], v1[i] );
				}
			}
		}
		__syncthreads();
		if ( kb + PA_BK < kb1 ) fetch( kb + PA_BK );

		// S = Q K^T for this warp's 16 x 16 tile
#if MMA_SM80
		{
			float c[2][4] = {};
			const half* qa = sQ + s_qg * 16 * PA_KS;
			const half* kt = sK + s_kg * 16 * PA_KS;
			#pragma unroll 4
			for ( int ks = 0; ks < HD / 16; ++ks ) {
				uint32_t a[4];
				lds_frag_a( qa + 16 * ks, PA_KS, a );
				#pragma unroll
				for ( int j = 0; j < 2; ++j ) {
					uint32_t b[2];
					lds_frag_b( kt + 8 * j * PA_KS + 16 * ks, PA_KS, b );
					mma16816( c[j], a, b );
				}
			}
			#pragma unroll
			for ( int j = 0; j < 2; ++j ) {
				#pragma unroll
				for ( int r = 0; r < 4; ++r ) {
					sS[( s_qg * 16 + frag_c_row( r, lane ) ) * PA_SS + s_kg * 16 + 8 * j + frag_c_col( r, lane )] = c[j][r];
				}
			}
		}
#else
		{
			float c[8];
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) c[r] = 0.0f;
			#pragma unroll 16
			for ( int ks = 0; ks < HD / 4; ++ks ) {
				const uint2 a = *reinterpret_cast<const uint2*>( s_arow + 4 * ks );
				const uint2 b = *reinterpret_cast<const uint2*>( s_brow + 4 * ks );
				mma884( c, a.x, a.y, b.x, b.y );
			}
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) {
				const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
				const int n = ( r & 1 ) + 2 * ( t >> 1 ) + 4 * ( r >> 2 );
				sS[( s_qg * 16 + 8 * ( qp >> 1 ) + m ) * PA_SS + s_kg * 16 + 8 * ( qp & 1 ) + n] = c[r];
			}
		}
#endif
		__syncthreads();

		// Online softmax of this tile for one query row per 8 lanes
		{
			float sv[8];
			float mx = -1e30f;
			#pragma unroll
			for ( int j = 0; j < 8; ++j ) {
				const int key = kb + sub * 8 + j;
				bool ok = svalid && key <= spos && ( window <= 0 || key > sp0 - window );
				if constexpr ( SP == 2 ) ok = ok && ( umask[static_cast<size_t>( blockIdx.y ) * idx_stride + key] & srow_bit ) != 0;
				sv[j] = ok ? sS[srow * PA_SS + sub * 8 + j] * scale : -1e30f;
				mx = fmaxf( mx, sv[j] );
			}
			#pragma unroll
			for ( int mask = 1; mask < 8; mask <<= 1 ) mx = fmaxf( mx, __shfl_xor_sync( 0xffffffff, mx, mask ) );
			const float m_new = fmaxf( m_run, mx );
			const float alpha = __expf( m_run - m_new );
			float sum = 0.0f;
			half2 ph[4];
			#pragma unroll
			for ( int j = 0; j < 4; ++j ) {
				const float p0 = sv[2 * j] > -1e29f ? __expf( sv[2 * j] - m_new ) : 0.0f;
				const float p1 = sv[2 * j + 1] > -1e29f ? __expf( sv[2 * j + 1] - m_new ) : 0.0f;
				sum += p0 + p1;
				ph[j] = __floats2half2_rn( p0, p1 );
			}
			#pragma unroll
			for ( int mask = 1; mask < 8; mask <<= 1 ) sum += __shfl_xor_sync( 0xffffffff, sum, mask );
			l_run = l_run * alpha + sum;
			m_run = m_new;
			uint2* pd = reinterpret_cast<uint2*>( sP + srow * PA_VS + sub * 8 );
			pd[0] = make_uint2( *reinterpret_cast<uint32_t*>( &ph[0] ), *reinterpret_cast<uint32_t*>( &ph[1] ) );
			pd[1] = make_uint2( *reinterpret_cast<uint32_t*>( &ph[2] ), *reinterpret_cast<uint32_t*>( &ph[3] ) );
			if ( sub == 0 ) sA[srow] = alpha;
		}
		__syncthreads();

		// O = O * alpha + P V for this warp's 32 dimensions
#if MMA_SM80
		#pragma unroll
		for ( int i = 0; i < 2; ++i ) {
			#pragma unroll
			for ( int j = 0; j < 4; ++j ) {
				#pragma unroll
				for ( int r = 0; r < 4; ++r ) acc[i][j][r] *= sA[16 * i + frag_c_row( r, lane )];
			}
		}
		#pragma unroll
		for ( int kk = 0; kk < PA_BK / 16; ++kk ) {
			uint32_t a[2][4];
			#pragma unroll
			for ( int i = 0; i < 2; ++i ) lds_frag_a( sP + 16 * i * PA_VS + 16 * kk, PA_VS, a[i] );
			#pragma unroll
			for ( int j = 0; j < 4; ++j ) {
				uint32_t b[2];
				lds_frag_b( sVt + ( 32 * warp + 8 * j ) * PA_VS + 16 * kk, PA_VS, b );
				#pragma unroll
				for ( int i = 0; i < 2; ++i ) mma16816( acc[i][j], a[i], b );
			}
		}
#else
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) {
				const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
				acc[i][r] *= sA[8 * i + m];
			}
		}
		#pragma unroll
		for ( int kk = 0; kk < PA_BK / 4; ++kk ) {
			const uint2 b = *reinterpret_cast<const uint2*>( v_row + 4 * kk );
			#pragma unroll
			for ( int i = 0; i < 4; ++i ) {
				const uint2 a = *reinterpret_cast<const uint2*>( p_row + 8 * i * PA_VS + 4 * kk );
				mma884( acc[i], a.x, a.y, b.x, b.y );
			}
		}
#endif
		__syncthreads();
	}

	if ( sub == 0 ) {
		sA[srow] = nsplit > 1 ? 1.0f : ( l_run > 0.0f ? 1.0f / l_run : 0.0f );
		sM[srow] = m_run;
		sL[srow] = l_run;
	}
	__syncthreads();
#if MMA_SM80
	#pragma unroll
	for ( int i = 0; i < 2; ++i ) {
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			#pragma unroll
			for ( int r = 0; r < 4; ++r ) {
				const int m = 16 * i + frag_c_row( r, lane );
				sO[m * PA_KS + 32 * warp + 8 * j + frag_c_col( r, lane )] = acc[i][j][r] * sA[m];
			}
		}
	}
#else
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		#pragma unroll
		for ( int r = 0; r < 8; ++r ) {
			const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
			const int n = ( r & 1 ) + 2 * ( t >> 1 ) + 4 * ( r >> 2 );
			sO[( 8 * i + m ) * PA_KS + 32 * warp + qp + 4 * n] = acc[i][r] * sA[8 * i + m];
		}
	}
#endif
	__syncthreads();

	if ( nsplit > 1 ) {
		// Unnormalized partial (m, l, O) for the merge, in the layout of the chunked decode kernel
		for ( int u = tid; u < PA_BQ * HD; u += 256 ) {
			const int qq = u >> 8, d = u & 255;
			const int qi = q_base + qq;
			if ( qi >= q_end ) continue;
			float* ws = workspace + ( ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * nsplit + blockIdx.z ) * ( ATTN_MAX_HEAD_DIM + 2 );
			if ( d == 0 ) {
				ws[0] = sM[qq];
				ws[1] = sL[qq];
			}
			ws[2 + d] = sO[qq * PA_KS + d];
		}
		return;
	}

	if constexpr ( VQ == KVQ::Q4 ) {
		// Undo the per-64 rotation of V
		if ( tid < PA_BQ * 4 ) {
			float* x = sO + ( tid >> 2 ) * PA_KS + ( tid & 3 ) * 64;
			for ( int h = 1; h < 64; h <<= 1 ) {
				for ( int i = 0; i < 64; ++i ) {
					if ( ( i & h ) == 0 ) {
						const float a = x[i], b = x[i | h];
						x[i] = a + b;
						x[i | h] = a - b;
					}
				}
			}
			for ( int i = 0; i < 64; ++i ) x[i] *= 0.125f;
		}
		__syncthreads();
	}

	for ( int u = tid; u < PA_BQ * ( HD / 8 ); u += 256 ) {
		const int qq = u >> 5, c = u & 31;
		const int qi = q_base + qq;
		if ( qi >= q_end ) continue;
		const size_t off = ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * HD + c * 8;
		float sig[8];
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) sig[i] = 1.0f;
		if ( gate != nullptr ) {
			const uint4 graw = *reinterpret_cast<const uint4*>( gate + off );
			const half2* g2 = reinterpret_cast<const half2*>( &graw );
			#pragma unroll
			for ( int i = 0; i < 4; ++i ) {
				const float2 f = __half22float2( g2[i] );
				sig[2 * i] = engine::math::sigmoid( f.x );
				sig[2 * i + 1] = engine::math::sigmoid( f.y );
			}
		}
		const float* o = sO + qq * PA_KS + c * 8;
		uint4 res;
		half2* r2 = reinterpret_cast<half2*>( &res );
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) r2[i] = __floats2half2_rn( o[2 * i] * sig[2 * i], o[2 * i + 1] * sig[2 * i + 1] );
		*reinterpret_cast<uint4*>( out + off ) = res;
	}
}

#if !MMA_SM80
// head_dim 512 (Gemma 4's full-attention layers) on the same tiles and shared buffers: Q and K are staged one 256-dimension half at a time and
// S accumulates over both halves; after the softmax each V half is staged in turn into its own set of accumulators. No register prefetch of the
// next tile (the halves reuse the buffers). Volta mma.m8n8k4 only (other builds take the decode kernel for head_dim 512).
template <KVQ KQ, KVQ VQ>
__global__ __launch_bounds__( 256 )
void attn_prefill_tc512_kernel(
	const half* __restrict__ q,
	const pod::KVRef kv,
	const half* __restrict__ gate,
	half* __restrict__ out,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* __restrict__ rows,
	int count,
	int num_q_heads,
	int num_kv_heads,
	int max_seq,
	float scale,
	float* __restrict__ workspace,
	int nsplit,
	int tile_q,
	int window,
	int ring
) {
	constexpr int HD = 512, HH = 256;
	extern __shared__ __align__( 16 ) unsigned char pa_smem[];
	half* sK = reinterpret_cast<half*>( pa_smem );
	half* sVt = reinterpret_cast<half*>( pa_smem + PA_OFF_VT );
	half* sQ = reinterpret_cast<half*>( pa_smem + PA_OFF_Q );
	float* sS = reinterpret_cast<float*>( pa_smem + PA_OFF_S );
	half* sP = reinterpret_cast<half*>( pa_smem + PA_OFF_P );
	float* sA = reinterpret_cast<float*>( pa_smem + PA_OFF_A );
	float* sM = sA + PA_BQ;
	float* sL = sM + PA_BQ;
	float* sO = reinterpret_cast<float*>( pa_smem );

	const int G = num_q_heads / num_kv_heads;
	const int kvh = blockIdx.x;
	const int q_base = blockIdx.y * tile_q;
	const int q_end = min( q_base + tile_q, count * G );
	const int tid = threadIdx.x;
	const int warp = tid >> 5;
	const int lane = tid & 31;
	const int t = lane & 3;
	const int hi = lane >> 4;
	const int e = t + 4 * hi;
	const int qp = ( lane >> 2 ) & 3;

	const int last_row = ( q_end - 1 ) / G;
	int max_pos = 0, min_pos = 0x7fffffff;
	for ( int r = q_base / G; r <= last_row; ++r ) {
		max_pos = max( max_pos, ( rows->bidir && window > 0 ) ? rows->key_end[r] - 1 : rows->pos[r] );
		min_pos = min( min_pos, rows->pos[r] );
	}
	if ( ring == 0 ) max_pos = min( max_pos, max_seq - 1 );
	const int key_lo = window > 0 ? ( max( 0, min_pos - window + 1 ) / PA_BK ) * PA_BK : 0;
	const size_t slot_off = static_cast<size_t>( rows->slot[q_base / G] ) * slot_stride;
	const size_t kv_stride = static_cast<size_t>( num_kv_heads ) * HD;
	const size_t kv_base = slot_off + static_cast<size_t>( layer_idx ) * max_seq * kv_stride + static_cast<size_t>( kvh ) * HD;

	const int srow = tid >> 3;
	const int sub = tid & 7;
	const int sqi = q_base + srow;
	const bool svalid = sqi < q_end;
	const int spos = svalid ? ( ( rows->bidir && window > 0 ) ? rows->key_end[sqi / G] - 1 : rows->pos[sqi / G] ) : -1;   // the row's last key
	const int sp0 = svalid ? rows->pos[sqi / G] : -1;   // its position (the window counts back from it)
	float m_run = -1e30f, l_run = 0.0f;

	const int s_qg = warp >> 2, s_kg = warp & 3;
	const half* s_arow = sQ + ( s_qg * 16 + 8 * ( qp >> 1 ) + e ) * PA_KS;
	const half* s_brow = sK + ( s_kg * 16 + 8 * ( qp & 1 ) + e ) * PA_KS;
	const half* v_row = sVt + ( 32 * warp + qp + 4 * e ) * PA_VS;
	const half* p_row = sP + e * PA_VS;

	float acc[2][4][8];
	#pragma unroll
	for ( int h = 0; h < 2; ++h ) {
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) acc[h][i][r] = 0.0f;
		}
	}

	auto stage_q = [&]( int h ) {
		for ( int u = tid; u < PA_BQ * ( HH / 8 ); u += 256 ) {
			const int qq = u >> 5, c = u & 31;
			const int qi = q_base + qq;
			uint4 raw = make_uint4( 0, 0, 0, 0 );
			if ( qi < q_end ) raw = *reinterpret_cast<const uint4*>( q + ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * HD + h * HH + c * 8 );
			uint2* dst = reinterpret_cast<uint2*>( sQ + qq * PA_KS + c * 8 );
			dst[0] = make_uint2( raw.x, raw.y );
			dst[1] = make_uint2( raw.z, raw.w );
		}
	};
	// thread stages keys 2 st_kp, 2 st_kp + 1 for chunks c = ( warp + 8 ui ) * 2 + cc of the half
	const int st_kp = tid & 31;
	auto key_at = [&]( int kb, int key, int h, int c ) {
		int tok = kb + key;
		if ( ring > 0 ) tok %= ring;
		return kv_base + static_cast<size_t>( tok ) * kv_stride + h * HH + c * 8;
	};
	auto stage_k = [&]( int kb, int h ) {
		#pragma unroll
		for ( int ui = 0; ui < 2; ++ui ) {
			#pragma unroll
			for ( int cc = 0; cc < 2; ++cc ) {
				const int c = ( warp + 8 * ui ) * 2 + cc;
				#pragma unroll
				for ( int kk = 0; kk < 2; ++kk ) {
					const int key = 2 * st_kp + kk;
					KVRaw8 k4 = {};
					if ( kb + key <= max_pos ) k4 = kv_fetch8<KQ>( kv.k, kv.ks, key_at( kb, key, h, c ) );
					const uint4 kh = kv_decode8_h<KQ>( k4 );
					uint2* kd = reinterpret_cast<uint2*>( sK + key * PA_KS + c * 8 );
					kd[0] = make_uint2( kh.x, kh.y );
					kd[1] = make_uint2( kh.z, kh.w );
				}
			}
		}
	};
	auto stage_v = [&]( int kb, int h ) {
		#pragma unroll
		for ( int ui = 0; ui < 2; ++ui ) {
			#pragma unroll
			for ( int cc = 0; cc < 2; ++cc ) {
				const int c = ( warp + 8 * ui ) * 2 + cc;
				KVRaw8 r0 = {}, r1 = {};
				if ( kb + 2 * st_kp <= max_pos ) r0 = kv_fetch8<VQ>( kv.v, kv.vs, key_at( kb, 2 * st_kp, h, c ) );
				if ( kb + 2 * st_kp + 1 <= max_pos ) r1 = kv_fetch8<VQ>( kv.v, kv.vs, key_at( kb, 2 * st_kp + 1, h, c ) );
				const uint4 va = kv_decode8_h<VQ>( r0 ), vb = kv_decode8_h<VQ>( r1 );
				const half* v0 = reinterpret_cast<const half*>( &va );
				const half* v1 = reinterpret_cast<const half*>( &vb );
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) *reinterpret_cast<half2*>( sVt + ( c * 8 + i ) * PA_VS + 2 * st_kp ) = __halves2half2( v0[i], v1[i] );
			}
		}
	};

	const int ntiles = ( max_pos - key_lo + PA_BK ) / PA_BK;
	const int kb0 = key_lo + ( blockIdx.z * ntiles / nsplit ) * PA_BK;
	const int kb1 = key_lo + ( ( blockIdx.z + 1 ) * ntiles / nsplit ) * PA_BK;

	for ( int kb = kb0; kb < kb1; kb += PA_BK ) {
		// S = Q K^T over both halves
		float c8[8];
		#pragma unroll
		for ( int r = 0; r < 8; ++r ) c8[r] = 0.0f;
		for ( int h = 0; h < 2; ++h ) {
			stage_q( h );
			stage_k( kb, h );
			__syncthreads();
			#pragma unroll 16
			for ( int ks = 0; ks < HH / 4; ++ks ) {
				const uint2 a = *reinterpret_cast<const uint2*>( s_arow + 4 * ks );
				const uint2 b = *reinterpret_cast<const uint2*>( s_brow + 4 * ks );
				mma884( c8, a.x, a.y, b.x, b.y );
			}
			__syncthreads();
		}
		#pragma unroll
		for ( int r = 0; r < 8; ++r ) {
			const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
			const int n = ( r & 1 ) + 2 * ( t >> 1 ) + 4 * ( r >> 2 );
			sS[( s_qg * 16 + 8 * ( qp >> 1 ) + m ) * PA_SS + s_kg * 16 + 8 * ( qp & 1 ) + n] = c8[r];
		}
		__syncthreads();

		// Online softmax of this tile, one query row per 8 lanes
		{
			float sv[8];
			float mx = -1e30f;
			#pragma unroll
			for ( int j = 0; j < 8; ++j ) {
				const int key = kb + sub * 8 + j;
				const bool ok = svalid && key <= spos && ( window <= 0 || key > sp0 - window );
				sv[j] = ok ? sS[srow * PA_SS + sub * 8 + j] * scale : -1e30f;
				mx = fmaxf( mx, sv[j] );
			}
			#pragma unroll
			for ( int mask = 1; mask < 8; mask <<= 1 ) mx = fmaxf( mx, __shfl_xor_sync( 0xffffffff, mx, mask ) );
			const float m_new = fmaxf( m_run, mx );
			const float alpha = __expf( m_run - m_new );
			float sum = 0.0f;
			half2 ph[4];
			#pragma unroll
			for ( int j = 0; j < 4; ++j ) {
				const float p0 = sv[2 * j] > -1e29f ? __expf( sv[2 * j] - m_new ) : 0.0f;
				const float p1 = sv[2 * j + 1] > -1e29f ? __expf( sv[2 * j + 1] - m_new ) : 0.0f;
				sum += p0 + p1;
				ph[j] = __floats2half2_rn( p0, p1 );
			}
			#pragma unroll
			for ( int mask = 1; mask < 8; mask <<= 1 ) sum += __shfl_xor_sync( 0xffffffff, sum, mask );
			l_run = l_run * alpha + sum;
			m_run = m_new;
			uint2* pd = reinterpret_cast<uint2*>( sP + srow * PA_VS + sub * 8 );
			pd[0] = make_uint2( *reinterpret_cast<uint32_t*>( &ph[0] ), *reinterpret_cast<uint32_t*>( &ph[1] ) );
			pd[1] = make_uint2( *reinterpret_cast<uint32_t*>( &ph[2] ), *reinterpret_cast<uint32_t*>( &ph[3] ) );
			if ( sub == 0 ) sA[srow] = alpha;
		}
		__syncthreads();

		// O_h = O_h * alpha + P V_h, each half's 32 dimensions per warp
		#pragma unroll
		for ( int h = 0; h < 2; ++h ) {
			stage_v( kb, h );
			__syncthreads();
			#pragma unroll
			for ( int i = 0; i < 4; ++i ) {
				#pragma unroll
				for ( int r = 0; r < 8; ++r ) {
					const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
					acc[h][i][r] *= sA[8 * i + m];
				}
			}
			#pragma unroll
			for ( int kk = 0; kk < PA_BK / 4; ++kk ) {
				const uint2 b = *reinterpret_cast<const uint2*>( v_row + 4 * kk );
				#pragma unroll
				for ( int i = 0; i < 4; ++i ) {
					const uint2 a = *reinterpret_cast<const uint2*>( p_row + 8 * i * PA_VS + 4 * kk );
					mma884( acc[h][i], a.x, a.y, b.x, b.y );
				}
			}
			__syncthreads();
		}
	}

	if ( sub == 0 ) {
		sA[srow] = nsplit > 1 ? 1.0f : ( l_run > 0.0f ? 1.0f / l_run : 0.0f );
		sM[srow] = m_run;
		sL[srow] = l_run;
	}
	__syncthreads();
	#pragma unroll
	for ( int h = 0; h < 2; ++h ) {
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) {
				const int m = ( t & 1 ) + 2 * ( ( r >> 1 ) & 1 ) + 4 * hi;
				const int n = ( r & 1 ) + 2 * ( t >> 1 ) + 4 * ( r >> 2 );
				sO[( 8 * i + m ) * PA_KS + 32 * warp + qp + 4 * n] = acc[h][i][r] * sA[8 * i + m];
			}
		}
		__syncthreads();
		if ( nsplit > 1 ) {
			for ( int u = tid; u < PA_BQ * HH; u += 256 ) {
				const int qq = u >> 8, d = u & 255;
				const int qi = q_base + qq;
				if ( qi >= q_end ) continue;
				float* ws = workspace + ( ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * nsplit + blockIdx.z ) * ( ATTN_MAX_HEAD_DIM + 2 );
				if ( d == 0 && h == 0 ) {
					ws[0] = sM[qq];
					ws[1] = sL[qq];
				}
				ws[2 + h * HH + d] = sO[qq * PA_KS + d];
			}
		}
		else {
			if constexpr ( VQ == KVQ::Q4 ) {
				if ( tid < PA_BQ * 4 ) {
					float* x = sO + ( tid >> 2 ) * PA_KS + ( tid & 3 ) * 64;
					for ( int hh = 1; hh < 64; hh <<= 1 ) {
						for ( int i = 0; i < 64; ++i ) {
							if ( ( i & hh ) == 0 ) {
								const float a = x[i], b = x[i | hh];
								x[i] = a + b;
								x[i | hh] = a - b;
							}
						}
					}
					for ( int i = 0; i < 64; ++i ) x[i] *= 0.125f;
				}
				__syncthreads();
			}
			for ( int u = tid; u < PA_BQ * ( HH / 8 ); u += 256 ) {
				const int qq = u >> 5, c = u & 31;
				const int qi = q_base + qq;
				if ( qi >= q_end ) continue;
				const size_t off = ( static_cast<size_t>( qi / G ) * num_q_heads + kvh * G + qi % G ) * HD + h * HH + c * 8;
				float sig[8];
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) sig[i] = 1.0f;
				if ( gate != nullptr ) {
					const uint4 graw = *reinterpret_cast<const uint4*>( gate + off );
					const half2* g2 = reinterpret_cast<const half2*>( &graw );
					#pragma unroll
					for ( int i = 0; i < 4; ++i ) {
						const float2 f = __half22float2( g2[i] );
						sig[2 * i] = engine::math::sigmoid( f.x );
						sig[2 * i + 1] = engine::math::sigmoid( f.y );
					}
				}
				const float* o = sO + qq * PA_KS + c * 8;
				uint4 res;
				half2* r2 = reinterpret_cast<half2*>( &res );
				#pragma unroll
				for ( int i = 0; i < 4; ++i ) r2[i] = __floats2half2_rn( o[2 * i] * sig[2 * i], o[2 * i + 1] * sig[2 * i + 1] );
				*reinterpret_cast<uint4*>( out + off ) = res;
			}
		}
		__syncthreads();
	}
}
#endif

template <int D>
__global__ void attn_reduce_kernel(
	const float* __restrict__ workspace,
	const half* __restrict__ gate,
	half* __restrict__ output,
	int num_q_heads,
	int n_chunks,
	int vrot
) {
	const int token_idx = blockIdx.y;
	const int q_head = blockIdx.x;
	const int tid = threadIdx.x;
	if ( q_head >= num_q_heads || tid >= D ) return;

	const float* ws_base = workspace + ( static_cast<size_t>( token_idx ) * num_q_heads + q_head ) * n_chunks * ( ATTN_MAX_HEAD_DIM + 2 );

	// The chunks' maxima first (one pass, in parallel), then every chunk's weight exp(m_c - m) is known and the weighted sum has no
	// dependency chain through the loads
	__shared__ float s_w[ATTN_MAX_CHUNKS];
	__shared__ float s_m;
	for ( int c = tid; c < n_chunks; c += D ) {
		const float* ws_c = ws_base + static_cast<size_t>( c ) * ( ATTN_MAX_HEAD_DIM + 2 );
		s_w[c] = ws_c[1] == 0.0f ? -1e30f : ws_c[0];
	}
	__syncthreads();
	if ( tid == 0 ) {
		float m = -1e30f;
		for ( int c = 0; c < n_chunks; ++c ) m = fmaxf( m, s_w[c] );
		s_m = m;
	}
	__syncthreads();
	const float m_acc = s_m;
	float l_acc = 0.0f;
	float o_acc = 0.0f;
	#pragma unroll 8
	for ( int c = 0; c < n_chunks; ++c ) {
		const float* ws_c = ws_base + static_cast<size_t>( c ) * ( ATTN_MAX_HEAD_DIM + 2 );
		const float l_c = ws_c[1];
		const float w = l_c == 0.0f ? 0.0f : __expf( ws_c[0] - m_acc );
		o_acc = fmaf( w, ws_c[2 + tid], o_acc );
		l_acc = fmaf( w, l_c, l_acc );
	}

	float inv_l = ( l_acc > 0.0f ) ? ( 1.0f / l_acc ) : 0.0f;
	float val = o_acc * inv_l;
	if ( vrot ) {
		__shared__ float s_rot[D];
		val = kv_fwht64_block( val, tid, s_rot );
	}
	float sig = 1.0f;
	if ( gate != nullptr ) {
		size_t g_off = ( static_cast<size_t>( token_idx ) * num_q_heads + q_head ) * D + tid;
		float g_val = __half2float( gate[g_off] );
		sig = engine::math::sigmoid( g_val );
	}
	size_t out_off = ( static_cast<size_t>( token_idx ) * num_q_heads + q_head ) * D + tid;
	output[out_off] = __float2half_rn( val * sig );
}

#if defined(USE_ROCM)
#include "../../../kernels/rocm/attn_wmma.cuh"
#include "../../../kernels/rocm/attn_decode_rdna.cuh"
#endif

} // namespace

void Attention::unpack_q_gate(
	const pod::TensorView& q_gate,
	pod::TensorView& q,
	pod::TensorView& gate,
	int num_q_heads,
	int head_dim,
	cudaStream_t stream
) {
	int M = ( q_gate.ndim >= 2 && q_gate.shape[0] > 0 ) ? q_gate.shape[0] : 1;
	dim3 grid( num_q_heads, M );
	dim3 block( head_dim );
	unpack_q_gate_kernel<<<grid, block, 0, stream>>>(
		q_gate.ptr<const half>(),
		q.ptr<half>(),
		gate.ptr<half>(),
		num_q_heads,
		head_dim,
		M
	);
}

namespace {

template <KVQ Q>
void launch_kv_store( void* data, void* scales, const half* src, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int total_elems, int max_seq, int ring, cudaStream_t stream ) {
	constexpr int U = kv_unit<Q>();
	ENGINE_ASSERT( total_elems % U == 0, "KV store: row width must be a multiple of the quantization group" );
	const int units = ( total_elems / U ) * count;
	kv_store_kernel<Q><<<( units + 127 ) / 128, 128, 0, stream>>>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring );
}

void kv_store_dispatch( KVQ q, void* data, void* scales, const half* src, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int total_elems, int max_seq, int ring, cudaStream_t stream ) {
	switch ( q ) {
		case KVQ::F16: launch_kv_store<KVQ::F16>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring, stream ); break;
		case KVQ::E5M2: launch_kv_store<KVQ::E5M2>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring, stream ); break;
		case KVQ::I8: launch_kv_store<KVQ::I8>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring, stream ); break;
		case KVQ::Q4: launch_kv_store<KVQ::Q4>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring, stream ); break;
		case KVQ::FP4: launch_kv_store<KVQ::FP4>( data, scales, src, slot_stride, layer_idx, d_rows, count, total_elems, max_seq, ring, stream ); break;
	}
}

// Instantiated combinations: (F16, F16), (E5M2, E5M2), (I8, Q4), (FP4, FP4)
#define KV_DISPATCH( KQV, VQV, CALL ) \
	if ( kv.kq == KVQ::F16 && kv.vq == KVQ::F16 ) { constexpr KVQ KQV = KVQ::F16; constexpr KVQ VQV = KVQ::F16; CALL; } \
	else if ( kv.kq == KVQ::E5M2 && kv.vq == KVQ::E5M2 ) { constexpr KVQ KQV = KVQ::E5M2; constexpr KVQ VQV = KVQ::E5M2; CALL; } \
	else if ( kv.kq == KVQ::I8 && kv.vq == KVQ::Q4 ) { constexpr KVQ KQV = KVQ::I8; constexpr KVQ VQV = KVQ::Q4; CALL; } \
	else if ( kv.kq == KVQ::FP4 && kv.vq == KVQ::FP4 ) { constexpr KVQ KQV = KVQ::FP4; constexpr KVQ VQV = KVQ::FP4; CALL; } \
	else { ENGINE_ASSERT( false, "Attention: unsupported KV format pair" ); }

// Attention::norm_rope_store in one launch: a block per (head, row) of the queries, then of the KV heads, with the arithmetic and FP16 rounding
// points of the head norm (rms_norm_heads_kernel), rotary (rope_kernel, halves) and store (kv_store_kernel) kernels it replaces. A KV block
// normalizes its K head (k_norm) and V head (unweighted), rotates K, writes both back and stores them into the cache.
template <KVQ KQ, KVQ VQ>
__global__ __launch_bounds__( 512 )
void norm_rope_store_kernel( half* __restrict__ q, half* __restrict__ k, half* __restrict__ v, const half* __restrict__ q_norm, const half* __restrict__ k_norm,
	float eps, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, int rot_pairs, float freq_base, const pod::KVRef kv, size_t slot_stride,
	int layer_idx, const pod::BatchRows* __restrict__ rows, int max_seq ) {
	__shared__ __align__( 16 ) half s_a[512];
	__shared__ __align__( 16 ) half s_b[512];
	const int hb = blockIdx.x, m = blockIdx.y, tid = threadIdx.x;
	const bool is_q = hb < num_q_heads;
	const int h = is_q ? hb : hb - num_q_heads;
	half* a_ptr = is_q ? q + ( static_cast<size_t>( m ) * num_q_heads + h ) * head_dim : k + ( static_cast<size_t>( m ) * num_kv_heads + h ) * head_dim;
	half* v_ptr = is_q ? nullptr : v + ( static_cast<size_t>( m ) * num_kv_heads + h ) * head_dim;
	const float val = __half2float( a_ptr[tid] );
	const float inv = rsqrtf( engine::math::block_sum<16>( val * val ) / static_cast<float>( head_dim ) + eps );
	const half* w = is_q ? q_norm : k_norm;
	const float wv = w != nullptr ? __half2float( w[tid] ) : 1.0f;
	s_a[tid] = __float2half_rn( val * wv * inv );
	if ( !is_q ) {
		const float raw = __half2float( v_ptr[tid] );
		__syncthreads();   // block_sum's warp totals are reused
		const float inv_v = rsqrtf( engine::math::block_sum<16>( raw * raw ) / static_cast<float>( head_dim ) + eps );
		s_b[tid] = __float2half_rn( raw * 1.0f * inv_v );
	}
	__syncthreads();
	// rotary over the first rot_pairs pairs (i, i + rot_dim / 2), or all rot_dim / 2
	const int pairs = rot_pairs > 0 ? rot_pairs : rot_dim / 2, half_rot = rot_dim / 2;
	const int i = tid < half_rot ? tid : tid - half_rot;
	half outv = s_a[tid];
	if ( tid < rot_dim && i < pairs ) {
		int pos = rows->pos[m];
		if ( rows->mrope ) {
			const int comp = ( i % 3 == 1 && i < 33 ) ? 1 : ( ( i % 3 == 2 && i < 30 ) ? 2 : 0 );
			pos = rows->rope_pos[comp][m];
		}
		float cos_val, sin_val;
		engine::math::rope_cos_sin<true>( pos, i, rot_dim, freq_base, cos_val, sin_val );
		const float a = __half2float( s_a[i] ), b = __half2float( s_a[i + half_rot] );
		outv = tid < half_rot ? __float2half_rn( a * cos_val - b * sin_val ) : __float2half_rn( a * sin_val + b * cos_val );
	}
	a_ptr[tid] = outv;
	if ( is_q ) return;
	v_ptr[tid] = s_b[tid];
	__syncthreads();   // the rotary reads of s_a are done
	s_a[tid] = outv;
	__syncthreads();
	const int total_elems = num_kv_heads * head_dim, pos = rows->pos[m];
	const size_t row0 = static_cast<size_t>( rows->slot[m] ) * slot_stride + ( static_cast<size_t>( layer_idx ) * max_seq + ( kv.ring > 0 ? pos % kv.ring : pos ) ) * total_elems +
		static_cast<size_t>( h ) * head_dim;
	if ( tid < head_dim / kv_unit<KQ>() ) kv_store_unit<KQ>( kv.k, kv.ks, row0 + static_cast<size_t>( tid ) * kv_unit<KQ>(), s_a + tid * kv_unit<KQ>() );
	if ( tid < head_dim / kv_unit<VQ>() ) kv_store_unit<VQ>( kv.v, kv.vs, row0 + static_cast<size_t>( tid ) * kv_unit<VQ>(), s_b + tid * kv_unit<VQ>() );
}

} // namespace

void Attention::store_kv_cache(
	const pod::KVRef& kv,
	const pod::TensorView& k,
	const pod::TensorView& v,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* d_rows,
	int count,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	cudaStream_t stream
) {
	const int total_elems = num_kv_heads * head_dim;
	ENGINE_ASSERT( kv.ring == 0 || kv.ring == max_seq, "Attention::store_kv_cache: a ring cache has max_seq rows per layer" );
	kv_store_dispatch( kv.kq, kv.k, kv.ks, k.ptr<const half>(), slot_stride, layer_idx, d_rows, count, total_elems, max_seq, kv.ring, stream );
	kv_store_dispatch( kv.vq, kv.v, kv.vs, v.ptr<const half>(), slot_stride, layer_idx, d_rows, count, total_elems, max_seq, kv.ring, stream );
}

void Attention::forward_decode(
	const pod::KVRef& kv,
	const pod::TensorView& q,
	const pod::TensorView& gate,
	pod::TensorView& out,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* d_rows,
	int count,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	cudaStream_t stream,
	float scale_override,
	int window
) {
	ENGINE_ASSERT( head_dim <= ATTN_MAX_HEAD_DIM, "Attention::forward_decode: head_dim at most 512" );
	ENGINE_ASSERT( kv.ring == 0 || ( window > 0 && window <= kv.ring && kv.ring == max_seq ), "Attention::forward_decode: a ring cache holds a sliding window of max_seq rows" );
	// Keys per chunk: one page, doubled until the key range fits the workspace's chunk capacity, for the rows and heads of a batch
	const int batch_rows = MIN( count, pod::MAX_BATCH );
	int chunk_len = ATTN_PAGE_SIZE;
	while ( ( max_seq + chunk_len - 1 ) / chunk_len > ATTN_MAX_CHUNKS ||
		static_cast<size_t>( ( max_seq + chunk_len - 1 ) / chunk_len ) * batch_rows * num_q_heads > static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS ) chunk_len *= 2;
	const float scale = scale_override > 0.0f ? scale_override : 1.0f / sqrtf( static_cast<float>( head_dim ) );

	// Position-independent grid: one chunk per page of the full window (graph-capturable)
	const int n_chunks = MAX( 1, ( max_seq + chunk_len - 1 ) / chunk_len );
	ENGINE_ASSERT( n_chunks == 1 || head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512,
		"Attention::forward_decode: a window over several chunks needs head_dim 64, 128, 256 or 512 (the partials' reduce)" );
	float* workspace = attn_workspace_ptr();
	const half* gate_ptr = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
	const size_t row_elems = static_cast<size_t>( num_q_heads ) * head_dim;
	ENGINE_ASSERT( kv.vq != KVQ::Q4 || head_dim % 64 == 0, "Attention::forward_decode: Q4 values need head_dim % 64 == 0" );
	const int vrot = kv.vq == KVQ::Q4 ? 1 : 0;

	// The partial-result workspace holds MAX_BATCH rows; larger counts (a GLM prefill chunk) run in row batches
	for ( int row0 = 0; row0 < count; row0 += pod::MAX_BATCH ) {
		const int M = MIN( pod::MAX_BATCH, count - row0 );
		const half* g = gate_ptr ? gate_ptr + row0 * row_elems : nullptr;
		half* o = out.ptr<half>() + row0 * row_elems;
		#define LAUNCH_DECODE() attn_chunked_paged_kernel<KQ_, VQ_><<<dim3( num_q_heads, M, n_chunks ), dim3( head_dim ), 0, stream>>>( \
			q.ptr<const half>() + row0 * row_elems, kv, g, o, workspace, slot_stride, layer_idx, d_rows, \
			num_q_heads, num_kv_heads, head_dim, max_seq, n_chunks, chunk_len, row0, scale, window )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_DECODE() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_DECODE
		if ( n_chunks > 1 ) {
			const dim3 red_grid( num_q_heads, M );
			const dim3 red_block( head_dim );
			if ( head_dim == 512 ) attn_reduce_kernel<512><<<red_grid, red_block, 0, stream>>>( workspace, g, o, num_q_heads, n_chunks, vrot );
			else if ( head_dim == 256 ) attn_reduce_kernel<256><<<red_grid, red_block, 0, stream>>>( workspace, g, o, num_q_heads, n_chunks, vrot );
			else if ( head_dim == 128 ) attn_reduce_kernel<128><<<red_grid, red_block, 0, stream>>>( workspace, g, o, num_q_heads, n_chunks, vrot );
			else attn_reduce_kernel<64><<<red_grid, red_block, 0, stream>>>( workspace, g, o, num_q_heads, n_chunks, vrot );
		}
	}
}

void Attention::forward_prefill(
	const pod::KVRef& kv,
	const pod::TensorView& q,
	const pod::TensorView& gate,
	pod::TensorView& out,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* d_rows,
	int count,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	cudaStream_t stream,
	int key_hint,
	bool per_row,
	float scale_override,
	int window
) {
#if MMA_SM80 || defined(USE_ROCM)
	if ( head_dim == 512 ) {
		// no tensor-core kernel for head_dim 512 on these builds: the decode kernel (same arguments and result)
		forward_decode( kv, q, gate, out, slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, head_dim, max_seq, stream, scale_override, window );
		return;
	}
#endif
	ENGINE_ASSERT( ( head_dim == 256 || head_dim == 512 ) && num_q_heads % num_kv_heads == 0, "Attention::forward_prefill: head_dim 256 or 512 and GQA only" );
	ENGINE_ASSERT( kv.ring == 0 || ( window > 0 && window <= kv.ring && kv.ring == max_seq ), "Attention::forward_prefill: a ring cache holds a sliding window of max_seq rows" );
	// a window bounds the keys a chunk reads: size the split by them
	if ( window > 0 ) key_hint = key_hint > 0 ? MIN( key_hint, window + count ) : window + count;
#if defined(USE_ROCM)
	if ( window > 0 || kv.ring > 0 || scale_override > 0.0f ) {
		// the RDNA kernels have no windows, rings or scale overrides: the decode kernel (same arguments and result)
		forward_decode( kv, q, gate, out, slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, head_dim, max_seq, stream, scale_override, window );
		return;
	}
	// The tiled kernel stages ~96 KB of shared memory; RDNA grants a workgroup 64 KB. The WMMA kernel fits in 64 KB
	if ( PA_SMEM > rocm_smem_optin_max() ) {
		(void) key_hint;
		const float scale_w = 1.0f / sqrtf( static_cast<float>( head_dim ) );
		const int Gw = num_q_heads / num_kv_heads;
		// Decode rows of distinct slots, or one row: the decode kernel reads each key once for the kv head's query heads. Rows of one slot
		// (a verify block) stay on the WMMA kernel, which shares the K/V tiles across them. 32 splits for one row; rows of distinct slots
		// split until about 384 blocks (attention test on a 7900 XTX). exact_rows: up to 16 decode rows of several slots (auto) and a slot's
		// verify rows (all) on the decode kernel with one row's 32 splits, so each row sums its keys as it does alone. The rows of distinct
		// slots cost nothing more (27B NVFP4, two slots: +0.7%); a verify block gives up the WMMA kernel's shared K / V reads (27B MTP at a
		// 15K-token context 82.7 -> 76.2 tok/s, level at short ones)
		static const int exact = engine::runtime::exact_rows_level();
		const bool exact_rows = count <= 16 && key_hint == 0 && exact >= ( per_row ? 1 : 2 );
		if ( ( per_row || count == 1 || exact_rows ) && Gw <= AD_GMAX ) {
			const int nsplit = count == 1 || exact_rows ? 32 : MIN( ATTN_MAX_CHUNKS, MAX( 8, ( 384 + num_kv_heads * count - 1 ) / ( num_kv_heads * count ) ) );
			ENGINE_ASSERT( static_cast<size_t>( count ) * num_q_heads * nsplit <= static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS, "Attention::forward_prefill: workspace" );
			float* ws_d = attn_workspace_ptr();
			#define LAUNCH_AD() attn_decode_rdna_kernel<KQ_, VQ_><<<dim3( num_kv_heads, count, nsplit ), 32 * AD_W, 0, stream>>>( q.ptr<const half>(), kv, \
				slot_stride, layer_idx, d_rows, num_q_heads, num_kv_heads, max_seq, scale_w, ws_d, nsplit )
			#define KQ_ KQV_
			#define VQ_ VQV_
			KV_DISPATCH( KQV_, VQV_, LAUNCH_AD() )
			#undef KQ_
			#undef VQ_
			#undef LAUNCH_AD
			attn_reduce_kernel<256><<<dim3( num_q_heads, count ), 256, 0, stream>>>( ws_d, gate.data != nullptr ? gate.ptr<const half>() : nullptr,
				out.ptr<half>(), num_q_heads, nsplit, kv.vq == KVQ::Q4 ? 1 : 0 );
			return;
		}
		const int tile_w = per_row ? Gw : WM_BQ;
		const int base_w = num_kv_heads * ( ( count * Gw + tile_w - 1 ) / tile_w );
		int nsplit_w = 1;
		// Up to 64 key slices while the query tiles alone leave the device under four blocks per CU (a verify block at 32K context: 1.2 ms
		// of 42.8 faster than 32), no more than the workspace holds for these rows
		if ( base_w < 96 ) nsplit_w = MIN( ( 384 + base_w - 1 ) / base_w, 64 );
		nsplit_w = MAX( 1, MIN( nsplit_w, ATTN_MAX_ROW_HEADS * ATTN_MAX_CHUNKS / ( count * num_q_heads ) ) );
		if ( key_hint > 0 ) nsplit_w = MAX( 1, MIN( nsplit_w, key_hint / ( 4 * WM_BK ) ) );
		ENGINE_ASSERT( static_cast<size_t>( count ) * num_q_heads * nsplit_w <= static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS, "Attention::forward_prefill: workspace" );
		float* ws_w = attn_workspace_ptr();
		const dim3 grid_w( num_kv_heads, ( count * Gw + tile_w - 1 ) / tile_w, nsplit_w );
		const half* gate_w = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
		#define LAUNCH_WMMA() do { \
			CUDA_CHECK( cudaFuncSetAttribute( attn_wmma_kernel<KQ_, VQ_>, cudaFuncAttributeMaxDynamicSharedMemorySize, WM_SMEM ) ); \
			attn_wmma_kernel<KQ_, VQ_><<<grid_w, 32 * WM_W, WM_SMEM, stream>>>( q.ptr<const half>(), kv, gate_w, out.ptr<half>(), slot_stride, layer_idx, d_rows, \
				count, num_q_heads, num_kv_heads, max_seq, scale_w, ws_w, nsplit_w, tile_w ); \
		} while ( 0 )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_WMMA() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_WMMA
		if ( nsplit_w > 1 ) {
			const int vrot_w = kv.vq == KVQ::Q4 ? 1 : 0;
			attn_reduce_kernel<256><<<dim3( num_q_heads, count ), 256, 0, stream>>>( ws_w, gate_w, out.ptr<half>(), num_q_heads, nsplit_w, vrot_w );
		}
		return;
	}
#endif
	const float scale = scale_override > 0.0f ? scale_override : 1.0f / sqrtf( static_cast<float>( head_dim ) );
	const int G = num_q_heads / num_kv_heads;
	// Spread the key tiles over extra blocks when the query tiles alone leave the GPU under two waves
	const int tile_q = per_row ? G : PA_BQ;
	const int base_blocks = num_kv_heads * ( ( count * G + tile_q - 1 ) / tile_q );
	int nsplit = 1;
	if ( base_blocks < 160 ) nsplit = MIN( ( 320 + base_blocks - 1 ) / base_blocks, 32 );
	if ( key_hint > 0 ) nsplit = MAX( 1, MIN( nsplit, key_hint / ( 4 * PA_BK ) ) );
	ENGINE_ASSERT( static_cast<size_t>( count ) * num_q_heads * nsplit <= static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS, "Attention::forward_prefill: workspace" );
	float* workspace = attn_workspace_ptr();
	const dim3 grid_tc( num_kv_heads, ( count * G + tile_q - 1 ) / tile_q, nsplit );
	const half* gate_ptr = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
#if !MMA_SM80
	if ( head_dim == 512 ) {
		#define LAUNCH_512() do { \
			CUDA_CHECK( cudaFuncSetAttribute( attn_prefill_tc512_kernel<KQ_, VQ_>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM ) ); \
			attn_prefill_tc512_kernel<KQ_, VQ_><<<grid_tc, 256, PA_SMEM, stream>>>( \
				q.ptr<const half>(), kv, gate_ptr, out.ptr<half>(), slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, max_seq, scale, workspace, nsplit, tile_q, window, kv.ring ); \
		} while ( 0 )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_512() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_512
		if ( nsplit > 1 ) {
			const int vrot = kv.vq == KVQ::Q4 ? 1 : 0;
			attn_reduce_kernel<512><<<dim3( num_q_heads, count ), 512, 0, stream>>>( workspace, gate_ptr, out.ptr<half>(), num_q_heads, nsplit, vrot );
		}
		return;
	}
#endif
	#define LAUNCH_PREFILL() do { \
		{ \
			CUDA_CHECK( cudaFuncSetAttribute( attn_prefill_tc_kernel<KQ_, VQ_, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM ) ); \
			attn_prefill_tc_kernel<KQ_, VQ_, 0><<<grid_tc, 256, PA_SMEM, stream>>>( \
				q.ptr<const half>(), kv, gate_ptr, out.ptr<half>(), slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, max_seq, scale, workspace, nsplit, tile_q, nullptr, nullptr, 0, window, kv.ring ); \
		} \
	} while ( 0 )
	#define KQ_ KQV_
	#define VQ_ VQV_
	KV_DISPATCH( KQV_, VQV_, LAUNCH_PREFILL() )
	#undef KQ_
	#undef VQ_
	if ( nsplit > 1 ) {
		const int vrot = kv.vq == KVQ::Q4 ? 1 : 0;
		attn_reduce_kernel<256><<<dim3( num_q_heads, count ), 256, 0, stream>>>( workspace, gate_ptr, out.ptr<half>(), num_q_heads, nsplit, vrot );
	}
	#undef LAUNCH_PREFILL
}

// QSA prefill, rows grouped: 32 / G consecutive rows of a chunk (one slot) share a block of attn_prefill_tc_kernel<.., 2> over the union of their key
// lists (neighbouring rows select mostly the same pools), each key masked to the rows it counts for. sp_union_kernel builds a group's union: its rows'
// selected pools (idx[r * stride + 4 i] / 4, i < 512, for a row with nkeys >= 0) sorted with their row bits (a bitonic sort of pool * 8 + row) and
// merged per pool; the pools wholly below the tail range expanded to their 4 tokens; then the tail range itself, token by token: [lo, hi] with lo
// the lowest row's start of keys past its selected pools (4 * bound, or 0 for a row attending densely) and hi the highest row's position, a
// token's mask the rows whose own tail [start, pos] covers it plus the rows that selected its pool. Tokens come out ascending, so a row's
// softmax runs over exactly its own keys
constexpr int SPU_SEL = 512, SPU_ROWS = 8, SPU_N = SPU_SEL * SPU_ROWS, SPU_STRIDE = 4 * SPU_N + 2176;   // tokens a group: selected pools + tail
__global__ __launch_bounds__( 1024 )
void sp_union_kernel( const int* __restrict__ idx, const int* __restrict__ nkeys, int idx_stride, const pod::BatchRows* __restrict__ rows, int count, int rpg,
	int* __restrict__ utok, uint8_t* __restrict__ umask, int* __restrict__ ucount ) {
	__shared__ int key[SPU_N];
	__shared__ int s_pool[SPU_N];
	__shared__ uint8_t s_mask[SPU_N];
	__shared__ int s_start[SPU_ROWS], s_pos[SPU_ROWS];
	__shared__ int s_scan[33], s_nsel, s_lo, s_hi, s_below;
	const int g = blockIdx.x, r0 = g * rpg, nr = min( rpg, count - r0 ), t = threadIdx.x, lane = t & 31, warp = t >> 5;
	if ( t < SPU_ROWS ) {
		if ( t < nr ) {
			const int pos = rows->pos[r0 + t];
			s_pos[t] = pos;
			s_start[t] = nkeys[r0 + t] < 0 ? 0 : ( ( pos + 1 ) / 4 ) * 4;
		}
		else { s_pos[t] = -1; s_start[t] = 0x7fffffff; }
	}
	for ( int i = t; i < SPU_N; i += 1024 ) {
		const int j = i / SPU_SEL, p = i % SPU_SEL;
		key[i] = ( j < nr && nkeys[r0 + j] >= 0 ) ? ( idx[static_cast<size_t>( r0 + j ) * idx_stride + 4 * p] / 4 ) * 8 + j : 0x7fffffff;
	}
	__syncthreads();
	for ( int k = 2; k <= SPU_N; k <<= 1 ) {
		for ( int jj = k >> 1; jj > 0; jj >>= 1 ) {
			for ( int i = t; i < SPU_N; i += 1024 ) {
				const int ixj = i ^ jj;
				if ( ixj > i ) {
					const int a = key[i], b = key[ixj];
					if ( ( a > b ) == ( ( i & k ) == 0 ) ) { key[i] = b; key[ixj] = a; }
				}
			}
			__syncthreads();
		}
	}
	// a pool's first entry gathers its row bits; the firsts compacted in order (a block-wide scan, 4 entries a thread)
	int flag[4], mask4[4];
	int local = 0;
	#pragma unroll
	for ( int c = 0; c < 4; ++c ) {
		const int i = 4 * t + c;
		const int kv = key[i];
		flag[c] = kv != 0x7fffffff && ( i == 0 || ( key[i - 1] >> 3 ) != ( kv >> 3 ) );
		int m = 0;
		if ( flag[c] ) for ( int e = i; e < SPU_N && ( key[e] >> 3 ) == ( kv >> 3 ) && key[e] != 0x7fffffff; ++e ) m |= 1 << ( key[e] & 7 );
		mask4[c] = m;
		local += flag[c];
	}
	int incl = local;
	#pragma unroll
	for ( int off = 1; off < 32; off <<= 1 ) { const int v = __shfl_up_sync( 0xffffffff, incl, off ); if ( lane >= off ) incl += v; }
	if ( lane == 31 ) s_scan[warp] = incl;
	__syncthreads();
	if ( warp == 0 ) {
		int v = s_scan[lane], w = v;
		#pragma unroll
		for ( int off = 1; off < 32; off <<= 1 ) { const int u = __shfl_up_sync( 0xffffffff, w, off ); if ( lane >= off ) w += u; }
		s_scan[lane] = w - v;
		if ( lane == 31 ) s_nsel = w;
	}
	__syncthreads();
	int at = s_scan[warp] + incl - local;
	#pragma unroll
	for ( int c = 0; c < 4; ++c ) {
		if ( flag[c] ) { s_pool[at] = key[4 * t + c] >> 3; s_mask[at] = static_cast<uint8_t>( mask4[c] ); ++at; }
	}
	if ( t == 0 ) {
		int lo = 0x7fffffff, hi = -1;
		for ( int j = 0; j < nr; ++j ) { lo = min( lo, s_start[j] ); hi = max( hi, s_pos[j] ); }
		s_lo = lo;
		s_hi = hi;
	}
	__syncthreads();
	const int nsel = s_nsel, lo = s_lo, hi = s_hi;
	// selected pools wholly below the tail range: the first `below` of the sorted list
	if ( t == 0 ) {   // the first selected pool reaching the tail range (the list is ascending)
		int a = 0, b = nsel;
		while ( a < b ) { const int mid = ( a + b ) >> 1; if ( 4 * s_pool[mid] + 3 < lo ) a = mid + 1; else b = mid; }
		s_below = a;
	}
	__syncthreads();
	const int below = s_below;
	int* out_t = utok + static_cast<size_t>( g ) * SPU_STRIDE;
	uint8_t* out_m = umask + static_cast<size_t>( g ) * SPU_STRIDE;
	for ( int i = t; i < 4 * below; i += 1024 ) {
		out_t[i] = 4 * s_pool[i / 4] + i % 4;
		out_m[i] = s_mask[i / 4];
	}
	for ( int i = t; i <= hi - lo; i += 1024 ) {
		const int tok = lo + i, pool = tok / 4;
		int m = 0;
		#pragma unroll
		for ( int j = 0; j < SPU_ROWS; ++j ) m |= ( tok >= s_start[j] && tok <= s_pos[j] ) ? 1 << j : 0;
		int a = below, b = nsel;   // the pool among the selected ones at or above the tail range
		while ( a < b ) { const int mid = ( a + b ) >> 1; if ( s_pool[mid] < pool ) a = mid + 1; else b = mid; }
		if ( a < nsel && s_pool[a] == pool ) m |= s_mask[a];
		out_t[4 * below + i] = tok;
		out_m[4 * below + i] = static_cast<uint8_t>( m );
	}
	if ( t == 0 ) ucount[g] = 4 * below + max( 0, hi - lo + 1 );
}

void Attention::forward_sparse(
	const pod::KVRef& kv,
	const pod::TensorView& q,
	const pod::TensorView& gate,
	pod::TensorView& out,
	size_t slot_stride,
	int layer_idx,
	const pod::BatchRows* d_rows,
	int count,
	int num_q_heads,
	int num_kv_heads,
	int head_dim,
	int max_seq,
	const int* idx,
	const int* nkeys,
	int idx_stride,
	cudaStream_t stream,
	bool per_row
) {
	ENGINE_ASSERT( kv.ring == 0, "Attention::forward_sparse: no ring caches" );
	ENGINE_ASSERT( kv.vq != KVQ::Q4, "Attention::forward_sparse: Q4 values are not supported" );
	const float scale = 1.0f / sqrtf( static_cast<float>( head_dim ) );
#if defined(USE_ROCM)
	const bool tc_fits = PA_SMEM <= rocm_smem_optin_max();   // RDNA: 64 KB per workgroup, the tiled kernel stages ~96 KB
#else
	const bool tc_fits = true;
#endif
	static const bool grouped_on = engine::runtime::options().qsa_group;
	if ( tc_fits && grouped_on && !per_row && count > pod::MAX_BATCH && head_dim == 256 && num_q_heads % num_kv_heads == 0 && PA_BQ % ( num_q_heads / num_kv_heads ) == 0
		&& PA_BQ / ( num_q_heads / num_kv_heads ) <= SPU_ROWS && idx_stride >= 4 * SPU_SEL ) {
		// Prefill rows: tensor-core kernel, a block per (group of 32 / G consecutive rows, kv head) over the union of the group's key lists
		const int G = num_q_heads / num_kv_heads, rpg = PA_BQ / G, groups = ( count + rpg - 1 ) / rpg;
		char* ws = static_cast<char*>( engine::core::scratch( "attn.sp_union", static_cast<size_t>( groups ) * SPU_STRIDE * ( sizeof( int ) + 1 ) + groups * sizeof( int ),
			reinterpret_cast<uintptr_t>( stream ) ) );
		int* utok = reinterpret_cast<int*>( ws );
		int* ucount = utok + static_cast<size_t>( groups ) * SPU_STRIDE;
		uint8_t* umask = reinterpret_cast<uint8_t*>( ucount + groups );
		sp_union_kernel<<<groups, 1024, 0, stream>>>( idx, nkeys, idx_stride, d_rows, count, rpg, utok, umask, ucount );
		const int base_blocks = num_kv_heads * groups;
		int nsplit = 1;
		if ( base_blocks < 160 ) nsplit = MIN( ( 320 + base_blocks - 1 ) / base_blocks, 32 );
		nsplit = MAX( 1, MIN( nsplit, SPU_STRIDE / ( 4 * PA_BK ) ) );
		ENGINE_ASSERT( static_cast<size_t>( count ) * num_q_heads * nsplit <= static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS, "Attention::forward_sparse: workspace" );
		float* workspace_tc = attn_workspace_ptr();
		const dim3 grid_tc( num_kv_heads, groups, nsplit );
		const half* gate_tc = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
		#define LAUNCH_GROUPED_TC() do { \
			CUDA_CHECK( cudaFuncSetAttribute( attn_prefill_tc_kernel<KQ_, VQ_, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM ) ); \
			attn_prefill_tc_kernel<KQ_, VQ_, 2><<<grid_tc, 256, PA_SMEM, stream>>>( \
				q.ptr<const half>(), kv, gate_tc, out.ptr<half>(), slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, max_seq, scale, workspace_tc, nsplit, PA_BQ, \
				utok, ucount, SPU_STRIDE, 0, 0, umask ); \
		} while ( 0 )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_GROUPED_TC() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_GROUPED_TC
		if ( nsplit > 1 ) attn_reduce_kernel<256><<<dim3( num_q_heads, count ), 256, 0, stream>>>( workspace_tc, gate_tc, out.ptr<half>(), num_q_heads, nsplit, 0 );
		return;
	}
	if ( tc_fits && count > pod::MAX_BATCH && head_dim == 256 && num_q_heads % num_kv_heads == 0 ) {
		// Prefill rows: tensor-core kernel, one block per (row, kv head) over that row's key list (decode-sized calls keep the fp32 kernel below)
		const int G = num_q_heads / num_kv_heads;
		const int nlist = idx_stride;
		const int base_blocks = num_kv_heads * count;
		int nsplit = 1;
		if ( base_blocks < 160 ) nsplit = MIN( ( 320 + base_blocks - 1 ) / base_blocks, 32 );
		nsplit = MAX( 1, MIN( nsplit, nlist / ( 4 * PA_BK ) ) );
		ENGINE_ASSERT( static_cast<size_t>( count ) * num_q_heads * nsplit <= static_cast<size_t>( ATTN_MAX_ROW_HEADS ) * ATTN_MAX_CHUNKS, "Attention::forward_sparse: workspace" );
		float* workspace_tc = attn_workspace_ptr();
		const dim3 grid_tc( num_kv_heads, count, nsplit );
		const half* gate_tc = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
		#define LAUNCH_SPARSE_TC() do { \
			CUDA_CHECK( cudaFuncSetAttribute( attn_prefill_tc_kernel<KQ_, VQ_, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM ) ); \
			attn_prefill_tc_kernel<KQ_, VQ_, 1><<<grid_tc, 256, PA_SMEM, stream>>>( \
				q.ptr<const half>(), kv, gate_tc, out.ptr<half>(), slot_stride, layer_idx, d_rows, count, num_q_heads, num_kv_heads, max_seq, scale, workspace_tc, nsplit, G, idx, nkeys, idx_stride ); \
		} while ( 0 )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_SPARSE_TC() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_SPARSE_TC
		if ( nsplit > 1 ) attn_reduce_kernel<256><<<dim3( num_q_heads, count ), 256, 0, stream>>>( workspace_tc, gate_tc, out.ptr<half>(), num_q_heads, nsplit, 0 );
		return;
	}
	const int chunk_len = 256;
	const int n_chunks = ( idx_stride + chunk_len - 1 ) / chunk_len;
	ENGINE_ASSERT( n_chunks <= ATTN_MAX_CHUNKS, "Attention::forward_sparse: list too long" );
	float* workspace = attn_workspace_ptr();
	const half* gate_ptr = gate.data != nullptr ? gate.ptr<const half>() : nullptr;
	const size_t row_elems = static_cast<size_t>( num_q_heads ) * head_dim;
	for ( int row0 = 0; row0 < count; row0 += pod::MAX_BATCH ) {
		const int M = MIN( pod::MAX_BATCH, count - row0 );
		const half* g = gate_ptr ? gate_ptr + row0 * row_elems : nullptr;
		half* o = out.ptr<half>() + row0 * row_elems;
		#define LAUNCH_SPARSE() do { \
			if ( head_dim == 256 ) attn_sparse_warp_kernel<KQ_, VQ_><<<dim3( num_q_heads, M, n_chunks ), dim3( 256 ), 0, stream>>>( \
				q.ptr<const half>() + row0 * row_elems, kv, workspace, slot_stride, layer_idx, d_rows, \
				num_q_heads, num_kv_heads, max_seq, n_chunks, chunk_len, row0, scale, idx, nkeys, idx_stride ); \
			else attn_sparse_kernel<KQ_, VQ_><<<dim3( num_q_heads, M, n_chunks ), dim3( head_dim ), 0, stream>>>( \
				q.ptr<const half>() + row0 * row_elems, kv, g, o, workspace, slot_stride, layer_idx, d_rows, \
				num_q_heads, num_kv_heads, head_dim, max_seq, n_chunks, chunk_len, row0, scale, idx, nkeys, idx_stride ); \
		} while ( 0 )
		#define KQ_ KQV_
		#define VQ_ VQV_
		KV_DISPATCH( KQV_, VQV_, LAUNCH_SPARSE() )
		#undef KQ_
		#undef VQ_
		#undef LAUNCH_SPARSE
		attn_reduce_kernel<256><<<dim3( num_q_heads, M ), dim3( head_dim ), 0, stream>>>( workspace, g, o, num_q_heads, n_chunks, 0 );
	}
}

// Attention::norm_rope_store as its three steps
void Attention::norm_rope_store( const pod::KVRef& kv, pod::TensorView& q, pod::TensorView& k, pod::TensorView& v, const pod::TensorView& q_norm,
	const pod::TensorView& k_norm, float eps, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, int rot_pairs, float freq_base,
	size_t slot_stride, int layer_idx, const pod::BatchRows* d_rows, int count, int max_seq, backend::stream_t stream ) {
	// one launch (norm_rope_store_kernel, bit-identical) where its block holds a head
	if ( head_dim <= 512 && head_dim % 64 == 0 && rot_dim <= head_dim && ( kv.ring == 0 || kv.ring == max_seq ) &&
		( num_kv_heads == 0 || k.data != v.data ) ) {
		const int count_rows = ( q.ndim >= 2 && q.shape[0] > 0 ) ? q.shape[0] : 1;
		(void) count;
		#define LAUNCH_NRS() norm_rope_store_kernel<KQV_, VQV_><<<dim3( num_q_heads + num_kv_heads, count_rows ), dim3( head_dim ), 0, stream>>>( \
			q.ptr<half>(), num_kv_heads > 0 ? k.ptr<half>() : nullptr, num_kv_heads > 0 ? v.ptr<half>() : nullptr, q_norm.ptr<const half>(), k_norm.ptr<const half>(), eps, num_q_heads, \
			num_kv_heads, head_dim, rot_dim, rot_pairs, freq_base, kv, slot_stride, layer_idx, d_rows, max_seq )
		KV_DISPATCH( KQV_, VQV_, LAUNCH_NRS() )
		#undef LAUNCH_NRS
		return;
	}
	RMSNorm::forward_heads( q, q_norm, num_q_heads, head_dim, eps, 0.0f, stream );
	if ( num_kv_heads > 0 ) {
		RMSNorm::forward_heads( k, k_norm, num_kv_heads, head_dim, eps, 0.0f, stream );
		RMSNorm::forward_heads( v, pod::TensorView{}, num_kv_heads, head_dim, eps, 0.0f, stream );
	}
	RoPE::forward( q, k, num_q_heads, num_kv_heads, head_dim, rot_dim, d_rows, count, freq_base, stream, false, rot_pairs );
	if ( num_kv_heads > 0 ) store_kv_cache( kv, k, v, slot_stride, layer_idx, d_rows, count, num_kv_heads, head_dim, max_seq, stream );
}

} // namespace engine::modules
