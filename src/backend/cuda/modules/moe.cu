#include "engine/core/scratch.h"
#include "engine/backend/runtime.h"
#include "engine/modules/trellis_bits.h"
#include "engine/modules/moe.h"
#include "engine/modules/gguf.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/trellis.h"
#include "engine/backend/cuda/activation.cuh"
#include "engine/modules/nvfp4_moe.h"
#include "engine/modules/fp8_moe.h"
#include "engine/modules/fp16_moe.h"
#include "engine/modules/gemm.h"
#include "engine/modules/fp4_moe.h"
#include "engine/runtime/options.h"
#include "trellis_context.h"
#include "exl3_moe_coop.cuh"
#include "exl3_moe_common.cuh"
#include "exl3_vl.cuh"
#include "engine/core/batch.h"
#include <cuda_fp16.h>
#if defined(USE_ROCM)
#include "../../../kernels/rocm/mma_emu.h"
#endif
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace engine::modules {

namespace {

// One thread per expert bin (plus the overflow bin): up to 511 experts per rank
constexpr int MOE_HIST_THREADS = 512;

__global__ void moe_dispatch_hist_kernel(
	const int* __restrict__ selected_experts,
	const int n,
	const int num_experts,
	const int routing_first,
	const int routing_last,
	int64_t* __restrict__ expert_count,
	int* __restrict__ cursors,
	int4* __restrict__ active_experts,
	int* __restrict__ sched,
	int num_groups,
	int chunk_rows,
	uint32_t* __restrict__ heat
) {
	__shared__ int hist[MOE_HIST_THREADS];
	const int threads = blockDim.x;
	for ( int i = threadIdx.x; i <= num_experts; i += threads ) hist[i] = 0;
	__syncthreads();

	for ( int i = threadIdx.x; i < n; i += threads ) {
		int e = selected_experts[i];
		int el = ( e >= routing_first && e < routing_last ) ? ( e - routing_first ) : num_experts;
		atomicAdd( &hist[el], 1 );
	}
	__syncthreads();

	if ( heat != nullptr && threadIdx.x < num_experts && hist[threadIdx.x] > 0 ) atomicAdd( &heat[threadIdx.x], static_cast<uint32_t>( hist[threadIdx.x] ) );
	__shared__ int scan[MOE_HIST_THREADS];
	scan[threadIdx.x] = ( threadIdx.x <= num_experts ) ? hist[threadIdx.x] : 0;
	__syncthreads();
	for ( int d = 1; d < MOE_HIST_THREADS; d <<= 1 ) {
		int v = ( threadIdx.x >= d ) ? scan[threadIdx.x - d] : 0;
		__syncthreads();
		scan[threadIdx.x] += v;
		__syncthreads();
	}

	if ( threadIdx.x <= num_experts ) {
		int my_start = scan[threadIdx.x] - hist[threadIdx.x];
		cursors[threadIdx.x] = my_start;
		expert_count[threadIdx.x] = static_cast<int64_t>( hist[threadIdx.x] );
	}

	if ( active_experts ) {
		// Work items are (expert, first row, rows <= chunk_rows): a hot expert's chunks spread over all expert groups
		// instead of serializing in one. Item 0 is the header (item count); items follow, ordered by expert then row.
		__syncthreads();
		const int nchunks = ( threadIdx.x < num_experts ) ? ( hist[threadIdx.x] + chunk_rows - 1 ) / chunk_rows : 0;
		scan[threadIdx.x] = nchunks;
		__syncthreads();
		for ( int d = 1; d < MOE_HIST_THREADS; d <<= 1 ) {
			int v = ( threadIdx.x >= d ) ? scan[threadIdx.x - d] : 0;
			__syncthreads();
			scan[threadIdx.x] += v;
			__syncthreads();
		}

		if ( nchunks > 0 ) {
			const int first_item = scan[threadIdx.x] - nchunks;
			const int my_start = cursors[threadIdx.x];
			for ( int c = 0; c < nchunks; ++c ) {
				active_experts[1 + first_item + c] = make_int4( threadIdx.x, my_start + c * chunk_rows, MIN( chunk_rows, hist[threadIdx.x] - c * chunk_rows ), 0 );
			}
		}

		if ( threadIdx.x == 0 ) {
			int total_items = ( num_experts > 0 ) ? scan[num_experts - 1] : 0;
			active_experts[0] = make_int4( total_items, 0, 0, 0 );
			// exl3_moe_kernel hands out tickets as num_groups + atomicAdd( &sched[0], 1 ) (tickets
			// 0..num_groups-1 are implicit) and resets sched[0] to 0 on exit: seed must be 0.
			// Seeding num_groups here skipped active experts num_groups..2*num_groups-1.
			if ( sched ) {
				sched[0] = 0;
				sched[1] = 0;
			}
		}
	}
}

__global__ void moe_dispatch_scatter_kernel(
	const int* __restrict__ selected_experts,
	const half* __restrict__ routing_weights,
	const int n,
	const int top_k,
	const int num_experts,
	const int routing_first,
	const int routing_last,
	int64_t* __restrict__ token_sorted,
	half* __restrict__ weight_sorted,
	int* __restrict__ cursors,
	int* __restrict__ route_pos
) {
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= n ) return;
	int e = selected_experts[i];
	if ( route_pos != nullptr && !( e >= routing_first && e < routing_last ) ) route_pos[i] = -1;
	if ( e >= routing_first && e < routing_last ) {
		// Position = the expert's start + the number of earlier routes to it, so every expert's rows are in route order
		// and a chunk always holds the same tokens (an atomic cursor made the order, and with it the chunk-to-group
		// assignment and the plane rounding, vary from run to run).
		int rank = 0;
		for ( int j = 0; j < i; ++j ) rank += ( selected_experts[j] == e ) ? 1 : 0;
		const int pos = cursors[e - routing_first] + rank;
		token_sorted[pos] = static_cast<int64_t>( i / top_k );
		weight_sorted[pos] = routing_weights[i];
		if ( route_pos != nullptr ) route_pos[i] = pos;
	}
}

// Router scratch: split-K partial logits [row][k slice of 128][expert] handed from the dot-product kernel to the
// selection kernel, which sums the slices in slice order (deterministic). From the device's arena, sized for the most rows a call takes.
#define ROUTER_MAX_KSLICES 32
#define ROUTER_MAX_EXPERTS 512

static float* router_partials( int k_slices, int num_experts ) {
	return static_cast<float*>( engine::core::scratch( "moe.router_partials", static_cast<size_t>( pod::MAX_ROWS ) * k_slices * num_experts * sizeof( float ) ) );
}

__global__ __launch_bounds__( 32 )
void router_logits_kernel(
	const half* __restrict__ x,
	const half* __restrict__ router_weights,
	float* __restrict__ partials,
	int hidden_size,
	int num_experts
) {
	// Block (expert tile, row, k slice): 128 input dims for 32 experts. Many small blocks spread the 288 x 4096 weight
	// read over the GPU; one warp per tile left it latency bound at ~90 us.
	__shared__ float s_x[128];
	const int m = blockIdx.y;
	const int ks = blockIdx.z;
	const int d0 = ks * 128;
	x += static_cast<size_t>( m ) * hidden_size + d0;
	for ( int d = threadIdx.x; d < 128; d += 32 ) s_x[d] = __half2float( x[d] );
	__syncwarp();

	// a pair of experts a thread (one 4-byte load a dim; an even expert count), each expert's sum in the same order
	const int expert = ( blockIdx.x * 32 + threadIdx.x ) * 2;
	if ( expert >= num_experts ) return;
	const half2* wcol = reinterpret_cast<const half2*>( router_weights + static_cast<size_t>( d0 ) * num_experts + expert );
	half2 w[128];
	#pragma unroll
	for ( int j = 0; j < 128; ++j ) {
		w[j] = __ldg( wcol + static_cast<size_t>( j ) * ( num_experts / 2 ) );
	}
	float logit = 0.0f, logit2 = 0.0f;
	#pragma unroll
	for ( int j = 0; j < 128; ++j ) {
		logit = fmaf( s_x[j], __low2float( w[j] ), logit );
		logit2 = fmaf( s_x[j], __high2float( w[j] ), logit2 );
	}
	float* out = partials + ( static_cast<size_t>( m ) * gridDim.z + ks ) * num_experts + expert;
	*reinterpret_cast<float2*>( out ) = make_float2( logit, logit2 );
}

// The logits for the selection kernels to sum: decode-sized rows as k_slices partial sums (hidden / 128 slices of 128 dims, summed in slice order);
// prefill chunks as one tensor-core GEMM (k_slices 1: the weight read once a chunk, not once a row). Its sums run in another order than the decode
// kernel's, so a prompt row's routing can differ from a decode row's at a near-tie (as on DeepSeek's prefill router)
static float* launch_router_logits( const half* x, const half* router_weights, int hidden_size, int num_experts, int rows, int* k_slices, cudaStream_t stream ) {
	ENGINE_ASSERT( num_experts % 2 == 0, "MoERouter: the logits kernel takes the experts in pairs" );
	float* partials = router_partials( hidden_size / 128, num_experts );
	if ( rows > pod::MAX_BATCH && num_experts % 8 == 0 ) {
		Gemm::nn( x, hidden_size, router_weights, num_experts, partials, num_experts, true, rows, num_experts, hidden_size, 0.0f, stream );
		*k_slices = 1;
		return partials;
	}
	router_logits_kernel<<<dim3( ( num_experts + 63 ) / 64, rows, hidden_size / 128 ), dim3( 32 ), 0, stream>>>( x, router_weights, partials, hidden_size, num_experts );
	*k_slices = hidden_size / 128;
	return partials;
}

// The selection of the two kernels below, every thread of the block calling it with its expert's score v (lanes past the experts -inf): the top_k by
// rank without sequential rounds. Every warp ranks its 32 scores against each other (a rank counts the elements that beat the element: larger, or
// equal with the lower index) and its top_k go to a packed candidate list; then every candidate is ranked against the list by P consecutive lanes, a
// P-th of the list each (four entries a load), the counts summed over shuffles (P = 4, or 2 above top 8, so that P x candidates fit the block; the caller's block holds
// them). The first top_k ranks are the selection, best first, ties to the lowest expert index: chosen[0 .. top_k), and their scores in val
__device__ __forceinline__ void router_rank_select( float v, const bool valid, const int top_k, float* __restrict__ c_val, int* __restrict__ c_idx, int* __restrict__ chosen,
	float* __restrict__ val ) {
	const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
	v = valid && v == v ? v : -INFINITY;
	int rank = 0;
	#pragma unroll
	for ( int jj = 0; jj < 32; ++jj ) {
		const float u = __shfl_sync( 0xffffffff, v, jj );
		rank += ( u > v ) || ( u == v && jj < lane );
	}
	// the list padded to P spans of whole float4s (-inf entries rank behind every candidate)
	const int cands = static_cast<int>( blockDim.x / 32 ) * top_k, P = top_k > 8 ? 2 : 4, ci = e / P, pq = e % P, span = ( ( cands + P - 1 ) / P + 3 ) / 4 * 4;
	if ( rank < top_k ) {
		c_val[warp * top_k + rank] = v;
		c_idx[warp * top_k + rank] = valid ? e : 0x7fffffff;
	}
	if ( e >= cands && e < P * span ) {
		c_val[e] = -INFINITY;
		c_idx[e] = 0x7fffffff;
	}
	__syncthreads();
	if ( e < ( cands * P + 31 ) / 32 * 32 ) {   // whole warps, so the shuffles see every lane of a group
		const bool own = ci < cands;
		const float cv = own ? c_val[ci] : -INFINITY;
		const int cvi = own ? c_idx[ci] : 0x7fffffff;
		int r = 0, r2 = 0;
		for ( int c = pq * span; c < ( pq + 1 ) * span; c += 4 ) {
			const float4 u = *reinterpret_cast<const float4*>( &c_val[c] );
			const int4 ui = *reinterpret_cast<const int4*>( &c_idx[c] );
			r += ( u.x > cv ) || ( u.x == cv && ui.x < cvi );
			r2 += ( u.y > cv ) || ( u.y == cv && ui.y < cvi );
			r += ( u.z > cv ) || ( u.z == cv && ui.z < cvi );
			r2 += ( u.w > cv ) || ( u.w == cv && ui.w < cvi );
		}
		r += r2;
		r += __shfl_xor_sync( 0xffffffff, r, 1 );
		if ( P == 4 ) r += __shfl_xor_sync( 0xffffffff, r, 2 );
		if ( own && pq == 0 && r < top_k && cvi != 0x7fffffff ) {
			chosen[r] = cvi;
			if ( val != nullptr ) val[r] = cv;
		}
	}
	__syncthreads();
}

// The k_slices partial logits of expert e of row m in slice order, all loads issued before the first add
__device__ __forceinline__ float router_logit( const float* __restrict__ partials, int m, int e, int num_experts, int k_slices ) {
	float p[ROUTER_MAX_KSLICES];
	#pragma unroll
	for ( int ks = 0; ks < ROUTER_MAX_KSLICES; ++ks ) p[ks] = ks < k_slices ? partials[( static_cast<size_t>( m ) * k_slices + ks ) * num_experts + e] : 0.0f;
	float logit = 0.0f;
	#pragma unroll
	for ( int ks = 0; ks < ROUTER_MAX_KSLICES; ++ks ) if ( ks < k_slices ) logit += p[ks];
	return logit;
}

// One block per row, a thread per expert (whole warps, the candidates of router_rank_select fitting): sigmoid scores, the selection on the scores
// plus e_score_bias (and the steering biases), the weights from the raw scores of the chosen over their sum (in rank order)
__global__ __launch_bounds__( 512 )
void router_select_kernel(
	const float* __restrict__ partials,
	const float* __restrict__ e_score_bias,
	const float* __restrict__ slot_bias,
	const pod::BatchRows* __restrict__ rows_desc,
	int bias_stride,
	const float* __restrict__ expert_bias,
	int* __restrict__ topk_indices,
	half* __restrict__ topk_weights,
	int num_experts,
	int top_k,
	float routed_scaling_factor,
	int k_slices,
	const uint32_t* __restrict__ keep_mask,
	int keep_stride,
	uint32_t* __restrict__ keep_counts,
	const int* __restrict__ keep_active,
	int counts_stride,
	bool bias_on_logits = false
) {
	__shared__ float s_raw[ROUTER_MAX_EXPERTS];
	__shared__ __align__( 16 ) float c_val[16 * 16];
	__shared__ __align__( 16 ) int c_idx[16 * 16];
	__shared__ int s_sel[16];
	const int m = blockIdx.x;
	topk_indices += m * top_k;
	topk_weights += m * top_k;
	const int expert = threadIdx.x;
	const bool valid = expert < num_experts;
	float select_score = 0.0f;
	if ( valid ) {
		const float logit = router_logit( partials, m, expert, num_experts, k_slices );
		const float raw_score = engine::math::sigmoid( logit );
		select_score = bias_on_logits ? logit : raw_score;   // the bias joins the score (GLM, NemoChonk Nano) or the logit (NemoChonk Flash)
		if ( e_score_bias != nullptr ) {
			select_score += e_score_bias[expert];
		}
		// steering: the slot's bias moves the expert in or out of the selection; the weights still come from the raw scores
		if ( slot_bias != nullptr ) select_score += slot_bias[static_cast<size_t>( rows_desc->slot[m] ) * bias_stride + expert];
		if ( expert_bias != nullptr ) select_score += expert_bias[expert];
		// option keep: an expert outside the row's slot's set is never chosen
		if ( keep_mask != nullptr && !( ( keep_mask[static_cast<size_t>( rows_desc->slot[m] ) * keep_stride + ( expert >> 5 )] >> ( expert & 31 ) ) & 1u ) ) select_score = -INFINITY;
		s_raw[expert] = raw_score;
	}
	router_rank_select( select_score, valid, top_k, c_val, c_idx, s_sel, nullptr );
	if ( threadIdx.x >= 32 ) return;
	const int lane = threadIdx.x;
	const int ck = lane < top_k ? s_sel[lane] : 0;
	const float sk = lane < top_k ? s_raw[ck] : 0.0f;
	float sum_scores = 0.0f;
	for ( int i = 0; i < top_k; ++i ) sum_scores += __shfl_sync( 0xffffffff, sk, i );
	const float inv_sum = routed_scaling_factor / ( sum_scores + 1e-9f );
	if ( lane < top_k ) {
		topk_indices[lane] = ck;
		topk_weights[lane] = __float2half_rn( sk * inv_sum );
		if ( keep_counts != nullptr ) {   // option keep: a prompt row counts its routes
			const int slot = rows_desc->slot[m];
			if ( keep_active[slot] == 0 ) atomicAdd( keep_counts + static_cast<size_t>( slot ) * counts_stride + ck, 1u );
		}
	}
}

// Softmax routing: top_k largest raw logits (ties to the lowest expert index), weights = softmax over those logits. stride > top_k: a row's
// indices / weights stride apart, the slots past top_k left empty (index -1) for the expert kernels to fill (the shared expert's)
__global__ __launch_bounds__( 512 )
void router_softmax_select_kernel(
	const float* __restrict__ partials,
	int* __restrict__ topk_indices,
	half* __restrict__ topk_weights,
	int num_experts,
	int top_k,
	int k_slices,
	int round_fp16,
	int stride,
	const uint32_t* __restrict__ keep_mask,
	const pod::BatchRows* __restrict__ rows_desc,
	int keep_stride,
	uint32_t* __restrict__ keep_counts,
	const int* __restrict__ keep_active,
	int counts_stride
) {
	__shared__ __align__( 16 ) float c_val[16 * 16 * 2];
	__shared__ __align__( 16 ) int c_idx[16 * 16 * 2];
	__shared__ int s_sel[16];
	__shared__ float s_val[16];
	const int m = blockIdx.x;
	topk_indices += m * stride;
	topk_weights += m * stride;
	const int expert = threadIdx.x;
	const bool valid = expert < num_experts;
	float logit = 0.0f;
	if ( valid ) {
		logit = router_logit( partials, m, expert, num_experts, k_slices );
		logit = round_fp16 ? __half2float( __float2half_rn( logit ) ) : logit;
		// option keep: an expert outside the row's slot's set is never chosen (the chosen keep their logits, so the weights are unchanged)
		if ( keep_mask != nullptr && !( ( keep_mask[static_cast<size_t>( rows_desc->slot[m] ) * keep_stride + ( expert >> 5 )] >> ( expert & 31 ) ) & 1u ) ) logit = -INFINITY;
	}
	router_rank_select( logit, valid, top_k, c_val, c_idx, s_sel, s_val );
	if ( threadIdx.x >= 32 ) return;
	const int lane = threadIdx.x;
	const float ex = lane < top_k ? __expf( s_val[lane] - s_val[0] ) : 0.0f;
	float sum = 0.0f;
	for ( int i = 0; i < top_k; ++i ) sum += __shfl_sync( 0xffffffff, ex, i );
	if ( lane < top_k ) {
		topk_indices[lane] = s_sel[lane];
		topk_weights[lane] = __float2half_rn( ex / sum );
		// option keep: a row of a slot that routes on every expert (a prompt's) counts its routes
		if ( keep_counts != nullptr ) {
			const int slot = rows_desc->slot[m];
			if ( keep_active[slot] == 0 ) atomicAdd( keep_counts + static_cast<size_t>( slot ) * counts_stride + s_sel[lane], 1u );
		}
	}
	else if ( lane < stride ) topk_indices[lane] = -1;
}

// Decode rows (1 to 8) of a router's logits on the tensor cores, the first phase of router_mma_softmax_kernel / router_mma_sigmoid_kernel (grid:
// experts / 32 chunks x hidden / 512 parts, 256 threads). A warp's m8n8k4 steps take the rows (A, padded to 8) times 64 dims of 32 experts (B
// row-major: the router's [hidden][experts] layout as stored), FP32 sums; a block's 8 warps cover 512 dims, summed in warp order through shared
// memory, to [part][row][expert] partials. True in the last block to finish (every partial written, done left zero for the next call)
__device__ __forceinline__ bool router_mma_logits( const half* __restrict__ x, const half* __restrict__ router_weights, float* __restrict__ partials,
	unsigned* __restrict__ done, int hidden_size, int num_experts, int rows ) {
	__shared__ __align__( 16 ) float s_red[8][8][32];
	__shared__ int s_flag;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int chunk = blockIdx.x, part = blockIdx.y, E = num_experts;
	const int k0 = part * 512 + warp * 64;
	const int ks = lane & 3, nh = ( lane >> 4 ) & 1, q = ( lane >> 2 ) & 3, arow = ks + 4 * nh;
	uint4 xa[8];
	const uint4* xr = reinterpret_cast<const uint4*>( x + static_cast<size_t>( arow ) * hidden_size + k0 );
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) xa[i] = arow < rows ? __ldg( xr + i ) : make_uint4( 0u, 0u, 0u, 0u );
	const half* wb = router_weights + static_cast<size_t>( k0 + ks ) * E + chunk * 32 + q * 8 + nh * 4;
	uint2 wv[16];
	#pragma unroll
	for ( int st = 0; st < 16; ++st ) wv[st] = __ldg( reinterpret_cast<const uint2*>( wb + static_cast<size_t>( 4 * st ) * E ) );
	float c[8] = {};
	#pragma unroll
	for ( int st = 0; st < 16; ++st ) {
		const unsigned* au = reinterpret_cast<const unsigned*>( &xa[st >> 1] ) + ( st & 1 ) * 2;
#if defined(USE_ROCM)
		// the emulation takes B as row.col (a lane: column e = (lane & 3) + 4 nh, k 0..3); here a lane holds k row lane & 3, columns 4 nh..4 nh + 3:
		// B[k][e] comes from lane 4 q + k + 16 nh, element lane & 3
		uint32_t bk[4];
		#pragma unroll
		for ( int k = 0; k < 4; ++k ) {
			const int src = 4 * q + k + 16 * nh;
			const uint32_t rx = __shfl( wv[st].x, src ), ry = __shfl( wv[st].y, src );
			const uint32_t r = ( lane & 2 ) ? ry : rx;
			bk[k] = ( lane & 1 ) ? r >> 16 : r & 0xffffu;
		}
		const uint32_t ea[2] = { au[0], au[1] }, eb[2] = { bk[0] | ( bk[1] << 16 ), bk[2] | ( bk[3] << 16 ) };
		mma_emu_m8n8k4_f32( ea, eb, c, lane, rocm_shfl() );
#else
		asm volatile( "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
			: "+f"( c[0] ), "+f"( c[1] ), "+f"( c[2] ), "+f"( c[3] ), "+f"( c[4] ), "+f"( c[5] ), "+f"( c[6] ), "+f"( c[7] )
			: "r"( au[0] ), "r"( au[1] ), "r"( wv[st].x ), "r"( wv[st].y ) );
#endif
	}
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) {
		const int rr = ( i & 2 ) | ( ( lane & 16 ) ? 4 : 0 ) | ( lane & 1 );
		const int cc = ( i & 1 ) | ( ( ( lane >> 1 ) & 1 ) << 1 ) | ( ( i >> 2 ) << 2 );
		s_red[warp][rr][q * 8 + cc] = c[i];
	}
	__syncthreads();
	const int r = threadIdx.x >> 5, e = chunk * 32 + lane;   // a thread a (row, expert) of the chunk
	{
		float v = 0.0f;
		#pragma unroll
		for ( int w = 0; w < 8; ++w ) v += s_red[w][r][lane];
		if ( r < rows ) partials[( static_cast<size_t>( part ) * 8 + r ) * E + e] = v;
	}
	__threadfence();
	__syncthreads();
	if ( threadIdx.x == 0 ) s_flag = atomicAdd( done, 1u ) == gridDim.x * gridDim.y - 1;
	__syncthreads();
	if ( !s_flag ) return false;
	__threadfence();
	if ( threadIdx.x == 0 ) *done = 0u;
	return true;
}

// A row's selection score of expert ex as a 64-bit key: the score's order bits over the complement of the expert index, so the max is the best
// and ties go to the lowest expert, as router_rank_select ranks them (NaN last, -0 equal to +0)
__device__ __forceinline__ unsigned long long router_key( float v, int ex ) {
	v = v == v ? v : -INFINITY;
	v = v == 0.0f ? 0.0f : v;   // -0 ties +0 in router_rank_select
	const unsigned u = __float_as_uint( v );
	const unsigned ord = ( u & 0x80000000u ) ? ~u : ( u | 0x80000000u );
	return ( static_cast<unsigned long long>( ord ) << 32 ) | static_cast<unsigned>( ~ex );
}

// The top_k best of a warp's keys (EPL a lane, best = the lane's largest): the lanes' best keys sorted (bitonic, descending: lane i the i-th),
// then any lane whose next key beats the k-th joins in (largest first). Lane k returns the k-th best key
template <int EPL>
__device__ __forceinline__ unsigned long long router_warp_topk( const unsigned long long ( &key )[EPL], unsigned long long best, int top_k, int lane ) {
	unsigned long long top = best;
	#pragma unroll
	for ( int size = 2; size <= 32; size <<= 1 ) {
		#pragma unroll
		for ( int stride = size >> 1; stride > 0; stride >>= 1 ) {
			const unsigned long long o = __shfl_xor_sync( 0xffffffffu, top, stride );
			const bool desc = size == 32 || ( lane & size ) == 0;   // the final merge descending
			const bool keep_max = ( ( lane & stride ) == 0 ) == desc;
			top = keep_max ? ( o > top ? o : top ) : ( o < top ? o : top );
		}
	}
	unsigned long long thresh = __shfl_sync( 0xffffffffu, top, top_k - 1 );
	unsigned long long rem = 0ull;   // this lane's best key below the last it gave
	#pragma unroll
	for ( int i = 0; i < EPL; ++i ) rem = key[i] < best && key[i] > rem ? key[i] : rem;
	while ( __any_sync( 0xffffffffu, rem > thresh ) ) {
		unsigned long long win = rem > thresh ? rem : 0ull;
		#pragma unroll
		for ( int off = 16; off > 0; off >>= 1 ) {
			const unsigned long long o = __shfl_xor_sync( 0xffffffffu, win, off );
			win = o > win ? o : win;
		}
		const unsigned long long prev = __shfl_up_sync( 0xffffffffu, top, 1 );
		if ( lane < top_k && win > top ) top = ( lane == 0 || win <= prev ) ? win : prev;
		thresh = __shfl_sync( 0xffffffffu, top, top_k - 1 );
		if ( rem == win ) {
			unsigned long long nx = 0ull;
			#pragma unroll
			for ( int i = 0; i < EPL; ++i ) nx = key[i] < win && key[i] > nx ? key[i] : nx;
			rem = nx;
		}
	}
	return top;
}

// Decode rows (1 to 8) of the softmax router in one launch: router_mma_logits, then the last block to finish sums each row's PARTS parts in order
// (a warp a row, EPL experts a lane) and selects on router_key / router_warp_topk; the softmax over the chosen is router_softmax_select_kernel's.
// The sums run in another order than the two-kernel path's FMA chains (a route can differ at an FP32 near-tie); a row's logits do not depend
// on the other rows. With disp the last block also builds the NVFP4 dispatch of this rank's experts (nvfp4_moe_dispatch's), so the expert pass
// skips that launch. done: the finished blocks, left zero for the next call. WIDE: the indices / weights top_k + 1 a row, the last the shared
// expert's slot, which the expert kernels fill (MoE::forward's shared_gate_w); the dispatch lists the routes' indices in that layout
template <int PARTS, int EPL, bool WIDE = false>
__global__ __launch_bounds__( 256 )
void router_mma_softmax_kernel(
	const half* __restrict__ x,
	const half* __restrict__ router_weights,
	float* __restrict__ partials,
	unsigned* __restrict__ done,
	int* __restrict__ topk_indices,
	half* __restrict__ topk_weights,
	int hidden_size,
	int num_experts,
	int top_k,
	int rows,
	int round_fp16,
	int* __restrict__ disp,
	int min_expert,
	int num_local,
	uint32_t* __restrict__ heat,
	const uint32_t* __restrict__ keep_mask,
	const pod::BatchRows* __restrict__ rows_desc,
	int keep_stride,
	int row0,
	uint32_t* __restrict__ keep_counts,
	const int* __restrict__ keep_active,
	int counts_stride
) {
	const int W = top_k + ( WIDE ? 1 : 0 );
	__shared__ int s_sel[8 * 16];   // the chosen experts, for the dispatch
	__shared__ int s_cnt[ROUTER_MAX_EXPERTS];
	__shared__ int s_nact;
	if ( !router_mma_logits( x, router_weights, partials, done, hidden_size, num_experts, rows ) ) return;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, E = num_experts;
	if ( warp < rows ) {
		const int row = warp;
		float p[EPL][PARTS];
		#pragma unroll
		for ( int i = 0; i < EPL; ++i ) {
			#pragma unroll
			for ( int pt = 0; pt < PARTS; ++pt ) p[i][pt] = __ldcg( partials + ( static_cast<size_t>( pt ) * 8 + row ) * E + lane + 32 * i );
		}
		unsigned long long key[EPL];
		unsigned long long best = 0ull;
		// option keep: the row's slot's set (an expert outside it is never chosen)
		const uint32_t* km = keep_mask != nullptr ? keep_mask + static_cast<size_t>( rows_desc->slot[row0 + row] ) * keep_stride : nullptr;
		#pragma unroll
		for ( int i = 0; i < EPL; ++i ) {
			float v = 0.0f;
			#pragma unroll
			for ( int pt = 0; pt < PARTS; ++pt ) v += p[i][pt];
			v = round_fp16 ? __half2float( __float2half_rn( v ) ) : v;
			if ( km != nullptr && !( ( km[i] >> lane ) & 1u ) ) v = -INFINITY;
			key[i] = router_key( v, lane + 32 * i );
			best = key[i] > best ? key[i] : best;
		}
		const unsigned long long mine = router_warp_topk<EPL>( key, best, top_k, lane );   // lane k: the k-th best
		const unsigned ord = static_cast<unsigned>( mine >> 32 );
		const float v = __uint_as_float( ( ord & 0x80000000u ) ? ( ord & 0x7fffffffu ) : ~ord );
		const float v0 = __shfl_sync( 0xffffffffu, v, 0 );
		const float ex = lane < top_k ? __expf( v - v0 ) : 0.0f;
		float sum = 0.0f;
		for ( int i = 0; i < top_k; ++i ) sum += __shfl_sync( 0xffffffff, ex, i );
		if ( lane < top_k ) {
			const int chosen = static_cast<int>( ~static_cast<unsigned>( mine ) );
			topk_indices[row * W + lane] = chosen;
			topk_weights[row * W + lane] = __float2half_rn( ex / sum );
			s_sel[row * top_k + lane] = chosen;
			if ( keep_counts != nullptr ) {   // option keep: a prompt row counts its routes
				const int slot = rows_desc->slot[row0 + row];
				if ( keep_active[slot] == 0 ) atomicAdd( keep_counts + static_cast<size_t>( slot ) * counts_stride + chosen, 1u );
			}
		}
	}
	if ( disp == nullptr ) return;
	// the NVFP4 dispatch of this rank's experts (nvfp4_moe_dispatch's): per-expert route lists, counts, the active list
	for ( int le = threadIdx.x; le < num_local; le += blockDim.x ) s_cnt[le] = 0;
	if ( threadIdx.x == 0 ) s_nact = 0;
	__syncthreads();
	int* list = disp + MOE_NVFP4_DISP_HDR + 2 * num_local;
	for ( int rt = threadIdx.x; rt < rows * top_k; rt += blockDim.x ) {
		const int le = s_sel[rt] - min_expert;
		if ( static_cast<unsigned>( le ) < static_cast<unsigned>( num_local ) ) list[le * MOE_NVFP4_ROWS + atomicAdd( &s_cnt[le], 1 )] = WIDE ? ( rt / top_k ) * W + rt % top_k : rt;
	}
	__syncthreads();
	for ( int le = threadIdx.x; le < num_local; le += blockDim.x ) {
		const int c = s_cnt[le];
		disp[MOE_NVFP4_DISP_HDR + le] = c;
		if ( c > 0 ) {
			disp[MOE_NVFP4_DISP_HDR + num_local + atomicAdd( &s_nact, 1 )] = le;
			if ( heat != nullptr ) atomicAdd( heat + le, static_cast<uint32_t>( c ) );
		}
	}
	__syncthreads();
	if ( threadIdx.x == 0 ) disp[0] = s_nact;
}

// Decode rows (1 to 8) of the sigmoid router (GLM) in one launch: router_mma_logits, then the last block's warp a row sums each expert's PARTS
// parts in order, scores it as router_select_kernel does (the sigmoid, plus e_score_bias, the slot's steering bias and expert_bias for the
// selection), selects on router_key / router_warp_topk and weights the chosen by their raw scores over the sum in rank order, times scale. The
// logit sums run in another order than the two-kernel path's (a route can differ at an FP32 near-tie)
template <int PARTS, int EPL>
__global__ __launch_bounds__( 256 )
void router_mma_sigmoid_kernel(
	const half* __restrict__ x,
	const half* __restrict__ router_weights,
	float* __restrict__ partials,
	unsigned* __restrict__ done,
	const float* __restrict__ e_score_bias,
	const float* __restrict__ slot_bias,
	const pod::BatchRows* __restrict__ rows_desc,
	int bias_stride,
	const float* __restrict__ expert_bias,
	int* __restrict__ topk_indices,
	half* __restrict__ topk_weights,
	int hidden_size,
	int num_experts,
	int top_k,
	int rows,
	float routed_scaling_factor,
	const uint32_t* __restrict__ keep_mask,
	int keep_stride,
	uint32_t* __restrict__ keep_counts,
	const int* __restrict__ keep_active,
	int counts_stride,
	int row0
) {
	__shared__ float s_raw[8][32 * EPL];
	if ( !router_mma_logits( x, router_weights, partials, done, hidden_size, num_experts, rows ) ) return;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, E = num_experts;
	if ( warp >= rows ) return;
	const int row = warp;
	float p[EPL][PARTS];
	#pragma unroll
	for ( int i = 0; i < EPL; ++i ) {
		#pragma unroll
		for ( int pt = 0; pt < PARTS; ++pt ) p[i][pt] = __ldcg( partials + ( static_cast<size_t>( pt ) * 8 + row ) * E + lane + 32 * i );
	}
	const float* sb = slot_bias != nullptr ? slot_bias + static_cast<size_t>( rows_desc->slot[row] ) * bias_stride : nullptr;
	const int kslot = keep_mask != nullptr || keep_counts != nullptr ? rows_desc->slot[row0 + row] : 0;   // option keep: the row's slot's set
	const uint32_t* km = keep_mask != nullptr ? keep_mask + static_cast<size_t>( kslot ) * keep_stride : nullptr;
	unsigned long long key[EPL];
	unsigned long long best = 0ull;
	#pragma unroll
	for ( int i = 0; i < EPL; ++i ) {
		const int ex = lane + 32 * i;
		float v = 0.0f;
		#pragma unroll
		for ( int pt = 0; pt < PARTS; ++pt ) v += p[i][pt];
		const float raw = engine::math::sigmoid( v );
		float sel = raw;
		if ( e_score_bias != nullptr ) sel += e_score_bias[ex];
		if ( sb != nullptr ) sel += sb[ex];
		if ( expert_bias != nullptr ) sel += expert_bias[ex];
		if ( km != nullptr && !( ( km[i] >> lane ) & 1u ) ) sel = -INFINITY;
		s_raw[row][ex] = raw;
		key[i] = router_key( sel, ex );
		best = key[i] > best ? key[i] : best;
	}
	__syncwarp();
	const unsigned long long mine = router_warp_topk<EPL>( key, best, top_k, lane );   // lane k: the k-th best
	const int chosen = static_cast<int>( ~static_cast<unsigned>( mine ) );
	const float sk = lane < top_k ? s_raw[row][chosen] : 0.0f;
	float sum = 0.0f;
	for ( int i = 0; i < top_k; ++i ) sum += __shfl_sync( 0xffffffff, sk, i );
	const float inv_sum = routed_scaling_factor / ( sum + 1e-9f );
	if ( lane < top_k ) {
		topk_indices[row * top_k + lane] = chosen;
		topk_weights[row * top_k + lane] = __float2half_rn( sk * inv_sum );
		if ( keep_counts != nullptr && keep_active[kslot] == 0 ) atomicAdd( keep_counts + static_cast<size_t>( kslot ) * counts_stride + chosen, 1u );
	}
}

__global__ void router_zero_u32_kernel( unsigned* p ) { p[threadIdx.x] = 0u; }

// The non-gated experts' activation (NemoChonk) on the heavy path: out = relu( c tanh( in / c ) )^2
__global__ void moe_relu2c_kernel( const half* __restrict__ in, half* __restrict__ out, size_t n, float c ) {
	const size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
	if ( i >= n ) return;
	const float t = fmaxf( c * tanhf( __half2float( in[i] ) / c ), 0.0f );
	out[i] = __float2half_rn( t * t );
}

// The persistent kernel's route-out mode (prefill chunks): row pos of route_out holds route pos's down projection in its rotated basis. A warp
// per (row, 128-wide chunk) sums the row's local routes in route order: each chunk through the 128-point Hadamard (the shuffle of
// had_hf_r_128_d_inner), times w / sqrt(128) and the expert's output scales (svh), in FP32, rounded to FP16 once
__global__ void moe_combine_routes_kernel(
	const half* __restrict__ route_out,
	const int* __restrict__ route_pos,
	const int* __restrict__ sel,
	const half* __restrict__ route_w,
	const half* const* __restrict__ down_svh,
	int routing_first,
	int rows,
	int top_k,
	int hidden,
	half* __restrict__ out
) {
	const int warp = static_cast<int>( ( blockIdx.x * static_cast<size_t>( blockDim.x ) + threadIdx.x ) >> 5 ), lane = threadIdx.x & 31;
	const int chunks = hidden / 128;
	if ( warp >= rows * chunks ) return;
	const int row = warp / chunks, c = warp % chunks;
	float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
	for ( int k = 0; k < top_k; ++k ) {
		const int pos = route_pos[row * top_k + k];
		if ( pos < 0 ) continue;
		const uint2 raw = reinterpret_cast<const uint2*>( route_out + static_cast<size_t>( pos ) * hidden + c * 128 )[lane];
		const float2 a = __half22float2( *reinterpret_cast<const half2*>( &raw.x ) ), b = __half22float2( *reinterpret_cast<const half2*>( &raw.y ) );
		const float s0 = a.x + a.y, d0 = a.x - a.y, s1 = b.x + b.y, d1 = b.x - b.y;
		float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
		#pragma unroll
		for ( int i = 1; i < 32; i <<= 1 ) {
			const float p0 = __shfl_xor_sync( 0xffffffffu, h0, i ), p1 = __shfl_xor_sync( 0xffffffffu, h1, i );
			const float p2 = __shfl_xor_sync( 0xffffffffu, h2, i ), p3 = __shfl_xor_sync( 0xffffffffu, h3, i );
			const bool upper = ( lane & i ) != 0;
			h0 = ( upper ? -h0 : h0 ) + p0;
			h1 = ( upper ? -h1 : h1 ) + p1;
			h2 = ( upper ? -h2 : h2 ) + p2;
			h3 = ( upper ? -h3 : h3 ) + p3;
		}
		const float r = 0.088388347648f * __half2float( route_w[row * top_k + k] );
		const uint2 sraw = reinterpret_cast<const uint2*>( down_svh[sel[row * top_k + k] - routing_first] + c * 128 )[lane];
		const float2 sa = __half22float2( *reinterpret_cast<const half2*>( &sraw.x ) ), sb = __half22float2( *reinterpret_cast<const half2*>( &sraw.y ) );
		acc0 += h0 * r * sa.x;
		acc1 += h1 * r * sa.y;
		acc2 += h2 * r * sb.x;
		acc3 += h3 * r * sb.y;
	}
	const half2 o01 = __floats2half2_rn( acc0, acc1 ), o23 = __floats2half2_rn( acc2, acc3 );
	uint2 w;
	w.x = *reinterpret_cast<const uint32_t*>( &o01 );
	w.y = *reinterpret_cast<const uint32_t*>( &o23 );
	reinterpret_cast<uint2*>( out + static_cast<size_t>( row ) * hidden + c * 128 )[lane] = w;
}

// out = sum over group planes in group order (fixed order, so the result is independent of group timing)
__global__ void moe_sum_planes_kernel(
	const half* __restrict__ planes,
	half* __restrict__ out,
	int n,
	int num_groups
) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= n ) return;
	float acc = __half2float( planes[i] );
	for ( int g = 1; g < num_groups; ++g ) {
		acc += __half2float( planes[static_cast<size_t>( g ) * n + i] );
	}
	out[i] = __float2half_rn( acc );
}

// Same sum, eight halves per thread (128-bit loads and store); same FP32 order per element
__global__ void moe_sum_planes8_kernel(
	const half* __restrict__ planes,
	half* __restrict__ out,
	int n8,
	int num_groups
) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= n8 ) return;
	const uint4* p = reinterpret_cast<const uint4*>( planes );
	float acc[8];
	#pragma unroll
	for ( int g = 0; g < MOE_MAX_GROUPS; ++g ) {
		if ( g >= num_groups ) break;
		const uint4 raw = p[static_cast<size_t>( g ) * n8 + i];
		const half2* h2 = reinterpret_cast<const half2*>( &raw );
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			const float2 f = __half22float2( h2[j] );
			if ( g == 0 ) {
				acc[2 * j] = f.x;
				acc[2 * j + 1] = f.y;
			}
			else {
				acc[2 * j] += f.x;
				acc[2 * j + 1] += f.y;
			}
		}
	}
	uint4 res;
	half2* r2 = reinterpret_cast<half2*>( &res );
	#pragma unroll
	for ( int j = 0; j < 4; ++j ) r2[j] = __floats2half2_rn( acc[2 * j], acc[2 * j + 1] );
	reinterpret_cast<uint4*>( out )[i] = res;
}

__global__ void moe_combine_kernel(
	const half* __restrict__ expert_parts,
	const half* __restrict__ topk_weights,
	const half* __restrict__ shared_out,
	half* __restrict__ output,
	int hidden_size,
	int top_k
) {
	int d = blockIdx.x * blockDim.x + threadIdx.x;
	if ( d >= hidden_size ) return;

	float sum = ( shared_out != nullptr ) ? __half2float( shared_out[d] ) : 0.0f;
	#pragma unroll
	for ( int k = 0; k < top_k; ++k ) {
		float w = __half2float( topk_weights[k] );
		float part = __half2float( expert_parts[k * hidden_size + d] );
		sum = fmaf( part, w, sum );
	}
	output[d] = __float2half_rn( sum );
}

__global__ void moe_accumulate_kernel(
	half* __restrict__ accum_out,
	const half* __restrict__ expert_out,
	half weight,
	int hidden_size
) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if ( tid < hidden_size ) {
		float cur = __half2float( accum_out[tid] );
		float val = __half2float( expert_out[tid] );
		float w = __half2float( weight );
		accum_out[tid] = __float2half_rn( fmaf( val, w, cur ) );
	}
}

// ---- heavy experts of a prefill chunk (moe_heavy_rows): an expert routed by many rows runs as FP16 dequantization + a tensor-core GEMM ----


// idx_out = the routes with the heavy experts' entries set to -1 (outside every expert range, so the dispatch skips them)
__global__ void moe_mask_heavy_kernel( const int* __restrict__ sel, int* __restrict__ out, const uint8_t* __restrict__ heavy, int n, int first, int last ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= n ) return;
	const int e = sel[i];
	out[i] = ( e >= first && e < last && heavy[e - first] ) ? -1 : e;
}

// xg[j] = x[tok[j]] for an expert's rows
__global__ void moe_gather_rows_kernel( const half* __restrict__ x, const int64_t* __restrict__ tok, half* __restrict__ xg, int hidden ) {
	const int j = blockIdx.x;
	const half* src = x + static_cast<size_t>( tok[j] ) * hidden;
	half* dst = xg + static_cast<size_t>( j ) * hidden;
	for ( int c = threadIdx.x; c < hidden; c += blockDim.x ) dst[c] = src[c];
}

// out[tok[j]] += w[j] * y[j]: one block per row; the rows of one expert are distinct tokens, so the adds of a launch do not collide
__global__ void moe_scatter_add_kernel( const half* __restrict__ y, const int64_t* __restrict__ tok, const half* __restrict__ w, half* __restrict__ out, int hidden ) {
	const int j = blockIdx.x;
	const float wj = __half2float( w[j] );
	half* dst = out + static_cast<size_t>( tok[j] ) * hidden;
	const half* src = y + static_cast<size_t>( j ) * hidden;
	for ( int c = threadIdx.x; c < hidden; c += blockDim.x ) dst[c] = __float2half( __half2float( dst[c] ) + wj * __half2float( src[c] ) );
}

// a heavy expert's rows go through the FP16 path in pieces of at most this many
constexpr int kHeavyPiece = 1024;

// The views of MoEScratch::heavy_ws (the routes) and of the planes buffer (a piece of an expert's rows: the heavy experts run after the planes have
// been summed into the output, so it is free by then)
struct HeavyBufs {
	int* idx;              // [routes] masked routes
	int64_t* tok;          // [routes] the heavy experts' tokens, expert by expert
	half* w;               // [routes] their routing weights
	uint8_t* mask;         // [experts] heavy or not
	int piece;             // rows per piece: kHeavyPiece or what the planes hold
	half *xg, *yg, *yu, *ya, *yd;   // [piece, hidden | intermediate | intermediate | intermediate | hidden]
};
size_t heavy_align( size_t v ) { return ( v + 255 ) & ~size_t( 255 ); }
size_t heavy_bytes( int routes, int experts ) {
	return heavy_align( routes * sizeof( int ) ) + heavy_align( routes * sizeof( int64_t ) ) + heavy_align( routes * sizeof( half ) ) + heavy_align( experts );
}
HeavyBufs heavy_bufs( const pod::MoEScratch& scratch, int experts, int hidden, int inter ) {
	char* p = static_cast<char*>( scratch.heavy_ws );
	const int routes = scratch.heavy_routes;
	HeavyBufs b;
	b.idx = reinterpret_cast<int*>( p ); p += heavy_align( routes * sizeof( int ) );
	b.tok = reinterpret_cast<int64_t*>( p ); p += heavy_align( routes * sizeof( int64_t ) );
	b.w = reinterpret_cast<half*>( p ); p += heavy_align( routes * sizeof( half ) );
	b.mask = reinterpret_cast<uint8_t*>( p );
	b.piece = static_cast<int>( MIN( static_cast<size_t>( kHeavyPiece ), scratch.planes_bytes / ( static_cast<size_t>( 2 * hidden + 3 * inter ) * sizeof( half ) ) ) );
	b.xg = scratch.planes;
	b.yg = b.xg + static_cast<size_t>( b.piece ) * hidden;
	b.yu = b.yg + static_cast<size_t>( b.piece ) * inter;
	b.ya = b.yu + static_cast<size_t>( b.piece ) * inter;
	b.yd = b.ya + static_cast<size_t>( b.piece ) * inter;
	return b;
}

} // namespace

namespace {
// router_mma_*_kernel's completion count: zeroed once per device (in stream order), left zero by every call
unsigned* router_done( cudaStream_t stream ) {
	static bool zeroed[64] = {};
	const int device = backend::get_device();
	unsigned* done = static_cast<unsigned*>( engine::core::scratch( "moe.router_done", 256 ) );
	if ( !zeroed[device] ) {
		router_zero_u32_kernel<<<1, 64, 0, stream>>>( done );
		zeroed[device] = true;
	}
	return done;
}

// router_mma_sigmoid_kernel's shape (GLM's router at decode rows: hidden 4096, 288 experts; 9 to 16 rows in two launches, without a slot bias)
bool fused_sigmoid_ok( int rows, int hidden_size, int num_experts, int top_k, bool slot_bias ) {
	static const bool fused = engine::runtime::options().router_fused;
	return fused && rows <= ( slot_bias ? 8 : 16 ) && hidden_size == 4096 && num_experts == 288 && top_k <= 16;
}
}

void MoERouter::route_topk(
	const pod::TensorView& x,
	const pod::TensorView& router_weights,
	const pod::TensorView& e_score_bias,
	int* d_topk_indices,
	half* d_topk_weights,
	int hidden_size,
	int num_experts,
	int top_k,
	float routed_scaling_factor,
	cudaStream_t stream,
	int rows,
	const float* slot_bias,
	const pod::BatchRows* d_rows,
	int bias_stride,
	const float* expert_bias,
	const uint32_t* keep_mask,
	int keep_stride,
	uint32_t* keep_counts,
	const int* keep_active,
	int counts_stride
) {
	ENGINE_ASSERT( rows >= 1 && rows <= pod::MAX_ROWS, "MoERouter::route_topk: rows out of range" );
	ENGINE_ASSERT( ( keep_mask == nullptr && keep_counts == nullptr ) || ( d_rows != nullptr && ( keep_mask == nullptr || keep_stride * 32 >= num_experts ) &&
		( keep_counts == nullptr || keep_active != nullptr ) ), "MoERouter::route_topk: keep_mask / keep_counts need the rows' slots" );
	ENGINE_ASSERT( slot_bias == nullptr || d_rows != nullptr, "MoERouter::route_topk: a slot bias needs the rows' slots" );
	ENGINE_ASSERT( top_k <= 16 && num_experts <= ROUTER_MAX_EXPERTS && hidden_size % 128 == 0, "MoERouter::route_topk: top_k / num_experts / hidden_size out of range" );
	ENGINE_ASSERT( hidden_size / 128 <= ROUTER_MAX_KSLICES, "MoERouter::route_topk: hidden_size exceeds the router k slices" );
	if ( fused_sigmoid_ok( rows, hidden_size, num_experts, top_k, slot_bias != nullptr ) ) {
		// one launch a group of up to 8 rows (router_mma_sigmoid_kernel), its completion count shared with the softmax router's
		unsigned* done = router_done( stream );
		const int parts = hidden_size / 512;
		float* partials = static_cast<float*>( engine::core::scratch( "moe.router_mma_parts", static_cast<size_t>( parts ) * 8 * num_experts * sizeof( float ) ) );
		for ( int r0 = 0; r0 < rows; r0 += 8 ) {
			const int rn = MIN( 8, rows - r0 );
			router_mma_sigmoid_kernel<8, 9><<<dim3( num_experts / 32, parts ), 256, 0, stream>>>( x.ptr<const half>() + static_cast<size_t>( r0 ) * hidden_size,
				router_weights.ptr<const half>(), partials, done, e_score_bias.ptr<const float>(), slot_bias, d_rows, bias_stride, expert_bias,
				d_topk_indices + static_cast<size_t>( r0 ) * top_k, d_topk_weights + static_cast<size_t>( r0 ) * top_k, hidden_size, num_experts, top_k, rn,
				routed_scaling_factor, keep_mask, keep_stride, keep_counts, keep_active, counts_stride, r0 );
		}
		return;
	}
	int k_slices = 0;
	const float* partials = launch_router_logits( x.ptr<const half>(), router_weights.ptr<const half>(), hidden_size, num_experts, rows, &k_slices, stream );
	router_select_kernel<<<dim3( rows ), dim3( ( num_experts + 31 ) / 32 * 32 ), 0, stream>>>(
		partials,
		e_score_bias.ptr<const float>(),
		slot_bias,
		d_rows,
		bias_stride,
		expert_bias,
		d_topk_indices,
		d_topk_weights,
		num_experts,
		top_k,
		routed_scaling_factor,
		k_slices,
		keep_mask,
		keep_stride,
		keep_counts,
		keep_active,
		counts_stride
	);
}

void MoERouter::select_topk( const float* logits, const pod::TensorView& e_score_bias, int* d_topk_indices, half* d_topk_weights, int num_experts, int top_k,
	float routed_scaling_factor, int rows, bool bias_on_logits, cudaStream_t stream ) {
	ENGINE_ASSERT( rows >= 1 && top_k <= 16 && num_experts <= ROUTER_MAX_EXPERTS, "MoERouter::select_topk: rows / top_k / num_experts out of range" );
	router_select_kernel<<<dim3( rows ), dim3( ( num_experts + 31 ) / 32 * 32 ), 0, stream>>>( logits, e_score_bias.ptr<const float>(), nullptr, nullptr, 0, nullptr,
		d_topk_indices, d_topk_weights, num_experts, top_k, routed_scaling_factor, 1, nullptr, 0, nullptr, nullptr, 0, bias_on_logits );
}

namespace {
// router_mma_softmax_kernel's shapes (the decode rows of the fused router: up to 8 a launch, 9 to 16 in two, a row routed as it is alone)
bool fused_router_ok( int rows, int hidden_size, int num_experts, int top_k ) {
	static const bool fused = engine::runtime::options().router_fused;
	const int parts = hidden_size / 512, epl = num_experts / 32;
	return fused && rows <= 16 && hidden_size % 512 == 0 && num_experts % 32 == 0 && top_k <= 16 &&
		( ( parts == 4 && ( epl == 8 || epl == 16 ) ) || ( ( parts == 5 || parts == 1 ) && epl == 16 ) );
}
}

bool MoERouter::shared_route_ok( int rows, int hidden_size, int num_experts, int top_k ) {
	return rows >= 1 && rows <= 8 && top_k < 16 && num_experts <= ROUTER_MAX_EXPERTS && fused_router_ok( rows, hidden_size, num_experts, top_k );
}

void MoERouter::route_softmax_topk(
	const pod::TensorView& x,
	const pod::TensorView& router_weights,
	int* d_topk_indices,
	half* d_topk_weights,
	int hidden_size,
	int num_experts,
	int top_k,
	cudaStream_t stream,
	int rows,
	Dispatch* dispatch,
	bool shared_slot,
	const uint32_t* keep_mask,
	const pod::BatchRows* d_rows,
	int keep_stride,
	uint32_t* keep_counts,
	const int* keep_active,
	int counts_stride
) {
	ENGINE_ASSERT( rows >= 1 && rows <= pod::MAX_ROWS, "MoERouter::route_softmax_topk: rows out of range" );
	ENGINE_ASSERT( ( keep_mask == nullptr && keep_counts == nullptr ) || ( d_rows != nullptr && ( keep_mask == nullptr || keep_stride * 32 >= num_experts ) &&
		( keep_counts == nullptr || keep_active != nullptr ) ), "MoERouter::route_softmax_topk: keep_mask / keep_counts need the rows' slots" );
	ENGINE_ASSERT( !shared_slot || ( top_k < 16 && rows <= pod::MAX_BATCH ) || shared_route_ok( rows, hidden_size, num_experts, top_k ),
		"MoERouter::route_softmax_topk: the shared expert's slot needs decode rows" );
	ENGINE_ASSERT( top_k <= 16 && num_experts <= ROUTER_MAX_EXPERTS && hidden_size % 128 == 0 && hidden_size / 128 <= ROUTER_MAX_KSLICES,
		"MoERouter::route_softmax_topk: top_k / num_experts / hidden_size out of range" );
	static const int round_fp16 = engine::runtime::options().router_fp16 ? 1 : 0;
	if ( fused_router_ok( rows, hidden_size, num_experts, top_k ) ) {
		const int parts = hidden_size / 512, epl = num_experts / 32;
		// one launch (router_mma_softmax_kernel)
		unsigned* done = router_done( stream );
		float* partials = static_cast<float*>( engine::core::scratch( "moe.router_mma_parts", static_cast<size_t>( parts ) * 8 * num_experts * sizeof( float ) ) );
		const dim3 grid( num_experts / 32, parts );
		// the NVFP4 dispatch too when asked (a local expert count that fits the kernel's shared counts; one launch only: the dispatch covers its rows)
		const bool disp = rows <= 8 && dispatch != nullptr && dispatch->disp != nullptr && dispatch->num_local <= ROUTER_MAX_EXPERTS;
		const int kslot = top_k + ( shared_slot ? 1 : 0 );
		for ( int r0 = 0; r0 < rows; r0 += 8 ) {
			const int rn = MIN( 8, rows - r0 );
			const half* xr = x.ptr<const half>() + static_cast<size_t>( r0 ) * hidden_size;
			int* ir = d_topk_indices + static_cast<size_t>( r0 ) * kslot;
			half* wr = d_topk_weights + static_cast<size_t>( r0 ) * kslot;
			#define ROUTER_MMA( P, L ) ( shared_slot ? router_mma_softmax_kernel<P, L, true> : router_mma_softmax_kernel<P, L> )<<<grid, 256, 0, stream>>>( xr, \
				router_weights.ptr<const half>(), partials, done, ir, wr, hidden_size, num_experts, top_k, rn, round_fp16, disp ? dispatch->disp : nullptr, \
				disp ? dispatch->min_expert : 0, disp ? dispatch->num_local : 0, disp ? dispatch->heat : nullptr, keep_mask, d_rows, keep_stride, r0, keep_counts, keep_active, counts_stride )
			if ( parts == 4 && epl == 8 ) ROUTER_MMA( 4, 8 );
			else if ( parts == 4 ) ROUTER_MMA( 4, 16 );
			else if ( parts == 5 ) ROUTER_MMA( 5, 16 );
			else ROUTER_MMA( 1, 16 );   // hidden 512 (test_ops_flash's router case)
			#undef ROUTER_MMA
		}
		if ( disp ) dispatch->built = true;
		return;
	}
	int k_slices = 0;
	const float* partials = launch_router_logits( x.ptr<const half>(), router_weights.ptr<const half>(), hidden_size, num_experts, rows, &k_slices, stream );
	router_softmax_select_kernel<<<dim3( rows ), dim3( 512 ), 0, stream>>>( partials, d_topk_indices, d_topk_weights, num_experts, top_k, k_slices, round_fp16,
		top_k + ( shared_slot ? 1 : 0 ), keep_mask, d_rows, keep_stride, keep_counts, keep_active, counts_stride );
}

void MoERouter::combine(
	const half* expert_parts,
	const half* topk_weights,
	const half* shared_out,
	half* output,
	int hidden_size,
	int top_k,
	cudaStream_t stream
) {
	int threads = 256;
	int blocks = ( hidden_size + threads - 1 ) / threads;
	moe_combine_kernel<<<dim3( blocks ), dim3( threads ), 0, stream>>>(
		expert_parts,
		topk_weights,
		shared_out,
		output,
		hidden_size,
		top_k
	);
}

void MoERouter::accumulate(
	half* accum_out,
	const half* expert_out,
	half weight,
	int hidden_size,
	cudaStream_t stream
) {
	if ( hidden_size <= 0 ) return;   // no rows (a prefill window's chunk that a truncated layer skips): a launch of no blocks is an error
	int threads = 256;
	int blocks = ( hidden_size + threads - 1 ) / threads;
	moe_accumulate_kernel<<<dim3( blocks ), dim3( threads ), 0, stream>>>(
		accum_out, expert_out, weight, hidden_size
	);
}

void MoERouter::accumulate(
	pod::TensorView& accum_out,
	const pod::TensorView& expert_out,
	half weight,
	int hidden_size,
	cudaStream_t stream
) {
	accumulate( accum_out.ptr<half>(), expert_out.ptr<const half>(), weight, hidden_size, stream );
}


void MoERouter::exl3_moe_dispatch(
	const int* selected_experts,
	const half* routing_weights,
	int64_t* expert_count,
	int64_t* token_sorted,
	half* weight_sorted,
	int* cursors,
	int num_experts,
	int routing_first,
	int routing_last,
	int4* active_experts,
	cudaStream_t stream,
	int rows,
	int chunk_rows,
	uint32_t* heat,
	int top_k,
	int* route_pos
) {
	const int n = top_k * rows;
	int device = 0;
	(void) cudaGetDevice( &device );
	int* locks = engine::modules::trellis_get_locks( device );
	int* sched = locks + MOE_SCHED_OFFSET;
	int num_groups = 1;

	moe_dispatch_hist_kernel<<<dim3( 1 ), dim3( MOE_HIST_THREADS ), 0, stream>>>(
		selected_experts,
		n,
		num_experts,
		routing_first,
		routing_last,
		expert_count,
		cursors,
		active_experts,
		sched,
		num_groups,
		chunk_rows,
		heat
	);

	moe_dispatch_scatter_kernel<<<dim3( ( n + 31 ) / 32 ), dim3( 32 ), 0, stream>>>(
		selected_experts,
		routing_weights,
		n,
		top_k,
		num_experts,
		routing_first,
		routing_last,
		token_sorted,
		weight_sorted,
		cursors,
		route_pos
	);
}

void MoE::init_device_ptrs(
	pod::MoELayerWeights& weights,
	pod::MemoryArena& arena,
	cudaStream_t stream
) {
	if ( weights.type == pod::QuantType::TRELLIS ) {
		const int E = weights.num_local_experts;
		std::vector<const void*> h_ptrs( 9 * E );
		for ( int e = 0; e < E; ++e ) {
			h_ptrs[0 * E + e] = weights.gate[e].w0.data;
			h_ptrs[1 * E + e] = weights.gate[e].w1.data;
			h_ptrs[2 * E + e] = weights.gate[e].w2.data;
			h_ptrs[3 * E + e] = weights.up[e].w0.data;
			h_ptrs[4 * E + e] = weights.up[e].w1.data;
			h_ptrs[5 * E + e] = weights.up[e].w2.data;
			h_ptrs[6 * E + e] = weights.down[e].w0.data;
			h_ptrs[7 * E + e] = weights.down[e].w1.data;
			h_ptrs[8 * E + e] = weights.down[e].w2.data;
		}
		void* d_ptrs = engine::core::arena_alloc( arena, 9 * E * sizeof( const void* ) );
		CUDA_CHECK( cudaMemcpyAsync( d_ptrs, h_ptrs.data(), 9 * E * sizeof( const void* ), cudaMemcpyHostToDevice, stream ) );
		if ( stream ) {
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
		}
		weights.device_ptrs = d_ptrs;
		bool extended = false;
		for ( int e = 0; e < E; ++e ) extended = extended || weights.gate[e].extended() || weights.up[e].extended() || weights.down[e].extended();
		if ( extended ) {
			// The tile companions sit in a table of their own: the expert tier copies and rewrites only the code rows above, the companions never move
			std::vector<const void*> h_ext( 6 * E );
			for ( int e = 0; e < E; ++e ) {
				const pod::LinearWeight* lw[3] = { &weights.gate[e], &weights.up[e], &weights.down[e] };
				for ( int q = 0; q < 3; ++q ) {
					h_ext[q * E + e] = lw[q]->w3.data;
					h_ext[( 3 + q ) * E + e] = lw[q]->w4.data;
				}
			}
			void* d_ext = engine::core::arena_alloc( arena, 6 * E * sizeof( const void* ) );
			CUDA_CHECK( cudaMemcpyAsync( d_ext, h_ext.data(), 6 * E * sizeof( const void* ), cudaMemcpyHostToDevice, stream ) );
			if ( stream ) {
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
			}
			weights.ext_ptrs = d_ext;
		}

		// Experts whose widths differ within the layer: a per-expert width table for the kernels, the widest tile named in bits_max.
		// (DeepSeek-V4.1's merged layers build their own after this call; the 2.60 bpw GLM is uniform per layer, 2.5, 3.5 or 4 bpw.)
		if ( weights.bits_dev == nullptr && E > 0 ) {
			const int first = weights.gate[0].bits;
			bool differ = false;
			int widest = first;
			bool anyhalf = false;
			std::vector<uint8_t> tab( 3 * static_cast<size_t>( E ) );
			for ( int e = 0; e < E; ++e ) {
				const int kb[3] = { weights.gate[e].bits, weights.up[e].bits, weights.down[e].bits };
				for ( int q = 0; q < 3; ++q ) {
					tab[static_cast<size_t>( q ) * E + e] = static_cast<uint8_t>( kb[q] );
					differ = differ || kb[q] != first;
					anyhalf = anyhalf || engine::modules::trellis_is_half( kb[q] );
					if ( engine::modules::trellis_tile_u16( kb[q] ) > engine::modules::trellis_tile_u16( widest ) ) widest = kb[q];
				}
			}
			if ( differ ) {
				weights.bits_dev = static_cast<uint8_t*>( engine::core::arena_alloc( arena, tab.size() ) );
				CUDA_CHECK( cudaMemcpyAsync( weights.bits_dev, tab.data(), tab.size(), cudaMemcpyHostToDevice, stream ) );
				if ( stream ) CUDA_CHECK( cudaStreamSynchronize( stream ) );
				weights.bits_max = widest;
				weights.bits_half = anyhalf;
			}
		}
	}
	if ( weights.type == pod::QuantType::GGUF ) {
		// 3 pointer arrays: each expert's gate, up and down blocks
		const int E = weights.num_local_experts;
		std::vector<const void*> h_ptrs( 3 * E );
		for ( int e = 0; e < E; ++e ) {
			h_ptrs[0 * E + e] = weights.gate[e].w0.data;
			h_ptrs[1 * E + e] = weights.up[e].w0.data;
			h_ptrs[2 * E + e] = weights.down[e].w0.data;
		}
		void* d = engine::core::arena_alloc( arena, 3 * E * sizeof( const void* ) );
		CUDA_CHECK( cudaMemcpyAsync( d, h_ptrs.data(), 3 * E * sizeof( const void* ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		weights.device_ptrs = d;
	}
	if ( weights.type == pod::QuantType::NVFP4 ) {
		// 6 pointer arrays (gate c/s, up c/s, down c/s) then 3 float arrays (global scales)
		const int E = weights.num_local_experts;
		std::vector<const void*> h_ptrs( 6 * E );
		std::vector<float> h_g( 3 * E );
		for ( int e = 0; e < E; ++e ) {
			h_ptrs[0 * E + e] = weights.gate[e].w0.data;
			h_ptrs[1 * E + e] = weights.gate[e].w1.data;
			h_ptrs[2 * E + e] = weights.up[e].w0.data;
			h_ptrs[3 * E + e] = weights.up[e].w1.data;
			h_ptrs[4 * E + e] = weights.down[e].w0.data;
			h_ptrs[5 * E + e] = weights.down[e].w1.data;
			h_g[0 * E + e] = weights.gate[e].alpha;
			h_g[1 * E + e] = weights.up[e].alpha;
			h_g[2 * E + e] = weights.down[e].alpha;
		}
		const size_t pb = 6 * E * sizeof( const void* );
		char* d = static_cast<char*>( engine::core::arena_alloc( arena, pb + 3 * E * sizeof( float ) ) );
		CUDA_CHECK( cudaMemcpyAsync( d, h_ptrs.data(), pb, cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaMemcpyAsync( d + pb, h_g.data(), 3 * E * sizeof( float ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		weights.device_ptrs = d;
	}
	if ( weights.type == pod::QuantType::FP16 ) {
		// dense FP16 experts: 3 pointer arrays, gate / up / down weights (slices of stacked tensors, or one tensor each)
		const int E = weights.num_local_experts;
		std::vector<const void*> h_ptrs( 3 * E );
		for ( int e = 0; e < E; ++e ) {
			h_ptrs[0 * E + e] = weights.gate[e].w0.data;
			h_ptrs[1 * E + e] = weights.up[e].w0.data;
			h_ptrs[2 * E + e] = weights.down[e].w0.data;
		}
		void* d = engine::core::arena_alloc( arena, 3 * E * sizeof( const void* ) );
		CUDA_CHECK( cudaMemcpyAsync( d, h_ptrs.data(), 3 * E * sizeof( const void* ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		weights.device_ptrs = d;
	}
	if ( weights.type == pod::QuantType::FP8 || weights.type == pod::QuantType::MXFP4 ) {
		// 6 pointer arrays as NVFP4's: gate codes / scales, up codes / scales, down codes / scales
		const int E = weights.num_local_experts;
		std::vector<const void*> h_ptrs( 6 * E );
		for ( int e = 0; e < E; ++e ) {
			const pod::LinearWeight* lw[3] = { &weights.gate[e], &weights.up[e], &weights.down[e] };
			for ( int p = 0; p < 3; ++p ) {
				ENGINE_ASSERT( weights.type == pod::QuantType::MXFP4 || lw[p]->w1.dtype == pod::DType::FP32, "MoE::init_device_ptrs: FP8 experts take F32 128 x 128 block scales" );
				h_ptrs[( 2 * p ) * E + e] = lw[p]->w0.data;
				h_ptrs[( 2 * p + 1 ) * E + e] = lw[p]->w1.data;
			}
		}
		void* d = engine::core::arena_alloc( arena, 6 * E * sizeof( const void* ) );
		CUDA_CHECK( cudaMemcpyAsync( d, h_ptrs.data(), 6 * E * sizeof( const void* ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		weights.device_ptrs = d;
	}
}

void MoE::init_shared_ptrs( pod::MoELayerWeights& weights, const pod::LinearWeight& gate, const pod::LinearWeight& up, const pod::LinearWeight& down,
	pod::MemoryArena& arena, cudaStream_t stream ) {
	ENGINE_ASSERT( weights.type == pod::QuantType::NVFP4 && gate.type == pod::QuantType::NVFP4 && up.type == pod::QuantType::NVFP4 && down.type == pod::QuantType::NVFP4 &&
		up.w0.shape[0] == weights.up[0].w0.shape[0] && down.w0.shape[0] == weights.down[0].w0.shape[0] && gate.w0.shape[1] == weights.gate[0].w0.shape[1],
		"MoE::init_shared_ptrs: the shared expert must be an NVFP4 expert of the routed experts' shape" );
	// init_device_ptrs' NVFP4 table with one more entry, the shared expert
	const int E = weights.num_local_experts + 1;
	std::vector<const void*> h_ptrs( 6 * E );
	std::vector<float> h_g( 3 * E );
	for ( int e = 0; e < E; ++e ) {
		const pod::LinearWeight& g = e < E - 1 ? weights.gate[e] : gate;
		const pod::LinearWeight& u = e < E - 1 ? weights.up[e] : up;
		const pod::LinearWeight& d = e < E - 1 ? weights.down[e] : down;
		h_ptrs[0 * E + e] = g.w0.data;
		h_ptrs[1 * E + e] = g.w1.data;
		h_ptrs[2 * E + e] = u.w0.data;
		h_ptrs[3 * E + e] = u.w1.data;
		h_ptrs[4 * E + e] = d.w0.data;
		h_ptrs[5 * E + e] = d.w1.data;
		h_g[0 * E + e] = g.alpha;
		h_g[1 * E + e] = u.alpha;
		h_g[2 * E + e] = d.alpha;
	}
	const size_t pb = 6 * E * sizeof( const void* );
	char* dv = static_cast<char*>( engine::core::arena_alloc( arena, pb + 3 * E * sizeof( float ) ) );
	CUDA_CHECK( cudaMemcpyAsync( dv, h_ptrs.data(), pb, cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( dv + pb, h_g.data(), 3 * E * sizeof( float ), cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	weights.shared_ptrs = dv;
}

pod::MoEScratch MoE::alloc_scratch(
	pod::MemoryArena& arena,
	int num_local_experts,
	int top_k,
	int hidden_size,
	int intermediate_size,
	int max_rows,
	bool nvfp4
) {
	// per-group buffers for the most groups a call takes (16 for sharded prefill chunks, more with moe_groups); the planes for 8 groups of max_rows rows
	// (moe_route_out=false prefill with more groups: as many as moe_groups asks for), and at least a row per route of max_rows rows
	const int groups = std::min( MOE_MAX_GROUPS, std::max( 16, engine::runtime::options().moe_groups ) );
	const int plane_groups = engine::runtime::options().moe_route_out ? 8 : std::min( MOE_MAX_GROUPS, std::max( 8, engine::runtime::options().moe_groups ) );
	const size_t E1 = static_cast<size_t>( num_local_experts ) + 1;
	pod::MoEScratch s;
	s.expert_count = static_cast<int64_t*>( engine::core::arena_alloc( arena, E1 * sizeof( int64_t ) ) );
	s.token_sorted = static_cast<int64_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( top_k ) * max_rows * sizeof( int64_t ) ) );
	s.weight_sorted = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( top_k ) * max_rows * sizeof( half ) ) );
	s.cursors = static_cast<int*>( engine::core::arena_alloc( arena, E1 * sizeof( int ) ) );
	// header + one item per (expert, chunk of >= 4 rows)
	s.active_experts = static_cast<int4*>( engine::core::arena_alloc( arena, ( 1 + E1 + static_cast<size_t>( top_k ) * max_rows / 4 ) * sizeof( int4 ) ) );
	const size_t state_elems = static_cast<size_t>( groups ) * 64 * hidden_size;
	const size_t interm_elems = static_cast<size_t>( groups ) * 64 * intermediate_size;
	s.state_g = static_cast<half*>( engine::core::arena_alloc( arena, state_elems * sizeof( half ) ) );
	s.state_u = static_cast<half*>( engine::core::arena_alloc( arena, state_elems * sizeof( half ) ) );
	s.interm_g = static_cast<half*>( engine::core::arena_alloc( arena, interm_elems * sizeof( half ) ) );
	s.interm_u = static_cast<half*>( engine::core::arena_alloc( arena, interm_elems * sizeof( half ) ) );
	// the planes hold a group's output each, or in the route-out prefill a row per route
	s.planes_bytes = static_cast<size_t>( std::max( plane_groups, top_k ) ) * max_rows * hidden_size * sizeof( half );
	s.planes = static_cast<half*>( engine::core::arena_alloc( arena, s.planes_bytes ) );
	s.route_pos = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( top_k ) * max_rows * sizeof( int ) ) );
	// Fused decode path: the rotated inputs and the gate/up partials alias the persistent kernel's staging buffers (a call runs
	// one path or the other, in stream order); the activation and the down partials are its own
	if ( hidden_size % 128 == 0 && intermediate_size % 128 == 0 ) {
		const size_t slots = MOE_COOP_MAX_SLOTS;
		s.coop_had_g = s.state_g;
		s.coop_had_u = s.state_u;
		// the gate / up partials of every split-k part: in the persistent kernel's staging when it holds them
		const size_t gu_bytes = static_cast<size_t>( MOE_COOP_KSPLIT_MAX ) * slots * intermediate_size * sizeof( float );
		const bool gu_alias = gu_bytes <= interm_elems * sizeof( half );
		s.coop_gu_g = gu_alias ? reinterpret_cast<float*>( s.interm_g ) : static_cast<float*>( engine::core::arena_alloc( arena, gu_bytes ) );
		s.coop_gu_u = gu_alias ? reinterpret_cast<float*>( s.interm_u ) : static_cast<float*>( engine::core::arena_alloc( arena, gu_bytes ) );
		s.coop_act = static_cast<half*>( engine::core::arena_alloc( arena, slots * intermediate_size * sizeof( half ) ) );
		s.coop_d_out = static_cast<float*>( engine::core::arena_alloc( arena, slots * hidden_size * sizeof( float ) ) );
		const size_t ctr_bytes = static_cast<size_t>( moe_coop_ctr_len( hidden_size, intermediate_size ) ) * sizeof( int );
		s.coop_ctr = static_cast<int*>( engine::core::arena_alloc( arena, ctr_bytes ) );
		CUDA_CHECK( cudaMemset( s.coop_ctr, 0, ctr_bytes ) );
	}
	const int heavy_min = runtime::options().moe_heavy_rows;
	if ( !nvfp4 && heavy_min > 0 && max_rows >= heavy_min && hidden_size % 128 == 0 && intermediate_size % 128 == 0 ) {
		s.heavy_routes = top_k * max_rows;
		s.heavy_ws = engine::core::arena_alloc( arena, heavy_bytes( s.heavy_routes, num_local_experts ) );
	}
	if ( nvfp4 ) {
		s.nv_h = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( MOE_NVFP4_ROWS ) * top_k * intermediate_size * sizeof( half ) ) );
		s.nv_partial = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( MOE_NVFP4_ROWS ) * top_k * hidden_size * sizeof( float ) ) );
		s.nv_disp = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( nvfp4_disp_ints( num_local_experts ) ) * sizeof( int ) ) );
		const size_t cb = static_cast<size_t>( hidden_size / 32 ) * sizeof( int );
		s.nv_ctr = static_cast<int*>( engine::core::arena_alloc( arena, cb ) );
		CUDA_CHECK( cudaMemset( s.nv_ctr, 0, cb ) );
#if !defined(USE_ROCM)
		// The tiled path for prefill chunks of up to MOE_NVFP4_ROWS rows, in the row path's buffers (the FP32 partials hold the FP16 ones twice over);
		// a model that hands it more rows a call (a prefill window) sizes its own with alloc_tiled
		if ( max_rows > pod::MAX_BATCH && runtime::options().moe_tiled_routes > 0 && hidden_size % 128 == 0 && intermediate_size % 128 == 0 )
			alloc_tiled( arena, s, MIN( max_rows, MOE_NVFP4_ROWS ), top_k, num_local_experts, hidden_size, intermediate_size );
#endif
	}
	return s;
}

void MoE::alloc_tiled( pod::MemoryArena& arena, pod::MoEScratch& s, int max_rows, int top_k, int num_local_experts, int hidden_size, int intermediate_size ) {
#if defined(USE_ROCM)
	( void ) arena; ( void ) s; ( void ) max_rows; ( void ) top_k; ( void ) num_local_experts; ( void ) hidden_size; ( void ) intermediate_size;
#else
	ENGINE_ASSERT( s.nv_h != nullptr && s.nv_partial != nullptr, "MoE::alloc_tiled: NVFP4 scratch first" );
	const size_t routes = static_cast<size_t>( max_rows ) * top_k;
	s.nv_tile_rows = max_rows;
	s.nv_th = max_rows <= MOE_NVFP4_ROWS ? s.nv_h : static_cast<half*>( engine::core::arena_alloc( arena, routes * intermediate_size * sizeof( half ) ) );
	s.nv_tp = max_rows <= 2 * MOE_NVFP4_ROWS ? reinterpret_cast<half*>( s.nv_partial ) : static_cast<half*>( engine::core::arena_alloc( arena, routes * hidden_size * sizeof( half ) ) );
	s.nv_sorted = static_cast<int*>( engine::core::arena_alloc( arena, routes * sizeof( int ) ) );
	s.nv_tiles = static_cast<int*>( engine::core::arena_alloc( arena, 4 * static_cast<size_t>( nvfp4_tiles_max( max_rows, top_k, num_local_experts ) ) * sizeof( int ) ) );
	s.nv_hdr = static_cast<int*>( engine::core::arena_alloc( arena, 4 * sizeof( int ) ) );
#endif
}

bool MoE::fused_decode( const pod::MoELayerWeights& weights, const pod::MoEScratch& scratch, int rows ) {
	const int ebits = weights.bits_dev ? weights.bits_max : weights.gate[0].bits;
	if ( weights.type == pod::QuantType::NVFP4 || weights.type == pod::QuantType::GGUF || weights.type == pod::QuantType::FP8 || weights.type == pod::QuantType::MXFP4 || weights.type == pod::QuantType::FP16 ) return true;   // no trellis workspace
#if defined(USE_ROCM)
	const bool bits_ok = ebits >= 1 && ebits <= 8;   // the ROCm launch (exl3_moe.cu) takes any width
#else
	auto bok = []( int b ) { return ( b >= 1 && b <= 4 ) || ( b >= 9 && b <= 11 ); };   // 9 to 11: the half-integer rates 1.5 to 3.5
	// 5 and 6 bpw: the tensor-core tile at one width a layer, plain trellises (no tile starts / gains)
	auto bok56 = [&]( int b ) { return ( b == 5 || b == 6 ) && weights.ext_ptrs == nullptr && weights.up[0].bits == b && weights.down[0].bits == b; };
	const bool bits_ok = weights.bits_dev ? bok( weights.bits_max ) : ( ( bok( ebits ) && bok( weights.up[0].bits ) && bok( weights.down[0].bits ) ) || bok56( ebits ) );
#endif
#if defined(USE_ROCM)
	const bool rows_ok = true;   // blocks of MOE_COOP_MAX_ROWS rows
#else
	const bool rows_ok = rows <= MOE_COOP_MAX_ROWS;
#endif
	return weights.type == pod::QuantType::TRELLIS && rows_ok && scratch.coop_ctr != nullptr && weights.top_k <= MOE_COOP_TOPK
		&& bits_ok && weights.up[0].mul1 && weights.gate[0].mul1 && weights.down[0].mul1;
}

void MoE::forward(
	const pod::TensorView& x,
	const pod::MoELayerWeights& weights,
	const int* d_topk_indices,
	const half* d_topk_weights,
	pod::TensorView& out,
	int start_expert,
	int end_expert,
	const pod::MoEScratch& scratch,
	float act_limit,
	cudaStream_t stream,
	bool nv_disp_ready,
	const half* shared_gate_w
) {
	const int rows = ( out.ndim >= 2 && out.shape[0] > 0 ) ? out.shape[0] : 1;
	// Concurrent expert groups: a rank has ~2 active experts at one row, ~13 at eight, all 72 in a prefill chunk, and
	// each group has fewer blocks, so wide grouping only pays once there are experts to run side by side.
	// Sharded experts (every rank runs every active expert, a quarter wide) want all groups at any row count: the active experts
	// are few per token but each pass is short, so the fixed phase costs hide behind the other groups
	const bool sharded = weights.num_local_experts > 72;
	const size_t plane_elems = static_cast<size_t>( rows ) * out.shape[out.ndim - 1];
	const int wide = rows > 128 && runtime::options().moe_prefill_tile ? 3 : rows > 8 ? 2 : 0;
	// Route-out (prefill chunks of trellis experts): the kernel writes every route's down projection to its own row of the planes buffer, and the
	// combine kernel sums a token's routes in route order (no per-group planes, no plane memset or sum), so the group count no longer costs memory:
	// 16 groups of 10 blocks (GLM at 4096 rows: sharded experts 46.2 -> 38.2 ms a layer, whole experts 31.3 -> 30.6)
	const bool route_out = wide == 3 && runtime::options().moe_route_out && weights.type == pod::QuantType::TRELLIS && scratch.route_pos != nullptr &&
		static_cast<size_t>( weights.top_k ) * plane_elems * sizeof( half ) <= scratch.planes_bytes;
	const int prefill_groups = runtime::options().moe_groups > 0 ? std::min( MOE_MAX_GROUPS, runtime::options().moe_groups ) : route_out ? 16 : 8;
	int num_groups = wide == 3 ? prefill_groups : sharded ? 8 : rows == 1 ? 1 : rows <= 16 ? 4 : 8;
	// the planes hold num_groups chunks of rows
	if ( !route_out && static_cast<size_t>( num_groups ) * plane_elems * sizeof( half ) > scratch.planes_bytes ) num_groups = 8;
	// Fused decode path: gate/up and down GEMV kernels over runs of rows that share an expert (exl3_moe_coop.cuh)
	// 1 to 4 bpw and the half-integer rates, mul1 experts (the int8 tile or the tensor-core one, by width, rows and tile order)
	if ( weights.type == pod::QuantType::GGUF ) {
		ENGINE_ASSERT( scratch.gguf_ws != nullptr && weights.device_ptrs != nullptr, "MoE::forward: GGUF experts need their scratch and init_device_ptrs" );
		MoEGguf::Table t;
		t.ptrs = static_cast<const void* const*>( weights.staged_ptrs != nullptr ? weights.staged_ptrs : weights.device_ptrs );   // a prefill layer reads its cold experts from the stage buffer
		t.num_local = weights.num_local_experts;
		t.num_global = weights.num_experts;
		t.host_experts = weights.host_experts;
		t.first_expert = start_expert;
		t.type[0] = static_cast<GgmlType>( weights.gate[0].gguf_type );
		t.type[1] = static_cast<GgmlType>( weights.up[0].gguf_type );
		t.type[2] = static_cast<GgmlType>( weights.down[0].gguf_type );
		t.hidden = x.shape[x.ndim - 1];
		t.inter = weights.gate[0].gguf_n;
		t.act_limit = act_limit;
		MoEGguf::forward( t, x.ptr<const half>(), rows, d_topk_indices, d_topk_weights, weights.top_k, out.ptr<half>(), scratch.gguf_ws, weights.heat, stream );
		return;
	}
	if ( weights.type == pod::QuantType::FP16 ) {
		ENGINE_ASSERT( scratch.fp16_ws != nullptr && weights.device_ptrs != nullptr, "MoE::forward: FP16 experts need their scratch and init_device_ptrs" );
		const int E = weights.num_local_experts;
		const half* const* pp = static_cast<const half* const*>( weights.device_ptrs );
		FP16ExpertTable t;
		t.gate = pp + 0 * E;
		t.up = pp + 1 * E;
		t.down = pp + 2 * E;
		t.num_local = E;
		t.min_expert = start_expert;
		t.num_global = weights.num_experts;
		t.hidden = x.shape[x.ndim - 1];
		t.inter = weights.gate[0].w0.shape[1];   // tagged (k, n) like the other formats' codes
		FP16MoE::forward( t, x.ptr<const half>(), rows, d_topk_indices, d_topk_weights, weights.top_k, out.ptr<half>(), scratch.fp16_ws, weights.heat, act_limit, stream );
		return;
	}
	if ( weights.type == pod::QuantType::FP8 ) {
		ENGINE_ASSERT( scratch.fp8_ws != nullptr && weights.device_ptrs != nullptr, "MoE::forward: FP8 experts need their scratch and init_device_ptrs" );
		const int E = weights.num_local_experts;
		const void* const* pp = static_cast<const void* const*>( weights.staged_ptrs != nullptr ? weights.staged_ptrs : weights.device_ptrs );
		FP8ExpertTable t;
		t.gate_c = reinterpret_cast<const uint8_t* const*>( pp + 0 * E ); t.gate_s = reinterpret_cast<const float* const*>( pp + 1 * E );
		t.up_c = reinterpret_cast<const uint8_t* const*>( pp + 2 * E );   t.up_s = reinterpret_cast<const float* const*>( pp + 3 * E );
		t.down_c = reinterpret_cast<const uint8_t* const*>( pp + 4 * E ); t.down_s = reinterpret_cast<const float* const*>( pp + 5 * E );
		t.num_local = E;
		t.min_expert = start_expert;
		t.num_global = weights.num_experts;
		t.hidden = x.shape[x.ndim - 1];
		t.inter = weights.gate[0].w0.shape[1];   // the codes are tagged (k, n)
		FP8MoE::forward( t, x.ptr<const half>(), rows, d_topk_indices, d_topk_weights, weights.top_k, out.ptr<half>(), scratch.fp8_ws, weights.heat, act_limit, stream );
		return;
	}
	if ( weights.type == pod::QuantType::MXFP4 ) {
		ENGINE_ASSERT( scratch.fp4_ws != nullptr && weights.device_ptrs != nullptr, "MoE::forward: MXFP4 experts need their scratch and init_device_ptrs" );
		const int E = weights.num_local_experts;
		const void* const* pp = static_cast<const void* const*>( weights.staged_ptrs != nullptr ? weights.staged_ptrs : weights.device_ptrs );
		FP4ExpertTable t;
		t.gate_c = reinterpret_cast<const uint8_t* const*>( pp + 0 * E ); t.gate_s = reinterpret_cast<const uint8_t* const*>( pp + 1 * E );
		t.up_c = reinterpret_cast<const uint8_t* const*>( pp + 2 * E );   t.up_s = reinterpret_cast<const uint8_t* const*>( pp + 3 * E );
		t.down_c = reinterpret_cast<const uint8_t* const*>( pp + 4 * E ); t.down_s = reinterpret_cast<const uint8_t* const*>( pp + 5 * E );
		t.num_local = E;
		t.min_expert = start_expert;
		t.num_global = weights.num_experts;
		t.hidden = x.shape[x.ndim - 1];
		t.inter = weights.gate[0].w0.shape[1];   // the codes are tagged (k / 2, n)
		if ( weights.act == 1 ) {   // non-gated clamped squared ReLU: no gate projection
			t.gate_c = nullptr;
			t.gate_s = nullptr;
			t.inter = weights.up[0].w0.shape[1];
		}
		FP4MoE::forward( t, x.ptr<const half>(), rows, d_topk_indices, d_topk_weights, weights.top_k, out.ptr<half>(), scratch.fp4_ws, weights.heat, act_limit, stream );
		return;
	}
	if ( weights.type == pod::QuantType::NVFP4 ) {
		ENGINE_ASSERT( scratch.nv_ctr != nullptr && weights.device_ptrs != nullptr && act_limit >= 0.0f, "MoE::forward: NVFP4 experts need nvfp4 scratch and init_device_ptrs" );
		const bool with_shared = shared_gate_w != nullptr;
		ENGINE_ASSERT( !with_shared || ( weights.shared_ptrs != nullptr && weights.staged_ptrs == nullptr && rows <= pod::MAX_BATCH && ( rows == 1 || nv_disp_ready || weights.sliced ) &&
			weights.num_local_experts % 32 == 0 && weights.num_experts > 0 && weights.num_experts <= 512 ), "MoE::forward: the shared route needs init_shared_ptrs, decode rows and the router's dispatch" );
		// with_shared: the table with the shared expert as one more local expert, routes top_k + 1 wide
		const int E = weights.num_local_experts + ( with_shared ? 1 : 0 ), topk = weights.top_k + ( with_shared ? 1 : 0 );
		const char* base = static_cast<const char*>( with_shared ? weights.shared_ptrs : weights.staged_ptrs != nullptr ? weights.staged_ptrs : weights.device_ptrs );   // a prefill layer reads its cold experts from the stage buffer
		const uint8_t* const* pp = reinterpret_cast<const uint8_t* const*>( base );
		const float* gg = reinterpret_cast<const float*>( base + 6 * E * sizeof( const void* ) );
		NVFP4ExpertTable t;
		t.gate_c = pp + 0 * E; t.gate_s = pp + 1 * E; t.up_c = pp + 2 * E; t.up_s = pp + 3 * E; t.down_c = pp + 4 * E; t.down_s = pp + 5 * E;
		t.gate_g = gg; t.up_g = gg + E; t.down_g = gg + 2 * E;
		t.num_local = E;
		t.min_expert = start_expert;
		t.hidden = x.shape[x.ndim - 1];
		t.inter = weights.up[0].w0.shape[0];   // up's packed codes are [inter, hidden / 2] bytes
		if ( with_shared ) {
			t.sh_gate = shared_gate_w;
			t.sh_ranks = weights.num_experts / weights.num_local_experts;
			t.sh_idx = const_cast<int*>( d_topk_indices );
			t.sh_wt = const_cast<half*>( d_topk_weights );
		}
		// Chunks with moe_tiled_routes routes an expert or more (over all ranks' experts) take the tiled path: the routes sorted by expert into tiles of
		// 64, an expert's weights decoded once per 32 of its rows (bench_nvfp4_moe: level with the row kernels at 2.5 to 4 routes an expert, ahead
		// from 5)
		static const int tiled_routes = runtime::options().moe_tiled_routes;
		if ( tiled_routes > 0 && scratch.nv_sorted != nullptr && rows <= scratch.nv_tile_rows && rows > pod::MAX_BATCH &&
			static_cast<long long>( rows ) * weights.top_k >= static_cast<long long>( tiled_routes ) * ( weights.num_experts > 0 ? weights.num_experts : 4 * E ) ) {
			NVFP4MoE::forward_tiled( t, x.ptr<const half>(), d_topk_indices, d_topk_weights, rows, weights.top_k, scratch.nv_th, scratch.nv_tp, scratch.nv_sorted,
				scratch.nv_tiles, scratch.nv_hdr, weights.heat, act_limit, out.ptr<half>(), stream );
			return;
		}
		if ( weights.sliced && weights.staged_ptrs == nullptr && NVFP4MoE::slices_ok( t, rows, topk ) ) {
			NVFP4MoE::forward_slices( t, x.ptr<const half>(), d_topk_indices, d_topk_weights, rows, topk, scratch.nv_h, scratch.nv_partial, scratch.nv_disp, scratch.nv_ctr,
				with_shared ? nullptr : weights.heat, act_limit, out.ptr<half>(), stream, nv_disp_ready );
			return;
		}
		for ( int r0 = 0; r0 < rows; r0 += MOE_NVFP4_ROWS ) {
			const int rn = MIN( MOE_NVFP4_ROWS, rows - r0 );
			NVFP4MoE::forward_rows( t, x.ptr<const half>() + static_cast<size_t>( r0 ) * t.hidden, d_topk_indices + static_cast<size_t>( r0 ) * topk,
				d_topk_weights + static_cast<size_t>( r0 ) * topk, rn, topk, scratch.nv_h, scratch.nv_partial, scratch.nv_disp, scratch.nv_ctr,
				with_shared ? nullptr : weights.heat, act_limit, out.ptr<half>() + static_cast<size_t>( r0 ) * t.hidden, stream, nv_disp_ready && rows == rn );
		}
		return;
	}
	const int ebits = weights.gate[0].bits;
	if ( MoE::fused_decode( weights, scratch, rows ) ) {
		const int E = weights.num_local_experts;
		const void** d_ptrs = static_cast<const void**>( weights.device_ptrs );
		MoeCoopParams p = {};
		p.x = x.ptr<const half>();
		p.sel = d_topk_indices;
		p.rw = d_topk_weights;
		p.out = out.ptr<half>();
		p.heat = weights.heat;
		p.bsz = rows;
		p.min_expert = start_expert;
		p.max_expert = end_expert;
		p.H = weights.up[0].w1.shape[0];
		p.I = weights.up[0].w2.shape[0];
		p.topk = weights.top_k;
		p.bits = ebits;
		p.bits_g = ebits; p.bits_u = weights.bits_dev ? ebits : weights.up[0].bits; p.bits_d = weights.bits_dev ? ebits : weights.down[0].bits;
		p.bits_tab = weights.bits_dev;
		p.num_local = E;
		p.act_limit = act_limit;
		p.act = weights.act;
		p.g_trellis = reinterpret_cast<const uint16_t* const*>( d_ptrs + 0 * E );
		p.g_suh = reinterpret_cast<const half* const*>( d_ptrs + 1 * E );
		p.g_svh = reinterpret_cast<const half* const*>( d_ptrs + 2 * E );
		p.u_trellis = reinterpret_cast<const uint16_t* const*>( d_ptrs + 3 * E );
		p.u_suh = reinterpret_cast<const half* const*>( d_ptrs + 4 * E );
		p.u_svh = reinterpret_cast<const half* const*>( d_ptrs + 5 * E );
		p.d_trellis = reinterpret_cast<const uint16_t* const*>( d_ptrs + 6 * E );
		p.d_suh = reinterpret_cast<const half* const*>( d_ptrs + 7 * E );
		p.d_svh = reinterpret_cast<const half* const*>( d_ptrs + 8 * E );
		if ( weights.ext_ptrs != nullptr ) {
			const void** x_ptrs = static_cast<const void**>( weights.ext_ptrs );
			p.g_tstart = reinterpret_cast<const uint16_t* const*>( x_ptrs + 0 * E );
			p.u_tstart = reinterpret_cast<const uint16_t* const*>( x_ptrs + 1 * E );
			p.d_tstart = reinterpret_cast<const uint16_t* const*>( x_ptrs + 2 * E );
			p.g_tgain = reinterpret_cast<const uint8_t* const*>( x_ptrs + 3 * E );
			p.u_tgain = reinterpret_cast<const uint8_t* const*>( x_ptrs + 4 * E );
			p.d_tgain = reinterpret_cast<const uint8_t* const*>( x_ptrs + 5 * E );
		}
		p.had_g = scratch.coop_had_g;
		p.had_u = scratch.coop_had_u;
		p.gu_g = scratch.coop_gu_g;
		p.gu_u = scratch.coop_gu_u;
		p.act_out = scratch.coop_act;
		p.d_out = scratch.coop_d_out;
		p.ctr_a = scratch.coop_ctr;
		p.ctr_b = p.ctr_a + MOE_COOP_MAX_SLOTS * ( p.I / 128 );
		p.runs = p.ctr_b + MOE_COOP_MAX_ROWS * ( p.H / 128 );
		int device = 0;
		CUDA_CHECK( cudaGetDevice( &device ) );
		CUDA_CHECK( cudaMemsetAsync( p.out, 0, static_cast<size_t>( rows ) * p.H * sizeof( half ), stream ) );
#if defined(USE_ROCM)
		ENGINE_ASSERT( weights.ext_ptrs == nullptr, "MoE::forward (ROCm): the extended trellis (tile starts / gains) runs on the CUDA coop kernels only" );
		ENGINE_ASSERT( weights.act == 0, "MoE::forward (ROCm): non-gated trellis experts run on the CUDA kernels only" );
		// Prefill chunks: the routes grouped by expert (the planes buffer, unused here, is its workspace); else blocks of MOE_COOP_MAX_ROWS rows
		// (the scratch holds that many slots)
		p.grp_ws = scratch.planes;
		p.grp_ws_bytes = scratch.planes_bytes;
		if ( rows > MOE_COOP_MAX_ROWS && exl3_moe_rocm_grouped_launch( p, stream ) ) return;
		for ( int r0 = 0; r0 < rows; r0 += MOE_COOP_MAX_ROWS ) {
			MoeCoopParams pc = p;
			pc.bsz = MIN( MOE_COOP_MAX_ROWS, rows - r0 );
			pc.x += static_cast<size_t>( r0 ) * p.H;
			pc.sel += static_cast<size_t>( r0 ) * p.topk;
			pc.rw += static_cast<size_t>( r0 ) * p.topk;
			pc.out += static_cast<size_t>( r0 ) * p.H;
			exl3_moe_rocm_launch( pc, stream );
		}
#else
		EXL3_TILES_CALL( weights.gate[0].volta_tiles, exl3_moe_coop_launch, p, device, stream );
#endif
		return;
	}
	half* target = route_out || num_groups > 1 ? scratch.planes : out.ptr<half>();
	if ( !route_out ) CUDA_CHECK( cudaMemsetAsync( target, 0, plane_elems * num_groups * sizeof( half ), stream ) );

	switch ( weights.type ) {
		case pod::QuantType::TRELLIS: {
			const int E = weights.num_local_experts;
			const int K_gate = weights.bits_dev ? weights.bits_max : weights.gate[0].bits;   // the widest when the widths are per expert
			const int K_up = weights.bits_dev ? weights.bits_max : weights.up[0].bits;
			const int K_down = weights.bits_dev ? weights.bits_max : weights.down[0].bits;
			ENGINE_ASSERT( weights.device_ptrs != nullptr, "MoE::forward: init_device_ptrs not called" );
			auto kok = []( int b ) { return ( b >= 1 && b <= 6 ) || ( b >= 9 && b <= 11 ); };
			ENGINE_ASSERT( kok( K_gate ) && kok( K_up ) && kok( K_down ), "MoE::forward: persistent trellis MoE kernel is instantiated for 1 to 6-bit experts (6: one width for gate, up and down) and 1.5 / 2.5 / 3.5 bpw" );

			// moe_heavy_rows: the experts of this chunk routed by at least that many rows run as FP16 dequantization + a tensor-core GEMM after the
			// quantized kernel has done the others (their routes are masked out of a second dispatch); none heavy, the first dispatch stands
			struct Heavy { int e, count, off; };
			std::vector<Heavy> heavy;
			const int heavy_min = runtime::options().moe_heavy_rows;
			const int H = x.shape[x.ndim - 1], Iw = weights.up[0].w2.shape[0];
			const int routes = rows * weights.top_k;
			const HeavyBufs hb = scratch.heavy_ws != nullptr ? heavy_bufs( scratch, E, H, Iw ) : HeavyBufs{};
			const bool plan = scratch.heavy_ws != nullptr && heavy_min > 0 && rows >= heavy_min && routes <= scratch.heavy_routes && hb.piece >= 64;
			const int* routed = d_topk_indices;   // the selection the last dispatch sorted (the combine reads the experts' scales by it)
			auto dispatch = [&]( const int* sel, uint32_t* heat ) {
				MoERouter::exl3_moe_dispatch( sel, d_topk_weights, scratch.expert_count, scratch.token_sorted, scratch.weight_sorted, scratch.cursors, E,
					start_expert, end_expert, scratch.active_experts, stream, rows, wide == 3 ? 32 : wide == 2 ? 16 : 4, heat, weights.top_k,
					route_out ? scratch.route_pos : nullptr );
				routed = sel;
			};
			dispatch( d_topk_indices, weights.heat );
			if ( plan ) {
				std::vector<int64_t> cnt( E );
				std::vector<int> cur( E );
				CUDA_CHECK( cudaMemcpyAsync( cnt.data(), scratch.expert_count, E * sizeof( int64_t ), cudaMemcpyDeviceToHost, stream ) );
				CUDA_CHECK( cudaMemcpyAsync( cur.data(), scratch.cursors, E * sizeof( int ), cudaMemcpyDeviceToHost, stream ) );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				std::vector<uint8_t> mask( E, 0 );
				int total = 0;
				for ( int e = 0; e < E; ++e ) {
					if ( cnt[e] < heavy_min ) continue;
					heavy.push_back( { e, static_cast<int>( cnt[e] ), total } );
					mask[e] = 1;
					total += static_cast<int>( cnt[e] );
				}
				if ( !heavy.empty() ) {
					// the heavy experts' segments of the sorted routes, before the second dispatch reuses those buffers
					for ( const Heavy& h : heavy ) {
						CUDA_CHECK( cudaMemcpyAsync( hb.tok + h.off, scratch.token_sorted + cur[h.e], h.count * sizeof( int64_t ), cudaMemcpyDeviceToDevice, stream ) );
						CUDA_CHECK( cudaMemcpyAsync( hb.w + h.off, scratch.weight_sorted + cur[h.e], h.count * sizeof( half ), cudaMemcpyDeviceToDevice, stream ) );
					}
					CUDA_CHECK( cudaMemcpyAsync( hb.mask, mask.data(), E, cudaMemcpyHostToDevice, stream ) );   // pageable: staged before the call returns
					moe_mask_heavy_kernel<<<static_cast<unsigned>( ( routes + 255 ) / 256 ), 256, 0, stream>>>( d_topk_indices, hb.idx, hb.mask, routes, start_expert, end_expert );
					dispatch( hb.idx, nullptr );   // the routes were counted by the first dispatch
				}
			}

			const void** d_ptrs = static_cast<const void**>( weights.staged_ptrs != nullptr ? weights.staged_ptrs : weights.device_ptrs );
			const uint16_t** gate_trellis = reinterpret_cast<const uint16_t**>( d_ptrs + 0 * E );
			const half** gate_suh = reinterpret_cast<const half**>( d_ptrs + 1 * E );
			const half** gate_svh = reinterpret_cast<const half**>( d_ptrs + 2 * E );
			const uint16_t** up_trellis = reinterpret_cast<const uint16_t**>( d_ptrs + 3 * E );
			const half** up_suh = reinterpret_cast<const half**>( d_ptrs + 4 * E );
			const half** up_svh = reinterpret_cast<const half**>( d_ptrs + 5 * E );
			const uint16_t** down_trellis = reinterpret_cast<const uint16_t**>( d_ptrs + 6 * E );
			const half** down_suh = reinterpret_cast<const half**>( d_ptrs + 7 * E );
			const half** down_svh = reinterpret_cast<const half**>( d_ptrs + 8 * E );

			// the experts' tile order picks the kernel copy (exl3_vl.cuh)
#if ENGINE_EXL3_VL
			auto* const exl3_moe_fn = weights.gate[0].volta_tiles ? &exl3_vl::ext::exl3_moe : &ext::exl3_moe;
#else
			auto* const exl3_moe_fn = &ext::exl3_moe;
#endif
			exl3_moe_fn(
				x.data,
				target,
				scratch.expert_count,
				scratch.token_sorted,
				scratch.weight_sorted,
				scratch.state_g,
				scratch.state_u,
				scratch.interm_g,
				scratch.interm_u,
				weights.act == 1 ? MOE_ACT_RELU2_TANH : MOE_ACT_SILU,   // non-gated experts (NemoChonk): up alone, the tanh-clamped squared ReLU
				K_gate, K_up, K_down,
				gate_trellis, gate_suh, gate_svh,
				up_trellis, up_suh, up_svh,
				down_trellis, down_suh, down_svh,
				false, weights.gate[0].mul1, false, weights.up[0].mul1, false, weights.down[0].mul1,
				act_limit,
				-1,
				scratch.active_experts,
				num_groups,
				route_out ? 0 : plane_elems,
				wide,
				weights.up[0].w1.shape[0],      // hidden: the length of suh
				weights.up[0].w2.shape[0],      // this rank's intermediate width: the length of svh (2048, or 512 when sharded)
				E,
				stream,
				weights.top_k,
				weights.bits_dev, weights.bits_half,
				static_cast<const void* const*>( weights.ext_ptrs )
			);
			if ( route_out ) {
				const int H_out = static_cast<int>( out.shape[out.ndim - 1] );
				const size_t warps = static_cast<size_t>( rows ) * ( H_out / 128 );
				moe_combine_routes_kernel<<<static_cast<unsigned>( ( warps * 32 + 255 ) / 256 ), 256, 0, stream>>>( scratch.planes, scratch.route_pos, routed, d_topk_weights,
					down_svh, start_expert, rows, weights.top_k, H_out, out.ptr<half>() );
			}
			else if ( num_groups > 1 ) {
				if ( plane_elems % 8 == 0 && num_groups <= MOE_MAX_GROUPS ) {
					moe_sum_planes8_kernel<<<dim3( ( plane_elems / 8 + 255 ) / 256 ), dim3( 256 ), 0, stream>>>(
						scratch.planes, out.ptr<half>(), static_cast<int>( plane_elems / 8 ), num_groups );
				}
				else {
					moe_sum_planes_kernel<<<dim3( ( plane_elems + 255 ) / 256 ), dim3( 256 ), 0, stream>>>(
						scratch.planes, out.ptr<half>(), static_cast<int>( plane_elems ), num_groups );
				}
			}
			// the heavy experts, in pieces of rows: rows gathered, gate / up / down dequantized and multiplied by the tensor-core GEMM, weighted rows added to out. The
			// host-side LinearWeight of an expert points at its codes wherever the expert tier keeps them (a device slot, or pinned host memory read in place)
			for ( const Heavy& h : heavy ) for ( int p = 0; p < h.count; p += hb.piece ) {
				const int c = MIN( h.count - p, hb.piece ), off = h.off + p;
				moe_gather_rows_kernel<<<c, 256, 0, stream>>>( x.ptr<const half>(), hb.tok + off, hb.xg, H );
				pod::TensorView tx = pod::make_tensor_2d( hb.xg, pod::DType::FP16, c, H ), tg = pod::make_tensor_2d( hb.yg, pod::DType::FP16, c, Iw ),
					tu = pod::make_tensor_2d( hb.yu, pod::DType::FP16, c, Iw ), ta = pod::make_tensor_2d( hb.ya, pod::DType::FP16, c, Iw ),
					td = pod::make_tensor_2d( hb.yd, pod::DType::FP16, c, H );
				const pod::LinearWeight& g = weights.gate[h.e];
				const pod::LinearWeight& u = weights.up[h.e];
				const pod::LinearWeight& d = weights.down[h.e];
				// an extended trellis's tile starts (w3) and gains (w4) go with its codes
				LinearTrellis::forward_recon( tx, u.w0, u.w1, u.w2, tu, u.bits, u.mcg, u.mul1, stream, u.volta_tiles, u.w3.ptr<const uint16_t>(), u.w4.ptr<const uint8_t>() );
				if ( weights.act == 1 ) moe_relu2c_kernel<<<static_cast<unsigned>( ( static_cast<size_t>( c ) * Iw + 255 ) / 256 ), 256, 0, stream>>>( hb.yu, hb.ya, static_cast<size_t>( c ) * Iw, act_limit );
				else {
					LinearTrellis::forward_recon( tx, g.w0, g.w1, g.w2, tg, g.bits, g.mcg, g.mul1, stream, g.volta_tiles, g.w3.ptr<const uint16_t>(), g.w4.ptr<const uint8_t>() );
					SwiGLU::forward( tg, tu, ta, stream, act_limit );
				}
				LinearTrellis::forward_recon( ta, d.w0, d.w1, d.w2, td, d.bits, d.mcg, d.mul1, stream, d.volta_tiles, d.w3.ptr<const uint16_t>(), d.w4.ptr<const uint8_t>() );
				moe_scatter_add_kernel<<<c, 256, 0, stream>>>( hb.yd, hb.tok + off, hb.w + off, out.ptr<half>(), H );
			}
		} break;
		default: {
			ENGINE_ASSERT( false, "MoE::forward: no routed-expert driver for this weight format (only TRELLIS is implemented)" );
		} break;
	}
}

} // namespace engine::modules
