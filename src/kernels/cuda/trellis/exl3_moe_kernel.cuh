#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda/atomic>
#include <cstdio>
#include <cstdlib>

#include "exl3_moe_common.cuh"
#include "util.cuh"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemm_inner.cuh"
#include "ptx.cuh"
#include "trellis_context.h"

template<int t_bits, int MOE_TILESIZE_N, int cb, int TK, int FS>
__device__ __noinline__ void moe_gemm_m16(
	const half* in_addr,
	const uint16_t* trellis,
	half* out_addr,
	int rows,
	int dim_k,
	int dim_n,
	int* locks
) {
	exl3_gemm_kernel_inner<t_bits, false, cb, 16, TK, MOE_TILESIZE_N, MOE_SH_STAGES, FS, false>(
		in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, nullptr
	);
}

template<int t_bits, int MOE_TILESIZE_N, int cb, int TK, int FS>
__device__ __noinline__ void moe_gemm_m4(
	const half* in_addr,
	const uint16_t* trellis,
	half* out_addr,
	int rows,
	int dim_k,
	int dim_n,
	int* locks
) {
	exl3_gemm_kernel_inner<t_bits, false, cb, 4, TK, MOE_TILESIZE_N, MOE_SH_STAGES, FS, false>(
		in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, nullptr
	);
}

#if EXL3_VOLTA && EXL3_SM70_HMMA
template<int t_bits, int MOE_TILESIZE_N, int cb, int TK, int TM, int FS>
__device__ __noinline__ void moe_gemm_m64(
	const half* in_addr, const uint16_t* trellis, half* out_addr, int rows, int dim_k, int dim_n, int* locks
) {
	exl3_gemm_kernel_inner_m64<t_bits, false, cb, TM, TK, MOE_TILESIZE_N, MOE_SH_STAGES, FS, false>(
		in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, nullptr
	);
}
#endif

// The tile wrappers for experts of the extended trellis (tile starts / gains): separate functions, so the plain ones keep their signatures
template<int t_bits, int MOE_TILESIZE_N, int cb, int TK, int TM, int FS>
__device__ __noinline__ void moe_gemm_ext(
	const half* in_addr, const uint16_t* trellis, half* out_addr, int rows, int dim_k, int dim_n, int* locks, const uint16_t* tstart, const uint8_t* tgain
) {
	exl3_gemm_kernel_inner<t_bits, false, cb, TM, TK, MOE_TILESIZE_N, MOE_SH_STAGES, FS, false, true>(
		in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, nullptr, tstart, tgain
	);
}

#if EXL3_VOLTA && EXL3_SM70_HMMA
template<int t_bits, int MOE_TILESIZE_N, int cb, int TK, int TM, int FS>
__device__ __noinline__ void moe_gemm_m64_ext(
	const half* in_addr, const uint16_t* trellis, half* out_addr, int rows, int dim_k, int dim_n, int* locks, const uint16_t* tstart, const uint8_t* tgain
) {
	exl3_gemm_kernel_inner_m64<t_bits, false, cb, TM, TK, MOE_TILESIZE_N, MOE_SH_STAGES, FS, false, true>(
		in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, nullptr, tstart, tgain
	);
}
#endif

// Expert GEMM over `rows` gathered tokens. wide = 0: the 4-row tile only (decode); 2: 16-row tile above 4 rows; 3 (prefill chunks): 16-row tile
// for 5..16 rows and a 32-row tile above, which decodes each weight tile once for both row blocks.
// EXT: the extended trellis, the expert's tile starts / gains (either null)
template<int t_bits, int MOE_TILESIZE_N, int cb, int wide, bool EXT = false>
__device__ inline void moe_gemm(
	const half* in_addr,
	const uint16_t* trellis,
	half* out_addr,
	int rows,
	int dim_k,
	int dim_n,
	int* locks,
	const uint16_t* tstart = nullptr,
	const uint8_t* tgain = nullptr
) {
	if constexpr ( EXT ) {
		constexpr int FS = wide == 3 ? MOE_PREFILL_FRAG_STAGES : MOE_FRAG_STAGES;
#if EXL3_VOLTA && EXL3_SM70_HMMA
		if constexpr ( wide == 3 ) if ( rows > 16 ) {
			if ( rows > 32 ) moe_gemm_m64_ext<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 64, FS>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain );
			else moe_gemm_m64_ext<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 32, FS>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain );
			return;
		}
#endif
		if constexpr ( wide >= 2 ) if ( rows > 4 ) {
			moe_gemm_ext<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 16, FS>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain );
			return;
		}
		moe_gemm_ext<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 4, FS>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain );
		return;
	}
#if EXL3_VOLTA && EXL3_SM70_HMMA
	if constexpr ( wide == 3 ) if ( rows > 16 ) {
		if ( rows > 32 ) moe_gemm_m64<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 64, MOE_PREFILL_FRAG_STAGES>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks );
		else moe_gemm_m64<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, 32, MOE_PREFILL_FRAG_STAGES>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks );
		return;
	}
#endif
	if constexpr ( wide >= 2 ) if ( rows > 4 ) {
		moe_gemm_m16<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, ( wide == 3 ? MOE_PREFILL_FRAG_STAGES : MOE_FRAG_STAGES )>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks );
		return;
	}
	moe_gemm_m4<t_bits, MOE_TILESIZE_N, cb, MOE_TILESIZE_K, ( wide == 3 ? MOE_PREFILL_FRAG_STAGES : MOE_FRAG_STAGES )>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks );
}

// The GEMM of one projection at the width the expert has for it: t_bits is the width of every projection of a uniform launch, 0 means
// the three projections may differ (DeepSeek-V4.1 mixed-width packs) and `bits` selects the instantiation, MOE_BITS_HALF_DYN the same for
// layers that hold half-integer rates (width codes 9, 10 and 11: 1.5, 2.5 and 3.5 bpw) beside 2, 3 and 4 bpw. The two switches are separate kernels
// because the arms add up in the kernel's stack frame (local memory is reserved for it per resident thread).
#define MOE_BITS_HALF_DYN 100
template<int t_bits, int MOE_TILESIZE_N, int cb, int wide, bool EXT = false>
__device__ inline void moe_gemm_k(
	int bits,
	const half* in_addr,
	const uint16_t* trellis,
	half* out_addr,
	int rows,
	int dim_k,
	int dim_n,
	int* locks,
	const uint16_t* tstart = nullptr,
	const uint8_t* tgain = nullptr
) {
	if constexpr ( t_bits == MOE_BITS_HALF_DYN ) {
		switch ( bits ) {
			case 2: moe_gemm<2, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 3: moe_gemm<3, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 9: moe_gemm<9, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 10: moe_gemm<10, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 11: moe_gemm<11, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			default: moe_gemm<4, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
		}
	}
	else if constexpr ( t_bits != 0 ) {
		moe_gemm<t_bits, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain );
	}
	else {
		switch ( bits ) {
			case 1: moe_gemm<1, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 2: moe_gemm<2, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 3: moe_gemm<3, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			case 4: moe_gemm<4, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
			default: moe_gemm<5, MOE_TILESIZE_N, cb, wide, EXT>( in_addr, trellis, out_addr, rows, dim_k, dim_n, locks, tstart, tgain ); break;
		}
	}
}

template<bool gated>
__device__ inline void moe_gather_gu_in(
	const half* hidden_state,
	half* temp_state_g,
	half* temp_state_u,
	const half* exp_gate_suh,
	const half* exp_up_suh,
	int rows,
	const int64_t* top_x,
	int hidden_dim,
	int warp_idx0,
	int warps_per_group,
	int group_idx,
	int group_size,
	int* barrier_counters_sense
) {
	const int warps_per_token = hidden_dim / 128;
	const int total_warps = rows * warps_per_token;
	for ( int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group ) {
		int token_idx = top_x[warp_idx / warps_per_token];
		int token_off = warp_idx % warps_per_token;
		const half* in_ptr = hidden_state + token_idx * hidden_dim + token_off * 128;
		if ( gated ) {
			had_hf_r_128_inner<true, false>(
				in_ptr,
				temp_state_g + 128 * warp_idx,
				exp_gate_suh + 128 * token_off,
				0.088388347648f
			);
		}
		had_hf_r_128_inner<true, false>(
			in_ptr,
			temp_state_u + 128 * warp_idx,
			exp_up_suh + 128 * token_off,
			0.088388347648f
		);
	}
	group_barrier( group_idx, group_size, barrier_counters_sense );
}

__device__ inline void moe_had_guad(
	half* temp_intermediate_g,
	half* temp_intermediate_u,
	const half* exp_gate_svh,
	const half* exp_up_svh,
	const half* exp_down_suh,
	int rows,
	int intermediate_dim,
	float act_limit,
	int act_function,
	int warp_idx0,
	int warps_per_group,
	int group_idx,
	int group_size,
	int* barrier_counters_sense
) {
	const int warps_per_token = intermediate_dim / 128;
	const int total_warps = rows * warps_per_token;
	for ( int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group ) {
		int token_off = warp_idx % warps_per_token;
		had_hf_r_128_guad_inner(
			temp_intermediate_g + 128 * warp_idx,
			temp_intermediate_u + 128 * warp_idx,
			temp_intermediate_g + 128 * warp_idx,
			exp_gate_svh + 128 * token_off,
			exp_up_svh + 128 * token_off,
			exp_down_suh + 128 * token_off,
			0.088388347648f,
			act_limit,
			act_function
		);
	}
	group_barrier( group_idx, group_size, barrier_counters_sense );
}

__device__ inline void moe_had_d_out(
	const half* temp_state_g,
	half* output_state,
	const half* exp_down_svh,
	int rows,
	const int64_t* top_x,
	const half* weights,
	int hidden_dim,
	int warp_idx0,
	int warps_per_group
) {
	const int warps_per_token = hidden_dim / 128;
	const int total_warps = rows * warps_per_token;
	for ( int warp_idx = warp_idx0; warp_idx < total_warps; warp_idx += warps_per_group ) {
		int token_idx = top_x[warp_idx / warps_per_token];
		half weight = weights[warp_idx / warps_per_token];
		int token_off = warp_idx % warps_per_token;
		half* out_ptr = output_state + token_idx * hidden_dim + token_off * 128;
		had_hf_r_128_d_inner(
			temp_state_g + 128 * warp_idx,
			out_ptr,
			exp_down_svh + 128 * token_off,
			0.088388347648f * __half2float( weight )
		);
	}
}

// EXT: experts of the extended trellis, their tile starts / gains from ext_tables (MoELayerWeights::ext_ptrs); plain kernels ignore the tables
template<int t_bits, int MOE_TILESIZE_N, int cb, int wide, bool EXT = false>
__global__ __launch_bounds__( EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16, ( wide == 3 ? MOE_PREFILL_BLOCKS_PER_SM : 1 ) )
void exl3_moe_kernel( EXL3_MOE_KERNEL_ARGS, const MoeExtTables ext_tables ) {
	const int group_idx = blockIdx.z;
	const int block_idx = blockIdx.x;
	const int group_size = gridDim.x;
	const int num_groups = gridDim.z;
	const int block_threads = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
	const int group_threads = group_size * block_threads;
	const int warp_id = threadIdx.x / 32;
	const int warps_per_group = group_threads / 32;
	const int warps_per_block = block_threads / 32;
	const int warp_idx0 = block_idx * warps_per_block + warp_id;

	// Each group accumulates into its own output plane; the planes are summed in group order afterwards, so the result
	// does not depend on which group finishes first. out_plane_stride 0 (route-out mode, prefill chunks): output_state holds a row per local
	// route in dispatch order, the down projection's output as it leaves the GEMM; MoE::forward's combine kernel rotates, scales and sums a
	// token's routes in route order afterwards (the per-route output pass and its two group barriers are skipped)
	const bool route_out = out_plane_stride == 0;
	output_state += group_idx * out_plane_stride;
	temp_state_g += group_idx * max_tokens_per_expert * hidden_dim;
	temp_state_u += group_idx * max_tokens_per_expert * hidden_dim;
	temp_intermediate_g += group_idx * max_tokens_per_expert * intermediate_dim;
	temp_intermediate_u += group_idx * max_tokens_per_expert * intermediate_dim;

	int* barrier_counters_sense = locks + BARRIER_LOCKS_OFFSET;
	int* sched = locks + MOE_SCHED_OFFSET;
	locks += group_idx * MAX( hidden_dim, intermediate_dim ) / 128;

	int ticket = group_idx;
	const bool gated = ( act_function != MOE_ACT_RELU2_NOGATE && act_function != MOE_ACT_RELU2_TANH );

	auto eval_one_expert = [&]( int expert_idx, int start, int token_count ) {
		const uint16_t* exp_gate_trellis = gate_trellis[expert_idx];
		const half* exp_gate_suh = gate_suh[expert_idx];
		const half* exp_gate_svh = gate_svh[expert_idx];
		const uint16_t* exp_up_trellis = up_trellis[expert_idx];
		const half* exp_up_suh = up_suh[expert_idx];
		const half* exp_up_svh = up_svh[expert_idx];
		const uint16_t* exp_down_trellis = down_trellis[expert_idx];
		const half* exp_down_suh = down_suh[expert_idx];
		const half* exp_down_svh = down_svh[expert_idx];
		[[maybe_unused]] const uint16_t *g_ts = nullptr, *u_ts = nullptr, *d_ts = nullptr;
		[[maybe_unused]] const uint8_t *g_tg = nullptr, *u_tg = nullptr, *d_tg = nullptr;
		if constexpr ( EXT ) {
			g_ts = ext_tables.gate_start[expert_idx]; u_ts = ext_tables.up_start[expert_idx]; d_ts = ext_tables.down_start[expert_idx];
			g_tg = ext_tables.gate_gain[expert_idx]; u_tg = ext_tables.up_gain[expert_idx]; d_tg = ext_tables.down_gain[expert_idx];
		}

		for ( int row0 = 0; row0 < token_count; row0 += max_tokens_per_expert ) {
			int rows = MIN( max_tokens_per_expert, token_count - row0 );
			const int64_t* top_x = token_sorted + start + row0;
			const half* weights = weight_sorted + start + row0;

			if ( gated ) {
				moe_gather_gu_in<true>(
					hidden_state, temp_state_g, temp_state_u,
					exp_gate_suh, exp_up_suh, rows, top_x,
					hidden_dim, warp_idx0, warps_per_group, group_idx, group_size, barrier_counters_sense
				);

				moe_gemm_k<t_bits, MOE_TILESIZE_N, cb, wide, EXT>( bits_tab ? bits_tab[expert_idx] : K_gate, temp_state_g, exp_gate_trellis, temp_intermediate_g, rows, hidden_dim, intermediate_dim, locks, g_ts, g_tg );
				moe_gemm_k<t_bits, MOE_TILESIZE_N, cb, wide, EXT>( bits_tab ? bits_tab[num_experts + expert_idx] : K_up, temp_state_u, exp_up_trellis, temp_intermediate_u, rows, hidden_dim, intermediate_dim, locks, u_ts, u_tg );
			}
			else {
				moe_gather_gu_in<false>(
					hidden_state, temp_state_g, temp_state_u,
					exp_gate_suh, exp_up_suh, rows, top_x,
					hidden_dim, warp_idx0, warps_per_group, group_idx, group_size, barrier_counters_sense
				);

				moe_gemm_k<t_bits, MOE_TILESIZE_N, cb, wide, EXT>( bits_tab ? bits_tab[num_experts + expert_idx] : K_up, temp_state_u, exp_up_trellis, temp_intermediate_u, rows, hidden_dim, intermediate_dim, locks, u_ts, u_tg );
			}
			group_barrier( group_idx, group_size, barrier_counters_sense );

			moe_had_guad(
				temp_intermediate_g, temp_intermediate_u,
				exp_gate_svh, exp_up_svh, exp_down_suh,
				rows, intermediate_dim, act_limit, act_function,
				warp_idx0, warps_per_group, group_idx, group_size, barrier_counters_sense
			);

			// route-out: the next item's gather barrier orders this GEMM's reads of temp_intermediate_g and its locks before they are reused
			moe_gemm_k<t_bits, MOE_TILESIZE_N, cb, wide, EXT>( bits_tab ? bits_tab[2 * num_experts + expert_idx] : K_down, temp_intermediate_g, exp_down_trellis,
				route_out ? output_state + static_cast<size_t>( start + row0 ) * hidden_dim : temp_state_g, rows, intermediate_dim, hidden_dim, locks, d_ts, d_tg );
			if ( !route_out ) {
				group_barrier( group_idx, group_size, barrier_counters_sense );
				moe_had_d_out( temp_state_g, output_state, exp_down_svh, rows, top_x, weights, hidden_dim, warp_idx0, warps_per_group );
				group_barrier( group_idx, group_size, barrier_counters_sense );
			}
		}
	};

	if ( active_experts ) {
		const int num_active = active_experts[0].x;

		// Static assignment: group g evaluates work items g, g + num_groups, ... in ascending order. An item is one
		// expert's chunk of at most max_tokens_per_expert rows, so a hot expert spreads over the groups.
		while ( ticket < num_active ) {
			int4 act = active_experts[1 + ticket];
			int expert_idx = act.x;
			int start = act.y;
			int token_count = act.z;

			if ( token_count <= max_tokens_per_expert || chunk_all ) {
				eval_one_expert( expert_idx, start, token_count );
			}
			ticket += num_groups;
		}
	}
	else {
		int start = 0;
		int end = 0;
		int expert_idx = 0;
		int expert_idx_assign = 0;
		for ( ; expert_idx < num_experts; ++expert_idx ) {
			start = end;
			end += expert_count[expert_idx];
			int token_count = end - start;
			if ( token_count == 0 ) continue;
			if ( token_count > max_tokens_per_expert && !chunk_all ) continue;

			if ( expert_idx_assign++ != ticket ) continue;

			eval_one_expert( expert_idx, start, token_count );

			if ( block_idx == 0 && threadIdx.x == 0 ) {
				sched[2 + group_idx] = num_groups + atomicAdd( &sched[0], 1 );
			}
			group_barrier( group_idx, group_size, barrier_counters_sense );
			ticket = sched[2 + group_idx];
		}
	}

	if ( block_idx == 0 && threadIdx.x == 0 ) {
		cuda::atomic_ref<int, cuda::thread_scope_device> next_ticket( sched[0] );
		cuda::atomic_ref<int, cuda::thread_scope_device> retired_groups( sched[1] );
		int retired = retired_groups.fetch_add( 1, cuda::memory_order_acq_rel );
		if ( retired == num_groups - 1 ) {
			next_ticket.store( 0, cuda::memory_order_relaxed );
			retired_groups.store( 0, cuda::memory_order_relaxed );
		}
	}
}
