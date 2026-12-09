#pragma once

#include "engine/config.h"
#include "engine/backend/types.h"
#include <cstdint>

// Rows per pass of the NVFP4 expert kernels: the dispatch lists, the hidden-state scratch and the route partials are sized for this many. A pass
// reads each active expert's weights again, so the larger it is the fewer times a prefill chunk streams them (512 = one pass per chunk)
#ifndef MOE_NVFP4_ROWS
#define MOE_NVFP4_ROWS 512
#endif

namespace engine::modules {

// Per-rank NVFP4 expert table. Pointer arrays are device-resident, indexed by local expert id; a route whose id is >= num_local is skipped.
// Codes / scales use the LinearNVFP4 prepacked tile layout; g* are the per-matrix global scales (weight_scale_2).
struct NVFP4ExpertTable {
	const uint8_t* const* gate_c;
	const uint8_t* const* gate_s;
	const uint8_t* const* up_c;
	const uint8_t* const* up_s;
	const uint8_t* const* down_c;
	const uint8_t* const* down_s;
	const float* gate_g;
	const float* up_g;
	const float* down_g;
	int num_local;
	int min_expert;   // global id of local expert 0; routes outside [min_expert, min_expert + num_local) are skipped
	int hidden;       // H
	int inter;        // I
	// The shared expert routed by the row kernels (decode rows; not null: local expert num_local - 1, the routes topk a row with the last the
	// shared expert's slot, which the kernels fill): the gate weight [hidden], the ranks (each num_local - 1 experts from rank * (num_local - 1)),
	// and the routes' indices / weights to write the slot into. The dispatch lists the routed experts only (num_local - 1 of them)
	const backend::half_t* sh_gate = nullptr;
	int sh_ranks = 0;
	int* sh_idx = nullptr;
	backend::half_t* sh_wt = nullptr;
};

// Dispatch buffer (ints): [0] active experts, [MOE_NVFP4_DISP_HDR + e] routes of local expert e, [HDR + E + i] i-th active expert,
// [HDR + 2E + e * MOE_NVFP4_ROWS + j] j-th route (row * topk + k) of expert e
#define MOE_NVFP4_DISP_HDR 4
inline int nvfp4_disp_ints( int num_local ) { return MOE_NVFP4_DISP_HDR + 2 * num_local + num_local * MOE_NVFP4_ROWS; }
// forward_tiled: the most 64-route tiles a call of rows x topk routes sorts into
inline int nvfp4_tiles_max( int rows, int topk, int num_local ) { return rows * topk / 64 + ( num_local < rows * topk ? num_local : rows * topk ); }

struct NVFP4MoE {
	// rows x topk routes: h[r][k] = silu(x[r] @ gate[e]^T) * (x[r] @ up[e]^T), then out[r] = sum_k w[r][k] * (h[r][k] @ down[e]^T) in fixed route order.
	// Routes are grouped by expert (a dispatch pass), so an expert's weights are read once for up to 8 rows (more rows: once per chunk of 8).
	// rows <= MOE_NVFP4_ROWS. disp: nvfp4_disp_ints(num_local) ints; counters: hidden/32 zero-initialised ints (left zero); partial: rows * topk * hidden floats;
	// h: rows * topk * inter halves; heat optional. act_limit > 0: the swiglu limit (up clamped both ways, the activated gate from above).
	static void forward_rows(
		const NVFP4ExpertTable& t, const backend::half_t* x, const int* route_idx, const backend::half_t* route_w, int rows, int topk,
		backend::half_t* h, float* partial, int* disp, int* counters, uint32_t* heat, float act_limit, backend::half_t* out, backend::stream_t stream,
		bool disp_ready = false   // disp already holds these routes (built by the router's launch): no dispatch pass
	);
	// The same for many rows an expert (prefill windows; CUDA): the routes sorted by expert into tiles of 64, each expert's weights decoded once
	// per 32 of its rows. Any rows. h: rows * topk * inter halves; partial: rows * topk * hidden halves; sorted: rows * topk ints; tiles:
	// 4 * nvfp4_tiles_max ints; hdr: 4 ints. A route's result does not depend on the chunking; it is not bit-identical with forward_rows.
	static void forward_tiled(
		const NVFP4ExpertTable& t, const backend::half_t* x, const int* route_idx, const backend::half_t* route_w, int rows, int topk,
		backend::half_t* h, backend::half_t* partial, int* sorted, int* tiles, int* hdr, uint32_t* heat, float act_limit, backend::half_t* out,
		backend::stream_t stream
	);
	// Experts cut over the ranks (MoELayerWeights::sliced: every rank a 128-wide slice of every expert's intermediate width, t.inter = 128), decode
	// rows: forward_rows' routes and results, this rank's share of every route (out: each row's routes summed in route order, weighted; the
	// all-reduce after the MoE sums the ranks). Rows from 2 group by expert (disp, or the router's dispatch with disp_ready); one row without a
	// dispatch runs a block row a route. The shared expert routed here (t.sh_gate) as forward_rows takes it. Hidden 2048 (slices_ok); partial and
	// counters as forward_rows'.
	static bool slices_ok( const NVFP4ExpertTable& t, int rows, int topk );
	static void forward_slices(
		const NVFP4ExpertTable& t, const backend::half_t* x, const int* route_idx, const backend::half_t* route_w, int rows, int topk,
		backend::half_t* h, float* partial, int* disp, int* counters, uint32_t* heat, float act_limit, backend::half_t* out, backend::stream_t stream,
		bool disp_ready = false
	);
};

} // namespace engine::modules
