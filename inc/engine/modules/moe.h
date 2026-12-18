#pragma once

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/core/batch.h"
#include "engine/modules/linear.h"
#include "engine/modules/nvfp4_moe.h"   // MOE_NVFP4_ROWS
#include "engine/backend/types.h"
#include "engine/core/batch.h"

#define MOE_MAX_GROUPS 32   // concurrent expert groups of the persistent trellis kernel (8 unless moe_groups asks for more)
#define MOE_MAX_EXPERTS 512   // experts per rank: 72 expert-parallel (GLM), 128 whole experts of 4 ranks (Flash-Next; 512 on a single rank)

namespace pod {

struct MoELayerWeights {
	QuantType type = QuantType::TRELLIS;
	int num_local_experts = 72;
	int num_experts = 0;               // the layer's experts over every rank (0: four ranks of num_local_experts each)
	bool host_experts = false;         // some experts' codes are read from host memory (a tier's cold experts): a pass reads each expert once
	int top_k = 8;                     // routes per token the dispatch and the expert kernel expect
	// The expert MLP: 0 SwiGLU (gate, up, down; act_limit is the SwiGLU clamp), 1 non-gated clamped squared ReLU (NemoChonk: up and down only,
	// h = relu( c * tanh( up( x ) / c ) )^2 with c = act_limit; gate[] stays empty). MXFP4 experts, and trellis experts with gate[] aliasing up[]
	// (the kernels' width and tile checks read gate[0]; the decode kernels skip the gate, the persistent one runs MOE_ACT_RELU2_TANH)
	int act = 0;
	LinearWeight gate[MOE_MAX_EXPERTS];
	LinearWeight up[MOE_MAX_EXPERTS];
	LinearWeight down[MOE_MAX_EXPERTS];
	void* device_ptrs = nullptr;
	void* staged_ptrs = nullptr;       // tier (trellis, NVFP4, FP8 or MXFP4): a table of the same layout whose cold experts point at device scratch; set by ExpertTier for the length of a prefill layer
	void* ext_ptrs = nullptr;          // extended trellis experts (tile starts / gains, always resident): a device table [gate | up | down starts][E] then [gate | up | down gains][E], else null
	uint32_t* heat = nullptr;          // [num_local_experts] routes per expert since the last reset (device), optional
	// Trellis experts whose widths differ (DeepSeek-V4.1 mixed-width packs): a device table [gate | up | down][num_local_experts] of each expert's
	// width per projection, and the widest; the kernels then pick each projection's instantiation per expert. Null: gate[0].bits etc. hold for all
	uint8_t* bits_dev = nullptr;
	int bits_max = 0;
	bool bits_half = false;            // a width in the table is a half-integer rate (width codes above 8)
	// NVFP4: a device table as device_ptrs' with num_local_experts + 1 entries, the last the shared expert (MoE::init_shared_ptrs), for decode rows
	// whose routes carry it as one more route a row (MoE::forward's shared_gate_w); else null
	void* shared_ptrs = nullptr;
	// NVFP4: every rank holds a slice of every expert's intermediate width (gate / up its output columns, down its K rows; num_local_experts =
	// num_experts), so a rank's result is its share of every route's sums. Decode rows run NVFP4MoE::forward_slices
	bool sliced = false;
};

// Device scratch for one MoE dispatch (single token, top_k routes). Allocated once at init.
struct MoEScratch {
	int64_t* expert_count = nullptr;   // [num_local_experts + 1]
	int64_t* token_sorted = nullptr;   // [top_k]
	engine::backend::half_t*    weight_sorted = nullptr;  // [top_k]
	int*     cursors = nullptr;        // [num_local_experts + 1]
	int4*    active_experts = nullptr; // [num_local_experts + 1]
	engine::backend::half_t*    state_g = nullptr;        // [groups, top_k, hidden]
	engine::backend::half_t*    state_u = nullptr;
	engine::backend::half_t*    interm_g = nullptr;       // [groups, top_k, intermediate]
	engine::backend::half_t*    interm_u = nullptr;
	engine::backend::half_t*    planes = nullptr;         // [max( groups, top_k ), max_rows, hidden]: per-group output planes, or (route-out prefill) a row per route
	int*     route_pos = nullptr;      // [top_k * max_rows] the routes' positions in token_sorted (route-out prefill)
	size_t   planes_bytes = 0;         // its size (the ROCm expert-grouped prefill path works in this memory)
	// Fused decode path (exl3_moe_coop.cuh): scratch for up to 16 rows
	engine::backend::half_t*    coop_had_g = nullptr;     // [MOE_COOP_MAX_SLOTS, hidden]
	engine::backend::half_t*    coop_had_u = nullptr;
	float*   coop_gu_g = nullptr;      // [MOE_COOP_KSPLIT_MAX split-k, MOE_COOP_MAX_SLOTS, intermediate]
	float*   coop_gu_u = nullptr;
	engine::backend::half_t*    coop_act = nullptr;       // [MOE_COOP_MAX_SLOTS, intermediate]
	float*   coop_d_out = nullptr;     // [MOE_COOP_MAX_SLOTS, hidden]
	int*     coop_ctr = nullptr;       // completion counters + run table, zero between calls
	// NVFP4 experts (MOE_NVFP4_ROWS rows per pass)
	engine::backend::half_t*    nv_h = nullptr;           // [rows * top_k, intermediate]
	float*   nv_partial = nullptr;     // [rows * top_k, hidden]
	int*     nv_disp = nullptr;        // route grouping by expert (nvfp4_disp_ints)
	int*     nv_ctr = nullptr;         // [hidden / 32], zero between calls
	// NVFP4 tiled path (NVFP4MoE::forward_tiled, chunks with many routes an expert): up to nv_tile_rows rows a call
	int      nv_tile_rows = 0;
	engine::backend::half_t*    nv_th = nullptr;          // [rows * top_k, intermediate]
	engine::backend::half_t*    nv_tp = nullptr;          // [rows * top_k, hidden]
	int*     nv_sorted = nullptr;      // [rows * top_k]
	int*     nv_tiles = nullptr;       // 4 * nvfp4_tiles_max
	int*     nv_hdr = nullptr;         // 4
	// GGUF experts (MoEGguf::scratch_bytes; the owner allocates it once it knows the experts are GGUF)
	void*    gguf_ws = nullptr;
	// FP8 experts (FP8MoE::scratch_bytes; allocated by the owner the same way)
	void*    fp8_ws = nullptr;
	void*    fp16_ws = nullptr;   // dense FP16 experts (FP16MoE::scratch_bytes)
	// MXFP4 experts (FP4MoE::scratch_bytes; allocated by the owner the same way)
	void*    fp4_ws = nullptr;
	// Heavy experts of a prefill chunk (option moe_heavy_rows): masked routes, the heavy routes' tokens and weights and the expert mask (an expert's
	// rows are worked on in the planes buffer); allocated when the option is on
	void*    heavy_ws = nullptr;
	int      heavy_routes = 0;         // routes the buffers hold (top_k * max_rows)
};

} // namespace pod

namespace engine::modules {

struct MoERouter {
	static void route_topk(
		const pod::TensorView& x,
		const pod::TensorView& router_weights,
		const pod::TensorView& e_score_bias,   // FP32 [num_experts] (or none)
		int* d_topk_indices,
		backend::half_t* d_topk_weights,
		int hidden_size,
		int num_experts = 288,
		int top_k = 8,
		float routed_scaling_factor = 2.5f,
		backend::stream_t stream = nullptr,
		int rows = 1,                   // x [rows, hidden] -> indices / weights [rows, top_k]
		const float* slot_bias = nullptr,          // steering: per slot, added to the selection score of each expert (slot_bias[slot * bias_stride + expert])
		const pod::BatchRows* d_rows = nullptr,    // the rows' slots (with slot_bias)
		int bias_stride = 0,
		const float* expert_bias = nullptr,        // added to every row's selection score of each expert ([num_experts]; cache-aware routing)
		const uint32_t* keep_mask = nullptr,       // option keep, as route_softmax_topk's (the rows' slots from d_rows): a row selects only among its slot's
		int keep_stride = 0,                       // experts, the weights its chosen experts' raw scores over their sum as without it; every route of a
		uint32_t* keep_counts = nullptr,           // row whose slot's keep_active is 0 adds one to keep_counts[slot * counts_stride + expert]
		const int* keep_active = nullptr,
		int counts_stride = 0
	);

	// route_topk's selection and weights from logits computed elsewhere (FP32 [rows, num_experts]): the top_k of the sigmoid scores plus
	// e_score_bias (bias_on_logits: of the logits plus e_score_bias), weighted by the chosen experts' sigmoid scores over their sum times
	// routed_scaling_factor
	static void select_topk(
		const float* logits,
		const pod::TensorView& e_score_bias,   // FP32 [num_experts] (or none)
		int* d_topk_indices,
		backend::half_t* d_topk_weights,
		int num_experts,
		int top_k,
		float routed_scaling_factor,
		int rows,
		bool bias_on_logits = false,
		backend::stream_t stream = nullptr
	);

	// The NVFP4 experts' dispatch (nvfp4_disp_ints layout) of this rank's experts [min_expert, min_expert + num_local), built inside a softmax
	// router call that can (CUDA, decode rows): built tells MoE::forward it is ready (nv_disp_ready) so the expert pass skips its own
	struct Dispatch {
		int* disp = nullptr;
		int min_expert = 0;
		int num_local = 0;
		uint32_t* heat = nullptr;
		bool built = false;
	};

	// Softmax routing (Qwen family): the top_k largest raw logits, weighted by the softmax over just those logits.
	// x [rows, hidden] -> indices / weights [rows, top_k]; no bias, no scaling.
	static void route_softmax_topk(
		const pod::TensorView& x,
		const pod::TensorView& router_weights,
		int* d_topk_indices,
		backend::half_t* d_topk_weights,
		int hidden_size,
		int num_experts,
		int top_k,
		backend::stream_t stream = nullptr,
		int rows = 1,
		Dispatch* dispatch = nullptr,   // the NVFP4 dispatch built in the same launch when it can (dispatch->built)
		bool shared_slot = false,       // the indices / weights top_k + 1 a row, the last left for the shared expert (MoE::forward's shared_gate_w; decode rows, the
		                                // dispatch only from the fused router: shared_route_ok)
		const uint32_t* keep_mask = nullptr,     // per-request expert pruning (option keep): a row selects only among the experts whose bit is set in its
		const pod::BatchRows* d_rows = nullptr,  // slot's words keep_mask[slot * keep_stride + e / 32] (the rows' slots from d_rows); the weights are the
		int keep_stride = 0,                     // softmax over the chosen's logits as without it
		uint32_t* keep_counts = nullptr,         // and every route of a row whose slot's keep_active is 0 (a prompt row) adds one to
		const int* keep_active = nullptr,        // keep_counts[slot * counts_stride + expert]
		int counts_stride = 0
	);
	// True when route_softmax_topk can leave the shared expert's slot for this many rows (the fused router's decode rows)
	static bool shared_route_ok( int rows, int hidden_size, int num_experts, int top_k );

	static void combine(
		const backend::half_t* expert_parts,
		const backend::half_t* topk_weights,
		const backend::half_t* shared_out,
		backend::half_t* output,
		int hidden_size,
		int top_k = 8,
		backend::stream_t stream = nullptr
	);

	static void accumulate(
		backend::half_t* accum_out,
		const backend::half_t* expert_out,
		backend::half_t weight,
		int hidden_size,
		backend::stream_t stream = nullptr
	);

	static void accumulate(
		pod::TensorView& accum_out,
		const pod::TensorView& expert_out,
		backend::half_t weight,
		int hidden_size,
		backend::stream_t stream = nullptr
	);

	static void exl3_moe_dispatch(
		const int* selected_experts,
		const backend::half_t* routing_weights,
		int64_t* expert_count,
		int64_t* token_sorted,
		backend::half_t* weight_sorted,
		int* cursors,
		int num_experts,
		int routing_first,
		int routing_last,
		int4* active_experts,
		backend::stream_t stream = nullptr,
		int rows = 1,                   // routes = 8 * rows, token index = route / 8
		int chunk_rows = 4,             // rows per work item (the expert GEMM tile)
		uint32_t* heat = nullptr,       // optional per-expert route counters, incremented by this dispatch
		int top_k = 8,                  // routes per row
		int* route_pos = nullptr        // optional [rows * top_k]: each route's position in token_sorted, -1 for another rank's expert
	);
};

struct MoE {
	static void init_device_ptrs(
		pod::MoELayerWeights& weights,
		pod::MemoryArena& arena,
		backend::stream_t stream = nullptr
	);

	static pod::MoEScratch alloc_scratch(
		pod::MemoryArena& arena,
		int num_local_experts,
		int top_k,
		int hidden_size,
		int intermediate_size,
		int max_rows = 1,
		bool nvfp4 = false              // also allocate the NVFP4 expert kernels' scratch
	);
	// NVFP4 experts: the tiled path's buffers for up to max_rows rows a call (alloc_scratch sizes them for one 512-row chunk; a prefill window more)
	static void alloc_tiled( pod::MemoryArena& arena, pod::MoEScratch& s, int max_rows, int top_k, int num_local_experts, int hidden_size, int intermediate_size );

	// True when forward() takes the fused decode kernels for this many rows: they use none of the trellis GEMM workspace (locks, int8 counters),
	// so a dense trellis Linear may run beside them on another stream
	static bool fused_decode( const pod::MoELayerWeights& weights, const pod::MoEScratch& scratch, int rows );

	// Routed-expert FFN for one token: out = sum_k w_k * expert_k( x ) over the experts in
	// [start_expert, end_expert). Fully device-resident (no host sync); dispatches on weights.type.
	static void forward(
		const pod::TensorView& x,
		const pod::MoELayerWeights& weights,
		const int* d_topk_indices,
		const backend::half_t* d_topk_weights,
		pod::TensorView& out,
		int start_expert,
		int end_expert,
		const pod::MoEScratch& scratch,
		float act_limit = 10.0f,
		backend::stream_t stream = nullptr,
		bool nv_disp_ready = false,   // NVFP4: the router built scratch.nv_disp for these routes (MoERouter::Dispatch)
		// NVFP4 decode rows (not null: the shared expert's gate weight [hidden]): the routes top_k + 1 a row, the last the shared expert's, filled
		// here: the rank whose expert range holds the fewest distinct chosen experts (ties: the lowest rank; ranks = num_experts / num_local_experts)
		// runs the shared expert (weights.shared_ptrs' last entry) with weight sigmoid( x . shared_gate_w ), the others skip it
		const backend::half_t* shared_gate_w = nullptr
	);
	// NVFP4: weights.shared_ptrs, the expert table with the shared expert's gate / up / down as local expert num_local_experts
	static void init_shared_ptrs( pod::MoELayerWeights& weights, const pod::LinearWeight& gate, const pod::LinearWeight& up, const pod::LinearWeight& down,
		pod::MemoryArena& arena, backend::stream_t stream = nullptr );
};

} // namespace engine::modules

namespace ext {

void exl3_moe(
	const void* hidden_state,
	void* output_state,
	const int64_t* expert_count,
	const int64_t* token_sorted,
	const engine::backend::half_t* weight_sorted,
	engine::backend::half_t* temp_state_g,
	engine::backend::half_t* temp_state_u,
	engine::backend::half_t* temp_intermediate_g,
	engine::backend::half_t* temp_intermediate_u,
	int act_function,
	int K_gate, int K_up, int K_down,
	const uint16_t** gate_trellis, const engine::backend::half_t** gate_suh, const engine::backend::half_t** gate_svh,
	const uint16_t** up_trellis, const engine::backend::half_t** up_suh, const engine::backend::half_t** up_svh,
	const uint16_t** down_trellis, const engine::backend::half_t** down_suh, const engine::backend::half_t** down_svh,
	bool gate_mcg, bool gate_mul1,
	bool up_mcg, bool up_mul1,
	bool down_mcg, bool down_mul1,
	float act_limit,
	int num_active,
	const int4* active_experts,
	int num_groups,
	size_t out_plane_stride,        // elements between the per-group output planes
	int wide,                       // expert GEMM tile: 0: 4 rows, 2: 16 rows above 4
	int hidden_dim,
	int intermediate_dim,           // this rank's width of the expert intermediate
	int num_experts,
	engine::backend::stream_t stream = nullptr,
	int top_k = 8,                  // routes per token (the kernel argument num_experts_per_tok)
	const uint8_t* bits_tab = nullptr,  // per-expert widths [gate | up | down][num_experts] (the K arguments then give the widest); null: K_gate / K_up / K_down for all
	bool bits_half = false,             // a width in that table is a half-integer rate (2.5 / 3.5 bpw): the kernel variant that holds those arms
	const void* const* ext_tables = nullptr   // extended trellis experts: MoELayerWeights::ext_ptrs (their tile starts / gains); null: plain experts
);

// The largest per-thread stack frame of the persistent kernel's run-time-width variants (DeepSeek-V4.1's mixed-width packs)
size_t exl3_moe_mixed_stack_bytes();

} // namespace ext
