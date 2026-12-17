#pragma once

#include "engine/config.h"
#include "engine/backend/types.h"
#include <cstddef>
#include <cstdint>

namespace engine::modules {

// MXFP4 routed experts as the original checkpoint holds them (DeepSeek-V4.1-Flash): each projection [n, k] as e2m1 codes, two a byte with the even
// value in the low nibble ([n, k / 2] bytes), and E8M0 scales [n, k / 32], the power of two of each run of 32 values along k. The pointer table has
// FP8ExpertTable's layout (codes and scales per projection)
struct FP4ExpertTable {
	const uint8_t* const* gate_c;
	const uint8_t* const* gate_s;
	const uint8_t* const* up_c;
	const uint8_t* const* up_s;
	const uint8_t* const* down_c;
	const uint8_t* const* down_s;
	int num_local;
	int min_expert;   // global id of local expert 0; routes outside [min_expert, min_expert + num_local) are skipped
	int num_global;   // the layer's experts over every rank (0: four ranks of num_local each)
	int hidden;       // H
	int inter;        // I
	// Null gate_c / gate_s: non-gated experts (NemoChonk), the first projection is up alone and its activation relu( c * tanh( u / c ) )^2 with
	// c = forward's act_limit (the FP16-rounded projection value, as the SwiGLU path rounds its pair)
};

struct FP4MoE {
	static size_t scratch_bytes( int top_k, int hidden, int inter );
	// out[m, hidden] (FP16) = this rank's experts over the routes of x[m, hidden] (routes to other ranks' experts add 0), as FP8MoE: passes of up
	// to 1024 rows, the routes grouped by expert into work items, per item a tile of output rows decoded to FP16 in shared memory (the e2m1 value
	// times its block's power of two, exactly while that stays a normal FP16 value) and multiplied with the item's routes on the tensor cores.
	// Gate and up in one pass (SiLU( gate ) * up of the FP16-rounded pair; act_limit > 0 the SwiGLU clamp), the down projection into FP32
	// partials weighted by the routes, summed per token in route order. heat (optional): per local expert, incremented once per route
	static void forward( const FP4ExpertTable& t, const backend::half_t* x, int m, const int* topk_idx, const backend::half_t* topk_w, int top_k,
		backend::half_t* out, void* scratch, uint32_t* heat, float act_limit, backend::stream_t stream = nullptr );
};

} // namespace engine::modules
