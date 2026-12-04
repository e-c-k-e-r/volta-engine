#pragma once

#include "engine/config.h"
#include "engine/backend/types.h"
#include <cstddef>
#include <cstdint>

namespace engine::modules {

// Dense FP16 routed experts (a BF16 checkpoint's experts converted): each projection an [n, k] FP16 weight, row-major, one pointer per expert. The
// experts may be slices of one stacked tensor. Same dispatch as FP8ExpertTable's
struct FP16ExpertTable {
	const backend::half_t* const* gate;
	const backend::half_t* const* up;
	const backend::half_t* const* down;
	int num_local;
	int min_expert;   // global id of local expert 0; routes outside [min_expert, min_expert + num_local) are skipped
	int num_global;   // the layer's experts over every rank (0: four ranks of num_local each)
	int hidden;       // H
	int inter;        // I
};

// FP8MoE's kernels with the weights read as they are (no decode, no block scale): the reference-precision path of a model's own weights, for the
// teacher passes of quantization and the coherence check of a new architecture. Widths are whole multiples of 128
struct FP16MoE {
	static size_t scratch_bytes( int top_k, int hidden, int inter );
	static void forward( const FP16ExpertTable& t, const backend::half_t* x, int m, const int* topk_idx, const backend::half_t* topk_w, int top_k,
		backend::half_t* out, void* scratch, uint32_t* heat, float act_limit, backend::stream_t stream = nullptr );
};

} // namespace engine::modules
