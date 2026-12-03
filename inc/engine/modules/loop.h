#pragma once

#include "engine/backend/types.h"
#include <cstddef>

namespace engine::modules {

// Looped-core adapter ops (engine/loader/loop_adapter.h for the formats and the host reference these are tested against). CUDA only.
//   lora_add:  y[r, :] += round_half( ( x[r, :] @ A ) @ B )  for each row; A [in, rank] and B [rank, out] fp32 (the LoRA scale and any rank gate folded into B),
//              x and y fp16 and contiguous (row stride in and out). The delta is rounded to fp16 before it is added, as the reference runtimes do.
//   entry:     the workspace entry of an extra pass over fp32 streams [rows, hc, hidden] (anchor, previous pass's exit), per stream:
//                ns = s / rms(s), na = a / rms(a), s_hat = ns * (rms(a) / rms(ns)), out = a + gs_tanh * (s_hat - a) + gm * ((cat[ns, na] @ A) @ B)
//              A [2 * hidden, rank], B [rank, hidden], gs_tanh and gm [hc * hidden] (the DeepSeek-V4.1 form: the low-rank pair is shared by the streams)
//   loop_cd:   LoopCD-Hidden per stream: pushed = f + omega * (f - ref), out = pushed * (rms(f) / rms(pushed)); out may alias f
struct Loop {
	static constexpr int kEntryTile = 32;   // rows an entry launch group handles at once
	static size_t lora_scratch_floats( int rows, int rank ) { return static_cast<size_t>( rows ) * rank; }
	static size_t entry_scratch_floats( int hidden, int rank ) { return static_cast<size_t>( kEntryTile ) * 4 * ( 2 * static_cast<size_t>( hidden ) + rank ); }

	static void lora_add( const backend::half_t* x, const float* a, const float* b, backend::half_t* y, float* scratch, int rows, int in, int rank, int out, backend::stream_t stream );
	static void entry( const float* anchor, const float* s_prev, float* out, const float* a, const float* b, const float* gs_tanh, const float* gm, float* scratch, int rows,
		int hidden, int rank, float eps, backend::stream_t stream );
	static void loop_cd( float* f, const float* ref, float omega, int rows, int hidden, float eps, backend::stream_t stream );
};

} // namespace engine::modules
