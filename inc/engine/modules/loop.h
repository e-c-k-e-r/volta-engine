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
//   entry_flat: the Flash-Next form: one low-rank map over the hc streams concatenated, weighted norms (zero-centered weights w: x * rsqrt(mean(x^2) + eps) * (1 + w)) and
//              s_hat = ns * rms(a) (s_hat_rms_match: ns * (rms(a) / rms(ns))): out = a + gs_tanh * (s_hat - a) + gm * ((cat[ns, na] @ A) @ B), A [2 * hc * hidden, rank],
//              B [rank, hc * hidden]; delta_rms_match: the delta is scaled by rms(a) / rms(delta) per stream first
//   mixer:     Flash-Next's cross-pass mixer, in place on x: out = opk * x + gamma * ((norm(m) @ A) @ B), A [hc * hidden, rank], B [rank, hc * hidden], opk = 1 + dkappa;
//              delta_rms_match: the delta is scaled by rms(x) / rms(delta) per stream first
//   loop_cd:   LoopCD-Hidden: pushed = f + omega * (f - ref), out = pushed * (rms(f) / rms(pushed)) with the RMS over each of `groups` equal spans of a row
//              (DeepSeek: one per stream; Flash-Next: the whole row); in place on f
// A LoRA site's rank's slice on the device (x A then B, fp32, the LoRA scale folded into B)
struct LoopLora {
	const float* a = nullptr;   // [in, rank]
	const float* b = nullptr;   // [rank, out]
	int in = 0, rank = 0, out = 0;
	bool valid() const { return a != nullptr; }
};

struct Loop {
	static constexpr int kEntryTile = 32;   // rows an entry launch group handles at once
	static constexpr int kPartialRows = 1024;   // rows of rank floats the k-split partial sums of a skinny product may take (after its result rows)
	static size_t lora_scratch_floats( int rows, int rank ) { return static_cast<size_t>( rows + kPartialRows ) * rank; }
	static size_t entry_scratch_floats( int hidden, int rank ) { return static_cast<size_t>( kEntryTile ) * 4 * ( 2 * static_cast<size_t>( hidden ) + rank + 1 ) + static_cast<size_t>( kPartialRows ) * rank; }

	static void lora_add( const backend::half_t* x, const float* a, const float* b, backend::half_t* y, float* scratch, int rows, int in, int rank, int out, backend::stream_t stream );
	static void entry( const float* anchor, const float* s_prev, float* out, const float* a, const float* b, const float* gs_tanh, const float* gm, float* scratch, int rows,
		int hidden, int rank, float eps, backend::stream_t stream );
	static size_t entry_flat_scratch_floats( int hc, int hidden, int rank ) { return static_cast<size_t>( kEntryTile ) * ( 2 * static_cast<size_t>( hc ) * hidden + rank + 2 * hc ) + static_cast<size_t>( kPartialRows ) * rank; }
	static void entry_flat( const float* anchor, const float* s_prev, float* out, const float* norm_s, const float* norm_a, const float* a, const float* b, const float* gs_tanh,
		const float* gm, float* scratch, int rows, int hc, int hidden, int rank, float eps, bool s_hat_rms_match, bool delta_rms_match, backend::stream_t stream );
	static void mixer( float* x, const float* m_src, const float* norm, const float* a, const float* b, const float* gamma, const float* one_plus_dkappa, float* scratch, int rows,
		int hc, int hidden, int rank, float eps, bool delta_rms_match, backend::stream_t stream );
	static void loop_cd( float* f, const float* ref, float omega, int rows, int span, int groups, float eps, backend::stream_t stream );
};

} // namespace engine::modules
