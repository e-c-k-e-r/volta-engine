#pragma once

#include <cstddef>
#include <cstdint>
#include "engine/backend/types.h"
#include "engine/core/batch.h"

namespace engine::modules {

// Device side of the Qwen4Exp n-gram embedding layer (PLE); see docs/MODELS.md. All streams are fp32 [rows, hc, hidden].
struct PLE {
	static constexpr int RING = 16;   // per-slot ring of the last normed columns (conv state: (taps - 1) * dilation = 9 positions)

	// key [rows, hc * hidden] fp16 (key_proj output), value [rows, hidden] fp16 (value_proj output), streams [rows, hc, hidden]:
	//   gate[r, s]  = dot( rmsnorm_k(key[r, s]), rmsnorm_q(streams[r, s]) )          (grouped norms, weight applied as 1 + w)
	//   gated[r, s] = sigmoid( signed_sqrt( gate * gate_scale ) ) * value[r]          fp32
	//   normed      = rmsnorm_c( gated ), fp16 [rows, hc * hidden]
	static void gate_and_norm(
		const backend::half_t* key, const backend::half_t* value, const float* streams,
		const backend::half_t* norm_key_w, const backend::half_t* norm_query_w, const backend::half_t* norm_conv_w,
		float* gated, backend::half_t* normed,
		int rows, int hidden, int hc, float eps, float gate_scale, backend::stream_t stream );

	// streams += gated + silu( causal dilated depthwise conv of normed ): taps at positions pos, pos - d, pos - 2d, pos - 3d; a tap
	// comes from this chunk's normed when the same slot's earlier row holds that position, else from the slot's ring (zero below 0)
	static void conv_apply(
		const backend::half_t* normed, const backend::half_t* conv_w, const backend::half_t* ring, const pod::BatchRows* d_rows,
		const float* gated, float* streams, int rows, int channels, int dilation, backend::stream_t stream );

	// ring[slot][pos % RING] = normed[row], for every row (of rows taking one entry, the last)
	static void ring_update( const backend::half_t* normed, backend::half_t* ring, const pod::BatchRows* d_rows, int rows, int channels, backend::stream_t stream );

	// The n-gram rows gathered on the device (CUDA) from an FP8 table in pinned host memory: the hash parameters and shard addresses in device memory
	struct GatherTable {
		const uint8_t* const* shards;   // shard s's first row (pinned host memory the devices read at the same address)
		const long long* mult;          // [ngram]
		const long long* sizes;         // [heads]
		const long long* offsets;       // [heads]
		const float* lut;               // [256] E4M3 byte values
		long long rows_per_shard;
		int ngram, heads_per_ngram, heads, row_dim, eos;
		float scale;
	};
	// The slots' token histories: hist[slot * stride + pos] = the row's token, every row of d_rows (history) or rows pos0 .. of one slot (history_span)
	static void history( const int* tokens, const pod::BatchRows* d_rows, int rows, int* hist, size_t stride, backend::stream_t stream );
	static void history_span( const int* tokens, int slot, int pos0, int rows, int* hist, size_t stride, backend::stream_t stream );
	// out [rows, heads * row_dim] fp16: every row's n-gram embedding rows as loader::NgramTable decodes them (a token past an eos is the eos id).
	// tokens (the rows' ids, each slot's rows consecutive positions in row order): the block's own tokens come from them and the rows' tokens are
	// written to the histories; nullptr: every token from the histories (written before)
	static void gather( const GatherTable& t, const pod::BatchRows* d_rows, int rows, const int* tokens, int* hist, size_t stride, backend::half_t* out, backend::stream_t stream );
};

} // namespace engine::modules
