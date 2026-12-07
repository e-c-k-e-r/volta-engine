#pragma once

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/batch.h"
#include "engine/core/kv_format.h"
#include "engine/backend/types.h"

namespace engine::modules {

// KV cache layout: [slot][layer][max_seq][num_kv_heads * head_dim] FP16.
// k_cache / v_cache point at slot 0; slot_stride is the per-slot element stride.
// Row m of every call reads/writes slot d_rows->slot[m] at position d_rows->pos[m]; d_rows is
// device-resident so launches carry no position/slot values (CUDA-graph replayable).
// A ring cache (KVRef::ring > 0, a sliding window) keeps max_seq == ring rows per layer and position p in row p % ring; with
// d_rows->bidir, a windowed call lets row m see keys below d_rows->key_end[m] (an image row sees its whole image).
struct Attention {
	static void unpack_q_gate(
		const pod::TensorView& q_gate,
		pod::TensorView& q,
		pod::TensorView& gate,
		int num_q_heads,
		int head_dim,
		backend::stream_t stream = nullptr
	);

	// KV tensors are addressed through a KVRef (formats and scales in kv_format.h); element offsets and slot_stride are
	// in elements whatever the format.
	static void store_kv_cache(
		const pod::KVRef& kv,
		const pod::TensorView& k,
		const pod::TensorView& v,
		size_t slot_stride,
		int layer_idx,
		const pod::BatchRows* d_rows,
		int count,
		int num_kv_heads,
		int head_dim,
		int max_seq = 2048,
		backend::stream_t stream = nullptr
	);

	// The step between the q / k / v projections and the attention: q, k and v normed per head (RMSNorm::forward_heads with q_norm, k_norm
	// and no weight for v), q and k rotated (RoPE::forward, rotate-half, rot_pairs as there), k and v into the cache (store_kv_cache). With
	// num_kv_heads 0 (a layer that reads another layer's cache) q alone. One kernel on Vulkan for FP16 caches, the same result; the three
	// steps in turn elsewhere
	static void norm_rope_store(
		const pod::KVRef& kv,
		pod::TensorView& q,
		pod::TensorView& k,
		pod::TensorView& v,
		const pod::TensorView& q_norm,
		const pod::TensorView& k_norm,
		float eps,
		int num_q_heads,
		int num_kv_heads,
		int head_dim,
		int rot_dim,
		int rot_pairs,
		float freq_base,
		size_t slot_stride,
		int layer_idx,
		const pod::BatchRows* d_rows,
		int count,
		int max_seq,
		backend::stream_t stream
	);

	static void forward_decode(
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
		int max_seq = 2048,
		backend::stream_t stream = nullptr,
		float scale = 0.0f,   // the softmax scale; 0: 1 / sqrt( head_dim )
		int window = 0        // > 0: a row attends to its last `window` positions (its own included); 0: all of them
	);

	// Tensor-core form (head_dim 256 or 512; 512 takes the decode kernel on SM_80+ and ROCm builds): K/V tiles are shared across the
	// queries of one slot, or every row gets its own block (per_row, rows of distinct slots). Same arguments and result as
	// forward_decode; key_hint (keys the chunk can attend to, 0 = unknown) only sizes the split of the key range over blocks.
	static void forward_prefill(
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
		int max_seq = 2048,
		backend::stream_t stream = nullptr,
		int key_hint = 0,
		bool per_row = false,  // every row gets its own block, for rows that sit in distinct slots
		float scale = 0.0f,    // as forward_decode
		int window = 0
	);

	// Attention over a per-row token list (QSA sparse selection): row r attends to the nkeys[r] positions idx[r * idx_stride + i] of its
	// slot, or to every position up to its own when nkeys[r] < 0 (a dense row). Same K/V layouts, gate and result as forward_decode.
	static void forward_sparse(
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
		backend::stream_t stream = nullptr,
		bool per_row = false   // rows of distinct slots: no key lists shared between consecutive rows
	);
};

} // namespace engine::modules
