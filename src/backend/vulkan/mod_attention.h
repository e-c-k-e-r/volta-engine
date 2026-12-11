#pragma once

// The Vulkan backend's two attention paths, for test_vulkan_attention to hold one against the other (Attention::forward_decode / _prefill
// pick between them with vulkan_attn_ref)
#include "engine/core/batch.h"
#include "engine/core/kv_format.h"
#include "engine/core/tensor.h"
#include "engine/backend/types.h"

namespace engine::modules::vk_attn {

// The portable reference kernel (ref_attention.slang): a workgroup per (query head, row)
void reference( const pod::KVRef& kv, const pod::TensorView& q, const pod::TensorView& gate, pod::TensorView& out, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int num_q_heads, int num_kv_heads, int head_dim, int max_seq, backend::stream_t stream, float scale, int window );

// The tiled kernels (fa.slang); one_slot: every row in one slot (key_hint as Attention::forward_prefill's)
void tiled( const pod::KVRef& kv, const pod::TensorView& q, const pod::TensorView& gate, pod::TensorView& out, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int num_q_heads, int num_kv_heads, int head_dim, int max_seq, backend::stream_t stream, float scale, int window,
	bool one_slot, int key_hint, int force_splits = 0, int row0 = 0, int force_group_rows = 0, int fixed_blocks = 0 );
// The tensor-core attention of the CUDA launch path (rows of one slot, or a row each with per_row; head_dim 256 or 512; FP16 caches only where
// fa_decode does not take the rows); false where it does not apply
bool tensor_core( const pod::KVRef& kv, const pod::TensorView& q, const pod::TensorView& gate, pod::TensorView& out, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int num_q_heads, int num_kv_heads, int head_dim, int max_seq, backend::stream_t stream, float scale, int window,
	int key_hint, bool per_row, int force_splits = 0, int row0 = 0 );

// Bidirectional attention outside a cache (fa_attn without slots): q / out [rows][num_q_heads][head_dim] against every key of k / v
// [keys][num_kv_heads][head_dim]
void dense( const backend::half_t* q, const backend::half_t* k, const backend::half_t* v, backend::half_t* out, int rows, int keys, int num_q_heads, int num_kv_heads,
	int head_dim, float scale, backend::stream_t stream );

} // namespace engine::modules::vk_attn
