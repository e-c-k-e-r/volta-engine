#pragma once

#include "engine/core/arena.h"
#include "engine/core/tensor.h"
#include "engine/models/vision_tower.h"
#include <string>
#include <vector>

namespace engine::models {

struct NemoChonkVisionConfig {
	int depth = 30;
	int hidden = 2048;
	int heads = 16;
	int intermediate = 6144;
	int patch = 14;
	int merge = 2;
	int out_hidden = 3072;          // the language model's hidden
	int max_image_size = 1540;
	int image_token = 10, break_token = 12, end_token = 13;
	float theta = 10000.0f;
	float eps = 1e-5f;

	int head_dim() const { return hidden / heads; }
	int patch_dim() const { return 3 * patch * patch; }
	int patch_cols() const { return ( patch_dim() + 7 ) / 8 * 8; }   // the GEMM's k: a multiple of 8
};

// params.json's vision_encoder (and dim) of a NemoChonk checkpoint; false without one or with a layout the tower does not implement
bool nemochonk_vision_config( const char* model_dir, NemoChonkVisionConfig* cfg );

// Mistral 5 Nano's image encoder (Pixtral): a 14 x 14 patch convolution and RMSNorm, ViT blocks of RMSNorm, 16 heads of 128 with a 2-D rotary
// (the first 32 frequency pairs by the patch's row, the other 32 by its column) and a SwiGLU MLP, then an RMSNorm, the 2 x 2 patch merger (the
// cell's four patches channel-major into one linear) and the GELU adapter into the language model's hidden size. Weights are the checkpoint's
// BF16 tensors in FP16; q and k rows of each head are reordered to [even dims | odd dims] so the rotary takes the rotate-half form. The
// residual stream is FP32 and the attention and MLP outputs add into it in FP32 (the last block's MLP update exceeds FP16); the MLP's
// activation is kept at 1/64 of its value (w2 times 64) for the same reason.
class NemoChonkVisionTower : public VisionTower {
public:
	// max_tokens: merged tokens of the largest image (4 patches each); false without a vision_encoder or room in the arena
	bool load( const char* model_dir, pod::MemoryArena& arena, int max_tokens, backend::stream_t stream );
	bool loaded() const override { return loaded_; }
	const engine::loader::VisionParams& params() const override { return params_; }
	// The image's whole span, h * ( w + 1 ) rows of the merged h x w grid: each grid row's tokens and then the [IMG_BREAK] row, the last one the
	// [IMG_END] row (those two the language model's own embeddings)
	bool encode( const engine::loader::PreparedImage& img, std::vector<backend::half_t>* out, backend::stream_t stream ) override;
	static int span_tokens( int merged_h, int merged_w ) { return merged_h * ( merged_w + 1 ); }
	// The arena bytes load() takes for images of up to max_tokens (0 without a vision_encoder)
	static size_t arena_bytes( const char* model_dir, int max_tokens );

private:
	struct Block {
		pod::TensorView attn_norm, ffn_norm;
		pod::TensorView wq, wk, wv, wo, w1, w3, w2;   // [n, k] FP16
	};

	bool loaded_ = false;
	NemoChonkVisionConfig cfg_;
	engine::loader::VisionParams params_;
	int max_patches_ = 0;   // a multiple of 64 (the attention's query tiles read whole tiles)
	std::vector<Block> blocks_;
	pod::TensorView patch_w_, ln_pre_w_, pre_mm_norm_w_, merge_w_, ad_in_, ad_out_;
	std::vector<backend::half_t> break_row_, end_row_;   // host [out_hidden]
	backend::half_t* d_zero_ = nullptr;                  // zero biases [hidden]
	backend::half_t *d_patches_ = nullptr, *d_ln_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_attn_ = nullptr;
	backend::half_t *d_gate_ = nullptr, *d_up_ = nullptr, *d_gathered_ = nullptr, *d_merged_ = nullptr, *d_ad_ = nullptr, *d_out_ = nullptr;
	float *d_hidden_ = nullptr, *d_cos_ = nullptr, *d_sin_ = nullptr;
};

} // namespace engine::models
