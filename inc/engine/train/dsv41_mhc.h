#pragma once

// Training forms of DeepSeek-V4.1-Flash's mHC hyper-connection sites, FP32 on the caller's stream (see .agents/DSV41_STAGEC_PLAN.md). The site's
// math is glm5_mhc.h's (the same 24 mix logits, pre / post / comb split, Sinkhorn and eps placement); the difference is the lag: a site's own
// pre does not collapse its own streams. A site computes ( pre, post, comb ) from its X; post / comb drive its post step (glm5_next::
// mhc_post_forward / mhc_post_backward, reused as is), while its sublayer's input is the collapse of X with the PREVIOUS site's pre, and its own
// pre goes to the next sublayer (model.py Block.forward): attention collapses with the previous layer's ffn pre (the identity ( 1, 0, 0, 0 )
// at layer 0), the FFN with this layer's attn pre. The head is the same collapse with the last layer's ffn pre and the final norm weight
// (model.py Transformer.forward: hc_pre( h, pre_mix ) then norm), so mhc_collapse_* cover it.
//
// Streams X are [rows, kHc, hidden] FP32, stream h of row r at ( r * kHc + h ) * hidden; a row's flat view x has x[h * hidden + d] = X_h[d].
// The site of a row:
//   mix = fn x (kHcMix logits), rmr = 1 / sqrt( |x|^2 / ( kHc hidden ) + rms_eps ), l = mix rmr
//   pre_h = sigmoid( l_h scale[0] + base[h] ) + hc_eps, post_h = 2 sigmoid( l_{4+h} scale[1] + base[4+h] )
//   comb: E[g][k] = l_{8+4g+k} scale[2] + base[8+4g+k]; V[g][:] = softmax( E[g][:] ) + hc_eps; one column normalization
//     V[:, k] /= ( sum_g V[g][k] + hc_eps ), then iters - 1 x ( row normalization, column normalization ); comb = V (g-major)
// The collapse of a row with a given pre: u = sum_h pre_h X_h, a = u norm_w / sqrt( mean( u^2 ) + norm_eps ) (plain weight, no 1 + w).
// Backwards add the input gradients into the caller's buffers (+=) unless they say otherwise. Plain FP32: expf, IEEE divisions and square
// roots; the Sinkhorn backward is unrolled through every normalization of the forward, the eps terms included.
#include "engine/train/glm5_mhc.h"
#include <cstddef>

namespace engine::train::dsv41 {

using glm5_next::kHc;
using glm5_next::kHcMix;
using glm5_next::kHcComb;

// One site's weights (FP32 device copies: hc_attn_* or hc_ffn_*) and their gradients (+= when not null: each is optional; the trainer freezes
// them). DeepSeek's constants are the defaults: rsqrt eps 1e-20, hc_eps 1e-6, 20 Sinkhorn rounds
struct MhcSite {
	int hidden = 0;
	const float* fn = nullptr;            // [kHcMix, kHc * hidden]
	const float* base = nullptr;          // [kHcMix]
	const float* scale = nullptr;         // [3]: pre, post, comb
	float* gfn = nullptr;                 // the only costly one: a [kHcMix x rows] x [rows x kHc hidden] product
	float* gbase = nullptr;
	float* gscale = nullptr;
	int iters = 20;                       // Sinkhorn rounds: one column normalization, then iters - 1 x ( row, column )
	float rms_eps = 1e-20f, hc_eps = 1e-6f;
};

// What the site's backward reads, per row: mix [rows, kHcMix] (the logits before rmr) and rmr [rows]
struct MhcSiteCache {
	float* mix = nullptr;
	float* rmr = nullptr;
};
constexpr int kMhcSiteCacheFloats = kHcMix + 1;   // per row
// The cache's buffers carved from buf (rows * kMhcSiteCacheFloats floats)
MhcSiteCache mhc_site_cache( float* buf, int rows );

// The site: pre [rows, kHc] (for the next sublayer's collapse), post [rows, kHc] and comb [rows, kHcComb] (this site's post step); cache filled
void mhc_site_forward( Blas& b, const MhcSite& s, const float* X, int rows, const MhcSiteCache& c, float* pre, float* post, float* comb );
// Its backward from dpre, dpost [rows, kHc] and dcomb [rows, kHcComb] (any null: zero) at the same X and cache: dX += the gradient through l
// and rmr, and the site's gradients that are wanted. dX must not alias X; scratch: mhc_site_scratch_floats
void mhc_site_backward( Blas& b, const MhcSite& s, const float* X, int rows, const MhcSiteCache& c, const float* dpre, const float* dpost,
	const float* dcomb, float* dX, float* scratch );
// rows * ( 1 + 2 kHcMix + ( 2 iters - 1 ) kHcComb ) (with the Sinkhorn's iterates: 673 floats a row at 20 rounds)
size_t mhc_site_scratch_floats( const MhcSite& s, int rows );

// The collapse with a given pre [rows, kHc]: a [rows, hidden] and inv [rows] (1 / sqrt( mean( u^2 ) + norm_eps ), the backward's cache).
// DeepSeek: norm_eps 1e-20
void mhc_collapse_forward( const float* X, const float* pre, const float* norm_w, int rows, int hidden, float norm_eps, float* inv, float* a,
	backend::stream_t stream );
// Its backward from da [rows, hidden] at the same X, pre and inv: dX += the gradient through u, dpre [rows, kHc] OVERWRITTEN (a pre feeds one
// collapse; null: not wanted), gnorm [hidden] += the norm weight's gradient (null: not wanted). dX must not alias X
void mhc_collapse_backward( const float* X, const float* pre, const float* norm_w, const float* inv, const float* da, int rows, int hidden, float* dX,
	float* dpre, float* gnorm, backend::stream_t stream );

} // namespace engine::train::dsv41
