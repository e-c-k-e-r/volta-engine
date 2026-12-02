#pragma once

// Training forms of DeepSeek-V4.1-Flash operations (FP32 on the caller's stream; see .agents/DSV41_STAGEC_PLAN.md): the Engram gate into the
// residual streams, the sqrt-softplus MoE routing and the routed experts' SwiGLU in the grouped-route layout, each forward with its backward.
// The rest of the MoE layer is qwen4_exp.h's: router_input_backward takes ds_route_backward's [rows, k] logit gradient as it is; route_gather,
// route_scale, route_combine, route_dots_pad and seg_colsum_prod carry over unchanged. The experts clamp BEFORE the SiLU (model.py
// Expert.forward: gate min( g, 10 ), up clamp( u, -10, 10 ), then silu( gate ) up): the shared expert is grad.h's swiglu_forward /
// swiglu_backward with limit 10; the routed experts (qwen4_exp's route_swiglu has no limit, glm5_moe's glm_route_swiglu clamps after the
// SiLU) use ds_route_swiglu below.
#include "engine/backend/types.h"
#include <cstddef>
#include <cstdint>

namespace engine::train::dsv41 {

// ---- Engram gate (model.py Engram.forward) ----
// Streams X [rows, 4, H], per-row constants key [rows, 4, H] and value [rows, H], w [4, H] (q_weight * k_weight); per row r and stream h:
// rstd = rsqrt( mean( X_h^2 ) + eps ) rsqrt( mean( key_h^2 ) + eps ), dot = sum( X_h w_h key_h ) rstd / sqrt( H ),
// gate = sigmoid( copysign( sqrt( max( |dot|, clamp ) ), dot ) ), Y_h = X_h + gate value. skip [rows] (null: none) forces the gate of a row
// to 0 (Y = X; the engine's flag, model.py's ~token_mask). Model values: eps 1e-20 (norm_eps), clamp 1e-6. Y may alias X (in place: each
// stream is read whole before it is written). dot [rows, 4] (null: not kept) gets the dot before the mask, gate [rows, 4] (null: not kept)
// the gate after it; the backward needs neither (it recomputes from X).
void engram_forward( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, int rows, int H, float eps, float clamp,
	float* Y, float* dot, float* gate, backend::stream_t stream );
// dX from dY at the forward's input X (an in-place forward's caller keeps X): dX_h = dY_h + ( dY_h . value ) gate' dgate/dX_h, through dot's
// X_h w_h key_h term and rstd's X_h; zero through the gate where |dot| < clamp (the sqrt's argument is the constant there) and on skipped
// rows. key, value and w get no gradient. dX may alias dY.
void engram_backward( const float* X, const float* key, const float* value, const float* w, const uint8_t* skip, const float* dY, int rows, int H, float eps,
	float clamp, float* dX, backend::stream_t stream );

// ---- sqrt-softplus routing (model.py Gate.forward, score_func sqrtsoftplus) ----
// Over the router's logits [rows, experts] (the product is the caller's): s_e = sqrt( softplus( logit_e ) ); the selection is the k largest
// s_e + bias_e (bias [experts], gate.bias; null: 0; ties to the lower expert index), ids [rows, k] best first; the weights w [rows, k] =
// scale s_{ids_j} / ( sum_j' s_{ids_j'} + 1e-20 ) (the bias does not enter them). Model values: experts 384, k 6, scale 1.5. experts <= 1024,
// k <= 16. Below logit -20 s = exp( logit / 2 ) and s' = s / 2 (equal to within exp( logit ) < 2.1e-9, finite where softplus goes denormal)
void ds_route_forward( const float* logits, const float* bias, int rows, int experts, int k, float scale, int* ids, float* w, backend::stream_t stream );
// The same weights with the selection given (ids [rows, k], held from an earlier call), w overwritten
void ds_route_given( const float* logits, const int* ids, int rows, int experts, int k, float scale, float* w, backend::stream_t stream );
// From dw [rows, k] to dlogit [rows, k], the gradient at the selected logits (overwrites; the selection is held fixed, every other logit's
// gradient is 0): dlogit_j = s'( logit_j ) ( scale dw_j - sum_j' w_j' dw_j' ) / ( sum_j' s_j' + 1e-20 ), s'( x ) = sigmoid( x ) / ( 2 s( x ) )
// (evaluated as scale ( sum_j' s_j' ( dw_j - dw_j' ) + 1e-20 dw_j ) / S^2, without the direct form's cancellation when one score holds nearly all of S)
void ds_route_backward( const float* logits, const int* ids, int rows, int experts, int k, float scale, const float* dw, float* dlogit,
	backend::stream_t stream );

// ---- routed experts' SwiGLU, clamp before the SiLU, grouped-route layout ----
// As glm5_moe's glm_route_swiglu (P padded rows, m per expert, the expert of padded row p gexp[p / m]; per-expert vectors [cols] from device
// tables of pointers indexed by expert; cols a multiple of 4): G = Zg sv_gate, U = Zu sv_up, A = silu( min( G, limit ) ) clamp( U, -limit,
// limit ) (limit <= 0: silu( G ) U; overwrite; padding rows, zero in Zg and Zu, give zeros)
void ds_route_swiglu( const float* Zg, const float* Zu, const int* gexp, int m, const float* const* svg, const float* const* svu, int P, int cols, float limit,
	float* G, float* U, float* A, backend::stream_t stream );
// From dAk (the down projection's input gradient before su_down: dA = dAk su_down, sud the su_down table): dG (0 where G >= limit), dU (0 where
// |U| >= limit) through the SwiGLU (overwrite; zeros on padding rows)
void ds_route_swiglu_backward( const float* dAk, const float* G, const float* U, const int* gexp, int m, const float* const* sud, int P, int cols, float limit,
	float* dG, float* dU, backend::stream_t stream );

} // namespace engine::train::dsv41
