#pragma once

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/batch.h"
#include "engine/backend/types.h"

namespace engine::modules {

// The operations of NemoChonk (Mistral 5 Nano / Flash, model_type nemochonk) the other modules do not cover: the wide residual (a few residual
// streams mixed by fixed learned scalars), the Gated DeltaProduct linear attention (several delta-rule updates a token), its token-level sparse
// attention indexer and the clamped squared ReLU of its MLPs
struct NemoChonk {
	static constexpr int kMaxStreams = 4;

	// The factors of one read of the streams: in = sum_s f[s] * stream_s (f = sigmoid( read_logit ))
	struct WideRead {
		float f[kMaxStreams] = {};
	};
	// One write: stream_s = stream_s * keep[s] + put[s] * update (put = 2 sigmoid( write_logit ), keep = 1 - max_forget * sigmoid( -retention_logit ))
	struct WideWrite {
		float put[kMaxStreams] = {};
		float keep[kMaxStreams] = {};
	};

	// streams [rows, ns, hidden] fp32: every stream the embedding row
	static void wide_init( const backend::half_t* emb, float* streams, int rows, int hidden, int ns, backend::stream_t stream = nullptr );
	// out [rows, hidden] fp16 = RMSNorm( read( streams ) ) * w, and the same with the second read into out2 when out2 is not null
	static void wide_read( const float* streams, const WideRead& rd, const backend::half_t* w, backend::half_t* out, const WideRead& rd2, const backend::half_t* w2,
		backend::half_t* out2, int rows, int hidden, int ns, float eps, backend::stream_t stream = nullptr );
	// The site between two sublayers in one pass over the streams: streams = write( streams, upd + upd2 ) when upd is not null (upd2 may be null; the
	// updates [rows, *_stride] fp16), then out = RMSNorm( read( streams ) ) * w when out is not null, and the second read into out2 when that is not null
	static void wide_site( float* streams, const WideWrite& wr, const backend::half_t* upd, int upd_stride, const backend::half_t* upd2, int upd2_stride,
		const WideRead& rd, const backend::half_t* w, backend::half_t* out, const WideRead& rd2, const backend::half_t* w2, backend::half_t* out2, int rows, int hidden,
		int ns, float eps, backend::stream_t stream = nullptr );

	// Gated DeltaProduct gates of x [rows, hidden] (fp16): w [(heads + heads * nh), hidden] fp16 the decay rows then the beta rows (head-major, nh a head);
	// g [rows, heads] = max( -exp( A_log ) * softplus( x . w_decay + dt_bias ), lower ) (lower <= -1e30: none), beta [rows, heads * nh] = sigmoid( x . w_beta )
	static void gdp_gates( const backend::half_t* x, const backend::half_t* w, const backend::half_t* A_log, const backend::half_t* dt_bias, float lower, float* g,
		float* beta, int heads, int nh, int hidden, int rows, backend::stream_t stream = nullptr );
	// The recurrence over rows in order (row r in slot d_rows->slot[r]): qkv rows (conv, SiLU and the l2 norms done) [q heads * dk | k heads * nh * dk | v
	// heads * nh * dv] at qkv_stride; per row and head S *= exp( g ), then for j < nh: S += beta_j ( v_j - S k_j ) k_j^T, and out = S q / sqrt( dk ).
	// state: the layer's [heads, dv, dk] fp32 of slot 0, slot s at + s * slot_stride. snap (optional): the state after each of the first snap_rows rows at
	// snap + row * snap_stride while *snap_on != 0. dk 128, dv a multiple of 4
	static void gdp_rows( float* state, const backend::half_t* qkv, size_t qkv_stride, const float* g, const float* beta, backend::half_t* out, int heads, int nh,
		int dk, int dv, int rows, const pod::BatchRows* d_rows, size_t slot_stride, float* snap, size_t snap_stride, int snap_rows, const int* snap_on,
		backend::stream_t stream = nullptr );
	// Mamba2's gated norm, the gate before the norm: o [rows, heads * dv] = RMSNorm_head( o * silu( z ) ) * w (w [heads * dv]), in place
	static void gdp_gated_norm( backend::half_t* o, const backend::half_t* z, const backend::half_t* w, int heads, int dv, float eps, int rows,
		backend::stream_t stream = nullptr );

	// x = relu( c * tanh( x / c ) )^2 over n fp16 values (the input rounded to fp16 first, as a projection's output is)
	static void relu2( backend::half_t* x, size_t n, float c, backend::stream_t stream = nullptr );

	// out [m, n] fp32 = beta * out + a [m, k] . w [n, k]^T (fp16 operands, summed in fp32): the router's logits of a prefill chunk, the image
	// encoder's residual updates (beta 1)
	static void gemm_f32( const backend::half_t* a, const backend::half_t* w, float* out, int m, int n, int k, float beta, backend::stream_t stream = nullptr );
	// The image encoder's MLP activation: out = silu( gate ) * up * scale over n fp16 values (in FP32, rounded once; out may be gate)
	static void vision_swiglu( const backend::half_t* gate, const backend::half_t* up, backend::half_t* out, size_t n, float scale,
		backend::stream_t stream = nullptr );
	// relu2's activation of in [rows, cols] into columns 0 .. cols - 1 of out [rows, out_stride]
	static void relu2_rows( const backend::half_t* in, backend::half_t* out, int rows, int cols, int out_stride, float c, backend::stream_t stream = nullptr );
	// Columns c0 .. c0 + n - 1 of RMSNorm( x ) * w (x [rows, cols] fp16, the module RMSNorm's sums, so the same bits) into out [rows, out_stride]
	static void rms_norm_slice( const backend::half_t* x, const backend::half_t* w, backend::half_t* out, int rows, int cols, int c0, int n, int out_stride, float eps,
		backend::stream_t stream = nullptr );

	// out [rows, cols] fp16 = LayerNorm( x ) * w + b (fp16 in, statistics in fp32)
	static void layer_norm( const backend::half_t* x, const backend::half_t* w, const backend::half_t* b, backend::half_t* out, int rows, int cols, float eps,
		backend::stream_t stream = nullptr );

	// The DSA indexer (per token key, no pooling, no rotation). index_keys: k [rows, dim] (the key projection) LayerNorm'd (w, b) into the slot's key cache
	// keys + slot * slot_stride + pos * dim (fp16). index_scores, rows row0 .. row0 + rows - 1 of the forward: scores [rows, score_stride] fp32 (the call's
	// row r at r) for positions 0 .. pos (later ones untouched) = sum_h wts[h] * relu( q_h . key ) * scale. index_select: the top `topk` positions of each
	// of those rows as idx [row0 + r][0 .. idx_stride) (ascending), nkeys[row0 + r] = that count, -1 (a dense row) when the row sees at most topk positions
	static void index_keys( const backend::half_t* k, const backend::half_t* w, const backend::half_t* b, float eps, backend::half_t* keys, size_t slot_stride, int dim,
		int rows, const pod::BatchRows* d_rows, backend::stream_t stream = nullptr );
	static void index_scores( const backend::half_t* q, const backend::half_t* wts, const backend::half_t* keys, size_t slot_stride, int heads, int dim, float scale,
		float* scores, int score_stride, int row0, int rows, const pod::BatchRows* d_rows, backend::stream_t stream = nullptr );
	static void index_select( const float* scores, int score_stride, int topk, int* idx, int idx_stride, int* nkeys, int row0, int rows, const pod::BatchRows* d_rows,
		backend::stream_t stream = nullptr );
};

} // namespace engine::modules
