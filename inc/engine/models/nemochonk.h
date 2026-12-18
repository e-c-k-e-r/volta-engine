#pragma once

#include "engine/config.h"
#include "engine/models/model.h"
#include "engine/models/nemochonk_vision.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/core/comm.h"
#include "engine/core/graph_cache.h"
#include "engine/modules/linear.h"
#include "engine/modules/hessian.h"
#include "engine/modules/moe.h"
#include "engine/modules/nemochonk.h"
#include "engine/runtime/kv_cache.h"
#include "engine/backend/types.h"
#include <string>
#include <vector>

namespace engine::models {

// NemoChonk (Mistral 5 Nano 95B-A7B and Flash 422B-A24B, see docs/MODELS.md): Mistral's own checkpoint layout (params.json, consolidated-*.safetensors,
// tekken.json). The sizes and the layer pattern are read from params.json; the rest of the layout is checked against what the pipeline implements
struct NemoChonkConfig {
	int dim = 3072;
	std::string pattern;           // hybrid_layer_pattern: a sublayer a character, M (Gated DeltaProduct) or * (sparse MQA) mixers, E (latent MoE) or - (dense FFN)
	int vocab_size = 262144;
	float norm_eps = 1e-5f;
	// sparse MQA
	int n_heads = 16;
	int head_dim = 256;
	// DSA indexer
	int idx_heads = 4;
	int idx_dim = 128;
	int idx_topk = 2048;
	float idx_eps = 1e-6f;
	// Gated DeltaProduct
	int gdp_heads = 24;
	int gdp_dk = 128;
	int gdp_dv = 64;
	int gdp_nh = 3;
	float gdp_lower = -1e30f;      // the decay's lower bound (none: -1e30)
	// MoE
	int num_experts = 512;
	int top_k = 10;
	float routed_scale = 3.16f;
	int expert_hidden = 4096;
	int latent = 768;
	int shared_experts = 1;
	bool bias_on_logits = false;   // router_bias_space: logit (Flash) or score (Nano)
	// dense FFN and activations
	int ffn_hidden = 12288;
	float clamp = 16.0f;           // squared_relu_tanh_clamp_scale
	// wide residual
	int streams = 3;
	float max_forget = 0.1f;
	// MTP head: one layer applied mtp_depth times; its routed experts read the residual before its attention (shortcut) or the FFN input
	bool mtp = false;
	bool mtp_shortcut = false;
	int mtp_depth = 3;

	int max_seq = 32768;
	int max_slots = 2;

	// params.json of dir into this config; false (logged when log is set) for a layout the pipeline does not implement
	bool load( const std::string& dir, bool log );
};

// The checkpoint is Mistral's NemoChonk layout (a params.json with hybrid_layer_pattern and gdp, no config.json model_type)
bool is_nemochonk_checkpoint( const std::string& dir );

struct NemoChonkBlock {
	bool attn = false;             // the mixer: sparse MQA (else Gated DeltaProduct)
	char ffn = 0;                  // 0: none, 'E' latent MoE, '-' dense FFN
	bool shortcut = true;          // the MoE's router and latent projection read the streams before the mixer (else the FFN's input)
	int sub = 0, ffn_sub = -1;     // the sublayer indices of the mixer and the FFN
	int idx = 0;                   // the GDP layer or the attention layer of the mixer
	engine::modules::NemoChonk::WideRead mix_read, sc_read, ffn_read;
	engine::modules::NemoChonk::WideWrite mix_write, ffn_write;
	pod::TensorView mix_norm, sc_norm, ffn_norm;
	// Gated DeltaProduct (this rank's heads): [q | k | v] rows of the input projection, the output gate, the out projection (input rows), the convolution,
	// the decay / beta rows, A_log, dt_bias and the gated norm's weight
	pod::LinearWeight qkvz, qkv, z, wo;   // qkv and z: row ranges of qkvz
	pod::TensorView conv_w, gates_w, A_log, dt_bias, o_norm;
	// sparse MQA (this rank's query heads; K and V of the one KV head on every rank) and the indexer (replicated)
	pod::LinearWeight wq, wk, wv;
	pod::LinearWeight iq, ik, iw;
	pod::TensorView iq_norm_w, iq_norm_b, ik_norm_w, ik_norm_b;
	// latent MoE: router (transposed) and its bias, the latent down projection and norm, the routed experts' slices, the shared expert's w1
	// slice, and ffn_out: the shared expert's w2 slice beside this rank's input columns of the latent up projection ([H, shared / tp + latent / tp]),
	// so the shared expert's update and the routed experts' come out of one GEMV and leave in one all-reduce
	pod::TensorView router_rows, router_bias, lat_norm;   // router_rows: the router [E, H] FP16
	pod::LinearWeight down;
	pod::MoELayerWeights experts;
	pod::LinearWeight sh_w1, ffn_out;
	// dense FFN
	pod::LinearWeight w1, w2;
};

class NemoChonkPipeline : public ModelPipeline {
public:
	NemoChonkPipeline();
	~NemoChonkPipeline() override;

	using ModelPipeline::forward;

	bool check_config( bool log ) override;
	bool init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) override;
	bool load_weights( const char* model_dir, backend::stream_t stream = nullptr ) override;

	void embed_tokens( const int* token_ids, int count, backend::stream_t stream = nullptr ) override;
	void forward( const pod::BatchRows& rows, backend::stream_t stream = nullptr ) override;
	void sample_tokens( int* out_preds, int count, backend::stream_t stream = nullptr ) override;
	bool sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream = nullptr ) override;
	bool topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream = nullptr ) override;
	bool lse_local( float* out, int count, backend::stream_t stream = nullptr ) override;
	const backend::half_t* shard_logits_ptr() const override { return logits_.ptr<const backend::half_t>(); }
	int shard_logits_cols() const override { return lm_shard_cols_; }
	const pod::TensorView& gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream ) override;

	void checkpoint_state( int slot_id, backend::stream_t stream = nullptr ) override;
	void rollback_state( int slot_id, backend::stream_t stream = nullptr ) override;
	void reset_state( int slot_id = 0 ) override;
	void set_spec_snapshot( bool on, backend::stream_t stream = nullptr ) override;
	void commit_spec_row( int slot_id, int row, backend::stream_t stream = nullptr ) override;
	bool has_spec_state() const override { return true; }
	// Prefix-cache snapshots of a slot: [GDP state | conv history] then, per attention layer, the KV rows [from, tokens) and the index-key rows
	size_t seq_state_bytes( int from, int tokens, bool with_taps ) const override;
	bool save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream = nullptr ) override;
	bool load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream = nullptr ) override;
	bool seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const override;
	bool load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream = nullptr ) override;

	// MTP head (speculator=mtp): mtp_linear( [ norm_e( embed( token ) ) | norm_h( hidden ) ] ), then one single-stream block (sparse MQA with its own indexer,
	// latent MoE) and mtp_norm, whose output is the next step's hidden and, through the shared head, the draft logits. hidden: the target's final normed
	// rows (the head's input), kept for every row of a forward while the head is on
	bool has_mtp() const override { return mtp_on_; }
	// Calibration (hessian_dir, route_dump): the forwards while the capture is on add their prefill rows to the projections' input Hessians
	void set_hessian_capture( bool on ) override { hess_.enable( on ); }

	// Images: the Pixtral tower on rank 0 (loads last, into what the arena has left); an image's span ([IMG] rows, [IMG_BREAK] / [IMG_END] rows)
	// overwrites its embedded rows on every rank. Image tokens keep their sequence positions (the attention has none, the GDP mixers no rotary)
	bool load_vision( const char* model_dir, backend::stream_t stream = nullptr ) override;
	const engine::loader::VisionParams* vision_params() const override { return vision_.loaded() ? &vision_.params() : nullptr; }
	bool encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream = nullptr ) override;
	bool inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream = nullptr ) override;
	bool image_mrope() const override { return false; }
	void mtp_step( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, bool logits_last, backend::stream_t stream = nullptr ) override;
	void mtp_save_hist( int src_row, int rows, int dst_row, backend::stream_t stream = nullptr ) override;

	pod::TensorView& logits() override { return logits_; }
	const pod::TensorView& logits() const override { return logits_; }
	const ModelMetadata& get_metadata() const override { return metadata_; }

private:
	void set_rows( int m );
	void alloc_hessians( pod::MemoryArena& arena, backend::stream_t stream );
	void route_dump( int layer, int m, backend::stream_t stream );   // the experts' input rows of a prefill chunk, their experts and weights
	struct MoeLayer {
		pod::MoELayerWeights* ex;
		std::string fpre;   // the tensors' prefix ("layers.<sublayer>", "mtp_layers.0")
	};
	bool load_experts( engine::loader::SafeTensorsRepo& repo, const char* model_dir, const std::vector<MoeLayer>& layers, backend::stream_t stream, size_t* bytes );
	void forward_body( int m, backend::stream_t stream );
	// One block over streams [m, ns, H] (the trunk's wide residual, or the MTP head's single stream); tag >= 0 names its trace records
	void block_forward( const NemoChonkBlock& b, float* streams, int ns, int m, int tag, backend::stream_t stream );
	void reduce( pod::TensorView& y, int m, backend::stream_t stream );
	// A write of the streams waits for the next read (one wide_site launch for both): defer() keeps it, site() runs it (rows upd_row0 .. of its
	// updates against streams, which the caller offsets) with the read(s)
	void defer( const engine::modules::NemoChonk::WideWrite& wr, const backend::half_t* upd, const backend::half_t* upd2 );
	void site( float* streams, int ns, int m, int upd_row0, const engine::modules::NemoChonk::WideRead& rd, const backend::half_t* w, backend::half_t* out,
		const engine::modules::NemoChonk::WideRead& rd2, const backend::half_t* w2, backend::half_t* out2, backend::stream_t stream );
	// out = x . w; a narrow (under 2048 columns) dense FP16 weight at up to 8 rows takes the split-k GEMV
	void linear( const pod::TensorView& x, const pod::LinearWeight& w, pod::TensorView& out, backend::stream_t stream );
	// Several projections of the same rows x [m, k]: up to 8 rows of dense FP16 weights in one launch (dflash_f16_rows), else a GEMV each
	void multi_linear( const backend::half_t* x, int m, int k, const pod::LinearWeight* const* w, backend::half_t* const* out, int count, backend::stream_t stream );
	void gdp_forward( const NemoChonkBlock& b, int m, backend::stream_t stream );      // xin_ -> this rank's partial update in y_
	void attn_forward( const NemoChonkBlock& b, int m, backend::stream_t stream );     // xin_ -> this rank's partial update in y_
	void indexer( const NemoChonkBlock& b, int m, backend::stream_t stream );          // xin_ -> the attention's selection (sel_idx_, sel_n_)
	void moe_routed( const NemoChonkBlock& b, int m, backend::half_t* lat, backend::stream_t stream );   // sc_ -> this rank's partial latent sum [m, latent]
	void head_forward( int m, backend::stream_t stream );
	size_t copy_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream );   // the snapshot's KV and index-key rows
	void trace_rows( int tag, const void* dev, bool f32, int cols, int m, backend::stream_t stream );

	NemoChonkConfig config_;
	ModelMetadata metadata_;
	std::vector<NemoChonkBlock> blocks_;
	int gdp_layers_ = 0, attn_layers_ = 0;
	engine::modules::NemoChonk::WideRead final_read_;
	engine::models::NemoChonkVisionTower vision_;
	// Calibration sites, a checkpoint sublayer each (an MoE's under its mixer's index, a dense FFN's under its own; the head at pattern.size()):
	// 0 the mixer's input, 1 the routed experts' input (the latent), 2 the router's and the latent down projection's input, 3 the FFN's first
	// projection's input, 4 the mixer's out projection's input (this rank's columns), 5 the FFN's second projection's input (this rank's
	// columns), 6 the indexer query projection's input, 7 the latent up projection's input (the whole normed latent)
	static constexpr int kHessStride = 8;
	engine::modules::HessianSet hess_;
	struct PendingWrite {
		engine::modules::NemoChonk::WideWrite wr;
		const backend::half_t* upd = nullptr;
		const backend::half_t* upd2 = nullptr;
	};
	PendingWrite pending_;
	pod::TensorView final_norm_;
	pod::LinearWeight lm_head_;

	int rank_ = 0;
	int tp_ = 1;
	pod::MemoryArena* arena_ = nullptr;
	engine::comm::CollectiveRing* ring_ = nullptr;
	bool weights_loaded_ = false;
	backend::stream_t side_stream_ = nullptr;

	// this rank's shares
	int gdp_heads_ = 0, gdp_ch_ = 0, gdp_v_ = 0;   // GDP heads, conv channels ([q | k | v] widths), value width
	int q_heads_ = 0;
	int expert_inter_ = 0;   // this rank's slice of every routed expert's intermediate width
	int experts_resident_ = 0;   // experts [0, this) of every MoE layer hold their codes in the arena, the others in host_arena_
	pod::MemoryArena host_arena_{};   // pinned, mapped: the cold experts' codes (expert_cache below 1)
	int sh_inter_ = 0, ffn_inter_ = 0;
	int lat_k_ = 0;          // this rank's columns of the latent (the up projection's input share)

	// recurrent state: GDP [slots, gdp layers, heads, dv, dk] fp32 and conv history [slots, gdp layers, channels, 3] fp32
	struct State {
		float* gdp = nullptr;
		float* conv = nullptr;
		size_t slot_gdp = 0, slot_conv = 0;
		float* gdp_snap = nullptr;     // per-row post-states of a speculative verify (kSnapRows rows)
		float* conv_snap = nullptr;
		int* d_snap_on = nullptr;
		float* gdp_ckpt = nullptr;     // checkpoint_state / rollback_state
		float* conv_ckpt = nullptr;
	} state_;
	engine::runtime::KVCachePool kv_pool_;
	backend::half_t* idx_keys_ = nullptr;   // [slots, attention layers, max_seq, idx_dim]
	size_t idx_slot_ = 0;
	float* idx_scores_ = nullptr;           // [kIdxRows, max_seq]
	int* sel_idx_ = nullptr;                // [R, idx_topk]
	int* sel_n_ = nullptr;                  // [R]

	pod::BatchRows* d_rows_ = nullptr;
	int* d_token_ids_ = nullptr;
	engine::core::GraphCache graphs_;
	int key_hint_ = 0;      // keys the forward's last row sees
	bool per_row_ = false;
	int lm_mode_ = 0;
	int last_rows_ = 0;

	pod::TensorView embed_table_;
	pod::TensorView embed_rows_;    // [R, H] fp16
	pod::TensorView streams_;       // [R, streams, H] fp32
	pod::TensorView xin_, sc_, fin_;   // [R, H] fp16: the mixer's, the shortcut's and the FFN's normed inputs
	pod::TensorView y_, y2_;        // fp16: the mixer's update [R, H] (then a shortcut MoE's latent [m, latent] right after the m rows), the FFN's
	pod::TensorView ffn_in_;        // [R, shared slice + latent / tp] fp16: the shared expert's activation beside this rank's normed latent columns
	pod::TensorView inter_;         // [R, max( shared, dense ) slice] fp16
	pod::TensorView qkv_, conv_out_, gout_;   // GDP
	float* g_ = nullptr;
	float* beta_ = nullptr;
	pod::TensorView q_, k_, v_, att_;   // attention
	pod::TensorView iq_, iq_in_, ik_, iw_;   // indexer
	pod::TensorView lat_in_, lat_out_, lat_n_;   // latent MoE
	float* logits_r_ = nullptr;                   // [R, E] fp32: the router's logits
	int* topk_idx_ = nullptr;
	backend::half_t* topk_w_ = nullptr;
	pod::MoEScratch moe_scratch_{};
	void* fp4_ws_ = nullptr;   // the MXFP4 experts' scratch

	pod::TensorView hfin_;          // [R, H] fp16: the final normed rows of the last forward (every row while the MTP head is on)

	// MTP head
	bool mtp_on_ = false;
	NemoChonkBlock mtp_block_;
	pod::LinearWeight mtp_we_, mtp_wh_;   // mtp_linear's embedding and hidden halves
	pod::TensorView mtp_norm_e_, mtp_norm_h_, mtp_norm_;
	pod::TensorView mtp_emb_, mtp_e_, mtp_h_, mtp_x_;   // [R, H] fp16
	float* mtp_stream_ = nullptr;      // [R, H] fp32: the head's residual
	backend::half_t* mtp_hist_ = nullptr;    // [slots * 2 * (kDraftM + 1), H] saved hidden rows
	backend::half_t* mtp_chain_ = nullptr;   // [kSnapRows, H] the previous step's output rows

	pod::TensorView logits_;
	int lm_shard_cols_ = 0, lm_shard_real_cols_ = 0;
	pod::TensorView full_logits_;
	void* full_logits_mem_ = nullptr;
	int full_logits_rows_ = 0;
	static constexpr int kTopkTile = 4096;
	int* d_argmax_idx_ = nullptr;
	float* d_argmax_val_ = nullptr;
	int* h_argmax_idx_ = nullptr;
	float* h_argmax_val_ = nullptr;
	float* samp_part_v_ = nullptr;
	int* samp_part_i_ = nullptr;
	int* samp_counters_ = nullptr;
	float* d_samp_vals_ = nullptr;
	int* d_samp_idx_ = nullptr;
};

} // namespace engine::models
