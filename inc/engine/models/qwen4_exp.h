#pragma once

#include "engine/config.h"
#include "engine/models/model.h"
#include "engine/models/steer_host.h"
#include "engine/models/keep_host.h"
#include "engine/models/sparse_head_host.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/core/comm.h"
#include "engine/modules/linear.h"
#include "engine/modules/moe.h"
#include "engine/modules/expert_tier.h"
#include "engine/runtime/cpu_expert_attach.h"
#include "engine/core/graph_cache.h"
#include "engine/loader/ngram_table.h"
#include "engine/loader/loop_adapter.h"
#include "engine/modules/loop.h"
#include "engine/modules/ple.h"
#include "engine/models/qwen3_vision.h"
#include "engine/runtime/kv_cache.h"
#include "engine/backend/types.h"
#include <vector>

namespace engine::models {

using engine::modules::LoopLora;

// Qwen3.8-Flash-Next (qwen4_exp), see docs/MODELS.md. Defaults are the shipped checkpoint's; load_weights checks them against config.json.
struct Qwen4ExpConfig {
	int num_layers = 48;
	int hidden_size = 2560;
	int vocab_size = 248320;
	int hc_mult = 4;              // residual streams
	int hc_rank = 320;            // low-rank gate of the gated residual

	// Full attention (every 4th layer, QSA indexer)
	int num_q_heads = 24;
	int num_kv_heads = 2;
	int head_dim = 256;
	int rot_dim = 64;
	int indexer_heads = 4;
	int indexer_head_dim = 128;
	int indexer_budget = 2048;
	int indexer_compress = 4;

	// Linear attention (GDN)
	int linear_num_k_heads = 16;
	int linear_num_v_heads = 48;
	int linear_head_dim = 128;
	int linear_channels = 10240;

	// MoE
	int num_experts = 512;
	int top_k = 10;
	int moe_intermediate = 640;
	int shared_intermediate = 640;

	// N-gram embedding (PLE) layer: inserted before decoder layer ple_layer
	int ple_layer = 1;
	int ple_embed_dim = 2560;

	int tap_layers[5] = { 5, 15, 25, 35, 45 };   // DFlash2 drafter taps (Flash-Next's drafter; set_draft_taps takes the drafter's target_layer_ids): the completed output of these layers, mean of the streams

	int max_seq = 32768;
	int max_slots = 2;
	float rms_norm_eps = 1e-6f;
	float rope_theta = 10000000.0f;
	// The MTP head's pre_fc_norm_hidden over each stream on its own (Flash-Next), or over a row's whole stream stack (Qwen4-35B-A3B, as the reference
	// implementations do for both): each model's head drafts more accepted tokens with its form
	bool mtp_stream_norm = true;

	int gdn_qk() const { return linear_num_k_heads * linear_head_dim; }   // q (and k) rows of the GDN input projection: 2048 on Flash-Next
	int gdn_v() const { return linear_num_v_heads * linear_head_dim; }    // v (and z) rows: 6144
	bool is_full_attention( int layer ) const { return ( layer + 1 ) % 4 == 0; }
};

struct Qwen4ExpGatedResidual {
	pod::TensorView norm;      // [hc_mult * hidden] fp16, +1 applied at use
	pod::TensorView down;      // [rank, hc_mult * hidden]
	pod::TensorView up;        // [hc_mult * hidden, rank]
	pod::TensorView inject;    // [hc_mult, hc_mult * hidden] (absent on the final mixer)
	// Tensor-core path (many rows): [down; inject; zero pad] as one dense fp16 weight (n = rank + 8) and the up matrix as a dense fp16 weight
	pod::LinearWeight down_lw, up_lw;
};

struct Qwen4ExpPLEWeights {
	pod::LinearWeight key_proj, value_proj;   // dense fp16
	pod::TensorView norm_key, norm_query, norm_conv, conv_w;
};

struct Qwen4ExpLayerWeights {
	bool is_full_attention = false;
	Qwen4ExpGatedResidual attn_hc;
	Qwen4ExpGatedResidual mlp_hc;

	// GDN
	pod::LinearWeight in_proj_qkv, in_proj_z, out_proj;
	pod::TensorView conv1d_w, A_log, dt_bias, in_proj_a, in_proj_b, linear_norm;

	// Full attention
	pod::LinearWeight q_proj, k_proj, v_proj, o_proj;
	pod::TensorView q_norm, k_norm;
	pod::LinearWeight idx_qk_proj;
	pod::TensorView idx_q_norm, idx_k_norm;

	// MoE: router, expert-parallel routed experts, shared expert + its gate
	pod::TensorView router;          // [hidden, experts] (the router kernel's layout)
	pod::TensorView router_rows;     // router_dump: [experts, hidden] (the checkpoint's)
	pod::MoELayerWeights experts;
	pod::LinearWeight shared_gate, shared_up, shared_down;
	pod::TensorView shared_expert_gate;
};

class Qwen4ExpPipeline : public ModelPipeline {
public:
	Qwen4ExpPipeline();
	~Qwen4ExpPipeline() override;

	using ModelPipeline::forward;

	void set_model_dir( const char* dir ) override;
	bool check_config( bool log ) override;
	bool init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) override;
	bool load_weights( const char* model_dir, backend::stream_t stream = nullptr ) override;

	void embed_tokens( const int* token_ids, int count, backend::stream_t stream = nullptr ) override;
	// Device ids (a speculation round's draft block): once the n-gram rows are gathered on the device (the table pinned)
	bool embeds_device_tokens() const override;
	void embed_tokens_device( const int* d_tokens, int src_dev, int count, backend::stream_t stream = nullptr ) override;
	void forward( const pod::BatchRows& rows, backend::stream_t stream = nullptr ) override;
	// Prefill window (prefill_window): consecutive chunks of one slot layer by layer, the routed experts of a layer once over all their rows
	int window_chunks() const override { return window_; }
	void forward_window( const int* tokens, const pod::BatchRows* chunks, int n, backend::stream_t stream = nullptr ) override;
	void window_select( int c ) override;
	void sample_tokens( int* out_preds, int count, backend::stream_t stream = nullptr ) override;
	bool sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream = nullptr ) override;
	bool topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream = nullptr ) override;
	bool lse_local( float* out, int count, backend::stream_t stream = nullptr ) override;
	const backend::half_t* shard_logits_ptr() const override { return logits_.ptr<const backend::half_t>(); }
	int shard_logits_cols() const override { return lm_shard_cols_; }
	const pod::TensorView& gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream ) override;

	void set_spec_snapshot( bool on, backend::stream_t stream = nullptr ) override;
	void commit_spec_row( int slot_id, int row, backend::stream_t stream = nullptr ) override;
	void commit_spec_rows( int slot_id, int first_row, int last_row, backend::stream_t stream = nullptr ) override;
	bool spec_commit_always() const override { return state_.gdn_journal != nullptr; }
	// MTP head (speculator=mtp): one full-attention block fed by the target's pre-collapse streams and the next token's embedding
	// Image input: the checkpoint's Qwen3-VL tower (rank 0); inject_embeddings overwrites the embedding rows of the image placeholder tokens
	bool inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream = nullptr ) override;
	bool load_vision( const char* model_dir, backend::stream_t stream = nullptr ) override;
	const engine::loader::VisionParams* vision_params() const override { return vision_.loaded() ? &vision_.params() : nullptr; }
	bool encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream = nullptr ) override;
	bool has_mtp() const override { return mtp_on_; }
	void set_hessian_capture( bool on ) override { hess_on_ = on; }
	// Runtime steering (option steer): the edits act on the mean of the residual streams and shift every stream by the change (ResidualSteer::apply_streams)
	ENGINE_STEER_HOOKS( steer_ )
	// Per-request expert pruning (option keep); with the expert tier, keep_select also makes the selected slots' experts resident
	ENGINE_KEEP_HOOKS( keep_ )
	void keep_select( int slot_id, backend::stream_t stream = nullptr ) override;
	// DFlash2 drafter (see DraftHooks): a tap ring per slot, filled by forward_body once a drafter is attached (set_snapshot_taps)
	const DraftHooks& draft_hooks() const override { return draft_hooks_; }
	void draft_head_topk( int rows, backend::stream_t stream = nullptr ) override;
	void set_snapshot_taps( bool on ) override { snap_taps_ = on; }
	bool read_taps( int slot_id, int first_pos, int count, backend::half_t* host_dst, backend::stream_t stream = nullptr ) override;
	bool expert_heat( std::vector<uint32_t>& out, int& layers, int& experts, bool reset = false ) override;
	bool rebalance_experts( backend::stream_t stream = nullptr ) override;
	void mtp_step( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, bool logits_last, backend::stream_t stream = nullptr ) override;
	bool mtp_chain( const pod::BatchRows* rows, const int* catch_tokens, int hist_row0, int steps, backend::stream_t stream = nullptr ) override;
	void mtp_chain_read( int* out, int steps, backend::stream_t stream = nullptr ) override;
	void mtp_body( int m, int hidden_mode, int hist_row0, const int* out_rows, int n_out, bool logits, backend::stream_t stream );
	void mtp_step_impl( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, const int* out_rows, int n_out, bool logits, backend::stream_t stream,
		const int* d_tokens = nullptr );
	void mtp_save_hist( int src_row, int rows, int dst_row, backend::stream_t stream = nullptr ) override;
	bool mtp_joint() const override { return true; }
	bool spec_joint_rows() const override { return true; }
	int verify_rows() const override { return verify_rows_; }
	void mtp_step_rows( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, const int* out_rows, int n_out, backend::stream_t stream = nullptr ) override;
	ENGINE_SPARSE_HEAD_HOOKS( sparse_, lm_head_, rank_ )
	void mtp_gather_hist( const int* src_rows, int count, backend::stream_t stream = nullptr ) override;
	void checkpoint_state( int slot_id, backend::stream_t stream = nullptr ) override;
	void rollback_state( int slot_id, backend::stream_t stream = nullptr ) override;
	void reset_state( int slot_id = 0 ) override;
	// Prefix-cache snapshots of a slot: [GDN state | conv history | n-gram conv ring | token context (3 ints) | option keep's route counts] then the KV rows
	// [from, tokens) of every attention layer
	size_t seq_state_bytes( int from, int tokens, bool with_taps ) const override;
	int seq_align() const override { return 4; }   // pooled index keys cover 4 tokens
	bool save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream = nullptr ) override;
	bool load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream = nullptr ) override;
	bool seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const override;
	bool load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream = nullptr ) override;

	pod::TensorView& logits() override { return logits_; }
	const pod::TensorView& logits() const override { return logits_; }
	const ModelMetadata& get_metadata() const override { return metadata_; }

private:
	void set_rows( int m );
	void forward_body( int m, backend::stream_t stream );
	// One sublayer site of a block: gated-residual mix, the sublayer, the cross-rank sum and the residual write. idx is the attention or linear layer
	// counter of the block; L (>= 0) names the trace tags
	// next_norm: the norm weight of the gated-residual site that follows (decode-sized rows with a ring: the all-reduce kernel then adds the sublayer
	// output to the streams and norms them for that site, which skips its own norm pass); null = the plain all-reduce and a deferred add
	void attn_site( const Qwen4ExpLayerWeights& lw, int idx, int L, int m, backend::stream_t stream, const backend::half_t* next_norm = nullptr );
	void mlp_site( const Qwen4ExpLayerWeights& lw, int L, int m, backend::stream_t stream, const backend::half_t* next_norm = nullptr );
	bool fuses_site( int m, const backend::half_t* next_norm ) const;

	// Looped core (loop_dir): layers core0 .. core1-1 run `passes` times. Pass 0 is the stock model; pass p >= 1 starts from the workspace entry of the anchor (the streams
	// before the core) and the previous pass's exit, applies each layer's cross-pass mixer, and runs the layer with the extra LoRAs on its own virtual KV / GDN state
	// (layer ids after the trunk's); the coda's first layers carry LoRAs whatever the pass count. See .agents/LOOPED_ADAPTERS.md.
	struct LoopLayer {   // one layer's extra LoRAs on the device (this rank's slices); a TensorView with data == nullptr: the layer's own weight
		LoopLora q, k, v, o, qkv, z, out, sh_gate, sh_up, sh_down;
		pod::TensorView in_a, in_b, router;   // the GDN gate projections and the router with the LoRA folded in
	};
	struct LoopMixer { const float *norm = nullptr, *a = nullptr, *b = nullptr; std::vector<const float*> gamma, opk; };
	struct LoopState {
		bool on = false;
		int passes = 2, core0 = 0, core1 = 0, nlin = 0, nattn = 0, lin_base = 0, attn_base = 0, rank = 0;
		float cd_omega = 0.0f;
		int cd_groups = 1;                // LoopCD's RMS spans a row: 1 (global) or hc (per stream)
		bool s_hat_rms = false, delta_rms = false;   // the adapter's s_hat_mode rms_match and delta_rms_match
		std::unique_ptr<engine::loop::Adapter> host;
		const float *norm_s = nullptr, *norm_a = nullptr, *ea = nullptr, *eb = nullptr;
		struct Gates { const float *gs = nullptr, *gm = nullptr; };
		std::vector<Gates> entry;
		std::vector<LoopMixer> mixer;     // by layer - core0
		std::vector<LoopLayer> core;      // [(p - 1) * (core1 - core0) + layer - core0]
		std::vector<LoopLayer> coda;      // by layer - core1, the adapted ones
		float *anchor = nullptr, *sprev = nullptr, *sfirst = nullptr, *scratch = nullptr, *lora_main = nullptr, *lora_side = nullptr;   // sfirst: pass 0's exit when LoopCD refers to it
	} loop_;
	const LoopLayer* lora_ = nullptr;   // the layer being run: its extra LoRAs (null: none)
	void loop_init( pod::MemoryArena& arena, int* extra_linear, int* extra_attn );
	void loop_upload( backend::stream_t stream );
	void core_passes( int m, backend::stream_t stream, int& linear_idx, int& attn_idx );
	void publish_taps( int L, int m, backend::stream_t stream, bool site_input = false );
	void publish_taps_window( int L, bool site_input, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream );
	void lora_site( const LoopLora& l, const void* x, void* y, int m, backend::stream_t stream, bool side );
	// shared_deferred: rank 0 adds gate * sh_out_ inside the fused all-reduce (moe_forward left only the gate in sh_gate_)
	void site_reduce( int m, const backend::half_t* next_norm, backend::stream_t stream, bool shared_deferred = false );
	// One sublayer's input: the gated-residual mix of the streams into mixed_ (and post_ when the site has an inject gate)
	void gr_mix( const Qwen4ExpGatedResidual& g, bool with_post, int m, backend::stream_t stream );
	void defer_apply();
	void flush_apply( int m, backend::stream_t stream );
	// After layer L: the steering edits of its range and the probe's capture of the stream mean (both read the finished streams)
	void steer_layer( int L, int m, backend::stream_t stream );
	SteerHost steer_;
	KeepHost keep_;
	pod::TensorView gr16_hi_, gr16_lo_, gr16_z_, gr16_thi_, gr16_tlo_, gr16_u_;   // operands / results of the tensor-core gated residual (prefill rows)
	bool normed_ready_ = false;    // gr_scratch_ already holds the next gr_mix's normed streams (the fused all-reduce wrote them)
	// hcx: site_reduce left this rank's partial in y_ for the next site's fused kernel (hcx_norm_ its norm; rank 0's shared addend with hcx_shared_)
	bool hcx_pending_ = false, hcx_shared_ = false;
	const backend::half_t* hcx_norm_ = nullptr;
	float* hcx_scratch_ = nullptr;
	unsigned long long* hcx_prof_ = nullptr;   // hcx_prof: per-site phase timestamps (32 a site), the latest forward's
	int hcx_site_ = 0, hcx_sites_ = 0;
	void hcx_resolve( backend::stream_t stream );   // a pending hcx site the unfused way (something reads the streams first)
	void hcx_prof_dump();                           // hcx_prof: the phase means, at destruction
	bool apply_pending_ = false;   // a gated add (post_, y_) waits to be folded into the next gr_mix
	bool row_own_ = false;         // this prefill forward: each rank mixes its own rows [own0_, own1_) of the gated residual (own_per_ rows a rank)
	int own_per_ = 0, own0_ = 0, own1_ = 0;
	// N-gram embedding layer: host gather of the rows for the forward (called from forward()), device gate / conv (from forward_body)
	void ple_prepare( const pod::BatchRows& rows, int m, backend::stream_t stream );
	void ple_decode( const pod::BatchRows& rows, int m, backend::half_t* dst );
	void ple_prepare_window( const int* tokens, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream );
	void ple_forward( int m, backend::stream_t stream );
	// Full-attention sublayer (the QSA layers): mixed_ in, the rank's partial o_proj result in y_
	void attention_forward( const Qwen4ExpLayerWeights& lw, int attn_idx, int m, backend::stream_t stream );
	void gdn_forward( const Qwen4ExpLayerWeights& lw, int linear_idx, int m, backend::stream_t stream );
	// MoE sublayer: mixed_ in, this rank's partial result (routed experts of the rank, plus the shared expert on rank 0) in y_
	// true: the shared expert ran as a route of the routed-expert kernels (moe_shared_routed), so the site adds no shared output
	bool moe_forward( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream, bool defer_shared = false );
	// Its parts: the router (topk_idx_ / topk_w_ from mixed_) and rank 0's shared expert (sh_out_, or with defer_shared only its gate in sh_gate_)
	void moe_route( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream, engine::modules::MoERouter::Dispatch* dispatch = nullptr );
	void shared_expert( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream, bool defer_shared );
	// The head's mixer and vocabulary shard over the finished streams (lm_mode_)
	void head_forward( int m, backend::stream_t stream, int out_row0 = 0 );
	int logit_rows_ = 0;   // rows of logits_ (glm_logit_rows for a scoring tool's prefill windows)
	// Row ownership of a prefill forward of m rows (row_own_, own_per_, own0_, own1_)
	void own_rows( int m );
	// Prefill window buffers: the window's streams, mixed rows, sublayer outputs, gates and routes (chunk c from row off[c])
	int window_ = 1;
	bool win_tiled_ = false;   // the window's NVFP4 experts run the tiled kernels (their buffers sized for the window)
	float* streams_base_ = nullptr;
	float* win_streams_ = nullptr;         // [window * R, hc, hidden]
	backend::half_t* win_mixed_ = nullptr;  // [window * R, hidden]
	backend::half_t* win_y_ = nullptr;      // [window * R, hidden]
	float* win_post_ = nullptr;             // [window][R, hc]
	int* win_topk_idx_ = nullptr;           // [window * R, top_k]
	backend::half_t* win_topk_w_ = nullptr;
	int win_rows_[16] = {}, win_off_[16] = {};   // the last window's chunk sizes and first rows (window_select)
	int window_chunk( const pod::BatchRows& rows, backend::stream_t stream );
	void gdn_window( const Qwen4ExpLayerWeights& lw, int linear_idx, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream );
	void attention_window( const Qwen4ExpLayerWeights& lw, int attn_idx, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream );
	int win_n_ = 0;
	// Debug trace (trace_layers): the first position of the forward, rows of streams or of an fp16 matrix
	size_t copy_kv_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream );   // returns the bytes moved
	void copy_pool_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream );
	void trace_route( int tag, int m, backend::stream_t stream );
	void dump_router( int m, backend::stream_t stream );
	void dump_route_rows( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream );
	void dump_router_logits( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream );
	void dump_qsa( int attn_idx, int m, backend::stream_t stream );
	// Debug (route_replay, qsa_replay): the next recorded selection of this layer replaces the one just computed
	void replay_routes( int m, backend::stream_t stream );
	void replay_qsa( int attn_idx, int m, backend::stream_t stream );
	int replay_next_[256] = {};   // per layer (routes) and 128 + attention layer (QSA): the next record
	void dump_train_input( int kind, const void* a, int m, int cols_a, const void* b, int cols_b, backend::stream_t stream );
	void trace_rows( int tag, const void* dev, bool streams, int m, backend::stream_t stream, int cols = 0 );
	// trace_device: the records copied into a device buffer as the forward runs, written out after its last layer
	struct TraceRec { int tag, rows, m; size_t off, row_bytes; bool f32; };
	void* trace_dev_ = nullptr;
	size_t trace_used_ = 0;
	std::vector<TraceRec> trace_recs_;
	// Calibration (hessian_dir): x^T x of a projection input, accumulated over prefill rows into site `site` of layer `layer`
	// (0 attention / GDN input, 1 MoE input, 2 o_proj / out_proj input (rank slice), 3 shared-expert down input, 4 lm_head input with layer 0)
	void hessian( int layer, int site, const void* x, int k, int m, backend::stream_t stream );
	void hessian_dump();
	struct HessianSite { float* h = nullptr; int k = 0; int64_t rows = 0; };
	std::vector<HessianSite> hess_;
	bool hess_on_ = true;   // calibration: the rows of the forwards that follow count (set_hessian_capture)
	int hess_layer_ = 0;
	DraftHooks draft_hooks_;
	DraftScratch draft_;               // drafter tap ring, head logits and candidate top-k scratch
	pod::TensorView tap_tmp_;            // [MAX_ROWS, hidden] mean of the residual streams at a tapped layer
	bool draft_taps_on_ = false;         // the tap ring exists (speculator is not the MTP head)
	bool snap_taps_ = false;             // a drafter is attached: forwards publish taps and snapshots carry the ring rows
	bool tap_site_mix_ = false;          // the drafter reads a layer boundary as the next layer's attention-site input (publish_taps)
	bool tap_pass0_ = true;              // a looped core's later passes publish no taps
	int verify_rows_ = pod::MAX_BATCH;   // spec_verify_rows: the rows the per-row GDN state snapshots hold
	bool per_row_ = false;               // the forward's rows are not one sequence (BatchRows::per_row): no single-sequence kernels above MAX_BATCH
	bool seq_rows( int m ) const { return m > pod::MAX_BATCH && !per_row_; }
	// With the fused hcx sites (row-invariant sums) the gated-residual mixes left outside them (a forward's first site, the final mixer, a
	// resolved site) take one kernel for every row count too, so a row's logits do not depend on the block it is verified in; without them
	// (tp other than 4) under exact_rows, where every mix takes that kernel (one row ~3% slower than the streaming kernel)
	bool exact_rows_ = false;
	bool gr_row_invariant() const { return hcx_scratch_ != nullptr || exact_rows_; }
	size_t tap_snapshot_bytes( int tokens ) const;
	engine::modules::ExpertTier tier_;   // expert_cache < 1: resident experts' codes in device slots, the rest in pinned host memory
	pod::MemoryArena host_arena_{};
	int tier_layers_ = 0;
	engine::cpu_moe::CpuExpertHandle cpu_;   // cpu_experts: cold experts computed on the host CPU

	Qwen4ExpConfig config_;
	ModelMetadata metadata_;
	int rank_ = 0;
	int tp_ = 1;
	pod::MemoryArena* arena_ = nullptr;
	engine::comm::CollectiveRing* ring_ = nullptr;
	bool weights_loaded_ = false;
	int key_hint_ = 0;

	// Per-rank head counts (tensor parallel over ranks)
	int lin_k_heads_ = 0;
	int lin_v_heads_ = 0;
	int lin_channels_ = 0;

	struct State {
		float* gdn_states = nullptr;    // [slots, linear layers, v heads, 128, 128] fp32
		float* conv_history = nullptr;  // [slots, linear layers, channels, 3] fp32
		float* gdn_snap = nullptr;      // per-row post-state snapshots for speculation (verify_rows_ rows), or
		unsigned char* gdn_journal = nullptr;   // with gdn_rows_fused: each row's GDN inputs, replayed at the commit ([linear layers][verify_rows_ rows])
		size_t journal_row_stride = 0;
		float* conv_snap = nullptr;
		int* d_snap_on = nullptr;
		float* gdn_checkpoint = nullptr;  // one-slot snapshot (checkpoint_state / rollback_state)
		float* conv_checkpoint = nullptr;
		size_t slot_gdn_floats = 0;
		size_t slot_conv_floats = 0;
	} state_;

	pod::BatchRows* d_rows_ = nullptr;
	engine::core::GraphCache graphs_;
	engine::core::GraphCache mtp_graphs_;         // the one-row draft-chain step of the MTP head (variant 1: the sparse head)
	engine::core::GraphCache mtp_catch_graphs_;   // the catch-up step over 1 to MAX_BATCH history rows (variant 1: the sparse head)
	int mtp_graph_cols_ = 0;                      // the sparse subset size the MTP graphs were captured with
	const pod::BatchRows* ple_rows_ = nullptr;   // prefill: rows whose n-gram embeddings are decoded at the PLE layer
	int* d_token_ids_ = nullptr;
	pod::TensorView embed_table_;
	pod::TensorView embed_rows_;      // [R, hidden] fp16
	pod::TensorView streams_;         // [R, hc, hidden] fp32
	pod::TensorView mixed_;           // [R, hidden] fp16: the sublayer input
	backend::half_t* router_logits_ = nullptr;   // router_dump: [R, experts] fp16
	pod::TensorView y_;               // [R, hidden] fp16: the sublayer output
	float* post_ = nullptr;           // [R, hc]
	float* gr_scratch_ = nullptr;
	// N-gram embedding (PLE) layer
	Qwen4ExpPLEWeights ple_;
	pod::TensorView ple_emb_, ple_key_, ple_value_;
	float* ple_gated_ = nullptr;              // [R, hc, hidden] fp32
	backend::half_t* ple_normed_ = nullptr;   // [R, hc * hidden]
	backend::half_t* ple_ring_ = nullptr;     // [slots, RING, hc * hidden]
	std::vector<int> host_tokens_;            // the ids of the last embed_tokens
	std::vector<std::vector<int>> hist_tok_;   // per slot: token at each position (the host lookup's n-grams)
	// The device lookup (CUDA, FP8 table pinned for the devices): from the forward after the one the pinned table was first seen in, on every rank,
	// every forward's rows are gathered on the device and its tokens kept in d_hist_ [slot, max_seq] (seeded from hist_tok_ at the switch)
	int* d_hist_ = nullptr;
	engine::modules::PLE::GatherTable ple_gt_{};
	bool ple_gt_ok_ = false;
	bool ple_seeded_ = false;   // d_hist_ holds the histories (the device lookup has started)
	long long fwd_seq_ = 0;     // forwards so far (every rank runs the same sequence)
	bool ple_device();          // this forward gathers the rows on the device (once per forward, at its start)
	// MoE buffers
	int* topk_idx_ = nullptr;                 // [R, top_k]
	backend::half_t* topk_w_ = nullptr;
	int* sh_route_idx_ = nullptr;             // moe_shared_routed: [MAX_BATCH, top_k + 1] routes, the last a row's shared expert
	backend::half_t* sh_route_w_ = nullptr;
	pod::MoEScratch moe_scratch_;
	backend::stream_t side_stream_ = nullptr;   // shared expert beside the fused MoE decode kernels; independent projections of the attention sublayers (CUDA)
	backend::stream_t side_stream2_ = nullptr;  // the QSA indexer chain
	pod::TensorView sh_gate_buf_, sh_up_buf_, sh_inter_buf_, sh_out_, sh_gate_;
	// Full-attention buffers (this rank: q_heads_ query heads over kv_heads_ KV heads: 1 with tp 2 or 4, 2 with tp 1)
	int q_heads_ = 0, kv_heads_ = 0;
	engine::runtime::KVCachePool kv_pool_;
	bool attn_tc_ = false;     // all rows of the forward share one slot
	bool qsa_wide_ = false;    // a decode-sized forward past qsa_wide tokens of context: its QSA selection spreads over blocks (a graph variant)
	pod::TensorView q_gate_buf_, q_buf_, gate_attn_buf_, k_buf_, v_buf_, attn_out_;
	// QSA indexer: raw-key ring and pooled-key plane per slot and attention layer, selection scratch
	backend::half_t* qsa_ring_ = nullptr;     // [slots, attention layers, RING, 128]
	backend::half_t* qsa_pool_ = nullptr;     // [slots, attention layers, max_seq / 4, 128]
	size_t qsa_ring_slot_ = 0, qsa_pool_slot_ = 0;
	int qsa_max_pools_ = 0;
	pod::TensorView qsa_qk_, qsa_q_;
	backend::half_t* qsa_scores_ = nullptr;   // [R, max_pools]
	int* qsa_idx_ = nullptr;                  // [R, DSA::KPAD]
	int* qsa_nkeys_ = nullptr;                // [R]
	int* qsa_wide_scratch_ = nullptr;         // DSA::select_wide scratch for MAX_BATCH rows
	// GDN buffers
	pod::TensorView qkv_buf_, conv_out_, z_buf_, gdn_out_, gdn_gate_, gdn_beta_;
	void* gdn_chunk_scratch_ = nullptr;   // GDN::recurrent_step_chunked scratch for prefill chunks
	int* gdn_counters_ = nullptr;         // GDN::rows_fused counters (gdn_rows_fused)

	Qwen4ExpGatedResidual final_mixer_;
	pod::LinearWeight lm_head_;
	pod::TensorView logits_;
	int lm_mode_ = 0;                 // BatchRows::LogitsMode of the forward in flight
	int last_rows_ = 0;
	pod::TensorView full_logits_;     // rank 0, allocated on the first gather_logits (the perplexity test; serving samples on the shards)
	void* full_logits_mem_ = nullptr;
	int full_logits_rows_ = 0;
	static constexpr int kTopkTile = 4096;
	int* d_argmax_idx_ = nullptr;
	static constexpr int kChainRowWidth = 128;   // FP16 slots of the chain's cross-rank argmax row (3 per rank; the all-reduce takes multiples of 128)
	int* chain_tok_ = nullptr;
	int* chain_out_ = nullptr;
	pod::TensorView chain_row_;
	float* d_argmax_val_ = nullptr;
	int* h_argmax_idx_ = nullptr;
	float* h_argmax_val_ = nullptr;
	float* samp_part_v_ = nullptr;
	int* samp_part_i_ = nullptr;
	int* samp_counters_ = nullptr;
	float* d_samp_vals_ = nullptr;
	int* d_samp_idx_ = nullptr;
	int lm_shard_real_cols_ = 0;
	int lm_shard_cols_ = 0;

	std::vector<Qwen4ExpLayerWeights> layers_;

	Qwen3VisionTower vision_;   // rank 0 only

	// The model directory is a modelopt NVFP4 checkpoint: its routed experts NVFP4, everything else BF16 (FP16 here unless nvfp4_dense
	// quantizes a group), the MTP head's experts FP8 (quantized to NVFP4 at load)
	bool nv_model_ = false;
	// expert_shard=1: the NVFP4 routed experts and the shared expert cut over the ranks (a 128-wide slice of every expert's intermediate width a
	// rank; MoELayerWeights::sliced), so the ranks run every route at a quarter of the bytes and finish together
	bool expert_shard_ = false;

	// MTP head
	bool mtp_on_ = false;
	int attn_layers_ = 0;               // full-attention layers including the MTP block's
	Qwen4ExpLayerWeights mtp_layer_;
	pod::TensorView mtp_pre_norm_hidden_, mtp_pre_norm_embedding_;
	pod::LinearWeight mtp_fc_hidden_, mtp_fc_embedding_;
	Qwen4ExpGatedResidual mtp_mixer_;
	pod::TensorView mtp_emb_, mtp_xe_, mtp_e2_, mtp_hn_, mtp_h2_;   // [R, H] x3, [R * hc, H] x2 (fp16)
	float* mtp_src_ = nullptr;          // [R, hc, H] staging of the hidden stacks of a step
	float* mtp_hist_ = nullptr;         // [2 * (kDraftM + 1), hc, H] saved stacks
	float* mtp_chain_ = nullptr;        // [kSnapRows, hc, H] the previous step's output stacks (the rows a step was asked for)
	SparseHeadHost sparse_;   // sparse drafter head (sparse_head option, MTP draft steps)
};

} // namespace engine::models
