#pragma once

#include "engine/loader/loop_adapter.h"
#include "engine/modules/loop.h"

#include "engine/config.h"
#include "engine/models/model.h"
#include "engine/spec/dfly2.h"
#include "engine/models/steer_host.h"
#include "engine/models/keep_host.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/core/comm.h"
#include "engine/core/graph_cache.h"
#include "engine/modules/linear.h"
#include "engine/modules/moe.h"
#include "engine/modules/dsv4.h"
#include "engine/modules/expert_tier.h"
#include "engine/modules/hessian.h"
#include "engine/models/deepseek_v41_vision.h"
#include "engine/backend/types.h"
#include <cstdint>
#include <map>
#include <memory>
#include <thread>
#include <vector>

namespace engine::loader { class SafeTensorsRepo; }

namespace engine::models {

// DeepSeek-V4.1-Flash (model_type deepseek_v41; reference: DeepSeek's inference/model.py, tests/tools/dsv41). 40 layers of sliding-window
// + compressed sparse attention and routed MoE (384 experts, 6 per token) on four hyper-connection streams, with Engram n-gram lookups
// at two layers. The EXL3 checkpoints quantize the attention, shared-expert, routed-expert and head linears per expert / tensor; the rest
// (norms, routers, compressors, indexers, Engram tables) are the official tensors.
struct DeepseekV41Config {
	int num_layers = 40;
	int hidden_size = 5120;
	int num_heads = 64;
	int q_lora_rank = 1280;
	int o_groups = 8;
	int o_lora_rank = 1024;
	int num_experts = 384;
	int top_k = 6;
	int intermediate_size = 2304;
	int vocab_size = 129280;
	float route_scale = 1.5f;
	float swiglu_limit = 10.0f;
	float norm_eps = 1e-20f;
	float hc_eps = 1e-6f;
	int hc_sinkhorn_iters = 20;
	float rope_theta = 10000.0f;
	float compress_rope_theta = 160000.0f;
	int rope_original_len = 65536;
	float rope_factor = 16.0f;
	float beta_fast = 32.0f;
	float beta_slow = 1.0f;
	std::vector<int> compress_ratios;     // per layer: 0 window only, r > 0 compressed attention at ratio r
	std::vector<int> kv_sources;          // layers that compress KV (and own the index keys)
	std::vector<int> index_sources;       // layers that run an indexer
	int candidate_source = 20;
	int candidate_blocks = 2048;
	int candidate_block = 8;
	std::vector<int> engram_layers;
	int engram_heads = 8;
	int engram_head_dim = 256;
	int engram_ngram = 4;
	int max_seq = 16384;
	int max_slots = 1;
	int tp_size = 4;
	int eos_id = 1;
};

// One range of routed experts of a layer that share a bit width: engine ids [first, first + count), this rank's
struct DeepseekV41ExpertGroup {
	int bits = 0;
	int first = 0;
	int count = 0;
	int spans = 0;                   // expert_shard: the width of this rank's slice of these experts, in 128-wide spans
	std::unique_ptr<pod::MoELayerWeights> mw;
	std::vector<char> resident;      // [count] 1 when the expert's codes are in device memory, 0 in pinned host memory
	std::vector<uint64_t> score;     // [count] decayed route counts (the swap decisions)
};

using engine::modules::LoopLora;
struct LoopLayerLora {
	LoopLora wq_a, wkv, wq_b, wo_b, w1, w3, w2;
	std::vector<LoopLora> wo_a;   // this rank's output groups
};

struct DeepseekV41LayerWeights {
	int ratio = 0;            // compress ratio
	int kv_src = -1;          // index into the compressed caches (the source layer this one reads), -1 without compression
	int idx_src = -1;         // the index-source layer whose selection this one uses
	bool is_kv_source = false, is_index_source = false;
	int sh_col0 = 0;          // the first shared-expert column of this rank's slice (sh_cols wide)
	int engram = -1;          // engram slot (0, 1) or -1
	bool gguf_experts = false;   // the routed experts are GGUF blocks (a GGUF conversion): their router weights carry the 1 / kOutScale the trellis downs hold
	bool fp4_experts = false;    // the routed experts are the original checkpoint's MXFP4 weights (FP4MoE), their router weights carrying 1 / kOutScale as GGUF's
	int tier_layer = -1;         // the layer's place in the expert tier (MXFP4 experts that do not all fit the arena), -1 without one
	pod::TensorView attn_norm, ffn_norm, q_norm, kv_norm, sink;
	pod::LinearWeight wq_a, wq_b, wkv, wo_b;
	std::vector<pod::LinearWeight> wo_a;          // this rank's groups
	// compressor / index keys (kv sources), indexer (index sources)
	pod::LinearWeight c_wkv, c_wgate, idx_wk, idx_wq_b, idx_wproj;
	pod::TensorView c_norm, idx_knorm;
	// routing (checkpoint expert ids -> engine ids through perm) and experts
	pod::TensorView router_w_t, router_bias, router_bias_vl;   // bias_vl: the router bias of image tokens
	int* perm = nullptr;
	std::vector<DeepseekV41ExpertGroup> groups;
	// Mixed-width packs: every expert of the rank in one table (widths per expert), so a layer is one MoE launch instead of one per width signature;
	// the groups keep the storage (swaps, heat slices)
	std::unique_ptr<pod::MoELayerWeights> merged;
	pod::LinearWeight sh_gate, sh_up, sh_down;     // the shared expert: 1/tp of its width on every rank (shared_slice), else all of it on rank 0
	int sh_cols = 0;                               // its intermediate columns here (0: none on this rank)
	// engram
	pod::LinearWeight e_wkv;
	pod::TensorView e_w;                           // q_weight * k_weight [4, hidden] FP32
	// hyper-connections
	pod::TensorView hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn, hc_ffn_base, hc_ffn_scale;
};

class DeepseekV41Pipeline : public ModelPipeline {
public:
	DeepseekV41Pipeline();
	~DeepseekV41Pipeline() override;

	using ModelPipeline::forward;

	bool check_config( bool log ) override { return read_config( checkpoint_dir_.c_str(), log ); }
	bool init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) override;
	bool load_weights( const char* model_dir, backend::stream_t stream = nullptr ) override;
	void embed_tokens( const int* token_ids, int count, backend::stream_t stream = nullptr ) override;
	void forward( const pod::BatchRows& rows, backend::stream_t stream = nullptr ) override;
	// Prefill chunks layer by layer (prefill_window): the routed experts of a layer run once over the rows of all the window's chunks, so the
	// cold experts' codes cross the PCIe link once per window instead of once per 512-row chunk
	int window_chunks() const override { return window_; }
	void forward_window( const int* tokens, const pod::BatchRows* chunks, int n, backend::stream_t stream = nullptr ) override;
	// The Engram rows of the next window are requested from the table files while this one runs (the lookups' pages are the NVMe reads of a prefill)
	void set_prefetch_hint( const int* tokens, int count, int slot, int pos0 ) override { hint_tokens_ = tokens; hint_count_ = count; hint_slot_ = slot; hint_pos0_ = pos0; }
	void set_prefill_end( int end ) override { prefill_end_ = end; }
	void set_hessian_capture( bool on ) override { hess_.enable( on ); }
	void sample_tokens( int* out_preds, int count, backend::stream_t stream = nullptr ) override;
	bool sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream = nullptr ) override;
	bool topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream = nullptr ) override;
	bool lse_local( float* out, int count, backend::stream_t stream = nullptr ) override;
	const backend::half_t* shard_logits_ptr() const override { return logits_.ptr<const backend::half_t>(); }
	int shard_logits_cols() const override { return lm_shard_cols_; }
	const pod::TensorView& gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream = nullptr ) override;

	// Every cache is indexed by position, so a rewind needs no copy
	void checkpoint_state( int slot_id, backend::stream_t stream = nullptr ) override { (void) slot_id; (void) stream; }
	void rollback_state( int slot_id, backend::stream_t stream = nullptr ) override { (void) slot_id; (void) stream; }
	void reset_state( int slot_id = 0 ) override;   // (option keep: the slot's route counts and set)
	// Prefix-cache snapshots: positions [from, tokens) store their compressed KV and index-key entries and their Engram ids; the state at `tokens`
	// is the last WINDOW rows of every layer's window ring. Positions are even, so no 2:1 compression group is ever half filled at a boundary
	int seq_align() const override { return 2; }
	bool free_rollback() const override { return true; }
	// Images: the tower sits on rank 0 (its arena share comes out of that rank's resident experts); the cluster overwrites the embedded rows of an
	// image's token span with encode_image's rows (inject_embeddings), which then route with bias_vl and stay out of the Engram n-grams
	bool load_vision( const char* model_dir, backend::stream_t stream = nullptr ) override;
	const engine::loader::VisionParams* vision_params() const override { return vision_.loaded() ? &vision_.params() : nullptr; }
	bool encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream = nullptr ) override;
	bool inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream = nullptr ) override;
	// DSpark block drafter (speculator=dspark, draft_model_dir = the directory quantize_dspark.py wrote): three blocks of window attention and a
	// 128-expert MoE on the same hyper-connection streams, entered through main_proj from the trunk's stream means at layers 37 / 38 / 39. The
	// main-KV rows of the window live in three extra layers of the window ring; see ModelPipeline::dspark_forward
	void defer_experts( bool on ) override { defer_experts_ = on; }
	bool load_experts( backend::stream_t stream = nullptr ) override;
	bool load_dspark( const char* dir, backend::stream_t stream = nullptr ) override;
	bool has_dspark() const override { return ds_.loaded; }
	int dspark_block() const override { return ds_.block; }
	// Runtime steering (option steer): the edits act on the mean of the four residual streams after each layer's FFN update and shift every stream
	// by the change (ResidualSteer::apply_streams); the DSpark drafter's forward is not steered
	ENGINE_STEER_HOOKS( steer_ )
	bool load_dfly2( const char* dir, backend::stream_t stream = nullptr ) override;
	int dfly2_block() const override { return df_.cfg.block_size; }
	void dfly2_backbone( int slot, int pos, int anchor, backend::stream_t stream = nullptr ) override;
	void dfly2_step( int slot, int pos, int s, int prev_token, int* tok, float* val, float* part, backend::stream_t stream = nullptr ) override;
	void dspark_forward( int slot, int pos, int from, int win_start, int anchor, backend::stream_t stream = nullptr ) override;
	void dspark_chain( const backend::half_t* const* peer_shards, int peer_cols, int anchor, int* drafts, float* conf, backend::stream_t stream = nullptr ) override;
	size_t seq_state_bytes( int from, int tokens, bool with_taps ) const override;
	bool save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream = nullptr ) override;
	bool load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream = nullptr ) override;
	bool seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const override;
	bool load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream = nullptr ) override;
	// Shared token pool (option kv_pool): the compressed KV and index keys of every slot come out of one pool of pages, in tokens
	bool reserve_tokens( int slot_id, int tokens ) override;
	void release_tokens( int slot_id ) override;
	int pool_tokens() const override { return kv_pool_tokens_; }
	int free_pool_tokens() const override { return static_cast<int>( kv_free_.size() ) << kKvPageShift; }

	pod::TensorView& logits() override { return logits_; }
	const pod::TensorView& logits() const override { return logits_; }
	const ModelMetadata& get_metadata() const override { return metadata_; }
	// route counts of this rank's experts per layer, in engine order; the totals (checkpoint ids) go to expert_heat_file at exit
	bool expert_heat( std::vector<uint32_t>& out, int& layers, int& experts, bool reset = false ) override;
	// Folds the routes since the last pass into per-expert scores and exchanges the hottest cold experts with the coldest resident ones of the same
	// bit width (same code size: the bytes trade places, no allocation moves)
	bool rebalance_experts( backend::stream_t stream = nullptr ) override;
	// Per-request expert pruning (option keep); with the expert tier, keep_select also makes the selected slots' experts resident
	ENGINE_KEEP_HOOKS( keep_ )
	void keep_select( int slot_id, backend::stream_t stream = nullptr ) override;

private:
	static int lm_shard_spans( int vocab, int tp, int rank ) { return vocab / 128 / tp + ( rank < vocab / 128 % tp ? 1 : 0 ); }
	static int lm_shard_offset( int vocab, int tp, int rank ) { return 128 * ( rank * ( vocab / 128 / tp ) + MIN( rank, vocab / 128 % tp ) ); }
	static constexpr int kTopkTile = 4096;
	static constexpr float kOutScale = 8.0f;   // sublayer outputs are stored divided by this (the BOS row's massive activation exceeds FP16)

	bool read_config( const char* model_dir, bool log );
	bool load_engram( const char* model_dir );
	// moves the snapshot rows of [from, tokens) of a slot between the caches and host memory (layout: see seq_state_bytes)
	void copy_seq_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream );
	// phases: 1 = hashes and the page requests, 2 = gather and dequantize (and upload); a window requests the pages of all its chunks first
	void engram_prepare( const pod::BatchRows& rows, backend::stream_t stream, int chunk = 0, bool upload = true, int phases = 3 );
	void set_rows( int m );
	void alloc_window( pod::MemoryArena& arena, int n, bool quiet = false );
	// e_kv_ = the Engram projection of the layer's rows (a rank's columns of it gathered over the ranks when e_split_)
	void engram_project( const DeepseekV41LayerWeights& lw, int m, backend::stream_t stream );
	void forward_body( int m, backend::stream_t stream );
	void attention( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream );
	void ffn( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream );
	void ffn_front( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream, int experts = 0, int top_k = 0 );     // mHC collapse, norm, router (the drafter's has fewer experts)
	void dspark_ingest( int slot, int from, int to, backend::stream_t stream );
	void engram_hash( const int64_t* toks, int64_t* out ) const;
	void engram_hint( int slot, int pos, int token );                                  // a drafted token's table pages requested ahead of the verify forward (the history entry is the one that forward writes anyway)                       // the table rows of one position: out [layers][(ngram - 1) * heads]
	void engram_stage_start( const pod::BatchRows* chunks, int n );                    // rank 0: reads the window's table rows (and the next window's, from the hint) into shared staging
	void copy_taps( int slot_id, int tokens, char* host, bool to_host, backend::stream_t stream );
	void embed_raw( const int* token_ids, int count, backend::stream_t stream );
	void ffn_experts( DeepseekV41LayerWeights& lw, int rows, backend::stream_t stream ); // the routed experts over norm_x_ rows
	void ffn_back( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream );      // shared expert, added to the routed experts' output
	void shared_expert( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ); // the rank's slice of the shared expert into sh_out_
	bool moe_fused( const DeepseekV41LayerWeights& lw, int m ) const;                  // the routed experts run the fused decode kernels (no trellis workspace)
	void forward_head( int m, backend::stream_t stream, int row0 = 0 );   // row0: the first row of the logits it writes (window scoring passes)
	// After layer L's FFN update: the steering edits of its range and the probe's capture of the stream mean; the penalty on this rank's logit rows
	void steer_layer( int L, int m, backend::stream_t stream );
	void steer_penalize( pod::TensorView& logits, int row0, int n, backend::stream_t stream );
	SteerHost steer_;
	void trace( int tag, int m, backend::stream_t stream );
	void trace_tensor( int tag, const pod::TensorView& t, int m, int cols, backend::stream_t stream );   // debug: <trace_layers>.t
	// all-reduce + mHC post-step; with `next` (the sublayer whose hc_input follows) also that sublayer's mixes and input in the same kernel when the
	// shape allows (CollectiveRing::all_reduce_hc_lagged_norm); the hc_input that follows then returns at once (its caller still flips pre_cur_)
	struct HcNext { const pod::TensorView* fn; const pod::TensorView* base; const pod::TensorView* scale; const pod::TensorView* norm; };
	void reduce_update( pod::TensorView& y, int m, backend::stream_t stream, int trace_tag = -1, const HcNext* next = nullptr );
	bool hc_input_done_ = false;   // the next hc_input ran inside reduce_update's kernel
	void hc_input( const pod::TensorView& fn, const pod::TensorView& base, const pod::TensorView& scale, pod::TensorView& pre_view, const pod::TensorView& norm, float eps,
		int m, backend::stream_t stream );   // mHC mixes + the lagged-pre input norm

	DeepseekV41Config config_;
	ModelMetadata metadata_;
	int rank_ = 0;
	int lh_ = 16;               // attention heads of this rank
	int gl_ = 2;                // wo_a groups of this rank
	pod::MemoryArena* arena_ = nullptr;
	pod::MemoryArena host_arena_{};   // pinned cold experts
	// MXFP4 experts that do not all fit the arena (the original checkpoint, ~290 GB of codes): whole experts dealt to the ranks, their codes in the
	// tier's device slots and pinned host memory, or with expert_stream read from the checkpoint before each layer's MoE (the scales stay on the device)
	engine::modules::ExpertTier tier_;
	engine::models::KeepHost keep_;
	engine::comm::CollectiveRing* ring_ = nullptr;
	backend::stream_t side_stream_ = nullptr;   // decode rows: the shared expert beside the routed experts (side_streams)
	engine::core::GraphCache graphs_;
	bool weights_loaded_ = false;
	std::unique_ptr<engine::loader::SafeTensorsRepo> repo_;   // kept open: the Engram tables are read through its mappings
	int lm_mode_ = pod::BatchRows::LOGITS_ALL;
	int last_rows_ = 0;
	int key_hint_ = 0;

	std::vector<DeepseekV41LayerWeights> layers_;
	// Calibration (hessian_dir): the projection inputs' x^T x over prefill rows (sites in alloc_hessians); route_dump: the router's input rows and choices
	engine::modules::HessianSet hess_;
	static constexpr int kHessStride = 14;   // per layer: 0 attention input, 1 FFN input, 2 wo_b input, 3 shared w2 input, 4 wq_b input, 5 engram.wkv input, 6 + g wo_a group g input
	void alloc_hessians( pod::MemoryArena& arena, backend::stream_t stream );
	void route_dump( int layer, int m, backend::stream_t stream );
	void index_dump( int layer, int m, backend::stream_t stream );
	pod::TensorView embed_table_;          // host BF16, rank 0
	pod::TensorView final_norm_;
	pod::LinearWeight lm_head_;
	float* rope_plain_ = nullptr;          // [max_seq][32][2]: layers without compression
	float* rope_comp_ = nullptr;           // compressing layers (YaRN)

	// caches
	uint8_t* win_ring_ = nullptr;  size_t win_slot_stride_ = 0;   // cache rows as DSV4 packs them; strides in bytes
	std::vector<uint8_t*> comp_kv_;  std::vector<size_t> comp_slot_stride_;
	std::vector<uint8_t*> idx_k_;    std::vector<size_t> idx_slot_stride_;
	std::vector<float*> cring_kv_, cring_sc_; size_t cring_slot_stride_ = 0;
	std::vector<int> src_cap_;             // compressed entries per slot of each source
	// the shared pool: pages of 2^kKvPageShift tokens (a layer of ratio r holds 2^kKvPageShift / r entries a page); a slot's logical page p is the physical
	// page kv_table_[slot * kv_pages_per_slot_ + p]
	static constexpr int kKvPageShift = 9;
	int kv_pool_tokens_ = 0, kv_pages_per_slot_ = 0;
	std::vector<int> kv_table_, kv_slot_pages_, kv_free_;
	int* d_kv_table_ = nullptr;
	bool kv_dirty_ = false;
	std::vector<int> src_shift_;           // log2 of the entries a page holds, per source
	engine::modules::DSPool comp_pool_of( size_t i ) const;
	engine::modules::DSPool idx_pool_of( size_t i ) const;
	void kv_prepare( const pod::BatchRows& rows, backend::stream_t stream );
	template <typename F> void for_pool_runs( size_t src, int slot_id, size_t e0, size_t n, F&& fn ) const;   // [e0, e0 + n) of a source's entries as (first entry, count, pool entry) runs

	// per-forward buffers [MAX_ROWS, ...]
	pod::BatchRows* d_rows_ = nullptr;
	int* d_token_ids_ = nullptr;
	pod::TensorView embed_rows_, streams_, norm_x_, collapsed_, attn_out_, moe_out_, moe_tmp_, sh_out_;
	pod::TensorView mhc_inv_rms_, mhc_mix_, mhc_post_, mhc_comb_;
	float* pre_[2] = {};
	int pre_cur_ = 0;
	pod::TensorView qr_, qr_n_, q_, kv_, kv_n_, ckv_, csc_, latent_, kraw_, qi_, wi_, o_g_, woa_out_, woa_cat_;
	pod::TensorView sh_g_, sh_u_, sh_i_;
	float* idx_scores_ = nullptr;
	uint8_t* idx_cand_ = nullptr;
	int* idx_sel_ = nullptr;
	int* idx_nsel_ = nullptr;
	int* d_topk_idx_ = nullptr;
	backend::half_t* d_topk_w_ = nullptr;
	float* route_scratch_ = nullptr;
	float* attend_ws_ = nullptr;   // split-KV partials of the decode attention
	// Window prefill: what a chunk keeps from layer to layer (its residual streams, lagged pre-mix, mHC post / comb of the FFN in flight, the
	// indexer's selection and candidate blocks) lives in a per-chunk set; the window's normed FFN input, router results and routed output are
	// one block of rows
	struct WinChunk {
		void* streams = nullptr;
		float* pre[2] = {};
		int pre_cur = 0;
		float* post = nullptr;
		float* comb = nullptr;
		int* sel = nullptr;
		int* nsel = nullptr;
		uint8_t* cand = nullptr;
	};
	// DSpark drafter
	struct DSparkState {
		bool enabled = false;                    // buffers allocated (speculator=dspark)
		bool loaded = false;
		int block = 5, noise = 128799, tap0 = 37, taps = 3, experts = 128, top_k = 3, blocks = 3, markov_rank = 256;
		std::vector<DeepseekV41LayerWeights> layers;
		pod::LinearWeight main_proj;
		pod::TensorView main_norm, final_norm;
		std::unique_ptr<engine::loader::SafeTensorsRepo> repo;
		pod::TensorView markov_embed;            // rank 0: device BF16 [vocab, markov_rank]
		pod::LinearWeight markov_head;           // rank 0: [markov_rank -> vocab]
		std::vector<float> conf_w;               // rank 0: confidence head over [hidden | markov_rank]
		backend::half_t* tap_ring = nullptr;     // [slot][WINDOW][taps][hidden]
		size_t tap_stride = 0;
		uint8_t* blk_ring = nullptr;             // scratch window ring for the block's own keys
		pod::BatchRows* d_ing_rows = nullptr;
		pod::BatchRows* d_blk_rows = nullptr;
		pod::TensorView taps_in, mx_pre, mx, dkv, dkvn;   // [WINDOW rows, ...]
		int* d_chain = nullptr;                  // rank 0: [8] token ids of the chain
		pod::TensorView memb, bias;              // rank 0: [8, markov_rank], [1, vocab]
	} ds_;
	// DFly2 drafter (speculator=dfly2, draft_model_dir = AngelSlim's DS-V4.1-Flash-DFly2-B6)
	struct DFlyState {
		bool enabled = false, loaded = false;
		engine::spec::DFly2Config cfg;
		std::vector<DeepseekV41LayerWeights> layers;            // the 3 draft layers (attention over a paired target layer, 128 MXFP4 experts)
		std::unique_ptr<engine::loader::SafeTensorsRepo> repo;
		pod::LinearWeight eh_proj;
		pod::TensorView enorm, hnorm, fgate, final_norm;
		// hidden correction
		pod::TensorView hidden_norm, embed_norm, q_norm, kv_norm, attn_sink, block_sink, rel_bias, gate_bias;   // sinks / biases: this rank's heads (FP32)
		pod::LinearWeight gate_proj, up_proj, down_proj, q_in, wq_b, kv_in, block_gate, wo_b;
		std::vector<pod::LinearWeight> wo_a;
		// the target's per-position state (ring of WINDOW positions a slot)
		backend::half_t* hid_ring = nullptr;                     // [slot][WINDOW][hidden]: the final-norm hidden of the row
		int* sel_ring[3] = {};                                   // [slot][WINDOW][TOPK]: a paired layer's selection of the row
		int* nsel_ring[3] = {};                                  // [slot][WINDOW]
		uint8_t* blk_ring = nullptr;                             // the backbone's block keys, then (cblk_ring) the correction's
		uint8_t* cblk_ring = nullptr;
		pod::BatchRows* d_blk_rows = nullptr;
		pod::BatchRows* d_row = nullptr;
		pod::TensorView hid, a_emb, prev_emb, comb, cn, cg, cu, ci, cdelta, cq, cq_n, cqb, cctx, cblk, cgate, ckv, ckvn, lat, h_out;
		int* d_tok = nullptr;
		float* ws = nullptr;                                     // split-KV partials of dfly_attend
		static constexpr int kSplits = 8;
		float* hess[3] = {};                                     // rank 0 with dfly2_hessian_dir: each draft layer's FFN input x^T x
		int64_t hess_rows = 0;
	} df_;
	void dfly_capture( int layer, int rows, backend::stream_t stream );   // calibration of the drafter's experts (dfly2_hessian_dir, route_dump)
	void dfly_hessian_dump();
	double dec_eg_ms_ = 0, dec_launch_ms_ = 0;   // spec_profile: host time of the decode forwards' Engram lookups and of the rest up to the graph launch returning
	long dec_calls_ = 0;
	static constexpr float kTapScale = 1.0f / 16.0f;   // taps are stored scaled (the stream means pass FP16 at the BOS row); main_norm removes the scale
	// Prefill truncation (prefill_truncate): layers from trunc_layer_ (the first that reads the shared compressed KV) run only the rows at
	// positions >= prefill_end_ - trunc_keep_; the earlier rows get that layer's KV-source writes and window entries (attention_kv)
	int prefill_end_ = -1;
	int trunc_layer_ = -1, trunc_keep_ = 0;
	int win_floor_ = 0;                    // attend's window floor for the layers after trunc_layer_ in a truncated pass

	// Looped core (loop_dir): layers core0 .. core1-1 run `passes` times. Pass 0 is the stock model; pass p >= 1 starts from the workspace entry of the anchor
	// (the streams after layer core0-1) and the previous pass's exit, runs the layers with the core LoRAs and its own window rows (virtual layer ids after the trunk's
	// and the drafter's), and the coda runs with its LoRAs when passes > 1. The anchor's lagged pre-mix enters every pass.
	struct LoopState {
		bool on = false;
		int passes = 2, core0 = 0, core1 = 0, win0 = 0;
		float cd_omega = 0.0f;
		std::unique_ptr<engine::loop::Adapter> host;
		struct Entry { const float *a = nullptr, *b = nullptr, *gs = nullptr, *gm = nullptr; };
		std::vector<Entry> entry;               // passes 1 ..
		int entry_rank = 0;
		std::vector<LoopLayerLora> core, coda;  // by layer - core0, layer - core1
		float *anchor = nullptr, *sprev = nullptr, *anchor_pre = nullptr, *entry_scratch = nullptr, *lora_scratch = nullptr;
	} loop_;
	const LoopLayerLora* lora_ = nullptr;  // the layer being run: its extra LoRAs (null: none)
	int win_layer_ = -1;                   // the window-ring layer id of the layer being run (-1: its own)
	// A snapshot carries the window rows of the trunk's layers and of a looped core's extra passes (their ring ids follow the drafter's)
	int snap_win_layers() const { return config_.num_layers + ( loop_.on ? ( loop_.passes - 1 ) * ( loop_.core1 - loop_.core0 ) : 0 ); }
	int snap_win_id( int i ) const { return i < config_.num_layers ? i : loop_.win0 + ( i - config_.num_layers ); }
	void loop_init( pod::MemoryArena& arena );
	void loop_upload( backend::stream_t stream );
	void core_passes( int m, backend::stream_t stream );
	void lora_site( const LoopLora& l, const pod::TensorView& x, pod::TensorView y, int m, backend::stream_t stream );
	size_t cand_row_bytes_ = 0;            // idx_cand_ bytes per row
	int trunc_from( const pod::BatchRows& rows ) const;              // the first row of a prefill chunk that runs the later layers (count: none)
	void shift_rows( int k );                                        // the per-row state pointers by k rows (negative: back)
	void attention_kv( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream );
	pod::BatchRows sub_rows_{};
	const pod::BatchRows* cur_rows_ = nullptr;   // forward's rows while forward_body runs
	int trunc_k0_ = 0;                           // forward's first kept row (0: no truncation)
	void upload_sub_rows( const pod::BatchRows& rows, int a, int b, backend::stream_t stream );
	const int* hint_tokens_ = nullptr;     // set_prefetch_hint
	int hint_count_ = 0, hint_slot_ = 0, hint_pos0_ = 0;
	bool defer_experts_ = false;   // load_weights stops before the routed experts; load_experts places them (after the drafter)
	std::string model_dir_;
	size_t dense_bytes_ = 0;
	int tap_floor_ = 0;
	int win_layers_ = 0;
	int window_ = 1;
	bool auto_window_ = false;             // prefill_window -1: window_ is sized in load_experts from what the arena has left
	size_t win_two_bytes_ = 0, win_chunk_bytes_ = 0;   // a window of two chunks, and each further chunk
	std::vector<WinChunk> win_;
	pod::TensorView win_norm_, win_moe_out_, win_moe_tmp_;
	int* win_topk_idx_ = nullptr;
	backend::half_t* win_topk_w_ = nullptr;
	pod::MoEScratch moe_scratch_;
	int max_group_ = 1;
	DeepseekV41VisionTower vision_;
	size_t vision_reserve_ = 0;            // arena bytes the tower will need (rank 0), kept out of the resident share
	std::vector<char> img_rows_;           // rows of the current forward that hold image tokens
	uint8_t* d_img_flag_ = nullptr;        // the same on the device, read by the router
	bool img_flag_dirty_ = false;          // the device flags hold ones that have not been cleared yet
	void sync_image_flags( backend::stream_t stream );
	bool expert_tp_ = false;               // every rank holds a slice of every expert (expert_shard) instead of whole experts
	bool shard_auto_ = false;              // expert_shard -1: expert_tp_ follows the experts' format (GGUF: sharded), set in load_weights
	// expert_shard: the intermediate width is 18 spans of 128; rank r of tp takes 18 / tp of them plus one of the 18 % tp extra, and which ranks get
	// the extra rotates with the expert so every rank carries the same share of the bytes and of the work
	void expert_slice( int expert, int rank, int* begin, int* spans ) const;
	// load_experts for MXFP4 experts dealt whole to the ranks (mine_, perm): the tier's resident share from what the arena holds (or expert_cache below
	// 1), the hottest experts of DeepSeek's route counts (heat, [layer][checkpoint expert]; empty: the first ones) resident
	bool load_experts_tier( backend::stream_t stream, const std::vector<uint64_t>& heat, int missing );
	int expert_span_ = 128;   // the unit of an expert's slices (expert_shard): a 128-wide trellis span, or 256 inputs (a GGUF block) for GGUF experts
	std::vector<std::vector<int>> mine_;   // [layer] this rank's checkpoint expert ids in engine order
	std::vector<uint64_t> heat_total_;     // [layer][checkpoint expert] routes counted on this rank
	std::vector<uint32_t> pending_;        // [layer][checkpoint expert] routes drained by expert_heat that the residency has not seen yet
	backend::half_t* fp8_scratch_ = nullptr;   // FP8 projections above 16 rows: the weight in use, dequantized
	size_t fp8_scratch_elems_ = 0;
	std::map<int, uint8_t*> swap_staging_; // pinned, one expert projection per (bits * 32 + spans); rotates through the swaps
	uint64_t swaps_ = 0, window_routes_ = 0, window_hits_ = 0;
	int rebalances_ = 0;

	// engram: host hashing and row gathers, two device row buffers
	struct EngramHost {
		int vocab = 0, layers = 0, ngram = 0, heads = 0, pad = 0, dim = 256, block = 32;
		bool iq4nl = false;                        // the tables are GGUF IQ4_NL blocks (a GGUF conversion), not FP8 rows with a block-scale table
		size_t row_bytes = 256;                    // bytes of one table row
		std::vector<int> token_map;
		std::vector<int64_t> mult, primes, offsets;
		const uint8_t* table[2] = {};
		const uint8_t* scale[2] = {};
		std::vector<std::vector<int>> hist;       // [slot][pos] compressed ids
		std::vector<int64_t> idx[16];              // the table rows of each chunk of the current forward [rows][layers][(ngram - 1) * heads]
		int rows_c[16] = {};
		std::thread advise[16];                    // a window: rank 0 requests the pages of a chunk in the background
		size_t page = 4096;
		backend::half_t* host_rows = nullptr;     // pinned [2][MAX_ROWS][cols]
		float e4m3[256];
		int fd[2] = { -1, -1 };                    // the table shards: rank 0 reads the rows of a window through them (deep pread queues, not page faults)
		size_t toff[2] = {};                       // absolute file offsets of the two tables
		int chunk_off[16] = {};                    // first row of each chunk of the current window in the window's staging
		int win_slot = -1, win_from = 0;           // the window the chunks belong to
		uint64_t win_key = 0;                      // hash of the window's table-row ids (a stage of the same slot and start from an earlier prompt does not match)
		std::thread fetcher;                       // rank 0: reads the rows of this window and of the next one
		double t_ms[4] = {};                       // host time in the Engram lookups of this forward: hashes + page requests, waiting for the page-request thread, gather + dequantize, upload (expert_log)
	} eg_;
	std::vector<int> pending_tokens_;
	pod::TensorView e_rows_[2], e_kv_;
	pod::TensorView e_kv_part_;   // this rank's columns of the projection when e_split_
	bool e_split_ = false;        // the Engram projection's output columns split over the ranks (formats that load column ranges)

	// logits / sampling
	pod::TensorView logits_, full_logits_;
	int logit_rows_ = 16;
	int lm_shard_cols_ = 0, lm_shard_real_cols_ = 0, lm_shard_offset_ = 0;
	int* d_argmax_idx_ = nullptr;
	float* d_argmax_val_ = nullptr;
	int* h_argmax_idx_ = nullptr;
	float* samp_part_v_ = nullptr;
	int* samp_part_i_ = nullptr;
	int* samp_counters_ = nullptr;
	float* d_samp_vals_ = nullptr;
	int* d_samp_idx_ = nullptr;
};

} // namespace engine::models
