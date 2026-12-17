#pragma once
#include <vector>

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/core/comm.h"
#include "engine/core/batch.h"
#include "engine/loader/image.h"
#include "engine/loader/audio.h"
#include "engine/backend/types.h"
#include "engine/modules/steer.h"
#include "engine/spec/tap_ring.h"
#include <string>

namespace engine::loader { class SafeTensorsRepo; }
#include <memory>

namespace engine::models {

// The drafter's query block width, shared by the model scratch, the speculator and the cluster so
// the three cannot disagree about how many rows a draft round has.
static constexpr int kDraftM = 8;
static constexpr int kDraftTopK = 16;   // dflash2.selector_top_k
// Rows of per-row recurrent-state snapshots a speculative verify keeps: several slots' blocks share one forward (joint verify)
static constexpr int kSnapRows = pod::MAX_BATCH;

// Per-rank view of the target that the DFlash2 drafter reads. Filled once at init; every pointer is
// stable for the model's lifetime, so a captured graph may bake them in.
struct DraftHooks {
	const pod::TensorView* embedding = nullptr; // [vocab, hidden] table (replicated on every rank)
	const backend::half_t* taps = nullptr;                 // [taps_cap, tap_slice.cols] position-indexed tap ring
	int taps_cap = 0;
	int taps_n = 5;                             // tapped layers per position
	engine::spec::TapSlice tap_slice;           // the columns of a position's taps_n * hidden this rank keeps (its share when the drafter's fc is row-parallel)
	float embed_scale = 1.0f;                   // the model's multiplier of its embedding rows (Gemma 4: sqrt( hidden ))
	int* taps_owner = nullptr;                  // device scalar: slot whose rows publish taps (-1: none)
	size_t taps_slot_stride = 0;                // elements between the slots' rings when every slot has its own (taps_owner is then unused); 0: one ring, one owner
	backend::half_t* lm_in = nullptr;                      // [kDraftM, hidden] drafter hidden, written by the runner
	float* cand_vals = nullptr;                 // [kDraftM, kDraftTopK] local top-k logits
	int* cand_idx = nullptr;                    // [kDraftM, kDraftTopK] global token ids
	int shard_offset = 0;                       // first global token id of this rank's slice
	int shard_real_cols = 0;                    // unpadded slice width
	bool valid() const { return embedding != nullptr && taps != nullptr; }
};

// Device buffers behind a model's DraftHooks: the tap ring, the drafter's head logits and the candidate top-k scratch. Owned by the arena.
struct DraftScratch {
	pod::TensorView taps;            // [slots * taps_cap, taps_n * hidden] (one ring per slot) or [taps_cap, taps_n * hidden] (one ring, one owner)
	int* taps_owner = nullptr;
	pod::TensorView lm_logits;       // [kDraftM, lm_shard_cols]
	float* cand_part_v = nullptr;    // per-tile partial top-k of the head shard
	int* cand_part_i = nullptr;
	int* cand_counters = nullptr;
};

// The tap ring: taps_cap = clamp( max_seq, 256, 2048 ) positions of [taps_n, hidden] per ring. per_slot gives every one of `slots` slots its own ring
// (hooks.taps_slot_stride is set); otherwise one position-indexed ring is shared and taps_owner names the slot that publishes into it.
// Rank `rank` of `tp` keeps its contiguous 1 / tp of each position's taps when the drafter runs tensor-parallel with its fc row-parallel over them
// (draft_tp on CUDA, whole 128-wide Hadamard blocks per rank, no drafter Hessian capture); hooks.tap_slice says which columns it keeps.
void alloc_draft_taps( pod::MemoryArena& arena, DraftHooks& hooks, DraftScratch& s, int max_seq, int hidden, int slots, bool per_slot, int rank, int tp, int taps_n = 5 );

// Copy the taps of positions [first_pos, first_pos + count) of a slot's ring to the host (the read_taps of every model with a drafter): this
// rank's columns of each [taps_n * hidden] row of host_dst
bool read_draft_taps( const DraftHooks& hooks, int slot_id, int slots, int first_pos, int count, backend::half_t* host_dst, backend::stream_t stream );

// The drafter's head scratch: lm_in, the head shard's logits and the per-rank candidate top-k buffers, wired into the hooks
void alloc_draft_head( pod::MemoryArena& arena, DraftHooks& hooks, DraftScratch& s, int hidden, int lm_shard_cols, int tile, int shard_offset, int shard_real_cols );

// A layer's GGUF experts in three stacks: the rank's gates one after another, then the ups, then the downs, each a whole number of blocks
// apart (an expert's blocks, rounded up to 256 bytes), so a kernel reads expert e of a part at base + e * stride (the Vulkan MoE's
// expert-indexed shaders). slot() is the arena the loader fills for one expert's part
struct ExpertStacks {
	uint8_t* base[3] = {};
	size_t stride[3] = {};
	pod::MemoryArena slot( int expert, int part ) const {
		pod::MemoryArena a{};
		a.base_ptr = base[part] + static_cast<size_t>( expert ) * stride[part];
		a.total_bytes = stride[part];
		return a;
	}
};
// The stacks for experts [first, first + count) of the layer named by layer_prefix ("<...>.layers.<L>"), each expert's part cut to 1 / slices
// of it (experts split over the ranks by width); false (and nothing allocated) when that layer's experts are not GGUF
bool alloc_expert_stacks( const engine::loader::SafeTensorsRepo& repo, pod::MemoryArena& arena, const char* layer_prefix, int first, int count, ExpertStacks& out,
	int slices = 1 );

struct ModelMetadata {
	std::string model_name;
	int hidden_size = 0;
	int vocab_size = 0;
	int num_layers = 0;
	int num_heads = 0;
	int num_kv_heads = 0;
	int head_dim = 0;
	int max_seq_len = 0;
	int tp_size = 0;
	int max_slots = 1;    // independent request slots (KV + recurrent state) resident on device
	int max_rows = 1;     // max rows per forward pass (<= pod::MAX_BATCH)
	int eos_ids[4] = { -1, -1, -1, -1 };
};

// Unified per-rank model contract. One instance per GPU; all ranks are driven in lockstep.
//
// Row semantics (see pod::BatchRows):
//   Mode A (speculative verify / chunked prefill): forward( M, pos, slot ) evaluates the causal
//          candidate block [pos, pos + M) of a single slot.
//   Mode B (concurrent batching): forward( rows ) evaluates one token per independent slot,
//          rows.slot[b] / rows.pos[b] mapped per row.
class ModelPipeline {
public:
	virtual ~ModelPipeline() = default;

	// 1. Lifecycle & weight loading
	// Rank count of the tensor-parallel group; call before init(). A null ring means a group of one.
	void set_tp_size( int tp ) { requested_tp_ = tp; }
	// The speculator the cluster will attach (call before init()): a model allocates the verify snapshots only when one will run, and the
	// drafter's tap ring only for DFlash2
	enum class Speculation { None, Mtp, DFlash, Other };
	void set_speculation( Speculation s ) { speculation_ = s; }
	// A DFlash2 drafter's target_layer_ids (call before init()): a model taps these layers instead of its built-in ones (the drafter of another size of
	// the architecture reads others); n == 0 keeps the built-in ones. site_mix: the drafter reads a hyper-connection target's layer boundary as the
	// next layer's attention-site input rather than the mean of the streams (DFlashConfig::tap_site_mix)
	void set_draft_taps( const int* layers, int n, bool site_mix = false ) {
		draft_taps_n_ = n < 0 ? 0 : ( n > 8 ? 8 : n );
		for ( int i = 0; i < draft_taps_n_; ++i ) draft_taps_[i] = layers[i];
		draft_tap_mix_ = site_mix;
	}
	// The checkpoint directory load_weights will read (call before init()): init checks its config.json against the layout the model implements
	// (or reads the layout from it), and a model whose buffers depend on the checkpoint's format reads that here
	virtual void set_model_dir( const char* dir ) { checkpoint_dir_ = dir != nullptr ? dir : ""; }
	// That checkpoint's config.json against the layout the model implements (ConfigCheck; Gemma 4 reads its layout from it instead): false,
	// with the differences logged when log is set, for a variant of the architecture the model doesn't implement. No device work: init runs it
	// first, check_model_config without a device
	virtual bool check_config( bool log ) { (void) log; return true; }
	// Bytes the arena must still hold after the weights (the speculator's); a model sizing something from the free arena keeps them back. Before load_weights
	virtual void set_reserve_after_weights( size_t bytes ) { (void) bytes; }
	virtual bool init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) = 0;
	// After every rank's init, before load_weights: the other ranks' pipelines (index = rank), for state one rank reads from another (GLM's kv_shard)
	virtual void link_ranks( ModelPipeline* const* ranks, int n ) { (void) ranks; (void) n; }
	virtual bool load_weights( const char* model_dir, backend::stream_t stream = nullptr ) = 0;
	// A model that sizes its routed experts from what the arena has left (expert_cache=auto) can load them after the speculator: with
	// defer_experts( true ) before load_weights, load_weights stops before the experts and load_experts places them once the speculator is
	// in. A model without the split loads everything in load_weights
	virtual void defer_experts( bool on ) { (void) on; }
	virtual bool load_experts( backend::stream_t stream = nullptr ) { (void) stream; return true; }

	// 2. Token embedding: token_ids is a host array of `count` ids for rows 0..count-1
	virtual void embed_tokens( const int* token_ids, int count, backend::stream_t stream = nullptr ) = 0;
	// 2b. The same from device memory: d_tokens holds the ids on device src_dev, and the caller has ordered this rank's stream after whatever
	// writes them (a drafter's tokens, so the verify is queued before the host reads them). A model whose embedding reads the ids on the host
	// (host-side lookups) keeps the default and is fed host ids
	virtual bool embeds_device_tokens() const { return false; }
	virtual void embed_tokens_device( const int* d_tokens, int src_dev, int count, backend::stream_t stream = nullptr ) {
		(void) d_tokens;
		(void) src_dev;
		(void) count;
		(void) stream;
		ENGINE_ASSERT( false, "embed_tokens_device: the model embeds host ids only" );
	}

	// Prefill chunks run layer by layer as one window (a model that supports it returns more than 1): the chunks are consecutive causal rows of one
	// slot, each above the decode sizes; only the last one's logits are kept (as LOGITS_LAST). Default: one chunk after the other
	virtual int window_chunks() const { return 1; }
	// gather_logits takes every shard pointer it is given, its own rank's too, so a caller can gather rows from a later row of the forward
	virtual bool gathers_offset_rows() const { return false; }
	virtual void forward_window( const int* tokens, const pod::BatchRows* chunks, int n, backend::stream_t stream = nullptr ) {
		int off = 0;
		for ( int c = 0; c < n; ++c ) {
			embed_tokens( tokens + off, chunks[c].count, stream );
			forward( chunks[c], stream );
			off += chunks[c].count;
		}
	}

	// After forward_window: makes chunk c of the window the "last forward" whose final rows a speculator's prompt pass reads (the MTP head's
	// on_prefill_chunk), as if the chunks had run one after the other; the cluster calls it before each chunk's on_prefill_chunk
	virtual void window_select( int c ) { (void) c; }

	// The prompt tokens of the window that will follow the next forward_window call (a model with host-side lookups starts fetching them early; the
	// pointer must stay valid until that call returns)
	virtual void set_prefetch_hint( const int* tokens, int count, int slot, int pos0 ) { (void) tokens; (void) count; (void) slot; (void) pos0; }
	// The position a prefill call ends at (its last token + 1), -1 after it; prefill truncation keeps the rows before this end
	virtual void set_prefill_end( int end ) { (void) end; }

	// 3. Forward over embedded rows
	virtual void forward( const pod::BatchRows& rows, backend::stream_t stream = nullptr ) = 0;
	void forward( int batch_size, int pos, int slot_id = 0, backend::stream_t stream = nullptr ) {
		forward( pod::BatchRows::causal( batch_size, pos, slot_id ), stream );
	}

	// 4. Greedy sampling of the last forward's first `count` rows into host out_preds (rank 0)
	virtual void sample_tokens( int* out_preds, int count, backend::stream_t stream = nullptr ) = 0;

	// 4b. Vocabulary-parallel sampling: each rank picks the best token inside its own vocabulary
	// shard and reports (token, logit) into caller-owned host arrays. Returns false when the model's
	// logits are not sharded, in which case the caller falls back to sample_tokens on rank 0.
	virtual bool sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream = nullptr ) {
		(void) out_tokens;
		(void) out_vals;
		(void) count;
		(void) stream;
		return false;
	}

	// 4b'. Vocabulary-parallel top-k for sampling: this rank's top-kSampleTopK (16) logits per row over its shard of
	// the last forward's first `count` rows, with global token ids, into caller-owned host arrays
	// [count][16] (descending). False when the logits are not sharded.
	// Per row of the last forward: max and sum of exp( logit - max ) over this rank's vocabulary shard (out[2 * row], out[2 * row + 1]),
	// for log-probabilities. False when the model has no vocabulary-parallel head.
	virtual bool lse_local( float* out, int count, backend::stream_t stream = nullptr ) {
		(void) out; (void) count; (void) stream;
		return false;
	}
	virtual bool topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream = nullptr ) {
		(void) out_vals;
		(void) out_ids;
		(void) count;
		(void) stream;
		return false;
	}

	// 4c. This rank's local logits shard, for a vocabulary-parallel head. Null when unsharded.
	// Routed-expert route counts since the last reset: layers x experts (this rank's partition), false when not tracked
	virtual bool expert_heat( std::vector<uint32_t>& out, int& layers, int& experts, bool reset = false ) { (void) out; (void) layers; (void) experts; (void) reset; return false; }
	// Adapt the routed-expert residency to the routing seen so far; false when the model keeps every expert resident
	virtual bool rebalance_experts( backend::stream_t stream = nullptr ) { (void) stream; return false; }
	// route_resident_bias: sets `mask` (layers x all experts, model expert ids) to 1 for the experts this rank keeps on the device; false without a tier
	virtual bool resident_mask( std::vector<uint8_t>& mask, int& layers, int& experts ) const { (void) mask; (void) layers; (void) experts; return false; }
	// The ranks' merged mask: the router adds `bias` to the selection score of the experts it marks
	virtual void set_resident_bias( const std::vector<uint8_t>& mask, float bias, backend::stream_t stream = nullptr ) { (void) mask; (void) bias; (void) stream; }
	virtual const backend::half_t* shard_logits_ptr() const { return nullptr; }
	virtual int shard_logits_cols() const { return 0; }

	// 4d. DFlash2 drafter attachment. The drafter has no embedding table or output head of its own: it
	// reads this rank's embedding, the tap ring and a head-shard top-k through one descriptor, and
	// asks the model to run the head over caller-provided hidden rows.
	virtual const DraftHooks& draft_hooks() const { static const DraftHooks none; return none; }
	// Copies the drafter taps of positions [first_pos, first_pos + count) of a slot to host memory (count rows of taps_n * hidden halves, of which this rank
	// writes the columns it keeps); false without a tap ring or when count exceeds the ring
	virtual bool read_taps( int slot_id, int first_pos, int count, backend::half_t* host_dst, backend::stream_t stream = nullptr ) {
		(void) slot_id; (void) first_pos; (void) count; (void) host_dst; (void) stream;
		return false;
	}
	// Runs this rank's LM head shard over hooks.lm_in[rows, hidden] and leaves the local top-k
	// (token ids offset into the global vocabulary, sorted) in hooks.cand_vals / cand_idx.
	virtual void draft_head_topk( int rows, backend::stream_t stream = nullptr ) { (void) rows; (void) stream; }

	// 4e. Materialize the full-vocabulary logits on rank 0 from every rank's shard. Only consumers that
	// need the whole distribution (the DFlash2 drafter) pay for this; sampling uses sample_local.
	// The caller must have synchronized every rank's stream first. Returns logits() when unsharded.
	virtual const pod::TensorView& gather_logits(
		int rows,
		const backend::half_t* const* peer_shard_ptrs,
		int peer_shard_cols,
		backend::stream_t stream = nullptr
	) {
		(void) rows;
		(void) peer_shard_ptrs;
		(void) peer_shard_cols;
		(void) stream;
		return logits();
	}

	// 5. Speculative state management: snapshot / restore the recurrent state of one slot.
	//    KV cache entries need no snapshot: rejected positions are overwritten by the next forward.
	virtual void checkpoint_state( int slot_id, backend::stream_t stream = nullptr ) = 0;
	virtual void rollback_state( int slot_id, backend::stream_t stream = nullptr ) = 0;
	virtual void reset_state( int slot_id = 0 ) = 0;
	// Shared token pool (GLM option kv_pool): the cache of a slot grows by pages out of one pool. reserve_tokens makes room for
	// positions [0, tokens) of the slot and reports whether the pool had it (nothing is taken when it did not); release_tokens
	// returns the slot's pages. Models with a cache per slot always have room.
	virtual bool reserve_tokens( int slot_id, int tokens ) { (void) slot_id; (void) tokens; return true; }
	virtual void release_tokens( int slot_id ) { (void) slot_id; }
	// Calibration (hessian_dir): the forwards that follow add their rows to the Hessians (on) or not (off); no-op for models without capture
	virtual void set_hessian_capture( bool on ) { (void) on; }
	// Per-request expert pruning (option keep, KeepHost): keep_select makes the slot's later rows route among the experts its counted prompt rows
	// predict, keep_clear routes them on every expert again (a new prompt; zero_counts: its
	// route counts start over). Models without it report keep_enabled() false. Stream-ordered.
	virtual bool keep_enabled() const { return false; }
	virtual void keep_select( int slot_id, backend::stream_t stream = nullptr ) { (void) slot_id; (void) stream; }
	virtual void keep_clear( int slot_id, bool zero_counts, backend::stream_t stream = nullptr ) { (void) slot_id; (void) zero_counts; (void) stream; }

	// Runtime steering (option steer): per-slot residual edits and a logit penalty on reflection markers, all device-resident and indexed by the
	// rows' slots. Models without it report steer_enabled() false and ignore the rest. Stream-ordered: the forwards queued after a call see it.
	virtual bool steer_enabled() const { return false; }
	// Replaces the slot's residual edits (an empty list clears them); the entries' layers lie in the steered range, at most kSteerEntries per layer
	virtual void steer_set( int slot_id, const std::vector<engine::modules::SteerEntry>& entries, backend::stream_t stream = nullptr ) { (void) slot_id; (void) entries; (void) stream; }
	// Which rows of the slot are edited (SteerScope bits; 0 = the slot is not steered), the request's prompt length and the position after its reasoning block
	virtual void steer_control( int slot_id, int scope, int prompt_len, int think_end, backend::stream_t stream = nullptr ) { (void) slot_id; (void) scope; (void) prompt_len; (void) think_end; (void) stream; }
	// The slot's logit penalty: `penalty` is subtracted from the global token ids while the predicted token lies inside the reasoning block; no ids clears it
	virtual void steer_penalty( int slot_id, const std::vector<int>& ids, float penalty, backend::stream_t stream = nullptr ) { (void) slot_id; (void) ids; (void) penalty; (void) stream; }
	// Probes: while on, forwards run eagerly and keep the last row's residual after the given layers; steer_read returns them as fp32 [layers.size()][hidden]
	virtual void steer_capture( const std::vector<int>& layers, bool on ) { (void) layers; (void) on; }
	virtual bool steer_read( std::vector<float>& out, backend::stream_t stream = nullptr ) { (void) out; (void) stream; return false; }
	// probe scores of positions [first_pos, first_pos + count) of a slot, out [kProbes][count]
	virtual bool probe_read( int slot_id, int first_pos, int count, float* out, backend::stream_t stream = nullptr ) { (void) slot_id; (void) first_pos; (void) count; (void) out; (void) stream; return false; }
	virtual void steer_range( int* first_layer, int* num_layers ) const { *first_layer = 0; *num_layers = 0; }
	virtual int steer_route_experts() const { return 0; }   // experts per layer a router bias may name (0: no router steering)
	virtual int pool_tokens() const { return 0; }        // 0 = no shared pool
	virtual int free_pool_tokens() const { return 0; }
	// Per-row state slots (replace checkpoint + replay). While on, a forward also publishes the recurrent
	// state after every row; commit_spec_row( slot, t ) makes the state after row t the slot's live state.
	// Stream-ordered, so a flag change applies to the forwards queued after it.
	virtual void set_spec_snapshot( bool on, backend::stream_t stream = nullptr ) { (void) on; (void) stream; ENGINE_ASSERT( false, "model has no speculative state slots" ); }
	// The rows [first_row, last_row] of a verify batch belong to one slot (a joint verify puts several slots' blocks in one batch): make the state
	// after row last_row its live state. spec_commit_always: a verify forward does not advance the slot state itself (the state is replayed from a
	// journal of the rows), so every round commits, a full accept included.
	virtual void commit_spec_rows( int slot_id, int first_row, int last_row, backend::stream_t stream = nullptr ) {
		ENGINE_ASSERT( first_row == 0, "model has no joint speculative state" );
		commit_spec_row( slot_id, last_row, stream );
	}
	virtual bool spec_commit_always() const { return false; }
	// A joint verify (several slots' blocks in one batch) keeps the post-row state snapshot of every row whatever its slot: commit_spec_row takes a
	// row of the whole batch, and a slot whose block is accepted whole is already at its state after its last row
	virtual bool spec_joint_rows() const { return false; }
	// Most rows of a speculative verify forward (a joint round's blocks): above MAX_BATCH they run eagerly as per-row rows (BatchRows::per_row)
	virtual int verify_rows() const { return pod::MAX_BATCH; }
	virtual bool has_spec_state() const { return false; }   // recurrent state a verify forward must publish per row and a round repairs (set_spec_snapshot / commit_spec_rows)
	virtual void commit_spec_row( int slot_id, int row, backend::stream_t stream = nullptr ) { (void) slot_id; (void) row; (void) stream; ENGINE_ASSERT( false, "model has no speculative state slots" ); }

	// 5b. Sequence snapshots for the prefix cache: everything a slot needs to resume after `tokens` positions (recurrent
	// state and the KV rows [0, tokens)) as bytes in caller-provided host memory. seq_state_bytes() == 0 means the model
	// (or its KV format) cannot snapshot. Stream-ordered: the caller synchronizes the stream before using the buffer.
	// Snapshots also carry the drafter tap ring rows of the saved prefix when on (a speculative cluster), so a restored slot keeps speculating.
	virtual void set_snapshot_taps( bool on ) { (void) on; }
	// A snapshot covers positions [from, tokens): the recurrent state and tap rows at `tokens` plus only the KV rows of that
	// range, so a chain of snapshots (from = the parent's tokens) stores each KV row once. load with kv_only skips the state.
	// Snapshot positions must be multiples of this (GLM builds a pooled index key per 4 tokens; a prefill resumed mid-block would pool only part of it)
	virtual int seq_align() const { return 1; }
	// with_taps: also store the drafter tap rows (only meaningful after set_snapshot_taps); a snapshot without them resumes a
	// slot that cannot speculate.
	virtual size_t seq_state_bytes( int from, int tokens, bool with_taps ) const { (void) from; (void) tokens; (void) with_taps; return 0; }
	virtual bool save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream = nullptr ) { (void) slot_id; (void) from; (void) tokens; (void) with_taps; (void) host_dst; (void) stream; return false; }
	virtual bool load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream = nullptr ) { (void) slot_id; (void) from; (void) tokens; (void) with_taps; (void) host_src; (void) kv_only; (void) stream; return false; }
	// Where a snapshot's KV rows [from, tokens) sit in its buffer (what a kv_only load reads), so a chain ancestor can drop the rest (its state
	// and tap rows, superseded by the descendant being resumed) and keep only these bytes; false when the model cannot. load_seq_rows writes
	// such a rows-only copy into the slot as a kv_only load of the whole snapshot would
	virtual bool seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const { (void) from; (void) tokens; (void) with_taps; (void) offset; (void) bytes; return false; }
	virtual bool load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream = nullptr ) { (void) slot_id; (void) from; (void) tokens; (void) rows; (void) stream; return false; }

	// 5c. Multimodal input. inject_embeddings overwrites rows [dst_row, dst_row + rows) of the last embed_tokens with
	// precomputed embeddings (host [rows, hidden] FP16); call it between embed_tokens and forward. The image encoder runs on
	// rank 0 only; vision_params() is null when the model has none loaded.
	virtual bool inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream = nullptr ) { (void) host_rows; (void) dst_row; (void) rows; (void) stream; return false; }
	// The tokens of one image attend to each other in both directions (Gemma 4): a forward must hold whole images, and their rows see the
	// image's later positions (BatchRows::key_end)
	virtual bool bidirectional_images() const { return false; }
	// Image tokens take 3-D rotary positions (Qwen / GLM M-RoPE); false: they keep their sequence positions
	virtual bool image_mrope() const { return true; }
	// Loads the image encoder into what is left of the arena after everything else (rank 0); false when there is none or no room
	virtual bool load_vision( const char* model_dir, backend::stream_t stream = nullptr ) { (void) model_dir; (void) stream; return false; }
	virtual const engine::loader::VisionParams* vision_params() const { return nullptr; }
	virtual bool encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream = nullptr ) { (void) image; (void) out; (void) stream; return false; }
	// Audio input (Gemma 4's small models): the audio encoder loads after the image encoder, rank 0; audio_params() is null when the model has
	// none loaded
	virtual bool load_audio( const char* model_dir, backend::stream_t stream = nullptr ) { (void) model_dir; (void) stream; return false; }
	virtual const engine::loader::AudioParams* audio_params() const { return nullptr; }
	virtual bool encode_audio( const engine::loader::PreparedAudio& audio, std::vector<backend::half_t>* out, backend::stream_t stream = nullptr ) { (void) audio; (void) out; (void) stream; return false; }

	// 5d. MTP head: a one-layer next-token predictor on the target's final hidden state (checkpoints that ship mtp.*). A step runs
	// rows.count rows of one slot: row j takes the hidden row selected by hidden_mode and the embedding of tokens[j] (the token that
	// follows position pos[j]) and predicts the token after it. hidden_mode: 0 = the last forward's final-norm rows, 1 = saved row 0
	// then the last forward's rows 0 .. count - 2, 2 = saved rows (both from hist_row0), 3 = the previous step's last output row. The step overwrites the
	// target's final-norm rows (scratch), so save what later steps need first. With logits_last the
	// last row's logits are left in row 0 of the logits buffer (sample / sample_topk read them).
	virtual bool has_mtp() const { return false; }
	// Every cache is indexed by position, so rejected speculative rows leave nothing to repair (no recurrent state): the drafter-free suffix speculator needs it
	virtual bool free_rollback() const { return false; }
	virtual void mtp_step( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, bool logits_last, backend::stream_t stream = nullptr ) { (void) rows; (void) tokens; (void) hidden_mode; (void) hist_row0; (void) logits_last; (void) stream; ENGINE_ASSERT( false, "model has no MTP head" ); }
	// Joint rounds: rows of several slots in one head step, logits (and the chained stack) for the rows out_rows[0 .. n_out) only; hidden_mode 4 =
	// the stacks staged by mtp_gather_hist. A model that cannot returns false from mtp_joint().
	virtual bool mtp_joint() const { return false; }
	// The draft chain on the device (catch-up + steps - 1 head steps, each fed the previous step's argmax without a host round trip); false when
	// the model cannot, and the runner steps the head from the host. mtp_chain_read waits for it and copies the drafted tokens (one rank).
	virtual bool mtp_chain( const pod::BatchRows* rows, const int* catch_tokens, int hist_row0, int steps, backend::stream_t stream = nullptr ) { (void) rows; (void) catch_tokens; (void) hist_row0; (void) steps; (void) stream; return false; }
	virtual void mtp_chain_read( int* out, int steps, backend::stream_t stream = nullptr ) { (void) out; (void) steps; (void) stream; ENGINE_ASSERT( false, "model has no MTP chain" ); }
	virtual void mtp_step_rows( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, const int* out_rows, int n_out, backend::stream_t stream = nullptr ) { (void) rows; (void) tokens; (void) hidden_mode; (void) hist_row0; (void) out_rows; (void) n_out; (void) stream; ENGINE_ASSERT( false, "model has no joint MTP step" ); }
	virtual void mtp_gather_hist( const int* src_rows, int count, backend::stream_t stream = nullptr ) { (void) src_rows; (void) count; (void) stream; ENGINE_ASSERT( false, "model has no joint MTP step" ); }
	// Sparse drafter head (sparse_head option): the FP16 columns of this rank's vocabulary shard listed in cols (shard-local indices, at most
	// sparse_head_cap()) replace the full head for the draft logits while sparse_head_use(true). Returns false when the model has no sparse head
	virtual int sparse_head_cap() const { return 0; }
	virtual bool sparse_head_set( const int* cols, int count, backend::stream_t stream = nullptr ) { (void) cols; (void) count; (void) stream; return false; }
	virtual void sparse_head_use( bool on ) { (void) on; }
	virtual void mtp_save_hist( int src_row, int rows, int dst_row, backend::stream_t stream = nullptr ) { (void) src_row; (void) rows; (void) dst_row; (void) stream; ENGINE_ASSERT( false, "model has no MTP head" ); }

	// 5e. DSpark block drafter (DeepSeek-V4.1: three small blocks entered through the trunk's stream-mean taps). The model keeps the taps of
	// the last WINDOW positions of every slot while a drafter is loaded. A draft round for the anchor token at `pos` (not yet forwarded):
	//   dspark_forward (every rank): the window KV of positions [from, pos) is derived from their taps (the drafter attends to the last WINDOW positions
	//     but none below win_start), then the block [anchor, noise ...] runs; the
	//     vocabulary shards of the block's logits stay in the logits buffer
	//   dspark_chain (rank 0, after the others finished): gathers the shards, runs the sequential bigram-biased argmax and the confidence head;
	//     drafts[0 .. block) are the draft tokens for positions pos + 1 ..., conf[i] the confidence logit of draft i
	virtual bool load_dspark( const char* dir, backend::stream_t stream = nullptr ) { (void) dir; (void) stream; return false; }
	virtual bool has_dspark() const { return false; }
	virtual int dspark_block() const { return 0; }
	virtual void dspark_forward( int slot, int pos, int from, int win_start, int anchor, backend::stream_t stream = nullptr ) { (void) slot; (void) pos; (void) from; (void) win_start; (void) anchor; (void) stream; ENGINE_ASSERT( false, "model has no DSpark drafter" ); }
	virtual void dspark_chain( const backend::half_t* const* peer_shards, int peer_cols, int anchor, int* drafts, float* conf, backend::stream_t stream = nullptr ) { (void) peer_shards; (void) peer_cols; (void) anchor; (void) drafts; (void) conf; (void) stream; ENGINE_ASSERT( false, "model has no DSpark drafter" ); }

	// 5f. DFly2 block drafter (a block of B rows: the anchor and B - 1 draft slots; draft layers reading paired target layers' caches and selections, then a
	// per-slot hidden correction whose argmax feeds the next slot). The model keeps, per slot and position, the target's final hidden and the paired layers'
	// selections while a drafter is loaded. A round for the anchor token at `pos` (not yet forwarded), every rank, in lockstep:
	//   dfly2_backbone: the fusion and the draft layers over the block; dfly2_step(s = 1 .. B - 1): the correction of slot s given the token drafted for
	//   slot s - 1 (the anchor for s = 1); *tok, *val: this rank's vocabulary-shard argmax of the slot's logits (the cluster merges them)
	virtual bool load_dfly2( const char* dir, backend::stream_t stream = nullptr ) { (void) dir; (void) stream; return false; }
	virtual int dfly2_block() const { return 0; }
	virtual void dfly2_backbone( int slot, int pos, int anchor, backend::stream_t stream = nullptr ) { (void) slot; (void) pos; (void) anchor; (void) stream; ENGINE_ASSERT( false, "model has no DFly2 drafter" ); }
	virtual void dfly2_step( int slot, int pos, int s, int prev_token, int* tok, float* val, float* part, backend::stream_t stream = nullptr ) { (void) slot; (void) pos; (void) s; (void) prev_token; (void) tok; (void) val; (void) stream; ENGINE_ASSERT( false, "model has no DFly2 drafter" ); }

	// 6. Output descriptors & tapped states
	virtual pod::TensorView& logits() = 0;
	virtual const pod::TensorView& logits() const = 0;
	virtual const ModelMetadata& get_metadata() const = 0;

protected:
	std::string checkpoint_dir_;   // set_model_dir's (empty: init uses the built-in layout unchecked, as standalone tests do)
	int requested_tp_ = ENGINE_NUM_GPUS;
	Speculation speculation_ = Speculation::DFlash;   // what a model allocates for when nobody says (standalone tests)
	int draft_taps_[8] = {};                           // set_draft_taps: the drafter's target layers (draft_taps_n_ of them; 0: the model's own)
	int draft_taps_n_ = 0;
	bool draft_tap_mix_ = false;                       // set_draft_taps: site_mix
};

// Factory helper to instantiate models dynamically
// Registered architectures use the checkpoint config.json "model_type": qwen3_5, glm5_next. Anything else is unsupported.
bool is_known_model_type( const std::string& model_type );
// The model_type the pipelines and tools key on (an alias such as qwen4_moe maps to its family's, qwen4_exp)
std::string canonical_model_type( const std::string& model_type );
// A checkpoint directory's model_type: its config.json's (canonical), "nemochonk" for Mistral's NemoChonk layout (params.json), "" otherwise
std::string checkpoint_model_type( const std::string& dir );
// The checkpoint's config.json against the layout of the model_type's pipeline (ModelPipeline::check_config), without a device
bool check_model_config( const std::string& model_type, const char* model_dir, bool log = true );
std::unique_ptr<ModelPipeline> create_model_pipeline( const std::string& model_type );
// The per-thread stack frame the model's kernels need above the driver's default (0: none), set before the arena is sized
size_t device_stack_bytes( const std::string& model_type, const std::string& model_dir );

} // namespace engine::models
