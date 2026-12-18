#pragma once
#include "engine/core/graph_cache.h"
#include <memory>
#include <vector>

#include <vector>
#include "engine/core/comm.h"
#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/linear.h"
#include "engine/modules/hessian.h"
#include "engine/backend/types.h"
#include "engine/spec/tap_ring.h"

namespace pod {

struct DFlashConfig {
	int block_size = 8;          // K = 7 draft tokens, M = 8 verify
	int conv_kernel_size = 2;    // taps = 2
	int conv_group_size = 16;
	// Token the drafter is fed in query slots it has no prediction for yet. The reference documents
	// this directly: "Masked query slots are fed to the draft as mask_token_id".
	int mask_token_id = 248070;

	int selector_rank = 256;
	int selector_top_k = 16;
	int hidden_size = 5120;
	int vocab_size = 248320;
	int num_hidden_layers = 5;
	int num_target_layers = 64;
	int target_layer_ids[8] = { 5, 19, 33, 47, 61, 0, 0, 0 };
	int num_target_layer_ids = 5;
	// An SGLang / SpecForge export (specforge_artifact.format "sglang"): trained on SGLang's capture at the boundary after each target layer,
	// which on a hyper-connection target is the next layer's attention-site input (the mix of the streams that sublayer reads), not their mean
	bool tap_site_mix = false;
	float rms_norm_eps = 1e-6f;
	float conf_threshold = 0.25f;

	// Attention geometry (Qwen3.8-27B drafter, from the checkpoint's own tensor shapes).
	int num_q_heads = 32;
	int num_kv_heads = 8;
	int head_dim = 128;
	int intermediate_size = 17408;
	int sliding_window = 2048;
	bool causal_in_block = false;   // dflash.attention.causal = false
	float rope_theta = 1.0e7f;
	// NeoX style. The drafter is full rotary: its checkpoint carries rope_theta with rope_type
	// "default" and no partial_rotary_factor or dimension_sections, so the reference's get_rope() runs
	// rotary_dim == head_dim, and its SM70 fast path is gated on exactly that. The previous {64,0,0,0}
	// default rotated only half of each head and silently made every draft wrong.
	int rope_dim_sections[4] = { 128, 0, 0, 0 };

	// DFlash v1 (DFlashDraftModel without the convs and the candidate selector: the draft tokens are the head's argmax per row). Its
	// block (block_size rows, 16) may be wider than the verify block: the rows past kDraftM only shape the bidirectional block attention.
	int version = 2;
	bool layer_full[8] = {};        // full-attention drafter layers: their context is every ingested position, not the sliding window
	int max_ctx = 0;                // context positions a full-attention layer keeps (the target's max_seq)
	float embed_scale = 1.0f;       // multiplier of the target's embedding rows for the block (Gemma's scaled embedding)
	bool sliding_causal = false;    // the block is causal on the sliding-window layers (bidirectional otherwise; option dflash_sliding_causal)

	int conv_groups() const { return hidden_size / conv_group_size; }
	int conv_proj_out() const { return 2 * conv_kernel_size * conv_groups(); }
	// KV heads a rank holds: a share of them, or with fewer KV heads than ranks the one its query heads read (each replicated on tp / num_kv_heads ranks)
	int kv_heads_local( int tp ) const { return num_kv_heads >= tp ? num_kv_heads / tp : 1; }
	int kv_head_first( int rank, int tp ) const { return num_kv_heads >= tp ? rank * ( num_kv_heads / tp ) : rank * num_kv_heads / tp; }
};

} // namespace pod

namespace engine::spec {

// One drafter decoder layer. Under TP the residual stream stays full width and replicated; only the
// attention heads and the MLP intermediate are split, so q/k/v/gate/up are column-parallel and
// o_proj/down_proj are row-parallel with an all-reduce on their full-width output.
struct DFlashLayer {
	pod::TensorView input_norm;      // [hidden]
	pod::TensorView post_attn_norm;  // [hidden]

	pod::LinearWeight q_proj;        // [hidden] -> q_heads * head_dim (sharded)
	pod::LinearWeight k_proj;        // [hidden] -> kv_heads * head_dim (sharded)
	pod::LinearWeight v_proj;        // [hidden] -> kv_heads * head_dim (sharded)
	pod::LinearWeight o_proj;        // q_heads * head_dim -> hidden (row-sharded)
	pod::TensorView q_norm;           // [head_dim]
	pod::TensorView k_norm;           // [head_dim]

	pod::LinearWeight gate_proj;     // [hidden] -> intermediate (sharded)
	pod::LinearWeight up_proj;       // [hidden] -> intermediate (sharded)
	pod::LinearWeight down_proj;     // intermediate -> hidden (row-sharded)

	// Sandwiched grouped dynamic convs. base_kernel is a static per-tap per-channel bias; the
	// projection emits per-token per-group coefficients for both sides of the sandwich.
	pod::TensorView attn_conv_base;   // [2, taps, hidden]
	pod::TensorView mlp_conv_base;    // [2, taps, hidden]
	pod::TensorView attn_conv_proj;   // [conv_proj_out, hidden] plain FP16
	pod::TensorView mlp_conv_proj;    // [conv_proj_out, hidden] plain FP16
};


// Mathematical kernels:

// Pure CUDA grouped dynamic causal convolution:
// out[b, t, c] = sum_k (base[k, c] + dyn[b, t, k, c / group_size]) * x[b, t - k, c]
void dflash2_dynconv(
	const pod::TensorView& x,
	const pod::TensorView& dyn,
	const pod::TensorView& base,
	pod::TensorView& out,
	int group_size,
	bool accumulate,
	backend::stream_t stream = nullptr
);

// The same conv over `rows` positions of one sequence with the dynamic coefficients read straight from the kernel projection (proj
// [rows, 2 * taps * groups] FP16, side 0 or 1: what dflash_conv_side_split would expand), x FP16 or FP32 (x_f32), out FP16 or FP32 (out_f32)
void dflash2_dynconv_proj( const void* x, bool x_f32, const backend::half_t* proj, int side, const backend::half_t* base, void* out, bool out_f32, int rows,
	int hidden, int group_size, int taps, backend::stream_t stream = nullptr );

// Places a [rows, src_cols] slice at column col0 of a [rows, dst_cols] matrix (the fc all-gather writes each
// rank's slice into a zeroed full-width buffer and sums across ranks).
void dflash_place_cols( backend::half_t* dst, const backend::half_t* src, int rows, int dst_cols, int src_cols, int col0, backend::stream_t stream = nullptr );

// FP16 -> FP32 widening copy (the drafter widens o_proj / down_proj before their conv).
void dflash_h2f( const backend::half_t* in, float* out, int n, backend::stream_t stream = nullptr );

// x *= s over n FP32 values
void dflash_scale_f32( float* x, int n, float s, backend::stream_t stream = nullptr );

// The DFlash v1 draft: out[0] = *d_anchor, out[1 + i] = ix[( 1 + i ) * k] (the best merged candidate of block row 1 + i), i < rows
void dflash_argmax_draft( const int* ix, int k, const int* d_anchor, int* out, int rows, backend::stream_t stream = nullptr );

// The walk over staged codebook rows instead of whole codebooks (a tensor-parallel drafter keeps its vocabulary shard of each codebook): rank
// d's stage holds, per codebook, the rows of its own candidates in the order of its local top-k (part_ix rank d, part_rows rows of 16) and
// then the anchor's predecessor row when its shard holds the anchor. Row j of rank d's book b (0 predecessor, 1 successor) is
// stage[( ( d * 2 + b ) * stage_rows + j ) * rank]; the walk finds each merged candidate among the ranks' local ids
struct WalkStage {
	const int* part_ix = nullptr;   // [ranks, part_rows * 16] the ranks' local candidate ids (the merge's input)
	int ranks = 0;
	int part_rows = 0;
	int stage_rows = 0;             // part_rows * 16 + 1
	int row0 = 0;                   // the part_ix row of walk step 0 (the walk starts at block row 1)
	int anchor_rank = 0;            // the rank whose stage holds the anchor's predecessor row
};

// Stages a rank's codebook rows for the walk (WalkStage): the predecessor and successor rows of the n local candidates cand ([n] global ids,
// all inside the shard [book_off, book_off + book_cols) whose rows pred_cb / succ_cb hold) at rows 0..n-1 of the stage's two books, and
// the anchor's predecessor row at row n when the shard holds it
void dflash2_stage_book_rows( const backend::half_t* pred_cb, const backend::half_t* succ_cb, int book_off, int book_cols, const int* cand, int n, int anchor,
	backend::half_t* stage, int rank, backend::stream_t stream = nullptr );

// Pure CUDA candidate selector walk (greedy chained walk). With `stage`, pred_cb and succ_cb are both the stage base (WalkStage)
void dflash2_selector_walk(
	const float* unary,       // [bsz, rows, k]
	const int* cands,          // [bsz, rows, k]
	const backend::half_t* gate,          // [bsz, rows, rank]
	const backend::half_t* pred_cb,       // [vocab, rank]
	const backend::half_t* succ_cb,       // [vocab, rank]
	const int* anchor,         // [bsz]
	int* out_tokens,           // [bsz, rows + 1] (out[0] = anchor, out[1..rows] = draft tokens)
	float* conf,               // [bsz, rows + 1] or nullptr
	int bsz,
	int rows,
	int k,
	int rank,
	backend::stream_t stream = nullptr,
	const WalkStage* stage = nullptr
);

// Pure CUDA Top-K extraction from logits
void dflash2_topk(
	const backend::half_t* logits,
	int bsz,
	int rows,
	int vocab,
	int k,
	float* values,
	int* indices,
	float scale = 1.0f,
	float softcap = 0.0f,
	backend::stream_t stream = nullptr
);

// Per-row top-k over a *vocabulary shard*: scans the first `columns` entries of each row, whose
// stride is `row_stride` (the padded shard width), and adds `index_offset` so the winner is a global
// token id. The scratch is caller-owned, so this is safe inside a CUDA graph and per device, unlike
// dflash2_topk's process-global lazily-allocated scratch.
// Device-side argmax across vocabulary shards (the MTP draft chain, no host round trip per step). pack writes this rank's winner of one row
// (idx[0], a global token id, and val[0], a logit read from FP16) into its three slots of a [1, width] FP16 row whose other slots it zeroes:
// the logit, then the id as two 11-bit halves, all exact in FP16, so an all-reduce of the row hands every rank every rank's winner. pick takes
// the largest logit over `ranks` slots, ties to the lower id as ModelCluster::sample does, into tok[0] and out[step].
void shard_argmax_pack( const int* idx, const float* val, backend::half_t* row, int rank, int width, backend::stream_t stream );
void shard_argmax_pick( const backend::half_t* row, int ranks, int* tok, int* out, int step, backend::stream_t stream );

// Per row: the max of the shard's first `columns` logits and the sum of exp( x - max ), written as out[2 * row] and out[2 * row + 1]
void logits_lse_shard( const backend::half_t* logits, int rows, int row_stride, int columns, float* out, backend::stream_t stream );

void dflash2_topk_shard(
	const backend::half_t* logits,
	int rows,
	int row_stride,
	int columns,
	int k,
	float* values,
	int* indices,
	int index_offset,
	float* part_v,
	int* part_ix,
	int* counters,
	backend::stream_t stream = nullptr
);

// Up to kDFlashGatherMax copies in one launch (16-byte aligned, sizes multiples of 16), any source a peer's memory (peer access enabled): the
// ranks' candidates and codebook rows to rank 0, where each peer copy through the copy engines cost ~15 us of setup
constexpr int kDFlashGatherMax = 16;
struct DFlashCopy { void* dst; const void* src; size_t bytes; };
bool dflash_gather( const DFlashCopy* copies, int count, backend::stream_t stream = nullptr );

// Merge the per-rank local top-k into the global top-k, per row. part_vals/part_ix are
// [tp_size, part_rows, 16] (rows of them used, k per row); out_vals/out_ix are [rows, k]. Exact, not a heuristic: a rank's local top-k is
// a superset of the global top-k restricted to that shard, so the union contains the answer.
void dflash2_topk_merge(
	const float* part_vals,
	const int* part_ix,
	int tp_size,
	int rows,
	int k,
	float* out_vals,
	int* out_ix,
	int part_rows = 16,
	backend::stream_t stream = nullptr
);

// FP16 GEMV for decode rows over a narrow weight (out[m, n] = sum_k w[n, k] * x[m, k], m <= 8, k a multiple of 32 up to 6144): S = 4 warps a column, each a
// contiguous quarter of k with all of its loads issued at once, their sums added in warp order (a row's sums do not depend on m). Keeps a few
// thousand warps in flight where dflash_f16_gemv_nt's one warp a column leaves a narrow weight's loads latency-bound; another order of sums
void dflash_f16_gemv_splitk( const backend::half_t* w, const backend::half_t* x, backend::half_t* out, int m, int n, int k, backend::stream_t stream = nullptr );
// The same sums kept in FP32 (router logits)
void dflash_f16_gemv_splitk_f32( const backend::half_t* w, const backend::half_t* x, float* out, int m, int n, int k, backend::stream_t stream = nullptr );
bool dflash_f16_gemv_splitk_ok( int m, int k );

// Plain FP16 GEMV, out[m, n] = sum_k w[n, k] * x[m, k], for up to 8 rows. The drafter's conv kernel
// projections and the selector's hidden projection are plain FP16 in the checkpoint, not trellis.
void dflash_f16_gemv_nt(
	const backend::half_t* w,
	const backend::half_t* x,
	backend::half_t* out,
	int m,
	int n,
	int k,
	backend::stream_t stream = nullptr
);

// Up to kDFlashRowsMax FP16 projections of the same rows (x [m <= 8, k], k % 8 == 0; w [n, k] as dflash_f16_gemv_nt's) in one launch: a
// group of warps splits k for 4 columns, each column's sum reduced in the warp (halving) and over the warps in order. swiglu: two projections
// of equal width (gate, up) written as silu(gate) * up into the first's out (both rounded to FP16 first, as SwiGLU::forward reads them)
constexpr int kDFlashRowsMax = 10;
struct DFlashRowsProj { const backend::half_t* w; backend::half_t* out; int n; };
void dflash_f16_rows( const DFlashRowsProj* proj, int count, const backend::half_t* x, int m, int k, bool swiglu, backend::stream_t stream = nullptr );

// RMSNorm with the residual split the reference uses: sum = x + residual_in, normed = rmsnorm(sum) *
// (weight + constant_bias), residual_out = sum. residual_out is FP32.
void dflash_rmsnorm_residual(
	const pod::TensorView& x,
	const pod::TensorView& residual_in,
	const pod::TensorView& weight,
	pod::TensorView& normed_out,
	pod::TensorView& residual_out,
	int rows,
	float eps,
	float constant_bias,
	backend::stream_t stream = nullptr
);

// Per-head RMSNorm then NeoX RoPE, in place, on the drafter's Q or K tensor. `pairs` is
// head_dim*rotary_fraction/2; dims at or past 2*pairs pass through unrotated. The rotation of position pos0 + row is computed in
// the kernel from rope_theta (engine::math::rope_cos_sin), so no table is kept.
void dflash_qk_norm_rope(
	backend::half_t* x,
	const backend::half_t* weight,
	float rope_theta,
	int rows,
	int heads,
	int head_dim,
	int pairs,
	int pos0,
	float eps,
	float constant_bias,
	backend::stream_t stream = nullptr,
	const int* pos0_dev = nullptr   // the position from the device instead (graph replays)
);

// The block's q heads and k heads through dflash_qk_norm_rope and the k and v rows into one layer of the context cache (dflash_cache_store at
// slot0 + row, wrapped at ring when ring > 0) in one launch: q in place (none with q_heads 0), k and v (separate [rows, kv_heads, head_dim] buffers)
// only into the caches
void dflash_qkv_rope_store( backend::half_t* q, const backend::half_t* q_norm, int q_heads, const backend::half_t* k, const backend::half_t* k_norm,
	const backend::half_t* v, int kv_heads, int head_dim, int pairs, int rows, float rope_theta, int pos0, const int* pos0_dev, float eps, float constant_bias,
	backend::half_t* kcache, backend::half_t* vcache, int slot0, int layer, int stride_slot, int stride_layer, int ring, backend::stream_t stream = nullptr );

// GQA small-query attention for the drafter block: `rows` queries against `nctx` context slots
// starting at `first_ctx`, plus the block's own `rows` K/V starting at cache slot `own_slot`.
// Non-causal within the block; the caller windows the context via first_ctx/nctx.
void dflash_attn(
	const backend::half_t* q,
	const backend::half_t* kcache,
	const backend::half_t* vcache,
	backend::half_t* out,
	int rows,
	int q_heads,
	int kv_heads,
	int head_dim,
	int nctx,
	int first_ctx,
	int ring_slots,
	int ctx_layer,
	int stride_slot,
	int stride_layer,
	int stride_head,
	int own_slot,
	// First block row that contributes a key. 1 leaves the anchor to the context (its K/V comes from
	// the target's taps); 0 lets row 0 supply the anchor itself. See DFlashSpeculator::draft_backbone.
	int own_first_row = 1,
	backend::stream_t stream = nullptr,
	int causal = 0,   // 1: row r sees the block's own rows up to r only (the context stays whole)
	const int* ctx_dev = nullptr   // graph replays: nctx and first_ctx from the device ([2]), the split derived there (CUDA split kernel shapes)
);

// The same attention through the one-block-per-(row, head) scalar kernel (what dflash_attn falls back to for shapes the split kernel does not cover);
// the parity test compares the two
void dflash_attn_scalar(
	const backend::half_t* q, const backend::half_t* kcache, const backend::half_t* vcache, backend::half_t* out,
	int rows, int q_heads, int kv_heads, int head_dim, int nctx, int first_ctx, int ring_slots, int ctx_layer,
	int stride_slot, int stride_layer, int stride_head, int own_slot, int own_first_row = 1, backend::stream_t stream = nullptr, int causal = 0
);

// Take one side out of a conv kernel projection's [rows, 2*taps*groups] output and reinterpret it as
// the [rows, taps, groups] the grouped conv indexes. Side 0 is the sandwich's entry side, side 1 its
// exit side; the projection emits both contiguously.
void dflash_conv_side_split(
	float* side,
	const backend::half_t* proj,
	int rows,
	int taps,
	int groups,
	int side_idx,
	backend::stream_t stream = nullptr
);

// Scatter a [n, heads*head_dim] projection into one layer of the ring-shaped context cache.
void dflash_cache_store(
	backend::half_t* cache,
	const backend::half_t* src,
	int n,
	int heads,
	int head_dim,
	int slot0,
	int ring_slots,
	int layer,
	int stride_slot,
	int stride_layer,
	backend::stream_t stream = nullptr
);

// Columns one dflash2_topk block-tile covers (TOPK_THREADS * 16); sizes the split-partial scratch.
static constexpr int kDflashTopkTile = 4096;

class DFlashSpeculator {
public:
	DFlashSpeculator();

	// Collective ring used for the backbone's all-reduces/all-gather when tp_size > 1 (the cluster's ring for
	// this rank; the same ring the target forward uses, driven in the same order on every rank).
	void set_ring( engine::comm::CollectiveRing* ring ) { ring_ = ring; }

	// Number of target LM-head ranks that contribute a candidate slice to the merge. The drafter's own
	// tp_size is 1 while the head is sharded, so the merge staging cannot be sized from tp_size_.
	void set_candidate_ranks( int ranks ) { cand_ranks_ = MAX( ranks, 1 ); }
	// The columns of each tap row this rank's ring keeps (DraftHooks::tap_slice), before load_weights: a rank's share of a sharded ring makes fc
	// row-parallel over those columns (each rank projects its own, the partial sums are all-reduced)
	void set_tap_slice( const TapSlice& slice ) { tap_slice_ = slice; }
	// The rows of the target head's vocabulary shard (DraftHooks::shard_offset / shard_real_cols), before init: a tensor-parallel drafter keeps
	// those rows of each selector codebook instead of rank 0 keeping them whole. Every rank then stages the rows of its own candidates
	// (stage_book_rows), rank 0 collects the stages (book_stage) and the walk reads them there
	void set_vocab_shard( int offset, int cols ) {
		book_off_ = offset;
		book_cols_ = cols;
	}
	bool books_sharded() const { return books_sharded_; }
	// This rank's stage of the round: the codebook rows of its local candidates cand_idx ([kDraftM, kDraftTopK] global ids) and of the anchor
	void stage_book_rows( const int* cand_idx, int anchor, backend::stream_t stream = nullptr );
	// Rank d's stage in rank 0's collection (rank 0's own is d = 0; another rank has only its own, d = 0)
	backend::half_t* book_stage( int d ) { return book_stage_.ptr<backend::half_t>() + static_cast<size_t>( d ) * book_stage_elems(); }
	size_t book_stage_elems() const { return static_cast<size_t>( 2 ) * stage_rows_ * config_.selector_rank; }
	// The rank whose stage holds the anchor's predecessor row (the owner of its vocabulary shard), for the next walk
	void set_walk_anchor_rank( int d ) { anchor_rank_ = d; }
	~DFlashSpeculator();

	bool init(
		const pod::DFlashConfig& config,
		int device,
		pod::MemoryArena& arena,
		backend::stream_t stream = nullptr,
		int rank = 0,
		int tp_size = 1
	);

	bool load_weights( const char* model_dir, backend::stream_t stream = nullptr );

	// ---- The real draft round, split so the per-row candidate top-k can cross the interconnect ----
	//
	// The drafter's hidden states are produced by the backbone, and each row's candidate set is the
	// top-k of that row's hidden state through the *target's* vocabulary-parallel LM head. So the
	// candidate top-k cannot happen before the backbone, and needs every rank's head shard. Hence:
	//
	//   draft_backbone()  -> drafter hidden [rows, hidden]
	//   (caller)          -> per-rank LM head + shard top-k, peer-copy back, merge
	//   draft_select()    -> selector gate projection + bilinear lattice walk -> tokens + conf
	//
	// The runner (DFlash2Runner) drives these three steps.

	// Runs the backbone for one draft block [anchor, mask x (block_size - 1)] and leaves its output in
	// draft_hidden(). `tapped_states` is the target's position-indexed tap ring (capacity taps_cap);
	// only the positions not yet ingested are projected into the drafter's context KV.
	void draft_backbone(
		const pod::TensorView& embed_table,
		int anchor_token,
		const backend::half_t* tapped_states,
		int block_pos0,
		int taps_cap,
		backend::stream_t stream = nullptr
	);

	// Selector gate = the candidate selector's hidden projection of the drafter's output, for the first
	// `rows` rows. Written to d_gate_ as [rows, selector_rank].
	void project_gate( int rows, backend::stream_t stream = nullptr );

	// Seeds the walk with the anchor token (its step-0 predecessor).
	void set_walk_anchor( int anchor, backend::stream_t stream = nullptr );

	// Contexts: the projected context (the K/V ring, its fill level, KV length and ingested count) belongs to one slot. With set_contexts( n ) before
	// init the speculator keeps n of them and set_context( i ) switches the one the next draft_backbone reads and extends; reset_context drops the
	// selected one. The scratch is shared, so only one context drafts at a time.
	void set_contexts( int n ) { num_contexts_ = MAX( n, 1 ); }
	void set_context( int i ) {
		if ( i == ctx_cur_ || i < 0 || i >= static_cast<int>( ctxs_.size() ) ) return;
		ctxs_[ctx_cur_].kv_len = kv_len_;
		ctxs_[ctx_cur_].ingested = ctx_ingested_;
		ctx_cur_ = i;
		drafter_k_ = ctxs_[i].k;
		drafter_v_ = ctxs_[i].v;
		kv_len_ = ctxs_[i].kv_len;
		ctx_ingested_ = ctxs_[i].ingested;
	}

	// Drop the projected context (the selected one's ring fill level, KV length and ingested count).
	// Called when a slot claims the drafter.
	void reset_context() {
		ctx_ingested_ = 0;
		kv_len_ = 0;
	}

	// Prefill: the tapped positions [ingested, upto) go into the drafter's context now (a drafter with a full-attention layer keeps a
	// prompt longer than the tap ring that way); wants_prefill_context() says whether the drafter benefits
	void prefill_context( const backend::half_t* tapped_states, int upto, int taps_cap, backend::stream_t stream = nullptr );
	bool wants_prefill_context() const { return kv_per_layer_; }

	void draft_select(
		const float* vals,
		const int* ix,
		int rows,
		backend::stream_t stream = nullptr
	);

	const pod::TensorView& draft_hidden() const { return draft_hidden_; }

	// Merge staging for the distributed per-row top-k. Rank d's [rows, k] local top-k lands at
	// base + d * rows * k, and the merge reduces those tp_size * k candidates to the global top-k, written past them (the walk over staged
	// codebook rows still reads the ranks' local ids).
	float* merged_cand_values_ptr( int d ) { return merge_vals_.ptr<float>() + static_cast<size_t>( d ) * merge_stride(); }
	int* merged_cand_indices_ptr( int d ) { return merge_ix_.ptr<int>() + static_cast<size_t>( d ) * merge_stride(); }
	float* merged_final_values_ptr() { return merged_cand_values_ptr( cand_ranks_ ); }
	int* merged_final_indices_ptr() { return merged_cand_indices_ptr( cand_ranks_ ); }
	int merge_stride() const { return config_.block_size * config_.selector_top_k; }

	// One draft round of the drafter backbone.
	//
	// Stage 1, context: the `n_ctx` most recent target positions arrive as their 5 tapped hidden
	// states, are compressed by fc (5*hidden -> hidden) and hidden_norm, then projected by every
	// layer's own k_proj/v_proj into the drafter's ring-shaped context KV cache. The drafter therefore
	// attends to the real target context instead of re-reading the target's KV cache.
	//
	// Stage 2, block: embed the `rows` input ids (row 0 the anchor, the rest the mask token) with the
	// *target's* embedding table, then run num_hidden_layers x (RMSNorm with residual split, grouped
	// dynamic conv, GQA attention, dynamic conv, RMSNorm with residual split, dynamic conv, SwiGLU
	// MLP, dynamic conv), then the final norm. Writes [rows, hidden].
	//
	// `tapped_states` is [n_ctx, 5*hidden] FP16 and `d_input_ids` is [rows] int, both device pointers.
	// Positions are absolute; `ctx_pos0` is the absolute position of the first context row and
	// `block_pos0` that of block row 0.
	// Parity tests install dense weights and read internals through DFlashTestAccess (below); the
	// engine never does.
	friend struct DFlashTestAccess;

	void ingest_context( const backend::half_t* tapped_states, int n_ctx, int ctx_pos0, int taps_ring_cap, backend::stream_t stream );
	void block_stage( const pod::TensorView& embed_table, const int* d_input_ids, int rows, int block_pos0, pod::TensorView& hidden_out,
		backend::stream_t stream, bool dev );

	void forward_backbone(
		const pod::TensorView& embed_table,
		const int* d_input_ids,
		int rows,
		const backend::half_t* tapped_states,
		int n_ctx,
		int ctx_pos0,
		int block_pos0,
		pod::TensorView& hidden_out,
		backend::stream_t stream = nullptr,
		int taps_ring_cap = 0
	);

	// Walk output: [anchor, d1..d7] tokens and per-step winning-candidate mass
	int* d_draft_tokens() { return d_draft_tokens_; }
	const int* d_draft_tokens() const { return d_draft_tokens_; }
	float* d_conf() { return d_conf_; }
	const float* d_conf() const { return d_conf_; }

	const pod::DFlashConfig& config() const { return config_; }

	void destroy();

private:
	pod::DFlashConfig config_;
	int device_;
	pod::MemoryArena* arena_;
	engine::modules::HessianSet hess_;   // option dflash_hessian_dir: input Hessians of the projections (layers 0..L-1: sites 0 q, 1 k / v, 2 o per rank, 3 gate / up, 4 down per rank; layer L site 0 = fc), written by destroy()
	bool initialized_;
	bool weights_loaded_;
	int rank_ = 0;
	int tp_size_ = 1;
	engine::comm::CollectiveRing* ring_ = nullptr;

	// Weights loaded via SafeTensorsRepo
	pod::LinearWeight fc_;
	bool fc_sharded_ = false;   // fc column-parallel across the drafter's ranks (otherwise whole on every rank)
	bool fc_rows_ = false;      // fc row-parallel over this rank's columns of a sharded tap ring
	TapSlice tap_slice_;        // unset: the taps arrive as whole rows
	pod::TensorView fc_norm_;
	pod::TensorView pred_codebook_;   // [vocab, selector_rank], or the rows of this rank's vocabulary shard (books_sharded_)
	pod::TensorView succ_codebook_;
	int book_off_ = 0, book_cols_ = 0;
	bool books_sharded_ = false;
	int stage_rows_ = 0;              // kDraftM * kDraftTopK + 1 (WalkStage::stage_rows)
	pod::TensorView book_stage_;      // [ranks (rank 0) or 1, 2, stage_rows_, selector_rank]
	int anchor_rank_ = 0;
	pod::LinearWeight hidden_proj_;
	pod::TensorView hidden_proj_w_;    // [rank, hidden] plain FP16, selector gate projection
	DFlashLayer layers_[8];        // num_hidden_layers of them are valid
	pod::TensorView hidden_norm_;
	pod::TensorView final_norm_;
	pod::TensorView embed_for_test_{};   // test-only, see DFlashTestAccess

	// Drafter KV cache, written from the fc projection of the tapped target states before the
	// backbone runs, exactly as the reference implementations do: the drafter attends to the real
	// target context rather than re-reading the target's KV cache. Context occupies a ring of
	// ring_len_ slots; the block's own transient K/V occupy the reserved tail from own_slot_.
	pod::TensorView drafter_k_;     // [ring_len + block_size, num_layers, kv_heads_local, head_dim]; the selected context's
	pod::TensorView drafter_v_;
	struct Ctx {
		pod::TensorView k, v;
		int kv_len = 0, ingested = 0;   // the counters of a context that is not selected
	};
	std::vector<Ctx> ctxs_;
	int num_contexts_ = 1;
	int ctx_cur_ = 0;

	// Pointers allocated once at boot in static arena
	int cand_ranks_ = 1;         // contributing target-head ranks for the candidate merge

	int* d_draft_tokens_;       // [8]: anchor at [0], 7 draft tokens at [1..7]
	int* d_anchor_ = nullptr;    // [1]: walk seed, distinct from the walk's own output
	int* d_round_ = nullptr;     // [1 + 2 * layers]: the block position, then each layer's visible context length and first ring slot (graph replays)
	std::vector<std::unique_ptr<engine::core::GraphCache>> block_graphs_;   // the block stage per context (its KV ring is captured)
	float* d_conf_;             // [8]
	int* d_input_ids_;          // [8] backbone input ids (row 0 = anchor, rest = mask)

	// Scratch buffers for drafting
	pod::TensorView draft_projected_; // [1, hidden]
	pod::TensorView draft_hidden_;  // [M, hidden] drafter output hidden states for the current block
	pod::TensorView merge_vals_;    // [tp_size * rows * k] float
	pod::TensorView merge_ix_;     // [tp_size * rows * k] int
	pod::TensorView draft_dyn_;     // [1, 8, 2, groups]
	float* d_topk_values_;          // [7, 16]
	int* d_topk_indices_;           // [7, 16]
	float* d_topk_part_v_;          // [7 * 32 * 16]
	int* d_topk_part_ix_;           // [7 * 32 * 16]
	int* d_topk_counters_;          // [7]
	backend::half_t* d_gate_;                  // [7, 256]
	// Backbone activation scratch. Sized for block_size rows and this rank's shard widths; the
	// residual stream is always full width and replicated.
	pod::TensorView bb_residual_;   // [8, hidden] FP32
	pod::TensorView bb_normed_;     // [8, hidden] FP16
	pod::TensorView bb_stage_;      // [8, hidden] FP16 conv / attention staging

	pod::TensorView bb_stage_h_;     // [8, hidden] FP16 staging for the two convs fed by a normalized hidden
	pod::TensorView bb_stage_f32_;  // [8, hidden] FP32 carrier for conv outputs that can exceed FP16 range
	pod::TensorView bb_attn_out_;   // [8, hidden] FP16
	pod::TensorView bb_hidden_;     // [8, hidden] FP16 final normed hidden
	pod::TensorView bb_o_proj_;     // [8, hidden] FP16 o_proj output, before any all-reduce
	pod::TensorView bb_q_, bb_k_, bb_v_;   // [8, heads_local, head_dim]
	pod::TensorView bb_kv_stage_;   // [8, kv_heads_local * head_dim] before the cache scatter
	pod::TensorView bb_ffn_gate_, bb_ffn_up_, bb_ffn_mlp_;  // [8, intermediate_local]
	pod::TensorView bb_dyn_a_, bb_dyn_m_;     // [8, conv_proj_out] FP16, before the side split
	pod::TensorView bb_coef_a0_, bb_coef_a1_;  // [8, taps, groups] FP32, attention-conv sides
	pod::TensorView bb_coef_m0_, bb_coef_m1_;  // [8, taps, groups] FP32, mlp-conv sides
	pod::TensorView bb_ctx_fc_;     // [CTX_CHUNK, hidden] FP16 fc output of the context rows
	pod::TensorView bb_ctx_normed_; // [CTX_CHUNK, hidden] FP16
	pod::TensorView bb_ctx_resid_;  // [CTX_CHUNK, hidden] FP32, discarded
	// The projected context is a ring of ring_len_ slots (ingested row i in slot i % ring_len_); the block's own transient K/V live in
	// the reserved tail starting at own_slot_.
	int ring_len_ = 0;
	// DFlash v1: every layer has a ring of its own inside drafter_k_ / drafter_v_ ([ring_l + block_size, kv_heads_local, head_dim] at
	// element offset kv_off_[l]): sliding_window slots for a sliding layer, max_ctx for a full-attention one. Otherwise all layers share
	// the [ring_len + block_size, layers, kv_heads_local, head_dim] layout.
	bool kv_per_layer_ = false;
	size_t kv_off_[8] = {};
	int ring_l_[8] = {};
	struct LayerKV {
		backend::half_t* k;
		backend::half_t* v;
		int ring;          // context slots; the block's own rows follow at slot `ring`
		int layer;         // the layer index the cache kernels take (0 with a ring per layer)
		int stride_slot;
		int stride_layer;
	};
	LayerKV layer_kv( int l ) const;
	int kv_len_ = 0;
	int ctx_ingested_ = 0;       // target positions already projected into the drafter's KV ring
	int own_slot_ = 0;

	// First block row that contributes an attention key. 1 leaves the anchor's position to the
	// context (its K/V comes from the target's taps); 0 lets row 0 supply the anchor from the
	// drafter's own embedding. Chosen per round in draft_backbone; see EXL3_DFLASH2_ANCHORKV.
	int own_first_row_ = 1;
	int ctx_chunk_ = 0;
};

// Test-only access: installs dense FP16 layer weights, the context stage's `fc` / `hidden_norm`
// and the embedding table directly (bypassing the checkpoint) so a parity test can build a small
// backbone it can also evaluate on the CPU, and exposes the block ids and KV cache for checks.
struct DFlashTestAccess {
	static void set_dense_weights( DFlashSpeculator& s, const DFlashLayer* layers, const pod::TensorView& final_norm ) {
		for ( int l = 0; l < s.config_.num_hidden_layers; ++l ) s.layers_[l] = layers[l];
		s.final_norm_ = final_norm;
		s.weights_loaded_ = true;
	}
	static void set_context_weights( DFlashSpeculator& s, const pod::LinearWeight& fc, const pod::TensorView& fc_norm ) {
		s.fc_ = fc;
		s.fc_norm_ = fc_norm;
	}
	static int* input_ids( DFlashSpeculator& s ) { return s.d_input_ids_; }
	static void set_embed( DFlashSpeculator& s, const pod::TensorView& t ) { s.embed_for_test_ = t; }
	static const pod::TensorView& embed( const DFlashSpeculator& s ) { return s.embed_for_test_; }
	static void* cache_k( DFlashSpeculator& s ) { return s.drafter_k_.data; }
	static void* cache_v( DFlashSpeculator& s ) { return s.drafter_v_.data; }
};

} // namespace engine::spec
