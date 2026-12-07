#include "engine/spec/dflash.h"
#include "engine/runtime/options.h"
#include "engine/core/log.h"
#include "engine/modules/norm.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/embedding.h"
#include "engine/modules/linear.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <chrono>
#include <cstring>

namespace engine::spec {

// ---------------------------------------------------------------------------
// DFlashSpeculator Implementation
// ---------------------------------------------------------------------------

DFlashSpeculator::DFlashSpeculator()
	: device_{ 0 }
	, arena_{ nullptr }
	, initialized_{ false }
	, weights_loaded_{ false }
	, rank_{ 0 }
	, tp_size_{ 1 }
	, d_draft_tokens_{ nullptr }
	, d_conf_{ nullptr }
	, d_input_ids_{ nullptr }
	, d_topk_values_{ nullptr }
	, d_topk_indices_{ nullptr }
	, d_topk_part_v_{ nullptr }
	, d_topk_part_ix_{ nullptr }
	, d_topk_counters_{ nullptr }
	, d_gate_{ nullptr }
{
}

DFlashSpeculator::~DFlashSpeculator() {
	destroy();
}

bool DFlashSpeculator::init(
	const pod::DFlashConfig& config,
	int device,
	pod::MemoryArena& arena,
	cudaStream_t stream,
	int rank,
	int tp_size
) {
	config_ = config;
	device_ = device;
	arena_ = &arena;
	rank_ = rank;
	tp_size_ = tp_size;
	(void) stream;

	CUDA_CHECK( cudaSetDevice( device_ ) );

	int M = config_.block_size; // 8
	int K = M - 1;              // 7
	int top_k = config_.selector_top_k;
	const int sel_rank = config_.selector_rank;
	const int H = config_.hidden_size;
	const int TP = tp_size_;
	const int q_heads_local = config_.num_q_heads / TP;
	const int kv_heads_local = config_.kv_heads_local( TP );
	const int inter_local = config_.intermediate_size / TP;
	const int groups = config_.conv_groups();
	const int proj_out = config_.conv_proj_out();
	ENGINE_ASSERT( config_.num_hidden_layers >= 1 && config_.num_hidden_layers <= 8 && config_.num_target_layer_ids <= 8, "DFlashSpeculator::init: at most 8 drafter layers and 8 taps" );
	// fewer KV heads than ranks: each rank keeps the KV head its query heads read (its query heads within one GQA group)
	ENGINE_ASSERT( config_.num_q_heads % TP == 0 && ( config_.num_kv_heads % TP == 0 || ( TP % config_.num_kv_heads == 0
		&& ( config_.num_q_heads / config_.num_kv_heads ) % q_heads_local == 0 ) ) && config_.intermediate_size % TP == 0 && H % TP == 0,
		"DFlashSpeculator::init: TP size must divide the query heads and the intermediate size, and divide or be divided by the KV heads" );

	// 1. Allocate device execution buffers in static arena
	d_draft_tokens_ = static_cast<int*>( engine::core::arena_alloc( arena, M * sizeof( int ) ) );
	// The walk seeds itself from the anchor token and then overwrites d_draft_tokens_, so the anchor
	// needs its own slot; aliasing them fed the walk its own uninitialized output.
	d_anchor_ = static_cast<int*>( engine::core::arena_alloc( arena, sizeof( int ) ) );
	d_round_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( 1 + 2 * config_.num_hidden_layers ) * sizeof( int ) ) );
	d_conf_ = static_cast<float*>( engine::core::arena_alloc( arena, M * sizeof( float ) ) );
	d_input_ids_ = static_cast<int*>( engine::core::arena_alloc( arena, M * sizeof( int ) ) );
	CUDA_CHECK( cudaMemsetAsync( d_input_ids_, 0, M * sizeof( int ), 0 ) );

	// 2. Scratch buffers for selector top-k & walk
	int splits = ( config_.vocab_size + kDflashTopkTile - 1 ) / kDflashTopkTile;
	// block_size rows, not K. The LM head's fast path only covers m in {1, 2, 4, 8}, so the
	// per-row candidate top-k runs on the full block and the walk drops the last row. Sizing these on K
	// overflowed by one row of values, one of indices and one of counters.
	int num_rows = M;

	d_topk_values_ = static_cast<float*>( engine::core::arena_alloc( arena, num_rows * top_k * sizeof( float ) ) );
	d_topk_indices_ = static_cast<int*>( engine::core::arena_alloc( arena, num_rows * top_k * sizeof( int ) ) );
	d_topk_part_v_ = static_cast<float*>( engine::core::arena_alloc( arena, num_rows * splits * top_k * sizeof( float ) ) );
	d_topk_part_ix_ = static_cast<int*>( engine::core::arena_alloc( arena, num_rows * splits * top_k * sizeof( int ) ) );
	d_topk_counters_ = static_cast<int*>( engine::core::arena_alloc( arena, num_rows * sizeof( int ) ) );
	d_gate_ = static_cast<half*>( engine::core::arena_alloc( arena, num_rows * sel_rank * sizeof( half ) ) );

	int h_shape[2] = { M, H };
	draft_hidden_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, h_shape, 2 );

	// Merge staging for the distributed per-row candidate top-k. Rank d's slice starts at d * rows * k
	// and every rank writes the same width, so the merge can walk them with one stride; the merged top-k follows the last rank's.
	{
		const int mr = M;
		// cand_ranks_, not tp_size_: the drafter runs unsharded on rank 0 while the target's head is
		// sharded, and sizing this from tp_size_ let rank 1's slice land on top of the index buffer.
		const int mel = ( cand_ranks_ + 1 ) * mr * top_k;
		int mv[1] = { mel };
		merge_vals_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, mv, 1 );
		merge_ix_ = engine::core::arena_alloc_tensor( arena, pod::DType::INT32, mv, 1 );
	}

	int proj_shape[2] = { 1, H };
	draft_projected_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, proj_shape, 2 );

	// 3. Backbone activation scratch, sized for block_size rows and this rank's shard widths. The
	// residual stream is always full width and replicated; only q/k/v and the MLP intermediate are
	// per-rank. Coeff holds the per-token per-group conv deltas for both sides of each sandwich.
	int res_shape[2] = { M, H };
	bb_residual_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, res_shape, 2 );
	bb_normed_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, res_shape, 2 );
	bb_attn_out_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, res_shape, 2 );
	bb_hidden_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, res_shape, 2 );

	int q_shape[3] = { M, q_heads_local, config_.head_dim };
	bb_q_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, q_shape, 3 );
	int kv_shape[3] = { M, kv_heads_local, config_.head_dim };
	bb_k_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_shape, 3 );
	bb_v_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_shape, 3 );

	int ffn_shape[2] = { M, inter_local };
	bb_ffn_gate_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ffn_shape, 2 );
	bb_ffn_up_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ffn_shape, 2 );
	bb_ffn_mlp_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ffn_shape, 2 );

	int dyn_shape[3] = { M, config_.conv_kernel_size, groups };
	draft_dyn_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, dyn_shape, 3 );
	// One coefficient tensor per conv side: [rows, taps, groups], split out of the projection's
	// 2*taps*groups output so the conv's (dyn[t, k, group]) indexing is direct.
	int coef_shape[3] = { M, config_.conv_kernel_size, groups };
	bb_coef_a0_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, coef_shape, 3 );
	bb_coef_a1_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, coef_shape, 3 );
	bb_coef_m0_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, coef_shape, 3 );
	bb_coef_m1_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, coef_shape, 3 );

	int dynproj_shape[2] = { M, proj_out };
	bb_dyn_a_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, dynproj_shape, 2 );
	bb_dyn_m_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, dynproj_shape, 2 );

	// q, k and v all stage through this buffer, and q is the widest: qh_local * head_dim columns
	// against kvh_local * head_dim for k and v. Sizing it on k/v alone overflows by the GQA ratio
	// (4x at the real config) and corrupts whatever the arena placed next.
	//
	// Rows: the context projection reuses this same buffer with up to ctx_chunk_ rows, which is 256
	// in production against block_size 8. Sizing on the block size alone overflows on any context
	// longer than the block.
	// 4. Drafter KV cache for the projected target context: a ring of sliding_window slots plus a
	// reserved tail of block_size slots for the current block's own transient K/V.
	ring_len_ = MIN( config_.sliding_window, 2048 );
	own_slot_ = ring_len_;
	for ( int l = 0; l < config_.num_hidden_layers; ++l ) kv_per_layer_ = kv_per_layer_ || config_.layer_full[l];

	// Chunk width for the context projection. 256 rows is fine in principle, but the Trellis fp16
	// path has a gemv fast path only for m in {1,2,4,8} and falls back to the cooperative GEMM
	// otherwise -- and that fallback is the one code path the block side never exercises. Keep the
	// chunk at 8 until the cooperative GEMM has its own parity gate.
	//
	// This has to be settled before any buffer sized from it: bb_kv_stage_ below takes MAX(M, ctx_chunk_)
	// rows because the context loop writes up to ctx_chunk_ rows into it, and the arena is a bump allocator
	// with no guard, so a short staging buffer would silently overwrite the buffers allocated after it.
	ctx_chunk_ = MIN( ring_len_, 256 );

	const int kv_stage_cols = MAX( q_heads_local * config_.head_dim, kv_heads_local * config_.head_dim );
	int kvflat_shape[2] = { MAX( M, ctx_chunk_ ), kv_stage_cols };
	bb_kv_stage_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kvflat_shape, 2 );
	bb_stage_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, res_shape, 2 );
	// Pre-attention and pre-MLP convs read a normalized hidden, so FP16 staging is safe there.
	bb_stage_h_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, res_shape, 2 );

	// FP32 carrier for the two conv outputs that can exceed FP16's range: the post-attention conv over
	// o_proj and the post-MLP conv over down_proj. Both feed a norm directly, so nothing downstream
	// needs them narrowed again.
	bb_stage_f32_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, res_shape, 2 );
	bb_o_proj_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, res_shape, 2 );

	const int kv_total = ring_len_ + M;
	int kv_cache_shape[4] = { kv_total, config_.num_hidden_layers, kv_heads_local, config_.head_dim };
	size_t kv_elems = static_cast<size_t>( kv_total ) * config_.num_hidden_layers * kv_heads_local * config_.head_dim;
	if ( kv_per_layer_ ) {
		// A ring per layer: the full-attention layers keep every context position
		ENGINE_ASSERT( config_.max_ctx > 0, "DFlashSpeculator::init: a full-attention drafter layer needs max_ctx" );
		kv_elems = 0;
		for ( int l = 0; l < config_.num_hidden_layers; ++l ) {
			ring_l_[l] = config_.layer_full[l] ? config_.max_ctx : ring_len_;
			kv_off_[l] = kv_elems;
			kv_elems += static_cast<size_t>( ring_l_[l] + M ) * kv_heads_local * config_.head_dim;
		}
		kv_cache_shape[0] = static_cast<int>( kv_elems / ( static_cast<size_t>( config_.num_hidden_layers ) * kv_heads_local * config_.head_dim ) ) + 1;
	}
	ctxs_.assign( static_cast<size_t>( num_contexts_ ), Ctx{} );
	for ( Ctx& c : ctxs_ ) {
		c.k = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_cache_shape, 4 );
		c.v = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_cache_shape, 4 );
	}
	ctx_cur_ = 0;
	drafter_k_ = ctxs_[0].k;
	drafter_v_ = ctxs_[0].v;
	kv_len_ = 0;

	int ctx_shape[2] = { ctx_chunk_, H };
	bb_ctx_fc_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ctx_shape, 2 );
	bb_ctx_normed_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ctx_shape, 2 );
	int ctx_res_shape[2] = { ctx_chunk_, H };
	bb_ctx_resid_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, ctx_res_shape, 2 );

	// Default dummy codebooks (for standalone benchmarks or tests without weights on disk). The walk runs on the output rank (0): it keeps
	// them whole unless the drafter is tensor-parallel, where every rank keeps the rows of its head's vocabulary shard and stages the rows
	// its candidates need each round. DFlash v1 has no selector.
	books_sharded_ = TP > 1 && book_cols_ > 0 && config_.version >= 2;
	if ( config_.version >= 2 && ( rank_ == 0 || books_sharded_ ) ) {
		int cb_shape[2] = { books_sharded_ ? book_cols_ : config_.vocab_size, sel_rank };
		pred_codebook_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, cb_shape, 2 );
		succ_codebook_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, cb_shape, 2 );
	}
	if ( books_sharded_ ) {
		stage_rows_ = M * top_k + 1;
		int st_shape[2] = { ( rank_ == 0 ? cand_ranks_ : 1 ) * 2 * stage_rows_, sel_rank };
		book_stage_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, st_shape, 2 );
	}

	if ( rank_ == 0 ) {
		const size_t kv_bytes = 2 * kv_elems * sizeof( half ) * ctxs_.size();
		const size_t book_bytes = pred_codebook_.data ? 2 * pred_codebook_.size_bytes() : 0;
		if ( engine::runtime::options().mem_log ) LOG_INFO( "[mem] drafter rank 0: KV ring %.0f MiB, selector codebooks %.0f MiB (%s)\n", kv_bytes / 1048576.0, book_bytes / 1048576.0,
			books_sharded_ ? "its vocabulary shard, every rank holds its own" : "rank 0 only" );
	}
	initialized_ = true;
	return true;
}

DFlashSpeculator::LayerKV DFlashSpeculator::layer_kv( int l ) const {
	const int kvh = config_.kv_heads_local( tp_size_ ), hd = config_.head_dim;
	half* k = static_cast<half*>( drafter_k_.data );
	half* v = static_cast<half*>( drafter_v_.data );
	if ( kv_per_layer_ ) return { k + kv_off_[l], v + kv_off_[l], ring_l_[l], 0, kvh * hd, 0 };
	return { k, v, ring_len_, l, config_.num_hidden_layers * kvh * hd, kvh * hd };
}


// One-hot rows c0..c0+R of the K x K identity: X[r][c0 + r] = 1
__global__ void identity_chunk_kernel( half* x, int K, int c0, int R ) {
	const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= (size_t) R * K ) return;
	const int r = (int) ( i / K ), c = (int) ( i % K );
	x[i] = __float2half( c == c0 + r ? 1.0f : 0.0f );
}

// dst[n][c0 + r] = src[r][n]: the chunk of W^T rows (Y = X W^T, X one-hot) back into the dense [N, K] layout
__global__ void transpose_chunk_kernel( const half* src, half* dst, int N, int K, int c0, int R ) {
	const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= (size_t) R * N ) return;
	const int r = (int) ( i / N ), n = (int) ( i % N );
	dst[(size_t) n * K + c0 + r] = src[i];
}

// Dense FP16 [N, K] weight from an EXL3 tensor, by pushing the identity through the same Linear path the model uses (so
// Hadamards, scales and the codebook come out exactly as at run time).
static size_t g_dense_proj_bytes = 0;   // FP16 projections dequantized at load (the [mem] startup line reports them)
static pod::TensorView dequant_dense( const pod::LinearWeight& lw, pod::MemoryArena& arena, cudaStream_t stream ) {
	ENGINE_ASSERT( lw.is_valid() && lw.type == pod::QuantType::TRELLIS, "dflash2: projection is not an EXL3 tensor" );
	const int K = lw.w1.shape[0]; // suh
	const int N = lw.w2.shape[0]; // svh
	const int shape[2] = { N, K };
	pod::TensorView dense = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shape, 2 );
	ENGINE_ASSERT( dense.data != nullptr, "dflash2: arena exhausted dequantizing a projection" );
	g_dense_proj_bytes += static_cast<size_t>( N ) * K * sizeof( half );
	constexpr int R = 256; // above the fused-GEMM row limit, so it takes the same dequantize + cuBLAS path as prefill
	half *x = nullptr, *y = nullptr;
	CUDA_CHECK( cudaMalloc( &x, (size_t) R * K * sizeof( half ) ) );
	CUDA_CHECK( cudaMalloc( &y, (size_t) R * N * sizeof( half ) ) );
	pod::TensorView xt = pod::make_tensor_2d( x, pod::DType::FP16, R, K );
	pod::TensorView yt = pod::make_tensor_2d( y, pod::DType::FP16, R, N );
	for ( int c0 = 0; c0 < K; c0 += R ) {
		const int rows = MIN( R, K - c0 );
		xt.shape[0] = rows;
		yt.shape[0] = rows;
		identity_chunk_kernel<<<(unsigned) ( ( (size_t) rows * K + 255 ) / 256 ), 256, 0, stream>>>( x, K, c0, rows );
		engine::modules::Linear::forward( xt, lw, yt, stream );
		transpose_chunk_kernel<<<(unsigned) ( ( (size_t) rows * N + 255 ) / 256 ), 256, 0, stream>>>( y, dense.ptr<half>(), N, K, c0, rows );
	}
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaFree( x ) );
	CUDA_CHECK( cudaFree( y ) );
	return dense;
}

// A projection the DFlash2 code runs as a plain FP16 GEMV ([N, K] weight): read as such from an unquantized checkpoint, or
// dequantized from the EXL3 tensors of a quantized one. These few projections are small and latency-bound, which is why
// they stay dense.
static pod::TensorView load_dense_proj(
	engine::loader::SafeTensorsRepo& repo,
	const char* base,
	pod::MemoryArena& arena,
	cudaStream_t stream
) {
	char key[256];
	std::snprintf( key, sizeof( key ), "%s.weight", base );
	if ( repo.find( key ) != nullptr ) return repo.load( key, arena, stream, pod::DType::FP16 );
	return dequant_dense( repo.load_linear( base, arena, 5, stream ), arena, stream );
}

// Loads one projection as a TP shard: column-parallel (slice_dim 1, splits out_features) for
// q/k/v/gate/up, row-parallel (slice_dim 0, splits in_features) for o_proj/down_proj. The full
// out_features value is the shape[0]*16 of the trellis tensor.
static pod::LinearWeight load_shard(
	engine::loader::SafeTensorsRepo& repo,
	const char* key,
	pod::MemoryArena& arena,
	int slice_dim,
	int rank,
	int tp_size,
	cudaStream_t stream
) {
	// draft_nvfp4: an unquantized drafter's projection quantized to NVFP4 here (round to nearest), for the skinny NVFP4 kernels
	char wkey[256];
	std::snprintf( wkey, sizeof( wkey ), "%s.weight", key );
	if ( engine::runtime::options().draft_nvfp4 && repo.find( wkey ) != nullptr )
		return repo.quantize_nvfp4_slice( key, arena, slice_dim == 1, tp_size <= 1 ? 0 : rank, tp_size <= 1 ? 1 : tp_size, 0, stream );
	if ( tp_size <= 1 ) return repo.load_linear( key, arena, 5, stream );
	return repo.load_linear_slice( key, arena, 5, slice_dim, rank, tp_size, stream );
}

bool DFlashSpeculator::load_weights( const char* model_dir, cudaStream_t stream ) {
	if ( !model_dir || !initialized_ ) return false;

	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir ) ) {
		return false;
	}

	CUDA_CHECK( cudaSetDevice( device_ ) );

	const int R = rank_;
	const int TP = tp_size_;
	const int H = config_.hidden_size;

	// Validate the geometry against the checkpoint before allocating anything.
	//
	// DFlashConfig's defaults happen to describe the Qwen3.8-27B-DFlash2 drafter, and ModelCluster
	// only sets hidden_size, vocab_size and block_size -- every other field falls through to those
	// defaults. A drafter for any other target would therefore load and run with Qwen geometry
	// instead of failing. Checking the shapes that actually determine kernel indexing (heads,
	// head_dim, intermediate, conv grouping, codebook rank) turns that into a loud failure.
	{
		const auto check = [&]( const char* key, int d0, int d1 ) {
			const pod::SafeTensorMeta* m = repo.find( key );
			ENGINE_ASSERT( m != nullptr, "dflash2 checkpoint is missing a required tensor" );
			ENGINE_ASSERT( m->ndim == 2 && m->shape[0] == d0 && m->shape[1] == d1,
				"dflash2 checkpoint geometry does not match DFlashConfig -- DFlashConfig is under-populated" );
		};
		const auto check1d = [&]( const char* key, int d0 ) {
			const pod::SafeTensorMeta* m = repo.find( key );
			ENGINE_ASSERT( m != nullptr, "dflash2 checkpoint is missing a required tensor" );
			ENGINE_ASSERT( m->ndim >= 1 && m->shape[0] == d0,
				"dflash2 checkpoint geometry does not match DFlashConfig -- DFlashConfig is under-populated" );
		};
		check1d( "layers.0.input_layernorm.weight", H );
		check1d( "layers.0.post_attention_layernorm.weight", H );
		check1d( "norm.weight", H );
		if ( config_.version < 2 ) {
			// DFlash v1: no selector
		}
		else if ( repo.find( "candidate_selector.hidden_projection.weight" ) != nullptr ) {
			check( "candidate_selector.hidden_projection.weight", config_.selector_rank, H );
		}
		else {
			const pod::SafeTensorMeta* sv = repo.find( "candidate_selector.hidden_projection.svh" );
			ENGINE_ASSERT( sv != nullptr && sv->shape[0] == config_.selector_rank, "dflash2 selector projection geometry does not match DFlashConfig" );
		}
		ENGINE_ASSERT( config_.version < 2 || ( repo.find( "candidate_selector.predecessor_codebook" ) != nullptr
			&& repo.find( "candidate_selector.successor_codebook" ) != nullptr ),
			"dflash2 checkpoint is missing the selector codebooks" );
		// The conv kernel_projection emits 2 * taps * groups columns; groups comes from the config's
		// conv_group_size, so a mismatch there means every coefficient is misindexed.
		ENGINE_ASSERT( config_.hidden_size % config_.conv_group_size == 0,
			"dflash2 conv_group_size does not divide hidden_size" );
		ENGINE_ASSERT( config_.num_q_heads % config_.num_kv_heads == 0,
			"dflash2 num_q_heads is not a multiple of num_kv_heads" );
	}
	const int L = config_.num_hidden_layers;

	// Context projection: the tapped target states (taps * H) -> H. Over a sharded tap ring it is row-parallel: rank R holds the input
	// columns its ring keeps ([R * cols, (R + 1) * cols) of the row, which the target sized to whole 128-wide Hadamard blocks) and the partial
	// outputs are all-reduced. Otherwise column-parallel on the output with an all-gather back to full width, so the 82 MB weight is a quarter
	// per rank instead of replicated; that only when every rank's slice is whole 128-wide Hadamard blocks (Gemma 4's 5376 / 4 = 1344 is not:
	// every rank then runs the whole fc)
	fc_rows_ = TP > 1 && !tap_slice_.whole();
	fc_sharded_ = !fc_rows_ && TP > 1 && ( H / TP ) % 128 == 0;
	if ( fc_rows_ ) {
		ENGINE_ASSERT( tap_slice_.cols * TP == config_.num_target_layer_ids * H && tap_slice_.col0 == R * tap_slice_.cols && engine::runtime::options().dflash_hessian_dir.empty(),
			"dflash2: a sharded tap ring is the rank's contiguous 1 / tp of every tap row (and no Hessian capture)" );
		fc_ = load_shard( repo, "fc", *arena_, 0, R, TP, stream );
	}
	else fc_ = load_shard( repo, "fc", *arena_, 1, R, fc_sharded_ ? TP : 1, stream );
	if ( fc_.type == pod::QuantType::TRELLIS && fc_.bits > 6 ) {
		// The 8-bit EXL3 fc has no fused-GEMM instantiation (only 2..6 bits are built); run it as the dense FP16 shard
		// an unquantized checkpoint would give.
		const pod::TensorView dense = dequant_dense( fc_, *arena_, stream );
		fc_ = pod::LinearWeight::make_fp16( pod::make_tensor_2d( dense.data, pod::DType::FP16, dense.shape[1], dense.shape[0] ) );
	}
	fc_norm_ = repo.load( "hidden_norm.weight", *arena_, stream, pod::DType::FP16 );
	final_norm_ = repo.load( "norm.weight", *arena_, stream, pod::DType::FP16 );

	// Candidate selector: the walk runs on the output rank (0); the codebooks are whole there, or every rank's vocabulary shard of them.
	if ( config_.version >= 2 && ( R == 0 || books_sharded_ ) ) {
		// into the codebooks init() reserved (a standalone run without weights keeps them as they are)
		auto into = [&]( const char* name, pod::TensorView& book ) {
			pod::MemoryArena in_book{ book.data, book.size_bytes(), 0, false };
			pod::MemoryArena& a = book.data ? in_book : *arena_;
			const pod::TensorView t = books_sharded_
				? pod::make_tensor_2d( repo.load_dense_rows_padded( name, a, book_off_, book_cols_, 0, stream ).w0.data, pod::DType::FP16, book_cols_, config_.selector_rank )
				: repo.load( name, a, stream, pod::DType::FP16 );
			ENGINE_ASSERT( !book.data || !t.data || t.data == book.data, "dflash2: a codebook does not fit the reserved one" );
			if ( t.data ) book = t;
		};
		into( "candidate_selector.predecessor_codebook", pred_codebook_ );
		into( "candidate_selector.successor_codebook", succ_codebook_ );		// The selector's hidden projection is a plain FP16 [rank, hidden] matrix, not a trellis tensor, so
		// it cannot go through load_linear. Stored as a raw weight for a small dedicated GEMV.
		if ( R == 0 ) hidden_proj_w_ = load_dense_proj( repo, "candidate_selector.hidden_projection", *arena_, stream );
	}

	// Backbone. The residual stream stays full width and replicated; only heads and the MLP
	// intermediate are split, so this is 10 all-reduces per draft round and no more.
	char key[256];
	for ( int i = 0; i < L; ++i ) {
		DFlashLayer& ly = layers_[i];

		std::snprintf( key, sizeof( key ), "layers.%d.input_layernorm.weight", i );
		ly.input_norm = repo.load( key, *arena_, stream, pod::DType::FP16 );
		std::snprintf( key, sizeof( key ), "layers.%d.post_attention_layernorm.weight", i );
		ly.post_attn_norm = repo.load( key, *arena_, stream, pod::DType::FP16 );

		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.q_proj", i );
		ly.q_proj = load_shard( repo, key, *arena_, 1, R, TP, stream );
		// k / v: this rank's KV heads (with fewer KV heads than ranks, the one its query heads read)
		const int kv_parts = MIN( TP, config_.num_kv_heads ), kv_part = config_.kv_head_first( R, TP ) / config_.kv_heads_local( TP );
		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.k_proj", i );
		ly.k_proj = load_shard( repo, key, *arena_, 1, kv_part, kv_parts, stream );
		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.v_proj", i );
		ly.v_proj = load_shard( repo, key, *arena_, 1, kv_part, kv_parts, stream );
		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.o_proj", i );
		ly.o_proj = load_shard( repo, key, *arena_, 0, R, TP, stream );

		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.q_norm.weight", i );
		ly.q_norm = repo.load( key, *arena_, stream, pod::DType::FP16 );
		std::snprintf( key, sizeof( key ), "layers.%d.self_attn.k_norm.weight", i );
		ly.k_norm = repo.load( key, *arena_, stream, pod::DType::FP16 );

		std::snprintf( key, sizeof( key ), "layers.%d.mlp.gate_proj", i );
		ly.gate_proj = load_shard( repo, key, *arena_, 1, R, TP, stream );
		std::snprintf( key, sizeof( key ), "layers.%d.mlp.up_proj", i );
		ly.up_proj = load_shard( repo, key, *arena_, 1, R, TP, stream );
		std::snprintf( key, sizeof( key ), "layers.%d.mlp.down_proj", i );
		ly.down_proj = load_shard( repo, key, *arena_, 0, R, TP, stream );

		// Sandwiched grouped dynamic convs: static per-tap per-channel base plus a plain FP16
		// projection emitting per-token per-group coefficients for both sides of the sandwich. DFlash v1 has none.
		std::snprintf( key, sizeof( key ), "layers.%d.attention_conv.base_kernel", i );
		if ( repo.find( key ) == nullptr ) continue;
		ly.attn_conv_base = repo.load( key, *arena_, stream, pod::DType::FP16 );
		std::snprintf( key, sizeof( key ), "layers.%d.mlp_conv.base_kernel", i );
		ly.mlp_conv_base = repo.load( key, *arena_, stream, pod::DType::FP16 );
		std::snprintf( key, sizeof( key ), "layers.%d.attention_conv.kernel_projection", i );
		ly.attn_conv_proj = load_dense_proj( repo, key, *arena_, stream );
		std::snprintf( key, sizeof( key ), "layers.%d.mlp_conv.kernel_projection", i );
		ly.mlp_conv_proj = load_dense_proj( repo, key, *arena_, stream );
	}

	if ( !engine::runtime::options().dflash_hessian_dir.empty() ) {
		const int hd = config_.head_dim;
		hess_.init( L + 1, 5 );
		hess_.set_min_rows( 1 );
		for ( int i = 0; i < L; ++i ) {
			if ( R == 0 ) { hess_.add( i, 0, H, *arena_, stream ); hess_.add( i, 1, H, *arena_, stream ); hess_.add( i, 3, H, *arena_, stream ); }
			hess_.add( i, 2, config_.num_q_heads / TP * hd, *arena_, stream );
			hess_.add( i, 4, config_.intermediate_size / TP, *arena_, stream );
		}
		if ( R == 0 ) hess_.add( L, 0, config_.num_target_layer_ids * H, *arena_, stream );
	}
	weights_loaded_ = true;
	LOG_INFO( "[dflash] backbone loaded (DFlash v%d): %d layers, hidden %d, tp %d (rank %d), %d taps, block %d\n",
		config_.version, L, H, TP, R, config_.num_target_layer_ids, config_.block_size );
	if ( rank_ == 0 && engine::runtime::options().mem_log ) LOG_INFO( "[mem] drafter rank 0: weights include %.0f MiB of dense FP16 projections (dequantized at load)\n", g_dense_proj_bytes / 1048576.0 );
	return true;
}

void DFlashSpeculator::destroy() {
	if ( hess_.on() && weights_loaded_ ) {
		CUDA_CHECK( cudaSetDevice( device_ ) );
		hess_.dump( engine::runtime::options().dflash_hessian_dir, rank_ );
	}
	if ( !block_graphs_.empty() ) {
		CUDA_CHECK( cudaSetDevice( device_ ) );
		block_graphs_.clear();   // the graph executables belong to this device
	}
	initialized_ = false;
	weights_loaded_ = false;
}

} // namespace engine::spec
