// Vulkan backend: the Qwen4Exp (Flash-Next) modules on the Slang kernels of src/kernels/slang/flash.slang: gated residual, the n-gram layer
// (PLE), the QSA indexer, DSA selection, the sparse-list attention, the softmax router and the routed MoE. NVFP4 and plain-trellis experts run
// on the device (graph-capturable); FP16 and extended-trellis experts and trellis prefill chunks read the routes back to the host to batch the
// tokens per expert (the CPU form), so those forwards run eagerly.
#include "mod_common.h"
#include "engine/backend/runtime.h"
#include "engine/backend/tiers.h"
#include "engine/modules/attention.h"
#include "engine/modules/dsa.h"
#include "engine/modules/gated_residual.h"
#include "engine/modules/linear.h"
#include "engine/modules/moe.h"
#include "engine/modules/ple.h"
#include "engine/modules/qsa.h"
#include "engine/modules/swiglu.h"
#include "engine/runtime/options.h"
#include <cmath>
#include <vector>

// The option table and the arena live in the host library, which the module-only smoke binaries do not link: bind them weakly (no option =
// defaults; those binaries build no NVFP4 expert table)
namespace engine::runtime {
__attribute__(( weak )) Options& options();
}
namespace engine::core {
__attribute__(( weak )) void* arena_alloc( pod::MemoryArena& arena, size_t bytes, size_t alignment );
}

namespace engine::modules {

bool moe_gguf_device( const pod::TensorView& x, const pod::MoELayerWeights& w, const int* d_idx, const backend::half_t* d_w, pod::TensorView& out, int start, int end,
	float act_limit, backend::stream_t stream );   // mod_gguf.cpp

namespace {
namespace vki = ::engine::backend::impl;

inline uint32_t tiles( int n, int tile ) { return static_cast<uint32_t>( ( n + tile - 1 ) / tile ); }
}

// ---------------------------------------------------------------- gated residual

void GatedResidual::init_streams( const backend::half_t* in, float* x, int rows, int hidden, int hc, backend::stream_t stream ) {
	vki::GrInitParams p{ vki::dp( in ), vki::dp( x ), hidden, hc };
	vki::launch( "gr_init", p, stream, tiles( hidden, 256 ), rows );
}

void GatedResidual::norm( float* x, const backend::half_t* norm_w, float* normed, backend::half_t* normed_hi, backend::half_t* normed_lo, int rows, int hidden, int hc, float eps,
	const float* prev_post, const backend::half_t* prev_y, backend::stream_t stream ) {
	vki::GrNormParams p{ vki::dp( x ), vki::dp( norm_w ), vki::dp( normed ), vki::dp( prev_post ), vki::dp( prev_y ), vki::dp( normed_hi ), vki::dp( normed_lo ),
		hidden, hc, eps, prev_y != nullptr ? 1 : 0, normed_hi != nullptr ? 1 : 0, normed_lo != nullptr ? 1 : 0 };
	vki::launch( "gr_norm", p, stream, rows, hc );
}

void GatedResidual::mix(
	const float* x, const backend::half_t* norm_w, const backend::half_t* down, const backend::half_t* up, const backend::half_t* inject,
	backend::half_t* mixed, float* post, float* scratch, int rows, int hidden, int hc, int rank, float eps, backend::stream_t stream,
	const float* prev_post, const backend::half_t* prev_y, bool row_invariant
) {
	const int flat = hc * hidden;
	float* normed = scratch;
	float* t = scratch + static_cast<size_t>( rows ) * flat;
	norm( const_cast<float*>( x ), norm_w, normed, nullptr, nullptr, rows, hidden, hc, eps, prev_post, prev_y, stream );
	const int has_inject = inject != nullptr ? 1 : 0;
	const int outputs = rank + ( has_inject ? hc : 0 ), slices = flat / 128;
	// 3 to 16 rows: the gate split along K (the weights read once for all rows, CUDA's split-K gate); fewer rows a group per output and row. With
	// row_invariant every row count takes the group per output and row, whose sums a row's alone (on the V100s level with the split at 8 rows and
	// free at one, where the split at every row count cost one-row decode 7%)
	constexpr int kSkSlices = 80, kSkOutputs = 384;
	const bool aligned = reinterpret_cast<uintptr_t>( down ) % 16 == 0 && ( inject == nullptr || reinterpret_cast<uintptr_t>( inject ) % 16 == 0 );
	if ( !row_invariant && rows >= 3 && rows <= 16 && flat % 128 == 0 && slices <= kSkSlices && outputs <= kSkOutputs && aligned ) {
		// sized for the largest call once, so a captured graph never grows it
		auto* partials = static_cast<float*>( vki::scratch( 53, static_cast<size_t>( kSkSlices ) * 16 * kSkOutputs * sizeof( float ), stream ) );
		vki::GrGateSkParams g{ vki::dp( normed ), vki::dp( down ), vki::dp( inject ), vki::dp( partials ), flat, rank, outputs, rows };
		vki::launch( "gr_gate_sk", g, stream, slices );
		vki::GrGateReduceParams rd{ vki::dp( partials ), vki::dp( t ), vki::dp( post ), rank, hc, outputs, rows, slices };
		vki::launch( "gr_gate_reduce", rd, stream, tiles( rows * outputs, 128 ) );
	}
	else {
		vki::GrGateParams g{ vki::dp( normed ), vki::dp( down ), vki::dp( inject ), vki::dp( t ), vki::dp( post ), flat, rank, hc, has_inject };
		vki::launch( "gr_gate", g, stream, outputs, rows );
	}
	ENGINE_ASSERT( rank % 8 == 0 && rank <= 512 && hc <= 4 && reinterpret_cast<uintptr_t>( up ) % 16 == 0, "GatedResidual::mix (Vulkan): rank a multiple of 8 up to 512, hc up to 4" );
	vki::GrUpMixParams u{ vki::dp( normed ), vki::dp( up ), vki::dp( t ), vki::dp( mixed ), hidden, hc, rank, rows };
	vki::launch( "gr_up_mix", u, stream, tiles( hidden, 4 ) );
}

// llama.cpp's FP16 matmul with an FP32 output where it applies, else the Slang kernel (a thread per output). A long K over few output tiles
// (normed @ [down; inject]^T: k = hc * hidden, n = rank + hc) splits into slabs that keep about kTiles workgroups busy; split slabs, and an
// accumulate, go to scratch and are summed in order
void GatedResidual::gemm_f32( const backend::half_t* a, const backend::half_t* w, float* out, int m, int n, int k, bool accumulate, backend::stream_t stream ) {
	if ( m > 8 && k % 32 == 0 ) {
		constexpr int kTiles = 160;
		const int tm = 64;   // the matmul's tile (ggml_f16_matmul's 64 x 64)
		const int tiles_mn = ( ( n + tm - 1 ) / tm ) * ( ( m + tm - 1 ) / tm );
		int k_split = k;
		if ( tiles_mn < kTiles && k >= 2048 ) {
			const int want = std::min( 16, ( kTiles + tiles_mn - 1 ) / tiles_mn );
			k_split = ( ( k + want - 1 ) / want + 255 ) / 256 * 256;
		}
		const int splits = ( k + k_split - 1 ) / k_split;
		const int64_t elems = static_cast<int64_t>( m ) * n;
		const bool direct = splits == 1 && !accumulate;
		float* dst = direct ? out : static_cast<float*>( vki::scratch( 34, static_cast<size_t>( splits ) * elems * sizeof( float ), stream ) );
		if ( vki::ggml_f16_matmul( w, a, dst, m, n, k, true, stream, k_split ) ) {
			if ( !direct ) {
				vki::GrSplitSumParams q{ vki::dp( out ), vki::dp( dst ), elems, splits, accumulate ? 1 : 0 };
				const int64_t groups = ( elems + 255 ) / 256;
				vki::launch( "gr_split_sum", q, stream, static_cast<uint32_t>( std::min<int64_t>( groups, 65535 ) ), static_cast<uint32_t>( ( groups + 65534 ) / 65535 ) );
			}
			return;
		}
	}
	vki::GrGemmParams p{ vki::dp( a ), vki::dp( w ), vki::dp( out ), m, n, k, accumulate ? 1 : 0 };
	vki::launch( "gr_gemm_f32", p, stream, tiles( n, 64 ), m );
}

void GatedResidual::gate_act( const float* z, int ld, backend::half_t* t_hi, backend::half_t* t_lo, float* post, int rows, int rank, int hc, bool has_inject, backend::stream_t stream ) {
	vki::GrGateActParams p{ vki::dp( z ), vki::dp( t_hi ), vki::dp( t_lo ), vki::dp( post ), ld, rank, hc, has_inject ? 1 : 0, t_lo != nullptr ? 1 : 0 };
	vki::launch( "gr_gate_act", p, stream, rows );
}

void GatedResidual::up_epilogue( const float* u, const float* normed, backend::half_t* mixed, int rows, int hidden, int hc, backend::stream_t stream ) {
	vki::GrUpEpilogueParams p{ vki::dp( u ), vki::dp( normed ), vki::dp( mixed ), hidden, hc };
	vki::launch( "gr_up_epilogue", p, stream, tiles( hidden, 256 ), rows );
}

void GatedResidual::add_sigmoid_gated( backend::half_t* y, const backend::half_t* s, const backend::half_t* x, const backend::half_t* w, int rows, int hidden, backend::stream_t stream ) {
	vki::GrSigGatedParams p{ vki::dp( y ), vki::dp( s ), vki::dp( x ), vki::dp( w ), hidden };
	vki::launch( "gr_sigmoid_gated", p, stream, rows );
}

void GatedResidual::stack_norm( const float* x, const backend::half_t* w, backend::half_t* out, int rows, int hidden, int hc, float eps, bool per_stream,
	backend::stream_t stream ) {
	const int groups = per_stream ? hc : 1;
	vki::GrStackNormParams p{ vki::dp( x ), vki::dp( w ), vki::dp( out ), per_stream ? hidden : hidden * hc, groups, eps };
	vki::launch( "gr_stack_norm", p, stream, rows, groups );
}

void GatedResidual::add_broadcast( const backend::half_t* h, const backend::half_t* e, float* streams, int rows, int hidden, int hc, backend::stream_t stream ) {
	vki::GrBroadcastParams p{ vki::dp( h ), vki::dp( e ), vki::dp( streams ), hidden, hc };
	vki::launch( "gr_add_broadcast", p, stream, tiles( hidden, 256 ), rows, hc );
}

void GatedResidual::apply( float* x, const float* post, const backend::half_t* y, int rows, int hidden, int hc, backend::stream_t stream ) {
	vki::GrApplyParams p{ vki::dp( x ), vki::dp( post ), vki::dp( y ), hidden, hc };
	vki::launch( "gr_apply", p, stream, tiles( hidden, 256 ), rows, hc );
}

// ---------------------------------------------------------------- PLE

void PLE::gate_and_norm( const backend::half_t* key, const backend::half_t* value, const float* streams, const backend::half_t* nk, const backend::half_t* nq, const backend::half_t* nc,
	float* gated, backend::half_t* normed, int rows, int hidden, int hc, float eps, float gate_scale, backend::stream_t stream ) {
	vki::PleGateParams p{ vki::dp( key ), vki::dp( value ), vki::dp( streams ), vki::dp( nk ), vki::dp( nq ), vki::dp( nc ), vki::dp( gated ), vki::dp( normed ), hidden, hc, eps, gate_scale };
	vki::launch( "ple_gate", p, stream, rows, hc );
}

void PLE::conv_apply( const backend::half_t* normed, const backend::half_t* conv_w, const backend::half_t* ring, const pod::BatchRows* d_rows, const float* gated, float* streams,
	int rows, int channels, int dilation, backend::stream_t stream ) {
	vki::PleConvParams p{ vki::dp( normed ), vki::dp( conv_w ), vki::dp( ring ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), vki::dp( gated ), vki::dp( streams ), channels, dilation };
	vki::launch( "ple_conv", p, stream, tiles( channels, 256 ), rows );
}

void PLE::ring_update( const backend::half_t* normed, backend::half_t* ring, const pod::BatchRows* d_rows, int rows, int channels, backend::stream_t stream ) {
	vki::PleRingParams p{ vki::dp( normed ), vki::dp( ring ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), channels, rows };
	vki::launch( "ple_ring", p, stream, tiles( channels, 256 ), rows );
}

// ---------------------------------------------------------------- QSA / DSA select / sparse attention

void QSA::prep( const backend::half_t* qk, const backend::half_t* q_norm_w, backend::half_t* q_out, backend::half_t* ring, int layer, int rows, const pod::BatchRows* d_rows,
	size_t ring_slot_stride, int rot_dim, float theta, float eps, backend::stream_t stream ) {
	vki::QsaPrepParams p{ vki::dp( qk ), vki::dp( q_norm_w ), vki::dp( q_out ), vki::dp( ring ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), layer,
		static_cast<int64_t>( ring_slot_stride ), rot_dim, theta, eps };
	vki::launch( "qsa_prep", p, stream, rows, HEADS + 1 );
}

void QSA::pool_update( const backend::half_t* ring, backend::half_t* pool_plane, const backend::half_t* k_norm_w, int layer, int rows, const pod::BatchRows* d_rows,
	size_t ring_slot_stride, size_t pool_slot_stride, int max_pools, int rot_dim, float theta, float eps, backend::stream_t stream ) {
	vki::QsaPoolParams p{ vki::dp( ring ), vki::dp( pool_plane ), vki::dp( k_norm_w ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), layer,
		static_cast<int64_t>( ring_slot_stride ), static_cast<int64_t>( pool_slot_stride ), max_pools, rot_dim, theta, eps };
	vki::launch( "qsa_pool_update", p, stream, rows );
}

void QSA::score( const backend::half_t* q, const backend::half_t* pool_plane, backend::half_t* scores, int score_stride, int layer, int max_pools, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, backend::stream_t stream ) {
	if ( rows >= 2 ) {
		// several rows: each pool's key read once for the rows of a slot among four (the same bits as one row at a time)
		vki::QsaScoreRowsParams p{ vki::dp( q ), vki::dp( pool_plane ), vki::dp( scores ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), score_stride, layer, max_pools, rows, 0,
			static_cast<int64_t>( pool_slot_stride ), 1.0f / std::sqrt( static_cast<float>( DIM ) ) };
		vki::launch( "qsa_score_rows", p, stream, tiles( max_pools, 64 ), tiles( rows, 4 ) );
		return;
	}
	vki::QsaScoreParams p{ vki::dp( q ), vki::dp( pool_plane ), vki::dp( scores ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), score_stride, layer, max_pools,
		static_cast<int64_t>( pool_slot_stride ), 1.0f / std::sqrt( static_cast<float>( DIM ) ) };
	vki::launch( "qsa_score", p, stream, tiles( max_pools, 64 ), rows );
}

void DSA::select( const backend::half_t* scores, int score_stride, int* idx, int* nkeys, int rows, const pod::BatchRows* d_rows, backend::stream_t stream ) {
	vki::SelectParams p{ vki::dp( scores ), vki::dp( idx ), vki::dp( nkeys ), vki::rows_pos( d_rows ), score_stride, KPAD };
	vki::launch( "dsa_select", p, stream, rows );
}

// The CUDA backend's tensor-core scorer: here the plain kernel (scores in the scalar rounding)
void QSA::score_tc( const backend::half_t* q, const backend::half_t* pool_plane, backend::half_t* scores, int score_stride, int layer, int max_pools, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, backend::stream_t stream ) {
	score( q, pool_plane, scores, score_stride, layer, max_pools, rows, d_rows, pool_slot_stride, stream );
}

// The same selection over many groups a row (spans of WIDE_SPAN pools): per row [hist1 | hist2: blocks x 256 each | counts blocks x 2 | sel SEL_POOLS]
namespace {
constexpr int WIDE_SPAN = 4096;
int wide_blocks( int max_pools ) { return ( max_pools + WIDE_SPAN - 1 ) / WIDE_SPAN; }
int wide_row_ints( int max_pools ) { return 2 * wide_blocks( max_pools ) * 256 + 2 * wide_blocks( max_pools ) + DSA::SEL_POOLS; }
} // namespace

size_t DSA::select_wide_scratch_ints( int rows, int max_pools ) { return static_cast<size_t>( rows ) * wide_row_ints( max_pools ); }

void DSA::select_wide( const backend::half_t* scores, int score_stride, int* idx, int* nkeys, int rows, const pod::BatchRows* d_rows, int max_pools, int* scratch,
	backend::stream_t stream ) {
	const int blocks = wide_blocks( max_pools );
	vki::WideSelectParams p{ vki::dp( scores ), vki::dp( scratch ), vki::dp( idx ), vki::dp( nkeys ), vki::rows_pos( d_rows ), score_stride, KPAD, blocks, wide_row_ints( max_pools ) };
	vki::launch( "dsa_wide_hist1", p, stream, blocks, rows );
	vki::launch( "dsa_wide_hist2", p, stream, blocks, rows );
	vki::launch( "dsa_wide_count", p, stream, blocks, rows );
	vki::launch( "dsa_wide_compact", p, stream, blocks, rows );
	vki::launch( "dsa_wide_expand", p, stream, rows );
}

// kv_shard's per-rank selection reads paged pools spread over the GPUs: CUDA only (the Vulkan backend has no shared token pool)
void DSA::select_local( const backend::half_t*, int, int*, unsigned short*, int*, int, const pod::BatchRows*, const pod::KVPages&, backend::stream_t ) {
	ENGINE_ASSERT( false, "DSA::select_local (Vulkan): kv_shard needs the CUDA backend" );
}

void DSA::select_merge( void* const*, int, int*, int*, int, const pod::BatchRows*, backend::stream_t ) {
	ENGINE_ASSERT( false, "DSA::select_merge (Vulkan): kv_shard needs the CUDA backend" );
}

void Attention::forward_sparse( const pod::KVRef& kv, const pod::TensorView& q, const pod::TensorView& gate, pod::TensorView& out, size_t slot_stride, int layer_idx,
	const pod::BatchRows* d_rows, int count, int num_q_heads, int num_kv_heads, int head_dim, int max_seq, const int* idx, const int* nkeys, int idx_stride, backend::stream_t stream, bool ) {
	ENGINE_ASSERT( kv.ring == 0, "Attention::forward_sparse: no ring caches" );
	ENGINE_ASSERT( kv.vq != pod::KVQ::Q4, "Attention::forward_sparse: Q4 values are not supported" );
	ENGINE_ASSERT( head_dim <= 256 && num_kv_heads > 0 && num_q_heads % num_kv_heads == 0, "Attention::forward_sparse (Vulkan): head_dim <= 256 and GQA only" );
	vki::SparseAttnParams p{ vki::dp( q.data ), vki::dp( kv.k ), vki::dp( kv.v ), vki::dp( gate.data ), vki::dp( out.data ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ),
		vki::dp( idx ), vki::dp( nkeys ), static_cast<int64_t>( slot_stride ), layer_idx, num_q_heads, num_kv_heads, head_dim, max_seq, idx_stride, gate.data != nullptr ? 1 : 0,
		1.0f / std::sqrt( static_cast<float>( head_dim ) ), vki::dp( kv.ks ), vki::dp( kv.vs ), static_cast<int>( kv.kq ), static_cast<int>( kv.vq ) };
	vki::launch( "sparse_attn", p, stream, num_q_heads, count );
}

// ---------------------------------------------------------------- router and MoE

// mod_trellis.cpp: the trellis linear of a whole weight, an extended trellis' tile starts and gains included
void trellis_weight_forward( const pod::TensorView& x, const pod::LinearWeight& w, pod::TensorView& out, backend::stream_t stream );

void MoERouter::route_softmax_topk( const pod::TensorView& x, const pod::TensorView& router_weights, int* d_topk_indices, backend::half_t* d_topk_weights, int hidden_size, int num_experts,
	int top_k, backend::stream_t stream, int rows, Dispatch*, bool shared, const uint32_t* keep_mask, const pod::BatchRows*, int, uint32_t* keep_counts, const int*, int ) {
	ENGINE_ASSERT( !shared, "MoERouter::route_softmax_topk (Vulkan): the shared expert's slot is CUDA only" );
	ENGINE_ASSERT( keep_mask == nullptr && keep_counts == nullptr, "MoERouter::route_softmax_topk (Vulkan): option keep is CUDA only" );
	ENGINE_ASSERT( rows >= 1 && rows <= pod::MAX_ROWS && top_k <= 16 && top_k <= num_experts && num_experts <= 512 && hidden_size % 128 == 0,
		"MoERouter::route_softmax_topk (Vulkan): rows / top_k / num_experts / hidden_size out of range" );
	static const int round_fp16 = ( engine::runtime::options != nullptr && engine::runtime::options().router_fp16 ) ? 1 : 0;
	// the slices' logits for MAX_ROWS rows, sized once (a captured forward must never see it move)
	const int slices = hidden_size / 128;
	float* partials = static_cast<float*>( vki::scratch( 33, static_cast<size_t>( pod::MAX_ROWS ) * slices * num_experts * sizeof( float ), stream ) );
	vki::RouterSmParams p{ vki::dp( x.data ), vki::dp( router_weights.data ), vki::dp( partials ), vki::dp( d_topk_indices ), vki::dp( d_topk_weights ), hidden_size,
		num_experts, top_k, round_fp16, slices };
	vki::launch( "router_sm_partials", p, stream, tiles( num_experts, 64 ), static_cast<uint32_t>( slices ), static_cast<uint32_t>( rows ) );
	vki::launch( "router_sm_select", p, stream, static_cast<uint32_t>( rows ) );
}

// The host paths read the LinearWeight array directly; NVFP4 experts also get the CUDA layout's device table for nvfp4_moe_*: six pointer
// arrays (gate codes / scales, up codes / scales, down codes / scales), then the three global-scale arrays
void MoE::init_device_ptrs( pod::MoELayerWeights& weights, pod::MemoryArena& arena, backend::stream_t stream ) {
	weights.device_ptrs = nullptr;
	if ( weights.type == pod::QuantType::TRELLIS ) {
		// trellis experts: nine pointer arrays, per projection (gate, up, down) the codes, the input sign vectors and the output sign vectors (the layout of the CUDA table)
		const int E = weights.num_local_experts;
		std::vector<const void*> ptrs( 9 * static_cast<size_t>( E ) );
		for ( int e = 0; e < E; ++e ) {
			const pod::LinearWeight* lw[3] = { &weights.gate[e], &weights.up[e], &weights.down[e] };
			for ( int p = 0; p < 3; ++p ) {
				ptrs[( 3 * p ) * E + e] = lw[p]->w0.data;
				ptrs[( 3 * p + 1 ) * E + e] = lw[p]->w1.data;
				ptrs[( 3 * p + 2 ) * E + e] = lw[p]->w2.data;
			}
		}
		char* d = static_cast<char*>( engine::core::arena_alloc( arena, ptrs.size() * sizeof( const void* ) ) );
		backend::memcpy_async( d, ptrs.data(), ptrs.size() * sizeof( const void* ), backend::Copy::H2D, stream );
		backend::stream_sync( stream );
		weights.device_ptrs = d;
		// the device path's scratch at its largest, now: a captured decode graph must not be the call that grows (and syncs) it (MoE::forward)
		if ( !weights.gate[0].extended() ) {
			const size_t rmax = static_cast<size_t>( pod::MAX_BATCH ) * weights.top_k;
			const size_t hb = rmax * weights.gate[0].w0.shape[0] * 16 * sizeof( backend::half_t ), ib = rmax * weights.gate[0].w0.shape[1] * 16 * sizeof( backend::half_t );
			for ( int slot : { 45, 46, 51, 52 } ) vki::scratch( slot, hb, stream );
			for ( int slot : { 47, 48, 49, 50 } ) vki::scratch( slot, ib, stream );
		}
		return;
	}
	if ( weights.type != pod::QuantType::NVFP4 ) return;
	const int E = weights.num_local_experts;
	std::vector<const void*> ptrs( 6 * E );
	std::vector<float> g( 3 * E );
	for ( int e = 0; e < E; ++e ) {
		const pod::LinearWeight* lw[3] = { &weights.gate[e], &weights.up[e], &weights.down[e] };
		for ( int p = 0; p < 3; ++p ) {
			ptrs[( 2 * p ) * E + e] = lw[p]->w0.data;
			ptrs[( 2 * p + 1 ) * E + e] = lw[p]->w1.data;
			g[p * E + e] = lw[p]->alpha;
		}
	}
	const size_t pb = ptrs.size() * sizeof( const void* );
	char* d = static_cast<char*>( engine::core::arena_alloc( arena, pb + g.size() * sizeof( float ) ) );
	backend::memcpy_async( d, ptrs.data(), pb, backend::Copy::H2D, stream );
	backend::memcpy_async( d + pb, g.data(), g.size() * sizeof( float ), backend::Copy::H2D, stream );
	backend::stream_sync( stream );
	weights.device_ptrs = d;
}

bool MoE::fused_decode( const pod::MoELayerWeights&, const pod::MoEScratch&, int ) { return false; }
bool MoERouter::shared_route_ok( int, int, int, int ) { return false; }
void MoE::init_shared_ptrs( pod::MoELayerWeights&, const pod::LinearWeight&, const pod::LinearWeight&, const pod::LinearWeight&, pod::MemoryArena&, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "MoE::init_shared_ptrs" );
}

pod::MoEScratch MoE::alloc_scratch( pod::MemoryArena&, int, int, int, int, int, bool ) {
	return pod::MoEScratch{};
}

// out[r] = sum over the routes (r, j) with the expert in [start_expert, end_expert) of w * down( swiglu( gate( x[r] ), up( x[r] ) ) ). The routes are read back to
// the host and batched per expert (one trellis dequantization per weight and expert); the weighted sum runs on the device in route order.
namespace {
// The tier's route counters (a layer whose experts are tiered): this call's routes added to MoELayerWeights::heat
void count_heat( const pod::MoELayerWeights& weights, const int* d_topk_indices, int routes, int start_expert, backend::stream_t stream ) {
	if ( !weights.host_experts || weights.heat == nullptr ) return;
	struct HeatP { uint64_t routes, heat; int n, min_expert, num_local; };
	const HeatP h{ vki::dp( d_topk_indices ), vki::dp( weights.heat ), routes, start_expert, weights.num_local_experts };
	vki::launch( "moe_heat", h, stream, 1 );
}
} // namespace

void MoE::forward( const pod::TensorView& x, const pod::MoELayerWeights& weights, const int* d_topk_indices, const backend::half_t* d_topk_weights, pod::TensorView& out, int start_expert, int end_expert,
	const pod::MoEScratch&, float act_limit, backend::stream_t stream, bool, const backend::half_t* shared_gate_w ) {
	ENGINE_ASSERT( shared_gate_w == nullptr, "MoE::forward (Vulkan): the shared route is CUDA only" );
	ENGINE_ASSERT( weights.type == pod::QuantType::TRELLIS || weights.type == pod::QuantType::FP16 || weights.type == pod::QuantType::GGUF ||
		weights.type == pod::QuantType::NVFP4, "MoE::forward (Vulkan): TRELLIS, FP16, GGUF or NVFP4 experts only" );
	// GGUF experts on few rows: on the device (no route read-back), when the experts are stacked
	if ( moe_gguf_device( x, weights, d_topk_indices, d_topk_weights, out, start_expert, end_expert, act_limit, stream ) ) return;
	const int rows = ( out.ndim >= 2 && out.shape[0] > 0 ) ? out.shape[0] : 1;
	const int hidden = out.shape[out.ndim - 1];
	const int E = weights.num_local_experts;
	const int topk = weights.top_k;
	const pod::LinearWeight& ref = weights.up[0];
	// NVFP4 experts on the device: a workgroup per (tile, route), then the routes combined in order. Up to MAX_BATCH rows every route in place
	// (a local one computes, another leaves at once), h and the routes' outputs in scratch sized for MAX_BATCH rows (a captured forward must never
	// see it move); a prefill chunk (eager) reads its routes back and runs just the local ones, in groups of up to 8 routes of one expert
	if ( weights.type == pod::QuantType::NVFP4 && weights.device_ptrs != nullptr && weights.staged_ptrs == nullptr ) {
		const int inter = ref.w0.shape[0];   // up's packed codes are [inter, hidden / 2] bytes
		ENGINE_ASSERT( hidden % 64 == 0 && inter % 64 == 0 && hidden <= 8192 && inter <= 8192, "MoE::forward (Vulkan): NVFP4 experts need hidden and inter multiples of 64, at most 8192" );
		const bool decode = rows <= pod::MAX_BATCH;
		const size_t routes_max = static_cast<size_t>( decode ? pod::MAX_BATCH : rows ) * topk;
		backend::half_t* h = static_cast<backend::half_t*>( vki::scratch( decode ? 31 : 35, routes_max * inter * sizeof( backend::half_t ), stream ) );
		backend::half_t* route_out = static_cast<backend::half_t*>( vki::scratch( decode ? 32 : 36, routes_max * hidden * sizeof( backend::half_t ), stream ) );
		uint32_t routes = static_cast<uint32_t>( rows * topk );
		const char* tbl = static_cast<const char*>( weights.device_ptrs );
		const uint64_t gs = vki::dp( tbl + 6 * E * sizeof( const void* ) );
		if ( !decode ) {
			// the local routes expert by expert, in groups of up to kGroupRoutes of one expert (each lane's weights decoded once per group)
			constexpr int kGroupRoutes = 8;
			std::vector<int> idx( static_cast<size_t>( rows ) * topk );
			backend::memcpy_async( idx.data(), d_topk_indices, idx.size() * sizeof( int ), backend::Copy::D2H, stream );
			backend::stream_sync( stream );
			std::vector<std::vector<int>> by( E );
			for ( int i = 0; i < rows * topk; ++i ) {
				const int e = idx[i] - start_expert;
				if ( e >= 0 && e < E ) by[e].push_back( i );
			}
			std::vector<int> list, groups;
			list.reserve( idx.size() );
			for ( int e = 0; e < E; ++e ) {
				for ( size_t j = 0; j < by[e].size(); j += kGroupRoutes ) {
					groups.push_back( e );
					groups.push_back( static_cast<int>( list.size() + j ) );
					groups.push_back( static_cast<int>( std::min<size_t>( kGroupRoutes, by[e].size() - j ) ) );
				}
				list.insert( list.end(), by[e].begin(), by[e].end() );
			}
			if ( !list.empty() ) {
				int* order = static_cast<int*>( vki::scratch( 37, idx.size() * sizeof( int ), stream ) );
				int* grp = static_cast<int*>( vki::scratch( 38, idx.size() * 3 * sizeof( int ), stream ) );
				backend::memcpy_async( order, list.data(), list.size() * sizeof( int ), backend::Copy::H2D, stream );
				backend::memcpy_async( grp, groups.data(), groups.size() * sizeof( int ), backend::Copy::H2D, stream );
				const uint32_t ng = static_cast<uint32_t>( groups.size() / 3 );
				struct GrpParams { uint64_t tbl, gs, x, out_, order, groups; int topk, num_local, hidden, inter; float act_limit; };
				const GrpParams pg{ vki::dp( tbl ), gs, vki::dp( x.data ), vki::dp( h ), vki::dp( order ), vki::dp( grp ), topk, E, hidden, inter, act_limit };
				vki::launch( "nvfp4_moe_gate_up_grp", pg, stream, static_cast<uint32_t>( inter / 32 ), ng );
				const GrpParams pd{ vki::dp( tbl ), gs, vki::dp( h ), vki::dp( route_out ), vki::dp( order ), vki::dp( grp ), topk, E, hidden, inter, act_limit };
				vki::launch( "nvfp4_moe_down_grp", pd, stream, static_cast<uint32_t>( hidden / 32 ), ng );
			}
			count_heat( weights, d_topk_indices, rows * topk, start_expert, stream );
			vki::MoeCombineParams pc{ vki::dp( route_out ), vki::dp( d_topk_weights ), vki::dp( d_topk_indices ), vki::dp( out.data ), hidden, topk, start_expert, end_expert };
			vki::launch( "moe_combine_routes", pc, stream, tiles( hidden, 256 ), rows );
			return;
		}
		int* order = nullptr;
		if ( routes > 0 ) {
			vki::Nvfp4MoeParams pg{ vki::dp( tbl ), gs, vki::dp( x.data ), vki::dp( d_topk_indices ), vki::dp( h ), vki::dp( order ), topk, E, start_expert, hidden, inter, act_limit };
			vki::launch( "nvfp4_moe_gate_up", pg, stream, static_cast<uint32_t>( inter / 32 ), routes );
			vki::Nvfp4MoeParams pd{ vki::dp( tbl ), gs, vki::dp( h ), vki::dp( d_topk_indices ), vki::dp( route_out ), vki::dp( order ), topk, E, start_expert, hidden, inter, act_limit };
			vki::launch( "nvfp4_moe_down", pd, stream, static_cast<uint32_t>( hidden / 32 ), routes );
		}
		count_heat( weights, d_topk_indices, rows * topk, start_expert, stream );
		vki::MoeCombineParams pc{ vki::dp( route_out ), vki::dp( d_topk_weights ), vki::dp( d_topk_indices ), vki::dp( out.data ), hidden, topk, start_expert, end_expert };
		vki::launch( "moe_combine_routes", pc, stream, tiles( hidden, 256 ), rows );
		return;
	}
	// TRELLIS experts on the device (decode and verify rows, the plain trellis): every route's expert through the layer's pointer tables, the rotations and products
	// batched over the routes, no read-back of the routes
	if ( weights.type == pod::QuantType::TRELLIS && weights.device_ptrs != nullptr && weights.staged_ptrs == nullptr && rows <= pod::MAX_BATCH && !ref.extended() &&
		!weights.gate[0].extended() && !weights.down[0].extended() ) {
		constexpr float kRScale = 0.08838834764831845f;   // 1 / sqrt( 128 )
		const int inter = weights.gate[0].w0.shape[1] * 16;
		ENGINE_ASSERT( hidden % 128 == 0 && inter % 128 == 0, "MoE::forward (Vulkan): trellis experts need hidden and inter multiples of 128" );
		const size_t routes = static_cast<size_t>( rows ) * topk, rmax = static_cast<size_t>( pod::MAX_BATCH ) * topk;
		const size_t hb = rmax * hidden * sizeof( backend::half_t ), ib = rmax * inter * sizeof( backend::half_t );
		backend::half_t* xg = static_cast<backend::half_t*>( vki::scratch( 45, hb, stream ) );
		backend::half_t* xu = static_cast<backend::half_t*>( vki::scratch( 46, hb, stream ) );
		backend::half_t* yg = static_cast<backend::half_t*>( vki::scratch( 47, ib, stream ) );
		backend::half_t* yu = static_cast<backend::half_t*>( vki::scratch( 48, ib, stream ) );
		backend::half_t* act = static_cast<backend::half_t*>( vki::scratch( 49, ib, stream ) );
		backend::half_t* rd = static_cast<backend::half_t*>( vki::scratch( 50, ib, stream ) );
		backend::half_t* yd = static_cast<backend::half_t*>( vki::scratch( 51, hb, stream ) );
		backend::half_t* route_out = static_cast<backend::half_t*>( vki::scratch( 52, hb, stream ) );
		const char* tbl = static_cast<const char*>( weights.device_ptrs );
		auto row = [&]( int r ) { return vki::dp( tbl + static_cast<size_t>( r ) * E * sizeof( const void* ) ); };   // rows: 3 p codes, 3 p + 1 suh, 3 p + 2 svh
		struct HadP { uint64_t src, dst, pre, post, routes; int cols; float r_scale; int src_div, min_expert, num_local; };
		struct GemvP { uint64_t codes, x, y, routes; int k, n, cb, volta, min_expert, num_local; };
		const uint64_t rt = vki::dp( d_topk_indices );
		auto had = [&]( const void* src, void* dst, uint64_t pre, uint64_t post, int cols, int src_div ) {
			const HadP h{ vki::dp( src ), vki::dp( dst ), pre, post, rt, cols, kRScale, src_div, start_expert, E };
			vki::launch( "trellis_moe_had128", h, stream, static_cast<uint32_t>( cols / 128 ), static_cast<uint32_t>( routes ) );
		};
		auto gemv = [&]( const pod::LinearWeight& w, int p, const void* x, void* y, int k, int n ) {
			const char* name = [&] {
				static thread_local char nm[48];
				std::snprintf( nm, sizeof( nm ), "trellis_moe_gemv_c%d%s", w.bits, backend::vk::int_dot() ? "_dot" : "" );
				return nm;
			}();
			const GemvP g{ row( 3 * p ), vki::dp( x ), vki::dp( y ), rt, k, n, w.mcg ? 1 : 2, w.volta_tiles ? 1 : 0, start_expert, E };
			vki::launch( name, g, stream, static_cast<uint32_t>( n / 16 ), static_cast<uint32_t>( routes ) );
		};
		had( x.data, xg, row( 1 ), 0, hidden, topk );
		had( x.data, xu, row( 4 ), 0, hidden, topk );
		gemv( weights.gate[0], 0, xg, yg, hidden, inter );
		gemv( weights.up[0], 1, xu, yu, hidden, inter );
		had( yg, yg, 0, row( 2 ), inter, 0 );
		had( yu, yu, 0, row( 5 ), inter, 0 );
		const vki::SwigluParams sp{ vki::dp( yg ), vki::dp( yu ), vki::dp( act ), static_cast<int>( routes * inter ), act_limit, 0 };
		vki::launch( "swiglu", sp, stream, static_cast<uint32_t>( ( routes * inter + 255 ) / 256 ) );
		had( act, rd, row( 7 ), 0, inter, 0 );
		gemv( weights.down[0], 2, rd, yd, inter, hidden );
		had( yd, route_out, 0, row( 8 ), hidden, 0 );
		count_heat( weights, d_topk_indices, static_cast<int>( routes ), start_expert, stream );
		vki::MoeCombineParams pc{ vki::dp( route_out ), vki::dp( d_topk_weights ), vki::dp( d_topk_indices ), vki::dp( out.data ), hidden, topk, start_expert, end_expert };
		vki::launch( "moe_combine_routes", pc, stream, tiles( hidden, 256 ), rows );
		return;
	}
	// NVFP4: up's packed codes are [inter, hidden / 2] bytes
	const int inter = ref.type == pod::QuantType::TRELLIS ? ref.w2.shape[0] : ref.type == pod::QuantType::GGUF ? ref.gguf_n
		: ref.type == pod::QuantType::NVFP4 ? ref.w0.shape[0] : ref.w0.shape[1];
	std::vector<int> idx( static_cast<size_t>( rows ) * topk );
	backend::memcpy_async( idx.data(), d_topk_indices, idx.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	// Scratch slots 0 - 2 belong to the trellis linear
	const size_t hb = static_cast<size_t>( hidden ) * sizeof( backend::half_t ), ib = static_cast<size_t>( inter ) * sizeof( backend::half_t );
	backend::half_t* route_out = static_cast<backend::half_t*>( vki::scratch( 8, static_cast<size_t>( rows ) * topk * hb, stream ) );
	const backend::half_t* xp = x.ptr<const backend::half_t>();
	std::vector<std::vector<int>> hits( E );
	for ( int i = 0; i < rows * topk; ++i ) {
		const int e = idx[i];
		if ( e >= start_expert && e < end_expert ) {
			ENGINE_ASSERT( e - start_expert < E, "MoE::forward (Vulkan): expert index beyond num_local_experts" );
			hits[e - start_expert].push_back( i );
		}
	}
	for ( int le = 0; le < E; ++le ) {
		const int cnt = static_cast<int>( hits[le].size() );
		if ( cnt == 0 ) continue;
		backend::half_t* xs = static_cast<backend::half_t*>( vki::scratch( 9, cnt * hb, stream ) );
		backend::half_t* g = static_cast<backend::half_t*>( vki::scratch( 10, cnt * ib, stream ) );
		backend::half_t* u = static_cast<backend::half_t*>( vki::scratch( 11, cnt * ib, stream ) );
		backend::half_t* a = static_cast<backend::half_t*>( vki::scratch( 12, cnt * ib, stream ) );
		backend::half_t* d = static_cast<backend::half_t*>( vki::scratch( 13, cnt * hb, stream ) );
		for ( int h = 0; h < cnt; ++h ) backend::memcpy_async( xs + static_cast<size_t>( h ) * hidden, xp + static_cast<size_t>( hits[le][h] / topk ) * hidden, hb, backend::Copy::D2D, stream );
		pod::TensorView tx = pod::make_tensor_2d( xs, pod::DType::FP16, cnt, hidden );
		pod::TensorView tg = pod::make_tensor_2d( g, pod::DType::FP16, cnt, inter );
		pod::TensorView tu = pod::make_tensor_2d( u, pod::DType::FP16, cnt, inter );
		pod::TensorView ta = pod::make_tensor_2d( a, pod::DType::FP16, cnt, inter );
		pod::TensorView td = pod::make_tensor_2d( d, pod::DType::FP16, cnt, hidden );
		// an extended trellis (tile starts / gains) through the trellis linear's _ext forms
		auto lin = [&]( const pod::TensorView& in, const pod::LinearWeight& w, pod::TensorView& o ) {
			if ( w.extended() ) trellis_weight_forward( in, w, o, stream );
			else Linear::forward( in, w, o, stream );
		};
		lin( tx, weights.gate[le], tg );
		lin( tx, weights.up[le], tu );
		SwiGLU::forward( tg, tu, ta, stream, act_limit );
		lin( ta, weights.down[le], td );
		for ( int h = 0; h < cnt; ++h ) backend::memcpy_async( route_out + static_cast<size_t>( hits[le][h] ) * hidden, d + static_cast<size_t>( h ) * hidden, hb, backend::Copy::D2D, stream );
	}
	vki::MoeCombineParams p{ vki::dp( route_out ), vki::dp( d_topk_weights ), vki::dp( d_topk_indices ), vki::dp( out.data ), hidden, topk, start_expert, end_expert };
	vki::launch( "moe_combine_routes", p, stream, tiles( hidden, 256 ), rows );
}

} // namespace engine::modules
