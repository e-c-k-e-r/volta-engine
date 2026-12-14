// Vulkan backend: the GLM modules on the Slang kernels of src/kernels/slang/glm.slang: MLA latent absorb / expand / store / attention (dense and
// DSA-selected rows in one kernel), the kv_b projection, the DSA projections (dense FP16 GEMM) and indexer scoring, and the KDA gate projections and
// recurrence. The expanded-cache MLA entry points map onto the Attention ones (every head is its own KV head), as on the CPU.
#include "mod_common.h"
#include "engine/backend/runtime.h"
#include "engine/backend/tiers.h"
#include "engine/modules/attention.h"
#include "engine/modules/dsa.h"
#include "engine/modules/gdn.h"
#include "engine/modules/linear.h"
#include "engine/modules/mla.h"
#include "engine/modules/moe.h"
#include "engine/backend/numeric.h"
#include <cmath>

namespace engine::modules {

namespace {
namespace vki = ::engine::backend::impl;

inline uint32_t tiles( int n, int tile ) { return static_cast<uint32_t>( ( n + tile - 1 ) / tile ); }
inline uint64_t rows_slot_at( const pod::SlotRef& s, int row ) { return s.rows != nullptr ? vki::rows_slot( s.rows ) + sizeof( int ) * static_cast<uint64_t>( row ) : 0; }
}

// ---------------------------------------------------------------- MLA latent

void MLALatent::absorb_q( const pod::TensorView& q, const pod::TensorView& kv_b, pod::TensorView& q_lat, int heads, int rows, backend::stream_t stream ) {
	vki::AbsorbParams p{ vki::dp( q.data ), vki::dp( kv_b.data ), vki::dp( q_lat.data ), heads };
	vki::launch( "latent_absorb_q", p, stream, tiles( LORA, 64 ), heads, rows );
}

void MLALatent::expand_out( const pod::TensorView& o_lat, const pod::TensorView& kv_b, pod::TensorView& out, int heads, int rows, backend::stream_t stream ) {
	vki::ExpandParams p{ vki::dp( o_lat.data ), vki::dp( kv_b.data ), vki::dp( out.data ), heads };
	vki::launch( "latent_expand_out", p, stream, tiles( HEAD, 64 ), heads, rows );
}

void MLALatent::store( const pod::KVRef& kv, const pod::TensorView& c, int layer, int max_seq, int rows, const pod::SlotRef& slot, backend::stream_t stream ) {
	ENGINE_ASSERT( slot.rows != nullptr, "MLALatent::store: device-resolved positions only" );
	if ( kv.kq != pod::KVQ::F16 ) {
		// Quantized latent cache (one tensor, K's format): one invocation per quantization unit
		const int unit = ( kv.kq == pod::KVQ::I8 || kv.kq == pod::KVQ::Q4 ) ? 64 : ( kv.kq == pod::KVQ::FP4 ? 16 : 1 );
		vki::KvStoreQParams q{ vki::dp( kv.k ), vki::dp( kv.ks ), vki::dp( c.data ), rows_slot_at( slot, slot.row ), vki::rows_pos( slot.rows ) + sizeof( int ) * static_cast<uint64_t>( slot.row ),
			static_cast<int64_t>( slot.stride ), layer, rows, LORA, max_seq, static_cast<int>( kv.kq ) };
		vki::launch( "kv_store_q", q, stream, ( rows * ( LORA / unit ) + 127 ) / 128 );
		return;
	}
	vki::LatentStoreParams p{ vki::dp( c.data ), vki::dp( kv.k ), rows_slot_at( slot, slot.row ), vki::rows_pos( slot.rows ) + sizeof( int ) * static_cast<uint64_t>( slot.row ),
		static_cast<int64_t>( slot.stride ), layer, max_seq };
	vki::launch( "latent_store", p, stream, tiles( LORA, 256 ), rows );
}

void MLALatent::attend( const pod::KVRef& kv, const pod::TensorView& q_lat, pod::TensorView& o_lat, int layer, int max_seq, int rows, int heads, const pod::SlotRef& slot,
	float*, int, backend::stream_t stream, const int* sel_idx, const int* sel_n, int ) {
	ENGINE_ASSERT( slot.rows != nullptr && slot.row == 0, "MLALatent::attend (Vulkan): device-resolved positions starting at row 0" );
	vki::LatentAttnParams p{ vki::dp( q_lat.data ), vki::dp( kv.k ), vki::dp( o_lat.data ), vki::rows_slot( slot.rows ), vki::rows_pos( slot.rows ), vki::dp( sel_idx ), vki::dp( sel_n ),
		static_cast<int64_t>( slot.stride ), layer, heads, max_seq, DSA::KPAD, ( sel_idx != nullptr && sel_n != nullptr ) ? 1 : 0, 1.0f / std::sqrt( static_cast<float>( HEAD ) ),
		vki::dp( kv.ks ), static_cast<int>( kv.kq ) };
	vki::launch( "latent_attend", p, stream, heads, rows );
}

void MLALatent::diag_scores( const backend::half_t* q_lat_row, const backend::half_t* cache_slot_layer, int n, int heads, float* scores, backend::stream_t stream ) {
	vki::DiagParams p{ vki::dp( q_lat_row ), vki::dp( cache_slot_layer ), vki::dp( scores ), n, heads, 1.0f / std::sqrt( static_cast<float>( HEAD ) ) };
	vki::launch( "latent_diag_scores", p, stream, tiles( n, 64 ), heads );
}

// ---------------------------------------------------------------- DSA

void DSA::project_small( const backend::half_t* w, const backend::half_t* x, backend::half_t* proj, int rows, int n, int k, backend::stream_t stream ) {
	ENGINE_ASSERT( rows >= 1 && rows <= 16 && k % 256 == 0, "DSA::project_small: up to 16 rows, k a multiple of 256" );
	LinearPlainGEMV::forward( w, x, proj, rows, n, k, stream );
}

void DSA::project_large( const backend::half_t* w, const backend::half_t* x, backend::half_t* proj, int rows, int n, int k, backend::stream_t stream ) {
	LinearPlainGEMV::forward( w, x, proj, rows, n, k, stream );
}

void DSA::score( const backend::half_t* q_idx, const backend::half_t* w, const backend::half_t* pool_plane, backend::half_t* scores, int score_stride, int layer, int max_seq, int rows,
	const pod::BatchRows* d_rows, size_t pool_slot_stride, backend::stream_t stream, const pod::KVPages& pages ) {
	ENGINE_ASSERT( pages.table == nullptr, "DSA::score (Vulkan): no shared token pool" );
	ENGINE_ASSERT( max_seq % 64 == 0, "DSA score: max_seq must be a multiple of 64" );
	vki::DsaScoreParams p{ vki::dp( q_idx ), vki::dp( w ), vki::dp( pool_plane ), vki::dp( scores ), vki::rows_slot( d_rows ), vki::rows_pos( d_rows ), score_stride, layer, max_seq,
		static_cast<int64_t>( pool_slot_stride ), 1.0f / std::sqrt( static_cast<float>( DIM * HEADS ) ) };
	vki::launch( "dsa_score", p, stream, tiles( max_seq / POOL, 64 ), rows );
}

// ---------------------------------------------------------------- KDA

void GDN::project_kda_gates( const pod::TensorView& norm_hidden, const pod::TensorView& b_proj, const pod::TensorView& f_a_proj, const pod::TensorView& f_b_proj,
	const pod::TensorView& g_a_proj, const pod::TensorView& g_b_proj, const pod::TensorView& A_log, const pod::TensorView& dt_bias, pod::TensorView& beta_out,
	pod::TensorView& g_decay_out, pod::TensorView& z_out, pod::TensorView& f_a_buf, pod::TensorView& g_a_buf, int num_heads, int head_dim, int hidden_size,
	backend::stream_t stream, int rows ) {
	ENGINE_ASSERT( num_heads == 16 && head_dim == 128, "GDN::project_kda_gates (Vulkan): 16 heads of 128" );
	vki::KdaSmallParams a{ vki::dp( norm_hidden.data ), vki::dp( b_proj.data ), vki::dp( f_a_proj.data ), vki::dp( g_a_proj.data ), vki::dp( beta_out.data ), vki::dp( f_a_buf.data ),
		vki::dp( g_a_buf.data ), hidden_size, b_proj.data != nullptr ? 1 : 0, f_a_proj.data != nullptr ? 1 : 0, g_a_proj.data != nullptr ? 1 : 0 };
	vki::launch( "kda_gates_small", a, stream, 16 + 128 + 128, rows );
	const int channels = num_heads * head_dim;
	vki::KdaBigParams b{ vki::dp( f_a_buf.data ), vki::dp( g_a_buf.data ), vki::dp( f_b_proj.data ), vki::dp( g_b_proj.data ), vki::dp( A_log.data ), vki::dp( dt_bias.data ),
		vki::dp( g_decay_out.data ), vki::dp( z_out.data ), channels, f_b_proj.data != nullptr ? 1 : 0, g_b_proj.data != nullptr ? 1 : 0, A_log.data != nullptr ? 1 : 0, dt_bias.data != nullptr ? 1 : 0 };
	vki::launch( "kda_gates_big", b, stream, tiles( channels, 64 ), rows );
}

namespace {

// One launch of kda_step: rows rows in order, each in the slot slots[m] (null: slot 0), the state of slot s at state + s * slot_stride
void kda_launch( float* state, const pod::TensorView& qkv, const pod::TensorView& g_decay, const pod::TensorView& beta, const pod::TensorView& z, const pod::TensorView& o_norm,
	pod::TensorView& out, int num_heads, float eps, int rows, uint64_t slots, size_t slot_stride, float* snap, size_t snap_stride, int snap_rows, const int* snap_on,
	bool has_norm, bool decay_first, backend::stream_t stream ) {
	vki::KdaStepParams p{ vki::dp( state ), vki::dp( qkv.data ), vki::dp( g_decay.data ), vki::dp( beta.data ), vki::dp( z.data ), vki::dp( o_norm.data ), vki::dp( out.data ), slots,
		vki::dp( snap ), vki::dp( snap_on ), static_cast<int64_t>( slot_stride ), static_cast<int64_t>( snap_stride ), num_heads, has_norm ? 1 : 0, z.data != nullptr ? 1 : 0,
		o_norm.data != nullptr ? 1 : 0, decay_first ? 1 : 0, snap_rows, rows, eps };
	vki::launch( "kda_step", p, stream, num_heads );
}

}

// Unfused single step: the state is decayed while kv_mem is read from the undecayed column (as gdn.cu does); no norm
void GDN::recurrent_step_kda( float* gdn_state, const pod::TensorView& qkv, const pod::TensorView& g_decay, const pod::TensorView& beta, pod::TensorView& attn_out,
	int num_heads, int head_dim, backend::stream_t stream ) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_kda: head_dim must be 128" );
	pod::TensorView none{};
	kda_launch( gdn_state, qkv, g_decay, beta, none, none, attn_out, num_heads, 0.0f, 1, 0, 0, nullptr, 0, 0, nullptr, false, false, stream );
}

void GDN::recurrent_step_kda_fused( float* gdn_state, const pod::TensorView& qkv, const pod::TensorView& g_decay, const pod::TensorView& beta, const pod::TensorView& z,
	const pod::TensorView& o_norm, pod::TensorView& attn_out, int num_heads, int head_dim, float eps, backend::stream_t stream, const pod::SlotRef& slot ) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_kda_fused: head_dim must be 128" );
	kda_launch( gdn_state, qkv, g_decay, beta, z, o_norm, attn_out, num_heads, eps, 1, rows_slot_at( slot, slot.row ), slot.stride, nullptr, 0, 0, nullptr, true, true, stream );
}

bool GDN::kda_journal_supported() { return false; }
size_t GDN::kda_journal_row_bytes( int ) { return 0; }
void GDN::recurrent_step_kda_rows_journal( float*, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&,
	pod::TensorView&, int, int, float, int, const pod::BatchRows*, size_t, unsigned char*, size_t, int, const int*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::recurrent_step_kda_rows_journal" );
}
void GDN::kda_replay( float*, size_t, size_t, int, int, const unsigned char*, size_t, size_t, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::kda_replay" );
}

void GDN::recurrent_step_kda_rows( float* gdn_state, const pod::TensorView& qkv, const pod::TensorView& g_decay, const pod::TensorView& beta, const pod::TensorView& z,
	const pod::TensorView& o_norm, pod::TensorView& attn_out, int num_heads, int head_dim, float eps, int rows, const pod::BatchRows* d_rows, size_t slot_stride,
	float* snap, size_t snap_stride, int snap_rows, const int* snap_on, backend::stream_t stream ) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_kda_rows: head_dim must be 128" );
	kda_launch( gdn_state, qkv, g_decay, beta, z, o_norm, attn_out, num_heads, eps, rows, vki::rows_slot( d_rows ), slot_stride, snap, snap_stride, snap_rows, snap_on, true, true, stream );
}

// The chunked delta rule on the shader cores (kda_chunk.slang): the scratch holds, per head and 64-row chunk, P, Qt (FP16), Kbar, the prep's Ktilde whose
// room then holds S0, W (then the output's unnormed rows), U, Delta and exp( gamma_last ), FP32
size_t GDN::recurrent_step_kda_chunked_scratch_bytes( int rows, int num_heads ) {
	const size_t hc = static_cast<size_t>( rows + 63 ) / 64 * num_heads;
	return hc * ( 4096 + 4096 + 8192 + 16384 + 8192 + 8192 + 8192 + 128 ) * sizeof( float );
}

void GDN::recurrent_step_kda_chunked( float* gdn_state, const pod::TensorView& qkv, const pod::TensorView& g_decay, const pod::TensorView& beta, const pod::TensorView& z,
	const pod::TensorView& o_norm, pod::TensorView& attn_out, int num_heads, int head_dim, float eps, int rows, const pod::BatchRows* d_rows, size_t slot_stride, void* scratch,
	backend::stream_t stream ) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_kda_chunked (Vulkan): the kernels are specialized for head_dim 128" );
	const int chunks = ( rows + 63 ) / 64;
	const size_t hc = static_cast<size_t>( chunks ) * num_heads;
	float* pm = static_cast<float*>( scratch );
	backend::half_t* qt = reinterpret_cast<backend::half_t*>( pm + hc * 4096 );
	float* kb = reinterpret_cast<float*>( qt + hc * 8192 );
	float* s0 = kb + hc * 8192;
	float* wy = s0 + hc * 16384;
	float* uu = wy + hc * 8192;
	float* dd = uu + hc * 8192;
	float* dl = dd + hc * 8192;
	vki::KdaChunkParams p{ vki::dp( qkv.data ), vki::dp( g_decay.data ), vki::dp( beta.data ), vki::dp( z.data ), vki::dp( o_norm.data ), vki::dp( gdn_state ), vki::rows_slot( d_rows ),
		vki::dp( attn_out.data ), vki::dp( pm ), vki::dp( qt ), vki::dp( kb ), vki::dp( s0 ), vki::dp( wy ), vki::dp( uu ), vki::dp( dd ), vki::dp( dl ), num_heads, rows,
		z.data != nullptr ? 1 : 0, o_norm.data != nullptr ? 1 : 0, eps, 0, static_cast<int64_t>( slot_stride ) };
	vki::launch( "kda_chunk_prep", p, stream, num_heads, chunks );
	vki::launch( "kda_chunk_scan", p, stream, num_heads, 128 / 16 );
	vki::launch( "kda_chunk_out", p, stream, num_heads, chunks, 128 / 32 );
	vki::launch( "kda_chunk_norm", p, stream, num_heads, chunks );
}

// ---------------------------------------------------------------- MoE router (sigmoid routing) and combine

void MoERouter::route_topk( const pod::TensorView& x, const pod::TensorView& router_weights, const pod::TensorView& e_score_bias, int* d_topk_indices, backend::half_t* d_topk_weights,
	int hidden_size, int num_experts, int top_k, float routed_scaling_factor, backend::stream_t stream, int rows, const float* slot_bias, const pod::BatchRows*, int, const float* expert_bias,
	const uint32_t* keep_mask, int, uint32_t* keep_counts, const int*, int ) {
	ENGINE_ASSERT( slot_bias == nullptr && expert_bias == nullptr, "MoERouter::route_topk: router biases are CUDA only" );
	ENGINE_ASSERT( keep_mask == nullptr && keep_counts == nullptr, "MoERouter::route_topk: option keep is CUDA only" );
	ENGINE_ASSERT( rows >= 1 && rows <= pod::MAX_ROWS, "MoERouter::route_topk: rows out of range" );
	ENGINE_ASSERT( top_k <= 16 && num_experts <= 288 && hidden_size % 128 == 0, "MoERouter::route_topk: top_k / num_experts / hidden_size out of range" );
	const int slices = hidden_size / 128;
	float* partials = static_cast<float*>( vki::scratch( 15, static_cast<size_t>( rows ) * slices * 288 * sizeof( float ), stream ) );
	vki::RouterPartialsParams pa{ vki::dp( x.data ), vki::dp( router_weights.data ), vki::dp( partials ), hidden_size, num_experts, slices, slices };
	vki::launch( "router_partials", pa, stream, tiles( num_experts, 64 ), slices, rows );
	vki::SelectRouterParams ps{ vki::dp( partials ), vki::dp( e_score_bias.data ), vki::dp( d_topk_indices ), vki::dp( d_topk_weights ), num_experts, top_k, slices, slices,
		routed_scaling_factor, e_score_bias.data != nullptr ? 1 : 0 };
	vki::launch( "router_select", ps, stream, rows );
}

void MoERouter::combine( const backend::half_t* expert_parts, const backend::half_t* topk_weights, const backend::half_t* shared_out, backend::half_t* output, int hidden_size, int top_k,
	backend::stream_t stream ) {
	vki::CombinePartsParams p{ vki::dp( expert_parts ), vki::dp( topk_weights ), vki::dp( shared_out ), vki::dp( output ), hidden_size, top_k, shared_out != nullptr ? 1 : 0 };
	vki::launch( "moe_combine_parts", p, stream, tiles( hidden_size, 256 ) );
}

void MoERouter::accumulate( backend::half_t* accum_out, const backend::half_t* expert_out, backend::half_t weight, int hidden_size, backend::stream_t stream ) {
	vki::AccumParams p{ vki::dp( accum_out ), vki::dp( expert_out ), backend::to_float( weight ), hidden_size };
	vki::launch( "moe_accumulate", p, stream, tiles( hidden_size, 256 ) );
}

void MoERouter::accumulate( pod::TensorView& accum_out, const pod::TensorView& expert_out, backend::half_t weight, int hidden_size, backend::stream_t stream ) {
	accumulate( accum_out.ptr<backend::half_t>(), expert_out.ptr<const backend::half_t>(), weight, hidden_size, stream );
}

} // namespace engine::modules
