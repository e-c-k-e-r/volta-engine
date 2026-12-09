// Vulkan backend: Gated DeltaNet entry points with a Slang kernel (gates, L2 norm, multi-row conv and recurrence, the chunked prefill
// recurrence, gated norm) and the single-row conv / recurrence forms composed from the rows kernels. The KDA forms stay weak stubs (stubs_gdn.cpp).
#include "mod_common.h"
#include "engine/modules/gdn.h"
#include "engine/backend/tiers.h"
#include <cmath>

namespace engine::modules {

namespace {
namespace vki = ::engine::backend::impl;

// Device address of the slot index for row `slot.row + m` (BatchRows lives in device memory); without a BatchRows, a zeroed int (slot 0)
uint64_t slot_index_addr( const pod::SlotRef& slot, int m, backend::stream_t stream ) {
	if ( slot.rows != nullptr ) return vki::rows_slot( slot.rows ) + static_cast<uint64_t>( slot.row + m ) * sizeof( int );
	void* zero = vki::scratch( 7, sizeof( int ), stream );   // its own slot (8 is the host MoE path's routes)
	backend::memset_async( zero, 0, sizeof( int ), stream );
	return vki::dp( zero );
}
}

void GDN::causal_conv1d_silu( pod::TensorView& qkv, pod::TensorView& conv_history, const pod::TensorView& conv_weights, int channels, backend::stream_t stream,
	const pod::SlotRef& slot, float* snap, const int* snap_on ) {
	// Snapshots are not supported on this form (as on the CPU backend)
	vki::ConvRowsParams p{ vki::dp( qkv.data ), vki::dp( conv_history.ptr<float>() ), vki::dp( conv_weights.data ), slot_index_addr( slot, 0, stream ), 0, 0,
		channels, 1, 0, conv_weights.data != nullptr, static_cast<int64_t>( slot.stride ), 0 };
	vki::launch( "causal_conv1d_silu_rows", p, stream, ( channels + 255 ) / 256 );
}

void GDN::recurrent_step( float* gdn_state, const pod::TensorView& qkv, const pod::TensorView& gate, const pod::TensorView& beta, pod::TensorView& attn_out,
	int num_k_heads, int num_v_heads, int head_dim, backend::stream_t stream, const pod::SlotRef& slot, float* snap, const int* snap_on ) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step (Vulkan): the kernel is specialized for head_dim 128" );
	const int tokens = ( qkv.ndim >= 1 && qkv.shape[0] > 0 ) ? qkv.shape[0] : 1;
	const size_t qkv_stride = static_cast<size_t>( 2 * num_k_heads + num_v_heads ) * head_dim;
	// Token by token, each resolving its own slot row
	for ( int m = 0; m < tokens; ++m ) {
		vki::RecurrentParams p{ vki::dp( gdn_state ), vki::dp( qkv.ptr<const backend::half_t>() + m * qkv_stride ), vki::dp( gate.ptr<const float>() + static_cast<size_t>( m ) * num_v_heads ),
			vki::dp( beta.ptr<const float>() + static_cast<size_t>( m ) * num_v_heads ), vki::dp( attn_out.ptr<backend::half_t>() + static_cast<size_t>( m ) * num_v_heads * head_dim ),
			slot_index_addr( slot, m, stream ), 0, 0, num_k_heads, num_v_heads, 1, 0, 1.0f / std::sqrt( static_cast<float>( head_dim ) ), static_cast<int64_t>( slot.stride ), 0 };
		vki::launch( "recurrent_step_rows", p, stream, num_v_heads, 1, 32 );
	}
}

void GDN::project_gates(
	const pod::TensorView& norm_hidden,
	const pod::TensorView& in_proj_a,
	const pod::TensorView& in_proj_b,
	const pod::TensorView& A_log,
	const pod::TensorView& dt_bias,
	pod::TensorView& gate_out,
	pod::TensorView& beta_out,
	int num_v_heads,
	int hidden_size,
	backend::stream_t stream,
	int rows
) {
	vki::GatesParams p{ vki::dp( norm_hidden.data ), vki::dp( in_proj_a.data ), vki::dp( in_proj_b.data ), vki::dp( A_log.data ), vki::dp( dt_bias.data ),
		vki::dp( gate_out.data ), vki::dp( beta_out.data ), num_v_heads, hidden_size, 1, 1 };
	vki::launch( "project_gates", p, stream, num_v_heads, rows );
}

void GDN::l2_norm_heads(
	pod::TensorView& qkv,
	int num_k_heads,
	int head_dim,
	backend::stream_t stream,
	bool scale_q,
	int rows,
	size_t row_stride
) {
	vki::L2Params p{ vki::dp( qkv.data ), num_k_heads, head_dim, scale_q ? 1 : 0, static_cast<int64_t>( row_stride ) };
	vki::launch( "l2_norm_heads", p, stream, num_k_heads * 2, rows );
}

void GDN::causal_conv1d_silu_rows(
	pod::TensorView& qkv,
	float* history,
	const pod::TensorView& conv_weights,
	int channels,
	int rows,
	const pod::BatchRows* d_rows,
	size_t slot_stride,
	float* snap,
	size_t snap_stride,
	int snap_rows,
	const int* snap_on,
	backend::stream_t stream
) {
	vki::ConvRowsParams p{ vki::dp( qkv.data ), vki::dp( history ), vki::dp( conv_weights.data ), vki::rows_slot( d_rows ), vki::dp( snap ), vki::dp( snap_on ),
		channels, rows, snap_rows, conv_weights.data != nullptr, static_cast<int64_t>( slot_stride ), static_cast<int64_t>( snap_stride ) };
	vki::launch( "causal_conv1d_silu_rows", p, stream, ( channels + 255 ) / 256 );
}

void GDN::causal_conv1d_silu_tiled(
	const pod::TensorView& src,
	pod::TensorView& dst,
	float* history,
	const pod::TensorView& conv_weights,
	int channels,
	int rows,
	const pod::BatchRows* d_rows,
	size_t slot_stride,
	backend::stream_t stream
) {
	const int tile = 16;
	vki::ConvTiledParams p{ vki::dp( src.data ), vki::dp( dst.data ), vki::dp( history ), vki::dp( conv_weights.data ), vki::rows_slot( d_rows ),
		channels, rows, tile, conv_weights.data != nullptr, static_cast<int64_t>( slot_stride ) };
	vki::launch( "causal_conv1d_silu_tiled", p, stream, ( channels + 127 ) / 128, ( rows + tile - 1 ) / tile );
	vki::launch( "causal_conv1d_history", p, stream, ( channels + 127 ) / 128 );
}

void GDN::recurrent_step_rows(
	float* gdn_state,
	const pod::TensorView& qkv,
	const pod::TensorView& gate,
	const pod::TensorView& beta,
	pod::TensorView& attn_out,
	int num_k_heads,
	int num_v_heads,
	int head_dim,
	int rows,
	const pod::BatchRows* d_rows,
	size_t slot_stride,
	float* snap,
	size_t snap_stride,
	int snap_rows,
	const int* snap_on,
	backend::stream_t stream
) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_rows (Vulkan): the kernel is specialized for head_dim 128" );
	vki::RecurrentParams p{ vki::dp( gdn_state ), vki::dp( qkv.data ), vki::dp( gate.data ), vki::dp( beta.data ), vki::dp( attn_out.data ),
		vki::rows_slot( d_rows ), vki::dp( snap ), vki::dp( snap_on ), num_k_heads, num_v_heads, rows, snap_rows,
		1.0f / std::sqrt( static_cast<float>( head_dim ) ), static_cast<int64_t>( slot_stride ), static_cast<int64_t>( snap_stride ) };
	// Group = (head, 1, column block), as the CUDA launcher: 32 x 4 threads, 32 blocks along z
	vki::launch( "recurrent_step_rows", p, stream, num_v_heads, 1, 32 );
}

// The chunked delta rule on the shader cores (gdn_chunk.slang): the scratch holds, per head and 64-row chunk, W and U, P, gamma, the state
// entering the chunk and its Delta (FP32), and per K head the padded K / Q of a partial last chunk
size_t GDN::recurrent_step_chunked_scratch_bytes( int rows, int num_k_heads, int num_v_heads ) {
	const size_t hc = static_cast<size_t>( rows + 63 ) / 64 * num_v_heads;
	return hc * ( 16384 + 4096 + 64 + 16384 + 8192 ) * sizeof( float ) + static_cast<size_t>( num_k_heads ) * 2 * 64 * 128 * sizeof( backend::half_t );
}

void GDN::recurrent_step_chunked(
	float* gdn_state,
	const pod::TensorView& qkv,
	const pod::TensorView& gate,
	const pod::TensorView& beta,
	pod::TensorView& attn_out,
	int num_k_heads,
	int num_v_heads,
	int head_dim,
	int rows,
	const pod::BatchRows* d_rows,
	size_t slot_stride,
	void* scratch,
	backend::stream_t stream
) {
	ENGINE_ASSERT( head_dim == 128, "GDN::recurrent_step_chunked (Vulkan): the kernels are specialized for head_dim 128" );
	ENGINE_ASSERT( num_v_heads % num_k_heads == 0, "GDN::recurrent_step_chunked (Vulkan): v heads must be a multiple of k heads" );
	const int chunks = ( rows + 63 ) / 64;
	const size_t hc = static_cast<size_t>( chunks ) * num_v_heads;
	float* wu = static_cast<float*>( scratch );
	float* pm = wu + hc * 16384;
	float* gam = pm + hc * 4096;
	float* s0 = gam + hc * 64;
	float* dd = s0 + hc * 16384;
	backend::half_t* pad = reinterpret_cast<backend::half_t*>( dd + hc * 8192 );
	vki::ChunkGdnParams p{ vki::dp( qkv.data ), vki::dp( gate.data ), vki::dp( beta.data ), vki::dp( gdn_state ), vki::rows_slot( d_rows ), vki::dp( attn_out.data ),
		vki::dp( wu ), vki::dp( pm ), vki::dp( gam ), vki::dp( s0 ), vki::dp( dd ), vki::dp( pad ), num_k_heads, num_v_heads, rows,
		1.0f / std::sqrt( static_cast<float>( head_dim ) ), static_cast<int64_t>( slot_stride ) };
	vki::launch( "gdn_chunk_prep", p, stream, num_v_heads, chunks );
	vki::launch( "gdn_chunk_scan", p, stream, num_v_heads, 128 / 16 );
	vki::launch( "gdn_chunk_out", p, stream, num_v_heads, chunks, 128 / 32 );
}

bool GDN::rows_fused_supported( int, int ) { return false; }
void GDN::rows_fused( const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&,
	float*, const pod::TensorView&, float*, const pod::TensorView&, const pod::TensorView&, pod::TensorView&, int, int, int, int, int, const pod::BatchRows*, size_t,
	size_t, float*, size_t, float*, size_t, int, const int*, int*, unsigned char*, size_t, const pod::TensorView*, const pod::TensorView*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::rows_fused" );
}
size_t GDN::rows_journal_row_bytes( int, int, int ) { return 0; }
bool GDN::in_proj_nvfp4( const pod::TensorView&, const pod::LinearWeight&, pod::TensorView&, const pod::LinearWeight&, pod::TensorView&, const pod::TensorView&,
	const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, pod::TensorView&, pod::TensorView&, int, int, int, backend::stream_t ) {
	return false;
}
void GDN::rows_replay( float*, size_t, size_t, int, int, const unsigned char*, size_t, size_t, int, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::rows_replay" );
}
bool GDN::kda_rows_fused_supported( int ) { return false; }
void GDN::kda_rows_fused( const pod::TensorView&, float*, const pod::TensorView&, size_t, float*, size_t, float*, size_t, float*, size_t, int, const int*,
	const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, const pod::TensorView&, pod::TensorView&, int, int, float, int, const pod::BatchRows*,
	unsigned char*, size_t, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::kda_rows_fused" );
}
void GDN::kda_rows_replay( float*, size_t, size_t, int, int, const unsigned char*, size_t, size_t, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "GDN::kda_rows_replay" );
}

void GDN::gated_rmsnorm(
	pod::TensorView& attn_out,
	const pod::TensorView& z,
	const pod::TensorView& norm_weight,
	int num_v_heads,
	int head_dim,
	backend::stream_t stream,
	bool use_sigmoid,
	int rows
) {
	vki::GatedNormParams p{ vki::dp( attn_out.data ), vki::dp( z.data ), vki::dp( norm_weight.data ), num_v_heads, head_dim, use_sigmoid ? 1 : 0, z.data != nullptr, norm_weight.data != nullptr };
	vki::launch( "gated_rmsnorm", p, stream, num_v_heads, rows );
}

} // namespace engine::modules
