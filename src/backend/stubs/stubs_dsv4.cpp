// Weak stubs: the DeepSeek-V4.1 kernels exist on the CUDA backend only.
#include "engine/modules/dsv4.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

__attribute__(( weak )) void DSV4::window_store( const backend::half_t* kv, uint8_t* ring, const float* rope, int layer, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::window_store" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::compress( const backend::half_t* ckv, const backend::half_t* cscore, const backend::half_t* norm_w, float* cring_kv, float* cring_sc, backend::half_t* latent_out, uint8_t* comp_kv, const float* rope, int ratio, int rows, const pod::BatchRows* d_rows, size_t cring_slot_stride, size_t comp_slot_stride, float eps, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::compress" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::index_key_store( const backend::half_t* kraw, const backend::half_t* knorm_w, uint8_t* idx_k, const float* rope, int ratio, int rows, const pod::BatchRows* d_rows, size_t idx_slot_stride, float eps, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::index_key_store" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::indexer( const backend::half_t* q, const backend::half_t* w, const uint8_t* idx_k, float* scores, uint8_t* cand, int* sel, int* nsel, const float* rope, int ratio, int cap, int cand_mode, int cand_blocks, int cand_block, int rows, const pod::BatchRows* d_rows, size_t idx_slot_stride, bool tensor_cores, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::indexer" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::attend( const backend::half_t* q, const uint8_t* ring, const uint8_t* comp_kv, const int* sel, const int* nsel, const float* sink, const float* rope, backend::half_t* o, int nh, int layer, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, size_t comp_slot_stride, float* ws, backend::stream_t stream, int ) {
	ENGINE_UNSUPPORTED( "DSV4::attend" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::tap_store( const float* streams, backend::half_t* ring, int tap, int taps, int hidden, float scale, int floor_pos, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::tap_store" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::row_ring_store( const void*, void*, int, int, int, const pod::BatchRows*, size_t, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DSV4::row_ring_store" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::tap_gather( const backend::half_t* ring, backend::half_t* out, int slot, int first, int n, int taps, int hidden, size_t ring_slot_stride, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::tap_gather" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::dspark_attend( const backend::half_t* q, const uint8_t* ring, const uint8_t* blk, const float* sink, const float* rope, backend::half_t* o, int nh, int layer, int rows, const pod::BatchRows* d_rows, int slot, int w0, int t, size_t ring_slot_stride, float* ws, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::dspark_attend" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::dfly_attend( const backend::half_t*, const uint8_t*, const uint8_t*, const int*, const int*, const uint8_t*, const float*, const float*, const float*, backend::half_t*, int, int, int, const pod::BatchRows*, int, int, int, size_t, size_t, int, int, float*, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DSV4::dfly_attend" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::dfly_finish( const backend::half_t*, const backend::half_t*, const backend::half_t*, const float*, const float*, backend::half_t*, int, int, const pod::BatchRows*, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DSV4::dfly_finish" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DFly2::glm_sel_build( const int*, const int*, int*, int*, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DFly2::glm_sel_build" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DFly2::glm_block_attend( const backend::half_t*, const backend::half_t*, int, int, const float*, const float*, int, float, backend::half_t*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DFly2::glm_block_attend" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DFly2::glm_combine( const backend::half_t*, const backend::half_t*, const backend::half_t*, const float*, int, int, backend::half_t*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DFly2::glm_combine" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::gate_add( backend::half_t*, const backend::half_t*, const backend::half_t*, const backend::half_t*, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "DSV4::gate_add" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::concat_groups( const backend::half_t* in, backend::half_t* out, int groups, int n, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::concat_groups" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::route( const backend::half_t* x, const backend::half_t* w_t, const float* bias, const float* bias_vl, const uint8_t* img_flags, const int* perm, int* idx_out, backend::half_t* w_out, float* scratch, int hidden, int experts, int top_k, float scale, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::route" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::hc_collapse_norm( const float* streams, const float* pre, const backend::half_t* norm_w, backend::half_t* out, float* post, float post_scale, int hidden, float eps, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::hc_collapse_norm" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::hc_identity_pre( float* pre, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::hc_identity_pre" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::engram_gate( float* streams, const backend::half_t* kv, const float* w, const uint8_t* skip, int hidden, float eps, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::engram_gate" );
	__builtin_unreachable();
}

__attribute__(( weak )) void DSV4::linear_fp8( const backend::half_t* x, const uint8_t* w, const uint8_t* scales, backend::half_t* out, int m, int n, int k, backend::half_t* scratch, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DSV4::linear_fp8" );
	__builtin_unreachable();
}

} // namespace engine::modules
