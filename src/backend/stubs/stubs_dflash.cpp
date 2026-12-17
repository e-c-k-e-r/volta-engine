// CPU and Vulkan backends: stubs (ENGINE_STUB, engine/backend/tiers.h) for the DFlash speculator and its top-k kernels (src/spec/*.cu, CUDA/SM70 only).
// The CPU build overrides them with definitions of its own; the Vulkan build leaves out the ones it implements.
#include "engine/spec/dflash.h"
#include "engine/backend/tiers.h"

namespace engine::spec {

ENGINE_STUB void dflash_f16_rows( const DFlashRowsProj*, int, const backend::half_t*, int, int, bool, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "dflash_f16_rows" );
	__builtin_unreachable();
}

ENGINE_STUB bool dflash_f16_gemv_splitk_ok( int, int ) { return false; }

ENGINE_STUB void dflash_f16_gemv_splitk( const backend::half_t*, const backend::half_t*, backend::half_t*, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "dflash_f16_gemv_splitk" );
	__builtin_unreachable();
}

ENGINE_STUB void dflash_f16_gemv_splitk_f32( const backend::half_t*, const backend::half_t*, float*, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "dflash_f16_gemv_splitk_f32" );
	__builtin_unreachable();
}

#if !defined( ENGINE_BACKEND_VULKAN )   // Vulkan: mod_spec.cpp
ENGINE_STUB void dflash2_topk_shard(
	const backend::half_t* logits, int rows, int row_stride, int columns, int k, float* values, int* indices, int index_offset,
	float* part_v, int* part_ix, int* counters, backend::stream_t stream
) {
	ENGINE_UNSUPPORTED( "dflash2_topk_shard" );
	__builtin_unreachable();
}

ENGINE_STUB void logits_lse_shard( const backend::half_t* logits, int rows, int row_stride, int columns, float* out, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "logits_lse_shard" );
	__builtin_unreachable();
}
#endif

ENGINE_STUB bool dflash_gather( const DFlashCopy* copies, int count, backend::stream_t stream ) {
	( void ) copies; ( void ) count; ( void ) stream;
	return false;   // the caller's peer copies
}

#if !defined( ENGINE_BACKEND_VULKAN )   // Vulkan: mod_spec.cpp
ENGINE_STUB void dflash2_topk_merge(
	const float* part_vals, const int* part_ix, int tp_size, int rows, int k, float* out_vals, int* out_ix, int part_rows, backend::stream_t stream
) {
	ENGINE_UNSUPPORTED( "dflash2_topk_merge" );
	__builtin_unreachable();
}
#endif

ENGINE_STUB DFlashSpeculator::DFlashSpeculator() {
	// Default state only: init() is unsupported on these backends
}

ENGINE_STUB DFlashSpeculator::~DFlashSpeculator() {
	// Nothing was ever initialized: init() is unsupported on this backend
}

ENGINE_STUB bool DFlashSpeculator::init( const pod::DFlashConfig& config, int device, pod::MemoryArena& arena, backend::stream_t stream, int rank, int tp_size ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::init" );
	__builtin_unreachable();
}

ENGINE_STUB bool DFlashSpeculator::load_weights( const char* model_dir, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::load_weights" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::draft_backbone( const pod::TensorView& embed_table, int anchor_token, const backend::half_t* tapped_states, int block_pos0, int taps_cap, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::draft_backbone" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::prefill_context( const backend::half_t* tapped_states, int upto, int taps_cap, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::prefill_context" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::project_gate( int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::project_gate" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::set_walk_anchor( int anchor, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::set_walk_anchor" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::draft_select( const float* vals, const int* ix, int rows, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::draft_select" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::stage_book_rows( const int* cand_idx, int anchor, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "DFlashSpeculator::stage_book_rows" );
	__builtin_unreachable();
}

ENGINE_STUB void DFlashSpeculator::destroy() {
	// Nothing to release: init() is unsupported on this backend
}

} // namespace engine::spec
