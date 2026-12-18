// CPU and Vulkan backends: stubs (ENGINE_STUB, engine/backend/tiers.h) for the moe entry points that have no CPU or Vulkan implementation (CUDA/SM70 only or not yet ported).
// The CPU build overrides them with definitions of its own; the Vulkan build leaves out the ones it implements. Declarations come from engine/modules/moe.h.
#include "engine/modules/moe.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

ENGINE_STUB void MoERouter::select_topk( const float*, const pod::TensorView&, int*, backend::half_t*, int, int, float, int, bool, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "MoERouter::select_topk" );
	__builtin_unreachable();
}

ENGINE_STUB void MoERouter::exl3_moe_dispatch( const int* selected_experts, const backend::half_t* routing_weights, int64_t* expert_count, int64_t* token_sorted, backend::half_t* weight_sorted, int* cursors, int num_experts, int routing_first, int routing_last, int4* active_experts, backend::stream_t stream, int rows, int chunk_rows, uint32_t* heat, int top_k, int* route_pos ) {
	ENGINE_UNSUPPORTED( "MoERouter::exl3_moe_dispatch" );
	__builtin_unreachable();
}

} // namespace engine::modules
