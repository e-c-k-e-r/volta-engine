// Stubs (ENGINE_STUB, engine/backend/tiers.h): the FP8 and dense FP16 routed-expert kernels (original FP8 checkpoints; BF16 ones) exist on the CUDA backend only.
#include "engine/modules/fp8_moe.h"
#include "engine/modules/fp16_moe.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

ENGINE_STUB size_t FP8MoE::scratch_bytes( int, int, int ) { return 0; }

ENGINE_STUB void FP8MoE::forward( const FP8ExpertTable&, const backend::half_t*, int, const int*, const backend::half_t*, int, backend::half_t*, void*,
	uint32_t*, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "FP8MoE::forward" );
}

ENGINE_STUB size_t FP16MoE::scratch_bytes( int, int, int ) { return 0; }

ENGINE_STUB void FP16MoE::forward( const FP16ExpertTable&, const backend::half_t*, int, const int*, const backend::half_t*, int, backend::half_t*, void*,
	uint32_t*, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "FP16MoE::forward" );
}

} // namespace engine::modules
