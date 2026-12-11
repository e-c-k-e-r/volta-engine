// Stubs (ENGINE_STUB, engine/backend/tiers.h): the MXFP4 routed-expert kernels (original FP4 checkpoints) exist on the CUDA backend only.
#include "engine/modules/fp4_moe.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

ENGINE_STUB size_t FP4MoE::scratch_bytes( int, int, int ) { return 0; }

ENGINE_STUB void FP4MoE::forward( const FP4ExpertTable&, const backend::half_t*, int, const int*, const backend::half_t*, int, backend::half_t*, void*,
	uint32_t*, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "FP4MoE::forward" );
}

} // namespace engine::modules
