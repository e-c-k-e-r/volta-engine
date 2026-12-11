// Stubs (ENGINE_STUB, engine/backend/tiers.h): runtime steering exists on the CUDA / ROCm backends only.
#include "engine/modules/steer.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

ENGINE_STUB void ResidualSteer::apply( const SteerTables& tables, backend::half_t* hidden, const pod::BatchRows* d_rows, int rows, int layer_index, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "ResidualSteer::apply" );
	__builtin_unreachable();
}

ENGINE_STUB void ResidualSteer::apply_streams( const SteerTables& tables, float* streams, int hc, const pod::BatchRows* d_rows, int rows, int layer_index, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "ResidualSteer::apply_streams" );
	__builtin_unreachable();
}

ENGINE_STUB void ResidualSteer::penalize( const SteerTables& tables, backend::half_t* logits, int logit_cols, const pod::BatchRows* d_rows, int row0, int count,
	int shard_lo, int shard_cols, backend::stream_t stream ) {
	ENGINE_UNSUPPORTED( "ResidualSteer::penalize" );
	__builtin_unreachable();
}

} // namespace engine::modules
