// Stubs (ENGINE_STUB, engine/backend/tiers.h): NemoChonk's kernels exist on the CUDA backend only.
#include "engine/modules/nemochonk.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

ENGINE_STUB void NemoChonk::wide_init( const backend::half_t*, float*, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::wide_init" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::wide_read( const float*, const WideRead&, const backend::half_t*, backend::half_t*, const WideRead&, const backend::half_t*, backend::half_t*,
	int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::wide_read" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::wide_site( float*, const WideWrite&, const backend::half_t*, int, const backend::half_t*, int, const WideRead&, const backend::half_t*,
	backend::half_t*, const WideRead&, const backend::half_t*, backend::half_t*, int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::wide_site" );
}

ENGINE_STUB void NemoChonk::gdp_gates( const backend::half_t*, const backend::half_t*, const backend::half_t*, const backend::half_t*, float, float*, float*, int, int, int, int,
	backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::gdp_gates" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::gdp_rows( float*, const backend::half_t*, size_t, const float*, const float*, backend::half_t*, int, int, int, int, int, const pod::BatchRows*,
	size_t, float*, size_t, int, const int*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::gdp_rows" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::gdp_gated_norm( backend::half_t*, const backend::half_t*, const backend::half_t*, int, int, float, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::gdp_gated_norm" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::relu2( backend::half_t*, size_t, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::relu2" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::vision_gemm_add( const backend::half_t*, const backend::half_t*, float*, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::vision_gemm_add" );
}

ENGINE_STUB void NemoChonk::vision_swiglu( const backend::half_t*, const backend::half_t*, backend::half_t*, size_t, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::vision_swiglu" );
}

ENGINE_STUB void NemoChonk::relu2_rows( const backend::half_t*, backend::half_t*, int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::relu2_rows" );
}

ENGINE_STUB void NemoChonk::rms_norm_slice( const backend::half_t*, const backend::half_t*, backend::half_t*, int, int, int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::rms_norm_slice" );
}

ENGINE_STUB void NemoChonk::layer_norm( const backend::half_t*, const backend::half_t*, const backend::half_t*, backend::half_t*, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::layer_norm" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::index_keys( const backend::half_t*, const backend::half_t*, const backend::half_t*, float, backend::half_t*, size_t, int, int,
	const pod::BatchRows*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::index_keys" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::index_scores( const backend::half_t*, const backend::half_t*, const backend::half_t*, size_t, int, int, float, float*, int, int, int,
	const pod::BatchRows*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::index_scores" );
	__builtin_unreachable();
}

ENGINE_STUB void NemoChonk::index_select( const float*, int, int, int*, int, int*, int, int, const pod::BatchRows*, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "NemoChonk::index_select" );
	__builtin_unreachable();
}

} // namespace engine::modules
