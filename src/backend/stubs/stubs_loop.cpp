// Weak stubs: the looped-core adapter ops exist on the CUDA backend only.
#include "engine/modules/loop.h"
#include "engine/backend/tiers.h"

namespace engine::modules {

__attribute__(( weak )) void Loop::lora_add( const backend::half_t*, const float*, const float*, backend::half_t*, float*, int, int, int, int, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "Loop::lora_add" );
	__builtin_unreachable();
}

__attribute__(( weak )) void Loop::entry( const float*, const float*, float*, const float*, const float*, const float*, const float*, float*, int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "Loop::entry" );
	__builtin_unreachable();
}

__attribute__(( weak )) void Loop::entry_flat( const float*, const float*, float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, int, int, int, int, float, bool, bool, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "Loop::entry_flat" );
	__builtin_unreachable();
}

__attribute__(( weak )) void Loop::mixer( float*, const float*, const float*, const float*, const float*, const float*, const float*, float*, int, int, int, int, float, bool, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "Loop::mixer" );
	__builtin_unreachable();
}

__attribute__(( weak )) void Loop::loop_cd( float*, const float*, float, int, int, int, float, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "Loop::loop_cd" );
	__builtin_unreachable();
}

} // namespace engine::modules
