// Vulkan module layer: SPIR-V kernel cache
#include "mod_common.h"
#include "engine/core/scratch.h"
#include "engine/runtime/options.h"
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

// The option table too (exact_level)
namespace engine::runtime { __attribute__(( weak )) Options& options(); }

// The arena's scratch lives in the host library, which the module-only smoke binaries do not link: bind it weakly (those fall back to device allocations)
namespace engine::core { __attribute__(( weak )) void* scratch( const char* site, size_t bytes, uintptr_t sub ); }

#ifndef SLANG_SPV_DIR
	#error "SLANG_SPV_DIR must point at the generated .spv directory"
#endif

namespace engine::backend::impl {

vk::Pipeline* kernel( const char* name, uint32_t push_bytes ) {
	// Pipelines belong to a VkDevice: one cache per device (the rank threads call this concurrently)
	static std::map<std::string, vk::Pipeline*> caches[ENGINE_NUM_GPUS];
	static std::mutex mus[ENGINE_NUM_GPUS];
	std::lock_guard<std::mutex> lock( mus[get_device()] );
	auto& cache = caches[get_device()];
	auto it = cache.find( name );
	if ( it != cache.end() ) return it->second;
	const char* dir = std::getenv( "ENGINE_SPV_DIR" );
	const std::string path = std::string( dir ? dir : SLANG_SPV_DIR ) + "/" + name + ".spv";
	vk::Pipeline* p = vk::pipeline_create( path.c_str(), push_bytes );
	ENGINE_ASSERT( p != nullptr, "Vulkan backend: cannot create the compute pipeline from the .spv" );
	cache[name] = p;
	return p;
}

int exact_level() {
	static const int level = &engine::runtime::options != nullptr ? engine::runtime::exact_rows_level() : 1;
	return level;
}

void* scratch( int slot, size_t bytes, stream_t stream ) {
	// the arena's workspaces (engine::core::scratch: the scratch_mib budget, then the arena's free space), one block a slot: a grown slot takes a new
	// block and never frees the old one, so the graphs that recorded it replay safely and no workspace sits outside the arena's sizing
	vk::scratch_use( stream );
	if ( &engine::core::scratch != nullptr ) return engine::core::scratch( "vk.scratch", bytes, static_cast<uintptr_t>( slot ) );
	// the module-only smoke binaries (no host library): a device allocation a slot, grown the same way (the old one kept)
	struct Slot { void* p = nullptr; size_t bytes = 0; };
	static std::vector<Slot> all_slots[ENGINE_NUM_GPUS];
	static std::mutex mus[ENGINE_NUM_GPUS];
	std::lock_guard<std::mutex> lock( mus[get_device()] );
	auto& slots = all_slots[get_device()];
	if ( slot >= static_cast<int>( slots.size() ) ) slots.resize( slot + 1 );
	Slot& sl = slots[slot];
	if ( bytes > sl.bytes ) {
		sl.p = device_malloc( bytes );
		sl.bytes = bytes;
	}
	return sl.p;
}

} // namespace engine::backend::impl
