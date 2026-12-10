// Vulkan module layer: SPIR-V kernel cache
#include "mod_common.h"
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>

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

void* scratch( int slot, size_t bytes, stream_t stream ) {
	struct Slot { void* p = nullptr; size_t bytes = 0; bool graphed = false; };   // graphed: a capture recorded the slot's buffer
	static std::vector<Slot> all_slots[ENGINE_NUM_GPUS];   // per device: a scratch buffer lives on the device that was current when it was made
	static std::mutex mus[ENGINE_NUM_GPUS];   // the threads sharing a device share its slots (a slot itself belongs to one caller at a time)
	std::lock_guard<std::mutex> lock( mus[get_device()] );
	auto& slots = all_slots[get_device()];
	vk::scratch_use( stream );
	if ( slot >= static_cast<int>( slots.size() ) ) slots.resize( slot + 1 );
	Slot& s = slots[slot];
	const bool capturing = vk::capturing( stream );
	if ( bytes > s.bytes ) {
		if ( s.p ) {
			if ( capturing || s.graphed ) {
				// a graph recorded the old buffer's address (one being captured now, or one captured before and replayed later: a decode graph's
				// slot grown by an eager prefill chunk), so it is not freed (each of those commands uses the slot on its own, the later ones the new
				// buffer); the graphs keep it alive for the run
				static std::vector<void*> retired;
				retired.push_back( s.p );
				s.graphed = false;
			}
			else {
				stream_sync( stream );   // recorded commands may reference the old buffer
				device_free( s.p );
			}
		}
		s.p = device_malloc( bytes );
		s.bytes = bytes;
	}
	if ( capturing ) s.graphed = true;
	return s.p;
}

} // namespace engine::backend::impl
