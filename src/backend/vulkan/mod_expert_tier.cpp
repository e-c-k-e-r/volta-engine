// Vulkan: the expert tier's placement (expert_cache < 1): a fraction of each layer's experts keeps its codes in device slots, the rest in host memory the device
// reads in place over the link (page-aligned host memory imported as a storage buffer with a device address, backend::host_alloc_pinned( Pin::Mapped )), through the
// layer's pointer table as the kernels read any expert. The CUDA tier (expert_tier.cu) swaps experts by their route counts, stages cold experts for prefill, streams
// them from the checkpoint and hands some to the CPU; here the residency is the initial set (the hottest experts of an expert_heat_file, else the first ones) and
// stays. Strong definitions of the placement entry points, over the weak stubs of src/backend/stubs/stubs_expert_tier.cpp.
#include "engine/modules/expert_tier.h"
#include "engine/backend/runtime.h"
#include "engine/backend/vulkan/device.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <numeric>

namespace engine::modules {

double ExpertTier::resident_fraction() {
	const double f = runtime::options().expert_cache;
	if ( f >= 1.0 ) return 1.0;
	if ( backend::vk::host_import_alignment() == 0 ) {
		LOG_WARN( "[experts] expert_cache %.2f: this Vulkan device cannot import host memory (VK_EXT_external_memory_host), every expert stays resident\n", f );
		return 1.0;
	}
	return f;
}

void ExpertTier::configure( int experts_per_layer, double fraction, const size_t bytes[3], const std::string& heat_file ) {
	experts = experts_per_layer;
	resident = std::max( 1, std::min( experts, static_cast<int>( fraction * experts_per_layer + 0.5 ) ) );
	slot_bytes = 0;
	for ( int i = 0; i < 3; ++i ) {
		part_bytes[i] = bytes[i];
		slot_bytes += bytes[i];
	}
	ENGINE_ASSERT( slot_bytes % 256 == 0, "ExpertTier: expert code bytes must be a multiple of 256" );
	max_swaps = 0;
	heat_path = heat_file;
	seed.clear();
	if ( !heat_path.empty() ) {
		// File: "VEH1", layers, experts (int32 each), then layers x experts uint64 counts
		std::ifstream f( heat_path, std::ios::binary );
		char magic[4] = {};
		int32_t nl = 0, ne = 0;
		if ( f && f.read( magic, 4 ) && std::string( magic, 4 ) == "VEH1" && f.read( reinterpret_cast<char*>( &nl ), 4 ) && f.read( reinterpret_cast<char*>( &ne ), 4 ) && ne == experts_per_layer && nl > 0 ) {
			seed.resize( static_cast<size_t>( nl ) * ne );
			if ( !f.read( reinterpret_cast<char*>( seed.data() ), static_cast<std::streamsize>( seed.size() * sizeof( uint64_t ) ) ) ) seed.clear();
		}
		LOG_INFO( "[experts] heat file %s: %s\n", heat_path.c_str(), seed.empty() ? "none usable, starting from experts 0..N-1" : "seeding the resident sets" );
	}
}

void ExpertTier::start( int experts_per_layer, double fraction, const size_t bytes[3], int rank, int tp, int layers, bool streamed, pod::MemoryArena& host,
	const std::vector<std::array<size_t, 3>>* per_layer ) {
	ENGINE_ASSERT( !streamed, "ExpertTier (Vulkan): expert_stream is CUDA only" );
	const std::string& heat = runtime::options().expert_heat_file;
	size_t largest[3] = { bytes[0], bytes[1], bytes[2] };
	if ( per_layer ) {
		ENGINE_ASSERT( static_cast<int>( per_layer->size() ) >= layers, "ExpertTier::start: sizes for every layer" );
		layer_bytes = *per_layer;
		for ( int p = 0; p < 3; ++p ) {
			largest[p] = 0;
			for ( const auto& b : layer_bytes ) largest[p] = std::max( largest[p], b[p] );
		}
	}
	configure( experts_per_layer, fraction, largest, heat.empty() ? std::string() : heat + ( tp > 1 ? ".r" + std::to_string( rank ) : std::string() ) );
	host_keep = 0;
	size_t cold = 0;
	for ( int L = 0; L < layers; ++L ) {
		const size_t slot = layer_bytes.empty() ? slot_bytes : layer_bytes[L][0] + layer_bytes[L][1] + layer_bytes[L][2];
		cold += static_cast<size_t>( experts - resident ) * slot + 2 * 256;   // the cold experts and the arena's alignment
	}
	ENGINE_ASSERT( engine::core::arena_create_pinned( host, cold + 4096 ), "ExpertTier (Vulkan): the host memory the device reads the cold experts from could not be allocated" );
	LOG_INFO( "[experts] expert tier: %d of %d experts per layer resident, %.2f GiB of codes read from host memory in place\n", resident, experts, static_cast<double>( cold ) / 1073741824.0 );
}

std::vector<int> ExpertTier::initial_set( int layer, int count ) const {
	if ( count <= 0 ) count = resident;
	std::vector<int> set( count );
	if ( seed.size() >= static_cast<size_t>( layer + 1 ) * experts ) {
		const uint64_t* c = seed.data() + static_cast<size_t>( layer ) * experts;
		std::vector<int> order( experts );
		std::iota( order.begin(), order.end(), 0 );
		std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return c[a] > c[b]; } );
		order.resize( count );
		std::sort( order.begin(), order.end() );
		return order;
	}
	std::iota( set.begin(), set.end(), 0 );
	return set;
}

int ExpertTier::swap_cap() const { return 0; }

void ExpertTier::save_heat() {}

ExpertTier::~ExpertTier() {}

void ExpertTier::add_layer( pod::MoELayerWeights* mw, pod::MemoryArena& device, pod::MemoryArena& host, std::vector<int> resident_set ) {
	Layer l;
	l.mw = mw;
	const int res = static_cast<int>( resident_set.size() );
	ENGINE_ASSERT( res >= resident && res <= experts, "ExpertTier::add_layer: resident set size" );
	for ( int p = 0; p < 3; ++p ) {
		l.part_bytes[p] = layer_bytes.empty() ? part_bytes[p] : layer_bytes[layers.size()][p];
		l.slot_bytes += l.part_bytes[p];
	}
	ENGINE_ASSERT( l.slot_bytes % 256 == 0, "ExpertTier: expert code bytes must be a multiple of 256" );
	l.slots = static_cast<uint8_t*>( engine::core::arena_alloc( device, static_cast<size_t>( res ) * l.slot_bytes, 256 ) );
	l.slot_of.assign( experts, -1 );
	l.owner.assign( res, -1 );
	l.host.assign( experts, nullptr );
	l.score.assign( experts, 0 );
	l.total.assign( experts, 0 );
	for ( int s = 0; s < res; ++s ) {
		l.slot_of[resident_set[s]] = s;
		l.owner[s] = resident_set[s];
	}
	for ( int e = 0; e < experts; ++e ) {
		if ( l.slot_of[e] >= 0 ) continue;
		l.host[e] = static_cast<uint8_t*>( engine::core::arena_alloc( host, l.slot_bytes, 256 ) );
		ENGINE_ASSERT( l.host[e] != nullptr, "ExpertTier::add_layer: host memory for the cold experts" );
	}
	layers.push_back( std::move( l ) );
}

void ExpertTier::code_arena( int layer, int expert, int part, pod::MemoryArena& out ) const {
	const Layer& l = layers[layer];
	uint8_t* base = l.slot_of[expert] >= 0 ? l.slots + static_cast<size_t>( l.slot_of[expert] ) * l.slot_bytes : l.host[expert];
	size_t off = 0;
	for ( int i = 0; i < part; ++i ) off += l.part_bytes[i];
	out.base_ptr = base + off;
	out.total_bytes = l.part_bytes[part];
	out.offset_bytes = 0;
	out.pinned = l.slot_of[expert] < 0;
	out.stream_skip = false;
}

// No route counts on this backend: nothing to swap
int ExpertTier::rebalance( int, backend::stream_t ) { return 0; }

} // namespace engine::modules
