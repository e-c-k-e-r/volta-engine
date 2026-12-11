// Vulkan: the expert tier's placement (expert_cache < 1): a fraction of each layer's experts keeps its codes in device slots, the rest in host memory the device
// reads in place over the link (page-aligned host memory imported as a storage buffer with a device address, backend::host_alloc_pinned( Pin::Mapped )), through the
// layer's pointer table as the kernels read any expert. The CUDA tier (expert_tier.cu) swaps experts by their route counts, stages cold experts for prefill, streams
// them from the checkpoint and hands some to the CPU; here the residency starts as the initial set (the hottest experts of an expert_heat_file, else the first
// ones) and rebalance swaps by the route counters (moe_heat, run beside the layer's MoE), the kernels reading the pointer tables the swaps rewrite. Strong definitions of the placement entry points, over the weak stubs of src/backend/stubs/stubs_expert_tier.cpp.
#include "engine/modules/expert_tier.h"
#include "engine/backend/runtime.h"
#include "engine/backend/vulkan/device.h"
#include "engine/core/arena.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>

// The option table, the arena and the log live in the host library, which the module-only smoke binaries do not link: bind them weakly (those binaries
// never configure a tier)
namespace engine::runtime {
__attribute__(( weak )) Options& options();
}
namespace engine::core {
__attribute__(( weak )) void* arena_alloc( pod::MemoryArena& arena, size_t bytes, size_t alignment );
__attribute__(( weak )) bool arena_create_pinned( pod::MemoryArena& arena, size_t total_bytes );
__attribute__(( weak )) void log_write( LogLevel level, const char* fmt, ... );
}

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
	max_swaps = runtime::options().expert_swaps;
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
			for ( auto& v : seed ) v /= 2;   // older runs count half, so the latest workload leads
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
		cold += static_cast<size_t>( experts - resident + 1 ) * slot + 3 * 256;   // the cold experts and the arena's alignment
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

int ExpertTier::swap_cap() const {
	if ( max_swaps >= 0 ) return max_swaps;
	// A swap moves two experts' bytes: the budget per rebalance pass is spread over the layers
	const size_t budget = static_cast<size_t>( std::max( 1, runtime::options().expert_swap_mib ) ) << 20;
	const size_t per_layer = budget / ( std::max<size_t>( 1, layers.size() ) * 2 * slot_bytes );
	return static_cast<int>( std::max<size_t>( 1, std::min<size_t>( 64, per_layer ) ) );
}

void ExpertTier::save_heat() {
	if ( heat_path.empty() || layers.empty() || !heat_dirty ) return;
	const std::string tmp = heat_path + ".tmp";
	{
		std::ofstream f( tmp, std::ios::binary );
		const int32_t nl = static_cast<int32_t>( layers.size() ), ne = experts;
		f.write( "VEH1", 4 );
		f.write( reinterpret_cast<const char*>( &nl ), 4 );
		f.write( reinterpret_cast<const char*>( &ne ), 4 );
		for ( const Layer& l : layers ) f.write( reinterpret_cast<const char*>( l.total.data() ), static_cast<std::streamsize>( l.total.size() * sizeof( uint64_t ) ) );
		if ( !f ) return;
	}
	std::error_code ec;
	std::filesystem::rename( tmp, heat_path, ec );   // over the previous file, on Windows too
	heat_dirty = false;
}

ExpertTier::~ExpertTier() { save_heat(); }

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
	if ( seed.size() >= ( layers.size() + 1 ) * static_cast<size_t>( experts ) ) std::copy_n( seed.begin() + layers.size() * experts, experts, l.total.begin() );
	for ( int s = 0; s < res; ++s ) {
		l.slot_of[resident_set[s]] = s;
		l.owner[s] = resident_set[s];
	}
	for ( int e = 0; e < experts; ++e ) {
		if ( l.slot_of[e] >= 0 ) continue;
		l.host[e] = static_cast<uint8_t*>( engine::core::arena_alloc( host, l.slot_bytes, 256 ) );
		ENGINE_ASSERT( l.host[e] != nullptr, "ExpertTier::add_layer: host memory for the cold experts" );
	}
	l.staging = static_cast<uint8_t*>( engine::core::arena_alloc( host, l.slot_bytes, 256 ) );   // the buffer a swap exchanges through
	ENGINE_ASSERT( l.staging != nullptr, "ExpertTier::add_layer: host memory for the swap buffer" );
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

// Reads and clears the layer's route counters, updates the scores and performs up to swap_cap() exchanges: the cold expert that scores clearly above the coldest
// resident one takes its slot (the slot's bytes go to the layer's staging buffer, the hot expert's bytes into the slot, and the two buffers trade roles), and the
// layer's pointer table is rewritten. The ordering of the decision follows the CUDA tier (expert_tier.cu)
int ExpertTier::rebalance( int layer, backend::stream_t stream ) {
	Layer& l = layers[layer];
	if ( l.mw->heat == nullptr || l.mw->device_ptrs == nullptr ) return 0;
	std::vector<uint32_t> heat( experts );
	backend::stream_sync( stream );
	backend::memcpy_async( heat.data(), l.mw->heat, static_cast<size_t>( experts ) * sizeof( uint32_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	backend::memset_async( l.mw->heat, 0, static_cast<size_t>( experts ) * sizeof( uint32_t ), stream );
	for ( int e = 0; e < experts; ++e ) {
		window_routes += heat[e];
		if ( l.slot_of[e] >= 0 ) window_hits += heat[e];
		l.score[e] = l.score[e] / 2 + heat[e];
		l.total[e] += heat[e];
	}
	// the recent scores blended with the long-run distribution of the layer's routes, so a settled resident set is not churned by a window's noise
	std::vector<uint64_t> eff( l.score );
	{
		double s_sum = 0.0, t_sum = 0.0;
		for ( int e = 0; e < experts; ++e ) { s_sum += static_cast<double>( l.score[e] ); t_sum += static_cast<double>( l.total[e] ); }
		const double cap_w = std::min( 100, std::max( 0, runtime::options().expert_history_pct ) ) / 100.0;
		const double w = ( s_sum > 0.0 && t_sum > 0.0 ) ? cap_w * t_sum / ( t_sum + 4.0 * s_sum ) : 0.0;
		if ( w > 0.0 )
			for ( int e = 0; e < experts; ++e ) eff[e] = static_cast<uint64_t>( ( 1.0 - w ) * static_cast<double>( l.score[e] ) + w * static_cast<double>( l.total[e] ) * s_sum / t_sum + 0.5 );
	}
	int done = 0;
	void* table = l.mw->device_ptrs;
	heat_dirty = true;
	const int cap = swap_cap();
	// the code rows of the table: trellis 9 x E (codes at 0, 3, 6), NVFP4 6 x E (0, 2, 4)
	const int row_step = l.mw->type == pod::QuantType::NVFP4 ? 2 : 3;
	for ( ; done < cap; ++done ) {
		int hot = -1, cold_res = -1;   // hottest cold expert, coldest resident one
		for ( int e = 0; e < experts; ++e ) {
			if ( l.slot_of[e] < 0 ) { if ( hot < 0 || eff[e] > eff[hot] ) hot = e; }
			else { if ( cold_res < 0 || eff[e] < eff[cold_res] ) cold_res = e; }
		}
		if ( hot < 0 || cold_res < 0 || eff[hot] < eff[cold_res] + eff[cold_res] / 2 + static_cast<uint64_t>( std::max( 0, runtime::options().expert_swap_margin ) ) ) break;
		const int slot = l.slot_of[cold_res];
		uint8_t* slot_ptr = l.slots + static_cast<size_t>( slot ) * l.slot_bytes;
		uint8_t* hot_buf = l.host[hot];
		backend::memcpy_async( l.staging, slot_ptr, l.slot_bytes, backend::Copy::D2D, stream );
		backend::memcpy_async( slot_ptr, hot_buf, l.slot_bytes, backend::Copy::D2D, stream );
		l.host[cold_res] = l.staging;
		l.host[hot] = nullptr;
		l.staging = hot_buf;
		l.slot_of[hot] = slot;
		l.slot_of[cold_res] = -1;
		l.owner[slot] = hot;
		// the kernels' tables point at the new homes; the host mirrors of the weights follow
		size_t off = 0;
		pod::LinearWeight* set[3] = { l.mw->gate, l.mw->up, l.mw->down };
		for ( int p = 0; p < 3; ++p ) {
			const void* ptr_hot = slot_ptr + off;
			const void* ptr_cold = l.host[cold_res] + off;
			const size_t row = static_cast<size_t>( row_step * p ) * experts;
			backend::memcpy_async( static_cast<const void**>( table ) + row + hot, &ptr_hot, sizeof( void* ), backend::Copy::H2D, stream );
			backend::memcpy_async( static_cast<const void**>( table ) + row + cold_res, &ptr_cold, sizeof( void* ), backend::Copy::H2D, stream );
			set[p][hot].w0.data = slot_ptr + off;
			set[p][cold_res].w0.data = l.host[cold_res] + off;
			off += l.part_bytes[p];
		}
		backend::stream_sync( stream );   // the pointers above are on the host stack
		++swaps;
		++l.version;
	}
	return done;
}

} // namespace engine::modules
