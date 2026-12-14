#include "engine/modules/expert_tier.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <thread>
#include <mutex>
#include <chrono>
#include <unistd.h>
#include <fstream>
#include <numeric>

namespace engine::modules {

double ExpertTier::resident_fraction() {
	return runtime::options().expert_cache;
}

void ExpertTier::start( int experts_per_layer, double fraction, const size_t bytes[3], int rank, int tp, int layers, bool streamed, pod::MemoryArena& host,
	const std::vector<std::array<size_t, 3>>* per_layer ) {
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
	// every layer's cold experts (one layer's worth when streamed, plus the ones kept in RAM) and its staging buffer
	size_t cold = 0, stage = 0, all_slots = 0;
	for ( int L = 0; L < layers; ++L ) all_slots += layer_bytes.empty() ? slot_bytes : layer_bytes[L][0] + layer_bytes[L][1] + layer_bytes[L][2];
	host_keep = 0;
	if ( streamed && all_slots > 0 ) {
		const size_t budget = static_cast<size_t>( std::max( 0, runtime::options().expert_stream_host_gib ) ) << 30;
		host_keep = static_cast<int>( std::min<size_t>( static_cast<size_t>( experts - resident ), budget / all_slots ) );
		if ( host_keep > 0 ) LOG_INFO( "[experts] expert_stream: %d cold experts per layer kept in host memory (%.1f GiB), up to %d streamed\n", host_keep,
			static_cast<double>( host_keep ) * all_slots / 1073741824.0, experts - resident - host_keep );
	}
	for ( int L = 0; L < layers; ++L ) {
		const size_t slot = layer_bytes.empty() ? slot_bytes : layer_bytes[L][0] + layer_bytes[L][1] + layer_bytes[L][2];
		cold = streamed ? std::max( cold, static_cast<size_t>( experts - resident - host_keep ) * slot ) : cold + static_cast<size_t>( experts - resident ) * slot;
		stage += slot;
	}
	if ( streamed ) cold = 2 * cold + 512 + static_cast<size_t>( host_keep ) * all_slots + static_cast<size_t>( layers ) * 256;   // two rings and the kept experts
	if ( runtime::options().expert_synth ) cold = 0;
	ENGINE_ASSERT( engine::core::arena_create_pinned( host, cold + stage + 256 ), "ExpertTier: pinned expert tier allocation failed" );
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
		// File: "VEH1", layers, experts (int32 each), then layers x experts uint64 counts. Older runs count half, so the latest workload leads
		std::ifstream f( heat_path, std::ios::binary );
		char magic[4] = {};
		int32_t nl = 0, ne = 0;
		if ( f && f.read( magic, 4 ) && std::string( magic, 4 ) == "VEH1" && f.read( reinterpret_cast<char*>( &nl ), 4 ) && f.read( reinterpret_cast<char*>( &ne ), 4 ) && ne == experts_per_layer && nl > 0 ) {
			seed.resize( static_cast<size_t>( nl ) * ne );
			if ( !f.read( reinterpret_cast<char*>( seed.data() ), static_cast<std::streamsize>( seed.size() * sizeof( uint64_t ) ) ) ) seed.clear();
			for ( auto& v : seed ) v /= 2;
		}
		LOG_INFO( "[experts] heat file %s: %s\n", heat_path.c_str(), seed.empty() ? "none usable, starting from experts 0..N-1" : "seeding the resident sets" );
	}
}

int ExpertTier::assign_cpu( pod::MemoryArena& device ) {
	int total = 0;
	for ( Layer& l : layers ) {
		l.cpu_owned.assign( experts, 0 );
		for ( int e = 0; e < experts; ++e ) if ( l.slot_of[e] < 0 ) { l.cpu_owned[e] = 1; ++total; }
		l.cpu_owner_dev = static_cast<uint8_t*>( engine::core::arena_alloc( device, static_cast<size_t>( experts ), 256 ) );
		CUDA_CHECK( cudaMemcpy( l.cpu_owner_dev, l.cpu_owned.data(), static_cast<size_t>( experts ), cudaMemcpyHostToDevice ) );
	}
	return total;
}

int ExpertTier::swap_cap() const {
	if ( max_swaps >= 0 ) return max_swaps;
	// A swap moves two experts' bytes: the budget per rebalance pass is spread over the layers
	const size_t budget = static_cast<size_t>( std::max( 1, runtime::options().expert_swap_mib ) ) << 20;
	const size_t per_layer = budget / ( std::max<size_t>( 1, layers.size() ) * 2 * slot_bytes );
	return static_cast<int>( std::max<size_t>( 1, std::min<size_t>( 64, per_layer ) ) );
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
	std::rename( tmp.c_str(), heat_path.c_str() );
	heat_dirty = false;
}

ExpertTier::~ExpertTier() {
	if ( prefetch.joinable() ) prefetch.join();
	save_heat();
}

void ExpertTier::stage_init( pod::MemoryArena& device ) {
	if ( !active() || layers.empty() || runtime::options().expert_synth || runtime::options().expert_stage == 0 ) return;
	if ( runtime::options().expert_stage < 0 && stage_auto_off ) return;
	for ( const Layer& l : layers ) cold_max = std::max( cold_max, experts - static_cast<int>( l.owner.size() ) );
	const size_t tables = layers.size() * 9 * static_cast<size_t>( experts ) * sizeof( void* );
	// expert_stream: one buffer, as a layer's cold experts are read from the checkpoint once the previous layer has finished (the copy cannot run ahead)
	const int bufs = runtime::options().expert_stream ? 1 : 2;
	const size_t need = bufs * static_cast<size_t>( cold_max ) * slot_bytes + tables + 4096;
	if ( cold_max == 0 || device.total_bytes - device.offset_bytes < need ) {
		if ( cold_max > 0 ) LOG_WARN( "[experts] prefill staging off: it needs %.2f GiB of the arena, %.2f GiB are free\n", need / 1073741824.0, ( device.total_bytes - device.offset_bytes ) / 1073741824.0 );
		return;
	}
	for ( int i = 0; i < bufs; ++i ) stage_buf[i] = static_cast<uint8_t*>( engine::core::arena_alloc( device, static_cast<size_t>( cold_max ) * slot_bytes, 256 ) );
	if ( bufs == 1 ) stage_buf[1] = stage_buf[0];
	for ( Layer& l : layers ) {
		// The pointer table of the layer's experts: trellis 9 pointer rows, NVFP4 6 pointer rows then 3 rows of float global scales, FP8 / MXFP4 6 pointer rows
		const size_t table_bytes = l.mw->type == pod::QuantType::NVFP4 ? 6 * static_cast<size_t>( experts ) * sizeof( void* ) + 3 * static_cast<size_t>( experts ) * sizeof( float )
		                         : l.mw->type == pod::QuantType::FP8 || l.mw->type == pod::QuantType::MXFP4 ? 6 * static_cast<size_t>( experts ) * sizeof( void* )
		                         : l.mw->type == pod::QuantType::GGUF  ? 3 * static_cast<size_t>( experts ) * sizeof( void* )
		                                                              : 9 * static_cast<size_t>( experts ) * sizeof( void* );
		l.staged_dev = engine::core::arena_alloc( device, 9 * static_cast<size_t>( experts ) * sizeof( void* ), 256 );
		CUDA_CHECK( cudaMemcpy( l.staged_dev, l.mw->device_ptrs, table_bytes, cudaMemcpyDeviceToDevice ) );
	}
	cudaStream_t cs = nullptr;
	CUDA_CHECK( cudaStreamCreateWithFlags( &cs, cudaStreamNonBlocking ) );
	copy_stream = cs;
	for ( size_t i = 0; i < layers.size() + 2; ++i ) {
		cudaEvent_t ev = nullptr;
		CUDA_CHECK( cudaEventCreateWithFlags( &ev, cudaEventDisableTiming ) );
		( i < layers.size() ? ev_ready : ev_free ).push_back( ev );
	}
	staging_on = true;
	LOG_INFO( "[experts] prefill staging on: %d x %d cold experts (%.0f MiB) in device scratch\n", bufs, cold_max, static_cast<double>( bufs ) * cold_max * slot_bytes / 1048576.0 );
}

void ExpertTier::stage_prefetch( int layer, cudaStream_t stream ) {
	if ( !staging_on || layer < 0 || layer >= static_cast<int>( layers.size() ) ) return;
	Layer& l = layers[layer];
	if ( l.queued ) return;
	std::vector<int> cold;
	for ( int e = 0; e < experts; ++e ) if ( l.slot_of[e] < 0 ) cold.push_back( e );
	if ( cold.empty() ) return;
	const int parity = layer & 1;
	if ( l.built != l.version ) {
		// Gate, up and down code pointers (trellis rows 0, 3, 6 of the table; NVFP4 and FP8 rows 0, 2, 4, the scales being rows 1, 3, 5): resident experts keep their
		// slots, cold ones go to their place in the stage buffer
		const int row_step = l.mw->type == pod::QuantType::NVFP4 || l.mw->type == pod::QuantType::FP8 || l.mw->type == pod::QuantType::MXFP4 ? 2 : l.mw->type == pod::QuantType::GGUF ? 1 : 3;
		std::vector<const void*> row( experts );
		std::vector<int> rank( experts, -1 );
		for ( size_t k = 0; k < cold.size(); ++k ) rank[cold[k]] = static_cast<int>( k );
		size_t off = 0;
		for ( int p = 0; p < 3; ++p ) {
			for ( int e = 0; e < experts; ++e ) {
				row[e] = l.slot_of[e] >= 0 ? static_cast<const void*>( l.slots + static_cast<size_t>( l.slot_of[e] ) * l.slot_bytes + off )
				                           : static_cast<const void*>( stage_buf[parity] + static_cast<size_t>( rank[e] ) * l.slot_bytes + off );
			}
			CUDA_CHECK( cudaMemcpyAsync( static_cast<const void**>( l.staged_dev ) + static_cast<size_t>( row_step * p ) * experts, row.data(), experts * sizeof( void* ), cudaMemcpyHostToDevice, stream ) );
			off += l.part_bytes[p];
		}
		l.built = l.version;
	}
	cudaStream_t cs = static_cast<cudaStream_t>( copy_stream );
	CUDA_CHECK( cudaStreamWaitEvent( cs, static_cast<cudaEvent_t>( ev_free[parity] ), 0 ) );
	for ( size_t k = 0; k < cold.size(); ++k ) {
		CUDA_CHECK( cudaMemcpyAsync( stage_buf[parity] + k * l.slot_bytes, l.host[cold[k]], l.slot_bytes, cudaMemcpyHostToDevice, cs ) );
	}
	CUDA_CHECK( cudaEventRecord( static_cast<cudaEvent_t>( ev_ready[layer] ), cs ) );
	l.queued = true;
}

bool ExpertTier::stage_begin( int layer, cudaStream_t stream ) {
	if ( !staging_on || layer < 0 || layer >= static_cast<int>( layers.size() ) ) return false;   // the MTP head's MoE has no tier layer
	stage_prefetch( layer, stream );
	Layer& l = layers[layer];
	if ( !l.queued ) return false;
	CUDA_CHECK( cudaStreamWaitEvent( stream, static_cast<cudaEvent_t>( ev_ready[layer] ), 0 ) );
	l.mw->staged_ptrs = l.staged_dev;
	return true;
}

void ExpertTier::stage_end( int layer, cudaStream_t stream ) {
	if ( !staging_on || layer < 0 || layer >= static_cast<int>( layers.size() ) ) return;
	Layer& l = layers[layer];
	if ( !l.queued ) return;
	CUDA_CHECK( cudaEventRecord( static_cast<cudaEvent_t>( ev_free[layer & 1] ), stream ) );
	l.queued = false;
	l.mw->staged_ptrs = nullptr;
}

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
	const size_t slot_bytes = l.slot_bytes;
	l.slots = static_cast<uint8_t*>( engine::core::arena_alloc( device, static_cast<size_t>( res ) * slot_bytes, 256 ) );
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
	if ( stream_mode() && ring[0] == nullptr ) {   // the largest layer's
		for ( int i = 0; i < 2; ++i ) ring[i] = static_cast<uint8_t*>( engine::core::arena_alloc( host, cold_bytes_per_layer(), 256 ) );
	}
	uint8_t* const my_ring = ring[layers.size() & 1];
	l.src.assign( static_cast<size_t>( experts ) * 3, Layer::Src{} );
	l.streamed.assign( experts, 0 );
	size_t cold_i = 0;
	int kept = 0;
	for ( int e = 0; e < experts; ++e ) {
		if ( l.slot_of[e] >= 0 || runtime::options().expert_synth ) continue;
		// streamed: the first host_keep cold experts keep a buffer of their own (loaded once), the others share the ring
		if ( stream_mode() && kept >= host_keep ) {
			l.host[e] = my_ring + cold_i * slot_bytes;
			l.streamed[e] = 1;
			++cold_i;
			continue;
		}
		l.host[e] = static_cast<uint8_t*>( engine::core::arena_alloc( host, slot_bytes, 256 ) );
		ENGINE_ASSERT( l.host[e] != nullptr, "ExpertTier::add_layer: pinned host memory for the cold experts" );
		kept += stream_mode() ? 1 : 0;
	}
	l.staging = static_cast<uint8_t*>( engine::core::arena_alloc( host, slot_bytes, 256 ) );
	layers.push_back( std::move( l ) );
}

void ExpertTier::code_arena( int layer, int expert, int part, pod::MemoryArena& out ) const {
	const Layer& l = layers[layer];
	// expert_synth: a cold expert shares the device slot of resident slot (expert mod resident), so every read is a device read
	const bool synth = runtime::options().expert_synth && l.slot_of[expert] < 0;
	uint8_t* base = l.slot_of[expert] >= 0 ? l.slots + static_cast<size_t>( l.slot_of[expert] ) * l.slot_bytes
		: synth ? l.slots + static_cast<size_t>( expert % resident ) * l.slot_bytes : l.host[expert];
	size_t off = 0;
	for ( int i = 0; i < part; ++i ) off += l.part_bytes[i];
	out.base_ptr = base + off;
	out.total_bytes = l.part_bytes[part];
	out.offset_bytes = 0;
	out.pinned = l.slot_of[expert] < 0 && !synth;
	out.stream_skip = out.pinned && runtime::options().expert_stream && !l.streamed.empty() && l.streamed[expert];
}

bool ExpertTier::stream_mode() {
	return runtime::options().expert_stream;
}

void ExpertTier::set_source( int layer, int expert, int part, int fd, size_t off, size_t bytes ) {
	// The repository that opened the shard closes it when loading ends: keep one duplicate per shard for the whole run (the ranks load at once)
	static std::mutex mu;
	static std::vector<std::pair<int, int>> dups;
	std::lock_guard<std::mutex> lock( mu );
	int mine = -1;
	for ( const auto& d : dups ) if ( d.first == fd ) mine = d.second;
	if ( mine < 0 ) { mine = dup( fd ); dups.emplace_back( fd, mine ); }
	layers[layer].src[static_cast<size_t>( expert ) * 3 + part] = Layer::Src{ mine, off, bytes };
}

void ExpertTier::stream_read( int layer ) {
	const Layer& l = layers[layer];
	std::vector<int> cold;
	for ( int e = 0; e < experts; ++e ) if ( l.host[e] != nullptr && l.streamed[e] ) cold.push_back( e );
	const int nthreads = 8;
	std::vector<std::thread> pool;
	for ( int t = 0; t < nthreads; ++t ) {
		pool.emplace_back( [&, t]() {
			for ( size_t i = t; i < cold.size(); i += nthreads ) {
				const int e = cold[i];
				size_t dst_off = 0;
				for ( int p = 0; p < 3; ++p ) {
					const Layer::Src& s = l.src[static_cast<size_t>( e ) * 3 + p];
					ENGINE_ASSERT( s.fd >= 0 && s.bytes == l.part_bytes[p], "ExpertTier::stream_read: no source for a cold expert" );
					size_t done = 0;
					while ( done < s.bytes ) {
						const ssize_t n = pread( s.fd, l.host[e] + dst_off + done, s.bytes - done, static_cast<off_t>( s.off + done ) );
						if ( n <= 0 ) LOG_ERROR( "ExpertTier::stream_read: pread returned %zd (errno %d) at offset %zu of %zu bytes\n", n, errno, s.off + done, s.bytes );
						ENGINE_ASSERT( n > 0, "ExpertTier::stream_read: read failed" );
						done += static_cast<size_t>( n );
					}
					dst_off += l.part_bytes[p];
				}
			}
		} );
	}
	for ( auto& th : pool ) th.join();
}

void ExpertTier::stream_fill( int layer, cudaStream_t stream ) {
	// The previous layer's kernels (and its staging copy) still read its ring, which the next layer's background read reuses
	const auto t0 = std::chrono::steady_clock::now();
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	const auto t1 = std::chrono::steady_clock::now();
	// this layer's experts: read in the background while the previous layer ran, or (a first layer, or out of order) now
	bool ready = false;
	if ( prefetch.joinable() ) {
		prefetch.join();
		ready = prefetched == layer;
	}
	if ( !ready ) stream_read( layer );
	const auto t2 = std::chrono::steady_clock::now();
	// the next layer's during this one (its ring is the previous layer's, which the GPU has finished with)
	const int next = ( layer + 1 ) % static_cast<int>( layers.size() );
	prefetched = -1;
	if ( next != layer && ( next & 1 ) != ( layer & 1 ) ) {
		prefetched = next;
		prefetch = std::thread( [this, next]() { stream_read( next ); } );
	}
	auto ms = []( auto a, auto b ) { return std::chrono::duration<double, std::milli>( b - a ).count(); };
	LOG_DEBUG( "[experts] stream_fill layer %d: %.1f ms waiting for the GPU, then %.1f ms for its experts (%s)\n", layer, ms( t0, t1 ), ms( t1, t2 ),
		ready ? "read in the background" : "read now" );
}

int ExpertTier::rebalance( int layer, cudaStream_t stream ) {
	if ( runtime::options().expert_synth || runtime::options().expert_stream ) return 0;   // the cold experts alias resident slots: nothing to swap
	Layer& l = layers[layer];
	std::vector<uint32_t> heat( experts );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaMemcpy( heat.data(), l.mw->heat, static_cast<size_t>( experts ) * sizeof( uint32_t ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemset( l.mw->heat, 0, static_cast<size_t>( experts ) * sizeof( uint32_t ) ) );
	for ( int e = 0; e < experts; ++e ) {
		window_routes += heat[e];
		if ( l.slot_of[e] >= 0 ) window_hits += heat[e];
		l.score[e] = l.score[e] / 2 + heat[e];
		l.total[e] += heat[e];
	}
	// What the swap decision compares: the recent window scores blended with the long-run distribution of the layer's routes, so a good
	// resident set (a seeded one, or one the layer has settled into) is not churned by a window's noise. The weight of the history grows
	// with how much of it there is (a cold start follows the first windows), up to expert_history_pct.
	std::vector<uint64_t> eff( l.score );
	{
		double s_sum = 0.0, t_sum = 0.0;
		for ( int e = 0; e < experts; ++e ) { s_sum += static_cast<double>( l.score[e] ); t_sum += static_cast<double>( l.total[e] ); }
		const double cap_w = std::min( 100, std::max( 0, runtime::options().expert_history_pct ) ) / 100.0;
		const double w = ( s_sum > 0.0 && t_sum > 0.0 ) ? cap_w * t_sum / ( t_sum + 4.0 * s_sum ) : 0.0;
		if ( w > 0.0 ) {
			for ( int e = 0; e < experts; ++e ) eff[e] = static_cast<uint64_t>( ( 1.0 - w ) * static_cast<double>( l.score[e] ) + w * static_cast<double>( l.total[e] ) * s_sum / t_sum + 0.5 );
		}
	}
	int done = 0;
	heat_dirty = true;
	const int cap = swap_cap();
	for ( ; done < cap; ++done ) {
		int hot = -1, cold_res = -1; // hottest cold expert, coldest resident one
		for ( int e = 0; e < experts; ++e ) {
			if ( l.slot_of[e] < 0 ) { if ( hot < 0 || eff[e] > eff[hot] ) hot = e; }
			else { if ( cold_res < 0 || eff[e] < eff[cold_res] ) cold_res = e; }
		}
		if ( hot < 0 || cold_res < 0 || eff[hot] < eff[cold_res] + eff[cold_res] / 2 + static_cast<uint64_t>( std::max( 0, runtime::options().expert_swap_margin ) ) ) break;
		exchange( layer, hot, cold_res, stream );
	}
	return done;
}


void ExpertTier::exchange( int layer, int in, int out, cudaStream_t stream ) {
	Layer& l = layers[layer];
	void* table = l.mw->device_ptrs;
	const int slot = l.slot_of[out];
	uint8_t* slot_ptr = l.slots + static_cast<size_t>( slot ) * l.slot_bytes;
	uint8_t* in_buf = l.host[in];
	// The slot's bytes into the layer's staging buffer, the incoming expert's bytes into the slot
	CUDA_CHECK( cudaMemcpyAsync( l.staging, slot_ptr, l.slot_bytes, cudaMemcpyDeviceToHost, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( slot_ptr, in_buf, l.slot_bytes, cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	l.host[out] = l.staging;
	l.host[in] = nullptr;
	l.staging = in_buf;
	l.slot_of[in] = slot;
	l.slot_of[out] = -1;
	l.owner[slot] = in;
	// Point the kernels' tables at the new homes (gate, up, down codes: rows 0, 3, 6 of the trellis 9 x E pointer table, rows 0, 2, 4 of the
	// NVFP4 or FP8 6 x E table, where the scales are the rows between)
	const int row_step = l.mw->type == pod::QuantType::NVFP4 || l.mw->type == pod::QuantType::FP8 || l.mw->type == pod::QuantType::MXFP4 ? 2 : l.mw->type == pod::QuantType::GGUF ? 1 : 3;
	const void* ptrs_in[3], *ptrs_out[3];
	size_t off = 0;
	for ( int p = 0; p < 3; ++p ) {
		ptrs_in[p] = slot_ptr + off;
		ptrs_out[p] = l.host[out] + off;
		off += l.part_bytes[p];
		const size_t row = static_cast<size_t>( row_step * p ) * experts;
		CUDA_CHECK( cudaMemcpy( static_cast<const void**>( table ) + row + in, &ptrs_in[p], sizeof( void* ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( static_cast<const void**>( table ) + row + out, &ptrs_out[p], sizeof( void* ), cudaMemcpyHostToDevice ) );
	}
	// Host mirrors of the weights
	off = 0;
	for ( int p = 0; p < 3; ++p ) {
		pod::LinearWeight* set[3] = { l.mw->gate, l.mw->up, l.mw->down };
		set[p][in].w0.data = slot_ptr + off;
		set[p][out].w0.data = l.host[out] + off;
		off += l.part_bytes[p];
	}
	if ( !l.cpu_owned.empty() ) {
		if ( on_cold ) on_cold( layer, out );
		l.cpu_owned[in] = 0; l.cpu_owned[out] = 1;
		CUDA_CHECK( cudaMemcpy( l.cpu_owner_dev + in, &l.cpu_owned[in], 1, cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( l.cpu_owner_dev + out, &l.cpu_owned[out], 1, cudaMemcpyHostToDevice ) );
	}
	++swaps;
	++l.version;
}

int ExpertTier::make_resident( int layer, const std::vector<uint8_t>& want, cudaStream_t stream ) {
	if ( runtime::options().expert_synth || runtime::options().expert_stream ) return 0;
	Layer& l = layers[layer];
	int done = 0;
	for ( int in = 0; in < experts; ++in ) {
		if ( !want[in] || l.slot_of[in] >= 0 ) continue;
		int out = -1;   // the lowest scored resident expert not wanted
		for ( int e = 0; e < experts; ++e )
			if ( !want[e] && l.slot_of[e] >= 0 && ( out < 0 || l.score[e] < l.score[out] ) ) out = e;
		if ( out < 0 ) break;   // every slot holds a wanted expert
		exchange( layer, in, out, stream );
		++done;
	}
	return done;
}

} // namespace engine::modules
