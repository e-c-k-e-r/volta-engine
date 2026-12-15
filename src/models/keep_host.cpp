#include "engine/models/keep_host.h"
#include "engine/backend/runtime.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numeric>

namespace engine::models {

// The predictor file (tests/tools/keep_fit.py --out): int32 magic 'KEEP', version 1, layers, experts, then float32 [layers][experts][experts]
static constexpr int kKeepMagic = 0x5045454b;

void KeepHost::init( pod::MemoryArena& arena, int num_layers, int num_experts, int top_k, int slots, int rank, int groups ) {
	const std::string& path = runtime::options().keep;
	if ( path.empty() ) return;
	const double sparsity = runtime::options().keep_sparsity;
	ENGINE_ASSERT( sparsity >= 0.0 && sparsity < 1.0, "keep_sparsity must lie in [0, 1)" );
	FILE* f = std::fopen( path.c_str(), "rb" );
	ENGINE_ASSERT( f != nullptr, "keep: cannot read the predictor file" );
	int hdr[4] = {};
	ENGINE_ASSERT( std::fread( hdr, sizeof( int ), 4, f ) == 4 && hdr[0] == kKeepMagic && hdr[1] == 1, "keep: not a predictor file (keep_fit.py --out)" );
	ENGINE_ASSERT( hdr[2] == num_layers && hdr[3] == num_experts, "keep: the predictor file is for another model (layers / experts differ)" );
	layers_ = num_layers;
	experts_ = num_experts;
	top_k_ = top_k;
	words_ = ( num_experts + 31 ) / 32;
	slots_ = slots;
	rank_ = rank;
	ENGINE_ASSERT( groups >= 1 && num_experts % groups == 0, "keep: the experts do not split into the ranks' groups" );
	groups_ = groups;
	keep_ = std::max( top_k, static_cast<int>( std::lround( num_experts * ( 1.0 - sparsity ) ) ) );
	keep_ = ( keep_ + groups - 1 ) / groups * groups;   // an equal share per group
	pred_.resize( static_cast<size_t>( num_layers ) * num_experts * num_experts );
	ENGINE_ASSERT( std::fread( pred_.data(), sizeof( float ), pred_.size(), f ) == pred_.size(), "keep: the predictor file is truncated" );
	std::fclose( f );
	const size_t S = slots, LE = static_cast<size_t>( layers_ ) * experts_, LW = static_cast<size_t>( layers_ ) * words_;
	counts_ = static_cast<uint32_t*>( core::arena_alloc( arena, S * LE * sizeof( uint32_t ) ) );
	mask_ = static_cast<uint32_t*>( core::arena_alloc( arena, S * LW * sizeof( uint32_t ) ) );
	active_ = static_cast<int*>( core::arena_alloc( arena, S * sizeof( int ) ) );
	h_counts_.resize( LE );
	h_mask_.assign( S * LW, 0u );
	h_active_.assign( S, 0 );
	for ( int s = 0; s < slots; ++s ) reset( s, nullptr );
	backend::stream_sync( nullptr );
	if ( rank == 0 )
		LOG_INFO( "[keep] %s: %d layers x %d experts, a request's decode rows keep %d of each layer's experts (sparsity %.2f%s)\n", path.c_str(), num_layers, num_experts, keep_,
			sparsity, groups > 1 ? ", an equal share of each rank's" : "" );
}

void KeepHost::select( int slot, backend::stream_t stream ) {
	if ( !on() ) return;
	ENGINE_ASSERT( slot >= 0 && slot < slots_, "KeepHost::select: slot out of range" );
	const size_t LE = static_cast<size_t>( layers_ ) * experts_, LW = static_cast<size_t>( layers_ ) * words_;
	backend::memcpy_async( h_counts_.data(), counts_ + slot * LE, LE * sizeof( uint32_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	uint32_t* m = h_mask_.data() + slot * LW;
	std::vector<double> score( experts_ );
	std::vector<int> order( experts_ );
	for ( int l = 0; l < layers_; ++l ) {
		const uint32_t* c = h_counts_.data() + static_cast<size_t>( l ) * experts_;
		uint32_t* ml = m + static_cast<size_t>( l ) * words_;
		double total = 0.0;
		for ( int e = 0; e < experts_; ++e ) total += c[e];
		if ( total <= 0.0 ) {   // nothing counted (no prompt rows): every expert
			std::fill( ml, ml + words_, ~0u );
			continue;
		}
		std::fill( score.begin(), score.end(), 0.0 );
		const float* T = pred_.data() + static_cast<size_t>( l ) * experts_ * experts_;
		for ( int e = 0; e < experts_; ++e ) {
			if ( c[e] == 0 ) continue;
			const double r = c[e] / total;
			const float* row = T + static_cast<size_t>( e ) * experts_;
			for ( int g = 0; g < experts_; ++g ) score[g] += r * row[g];
		}
		std::iota( order.begin(), order.end(), 0 );
		std::fill( ml, ml + words_, 0u );
		const int gsize = experts_ / groups_, gkeep = keep_ / groups_;
		for ( int g = 0; g < groups_; ++g ) {
			auto first = order.begin() + g * gsize;
			std::partial_sort( first, first + gkeep, first + gsize, [&]( int a, int b ) { return score[a] > score[b] || ( score[a] == score[b] && a < b ); } );
			for ( int i = 0; i < gkeep; ++i ) ml[first[i] >> 5] |= 1u << ( first[i] & 31 );
		}
	}
	h_active_[slot] = 1;
	backend::memcpy_async( mask_ + slot * LW, m, LW * sizeof( uint32_t ), backend::Copy::H2D, stream );
	backend::memcpy_async( active_ + slot, &h_active_[slot], sizeof( int ), backend::Copy::H2D, stream );
}

void KeepHost::wanted( int layer, int first, int count, std::vector<uint8_t>& want ) const {
	want.assign( count, 0 );
	const size_t LW = static_cast<size_t>( layers_ ) * words_;
	for ( int s = 0; s < slots_; ++s ) {
		if ( !h_active_[s] ) continue;
		const uint32_t* ml = h_mask_.data() + s * LW + static_cast<size_t>( layer ) * words_;
		for ( int i = 0; i < count; ++i ) want[i] |= ( ml[( first + i ) >> 5] >> ( ( first + i ) & 31 ) ) & 1u;
	}
}

void KeepHost::save_counts( int slot, void* host_dst, backend::stream_t stream ) const {
	if ( on() ) backend::memcpy_async( host_dst, counts_ + slot * static_cast<size_t>( layers_ ) * experts_, counts_bytes(), backend::Copy::D2H, stream );
}

void KeepHost::load_counts( int slot, const void* host_src, backend::stream_t stream ) {
	if ( on() ) backend::memcpy_async( counts_ + slot * static_cast<size_t>( layers_ ) * experts_, host_src, counts_bytes(), backend::Copy::H2D, stream );
}

uint64_t KeepHost::set_hash( int slot ) const {
	uint64_t h = 1469598103934665603ull;
	const size_t LW = static_cast<size_t>( layers_ ) * words_;
	for ( size_t i = 0; on() && i < LW; ++i ) h = ( h ^ h_mask_[slot * LW + i] ) * 1099511628211ull;
	return h;
}

void KeepHost::clear( int slot, backend::stream_t stream, bool zero_counts ) {
	if ( !on() ) return;
	if ( zero_counts ) backend::memset_async( counts_ + slot * static_cast<size_t>( layers_ ) * experts_, 0, static_cast<size_t>( layers_ ) * experts_ * sizeof( uint32_t ), stream );
	ENGINE_ASSERT( slot >= 0 && slot < slots_, "KeepHost::clear: slot out of range" );
	const size_t LW = static_cast<size_t>( layers_ ) * words_;
	uint32_t* m = h_mask_.data() + slot * LW;
	std::fill( m, m + LW, ~0u );
	h_active_[slot] = 0;
	backend::memcpy_async( mask_ + slot * LW, m, LW * sizeof( uint32_t ), backend::Copy::H2D, stream );
	backend::memcpy_async( active_ + slot, &h_active_[slot], sizeof( int ), backend::Copy::H2D, stream );
}

void KeepHost::reset( int slot, backend::stream_t stream ) {
	clear( slot, stream, true );
}

void dump_route_rows( const char* path, int layer, int rows, int top_k, int stride, const pod::BatchRows* d_rows, const int* d_idx, const backend::half_t* d_w,
	backend::stream_t stream ) {
	const size_t m = static_cast<size_t>( rows );
	std::vector<int> slot( m ), pos( m ), ids( m * stride );
	std::vector<backend::half_t> w( m * stride );
	backend::stream_sync( stream );
	const char* rows_base = reinterpret_cast<const char*>( d_rows );
	backend::memcpy_async( slot.data(), rows_base + offsetof( pod::BatchRows, slot ), m * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( pos.data(), rows_base + offsetof( pod::BatchRows, pos ), m * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( ids.data(), d_idx, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( w.data(), d_w, w.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::vector<int16_t> slot16( m ), ids16( m * top_k );
	std::vector<backend::half_t> w_k( m * top_k );
	for ( size_t r = 0; r < m; ++r ) {
		slot16[r] = static_cast<int16_t>( slot[r] );
		for ( int k = 0; k < top_k; ++k ) {
			ids16[r * top_k + k] = static_cast<int16_t>( ids[r * stride + k] );
			w_k[r * top_k + k] = w[r * stride + k];
		}
	}
	if ( FILE* f = std::fopen( path, "ab" ) ) {
		const int hdr[4] = { layer, rows, top_k, -2 };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( slot16.data(), sizeof( int16_t ), m, f );
		std::fwrite( pos.data(), sizeof( int ), m, f );
		std::fwrite( ids16.data(), sizeof( int16_t ), ids16.size(), f );
		std::fwrite( w_k.data(), sizeof( backend::half_t ), w_k.size(), f );
		std::fclose( f );
	}
}

} // namespace engine::models
