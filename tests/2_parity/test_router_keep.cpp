// Per-request expert pruning in the routers (option keep): a per-slot set of allowed experts and the route counts of the slots that route on every
// expert. The softmax router (the Qwen family, route_softmax_topk), GLM's sigmoid router (route_topk) and DeepSeek-V4.1's sqrt-softplus router
// (DSV4::route, its sets and counts by engine id through a permutation), each on decode-sized rows (the fused router; DeepSeek: partial logits) and
// a prefill-sized block (logits, then the select kernel): a full set selects and weighs exactly as no set; a slot's rows choose only inside its set,
// the weights from the chosen experts' logits as without a set (softmax over them; GLM: raw sigmoid scores over their sum times 2.5; DeepSeek:
// sqrt(softplus) scores over their sum times 1.5); the other slot's rows are unchanged; only the rows of slots not yet selecting add to their
// slot's counts, one per route.
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/core/arena.h"
#include "engine/core/batch.h"
#include "engine/modules/moe.h"
#include "engine/modules/dsv4.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace engine;
using backend::half_t;

namespace {

uint32_t g_seed = 23;
float rnd() { g_seed = g_seed * 1664525u + 1013904223u; return ( static_cast<float>( g_seed >> 8 ) / 16777216.0f ) - 0.5f; }

}   // namespace

int main() {
	std::printf( "=== router keep sets (per-slot allowed experts, prompt route counts) ===\n" );
	backend::set_device( 0 );
	const int S = 2;
	pod::MemoryArena arena{};
	ENGINE_ASSERT( core::arena_create( arena, 0, size_t( 64 ) << 20 ), "arena" );
	int fails = 0;
	static const char* const kName[3] = { "softmax", "GLM", "DeepSeek" };
	auto expect = [&]( bool c, const char* what, int m, int kind ) { std::printf( "  %-8s %3d rows: %-66s %s\n", kName[kind], m, what, c ? "PASS" : "FAIL" ); fails += c ? 0 : 1; };
	for ( const int kind : { 0, 1, 2 } )
	for ( const int M : { 6, 12, 40 } ) {   // 6, 12: the fused decode router (12 in two launches); 40: logits then the select kernel
		const int glm = kind == 1, ds = kind == 2;
		// Qwen4-35B-A3B's router shape, GLM-5.3-Flash's, DeepSeek-V4.1-Flash's
		const int H = ds ? 5120 : glm ? 4096 : 2048, E = ds ? 384 : glm ? 288 : 256, W = E / 32, K = ds ? 6 : 8;
		std::vector<float> xv( static_cast<size_t>( M ) * H ), wv( static_cast<size_t>( E ) * H );
		for ( float& v : xv ) v = rnd();
		for ( float& v : wv ) v = rnd() * 0.1f;
		std::vector<half_t> xh( xv.size() ), wh( wv.size() );
		for ( size_t i = 0; i < xv.size(); ++i ) xh[i] = backend::from_float_half( xv[i] );
		for ( size_t i = 0; i < wv.size(); ++i ) wh[i] = backend::from_float_half( wv[i] );
		const int xd[2] = { M, H }, wd[2] = { H, E };   // router weights are [hidden][experts]
		pod::TensorView x = core::arena_alloc_tensor( arena, pod::DType::FP16, xd, 2 ), w = core::arena_alloc_tensor( arena, pod::DType::FP16, wd, 2 );
		const int bd[1] = { E };
		pod::TensorView eb = core::arena_alloc_tensor( arena, pod::DType::FP32, bd, 1 );   // GLM's e_score_bias (selection only)
		{
			std::vector<float> ebv( E );
			for ( float& v : ebv ) v = rnd() * 0.02f;
			backend::memcpy_sync( eb.data, ebv.data(), ebv.size() * sizeof( float ), backend::Copy::H2D );
		}
		backend::memcpy_sync( x.data, xh.data(), xh.size() * sizeof( half_t ), backend::Copy::H2D );
		backend::memcpy_sync( w.data, wh.data(), wh.size() * sizeof( half_t ), backend::Copy::H2D );
		// DeepSeek: checkpoint expert e is engine expert perm[e] (reversed here), inv the other way
		std::vector<int> perm( E ), inv( E );
		for ( int e = 0; e < E; ++e ) { perm[e] = E - 1 - e; inv[E - 1 - e] = e; }
		int* d_perm = static_cast<int*>( core::arena_alloc( arena, E * sizeof( int ) ) );
		backend::memcpy_sync( d_perm, perm.data(), E * sizeof( int ), backend::Copy::H2D );
		float* d_scratch = static_cast<float*>( core::arena_alloc( arena, modules::DSV4::route_scratch_floats( M, E ) * sizeof( float ) ) );
		int* d_idx = static_cast<int*>( core::arena_alloc( arena, static_cast<size_t>( M ) * K * sizeof( int ) ) );
		half_t* d_w = static_cast<half_t*>( core::arena_alloc( arena, static_cast<size_t>( M ) * K * sizeof( half_t ) ) );
		uint32_t* d_mask = static_cast<uint32_t*>( core::arena_alloc( arena, static_cast<size_t>( S ) * W * sizeof( uint32_t ) ) );
		uint32_t* d_counts = static_cast<uint32_t*>( core::arena_alloc( arena, static_cast<size_t>( S ) * E * sizeof( uint32_t ) ) );
		int* d_active = static_cast<int*>( core::arena_alloc( arena, S * sizeof( int ) ) );
		pod::BatchRows rows;
		rows.count = M;
		for ( int r = 0; r < M; ++r ) { rows.slot[r] = r % S; rows.pos[r] = r; }   // rows alternate between slot 0 and slot 1
		pod::BatchRows* d_rows = static_cast<pod::BatchRows*>( core::arena_alloc( arena, sizeof( pod::BatchRows ) ) );
		backend::memcpy_sync( d_rows, &rows, sizeof( rows ), backend::Copy::H2D );

		std::vector<int> idx( static_cast<size_t>( M ) * K );
		std::vector<float> wt( idx.size() );
		std::vector<uint32_t> counts( static_cast<size_t>( S ) * E );
		auto run = [&]( const std::vector<uint32_t>* mask, const std::vector<int>* active ) {
			if ( mask ) backend::memcpy_sync( d_mask, mask->data(), mask->size() * sizeof( uint32_t ), backend::Copy::H2D );
			if ( active ) {
				backend::memcpy_sync( d_active, active->data(), active->size() * sizeof( int ), backend::Copy::H2D );
				backend::memset_sync( d_counts, 0, counts.size() * sizeof( uint32_t ) );
			}
			if ( ds )
				modules::DSV4::route( x.ptr<const half_t>(), w.ptr<const half_t>(), eb.ptr<const float>(), nullptr, nullptr, d_perm, d_idx, d_w, d_scratch, H, E, K, 1.5f, M, nullptr,
					mask ? d_mask : nullptr, mask || active ? d_rows : nullptr, W, active ? d_counts : nullptr, active ? d_active : nullptr, E );
			else if ( glm )
				modules::MoERouter::route_topk( x, w, eb, d_idx, d_w, H, E, K, 2.5f, nullptr, M, nullptr, mask || active ? d_rows : nullptr, 0, nullptr,
					mask ? d_mask : nullptr, W, active ? d_counts : nullptr, active ? d_active : nullptr, E );
			else
				modules::MoERouter::route_softmax_topk( x, w, d_idx, d_w, H, E, K, nullptr, M, nullptr, false, mask ? d_mask : nullptr, mask || active ? d_rows : nullptr, W,
					active ? d_counts : nullptr, active ? d_active : nullptr, E );
			backend::device_sync();
			std::vector<half_t> hw( idx.size() );
			backend::memcpy_sync( idx.data(), d_idx, idx.size() * sizeof( int ), backend::Copy::D2H );
			backend::memcpy_sync( hw.data(), d_w, hw.size() * sizeof( half_t ), backend::Copy::D2H );
			for ( size_t i = 0; i < hw.size(); ++i ) wt[i] = backend::to_float( hw[i] );
			if ( active ) backend::memcpy_sync( counts.data(), d_counts, counts.size() * sizeof( uint32_t ), backend::Copy::D2H );
		};
		run( nullptr, nullptr );
		const std::vector<int> i0 = idx;
		const std::vector<float> w0 = wt;
		std::vector<uint32_t> all( static_cast<size_t>( S ) * W, ~0u );
		run( &all, nullptr );
		expect( idx == i0 && wt == w0, "a full set selects and weighs exactly as no set", M, kind );

		// slot 0 keeps the odd experts plus none of row 0's first choice; slot 1 keeps every expert
		std::vector<uint32_t> mask( all );
		for ( int e = 0; e < E; ++e ) if ( e % 2 == 0 || e == i0[0] ) mask[e >> 5] &= ~( 1u << ( e & 31 ) );
		run( &mask, nullptr );
		bool inside = true, slot1_same = true, weights_ok = true;
		for ( int r = 0; r < M; ++r ) {
			const int* sel = &idx[static_cast<size_t>( r ) * K];
			if ( r % S == 0 ) for ( int k = 0; k < K; ++k ) inside = inside && ( ( mask[sel[k] >> 5] >> ( sel[k] & 31 ) ) & 1u );
			else slot1_same = slot1_same && std::equal( sel, sel + K, &i0[static_cast<size_t>( r ) * K] ) && std::equal( &wt[static_cast<size_t>( r ) * K], &wt[static_cast<size_t>( r ) * K] + K, &w0[static_cast<size_t>( r ) * K] );
			// weights: the softmax over the chosen experts' logits
			std::vector<double> lg( K );
			double mx = -1e30, sum = 0.0;
			for ( int k = 0; k < K; ++k ) {
				double l = 0.0;
				const int col = ds ? inv[sel[k]] : sel[k];   // (DeepSeek: the engine id's checkpoint column)
				for ( int h = 0; h < H; ++h ) l += static_cast<double>( backend::to_float( xh[static_cast<size_t>( r ) * H + h] ) ) * backend::to_float( wh[static_cast<size_t>( h ) * E + col] );
				lg[k] = l;
				mx = std::max( mx, l );
			}
			if ( ds ) {   // sqrt(softplus) scores of the chosen over their sum, times 1.5
				auto sc = [&]( double l ) { return std::sqrt( std::log1p( std::exp( l ) ) ); };
				for ( int k = 0; k < K; ++k ) sum += sc( lg[k] );
				for ( int k = 0; k < K; ++k ) weights_ok = weights_ok && std::fabs( wt[static_cast<size_t>( r ) * K + k] - 1.5 * sc( lg[k] ) / sum ) < 4e-3;
				continue;
			}
			if ( glm ) {   // raw sigmoid scores of the chosen over their sum, times 2.5
				for ( int k = 0; k < K; ++k ) sum += 1.0 / ( 1.0 + std::exp( -lg[k] ) );
				for ( int k = 0; k < K; ++k ) weights_ok = weights_ok && std::fabs( wt[static_cast<size_t>( r ) * K + k] - 2.5 / ( 1.0 + std::exp( -lg[k] ) ) / sum ) < 4e-3;
				continue;
			}
			for ( int k = 0; k < K; ++k ) sum += std::exp( lg[k] - mx );
			for ( int k = 0; k < K; ++k ) weights_ok = weights_ok && std::fabs( wt[static_cast<size_t>( r ) * K + k] - std::exp( lg[k] - mx ) / sum ) < 2e-3;
		}
		expect( inside, "slot 0's rows choose only inside its set", M, kind );
		expect( slot1_same, "slot 1's rows (full set) select and weigh as before", M, kind );
		expect( weights_ok, ds ? "weights are the chosen sqrt(softplus) scores over their sum, times 1.5" : glm ? "weights are the chosen raw scores over their sum, times 2.5"
			: "weights are the softmax over the chosen experts' logits", M, kind );

		// counts: slot 0 selecting (active), slot 1 routing on every expert (its routes counted, one per route)
		const std::vector<int> active = { 1, 0 };
		run( &mask, &active );
		std::vector<uint32_t> want( static_cast<size_t>( S ) * E, 0 );
		for ( int r = 1; r < M; r += 2 ) for ( int k = 0; k < K; ++k ) ++want[E + idx[static_cast<size_t>( r ) * K + k]];
		expect( counts == want, "only the rows of a slot not yet selecting count their routes", M, kind );
	}
	std::printf( "%s\n", fails ? "[-] router keep sets FAIL" : "[+] router keep sets PASS" );
	return fails ? 1 : 0;
}
