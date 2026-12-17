// MXFP4 routed experts (FP4MoE::forward) against a host reference: pseudo-random e2m1 codes (two a byte, the even value low) with E8M0 scales per
// 32 values in the range DeepSeek-V4.1's experts use, routes to a rank holding experts [first, first + local) of `global`, at a decode row, a few
// rows, a prefill chunk and a chunk over two passes, with and without the SwiGLU clamp. The reference decodes the weights with the checkpoint's
// own table (DeepSeek's convert.py FP4_TABLE times 2^(e - 127)) and sums in double, rounding the gate and up products and the activation to FP16
// where the kernels store them; the remaining differences are the FP32 accumulation orders.
// With a checkpoint directory: real experts of a layer through SafeTensorsRepo::load_mxfp4 and MoE::forward (QuantType::MXFP4), whole and as a
// rank's slice of the intermediate (DeepSeek's 256-wide spans), against the reference decoded from the same tensors, at the checkpoint's clamp.
//   test_fp4_moe [<DeepSeek-V4.1 checkpoint dir> [layer]]
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/core/arena.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/fp4_moe.h"
#include "engine/modules/moe.h"
#include <string>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

using namespace engine;
using backend::half_t;

namespace {

constexpr float kFp4[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };

struct Expert {
	std::vector<uint8_t> q[3];   // gate [inter, hidden / 2], up [inter, hidden / 2], down [hidden, inter / 2]
	std::vector<uint8_t> s[3];   // E8M0 [rows, cols / 32]
};

float h16( double v ) { return backend::to_float( backend::from_float_half( static_cast<float>( v ) ) ); }

// row r of a projection . x (k values), the weight decoded as the checkpoint defines it
double dot( const Expert& ex, int p, int r, int k, const float* x ) {
	double acc = 0.0;
	const uint8_t* q = ex.q[p].data() + static_cast<size_t>( r ) * ( k / 2 );
	const uint8_t* s = ex.s[p].data() + static_cast<size_t>( r ) * ( k / 32 );
	for ( int c0 = 0; c0 < k; c0 += 32 ) {
		double blk = 0.0;
		for ( int c = c0; c < c0 + 32; ++c ) blk += static_cast<double>( kFp4[( q[c / 2] >> ( 4 * ( c & 1 ) ) ) & 15] ) * x[c];
		acc += blk * std::ldexp( 1.0, static_cast<int>( s[c0 / 32] ) - 127 );
	}
	return acc;
}

bool run_case( int hidden, int inter, int global, int local, int first, int top_k, int rows, float act_limit, std::mt19937& rng, bool gated = true ) {
	std::uniform_int_distribution<int> byte( 0, 255 ), expo( 127 - 10, 127 - 6 );
	std::uniform_real_distribution<float> unit( -1.0f, 1.0f ), wdist( 0.05f, 0.3f );
	std::vector<Expert> ex( local );
	for ( Expert& e : ex ) {
		for ( int p = 0; p < 3; ++p ) {
			const int n = p < 2 ? inter : hidden, k = p < 2 ? hidden : inter;
			e.q[p].resize( static_cast<size_t>( n ) * k / 2 );
			for ( auto& b : e.q[p] ) b = static_cast<uint8_t>( byte( rng ) );
			e.s[p].resize( static_cast<size_t>( n ) * ( k / 32 ) );
			for ( auto& v : e.s[p] ) v = static_cast<uint8_t>( expo( rng ) );
		}
	}
	std::vector<half_t> x( static_cast<size_t>( rows ) * hidden );
	for ( auto& v : x ) v = backend::from_float_half( unit( rng ) );
	std::vector<int> topk( static_cast<size_t>( rows ) * top_k );
	std::vector<half_t> tw( topk.size() );
	for ( int r = 0; r < rows; ++r ) {
		std::set<int> pick;
		while ( static_cast<int>( pick.size() ) < top_k ) pick.insert( static_cast<int>( rng() % global ) );
		std::vector<int> order( pick.begin(), pick.end() );
		std::shuffle( order.begin(), order.end(), rng );
		for ( int j = 0; j < top_k; ++j ) {
			topk[static_cast<size_t>( r ) * top_k + j] = order[j];
			tw[static_cast<size_t>( r ) * top_k + j] = backend::from_float_half( wdist( rng ) );
		}
	}
	// device copies and the pointer table (gate codes / scales, up, down)
	std::vector<void*> owned;
	auto put = [&]( const void* h, size_t bytes ) {
		void* d = nullptr;
		CUDA_CHECK( cudaMalloc( &d, bytes ) );
		CUDA_CHECK( cudaMemcpy( d, h, bytes, cudaMemcpyHostToDevice ) );
		owned.push_back( d );
		return d;
	};
	std::vector<const void*> table( 6 * static_cast<size_t>( local ) );
	for ( int e = 0; e < local; ++e ) {
		for ( int p = 0; p < 3; ++p ) {
			table[( 2 * p ) * local + e] = put( ex[e].q[p].data(), ex[e].q[p].size() );
			table[( 2 * p + 1 ) * local + e] = put( ex[e].s[p].data(), ex[e].s[p].size() );
		}
	}
	const void* const* d_table = static_cast<const void* const*>( put( table.data(), table.size() * sizeof( void* ) ) );
	engine::modules::FP4ExpertTable t;
	t.gate_c = gated ? reinterpret_cast<const uint8_t* const*>( d_table + 0 * local ) : nullptr;
	t.gate_s = gated ? reinterpret_cast<const uint8_t* const*>( d_table + 1 * local ) : nullptr;
	t.up_c = reinterpret_cast<const uint8_t* const*>( d_table + 2 * local );   t.up_s = reinterpret_cast<const uint8_t* const*>( d_table + 3 * local );
	t.down_c = reinterpret_cast<const uint8_t* const*>( d_table + 4 * local ); t.down_s = reinterpret_cast<const uint8_t* const*>( d_table + 5 * local );
	t.num_local = local;
	t.min_expert = first;
	t.num_global = global;
	t.hidden = hidden;
	t.inter = inter;
	const half_t* d_x = static_cast<const half_t*>( put( x.data(), x.size() * sizeof( half_t ) ) );
	const int* d_topk = static_cast<const int*>( put( topk.data(), topk.size() * sizeof( int ) ) );
	const half_t* d_w = static_cast<const half_t*>( put( tw.data(), tw.size() * sizeof( half_t ) ) );
	void* scratch = nullptr;
	CUDA_CHECK( cudaMalloc( &scratch, engine::modules::FP4MoE::scratch_bytes( top_k, hidden, inter ) ) );
	owned.push_back( scratch );
	half_t* d_out = nullptr;
	CUDA_CHECK( cudaMalloc( &d_out, x.size() * sizeof( half_t ) ) );
	owned.push_back( d_out );
	uint32_t* d_heat = nullptr;
	CUDA_CHECK( cudaMalloc( &d_heat, local * sizeof( uint32_t ) ) );
	CUDA_CHECK( cudaMemset( d_heat, 0, local * sizeof( uint32_t ) ) );
	owned.push_back( d_heat );
	engine::modules::FP4MoE::forward( t, d_x, rows, d_topk, d_w, top_k, d_out, scratch, d_heat, act_limit, nullptr );
	CUDA_CHECK( cudaDeviceSynchronize() );
	std::vector<half_t> out( x.size() );
	std::vector<uint32_t> heat( local );
	CUDA_CHECK( cudaMemcpy( out.data(), d_out, out.size() * sizeof( half_t ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaMemcpy( heat.data(), d_heat, heat.size() * sizeof( uint32_t ), cudaMemcpyDeviceToHost ) );
	for ( void* p : owned ) CUDA_CHECK( cudaFree( p ) );

	// reference
	double e2 = 0.0, r2 = 0.0, worst = 0.0;
	std::vector<uint32_t> heat_ref( local, 0 );
	std::vector<float> xf( hidden ), a( inter );
	std::vector<double> ref( hidden );
	for ( int r = 0; r < rows; ++r ) {
		for ( int c = 0; c < hidden; ++c ) xf[c] = backend::to_float( x[static_cast<size_t>( r ) * hidden + c] );
		std::fill( ref.begin(), ref.end(), 0.0 );
		for ( int j = 0; j < top_k; ++j ) {
			const int e = topk[static_cast<size_t>( r ) * top_k + j] - first;
			if ( e < 0 || e >= local ) continue;
			++heat_ref[e];
			for ( int i = 0; i < inter; ++i ) {
				if ( !gated ) {   // NemoChonk's relu( c tanh( u / c ) )^2, c = act_limit
					const double u = h16( dot( ex[e], 1, i, hidden, xf.data() ) );
					const double cl = std::max( act_limit * std::tanh( u / act_limit ), 0.0 );
					a[i] = h16( cl * cl );
					continue;
				}
				double g = h16( dot( ex[e], 0, i, hidden, xf.data() ) ), u = h16( dot( ex[e], 1, i, hidden, xf.data() ) );
				if ( act_limit > 0.0f ) {
					g = std::min( g, static_cast<double>( act_limit ) );
					u = std::max( -static_cast<double>( act_limit ), std::min( u, static_cast<double>( act_limit ) ) );
				}
				a[i] = h16( g / ( 1.0 + std::exp( -g ) ) * u );
			}
			const double w = backend::to_float( tw[static_cast<size_t>( r ) * top_k + j] );
			for ( int c = 0; c < hidden; ++c ) ref[c] += w * dot( ex[e], 2, c, inter, a.data() );
		}
		double rr = 0.0, ee = 0.0;
		for ( int c = 0; c < hidden; ++c ) {
			const double got = backend::to_float( out[static_cast<size_t>( r ) * hidden + c] ), d = got - ref[c];
			ee += d * d;
			rr += ref[c] * ref[c];
		}
		e2 += ee;
		r2 += rr;
		if ( rr > 0.0 ) worst = std::max( worst, std::sqrt( ee / rr ) );
	}
	const double rel = std::sqrt( e2 / std::max( r2, 1e-30 ) );
	const bool heat_ok = heat == heat_ref;
	const bool ok = rel < 2e-3 && worst < 5e-3 && heat_ok;
	std::printf( "  %s hidden %d inter %d, experts %d..%d of %d, top %d, %4d rows, clamp %.1f: rel rms %.2e (worst row %.2e), heat %s  %s\n", gated ? "gated" : "relu2",
		hidden, inter, first, first + local - 1, global, top_k, rows, act_limit, rel, worst, heat_ok ? "ok" : "WRONG", ok ? "PASS" : "FAIL" );
	return ok;
}

// Real experts 0 .. E-1 of `layer`, the intermediate rows [i0, i0 + il): loaded by the repo, run by MoE::forward, against the host reference of the
// same bytes
bool run_real( engine::loader::SafeTensorsRepo& repo, pod::MemoryArena& arena, int layer, int i0, int il, int rows, float act_limit, std::mt19937& rng ) {
	constexpr int E = 16, top_k = 6;
	const std::string p = "layers." + std::to_string( layer ) + ".ffn.experts.";
	const pod::SafeTensorMeta* m = repo.find( ( p + "0.w1.weight" ).c_str() );
	if ( m == nullptr || !repo.mxfp4_weight( ( p + "0.w1" ).c_str() ) ) {
		std::printf( "  layer %d: no MXFP4 experts in the checkpoint\n", layer );
		return false;
	}
	const int inter = m->shape[0], hidden = 2 * m->shape[1];
	pod::MoELayerWeights mw;
	mw.type = pod::QuantType::MXFP4;
	mw.num_local_experts = E;
	mw.num_experts = E;
	mw.top_k = top_k;
	std::vector<Expert> ex( E );
	for ( int e = 0; e < E; ++e ) {
		const std::string b = p + std::to_string( e );
		mw.gate[e] = repo.load_mxfp4( ( b + ".w1" ).c_str(), arena, 1, i0, il );
		mw.up[e] = repo.load_mxfp4( ( b + ".w3" ).c_str(), arena, 1, i0, il );
		mw.down[e] = repo.load_mxfp4( ( b + ".w2" ).c_str(), arena, 0, i0, il );
		ENGINE_ASSERT( mw.gate[e].is_valid() && mw.up[e].is_valid() && mw.down[e].is_valid(), "test_fp4_moe: an expert did not load" );
		// the reference's copy: gate / up rows [i0, i0 + il), down columns [i0, i0 + il)
		const char* w[3] = { ".w1", ".w3", ".w2" };
		for ( int q = 0; q < 3; ++q ) {
			const uint8_t* qc = static_cast<const uint8_t*>( repo.cpu_data( ( b + w[q] + ".weight" ).c_str() ) );
			const uint8_t* sc = static_cast<const uint8_t*>( repo.cpu_data( ( b + w[q] + ".scale" ).c_str() ) );
			const bool rows_cut = q < 2;
			const int n = rows_cut ? il : hidden, k = rows_cut ? hidden : il, kall = rows_cut ? hidden : inter;
			ex[e].q[q].resize( static_cast<size_t>( n ) * k / 2 );
			ex[e].s[q].resize( static_cast<size_t>( n ) * k / 32 );
			for ( int r = 0; r < n; ++r ) {
				const int src_row = rows_cut ? i0 + r : r, c0 = rows_cut ? 0 : i0;
				std::memcpy( ex[e].q[q].data() + static_cast<size_t>( r ) * k / 2, qc + static_cast<size_t>( src_row ) * kall / 2 + c0 / 2, k / 2 );
				std::memcpy( ex[e].s[q].data() + static_cast<size_t>( r ) * k / 32, sc + static_cast<size_t>( src_row ) * kall / 32 + c0 / 32, k / 32 );
			}
		}
	}
	engine::modules::MoE::init_device_ptrs( mw, arena );
	pod::MoEScratch sc{};
	sc.fp4_ws = core::arena_alloc( arena, engine::modules::FP4MoE::scratch_bytes( top_k, hidden, il ), 256 );
	// activations of the size the layer's normed input has, routes over the 16 experts
	std::uniform_real_distribution<float> unit( -1.0f, 1.0f ), wdist( 0.05f, 0.3f );
	std::vector<half_t> x( static_cast<size_t>( rows ) * hidden );
	for ( auto& v : x ) v = backend::from_float_half( unit( rng ) );
	std::vector<int> topk( static_cast<size_t>( rows ) * top_k );
	std::vector<half_t> tw( topk.size() );
	for ( int r = 0; r < rows; ++r ) {
		std::vector<int> order( E );
		for ( int e = 0; e < E; ++e ) order[e] = e;
		std::shuffle( order.begin(), order.end(), rng );
		for ( int j = 0; j < top_k; ++j ) {
			topk[static_cast<size_t>( r ) * top_k + j] = order[j];
			tw[static_cast<size_t>( r ) * top_k + j] = backend::from_float_half( wdist( rng ) );
		}
	}
	int xs[2] = { rows, hidden };
	pod::TensorView tx = core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 ), tout = core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
	int* d_idx = static_cast<int*>( core::arena_alloc( arena, topk.size() * sizeof( int ), 256 ) );
	half_t* d_w = static_cast<half_t*>( core::arena_alloc( arena, tw.size() * sizeof( half_t ), 256 ) );
	backend::memcpy_sync( tx.data, x.data(), x.size() * sizeof( half_t ), backend::Copy::H2D );
	backend::memcpy_sync( d_idx, topk.data(), topk.size() * sizeof( int ), backend::Copy::H2D );
	backend::memcpy_sync( d_w, tw.data(), tw.size() * sizeof( half_t ), backend::Copy::H2D );
	engine::modules::MoE::forward( tx, mw, d_idx, d_w, tout, 0, E, sc, act_limit, nullptr );
	backend::device_sync();
	std::vector<half_t> out( x.size() );
	backend::memcpy_sync( out.data(), tout.data, out.size() * sizeof( half_t ), backend::Copy::D2H );
	// reference
	double e2 = 0.0, r2 = 0.0;
	std::vector<float> xf( hidden ), a( il );
	std::vector<double> ref( hidden );
	for ( int r = 0; r < rows; ++r ) {
		for ( int c = 0; c < hidden; ++c ) xf[c] = backend::to_float( x[static_cast<size_t>( r ) * hidden + c] );
		std::fill( ref.begin(), ref.end(), 0.0 );
		for ( int j = 0; j < top_k; ++j ) {
			const int e = topk[static_cast<size_t>( r ) * top_k + j];
			for ( int i = 0; i < il; ++i ) {
				double g = h16( dot( ex[e], 0, i, hidden, xf.data() ) ), u = h16( dot( ex[e], 1, i, hidden, xf.data() ) );
				if ( act_limit > 0.0f ) {
					g = std::min( g, static_cast<double>( act_limit ) );
					u = std::max( -static_cast<double>( act_limit ), std::min( u, static_cast<double>( act_limit ) ) );
				}
				a[i] = h16( g / ( 1.0 + std::exp( -g ) ) * u );
			}
			const double w = backend::to_float( tw[static_cast<size_t>( r ) * top_k + j] );
			for ( int c = 0; c < hidden; ++c ) ref[c] += w * dot( ex[e], 2, c, il, a.data() );
		}
		for ( int c = 0; c < hidden; ++c ) {
			const double d = backend::to_float( out[static_cast<size_t>( r ) * hidden + c] ) - ref[c];
			e2 += d * d;
			r2 += ref[c] * ref[c];
		}
	}
	const double rel = std::sqrt( e2 / std::max( r2, 1e-30 ) );
	const bool ok = rel < 2e-3;
	std::printf( "  real layer %d, experts 0..%d, intermediate [%d, %d) of %d, %d rows, clamp %.1f: rel rms %.2e  %s\n", layer, E - 1, i0, i0 + il, inter, rows,
		act_limit, rel, ok ? "PASS" : "FAIL" );
	return ok;
}

}   // namespace

int main( int argc, char** argv ) {
	CUDA_CHECK( cudaSetDevice( 0 ) );
	std::mt19937 rng( 7 );
	bool ok = true;
	if ( argc > 1 ) {
		engine::loader::SafeTensorsRepo repo;
		ENGINE_ASSERT( repo.open( argv[1] ), "test_fp4_moe: cannot open the checkpoint directory" );
		const int layer = argc > 2 ? std::atoi( argv[2] ) : 14;
		pod::MemoryArena arena{};
		ENGINE_ASSERT( core::arena_create( arena, 0, 2ull << 30 ), "arena" );
		// whole experts, then rank 1's share of DeepSeek's 9 spans of 256 (spans 3 and 4), at decode rows and a chunk
		for ( int rows : { 1, 40 } ) ok = run_real( repo, arena, layer, 0, 2304, rows, 10.0f, rng ) && ok;
		ok = run_real( repo, arena, layer, 768, 512, 7, 10.0f, rng ) && ok;
		std::printf( "%s\n", ok ? "PASS" : "FAIL" );
		return ok ? 0 : 1;
	}
	// DeepSeek-V4.1-Flash's expert widths, whole experts and a rank's 768-wide slice (fewer experts, for the host reference)
	for ( int rows : { 1, 5, 40 } ) ok = run_case( 5120, 2304, 16, 8, 4, 6, rows, 0.0f, rng ) && ok;
	ok = run_case( 5120, 768, 16, 8, 0, 6, 17, 0.0f, rng ) && ok;
	// the SwiGLU clamp at a limit the products reach
	ok = run_case( 5120, 2304, 16, 8, 4, 6, 9, 0.5f, rng ) && ok;
	// a chunk over two passes of 1024 rows (32-route items), narrower
	ok = run_case( 1024, 512, 32, 8, 8, 6, 1100, 0.0f, rng ) && ok;
	// NemoChonk's non-gated experts (latent 768, 4096 wide, the relu2 clamp 16), 32 of 128 at decode rows, a verify block and a chunk
	for ( int rows : { 1, 3, 4, 16, 40 } ) ok = run_case( 768, 4096, 128, 32, 32, 10, rows, 16.0f, rng, false ) && ok;
	std::printf( "%s\n", ok ? "PASS" : "FAIL" );
	return ok ? 0 : 1;
}
