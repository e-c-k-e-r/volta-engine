// FP16 matmul of the Vulkan backend (out [m, n] = x [m, k] W^T, W [n, k]): time per call and TFLOP/s on the device's matmul path (cooperative matrices where the device
// has them). bench_vk_matmul M N K
// GGUF projections (LinearGguf::forward on random blocks with small scales, rotating over enough weight copies to stay out of L2, best of 3): one "rows,us" line per
// row count. bench_vk_matmul --gguf TYPE N K M[,M...]   TYPE: q4_0 q4_k q6_k q8_0 q8_0r iq3_s iq4_xs
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/core/tensor.h"
#include "engine/modules/gguf.h"
#include "../../src/backend/vulkan/mod_common.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int bench_gguf( int argc, char** argv ) {
	using engine::modules::GgmlType;
	using engine::modules::LinearGguf;
	if ( argc < 6 ) { std::printf( "usage: bench_vk_matmul --gguf TYPE N K M[,M...]\n" ); return 2; }
	const std::string name = argv[2];
	const int n = std::atoi( argv[3] ), k = std::atoi( argv[4] );
	std::vector<int> rows;
	for ( const char* q = argv[5]; *q; ) { rows.push_back( std::atoi( q ) ); while ( *q && *q != ',' ) ++q; if ( *q ) ++q; }
	const struct { const char* name; GgmlType type; } kTypes[] = { { "q4_0", GgmlType::Q4_0 }, { "q4_k", GgmlType::Q4_K }, { "q6_k", GgmlType::Q6_K },
		{ "q8_0", GgmlType::Q8_0 }, { "q8_0r", GgmlType::Q8_0 }, { "iq3_s", GgmlType::IQ3_S }, { "iq4_xs", GgmlType::IQ4_XS } };
	GgmlType type = GgmlType::F32;
	for ( const auto& t : kTypes ) if ( name == t.name ) type = t.type;
	if ( type == GgmlType::F32 ) { std::printf( "unknown type %s\n", name.c_str() ); return 2; }
	const engine::modules::GgmlBlock b = engine::modules::ggml_block( type );
	if ( k % b.elems ) { std::printf( "k not a multiple of the block\n" ); return 2; }
	const size_t bytes = static_cast<size_t>( n ) * ( k / b.elems ) * b.bytes;
	const int copies = static_cast<int>( std::max<size_t>( 2, std::min<size_t>( 16, ( 48ull << 20 ) / bytes + 1 ) ) );
	LinearGguf::prepare();
	std::vector<void*> w( copies );
	GgmlType wt = type;
	for ( int c = 0; c < copies; ++c ) {
		std::vector<uint8_t> h( bytes );
		std::mt19937 rng( 1234u + c );
		for ( auto& v : h ) v = static_cast<uint8_t>( rng() );
		// the half scales small, so the products stay in FP16 range: Q6_K keeps its d at the end of the block, the others at the start (and dmin next)
		const engine::backend::half_t d = engine::backend::from_float_half( 1e-4f );
		const int d_at = type == GgmlType::Q6_K ? b.bytes - 2 : 0;
		for ( size_t o = 0; o < bytes; o += b.bytes ) {
			std::memcpy( &h[o + d_at], &d, 2 );
			if ( type == GgmlType::Q4_K ) std::memcpy( &h[o + 2], &d, 2 );
		}
		w[c] = engine::backend::device_malloc( bytes );
		engine::backend::memcpy_sync( w[c], h.data(), bytes, engine::backend::Copy::H2D );
		if ( name == "q8_0r" ) wt = LinearGguf::repack( w[c], type, n, k );
	}
	if ( name == "q8_0r" && wt != GgmlType::Q8_0R ) { std::printf( "q8_0r: the weight does not repack\n" ); return 2; }
	const int mmax = *std::max_element( rows.begin(), rows.end() );
	void* x = engine::backend::device_malloc( static_cast<size_t>( mmax ) * k * 2 );
	void* y = engine::backend::device_malloc( static_cast<size_t>( mmax ) * n * 2 );
	std::vector<engine::backend::half_t> hx( static_cast<size_t>( mmax ) * k, engine::backend::from_float_half( 0.01f ) );
	engine::backend::memcpy_sync( x, hx.data(), hx.size() * 2, engine::backend::Copy::H2D );
	std::printf( "rows,us\n" );
	for ( int m : rows ) {
		const pod::TensorView xt = pod::make_tensor_2d( x, pod::DType::FP16, m, k );
		pod::TensorView yt = pod::make_tensor_2d( y, pod::DType::FP16, m, n );
		for ( int c = 0; c < copies; ++c ) LinearGguf::forward( xt, w[c], wt, n, k, yt, nullptr );
		engine::backend::device_sync();
		const int iters = std::max( 2 * copies, 8 );
		double best = 1e30;
		for ( int r = 0; r < 3; ++r ) {
			const auto t0 = std::chrono::steady_clock::now();
			for ( int i = 0; i < iters; ++i ) LinearGguf::forward( xt, w[i % copies], wt, n, k, yt, nullptr );
			engine::backend::device_sync();
			best = std::min( best, std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - t0 ).count() / iters );
		}
		std::printf( "%d,%.1f\n", m, best );
		std::fflush( stdout );
	}
	return 0;
}

} // namespace

int main( int argc, char** argv ) {
	if ( argc > 1 && !std::strcmp( argv[1], "--gguf" ) ) return bench_gguf( argc, argv );
	if ( argc < 4 ) { std::printf( "usage: bench_vk_matmul M N K | --gguf TYPE N K M[,M...]\n" ); return 2; }
	const int m = std::atoi( argv[1] ), n = std::atoi( argv[2] ), k = std::atoi( argv[3] );
	void* w = engine::backend::device_malloc( size_t( n ) * k * 2 );
	void* x = engine::backend::device_malloc( size_t( m ) * k * 2 );
	void* o = engine::backend::device_malloc( size_t( m ) * n * 2 );
	engine::backend::memset_sync( w, 0, size_t( n ) * k * 2 );
	engine::backend::memset_sync( x, 0, size_t( m ) * k * 2 );
	for ( int i = 0; i < 5; ++i ) engine::backend::impl::ggml_f16_matmul( w, x, o, m, n, k, false, nullptr );
	engine::backend::device_sync();
	const int reps = 40;
	const auto t0 = std::chrono::steady_clock::now();
	for ( int i = 0; i < reps; ++i ) engine::backend::impl::ggml_f16_matmul( w, x, o, m, n, k, false, nullptr );
	engine::backend::device_sync();
	const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count() / reps;
	std::printf( "%.4f ms %.1f TFLOP/s\n", ms, 2.0 * m * n * k / ms / 1e9 );
	return 0;
}
