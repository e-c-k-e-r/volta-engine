// NemoChonk end to end: prefill a token-id prompt, then greedy decode, printing each token id and the decode time; with expect=<ids> the
// continuation is compared with a reference (the greedy tokens of tests/tools/nemochonk/ref_nano.py, an FP32 numpy reference of the model). With trace_layers=<file>
// every eager forward appends each block's mixer input (tag 100 + block), mixer update (200 + block), FFN update (300 + block, the routed part
// 400 + block) and the final normed rows (900), FP16, header tag / rows / cols / f32 flag, for compare_trace.py.
//   test_nemochonk <model dir> <ids file> [new tokens] [expect=<comma ids>] [chunk=<prefill rows>] [option=value ...]
#include "engine/runtime/test_driver.h"
#include "engine/runtime/options.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace engine::runtime;

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	if ( argc < 3 ) {
		std::fprintf( stderr, "usage: test_nemochonk <model dir> <ids file> [new tokens] [expect=<ids,...>] [chunk=<rows>] [option=value ...]\n" );
		return 2;
	}
	std::vector<int> prompt;
	{
		std::ifstream f( argv[2] );
		for ( int t; f >> t; ) prompt.push_back( t );
	}
	ENGINE_ASSERT( !prompt.empty(), "test_nemochonk: empty prompt" );
	int gen = 8, a = 3, chunk = 0;
	if ( argc > 3 && std::string( argv[3] ).find( '=' ) == std::string::npos ) { gen = std::atoi( argv[3] ); a = 4; }
	std::vector<int> expect;
	for ( ; a < argc; ++a ) {
		const std::string kv = argv[a];
		const size_t eq = kv.find( '=' );
		ENGINE_ASSERT( eq != std::string::npos, "test_nemochonk: options are key=value" );
		const std::string k = kv.substr( 0, eq ), v = kv.substr( eq + 1 );
		if ( k == "expect" ) {
			std::stringstream ss( v );
			for ( std::string t; std::getline( ss, t, ',' ); ) expect.push_back( std::atoi( t.c_str() ) );
			continue;
		}
		if ( k == "chunk" ) { chunk = std::atoi( v.c_str() ); continue; }
		ENGINE_ASSERT( set_option( k, v ), "test_nemochonk: bad option" );
	}
	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = "nemochonk";
	cfg.model_dir = argv[1];
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	mc.reset_slot( 0 );
	const auto t0 = std::chrono::steady_clock::now();
	int tok = mc.prefill( prompt.data(), static_cast<int>( prompt.size() ), 0, chunk );
	const double pre_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
	std::printf( "[prefill] %zu tokens in %.1f ms\n", prompt.size(), pre_ms );
	std::vector<int> out = { tok };
	int pos = static_cast<int>( prompt.size() );
	double dec_ms = 0.0;
	for ( int i = 1; i < gen; ++i ) {
		const auto t1 = std::chrono::steady_clock::now();
		mc.forward( &tok, 1, pos++, 0 );
		tok = mc.sample_one();
		const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t1 ).count();
		if ( i > 2 ) dec_ms += ms;   // past the graph captures
		out.push_back( tok );
	}
	std::printf( "[gen]" );
	for ( int t : out ) std::printf( " %d", t );
	std::printf( "\n" );
	if ( gen > 3 ) std::printf( "[decode] %.2f ms / token (%.1f tok/s) over %d tokens\n", dec_ms / ( gen - 3 ), 1000.0 * ( gen - 3 ) / dec_ms, gen - 3 );
	int rc = 0;
	if ( !expect.empty() ) {
		size_t k = 0;
		while ( k < expect.size() && k < out.size() && expect[k] == out[k] ) ++k;
		const bool ok = k == std::min( expect.size(), out.size() );
		std::printf( "[%c] %zu of %zu expected tokens match\n", ok ? '+' : '-', k, std::min( expect.size(), out.size() ) );
		rc = ok ? 0 : 1;
	}
	mc.shutdown();
	return rc;
}
