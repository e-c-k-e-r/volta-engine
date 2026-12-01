// The quantizer's source reader (SourceWeights) on DeepSeek-V4.1's original formats against a host decode of the same bytes: MXFP4 routed experts
// (e2m1 codes, two a byte with the even value low, E8M0 scales per 32 values) and FP8 E4M3 dense weights with E8M0 32 x 32 block scales. Both
// decodes are a code's value times a power of two in FP32, so they must agree exactly. A directory holding one shard of the layer suffices.
//   test_quant_source <DeepSeek-V4.1 checkpoint dir> [layer]
#include "../../src/tools/quant/source.h"
#include "engine/quant/fp4_fp8.h"
#include "engine/config.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace engine::tools::quant;

namespace {

constexpr float kFp4[16] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f };

bool check( SourceWeights& src, const std::string& base ) {
	int out = 0, in = 0;
	if ( !src.shape( base, &out, &in ) ) {
		std::printf( "  %s: not in the checkpoint  FAIL\n", base.c_str() );
		return false;
	}
	const StEntry* w = src.repo().find( base + ".weight" );
	const StEntry* s = src.repo().find( base + ".scale" );
	if ( w == nullptr || s == nullptr ) {
		std::printf( "  %s: weight or scale missing  FAIL\n", base.c_str() );
		return false;
	}
	const bool fp4 = w->dtype == "I8";
	float* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, static_cast<size_t>( out ) * in * sizeof( float ) ) );
	const bool loaded = src.load( base, d, nullptr );
	std::vector<float> got( static_cast<size_t>( out ) * in );
	CUDA_CHECK( cudaMemcpy( got.data(), d, got.size() * sizeof( float ), cudaMemcpyDeviceToHost ) );
	CUDA_CHECK( cudaFree( d ) );
	if ( !loaded ) {
		std::printf( "  %s: SourceWeights::load failed  FAIL\n", base.c_str() );
		return false;
	}
	const uint8_t* q = w->data;
	const uint8_t* sc = s->data;
	const int s_cols = static_cast<int>( s->shape[1] );
	size_t bad = 0;
	double max_abs = 0.0;
	for ( int r = 0; r < out; ++r ) {
		for ( int c = 0; c < in; ++c ) {
			const float code = fp4 ? kFp4[( q[( static_cast<size_t>( r ) * in + c ) / 2] >> ( 4 * ( c & 1 ) ) ) & 15]
			                       : engine::quant::e4m3_to_float( q[static_cast<size_t>( r ) * in + c] );
			const int e = sc[static_cast<size_t>( fp4 ? r : r / 32 ) * s_cols + c / 32];
			const float ref = code * std::ldexp( 1.0f, e - 127 );
			const float v = got[static_cast<size_t>( c ) * out + r];   // the reader's layout: [in, out]
			if ( v != ref ) ++bad;
			max_abs = std::max( max_abs, static_cast<double>( std::fabs( ref ) ) );
		}
	}
	std::printf( "  %s (%s, [%d, %d]): %zu of %zu values differ, max |w| %.4f  %s\n", base.c_str(), fp4 ? "MXFP4" : "FP8 + E8M0 32 x 32", out, in, bad,
		got.size(), max_abs, bad == 0 ? "PASS" : "FAIL" );
	return bad == 0;
}

}   // namespace

int main( int argc, char** argv ) {
	if ( argc < 2 ) {
		std::fprintf( stderr, "usage: test_quant_source <DeepSeek-V4.1 checkpoint dir> [layer]\n" );
		return 2;
	}
	CUDA_CHECK( cudaSetDevice( 0 ) );
	SourceWeights src;
	if ( !src.open( argv[1] ) ) {
		std::fprintf( stderr, "test_quant_source: cannot open %s\n", argv[1] );
		return 2;
	}
	const std::string l = "layers." + std::string( argc > 2 ? argv[2] : "14" ) + ".";
	bool ok = true;
	for ( const char* b : { "ffn.experts.5.w1", "ffn.experts.5.w2", "attn.wkv", "ffn.shared_experts.w2" } ) ok = check( src, l + b ) && ok;
	std::printf( "%s\n", ok ? "PASS" : "FAIL" );
	return ok ? 0 : 1;
}
