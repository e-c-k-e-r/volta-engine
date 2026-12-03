// The looped-core CUDA ops (engine/modules/loop.h: workspace entry, LoRA add, LoopCD) against the host reference of engine/loader/loop_adapter.h, on the
// real DeepSeek-V4.1-Flash adapter weights:  test_loop_ops <loop dir>
#include "engine/loader/loop_adapter.h"
#include "engine/modules/loop.h"
#include "test_util.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace engine::loop;
using engine::modules::Loop;

static int fails = 0;
static void check( bool ok, const char* what, double err ) { std::printf( "[%s] %s (%.3e)\n", ok ? "ok" : "FAIL", what, err ); if ( !ok ) ++fails; }

template<typename T> static T* up( const std::vector<T>& v ) {
	T* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, v.size() * sizeof( T ) ) );
	CUDA_CHECK( cudaMemcpy( d, v.data(), v.size() * sizeof( T ), cudaMemcpyHostToDevice ) );
	return d;
}
template<typename T> static std::vector<T> down( const T* d, size_t n ) {
	std::vector<T> v( n );
	CUDA_CHECK( cudaMemcpy( v.data(), d, n * sizeof( T ), cudaMemcpyDeviceToHost ) );
	return v;
}
static double rel( const std::vector<float>& a, const std::vector<float>& b ) {
	double mx = 0, ref = 1e-12;
	for ( size_t i = 0; i < a.size(); ++i ) { mx = std::max( mx, std::fabs( static_cast<double>( a[i] ) - b[i] ) ); ref = std::max( ref, std::fabs( static_cast<double>( b[i] ) ) ); }
	return mx / ref;
}

int main( int argc, char** argv ) {
	if ( argc < 2 ) { std::printf( "usage: test_loop_ops <loop dir>\n" ); return 2; }
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	Adapter ad;
	std::string err;
	if ( !load_deepseek_v41( argv[1], 2, ad, &err ) ) { std::printf( "load: %s\n", err.c_str() ); return 1; }
	std::mt19937 rng( 5 );
	std::normal_distribution<float> nd( 0.0f, 1.0f );
	const int H = ad.hidden, D = ad.stream_dim();

	{   // entry over 40 rows (a full tile and a partial one)
		const int rows = 40, r = ad.entry.rank;
		std::vector<float> an( static_cast<size_t>( rows ) * D ), sp( an.size() ), ref( an.size() );
		for ( auto& v : an ) v = nd( rng );
		for ( auto& v : sp ) v = 1.7f * nd( rng );
		entry_apply( ad, 1, an.data(), sp.data(), rows, ref.data() );
		const EntryPass& e = ad.entry.pass[0];
		float *da = up( an ), *ds = up( sp ), *dout = nullptr, *dA = up( *e.a ), *dB = up( *e.b ), *dgs = up( e.gs_tanh ), *dgm = up( e.gm ), *scr = nullptr;
		CUDA_CHECK( cudaMalloc( &dout, an.size() * sizeof( float ) ) );
		CUDA_CHECK( cudaMalloc( &scr, Loop::entry_scratch_floats( H, r ) * sizeof( float ) ) );
		Loop::entry( da, ds, dout, dA, dB, dgs, dgm, scr, rows, H, r, ad.eps, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		check( rel( down( dout, an.size() ), ref ) < 2e-4, "entry (40 rows)", rel( down( dout, an.size() ), ref ) );
		// LoopCD on the entry's output against the anchor
		std::vector<float> cd( an.size() );
		ad.cd_omega = 0.3f;
		loop_cd( ad, ref.data(), an.data(), rows, cd.data() );
		float* dref = up( an );
		Loop::loop_cd( dout, dref, 0.3f, rows, H, ad.eps, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		check( rel( down( dout, an.size() ), cd ) < 2e-4, "loop_cd", rel( down( dout, an.size() ), cd ) );
	}

	for ( const char* name : { "layers.24.attn.linears.wq_a", "layers.24.attn.linears.wkv", "layers.30.attn.linears.wq_b", "layers.30.attn.linears.wo_a.g3", "layers.33.attn.linears.wo_b",
		"layers.26.ffn.shared_experts.w1", "layers.26.ffn.shared_experts.w2" } ) {
		const auto it = ad.core.find( name );
		if ( it == ad.core.end() ) { check( false, name, 1 ); continue; }
		const Lora& l = it->second;
		for ( int rows : { 1, 5, 64 } ) {
			std::vector<float> xf( static_cast<size_t>( rows ) * l.in ), yf( static_cast<size_t>( rows ) * l.out ), delta( yf.size() );
			std::vector<__half> xh( xf.size() ), yh( yf.size() );
			for ( size_t i = 0; i < xf.size(); ++i ) { xh[i] = __float2half( nd( rng ) ); xf[i] = __half2float( xh[i] ); }
			for ( size_t i = 0; i < yf.size(); ++i ) { yh[i] = __float2half( 0.5f * nd( rng ) ); yf[i] = __half2float( yh[i] ); }
			lora_delta( l, 1, xf.data(), rows, delta.data() );
			std::vector<float> ref( yf.size() );
			for ( size_t i = 0; i < ref.size(); ++i ) ref[i] = __half2float( __float2half( yf[i] + __half2float( __float2half( delta[i] ) ) ) );
			__half *dx = up( xh ), *dy = up( yh );
			float *dA = up( l.a ), *dB = up( l.b_for( 1 ) ), *scr = nullptr;
			CUDA_CHECK( cudaMalloc( &scr, Loop::lora_scratch_floats( rows, l.rank ) * sizeof( float ) ) );
			Loop::lora_add( reinterpret_cast<const half*>( dx ), dA, dB, reinterpret_cast<half*>( dy ), scr, rows, l.in, l.rank, l.out, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			const auto out = down( dy, yh.size() );
			std::vector<float> of( out.size() );
			for ( size_t i = 0; i < of.size(); ++i ) of[i] = __half2float( out[i] );
			char buf[160];
			std::snprintf( buf, sizeof buf, "lora_add %s rows=%d", name, rows );
			const double e = rel( of, ref );
			check( e < 2e-3, buf, e );   // fp16 outputs: a rounding of the delta may differ in the last bit
		}
	}
	std::printf( fails ? "%d FAILED\n" : "all passed\n", fails );
	return fails ? 1 : 0;
}
