// The looped-core CUDA ops (engine/modules/loop.h: workspace entry, LoRA add, LoopCD) against the host reference of engine/loader/loop_adapter.h, on the
// real adapter weights:  test_loop_ops <DeepSeek loop dir> [<Flash-Next ckpt.safetensors> <ckpt.json>]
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
		Loop::loop_cd( dout, dref, 0.3f, rows, H, 4, ad.eps, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		check( rel( down( dout, an.size() ), cd ) < 2e-4, "loop_cd", rel( down( dout, an.size() ), cd ) );
	}

	for ( const char* name : { "layers.24.attn.linears.wq_a", "layers.24.attn.linears.wkv", "layers.30.attn.linears.wq_b", "layers.30.attn.linears.wo_a.g3", "layers.33.attn.linears.wo_b",
		"layers.26.ffn.shared_experts.w1", "layers.26.ffn.shared_experts.w2" } ) {
		const auto it = ad.core.find( name );
		if ( it == ad.core.end() ) { check( false, name, 1 ); continue; }
		const Lora& l = it->second;
		for ( int rows : { 1, 5, 16, 17, 64 } ) {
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
	if ( argc >= 4 ) {
		Adapter q;
		if ( !load_qwen4_exp( argv[2], argv[3], 2, q, &err ) ) { std::printf( "load qwen: %s\n", err.c_str() ); return 1; }
		const int QH = q.hidden, QD = q.stream_dim(), r = q.entry.rank, hc = q.hc;
		const int rows = 40;
		std::vector<float> an( static_cast<size_t>( rows ) * QD ), sp( an.size() ), ref( an.size() );
		for ( auto& v : an ) v = nd( rng );
		for ( auto& v : sp ) v = 1.7f * nd( rng );
		const bool file_s_hat = q.entry.s_hat_mul_ref_rms, file_delta = q.delta_rms_match;
		{   // gates of order one, so that each term of the entry and the mixers shows in the output (published gates are small: |gm| ~ 2e-3)
			std::uniform_real_distribution<float> ud( -0.9f, 0.9f );
			for ( EntryPass& e : q.entry.pass ) { for ( float& v : e.gs_tanh ) v = ud( rng ); for ( float& v : e.gm ) v = ud( rng ); }
			for ( float& v : q.entry.norm_s ) v = 0.6f * ud( rng );   // norm weights away from 0, so rms(ns) != 1 and the two s_hat forms differ
			for ( auto& kv : q.mixers ) {
				for ( Floats& g : kv.second.gamma ) for ( float& v : g ) v = ud( rng );
				for ( Floats& k : kv.second.one_plus_dkappa ) for ( float& v : k ) v = 1.0f + 0.5f * ud( rng );
			}
		}
		// the checkpoint's own form first, then the other s_hat / delta forms on the same weights
		for ( int form = 0; form < 4; ++form ) {
			q.entry.s_hat_mul_ref_rms = ( form & 1 ) ? !file_s_hat : file_s_hat;
			q.delta_rms_match = ( form & 2 ) ? !file_delta : file_delta;
			char tag[64];
			std::snprintf( tag, sizeof tag, "s_hat %s, delta%s", q.entry.s_hat_mul_ref_rms ? "mul_ref_rms" : "rms_match", q.delta_rms_match ? " rms matched" : "" );
			{   // the flat entry
				entry_apply( q, 1, an.data(), sp.data(), rows, ref.data() );
				const EntryPass& e = q.entry.pass[0];
				float *da = up( an ), *ds = up( sp ), *dout = nullptr, *dA = up( *e.a ), *dB = up( *e.b ), *dgs = up( e.gs_tanh ), *dgm = up( e.gm ), *dns = up( q.entry.norm_s ), *dna = up( q.entry.norm_a ), *scr = nullptr;
				CUDA_CHECK( cudaMalloc( &dout, an.size() * sizeof( float ) ) );
				CUDA_CHECK( cudaMalloc( &scr, Loop::entry_flat_scratch_floats( hc, QH, r ) * sizeof( float ) ) );
				Loop::entry_flat( da, ds, dout, dns, dna, dA, dB, dgs, dgm, scr, rows, hc, QH, r, q.eps, !q.entry.s_hat_mul_ref_rms, q.delta_rms_match, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				const double e2 = rel( down( dout, an.size() ), ref );
				char buf[128];
				std::snprintf( buf, sizeof buf, "entry_flat (40 rows; %s)", tag );
				check( e2 < 3e-4, buf, e2 );
			}
			if ( form & 1 ) continue;   // the mixers have no s_hat
			int tested = 0;
			for ( const auto& kv : q.mixers ) {   // mixers, in place
				if ( tested++ == 3 ) break;
				const int layer = kv.first;
				const Mixer& mx = kv.second;
				std::vector<float> x( an.size() ), want( an.size() );
				for ( auto& v : x ) v = nd( rng );
				mixer_apply( q, layer, 1, x.data(), sp.data(), rows, want.data() );
				float *dx = up( x ), *dm = up( sp ), *dn = up( mx.norm ), *dA = up( *mx.a ), *dB = up( *mx.b ), *dg = up( mx.gamma[0] ), *dk = up( mx.one_plus_dkappa[0] ), *scr = nullptr;
				CUDA_CHECK( cudaMalloc( &scr, Loop::entry_flat_scratch_floats( hc, QH, r ) * sizeof( float ) ) );
				Loop::mixer( dx, dm, dn, dA, dB, dg, dk, scr, rows, hc, QH, r, q.eps, q.delta_rms_match, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				char buf[128];
				std::snprintf( buf, sizeof buf, "mixer layer %d (40 rows; %s)", layer, tag );
				const double e2 = rel( down( dx, x.size() ), want );
				check( e2 < 3e-4, buf, e2 );
			}
			if ( !tested ) check( false, "mixer present", 1 );
		}
		q.entry.s_hat_mul_ref_rms = file_s_hat;
		q.delta_rms_match = file_delta;
		for ( const CdMode mode : { CdMode::Global, CdMode::PerStream } ) {   // LoopCD over the whole row and per stream
			std::vector<float> cd( an.size() );
			q.cd_omega = 0.15f;
			q.cd_mode = mode;
			loop_cd( q, sp.data(), an.data(), rows, cd.data() );
			const int groups = mode == CdMode::Global ? 1 : hc;
			float *df = up( sp ), *dr = up( an );
			Loop::loop_cd( df, dr, 0.15f, rows, QD / groups, groups, q.eps, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			const double e2 = rel( down( df, sp.size() ), cd );
			check( e2 < 3e-4, mode == CdMode::Global ? "loop_cd (whole row)" : "loop_cd (per stream)", e2 );
		}
	}
	if ( argc >= 4 ) {   // decode-sized timings (one row), per call
		Adapter q;
		load_qwen4_exp( argv[2], argv[3], 2, q, &err );
		const int QH = q.hidden, QD = q.stream_dim(), r = q.entry.rank, hc = q.hc;
		std::vector<float> an( QD ), sp( QD );
		for ( auto& v : an ) v = nd( rng );
		for ( auto& v : sp ) v = nd( rng );
		const EntryPass& e = q.entry.pass[0];
		const Mixer& mx = q.mixers.begin()->second;
		float *da = up( an ), *ds = up( sp ), *dout = nullptr, *dA = up( *e.a ), *dB = up( *e.b ), *dgs = up( e.gs_tanh ), *dgm = up( e.gm ), *dns = up( q.entry.norm_s ), *dna = up( q.entry.norm_a ), *scr = nullptr;
		float *dn = up( mx.norm ), *mA = up( *mx.a ), *mB = up( *mx.b ), *dg = up( mx.gamma[0] ), *dk = up( mx.one_plus_dkappa[0] );
		CUDA_CHECK( cudaMalloc( &dout, an.size() * sizeof( float ) ) );
		CUDA_CHECK( cudaMalloc( &scr, Loop::entry_flat_scratch_floats( hc, QH, r ) * sizeof( float ) ) );
		cudaEvent_t e0, e1;
		cudaEventCreate( &e0 ); cudaEventCreate( &e1 );
		auto time = [&]( const char* what, auto&& fn ) {
			for ( int i = 0; i < 20; ++i ) fn();
			cudaEventRecord( e0, stream );
			for ( int i = 0; i < 200; ++i ) fn();
			cudaEventRecord( e1, stream );
			cudaEventSynchronize( e1 );
			float ms = 0;
			cudaEventElapsedTime( &ms, e0, e1 );
			std::printf( "   %-34s %7.1f us\n", what, ms * 1000.0 / 200 );
		};
		const bool sr = !q.entry.s_hat_mul_ref_rms, dr = q.delta_rms_match;
		time( "mixer (1 row)", [&]() { Loop::mixer( dout, ds, dn, mA, mB, dg, dk, scr, 1, hc, QH, r, q.eps, dr, stream ); } );
		time( "entry_flat (1 row)", [&]() { Loop::entry_flat( da, ds, dout, dns, dna, dA, dB, dgs, dgm, scr, 1, hc, QH, r, q.eps, sr, dr, stream ); } );
		const auto lit = q.core.find( "layers." + std::to_string( q.core_start ) + ".linear_attn.in_proj_qkv" );
		if ( lit != q.core.end() ) {
			const Lora& l = lit->second;
			std::vector<__half> xh( l.in );
			for ( auto& v : xh ) v = __float2half( nd( rng ) );
			std::vector<__half> yh( l.out );
			__half *lx = up( xh ), *ly = up( yh );
			float *lA = up( l.a ), *lB = up( l.b_for( 1 ) ), *lscr = nullptr;
			CUDA_CHECK( cudaMalloc( &lscr, Loop::lora_scratch_floats( 16, l.rank ) * sizeof( float ) ) );
			time( "lora_add qkv (1 row)", [&]() { Loop::lora_add( reinterpret_cast<const half*>( lx ), lA, lB, reinterpret_cast<half*>( ly ), lscr, 1, l.in, l.rank, l.out, stream ); } );
		}
	}
	std::printf( fails ? "%d FAILED\n" : "all passed\n", fails );
	return fails ? 1 : 0;
}
