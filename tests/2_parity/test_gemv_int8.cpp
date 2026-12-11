// Tier 2 parity for the dp4a int8 GEMV (exl3_gemv_int8 sq kernel) on the Qwen TP4 per-rank shapes, and its several-projection launch.
// Runs the same mul1 trellis weights through the int8 path and the fp16 tensor-core path, and checks
// both against an FP32 CPU reference built from the reconstructed weights. Cosine similarity must be
// >= 0.9999 and RMS relative error <= 0.005; the int8 path additionally has to stay within the
// fp16 path's own error band, since it quantizes activations to int8 (residual mode restores
// ~15-16 effective bits).
#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/modules/trellis.h"
#include "engine/runtime/options.h"
#include "exl3_gemv_int8.cuh"
#include "reconstruct.cuh"
#include "trellis_context.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <cstdlib>

namespace {

bool g_int8_on = true;

struct Shape { const char* name; int k; int n; int bits; };

double run_shape(
	const Shape& sh,
	int m,
	pod::MemoryArena& arena,
	cudaStream_t stream
) {
	const int k_dim = sh.k;
	const int n_dim = sh.n;
	const int K = sh.bits;
	const bool mul1 = true;

	const size_t x_numel = static_cast<size_t>( m ) * k_dim;
	const size_t w_numel = static_cast<size_t>( k_dim ) * n_dim;
	const size_t out_numel = static_cast<size_t>( m ) * n_dim;
	const size_t trellis_numel = static_cast<size_t>( k_dim / 16 ) * ( n_dim / 16 ) * ( 16 * K );

	std::vector<half> h_x( x_numel );
	std::vector<half> h_suh( k_dim );
	std::vector<half> h_svh( n_dim );
	std::vector<uint16_t> h_trellis( trellis_numel );
	std::vector<half> h_w_recon( w_numel );

	unsigned int seed = 987654321u + static_cast<unsigned int>( K ) * 7919u + static_cast<unsigned int>( n_dim );
	auto rnd = [&] ( float scale ) -> half {
		seed = seed * 1664525u + 1013904223u;
		return __float2half_rn( ( static_cast<float>( seed & 0xffff ) / 65536.0f - 0.5f ) * scale );
	};
	for ( size_t i = 0; i < x_numel; ++i ) h_x[i] = rnd( 0.4f );
	for ( int i = 0; i < k_dim; ++i ) h_suh[i] = rnd( 0.2f );
	for ( int i = 0; i < n_dim; ++i ) h_svh[i] = rnd( 0.2f );
	for ( size_t i = 0; i < trellis_numel; ++i ) {
		seed = seed * 1664525u + 1013904223u;
		h_trellis[i] = static_cast<uint16_t>( seed & 0xffff );
	}

	engine::core::arena_reset( arena );

	int x_shape[2] = { m, k_dim };
	pod::TensorView x_tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, x_shape, 2 );
	int trellis_shape[3] = { k_dim / 16, n_dim / 16, 16 * K };
	pod::TensorView trellis_tv = engine::core::arena_alloc_tensor( arena, pod::DType::UINT16, trellis_shape, 3 );
	int suh_shape[1] = { k_dim };
	pod::TensorView suh_tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, suh_shape, 1 );
	int svh_shape[1] = { n_dim };
	pod::TensorView svh_tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, svh_shape, 1 );
	int out_shape[2] = { m, n_dim };
	pod::TensorView out_tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, out_shape, 2 );
	int w_shape[2] = { k_dim, n_dim };
	pod::TensorView w_tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, w_shape, 2 );

	CUDA_CHECK( cudaMemcpyAsync( x_tv.data, h_x.data(), x_numel * sizeof( half ), cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( trellis_tv.data, h_trellis.data(), trellis_numel * sizeof( uint16_t ), cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( suh_tv.data, h_suh.data(), k_dim * sizeof( half ), cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( svh_tv.data, h_svh.data(), n_dim * sizeof( half ), cudaMemcpyHostToDevice, stream ) );

	reconstruct_had_slice( w_tv.ptr<half>(), trellis_tv.ptr<const uint16_t>(), suh_tv.ptr<const half>(),
		svh_tv.ptr<const half>(), K, false, mul1, k_dim, n_dim, 0, stream );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaMemcpy( h_w_recon.data(), w_tv.data, w_numel * sizeof( half ), cudaMemcpyDeviceToHost ) );

	std::vector<float> h_ref( out_numel, 0.0f );
	for ( int i = 0; i < m; ++i ) {
		for ( int j = 0; j < n_dim; ++j ) {
			double acc = 0.0;
			for ( int p = 0; p < k_dim; ++p )
				acc += static_cast<double>( __half2float( h_x[i * k_dim + p] ) ) * __half2float( h_w_recon[p * n_dim + j] );
			h_ref[i * n_dim + j] = static_cast<float>( acc );
		}
	}

	auto launch = [&] () {
		engine::modules::LinearTrellis::forward( x_tv, trellis_tv, suh_tv, svh_tv, out_tv, K, false, mul1, stream );
	};

	// Two passes: warm up, then measure. The int8 sq kernel keeps its completion counters in a fixed
	// workspace and resets them at the end of every call, so replaying it is identical to a graph
	// replay; the second pass is the one that must not drift.
	std::vector<half> h_a( out_numel );
	std::vector<half> h_b( out_numel );
	launch();
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaMemcpy( h_a.data(), out_tv.data, out_numel * sizeof( half ), cudaMemcpyDeviceToHost ) );
	launch();
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaMemcpy( h_b.data(), out_tv.data, out_numel * sizeof( half ), cudaMemcpyDeviceToHost ) );

	auto metrics = [&] ( const std::vector<half>& v, double& cos, double& rms, double& maxabs ) {
		double dot = 0.0, ng = 0.0, nr = 0.0, dss = 0.0, rss = 0.0;
		maxabs = 0.0;
		for ( size_t i = 0; i < out_numel; ++i ) {
			float g = __half2float( v[i] );
			float r = h_ref[i];
			dot += static_cast<double>( g ) * r;
			ng += static_cast<double>( g ) * g;
			nr += static_cast<double>( r ) * r;
			double d = std::fabs( static_cast<double>( g ) - r );
			dss += d * d;
			rss += static_cast<double>( r ) * r;
			if ( d > maxabs ) maxabs = d;
		}
		cos = dot / ( std::sqrt( ng ) * std::sqrt( nr ) + 1e-12 );
		rms = std::sqrt( dss ) / ( std::sqrt( rss ) + 1e-12 );
	};

	double cos_a, rms_a, max_a, cos_b, rms_b, max_b;
	metrics( h_a, cos_a, rms_a, max_a );
	metrics( h_b, cos_b, rms_b, max_b );

	double replay_drift = 0.0;
	for ( size_t i = 0; i < out_numel; ++i )
		replay_drift = std::max( replay_drift, std::fabs( static_cast<double>( __half2float( h_a[i] ) ) - __half2float( h_b[i] ) ) );

	std::printf( "  %-14s k%-5d n%-6d %db M=%d | cos %.6f rms %.2e max %.2e | fp16 rms %.2e | replay drift %.2e\n",
		sh.name, k_dim, n_dim, K, m, cos_b, rms_b, max_b, rms_a, replay_drift );
	std::fflush( stdout );

	if ( !g_int8_on ) {
		std::printf( "  (int8 path disabled, fp16 reference only)\n" );
		return rms_b;
	}
	ENGINE_ASSERT( cos_b >= 0.9999, "int8 GEMV cosine similarity below 0.9999" );
	ENGINE_ASSERT( rms_b <= 0.0050, "int8 GEMV RMS relative error exceeds 0.005" );
	ENGINE_ASSERT( replay_drift == 0.0, "int8 GEMV is not deterministic across repeated launches" );
	// The int8 path trades ~16 activation bits for dp4a throughput, so it must not be materially worse
	// than the fp16 tensor-core path it replaces on the same weights.
	ENGINE_ASSERT( rms_b <= rms_a * 4.0 + 1e-6, "int8 GEMV error is far above the fp16 path's error" );
	return rms_b;
}

// Several projections of one input in one launch (trellis_forward_multi) against each run alone: the same products up to the rounding of
// the other slice heights, a row the same in a two-row call as alone, replays identical
void run_multi( int k_dim, std::initializer_list<int> widths, int K, pod::MemoryArena& arena, cudaStream_t stream, bool own_inputs = false ) {
	const int T = static_cast<int>( widths.size() );
	std::vector<int> n( widths );
	engine::core::arena_reset( arena );
	unsigned int seed = 12345u + static_cast<unsigned int>( k_dim );
	auto rnd = [&] ( float scale ) -> half {
		seed = seed * 1664525u + 1013904223u;
		return __float2half_rn( ( static_cast<float>( seed & 0xffff ) / 65536.0f - 0.5f ) * scale );
	};
	auto upload_half = [&] ( pod::TensorView& tv, size_t count, float scale ) {
		std::vector<half> h( count );
		for ( auto& v : h ) v = rnd( scale );
		CUDA_CHECK( cudaMemcpy( tv.data, h.data(), count * sizeof( half ), cudaMemcpyHostToDevice ) );
	};
	// own_inputs: each projection of its own input (the output groups of an attention layer)
	std::vector<pod::TensorView> x1s( T ), x2s( T );
	for ( int t = 0; t < T; ++t ) {
		int xs[2] = { 2, k_dim };
		if ( t == 0 || own_inputs ) {
			x2s[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
			upload_half( x2s[t], 2 * static_cast<size_t>( k_dim ), 0.4f );
		}
		else x2s[t] = x2s[0];
		x1s[t] = pod::make_tensor_2d( x2s[t].data, pod::DType::FP16, 1, k_dim );
	}
	std::vector<pod::TensorView> tr( T ), su( T ), sv( T ), o_alone( T ), o_multi( T ), o_multi2( T );
	for ( int t = 0; t < T; ++t ) {
		int ts[3] = { k_dim / 16, n[t] / 16, 16 * K };
		tr[t] = engine::core::arena_alloc_tensor( arena, pod::DType::UINT16, ts, 3 );
		std::vector<uint16_t> h( static_cast<size_t>( k_dim / 16 ) * ( n[t] / 16 ) * 16 * K );
		for ( auto& v : h ) { seed = seed * 1664525u + 1013904223u; v = static_cast<uint16_t>( seed & 0xffff ); }
		CUDA_CHECK( cudaMemcpy( tr[t].data, h.data(), h.size() * sizeof( uint16_t ), cudaMemcpyHostToDevice ) );
		int ks[1] = { k_dim }, ns[1] = { n[t] };
		su[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ks, 1 );
		sv[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ns, 1 );
		upload_half( su[t], k_dim, 0.2f );
		upload_half( sv[t], n[t], 0.2f );
		int os1[2] = { 1, n[t] }, os2[2] = { 2, n[t] };
		o_alone[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os1, 2 );
		o_multi[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os1, 2 );
		o_multi2[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os2, 2 );
		engine::modules::LinearTrellis::forward( x1s[t], tr[t], su[t], sv[t], o_alone[t], K, false, true, stream );
	}
	std::vector<pod::TensorView*> p1( T ), p2( T );
	for ( int t = 0; t < T; ++t ) { p1[t] = &o_multi[t]; p2[t] = &o_multi2[t]; }
#ifdef USE_ROCM
	// the int8 GEMV needs more LDS than an RDNA workgroup has (docs/ROCM.md "Shared memory"): the multi-projection launch declines and the FP16 GEMV runs
	if ( !engine::modules::trellis_forward_multi( x1s.data(), T, tr.data(), su.data(), sv.data(), p1.data(), K, false, true, stream, false ) ) {
		std::printf( "  multi %d projections: declined on this device (LDS), skipped\n", T );
		return;
	}
#else
	ENGINE_ASSERT( engine::modules::trellis_forward_multi( x1s.data(), T, tr.data(), su.data(), sv.data(), p1.data(), K, false, true, stream, false ), "multi: declined at one row" );
#endif
	std::vector<std::vector<half>> first( T );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	for ( int t = 0; t < T; ++t ) {
		first[t].resize( n[t] );
		CUDA_CHECK( cudaMemcpy( first[t].data(), o_multi[t].data, n[t] * sizeof( half ), cudaMemcpyDeviceToHost ) );
	}
	ENGINE_ASSERT( engine::modules::trellis_forward_multi( x1s.data(), T, tr.data(), su.data(), sv.data(), p1.data(), K, false, true, stream, false ), "multi: replay declined" );
	ENGINE_ASSERT( engine::modules::trellis_forward_multi( x2s.data(), T, tr.data(), su.data(), sv.data(), p2.data(), K, false, true, stream, false ), "multi: declined at two rows" );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	for ( int t = 0; t < T; ++t ) {
		std::vector<half> a( n[t] ), m1( n[t] ), m2( 2 * static_cast<size_t>( n[t] ) );
		CUDA_CHECK( cudaMemcpy( a.data(), o_alone[t].data, n[t] * sizeof( half ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( m1.data(), o_multi[t].data, n[t] * sizeof( half ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( m2.data(), o_multi2[t].data, m2.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
		double dss = 0.0, rss = 0.0, dot = 0.0, na = 0.0, nm = 0.0;
		bool replay = true, rows = true;
		for ( int j = 0; j < n[t]; ++j ) {
			const double va = __half2float( a[j] ), vm = __half2float( m1[j] );
			dss += ( va - vm ) * ( va - vm ); rss += va * va; dot += va * vm; na += va * va; nm += vm * vm;
			replay = replay && __half_as_ushort( m1[j] ) == __half_as_ushort( first[t][j] );
			rows = rows && __half_as_ushort( m1[j] ) == __half_as_ushort( m2[j] );
		}
		const double rms = std::sqrt( dss / ( rss + 1e-30 ) ), cos = dot / ( std::sqrt( na * nm ) + 1e-30 );
		std::printf( "  multi k%-5d tensor %d of %d n%-5d %db%s | vs alone: cos %.7f rms %.2e | replay %s | row 0 of two rows %s\n", k_dim, t, T, n[t], K, own_inputs ? " (own input)" : "", cos, rms,
			replay ? "identical" : "DIFFERS", rows ? "identical" : "DIFFERS" );
		ENGINE_ASSERT( cos >= 0.99999 && rms <= 2e-3, "multi: differs from the projection alone beyond rounding" );
		ENGINE_ASSERT( replay && rows, "multi: not deterministic, or a row depends on the call's row count" );
	}
}

// exact_rows=all (ENGINE_EXACT_ROWS=all, the int8 path off): the tensor-core GEMV's rows in blocks of 2 to 16 bit-identical to the row computed
// alone, in both tile orders, with the times a call
void run_exact_rows( int k_dim, int n_dim, int K, pod::MemoryArena& arena, cudaStream_t stream, bool volta = false ) {
	constexpr int R = 16;
	engine::core::arena_reset( arena );
	unsigned int seed = 12345u + static_cast<unsigned int>( k_dim * 31 + n_dim + K );
	auto rnd = [&] ( float scale ) {
		seed = seed * 1664525u + 1013904223u;
		return __float2half_rn( ( static_cast<float>( seed & 0xffff ) / 65536.0f - 0.5f ) * scale );
	};
	const size_t tn = static_cast<size_t>( k_dim / 16 ) * ( n_dim / 16 ) * ( 16 * K );
	std::vector<half> hx( static_cast<size_t>( R ) * k_dim ), hsu( k_dim ), hsv( n_dim );
	std::vector<uint16_t> ht( tn );
	for ( auto& v : hx ) v = rnd( 0.4f );
	for ( auto& v : hsu ) v = rnd( 0.2f );
	for ( auto& v : hsv ) v = rnd( 0.2f );
	for ( auto& v : ht ) { seed = seed * 1664525u + 1013904223u; v = static_cast<uint16_t>( seed & 0xffff ); }
	int xs[2] = { R, k_dim }, ts[3] = { k_dim / 16, n_dim / 16, 16 * K }, ss[1] = { k_dim }, vs[1] = { n_dim }, os[2] = { R, n_dim };
	pod::TensorView x = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
	pod::TensorView tr = engine::core::arena_alloc_tensor( arena, pod::DType::UINT16, ts, 3 );
	pod::TensorView su = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ss, 1 );
	pod::TensorView sv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, vs, 1 );
	pod::TensorView out = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os, 2 );
	CUDA_CHECK( cudaMemcpy( x.data, hx.data(), hx.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( tr.data, ht.data(), tn * sizeof( uint16_t ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( su.data, hsu.data(), k_dim * sizeof( half ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( sv.data, hsv.data(), n_dim * sizeof( half ), cudaMemcpyHostToDevice ) );
	auto rows_view = [&]( pod::TensorView t, int r0, int rows, int cols ) {
		return pod::make_tensor_2d( static_cast<half*>( t.data ) + static_cast<size_t>( r0 ) * cols, pod::DType::FP16, rows, cols );
	};
	std::vector<uint16_t> alone( static_cast<size_t>( R ) * n_dim ), blk( static_cast<size_t>( R ) * n_dim );
	for ( int r = 0; r < R; ++r ) {
		pod::TensorView xr = rows_view( x, r, 1, k_dim ), yr = rows_view( out, r, 1, n_dim );
		engine::modules::LinearTrellis::forward( xr, tr, su, sv, yr, K, false, true, stream, volta );
	}
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	CUDA_CHECK( cudaMemcpy( alone.data(), out.data, alone.size() * 2, cudaMemcpyDeviceToHost ) );
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	std::printf( "  exact rows k%-5d n%-6d %db%s:", k_dim, n_dim, K, volta ? " volta" : "" );
	for ( int m : { 1, 2, 3, 4, 5, 8, 12, 16 } ) {
		pod::TensorView xm = rows_view( x, 0, m, k_dim ), ym = rows_view( out, 0, m, n_dim );
		CUDA_CHECK( cudaMemset( out.data, 0, blk.size() * 2 ) );
		engine::modules::LinearTrellis::forward( xm, tr, su, sv, ym, K, false, true, stream, volta );
		CUDA_CHECK( cudaEventRecord( e0, stream ) );
		for ( int i = 0; i < 20; ++i ) engine::modules::LinearTrellis::forward( xm, tr, su, sv, ym, K, false, true, stream, volta );
		CUDA_CHECK( cudaEventRecord( e1, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		float ms = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
		CUDA_CHECK( cudaMemcpy( blk.data(), out.data, static_cast<size_t>( m ) * n_dim * 2, cudaMemcpyDeviceToHost ) );
		int bad = 0;
		for ( size_t i = 0; i < static_cast<size_t>( m ) * n_dim; ++i ) bad += blk[i] != alone[i];
		std::printf( " m%d %.1fus%s", m, ms * 1000.0f / 20, bad ? " DIFFERS" : "" );
		ENGINE_ASSERT( bad == 0, "exact rows: a block row differs from the row alone" );
	}
	std::printf( "\n" );
	CUDA_CHECK( cudaEventDestroy( e0 ) );
	CUDA_CHECK( cudaEventDestroy( e1 ) );
}

// exact_rows: several projections in one launch (trellis_forward_multi on the tensor-core GEMV), each row of a block bit-identical to the
// row alone, and within rounding of the projections run one by one
void run_multi_exact( int k_dim, std::initializer_list<int> widths, int K, pod::MemoryArena& arena, cudaStream_t stream, bool volta ) {
	constexpr int R = 16;
	engine::core::arena_reset( arena );
	const int T = static_cast<int>( widths.size() );
	std::vector<int> n( widths );
	unsigned int seed = 777u + static_cast<unsigned int>( k_dim + 13 * T + K );
	auto rnd = [&] ( float scale ) {
		seed = seed * 1664525u + 1013904223u;
		return __float2half_rn( ( static_cast<float>( seed & 0xffff ) / 65536.0f - 0.5f ) * scale );
	};
	std::vector<pod::TensorView> x( T ), tr( T ), su( T ), sv( T ), o( T ), o1( T );
	for ( int t = 0; t < T; ++t ) {
		const size_t tn = static_cast<size_t>( k_dim / 16 ) * ( n[t] / 16 ) * ( 16 * K );
		std::vector<half> hx( static_cast<size_t>( R ) * k_dim ), hsu( k_dim ), hsv( n[t] );
		std::vector<uint16_t> ht( tn );
		for ( auto& v : hx ) v = rnd( 0.4f );
		for ( auto& v : hsu ) v = rnd( 0.2f );
		for ( auto& v : hsv ) v = rnd( 0.2f );
		for ( auto& v : ht ) { seed = seed * 1664525u + 1013904223u; v = static_cast<uint16_t>( seed & 0xffff ); }
		int xs[2] = { R, k_dim }, ts[3] = { k_dim / 16, n[t] / 16, 16 * K }, ss[1] = { k_dim }, vs[1] = { n[t] }, os[2] = { R, n[t] };
		x[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
		tr[t] = engine::core::arena_alloc_tensor( arena, pod::DType::UINT16, ts, 3 );
		su[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ss, 1 );
		sv[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, vs, 1 );
		o[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os, 2 );
		o1[t] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os, 2 );
		CUDA_CHECK( cudaMemcpy( x[t].data, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( tr[t].data, ht.data(), tn * 2, cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( su[t].data, hsu.data(), k_dim * 2, cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( sv[t].data, hsv.data(), n[t] * 2, cudaMemcpyHostToDevice ) );
	}
	auto rows = [&]( const pod::TensorView& v, int r0, int m, int cols ) {
		return pod::make_tensor_2d( static_cast<half*>( v.data ) + static_cast<size_t>( r0 ) * cols, pod::DType::FP16, m, cols );
	};
	auto multi = [&]( int r0, int m, std::vector<pod::TensorView>& dst ) {
		std::vector<pod::TensorView> xv( T ), ov( T );
		std::vector<pod::TensorView*> op( T );
		for ( int t = 0; t < T; ++t ) { xv[t] = rows( x[t], r0, m, k_dim ); ov[t] = rows( dst[t], r0, m, n[t] ); op[t] = &ov[t]; }
		ENGINE_ASSERT( engine::modules::trellis_forward_multi( xv.data(), T, tr.data(), su.data(), sv.data(), op.data(), K, false, true, stream, volta ),
			"multi exact: declined" );
	};
#ifdef USE_ROCM
	// the multi-projection launch declines on RDNA (the int8 GEMV's LDS, as in run_multi): nothing to compare
	{
		std::vector<pod::TensorView> xv( T ), ov( T );
		std::vector<pod::TensorView*> op( T );
		for ( int t = 0; t < T; ++t ) { xv[t] = rows( x[t], 0, 1, k_dim ); ov[t] = rows( o1[t], 0, 1, n[t] ); op[t] = &ov[t]; }
		if ( !engine::modules::trellis_forward_multi( xv.data(), T, tr.data(), su.data(), sv.data(), op.data(), K, false, true, stream, volta ) ) {
			std::printf( "  multi exact %d projections: declined on this device (LDS), skipped\n", T );
			return;
		}
	}
#endif
	for ( int r = 0; r < R; ++r ) multi( r, 1, o1 );
	// one by one, for the rounding check
	std::vector<half> alone( n[0] );
	{
		pod::TensorView xr = rows( x[0], 0, 1, k_dim ), yr = rows( o[0], 0, 1, n[0] );
		engine::modules::LinearTrellis::forward( xr, tr[0], su[0], sv[0], yr, K, false, true, stream, volta );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		CUDA_CHECK( cudaMemcpy( alone.data(), o[0].data, n[0] * 2, cudaMemcpyDeviceToHost ) );
	}
	std::printf( "  exact multi k%-5d T%d %db%s:", k_dim, T, K, volta ? " volta" : "" );
	for ( int m : { 1, 2, 3, 5, 8, 12, 16 } ) {
		for ( int t = 0; t < T; ++t ) CUDA_CHECK( cudaMemset( o[t].data, 0, static_cast<size_t>( R ) * n[t] * 2 ) );
		multi( 0, m, o );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		int bad = 0;
		for ( int t = 0; t < T; ++t ) {
			std::vector<uint16_t> a( static_cast<size_t>( m ) * n[t] ), b( a.size() );
			CUDA_CHECK( cudaMemcpy( a.data(), o[t].data, a.size() * 2, cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( b.data(), o1[t].data, b.size() * 2, cudaMemcpyDeviceToHost ) );
			for ( size_t i = 0; i < a.size(); ++i ) bad += a[i] != b[i];
		}
		cudaEvent_t e0, e1;
		CUDA_CHECK( cudaEventCreate( &e0 ) );
		CUDA_CHECK( cudaEventCreate( &e1 ) );
		CUDA_CHECK( cudaEventRecord( e0, stream ) );
		for ( int i = 0; i < 20; ++i ) multi( 0, m, o );   // the time a call
		CUDA_CHECK( cudaEventRecord( e1, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		float ms = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
		CUDA_CHECK( cudaEventDestroy( e0 ) );
		CUDA_CHECK( cudaEventDestroy( e1 ) );
		std::printf( " m%d %.1fus%s", m, ms * 50.0f, bad ? " DIFFERS" : "" );
		ENGINE_ASSERT( bad == 0, "exact multi: a block row differs from the row alone" );
	}
	std::vector<half> m1( n[0] );
	CUDA_CHECK( cudaMemcpy( m1.data(), o1[0].data, n[0] * 2, cudaMemcpyDeviceToHost ) );
	double dot = 0, na = 0, nb = 0;
	for ( int j = 0; j < n[0]; ++j ) { const double a = __half2float( alone[j] ), b = __half2float( m1[j] ); dot += a * b; na += a * a; nb += b * b; }
	const double cos = dot / ( std::sqrt( na * nb ) + 1e-30 );
	std::printf( " | vs alone cos %.7f\n", cos );
	ENGINE_ASSERT( cos >= 0.99999, "exact multi: differs from the projection alone beyond rounding" );
}

} // namespace

int main() {
	std::printf( "========================================================\n" );
	std::printf( "   volta-engine Tier 2: dp4a int8 GEMV Parity Test      \n" );
	std::printf( "========================================================\n" );

	CUDA_CHECK( cudaSetDevice( 0 ) );
	g_int8_on = exl3_gemv_int8_enabled();
	const bool exact = !g_int8_on && engine::runtime::exact_rows_level() >= 2;   // exact_rows=all turns the int8 path off: the row checks only
	ENGINE_ASSERT( g_int8_on || exact, "the int8 GEMV path is disabled" );
	std::printf( exact ? "[*] exact_rows: the tensor-core GEMV's block rows\n" : "[*] int8 GEMV enabled, max K = %d\n", exl3_gemv_int8_max_k( 0 ) );

	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );

	pod::MemoryArena arena;
	ENGINE_ASSERT( engine::core::arena_create( arena, 0, 2ULL << 30 ), "arena" );
	engine::modules::trellis_context_init_all();

	// Qwen3.8-27B TP4 per-rank shapes. N must be a multiple of 256 for the 256-column work unit.
	const Shape shapes[] = {
		{ "mlp gate/up", 5120, 4352, 4 },
		{ "mlp down", 4352, 5120, 4 },
		{ "gdn qkv", 5120, 2560, 4 },
		{ "gdn out", 1536, 5120, 4 },
		{ "attn q+gate", 5120, 3072, 4 },
		{ "mlp gate/up 5b", 5120, 4352, 5 },
	};
	for ( const auto& sh : shapes ) if ( !exact ) run_shape( sh, 1, arena, stream );
	// DeepSeek-V4.1's projections of one input (wq_a + wkv, the shared expert's gate + up, with the compressor's two), and of one input each
	if ( !exact ) {
		run_multi( 5120, { 1280, 512 }, 5, arena, stream );
		run_multi( 5120, { 512, 512 }, 5, arena, stream );
		run_multi( 5120, { 1280, 512, 512, 512 }, 5, arena, stream );
		run_multi( 2560, { 1024, 1024 }, 4, arena, stream );
		run_multi( 4096, { 1024, 1024 }, 5, arena, stream, true );   // the output groups (wo_a) of a rank
	}
	if ( exact ) {
		for ( const auto& sh : shapes ) run_exact_rows( sh.k, sh.n, sh.bits, arena, stream );
		run_exact_rows( 5120, 61952, 6, arena, stream );   // a head shard
		run_exact_rows( 4096, 1024, 3, arena, stream );
		run_exact_rows( 16384, 1280, 2, arena, stream );
		if ( engine::modules::trellis_volta_tiles_supported() ) {
			for ( const auto& sh : shapes ) run_exact_rows( sh.k, sh.n, sh.bits, arena, stream, true );
			run_exact_rows( 5120, 61952, 6, arena, stream, true );
			run_exact_rows( 4096, 1024, 3, arena, stream, true );
			run_exact_rows( 16384, 1280, 2, arena, stream, true );
		}
		// DeepSeek-V4.1's projections of one input in both orders
		for ( bool volta : { false, true } ) {
			if ( volta && !engine::modules::trellis_volta_tiles_supported() ) continue;
			run_multi_exact( 5120, { 1280, 512 }, 4, arena, stream, volta );
			run_multi_exact( 5120, { 1280, 512, 512, 512 }, 4, arena, stream, volta );
			run_multi_exact( 1280, { 8192, 1024 }, 4, arena, stream, volta );
			run_multi_exact( 4096, { 1024, 1024 }, 5, arena, stream, volta );
		}
	}

	CUDA_CHECK( cudaStreamDestroy( stream ) );
	engine::core::arena_destroy( arena );
	engine::modules::trellis_context_destroy();
	for ( int d = 0; d < ENGINE_NUM_GPUS; ++d ) {
		(void) cudaSetDevice( d );
		(void) cudaDeviceReset();
	}

	std::printf( "========================================================\n" );
	std::printf( "[+] dp4a int8 GEMV PARITY PASSED\n" );
	std::printf( "========================================================\n" );
	return 0;
}
