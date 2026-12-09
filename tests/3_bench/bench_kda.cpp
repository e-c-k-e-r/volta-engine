// GLM decode KDA layer: for 1..8 rows over 34 distinct layer states (cycled so the L2 does not hold them), the way a decode step meets 34 linear
// layers, 16 heads of 128 (one rank of four): the separate kernels (causal_conv1d_silu_rows, l2_norm_heads, recurrent_step_kda_rows) against
// kda_rows_fused, then a slot's journal of that many rows applied to every layer (kda_replay against kda_rows_replay). For a profiler:
// BENCH_ITERS=1 runs a single pass of each.
//   bench_kda [rows ...]
#include "engine/core/arena.h"
#include "engine/core/batch.h"
#include "engine/modules/gdn.h"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	using engine::modules::GDN;
	const int HEADS = 16, LAYERS = 34, D = 128, C = HEADS * D, C3 = 3 * C;
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	pod::MemoryArena arena;
	ENGINE_ASSERT( engine::core::arena_create( arena, 0, 1ULL * 1024 * 1024 * 1024 ), "arena" );
	std::vector<int> rows_list;
	for ( int i = 1; i < argc; ++i ) rows_list.push_back( std::atoi( argv[i] ) );
	if ( rows_list.empty() ) rows_list = { 1, 4, 8 };
	const size_t state_floats = static_cast<size_t>( HEADS ) * D * D, hist_floats = static_cast<size_t>( C3 ) * 3;
	// every layer's state and conv history back to back (one slot), as the model keeps them
	float* states = static_cast<float*>( engine::core::arena_alloc( arena, LAYERS * state_floats * sizeof( float ) ) );
	float* hists = static_cast<float*>( engine::core::arena_alloc( arena, LAYERS * hist_floats * sizeof( float ) ) );
	CUDA_CHECK( cudaMemset( states, 0, LAYERS * state_floats * sizeof( float ) ) );
	CUDA_CHECK( cudaMemset( hists, 0, LAYERS * hist_floats * sizeof( float ) ) );
	const size_t jrow = GDN::kda_journal_row_bytes( HEADS );
	unsigned char* journal = static_cast<unsigned char*>( engine::core::arena_alloc( arena, static_cast<size_t>( LAYERS ) * 16 * jrow ) );
	CUDA_CHECK( cudaMemset( journal, 0, static_cast<size_t>( LAYERS ) * 16 * jrow ) );
	int* snap_on = static_cast<int*>( engine::core::arena_alloc( arena, sizeof( int ) ) );
	CUDA_CHECK( cudaMemset( snap_on, 0, sizeof( int ) ) );
	uint32_t seed = 99u;
	auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return ( ( seed >> 8 ) / 16777216.0f ) * 2.0f - 1.0f; };
	auto make = [&]( pod::DType t, int r, int c ) {
		int sh[2] = { r, c };
		return engine::core::arena_alloc_tensor( arena, t, sh, 2 );
	};
	auto conv_w = make( pod::DType::FP16, C3, 4 );
	{
		std::vector<half> hw( static_cast<size_t>( C3 ) * 4 );
		for ( auto& v : hw ) v = __float2half( rnd() * 0.5f );
		CUDA_CHECK( cudaMemcpy( conv_w.data, hw.data(), hw.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
	}
	const int iters_env = std::getenv( "BENCH_ITERS" ) ? std::atoi( std::getenv( "BENCH_ITERS" ) ) : 50;
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	// a graph of run(), replayed iters_env times: us per layer
	auto timed = [&]( const std::function<void()>& run ) {
		run();
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		if ( iters_env <= 1 ) return 0.0;
		cudaGraph_t graph;
		cudaGraphExec_t exec;
		CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
		run();
		CUDA_CHECK( cudaStreamEndCapture( stream, &graph ) );
		CUDA_CHECK( cudaGraphInstantiate( &exec, graph, nullptr, nullptr, 0 ) );
		for ( int i = 0; i < 5; ++i ) CUDA_CHECK( cudaGraphLaunch( exec, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		CUDA_CHECK( cudaEventRecord( e0, stream ) );
		for ( int i = 0; i < iters_env; ++i ) CUDA_CHECK( cudaGraphLaunch( exec, stream ) );
		CUDA_CHECK( cudaEventRecord( e1, stream ) );
		CUDA_CHECK( cudaEventSynchronize( e1 ) );
		float ms = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
		CUDA_CHECK( cudaGraphExecDestroy( exec ) );
		CUDA_CHECK( cudaGraphDestroy( graph ) );
		return static_cast<double>( ms ) * 1000.0 / iters_env / LAYERS;
	};
	for ( int rows : rows_list ) {
		auto qkv_raw = make( pod::DType::FP16, rows, C3 );
		auto qkv = make( pod::DType::FP16, rows, C3 );
		auto g = make( pod::DType::FP32, rows, C );
		auto beta = make( pod::DType::FP32, rows, HEADS );
		auto z = make( pod::DType::FP16, rows, C );
		auto onorm = make( pod::DType::FP16, 1, D );
		auto out = make( pod::DType::FP16, rows, C );
		std::vector<half> hq( static_cast<size_t>( rows ) * C3 ), hz( static_cast<size_t>( rows ) * C ), hn( D );
		std::vector<float> hg( static_cast<size_t>( rows ) * C ), hb( static_cast<size_t>( rows ) * HEADS );
		for ( auto& v : hq ) v = __float2half( rnd() * 0.3f );
		for ( auto& v : hz ) v = __float2half( rnd() );
		for ( auto& v : hn ) v = __float2half( 1.0f + rnd() * 0.1f );
		for ( auto& v : hg ) v = -0.05f - 0.05f * ( rnd() + 1.0f );
		for ( auto& v : hb ) v = 0.5f + 0.25f * rnd();
		CUDA_CHECK( cudaMemcpy( qkv_raw.data, hq.data(), hq.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( z.data, hz.data(), hz.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( onorm.data, hn.data(), hn.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( g.data, hg.data(), hg.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( beta.data, hb.data(), hb.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		pod::BatchRows br;
		br.count = rows;
		for ( int m = 0; m < rows; ++m ) br.slot[m] = 0;
		pod::BatchRows* d_rows = static_cast<pod::BatchRows*>( engine::core::arena_alloc( arena, sizeof( pod::BatchRows ) ) );
		CUDA_CHECK( cudaMemcpy( d_rows, &br, sizeof( br ), cudaMemcpyHostToDevice ) );
		const double sep = timed( [&]() {
			for ( int l = 0; l < LAYERS; ++l ) {
				CUDA_CHECK( cudaMemcpyAsync( qkv.data, qkv_raw.data, static_cast<size_t>( rows ) * C3 * sizeof( half ), cudaMemcpyDeviceToDevice, stream ) );
				GDN::causal_conv1d_silu_rows( qkv, hists + l * hist_floats, conv_w, C3, rows, d_rows, hist_floats, nullptr, 0, 0, snap_on, stream );
				GDN::l2_norm_heads( qkv, HEADS, D, stream, true, rows, C3 );
				GDN::recurrent_step_kda_rows( states + l * state_floats, qkv, g, beta, z, onorm, out, HEADS, D, 1e-5f, rows, d_rows, state_floats, nullptr, 0, 0, nullptr,
					stream );
			}
		} );
		const double copy = timed( [&]() {
			for ( int l = 0; l < LAYERS; ++l )
				CUDA_CHECK( cudaMemcpyAsync( qkv.data, qkv_raw.data, static_cast<size_t>( rows ) * C3 * sizeof( half ), cudaMemcpyDeviceToDevice, stream ) );
		} );
		const double fused = timed( [&]() {
			for ( int l = 0; l < LAYERS; ++l ) {
				GDN::kda_rows_fused( qkv_raw, hists + l * hist_floats, conv_w, hist_floats, nullptr, 0, states + l * state_floats, state_floats, nullptr, 0, 0, snap_on, g,
					beta, z, onorm, out, HEADS, D, 1e-5f, rows, d_rows, nullptr, 0, stream );
			}
		} );
		const double rep_old = timed( [&]() {
			GDN::kda_replay( states, LAYERS * state_floats, state_floats, LAYERS, 0, journal, 16 * jrow, jrow, 0, rows, HEADS, stream );
		} );
		const double rep_new = timed( [&]() {
			GDN::kda_rows_replay( states, LAYERS * state_floats, state_floats, LAYERS, 0, journal, 16 * jrow, jrow, 0, rows, HEADS, stream );
		} );
		std::printf( "rows %d: separate kernels %.1f us a layer, fused %.1f; journal replay over %d layers %.1f -> %.1f us\n", rows, sep - copy, fused, LAYERS,
			rep_old * LAYERS, rep_new * LAYERS );
	}
	return 0;
}
