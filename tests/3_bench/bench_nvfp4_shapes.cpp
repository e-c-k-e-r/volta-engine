// NVFP4 skinny GEMV at expert / dense decode shapes: time per call over distinct weight sets (cold L2) in graph replay, and the GB/s of packed weights + scales.
//   BENCH_FP16=1 also times the plain FP16 GEMV (LinearPlainGEMV) on the same shapes, M = 1 / 4 / 8 / 256; BENCH_M=1,4,8,16 sets the NVFP4 row counts
//   bench_nvfp4_shapes [K N ...]   default: the Flash-Next expert shapes (gate / up 2560 -> 640, down 640 -> 2560) and two dense ones
#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/modules/nvfp4.h"
#include "engine/modules/linear.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>

int main( int argc, char** argv ) {
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	pod::MemoryArena arena;
	ENGINE_ASSERT( engine::core::arena_create( arena, 0, 3ULL * 1024 * 1024 * 1024 ), "arena" );
	std::vector<std::pair<int, int>> shapes;
	for ( int i = 1; i + 1 < argc; i += 2 ) shapes.push_back( { std::atoi( argv[i] ), std::atoi( argv[i + 1] ) } );
	if ( shapes.empty() ) shapes = { { 2560, 640 }, { 640, 2560 }, { 2560, 2560 }, { 2560, 16384 } };
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	for ( auto [K, N] : shapes ) {
		// 64 distinct weight sets, fewer for huge matrices (the arena holds 3 GiB)
		const int SETS = std::max( 2, std::min( 64, static_cast<int>( 2.0e9 / ( static_cast<double>( N ) * K * 0.5625 ) ) ) );
		std::vector<pod::TensorView> codes( SETS ), scales( SETS );
		int cs[2] = { N, K / 2 }, ss[2] = { N, K / 16 };
		for ( int s = 0; s < SETS; ++s ) {
			codes[s] = engine::core::arena_alloc_tensor( arena, pod::DType::UINT8, cs, 2 );
			scales[s] = engine::core::arena_alloc_tensor( arena, pod::DType::UINT8, ss, 2 );
			CUDA_CHECK( cudaMemsetAsync( codes[s].data, 0x44, static_cast<size_t>( N ) * K / 2, stream ) );
			CUDA_CHECK( cudaMemsetAsync( scales[s].data, 0x38, static_cast<size_t>( N ) * K / 16, stream ) );
		}
		std::vector<int> rows_list = { 1, 4, 8 };   // BENCH_M=1,4,8,16: the row counts to time
		if ( const char* e = std::getenv( "BENCH_M" ) ) {
			rows_list.clear();
			for ( const char* c = e; *c; ) {
				rows_list.push_back( std::atoi( c ) );
				while ( *c && *c != ',' ) ++c;
				if ( *c == ',' ) ++c;
			}
		}
		for ( int m : rows_list ) {
			int xs[2] = { m, K }, os[2] = { m, N };
			pod::TensorView x = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
			pod::TensorView o = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os, 2 );
			CUDA_CHECK( cudaMemsetAsync( x.data, 0x3c, static_cast<size_t>( m ) * K * 2, stream ) );
			auto run = [&]() { for ( int s = 0; s < SETS; ++s ) engine::modules::LinearNVFP4::forward( x, codes[s], scales[s], 1.0f, o, stream ); };
			run();
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			cudaGraph_t g;
			cudaGraphExec_t ex;
			CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
			run();
			CUDA_CHECK( cudaStreamEndCapture( stream, &g ) );
			CUDA_CHECK( cudaGraphInstantiate( &ex, g, nullptr, nullptr, 0 ) );
			CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			CUDA_CHECK( cudaEventRecord( e0, stream ) );
			const int iters = 20;
			for ( int i = 0; i < iters; ++i ) CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
			CUDA_CHECK( cudaEventRecord( e1, stream ) );
			CUDA_CHECK( cudaEventSynchronize( e1 ) );
			float ms = 0.0f;
			CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
			const double us = 1000.0 * ms / iters / SETS;
			const double bytes = static_cast<double>( N ) * K / 2 + static_cast<double>( N ) * K / 16;
			std::printf( "K %5d N %5d M %2d: %6.2f us per call, %6.1f GB/s (packed %.2f MB)\n", K, N, m, us, bytes / ( us * 1e-6 ) / 1e9, bytes / 1e6 );
		}
		if ( std::getenv( "BENCH_FP16" ) ) {
			// Plain FP16 GEMV on the same shape: weights as dense [N, K] halves, 2 GB budget of distinct copies
			const int WS = std::max( 2, std::min( 64, static_cast<int>( 2.0e9 / ( static_cast<double>( N ) * K * 2.0 ) ) ) );
			std::vector<pod::TensorView> ws( WS );
			int wsh[2] = { N, K };
			for ( int s = 0; s < WS; ++s ) {
				ws[s] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, wsh, 2 );
				CUDA_CHECK( cudaMemsetAsync( ws[s].data, 0x11, static_cast<size_t>( N ) * K * 2, stream ) );
			}
			for ( int m : { 1, 4, 8, 256 } ) {
				int xs[2] = { m, K }, os[2] = { m, N };
				pod::TensorView x = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
				pod::TensorView o = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, os, 2 );
				CUDA_CHECK( cudaMemsetAsync( x.data, 0x3c, static_cast<size_t>( m ) * K * 2, stream ) );
				auto run = [&]() { for ( int s = 0; s < WS; ++s ) engine::modules::LinearPlainGEMV::forward( ws[s].ptr<const half>(), x.ptr<const half>(), o.ptr<half>(), m, N, K, stream ); };
				run();
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				cudaGraph_t g;
				cudaGraphExec_t ex;
				CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
				run();
				CUDA_CHECK( cudaStreamEndCapture( stream, &g ) );
				CUDA_CHECK( cudaGraphInstantiate( &ex, g, nullptr, nullptr, 0 ) );
				CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				CUDA_CHECK( cudaEventRecord( e0, stream ) );
				for ( int i = 0; i < 10; ++i ) CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
				CUDA_CHECK( cudaEventRecord( e1, stream ) );
				CUDA_CHECK( cudaEventSynchronize( e1 ) );
				float ms = 0.0f;
				CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
				const double us = 1000.0 * ms / 10 / WS;
				std::printf( "K %5d N %5d M %3d: fp16 %6.2f us per call, %6.1f GB/s\n", K, N, m, us, static_cast<double>( N ) * K * 2 / ( us * 1e-6 ) / 1e9 );
			}
		}
	}
	return 0;
}
