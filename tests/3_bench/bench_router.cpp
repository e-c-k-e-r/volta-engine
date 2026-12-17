// Flash-Next decode router: time of MoERouter::route_softmax_topk (logits + softmax/top-k select) for 1..8 rows over 48 distinct weight
// copies (cycled so the L2 does not hold them), the way a decode step meets 48 layers. GLM=1: GLM's sigmoid router (route_topk); DS=1:
// DeepSeek-V4.1's sqrt-softplus router (DSV4::route, hidden 5120, 384 experts, top 6); Q4=1: Qwen4-35B-A3B's (hidden 2048, 256 experts, top 8); NC=1:
// NemoChonk's sigmoid router (hidden 3072, 512 experts, top 10).
// CHECK=n: no timing; n random inputs a row count, one hash over every row's experts and weights (compare the paths' hashes across runs, e.g.
// router_fused on and off); TIES=1 makes the weights and inputs small integers, so equal logits (ties to the lowest expert) are common;
// DUMP=1 (with CHECK) prints every row's experts / weight bits, for a diff of two runs. SHARED=n (with Q4): n random inputs a row count, every
// rank of four routing with the shared expert's slot (top_k + 1 a row): the routed experts and weights equal to the plain call's, the slot left
// alone, the dispatch's lists the routes' indices in that layout. SHARED_T=1 / DISP_T=1 (Q4): time the call with the slot / the plain call, both
// building rank 0's dispatch.
//   bench_router [rows ...]
#include "engine/core/arena.h"
#include "engine/modules/moe.h"
#include "engine/modules/dsv4.h"
#include "engine/modules/nvfp4_moe.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	const bool nc = std::getenv( "NC" ) != nullptr;   // NemoChonk (Mistral 5 Nano): the sigmoid router at hidden 3072, 512 experts, top 10
	const bool glm = std::getenv( "GLM" ) != nullptr || nc;   // GLM: sigmoid scores with a selection bias (route_topk)
	const bool ds = std::getenv( "DS" ) != nullptr;
	const bool q4 = std::getenv( "Q4" ) != nullptr;   // Qwen4-35B-A3B's softmax router: hidden 2048, 256 experts, top 8
	const int H = ds ? 5120 : nc ? 3072 : glm ? 4096 : q4 ? 2048 : 2560, E = ds ? 384 : nc ? 512 : glm ? 288 : q4 ? 256 : 512;
	const int K = ds ? 6 : nc ? 10 : glm ? 8 : q4 ? 8 : 10, LAYERS = 48;
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	pod::MemoryArena arena;
	ENGINE_ASSERT( engine::core::arena_create( arena, 0, 1ULL * 1024 * 1024 * 1024 ), "arena" );
	std::vector<int> rows_list;
	for ( int i = 1; i < argc; ++i ) rows_list.push_back( std::atoi( argv[i] ) );
	if ( rows_list.empty() ) rows_list = { 1, 4, 8 };
	std::vector<half> hw( static_cast<size_t>( H ) * E );
	uint32_t seed = 1234u;
	auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return ( ( seed >> 8 ) / 16777216.0f ) * 2.0f - 1.0f; };
	const int check = std::getenv( "CHECK" ) ? std::atoi( std::getenv( "CHECK" ) ) : 0;
	const bool ties = std::getenv( "TIES" ) != nullptr;
	auto wval = [&]() { return ties ? static_cast<float>( static_cast<int>( rnd() * 3.0f ) ) * 0.25f : rnd() * 0.05f; };
	auto xval = [&]() { return ties ? static_cast<float>( static_cast<int>( rnd() * 3.0f ) ) : rnd(); };
	std::vector<pod::TensorView> w( LAYERS );
	int ws[2] = { H, E };
	for ( int l = 0; l < LAYERS; ++l ) {
		for ( auto& v : hw ) v = __float2half( wval() );
		w[l] = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, ws, 2 );
		CUDA_CHECK( cudaMemcpy( w[l].data, hw.data(), hw.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
	}
	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	for ( int rows : rows_list ) {
		int xs[2] = { rows, H };
		auto x = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
		std::vector<half> hx( static_cast<size_t>( rows ) * H );
		for ( auto& v : hx ) v = __float2half( xval() );
		CUDA_CHECK( cudaMemcpy( x.data, hx.data(), hx.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		int* idx = static_cast<int*>( engine::core::arena_alloc( arena, rows * K * sizeof( int ) ) );
		half* wt = static_cast<half*>( engine::core::arena_alloc( arena, rows * K * sizeof( half ) ) );
		int bs[1] = { E };
		auto bias = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, bs, 1 );
		{
			std::vector<float> hb( E );
			for ( auto& v : hb ) v = rnd() * 0.1f;
			CUDA_CHECK( cudaMemcpy( bias.data, hb.data(), hb.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		}
		float* fbias = static_cast<float*>( engine::core::arena_alloc( arena, E * sizeof( float ) ) );
		float* scratch = static_cast<float*>( engine::core::arena_alloc( arena, engine::modules::DSV4::route_scratch_floats( rows, E ) * sizeof( float ) ) );
		if ( ds ) {
			std::vector<float> hb( E );
			for ( auto& v : hb ) v = rnd() * 0.1f;
			CUDA_CHECK( cudaMemcpy( fbias, hb.data(), hb.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		}
		const bool sh_t = q4 && std::getenv( "SHARED_T" ) != nullptr, disp_t = q4 && std::getenv( "DISP_T" ) != nullptr;
		int* sh_idx = static_cast<int*>( engine::core::arena_alloc( arena, rows * ( K + 1 ) * sizeof( int ) ) );
		half* sh_wt = static_cast<half*>( engine::core::arena_alloc( arena, rows * ( K + 1 ) * sizeof( half ) ) );
		int* sh_disp = static_cast<int*>( engine::core::arena_alloc( arena, engine::modules::nvfp4_disp_ints( E / 4 ) * sizeof( int ) ) );
		engine::modules::MoERouter::Dispatch sh_dp{ sh_disp, 0, E / 4, nullptr };
		auto run = [&]() {
			for ( int l = 0; l < LAYERS; ++l ) {
				if ( ds ) engine::modules::DSV4::route( x.ptr<const half>(), w[l].ptr<const half>(), fbias, nullptr, nullptr, nullptr, idx, wt, scratch, H, E, K, 1.5f, rows, stream );
				else if ( glm ) engine::modules::MoERouter::route_topk( x, w[l], bias, idx, wt, H, E, K, 2.5f, stream, rows );
				else if ( sh_t ) engine::modules::MoERouter::route_softmax_topk( x, w[l], sh_idx, sh_wt, H, E, K, stream, rows, &sh_dp, true );
				else if ( disp_t ) engine::modules::MoERouter::route_softmax_topk( x, w[l], idx, wt, H, E, K, stream, rows, &sh_dp );
				else engine::modules::MoERouter::route_softmax_topk( x, w[l], idx, wt, H, E, K, stream, rows );
			}
		};
		const int shared_n = q4 && std::getenv( "SHARED" ) ? std::atoi( std::getenv( "SHARED" ) ) : 0;
		if ( shared_n > 0 ) {
			const int R = 4, NL = E / R, W = K + 1;
			int* sidx = static_cast<int*>( engine::core::arena_alloc( arena, rows * W * sizeof( int ) ) );
			half* swt = static_cast<half*>( engine::core::arena_alloc( arena, rows * W * sizeof( half ) ) );
			const int nd = engine::modules::nvfp4_disp_ints( NL );
			int* disp = static_cast<int*>( engine::core::arena_alloc( arena, nd * sizeof( int ) ) );
			std::vector<int> hi( rows * K ), hs( rows * W ), hd( nd );
			std::vector<half> hwt( rows * K ), hsw( rows * W );
			const std::vector<int> mark( rows * W, 0x7a7a7a7a );
			long bad = 0;
			for ( int it = 0; it < shared_n; ++it ) {
				for ( auto& v : hx ) v = __float2half( xval() );
				CUDA_CHECK( cudaMemcpy( x.data, hx.data(), hx.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
				for ( int l = 0; l < LAYERS; l += 7 ) {
					engine::modules::MoERouter::route_softmax_topk( x, w[l], idx, wt, H, E, K, stream, rows );
					CUDA_CHECK( cudaMemcpyAsync( hi.data(), idx, hi.size() * sizeof( int ), cudaMemcpyDeviceToHost, stream ) );
					CUDA_CHECK( cudaMemcpyAsync( hwt.data(), wt, hwt.size() * sizeof( half ), cudaMemcpyDeviceToHost, stream ) );
					CUDA_CHECK( cudaStreamSynchronize( stream ) );
					for ( int rk = 0; rk < R; ++rk ) {
						CUDA_CHECK( cudaMemcpy( sidx, mark.data(), mark.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
						engine::modules::MoERouter::Dispatch dp{ disp, rk * NL, NL, nullptr };
						engine::modules::MoERouter::route_softmax_topk( x, w[l], sidx, swt, H, E, K, stream, rows, &dp, true );
						CUDA_CHECK( cudaMemcpyAsync( hs.data(), sidx, hs.size() * sizeof( int ), cudaMemcpyDeviceToHost, stream ) );
						CUDA_CHECK( cudaMemcpyAsync( hsw.data(), swt, hsw.size() * sizeof( half ), cudaMemcpyDeviceToHost, stream ) );
						CUDA_CHECK( cudaMemcpyAsync( hd.data(), disp, hd.size() * sizeof( int ), cudaMemcpyDeviceToHost, stream ) );
						CUDA_CHECK( cudaStreamSynchronize( stream ) );
						std::vector<std::vector<int>> want( NL );
						for ( int r = 0; r < rows; ++r ) {
							for ( int k = 0; k < K; ++k ) {
								bad += hs[r * W + k] != hi[r * K + k] || __half_as_ushort( hsw[r * W + k] ) != __half_as_ushort( hwt[r * K + k] );
								const int le = hi[r * K + k] - rk * NL;
								if ( le >= 0 && le < NL ) want[le].push_back( r * W + k );
							}
							bad += hs[r * W + K] != 0x7a7a7a7a;   // the slot is the expert kernels'
						}
						int nact = 0;
						for ( int le = 0; le < NL; ++le ) {
							const int c = hd[MOE_NVFP4_DISP_HDR + le];
							bad += c != static_cast<int>( want[le].size() );
							nact += c > 0;
							std::vector<int> got( hd.begin() + MOE_NVFP4_DISP_HDR + 2 * NL + le * MOE_NVFP4_ROWS, hd.begin() + MOE_NVFP4_DISP_HDR + 2 * NL + le * MOE_NVFP4_ROWS + std::max( c, 0 ) );
							std::sort( got.begin(), got.end() );
							bad += got != want[le];
						}
						bad += hd[0] != nact;
					}
				}
			}
			std::printf( "rows %d SHARED: %d inputs x %d layers x %d ranks, %s (%ld mismatches)\n", rows, shared_n, ( LAYERS + 6 ) / 7, R, bad == 0 ? "OK" : "FAIL", bad );
			if ( bad != 0 ) return 1;
			continue;
		}
		if ( check > 0 ) {
			uint64_t hash = 1469598103934665603ull;
			std::vector<int> hi( rows * K );
			std::vector<half> hwt( rows * K );
			for ( int it = 0; it < check; ++it ) {
				for ( auto& v : hx ) v = __float2half( xval() );
				CUDA_CHECK( cudaMemcpy( x.data, hx.data(), hx.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
				for ( int l = 0; l < LAYERS; l += 7 ) {
					if ( ds ) engine::modules::DSV4::route( x.ptr<const half>(), w[l].ptr<const half>(), fbias, nullptr, nullptr, nullptr, idx, wt, scratch, H, E, K, 1.5f, rows, stream );
					else if ( glm ) engine::modules::MoERouter::route_topk( x, w[l], bias, idx, wt, H, E, K, 2.5f, stream, rows );
					else engine::modules::MoERouter::route_softmax_topk( x, w[l], idx, wt, H, E, K, stream, rows );
					CUDA_CHECK( cudaMemcpyAsync( hi.data(), idx, hi.size() * sizeof( int ), cudaMemcpyDeviceToHost, stream ) );
					CUDA_CHECK( cudaMemcpyAsync( hwt.data(), wt, hwt.size() * sizeof( half ), cudaMemcpyDeviceToHost, stream ) );
					CUDA_CHECK( cudaStreamSynchronize( stream ) );
					if ( std::getenv( "DUMP" ) ) { std::printf( "D %d %d %d:", rows, it, l ); for ( size_t i = 0; i < hi.size(); ++i ) std::printf( " %d/%04x", hi[i], __half_as_ushort( hwt[i] ) ); std::printf( "\n" ); }
					for ( size_t i = 0; i < hi.size(); ++i ) hash = ( hash ^ static_cast<uint64_t>( hi[i] ) ) * 1099511628211ull;
					for ( size_t i = 0; i < hwt.size(); ++i ) hash = ( hash ^ static_cast<uint64_t>( __half_as_ushort( hwt[i] ) ) ) * 1099511628211ull;
				}
			}
			std::printf( "rows %d: %d inputs x %d layers, hash %016llx\n", rows, check, ( LAYERS + 6 ) / 7, static_cast<unsigned long long>( hash ) );
			continue;
		}
		for ( int i = 0; i < 5; ++i ) run();
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		const int iters = 50;
		cudaGraph_t graph;
		cudaGraphExec_t exec;
		CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
		run();
		CUDA_CHECK( cudaStreamEndCapture( stream, &graph ) );
		CUDA_CHECK( cudaGraphInstantiate( &exec, graph, nullptr, nullptr, 0 ) );
		CUDA_CHECK( cudaEventRecord( e0, stream ) );
		for ( int i = 0; i < iters; ++i ) CUDA_CHECK( cudaGraphLaunch( exec, stream ) );
		CUDA_CHECK( cudaEventRecord( e1, stream ) );
		CUDA_CHECK( cudaEventSynchronize( e1 ) );
		float ms = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
		std::printf( "rows %d: %.1f us per layer (%.2f ms per 48 layers), graph replay\n", rows, ms * 1000.0f / iters / LAYERS, ms / iters );
		std::vector<int> hi( rows * K );
		std::vector<half> hw( rows * K );
		CUDA_CHECK( cudaMemcpy( hi.data(), idx, hi.size() * sizeof( int ), cudaMemcpyDeviceToHost ) );
		CUDA_CHECK( cudaMemcpy( hw.data(), wt, hw.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
		uint64_t hash = 1469598103934665603ull;   // every row's experts and weights, bit for bit
		auto mix = [&]( const void* p, size_t n ) { for ( size_t i = 0; i < n; ++i ) hash = ( hash ^ static_cast<const unsigned char*>( p )[i] ) * 1099511628211ull; };
		mix( hi.data(), hi.size() * sizeof( int ) );
		mix( hw.data(), hw.size() * sizeof( half ) );
		std::printf( "  row 0 top-k:" );
		for ( int k = 0; k < K; ++k ) std::printf( " %d", hi[k] );
		std::printf( ", hash %016llx\n", static_cast<unsigned long long>( hash ) );
	}
	return 0;
}
