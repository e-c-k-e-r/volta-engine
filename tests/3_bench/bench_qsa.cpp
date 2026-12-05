// QSA indexer cost at long context (Flash-Next, Qwen4-35B-A3B): QSA::score (scalar), QSA::score_tc (tensor cores) and DSA::select over
// synthetic queries and pools for one slot and one layer, for a decode row (1), a verify block (8) and a prefill chunk (512 rows, positions
// ending at the context), at each context length; also how far the two scorers' scores lie apart and how many rows select different pools.
// The per-layer times multiply by the model's full-attention layers (Qwen4-35B-A3B 10, Flash-Next 12) for a step.
// BENCH_DSA=1: GLM's DSA::score instead (32 heads with per-head weights, one row a block), unsharded; kv_shard scores a quarter of the pools
// a rank.
//   bench_qsa [context ...]   (default 32768 131072 262144 1048576)
#include "engine/core/batch.h"
#include "engine/modules/dsa.h"
#include "engine/modules/qsa.h"
#include "engine/core/arena.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <vector>

using engine::modules::DSA;
using engine::modules::QSA;

int main( int argc, char** argv ) {
	std::vector<int> ctxs;
	for ( int i = 1; i < argc; ++i ) ctxs.push_back( std::atoi( argv[i] ) );
	if ( ctxs.empty() ) ctxs = { 32768, 131072, 262144, 1048576 };
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	std::mt19937 rng( 3 );
	std::normal_distribution<float> nd( 0.0f, 1.0f );
	const int iters = std::getenv( "BENCH_ITERS" ) ? std::atoi( std::getenv( "BENCH_ITERS" ) ) : 20;
	if ( std::getenv( "BENCH_DSA" ) && std::atoi( std::getenv( "BENCH_DSA" ) ) ) {
		std::printf( "%10s %6s %14s %10s\n", "context", "rows", "DSA score us", "select us" );
		for ( const int ctx : ctxs ) {
			const int max_pools = ctx / DSA::POOL;
			std::vector<__half> pools( static_cast<size_t>( max_pools ) * DSA::DIM );
			for ( auto& v : pools ) v = __float2half( nd( rng ) );
			__half* d_pools = nullptr;
			CUDA_CHECK( cudaMalloc( &d_pools, pools.size() * sizeof( __half ) ) );
			CUDA_CHECK( cudaMemcpy( d_pools, pools.data(), pools.size() * sizeof( __half ), cudaMemcpyHostToDevice ) );
			for ( const int rows : { 1, 8, 512 } ) {
				std::vector<__half> q( static_cast<size_t>( rows ) * DSA::HEADS * DSA::DIM ), w( static_cast<size_t>( rows ) * DSA::HEADS );
				for ( auto& v : q ) v = __float2half( nd( rng ) );
				for ( auto& v : w ) v = __float2half( nd( rng ) );
				pod::BatchRows br;
				br.count = rows;
				for ( int r = 0; r < rows; ++r ) { br.slot[r] = 0; br.pos[r] = ctx - rows + r; }
				__half *d_q = nullptr, *d_w = nullptr, *d_scores = nullptr;
				int *d_idx = nullptr, *d_nkeys = nullptr;
				pod::BatchRows* d_rows = nullptr;
				CUDA_CHECK( cudaMalloc( &d_q, q.size() * sizeof( __half ) ) );
				CUDA_CHECK( cudaMemcpy( d_q, q.data(), q.size() * sizeof( __half ), cudaMemcpyHostToDevice ) );
				CUDA_CHECK( cudaMalloc( &d_w, w.size() * sizeof( __half ) ) );
				CUDA_CHECK( cudaMemcpy( d_w, w.data(), w.size() * sizeof( __half ), cudaMemcpyHostToDevice ) );
				CUDA_CHECK( cudaMalloc( &d_scores, static_cast<size_t>( rows ) * max_pools * sizeof( __half ) ) );
				CUDA_CHECK( cudaMalloc( &d_idx, static_cast<size_t>( rows ) * DSA::KPAD * sizeof( int ) ) );
				CUDA_CHECK( cudaMalloc( &d_nkeys, rows * sizeof( int ) ) );
				CUDA_CHECK( cudaMalloc( &d_rows, sizeof( pod::BatchRows ) ) );
				CUDA_CHECK( cudaMemcpy( d_rows, &br, br.upload_bytes(), cudaMemcpyHostToDevice ) );
				cudaEvent_t e0, e1;
				CUDA_CHECK( cudaEventCreate( &e0 ) );
				CUDA_CHECK( cudaEventCreate( &e1 ) );
				auto time = [&]( auto&& fn ) {
					for ( int i = 0; i < 3; ++i ) fn();
					CUDA_CHECK( cudaEventRecord( e0, stream ) );
					for ( int i = 0; i < iters; ++i ) fn();
					CUDA_CHECK( cudaEventRecord( e1, stream ) );
					CUDA_CHECK( cudaEventSynchronize( e1 ) );
					float ms = 0.0f;
					CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
					return 1000.0 * ms / iters;
				};
				const double ts = time( [&]() {
					DSA::score( reinterpret_cast<const engine::backend::half_t*>( d_q ), reinterpret_cast<const engine::backend::half_t*>( d_w ),
						reinterpret_cast<const engine::backend::half_t*>( d_pools ), reinterpret_cast<engine::backend::half_t*>( d_scores ), max_pools, 0, ctx, rows, d_rows,
						static_cast<size_t>( max_pools ) * DSA::DIM, stream );
				} );
				const double tl = time( [&]() { DSA::select( reinterpret_cast<const engine::backend::half_t*>( d_scores ), max_pools, d_idx, d_nkeys, rows, d_rows, stream ); } );
				// a hash of every row's visible scores, to compare runs (builds, kernels) bit for bit
				std::vector<unsigned short> hs( static_cast<size_t>( rows ) * max_pools );
				CUDA_CHECK( cudaMemcpy( hs.data(), d_scores, hs.size() * sizeof( unsigned short ), cudaMemcpyDeviceToHost ) );
				unsigned long long hash = 1469598103934665603ull;
				for ( int r = 0; r < rows; ++r )
					for ( int p = 0; p < ( br.pos[r] + 1 ) / DSA::POOL; ++p ) { hash ^= hs[static_cast<size_t>( r ) * max_pools + p]; hash *= 1099511628211ull; }
				std::printf( "%10d %6d %14.1f %10.1f   scores %016llx\n", ctx, rows, ts, tl, hash );
				CUDA_CHECK( cudaFree( d_q ) ); CUDA_CHECK( cudaFree( d_w ) ); CUDA_CHECK( cudaFree( d_scores ) );
				CUDA_CHECK( cudaFree( d_idx ) ); CUDA_CHECK( cudaFree( d_nkeys ) ); CUDA_CHECK( cudaFree( d_rows ) );
			}
			CUDA_CHECK( cudaFree( d_pools ) );
		}
		return 0;
	}
	std::printf( "%10s %6s %10s %12s %10s %14s %9s %15s %12s\n", "context", "rows", "score us", "score_tc us", "select us", "select_wide us", "max |d|",
		"rows differing", "wide == sel" );
	for ( const int ctx : ctxs ) {
		const int max_pools = ctx / QSA::POOL;
		std::vector<__half> pools( static_cast<size_t>( max_pools ) * QSA::DIM );
		for ( auto& v : pools ) v = __float2half( nd( rng ) );
		__half* d_pools = nullptr;
		CUDA_CHECK( cudaMalloc( &d_pools, pools.size() * sizeof( __half ) ) );
		CUDA_CHECK( cudaMemcpy( d_pools, pools.data(), pools.size() * sizeof( __half ), cudaMemcpyHostToDevice ) );
		for ( const int rows : { 1, 8, 512 } ) {
			std::vector<__half> q( static_cast<size_t>( rows ) * QSA::HEADS * QSA::DIM );
			for ( auto& v : q ) v = __float2half( nd( rng ) );
			pod::BatchRows br;
			br.count = rows;
			for ( int r = 0; r < rows; ++r ) { br.slot[r] = 0; br.pos[r] = ctx - rows + r; }
			__half *d_q = nullptr, *d_scores = nullptr;
			int *d_idx = nullptr, *d_nkeys = nullptr;
			pod::BatchRows* d_rows = nullptr;
			CUDA_CHECK( cudaMalloc( &d_q, q.size() * sizeof( __half ) ) );
			CUDA_CHECK( cudaMemcpy( d_q, q.data(), q.size() * sizeof( __half ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaMalloc( &d_scores, static_cast<size_t>( rows ) * max_pools * sizeof( __half ) ) );
			CUDA_CHECK( cudaMalloc( &d_idx, static_cast<size_t>( rows ) * DSA::KPAD * sizeof( int ) ) );
			CUDA_CHECK( cudaMalloc( &d_nkeys, rows * sizeof( int ) ) );
			CUDA_CHECK( cudaMalloc( &d_rows, sizeof( pod::BatchRows ) ) );
			CUDA_CHECK( cudaMemcpy( d_rows, &br, br.upload_bytes(), cudaMemcpyHostToDevice ) );
			const size_t pool_slot_stride = static_cast<size_t>( max_pools ) * QSA::DIM;
			auto score = [&]() {
				QSA::score( reinterpret_cast<const engine::backend::half_t*>( d_q ), reinterpret_cast<const engine::backend::half_t*>( d_pools ),
					reinterpret_cast<engine::backend::half_t*>( d_scores ), max_pools, 0, max_pools, rows, d_rows, pool_slot_stride, stream );
			};
			auto score_tc = [&]() {
				QSA::score_tc( reinterpret_cast<const engine::backend::half_t*>( d_q ), reinterpret_cast<const engine::backend::half_t*>( d_pools ),
					reinterpret_cast<engine::backend::half_t*>( d_scores ), max_pools, 0, max_pools, rows, d_rows, pool_slot_stride, stream );
			};
			auto select = [&]() { DSA::select( reinterpret_cast<const engine::backend::half_t*>( d_scores ), max_pools, d_idx, d_nkeys, rows, d_rows, stream ); };
			int* d_wide = nullptr;
			CUDA_CHECK( cudaMalloc( &d_wide, DSA::select_wide_scratch_ints( rows, max_pools ) * sizeof( int ) ) );
			auto select_wide = [&]() {
				DSA::select_wide( reinterpret_cast<const engine::backend::half_t*>( d_scores ), max_pools, d_idx, d_nkeys, rows, d_rows, max_pools, d_wide, stream );
			};
			// agreement: the scores and the selected token lists of both scorers
			auto snapshot = [&]( std::vector<__half>& sc, std::vector<int>& idx ) {
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				sc.resize( static_cast<size_t>( rows ) * max_pools );
				idx.resize( static_cast<size_t>( rows ) * DSA::KPAD );
				CUDA_CHECK( cudaMemcpy( sc.data(), d_scores, sc.size() * sizeof( __half ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemcpy( idx.data(), d_idx, idx.size() * sizeof( int ), cudaMemcpyDeviceToHost ) );
			};
			std::vector<__half> sa, sb;
			std::vector<int> ia, ib;
			score(); select(); snapshot( sa, ia );
			score_tc(); select(); snapshot( sb, ib );
			std::vector<__half> sw;
			std::vector<int> iw;
			std::vector<int> nk_sel( rows ), nk_wide( rows );
			CUDA_CHECK( cudaMemcpy( nk_sel.data(), d_nkeys, rows * sizeof( int ), cudaMemcpyDeviceToHost ) );
			select_wide(); snapshot( sw, iw );
			CUDA_CHECK( cudaMemcpy( nk_wide.data(), d_nkeys, rows * sizeof( int ), cudaMemcpyDeviceToHost ) );
			int wide_same = 0;
			for ( int r = 0; r < rows; ++r ) {
				bool same = nk_sel[r] == nk_wide[r];
				for ( int k = 0; same && k < nk_sel[r]; ++k ) same = ib[static_cast<size_t>( r ) * DSA::KPAD + k] == iw[static_cast<size_t>( r ) * DSA::KPAD + k];
				wide_same += same ? 1 : 0;
			}
			double maxd = 0.0;
			int differ = 0;
			for ( int r = 0; r < rows; ++r ) {
				const int bound = ( br.pos[r] + 1 ) / QSA::POOL;
				for ( int p = 0; p < bound; ++p ) {
					const size_t i = static_cast<size_t>( r ) * max_pools + p;
					maxd = std::max( maxd, static_cast<double>( std::fabs( __half2float( sa[i] ) - __half2float( sb[i] ) ) ) );
				}
				bool same = true;
				for ( int k = 0; k < DSA::SEL_POOLS * QSA::POOL; ++k ) same = same && ia[static_cast<size_t>( r ) * DSA::KPAD + k] == ib[static_cast<size_t>( r ) * DSA::KPAD + k];
				differ += same ? 0 : 1;
			}
			cudaEvent_t e0, e1;
			CUDA_CHECK( cudaEventCreate( &e0 ) );
			CUDA_CHECK( cudaEventCreate( &e1 ) );
			auto time = [&]( auto&& fn ) {
				for ( int i = 0; i < 3; ++i ) fn();
				CUDA_CHECK( cudaEventRecord( e0, stream ) );
				for ( int i = 0; i < iters; ++i ) fn();
				CUDA_CHECK( cudaEventRecord( e1, stream ) );
				CUDA_CHECK( cudaEventSynchronize( e1 ) );
				float ms = 0.0f;
				CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
				return 1000.0 * ms / iters;
			};
			const double ts = time( score ), tt = time( score_tc ), tl = time( select ), tw = time( select_wide );
			std::printf( "%10d %6d %10.1f %12.1f %10.1f %14.1f %9.4f %9d / %-3d %8d / %d\n", ctx, rows, ts, tt, tl, tw, maxd, differ, rows, wide_same, rows );
			CUDA_CHECK( cudaFree( d_wide ) );
			CUDA_CHECK( cudaEventDestroy( e0 ) );
			CUDA_CHECK( cudaEventDestroy( e1 ) );
			CUDA_CHECK( cudaFree( d_q ) );
			CUDA_CHECK( cudaFree( d_scores ) );
			CUDA_CHECK( cudaFree( d_idx ) );
			CUDA_CHECK( cudaFree( d_nkeys ) );
			CUDA_CHECK( cudaFree( d_rows ) );
		}
		CUDA_CHECK( cudaFree( d_pools ) );
	}
	return 0;
}
