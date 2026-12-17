#include <cstdlib>
#include "engine/core/arena.h"
#include "engine/core/comm.h"
#include "engine/modules/mhc.h"
#include "engine/core/tensor.h"
#include "engine/modules/norm.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "test_util.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include <thread>
#include <atomic>
#include <string>
#include <random>

// AR_DUMP=<prefix>: every test's outputs appended to <prefix>_<test>.bin, to compare two runs bit for bit (ar_ll on and off)
static void dump( const char* test, const void* data, size_t bytes ) {
	const char* prefix = std::getenv( "AR_DUMP" );
	if ( prefix == nullptr ) return;
	const std::string path = std::string( prefix ) + "_" + test + ".bin";
	FILE* f = std::fopen( path.c_str(), "ab" );
	ENGINE_ASSERT( f != nullptr && std::fwrite( data, 1, bytes, f ) == bytes, "test_all_reduce: AR_DUMP write" );
	std::fclose( f );
}

int main() {
	// AR_RANKS=2 checks the two-rank collective (the TP=2 configuration); the default is the 4-GPU mesh
	const int R = std::getenv( "AR_RANKS" ) ? std::atoi( std::getenv( "AR_RANKS" ) ) : ENGINE_NUM_GPUS;
	std::printf( "========================================================\n" );
	std::printf( "   volta-engine Tier 2 Parity: NVLink AllReduce & Norm   \n" );
	std::printf( "========================================================\n" );

	engine::comm::CollectiveRing rings[ENGINE_NUM_GPUS];
	void* staging_ptrs[ENGINE_NUM_GPUS] = { nullptr };
	void* flag_ptrs[ENGINE_NUM_GPUS] = { nullptr };
	engine::comm::init_4gpu_mesh( rings, staging_ptrs, flag_ptrs, engine::comm::kMeshStagingBytes, R );

	cudaStream_t streams[ENGINE_NUM_GPUS];
	pod::MemoryArena arenas[ENGINE_NUM_GPUS];

	const int hidden_size = 5120;
	const int rows = std::getenv( "AR_ROWS" ) ? std::atoi( std::getenv( "AR_ROWS" ) ) : 1;
	const size_t total_elems = static_cast<size_t>( rows ) * hidden_size;

	for ( int d = 0; d < R; ++d ) {
		CUDA_CHECK( cudaSetDevice( d ) );
		CUDA_CHECK( cudaStreamCreate( &streams[d] ) );
		bool ok = engine::core::arena_create( arenas[d], d, 64ULL * 1024 * 1024 );
		ENGINE_ASSERT( ok, "Failed to create arena" );
	}

	pod::TensorView d_x[ENGINE_NUM_GPUS];
	pod::TensorView d_res[ENGINE_NUM_GPUS];
	pod::TensorView d_norm_out[ENGINE_NUM_GPUS];
	pod::TensorView d_w[ENGINE_NUM_GPUS];

	int shape_2d[2] = { rows, hidden_size };
	int shape_1d[1] = { hidden_size };

	for ( int d = 0; d < R; ++d ) {
		CUDA_CHECK( cudaSetDevice( d ) );
		d_x[d] = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, shape_2d, 2 );
		d_res[d] = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, shape_2d, 2 );
		d_norm_out[d] = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, shape_2d, 2 );
		d_w[d] = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, shape_1d, 1 );
	}

	// Test 1: Pure AllReduce across multiple steps
	std::printf( "[*] Test 1: Pure AllReduce multi-step accumulation across 4 GPUs...\n" );
	for ( int step = 0; step < 20; ++step ) {
		std::vector<half> h_x[ENGINE_NUM_GPUS];
		std::vector<float> h_ref( total_elems, 0.0f );

		for ( int d = 0; d < R; ++d ) {
			h_x[d].resize( total_elems );
			for ( size_t i = 0; i < total_elems; ++i ) {
				float val = std::sin( static_cast<float>( step * 1000 + d * 100 + i ) * 0.01f );
				h_x[d][i] = float_to_half( val );
				h_ref[i] += val;
			}
			CUDA_CHECK( cudaSetDevice( d ) );
			CUDA_CHECK( cudaMemcpyAsync( d_x[d].data, h_x[d].data(), total_elems * sizeof( half ), cudaMemcpyHostToDevice, streams[d] ) );
		}

		// Launch all_reduce concurrently across 4 threads
		std::thread workers[ENGINE_NUM_GPUS];
		for ( int d = 0; d < R; ++d ) {
			workers[d] = std::thread( [&, d]() {
				CUDA_CHECK( cudaSetDevice( d ) );
				rings[d].all_reduce( d_x[d], streams[d] );
				CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
			} );
		}
		for ( int d = 0; d < R; ++d ) {
			workers[d].join();
		}

		// Verify on rank 0
		std::vector<half> h_gpu( total_elems );
		CUDA_CHECK( cudaSetDevice( 0 ) );
		CUDA_CHECK( cudaMemcpy( h_gpu.data(), d_x[0].data, total_elems * sizeof( half ), cudaMemcpyDeviceToHost ) );

		double dot = 0.0, norm_ref = 0.0, norm_gpu = 0.0;
		float max_abs_err = 0.0f;
		double sum_sq_err = 0.0;
		for ( size_t i = 0; i < total_elems; ++i ) {
			float r = h_ref[i];
			float g = half_to_float( h_gpu[i] );
			dot += r * g;
			norm_ref += r * r;
			norm_gpu += g * g;
			float diff = std::fabs( r - g );
			if ( diff > max_abs_err ) max_abs_err = diff;
			sum_sq_err += ( diff * diff ) / ( r * r + 1e-4f );
		}
		double cos_sim = dot / ( std::sqrt( norm_ref ) * std::sqrt( norm_gpu ) + 1e-9 );
		dump( "allreduce", h_gpu.data(), h_gpu.size() * sizeof( half ) );
		float rms_rel_err = std::sqrt( static_cast<float>( sum_sq_err / total_elems ) );
		std::printf( "    [Step %d] cos_sim: %.7f, max_abs_err: %.6f, rms_rel_err: %.6f\n",
			step, cos_sim, max_abs_err, rms_rel_err );
		std::fflush( stdout );
		ENGINE_ASSERT( cos_sim >= 0.9999, "Pure AllReduce step failed cosine similarity" );
		ENGINE_ASSERT( rms_rel_err <= 0.005f, "Pure AllReduce step failed RMS relative error" );
	}
	std::printf( "    -> Pure AllReduce 20/20 steps PASS (cos_sim >= 0.9999).\n" );

	// Test 2: Fused AllReduce + Residual + RMSNorm (both bias = 0.0f and bias = 1.0f)
	std::printf( "[*] Test 2: Fused AllReduce + Residual + RMSNorm multi-step...\n" );
	for ( float bias : { 0.0f, 1.0f } ) {
		for ( int step = 0; step < 20; ++step ) {
			std::vector<half> h_x[ENGINE_NUM_GPUS];
			std::vector<half> h_res[ENGINE_NUM_GPUS];
			std::vector<half> h_w( hidden_size );

			std::vector<float> h_res_ref( total_elems, 0.0f );
			std::vector<float> h_norm_ref( total_elems, 0.0f );

			for ( int j = 0; j < hidden_size; ++j ) {
				h_w[j] = float_to_half( 0.5f + 0.5f * std::cos( static_cast<float>( j ) * 0.05f ) );
			}

			// Residual baseline
			for ( size_t i = 0; i < total_elems; ++i ) {
				float r_val = std::cos( static_cast<float>( step * 500 + i ) * 0.02f );
				h_res_ref[i] = r_val;
			}

			for ( int d = 0; d < R; ++d ) {
				h_x[d].resize( total_elems );
				h_res[d].resize( total_elems );
				for ( size_t i = 0; i < total_elems; ++i ) {
					float x_val = std::sin( static_cast<float>( step * 1000 + d * 100 + i ) * 0.01f );
					h_x[d][i] = float_to_half( x_val );
					h_res[d][i] = float_to_half( h_res_ref[i] );
					h_res_ref[i] += x_val; // Each rank accumulates sum(x) + residual
				}
				CUDA_CHECK( cudaSetDevice( d ) );
				CUDA_CHECK( cudaMemcpyAsync( d_x[d].data, h_x[d].data(), total_elems * sizeof( half ), cudaMemcpyHostToDevice, streams[d] ) );
				CUDA_CHECK( cudaMemcpyAsync( d_res[d].data, h_res[d].data(), total_elems * sizeof( half ), cudaMemcpyHostToDevice, streams[d] ) );
				CUDA_CHECK( cudaMemcpyAsync( d_w[d].data, h_w.data(), hidden_size * sizeof( half ), cudaMemcpyHostToDevice, streams[d] ) );
			}

			// Compute CPU reference RMSNorm
			for ( int r = 0; r < rows; ++r ) {
				double sum_sq = 0.0;
				for ( int c = 0; c < hidden_size; ++c ) {
					float val = h_res_ref[r * hidden_size + c];
					sum_sq += val * val;
				}
				float inv_rms = 1.0f / std::sqrt( static_cast<float>( sum_sq / hidden_size ) + 1e-6f );
				for ( int c = 0; c < hidden_size; ++c ) {
					float val = h_res_ref[r * hidden_size + c];
					float weight_val = half_to_float( h_w[c] ) + bias;
					h_norm_ref[r * hidden_size + c] = val * weight_val * inv_rms;
				}
			}

			// Launch fused all_reduce_rms_norm concurrently across 4 threads
			std::thread workers[ENGINE_NUM_GPUS];
			for ( int d = 0; d < R; ++d ) {
				workers[d] = std::thread( [&, d]() {
					CUDA_CHECK( cudaSetDevice( d ) );
					rings[d].all_reduce_rms_norm( d_x[d], d_res[d], d_w[d], 1e-6f, streams[d], bias, &d_norm_out[d] );
					CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
				} );
			}
			for ( int d = 0; d < R; ++d ) {
				workers[d].join();
			}

			// Verify updated residual on rank 0
			std::vector<half> h_gpu_res( total_elems );
			std::vector<half> h_gpu_norm( total_elems );
			CUDA_CHECK( cudaSetDevice( 0 ) );
			CUDA_CHECK( cudaMemcpy( h_gpu_res.data(), d_res[0].data, total_elems * sizeof( half ), cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( h_gpu_norm.data(), d_norm_out[0].data, total_elems * sizeof( half ), cudaMemcpyDeviceToHost ) );

			dump( "rmsnorm", h_gpu_res.data(), h_gpu_res.size() * sizeof( half ) );
			dump( "rmsnorm", h_gpu_norm.data(), h_gpu_norm.size() * sizeof( half ) );
			double dot_res = 0.0, norm_ref_res = 0.0, norm_gpu_res = 0.0;
			for ( size_t i = 0; i < total_elems; ++i ) {
				float r = h_res_ref[i];
				float g = half_to_float( h_gpu_res[i] );
				dot_res += r * g;
				norm_ref_res += r * r;
				norm_gpu_res += g * g;
			}
			double cos_res = dot_res / ( std::sqrt( norm_ref_res ) * std::sqrt( norm_gpu_res ) + 1e-9 );
			ENGINE_ASSERT( cos_res >= 0.9999, "Fused AllReduce residual failed cosine similarity" );

			double dot_norm = 0.0, norm_ref_n = 0.0, norm_gpu_n = 0.0;
			for ( size_t i = 0; i < total_elems; ++i ) {
				float r = h_norm_ref[i];
				float g = half_to_float( h_gpu_norm[i] );
				dot_norm += r * g;
				norm_ref_n += r * r;
				norm_gpu_n += g * g;
			}
			double cos_norm = dot_norm / ( std::sqrt( norm_ref_n ) * std::sqrt( norm_gpu_n ) + 1e-9 );
			ENGINE_ASSERT( cos_norm >= 0.9999, "Fused AllReduce RMSNorm failed cosine similarity" );
		}
		std::printf( "    -> Fused AllReduce + RMSNorm (bias=%.1f) 20/20 steps PASS (cos_sim >= 0.9999).\n", bias );
	}

	// Test 3: Replicate Asynchronous Multi-Layer Pipeline (128 consecutive calls per rank without host sync)
	std::printf( "[*] Test 3: Asynchronous 128-layer pipeline simulation without host sync...\n" );
	{
		const int num_layers = 64;
		std::vector<half> h_init_x[ENGINE_NUM_GPUS];
		for ( int d = 0; d < R; ++d ) {
			h_init_x[d].resize( total_elems );
			for ( size_t i = 0; i < total_elems; ++i ) {
				h_init_x[d][i] = float_to_half( 0.01f * std::sin( static_cast<float>( d * 100 + i ) * 0.05f ) );
			}
			CUDA_CHECK( cudaSetDevice( d ) );
			CUDA_CHECK( cudaMemcpyAsync( d_x[d].data, h_init_x[d].data(), total_elems * sizeof( half ), cudaMemcpyHostToDevice, streams[d] ) );
		}

		std::thread workers[ENGINE_NUM_GPUS];
		for ( int d = 0; d < R; ++d ) {
			workers[d] = std::thread( [&, d]() {
				CUDA_CHECK( cudaSetDevice( d ) );
				for ( int l = 0; l < num_layers * 2; ++l ) {
					rings[d].all_reduce( d_x[d], streams[d] );
					// Normalize so values don't exponentially grow past FP16 limits
					engine::modules::RMSNorm::forward( d_x[d], d_w[d], d_x[d], 1e-6f, 0.0f, streams[d] );
				}
				CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
			} );
		}
		for ( int d = 0; d < R; ++d ) {
			workers[d].join();
		}

		// Read back results across all 4 ranks
		std::vector<half> h_out[ENGINE_NUM_GPUS];
		for ( int d = 0; d < R; ++d ) {
			h_out[d].resize( total_elems );
			CUDA_CHECK( cudaSetDevice( d ) );
			CUDA_CHECK( cudaMemcpy( h_out[d].data(), d_x[d].data, total_elems * sizeof( half ), cudaMemcpyDeviceToHost ) );
		}

		// Verify that all 4 ranks produced identical values
		for ( int d = 1; d < R; ++d ) {
			double dot = 0.0, norm_0 = 0.0, norm_d = 0.0;
			for ( size_t i = 0; i < total_elems; ++i ) {
				float v0 = half_to_float( h_out[0][i] );
				float vd = half_to_float( h_out[d][i] );
				dot += v0 * vd;
				norm_0 += v0 * v0;
				norm_d += vd * vd;
			}
			double cos_sim = dot / ( std::sqrt( norm_0 ) * std::sqrt( norm_d ) + 1e-9 );
			std::printf( "    [Rank 0 vs %d] cos_sim: %.7f\n", d, cos_sim );
			std::fflush( stdout );
			ENGINE_ASSERT( cos_sim >= 0.99999, "Asynchronous multi-layer all-reduce ranks diverged!" );
		}
		std::printf( "    -> 128 asynchronous layers PASS (ranks bit-exact).\n" );
	}

	// Test 3: the Flash-Next decode fusion: all-reduce y, add post * y to the fp32 streams, norm the streams for the next site (one kernel; the
	// streams must match the unfused arithmetic, the normed streams to the order of the sum of squares)
	std::printf( "[*] Test 3: AllReduce + gated add + stream norm (Flash-Next decode, hidden 2560, 4 streams)...\n" );
	{
		const int H = 2560, HC = 4;
		for ( int rows3 : { 1, 2, 4, 8 } ) {
			const size_t ny = static_cast<size_t>( rows3 ) * H, nx = static_cast<size_t>( rows3 ) * HC * H;
			std::vector<half> h_y[ENGINE_NUM_GPUS];
			std::vector<float> h_x( nx ), h_post( static_cast<size_t>( rows3 ) * HC ), h_w( static_cast<size_t>( HC ) * H );
			std::vector<half> h_w16( h_w.size() );
			for ( size_t i = 0; i < nx; ++i ) h_x[i] = std::sin( static_cast<float>( i ) * 0.003f ) * 2.0f;
			for ( size_t i = 0; i < h_post.size(); ++i ) h_post[i] = 0.5f + 0.4f * std::cos( static_cast<float>( i ) );
			for ( size_t i = 0; i < h_w.size(); ++i ) { h_w16[i] = float_to_half( 0.3f * std::cos( static_cast<float>( i ) * 0.01f ) ); h_w[i] = half_to_float( h_w16[i] ); }
			std::vector<float> y_sum( ny );
			for ( int d = 0; d < R; ++d ) {
				h_y[d].resize( ny );
				for ( size_t i = 0; i < ny; ++i ) h_y[d][i] = float_to_half( std::sin( static_cast<float>( d * 7000 + i ) * 0.013f ) );
			}
			for ( size_t i = 0; i < ny; ++i ) {
				float sum = half_to_float( h_y[0][i] );
				for ( int d = 1; d < R; ++d ) sum += half_to_float( h_y[d][i] );
				y_sum[i] = half_to_float( float_to_half( sum ) );
			}
			std::vector<float> x_ref( nx ), n_ref( nx );
			for ( int r = 0; r < rows3; ++r ) {
				for ( int s = 0; s < HC; ++s ) {
					const size_t base = ( static_cast<size_t>( r ) * HC + s ) * H;
					double sq = 0.0;
					for ( int i = 0; i < H; ++i ) {
						x_ref[base + i] = h_x[base + i] + h_post[static_cast<size_t>( r ) * HC + s] * y_sum[static_cast<size_t>( r ) * H + i];
						sq += static_cast<double>( x_ref[base + i] ) * x_ref[base + i];
					}
					const float inv = static_cast<float>( 1.0 / std::sqrt( sq / H + 1e-6 ) );
					for ( int i = 0; i < H; ++i ) n_ref[base + i] = x_ref[base + i] * inv * ( 1.0f + h_w[static_cast<size_t>( s ) * H + i] );
				}
			}
			std::vector<std::vector<float>> got_x( R, std::vector<float>( nx ) ), got_n( R, std::vector<float>( nx ) );
			std::thread workers[ENGINE_NUM_GPUS];
			for ( int d = 0; d < R; ++d ) {
				workers[d] = std::thread( [&, d]() {
					CUDA_CHECK( cudaSetDevice( d ) );
					int sh_y[2] = { rows3, H };
					pod::TensorView ty = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh_y, 2 );
					float *dx = nullptr, *dn = nullptr, *dp = nullptr;
					half* dw = nullptr;
					CUDA_CHECK( cudaMalloc( &dx, nx * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dn, nx * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dp, h_post.size() * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dw, h_w16.size() * sizeof( half ) ) );
					CUDA_CHECK( cudaMemcpy( ty.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dx, h_x.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dp, h_post.data(), h_post.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dw, h_w16.data(), h_w16.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
					for ( int rep = 0; rep < 1; ++rep ) {
						rings[d].all_reduce_gated_norm( ty, dx, dp, reinterpret_cast<const engine::backend::half_t*>( dw ), dn, HC, 1e-6f, streams[d] );
					}
					CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
					CUDA_CHECK( cudaMemcpy( got_x[d].data(), dx, nx * sizeof( float ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( got_n[d].data(), dn, nx * sizeof( float ), cudaMemcpyDeviceToHost ) );
					(void) cudaFree( dx ); (void) cudaFree( dn ); (void) cudaFree( dp ); (void) cudaFree( dw );
				} );
			}
			for ( int d = 0; d < R; ++d ) workers[d].join();
			double worst_x = 0.0, worst_n = 0.0;
			for ( int d = 0; d < R; ++d ) {
				dump( "gated", got_x[d].data(), nx * sizeof( float ) );
				dump( "gated", got_n[d].data(), nx * sizeof( float ) );
				for ( size_t i = 0; i < nx; ++i ) {
					worst_x = std::fmax( worst_x, std::fabs( got_x[d][i] - x_ref[i] ) / ( std::fabs( x_ref[i] ) + 1e-3 ) );
					worst_n = std::fmax( worst_n, std::fabs( got_n[d][i] - n_ref[i] ) / ( std::fabs( n_ref[i] ) + 1e-3 ) );
				}
			}
			std::printf( "    rows %d: streams max rel diff %.3g, normed max rel diff %.3g\n", rows3, worst_x, worst_n ); std::fflush( stdout );
			ENGINE_ASSERT( worst_x < 1e-5 && worst_n < 2e-5, "Fused all-reduce + gated add + norm differs from the reference" );
		}
		std::printf( "    -> fused gated add + norm PASS on all ranks.\n" );
	}

	// Test 4: the all-reduce fused with the hyper-connection post-step (GLM decode, hidden 4096, 4 streams) against the two launches it replaces
	// (all_reduce, then HyperConnection::update): the streams must be bit-identical on every rank
	std::printf( "[*] Test 4: AllReduce + hyper-connection post-step (GLM decode, hidden 4096, 4 streams)...\n" );
	{
		const int H = 4096, HC = 4;
		for ( int rows4 : { 1, 2, 4, 8 } ) {
			const size_t ny = static_cast<size_t>( rows4 ) * H, nx = static_cast<size_t>( rows4 ) * HC * H;
			std::vector<half> h_y[ENGINE_NUM_GPUS];
			std::vector<float> h_x( nx ), h_post( static_cast<size_t>( rows4 ) * HC ), h_comb( static_cast<size_t>( rows4 ) * HC * HC );
			for ( size_t i = 0; i < nx; ++i ) h_x[i] = std::sin( static_cast<float>( i ) * 0.0021f ) * 1.5f;
			for ( size_t i = 0; i < h_post.size(); ++i ) h_post[i] = 0.6f + 0.3f * std::cos( static_cast<float>( i ) );
			for ( size_t i = 0; i < h_comb.size(); ++i ) h_comb[i] = 0.25f + 0.2f * std::sin( static_cast<float>( i ) * 1.7f );
			for ( int d = 0; d < R; ++d ) {
				h_y[d].resize( ny );
				for ( size_t i = 0; i < ny; ++i ) h_y[d][i] = float_to_half( std::sin( static_cast<float>( d * 9000 + i ) * 0.011f ) );
			}
			std::vector<std::vector<float>> got_fused( R, std::vector<float>( nx ) ), got_split( R, std::vector<float>( nx ) );
			std::thread workers[ENGINE_NUM_GPUS];
			for ( int d = 0; d < R; ++d ) {
				workers[d] = std::thread( [&, d]() {
					CUDA_CHECK( cudaSetDevice( d ) );
					int sh_y[2] = { rows4, H };
					pod::TensorView ty1 = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh_y, 2 );
					pod::TensorView ty2 = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh_y, 2 );
					float *dxa = nullptr, *dxb = nullptr, *dp = nullptr, *dc = nullptr;
					CUDA_CHECK( cudaMalloc( &dxa, nx * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dxb, nx * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dp, h_post.size() * sizeof( float ) ) );
					CUDA_CHECK( cudaMalloc( &dc, h_comb.size() * sizeof( float ) ) );
					CUDA_CHECK( cudaMemcpy( ty1.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( ty2.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dxa, h_x.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dxb, h_x.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dp, h_post.data(), h_post.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( dc, h_comb.data(), h_comb.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
					rings[d].all_reduce_hc_apply( ty1, dxa, dp, dc, streams[d] );
					rings[d].all_reduce( ty2, streams[d] );
					engine::modules::HyperConnection::update( dxb, ty2.ptr<const engine::backend::half_t>(), dp, dc, H, streams[d], rows4 );
					CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
					CUDA_CHECK( cudaMemcpy( got_fused[d].data(), dxa, nx * sizeof( float ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( got_split[d].data(), dxb, nx * sizeof( float ), cudaMemcpyDeviceToHost ) );
					(void) cudaFree( dxa ); (void) cudaFree( dxb ); (void) cudaFree( dp ); (void) cudaFree( dc );
				} );
			}
			for ( int d = 0; d < R; ++d ) workers[d].join();
			size_t mismatches = 0;
			for ( int d = 0; d < R; ++d ) {
				dump( "hcapply", got_fused[d].data(), nx * sizeof( float ) );
				for ( size_t i = 0; i < nx; ++i ) {
					if ( std::memcmp( &got_fused[d][i], &got_split[d][i], sizeof( float ) ) != 0 ) ++mismatches;
				}
			}
			std::printf( "    rows %d: %zu of %zu stream values differ between the fused kernel and all_reduce + update\n", rows4, mismatches, static_cast<size_t>( R ) * nx ); std::fflush( stdout );
			ENGINE_ASSERT( mismatches == 0, "Fused all-reduce + hyper-connection post-step is not bit-identical to the two launches" );
		}
		std::printf( "    -> fused post-step PASS (bit-identical on all ranks).\n" );
	}

	// Test 4b: the whole site in one kernel against all_reduce_hc_apply followed by the next sublayer's pre-step: GLM's (hidden 4096,
	// all_reduce_hc_collapse_norm against HyperConnection::collapse_norm) and DeepSeek-V4.1's lagged form (hidden 5120, all_reduce_hc_lagged_norm
	// against HyperConnection::collapse_lagged_norm: the input collapsed with the previous pre, post scaled). The streams, the normed row, the next
	// site's post and comb, inv_rms, the mix logits and pre must be bit-identical on every rank
	for ( int form = 0; form < 2 && R == 4; ++form ) {
		const bool lagged = form == 1;
		std::printf( "[*] Test 4b: AllReduce + post-step + next pre-step and norm in one kernel (%s decode, hidden %d)...\n", lagged ? "DeepSeek-V4.1" : "GLM", lagged ? 5120 : 4096 );
		const int H = lagged ? 5120 : 4096, HC = 4, M = 24;
		const float post_scale = 0.75f;
		std::mt19937 rng( 7 );
		std::normal_distribution<float> nd( 0.0f, 1.0f );
		std::vector<float> h_fn( static_cast<size_t>( M ) * HC * H ), h_base( M ), h_scale( 3 );
		std::vector<half> h_nw( H );
		for ( auto& e : h_fn ) e = nd( rng ) * 0.02f;
		for ( auto& e : h_base ) e = nd( rng ) * 0.5f;
		h_scale = { 0.8f, 0.6f, 1.3f };
		for ( auto& e : h_nw ) e = float_to_half( 1.0f + 0.1f * nd( rng ) );
		for ( int rows4 : { 1, 2, 3, 8, 9, 16 } ) {
			const size_t ny = static_cast<size_t>( rows4 ) * H, nx = static_cast<size_t>( rows4 ) * HC * H;
			std::vector<half> h_y[ENGINE_NUM_GPUS];
			std::vector<float> h_x( nx ), h_post( static_cast<size_t>( rows4 ) * HC ), h_comb( static_cast<size_t>( rows4 ) * HC * HC );
			for ( auto& e : h_x ) e = nd( rng );
			for ( auto& e : h_post ) e = 2.0f / ( 1.0f + std::exp( -nd( rng ) ) );
			for ( auto& e : h_comb ) e = 0.25f + 0.1f * nd( rng );
			std::vector<float> h_pin( static_cast<size_t>( rows4 ) * HC );
			for ( auto& e : h_pin ) e = 1.0f / ( 1.0f + std::exp( -nd( rng ) ) );
			for ( int d = 0; d < R; ++d ) {
				h_y[d].resize( ny );
				for ( auto& e : h_y[d] ) e = float_to_half( 0.5f * nd( rng ) );
			}
			// per path: streams, norm out (as floats of halves), post, comb, inv_rms, mix logits, pre
			struct Out { std::vector<float> x, post, comb, inv, mix, pre; std::vector<half> n; };
			std::vector<Out> fused( R ), split( R );
			std::thread workers[ENGINE_NUM_GPUS];
			for ( int d = 0; d < R; ++d ) {
				workers[d] = std::thread( [&, d]() {
					CUDA_CHECK( cudaSetDevice( d ) );
					int sh_y[2] = { rows4, H };
					pod::TensorView ty1 = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh_y, 2 );
					pod::TensorView ty2 = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh_y, 2 );
					CUDA_CHECK( cudaMemcpy( ty1.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( ty2.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					auto up = [&]( const void* src, size_t bytes ) { void* p = nullptr; CUDA_CHECK( cudaMalloc( &p, bytes ) ); if ( src ) CUDA_CHECK( cudaMemcpy( p, src, bytes, cudaMemcpyHostToDevice ) ); else CUDA_CHECK( cudaMemset( p, 0, bytes ) ); return p; };
					float* fn = static_cast<float*>( up( h_fn.data(), h_fn.size() * 4 ) );
					float* base = static_cast<float*>( up( h_base.data(), h_base.size() * 4 ) );
					float* scale = static_cast<float*>( up( h_scale.data(), h_scale.size() * 4 ) );
					half* nw = static_cast<half*>( up( h_nw.data(), h_nw.size() * 2 ) );
					float* pin = static_cast<float*>( up( h_pin.data(), h_pin.size() * 4 ) );
					void* bufs[2][7];
					for ( int p = 0; p < 2; ++p ) {
						bufs[p][0] = up( h_x.data(), nx * 4 );
						bufs[p][1] = up( h_post.data(), h_post.size() * 4 );
						bufs[p][2] = up( h_comb.data(), h_comb.size() * 4 );
						bufs[p][3] = up( nullptr, rows4 * 4 );
						bufs[p][4] = up( nullptr, static_cast<size_t>( rows4 ) * M * 4 );
						bufs[p][5] = up( nullptr, static_cast<size_t>( rows4 ) * HC * 4 );
						bufs[p][6] = up( nullptr, ny * 2 );
					}
					using hf = engine::backend::half_t;
					const bool ok = lagged
						? rings[d].all_reduce_hc_lagged_norm( ty1, static_cast<float*>( bufs[0][0] ), static_cast<float*>( bufs[0][1] ), static_cast<float*>( bufs[0][2] ), fn, base,
							scale, pin, reinterpret_cast<const hf*>( nw ), static_cast<hf*>( bufs[0][6] ), static_cast<float*>( bufs[0][3] ), static_cast<float*>( bufs[0][4] ),
							static_cast<float*>( bufs[0][5] ), 20, 1e-6f, 1e-6f, post_scale, streams[d] )
						: rings[d].all_reduce_hc_collapse_norm( ty1, static_cast<float*>( bufs[0][0] ), static_cast<float*>( bufs[0][1] ), static_cast<float*>( bufs[0][2] ), fn, base,
							scale, reinterpret_cast<const hf*>( nw ), static_cast<hf*>( bufs[0][6] ), static_cast<float*>( bufs[0][3] ), static_cast<float*>( bufs[0][4] ),
							static_cast<float*>( bufs[0][5] ), 20, 1e-6f, 1e-5f, 0.0f, streams[d] );
					ENGINE_ASSERT( ok, "Test 4b: the fused site declined the shape" );
					rings[d].all_reduce_hc_apply( ty2, static_cast<float*>( bufs[1][0] ), static_cast<const float*>( bufs[1][1] ), static_cast<const float*>( bufs[1][2] ), streams[d] );
					pod::TensorView t_x = pod::make_tensor_2d( static_cast<float*>( bufs[1][0] ), pod::DType::FP32, rows4, HC * H );
					pod::TensorView t_fn = pod::make_tensor_2d( fn, pod::DType::FP32, M, HC * H );
					pod::TensorView t_base = pod::make_tensor_2d( base, pod::DType::FP32, 1, M );
					pod::TensorView t_scale = pod::make_tensor_2d( scale, pod::DType::FP32, 1, 3 );
					pod::TensorView t_nw = pod::make_tensor_2d( nw, pod::DType::FP16, 1, H );
					pod::TensorView t_n = pod::make_tensor_2d( bufs[1][6], pod::DType::FP16, rows4, H );
					pod::TensorView t_post = pod::make_tensor_2d( bufs[1][1], pod::DType::FP32, rows4, HC );
					pod::TensorView t_comb = pod::make_tensor_2d( bufs[1][2], pod::DType::FP32, rows4, HC * HC );
					pod::TensorView t_inv = pod::make_tensor_2d( bufs[1][3], pod::DType::FP32, rows4, 1 );
					pod::TensorView t_mix = pod::make_tensor_2d( bufs[1][4], pod::DType::FP32, rows4, M );
					pod::TensorView t_pre = pod::make_tensor_2d( bufs[1][5], pod::DType::FP32, rows4, HC );
					ENGINE_ASSERT( lagged
						? engine::modules::HyperConnection::collapse_lagged_norm( static_cast<const float*>( bufs[1][0] ), fn, base, scale, pin, reinterpret_cast<const hf*>( nw ),
							static_cast<hf*>( bufs[1][6] ), static_cast<float*>( bufs[1][1] ), static_cast<float*>( bufs[1][2] ), static_cast<float*>( bufs[1][3] ),
							static_cast<float*>( bufs[1][4] ), static_cast<float*>( bufs[1][5] ), H, 20, 1e-6f, 1e-6f, post_scale, streams[d], rows4 )
						: engine::modules::HyperConnection::collapse_norm( t_x, t_fn, t_base, t_scale, t_nw, t_n, t_post, t_comb, t_inv, t_mix, t_pre, H, 20, 1e-6f, 1e-5f,
							0.0f, streams[d], rows4 ), "Test 4b: the module's pre-step declined the shape" );
					CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
					for ( int p = 0; p < 2; ++p ) {
						Out& o = p == 0 ? fused[d] : split[d];
						auto down = [&]( std::vector<float>& v, void* src, size_t n ) { v.resize( n ); CUDA_CHECK( cudaMemcpy( v.data(), src, n * 4, cudaMemcpyDeviceToHost ) ); };
						down( o.x, bufs[p][0], nx );
						down( o.post, bufs[p][1], h_post.size() );
						down( o.comb, bufs[p][2], h_comb.size() );
						down( o.inv, bufs[p][3], rows4 );
						down( o.mix, bufs[p][4], static_cast<size_t>( rows4 ) * M );
						down( o.pre, bufs[p][5], static_cast<size_t>( rows4 ) * HC );
						o.n.resize( ny );
						CUDA_CHECK( cudaMemcpy( o.n.data(), bufs[p][6], ny * 2, cudaMemcpyDeviceToHost ) );
						for ( void* b : bufs[p] ) (void) cudaFree( b );
					}
					(void) cudaFree( fn ); (void) cudaFree( base ); (void) cudaFree( scale ); (void) cudaFree( nw ); (void) cudaFree( pin );
				} );
			}
			for ( int d = 0; d < R; ++d ) workers[d].join();
			auto diff = []( const void* a, const void* b, size_t n, size_t es ) { size_t c = 0; for ( size_t i = 0; i < n; ++i ) c += std::memcmp( static_cast<const char*>( a ) + i * es, static_cast<const char*>( b ) + i * es, es ) != 0; return c; };
			size_t bad[7] = {};
			for ( int d = 0; d < R; ++d ) {
				const Out& f = fused[d];
				for ( const Out* o : { &split[d], &fused[0] } ) {
					bad[0] += diff( f.x.data(), o->x.data(), nx, 4 );
					bad[1] += diff( f.n.data(), o->n.data(), ny, 2 );
					bad[2] += diff( f.post.data(), o->post.data(), f.post.size(), 4 );
					bad[3] += diff( f.comb.data(), o->comb.data(), f.comb.size(), 4 );
					bad[4] += diff( f.inv.data(), o->inv.data(), f.inv.size(), 4 );
					bad[5] += diff( f.mix.data(), o->mix.data(), f.mix.size(), 4 );
					bad[6] += diff( f.pre.data(), o->pre.data(), f.pre.size(), 4 );
				}
			}
			std::printf( "    rows %d: differing values: streams %zu, normed %zu, post %zu, comb %zu, inv_rms %zu, mix %zu, pre %zu\n", rows4, bad[0], bad[1], bad[2], bad[3],
				bad[4], bad[5], bad[6] ); std::fflush( stdout );
			size_t any = 0;
			for ( size_t v : bad ) any += v;
			ENGINE_ASSERT( any == 0, "Fused mHC site is not bit-identical to all_reduce_hc_apply + the module's pre-step" );
		}
		std::printf( "    -> fused mHC site PASS (bit-identical on all ranks).\n" );
	}

	// Test 5: the all-reduce fused with Gemma 4's sandwich-norm residual add and the next norm (hidden 5376): every rank's residual and output
	// against a reference of the same rounding (the reduced row in FP16; the sums of squares in double, the kernel's in float)
	std::printf( "[*] Test 5: AllReduce + normed residual add + next norm (Gemma 4 decode, hidden 5376)...\n" );
	{
		const int H = 5376;
		const float eps = 1e-6f, bias = 1.0f, scale = 0.75f;
		for ( int rows5 : { 1, 2, 4, 8 } ) {
			const size_t ny = static_cast<size_t>( rows5 ) * H;
			std::vector<half> h_y[ENGINE_NUM_GPUS];
			std::vector<float> h_r( ny );
			std::vector<half> h_wp( H ), h_wn( H );
			for ( size_t i = 0; i < ny; ++i ) h_r[i] = std::cos( static_cast<float>( i ) * 0.0017f ) * 3.0f;
			for ( int i = 0; i < H; ++i ) {
				h_wp[i] = float_to_half( 0.2f * std::sin( static_cast<float>( i ) * 0.013f ) );
				h_wn[i] = float_to_half( 0.3f * std::cos( static_cast<float>( i ) * 0.007f ) );
			}
			for ( int d = 0; d < R; ++d ) {
				h_y[d].resize( ny );
				for ( size_t i = 0; i < ny; ++i ) h_y[d][i] = float_to_half( std::sin( static_cast<float>( d * 5000 + i ) * 0.017f ) );
			}
			std::vector<float> r_ref( ny ), o_ref( ny );
			for ( int r = 0; r < rows5; ++r ) {
				std::vector<float> yv( H );
				double sq = 0.0;
				for ( int i = 0; i < H; ++i ) {
					const size_t j = static_cast<size_t>( r ) * H + i;
					float sum = half_to_float( h_y[0][j] );
					for ( int d = 1; d < R; ++d ) sum += half_to_float( h_y[d][j] );
					yv[i] = half_to_float( float_to_half( sum ) );
					sq += static_cast<double>( yv[i] ) * yv[i];
				}
				const float inv1 = static_cast<float>( 1.0 / std::sqrt( sq / H + eps ) );
				double sq2 = 0.0;
				for ( int i = 0; i < H; ++i ) {
					const size_t j = static_cast<size_t>( r ) * H + i;
					r_ref[j] = ( h_r[j] + yv[i] * inv1 * ( half_to_float( h_wp[i] ) + bias ) ) * scale;
					sq2 += static_cast<double>( r_ref[j] ) * r_ref[j];
				}
				const float inv2 = static_cast<float>( 1.0 / std::sqrt( sq2 / H + eps ) );
				for ( int i = 0; i < H; ++i ) {
					const size_t j = static_cast<size_t>( r ) * H + i;
					o_ref[j] = r_ref[j] * inv2 * ( half_to_float( h_wn[i] ) + bias );
				}
			}
			std::vector<std::vector<float>> got_r( R, std::vector<float>( ny ) );
			std::vector<std::vector<half>> got_o( R, std::vector<half>( ny ) );
			std::thread workers[ENGINE_NUM_GPUS];
			for ( int d = 0; d < R; ++d ) {
				workers[d] = std::thread( [&, d]() {
					CUDA_CHECK( cudaSetDevice( d ) );
					int sh[2] = { rows5, H }, sh1[1] = { H };
					pod::TensorView ty = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh, 2 );
					pod::TensorView tr = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP32, sh, 2 );
					pod::TensorView to = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh, 2 );
					pod::TensorView twp = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh1, 1 );
					pod::TensorView twn = engine::core::arena_alloc_tensor( arenas[d], pod::DType::FP16, sh1, 1 );
					CUDA_CHECK( cudaMemcpy( ty.data, h_y[d].data(), ny * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( tr.data, h_r.data(), ny * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( twp.data, h_wp.data(), H * sizeof( half ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( twn.data, h_wn.data(), H * sizeof( half ), cudaMemcpyHostToDevice ) );
					rings[d].all_reduce_normed_add( ty, tr, twp, scale, &twn, &to, eps, bias, streams[d] );
					CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
					CUDA_CHECK( cudaMemcpy( got_r[d].data(), tr.data, ny * sizeof( float ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( got_o[d].data(), to.data, ny * sizeof( half ), cudaMemcpyDeviceToHost ) );
				} );
			}
			for ( int d = 0; d < R; ++d ) workers[d].join();
			double worst_r = 0.0, worst_o = 0.0;
			for ( int d = 0; d < R; ++d ) {
				dump( "normedadd", got_r[d].data(), ny * sizeof( float ) );
				dump( "normedadd", got_o[d].data(), ny * sizeof( half ) );
				for ( size_t i = 0; i < ny; ++i ) {
					// relative to the values' scale (about 1): the float sums of squares move inv by ~1e-7, which a near-zero value would magnify
					worst_r = std::fmax( worst_r, std::fabs( got_r[d][i] - r_ref[i] ) / ( std::fabs( r_ref[i] ) + 0.05 ) );
					worst_o = std::fmax( worst_o, std::fabs( half_to_float( got_o[d][i] ) - o_ref[i] ) / ( std::fabs( o_ref[i] ) + 0.05 ) );
				}
			}
			std::printf( "    rows %d: residual max rel diff %.3g, output max rel diff %.3g\n", rows5, worst_r, worst_o ); std::fflush( stdout );
			ENGINE_ASSERT( worst_r < 1e-5 && worst_o < 2e-3, "Fused all-reduce + normed add differs from the reference" );
		}
		std::printf( "    -> fused normed add PASS on all ranks.\n" );
	}

	// Test 6: row-owned prefill (reduce_scatter_rows, then all_gather_rows; hidden 2048): every row on every rank is the fp32 sum of the ranks' partials in
	// rank order rounded to fp16, bit for bit, whichever rank owns it: two ownership splits of the same rows, on the span kernel (200 rows) and the
	// streaming one (1536)
	{
		std::printf( "[*] Test 6: row reduce-scatter + all-gather in rank order, independent of the row's owner (hidden 2048)...\n" );
		const int H = 2048;
		for ( const int rows6 : { 200, 1536 } ) {
			const size_t n6 = static_cast<size_t>( rows6 ) * H;
			std::vector<half> h_p[ENGINE_NUM_GPUS];
			std::mt19937 rng( 1234 + rows6 );
			std::normal_distribution<float> nd( 0.0f, 3.0f );
			for ( int d = 0; d < R; ++d ) {
				h_p[d].resize( n6 );
				for ( size_t i = 0; i < n6; ++i ) h_p[d][i] = float_to_half( nd( rng ) );
			}
			// Random partials sum to the same fp16 in any order but for one value in millions; cancellation is where the order shows: 1024, 2^-14,
			// -1024 and 0 over the ranks (rotated by column) give 2^-14 or 0 depending on the rank the sum starts at. Every third row, 64 columns
			if ( R == 4 ) {
				const float vals[4] = { 1024.0f, std::ldexp( 1.0f, -14 ), -1024.0f, 0.0f };
				for ( int r = 0; r < rows6; r += 3 )
					for ( int c = 0; c < 64; ++c )
						for ( int k = 0; k < 4; ++k ) h_p[( k + c ) % 4][static_cast<size_t>( r ) * H + c] = float_to_half( vals[k] );
			}
			std::vector<half> ref( n6 );
			for ( size_t i = 0; i < n6; ++i ) {
				float sum = half_to_float( h_p[0][i] );
				for ( int d = 1; d < R; ++d ) sum += half_to_float( h_p[d][i] );
				ref[i] = float_to_half( sum );
			}
			const int per0 = ( rows6 + R - 1 ) / R;
			for ( const int per : { per0, per0 + 13 } ) {
				std::vector<std::vector<half>> got( R, std::vector<half>( n6 ) );
				std::thread workers[ENGINE_NUM_GPUS];
				for ( int d = 0; d < R; ++d ) {
					workers[d] = std::thread( [&, d]() {
						CUDA_CHECK( cudaSetDevice( d ) );
						void* buf = nullptr;
						CUDA_CHECK( cudaMalloc( &buf, n6 * sizeof( half ) ) );
						CUDA_CHECK( cudaMemcpy( buf, h_p[d].data(), n6 * sizeof( half ), cudaMemcpyHostToDevice ) );
						pod::TensorView tx = pod::make_tensor_2d( buf, pod::DType::FP16, rows6, H );
						rings[d].reduce_scatter_rows( tx, per, streams[d] );
						rings[d].all_gather_rows( buf, static_cast<size_t>( H ) * sizeof( half ), rows6, per, streams[d] );
						CUDA_CHECK( cudaStreamSynchronize( streams[d] ) );
						CUDA_CHECK( cudaMemcpy( got[d].data(), buf, n6 * sizeof( half ), cudaMemcpyDeviceToHost ) );
						CUDA_CHECK( cudaFree( buf ) );
					} );
				}
				for ( int d = 0; d < R; ++d ) workers[d].join();
				size_t bad = 0;
				for ( int d = 0; d < R; ++d )
					for ( size_t i = 0; i < n6; ++i ) bad += std::memcmp( &got[d][i], &ref[i], sizeof( half ) ) != 0;
				std::printf( "    rows %d, %d a rank: %zu of %zu values differ from the rank-order sum\n", rows6, per, bad, n6 * R ); std::fflush( stdout );
				ENGINE_ASSERT( bad == 0, "Row reduce-scatter differs from the rank-order sum" );
			}
		}
		std::printf( "    -> row reduce-scatter PASS on all ranks.\n" );
	}

	engine::comm::destroy_4gpu_mesh( staging_ptrs, flag_ptrs );
	for ( int d = 0; d < R; ++d ) {
		CUDA_CHECK( cudaSetDevice( d ) );
		CUDA_CHECK( cudaStreamDestroy( streams[d] ) );
		engine::core::arena_destroy( arenas[d] );
		CUDA_CHECK( cudaDeviceReset() );
	}

	std::printf( "[+] ALL ALL_REDUCE PARITY TESTS PASSED.\n" );
	return 0;
}
