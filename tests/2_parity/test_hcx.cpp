// CollectiveRing::hc_site (qwen4_exp's fused decode site at tp 4) against a host reference of the site it fuses: the all-reduce of the sublayer
// partials (rank 0's gated shared-expert addend folded in, the sum in rank order rounded to fp16), the gated add into the fp32 streams, the per-stream
// RMS norm, and GatedResidual::mix (t, post, mixed). Every rank's streams, post and mixed must match the reference and be bit-identical across ranks,
// and a row's bits must not depend on the rows run beside it.
//   test_hcx [hidden rank]   (default: Qwen4-35B-A3B's 2048 and 256, then Flash-Next's 2560 and 320); test_hcx --bench: time per call against the
//   site it replaces
#include "engine/core/comm.h"
#include "engine/core/log.h"
#include "engine/core/tensor.h"
#include "engine/modules/gated_residual.h"
#include <chrono>
#include <atomic>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#ifndef CUDA_CHECK
#define CUDA_CHECK( x ) do { cudaError_t e_ = ( x ); if ( e_ != cudaSuccess ) { std::printf( "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString( e_ ) ); std::exit( 1 ); } } while ( 0 )
#endif

static unsigned long long* g_prof[4] = {};
namespace {

constexpr int R = 4, HC = 4;

float h2f( half h ) { return __half2float( h ); }
half f2h( float f ) { return __float2half_rn( f ); }

struct Case {
	int hidden, rank;
};

bool run_case( engine::comm::CollectiveRing* rings, int hidden, int rank_total, int rows, std::mt19937& rng ) {
	const int flat = HC * hidden;
	const float eps = 1e-6f;
	std::normal_distribution<float> nd( 0.0f, 1.0f );
	std::vector<std::vector<half>> y( R, std::vector<half>( static_cast<size_t>( rows ) * hidden ) );
	for ( auto& v : y ) for ( auto& e : v ) e = f2h( 0.3f * nd( rng ) );
	std::vector<half> addend( static_cast<size_t>( rows ) * hidden );
	for ( auto& e : addend ) e = f2h( 0.3f * nd( rng ) );
	std::vector<float> gate( rows ), x( static_cast<size_t>( rows ) * flat ), post( static_cast<size_t>( rows ) * HC );
	for ( auto& e : gate ) e = 1.0f / ( 1.0f + std::exp( -nd( rng ) ) );
	for ( auto& e : x ) e = nd( rng );
	for ( auto& e : post ) e = 2.0f / ( 1.0f + std::exp( -nd( rng ) ) );
	std::vector<half> norm_w( static_cast<size_t>( HC ) * hidden ), down( static_cast<size_t>( rank_total ) * flat ), inject( static_cast<size_t>( HC ) * flat ),
		up( static_cast<size_t>( flat ) * rank_total );
	for ( auto& e : norm_w ) e = f2h( 0.1f * nd( rng ) );
	for ( auto& e : down ) e = f2h( nd( rng ) / std::sqrt( static_cast<float>( flat ) ) );
	for ( auto& e : inject ) e = f2h( nd( rng ) / std::sqrt( static_cast<float>( flat ) ) );
	for ( auto& e : up ) e = f2h( nd( rng ) / std::sqrt( static_cast<float>( rank_total ) ) );

	// host reference
	std::vector<double> x_ref( x.begin(), x.end() ), normed( static_cast<size_t>( rows ) * flat ), post_ref( static_cast<size_t>( rows ) * HC ), mixed_ref( static_cast<size_t>( rows ) * hidden );
	for ( int r = 0; r < rows; ++r ) {
		std::vector<float> ys( hidden );
		for ( int d = 0; d < hidden; ++d ) {
			float sum = 0.0f;
			for ( int p = 0; p < R; ++p ) {
				float v = h2f( y[p][static_cast<size_t>( r ) * hidden + d] );
				if ( p == 0 ) v = std::fmaf( gate[r], h2f( addend[static_cast<size_t>( r ) * hidden + d] ), v );   // as the kernel's contracted multiply-add
				sum += h2f( f2h( v ) );
			}
			ys[d] = h2f( f2h( sum ) );
		}
		for ( int s = 0; s < HC; ++s ) {
			double ss = 0.0;
			for ( int d = 0; d < hidden; ++d ) {
				const size_t i = ( static_cast<size_t>( r ) * HC + s ) * hidden + d;
				x_ref[i] = static_cast<double>( x[i] ) + static_cast<double>( post[r * HC + s] ) * ys[d];
				ss += x_ref[i] * x_ref[i];
			}
			const double rstd = 1.0 / std::sqrt( ss / hidden + eps );
			for ( int d = 0; d < hidden; ++d ) {
				const size_t i = ( static_cast<size_t>( r ) * HC + s ) * hidden + d;
				normed[i] = x_ref[i] * rstd * ( 1.0 + h2f( norm_w[static_cast<size_t>( s ) * hidden + d] ) );
			}
		}
		std::vector<double> t( rank_total );
		for ( int j = 0; j < rank_total + HC; ++j ) {
			const half* w = j < rank_total ? &down[static_cast<size_t>( j ) * flat] : &inject[static_cast<size_t>( j - rank_total ) * flat];
			double z = 0.0;
			for ( int k = 0; k < flat; ++k ) z += normed[static_cast<size_t>( r ) * flat + k] * h2f( w[k] );
			z /= HC;
			if ( j < rank_total ) t[j] = z / ( 1.0 + std::exp( -z ) );
			else post_ref[r * HC + ( j - rank_total )] = 2.0 / ( 1.0 + std::exp( -z ) );
		}
		for ( int d = 0; d < hidden; ++d ) {
			double out = 0.0;
			for ( int s = 0; s < HC; ++s ) {
				double u = 0.0;
				for ( int j = 0; j < rank_total; ++j ) u += t[j] * h2f( up[( static_cast<size_t>( s ) * hidden + d ) * rank_total + j] );
				out += 1.0 / ( 1.0 + std::exp( -u ) ) * normed[( static_cast<size_t>( r ) * HC + s ) * hidden + d];
			}
			mixed_ref[static_cast<size_t>( r ) * hidden + d] = out / HC;
		}
	}

	// the kernel on every rank, over rows [r0, r0 + n)
	auto device_run = [&]( int r0, int n, std::vector<std::vector<float>>& gx, std::vector<std::vector<float>>& gp, std::vector<std::vector<half>>& gm ) {
		gx.assign( R, {} ), gp.assign( R, {} ), gm.assign( R, {} );
		std::vector<std::thread> th;
		for ( int d = 0; d < R; ++d ) {
			th.emplace_back( [&, d]() {
				CUDA_CHECK( cudaSetDevice( d ) );
				cudaStream_t st;
				CUDA_CHECK( cudaStreamCreate( &st ) );
				auto up_h = [&]( const half* v, size_t cnt ) { half* p; CUDA_CHECK( cudaMalloc( &p, cnt * sizeof( half ) ) ); CUDA_CHECK( cudaMemcpy( p, v, cnt * sizeof( half ), cudaMemcpyHostToDevice ) ); return p; };
				auto up_f = [&]( const float* v, size_t cnt ) { float* p; CUDA_CHECK( cudaMalloc( &p, cnt * sizeof( float ) ) ); CUDA_CHECK( cudaMemcpy( p, v, cnt * sizeof( float ), cudaMemcpyHostToDevice ) ); return p; };
				const size_t rh = static_cast<size_t>( r0 ) * hidden, nh = static_cast<size_t>( n ) * hidden;
				half* dy = up_h( y[d].data() + rh, nh );
				half* da = d == 0 ? up_h( addend.data() + rh, nh ) : nullptr;
				float* dg = d == 0 ? up_f( gate.data() + r0, n ) : nullptr;
				float* dx = up_f( x.data() + static_cast<size_t>( r0 ) * flat, static_cast<size_t>( n ) * flat );
				float* dp = up_f( post.data() + static_cast<size_t>( r0 ) * HC, static_cast<size_t>( n ) * HC );
				half* dw = up_h( norm_w.data(), norm_w.size() );
				half* ddown = up_h( down.data(), down.size() );
				half* dinj = up_h( inject.data(), inject.size() );
				half* dup = up_h( up.data(), up.size() );
				half* dm;
				CUDA_CHECK( cudaMalloc( &dm, nh * sizeof( half ) ) );
				float* dscr;
				CUDA_CHECK( cudaMalloc( &dscr, engine::comm::CollectiveRing::hc_site_scratch_floats( n, hidden, rank_total ) * sizeof( float ) ) );
				using bh = engine::backend::half_t;
				rings[d].hc_site( reinterpret_cast<bh*>( dy ), reinterpret_cast<bh*>( da ), dg, dx, dp, reinterpret_cast<bh*>( dw ), reinterpret_cast<bh*>( ddown ),
					reinterpret_cast<bh*>( dinj ), reinterpret_cast<bh*>( dup ), reinterpret_cast<bh*>( dm ), dscr, n, hidden, rank_total, eps, st );
				CUDA_CHECK( cudaStreamSynchronize( st ) );
				gx[d].resize( static_cast<size_t>( n ) * flat );
				gp[d].resize( static_cast<size_t>( n ) * HC );
				gm[d].resize( nh );
				CUDA_CHECK( cudaMemcpy( gx[d].data(), dx, gx[d].size() * sizeof( float ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemcpy( gp[d].data(), dp, gp[d].size() * sizeof( float ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemcpy( gm[d].data(), dm, gm[d].size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
				for ( void* p : { (void*) dy, (void*) da, (void*) dg, (void*) dx, (void*) dp, (void*) dw, (void*) ddown, (void*) dinj, (void*) dup, (void*) dm, (void*) dscr } ) if ( p ) (void) cudaFree( p );
				(void) cudaStreamDestroy( st );
			} );
		}
		for ( auto& t : th ) t.join();
	};
	std::vector<std::vector<float>> got_x, got_post;
	std::vector<std::vector<half>> got_mixed;
	device_run( 0, rows, got_x, got_post, got_mixed );
	// a row's result must not depend on the rows beside it: the last row alone gives the same bits
	bool alone = true;
	if ( rows > 1 ) {
		std::vector<std::vector<float>> ax, ap;
		std::vector<std::vector<half>> am;
		device_run( rows - 1, 1, ax, ap, am );
		alone = std::memcmp( ax[0].data(), got_x[0].data() + static_cast<size_t>( rows - 1 ) * flat, flat * sizeof( float ) ) == 0 &&
			std::memcmp( ap[0].data(), got_post[0].data() + static_cast<size_t>( rows - 1 ) * HC, HC * sizeof( float ) ) == 0 &&
			std::memcmp( am[0].data(), got_mixed[0].data() + static_cast<size_t>( rows - 1 ) * hidden, hidden * sizeof( half ) ) == 0;
	}

	double wx = 0.0, wp = 0.0, wm = 0.0, mmax = 0.0;
	bool same = true;
	for ( int d = 0; d < R; ++d ) {
		for ( size_t i = 0; i < x.size(); ++i ) wx = std::fmax( wx, std::fabs( got_x[d][i] - x_ref[i] ) / ( std::fabs( x_ref[i] ) + 1e-3 ) );
		for ( size_t i = 0; i < post.size(); ++i ) wp = std::fmax( wp, std::fabs( got_post[d][i] - post_ref[i] ) );
		for ( size_t i = 0; i < mixed_ref.size(); ++i ) {
			wm = std::fmax( wm, std::fabs( h2f( got_mixed[d][i] ) - mixed_ref[i] ) );
			mmax = std::fmax( mmax, std::fabs( mixed_ref[i] ) );
		}
		same = same && std::memcmp( got_x[d].data(), got_x[0].data(), x.size() * sizeof( float ) ) == 0 &&
			std::memcmp( got_post[d].data(), got_post[0].data(), post.size() * sizeof( float ) ) == 0 &&
			std::memcmp( got_mixed[d].data(), got_mixed[0].data(), got_mixed[d].size() * sizeof( half ) ) == 0;
	}
	const bool ok = wx < 1e-5 && wp < 1e-4 && wm < 4e-3 * mmax && same && alone;
	// FNV-1a over rank 0's streams, post and mixed (the inputs come from a fixed seed): equal hashes across builds = the same bits
	unsigned long long bits = 1469598103934665603ull;
	auto fnv = [&]( const void* p, size_t n ) { for ( size_t i = 0; i < n; ++i ) bits = ( bits ^ static_cast<const unsigned char*>( p )[i] ) * 1099511628211ull; };
	fnv( got_x[0].data(), got_x[0].size() * sizeof( float ) );
	fnv( got_post[0].data(), got_post[0].size() * sizeof( float ) );
	fnv( got_mixed[0].data(), got_mixed[0].size() * sizeof( half ) );
	std::printf( "  hidden %d rank %d rows %d: streams max rel %.2g, post max abs %.2g, mixed max abs %.2g (|ref| max %.3g), ranks %s, last row alone %s, bits %016llx  %s\n",
		hidden, rank_total, rows, wx, wp, wm, mmax, same ? "bit-identical" : "DIFFER", alone ? "same" : "DIFFERS", bits, ok ? "ok" : "FAIL" );
	return ok;
}


// Time per call, all four ranks at once: hc_site against the site it replaces (all_reduce_gated_norm, then GatedResidual::mix_prenormed)
void bench( engine::comm::CollectiveRing* rings, int hidden, int rank_total, int rows ) {
	const int flat = HC * hidden, iters = 400;
	using bh = engine::backend::half_t;
	double us[2] = {};
	for ( int mode = 0; mode < 2; ++mode ) {
		std::vector<std::thread> th;
		std::vector<double> t_rank( R );
		for ( int d = 0; d < R; ++d ) {
			th.emplace_back( [&, d]() {
				CUDA_CHECK( cudaSetDevice( d ) );
				cudaStream_t st;
				CUDA_CHECK( cudaStreamCreate( &st ) );
				half *dy, *dw, *ddown, *dinj, *dup, *dm;
				float *dx, *dp, *dscr;
				CUDA_CHECK( cudaMalloc( &dy, static_cast<size_t>( rows ) * hidden * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &dw, static_cast<size_t>( HC ) * hidden * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &ddown, static_cast<size_t>( rank_total ) * flat * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &dinj, static_cast<size_t>( HC ) * flat * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &dup, static_cast<size_t>( flat ) * rank_total * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &dm, static_cast<size_t>( rows ) * hidden * sizeof( half ) ) );
				CUDA_CHECK( cudaMalloc( &dx, static_cast<size_t>( rows ) * flat * sizeof( float ) ) );
				CUDA_CHECK( cudaMalloc( &dp, static_cast<size_t>( rows ) * HC * sizeof( float ) ) );
				const size_t scr = std::max( engine::comm::CollectiveRing::hc_site_scratch_floats( rows, hidden, rank_total ), static_cast<size_t>( rows ) * ( flat + rank_total + 64 ) );
				CUDA_CHECK( cudaMalloc( &dscr, scr * sizeof( float ) ) );
				CUDA_CHECK( cudaMemset( dy, 0, static_cast<size_t>( rows ) * hidden * sizeof( half ) ) );
				CUDA_CHECK( cudaMemset( dw, 0, static_cast<size_t>( HC ) * hidden * sizeof( half ) ) );
				CUDA_CHECK( cudaMemset( ddown, 0, static_cast<size_t>( rank_total ) * flat * sizeof( half ) ) );
				CUDA_CHECK( cudaMemset( dinj, 0, static_cast<size_t>( HC ) * flat * sizeof( half ) ) );
				CUDA_CHECK( cudaMemset( dup, 0, static_cast<size_t>( flat ) * rank_total * sizeof( half ) ) );
				CUDA_CHECK( cudaMemset( dx, 0, static_cast<size_t>( rows ) * flat * sizeof( float ) ) );
				CUDA_CHECK( cudaMemset( dp, 0, static_cast<size_t>( rows ) * HC * sizeof( float ) ) );
				pod::TensorView ty = pod::make_tensor_2d( dy, pod::DType::FP16, rows, hidden );
				auto once = [&]() {
					if ( mode == 0 ) {
						rings[d].hc_site( reinterpret_cast<bh*>( dy ), nullptr, nullptr, dx, dp, reinterpret_cast<bh*>( dw ), reinterpret_cast<bh*>( ddown ), reinterpret_cast<bh*>( dinj ),
							reinterpret_cast<bh*>( dup ), reinterpret_cast<bh*>( dm ), dscr, rows, hidden, rank_total, 1e-6f, st, g_prof[d] );
					}
					else {
						rings[d].all_reduce_gated_norm( ty, dx, dp, reinterpret_cast<bh*>( dw ), dscr, HC, 1e-6f, st );
						engine::modules::GatedResidual::mix_prenormed( reinterpret_cast<bh*>( ddown ), reinterpret_cast<bh*>( dup ), reinterpret_cast<bh*>( dinj ), reinterpret_cast<bh*>( dm ),
							dp, dscr, rows, hidden, HC, rank_total, st );
					}
				};
				for ( int i = 0; i < 50; ++i ) once();
				CUDA_CHECK( cudaStreamSynchronize( st ) );
				if ( mode == 0 ) {   // one profiled call on every rank, each into its own device buffer
					static std::atomic<int> ready{ 0 }, done{ 0 };
					static unsigned long long host[R][32];
					unsigned long long* pp;
					CUDA_CHECK( cudaMalloc( &pp, 32 * sizeof( unsigned long long ) ) );
					g_prof[d] = pp;
					++ready;
					while ( ready.load() < R ) {}
					once();
					CUDA_CHECK( cudaStreamSynchronize( st ) );
					CUDA_CHECK( cudaMemcpy( host[d], pp, 32 * sizeof( unsigned long long ), cudaMemcpyDeviceToHost ) );
					g_prof[d] = nullptr;
					(void) cudaFree( pp );
					++done;
					if ( d == 0 ) {
						while ( done.load() < R ) {}
						for ( int rr = 0; rr < R; ++rr ) {
							const unsigned long long* q = host[rr];
							std::printf( "    rank %d (us, block 0 | last):", rr );
							for ( int k = 1; k <= 10; ++k ) std::printf( " P%d %.1f|%.1f", k, ( q[k] - q[0] ) / 1e3, ( q[16 + k] - q[16] ) / 1e3 );
							std::printf( "\n" );
						}
						ready = 0;
						done = 0;
					}
					else {
						while ( done.load() != 0 ) {}
					}
				}
				CUDA_CHECK( cudaStreamSynchronize( st ) );
				const auto t0 = std::chrono::steady_clock::now();
				for ( int i = 0; i < iters; ++i ) once();
				CUDA_CHECK( cudaStreamSynchronize( st ) );
				t_rank[d] = std::chrono::duration<double, std::micro>( std::chrono::steady_clock::now() - t0 ).count() / iters;
				for ( void* p : { (void*) dy, (void*) dw, (void*) ddown, (void*) dinj, (void*) dup, (void*) dm, (void*) dx, (void*) dp, (void*) dscr } ) (void) cudaFree( p );
				(void) cudaStreamDestroy( st );
			} );
		}
		for ( auto& t : th ) t.join();
		for ( int d = 0; d < R; ++d ) us[mode] = std::max( us[mode], t_rank[d] );
	}
	std::printf( "  hidden %d rank %d rows %d: hc_site %.1f us, all_reduce_gated_norm + mix_prenormed %.1f us a site\n", hidden, rank_total, rows, us[0], us[1] );
}

} // namespace

int main( int argc, char** argv ) {
	int dev = 0;
	CUDA_CHECK( cudaGetDeviceCount( &dev ) );
	ENGINE_ASSERT( dev >= R, "test_hcx: needs 4 GPUs" );
	engine::comm::CollectiveRing rings[ENGINE_NUM_GPUS];
	void* staging[ENGINE_NUM_GPUS] = {};
	void* flags[ENGINE_NUM_GPUS] = {};
	engine::comm::init_4gpu_mesh( rings, staging, flags, engine::comm::kMeshStagingBytes );
	std::vector<Case> cases = { { 2048, 256 }, { 2560, 320 } };
	if ( argc >= 2 && std::strcmp( argv[1], "--bench" ) == 0 ) {
		for ( const Case& c : cases ) for ( int rows : { 1, 8, 16 } ) bench( rings, c.hidden, c.rank, rows );
		return 0;
	}
	if ( argc == 3 ) cases = { { std::atoi( argv[1] ), std::atoi( argv[2] ) } };
	std::mt19937 rng( 1234 );
	bool ok = true;
	for ( const Case& c : cases ) {
		for ( int rows : { 1, 2, 5, 8, 12, 16, 24, 32 } ) {
			if ( !rings[0].hc_site_fits( rows, c.hidden, c.rank ) ) {
				std::printf( "  hidden %d rank %d rows %d: outside hc_site (ranks %d)\n", c.hidden, c.rank, rows, rings[0].nranks );
				ok = false;
				continue;
			}
			ok = run_case( rings, c.hidden, c.rank, rows, rng ) && ok;
			ok = run_case( rings, c.hidden, c.rank, rows, rng ) && ok;   // twice: the barriers' and flags' state carries over between calls
		}
	}
	std::printf( "[%s] test_hcx\n", ok ? "PASS" : "FAIL" );
	return ok ? 0 : 1;
}
