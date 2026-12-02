// Tier 2 (checkpoint): one dsv41 training layer (engine/train/dsv41.h, Model) of a DeepSeek-V4.1-Flash EXL3 checkpoint against central
// differences of its own forward: random input streams and input pre, random tokens (the Engram lookups) and random picks of visible
// compressed entries, the loss sum( Rx * x_out ) + sum( Rp * pre_out ); the input gradients (streams and pre) on sampled entries and along
// themselves, the scale gradients of sampled channels (the routing held at the unperturbed input's selection) of the layer's attention,
// shared expert and strongest routed experts, and its norm weights' gradients. Then the backward after a kept forward against the
// recomputing one, and the tensor-core products against the FP32 ones.
//   TRAIN_MODEL_DIR=<EXL3 DeepSeek-V4.1-Flash checkpoint> test_train_dsv41_layer [layer ...]
//   (default: 0, window only; 1, Engram; 2, kv and index source of ratio 2; 3, reading layer 2's entries. Layers 0 .. the largest are loaded,
//   a layer's kv source run forward first so that its entries exist)
#include "engine/config.h"
#include "engine/train/dsv41.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ds = engine::train::dsv41;
int fails = 0;

void check( bool ok, const char* line ) {
	std::printf( "  %-100s %s\n", line, ok ? "OK" : "FAIL" );
	fails += !ok;
}

std::vector<float> down( const float* d, size_t n ) {
	std::vector<float> h( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( h.data(), d, n * sizeof( float ), cudaMemcpyDeviceToHost ) );
	return h;
}

float get( const float* d, size_t i ) {
	float v = 0.0f;
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( &v, d + i, sizeof( float ), cudaMemcpyDeviceToHost ) );
	return v;
}

void set( float* d, size_t i, float v ) {
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( d + i, &v, sizeof( float ), cudaMemcpyHostToDevice ) );
	// a copy from pageable memory may return before its DMA lands, and the model's stream does not wait for the default stream
	CUDA_CHECK( cudaDeviceSynchronize() );
}

double rel( const std::vector<float>& a, const std::vector<float>& b ) {
	double d = 0.0, n = 0.0;
	for ( size_t i = 0; i < b.size(); ++i ) {
		d += ( a[i] - b[i] ) * ( a[i] - b[i] );
		n += static_cast<double>( b[i] ) * b[i];
	}
	return std::sqrt( d / ( n + 1e-30 ) );
}

} // namespace

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	const char* dir = std::getenv( "TRAIN_MODEL_DIR" );
	if ( !dir ) {
		std::printf( "[-] TRAIN_MODEL_DIR not set\n" );
		return 2;
	}
	std::vector<int> layers;
	for ( int i = 1; i < argc; ++i ) layers.push_back( std::atoi( argv[i] ) );
	if ( layers.empty() ) layers = { 0, 1, 2, 3 };
	CUDA_CHECK( cudaSetDevice( 0 ) );
	std::mt19937 rng( 99 );
	std::normal_distribution<float> nd( 0.0f, 1.0f );
	const int T = 320;   // past the 128-row window
	ds::Model m;
	if ( !m.load( dir, 0, *std::max_element( layers.begin(), layers.end() ) + 1, 0, T ) ) {
		std::printf( "[-] cannot load the layers of %s\n", dir );
		return 1;
	}
	// the central differences in FP32 products (FP16 rounding makes the forward step-like at the perturbations' scale)
	m.set_fp16( false );
	const ds::Config& c = m.config();
	const size_t flat = static_cast<size_t>( c.hc ) * c.hidden, nx = T * flat, np = static_cast<size_t>( T ) * c.hc;
	// random tokens and picks: per index source and row a random three quarters of its visible entries (at most index_topk)
	{
		std::vector<int> ids( T );
		for ( int& v : ids ) v = std::uniform_int_distribution<int>( 0, c.vocab - 1 )( rng );
		m.set_tokens( ids.data(), T );
		const size_t K = static_cast<size_t>( c.index_topk );
		std::vector<int> sel( c.index_sources.size() * T * K, -1 );
		for ( size_t s = 0; s < c.index_sources.size(); ++s ) {
			const int ratio = c.ratio( c.index_sources[s] );
			for ( int p = 0; p < T; ++p ) {
				std::vector<int> vis;
				for ( int j = 0; j < ( p + 1 ) / ratio; ++j ) if ( std::uniform_int_distribution<int>( 0, 3 )( rng ) > 0 ) vis.push_back( j );
				std::shuffle( vis.begin(), vis.end(), rng );
				for ( size_t j = 0; j < std::min( vis.size(), K ); ++j ) sel[( s * T + p ) * K + j] = vis[j];
			}
		}
		m.set_selection( sel.data(), T );
	}
	const float xs = 0.02f;
	std::vector<float> hx( nx ), hp( np ), hr( nx ), hrp( np );
	for ( auto& v : hx ) v = xs * nd( rng );
	for ( auto& v : hp ) v = std::uniform_real_distribution<float>( 0.1f, 1.0f )( rng );
	for ( auto& v : hr ) v = nd( rng );
	for ( auto& v : hrp ) v = nd( rng );
	float *x, *pre, *y, *py, *R, *Rp, *dx, *dp;
	for ( float** p : { &x, &y, &R, &dx } ) CUDA_CHECK( cudaMalloc( p, nx * sizeof( float ) ) );
	for ( float** p : { &pre, &py, &Rp, &dp } ) CUDA_CHECK( cudaMalloc( p, np * sizeof( float ) ) );
	CUDA_CHECK( cudaMemcpy( x, hx.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( pre, hp.data(), np * sizeof( float ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( R, hr.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaMemcpy( Rp, hrp.data(), np * sizeof( float ), cudaMemcpyHostToDevice ) );
	CUDA_CHECK( cudaDeviceSynchronize() );
	char line[240];
	for ( int L : layers ) {
		const float* pin = L == 0 ? nullptr : pre;
		std::printf( "(layer %d: ratio %d%s%s) %d rows\n", L, c.ratio( L ), c.kv_source( L ) == L ? ", kv source" : "", c.engram( L ) >= 0 ? ", Engram" : "", T );
		if ( c.kv_source( L ) >= 0 && c.kv_source( L ) != L ) m.forward( c.kv_source( L ), x, pre, y, py, T );   // the source's entries
		auto loss = [&]() {
			m.forward( L, x, pin, y, py, T );
			const std::vector<float> h = down( y, nx ), q = down( py, np );
			double s = 0.0;
			for ( size_t i = 0; i < nx; ++i ) s += static_cast<double>( hr[i] ) * h[i];
			for ( size_t i = 0; i < np; ++i ) s += static_cast<double>( hrp[i] ) * q[i];
			return s;
		};
		m.freeze_routing( false );
		loss();   // the routing of this input, then held for every perturbation
		m.freeze_routing( true );
		const std::vector<float> y32 = down( y, nx );
		// the backward after a kept forward (reusing its sublayer outputs), as the training runs it, against the recomputing one
		m.zero_grads();
		m.backward( L, x, pin, R, Rp, dx, L == 0 ? nullptr : dp, T );
		const std::vector<float> g_re = down( dx, nx );
		m.forward( L, x, pin, y, py, T, true );
		m.zero_grads();
		m.backward( L, x, pin, R, Rp, dx, L == 0 ? nullptr : dp, T );
		const std::vector<float> g = down( dx, nx ), gp = down( dp, np );
		std::snprintf( line, sizeof( line ), "input gradient after a kept forward against the recomputing backward: relative difference %.3g", rel( g, g_re ) );
		check( rel( g, g_re ) < 1e-5, line );
		// Input gradients on sampled entries: the streams, and the pre (past layer 0). The loss sums ~6.5M FP32 outputs and one entry moves
		// up to 128 rows of them, so its rounding floor is ~1e-3 and the per-entry differences' error falls as 1 / step (measured at steps
		// h / 4, h, 4 h): the steps are as large as the curvature allows, larger for an Engram layer's streams (its value vectors dwarf the
		// small random streams)
		const bool engram = c.engram( L ) >= 0;
		// on an Engram layer the ( row, stream ) blocks whose gradient norm is over 10x the median: the random streams put a few of the gate's
		// dots near 0, where gate( dot ) ~ sig( sqrt( dot ) ) is too curved for any step the loss's rounding allows. Both checks leave them out
		std::vector<char> out( nx / c.hidden, 0 );
		int dropped = 0;
		if ( engram ) {
			const size_t H = static_cast<size_t>( c.hidden ), nb = out.size();
			std::vector<double> bn( nb );
			for ( size_t b = 0; b < nb; ++b ) {
				double t = 0.0;
				for ( size_t k = 0; k < H; ++k ) t += static_cast<double>( g[b * H + k] ) * g[b * H + k];
				bn[b] = std::sqrt( t );
			}
			std::vector<double> sorted = bn;
			std::nth_element( sorted.begin(), sorted.begin() + nb / 2, sorted.end() );
			for ( size_t b = 0; b < nb; ++b ) if ( bn[b] > 10.0 * sorted[nb / 2] ) {
				out[b] = 1;
				++dropped;
			}
		}
		for ( int part = 0; part < ( L == 0 ? 1 : 2 ); ++part ) {
			const bool streams = part == 0;
			std::vector<float>& hv = streams ? hx : hp;
			const std::vector<float>& gv = streams ? g : gp;
			float* dv = streams ? x : pre;
			const float scale = streams ? xs : 0.5f;
			double worst = 0.0, gmax = 0.0;
			for ( int s = 0; s < 12; ++s ) {
				size_t i;
				do i = std::uniform_int_distribution<size_t>( 0, hv.size() - 1 )( rng );
				while ( out[streams ? i / c.hidden : i] );   // a pre entry ( row, stream ) is its block
				const float v0 = hv[i], h = ( streams && engram ? 2e-1f : 4e-2f ) * std::max( scale, std::fabs( v0 ) );
				set( dv, i, v0 + h );
				const double lp = loss();
				set( dv, i, v0 - h );
				const double lm = loss();
				set( dv, i, v0 );
				const double fd = ( lp - lm ) / ( 2 * h );
				worst = std::max( worst, std::fabs( fd - gv[i] ) );
				gmax = std::max( gmax, std::fabs( fd ) );
			}
			std::snprintf( line, sizeof( line ), "%s gradient, 12 entries: max error %.3g of max %.3g", streams ? "input streams'" : "input pre's", worst, gmax );
			check( worst <= 5e-2 * gmax + 1e-3, line );
		}
		// the streams' gradient along itself: the loss change along d against g . d, d = g but the left-out blocks
		{
			std::vector<float> d = g;
			for ( size_t b = 0; b < out.size(); ++b ) if ( out[b] ) std::fill( d.begin() + b * c.hidden, d.begin() + ( b + 1 ) * c.hidden, 0.0f );
			double dmx = 0.0, gd = 0.0;
			for ( size_t i = 0; i < nx; ++i ) {
				dmx = std::max( dmx, static_cast<double>( std::fabs( d[i] ) ) );
				gd += static_cast<double>( g[i] ) * d[i];
			}
			std::vector<float> xp( nx );
			auto along = [&]( double eps ) {
				auto at = [&]( double sgn ) {
					for ( size_t i = 0; i < nx; ++i ) xp[i] = static_cast<float>( hx[i] + sgn * eps * d[i] );
					CUDA_CHECK( cudaMemcpy( x, xp.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaDeviceSynchronize() );
					return loss();
				};
				return ( at( 1.0 ) - at( -1.0 ) ) / ( 2 * eps );
			};
			const double eps = 1e-2 * xs / dmx, dl = along( eps ), dl4 = along( eps / 4 );
			CUDA_CHECK( cudaMemcpy( x, hx.data(), nx * sizeof( float ), cudaMemcpyHostToDevice ) );
			CUDA_CHECK( cudaDeviceSynchronize() );
			if ( engram )
				std::snprintf( line, sizeof( line ), "streams' gradient along itself (%d of %zu blocks left out): differences %.6g (%.6g at a quarter), g.d %.6g",
					dropped, out.size(), dl, dl4, gd );
			else
				std::snprintf( line, sizeof( line ), "streams' gradient along itself: differences %.6g (%.6g at a quarter of the step), |g|^2 %.6g", dl, dl4, gd );
			check( std::fabs( dl4 - gd ) <= 1e-2 * gd, line );
		}
		// Scale gradients: the layer's tensors but the routed experts, of those per projection the one with the largest input-scale gradient
		const std::string mine = "layers." + std::to_string( L ) + ".";
		std::vector<ds::Tuned*> ts, pick;
		for ( ds::Tuned* t : m.tensors() ) if ( t->name.rfind( mine, 0 ) == 0 ) ts.push_back( t );
		for ( ds::Tuned* t : ts ) if ( t->name.find( ".experts." ) == std::string::npos || t->name.find( ".shared_experts." ) != std::string::npos ) pick.push_back( t );
		for ( const char* kind : { ".w1", ".w3", ".w2" } ) {
			std::vector<std::pair<double, ds::Tuned*>> ex;
			for ( ds::Tuned* t : ts ) {
				if ( t->name.find( ".experts." ) == std::string::npos || t->name.find( ".shared_experts." ) != std::string::npos || t->name.find( kind ) == std::string::npos )
					continue;
				double n2 = 0.0;
				for ( float v : down( t->gu, t->k ) ) n2 += v * v;
				ex.push_back( { n2, t } );
			}
			std::sort( ex.begin(), ex.end(), []( const auto& a, const auto& b ) { return a.first > b.first; } );
			if ( !ex.empty() ) pick.push_back( ex[0].second );
		}
		for ( ds::Tuned* t : pick ) {
			const std::vector<float> gu = down( t->gu, t->k ), gv = down( t->gv, t->n );
			double w = 0.0, gm = 0.0;
			for ( int s = 0; s < 4; ++s ) {
				const bool in = s < 2;
				const std::vector<float>& gg = in ? gu : gv;
				int ch = std::uniform_int_distribution<int>( 0, ( in ? t->k : t->n ) - 1 )( rng );
				if ( s % 2 == 0 ) ch = static_cast<int>( std::max_element( gg.begin(), gg.end(), []( float a, float b ) { return std::fabs( a ) < std::fabs( b ); } ) - gg.begin() );
				float* sc = in ? t->su : t->sv;
				const float s0 = get( sc, ch ), h = 1e-2f * std::max( 1e-3f, std::fabs( s0 ) );
				set( sc, ch, s0 + h );
				const double lp = loss();
				set( sc, ch, s0 - h );
				const double lm = loss();
				set( sc, ch, s0 );
				const double fd = ( lp - lm ) / ( 2 * h );
				w = std::max( w, std::fabs( fd - gg[ch] ) );
				gm = std::max( gm, std::fabs( fd ) );
			}
			std::snprintf( line, sizeof( line ), "%-60s scales: error %.3g of %.3g", t->name.c_str(), w, gm );
			check( w <= 3e-2 * gm + 1e-4, line );
		}
		// The layer's norm weights: the entry with the largest gradient and a random one each
		for ( ds::Dense* d : m.dense_tensors() ) {
			if ( d->name.rfind( mine, 0 ) != 0 ) continue;
			const std::vector<float> gd = down( d->g, d->n );
			double w = 0.0, gm = 0.0;
			for ( int s = 0; s < 2; ++s ) {
				int i = std::uniform_int_distribution<int>( 0, d->n - 1 )( rng );
				if ( s == 0 ) i = static_cast<int>( std::max_element( gd.begin(), gd.end(), []( float a, float b ) { return std::fabs( a ) < std::fabs( b ); } ) - gd.begin() );
				const float w0 = get( d->w, i ), h = 1e-2f * std::max( 1e-2f, std::fabs( w0 ) );
				set( d->w, i, w0 + h );
				const double lp = loss();
				set( d->w, i, w0 - h );
				const double lm = loss();
				set( d->w, i, w0 );
				const double fd = ( lp - lm ) / ( 2 * h );
				w = std::max( w, std::fabs( fd - gd[i] ) );
				gm = std::max( gm, std::fabs( fd ) );
			}
			std::snprintf( line, sizeof( line ), "%-60s weights: error %.3g of %.3g", d->name.c_str(), w, gm );
			check( w <= 3e-2 * gm + 1e-4, line );
		}
		// The tensor-core products against the FP32 ones
		{
			m.set_fp16( true );
			m.forward( L, x, pin, y, py, T );
			const std::vector<float> y16 = down( y, nx );
			m.set_fp16( false );
			std::vector<float> d16( nx ), d32( nx );
			for ( size_t i = 0; i < nx; ++i ) {
				d16[i] = y16[i] - hx[i];
				d32[i] = y32[i] - hx[i];
			}
			std::snprintf( line, sizeof( line ), "tensor-core products: the layer's change against the FP32 products' %.3g", rel( d16, d32 ) );
			check( rel( d16, d32 ) < 2e-2, line );
		}
	}
	for ( float* p : { x, pre, y, py, R, Rp, dx, dp } ) cudaFree( p );
	std::printf( "%s (%d failed)\n", fails ? "[-] FAIL" : "[+] PASS", fails );
	return fails ? 1 : 0;
}
