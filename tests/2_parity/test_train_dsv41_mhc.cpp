// Tier 2: the DeepSeek-V4.1-Flash mHC training operations (engine/train/dsv41_mhc.h) against double-precision host references: the site
// (pre / post / comb from X), the collapse with a given pre + RMSNorm, and a chained check of the lagged pre (site A's pre collapses the
// streams after A's post step, its gradient flowing back into A's backward). Each forward against the host forward, each backward (from random
// output gradients R) against central differences of the host loss sum( R * outputs ) on a sample of input entries. DeepSeek's eps (1e-20)
// and a larger set; small shapes; no checkpoint.
#include "engine/config.h"
#include "engine/train/dsv41_mhc.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace {

namespace q = engine::train::dsv41;
using Vec = std::vector<double>;
int fails = 0;
std::mt19937 rng( 4321 );

void check( bool ok, const char* line ) {
	std::printf( "  %-110s %s\n", line, ok ? "PASS" : "FAIL" );
	fails += !ok;
}

Vec randv( size_t n, double scale = 1.0, double mean = 0.0 ) {
	std::normal_distribution<double> d( mean, scale );
	Vec v( n );
	for ( auto& x : v ) x = d( rng );
	return v;
}

// v rounded to FP32 (inputs the device sees exactly)
Vec f32( Vec v ) {
	for ( auto& x : v ) x = static_cast<double>( static_cast<float>( x ) );
	return v;
}

float* up( const Vec& v ) {
	std::vector<float> f( v.begin(), v.end() );
	float* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( f.size(), 1 ) * sizeof( float ) ) );
	if ( !f.empty() ) CUDA_CHECK( cudaMemcpy( d, f.data(), f.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
	return d;
}

float* zeros( size_t n ) {
	float* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( n, 1 ) * sizeof( float ) ) );
	CUDA_CHECK( cudaMemset( d, 0, std::max<size_t>( n, 1 ) * sizeof( float ) ) );
	return d;
}

Vec down( const float* d, size_t n ) {
	std::vector<float> f( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( f.data(), d, n * sizeof( float ), cudaMemcpyDeviceToHost ) );
	return Vec( f.begin(), f.end() );
}

// What an accumulating backward added: the buffer now minus its start (as uploaded, in FP32)
Vec added( const float* d, const Vec& start ) {
	Vec v = down( d, start.size() );
	for ( size_t i = 0; i < v.size(); ++i ) v[i] -= static_cast<double>( static_cast<float>( start[i] ) );
	return v;
}

double dot( const Vec& a, const Vec& b ) {
	double s = 0.0;
	for ( size_t i = 0; i < a.size(); ++i ) s += a[i] * b[i];
	return s;
}

// Largest |a - b| relative to the largest |b|
double rel( const Vec& a, const Vec& b ) {
	double m = 0.0, d = 0.0;
	for ( size_t i = 0; i < b.size(); ++i ) {
		m = std::max( m, std::fabs( b[i] ) );
		d = std::max( d, std::fabs( a[i] - b[i] ) );
	}
	return d / ( m + 1e-12 );
}

// The gradient g of loss( x ) against central differences at up to 48 sampled entries
double fd_rel( const std::function<double( const Vec& )>& loss, Vec x, const Vec& g, double h = 1e-5 ) {
	std::vector<size_t> idx( x.size() );
	for ( size_t i = 0; i < idx.size(); ++i ) idx[i] = i;
	std::shuffle( idx.begin(), idx.end(), rng );
	if ( idx.size() > 48 ) idx.resize( 48 );
	double m = 0.0, d = 0.0;
	for ( size_t i : idx ) {
		const double x0 = x[i];
		x[i] = x0 + h;
		const double lp = loss( x );
		x[i] = x0 - h;
		const double lm = loss( x );
		x[i] = x0;
		const double fd = ( lp - lm ) / ( 2 * h );
		m = std::max( m, std::fabs( fd ) );
		d = std::max( d, std::fabs( fd - g[i] ) );
	}
	return d / ( m + 1e-12 );
}

double sig( double x ) { return 1.0 / ( 1.0 + std::exp( -x ) ); }

// The constants of a run: DeepSeek's (1e-20, 1e-6, 1e-20, 20) or a larger set
struct Eps {
	double rms, hc, norm;
	int iters;
	const char* name;
};

// A site's weights on the host
struct HSite {
	int H = 0;
	Vec fn, base, scale;
};

HSite make_site( int H ) {
	const int n = 4 * H;
	HSite s;
	s.H = H;
	s.fn = randv( static_cast<size_t>( 24 ) * n, 2.0 / std::sqrt( static_cast<double>( n ) ) );   // l ~ N( 0, 2 )
	s.base = randv( 24, 0.5 );
	s.scale = { 1.0 + 0.3 * randv( 1 )[0], 0.7 + 0.3 * randv( 1 )[0], 1.2 + 0.3 * randv( 1 )[0] };
	s.fn = f32( s.fn );
	s.base = f32( s.base );
	s.scale = f32( s.scale );
	return s;
}

// Host comb of one row from its 16 logits: the rows' softmax + eps, one column normalization, then iters - 1 x ( row, column )
void h_sinkhorn( const double* e, const Eps& E, double* v ) {
	for ( int g = 0; g < 4; ++g ) {
		double m = e[g * 4];
		for ( int k = 1; k < 4; ++k ) m = std::max( m, e[g * 4 + k] );
		double s = 0.0;
		for ( int k = 0; k < 4; ++k ) s += std::exp( e[g * 4 + k] - m );
		for ( int k = 0; k < 4; ++k ) v[g * 4 + k] = std::exp( e[g * 4 + k] - m ) / s + E.hc;
	}
	auto norm = [&]( bool col ) {
		for ( int a = 0; a < 4; ++a ) {
			double s = 0.0;
			for ( int b = 0; b < 4; ++b ) s += v[col ? b * 4 + a : a * 4 + b];
			for ( int b = 0; b < 4; ++b ) v[col ? b * 4 + a : a * 4 + b] /= s + E.hc;
		}
	};
	norm( true );
	for ( int it = 1; it < E.iters; ++it ) {
		norm( false );
		norm( true );
	}
}

// Host site: pre, post [rows, 4], comb [rows, 16] (model.py Block.hc_mixes + kernel.py hc_split_sinkhorn)
void h_site( const HSite& s, const Vec& X, int rows, const Eps& E, Vec& pre, Vec& post, Vec& comb ) {
	const int H = s.H, n = 4 * H;
	pre.assign( static_cast<size_t>( rows ) * 4, 0.0 );
	post.assign( static_cast<size_t>( rows ) * 4, 0.0 );
	comb.assign( static_cast<size_t>( rows ) * 16, 0.0 );
	for ( int r = 0; r < rows; ++r ) {
		const double* x = X.data() + static_cast<size_t>( r ) * n;
		double ss = 0.0;
		for ( int i = 0; i < n; ++i ) ss += x[i] * x[i];
		const double rmr = 1.0 / std::sqrt( ss / n + E.rms );
		double l[24];
		for ( int j = 0; j < 24; ++j ) {
			double m = 0.0;
			for ( int i = 0; i < n; ++i ) m += s.fn[static_cast<size_t>( j ) * n + i] * x[i];
			l[j] = m * rmr;
		}
		for ( int h = 0; h < 4; ++h ) {
			pre[static_cast<size_t>( r ) * 4 + h] = sig( l[h] * s.scale[0] + s.base[h] ) + E.hc;
			post[static_cast<size_t>( r ) * 4 + h] = 2.0 * sig( l[4 + h] * s.scale[1] + s.base[4 + h] );
		}
		double e[16];
		for ( int i = 0; i < 16; ++i ) e[i] = l[8 + i] * s.scale[2] + s.base[8 + i];
		h_sinkhorn( e, E, comb.data() + static_cast<size_t>( r ) * 16 );
	}
}

// Host collapse a = RMSNorm( sum_h pre_h X_h, w, eps ) (model.py Block.hc_pre + RMSNorm)
Vec h_collapse( const Vec& X, const Vec& pre, const Vec& w, int rows, int H, double eps ) {
	Vec a( static_cast<size_t>( rows ) * H ), u( H );
	for ( int r = 0; r < rows; ++r ) {
		double q2 = 0.0;
		for ( int d = 0; d < H; ++d ) {
			u[d] = 0.0;
			for ( int h = 0; h < 4; ++h ) u[d] += pre[static_cast<size_t>( r ) * 4 + h] * X[( static_cast<size_t>( r ) * 4 + h ) * H + d];
			q2 += u[d] * u[d];
		}
		const double inv = 1.0 / std::sqrt( q2 / H + eps );
		for ( int d = 0; d < H; ++d ) a[static_cast<size_t>( r ) * H + d] = u[d] * inv * w[d];
	}
	return a;
}

// Host post step (model.py Block.hc_post)
Vec h_post( const Vec& Xo, const Vec& post, const Vec& comb, const Vec& y, int rows, int H ) {
	Vec o( Xo.size() );
	for ( int r = 0; r < rows; ++r ) for ( int h = 0; h < 4; ++h ) for ( int d = 0; d < H; ++d ) {
		double v = post[static_cast<size_t>( r ) * 4 + h] * y[static_cast<size_t>( r ) * H + d];
		for ( int g = 0; g < 4; ++g ) v += comb[static_cast<size_t>( r ) * 16 + g * 4 + h] * Xo[( static_cast<size_t>( r ) * 4 + g ) * H + d];
		o[( static_cast<size_t>( r ) * 4 + h ) * H + d] = v;
	}
	return o;
}

q::MhcSite dev_site( int H, const Eps& E, float* fn, float* base, float* scale ) {
	q::MhcSite ds;
	ds.hidden = H;
	ds.fn = fn;
	ds.base = base;
	ds.scale = scale;
	ds.iters = E.iters;
	ds.rms_eps = static_cast<float>( E.rms );
	ds.hc_eps = static_cast<float>( E.hc );
	return ds;
}

// ---- site ----

void test_site( int rows, int H, const Eps& E ) {
	const int n = 4 * H;
	const HSite s = make_site( H );
	const Vec X = f32( randv( static_cast<size_t>( rows ) * n ) );
	const Vec Rp = randv( static_cast<size_t>( rows ) * 4 ), Rq = randv( static_cast<size_t>( rows ) * 4 ), Rc = randv( static_cast<size_t>( rows ) * 16 );
	// the accumulating buffers start from random values
	const Vec D0 = randv( X.size() ), G0fn = randv( s.fn.size() ), G0b = randv( 24 ), G0s = randv( 3 );
	engine::train::Blas blas( nullptr );
	float *d_fn = up( s.fn ), *d_base = up( s.base ), *d_scale = up( s.scale ), *d_X = up( X );
	float *d_gfn = up( G0fn ), *d_gb = up( G0b ), *d_gs = up( G0s );
	q::MhcSite ds = dev_site( H, E, d_fn, d_base, d_scale );
	ds.gfn = d_gfn;
	ds.gbase = d_gb;
	ds.gscale = d_gs;
	float* d_cache = zeros( static_cast<size_t>( rows ) * q::kMhcSiteCacheFloats );
	const q::MhcSiteCache c = q::mhc_site_cache( d_cache, rows );
	float *d_pre = zeros( static_cast<size_t>( rows ) * 4 ), *d_post = zeros( static_cast<size_t>( rows ) * 4 ), *d_comb = zeros( static_cast<size_t>( rows ) * 16 );
	float *d_Rp = up( Rp ), *d_Rq = up( Rq ), *d_Rc = up( Rc ), *d_dX = up( D0 ), *d_scr = zeros( q::mhc_site_scratch_floats( ds, rows ) );
	q::mhc_site_forward( blas, ds, d_X, rows, c, d_pre, d_post, d_comb );
	q::mhc_site_backward( blas, ds, d_X, rows, c, d_Rp, d_Rq, d_Rc, d_dX, d_scr );
	Vec ph, qh, ch;
	h_site( s, X, rows, E, ph, qh, ch );
	const double ep = rel( down( d_pre, ph.size() ), ph ), eq = rel( down( d_post, qh.size() ), qh ), ec = rel( down( d_comb, ch.size() ), ch );
	char line[220];
	std::snprintf( line, sizeof( line ), "site rows %d, hidden %d, %s: forward pre %.2e, post %.2e, comb %.2e", rows, H, E.name, ep, eq, ec );
	check( ep < 1e-5 && eq < 1e-5 && ec < 1e-5, line );
	auto loss = [&]( const HSite& t, const Vec& XX, bool wp, bool wq, bool wc ) {
		Vec p, pq, cb;
		h_site( t, XX, rows, E, p, pq, cb );
		return ( wp ? dot( Rp, p ) : 0.0 ) + ( wq ? dot( Rq, pq ) : 0.0 ) + ( wc ? dot( Rc, cb ) : 0.0 );
	};
	const double ex = fd_rel( [&]( const Vec& v ) { return loss( s, v, true, true, true ); }, X, added( d_dX, D0 ) );
	const double efn = fd_rel( [&]( const Vec& v ) { HSite t = s; t.fn = v; return loss( t, X, true, true, true ); }, s.fn, added( d_gfn, G0fn ) );
	const double eb = fd_rel( [&]( const Vec& v ) { HSite t = s; t.base = v; return loss( t, X, true, true, true ); }, s.base, added( d_gb, G0b ) );
	const double es = fd_rel( [&]( const Vec& v ) { HSite t = s; t.scale = v; return loss( t, X, true, true, true ); }, s.scale, added( d_gs, G0s ) );
	std::snprintf( line, sizeof( line ), "  backward dX %.2e, gfn %.2e, gbase %.2e, gscale %.2e", ex, efn, eb, es );
	check( ex < 1e-3 && efn < 1e-3 && eb < 1e-3 && es < 1e-3, line );
	// one of the three at a time (the others null) and no site gradients wanted
	q::MhcSite dn = ds;
	dn.gfn = dn.gbase = dn.gscale = nullptr;
	double e1[3];
	for ( int k = 0; k < 3; ++k ) {
		CUDA_CHECK( cudaMemset( d_dX, 0, X.size() * sizeof( float ) ) );
		q::mhc_site_backward( blas, dn, d_X, rows, c, k == 0 ? d_Rp : nullptr, k == 1 ? d_Rq : nullptr, k == 2 ? d_Rc : nullptr, d_dX, d_scr );
		e1[k] = fd_rel( [&]( const Vec& v ) { return loss( s, v, k == 0, k == 1, k == 2 ); }, X, down( d_dX, X.size() ) );
	}
	std::snprintf( line, sizeof( line ), "  backward dX from pre alone %.2e, post alone %.2e, comb alone %.2e", e1[0], e1[1], e1[2] );
	check( e1[0] < 1e-3 && e1[1] < 1e-3 && e1[2] < 1e-3, line );
	for ( float* p : { d_fn, d_base, d_scale, d_X, d_gfn, d_gb, d_gs, d_cache, d_pre, d_post, d_comb, d_Rp, d_Rq, d_Rc, d_dX, d_scr } ) cudaFree( p );
}

// ---- collapse ----

void test_collapse( int rows, int H, const Eps& E, bool identity ) {
	const size_t ns = static_cast<size_t>( rows ) * 4 * H;
	const Vec X = f32( randv( ns ) ), w = f32( randv( H, 0.3, 1.0 ) );
	Vec pre = randv( static_cast<size_t>( rows ) * 4 );
	for ( size_t i = 0; i < pre.size(); ++i ) pre[i] = identity ? ( i % 4 == 0 ? 1.0 : 0.0 ) : sig( pre[i] ) + E.hc;
	pre = f32( pre );
	const Vec R = randv( static_cast<size_t>( rows ) * H ), D0 = randv( ns ), G0w = randv( H );
	float *d_X = up( X ), *d_w = up( w ), *d_pre = up( pre ), *d_R = up( R ), *d_dX = up( D0 ), *d_gw = up( G0w );
	float *d_inv = zeros( rows ), *d_a = zeros( R.size() ), *d_dpre = up( randv( pre.size() ) );   // dpre overwritten
	q::mhc_collapse_forward( d_X, d_pre, d_w, rows, H, static_cast<float>( E.norm ), d_inv, d_a, nullptr );
	q::mhc_collapse_backward( d_X, d_pre, d_w, d_inv, d_R, rows, H, d_dX, d_dpre, d_gw, nullptr );
	const double ef = rel( down( d_a, R.size() ), h_collapse( X, pre, w, rows, H, E.norm ) );
	const double ex = fd_rel( [&]( const Vec& v ) { return dot( R, h_collapse( v, pre, w, rows, H, E.norm ) ); }, X, added( d_dX, D0 ) );
	const double ep = fd_rel( [&]( const Vec& v ) { return dot( R, h_collapse( X, v, w, rows, H, E.norm ) ); }, pre, down( d_dpre, pre.size() ) );
	const double ew = fd_rel( [&]( const Vec& v ) { return dot( R, h_collapse( X, pre, v, rows, H, E.norm ) ); }, w, added( d_gw, G0w ) );
	char line[220];
	std::snprintf( line, sizeof( line ), "collapse rows %d, hidden %d, %s%s: forward %.2e, dX %.2e, dpre %.2e, gnorm %.2e", rows, H, E.name,
		identity ? ", identity pre" : "", ef, ex, ep, ew );
	check( ef < 1e-5 && ex < 1e-3 && ep < 1e-3 && ew < 1e-3, line );
	// dpre and gnorm not wanted
	CUDA_CHECK( cudaMemset( d_dX, 0, ns * sizeof( float ) ) );
	q::mhc_collapse_backward( d_X, d_pre, d_w, d_inv, d_R, rows, H, d_dX, nullptr, nullptr, nullptr );
	const double ex2 = fd_rel( [&]( const Vec& v ) { return dot( R, h_collapse( v, pre, w, rows, H, E.norm ) ); }, X, down( d_dX, ns ) );
	std::snprintf( line, sizeof( line ), "  dpre, gnorm null: dX %.2e", ex2 );
	check( ex2 < 1e-3, line );
	for ( float* p : { d_X, d_w, d_pre, d_R, d_dX, d_gw, d_inv, d_a, d_dpre } ) cudaFree( p );
}

// ---- chained lagged pre ----

// X0 -> site A ( pre_A, post_A, comb_A ); a0 = collapse( X0, pre_prev, w0 ); y = c a0 (a stand-in sublayer); X1 = post step( X0, post_A,
// comb_A, y ); site B ( pre_B, post_B, comb_B ) from X1; a1 = collapse( X1, pre_A, w1 ); loss = R1 . a1 + Rp . pre_B + Rq . post_B + Rc . comb_B.
// dX0 by the backward chain: collapse 1 (dpre_A), site B, the post step (dpost_A, dcomb_A, dy), the sublayer, collapse 0, site A
void test_chain( int rows, int H, const Eps& E ) {
	const size_t ns = static_cast<size_t>( rows ) * 4 * H, nr = static_cast<size_t>( rows ) * H;
	const HSite sA = make_site( H ), sB = make_site( H );
	const Vec X0 = f32( randv( ns ) ), w0 = f32( randv( H, 0.3, 1.0 ) ), w1 = f32( randv( H, 0.3, 1.0 ) ), cy = f32( randv( nr ) );
	Vec pp = randv( static_cast<size_t>( rows ) * 4 );
	for ( auto& x : pp ) x = sig( x ) + E.hc;
	pp = f32( pp );
	const Vec R1 = randv( nr ), Rp = randv( static_cast<size_t>( rows ) * 4 ), Rq = randv( static_cast<size_t>( rows ) * 4 ), Rc = randv( static_cast<size_t>( rows ) * 16 );
	auto host_loss = [&]( const Vec& X ) {
		Vec pA, qA, cA, pB, qB, cB;
		h_site( sA, X, rows, E, pA, qA, cA );
		Vec y = h_collapse( X, pp, w0, rows, H, E.norm );
		for ( size_t i = 0; i < nr; ++i ) y[i] *= cy[i];
		const Vec X1 = h_post( X, qA, cA, y, rows, H );
		h_site( sB, X1, rows, E, pB, qB, cB );
		const Vec a1 = h_collapse( X1, pA, w1, rows, H, E.norm );
		return dot( R1, a1 ) + dot( Rp, pB ) + dot( Rq, qB ) + dot( Rc, cB );
	};
	engine::train::Blas blas( nullptr );
	float *d_fnA = up( sA.fn ), *d_bA = up( sA.base ), *d_sA = up( sA.scale ), *d_fnB = up( sB.fn ), *d_bB = up( sB.base ), *d_sB = up( sB.scale );
	const q::MhcSite A = dev_site( H, E, d_fnA, d_bA, d_sA ), B = dev_site( H, E, d_fnB, d_bB, d_sB );
	float *d_X0 = up( X0 ), *d_w0 = up( w0 ), *d_w1 = up( w1 ), *d_pp = up( pp ), *d_X1 = zeros( ns ), *d_y = zeros( nr ), *d_a1 = zeros( nr );
	float *d_cA = zeros( static_cast<size_t>( rows ) * q::kMhcSiteCacheFloats ), *d_cB = zeros( static_cast<size_t>( rows ) * q::kMhcSiteCacheFloats );
	const q::MhcSiteCache cA = q::mhc_site_cache( d_cA, rows ), cB = q::mhc_site_cache( d_cB, rows );
	float *d_pA = zeros( rows * 4 ), *d_qA = zeros( rows * 4 ), *d_kA = zeros( rows * 16 ), *d_pB = zeros( rows * 4 ), *d_qB = zeros( rows * 4 ),
		*d_kB = zeros( rows * 16 ), *d_inv0 = zeros( rows ), *d_inv1 = zeros( rows );
	// forward
	q::mhc_site_forward( blas, A, d_X0, rows, cA, d_pA, d_qA, d_kA );
	q::mhc_collapse_forward( d_X0, d_pp, d_w0, rows, H, static_cast<float>( E.norm ), d_inv0, d_y, nullptr );   // a0, scaled on the host below
	Vec y = down( d_y, nr );
	for ( size_t i = 0; i < nr; ++i ) y[i] *= cy[i];
	float* d_ys = up( y );
	engine::train::glm5_next::mhc_post_forward( d_X0, d_qA, d_kA, d_ys, rows, H, d_X1, nullptr );
	q::mhc_site_forward( blas, B, d_X1, rows, cB, d_pB, d_qB, d_kB );
	q::mhc_collapse_forward( d_X1, d_pA, d_w1, rows, H, static_cast<float>( E.norm ), d_inv1, d_a1, nullptr );
	// backward
	float *d_R1 = up( R1 ), *d_Rp = up( Rp ), *d_Rq = up( Rq ), *d_Rc = up( Rc ), *d_dX1 = zeros( ns ), *d_dX0 = zeros( ns ), *d_dpA = zeros( rows * 4 );
	float *d_dy = zeros( nr ), *d_dqA = zeros( rows * 4 ), *d_dkA = zeros( rows * 16 ), *d_scr = zeros( q::mhc_site_scratch_floats( A, rows ) );
	q::mhc_collapse_backward( d_X1, d_pA, d_w1, d_inv1, d_R1, rows, H, d_dX1, d_dpA, nullptr, nullptr );
	q::mhc_site_backward( blas, B, d_X1, rows, cB, d_Rp, d_Rq, d_Rc, d_dX1, d_scr );
	engine::train::glm5_next::mhc_post_backward( d_X0, d_qA, d_kA, d_ys, d_dX1, rows, H, d_dX0, d_dy, d_dqA, d_dkA, nullptr );
	Vec da0 = down( d_dy, nr );
	for ( size_t i = 0; i < nr; ++i ) da0[i] *= cy[i];
	float* d_da0 = up( da0 );
	q::mhc_collapse_backward( d_X0, d_pp, d_w0, d_inv0, d_da0, rows, H, d_dX0, nullptr, nullptr, nullptr );
	q::mhc_site_backward( blas, A, d_X0, rows, cA, d_dpA, d_dqA, d_dkA, d_dX0, d_scr );
	const Vec dX0 = down( d_dX0, ns );
	const double ex = fd_rel( host_loss, X0, dX0 );
	// the lagged path alone matters: without dpre_A the gradient is off
	CUDA_CHECK( cudaMemset( d_dpA, 0, rows * 4 * sizeof( float ) ) );
	CUDA_CHECK( cudaMemset( d_dX0, 0, ns * sizeof( float ) ) );
	engine::train::glm5_next::mhc_post_backward( d_X0, d_qA, d_kA, d_ys, d_dX1, rows, H, d_dX0, d_dy, d_dqA, d_dkA, nullptr );
	q::mhc_collapse_backward( d_X0, d_pp, d_w0, d_inv0, d_da0, rows, H, d_dX0, nullptr, nullptr, nullptr );
	q::mhc_site_backward( blas, A, d_X0, rows, cA, nullptr, d_dqA, d_dkA, d_dX0, d_scr );
	Vec diff = down( d_dX0, ns );
	for ( size_t i = 0; i < ns; ++i ) diff[i] = dX0[i] - diff[i];
	const double lag = rel( diff, dX0 );
	char line[220];
	std::snprintf( line, sizeof( line ), "chain rows %d, hidden %d, %s: dX0 %.2e (the lagged dpre_A's share of dX0: %.2e)", rows, H, E.name, ex, lag );
	check( ex < 1e-3 && lag > 1e-3, line );
	for ( float* p : { d_fnA, d_bA, d_sA, d_fnB, d_bB, d_sB, d_X0, d_w0, d_w1, d_pp, d_X1, d_y, d_a1, d_cA, d_cB, d_pA, d_qA, d_kA, d_pB, d_qB, d_kB, d_inv0,
		d_inv1, d_ys, d_R1, d_Rp, d_Rq, d_Rc, d_dX1, d_dX0, d_dpA, d_dy, d_dqA, d_dkA, d_scr, d_da0 } )
		cudaFree( p );
}

} // namespace

int main() {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	CUDA_CHECK( cudaSetDevice( 0 ) );
	const Eps ds = { 1e-20, 1e-6, 1e-20, 20, "eps 1e-20" }, big = { 1e-2, 1e-3, 1e-1, 7, "eps 1e-2/1e-3/1e-1, 7 rounds" };
	std::printf( "(a) mHC site (mix, gates, Sinkhorn comb): forward, backward into X, fn, base, scale\n" );
	test_site( 5, 64, ds );
	test_site( 3, 256, ds );
	test_site( 4, 128, big );
	test_site( 160, 24, ds );
	std::printf( "(b) collapse with a given pre + RMSNorm: forward, backward into X, pre, norm_w\n" );
	test_collapse( 5, 64, ds, false );
	test_collapse( 3, 256, ds, true );
	test_collapse( 4, 128, big, false );
	test_collapse( 200, 32, ds, false );
	std::printf( "(c) chained lagged pre: site A's pre collapses the streams after A's post step\n" );
	test_chain( 4, 64, ds );
	test_chain( 3, 256, ds );
	test_chain( 5, 128, big );
	std::printf( "[%c] test_train_dsv41_mhc: %d failure(s)\n", fails ? '-' : '+', fails );
	return fails ? 1 : 0;
}
