// Tier 2: DeepSeek-V4.1-Flash's small training operations (engine/train/dsv41_misc.h) against double-precision host references: each forward
// against the host forward, each backward (from a random output gradient R) against the host's analytic gradient and central differences of
// the host loss sum( R * output ), the routing selection held fixed. Small shapes; no checkpoint.
#include "engine/config.h"
#include "engine/train/dsv41_misc.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace ds = engine::train::dsv41;
using Vec = std::vector<double>;
int fails = 0;
std::mt19937 rng( 1234 );

constexpr int kHc = 4;
constexpr double kEps = 1e-20, kClamp = 1e-6, kLimit = 10.0;

void check( bool ok, const char* line ) {
	std::printf( "  %-118s %s\n", line, ok ? "PASS" : "FAIL" );
	fails += !ok;
}

// Normal values rounded to FP32, so that the host and the device see the same inputs
Vec randv( size_t n, double scale = 1.0 ) {
	std::normal_distribution<double> d( 0.0, scale );
	Vec v( n );
	for ( auto& x : v ) x = static_cast<float>( d( rng ) );
	return v;
}

Vec uniformv( size_t n, double lo, double hi ) {
	std::uniform_real_distribution<double> d( lo, hi );
	Vec v( n );
	for ( auto& x : v ) x = static_cast<float>( d( rng ) );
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

int* up_ints( const std::vector<int>& v ) {
	int* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( v.size(), 1 ) * sizeof( int ) ) );
	if ( !v.empty() ) CUDA_CHECK( cudaMemcpy( d, v.data(), v.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
	return d;
}

uint8_t* up_bytes( const std::vector<uint8_t>& v ) {
	uint8_t* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( v.size(), 1 ) ) );
	if ( !v.empty() ) CUDA_CHECK( cudaMemcpy( d, v.data(), v.size(), cudaMemcpyHostToDevice ) );
	return d;
}

Vec down( const float* d, size_t n ) {
	std::vector<float> f( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( f.data(), d, n * sizeof( float ), cudaMemcpyDeviceToHost ) );
	return Vec( f.begin(), f.end() );
}

std::vector<int> down_ints( const int* d, size_t n ) {
	std::vector<int> v( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( v.data(), d, n * sizeof( int ), cudaMemcpyDeviceToHost ) );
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
	return d / ( m + 1e-300 );
}

// The gradient g of loss( x ) against central differences at the entries idx
double fd_rel_at( const std::function<double( const Vec& )>& loss, Vec x, const Vec& g, const std::vector<size_t>& idx, double h = 1e-5 ) {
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
	return d / ( m + 1e-300 );
}

std::vector<size_t> sample_of( std::vector<size_t> idx, size_t n ) {
	std::shuffle( idx.begin(), idx.end(), rng );
	if ( idx.size() > n ) idx.resize( n );
	return idx;
}

// ... at up to 48 sampled entries
double fd_rel( const std::function<double( const Vec& )>& loss, const Vec& x, const Vec& g, double h = 1e-5 ) {
	std::vector<size_t> idx( x.size() );
	std::iota( idx.begin(), idx.end(), size_t( 0 ) );
	return fd_rel_at( loss, x, g, sample_of( idx, 48 ), h );
}

// Up to n entries of each list, shuffled
std::vector<size_t> sample( std::vector<std::vector<size_t>> lists, size_t n ) {
	std::vector<size_t> out;
	for ( auto& l : lists ) {
		l = sample_of( l, n );
		out.insert( out.end(), l.begin(), l.end() );
	}
	return out;
}

double sig( double x ) { return 1.0 / ( 1.0 + std::exp( -x ) ); }
double silu( double x ) { return x * sig( x ); }

// ---- Engram gate ----
struct Engram {
	int rows, H;
	Vec key, value, w;
	std::vector<uint8_t> skip;
};

// The per ( row, stream ) dot of the host
double h_engram_dot( const Engram& e, const Vec& X, int r, int h ) {
	const size_t off = ( static_cast<size_t>( r ) * kHc + h ) * e.H;
	double sx = 0.0, sk = 0.0, p = 0.0;
	for ( int d = 0; d < e.H; ++d ) {
		sx += X[off + d] * X[off + d];
		sk += e.key[off + d] * e.key[off + d];
		p += X[off + d] * e.w[static_cast<size_t>( h ) * e.H + d] * e.key[off + d];
	}
	const double rstd = 1.0 / std::sqrt( sx / e.H + kEps ) / std::sqrt( sk / e.H + kEps );
	return p * rstd / std::sqrt( static_cast<double>( e.H ) );
}

double h_engram_gate( const Engram& e, const Vec& X, int r, int h ) {
	if ( !e.skip.empty() && e.skip[r] ) return 0.0;
	const double dt = h_engram_dot( e, X, r, h );
	return sig( std::copysign( std::sqrt( std::max( std::fabs( dt ), kClamp ) ), dt ) );
}

// gate_only: gate value without X (the part of the output the backward's gate term differentiates)
Vec h_engram( const Engram& e, const Vec& X, bool gate_only = false ) {
	Vec Y( X.size() );
	for ( int r = 0; r < e.rows; ++r )
		for ( int h = 0; h < kHc; ++h ) {
			const double g = h_engram_gate( e, X, r, h );
			const size_t off = ( static_cast<size_t>( r ) * kHc + h ) * e.H;
			for ( int d = 0; d < e.H; ++d ) Y[off + d] = ( gate_only ? 0.0 : X[off + d] ) + g * e.value[static_cast<size_t>( r ) * e.H + d];
		}
	return Y;
}

// The host's analytic gate part of dX (dX - dY)
Vec h_engram_grad_gate( const Engram& e, const Vec& X, const Vec& dY ) {
	Vec dX( X.size(), 0.0 );
	const int H = e.H;
	for ( int r = 0; r < e.rows; ++r )
		for ( int h = 0; h < kHc; ++h ) {
			if ( !e.skip.empty() && e.skip[r] ) continue;
			const size_t off = ( static_cast<size_t>( r ) * kHc + h ) * H;
			double sx = 0.0, sk = 0.0, p = 0.0, dg = 0.0;
			for ( int d = 0; d < H; ++d ) {
				sx += X[off + d] * X[off + d];
				sk += e.key[off + d] * e.key[off + d];
				p += X[off + d] * e.w[static_cast<size_t>( h ) * H + d] * e.key[off + d];
				dg += dY[off + d] * e.value[static_cast<size_t>( r ) * H + d];
			}
			const double a = sx / H + kEps, c = 1.0 / std::sqrt( a ) / std::sqrt( sk / H + kEps ) / std::sqrt( static_cast<double>( H ) );
			const double dt = p * c, ad = std::fabs( dt );
			const double g = sig( std::copysign( std::sqrt( std::max( ad, kClamp ) ), dt ) );
			const double ddot = ad >= kClamp ? dg * g * ( 1.0 - g ) / ( 2.0 * std::sqrt( ad ) ) : 0.0;
			for ( int d = 0; d < H; ++d ) dX[off + d] = ddot * c * ( e.w[static_cast<size_t>( h ) * H + d] * e.key[off + d] - p * X[off + d] / ( H * a ) );
		}
	return dX;
}

// Runs the forward (out of place and in place) and the backward; checks against the host. fd_skip: entries left out of the central differences
// (a perturbation would cross dot's sign there)
void engram_case( const char* name, const Engram& e, const Vec& X, const std::vector<size_t>& fd_skip = {} ) {
	char line[240];
	const size_t n = X.size();
	float *d_X = up( X ), *d_X2 = up( X ), *d_k = up( e.key ), *d_v = up( e.value ), *d_w = up( e.w ), *d_Y = zeros( n );
	float *d_dot = zeros( static_cast<size_t>( e.rows ) * kHc ), *d_gate = zeros( static_cast<size_t>( e.rows ) * kHc );
	uint8_t* d_skip = e.skip.empty() ? nullptr : up_bytes( e.skip );
	const Vec R = randv( n );
	float *d_R = up( R ), *d_dX = zeros( n ), *d_dR = up( R );
	const float eps = static_cast<float>( kEps ), clamp = static_cast<float>( kClamp );
	ds::engram_forward( d_X, d_k, d_v, d_w, d_skip, e.rows, e.H, eps, clamp, d_Y, d_dot, d_gate, nullptr );
	ds::engram_forward( d_X2, d_k, d_v, d_w, d_skip, e.rows, e.H, eps, clamp, d_X2, nullptr, nullptr, nullptr );   // in place
	ds::engram_backward( d_X, d_k, d_v, d_w, d_skip, d_R, e.rows, e.H, eps, clamp, d_dX, nullptr );
	ds::engram_backward( d_X, d_k, d_v, d_w, d_skip, d_dR, e.rows, e.H, eps, clamp, d_dR, nullptr );   // dX aliasing dY
	const Vec Y = down( d_Y, n ), Y2 = down( d_X2, n ), dX = down( d_dX, n ), dX2 = down( d_dR, n );
	const Vec dots = down( d_dot, static_cast<size_t>( e.rows ) * kHc ), gates = down( d_gate, static_cast<size_t>( e.rows ) * kHc );
	Vec doth( dots.size() ), gateh( dots.size() );
	double min_dot = 1e30, max_dot = 0.0;
	int below = 0;
	for ( int r = 0; r < e.rows; ++r )
		for ( int h = 0; h < kHc; ++h ) {
			doth[r * kHc + h] = h_engram_dot( e, X, r, h );
			gateh[r * kHc + h] = h_engram_gate( e, X, r, h );
			min_dot = std::min( min_dot, std::fabs( doth[r * kHc + h] ) );
			max_dot = std::max( max_dot, std::fabs( doth[r * kHc + h] ) );
			below += std::fabs( doth[r * kHc + h] ) < kClamp;
		}
	// dots relative per entry (the near-clamp ones are tiny), gates and Y as the rest
	double edot = 0.0;
	for ( size_t i = 0; i < dots.size(); ++i ) edot = std::max( edot, std::fabs( dots[i] - doth[i] ) / std::max( std::fabs( doth[i] ), 1e-30 ) );
	const double eY = rel( Y, h_engram( e, X ) ), eg = rel( gates, gateh );
	const bool inplace_same = Y == Y2;
	bool skip_ok = true;
	for ( int r = 0; r < e.rows; ++r ) {
		if ( e.skip.empty() || !e.skip[r] ) continue;
		for ( int i = 0; i < kHc * e.H; ++i ) {
			const size_t j = static_cast<size_t>( r ) * kHc * e.H + i;
			skip_ok = skip_ok && static_cast<float>( Y[j] ) == static_cast<float>( X[j] ) && dX[j] == R[j];
		}
	}
	std::snprintf( line, sizeof( line ), "%s forward: Y %.2e, gate %.2e, dot %.2e per entry (|dot| %.1e..%.1e, %d below the clamp), in place same: %s%s",
		name, eY, eg, edot, min_dot, max_dot, below, inplace_same ? "yes" : "no", e.skip.empty() ? "" : ( skip_ok ? ", skipped rows pass" : ", SKIP WRONG" ) );
	check( eY < 1e-5 && eg < 1e-5 && edot < 1e-4 && inplace_same && skip_ok, line );

	// backward: the whole dX against central differences of sum( R Y ); its gate part ( dX - dY ) against the host's analytic gate part and
	// central differences of sum( R gate value )
	Vec dgate( n );
	for ( size_t i = 0; i < n; ++i ) dgate[i] = dX[i] - R[i];
	const Vec dgh = h_engram_grad_gate( e, X, R );
	std::vector<size_t> all;
	for ( size_t i = 0; i < n; ++i ) if ( std::find( fd_skip.begin(), fd_skip.end(), i ) == fd_skip.end() ) all.push_back( i );
	// per ( row, stream ) samples, so that every stream's gate is exercised
	std::vector<std::vector<size_t>> per( static_cast<size_t>( e.rows ) * kHc );
	for ( size_t i : all ) per[i / e.H].push_back( i );
	const std::vector<size_t> idx = sample( per, std::max<size_t>( 4, 48 / per.size() ) );
	auto loss = [&]( const Vec& x ) { return dot( R, h_engram( e, x ) ); };
	auto loss_g = [&]( const Vec& x ) { return dot( R, h_engram( e, x, true ) ); };
	const double ef = fd_rel_at( loss, X, dX, idx ), efg = fd_rel_at( loss_g, X, dgate, idx );
	// per stream, relative to that stream's largest gate gradient (the near-clamp streams' are small or large against the others), beyond 2 FP32
	// ulps of the largest dY (the gate part is read as dX - dY: a near-clamp stream's is down at dY's rounding)
	double es = 0.0, rmax = 0.0;
	for ( double v : R ) rmax = std::max( rmax, std::fabs( v ) );
	for ( size_t s = 0; s < per.size(); ++s ) {
		double m = 0.0, d = 0.0;
		for ( int i = 0; i < e.H; ++i ) {
			m = std::max( m, std::fabs( dgh[s * e.H + i] ) );
			d = std::max( d, std::fabs( dgate[s * e.H + i] - dgh[s * e.H + i] ) );
		}
		es = std::max( es, m > 0.0 ? std::max( d - std::ldexp( rmax, -22 ), 0.0 ) / m : d );
	}
	double ea = 0.0, mg = 0.0;
	for ( size_t i = 0; i < n; ++i ) {
		mg = std::max( mg, std::fabs( dgh[i] ) );
		ea = std::max( ea, std::max( std::fabs( dgate[i] - dgh[i] ) - std::ldexp( rmax, -22 ), 0.0 ) );
	}
	ea /= mg + 1e-300;
	const bool alias_same = dX == dX2;
	std::snprintf( line, sizeof( line ), "%s backward: gate part beyond dY ulps %.2e (worst stream %.2e) vs host; dX %.2e, gate part %.2e vs central differences (%zu); dX = dY alias same: %s",
		name, ea, es, ef, efg, idx.size(), alias_same ? "yes" : "no" );
	check( ea < 1e-4 && es < 2e-3 && ef < 1e-4 && efg < 2e-3 && alias_same, line );
	for ( float* p : { d_X, d_X2, d_k, d_v, d_w, d_Y, d_dot, d_gate, d_R, d_dX, d_dR } ) cudaFree( p );
	if ( d_skip ) cudaFree( d_skip );
}

Engram engram_random( int rows, int H ) {
	Engram e;
	e.rows = rows;
	e.H = H;
	e.key = randv( static_cast<size_t>( rows ) * kHc * H );
	e.value = randv( static_cast<size_t>( rows ) * H );
	e.w = randv( static_cast<size_t>( kHc ) * H, 0.3 );
	for ( auto& x : e.w ) x = static_cast<float>( std::exp( x ) );
	return e;
}

void test_engram() {
	std::printf( "(a) Engram gate: sigmoid( signed sqrt( max( |dot|, 1e-6 ) ) ) into 4 streams, backward into the streams\n" );
	{
		const int rows = 5, H = 64;
		Engram e = engram_random( rows, H );
		engram_case( "rows 5, H 64:", e, randv( static_cast<size_t>( rows ) * kHc * H ) );
		e.skip = { 0, 0, 1, 0, 1 };
		engram_case( "skip rows 2, 4:", e, randv( static_cast<size_t>( rows ) * kHc * H ) );
	}
	{
		const int rows = 2, H = 5120;
		Engram e = engram_random( rows, H );
		engram_case( "rows 2, H 5120:", e, randv( static_cast<size_t>( rows ) * kHc * H ) );
	}
	{
		// Near the clamp: w is nonzero at two dimensions per stream only (dims 3 and 40), so that dot is two products' sum, exact to FP32
		// rounding; key's entries there scaled per ( row, stream ) to hit a target |dot| around the clamp (both sides, both signs), one stream
		// of each row at dot = 0 (X zero at both dimensions: dot is +0, the gate sig( +1e-3 ), its gradient 0; a perturbation of those two
		// X entries would cross the sign, so they are left out of the central differences)
		const int rows = 5, H = 64, d0 = 3, d1 = 40;
		Engram e = engram_random( rows, H );
		Vec X = randv( static_cast<size_t>( rows ) * kHc * H );
		for ( int h = 0; h < kHc; ++h )
			for ( int d = 0; d < H; ++d ) e.w[static_cast<size_t>( h ) * H + d] = ( d == d0 || d == d1 ) ? 0.75 + 0.25 * h : 0.0;
		const double targets[rows][kHc] = { { 4e-6, -1.5e-6, 0.0, 7e-7 }, { -3e-6, 1.2e-6, -5e-7, 0.0 }, { 0.0, 2e-6, -1.1e-6, 9e-7 },
			{ 1e-7, 0.0, 6e-6, -2.5e-6 }, { -8e-7, 3e-6, 0.0, -1.3e-6 } };
		std::vector<size_t> fd_skip;
		for ( int r = 0; r < rows; ++r )
			for ( int h = 0; h < kHc; ++h ) {
				const size_t off = ( static_cast<size_t>( r ) * kHc + h ) * H;
				const double t = targets[r][h];
				if ( t == 0.0 ) {
					X[off + d0] = X[off + d1] = 0.0;
					fd_skip.push_back( off + d0 );
					fd_skip.push_back( off + d1 );
					continue;
				}
				// same-sign products (no cancellation): X and key positive at both dims, the sign from key
				X[off + d0] = static_cast<float>( std::fabs( X[off + d0] ) + 0.5 );
				X[off + d1] = static_cast<float>( std::fabs( X[off + d1] ) + 0.5 );
				double f = 1e-6;
				for ( int it = 0; it < 8; ++it ) {
					e.key[off + d0] = f * ( t < 0 ? -1.0 : 1.0 );
					e.key[off + d1] = 0.5 * f * ( t < 0 ? -1.0 : 1.0 );
					f *= t / h_engram_dot( e, X, r, h );
				}
				e.key[off + d0] = static_cast<float>( f * ( t < 0 ? -1.0 : 1.0 ) );
				e.key[off + d1] = static_cast<float>( 0.5 * f * ( t < 0 ? -1.0 : 1.0 ) );
			}
		engram_case( "near the clamp:", e, X, fd_skip );
	}
}

// ---- sqrt-softplus routing ----
double softplus( double x ) { return std::max( x, 0.0 ) + std::log1p( std::exp( -std::fabs( x ) ) ); }
double score( double x ) { return std::sqrt( softplus( x ) ); }
double score_grad( double x ) { return sig( x ) / ( 2.0 * score( x ) ); }

// Per row the k largest score( logit ) + bias (bias empty: 0), best first, ties to the lower index; the keys as FP32 computes them (score
// rounded to FP32, plus the FP32 bias), so that exact ties stay ties
std::vector<int> h_select( const Vec& logit, const Vec& bias, int rows, int E, int k ) {
	std::vector<int> ids( static_cast<size_t>( rows ) * k ), ord( E );
	std::vector<double> key( E );
	for ( int r = 0; r < rows; ++r ) {
		for ( int e = 0; e < E; ++e )
			key[e] = static_cast<float>( static_cast<float>( score( logit[static_cast<size_t>( r ) * E + e] ) ) + static_cast<float>( bias.empty() ? 0.0 : bias[e] ) );
		std::iota( ord.begin(), ord.end(), 0 );
		std::stable_sort( ord.begin(), ord.end(), [&]( int a, int b ) { return key[a] > key[b]; } );
		std::copy( ord.begin(), ord.begin() + k, ids.begin() + static_cast<size_t>( r ) * k );
	}
	return ids;
}

// The weights from the selected logits x [rows, k]: scale s_j / ( sum s + 1e-20 )
Vec h_weights( const Vec& x, int rows, int k, double scale ) {
	Vec w( x.size() );
	for ( int r = 0; r < rows; ++r ) {
		double S = 1e-20;
		for ( int j = 0; j < k; ++j ) S += score( x[static_cast<size_t>( r ) * k + j] );
		for ( int j = 0; j < k; ++j ) w[static_cast<size_t>( r ) * k + j] = scale * score( x[static_cast<size_t>( r ) * k + j] ) / S;
	}
	return w;
}

Vec h_weights_grad( const Vec& x, const Vec& dw, int rows, int k, double scale ) {
	Vec dl( x.size() );
	for ( int r = 0; r < rows; ++r ) {
		// scale dw_j - sum w dw = scale ( sum_j' s_j' ( dw_j - dw_j' ) + 1e-20 dw_j ) / S: the direct form cancels even in double when one
		// score holds nearly all of S (k = 1)
		const size_t o = static_cast<size_t>( r ) * k;
		double S = 1e-20;
		for ( int j = 0; j < k; ++j ) S += score( x[o + j] );
		for ( int j = 0; j < k; ++j ) {
			double t = 1e-20 * dw[o + j];
			for ( int i = 0; i < k; ++i ) t += score( x[o + i] ) * ( dw[o + j] - dw[o + i] );
			dl[o + j] = score_grad( x[o + j] ) * scale * t / ( S * S );
		}
	}
	return dl;
}

Vec gather_selected( const Vec& logit, const std::vector<int>& ids, int rows, int E, int k ) {
	Vec x( static_cast<size_t>( rows ) * k );
	for ( int r = 0; r < rows; ++r )
		for ( int j = 0; j < k; ++j ) x[static_cast<size_t>( r ) * k + j] = logit[static_cast<size_t>( r ) * E + ids[static_cast<size_t>( r ) * k + j]];
	return x;
}

// Largest per-entry relative error where |b| > floor (the tiny-score entries checked on their own scale)
double rel_each( const Vec& a, const Vec& b, double floor ) {
	double d = 0.0;
	for ( size_t i = 0; i < b.size(); ++i ) if ( std::fabs( b[i] ) > floor ) d = std::max( d, std::fabs( a[i] - b[i] ) / std::fabs( b[i] ) );
	return d;
}

void route_case( const char* name, int rows, int E, int k, double scale, const Vec& logit_in, bool use_bias, bool ties ) {
	char line[240];
	Vec logit = logit_in, bias;
	if ( use_bias ) {
		bias = randv( E, 0.3 );
		for ( int e = 1; e < E; e += 2 ) bias[e] = bias[e - 1];   // pairs ( 2i, 2i + 1 ) share a bias: copying a logit within a pair ties their keys
	}
	// Ties: one row's best expert tied by its partner (lower index first), and two rows' k-th expert tied by a partner below (the partner
	// takes the slot) and above (the expert keeps it)
	int tie_rows[3] = { -1, -1, -1 }, tie_e[3] = { 0, 0, 0 };
	if ( ties ) {
		const std::vector<int> pre = h_select( logit, bias, rows, E, k );
		auto selected = [&]( int r, int e ) { return std::find( pre.begin() + static_cast<size_t>( r ) * k, pre.begin() + static_cast<size_t>( r + 1 ) * k, e ) !=
			pre.begin() + static_cast<size_t>( r + 1 ) * k; };
		for ( int r = 0; r < rows && ( tie_rows[0] < 0 || tie_rows[1] < 0 || tie_rows[2] < 0 ); ++r ) {
			const int top = pre[static_cast<size_t>( r ) * k], kth = pre[static_cast<size_t>( r ) * k + k - 1];
			int c = -1, e = 0;
			if ( tie_rows[0] < 0 && !selected( r, top ^ 1 ) ) c = 0, e = top;
			else if ( tie_rows[1] < 0 && ( kth & 1 ) && !selected( r, kth ^ 1 ) ) c = 1, e = kth;
			else if ( tie_rows[2] < 0 && !( kth & 1 ) && !selected( r, kth ^ 1 ) ) c = 2, e = kth;
			if ( c < 0 ) continue;
			tie_rows[c] = r;
			tie_e[c] = e;
			logit[static_cast<size_t>( r ) * E + ( e ^ 1 )] = logit[static_cast<size_t>( r ) * E + e];
		}
	}
	float *d_l = up( logit ), *d_b = use_bias ? up( bias ) : nullptr, *d_w = zeros( static_cast<size_t>( rows ) * k ),
		*d_wg = zeros( static_cast<size_t>( rows ) * k );
	int* d_ids = up_ints( std::vector<int>( static_cast<size_t>( rows ) * k, -1 ) );
	ds::ds_route_forward( d_l, d_b, rows, E, k, static_cast<float>( scale ), d_ids, d_w, nullptr );
	ds::ds_route_given( d_l, d_ids, rows, E, k, static_cast<float>( scale ), d_wg, nullptr );
	const std::vector<int> ids = down_ints( d_ids, static_cast<size_t>( rows ) * k ), hid = h_select( logit, bias, rows, E, k );
	const std::vector<int> nob = h_select( logit, Vec(), rows, E, k );
	const Vec w = down( d_w, ids.size() ), wg = down( d_wg, ids.size() );
	int wrong = 0, moved = 0;
	for ( int r = 0; r < rows; ++r ) {
		bool same = true;
		for ( int j = 0; j < k; ++j ) same = same && ids[static_cast<size_t>( r ) * k + j] == hid[static_cast<size_t>( r ) * k + j];
		wrong += !same;
		std::vector<int> a( hid.begin() + static_cast<size_t>( r ) * k, hid.begin() + static_cast<size_t>( r + 1 ) * k );
		std::vector<int> b( nob.begin() + static_cast<size_t>( r ) * k, nob.begin() + static_cast<size_t>( r + 1 ) * k );
		std::sort( a.begin(), a.end() );
		std::sort( b.begin(), b.end() );
		moved += a != b;
	}
	auto in_row = [&]( int r, int e ) { return std::find( ids.begin() + static_cast<size_t>( r ) * k, ids.begin() + static_cast<size_t>( r + 1 ) * k, e ) !=
		ids.begin() + static_cast<size_t>( r + 1 ) * k; };
	bool ties_ok = true;
	if ( ties ) {
		ties_ok = tie_rows[0] >= 0 && tie_rows[1] >= 0 && tie_rows[2] >= 0 && ids[static_cast<size_t>( tie_rows[0] ) * k] == std::min( tie_e[0], tie_e[0] ^ 1 ) &&
			( k < 2 || ids[static_cast<size_t>( tie_rows[0] ) * k + 1] == std::max( tie_e[0], tie_e[0] ^ 1 ) ) &&
			ids[static_cast<size_t>( tie_rows[1] ) * k + k - 1] == ( tie_e[1] ^ 1 ) && !in_row( tie_rows[1], tie_e[1] ) &&
			ids[static_cast<size_t>( tie_rows[2] ) * k + k - 1] == tie_e[2] && !in_row( tie_rows[2], tie_e[2] ^ 1 );
	}
	const Vec xs = gather_selected( logit, ids, rows, E, k );
	const Vec wh = h_weights( gather_selected( logit, hid, rows, E, k ), rows, k, scale );
	const double ew = rel( w, wh ), eg = rel( wg, w );
	std::snprintf( line, sizeof( line ), "%s %d rows: selection %s (%d rows differ; the bias moves %d), ties lower index first: %s", name, rows,
		wrong ? "WRONG" : "exact", wrong, moved, ties ? ( ties_ok ? "yes" : "no" ) : "n/a" );
	check( wrong == 0 && ( !use_bias || moved > 0 ) && ( use_bias || moved == 0 ) && ties_ok, line );
	std::snprintf( line, sizeof( line ), "%s weights %.2e, given-selection weights against the forward's %.2e", name, ew, eg );
	check( ew < 1e-5 && eg < 1e-6, line );

	// Backward: dlogit at the selected logits against the host gradient (whole and per entry above 1e-30) and central differences of
	// sum( R * w ) in them
	const Vec R = randv( ids.size() );
	float *d_R = up( R ), *d_dl = zeros( ids.size() );
	ds::ds_route_backward( d_l, d_ids, rows, E, k, static_cast<float>( scale ), d_R, d_dl, nullptr );
	const Vec dl = down( d_dl, ids.size() ), dlh = h_weights_grad( xs, R, rows, k, scale );
	bool finite = true;
	for ( double v : dl ) finite = finite && std::isfinite( v );
	auto loss = [&]( const Vec& x ) { return dot( R, h_weights( x, rows, k, scale ) ); };
	const double ea = rel( dl, dlh ), ee = rel_each( dl, dlh, 1e-30 ), ef = fd_rel( loss, xs, dl, 1e-4 );
	double xmin = 1e30, xmax = -1e30;
	for ( double x : xs ) xmin = std::min( xmin, x ), xmax = std::max( xmax, x );
	std::snprintf( line, sizeof( line ), "%s backward dlogit: %.2e against the host (per entry %.2e), %.2e against central differences (selected logits %.0f..%.0f)",
		name, ea, ee, ef, xmin, xmax );
	check( finite && ea < 1e-5 && ee < 1e-3 && ef < 1e-4, line );
	for ( float* p : { d_l, d_b, d_w, d_wg, d_R, d_dl } ) if ( p ) cudaFree( p );
	cudaFree( d_ids );
}

void test_routing() {
	std::printf( "(b) sqrt-softplus routing: biased top-k, weights scale s / ( sum s + 1e-20 ), backward at a fixed selection\n" );
	{
		// 384 experts, top 6: half the rows N( 0, 3 ), half uniform in -30..30
		const int rows = 4096, E = 384, k = 6;
		Vec logit = randv( static_cast<size_t>( rows ) * E, 3.0 );
		const Vec u = uniformv( static_cast<size_t>( rows / 2 ) * E, -30.0, 30.0 );
		std::copy( u.begin(), u.end(), logit.begin() + static_cast<size_t>( rows / 2 ) * E );
		route_case( "E 384 k 6, bias:", rows, E, 6, 1.5, logit, true, true );
		route_case( "E 384 k 6, no bias:", rows, E, k, 1.5, logit, false, false );
	}
	{
		// Small: 8 experts, top 2 and top 1, logits in -30..30; plus rows deep in the negative tail (-30..-20, and -120..-100 where softplus
		// underflows in FP32 and the scores are 0)
		const int rows = 512, E = 8;
		Vec logit = uniformv( static_cast<size_t>( rows ) * E, -30.0, 30.0 );
		const Vec tail = uniformv( static_cast<size_t>( 64 ) * E, -30.0, -20.0 ), deep = uniformv( static_cast<size_t>( 8 ) * E, -120.0, -100.0 );
		std::copy( tail.begin(), tail.end(), logit.begin() );
		std::copy( deep.begin(), deep.end(), logit.begin() + tail.size() );
		route_case( "E 8 k 2, bias:", rows, E, 2, 1.5, logit, true, true );
		route_case( "E 8 k 1, no bias:", rows, E, 1, 1.5, logit, false, false );
	}
}

// ---- grouped SwiGLU, clamp before the SiLU ----
double h_act( double g, double u, double L ) {
	if ( L <= 0.0 ) return silu( g ) * u;
	return silu( std::min( g, L ) ) * std::max( -L, std::min( u, L ) );
}

void h_act_grad( double g, double u, double da, double L, double& dg, double& du ) {
	const double gc = L > 0.0 ? std::min( g, L ) : g, uc = L > 0.0 ? std::max( -L, std::min( u, L ) ) : u, s = sig( gc );
	dg = ( L <= 0.0 || g < L ) ? da * uc * s * ( 1.0 + gc * ( 1.0 - s ) ) : 0.0;
	du = ( L <= 0.0 || ( u > -L && u < L ) ) ? da * gc * s : 0.0;
}

// Entries by clamp: g above the limit; |u| above it (the gate free); neither; each at least `margin` from the kinks
std::vector<std::vector<size_t>> by_clamp( const Vec& g, const Vec& u, double L, double margin, const std::vector<bool>* skip = nullptr ) {
	std::vector<std::vector<size_t>> c( 3 );
	for ( size_t i = 0; i < g.size(); ++i ) {
		if ( skip && ( *skip )[i] ) continue;
		if ( std::fabs( g[i] - L ) < margin || std::fabs( std::fabs( u[i] ) - L ) < margin ) continue;
		c[g[i] > L ? 0 : ( std::fabs( u[i] ) > L ? 1 : 2 )].push_back( i );
	}
	return c;
}

// The grouped-route layout: 3 experts of a 5-expert table, 8 padded rows each, 6 / 8 / 3 of them real
void test_route_swiglu() {
	std::printf( "(c) routed SwiGLU, clamp before the SiLU, grouped-route layout (3 experts x 8 padded rows, per-expert scale tables)\n" );
	char line[240];
	const int m = 8, P = 3 * m, cols = 32, tab_n = 5;
	const std::vector<int> gexp = { 4, 0, 2 }, real = { 6, 8, 3 };
	std::vector<bool> pad( static_cast<size_t>( P ) * cols );
	for ( int p = 0; p < P; ++p ) for ( int c = 0; c < cols; ++c ) pad[static_cast<size_t>( p ) * cols + c] = p % m >= real[p / m];
	Vec Zg = randv( pad.size(), 7.0 ), Zu = randv( pad.size(), 8.0 );
	for ( size_t i = 0; i < pad.size(); ++i ) if ( pad[i] ) Zg[i] = Zu[i] = 0.0;
	const Vec dAk = randv( pad.size() );   // padding rows too
	auto pos_vec = [&]() { Vec v = randv( cols, 0.2 ); for ( auto& x : v ) x = static_cast<float>( std::exp( x ) ); return v; };
	std::vector<Vec> svg( tab_n ), svu( tab_n ), sud( tab_n );
	std::vector<const float*> tg( tab_n, nullptr ), tu( tab_n, nullptr ), td( tab_n, nullptr );
	std::vector<float*> owned;
	for ( int e : gexp ) {
		svg[e] = pos_vec(); svu[e] = pos_vec(); sud[e] = pos_vec();
		for ( auto* pr : { &tg, &tu, &td } ) {
			const Vec& v = pr == &tg ? svg[e] : ( pr == &tu ? svu[e] : sud[e] );
			owned.push_back( up( v ) );
			( *pr )[e] = owned.back();
		}
	}
	auto up_tab = [&]( const std::vector<const float*>& t ) {
		const float** d = nullptr;
		CUDA_CHECK( cudaMalloc( &d, t.size() * sizeof( float* ) ) );
		CUDA_CHECK( cudaMemcpy( d, t.data(), t.size() * sizeof( float* ), cudaMemcpyHostToDevice ) );
		return d;
	};
	const float **d_tg = up_tab( tg ), **d_tu = up_tab( tu ), **d_td = up_tab( td );
	int* d_gexp = up_ints( gexp );
	const size_t N = pad.size();
	float *d_Zg = up( Zg ), *d_Zu = up( Zu ), *d_G = zeros( N ), *d_U = zeros( N ), *d_A = zeros( N ), *d_A0 = zeros( N ), *d_dAk = up( dAk ), *d_dG = zeros( N ),
		*d_dU = zeros( N ), *d_G0 = zeros( N ), *d_U0 = zeros( N );
	const float L = static_cast<float>( kLimit );
	ds::ds_route_swiglu( d_Zg, d_Zu, d_gexp, m, d_tg, d_tu, P, cols, L, d_G, d_U, d_A, nullptr );
	ds::ds_route_swiglu( d_Zg, d_Zu, d_gexp, m, d_tg, d_tu, P, cols, 0.0f, d_G0, d_U0, d_A0, nullptr );
	ds::ds_route_swiglu_backward( d_dAk, d_G, d_U, d_gexp, m, d_td, P, cols, L, d_dG, d_dU, nullptr );
	auto ex = [&]( size_t i ) { return gexp[i / cols / m]; };
	Vec Gh( N ), Uh( N ), Ah( N ), A0h( N ), dGh( N ), dUh( N );
	int ng = 0, nu = 0;
	for ( size_t i = 0; i < N; ++i ) {
		const int e = ex( i ), c = static_cast<int>( i % cols );
		Gh[i] = Zg[i] * svg[e][c];
		Uh[i] = Zu[i] * svu[e][c];
		Ah[i] = h_act( Gh[i], Uh[i], kLimit );
		A0h[i] = h_act( Gh[i], Uh[i], 0.0 );
		h_act_grad( Gh[i], Uh[i], dAk[i] * sud[e][c], kLimit, dGh[i], dUh[i] );
		ng += Gh[i] > kLimit;
		nu += std::fabs( Uh[i] ) > kLimit;
	}
	const Vec G = down( d_G, N ), U = down( d_U, N ), A = down( d_A, N ), A0 = down( d_A0, N ), dG = down( d_dG, N ), dU = down( d_dU, N );
	bool pad_zero = true;
	for ( size_t i = 0; i < N; ++i ) if ( pad[i] ) pad_zero = pad_zero && G[i] == 0.0 && U[i] == 0.0 && A[i] == 0.0 && dG[i] == 0.0 && dU[i] == 0.0;
	const double eG = rel( G, Gh ), eU = rel( U, Uh ), eA = rel( A, Ah ), eA0 = rel( A0, A0h );
	std::snprintf( line, sizeof( line ), "forward G %.2e, U %.2e, A %.2e, unclamped A %.2e (G > 10: %d, |U| > 10: %d of %d), padding rows zero: %s", eG, eU, eA,
		eA0, ng, nu, ( real[0] + real[1] + real[2] ) * cols, pad_zero ? "yes" : "no" );
	check( eG < 1e-5 && eU < 1e-5 && eA < 1e-5 && eA0 < 1e-5 && ng > 0 && nu > 0 && pad_zero, line );
	Vec dZg( N ), dZu( N );
	for ( size_t i = 0; i < N; ++i ) {
		dZg[i] = dG[i] * svg[ex( i )][i % cols];
		dZu[i] = dU[i] * svu[ex( i )][i % cols];
	}
	auto loss = [&]( const Vec& zg, const Vec& zu ) {
		double s = 0.0;
		for ( size_t i = 0; i < N; ++i ) {
			const int e = ex( i ), c = static_cast<int>( i % cols );
			s += dAk[i] * sud[e][c] * h_act( zg[i] * svg[e][c], zu[i] * svu[e][c], kLimit );
		}
		return s;
	};
	std::vector<std::vector<size_t>> cats = by_clamp( Gh, Uh, kLimit, 1e-3, &pad );
	std::vector<size_t> pads;
	for ( size_t i = 0; i < N; ++i ) if ( pad[i] ) pads.push_back( i );
	cats.push_back( pads );
	const std::vector<size_t> idx = sample( cats, 12 );
	const double eaG = rel( dG, dGh ), eaU = rel( dU, dUh );
	const double efg = fd_rel_at( [&]( const Vec& x ) { return loss( x, Zu ); }, Zg, dZg, idx ),
		efu = fd_rel_at( [&]( const Vec& x ) { return loss( Zg, x ); }, Zu, dZu, idx );
	std::snprintf( line, sizeof( line ), "backward dG %.2e, dU %.2e against the host; Zg %.2e, Zu %.2e against central differences (%zu, 12 padding)", eaG,
		eaU, efg, efu, idx.size() );
	check( eaG < 1e-5 && eaU < 1e-5 && efg < 1e-3 && efu < 1e-3 && idx.size() == 48, line );
	for ( float* p : { d_Zg, d_Zu, d_G, d_U, d_A, d_A0, d_dAk, d_dG, d_dU, d_G0, d_U0 } ) cudaFree( p );
	for ( float* p : owned ) cudaFree( p );
	cudaFree( d_tg ); cudaFree( d_tu ); cudaFree( d_td ); cudaFree( d_gexp );
}

} // namespace

int main() {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	CUDA_CHECK( cudaSetDevice( 0 ) );
	test_engram();
	test_routing();
	test_route_swiglu();
	std::printf( "[%c] test_train_dsv41_misc: %d failure(s)\n", fails ? '-' : '+', fails );
	return fails ? 1 : 0;
}
