// Tier 2: the DeepSeek-V4.1-Flash attention-core training operations (engine/train/dsv41_attn.h) against double-precision host references: the
// RoPE tables against precompute_freqs_cis' formulas, the window lists against get_window_topk_idxs, each forward against the host forward and
// each backward (from random output gradients R) against central differences of the host loss sum( R * outputs ) on a sample of input entries.
// Small shapes plus one check at the model's widths (D 512, R 64), then the sparse attention's timing at a training size. No checkpoint.
#include "engine/config.h"
#include "engine/train/dsv41_attn.h"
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
using IVec = std::vector<int>;
int fails = 0;
std::mt19937 rng( 1234 );

void check( bool ok, const char* line ) {
	std::printf( "  %-110s %s\n", line, ok ? "PASS" : "FAIL" );
	fails += !ok;
}

// Normal values rounded to FP32 (the device sees the same inputs as the host)
Vec randv( size_t n, double scale = 1.0 ) {
	std::normal_distribution<double> d( 0.0, scale );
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

float* upf( const std::vector<float>& f ) {
	float* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( f.size(), 1 ) * sizeof( float ) ) );
	if ( !f.empty() ) CUDA_CHECK( cudaMemcpy( d, f.data(), f.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
	return d;
}

int* upi( const IVec& v ) {
	int* d = nullptr;
	CUDA_CHECK( cudaMalloc( &d, std::max<size_t>( v.size(), 1 ) * sizeof( int ) ) );
	if ( !v.empty() ) CUDA_CHECK( cudaMemcpy( d, v.data(), v.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
	return d;
}

Vec down( const float* d, size_t n ) {
	std::vector<float> f( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( f.data(), d, n * sizeof( float ), cudaMemcpyDeviceToHost ) );
	return Vec( f.begin(), f.end() );
}

IVec downi( const int* d, size_t n ) {
	IVec v( n );
	CUDA_CHECK( cudaDeviceSynchronize() );
	CUDA_CHECK( cudaMemcpy( v.data(), d, n * sizeof( int ), cudaMemcpyDeviceToHost ) );
	return v;
}

// What an accumulating backward added: the buffer now minus its start
Vec added( const float* d, const Vec& start ) {
	Vec v = down( d, start.size() );
	for ( size_t i = 0; i < v.size(); ++i ) v[i] -= start[i];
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

// The gradient g of loss( x ) against central differences at up to n sampled entries (entries with a nonzero gradient first, so that sparse
// gradients are still probed)
double fd_rel( const std::function<double( const Vec& )>& loss, Vec x, const Vec& g, int n = 48, double h = 1e-4 ) {
	std::vector<size_t> nz, z;
	for ( size_t i = 0; i < x.size(); ++i ) ( g[i] != 0.0 ? nz : z ).push_back( i );
	std::shuffle( nz.begin(), nz.end(), rng );
	std::shuffle( z.begin(), z.end(), rng );
	std::vector<size_t> idx( nz.begin(), nz.begin() + std::min<size_t>( nz.size(), n * 3 / 4 ) );
	for ( size_t i = 0; i < z.size() && idx.size() < static_cast<size_t>( n ); ++i ) idx.push_back( z[i] );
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

// ---- host references ----

// precompute_freqs_cis written out again: freqs and the YaRN blend as torch does them in FP32, low / high in double; the angle pos * freq in
// FP32 (torch.outer of an int64 arange with FP32 freqs), cos / sin in double
std::vector<double> h_table( int R, int max_pos, double base, int orig, double factor, double bf, double bs, bool fp32_angle ) {
	const int half = R / 2;
	std::vector<float> fr( half );
	std::vector<double> frd( half );
	for ( int i = 0; i < half; ++i ) {
		const float e = static_cast<float>( 2 * i ) / static_cast<float>( R );
		fr[i] = 1.0f / std::pow( static_cast<float>( base ), e );
		frd[i] = 1.0 / std::pow( base, 2.0 * i / R );
	}
	if ( orig > 0 ) {
		auto corrected_dim = [&]( double rot ) { return R * std::log( orig / ( rot * 2 * M_PI ) ) / ( 2 * std::log( base ) ); };
		const double low = std::max( std::floor( corrected_dim( bf ) ), 0.0 );
		const double high = std::min( std::ceil( corrected_dim( bs ) ), static_cast<double>( R - 1 ) );
		for ( int i = 0; i < half; ++i ) {
			const float ramp = std::clamp( ( static_cast<float>( i ) - static_cast<float>( low ) ) / static_cast<float>( std::max( high - low, 1e-3 ) ), 0.0f, 1.0f );
			const float smooth = 1.0f - ramp;
			fr[i] = fr[i] / static_cast<float>( factor ) * ( 1.0f - smooth ) + fr[i] * smooth;
			const double rd = std::clamp( ( i - low ) / std::max( high - low, 1e-3 ), 0.0, 1.0 );
			frd[i] = frd[i] / factor * rd + frd[i] * ( 1.0 - rd );
		}
	}
	std::vector<double> t( static_cast<size_t>( max_pos ) * R );
	for ( int p = 0; p < max_pos; ++p ) {
		for ( int i = 0; i < half; ++i ) {
			const double a = fp32_angle ? static_cast<double>( static_cast<float>( p ) * fr[i] ) : p * frd[i];
			t[( static_cast<size_t>( p ) * half + i ) * 2] = std::cos( a );
			t[( static_cast<size_t>( p ) * half + i ) * 2 + 1] = std::sin( a );
		}
	}
	return t;
}

Vec h_rope( const Vec& x, int n, int heads, int D, int R, const IVec& pos, int mul, const std::vector<float>& tab, bool inverse ) {
	Vec y = x;
	for ( int r = 0; r < n; ++r ) {
		for ( int h = 0; h < heads; ++h ) {
			for ( int i = 0; i < R / 2; ++i ) {
				const size_t b = ( static_cast<size_t>( r ) * heads + h ) * D + D - R + 2 * i;
				const size_t ti = ( static_cast<size_t>( pos[r] ) * mul * ( R / 2 ) + i ) * 2;
				const double c = tab[ti], s = inverse ? -tab[ti + 1] : tab[ti + 1];
				y[b] = x[b] * c - x[b + 1] * s;
				y[b + 1] = x[b] * s + x[b + 1] * c;
			}
		}
	}
	return y;
}

struct HAttn {
	int rows = 0, heads = 0, D = 0, nw = 0, nc = 0;
	double scale = 0.0;
	IVec iw, ic;
};

// sparse_attn: o [rows, heads, D] (lse [rows, heads] when asked)
Vec h_attn( const HAttn& A, const Vec& qv, const Vec& kv, const Vec& comp, const Vec& sink, Vec* lse = nullptr ) {
	const int D = A.D, K = A.nw + A.nc;
	Vec o( static_cast<size_t>( A.rows ) * A.heads * D, 0.0 );
	if ( lse ) lse->assign( static_cast<size_t>( A.rows ) * A.heads, 0.0 );
	std::vector<const double*> keys( K );
	Vec s( K );
	for ( int r = 0; r < A.rows; ++r ) {
		for ( int k = 0; k < K; ++k ) {
			const int j = k < A.nw ? A.iw[static_cast<size_t>( r ) * A.nw + k] : A.ic[static_cast<size_t>( r ) * A.nc + k - A.nw];
			keys[k] = j < 0 ? nullptr : ( k < A.nw ? kv.data() : comp.data() ) + static_cast<size_t>( j ) * D;
		}
		for ( int h = 0; h < A.heads; ++h ) {
			const double* qh = qv.data() + ( static_cast<size_t>( r ) * A.heads + h ) * D;
			double m = -1e30;
			for ( int k = 0; k < K; ++k ) {
				if ( !keys[k] ) continue;
				double t = 0.0;
				for ( int d = 0; d < D; ++d ) t += qh[d] * keys[k][d];
				s[k] = t * A.scale;
				m = std::max( m, s[k] );
			}
			m = std::max( m, sink[h] );
			double den = std::exp( sink[h] - m );
			for ( int k = 0; k < K; ++k ) if ( keys[k] ) den += std::exp( s[k] - m );
			double* oh = o.data() + ( static_cast<size_t>( r ) * A.heads + h ) * D;
			for ( int k = 0; k < K; ++k ) {
				if ( !keys[k] ) continue;
				const double p = std::exp( s[k] - m ) / den;
				for ( int d = 0; d < D; ++d ) oh[d] += p * keys[k][d];
			}
			if ( lse ) ( *lse )[static_cast<size_t>( r ) * A.heads + h] = m + std::log( den );
		}
	}
	return o;
}

Vec h_pool( const Vec& kv, const Vec& gate, const IVec& crow, int D, int ratio ) {
	Vec c( crow.size() * D );
	for ( size_t j = 0; j < crow.size(); ++j ) {
		for ( int d = 0; d < D; ++d ) {
			double m = -1e300, s = 0.0, a = 0.0;
			for ( int u = 0; u < ratio; ++u ) m = std::max( m, gate[( static_cast<size_t>( crow[j] ) + u ) * D + d] );
			for ( int u = 0; u < ratio; ++u ) {
				const size_t e = ( static_cast<size_t>( crow[j] ) + u ) * D + d;
				s += std::exp( gate[e] - m );
				a += std::exp( gate[e] - m ) * kv[e];
			}
			c[j * D + d] = a / s;
		}
	}
	return c;
}

int total( const IVec& lens ) {
	int t = 0;
	for ( int l : lens ) t += l;
	return t;
}

// ---- tests ----

void test_table() {
	const int R = 64, P = 4096;
	struct Cfg {
		const char* name;
		double base;
		int orig;
	} cfgs[2] = { { "plain base 10000", 10000.0, 0 }, { "YaRN base 160000 factor 16 orig 65536 beta 32 / 1", 160000.0, 65536 } };
	for ( const auto& c : cfgs ) {
		const auto t = q::rope_table( R, P, static_cast<float>( c.base ), c.orig, 16.0f, 32.0f, 1.0f );
		const auto h = h_table( R, P, c.base, c.orig, 16.0, 32.0, 1.0, true );
		const auto hd = h_table( R, 256, c.base, c.orig, 16.0, 32.0, 1.0, false );
		double e = 0.0, ed = 0.0;
		for ( size_t i = 0; i < h.size(); ++i ) e = std::max( e, std::fabs( t[i] - h[i] ) );
		for ( size_t i = 0; i < hd.size(); ++i ) ed = std::max( ed, std::fabs( t[i] - hd[i] ) );
		char line[200];
		std::snprintf( line, sizeof( line ), "%s: %d positions vs FP32-angle formula %.2e, first 256 vs all-double formula %.2e", c.name, P, e, ed );
		check( e < 2e-7 && ed < 1e-4, line );
	}
}

void test_rope( int n, int heads, int D, int R, int mul, bool inverse, bool yarn ) {
	const int maxp = 200;
	const auto tab = yarn ? q::rope_table( R, maxp * mul, 160000.0f, 65536, 16.0f, 32.0f, 1.0f ) : q::rope_table( R, maxp * mul, 10000.0f );
	IVec pos( n );
	for ( auto& p : pos ) p = std::uniform_int_distribution<int>( 0, maxp - 1 )( rng );
	const size_t sz = static_cast<size_t>( n ) * heads * D;
	const Vec x = randv( sz ), Rg = randv( sz );
	float *d_x = up( x ), *d_y = up( Vec( sz, 7.0 ) ), *d_t = upf( tab ), *d_R = up( Rg ), *d_dx = up( Vec( sz, 7.0 ) ), *d_xi = up( x );
	int* d_pos = upi( pos );
	q::rope_forward( d_x, d_y, n, heads, D, R, d_pos, mul, d_t, inverse, nullptr );
	q::rope_forward( d_xi, d_xi, n, heads, D, R, d_pos, mul, d_t, inverse, nullptr );
	q::rope_backward( d_R, d_dx, n, heads, D, R, d_pos, mul, d_t, inverse, nullptr );
	auto fwd = [&]( const Vec& v ) { return h_rope( v, n, heads, D, R, pos, mul, tab, inverse ); };
	const Vec ref = fwd( x );
	const double ef = rel( down( d_y, sz ), ref ), ei = rel( down( d_xi, sz ), ref );
	const double eg = fd_rel( [&]( const Vec& v ) { return dot( Rg, fwd( v ) ); }, x, down( d_dx, sz ) );
	char line[200];
	std::snprintf( line, sizeof( line ), "rope n %d heads %d D %d R %d pos x %d%s%s: forward %.2e (in place %.2e), backward %.2e", n, heads, D, R, mul,
		inverse ? " inverse" : "", yarn ? " YaRN" : "", ef, ei, eg );
	check( ef < 1e-6 && ei < 1e-6 && eg < 1e-6, line );
	for ( float* p : { d_x, d_y, d_t, d_R, d_dx, d_xi } ) cudaFree( p );
	cudaFree( d_pos );
}

void test_window( const IVec& lens, int window ) {
	const auto m = q::seq_map( lens, 2 );
	const int rows = total( lens );
	int* d_pos = upi( m.pos );
	int* d_idx = upi( IVec( static_cast<size_t>( rows ) * window, 99 ) );
	q::window_index( d_pos, rows, window, d_idx, nullptr );
	const IVec got = downi( d_idx, static_cast<size_t>( rows ) * window );
	// get_window_topk_idxs( window, 1, len, 0 ) per sequence, ids moved to global rows and padded with -1 to window slots
	IVec ref( got.size(), -1 );
	int r0 = 0;
	for ( int len : lens ) {
		for ( int e = 0; e < len; ++e ) {
			for ( int w = 0; w < std::min( len, window ); ++w ) {
				const int i = std::max( e - window + 1, 0 ) + w;
				ref[static_cast<size_t>( r0 + e ) * window + w] = i > e ? -1 : r0 + i;
			}
		}
		r0 += len;
	}
	// seq_map's compressed maps against the definitions
	bool ok_map = true;
	r0 = 0;
	int ent = 0;
	for ( int len : lens ) {
		for ( int j = 0; j < len / 2; ++j ) ok_map &= m.comp_row[ent + j] == r0 + 2 * j && m.comp_pos[ent + j] == j;
		for ( int e = 0; e < len; ++e ) ok_map &= m.comp_base[r0 + e] == ent && m.pos[r0 + e] == e;
		r0 += len;
		ent += len / 2;
	}
	ok_map &= static_cast<int>( m.comp_row.size() ) == ent;
	char line[200];
	std::snprintf( line, sizeof( line ), "window lists (lens %d + %d, window %d) vs get_window_topk_idxs, seq_map", lens[0], lens[1], window );
	check( got == ref && ok_map, line );
	cudaFree( d_pos );
	cudaFree( d_idx );
}

// The sparse attention over sequences lens: window lists from window_index with some slots dropped, nc random visible compressed picks per row
// (ratio 2) with -1 padding, one row with no key at all
void test_attn( const IVec& lens, int window, int nc, int heads, int D, int fd_n ) {
	const int rows = total( lens ), ratio = 2;
	const auto m = q::seq_map( lens, ratio );
	const int ncomp = static_cast<int>( m.comp_row.size() );
	HAttn A;
	A.rows = rows;
	A.heads = heads;
	A.D = D;
	A.nw = window;
	A.nc = nc;
	A.scale = 1.0 / std::sqrt( static_cast<double>( D ) );
	int* d_pos = upi( m.pos );
	int* d_iw = upi( IVec( static_cast<size_t>( rows ) * window ) );
	q::window_index( d_pos, rows, window, d_iw, nullptr );
	A.iw = downi( d_iw, static_cast<size_t>( rows ) * window );
	std::uniform_real_distribution<double> uni( 0.0, 1.0 );
	for ( auto& j : A.iw ) if ( j >= 0 && uni( rng ) < 0.15 ) j = -1;
	IVec local( static_cast<size_t>( rows ) * nc, -1 );
	for ( int r = 0; r < rows; ++r ) {
		const int vis = ( m.pos[r] + 1 ) / ratio;
		for ( int k = 0; k < nc && vis > 0; ++k ) {
			if ( uni( rng ) < 0.2 ) continue;
			const int j = std::uniform_int_distribution<int>( 0, vis - 1 )( rng );
			if ( !q::comp_visible( j, m.pos[r], ratio ) ) continue;
			local[static_cast<size_t>( r ) * nc + k] = j;
		}
	}
	const int empty = rows - lens.back() / 2;   // a row with no key: only the sink
	for ( int k = 0; k < window; ++k ) A.iw[static_cast<size_t>( empty ) * window + k] = -1;
	for ( int k = 0; k < nc; ++k ) local[static_cast<size_t>( empty ) * nc + k] = -1;
	int* d_ic = upi( local );
	int* d_base = upi( m.comp_base );
	q::comp_index_globalize( d_ic, rows, nc, d_base, nullptr );
	A.ic = downi( d_ic, local.size() );
	bool ok_glob = true;
	for ( size_t i = 0; i < local.size(); ++i ) ok_glob &= A.ic[i] == ( local[i] < 0 ? -1 : local[i] + m.comp_base[i / nc] );
	cudaFree( d_iw );
	d_iw = upi( A.iw );

	const size_t nq = static_cast<size_t>( rows ) * heads * D;
	const Vec qv = randv( nq ), kv = randv( static_cast<size_t>( rows ) * D ), comp = randv( static_cast<size_t>( ncomp ) * D ), sink = randv( heads );
	const Vec Rg = randv( nq ), dkv0 = randv( kv.size() ), dcomp0 = randv( comp.size() ), dsink0 = randv( heads );
	float *d_q = up( qv ), *d_kv = up( kv ), *d_comp = up( comp ), *d_sink = up( sink ), *d_o = up( Vec( nq, 7.0 ) ), *d_lse = up( Vec( rows * heads, 7.0 ) );
	float *d_R = up( Rg ), *d_dq = up( Vec( nq, 7.0 ) ), *d_dkv = up( dkv0 ), *d_dcomp = up( dcomp0 ), *d_dsink = up( dsink0 );
	q::AttnArgs a;
	a.q = d_q;
	a.kv = d_kv;
	a.comp = d_comp;
	a.idx_win = d_iw;
	a.idx_comp = d_ic;
	a.sink = d_sink;
	a.rows = rows;
	a.heads = heads;
	a.D = D;
	a.n_win = window;
	a.n_comp = nc;
	a.scale = static_cast<float>( A.scale );
	q::attn_forward( a, d_o, d_lse, nullptr );
	q::attn_backward( a, d_o, d_lse, d_R, d_dq, d_dkv, d_dcomp, d_dsink, nullptr );
	Vec lse;
	const Vec o = h_attn( A, qv, kv, comp, sink, &lse );
	const Vec go = down( d_o, nq ), glse = down( d_lse, lse.size() );
	const double eo = rel( go, o ), el = rel( glse, lse );
	double e_empty = 0.0;   // the empty row: o = 0, lse = sink
	for ( int h = 0; h < heads; ++h ) {
		e_empty = std::max( e_empty, std::fabs( glse[static_cast<size_t>( empty ) * heads + h] - sink[h] ) );
		for ( int d = 0; d < D; ++d ) e_empty = std::max( e_empty, std::fabs( go[( static_cast<size_t>( empty ) * heads + h ) * D + d] ) );
	}
	const double eq = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_attn( A, v, kv, comp, sink ) ); }, qv, down( d_dq, nq ), fd_n );
	const double ek = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_attn( A, qv, v, comp, sink ) ); }, kv, added( d_dkv, dkv0 ), fd_n );
	const double ec = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_attn( A, qv, kv, v, sink ) ); }, comp, added( d_dcomp, dcomp0 ), fd_n );
	const double es = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_attn( A, qv, kv, comp, v ) ); }, sink, added( d_dsink, dsink0 ), fd_n );
	char line[240];
	std::snprintf( line, sizeof( line ), "attn lens %d+%d heads %d D %d keys %d+%d: o %.2e lse %.2e empty row %.1e, dq %.2e dkv %.2e dcomp %.2e dsink %.2e",
		lens[0], lens[1], heads, D, window, nc, eo, el, e_empty, eq, ek, ec, es );
	check( ok_glob && eo < 1e-5 && el < 1e-5 && e_empty < 1e-6 && eq < 1e-3 && ek < 1e-3 && ec < 1e-3 && es < 1e-3, line );
	for ( float* p : { d_q, d_kv, d_comp, d_sink, d_o, d_lse, d_R, d_dq, d_dkv, d_dcomp, d_dsink } ) cudaFree( p );
	for ( int* p : { d_pos, d_iw, d_ic, d_base } ) cudaFree( p );
}

void test_pool( const IVec& lens, int D, int ratio ) {
	const auto m = q::seq_map( lens, ratio );
	const int rows = total( lens ), nc = static_cast<int>( m.comp_row.size() );
	const size_t n = static_cast<size_t>( rows ) * D;
	const Vec kv = randv( n ), gate = randv( n, 2.0 ), Rg = randv( static_cast<size_t>( nc ) * D ), dk0 = randv( n ), dg0 = randv( n );
	float *d_kv = up( kv ), *d_g = up( gate ), *d_c = up( Vec( Rg.size(), 7.0 ) ), *d_R = up( Rg ), *d_dk = up( dk0 ), *d_dg = up( dg0 );
	int* d_row = upi( m.comp_row );
	q::pool_forward( d_kv, d_g, d_row, nc, D, ratio, d_c, nullptr );
	q::pool_backward( d_kv, d_g, d_row, nc, D, ratio, d_R, d_dk, d_dg, nullptr );
	const double ef = rel( down( d_c, Rg.size() ), h_pool( kv, gate, m.comp_row, D, ratio ) );
	const double ek = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_pool( v, gate, m.comp_row, D, ratio ) ); }, kv, added( d_dk, dk0 ) );
	const double eg = fd_rel( [&]( const Vec& v ) { return dot( Rg, h_pool( kv, v, m.comp_row, D, ratio ) ); }, gate, added( d_dg, dg0 ) );
	char line[200];
	std::snprintf( line, sizeof( line ), "pool lens %d%s D %d ratio %d (%d entries): forward %.2e, dkv %.2e, dgate %.2e", lens[0],
		lens.size() > 1 ? "+.." : "", D, ratio, nc, ef, ek, eg );
	check( ef < 1e-5 && ek < 1e-3 && eg < 1e-3, line );
	for ( float* p : { d_kv, d_g, d_c, d_R, d_dk, d_dg } ) cudaFree( p );
	cudaFree( d_row );
}

// Forward / backward timing at a training size: one 2048-row sequence, window 128, 512 picked compressed entries a row (fewer early on)
void bench( int rows, int heads, int window, int nc, int D ) {
	const auto m = q::seq_map( IVec{ rows }, 2 );
	const int ncomp = static_cast<int>( m.comp_row.size() );
	int* d_pos = upi( m.pos );
	int* d_iw = upi( IVec( static_cast<size_t>( rows ) * window ) );
	q::window_index( d_pos, rows, window, d_iw, nullptr );
	IVec ic( static_cast<size_t>( rows ) * nc, -1 );
	int full = 0;
	for ( int r = 0; r < rows; ++r ) {
		const int vis = ( m.pos[r] + 1 ) / 2;
		for ( int k = 0; k < std::min( vis, nc ); ++k ) ic[static_cast<size_t>( r ) * nc + k] = std::uniform_int_distribution<int>( 0, vis - 1 )( rng );
		full += std::min( vis, nc ) + std::min( m.pos[r] + 1, window );
	}
	int* d_ic = upi( ic );
	const size_t nq = static_cast<size_t>( rows ) * heads * D;
	float *d_q = up( randv( nq ) ), *d_kv = up( randv( static_cast<size_t>( rows ) * D ) ), *d_comp = up( randv( static_cast<size_t>( ncomp ) * D ) );
	float *d_sink = up( randv( heads ) ), *d_o = up( Vec( nq ) ), *d_lse = up( Vec( static_cast<size_t>( rows ) * heads ) ), *d_R = up( randv( nq ) );
	float *d_dq = up( Vec( nq ) ), *d_dkv = up( Vec( static_cast<size_t>( rows ) * D ) ), *d_dcomp = up( Vec( static_cast<size_t>( ncomp ) * D ) );
	float* d_dsink = up( Vec( heads ) );
	q::AttnArgs a;
	a.q = d_q;
	a.kv = d_kv;
	a.comp = d_comp;
	a.idx_win = d_iw;
	a.idx_comp = d_ic;
	a.sink = d_sink;
	a.rows = rows;
	a.heads = heads;
	a.D = D;
	a.n_win = window;
	a.n_comp = nc;
	a.scale = 1.0f / std::sqrt( static_cast<float>( D ) );
	cudaEvent_t e0, e1, e2;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	CUDA_CHECK( cudaEventCreate( &e2 ) );
	float tf = 1e30f, tb = 1e30f, tq = 1e30f;
	for ( int it = 0; it < 4; ++it ) {
		CUDA_CHECK( cudaEventRecord( e0 ) );
		q::attn_forward( a, d_o, d_lse, nullptr );
		CUDA_CHECK( cudaEventRecord( e1 ) );
		q::attn_backward( a, d_o, d_lse, d_R, d_dq, d_dkv, d_dcomp, d_dsink, nullptr );
		CUDA_CHECK( cudaEventRecord( e2 ) );
		CUDA_CHECK( cudaEventSynchronize( e2 ) );
		float f = 0.0f, b = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &f, e0, e1 ) );
		CUDA_CHECK( cudaEventElapsedTime( &b, e1, e2 ) );
		CUDA_CHECK( cudaEventRecord( e1 ) );   // dq only: the key gradients' atomics left out
		q::attn_backward( a, d_o, d_lse, d_R, d_dq, nullptr, nullptr, nullptr, nullptr );
		CUDA_CHECK( cudaEventRecord( e2 ) );
		CUDA_CHECK( cudaEventSynchronize( e2 ) );
		float g = 0.0f;
		CUDA_CHECK( cudaEventElapsedTime( &g, e1, e2 ) );
		if ( it > 0 ) {
			tf = std::min( tf, f );
			tb = std::min( tb, b );
			tq = std::min( tq, g );
		}
	}
	CUDA_CHECK( cudaGetLastError() );
	const double flops = 4.0 * heads * D * static_cast<double>( full );   // forward: scores + PV over the used keys
	std::printf( "  timing rows %d heads %d keys %d+%d D %d (%.0f used keys a row): forward %.2f ms (%.2f TFLOP/s), backward %.2f ms (dq only %.2f)\n",
		rows, heads, window, nc, D, static_cast<double>( full ) / rows, tf, flops / ( tf * 1e9 ), tb, tq );
	for ( float* p : { d_q, d_kv, d_comp, d_sink, d_o, d_lse, d_R, d_dq, d_dkv, d_dcomp, d_dsink } ) cudaFree( p );
	for ( int* p : { d_pos, d_iw, d_ic } ) cudaFree( p );
	cudaEventDestroy( e0 );
	cudaEventDestroy( e1 );
	cudaEventDestroy( e2 );
}

} // namespace

int main() {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	CUDA_CHECK( cudaSetDevice( 0 ) );
	std::printf( "(a) RoPE tables (precompute_freqs_cis, dim 64)\n" );
	test_table();
	std::printf( "(b) RoPE forward / inverse / backward on the last R dims\n" );
	test_rope( 7, 3, 64, 16, 1, false, false );
	test_rope( 7, 3, 64, 16, 1, true, false );
	test_rope( 9, 1, 64, 16, 2, false, true );
	test_rope( 5, 4, 512, 64, 1, true, true );
	test_rope( 5, 1, 512, 64, 2, false, true );
	std::printf( "(c) window lists and sequence maps\n" );
	test_window( { 40, 25 }, 8 );
	test_window( { 3, 130 }, 128 );
	std::printf( "(d) sparse attention with sink: forward, backward into q, window kv, compressed entries, sink\n" );
	test_attn( { 40, 25 }, 8, 6, 20, 64, 48 );
	test_attn( { 40, 25 }, 8, 0, 3, 128, 48 );
	test_attn( { 6, 5 }, 4, 3, 16, 512, 24 );
	std::printf( "(e) compressor pooling (softmax over the group per channel)\n" );
	test_pool( { 40, 25 }, 64, 2 );
	test_pool( { 7 }, 512, 2 );
	test_pool( { 13, 9 }, 64, 4 );
	std::printf( "(f) timing\n" );
	bench( 2048, 16, 128, 512, 512 );
	std::printf( "[%c] test_train_dsv41_attn: %d failure(s)\n", fails ? '-' : '+', fails );
	return fails ? 1 : 0;
}
