// The CPU NVFP4 expert (kernels/cpu/nvfp4_linear + runtime/cpu_experts) against the GPU NVFP4 MoE kernel on the same random weights and inputs;
// then the experts cut over four ranks (expert_shard: Qwen4-35B-A3B's shapes, every rank 128 of each expert's 512 intermediate columns): the
// ranks' NVFP4MoE::forward_slices summed against the CPU's whole experts, and every row alone against its row of the call (bit for bit).
// Needs a GPU, no model files.
#include "engine/config.h"
#include "engine/modules/nvfp4_moe.h"
#include "engine/runtime/cpu_experts.h"
#include "engine/kernels/cpu/nvfp4_linear.h"
#include "engine/kernels/cpu/cpu_util.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

using namespace engine::cpu_moe;
using namespace engine::kernels::cpu;
static std::mt19937 g_rng( 11 );
static float rnd() { return std::uniform_real_distribution<float>( -1.0f, 1.0f )( g_rng ); }
#define CU( x ) do { cudaError_t e_ = ( x ); if ( e_ != cudaSuccess ) { std::printf( "CUDA error %s at %d\n", cudaGetErrorString( e_ ), __LINE__ ); std::exit( 1 ); } } while ( 0 )

struct Fp4 { std::vector<uint8_t> codes, scales; float gs; };
static Fp4 make_fp4( int k, int n ) {
	Fp4 m; m.gs = 0.01f + 0.005f * rnd();
	m.codes.resize( static_cast<size_t>( n / 32 ) * ( k / 16 ) * 32 * 8 );
	m.scales.resize( static_cast<size_t>( n / 32 ) * ( k / 16 ) * 32 );
	for ( auto& c : m.codes ) c = static_cast<uint8_t>( g_rng() );
	for ( auto& c : m.scales ) c = static_cast<uint8_t>( 0x28 + g_rng() % 0x18 );
	return m;
}
template <class T> static T* up( const std::vector<T>& v ) { T* d; CU( cudaMalloc( &d, v.size() * sizeof( T ) ) ); CU( cudaMemcpy( d, v.data(), v.size() * sizeof( T ), cudaMemcpyHostToDevice ) ); return d; }

// rank r of parts: a matrix's output tiles [r n / parts, ...) (gate / up rows) or every tile's K groups [r k / parts, ...) (down columns)
static Fp4 slice_n( const Fp4& m, int k, int n, int r, int parts ) {
	Fp4 s; s.gs = m.gs;
	const size_t tile_c = static_cast<size_t>( k / 16 ) * 32 * 8, tile_s = static_cast<size_t>( k / 16 ) * 32, t0 = static_cast<size_t>( r ) * ( n / 32 / parts ), tn = n / 32 / parts;
	s.codes.assign( m.codes.begin() + t0 * tile_c, m.codes.begin() + ( t0 + tn ) * tile_c );
	s.scales.assign( m.scales.begin() + t0 * tile_s, m.scales.begin() + ( t0 + tn ) * tile_s );
	return s;
}
static Fp4 slice_k( const Fp4& m, int k, int n, int r, int parts ) {
	Fp4 s; s.gs = m.gs;
	const int G = k / 16, gn = G / parts, g0 = r * gn;
	for ( int t = 0; t < n / 32; ++t ) {
		const size_t c0 = ( static_cast<size_t>( t ) * G + g0 ) * 32 * 8, s0 = ( static_cast<size_t>( t ) * G + g0 ) * 32;
		s.codes.insert( s.codes.end(), m.codes.begin() + c0, m.codes.begin() + c0 + static_cast<size_t>( gn ) * 32 * 8 );
		s.scales.insert( s.scales.end(), m.scales.begin() + s0, m.scales.begin() + s0 + static_cast<size_t>( gn ) * 32 );
	}
	return s;
}

static int sliced_experts() {
	const int H = 2048, I = 512, E = 5, topk = 4, P = 4, IS = I / P;
	std::vector<Fp4> g, u, d;
	for ( int e = 0; e < E; ++e ) { g.push_back( make_fp4( H, I ) ); u.push_back( make_fp4( H, I ) ); d.push_back( make_fp4( I, H ) ); }
	engine::modules::NVFP4ExpertTable t[P];
	for ( int r = 0; r < P; ++r ) {
		std::vector<const uint8_t*> gc, gs, uc, us, dc, ds;
		std::vector<float> gg, ug, dg;
		for ( int e = 0; e < E; ++e ) {
			const Fp4 sg = slice_n( g[e], H, I, r, P ), su = slice_n( u[e], H, I, r, P ), sd = slice_k( d[e], I, H, r, P );
			gc.push_back( up( sg.codes ) ); gs.push_back( up( sg.scales ) ); uc.push_back( up( su.codes ) ); us.push_back( up( su.scales ) );
			dc.push_back( up( sd.codes ) ); ds.push_back( up( sd.scales ) );
			gg.push_back( g[e].gs ); ug.push_back( u[e].gs ); dg.push_back( d[e].gs );
		}
		t[r] = {};
		t[r].gate_c = reinterpret_cast<const uint8_t* const*>( up( gc ) ); t[r].gate_s = reinterpret_cast<const uint8_t* const*>( up( gs ) );
		t[r].up_c = reinterpret_cast<const uint8_t* const*>( up( uc ) ); t[r].up_s = reinterpret_cast<const uint8_t* const*>( up( us ) );
		t[r].down_c = reinterpret_cast<const uint8_t* const*>( up( dc ) ); t[r].down_s = reinterpret_cast<const uint8_t* const*>( up( ds ) );
		t[r].gate_g = up( gg ); t[r].up_g = up( ug ); t[r].down_g = up( dg );
		t[r].num_local = E; t[r].min_expert = 0; t[r].hidden = H; t[r].inter = IS;
	}
	std::vector<std::unique_ptr<Nvfp4Linear>> lin;
	std::vector<Expert> ex( E );
	for ( int e = 0; e < E; ++e ) {
		lin.emplace_back( new Nvfp4Linear( g[e].codes.data(), g[e].scales.data(), g[e].gs, H, I ) );
		lin.emplace_back( new Nvfp4Linear( u[e].codes.data(), u[e].scales.data(), u[e].gs, H, I ) );
		lin.emplace_back( new Nvfp4Linear( d[e].codes.data(), d[e].scales.data(), d[e].gs, I, H ) );
		ex[e].gate = lin[3 * e].get(); ex[e].up = lin[3 * e + 1].get(); ex[e].down = lin[3 * e + 2].get();
	}
	Pool pool( 4, {} );
	Scratch sc;
	int fails = 0;
	for ( int rows : { 1, 3, 8, 16 } ) {
		std::vector<half> hx( static_cast<size_t>( rows ) * H ), hw( static_cast<size_t>( rows ) * topk );
		std::vector<int> idx( static_cast<size_t>( rows ) * topk );
		for ( auto& v : hx ) v = __float2half( rnd() * 2 );
		for ( int r = 0; r < rows; ++r ) for ( int k = 0; k < topk; ++k ) { idx[r * topk + k] = ( k + r ) % E; hw[r * topk + k] = __float2half( 0.3f + 0.1f * k ); }
		half *dx, *dw, *dh, *dout, *dout1; int *didx, *ddisp, *dctr; float* dpart;
		dx = up( hx ); dw = up( hw ); didx = up( idx );
		CU( cudaMalloc( &dh, static_cast<size_t>( rows ) * topk * IS * 2 ) ); CU( cudaMalloc( &dpart, static_cast<size_t>( rows ) * topk * H * 4 ) );
		CU( cudaMalloc( &ddisp, engine::modules::nvfp4_disp_ints( E ) * 4 ) ); CU( cudaMalloc( &dctr, ( H / 32 ) * 4 ) ); CU( cudaMemset( dctr, 0, ( H / 32 ) * 4 ) );
		CU( cudaMalloc( &dout, static_cast<size_t>( rows ) * H * 2 ) ); CU( cudaMalloc( &dout1, static_cast<size_t>( H ) * 2 ) );
		std::vector<float> gpu( static_cast<size_t>( rows ) * H, 0.0f );
		std::vector<half> o( static_cast<size_t>( rows ) * H ), o1( H );
		int alone = 0;
		for ( int r = 0; r < P; ++r ) {
			engine::modules::NVFP4MoE::forward_slices( t[r], dx, didx, dw, rows, topk, dh, dpart, ddisp, dctr, nullptr, 0.0f, dout, nullptr );
			CU( cudaMemcpy( o.data(), dout, o.size() * 2, cudaMemcpyDeviceToHost ) );
			for ( size_t i = 0; i < o.size(); ++i ) gpu[i] += __half2float( o[i] );
			for ( int row = 0; row < rows && rows > 1; ++row ) {
				engine::modules::NVFP4MoE::forward_slices( t[r], dx + static_cast<size_t>( row ) * H, didx + row * topk, dw + row * topk, 1, topk, dh, dpart, ddisp, dctr, nullptr,
					0.0f, dout1, nullptr );
				CU( cudaMemcpy( o1.data(), dout1, H * 2, cudaMemcpyDeviceToHost ) );
				for ( int c = 0; c < H; ++c ) alone += __half_as_ushort( o1[c] ) != __half_as_ushort( o[static_cast<size_t>( row ) * H + c] );
			}
		}
		std::vector<float> cpu( static_cast<size_t>( rows ) * H, 0.0f );
		for ( int r = 0; r < rows; ++r )
			for ( int k = 0; k < topk; ++k ) {
				std::vector<uint16_t> xh( H );
				std::memcpy( xh.data(), &hx[static_cast<size_t>( r ) * H], H * 2 );
				float w = __half2float( hw[r * topk + k] );
				std::vector<float> oc( H, 0.0f );
				expert_forward( pool, ex[idx[r * topk + k]], 1, xh.data(), &w, oc.data(), sc, 0.0f );
				for ( int c = 0; c < H; ++c ) cpu[static_cast<size_t>( r ) * H + c] += oc[c];
			}
		double num = 0, den = 0;
		for ( size_t i = 0; i < cpu.size(); ++i ) { num += ( gpu[i] - cpu[i] ) * ( gpu[i] - cpu[i] ); den += static_cast<double>( gpu[i] ) * gpu[i]; }
		const double rel = std::sqrt( num / ( den + 1e-30 ) );
		std::printf( "sliced rows %d: 4 ranks' slices vs CPU whole experts relative error %.4g, rows alone differing halves %d\n", rows, rel, alone );
		if ( !( rel < 5e-3 ) || alone != 0 ) ++fails;
	}
	return fails;
}

int main() {
	const int H = 2560, I = 640, E = 3, topk = 3;
	std::vector<Fp4> g, u, d;
	for ( int e = 0; e < E; ++e ) { g.push_back( make_fp4( H, I ) ); u.push_back( make_fp4( H, I ) ); d.push_back( make_fp4( I, H ) ); }
	std::vector<const uint8_t*> gc, gs, uc, us, dc, ds;
	std::vector<float> gg, ug, dg;
	for ( int e = 0; e < E; ++e ) {
		gc.push_back( up( g[e].codes ) ); gs.push_back( up( g[e].scales ) ); uc.push_back( up( u[e].codes ) ); us.push_back( up( u[e].scales ) );
		dc.push_back( up( d[e].codes ) ); ds.push_back( up( d[e].scales ) );
		gg.push_back( g[e].gs ); ug.push_back( u[e].gs ); dg.push_back( d[e].gs );
	}
	engine::modules::NVFP4ExpertTable t = {};
	t.gate_c = reinterpret_cast<const uint8_t* const*>( up( gc ) ); t.gate_s = reinterpret_cast<const uint8_t* const*>( up( gs ) );
	t.up_c = reinterpret_cast<const uint8_t* const*>( up( uc ) ); t.up_s = reinterpret_cast<const uint8_t* const*>( up( us ) );
	t.down_c = reinterpret_cast<const uint8_t* const*>( up( dc ) ); t.down_s = reinterpret_cast<const uint8_t* const*>( up( ds ) );
	t.gate_g = up( gg ); t.up_g = up( ug ); t.down_g = up( dg );
	t.num_local = E; t.min_expert = 0; t.hidden = H; t.inter = I;
	int fails = 0;
	for ( int rows : { 1, 4, 8, 16, 32 } ) {
		std::vector<half> hx( static_cast<size_t>( rows ) * H ), hw( static_cast<size_t>( rows ) * topk );
		std::vector<int> idx( static_cast<size_t>( rows ) * topk );
		for ( auto& v : hx ) v = __float2half( rnd() * 2 );
		for ( int r = 0; r < rows; ++r ) for ( int k = 0; k < topk; ++k ) { idx[r * topk + k] = ( k + r ) % E; hw[r * topk + k] = __float2half( 0.3f + 0.1f * k ); }
		half *dx, *dw, *dh, *dout; int *didx, *ddisp, *dctr; float* dpart;
		CU( cudaMalloc( &dx, hx.size() * 2 ) ); CU( cudaMemcpy( dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice ) );
		CU( cudaMalloc( &dw, hw.size() * 2 ) ); CU( cudaMemcpy( dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice ) );
		didx = up( idx );
		CU( cudaMalloc( &dh, static_cast<size_t>( rows ) * topk * I * 2 ) ); CU( cudaMalloc( &dpart, static_cast<size_t>( rows ) * topk * H * 4 ) );
		CU( cudaMalloc( &ddisp, engine::modules::nvfp4_disp_ints( E ) * 4 ) ); CU( cudaMalloc( &dctr, ( H / 32 ) * 4 ) ); CU( cudaMemset( dctr, 0, ( H / 32 ) * 4 ) );
		CU( cudaMalloc( &dout, static_cast<size_t>( rows ) * H * 2 ) );
		engine::modules::NVFP4MoE::forward_rows( t, dx, didx, dw, rows, topk, dh, dpart, ddisp, dctr, nullptr, 0.0f, dout, nullptr );
		CU( cudaDeviceSynchronize() );
		std::vector<half> gpu( static_cast<size_t>( rows ) * H );
		CU( cudaMemcpy( gpu.data(), dout, gpu.size() * 2, cudaMemcpyDeviceToHost ) );
		// CPU
		std::vector<std::unique_ptr<Nvfp4Linear>> lin;
		std::vector<Expert> ex( E );
		for ( int e = 0; e < E; ++e ) {
			lin.emplace_back( new Nvfp4Linear( g[e].codes.data(), g[e].scales.data(), g[e].gs, H, I ) );
			lin.emplace_back( new Nvfp4Linear( u[e].codes.data(), u[e].scales.data(), u[e].gs, H, I ) );
			lin.emplace_back( new Nvfp4Linear( d[e].codes.data(), d[e].scales.data(), d[e].gs, I, H ) );
			ex[e].gate = lin[3 * e].get(); ex[e].up = lin[3 * e + 1].get(); ex[e].down = lin[3 * e + 2].get();
		}
		Pool pool( 4, {} );
		Scratch sc;
		std::vector<float> cpu( static_cast<size_t>( rows ) * H, 0.0f );
		for ( int r = 0; r < rows; ++r )
			for ( int k = 0; k < topk; ++k ) {
				std::vector<uint16_t> xh( H );
				std::memcpy( xh.data(), &hx[static_cast<size_t>( r ) * H], H * 2 );
				float w = __half2float( hw[r * topk + k] );
				std::vector<float> o( H, 0.0f );
				expert_forward( pool, ex[idx[r * topk + k]], 1, xh.data(), &w, o.data(), sc, 0.0f );
				for ( int c = 0; c < H; ++c ) cpu[static_cast<size_t>( r ) * H + c] += o[c];
			}
		double num = 0, den = 0, gnum = 0;
		for ( size_t i = 0; i < cpu.size(); ++i ) { const double a = __half2float( gpu[i] ); num += ( a - cpu[i] ) * ( a - cpu[i] ); den += a * a; }
		(void) gnum;
		const double rel = std::sqrt( num / ( den + 1e-30 ) );
		unsigned long long fnv = 1469598103934665603ull;   // the GPU output's bits (to compare builds)
		for ( const half& v : gpu ) { uint16_t b; std::memcpy( &b, &v, 2 ); fnv = ( fnv ^ b ) * 1099511628211ull; }
		std::printf( "rows %d: CPU vs GPU relative error %.4g, output hash %016llx\n", rows, rel, fnv );
		if ( !( rel < 5e-3 ) ) ++fails;
	}
	fails += sliced_experts();
	std::printf( fails ? "%d FAILED\n" : "all passed\n", fails );
	return fails ? 1 : 0;
}
