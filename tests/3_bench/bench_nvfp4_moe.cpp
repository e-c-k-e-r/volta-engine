// Fused NVFP4 routed-expert path (gate/up/SiLU + down + weighted sum, one row, 2 launches) on Flash-Next's expert shapes with synthetic weights:
// parity against the chained LinearNVFP4 calls, then time per layer (graph replay over 32 distinct route sets) as the number of local routes varies.
// Compare with bench_moe_routes (EXL3 trellis experts: ~141 us per layer at 10 local routes).
//   bench_nvfp4_moe            (BENCH_QWEN4=1: Qwen4-35B-A3B's shapes, hidden 2048, inter 512, 64 of 256 experts, top 8)
// BENCH_SHARED=1 (with BENCH_QWEN4): only the shared expert routed by the row kernels (NVFP4ExpertTable::sh_gate), four ranks of the same 64 experts
// at 1 / 2 / 5 / 8 rows: the owner (fewest distinct chosen experts) adds sigmoid( x . g ) times the shared expert to its routed output (against
// the chained LinearNVFP4 calls), the other ranks' outputs equal their routed-only output bit for bit, and every rank fills the rows' slots.
// BENCH_SHARED_DBG=1: each row's result, and the routed kernels on the wide routes with an empty slot against the routed-only call
#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/modules/nvfp4.h"
#include "engine/modules/nvfp4_moe.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static uint32_t g_seed = 12345u;
static uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return g_seed >> 8; }

int main() {
	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );
	pod::MemoryArena arena;
	ENGINE_ASSERT( engine::core::arena_create( arena, 0, 2ULL * 1024 * 1024 * 1024 ), "arena" );
	const bool q4 = std::getenv( "BENCH_QWEN4" ) != nullptr && std::atoi( std::getenv( "BENCH_QWEN4" ) ) != 0;
	const int H = q4 ? 2048 : 2560, I = q4 ? 512 : 640, E = q4 ? 64 : 128, K = q4 ? 8 : 10, SETS = 32, TOT = 4 * E;
	auto alloc_matrix = [&]( int k, int n, pod::TensorView& c, pod::TensorView& s ) {
		int cs[2] = { n, k / 2 }, ss[2] = { n, k / 16 };
		c = engine::core::arena_alloc_tensor( arena, pod::DType::UINT8, cs, 2 );
		s = engine::core::arena_alloc_tensor( arena, pod::DType::UINT8, ss, 2 );
		std::vector<uint8_t> hc( static_cast<size_t>( n ) * k / 2 ), hs( static_cast<size_t>( n ) * k / 16 );
		for ( auto& v : hc ) v = static_cast<uint8_t>( rnd() );
		for ( auto& v : hs ) v = static_cast<uint8_t>( 0x30 + ( rnd() & 7 ) );   // E4M3 scales around 0.5..1.5
		CUDA_CHECK( cudaMemcpy( c.data, hc.data(), hc.size(), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( s.data, hs.data(), hs.size(), cudaMemcpyHostToDevice ) );
	};
	std::vector<pod::TensorView> gc( E ), gs( E ), uc( E ), us( E ), dc( E ), ds( E );
	std::vector<const uint8_t*> pgc( E ), pgs( E ), puc( E ), pus( E ), pdc( E ), pds( E );
	std::vector<float> gg( E ), ug( E ), dg( E );
	for ( int e = 0; e < E; ++e ) {
		alloc_matrix( H, I, gc[e], gs[e] ); alloc_matrix( H, I, uc[e], us[e] ); alloc_matrix( I, H, dc[e], ds[e] );
		pgc[e] = gc[e].ptr<const uint8_t>(); pgs[e] = gs[e].ptr<const uint8_t>(); puc[e] = uc[e].ptr<const uint8_t>(); pus[e] = us[e].ptr<const uint8_t>();
		pdc[e] = dc[e].ptr<const uint8_t>(); pds[e] = ds[e].ptr<const uint8_t>();
		gg[e] = 0.004f + 0.0001f * ( e % 5 ); ug[e] = 0.005f; dg[e] = 0.006f;
	}
	auto upload = [&]( const void* p, size_t bytes ) { void* d = engine::core::arena_alloc( arena, bytes ); CUDA_CHECK( cudaMemcpy( d, p, bytes, cudaMemcpyHostToDevice ) ); return d; };
	engine::modules::NVFP4ExpertTable t;
	t.gate_c = static_cast<const uint8_t* const*>( upload( pgc.data(), E * sizeof( void* ) ) );
	t.gate_s = static_cast<const uint8_t* const*>( upload( pgs.data(), E * sizeof( void* ) ) );
	t.up_c = static_cast<const uint8_t* const*>( upload( puc.data(), E * sizeof( void* ) ) );
	t.up_s = static_cast<const uint8_t* const*>( upload( pus.data(), E * sizeof( void* ) ) );
	t.down_c = static_cast<const uint8_t* const*>( upload( pdc.data(), E * sizeof( void* ) ) );
	t.down_s = static_cast<const uint8_t* const*>( upload( pds.data(), E * sizeof( void* ) ) );
	t.gate_g = static_cast<const float*>( upload( gg.data(), E * sizeof( float ) ) );
	t.up_g = static_cast<const float*>( upload( ug.data(), E * sizeof( float ) ) );
	t.down_g = static_cast<const float*>( upload( dg.data(), E * sizeof( float ) ) );
	t.num_local = E; t.min_expert = 0; t.hidden = H; t.inter = I;

	std::vector<half> hx( H );
	for ( auto& v : hx ) v = __float2half( ( rnd() / 16777216.0f ) * 2.0f - 1.0f );
	half* x = static_cast<half*>( upload( hx.data(), H * sizeof( half ) ) );
	std::vector<half> hw( K );
	for ( auto& v : hw ) v = __float2half( 0.05f + 0.01f * ( rnd() % 10 ) );
	half* w = static_cast<half*>( upload( hw.data(), K * sizeof( half ) ) );
	int* idx = static_cast<int*>( engine::core::arena_alloc( arena, SETS * K * sizeof( int ) ) );
	half* hbuf = static_cast<half*>( engine::core::arena_alloc( arena, K * I * sizeof( half ) ) );
	float* partial = static_cast<float*>( engine::core::arena_alloc( arena, K * H * sizeof( float ) ) );
	int* disp = static_cast<int*>( engine::core::arena_alloc( arena, engine::modules::nvfp4_disp_ints( E ) * sizeof( int ) ) );
	int* counters = static_cast<int*>( engine::core::arena_alloc( arena, H / 32 * sizeof( int ) ) );
	half* out = static_cast<half*>( engine::core::arena_alloc( arena, H * sizeof( half ) ) );
	CUDA_CHECK( cudaMemset( counters, 0, H / 32 * sizeof( int ) ) );

	if ( q4 && std::getenv( "BENCH_SHARED" ) != nullptr ) {
		// the shared expert and its gate weight; table entry E of every rank
		pod::TensorView sgc, sgs, suc, sus, sdc, sds;
		alloc_matrix( H, I, sgc, sgs ); alloc_matrix( H, I, suc, sus ); alloc_matrix( I, H, sdc, sds );
		const float sgg = 0.0045f, sug = 0.005f, sdg = 0.006f;
		std::vector<half> hgw( H );
		for ( auto& v : hgw ) v = __float2half( ( ( rnd() / 16777216.0f ) * 2.0f - 1.0f ) * 0.05f );
		const half* gw = static_cast<const half*>( upload( hgw.data(), H * sizeof( half ) ) );
		auto with_sh = [&]( std::vector<const uint8_t*> v, const uint8_t* extra ) { v.push_back( extra ); return v; };
		auto with_shf = [&]( std::vector<float> v, float extra ) { v.push_back( extra ); return v; };
		engine::modules::NVFP4ExpertTable ts = t;
		ts.gate_c = static_cast<const uint8_t* const*>( upload( with_sh( pgc, sgc.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.gate_s = static_cast<const uint8_t* const*>( upload( with_sh( pgs, sgs.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.up_c = static_cast<const uint8_t* const*>( upload( with_sh( puc, suc.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.up_s = static_cast<const uint8_t* const*>( upload( with_sh( pus, sus.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.down_c = static_cast<const uint8_t* const*>( upload( with_sh( pdc, sdc.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.down_s = static_cast<const uint8_t* const*>( upload( with_sh( pds, sds.ptr<const uint8_t>() ).data(), ( E + 1 ) * sizeof( void* ) ) );
		ts.gate_g = static_cast<const float*>( upload( with_shf( gg, sgg ).data(), ( E + 1 ) * sizeof( float ) ) );
		ts.up_g = static_cast<const float*>( upload( with_shf( ug, sug ).data(), ( E + 1 ) * sizeof( float ) ) );
		ts.down_g = static_cast<const float*>( upload( with_shf( dg, sdg ).data(), ( E + 1 ) * sizeof( float ) ) );
		ts.num_local = E + 1;
		ts.sh_gate = gw;
		ts.sh_ranks = 4;
		const int W = K + 1, RM = 8;
		half* xs = static_cast<half*>( engine::core::arena_alloc( arena, RM * H * sizeof( half ) ) );
		int* is = static_cast<int*>( engine::core::arena_alloc( arena, RM * W * sizeof( int ) ) );
		half* ws = static_cast<half*>( engine::core::arena_alloc( arena, RM * W * sizeof( half ) ) );
		int* ir = static_cast<int*>( engine::core::arena_alloc( arena, RM * K * sizeof( int ) ) );
		half* wr = static_cast<half*>( engine::core::arena_alloc( arena, RM * K * sizeof( half ) ) );
		half* hb = static_cast<half*>( engine::core::arena_alloc( arena, RM * W * I * sizeof( half ) ) );
		float* pb = static_cast<float*>( engine::core::arena_alloc( arena, RM * W * H * sizeof( float ) ) );
		half* o1 = static_cast<half*>( engine::core::arena_alloc( arena, RM * H * sizeof( half ) ) );
		half* o2 = static_cast<half*>( engine::core::arena_alloc( arena, RM * H * sizeof( half ) ) );
		ts.sh_idx = is;
		ts.sh_wt = ws;
		// the shared expert's reference: the chained LinearNVFP4 calls of every row
		int xs2[2] = { RM, H }, is2[2] = { RM, I };
		pod::TensorView xv = pod::make_tensor_2d( xs, pod::DType::FP16, RM, H );
		pod::TensorView gv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is2, 2 );
		pod::TensorView uv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is2, 2 );
		pod::TensorView hv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is2, 2 );
		pod::TensorView ov = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs2, 2 );
		long bad = 0;
		for ( int R : { 1, 2, 5, 8 } ) {
			for ( int trial = 0; trial < 6; ++trial ) {
				std::vector<half> hxs( static_cast<size_t>( R ) * H );
				for ( auto& v : hxs ) v = __float2half( ( rnd() / 16777216.0f ) * 2.0f - 1.0f );
				CUDA_CHECK( cudaMemcpy( xs, hxs.data(), hxs.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
				// routes over 4 ranks of E experts, biased to a rank a trial so the owner varies
				std::vector<int> hk( static_cast<size_t>( R ) * K );
				std::vector<half> hwk( static_cast<size_t>( R ) * K );
				for ( int r = 0; r < R; ++r ) {
					bool used[1024] = {};
					for ( int k = 0; k < K; ++k ) {
						int e;
						do { e = ( rnd() % 3 == 0 ) ? ( trial % 4 ) * E + rnd() % E : rnd() % TOT; } while ( used[e] );
						used[e] = true;
						hk[r * K + k] = e;
						hwk[r * K + k] = __float2half( 0.05f + 0.01f * ( rnd() % 10 ) );
					}
				}
				int distinct[4] = {};
				{
					std::vector<char> seen( TOT, 0 );
					for ( int v : hk ) if ( !seen[v] ) { seen[v] = 1; ++distinct[v / E]; }
				}
				int owner = 0;
				for ( int rk = 1; rk < 4; ++rk ) if ( distinct[rk] < distinct[owner] ) owner = rk;
				// shared reference rows
				engine::modules::LinearNVFP4::forward( pod::make_tensor_2d( xs, pod::DType::FP16, R, H ), sgc, sgs, sgg, gv, stream );
				engine::modules::LinearNVFP4::forward( pod::make_tensor_2d( xs, pod::DType::FP16, R, H ), suc, sus, sug, uv, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				std::vector<half> hg( static_cast<size_t>( R ) * I ), hu( hg.size() ), hh( hg.size() ), hso( static_cast<size_t>( R ) * H );
				CUDA_CHECK( cudaMemcpy( hg.data(), gv.data, hg.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
				CUDA_CHECK( cudaMemcpy( hu.data(), uv.data, hu.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
				for ( size_t i = 0; i < hh.size(); ++i ) { const float g = __half2float( hg[i] ); hh[i] = __float2half( g / ( 1.f + std::exp( -g ) ) * __half2float( hu[i] ) ); }
				CUDA_CHECK( cudaMemcpy( hv.data, hh.data(), hh.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
				engine::modules::LinearNVFP4::forward( pod::make_tensor_2d( hv.data, pod::DType::FP16, R, I ), sdc, sds, sdg, ov, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				CUDA_CHECK( cudaMemcpy( hso.data(), ov.data, hso.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
				for ( int rk = 0; rk < 4; ++rk ) {
					engine::modules::NVFP4ExpertTable tr = t, trs = ts;
					tr.min_expert = trs.min_expert = rk * E;
					// routed only (K wide, the kernels' own dispatch)
					CUDA_CHECK( cudaMemcpy( ir, hk.data(), hk.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( wr, hwk.data(), hwk.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
					engine::modules::NVFP4MoE::forward_rows( tr, xs, ir, wr, R, K, hb, pb, disp, counters, nullptr, 0.0f, o1, stream );
					// with the shared slot (W wide; the router's dispatch built here as it builds it: the routed W-wide route indices)
					std::vector<int> hw_i( static_cast<size_t>( R ) * W, 0x7a7a7a7a );
					std::vector<half> hw_w( static_cast<size_t>( R ) * W, __float2half( 0.0f ) );
					std::vector<int> hd( engine::modules::nvfp4_disp_ints( E ), 0 );
					std::vector<std::vector<int>> lists( E );
					for ( int r = 0; r < R; ++r ) {
						for ( int k = 0; k < K; ++k ) {
							hw_i[r * W + k] = hk[r * K + k];
							hw_w[r * W + k] = hwk[r * K + k];
							const int le = hk[r * K + k] - rk * E;
							if ( le >= 0 && le < E ) lists[le].push_back( r * W + k );
						}
					}
					int nact = 0;
					for ( int le = 0; le < E; ++le ) {
						hd[MOE_NVFP4_DISP_HDR + le] = static_cast<int>( lists[le].size() );
						if ( !lists[le].empty() ) hd[MOE_NVFP4_DISP_HDR + E + nact++] = le;
						for ( size_t j = 0; j < lists[le].size(); ++j ) hd[MOE_NVFP4_DISP_HDR + 2 * E + le * MOE_NVFP4_ROWS + j] = lists[le][j];
					}
					hd[0] = nact;
					CUDA_CHECK( cudaMemcpy( disp, hd.data(), hd.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( is, hw_i.data(), hw_i.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
					CUDA_CHECK( cudaMemcpy( ws, hw_w.data(), hw_w.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
					if ( std::getenv( "BENCH_SHARED_DBG" ) ) {
						// the W-wide routes with an empty slot on the routed table: must equal the routed-only call
						std::vector<int> hw3( hw_i );
						for ( int r = 0; r < R; ++r ) hw3[r * W + K] = -1;
						CUDA_CHECK( cudaMemcpy( is, hw3.data(), hw3.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
						engine::modules::NVFP4MoE::forward_rows( tr, xs, is, ws, R, W, hb, pb, disp, counters, nullptr, 0.0f, o2, stream, R > 1 );
						CUDA_CHECK( cudaStreamSynchronize( stream ) );
						std::vector<half> a3( static_cast<size_t>( R ) * H ), b3( a3.size() );
						CUDA_CHECK( cudaMemcpy( a3.data(), o1, a3.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
						CUDA_CHECK( cudaMemcpy( b3.data(), o2, b3.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
						for ( int r = 0; r < R; ++r ) {
							long mm = 0;
							for ( int n = 0; n < H; ++n ) mm += __half_as_ushort( a3[static_cast<size_t>( r ) * H + n] ) != __half_as_ushort( b3[static_cast<size_t>( r ) * H + n] );
							if ( mm ) {
								std::printf( "    W-wide routed-only rank %d row %d: %ld halves differ; routes", rk, r, mm );
								for ( int k = 0; k < K; ++k ) std::printf( " %d", hk[r * K + k] );
								std::printf( "\n" );
							}
						}
						CUDA_CHECK( cudaMemcpy( disp, hd.data(), hd.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
						CUDA_CHECK( cudaMemcpy( is, hw_i.data(), hw_i.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
					}
					engine::modules::NVFP4MoE::forward_rows( trs, xs, is, ws, R, W, hb, pb, disp, counters, nullptr, 0.0f, o2, stream, R > 1 );
					CUDA_CHECK( cudaStreamSynchronize( stream ) );
					std::vector<half> a( static_cast<size_t>( R ) * H ), b( a.size() );
					CUDA_CHECK( cudaMemcpy( a.data(), o1, a.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( b.data(), o2, b.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( hw_i.data(), is, hw_i.size() * sizeof( int ), cudaMemcpyDeviceToHost ) );
					CUDA_CHECK( cudaMemcpy( hw_w.data(), ws, hw_w.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
					double worst = 1.0, maxd = 0.0;
					for ( int r = 0; r < R; ++r ) {
						bad += hw_i[r * W + K] != ( rk == owner ? rk * E + E : -1 );
						double dot = 0.0;
						for ( int n = 0; n < H; ++n ) dot += static_cast<double>( __half2float( hxs[static_cast<size_t>( r ) * H + n] ) ) * __half2float( hgw[n] );
						const float sw = __half2float( __float2half( static_cast<float>( 1.0 / ( 1.0 + std::exp( -dot ) ) ) ) );
						if ( rk != owner ) {
							long mm = 0;
							for ( int n = 0; n < H; ++n ) mm += __half_as_ushort( a[static_cast<size_t>( r ) * H + n] ) != __half_as_ushort( b[static_cast<size_t>( r ) * H + n] );
							if ( mm && std::getenv( "BENCH_SHARED_DBG" ) ) std::printf( "    rank %d row %d: %ld halves differ (slot %d)\n", rk, r, mm, hw_i[r * W + K] );
							bad += mm;
							continue;
						}
						if ( std::getenv( "BENCH_SHARED_DBG" ) ) {
							double d2 = 0, na = 0, nb = 0;
							for ( int n = 0; n < H; ++n ) {
								const size_t o = static_cast<size_t>( r ) * H + n;
								const double ref = __half2float( a[o] ) + static_cast<double>( sw ) * __half2float( hso[o] ), got = __half2float( b[o] );
								d2 += ref * got; na += ref * ref; nb += got * got;
							}
							std::printf( "    owner %d row %d: cosine %.6f slot %d w %.5f (ref %.5f)\n", rk, r, d2 / std::sqrt( na * nb ), hw_i[r * W + K], __half2float( hw_w[r * W + K] ), sw );
						}
						bad += std::abs( static_cast<int>( __half_as_ushort( __float2half( sw ) ) ) - static_cast<int>( __half_as_ushort( hw_w[r * W + K] ) ) ) > 1;
						double d2 = 0, na = 0, nb = 0;
						for ( int n = 0; n < H; ++n ) {
							const size_t o = static_cast<size_t>( r ) * H + n;
							const double ref = __half2float( a[o] ) + static_cast<double>( sw ) * __half2float( hso[o] ), got = __half2float( b[o] );
							d2 += ref * got; na += ref * ref; nb += got * got;
							maxd = std::fmax( maxd, std::fabs( ref - got ) );
						}
						worst = std::fmin( worst, d2 / std::sqrt( na * nb ) );
					}
					if ( rk == owner ) {
						bad += worst < 0.9999;
						std::printf( "  [shared] rows %d trial %d owner %d (distinct %d/%d/%d/%d): cosine %.6f, max |diff| %.4g\n", R, trial, owner, distinct[0], distinct[1],
							distinct[2], distinct[3], worst, maxd );
					}
				}
			}
		}
		std::printf( "[shared] %s (%ld mismatches)\n", bad == 0 ? "OK" : "FAIL", bad );
		return bad == 0 ? 0 : 1;
	}

	auto make_routes = [&]( int n ) {
		std::vector<int> hi( SETS * K );
		for ( int s = 0; s < SETS; ++s ) {
			bool used[E] = {};
			for ( int k = 0; k < K; ++k ) {
				int e;
				if ( k < n ) { do { e = rnd() % E; } while ( used[e] ); used[e] = true; }
				else e = E;   // another rank's expert
				hi[s * K + k] = e;
			}
		}
		CUDA_CHECK( cudaMemcpy( idx, hi.data(), hi.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
		return hi;
	};

	// Parity (10 local routes, first set) against LinearNVFP4 chains
	{
		auto hi = make_routes( K );
		engine::modules::NVFP4MoE::forward_rows( t, x, idx, w, 1, K, hbuf, partial, disp, counters, nullptr, 0.0f, out, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		std::vector<half> got( H );
		CUDA_CHECK( cudaMemcpy( got.data(), out, H * sizeof( half ), cudaMemcpyDeviceToHost ) );
		int xs[2] = { 1, H }, is[2] = { 1, I };
		pod::TensorView xv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
		pod::TensorView gv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is, 2 );
		pod::TensorView uv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is, 2 );
		pod::TensorView hv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, is, 2 );
		pod::TensorView ov = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, xs, 2 );
		CUDA_CHECK( cudaMemcpy( xv.data, hx.data(), H * sizeof( half ), cudaMemcpyHostToDevice ) );
		std::vector<float> ref( H, 0.f );
		std::vector<half> hg( I ), hu( I ), hh( I ), ho( H );
		for ( int k = 0; k < K; ++k ) {
			const int e = hi[k];
			engine::modules::LinearNVFP4::forward( xv, gc[e], gs[e], gg[e], gv, stream );
			engine::modules::LinearNVFP4::forward( xv, uc[e], us[e], ug[e], uv, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			CUDA_CHECK( cudaMemcpy( hg.data(), gv.data, I * sizeof( half ), cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( hu.data(), uv.data, I * sizeof( half ), cudaMemcpyDeviceToHost ) );
			for ( int i = 0; i < I; ++i ) { const float g = __half2float( hg[i] ); hh[i] = __float2half( g / ( 1.f + std::exp( -g ) ) * __half2float( hu[i] ) ); }
			CUDA_CHECK( cudaMemcpy( hv.data, hh.data(), I * sizeof( half ), cudaMemcpyHostToDevice ) );
			engine::modules::LinearNVFP4::forward( hv, dc[e], ds[e], dg[e], ov, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			CUDA_CHECK( cudaMemcpy( ho.data(), ov.data, H * sizeof( half ), cudaMemcpyDeviceToHost ) );
			for ( int n = 0; n < H; ++n ) ref[n] += __half2float( hw[k] ) * __half2float( ho[n] );
		}
		double dot = 0, na = 0, nb = 0, maxabs = 0;
		for ( int n = 0; n < H; ++n ) { const double a = ref[n], b = __half2float( got[n] ); dot += a * b; na += a * a; nb += b * b; maxabs = std::fmax( maxabs, std::fabs( a - b ) ); }
		std::printf( "[parity] cosine %.6f  max |diff| %.4g  (ref rms %.4g)\n", dot / std::sqrt( na * nb ), maxabs, std::sqrt( na / H ) );
	}

	// Multi-row: routes drawn from 4 ranks' experts (rank 0 owns the first E, the rest are skipped); rows > 1 against single-row calls, then time per layer
	for ( int R : { 2, 4, 8, 16, 64, 128, 256, 512 } ) {
		std::vector<half> hxr( static_cast<size_t>( R ) * H ), hwr( static_cast<size_t>( R ) * K );
		for ( auto& v : hxr ) v = __float2half( ( rnd() / 16777216.0f ) * 2.0f - 1.0f );
		for ( auto& v : hwr ) v = __float2half( 0.05f + 0.01f * ( rnd() % 10 ) );
		std::vector<int> hir( static_cast<size_t>( R ) * K );
		int local = 0;
		for ( int r = 0; r < R; ++r ) {
			bool used[1024] = {};
			for ( int k = 0; k < K; ++k ) {
				int e;
				do { e = rnd() % TOT; } while ( used[e] );
				used[e] = true;
				hir[r * K + k] = e;
				local += e < E ? 1 : 0;
			}
		}
		half* xr = static_cast<half*>( upload( hxr.data(), hxr.size() * sizeof( half ) ) );
		half* wr = static_cast<half*>( upload( hwr.data(), hwr.size() * sizeof( half ) ) );
		int* ir = static_cast<int*>( upload( hir.data(), hir.size() * sizeof( int ) ) );
		half* outr = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * H * sizeof( half ) ) );
		half* hb = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * K * I * sizeof( half ) ) );
		float* pb = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * K * H * sizeof( float ) ) );
		engine::modules::NVFP4MoE::forward_rows( t, xr, ir, wr, R, K, hb, pb, disp, counters, nullptr, 0.0f, outr, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		std::vector<half> got( static_cast<size_t>( R ) * H ), one( H );
		CUDA_CHECK( cudaMemcpy( got.data(), outr, got.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
		size_t bad = 0;
		for ( int r = 0; r < R; ++r ) {
			engine::modules::NVFP4MoE::forward_rows( t, xr + static_cast<size_t>( r ) * H, ir + r * K, wr + r * K, 1, K, hbuf, partial, disp, counters, nullptr, 0.0f, out, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			CUDA_CHECK( cudaMemcpy( one.data(), out, H * sizeof( half ), cudaMemcpyDeviceToHost ) );
			for ( int n = 0; n < H; ++n ) bad += __half_as_ushort( one[n] ) != __half_as_ushort( got[static_cast<size_t>( r ) * H + n] );
		}
		cudaGraph_t g;
		cudaGraphExec_t ex;
		CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
		for ( int s = 0; s < 16; ++s ) engine::modules::NVFP4MoE::forward_rows( t, xr, ir, wr, R, K, hb, pb, disp, counters, nullptr, 0.0f, outr, stream );
		CUDA_CHECK( cudaStreamEndCapture( stream, &g ) );
		CUDA_CHECK( cudaGraphInstantiate( &ex, g, nullptr, nullptr, 0 ) );
		CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		cudaEvent_t a0, a1;
		CUDA_CHECK( cudaEventCreate( &a0 ) );
		CUDA_CHECK( cudaEventCreate( &a1 ) );
		CUDA_CHECK( cudaEventRecord( a0, stream ) );
		for ( int i = 0; i < 20; ++i ) CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
		CUDA_CHECK( cudaEventRecord( a1, stream ) );
		CUDA_CHECK( cudaEventSynchronize( a1 ) );
		float ms = 0.f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, a0, a1 ) );
		std::printf( "  rows %2d: %d local routes, %7.1f us per layer, mismatching halves vs single-row calls: %zu\n", R, local, 1000.0 * ms / 20 / 16, bad );
		std::fflush( stdout );
		CUDA_CHECK( cudaGraphExecDestroy( ex ) );
		CUDA_CHECK( cudaGraphDestroy( g ) );
	}

	// Tiled path (prefill windows): R rows against forward_rows over 512-row slices, then both timed per layer
	{
		const int RMAX = 4096;
		half* xr = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * H * sizeof( half ) ) );
		half* wr = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * K * sizeof( half ) ) );
		int* ir = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * K * sizeof( int ) ) );
		half* o_ref = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * H * sizeof( half ) ) );
		half* o_t = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * H * sizeof( half ) ) );
		half* hb = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( 512 ) * K * I * sizeof( half ) ) );
		float* pb = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( 512 ) * K * H * sizeof( float ) ) );
		half* hb_t = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * K * I * sizeof( half ) ) );
		half* p16 = static_cast<half*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * K * H * sizeof( half ) ) );
		int* sorted = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( RMAX ) * K * sizeof( int ) ) );
		int* tiles = static_cast<int*>( engine::core::arena_alloc( arena, 4 * static_cast<size_t>( engine::modules::nvfp4_tiles_max( RMAX, K, E ) ) * sizeof( int ) ) );
		int* hdr = static_cast<int*>( engine::core::arena_alloc( arena, 4 * sizeof( int ) ) );
		std::vector<half> hxr( static_cast<size_t>( RMAX ) * H ), hwr( static_cast<size_t>( RMAX ) * K );
		for ( auto& v : hxr ) v = __float2half( ( rnd() / 16777216.0f ) * 2.0f - 1.0f );
		for ( auto& v : hwr ) v = __float2half( 0.05f + 0.01f * ( rnd() % 10 ) );
		CUDA_CHECK( cudaMemcpy( xr, hxr.data(), hxr.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( wr, hwr.data(), hwr.size() * sizeof( half ), cudaMemcpyHostToDevice ) );
		std::vector<int> hir( static_cast<size_t>( RMAX ) * K );
		for ( int r = 0; r < RMAX; ++r ) {
			bool used[1024] = {};
			for ( int k = 0; k < K; ++k ) {
				int e;
				do { e = rnd() % TOT; } while ( used[e] );
				used[e] = true;
				hir[static_cast<size_t>( r ) * K + k] = e;
			}
		}
		CUDA_CHECK( cudaMemcpy( ir, hir.data(), hir.size() * sizeof( int ), cudaMemcpyHostToDevice ) );
		auto rows_path = [&]( int R ) {
			for ( int s0 = 0; s0 < R; s0 += 512 )
				engine::modules::NVFP4MoE::forward_rows( t, xr + static_cast<size_t>( s0 ) * H, ir + static_cast<size_t>( s0 ) * K, wr + static_cast<size_t>( s0 ) * K,
					MIN( 512, R - s0 ), K, hb, pb, disp, counters, nullptr, 0.0f, o_ref + static_cast<size_t>( s0 ) * H, stream );
		};
		auto tiled_path = [&]( int R ) {
			engine::modules::NVFP4MoE::forward_tiled( t, xr, ir, wr, R, K, hb_t, p16, sorted, tiles, hdr, nullptr, 0.0f, o_t, stream );
		};
		auto time_it = [&]( auto&& body, int reps ) {
			cudaGraph_t g;
			cudaGraphExec_t ex;
			CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
			for ( int i = 0; i < reps; ++i ) body();
			CUDA_CHECK( cudaStreamEndCapture( stream, &g ) );
			CUDA_CHECK( cudaGraphInstantiate( &ex, g, nullptr, nullptr, 0 ) );
			CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			cudaEvent_t a0, a1;
			CUDA_CHECK( cudaEventCreate( &a0 ) );
			CUDA_CHECK( cudaEventCreate( &a1 ) );
			CUDA_CHECK( cudaEventRecord( a0, stream ) );
			for ( int i = 0; i < 5; ++i ) CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
			CUDA_CHECK( cudaEventRecord( a1, stream ) );
			CUDA_CHECK( cudaEventSynchronize( a1 ) );
			float ms = 0.f;
			CUDA_CHECK( cudaEventElapsedTime( &ms, a0, a1 ) );
			CUDA_CHECK( cudaGraphExecDestroy( ex ) );
			CUDA_CHECK( cudaGraphDestroy( g ) );
			return 1000.0 * ms / 5 / reps;
		};
		for ( int R : { 64, 128, 256, 512, 1024, 2048, 4096 } ) {
			rows_path( R );
			tiled_path( R );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );
			std::vector<half> a( static_cast<size_t>( R ) * H ), b( static_cast<size_t>( R ) * H );
			CUDA_CHECK( cudaMemcpy( a.data(), o_ref, a.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
			CUDA_CHECK( cudaMemcpy( b.data(), o_t, b.size() * sizeof( half ), cudaMemcpyDeviceToHost ) );
			double dot = 0, na = 0, nb = 0, maxabs = 0;
			size_t differ = 0;
			for ( size_t i = 0; i < a.size(); ++i ) {
				const double u = __half2float( a[i] ), v = __half2float( b[i] );
				dot += u * v; na += u * u; nb += v * v; maxabs = std::fmax( maxabs, std::fabs( u - v ) );
				differ += __half_as_ushort( a[i] ) != __half_as_ushort( b[i] );
			}
			int local = 0;
			for ( int i = 0; i < R * K; ++i ) local += hir[i] < E ? 1 : 0;
			const double us_rows = time_it( [&]() { rows_path( R ); }, 4 ), us_tiled = time_it( [&]() { tiled_path( R ); }, 4 );
			std::printf( "  tiled rows %4d: %5d local routes, rows path %8.1f us, tiled %8.1f us (%.2fx); vs rows: cosine %.7f, max |diff| %.3g (rms %.3g), %.1f%% of halves differ\n",
				R, local, us_rows, us_tiled, us_rows / us_tiled, dot / std::sqrt( na * nb ), maxabs, std::sqrt( na / a.size() ), 100.0 * differ / a.size() );
			std::fflush( stdout );
		}
	}

	cudaEvent_t e0, e1;
	CUDA_CHECK( cudaEventCreate( &e0 ) );
	CUDA_CHECK( cudaEventCreate( &e1 ) );
	const double expert_bytes = 3.0 * H * I * ( 0.5 + 1.0 / 16.0 );
	std::printf( "[*] one expert: %.2f MB (codes + scales)\n", expert_bytes / 1e6 );
	for ( int n : { 1, 2, 4, 6, 8, 10 } ) {
		make_routes( n );
		cudaGraph_t g;
		cudaGraphExec_t ex;
		CUDA_CHECK( cudaStreamBeginCapture( stream, cudaStreamCaptureModeGlobal ) );
		for ( int s = 0; s < SETS; ++s ) engine::modules::NVFP4MoE::forward_rows( t, x, idx + s * K, w, 1, K, hbuf, partial, disp, counters, nullptr, 0.0f, out, stream );
		CUDA_CHECK( cudaStreamEndCapture( stream, &g ) );
		CUDA_CHECK( cudaGraphInstantiate( &ex, g, nullptr, nullptr, 0 ) );
		CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		CUDA_CHECK( cudaEventRecord( e0, stream ) );
		const int iters = 20;
		for ( int i = 0; i < iters; ++i ) CUDA_CHECK( cudaGraphLaunch( ex, stream ) );
		CUDA_CHECK( cudaEventRecord( e1, stream ) );
		CUDA_CHECK( cudaEventSynchronize( e1 ) );
		float ms = 0.f;
		CUDA_CHECK( cudaEventElapsedTime( &ms, e0, e1 ) );
		const double us = 1000.0 * ms / iters / SETS;
		std::printf( "  %2d local routes: %6.1f us per layer, %5.2f us per route, %4.0f GB/s\n", n, us, us / n, n * expert_bytes / ( us * 1e-6 ) / 1e9 );
		CUDA_CHECK( cudaGraphExecDestroy( ex ) );
		CUDA_CHECK( cudaGraphDestroy( g ) );
	}
	return 0;
}
