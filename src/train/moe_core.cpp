// The shared implementation of the GLM-5.3-Flash and DeepSeek-V4.1-Flash training models (moe_core.h, engine/train/moe_model.h) and the
// token embeddings.
#include "moe_core.h"
#include "engine/core/log.h"
#include "engine/train/dsv41_misc.h"
#include "engine/train/glm5_mhc.h"
#include "engine/train/glm5_moe.h"
#include "reconstruct.cuh"
#include "exl3_vl.cuh"
#include <cuda_fp16.h>
#if defined( ENGINE_HAVE_NCCL )
#include <nccl.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace engine::train {

namespace q4 = engine::train::qwen4_exp;

// A failed check names the model (the message built only on failure)
#define CORE_CHECK( cond, what ) ENGINE_ASSERT( cond, ( who + ": " what ).c_str() )

#if defined( ENGINE_HAVE_NCCL )
#define CORE_NCCL( x ) \
	do { \
		const ncclResult_t r_ = ( x ); \
		CORE_CHECK( r_ == ncclSuccess, "an NCCL call failed" ); \
	} while ( 0 )
#endif

MoeCore::MoeCore() = default;

MoeCore::~MoeCore() {
	cudaSetDevice( device );
	if ( st ) cudaStreamSynchronize( st );
	if ( cst ) cudaStreamSynchronize( cst );
	state.release();
	ws.release();
	for ( ParamPool* P : { &shared_p, &own_p, &frozen_p, &norm_p } ) P->release();
	for ( Stage& s : stage ) {
		if ( s.base ) cudaFree( s.base );
		if ( s.ready ) cudaEventDestroy( s.ready );
		if ( s.done ) cudaEventDestroy( s.done );
	}
	if ( up_host ) cudaFreeHost( up_host );
	engine::core::arena_destroy( arena );
	engine::core::arena_destroy( host_codes );
	if ( cst ) cudaStreamDestroy( cst );
	if ( st ) cudaStreamDestroy( st );
}

void MoeCore::upload( const void* src, size_t bytes, void* dst ) {
	const size_t at = ( up_off + 15 ) / 16 * 16;
	if ( at + bytes > up_cap ) {
		// grown before anything of this call is written past the old room (the uploads queued so far read it: wait for them)
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		if ( up_host ) CUDA_CHECK( cudaFreeHost( up_host ) );
		up_cap = std::max<size_t>( 2 * ( at + bytes ), 1 << 20 );
		CUDA_CHECK( cudaHostAlloc( reinterpret_cast<void**>( &up_host ), up_cap, cudaHostAllocMapped | cudaHostAllocPortable ) );
	}
	std::memcpy( up_host + at, src, bytes );
	void* mapped = nullptr;
	CUDA_CHECK( cudaHostGetDevicePointer( &mapped, up_host + at, 0 ) );
	glm5_next::upload_words( mapped, dst, ( bytes + 3 ) / 4 * 4, st );
	up_off = at + bytes;
}

// ---- timing ----

void MoeCore::phase( const char* name ) {
	if ( !timing ) return;
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	const auto now = std::chrono::steady_clock::now();
	times[name] += std::chrono::duration<double>( now - t_mark ).count();
	t_mark = now;
}

void MoeCore::mark_start() {
	if ( !timing ) return;
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	t_mark = std::chrono::steady_clock::now();
}

// ---- collectives ----

const float* MoeCore::gather( const float* mine, size_t per_rank ) {
	if ( ranks == 1 ) return mine;
	float* all = ws.f( per_rank * ranks );
#if defined( ENGINE_HAVE_NCCL )
	collective( [&] { CORE_NCCL( ncclAllGather( mine, all, per_rank, ncclFloat, static_cast<ncclComm_t>( comm ), st ) ); } );
#endif
	return all;
}

float* MoeCore::reduce_rows( float* part, size_t per_rank ) {
	if ( ranks == 1 ) return part;
	float* mine = ws.f( per_rank );
#if defined( ENGINE_HAVE_NCCL )
	collective( [&] { CORE_NCCL( ncclReduceScatter( part, mine, per_rank, ncclFloat, ncclSum, static_cast<ncclComm_t>( comm ), st ) ); } );
#endif
	return mine;
}

void MoeCore::sum_ranks( float* buf, size_t n ) {
	if ( ranks == 1 || n == 0 ) return;
#if defined( ENGINE_HAVE_NCCL )
	collective( [&] { CORE_NCCL( ncclAllReduce( buf, buf, n, ncclFloat, ncclSum, static_cast<ncclComm_t>( comm ), st ) ); } );
#endif
}

void MoeCore::bcast_ints( int* buf, size_t n ) {
	if ( ranks == 1 ) return;
#if defined( ENGINE_HAVE_NCCL )
	collective( [&] { CORE_NCCL( ncclBroadcast( buf, buf, n, ncclInt32, 0, static_cast<ncclComm_t>( comm ), st ) ); } );
#endif
}

// ---- loading ----

bool MoeCore::tp_supported( int ranks ) {
#if !defined( ENGINE_HAVE_NCCL )
	if ( ranks > 1 ) {
		LOG_ERROR( "[train] tensor-parallel training needs NCCL" );
		return false;
	}
#endif
	return true;
}

bool MoeCore::open( const std::string& dir, int first_layer, int last_layer, int n_layers, int dev, int rows, int rank_, int ranks_, void* comm_ ) {
	device = dev;
	first = first_layer;
	max_rows = rows;
	rank = rank_;
	ranks = ranks_;
	comm = comm_;
	CUDA_CHECK( cudaSetDevice( dev ) );
	CUDA_CHECK( cudaStreamCreateWithFlags( &st, cudaStreamNonBlocking ) );
	blas = std::make_unique<Blas>( st );
	if ( !repo.open( dir.c_str() ) ) return false;
	head = last_layer == n_layers;
	e0 = experts * rank / ranks;
	e1 = experts * ( rank + 1 ) / ranks;
	return true;
}

void MoeCore::plan_host_layers( int last_layer, const std::vector<int>& moe_layers, const char* what ) {
	host_layer.assign( static_cast<size_t>( last_layer - first ), false );
	if ( !expert_host || moe_layers.empty() ) return;
	size_t per = 0;   // a layer's codes of this rank's experts
	for ( int e = e0; e < e1; ++e )
		for ( const char* p : expert_kinds )
			per += ( repo.trellis_bytes( ( ffn_prefix( moe_layers[0] ) + ".experts." + std::to_string( e ) + "." + p ).c_str() ) + 255 ) / 256 * 256;
	const int M = static_cast<int>( moe_layers.size() );
	const int R = per > 0 ? std::min( M, static_cast<int>( expert_device_gib * 1073741824.0 / static_cast<double>( per ) ) ) : 0;
	for ( int i = 0; i < M; ++i ) host_layer[moe_layers[i] - first] = ( i + 1 ) * R / M == i * R / M;
	LOG_INFO( "[train] device %d: routed experts' codes of %d of %d %s on the device (%.2f GiB each), the others staged from host memory", device, R, M, what,
		per / 1073741824.0 );
}

size_t MoeCore::Reserve::numel( const std::string& name ) const {
	const pod::SafeTensorMeta* t = m.repo.find( name.c_str() );
	if ( t == nullptr ) return 0;
	size_t n = 1;
	for ( int d = 0; d < t->ndim; ++d ) n *= static_cast<size_t>( t->shape[d] );
	return n;
}

void MoeCore::Reserve::linear( const std::string& base, Kind kind, bool on_host ) {
	bool companions = false;
	for ( const char* s : { ".tstart", ".tgain" } )
		if ( const pod::SafeTensorMeta* t = m.repo.find( ( base + s ).c_str() ) ) {
			codes += al( t->size_bytes );
			companions = true;
		}
	( on_host ? host : codes ) += al( m.repo.trellis_bytes( base.c_str() ) );
	const size_t k = numel( base + ".suh" ), n = numel( base + ".svh" );
	if ( !on_host || companions ) codes += al( k * 2 ) + al( n * 2 );   // (else rewound after each load)
	( kind == Kind::Own ? n_own : kind == Kind::Frozen ? n_frozen : n_shared ) += r4( k ) + r4( n );
}

void MoeCore::Reserve::dense_w( const std::string& name, size_t kept ) {
	dense_max = std::max( dense_max, numel( name ) );
	dense += al( kept * sizeof( float ) );
}

void MoeCore::Reserve::norm( const std::string& name ) {
	dense_max = std::max( dense_max, numel( name ) );
	n_norm += r4( numel( name ) );
}

void MoeCore::Reserve::moe( int L, bool on_host ) {
	const std::string pre = m.ffn_prefix( L );
	dense_w( pre + ".gate.weight" );
	dense_w( pre + "." + m.bias_name );
	for ( int e = m.e0; e < m.e1; ++e )
		for ( const char* p : m.expert_kinds ) linear( pre + ".experts." + std::to_string( e ) + "." + p, Kind::Own, on_host );
	for ( const char* p : m.expert_kinds ) linear( pre + ".shared_experts." + p, Kind::Shared );
	extra += al( static_cast<size_t>( 12 ) * m.experts * sizeof( float* ) );
}

bool MoeCore::allocate( const Reserve& r, bool with_frozen ) {
	const size_t arena_b = r.codes + Reserve::al( r.dense_max * sizeof( float ) ) + ( 16ull << 20 );
	if ( !engine::core::arena_create( arena, device, arena_b ) ) {
		LOG_ERROR( "[train] device %d: no arena of %.2f GiB", device, arena_b / 1073741824.0 );
		return false;
	}
	if ( r.host > 0 && !engine::core::arena_create_pinned( host_codes, r.host + ( 1ull << 20 ) ) ) {
		LOG_ERROR( "[train] no pinned host memory of %.2f GiB for the routed experts' codes", r.host / 1073741824.0 );
		return false;
	}
	state.init( r.dense + r.extra + ( 16ull << 20 ) );
	shared_p.init( r.n_shared + 64, opt_host, opt_bits );
	own_p.init( r.n_own + 64, opt_host, opt_bits );
	if ( with_frozen ) frozen_p.init( r.n_frozen + 64, false, 32 );
	norm_p.init( r.n_norm + 64, opt_host, opt_bits );
	return true;
}

const float* MoeCore::dense( const std::string& name, const std::vector<std::pair<size_t, size_t>>& blocks ) {
	const size_t mark = arena.offset_bytes;
	pod::TensorView t = repo.load( name.c_str(), arena, st, pod::DType::FP32 );
	CORE_CHECK( t.data != nullptr, "a dense tensor is missing" );
	const size_t n = t.numel(), rows = static_cast<size_t>( t.shape[0] ), row_len = n / rows;
	size_t total = 0;
	for ( const auto& b : blocks ) {
		CORE_CHECK( b.first + b.second <= rows, "a dense tensor's rows out of range" );
		total += b.second;
	}
	if ( blocks.empty() ) total = rows;
	float* p = state.f( total * row_len );
	dense_bytes += total * row_len * sizeof( float );
	const float* src = static_cast<const float*>( t.data );
	if ( blocks.empty() ) CUDA_CHECK( cudaMemcpyAsync( p, src, n * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
	size_t o = 0;
	for ( const auto& b : blocks ) {
		CUDA_CHECK( cudaMemcpyAsync( p + o * row_len, src + b.first * row_len, b.second * row_len * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
		o += b.second;
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	arena.offset_bytes = mark;
	return p;
}

int MoeCore::rows_of( const std::string& name ) const {
	const pod::SafeTensorMeta* t = repo.find( name.c_str() );
	CORE_CHECK( t != nullptr, "a tensor is missing" );
	return t->shape[0];
}

float* MoeCore::pooled( ParamPool& P, const std::string& name, float** grad ) {
	const size_t mark = arena.offset_bytes;
	pod::TensorView t = repo.load( name.c_str(), arena, st, pod::DType::FP32 );
	CORE_CHECK( t.data != nullptr, "a trainable dense tensor is missing" );
	const size_t n = t.numel(), o = P.take( n );
	CUDA_CHECK( cudaMemcpyAsync( P.s + o, t.data, n * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	arena.offset_bytes = mark;
	Dense d;
	d.name = name;
	d.w = P.s + o;
	d.g = P.g + o;
	d.n = static_cast<int>( n );
	dense_t.push_back( d );
	if ( grad ) *grad = P.g + o;
	return P.s + o;
}

Tuned MoeCore::tuned( const std::string& name, Kind kind, bool host ) {
	Tuned t;
	t.name = name;
	const size_t mark = arena.offset_bytes;
	t.w = repo.load_linear( name.c_str(), arena, 4, st, host ? &host_codes : nullptr );
	CORE_CHECK( t.w.w0.data != nullptr && t.w.type == pod::QuantType::TRELLIS, "an EXL3 tensor is missing" );
	t.k = t.w.w1.shape[0];
	t.n = t.w.w2.shape[0];
	ParamPool& P = pool_of( kind );
	const size_t ou = P.take( t.k ), ov = P.take( t.n );
	t.su = P.s + ou;
	t.gu = P.g + ou;
	t.sv = P.s + ov;
	t.gv = P.g + ov;
	q4::half_to_float( t.w.w1.data, t.su, t.k, st );   // the checkpoint's values (the pool's reference copy taken after the load)
	q4::half_to_float( t.w.w2.data, t.sv, t.n, st );
	if ( host && t.w.w3.data == nullptr && t.w.w4.data == nullptr ) {
		// the codes in host memory and the scales copied: the FP16 scales' room back
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		arena.offset_bytes = mark;
		t.w.w1.data = t.w.w2.data = nullptr;
	}
	return t;
}

Experts MoeCore::load_moe( int L ) {
	const std::string pre = ffn_prefix( L );
	const int E = experts;
	Experts x;
	x.router = dense( pre + ".gate.weight" );
	x.bias = dense( pre + "." + bias_name );
	x.eg.resize( E );
	x.eu.resize( E );
	x.ed.resize( E );
	size_t lo = SIZE_MAX, hi = 0;
	const bool host = host_layer[L - first];
	for ( int e = e0; e < e1; ++e ) {
		const std::string ex = pre + ".experts." + std::to_string( e ) + ".";
		x.eg[e] = tuned( ex + expert_kinds[0], Kind::Own, host );
		x.eu[e] = tuned( ex + expert_kinds[1], Kind::Own, host );
		x.ed[e] = tuned( ex + expert_kinds[2], Kind::Own, host );
		if ( !host ) continue;
		for ( const Tuned* t : { &x.eg[e], &x.eu[e], &x.ed[e] } ) {
			const size_t off = static_cast<size_t>( static_cast<const char*>( t->w.w0.data ) - static_cast<const char*>( host_codes.base_ptr ) );
			lo = std::min( lo, off );
			hi = std::max( hi, off + t->w.w0.numel() * 2 );
		}
	}
	if ( host && hi > lo ) {
		x.code_lo = lo;
		x.code_hi = hi;
		stage_bytes = std::max( stage_bytes, hi - lo );
	}
	std::vector<float*> tab( static_cast<size_t>( 12 ) * E, nullptr );
	const std::vector<Tuned>* kinds[] = { &x.eg, &x.eu, &x.ed };
	for ( int kd = 0; kd < 3; ++kd ) for ( int e = e0; e < e1; ++e ) {
		const Tuned& t = ( *kinds[kd] )[e];
		float* q[] = { t.su, t.sv, t.gu, t.gv };
		for ( int j = 0; j < 4; ++j ) tab[static_cast<size_t>( kd * 4 + j ) * E + e] = q[j];
	}
	x.etab = static_cast<float**>( state.raw( tab.size() * sizeof( float* ) ) );
	CUDA_CHECK( cudaMemcpyAsync( x.etab, tab.data(), tab.size() * sizeof( float* ), cudaMemcpyHostToDevice, st ) );
	x.sg = tuned( pre + ".shared_experts." + expert_kinds[0], Kind::Shared );
	x.su = tuned( pre + ".shared_experts." + expert_kinds[1], Kind::Shared );
	x.sd = tuned( pre + ".shared_experts." + expert_kinds[2], Kind::Shared );
	return x;
}

void MoeCore::finish_load( const std::string& fnorm_name, const std::string& lm_name, int rows, int flat ) {
	if ( head ) {
		fnorm = norm_weights( fnorm_name, &g_fnorm );
		lm = tuned( lm_name, Kind::Shared );
	}
	if ( stage_bytes > 0 ) {
		CUDA_CHECK( cudaStreamCreateWithFlags( &cst, cudaStreamNonBlocking ) );
		for ( Stage& s : stage ) {
			CUDA_CHECK( cudaMalloc( &s.base, stage_bytes ) );
			CUDA_CHECK( cudaEventCreateWithFlags( &s.ready, cudaEventDisableTiming ) );
			CUDA_CHECK( cudaEventCreateWithFlags( &s.done, cudaEventDisableTiming ) );
			CUDA_CHECK( cudaEventRecord( s.done, st ) );
		}
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	for ( ParamPool* P : { &shared_p, &own_p, &frozen_p, &norm_p } ) P->start( st );
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	// The workspace starts at a layer's streams and grows to what the calls need
	ws.init( static_cast<size_t>( rows ) * flat * sizeof( float ) * 4 );
}

// ---- scaled linears ----

void MoeCore::decode( const Tuned& t, float* T, const View& v ) {
	const auto* codes = static_cast<const uint16_t*>( t.w.w0.data );
	const auto* starts = static_cast<const uint16_t*>( t.w.w3.data );
	const auto* gains = static_cast<const uint8_t*>( t.w.w4.data );
	std::chrono::steady_clock::time_point t0;
	if ( timing ) {
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		t0 = std::chrono::steady_clock::now();
	}
	EXL3_TILES_CALL( t.w.volta_tiles, reconstruct_had_block, T, codes, starts, gains, t.w.bits, t.w.mcg, t.w.mul1, v.r0, v.k, v.c0, v.n, t.n, fp16, st );
	if ( timing ) {
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		times["(decode, inside the phases)"] += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
	}
}

ScaledLinear MoeCore::sl( Tuned& t, const float* T, const View& v ) {
	ScaledLinear l;
	l.k = v.k;
	l.n = v.n;
	if ( fp16 ) l.T16 = T;
	else l.T = T;
	l.su = t.su + v.r0;
	l.sv = t.sv + v.c0;
	l.dsu = t.gu + v.r0;
	l.dsv = t.gv + v.c0;
	return l;
}

void MoeCore::lin_fwd( Tuned& t, float* T, const float* X, int rows, float* Z, float* Y, View v ) {
	v = whole( t, v );
	decode( t, T, v );
	float* scr = ws.f( static_cast<size_t>( rows ) * v.k );
	scaled_linear_forward( *blas, sl( t, T, v ), X, rows, Z, Y, scr );
}

void MoeCore::lin_bwd( Tuned& t, const float* T, const float* X, const float* Z, const float* dY, int rows, float* dX, bool add, View v ) {
	v = whole( t, v );
	float* sn = ws.f( static_cast<size_t>( rows ) * v.n );
	float* sk = ws.f( static_cast<size_t>( rows ) * v.k );
	scaled_linear_backward( *blas, sl( t, T, v ), X, Z, dY, rows, dX, sn, sk, add );
}

void MoeCore::mlp( Tuned& g, Tuned& u, Tuned& d, const float* X, int rows, float* Y, const float* dY, float* dX, int I ) {
	const int H = hidden;
	const size_t mark = ws.off, RI = static_cast<size_t>( rows ) * I;
	float* Tg = ws.f( static_cast<size_t>( H ) * I );
	float* Tu = ws.f( static_cast<size_t>( H ) * I );
	float* Td = ws.f( static_cast<size_t>( I ) * H );
	float *Zg = ws.f( RI ), *G = ws.f( RI ), *Zu = ws.f( RI ), *U = ws.f( RI ), *A = ws.f( RI ), *Zd = ws.f( static_cast<size_t>( rows ) * H );
	lin_fwd( g, Tg, X, rows, Zg, G );
	lin_fwd( u, Tu, X, rows, Zu, U );
	swiglu_forward( G, U, A, RI, swiglu_limit, st );
	lin_fwd( d, Td, A, rows, Zd, Y );
	if ( dY ) {
		float *dA = ws.f( RI ), *dG = ws.f( RI ), *dU = ws.f( RI );
		lin_bwd( d, Td, A, Zd, dY, rows, dA, false );
		swiglu_backward( G, U, dA, dG, dU, RI, swiglu_limit, st );
		lin_bwd( g, Tg, X, Zg, dG, rows, dX, true );
		lin_bwd( u, Tu, X, Zu, dU, rows, dX, true );
	}
	ws.off = mark;
}

// ---- the expert stages ----

int MoeCore::stage_load( int li, int avoid ) {
	for ( int b = 0; b < 2; ++b ) if ( stage[b].layer == li ) return b;
	const int b = avoid >= 0 ? 1 - avoid : 1 - stage_last;
	const Experts& x = moe_l[li];
	CUDA_CHECK( cudaStreamWaitEvent( cst, stage[b].done, 0 ) );
	CUDA_CHECK( cudaMemcpyAsync( stage[b].base, static_cast<const char*>( host_codes.base_ptr ) + x.code_lo, x.code_hi - x.code_lo, cudaMemcpyHostToDevice,
		cst ) );
	CUDA_CHECK( cudaEventRecord( stage[b].ready, cst ) );
	stage[b].layer = li;
	return b;
}

int MoeCore::stage_start( int li, int next ) {
	const int b = host_layer[li] ? stage_load( li, -1 ) : -1;
	if ( b >= 0 ) stage_last = b;
	if ( next >= 0 && next != li ) stage_load( next, b );
	return b;
}

void MoeCore::stage_wait( int b ) {
	if ( b < 0 ) return;
	CUDA_CHECK( cudaStreamWaitEvent( st, stage[b].ready, 0 ) );
	phase( "expert stage waits" );
}

int MoeCore::next_moe( int li, int dir ) const {
	for ( int j = li + dir; j >= 0 && j < static_cast<int>( host_layer.size() ); j += dir ) if ( host_layer[j] ) return j;
	return -1;
}

const void* MoeCore::codes( const Experts& x, const Tuned& t, int sb ) const {
	if ( sb < 0 ) return t.w.w0.data;
	const size_t off = static_cast<size_t>( static_cast<const char*>( t.w.w0.data ) - static_cast<const char*>( host_codes.base_ptr ) );
	return stage[sb].base + ( off - x.code_lo );
}

// ---- a layer call ----

void MoeCore::begin_call( int T, int n_seqs ) {
	CORE_CHECK( T % ranks == 0 && T <= max_rows, "the rows exceed the workspace or do not split over the ranks" );
	CORE_CHECK( n_seqs > 0 && T % n_seqs == 0, "the rows do not hold whole sequences" );
	seqs = n_seqs;
	ws.reset( st );
	up_off = 0;   // the previous call's uploads were read (its routed experts synchronized after its last one)
}

int MoeCore::stage_call( int li, bool bwd, bool keep ) {
	if ( stage_bytes == 0 ) return -1;
	int next = next_moe( li, bwd ? -1 : 1 );
	if ( next < 0 ) next = !bwd && keep && host_layer[li] ? li : next_moe( -1, 1 );
	return stage_start( li, next );
}

void MoeCore::moe( int li, int sb, const float* a, int T, float* y, const float* dy, float* da ) {
	Experts& lw = moe_l[li];
	const int H = hidden, E = experts, K = top_k, I = inter;
	const bool sigmoid = routing == Routing::Sigmoid;
	const size_t mark = ws.off, TR = static_cast<size_t>( T );
	if ( y ) CUDA_CHECK( cudaMemsetAsync( y, 0, TR * H * sizeof( float ), st ) );
	// Routing (every rank on all rows; rank 0's selection broadcast, so that the ranks' routes partition the routes)
	float* logits = ws.f( TR * E );
	blas->gemm( false, true, T, E, H, 1.0f, a, lw.router, 0.0f, logits );
	int* ids = ws.i( TR * K );
	float* w = ws.f( TR * K );
	auto given = [&] {
		if ( sigmoid ) glm5_next::glm_route_given( logits, ids, T, E, K, route_scale, w, st );
		else dsv41::ds_route_given( logits, ids, T, E, K, route_scale, w, st );
	};
	std::vector<int>& kept = last_ids[li];
	std::vector<int> h_ids( TR * K );
	if ( frozen && kept.size() == h_ids.size() ) {
		h_ids = kept;
		upload( h_ids.data(), h_ids.size() * sizeof( int ), ids );
		given();
	}
	else {
		if ( sigmoid ) glm5_next::glm_route_forward( logits, lw.bias, T, E, K, route_scale, ids, w, st );
		else dsv41::ds_route_forward( logits, lw.bias, T, E, K, route_scale, ids, w, st );
		if ( ranks > 1 ) {
			bcast_ints( ids, h_ids.size() );
			given();
		}
		CUDA_CHECK( cudaMemcpyAsync( h_ids.data(), ids, h_ids.size() * sizeof( int ), cudaMemcpyDeviceToHost, st ) );
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		kept = h_ids;
	}
	// This rank's routed experts in groups of similar route counts (largest first): a group's routes are padded to its largest count (zero
	// rows), so that each of its products is one strided batch over its experts' cores, decoded together (FP16 with fp16, else FP32)
	std::vector<int> cnt( E, 0 ), order;
	for ( int id : h_ids ) cnt[id]++;
	for ( int e = e0; e < e1; ++e ) if ( cnt[e] > 0 ) order.push_back( e );
	std::stable_sort( order.begin(), order.end(), [&]( int x, int z ) { return cnt[x] > cnt[z]; } );
	struct Group { int first, count, m, p0; };   // experts order[first, first + count), padded rows from p0, m per expert
	std::vector<Group> groups;
	int P = 0, Pmax = 0;
	for ( size_t i = 0; i < order.size(); ) {
		Group g{ static_cast<int>( i ), 0, cnt[order[i]], P };
		while ( i < order.size() && g.count < kGroupExperts && ( g.count == 0 || ( ( g.count + 1 ) * g.m <= kGroupRows &&
			( cnt[order[i]] * 4 >= g.m * 3 || g.m - cnt[order[i]] <= 8 ) ) ) ) {
			++g.count;
			++i;
		}
		P += g.count * g.m;
		Pmax = std::max( Pmax, g.count * g.m );
		groups.push_back( g );
	}
	// per padded row its source row and slot, per slot its padded row (-1: another rank's expert); per group its experts and decode jobs
	std::vector<int> ints( static_cast<size_t>( 2 ) * P + h_ids.size() + order.size(), -1 );
	int *prow_h = ints.data(), *pslot_h = prow_h + P, *inv_h = pslot_h + P, *gexp_h = inv_h + h_ids.size();
	{
		std::vector<int> base( E, -1 ), fill( E, 0 );
		for ( const Group& g : groups ) for ( int i = 0; i < g.count; ++i ) {
			base[order[g.first + i]] = g.p0 + i * g.m;
			gexp_h[g.first + i] = order[g.first + i];
		}
		for ( int r = 0; r < T; ++r ) for ( int j = 0; j < K; ++j ) {
			const int s = r * K + j, e = h_ids[s];
			if ( base[e] < 0 ) continue;
			const int p = base[e] + fill[e]++;
			prow_h[p] = r;
			pslot_h[p] = s;
			inv_h[s] = p;
		}
	}
	float* Wk[3];   // the group's cores per kind: [count, H, I] gate and up, [count, I, H] down (FP16 or FP32 elements)
	const size_t esz = fp16 ? 2 : 4;
	for ( float*& p : Wk ) p = static_cast<float*>( ws.raw( static_cast<size_t>( kGroupExperts ) * H * I * esz ) );
	struct Job { int off, count, bits, kind; bool mcg, mul1, volta; };
	std::vector<std::vector<Job>> jobs( groups.size() );
	std::vector<const void*> tab_h;
	{
		const std::vector<Tuned>* kinds[] = { &lw.eg, &lw.eu, &lw.ed };
		for ( size_t gi = 0; gi < groups.size(); ++gi ) for ( int kd = 0; kd < 3; ++kd ) {
			const Group& g = groups[gi];
			std::vector<bool> done( g.count, false );
			for ( int i = 0; i < g.count; ++i ) {
				if ( done[i] ) continue;
				const pod::LinearWeight& w0 = ( *kinds[kd] )[order[g.first + i]].w;
				std::vector<int> same;
				for ( int j = i; j < g.count; ++j ) {
					const pod::LinearWeight& wj = ( *kinds[kd] )[order[g.first + j]].w;
					if ( !done[j] && wj.bits == w0.bits && wj.mcg == w0.mcg && wj.mul1 == w0.mul1 && wj.volta_tiles == w0.volta_tiles ) {
						same.push_back( j );
						done[j] = true;
					}
				}
				Job jb{ static_cast<int>( tab_h.size() ), static_cast<int>( same.size() ), w0.bits, kd, w0.mcg, w0.mul1, w0.volta_tiles };
				for ( int q = 0; q < 4; ++q ) for ( int j : same ) {
					const Tuned& tj = ( *kinds[kd] )[order[g.first + j]];
					tab_h.push_back( q == 0 ? codes( lw, tj, sb ) : q == 1 ? tj.w.w3.data : q == 2 ? tj.w.w4.data :
						static_cast<const void*>( reinterpret_cast<char*>( Wk[kd] ) + static_cast<size_t>( j ) * H * I * esz ) );
				}
				jobs[gi].push_back( jb );
			}
		}
	}
	int* d_ints = ws.i( ints.size() );
	const void** d_tab = static_cast<const void**>( ws.raw( std::max<size_t>( tab_h.size(), 1 ) * sizeof( void* ) ) );
	upload( ints.data(), ints.size() * sizeof( int ), d_ints );
	if ( !tab_h.empty() ) upload( tab_h.data(), tab_h.size() * sizeof( void* ), d_tab );
	const int *d_prow = d_ints, *d_pslot = d_prow + P, *d_inv = d_pslot + P, *d_gexp = d_inv + h_ids.size();
	float* dw = dy ? ws.fz( TR * K, st ) : nullptr;   // dy against each slot's expert output
	phase( "moe routing" );
	// Routed experts, group by group (tables: su, sv, gu, gv per kind)
	{
		auto tab = [&]( int kind, int q ) { return lw.etab + static_cast<size_t>( kind * 4 + q ) * E; };
		const size_t PH = static_cast<size_t>( Pmax ) * H, PI = static_cast<size_t>( Pmax ) * I;
		float *Xg = ws.f( PH ), *Zd = ws.f( PH ), *Yr = ws.f( PH );
		float *Zg = ws.f( PI ), *Zu = ws.f( PI ), *Gm = ws.f( PI ), *Um = ws.f( PI ), *Am = ws.f( PI );
		float *dYr = nullptr, *dXg = nullptr, *dXu = nullptr, *dAk = nullptr, *dG = nullptr, *dU = nullptr;
		if ( dy ) {
			dYr = ws.f( PH ); dXg = ws.f( PH ); dXu = ws.f( PH );
			dAk = ws.f( PI ); dG = ws.f( PI ); dU = ws.f( PI );
		}
		// a product's input times its experts' column scales: FP16 rows at their own scales (A16, rinv), or FP32 (Xs)
		void* A16 = fp16 ? ws.raw( PH * 2 ) : nullptr;
		float* rinv = fp16 ? ws.f( Pmax ) : nullptr;
		float* Xs = fp16 ? nullptr : ws.f( PH );
		for ( size_t gi = 0; gi < groups.size(); ++gi ) {
			const Group& g = groups[gi];
			const int Pg = g.count * g.m, m = g.m, n = g.count;
			const int *gx = d_gexp + g.first, *pr = d_prow + g.p0, *ps = d_pslot + g.p0;
			const long long sW = static_cast<long long>( H ) * I;
			{
				std::chrono::steady_clock::time_point t0;
				if ( timing ) {
					CUDA_CHECK( cudaStreamSynchronize( st ) );
					t0 = std::chrono::steady_clock::now();
				}
				for ( const Job& j : jobs[gi] ) {
					const bool down = j.kind == 2;   // down cores are [I, H], the others [H, I]
					EXL3_TILES_CALL( j.volta, reconstruct_had_batch, d_tab + j.off, j.count, j.bits, j.mcg, j.mul1, down ? I : H, down ? H : I, fp16, st );
				}
				if ( timing ) {
					CUDA_CHECK( cudaStreamSynchronize( st ) );
					times["(decode, inside the phases)"] += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
				}
			}
			// C [Pg, nn] = ( A [Pg, kk] times the experts' column scales cs ) W_e per expert slab (tb: W_e stored transposed, [nn, kk])
			auto prod = [&]( const float* A, const float* const* cs, int kk, int nn, bool tb, const float* W, float* C ) {
				const long long sa = static_cast<long long>( m ) * kk, sc = static_cast<long long>( m ) * nn;
				if ( fp16 ) {
					q4::route_scale_half( A, gx, m, cs, Pg, kk, A16, rinv, st );
					blas->gemm_h_strided( false, tb, m, nn, kk, A16, sa, W, sW, 0.0f, C, sc, n );
					scale_rows( C, rinv, Pg, nn, st );
				}
				else {
					q4::route_scale( A, gx, m, cs, Pg, kk, Xs, false, st );
					blas->gemm_strided( false, tb, m, nn, kk, 1.0f, Xs, sa, W, sW, 0.0f, C, sc, n );
				}
			};
			q4::route_gather( a, pr, ps, nullptr, Pg, H, Xg, st );
			prod( Xg, tab( 0, 0 ), H, I, false, Wk[0], Zg );
			prod( Xg, tab( 1, 0 ), H, I, false, Wk[1], Zu );
			if ( sigmoid ) glm5_next::glm_route_swiglu( Zg, Zu, gx, m, tab( 0, 1 ), tab( 1, 1 ), Pg, I, swiglu_limit, Gm, Um, Am, st );
			else dsv41::ds_route_swiglu( Zg, Zu, gx, m, tab( 0, 1 ), tab( 1, 1 ), Pg, I, swiglu_limit, Gm, Um, Am, st );
			prod( Am, tab( 2, 0 ), I, H, false, Wk[2], Zd );
			q4::route_scale( Zd, gx, m, tab( 2, 1 ), Pg, H, Yr, false, st );
			if ( y ) q4::route_combine( Yr, d_inv, g.p0, Pg, w, T, K, H, y, st );
			if ( !dy ) continue;
			// down: dsv += colsum( dY Zd ), dAk = ( dY sv ) Td^T, dsu += colsum( dAk A )
			q4::route_gather( dy, pr, ps, w, Pg, H, dYr, st );
			q4::route_dots_pad( dy, pr, ps, Yr, Pg, H, dw, st );
			q4::seg_colsum_prod( dYr, Zd, m, H, n, gx, tab( 2, 3 ), st );
			prod( dYr, tab( 2, 1 ), H, I, true, Wk[2], dAk );
			q4::seg_colsum_prod( dAk, Am, m, I, n, gx, tab( 2, 2 ), st );
			if ( sigmoid ) glm5_next::glm_route_swiglu_backward( dAk, Gm, Um, gx, m, tab( 2, 0 ), Pg, I, swiglu_limit, dG, dU, st );
			else dsv41::ds_route_swiglu_backward( dAk, Gm, Um, gx, m, tab( 2, 0 ), Pg, I, swiglu_limit, dG, dU, st );
			// gate and up: dsv += colsum( dG Zg ), dXk = ( dG sv ) T^T, dsu += colsum( dXk X ), dX = dXk su
			q4::seg_colsum_prod( dG, Zg, m, I, n, gx, tab( 0, 3 ), st );
			q4::seg_colsum_prod( dU, Zu, m, I, n, gx, tab( 1, 3 ), st );
			prod( dG, tab( 0, 1 ), I, H, true, Wk[0], dXg );
			prod( dU, tab( 1, 1 ), I, H, true, Wk[1], dXu );
			q4::seg_colsum_prod( dXg, Xg, m, H, n, gx, tab( 0, 2 ), st );
			q4::seg_colsum_prod( dXu, Xg, m, H, n, gx, tab( 1, 2 ), st );
			q4::route_scale( dXg, gx, m, tab( 0, 0 ), Pg, H, dYr, false, st );
			q4::route_scale( dXu, gx, m, tab( 1, 0 ), Pg, H, dYr, true, st );
			q4::route_combine( dYr, d_inv, g.p0, Pg, nullptr, T, K, H, da, st );
		}
	}
	phase( dy ? "moe routed experts fwd+bwd" : "moe routed experts fwd" );
	if ( dy ) {
		// The routing weights' gradient (this rank's routes) into the router input (the router itself frozen)
		float* dl = ws.f( TR * K );
		if ( sigmoid ) glm5_next::glm_route_backward( logits, ids, T, E, K, route_scale, dw, dl, st );
		else dsv41::ds_route_backward( logits, ids, T, E, K, route_scale, dw, dl, st );
		q4::router_input_backward( dl, ids, lw.router, T, K, H, da, st );
		phase( "moe router bwd" );
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );   // the host route lists above are released with the stack (and the uploads were read)
	ws.off = mark;
}

float* MoeCore::ffn_forward( int li, int sb, const float* aF, const float* aF_l, int T ) {
	const size_t TR = static_cast<size_t>( T ), TL = static_cast<size_t>( T / ranks ), H = static_cast<size_t>( hidden );
	Experts& x = moe_l[li];
	float* part = ws.f( TR * H );
	stage_wait( sb );
	moe( li, sb, aF, T, part, nullptr, nullptr );
	float* yF = reduce_rows( part, TL * H );
	float* Sh = ws.f( TL * H );
	mlp( x.sg, x.su, x.sd, aF_l, T / ranks, Sh, nullptr, nullptr, shared_inter );
	q4::add_scaled( yF, Sh, 1.0f, TL * H, st );
	phase( "shared expert" );
	if ( sb >= 0 ) CUDA_CHECK( cudaEventRecord( stage[sb].done, st ) );
	return yF;
}

float* MoeCore::ffn_backward( int li, int sb, const float* aF, const float* aF_l, int T, const float* dyF, const float* dyF_l, float** yF ) {
	const size_t TR = static_cast<size_t>( T ), TL = static_cast<size_t>( T / ranks ), H = static_cast<size_t>( hidden );
	Experts& x = moe_l[li];
	const bool cached = *yF != nullptr;
	float* part = cached ? nullptr : ws.f( TR * H );
	float* dpart = ws.fz( TR * H, st );
	stage_wait( sb );
	moe( li, sb, aF, T, part, dyF, dpart );
	if ( sb >= 0 ) CUDA_CHECK( cudaEventRecord( stage[sb].done, st ) );
	if ( !cached ) *yF = reduce_rows( part, TL * H );
	float* daF_l = reduce_rows( dpart, TL * H );
	float* Sh = ws.f( TL * H );
	mlp( x.sg, x.su, x.sd, aF_l, T / ranks, Sh, dyF_l, daF_l, shared_inter );
	if ( !cached ) q4::add_scaled( *yF, Sh, 1.0f, TL * H, st );
	phase( "shared expert" );
	return daF_l;
}

// ---- the head ----

void MoeCore::head_begin( int rows ) {
	CORE_CHECK( head, "this range has no head" );
	CORE_CHECK( rows % ranks == 0 && rows <= max_rows, "the rows exceed the workspace or do not split over the ranks" );
	ws.reset( st );
	mark_start();
}

double MoeCore::vocab_loss( const float* hn, int rows, const Teacher& t, double* tv_sum, float** dhn ) {
	// vocabulary chunks of up to kLmChunk columns, narrower for many rows (a chunk's buffers hold at most kLmChunk^2 values each)
	const int NC = std::max( 1024, std::min( kLmChunk, kLmChunk / 128 * kLmChunk / std::max( rows, 1 ) * 128 ) );
	const int H = hidden, V = vocab, Tl = rows / ranks;
	const size_t TR = static_cast<size_t>( rows ), TL = static_cast<size_t>( Tl );
	// this rank's vocabulary columns (whole 128-column blocks)
	const int vb = V / 128, v0 = vb * rank / ranks * 128, v1 = vb * ( rank + 1 ) / ranks * 128;
	float *Tc = ws.f( static_cast<size_t>( H ) * NC ), *Zc = ws.f( TR * NC ), *Lc = ws.f( TR * NC ), *scr = ws.f( TR * H );
	float *mx = ws.f( TR ), *sx = ws.fz( TR, st ), *sl_ = ws.fz( TR * t.tk, st );
	{
		std::vector<float> ninf( TR, -INFINITY );
		up_off = 0;   // (the layer calls' uploads were read: their routed experts synchronized after them)
		upload( ninf.data(), TR * sizeof( float ), mx );
	}
	for ( int c0 = v0; c0 < v1; c0 += NC ) {
		const View v{ 0, H, c0, std::min( NC, v1 - c0 ) };
		decode( lm, Tc, v );
		scaled_linear_forward( *blas, sl( lm, Tc, v ), hn, rows, Zc, Lc, scr );
		q4::kl_gather( Lc, rows, v.n, c0, t.ids, t.tk, sl_, st );   // the teacher's top masked out of Lc after
		q4::kl_lse_update( Lc, rows, v.n, mx, sx, st );
	}
	if ( ranks > 1 ) {
		// the ranks' slices combined: the running max and sum, the teacher's top logits (each from the rank holding its column)
		const float* m_all = gather( mx, TR );
		const float* s_all = gather( sx, TR );
		q4::kl_lse_combine( m_all, s_all, ranks, rows, mx, sx, st );
		sum_ranks( sl_, TR * t.tk );
	}
	phase( "head fwd" );
	float *lt = ws.f( TR ), *gq = ws.f( TR * t.tk ), *kl = ws.f( TR ), *ut = ws.f( TR ), *tvr = ws.f( TR );
	q4::kl_finish( mx, sx, sl_, t.p, t.tail, rows, t.tk, lt, gq, ut, kl, st, tv_weight, tvr );
	std::vector<float> h_kl( TR ), h_tv( TR );
	CUDA_CHECK( cudaMemcpyAsync( h_kl.data(), kl, TR * sizeof( float ), cudaMemcpyDeviceToHost, st ) );
	CUDA_CHECK( cudaMemcpyAsync( h_tv.data(), tvr, TR * sizeof( float ), cudaMemcpyDeviceToHost, st ) );
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	double total = 0.0, tv_total = 0.0;
	for ( size_t r = 0; r < TR; ++r ) {
		const double w = t.row_w_host ? t.row_w_host[r] : 1.0;   // --loss-after: the context-only rows count nothing
		total += w * h_kl[r];
		tv_total += w * h_tv[r];
	}
	if ( tv_sum ) *tv_sum = tv_total;
	if ( t.row_w != nullptr && dhn != nullptr ) {
		q4::row_scale( gq, rows, t.tk, t.row_w, st );
		q4::row_scale( ut, rows, 1, t.row_w, st );
	}
	if ( t.think_w > 0.0f && t.think_e != nullptr ) {
		// the thinking-end term: per span the model's summed p( </think> ) Q against the teacher's P, think_w / 2 ( log Q - log P )^2; a counted
		// row's part of its span's gradient, c = think_w ( log Q - log P ) q_e / Q times that of log q_e, joins gq and ut before kl_grad (the
		// KL and TV weigh a token by its probability, which leaves the ~1e-3 of </think> a row nearly unweighted while its sum sets a span's length)
		float* qe = ws.f( TR );
		q4::think_qe( sl_, lt, rows, t.tk, t.think_e, qe, st );
		std::vector<float> h_qe( TR ), h_c( TR, 0.0f );
		CUDA_CHECK( cudaMemcpyAsync( h_qe.data(), qe, TR * sizeof( float ), cudaMemcpyDeviceToHost, st ) );
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		std::map<int, std::pair<double, double>> span;   // per span Q, P
		for ( int r = 0; r < rows; ++r )
			if ( t.think_span[r] >= 0 ) {
				auto& s = span[t.think_span[r]];
				s.first += h_qe[r];
				s.second += t.think_p[r];
			}
		auto log_ratio = []( const std::pair<double, double>& s ) { return std::log( std::max( s.first, 1e-30 ) ) - std::log( std::max( s.second, 1e-30 ) ); };
		double loss = 0.0, sq = 0.0, sp = 0.0;
		for ( const auto& [k, s] : span ) {
			const double d = log_ratio( s );
			loss += 0.5 * t.think_w * d * d;
			sq += s.first;
			sp += s.second;
		}
		for ( int r = 0; r < rows; ++r )
			if ( t.think_span[r] >= 0 ) {
				const auto& s = span[t.think_span[r]];
				h_c[r] = static_cast<float>( t.think_w * log_ratio( s ) * h_qe[r] / std::max( s.first, 1e-30 ) );
			}
		if ( t.think_out ) {
			t.think_out[0] += loss;
			t.think_out[1] += sq;
			t.think_out[2] += sp;
		}
		if ( dhn != nullptr && !span.empty() ) {
			float* c = ws.f( TR );
			upload( h_c.data(), TR * sizeof( float ), c );
			q4::think_grad( sl_, lt, rows, t.tk, t.think_e, c, gq, ut, st );
		}
	}
	if ( dhn == nullptr ) return total;
	float *dhn_part = ws.fz( TR * H, st ), *dl = ws.f( TR * NC ), *sn = ws.f( TR * NC ), *sk = ws.f( TR * H );
	for ( int c0 = v0; c0 < v1; c0 += NC ) {
		const View v{ 0, H, c0, std::min( NC, v1 - c0 ) };
		decode( lm, Tc, v );
		scaled_linear_forward( *blas, sl( lm, Tc, v ), hn, rows, Zc, Lc, scr );
		q4::kl_grad( Lc, rows, v.n, c0, lt, ut, t.ids, gq, t.tk, dl, st );
		scaled_linear_backward( *blas, sl( lm, Tc, v ), hn, Zc, dl, rows, dhn_part, sn, sk, true );
	}
	*dhn = reduce_rows( dhn_part, TL * H );
	return total;
}

// ---- the optimizer, the kept values, the reports ----

void MoeCore::zero_grads() {
	CUDA_CHECK( cudaSetDevice( device ) );
	for ( ParamPool* P : { &shared_p, &own_p, &frozen_p, &norm_p } )
		if ( P->used ) CUDA_CHECK( cudaMemsetAsync( P->g, 0, P->used * sizeof( float ), st ) );
}

void MoeCore::adam( const AdamOptions& o, int step, float grad_scale ) {
	CUDA_CHECK( cudaSetDevice( device ) );
	sum_ranks( shared_p.g, shared_p.used );
	for ( ParamPool* P : { &shared_p, &own_p } ) P->step( true, o, step, grad_scale, st );
	if ( train_norms ) {
		sum_ranks( norm_p.g, norm_p.used );
		norm_p.step( true, o, step, grad_scale, st );
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );
}

void MoeCore::keep_best() {
	CUDA_CHECK( cudaSetDevice( device ) );
	for ( ParamPool* P : { &shared_p, &own_p, &norm_p } ) P->keep_best( st );
	CUDA_CHECK( cudaStreamSynchronize( st ) );
}

namespace {

std::vector<uint16_t> to_fp16( const float* src, int n ) {
	std::vector<uint16_t> h( n );
	for ( int j = 0; j < n; ++j ) {
		const __half v = __float2half( src[j] );
		std::memcpy( &h[j], &v, 2 );
	}
	return h;
}

} // namespace

void MoeCore::best_scales( const std::vector<Tuned*>& tensors,
	std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out ) {
	CUDA_CHECK( cudaSetDevice( device ) );
	std::vector<float> hb[2];
	ParamPool* pools[] = { &shared_p, &own_p };
	for ( int i = 0; i < 2; ++i ) hb[i] = pools[i]->best_values();
	auto half = [&]( const float* dev, int n ) {
		const int i = pools[0]->holds( dev ) ? 0 : 1;
		return to_fp16( hb[i].data() + ( dev - pools[i]->s ), n );
	};
	for ( Tuned* t : tensors ) out.push_back( { t->name, { half( t->su, t->k ), half( t->sv, t->n ) } } );
}

void MoeCore::best_dense( std::vector<std::pair<std::string, std::vector<uint16_t>>>& out ) {
	CUDA_CHECK( cudaSetDevice( device ) );
	const std::vector<float> hb = norm_p.best_values();
	for ( const Dense& d : dense_t ) out.push_back( { d.name, to_fp16( hb.data() + ( d.w - norm_p.s ), d.n ) } );
}

std::string MoeCore::timing_report( bool reset ) {
	std::vector<std::pair<double, std::string>> v;
	double total = 0.0;
	for ( const auto& kv : times ) {
		v.push_back( { kv.second, kv.first } );
		if ( kv.first[0] != '(' ) total += kv.second;
	}
	std::sort( v.rbegin(), v.rend() );
	std::string out;
	char line[160];
	for ( const auto& e : v ) {
		std::snprintf( line, sizeof( line ), "  %-40s %8.2f s  %5.1f%%\n", e.second.c_str(), e.first, total > 0 ? 100.0 * e.first / total : 0.0 );
		out += line;
	}
	if ( reset ) times.clear();
	return out;
}

std::string MoeCore::memory_report() const {
	const double G = 1073741824.0;
	size_t fr = 0, tot = 0, pd = 0, ph = 0;
	for ( const ParamPool* P : { &shared_p, &own_p, &frozen_p, &norm_p } ) {
		if ( P->cap == 0 ) continue;   // (a pool the model does not use)
		pd += P->device_bytes();
		ph += P->host_bytes();
	}
	CUDA_CHECK( cudaSetDevice( device ) );
	CUDA_CHECK( cudaMemGetInfo( &fr, &tot ) );
	char out[900];
	std::snprintf( out, sizeof( out ),
		"  codes and FP16 scales (arena)   %6.2f GiB of %.2f\n"
		"  routed experts' codes (host)    %6.2f GiB, device stages 2 x %.2f GiB\n"
		"  dense copies (FP32)             %6.2f GiB\n"
		"  kept sublayer outputs           %6.2f GiB\n"
		"  state pool                      %6.2f GiB of %.2f\n"
		"  workspace (peak)                %6.2f GiB of %.2f\n"
		"  scale pools                     %6.2f GiB (shared %zu, %s %zu, norms %zu values; Adam state %s, %d-bit moments; %.2f GiB on the host)\n"
		"  device in use                   %6.2f GiB of %.2f\n",
		arena.offset_bytes / G, arena.total_bytes / G, host_codes.offset_bytes / G, stage_bytes / G, dense_bytes / G, kept_bytes / G, state.off / G,
		state.cap / G, ws.peak / G, ws.cap() / G, pd / G, shared_p.used, own_label, own_p.used, norm_p.used, opt_host ? "on the host" : "on the device",
		opt_bits, ph / G, ( tot - fr ) / G, tot / G );
	return out;
}

void MoeCore::shared_tensors( int li, std::vector<Tuned*>& v ) {
	Experts& x = moe_l[li];
	for ( Tuned* t : { &x.sg, &x.su, &x.sd } ) if ( t->k > 0 ) v.push_back( t );
}

void MoeCore::routed_tensors( int li, std::vector<Tuned*>& v ) {
	Experts& x = moe_l[li];
	for ( auto* list : { &x.eg, &x.eu, &x.ed } ) for ( Tuned& t : *list ) if ( t.k > 0 ) v.push_back( &t );
}

// ---- MoeModel ----

backend::stream_t MoeModel::stream() const { return core_->st; }

void MoeModel::set_tv_weight( float w ) {
	ENGINE_ASSERT( w >= 0.0f && w <= 1.0f, ( core_->who + ": the TV weight is in [0, 1]" ).c_str() );
	core_->tv_weight = w;
}

void MoeModel::freeze_routing( bool on ) { core_->frozen = on; }

const std::vector<int>& MoeModel::selection( int L ) const { return core_->last_ids.at( static_cast<size_t>( L - first_ ) ); }

void MoeModel::set_fp16( bool on ) { core_->fp16 = on; }

void MoeModel::set_expert_host( bool on, double device_gib ) {
	core_->expert_host = on;
	core_->expert_device_gib = device_gib;
}

void MoeModel::set_timing( bool on ) { core_->timing = on; }

std::string MoeModel::timing_report( bool reset ) { return core_->timing_report( reset ); }

std::string MoeModel::memory_report() const { return core_->memory_report(); }

std::vector<Dense*> MoeModel::dense_tensors() {
	std::vector<Dense*> v;
	for ( Dense& d : core_->dense_t ) v.push_back( &d );
	return v;
}

void MoeModel::set_train_norms( bool on ) { core_->train_norms = on; }

void MoeModel::set_keep_outputs( bool on ) { core_->keep_outputs = on; }

void MoeModel::set_optimizer( bool host, int moment_bits ) {
	ENGINE_ASSERT( moment_bits == 32 || moment_bits == 8, ( core_->who + ": Adam's moments are 32 or 8 bits" ).c_str() );
	core_->opt_host = host;
	core_->opt_bits = moment_bits;
}

void MoeModel::zero_grads() { core_->zero_grads(); }

void MoeModel::adam( const AdamOptions& o, int step, float grad_scale ) { core_->adam( o, step, grad_scale ); }

void MoeModel::keep_best() { core_->keep_best(); }

void MoeModel::best_dense( std::vector<std::pair<std::string, std::vector<uint16_t>>>& out ) { core_->best_dense( out ); }

// ---- the token embeddings ----

struct Embedding::Impl {
	std::vector<uint16_t> table;   // BF16 [vocab, hidden]
	int vocab = 0, hidden = 0;
};

Embedding::Embedding() : p_( std::make_unique<Impl>() ) {}

Embedding::~Embedding() = default;

bool Embedding::open( const std::string& model_dir, const std::string& tensor ) {
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir.c_str() ) ) return false;
	const char* name = tensor.c_str();
	const pod::SafeTensorMeta* t = repo.find( name );
	if ( t == nullptr || t->ndim != 2 ) return false;
	p_->vocab = t->shape[0];
	p_->hidden = t->shape[1];
	p_->table.resize( static_cast<size_t>( p_->vocab ) * p_->hidden );
	return repo.copy_host_bf16( name, p_->table.data(), p_->table.size() );
}

int Embedding::hidden() const { return p_->hidden; }

void Embedding::rows( const int* ids, int n, float* out ) const {
	const size_t H = static_cast<size_t>( p_->hidden );
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( ids[i] >= 0 && ids[i] < p_->vocab, "training embedding: a token id outside the vocabulary" );
		const uint16_t* r = p_->table.data() + static_cast<size_t>( ids[i] ) * H;
		for ( size_t j = 0; j < H; ++j ) {
			const uint32_t b = static_cast<uint32_t>( r[j] ) << 16;
			std::memcpy( out + i * H + j, &b, 4 );
		}
	}
}

} // namespace engine::train
