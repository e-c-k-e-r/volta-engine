// Tier-3 decode benchmark on TP=4 (real weights, eager launches, wall-clock).
//   M=1 decode   : single-slot autoregressive step (forward + argmax)
//   Mode A M=8   : causal verify block latency
//   Mode B       : one token per slot across `slots` independent requests
#include "engine/runtime/test_driver.h"
#if ENGINE_BACKEND_CUDA
#include <cuda_profiler_api.h>
#define PROFILER_START() CUDA_CHECK( cudaProfilerStart() )
#define PROFILER_STOP() CUDA_CHECK( cudaProfilerStop() )
#else
#define PROFILER_START() ( void ) 0
#define PROFILER_STOP() ( void ) 0
#endif
#include <cstring>
#include <cstdlib>

using namespace engine::runtime;

namespace impl {

void bench_model( const char* type, const char* dir, int steps ) {
	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = type;
	cfg.model_dir = dir;
	if ( const char* tp = std::getenv( "BENCH_TP" ) ) cfg.tp = std::atoi( tp );   // BENCH_TP=1: one GPU, no collectives (CUDA_VISIBLE_DEVICES picks which)
	cfg.spec_rows = std::getenv( "BENCH_SNAP" ) != nullptr;   // the verify snapshots (or journal) of a speculative round
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	const auto& meta = mc.metadata();
	const std::vector<int> prompt = { 15, 16, 17, 18, 19, 20, 21, 22 };
	mc.warm_graphs( std::getenv( "BENCH_VL" ) ? pod::MAX_BATCH : 8 );
	// BENCH_ONLY=L: only verify blocks of L rows (1: plain steps), BENCH_ITERS of them, after the prompt (a per-kernel profile of one width,
	// bracketed for nsys --capture-range=cudaProfilerApi)
	if ( const char* only = std::getenv( "BENCH_ONLY" ) ) {
		const int L = std::atoi( only ), n = std::getenv( "BENCH_ITERS" ) ? std::atoi( std::getenv( "BENCH_ITERS" ) ) : 100;
		ENGINE_ASSERT( L >= 1 && L <= pod::MAX_VERIFY, "bench_decode: BENCH_ONLY out of range (past MAX_BATCH rows: spec_verify_rows at least L)" );
		mc.reset_slot( 0 );
		std::vector<int> ctx( std::getenv( "BENCH_CTX" ) ? std::atoi( std::getenv( "BENCH_CTX" ) ) : 8 );
		for ( size_t i = 0; i < ctx.size(); ++i ) ctx[i] = 1000 + static_cast<int>( i * 7919 % 20000 );
		mc.prefill( ctx.data(), static_cast<int>( ctx.size() ), 0 );
		const int pos = static_cast<int>( ctx.size() );
		int block[pod::MAX_VERIFY], preds[pod::MAX_VERIFY];
		for ( int i = 0; i < L; ++i ) block[i] = prompt[i % 8] + i / 8;
		// one untimed block first: a graph variant the context selects (QSA / DSA wide selection) is captured on its first forward
		mc.checkpoint( 0 );
		mc.forward( block, L, pos, 0 );
		mc.sample( preds, L );
		mc.rollback( 0 );
		// nsys --capture-range=cudaProfilerApi records only these forwards (not the load, the graph warm-up or the prompt). BENCH_SNAP=1: as a
		// speculative round (the per-row state snapshots or journal on, the slot committed to the middle row after)
		const bool snap = std::getenv( "BENCH_SNAP" ) != nullptr && L > 1;
		PROFILER_START();
		auto t0 = std::chrono::steady_clock::now();
		for ( int i = 0; i < n; ++i ) {
			mc.checkpoint( 0 );
			if ( snap ) mc.set_spec_snapshot( true );
			mc.forward( block, L, pos, 0 );
			mc.sample( preds, L );
			if ( snap ) {
				mc.commit_spec_rows( 0, 0, L / 2 );
				mc.set_spec_snapshot( false );
			}
			mc.rollback( 0 );
		}
		const double ms = test::ms_since( t0 ) / n;
		PROFILER_STOP();
		std::printf( "   %d-row forward : %.3f ms (%d iterations)\n", L, ms, n );
		mc.shutdown();
		return;
	}

	// M=1 decode
	mc.reset_slot( 0 );
	// BENCH_CTX=<n> prefills n tokens first so attention reads a real context (default: the 8-token prompt)
	std::vector<int> ctx_prompt = prompt;
	if ( const char* env = std::getenv( "BENCH_CTX" ) ) {
		ctx_prompt.clear();
		for ( int i = 0; i < std::atoi( env ); ++i ) ctx_prompt.push_back( 1000 + ( i * 7919 ) % 20000 );
	}
	int tok = mc.prefill( ctx_prompt.data(), static_cast<int>( ctx_prompt.size() ), 0 );
	int pos = static_cast<int>( ctx_prompt.size() );
	for ( int i = 0; i < 4; ++i ) { mc.forward( &tok, 1, pos++, 0 ); tok = mc.sample_one(); } // warmup
	// Profiler window (nvprof --profile-from-start off) covers steady-state M=1 decode only
	const bool prof_a = std::getenv( "BENCH_PROF_A" ) != nullptr; // profile the M=8 block instead of M=1
	const bool prof_b = std::getenv( "BENCH_PROF_B" ) != nullptr; // profile the multi-slot steps (Mode B) instead
	if ( !prof_a && !prof_b ) PROFILER_START();
	auto t0 = std::chrono::steady_clock::now();
	for ( int i = 0; i < steps; ++i ) {
		mc.forward( &tok, 1, pos++, 0 );
		tok = mc.sample_one();
	}
	const double m1_ms = test::ms_since( t0 ) / steps;
	if ( !prof_a && !prof_b ) PROFILER_STOP();

	// Mode A: M=8 causal block (state rolled back each iteration)
	const int iters = 16;
	int block[pod::MAX_BATCH];
	for ( int i = 0; i < pod::MAX_BATCH; ++i ) block[i] = prompt[i % 8] + i / 8;
	int preds[pod::MAX_BATCH];
	if ( prof_a && !prof_b ) PROFILER_START();
	t0 = std::chrono::steady_clock::now();
	// BENCH_SNAP=1 runs the block the way a speculative round does (per-row state snapshots on, a commit after).
	const bool snap = std::getenv( "BENCH_SNAP" ) != nullptr;
	for ( int i = 0; i < iters; ++i ) {
		if ( snap ) {
			mc.set_spec_snapshot( true );
			mc.forward( block, 8, pos, 0 );
			mc.sample( preds, 8 );
			mc.commit_spec_row( 0, 3 );
			mc.set_spec_snapshot( false );
		}
		else {
			mc.checkpoint( 0 );
			mc.forward( block, 8, pos, 0 );
			mc.sample( preds, 8 );
			mc.rollback( 0 );
		}
	}
	const double m8_ms = test::ms_since( t0 ) / iters;
	if ( prof_a && !prof_b ) PROFILER_STOP();

	// BENCH_VL=2,3,4 (up to MAX_BATCH rows) times causal verify blocks of those widths (checkpoint, forward, sample, rollback) after the M=8 block
	if ( const char* vl = std::getenv( "BENCH_VL" ) ) {
		for ( const char* q = vl; *q; ) {
			const int L = std::atoi( q );
			if ( L >= 1 && L <= pod::MAX_BATCH ) {
				auto tv = std::chrono::steady_clock::now();
				for ( int i = 0; i < iters; ++i ) {
					mc.checkpoint( 0 );
					mc.forward( block, L, pos, 0 );
					mc.sample( preds, L );
					mc.rollback( 0 );
				}
				std::printf( "   verify block L=%d : %.2f ms/block\n", L, test::ms_since( tv ) / iters );
			}
			while ( *q && *q != ',' ) ++q;
			if ( *q == ',' ) ++q;
		}
	}

	std::printf( "\n=== %s decode benchmark (TP=%d) ===\n", type, meta.tp_size );
	std::printf( "   M=1 decode        : %.2f ms/token (%.2f tok/s)\n", m1_ms, 1000.0 / m1_ms );
	std::printf( "   Mode A M=8 verify : %.2f ms/block (%.2fx M=1)\n", m8_ms, m8_ms / m1_ms );

	// Mode B: one row per slot
	const int slots = MIN( meta.max_slots, 8 );
	if ( slots > 1 ) {
		int ids[8], positions[8], toks[8];
		for ( int s = 0; s < slots; ++s ) {
			mc.reset_slot( s );
			toks[s] = mc.prefill( ctx_prompt.data(), static_cast<int>( ctx_prompt.size() ), s );
			ids[s] = s;
			positions[s] = static_cast<int>( ctx_prompt.size() );
		}
		if ( prof_b ) PROFILER_START();
		t0 = std::chrono::steady_clock::now();
		const int b_steps = steps / 2;
		for ( int i = 0; i < b_steps; ++i ) {
			mc.forward( toks, pod::BatchRows::batched( slots, ids, positions ) );
			mc.sample( toks, slots );
			for ( int s = 0; s < slots; ++s ) positions[s]++;
		}
		const double b_ms = test::ms_since( t0 ) / b_steps;
		if ( prof_b ) PROFILER_STOP();
		std::printf( "   Mode B x%d slots   : %.2f ms/step (%.1f aggregate tok/s)\n", slots, b_ms, slots * 1000.0 / b_ms );
	}
	mc.shutdown();
}

} // namespace impl

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	// --model M (repeatable: an architecture or a checkpoint directory; Gemma 4 and DeepSeek too), --all: Qwen3.8-27B, GLM and Flash-Next; Qwen3.8-27B without either
	test::refuse_family_flags( argc, argv );
	std::vector<test::TestModel> models;
	for ( int i = 1; i < argc; ++i ) {
		if ( !std::strcmp( argv[i], "--model" ) && i + 1 < argc ) models.push_back( test::resolve_model( argv[++i] ) );
		else if ( !std::strcmp( argv[i], "--all" ) ) for ( const char* t : { "qwen3_5", "glm5_next", "qwen4_exp" } ) models.push_back( test::resolve_model( t ) );
	}
	if ( models.empty() ) models.push_back( test::resolve_model( "qwen3_5" ) );
	for ( const test::TestModel& m : models ) {
		ENGINE_ASSERT( m.is( "qwen3_5" ) || m.is( "glm5_next" ) || m.is( "qwen4_exp" ) || m.is( "gemma4" ) || m.is( "deepseek_v41" ),
			"bench_decode: --model qwen3_5, glm5_next, qwen4_exp, gemma4 or deepseek_v41" );
		impl::bench_model( m.type.c_str(), m.dir.c_str(), m.is( "glm5_next" ) ? 30 : 50 );
	}
	std::printf( "\n[+] Benchmark complete.\n" );
	return 0;
}
