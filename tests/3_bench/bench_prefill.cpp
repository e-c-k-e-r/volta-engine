// Prefill throughput: tokens/s for a synthetic prompt at several chunk sizes. BENCH_PROFILE=1 brackets the final run
// with cudaProfilerStart/Stop for nvprof --profile-from-start off. BENCH_GLM=1 / BENCH_FLASH=1 pick GLM / Flash-Next (default Qwen), BENCH_MODEL any
// checkpoint (an architecture or a directory); BENCH_TP sets the rank count.
// BENCH_TEXT=file: the prompt is the file's first tokens instead of random ids (a MoE model's routes then follow real text).
// BENCH_HEAT_OUT=file: rank 0's routes per MoE layer and local expert over the last run, a line per layer (bench_moe_prefill's BENCH_COUNTS).
// BENCH_CANDS=1: the last row's top candidates after each timed run.
//   bench_prefill [tokens] [chunk ...]
#include "engine/runtime/test_driver.h"
#include "engine/loader/tokenizer.h"
#include <fstream>
#include <iterator>
#include <cuda_profiler_api.h>
#include <cstdlib>

using namespace engine::runtime;

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	const int n = argc > 1 ? std::atoi( argv[1] ) : 2048;
	std::vector<int> chunks;
	for ( int i = 2; i < argc; ++i ) chunks.push_back( std::atoi( argv[i] ) );
	if ( chunks.empty() ) chunks = { 16, 64, 128 };
	ModelCluster mc;
	ClusterConfig cfg;
	const bool glm = std::getenv( "BENCH_GLM" ) != nullptr;
	const bool flash = std::getenv( "BENCH_FLASH" ) != nullptr;   // Qwen3.8-Flash-Next (qwen4_exp)
	cfg.model_type = glm ? "glm5_next" : flash ? "qwen4_exp" : "qwen3_5";
	cfg.model_dir = glm ? test::GLM_DIR : flash ? test::FLASH_DIR : test::QWEN_DIR;
	if ( const char* dir = std::getenv( "BENCH_MODEL" ) ) {   // any checkpoint (an architecture name or a directory, as --model elsewhere)
		const test::TestModel m = test::resolve_model( dir );
		cfg.model_type = m.type;
		cfg.model_dir = m.dir;
	}
	if ( const char* tp = std::getenv( "BENCH_TP" ) ) cfg.tp = std::atoi( tp );   // BENCH_TP=1: one GPU, no collectives (CUDA_VISIBLE_DEVICES picks which)
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	if ( !glm || std::getenv( "BENCH_WARM" ) ) mc.warm_graphs( 8 );  // BENCH_WARM=1: warm the decode graphs for GLM too
	std::vector<int> ids( n );
	uint32_t st = 12345u;
	for ( auto& t : ids ) { st = st * 1664525u + 1013904223u; t = 1000 + static_cast<int>( ( st >> 16 ) % 100000 ); }
	if ( const char* text = std::getenv( "BENCH_TEXT" ) ) {
		engine::loader::Tokenizer tok;
		ENGINE_ASSERT( tok.load( cfg.model_dir.c_str() ), "bench_prefill: tokenizer" );
		std::ifstream f( text, std::ios::binary );
		const std::vector<int> t = tok.encode( std::string( std::istreambuf_iterator<char>( f ), std::istreambuf_iterator<char>() ), false );
		ENGINE_ASSERT( static_cast<int>( t.size() ) >= n, "bench_prefill: BENCH_TEXT holds fewer tokens than asked for" );
		std::copy_n( t.begin(), n, ids.begin() );
	}
	const bool prof = std::getenv( "BENCH_PROFILE" ) != nullptr;
	for ( size_t ci = 0; ci < chunks.size(); ++ci ) {
		for ( int rep = 0; rep < 2; ++rep ) {
			mc.reset_slot( 0 );
			const bool last = ( ci + 1 == chunks.size() ) && rep == 1;
			const char* heat_out = std::getenv( "BENCH_HEAT_OUT" );
			std::vector<std::vector<uint32_t>> heat;
			int heat_layers = 0, heat_experts = 0;
			if ( heat_out && last ) mc.expert_heat( heat, heat_layers, heat_experts );   // reads and resets the counters
			if ( prof && last ) CUDA_CHECK( cudaProfilerStart() );
			const auto t0 = std::chrono::steady_clock::now();
			Candidates cand;
			const bool want = std::getenv( "BENCH_CANDS" ) != nullptr;
			mc.prefill( ids.data(), n, 0, chunks[ci], want ? &cand : nullptr );
			const double ms = test::ms_since( t0 );
			if ( want && rep == 1 ) {   // the last row's top candidates (A/Bs of prefill paths that round differently)
				std::printf( "  last row's top %d:", MIN( cand.n, 8 ) );
				for ( int i = 0; i < MIN( cand.n, 8 ); ++i ) std::printf( " %d:%.4f", cand.ids[i], cand.logits[i] );
				std::printf( "\n" );
			}
			if ( prof && last ) CUDA_CHECK( cudaProfilerStop() );
			if ( heat_out && last && mc.expert_heat( heat, heat_layers, heat_experts ) ) {
				std::ofstream o( heat_out );
				for ( int l = 0; l < heat_layers; ++l ) {
					for ( int e = 0; e < heat_experts; ++e ) o << heat[0][static_cast<size_t>( l ) * heat_experts + e] << ( e + 1 < heat_experts ? " " : "\n" );
				}
				std::printf( "  routes of %d layers x %d experts (rank 0) written to %s\n", heat_layers, heat_experts, heat_out );
			}
			if ( std::getenv( "BENCH_DECODE_AFTER" ) ) {  // one decode step (graph replay when warmed) after the prefill
				int tok = 1000;
				for ( int d = 0; d < std::atoi( std::getenv( "BENCH_DECODE_AFTER" ) ); ++d ) {
					mc.forward( &tok, 1, n + d, 0 );
					std::printf( "  decode step %d after prefill ok\n", d );
				}
			}
			if ( rep == 1 ) std::printf( "  chunk %3d: %d tokens in %8.1f ms = %7.0f tok/s  (%.1f ms per chunk)\n", chunks[ci], n, ms, n * 1000.0 / ms,
				ms / ( ( n + MAX( 1, chunks[ci] ) - 1 ) / MAX( 1, chunks[ci] ) ) );
		}
	}
	mc.shutdown();
	return 0;
}
