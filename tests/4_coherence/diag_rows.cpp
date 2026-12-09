// Diagnostic, no pass/fail: how much a row's logits depend on the forward it runs in. Greedy-decodes N tokens of a few prompts one row at a
// time (the plain decode path), then feeds the same tokens again as causal blocks of L rows (what a single-slot speculative round verifies)
// and as joint blocks of two slots, L / 2 rows each (what a joint round verifies), and compares every row's top candidates with the one-row
// run: argmax flips, rows whose top-8 logits are bit-identical, and the largest difference of the plain pick's logit. A source of
// difference is attributed by rerunning with one option changed (ENGINE_DEBUG_ROUTER_FUSED=0, ...).
//   diag_rows [--model qwen3_5 | qwen4_exp | glm5_next | deepseek_v41 | DIR] [--tokens N] [--rows 2,4,8,16] [--no-joint] [--verbose] [--trace L [--trace-at S]]
#include "engine/runtime/test_driver.h"
#include "engine/loader/tokenizer.h"
#include "engine/loader/deepseek_encoding.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace engine::runtime;

namespace {

struct Stats {
	int rows = 0, flips = 0, identical = 0;
	double max_diff = 0.0, sum_diff = 0.0;
	int compared = 0;
	float flip_gap_max = 0.0f;   // the plain run's top-2 gap at a flip (how near the tie was)
	void add( const Candidates& plain, const Candidates& other ) {
		++rows;
		if ( other.ids[0] != plain.ids[0] ) {
			++flips;
			flip_gap_max = std::max( flip_gap_max, plain.logits[0] - plain.logits[1] );
		}
		bool same = true;
		for ( int k = 0; k < 8 && k < plain.n; ++k ) same = same && other.ids[k] == plain.ids[k] && other.logits[k] == plain.logits[k];
		identical += same ? 1 : 0;
		for ( int k = 0; k < other.n; ++k ) {
			if ( other.ids[k] != plain.ids[0] ) continue;
			const double d = std::fabs( static_cast<double>( other.logits[k] ) - plain.logits[0] );
			max_diff = std::max( max_diff, d );
			sum_diff += d;
			++compared;
			break;
		}
	}
	void print( const char* what ) const {
		std::printf( "%-22s rows %4d  bit-identical top-8 %5.1f%%  argmax flips %3d (plain gap at most %.4f)  |d logit| max %.5f mean %.6f\n", what, rows,
			rows ? 100.0 * identical / rows : 0.0, flips, flip_gap_max, max_diff, compared ? sum_diff / compared : 0.0 );
	}
};

}   // namespace

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	const test::TestModel tm = test::model_arg( argc, argv, "qwen3_5" );
	auto has = [&]( const char* f ) { for ( int a = 1; a < argc; ++a ) if ( std::string( argv[a] ) == f ) return true; return false; };
	int n_new = 64;
	std::vector<int> Ls = { 2, 4, 8, 16 };
	for ( int a = 1; a + 1 < argc; ++a ) {
		if ( std::string( argv[a] ) == "--tokens" ) n_new = std::max( 8, std::atoi( argv[a + 1] ) );
		if ( std::string( argv[a] ) == "--rows" ) {
			Ls.clear();
			for ( const char* p = argv[a + 1]; *p; ) {
				Ls.push_back( std::atoi( p ) );
				while ( *p && *p != ',' ) ++p;
				if ( *p == ',' ) ++p;
			}
		}
	}
	const bool joint = !has( "--no-joint" );
	const bool verbose = has( "--verbose" );   // the rows of the causal blocks that differ, with their positions
	const bool glm = tm.is( "glm5_next" ), ds = tm.is( "deepseek_v41" );
	engine::loader::Tokenizer tok;
	ENGINE_ASSERT( tok.load( tm.dir.c_str() ), "tokenizer load failed" );
	auto prompt_ids = [&]( const std::string& user ) {
		if ( ds ) {
			std::string prompt, err;
			const nlohmann::json msgs = nlohmann::json::array( { { { "role", "user" }, { "content", user } } } );
			ENGINE_ASSERT( engine::loader::deepseek_v41_encode( msgs.dump(), std::string(), engine::loader::DeepseekEncodeOptions(), &prompt, &err ), "encode" );
			return tok.encode( prompt, false );
		}
		std::vector<int> ids = glm ? tok.encode( "[gMASK]<sop><|user|>", false ) : std::vector<int>{ 248045, 846, 198 };
		const std::vector<int> body = tok.encode( user, false );
		ids.insert( ids.end(), body.begin(), body.end() );
		if ( glm ) {
			const std::vector<int> end = tok.encode( "<|assistant|></think>", false );
			ids.insert( ids.end(), end.begin(), end.end() );
			return ids;
		}
		const std::vector<int> tail = { 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };
		ids.insert( ids.end(), tail.begin(), tail.end() );
		return ids;
	};
	const std::vector<std::vector<int>> prompts = {
		prompt_ids( "Write a Python function that checks whether a string is a palindrome, with a docstring and three unit tests." ),
		prompt_ids( "Explain how a hash map handles collisions, with a short C++ example of open addressing." ),
		prompt_ids( "Name three prime numbers and say why each is prime." ),
	};

	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = tm.type;
	cfg.model_dir = tm.dir;
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	// --trace L (with trace_layers set): prompt 0, L one-row steps, then the same L positions as one causal block, nothing else (the model's
	// layer trace then holds both for a row-by-row comparison)
	int trace_l = 0, trace_at = 0;
	for ( int a = 1; a + 1 < argc; ++a ) if ( std::string( argv[a] ) == "--trace" ) trace_l = std::atoi( argv[a + 1] );
	for ( int a = 1; a + 1 < argc; ++a ) if ( std::string( argv[a] ) == "--trace-at" ) trace_at = std::atoi( argv[a + 1] );   // generated tokens before the block
	if ( trace_l > 0 ) {
		mc.reset_slot( 0 );
		int t = mc.prefill( prompts[0].data(), static_cast<int>( prompts[0].size() ), 0 );
		const int pos0 = static_cast<int>( prompts[0].size() );
		std::vector<int> ts;
		for ( int s = 0; s < trace_at + trace_l; ++s ) {
			ts.push_back( t );
			mc.forward( &t, 1, pos0 + s, 0 );
			int pred[1];
			mc.sample( pred, 1 );
			t = pred[0];
		}
		mc.reset_slot( 0 );
		mc.prefill( prompts[0].data(), static_cast<int>( prompts[0].size() ), 0 );
		for ( int s = 0; s < trace_at; ++s ) mc.forward( &ts[s], 1, pos0 + s, 0 );
		mc.forward( ts.data() + trace_at, trace_l, pos0 + trace_at, 0 );
		std::printf( "traced %d one-row steps and one block of %d at position %d\n", trace_l, trace_l, pos0 + trace_at );
		mc.shutdown();
		return 0;
	}
	mc.warm_graphs( pod::MAX_BATCH );

	// the one-row reference: token t[s + 1] is the argmax of step s's candidates (t[0] from the prefill)
	const size_t P = prompts.size();
	std::vector<std::vector<int>> toks( P );
	std::vector<std::vector<Candidates>> ref( P );
	for ( size_t p = 0; p < P; ++p ) {
		mc.reset_slot( 0 );
		int t = mc.prefill( prompts[p].data(), static_cast<int>( prompts[p].size() ), 0 );
		int pos = static_cast<int>( prompts[p].size() );
		for ( int s = 0; s < n_new; ++s ) {
			toks[p].push_back( t );
			mc.forward( &t, 1, pos++, 0 );
			Candidates c[1];
			mc.sample_topk( 1, c );
			ref[p].push_back( c[0] );
			t = c[0].ids[0];
		}
	}
	// the same run again: the one-row path itself is deterministic
	{
		Stats st;
		mc.reset_slot( 0 );
		mc.prefill( prompts[0].data(), static_cast<int>( prompts[0].size() ), 0 );
		int pos = static_cast<int>( prompts[0].size() );
		for ( int s = 0; s < n_new; ++s ) {
			mc.forward( &toks[0][s], 1, pos++, 0 );
			Candidates c[1];
			mc.sample_topk( 1, c );
			st.add( ref[0][s], c[0] );
		}
		st.print( "one row, repeated" );
	}
	for ( int L : Ls ) {
		Stats st;
		for ( size_t p = 0; p < P; ++p ) {
			mc.reset_slot( 0 );
			mc.prefill( prompts[p].data(), static_cast<int>( prompts[p].size() ), 0 );
			const int pos0 = static_cast<int>( prompts[p].size() );
			for ( int i = 0; i + L <= n_new; i += L ) {
				mc.forward( &toks[p][i], L, pos0 + i, 0 );
				std::vector<Candidates> c( L );
				mc.sample_topk( L, c.data() );
				for ( int j = 0; j < L; ++j ) {
					if ( verbose && ( c[j].ids[0] != ref[p][i + j].ids[0] || c[j].logits[0] != ref[p][i + j].logits[0] ) )
						std::printf( "  L %d prompt %zu: row %d of the block at position %d (generated token %d) differs: top logit %.4f against %.4f\n", L, p, j,
							pos0 + i + j, i + j, c[j].logits[0], ref[p][i + j].logits[0] );
					st.add( ref[p][i + j], c[j] );
				}
			}
		}
		char what[64];
		std::snprintf( what, sizeof( what ), "causal block of %d", L );
		st.print( what );
	}
	if ( joint ) {
		// prompts 0 and 1 in slots 0 and 1, each block L / 2 rows of each
		for ( int L : Ls ) {
			if ( L < 2 ) continue;
			const int h = L / 2;
			Stats st;
			mc.reset_slot( 0 );
			mc.reset_slot( 1 );
			mc.prefill( prompts[0].data(), static_cast<int>( prompts[0].size() ), 0 );
			mc.prefill( prompts[1].data(), static_cast<int>( prompts[1].size() ), 1 );
			const int pa = static_cast<int>( prompts[0].size() ), pb = static_cast<int>( prompts[1].size() );
			for ( int i = 0; i + h <= n_new; i += h ) {
				std::vector<int> t( L ), slot( L ), pos( L );
				for ( int j = 0; j < h; ++j ) {
					t[j] = toks[0][i + j], slot[j] = 0, pos[j] = pa + i + j;
					t[h + j] = toks[1][i + j], slot[h + j] = 1, pos[h + j] = pb + i + j;
				}
				mc.forward( t.data(), pod::BatchRows::batched( L, slot.data(), pos.data() ) );
				std::vector<Candidates> c( L );
				mc.sample_topk( L, c.data() );
				for ( int j = 0; j < h; ++j ) {
					st.add( ref[0][i + j], c[j] );
					st.add( ref[1][i + j], c[h + j] );
				}
			}
			char what[64];
			std::snprintf( what, sizeof( what ), "joint block of %d", L );
			st.print( what );
		}
	}
	mc.shutdown();
	return 0;
}
