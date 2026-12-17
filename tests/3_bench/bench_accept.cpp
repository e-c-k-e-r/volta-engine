// Draft acceptance characterisation (O5): speculative decode on a spread of prompts with Qwen's thinking
// enabled (the regime DFlash2 was trained on) or suppressed (--nothink), reporting per-position candidate
// quality: how often the drafter's best candidate / its top-k set / the selector walk hit the target's token.
//   bench_accept [--model qwen3_5 | glm5_next | DIR] [--nothink] [--tokens N] [--prompts K] [--temp T]   (T > 0 samples, top_p 0.95)
//   bench_accept --model <gemma4 | qwen4_exp dir> --draft <dir> ...   (another target and drafter; Gemma 4 prompts use its turn format, Qwen4-35B-A3B
//   its chat template)
//   bench_accept --model <qwen4_exp dir> --mtp ...   (the model's MTP head instead of a drafter; no per-position table)
//   bench_accept ... --joint N   (greedy, N prompts at a time speculating together in joint rounds; tok/s is their combined rate, --profile adds the
//   joint rounds' stage times)
#include "engine/runtime/test_driver.h"
#include "engine/loader/tokenizer.h"
#include "engine/loader/chat_template.h"
#include <cstdlib>
#include <cstring>

using namespace engine::runtime;

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	bool think = true;
	int n_tokens = 256;
	int n_prompts = 100;
	float temp = 0.0f;
	std::vector<float> depths = { -1.0f };   // --depths a,b,c: the survival threshold of the depth policy for each pass (-1 = the whole block)
	const char* draft_dir = nullptr;
	bool mtp = false;
	int joint = 1;
	for ( int i = 1; i < argc; ++i ) {
		if ( !std::strcmp( argv[i], "--model" ) && i + 1 < argc ) ++i;
		else if ( !std::strcmp( argv[i], "--draft" ) && i + 1 < argc ) draft_dir = argv[++i];
		else if ( !std::strcmp( argv[i], "--nothink" ) ) think = false;
		else if ( !std::strcmp( argv[i], "--mtp" ) ) mtp = true;
		else if ( !std::strcmp( argv[i], "--joint" ) && i + 1 < argc ) joint = std::max( 1, std::atoi( argv[++i] ) );
		else if ( !std::strcmp( argv[i], "--tokens" ) && i + 1 < argc ) n_tokens = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--prompts" ) && i + 1 < argc ) n_prompts = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--temp" ) && i + 1 < argc ) temp = static_cast<float>( std::atof( argv[++i] ) );
		else if ( !std::strcmp( argv[i], "--depths" ) && i + 1 < argc ) {
			depths.clear();
			for ( const char* q = argv[++i]; *q; ) {
				depths.push_back( static_cast<float>( std::atof( q ) ) );
				while ( *q && *q != ',' ) ++q;
				if ( *q == ',' ) ++q;
			}
		}
	}
	const char* prompts[] = {
		"Solve step by step: what is 17 * 23 + 144 / 12? Show your reasoning.",
		"Write a Python function that returns the n-th Fibonacci number using memoization, and explain the complexity.",
		"Explain how a hash table handles collisions, and compare chaining with open addressing.",
		"A train leaves at 3pm going 60 mph, another leaves at 4pm going 80 mph on the same track. When does the second catch up?",
		"Write a C function to reverse a singly linked list in place, then walk through it on a 4-node example.",
		"What are the main differences between TCP and UDP? Give use cases for each.",
		"Prove that the square root of 2 is irrational.",
		"Write a SQL query to find the second highest salary in an employees table and explain how it works.",
	};
	const char* one_prompt = std::getenv( "BENCH_PROMPT" ); // measure a single prompt of your own
	const int total = one_prompt ? 1 : static_cast<int>( sizeof( prompts ) / sizeof( prompts[0] ) );

	const test::TestModel tm = test::model_arg( argc, argv, "qwen3_5" );
	const bool glm = tm.is( "glm5_next" ), gemma = tm.is( "gemma4" ), qwen4 = tm.is( "qwen4_exp" );
	ENGINE_ASSERT( tm.is( "qwen3_5" ) || glm || ( ( gemma || qwen4 ) && ( draft_dir || mtp ) ), "bench_accept: --model qwen3_5, glm5_next, or gemma4 / qwen4_exp with --draft or --mtp" );
	const char* dir = tm.dir.c_str();
	engine::loader::Tokenizer tok;
	ENGINE_ASSERT( tok.load( dir ), "tokenizer load failed" );
	engine::loader::ChatTemplate chat;
	ENGINE_ASSERT( gemma || chat.load( dir ), "chat template load failed" );
	const bool qwen4_tpl = qwen4;   // Qwen4-35B-A3B and Flash-Next: the model's own template (Qwen4 has its own tokenizer)
	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = tm.type;
	cfg.model_dir = dir;
	cfg.speculate = true;
	if ( !mtp ) cfg.draft_model_dir = draft_dir ? draft_dir : ( glm ? test::GLM_DRAFT_DIR : test::QWEN_DRAFT_DIR );
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	ENGINE_ASSERT( mc.has_speculator(), "bench_accept: no speculator" );
	mc.warm_graphs( joint > 1 ? 16 : 8 );   // joint rounds verify up to 16 rows
	if ( !mtp ) mc.spec().set_diag( true );
	for ( int i = 1; i < argc; ++i ) {
		if ( !std::strcmp( argv[i], "--profile" ) && !mtp ) mc.spec().set_profile( true );
	}

	auto build_ids = [&]( int pi ) {
		std::vector<int> ids;
		if ( gemma ) {
			// <bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n
			ids = { 2, 105 };
			const std::vector<int> body = tok.encode( std::string( "user\n" ) + ( one_prompt ? one_prompt : prompts[pi] ), false );
			ids.insert( ids.end(), body.begin(), body.end() );
			const std::vector<int> head = tok.encode( "model\n", false );
			ids.insert( ids.end(), { 106, 107, 105 } );
			ids.insert( ids.end(), head.begin(), head.end() );
		}
		else if ( glm || qwen4_tpl ) {
			// the model's chat template at its default effort (Qwen4-35B-A3B: high, as its drafter's data; Flash-Next: xhigh, it has no "high")
			engine::loader::ChatTemplateOptions opts;
			opts.enable_thinking = think;
			const std::vector<engine::loader::ChatMessage> msg = { { "user", ( one_prompt ? one_prompt : prompts[pi] ) } };
			if ( qwen4_tpl ) opts.reasoning_effort = "high";
			std::string text = chat.render( msg, opts );
			if ( text.empty() && qwen4_tpl ) {
				opts.reasoning_effort = "xhigh";
				text = chat.render( msg, opts );
			}
			if ( text.empty() && qwen4_tpl && !think ) {   // Qwen4-35B-A3B takes thinking off only with the effort "off"
				opts.reasoning_effort = "off";
				text = chat.render( msg, opts );
			}
			ENGINE_ASSERT( !text.empty(), "bench_accept: the chat template rejected the prompt" );
			ids = tok.encode( text, false );
		}
		else {
			ids = { 248045, 846, 198 };
			const std::vector<int> body = tok.encode( ( one_prompt ? one_prompt : prompts[pi] ), false );
			ids.insert( ids.end(), body.begin(), body.end() );
			const std::vector<int> tail = think
				? std::vector<int>{ 248046, 198, 248045, 74455, 198, 248068, 198 }
				: std::vector<int>{ 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };
			ids.insert( ids.end(), tail.begin(), tail.end() );
		}
		return ids;
	};
	auto report = [&]( int pi, const test::GenStats& st ) {
		std::printf( "  prompt %d: %3zu tokens, %2d rounds, acceptance %3d/%3d (%.0f%%), %.1f tok/s | \"%.50s\"\n", pi,
			st.tokens.size(), st.rounds, st.accepted, st.proposed, st.proposed ? 100.0 * st.accepted / st.proposed : 0.0,
			st.decode_tok_s(), tok.decode( std::vector<int>( st.tokens.begin(), st.tokens.begin() + MIN( 24, static_cast<int>( st.tokens.size() ) ) ) ).c_str() );
	};

	for ( const float depth : depths ) {
	std::printf( "\n--- depth threshold %.2f ---\n", depth );
	int rounds = 0, proposed = 0, accepted = 0, produced = 0;
	double ms = 0.0;
	for ( int pi = 0; pi < total && pi < n_prompts; pi += joint ) {
		if ( joint > 1 ) {
			std::vector<std::vector<int>> group;
			for ( int j = pi; j < pi + joint && j < total && j < n_prompts; ++j ) group.push_back( build_ids( j ) );
			const std::vector<test::GenStats> sts = test::generate_joint( mc, group, n_tokens );
			for ( size_t j = 0; j < sts.size(); ++j ) {
				report( pi + static_cast<int>( j ), sts[j] );
				rounds += sts[j].rounds;
				proposed += sts[j].proposed;
				accepted += sts[j].accepted;
				produced += static_cast<int>( sts[j].tokens.size() ) - 1;
			}
			ms += sts[0].decode_ms;   // the group's wall time, once
			continue;
		}
		const std::vector<int> ids = build_ids( pi );
		test::GenStats st;
		if ( temp <= 0.0f ) {
			st = test::generate( mc, ids, n_tokens, true, 0, 0, depth );
		}
		else {
			SamplingParams sp;
			sp.temperature = temp;
			sp.top_p = 0.95f;
			sp.seed = 1000 + pi;
			Rng rng( sp.seed );
			mc.reset_slot( 0 );
			Candidates c;
			auto t0 = std::chrono::steady_clock::now();
			int tok = sample_token( ( mc.prefill( ids.data(), static_cast<int>( ids.size() ), 0, 0, &c ), c ), sp, rng );
			st.tokens.push_back( tok );
			int pos = static_cast<int>( ids.size() );
			t0 = std::chrono::steady_clock::now();
			while ( static_cast<int>( st.tokens.size() ) < n_tokens && !mc.is_eos( tok ) ) {
				const SpecResult r = mc.speculate( 0, tok, pos, depth, &sp, &rng );
				st.rounds++;
				st.proposed += r.proposed;
				st.accepted += r.accepted;
				pos = r.next_pos;
				for ( int i = 0; i < r.emitted_count && static_cast<int>( st.tokens.size() ) < n_tokens; ++i ) {
					tok = r.emitted[i];
					st.tokens.push_back( tok );
					if ( mc.is_eos( tok ) ) break;
				}
			}
			st.decode_ms = test::ms_since( t0 );
		}
		report( pi, st );
		rounds += st.rounds;
		proposed += st.proposed;
		accepted += st.accepted;
		produced += static_cast<int>( st.tokens.size() ) - 1;
		ms += st.decode_ms;
	}
	std::printf( "\n=== %s regime: %d rounds, acceptance %d/%d (%.1f%%), %.2f tokens/round, %.1f tok/s ===\n",
		think ? "thinking" : "no-think", rounds, accepted, proposed, proposed ? 100.0 * accepted / proposed : 0.0,
		rounds ? static_cast<double>( produced ) / rounds : 0.0, ms > 0.0 ? produced * 1000.0 / ms : 0.0 );
	}
	if ( !mtp ) {
		const auto& d = mc.spec().diag();
		std::printf( "  pos |  seen | best==target | target in top-16 | walk==target\n" );
		for ( int k = 0; k < 7; ++k ) {
			if ( d.seen[k] == 0 ) continue;
			std::printf( "   %d  | %5d | %5.1f%%       | %5.1f%%           | %5.1f%%\n", k, d.seen[k],
				100.0 * d.top1[k] / d.seen[k], 100.0 * d.in_topk[k] / d.seen[k], 100.0 * d.walk[k] / d.seen[k] );
		}
		mc.spec().profile_dump();
	}
	mc.shutdown();
	return 0;
}
