// Tier 4: greedy decoding with the MTP head as speculator reproduces plain greedy decoding token for token, on a short prompt and
// on a long one (several prefill chunks, so the head's prompt KV and the carried hidden row are exercised), and it accepts drafts.
// --dflash (Flash-Next, Qwen4-35B-A3B, GLM): the same with a DFlash2 drafter (ENGINE_TEST_FLASH_DRAFT_DIR / ENGINE_TEST_GLM_DRAFT_DIR, or --draft DIR),
// whose taps read the streams mid-forward; --dfly2 (DeepSeek-V4.1-Flash): with its DFly2 drafter (ENGINE_TEST_DSV41_DRAFT_DIR, or --draft DIR).
#include "engine/runtime/test_driver.h"
#include "engine/loader/tokenizer.h"
#include "engine/loader/deepseek_encoding.h"
#include "engine/runtime/options.h"
#include "engine/modules/linear.h"
#include <cmath>
#include <cstdlib>
#include <string>

using namespace engine::runtime;


// The logits are FP16, so two candidates within one ulp are common (an ulp is 0.0156 at |logit| 16..32), and a verify block rounds differently from a single
// row: the same near-tie then breaks one way in plain decoding and the other in a round (ties keep the lower id). A first difference is accepted when it is
// exactly that: plain decoding's runner-up at that step, within one FP16 ulp of its pick. Replays the plain run's tokens as single rows to read the step's logits.
// max_gap > 0 widens the tie to that many logits (joint rounds on Flash-Next: the router flips move a row's logits by a few tenths against single rows);
// --max-gap G widens both to G logits (Qwen4-35B-A3B: 0.5). ulps widens it to that many FP16 ulps (single rounds: a verify block lands within two of a single row's logits, whose int8 GEMV rounds apart from the block's
// FP16 tiles).
static bool one_ulp_tie( ModelCluster& mc, const std::vector<int>& prompt, const std::vector<int>& plain, size_t d, int spec_token, float max_gap = 0.0f, int ulps = 1 ) {
	if ( d == 0 || d >= plain.size() ) return false;
	mc.reset_slot( 0 );
	mc.prefill( prompt.data(), static_cast<int>( prompt.size() ), 0 );
	int pos = static_cast<int>( prompt.size() );
	for ( size_t i = 0; i < d; ++i ) mc.forward( &plain[i], 1, pos++, 0 );
	Candidates cs[1];
	mc.sample_topk( 1, cs );
	if ( cs[0].ids[0] != plain[d] || cs[0].ids[1] != spec_token ) {
		std::printf( "   the replayed step's top-2 are id %d (%.5f) and id %d (%.5f), not plain's %d and the speculative %d\n", cs[0].ids[0], cs[0].logits[0],
			cs[0].ids[1], cs[0].logits[1], plain[d], spec_token );
		return false;
	}
	const float top = cs[0].logits[0], gap = top - cs[0].logits[1];
	const float ulp = std::ldexp( 1.0f, std::ilogb( std::fabs( top ) ) - 10 );
	std::printf( "   at that step plain's top-2 logits are %.5f (id %d) and %.5f (id %d): gap %.5f, one FP16 ulp %.5f\n", top, cs[0].ids[0], cs[0].logits[1], cs[0].ids[1], gap, ulp );
	return max_gap > 0.0f ? gap <= max_gap : gap <= ulp * ulps * 1.001f;
}

int main( int argc, char** argv ) {
	// --model qwen3_5 (the default), qwen4_exp, glm5_next, gemma4 or a checkpoint directory (GLM: the head comes from the NVFP4 checkpoint named by
	// ENGINE_NVFP4_DENSE_SRC; Gemma 4: the assistant drafter beside the model, or mtp_head_dir)
	const test::TestModel tm = test::model_arg( argc, argv, "qwen3_5" );
	ENGINE_ASSERT( tm.is( "qwen3_5" ) || tm.is( "qwen4_exp" ) || tm.is( "glm5_next" ) || tm.is( "gemma4" ) || tm.is( "deepseek_v41" ),
		"test_mtp: --model qwen3_5, qwen4_exp, glm5_next, gemma4 or deepseek_v41" );
	const bool flash = tm.is( "qwen4_exp" ), glm = tm.is( "glm5_next" ), gemma = tm.is( "gemma4" ), ds = tm.is( "deepseek_v41" );
	auto has = [&]( const char* f ) { for ( int a = 1; a < argc; ++a ) if ( std::string( argv[a] ) == f ) return true; return false; };
	// --joint (Flash-Next): two prompts speculate together, their blocks verified in one forward (joint rounds), each held to its own plain greedy run
	const bool joint = flash && has( "--joint" );
	// --interleave: slot 0 speculates while slot 1's long prompt is prefilled in pieces between its rounds (what the generator does when a request arrives
	// during decoding); both slots must give exactly the tokens they give alone, since the pieces and the rounds are separate forwards
	const bool interleave = has( "--interleave" );
	// --dflash: the DFlash2 drafter instead of the MTP head (Flash-Next)
	const bool dflash = ( flash || glm ) && has( "--dflash" );
	// --dfly2: the DFly2 block drafter (DeepSeek-V4.1-Flash, which has no MTP head here)
	const bool dfly2 = ds && has( "--dfly2" );
	ENGINE_ASSERT( !ds || dfly2, "test_mtp: deepseek_v41 runs with --dfly2" );
	const char* spec_name = dflash ? "DFlash2" : dfly2 ? "DFly2" : "MTP";
	// --draft DIR: the drafter checkpoint (default: the model family's test drafter)
	std::string draft_dir;
	for ( int a = 1; a + 1 < argc; ++a ) if ( std::string( argv[a] ) == "--draft" ) draft_dir = argv[a + 1];
	if ( draft_dir.empty() && ( dflash || dfly2 ) ) draft_dir = test::model_path( dfly2 ? "ENGINE_TEST_DSV41_DRAFT_DIR" : glm ? "ENGINE_TEST_GLM_DRAFT_DIR" : "ENGINE_TEST_FLASH_DRAFT_DIR" );
	// --short: only the short prompt (the CPU and Vulkan builds, where the long one takes long to prefill)
	const bool short_only = has( "--short" );
	// --tokens N: generate N tokens per prompt instead of 96 (a steadier acceptance rate)
	int new_tokens = 96;
	for ( int a = 1; a + 1 < argc; ++a ) if ( std::string( argv[a] ) == "--tokens" ) new_tokens = std::max( 8, std::atoi( argv[a + 1] ) );
	// --max-gap G: a first difference also passes when plain decoding's top-2 logits there lie within G (single and joint rounds). Qwen4-35B-A3B
	// takes 0.5: its verify blocks of 5 rows and more run the gated residual's split-K gate, whose summation order differs from a single row's,
	// and a router flip downstream moved a 0.45-wide pair
	float max_gap = 0.0f;
	for ( int a = 1; a + 1 < argc; ++a ) if ( std::string( argv[a] ) == "--max-gap" ) max_gap = static_cast<float>( std::atof( argv[a + 1] ) );
	const char* dir = tm.dir.c_str();
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	setenv( "ENGINE_SPECULATOR", dflash ? "dflash" : dfly2 ? "dfly2" : "mtp", 1 );
	engine::loader::Tokenizer tok;
	ENGINE_ASSERT( tok.load( dir ), "tokenizer load failed" );
	auto prompt_ids = [&]( const std::string& user ) {
		if ( ds ) {   // the built-in DeepSeek encoding, chat mode
			std::string prompt, err;
			const nlohmann::json msgs = nlohmann::json::array( { { { "role", "user" }, { "content", user } } } );
			ENGINE_ASSERT( engine::loader::deepseek_v41_encode( msgs.dump(), std::string(), engine::loader::DeepseekEncodeOptions(), &prompt, &err ), "test_mtp: encode" );
			return tok.encode( prompt, false );
		}
		if ( gemma ) {   // <bos><|turn>user\n{user}<turn|>\n<|turn>model\n
			std::vector<int> ids = { 2, 105 };
			const std::vector<int> body = tok.encode( "user\n" + user, false ), head = tok.encode( "model\n", false );
			ids.insert( ids.end(), body.begin(), body.end() );
			ids.insert( ids.end(), { 106, 107, 105 } );
			ids.insert( ids.end(), head.begin(), head.end() );
			return ids;
		}
		std::vector<int> ids = glm ? tok.encode( "[gMASK]<sop><|user|>", false ) : std::vector<int>{ 248045, 846, 198 };   // <|im_start|>user\n
		const std::vector<int> body = tok.encode( user, false );
		ids.insert( ids.end(), body.begin(), body.end() );
		if ( glm ) {
			const std::vector<int> end = tok.encode( "<|assistant|></think>", false );
			ids.insert( ids.end(), end.begin(), end.end() );
			return ids;
		}
		const std::vector<int> tail = { 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271 };   // <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
		ids.insert( ids.end(), tail.begin(), tail.end() );
		return ids;
	};
	std::string notes;
	for ( int i = 0; i < ( glm ? 380 : 700 ); ++i ) notes += "Note " + std::to_string( i ) + ": the weather in district " + std::to_string( i * 7 % 101 ) + " was mild on day " + std::to_string( i % 365 ) + ". ";
	std::vector<std::vector<int>> prompts = {
		prompt_ids( "Write a Python function that checks whether a string is a palindrome, with a docstring and three unit tests." ),
		prompt_ids( notes + "\n\nWhat was the weather in district 7? Quote the note." ),
	};
	// --dflash first runs a prompt of 17 to 32 tokens: its prefill is one forward of the fused sites' row range (hcx) whose taps read the streams mid-forward
	if ( dflash ) prompts.insert( prompts.begin(), prompt_ids( "Name three prime numbers and say why each is prime." ) );

	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = tm.type;
	cfg.model_dir = dir;
	cfg.speculate = true;
	cfg.draft_model_dir = draft_dir;
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	ENGINE_ASSERT( mc.has_speculator(), "no speculator" );
	mc.warm_graphs( 8 );
	int failures = 0;
	if ( interleave ) {
		constexpr int kPiece = 512, kNewA = 96, kNewB = 32;
		const std::vector<int>& A = prompts[0];
		const std::vector<int>& B = prompts[1];
		const test::GenStats refA = test::generate( mc, A, kNewA, true, 0 );
		const test::GenStats refB = test::generate( mc, B, kNewB, true, 1 );
		mc.reset_slot( 0 );
		mc.reset_slot( 1 );
		std::vector<int> ta;
		int tokA = mc.prefill( A.data(), static_cast<int>( A.size() ), 0 );
		ta.push_back( tokA );
		int posA = static_cast<int>( A.size() ), posB = 0, tokB = -1, pieces = 0, rounds_during = 0;
		while ( static_cast<int>( ta.size() ) < kNewA || tokB < 0 ) {
			if ( static_cast<int>( ta.size() ) < kNewA && !mc.is_eos( tokA ) ) {
				const SpecResult r = mc.speculate( 0, tokA, posA );
				posA = r.next_pos;
				for ( int i = 0; i < r.emitted_count && static_cast<int>( ta.size() ) < kNewA; ++i ) ta.push_back( tokA = r.emitted[i] );
				if ( tokB < 0 ) ++rounds_during;
			}
			if ( tokB < 0 ) {
				const int len = MIN( kPiece, static_cast<int>( B.size() ) - posB );
				const int r = mc.prefill( B.data() + posB, len, 1, 0, nullptr, posB );
				posB += len;
				++pieces;
				if ( posB >= static_cast<int>( B.size() ) ) tokB = r;
			}
			else if ( static_cast<int>( ta.size() ) >= kNewA || mc.is_eos( tokA ) ) break;
		}
		std::vector<int> tb = { tokB };
		int pb = static_cast<int>( B.size() );
		while ( static_cast<int>( tb.size() ) < kNewB && !mc.is_eos( tb.back() ) ) {
			const SpecResult r = mc.speculate( 1, tb.back(), pb );
			pb = r.next_pos;
			for ( int i = 0; i < r.emitted_count && static_cast<int>( tb.size() ) < kNewB; ++i ) tb.push_back( r.emitted[i] );
		}
		const bool okA = ta == refA.tokens, okB = tb == refB.tokens;
		std::printf( "[%s] slot 0 (%zu tokens, %d rounds while %d pieces of slot 1 went in): %zu tokens equal to the run alone\n", okA ? "ok" : "FAIL", A.size(), rounds_during, pieces, ta.size() );
		std::printf( "[%s] slot 1 (%zu tokens in pieces of %d): %zu tokens equal to the run alone\n", okB ? "ok" : "FAIL", B.size(), kPiece, tb.size() );
		if ( !okA ) std::printf( "   alone %s\n   mixed %s\n", test::format_tokens( refA.tokens, 24 ).c_str(), test::format_tokens( ta, 24 ).c_str() );
		if ( !okB ) std::printf( "   alone %s\n   mixed %s\n", test::format_tokens( refB.tokens, 24 ).c_str(), test::format_tokens( tb, 24 ).c_str() );
		std::printf( okA && okB ? "test_mtp --interleave: PASS\n" : "test_mtp --interleave: FAIL\n" );
		return okA && okB ? 0 : 1;
	}
	if ( joint ) {
		ENGINE_ASSERT( mc.speculator().joint(), "the speculator has no joint rounds" );
		mc.warm_graphs( pod::MAX_BATCH );
		const std::vector<std::vector<int>> jp = { prompts[0], prompt_ids( "Explain how a hash map handles collisions, with a short C++ example of open addressing." ) };
		const std::vector<test::GenStats> js = test::generate_joint( mc, jp, 96 );
		for ( size_t i = 0; i < jp.size(); ++i ) {
			const test::GenStats plain = test::generate( mc, jp[i], 96, false, static_cast<int>( i ) );
			const test::GenStats& spec = js[i];
			size_t d = 0;
			while ( d < plain.tokens.size() && d < spec.tokens.size() && plain.tokens[d] == spec.tokens[d] ) ++d;
			bool same = plain.tokens == spec.tokens;
			// a joint block's rows (up to 16) compute as single rows do under exact_rows=all, and under auto unless the dense trunk is FP16 (its
			// 12-16-row projections then take the GEMM) or the model is DeepSeek-V4.1 or a Gemma 4 GGUF (their 9-16-row attention split and GGUF
			// rows need all), so the rounds match plain decoding token for token; otherwise a near-tie flip passes
			const int lvl = engine::runtime::exact_rows_level();
			const bool joint_exact = lvl >= 2 || ( lvl == 1 && !engine::modules::LinearPlainGEMV::fp16_trunk && !ds && !gemma );
			if ( !same && d < spec.tokens.size() && !joint_exact ) same = one_ulp_tie( mc, jp[i], plain.tokens, d, spec.tokens[d], std::max( 0.25f, max_gap ) );
			std::printf( "[%s] joint slot %zu (%zu tokens): %d rounds, accepted %d / %d, first difference at %zu of %zu\n", same ? "ok" : "FAIL", i, jp[i].size(), spec.rounds,
				spec.accepted, spec.proposed, d, plain.tokens.size() );
			if ( !same ) std::printf( "   plain %s\n   joint %s\n", test::format_tokens( plain.tokens, 24 ).c_str(), test::format_tokens( spec.tokens, 24 ).c_str() );
			failures += same ? 0 : 1;
		}
		std::printf( failures ? "test_mtp --joint: FAIL\n" : "test_mtp --joint: PASS\n" );
		return failures ? 1 : 0;
	}
	for ( size_t p = 0; p < ( short_only ? 1 : prompts.size() ); ++p ) {
		const test::GenStats plain = test::generate( mc, prompts[p], new_tokens, false );
		const test::GenStats spec = test::generate( mc, prompts[p], new_tokens, true );
		size_t d = 0;
		while ( d < plain.tokens.size() && d < spec.tokens.size() && plain.tokens[d] == spec.tokens[d] ) ++d;
		// Qwen3.8-27B, Flash-Next and Qwen4-35B-A3B reproduce plain greedy decoding token for token (a verify block's rows compute as single rows do,
		// up to 8 rows), and with exact_rows auto or all so do GLM and DeepSeek; --max-gap G admits a near-tie flip (an EXL3 checkpoint's int8
		// one-row GEMV, tp other than 4 with exact_rows off), the Qwen family then held to the first three quarters of the continuation. With
		// exact_rows off GLM's and DeepSeek's rows differ from a block's by a few tenths of a logit, so they only have to agree for the first tokens
		const bool exact = ( flash || engine::runtime::exact_rows_level() >= 1 ) && max_gap == 0.0f;
		bool same = plain.tokens == spec.tokens || ( flash && !exact && plain.tokens.size() == spec.tokens.size() && d * 4 >= plain.tokens.size() * 3 ) ||
			( ( glm || ds ) && !exact && d >= 8 );
		if ( !same && !exact && d < spec.tokens.size() ) same = one_ulp_tie( mc, prompts[p], plain.tokens, d, spec.tokens[d], max_gap, 2 );
		const double rate = spec.proposed ? static_cast<double>( spec.accepted ) / spec.proposed : 0.0;
		std::printf( "[%s] prompt %zu (%zu tokens): plain %.1f tok/s, %s %.1f tok/s, accepted %d / %d (%.0f%%)\n", same ? "ok" : "FAIL", p, prompts[p].size(),
			plain.decode_tok_s(), spec_name, spec.decode_tok_s(), spec.accepted, spec.proposed, 100.0 * rate );
		if ( plain.tokens != spec.tokens ) {
			std::printf( "   first difference at token %zu of %zu: plain %d, %s %d\n", d, plain.tokens.size(), d < plain.tokens.size() ? plain.tokens[d] : -1, spec_name,
				d < spec.tokens.size() ? spec.tokens[d] : -1 );
		}
		if ( !same ) std::printf( "   plain %s\n   spec  %s\n", test::format_tokens( plain.tokens, 24 ).c_str(), test::format_tokens( spec.tokens, 24 ).c_str() );
		failures += same ? 0 : 1;
		if ( rate < 0.3 ) {
			std::printf( "[FAIL] draft acceptance %.0f%% is too low for a working head\n", 100.0 * rate );
			++failures;
		}
	}
	std::printf( failures ? "test_mtp: FAIL\n" : "test_mtp: PASS\n" );
	return failures ? 1 : 0;
}
