// Teacher-forced perplexity of a text file on a served model: the same tokens run through chunked prefill with every row's logits read back,
// so two builds (or two kernel paths) can be compared on a quality metric instead of greedy tokens. Optionally writes the per-token NLL.
//   test_ppl [--model <architecture | checkpoint dir>] [--file PATH | --ids PATH] [--tokens N] [--chunk C] [--nll OUT.bin] [--topk-out OUT.bin [--topk K]]
//     --ids: token ids, whitespace separated, instead of a text (another engine's tokens of a text, e.g. from a llama-perplexity logits file)
//     --topk-out: the model's distribution at every position as a teacher (volta_e2e): int32 magic 0x4b504f54, tokens N, seq, K, the N token ids,
//     then per position K ids (int32, most likely first), their probabilities (FP32) and the mass outside them (FP32)
//   --kl-teacher FILE (a --topk-out file of the same text and settings): also KL( teacher || model ) per position, over the teacher's top K plus
//     its lumped tail, averaged (--kl-from P: only the positions from P on, e.g. the sequences volta_e2e holds out), and the expected
//     acceptance rate sum min( teacher, model ) (over the teacher's top K; with the overlap of the two tails as the upper bound) and top-1
//     agreement over the same positions
//   --bins B1,B2,..: the NLL (and the KL) also averaged by position within a row (--seq) or session (--prompts), [0, B1), .., [Bn, end)
//   GLM: with glm_logit_rows at a prefill window's rows (prefill_window chunks of --chunk), each forward is a window of chunks run layer by layer,
//   every row scored; --seq rows shorter than a window fill it with several rows, one slot each (max_slots of them)
//   test_ppl --calibrate --file TEXT --seq 2048 --tokens N   cuts the text into independent rows of 2048 tokens (the slot restarts at each), as calibration rows are
//   test_ppl --calibrate --prompts DIR [--tokens N] [--chunk C]   replays the rendered prompts a server wrote with dump_requests (req_N.prompt.txt, chat-template tokens
//   intact): only the last request of each session is used, and the rows it shares with an earlier session (the system prompt and tool schemas) run without
//   adding to the Hessians, so every distinct token counts once; --tokens stops after N counted rows; --stride K counts every K-th chunk past that prefix
//   (the others run without adding), spreading a token budget over long sessions instead of spending it on the first ones
//   test_ppl --prompts DIR [--select hold|train|train-a|train-b] [--sessions N]   without --calibrate: perplexity of the assistant turns of the sessions (prefix rows run without logits; chat models are
//   not trained on system and user text, whose loss is meaningless, so only the tokens between <|im_start|>assistant and <|im_end|> after the shared prefix are scored); --select hold takes every 10th session in name order, train the rest, train-a / train-b every other session of train
//   --think-probe (packed --prompts scoring): at the scored rows inside a <think> span, the model's probability of </think> (exact) and with
//     --kl-teacher the teacher's (from its top K: bounds when </think> is not among them), averaged over the spans, at the rows where the span
//     ends, at the others, and by depth into the span; how readily each ends its thinking on the same text
//   test_ppl --model qwen4_exp --qbench qbench_prompts.md [--chunk C]   scores only the response tokens of each traced row (input as context), the
//   quantity the checkpoint's model card reports as PPL
// --model: qwen3_5 (the default), qwen4_exp, glm5_next, deepseek_v41, gemma4 or nemochonk for that family's test checkpoint (tests/models.env), or a checkpoint directory.
// The default text is the docs/ folder concatenated; ids never include special tokens (but Gemma 4's <bos> first).
#include "engine/runtime/test_driver.h"
#include "engine/loader/tokenizer.h"
#include "engine/backend/numeric.h"
#include "engine/modules/logit_rows.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <filesystem>
#include <sched.h>

using namespace engine::runtime;
namespace backend = engine::backend;

// --bins: a value's mean by position (within a row or session), positions [0, B1), [B1, B2), .., [Bn, end)
struct PosBins {
	std::vector<int> edges;
	std::vector<double> sum;
	std::vector<size_t> n;
	void init( const std::vector<int>& e ) {
		edges = e;
		sum.assign( e.size() + 1, 0.0 );
		n.assign( e.size() + 1, 0 );
	}
	void add( int pos, double v ) {
		if ( edges.empty() ) return;
		const size_t b = std::upper_bound( edges.begin(), edges.end(), pos ) - edges.begin();
		sum[b] += v;
		++n[b];
	}
	void print( const char* what ) const {
		for ( size_t b = 0; b < n.size() && !edges.empty(); ++b ) {
			if ( n[b] == 0 ) continue;
			const int lo = b == 0 ? 0 : edges[b - 1];
			if ( b < edges.size() ) std::printf( "[*]   %s at positions %d-%d: %.6f (%zu tokens)\n", what, lo, edges[b] - 1, sum[b] / n[b], n[b] );
			else std::printf( "[*]   %s at positions %d-: %.6f (%zu tokens)\n", what, lo, sum[b] / n[b], n[b] );
		}
	}
};

int main( int argc, char** argv ) {
	setvbuf( stdout, nullptr, _IOLBF, 0 );
	bool calibrate = false, think_probe = false;
	int n_tokens = 6000, chunk = 512;
	std::string file, ids_file, nll_out, qbench, prompts_dir, topk_out, kl_teacher;
	int seq = 0, max_sessions = 0, skip_override = 0, show_miss = 0, stride = 1, topk = 128, kl_from = 0;
	std::string select;
	std::vector<int> bin_edges;
	for ( int i = 1; i < argc; ++i ) {
		if ( !std::strcmp( argv[i], "--model" ) && i + 1 < argc ) ++i;
		else if ( !std::strcmp( argv[i], "--file" ) && i + 1 < argc ) file = argv[++i];
		else if ( !std::strcmp( argv[i], "--ids" ) && i + 1 < argc ) ids_file = argv[++i];
		else if ( !std::strcmp( argv[i], "--tokens" ) && i + 1 < argc ) n_tokens = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--chunk" ) && i + 1 < argc ) chunk = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--qbench" ) && i + 1 < argc ) qbench = argv[++i];
		else if ( !std::strcmp( argv[i], "--calibrate" ) ) calibrate = true;
		else if ( !std::strcmp( argv[i], "--think-probe" ) ) think_probe = true;
		else if ( !std::strcmp( argv[i], "--nll" ) && i + 1 < argc ) nll_out = argv[++i];
		else if ( !std::strcmp( argv[i], "--topk-out" ) && i + 1 < argc ) topk_out = argv[++i];
		else if ( !std::strcmp( argv[i], "--topk" ) && i + 1 < argc ) topk = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--kl-teacher" ) && i + 1 < argc ) kl_teacher = argv[++i];
		else if ( !std::strcmp( argv[i], "--kl-from" ) && i + 1 < argc ) kl_from = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--bins" ) && i + 1 < argc ) {
			std::stringstream ss( argv[++i] );
			for ( std::string b; std::getline( ss, b, ',' ); ) if ( !b.empty() ) bin_edges.push_back( std::atoi( b.c_str() ) );
		}
		else if ( !std::strcmp( argv[i], "--prompts" ) && i + 1 < argc ) prompts_dir = argv[++i];
		else if ( !std::strcmp( argv[i], "--seq" ) && i + 1 < argc ) seq = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--select" ) && i + 1 < argc ) select = argv[++i];
		else if ( !std::strcmp( argv[i], "--show-miss" ) && i + 1 < argc ) show_miss = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--skip" ) && i + 1 < argc ) skip_override = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--sessions" ) && i + 1 < argc ) max_sessions = std::atoi( argv[++i] );
		else if ( !std::strcmp( argv[i], "--stride" ) && i + 1 < argc ) stride = std::max( 1, std::atoi( argv[++i] ) );
	}
	const test::TestModel tm = test::model_arg( argc, argv, "qwen3_5" );
	ENGINE_ASSERT( tm.is( "qwen3_5" ) || tm.is( "qwen4_exp" ) || tm.is( "glm5_next" ) || tm.is( "deepseek_v41" ) || tm.is( "gemma4" ) || tm.is( "nemochonk" ),
		"test_ppl: --model qwen3_5, qwen4_exp, glm5_next, deepseek_v41, gemma4 or nemochonk" );
	const bool glm = tm.is( "glm5_next" ), flash = tm.is( "qwen4_exp" ), ds = tm.is( "deepseek_v41" );
	const bool layered = glm || ds;   // a prefill window of chunks layer by layer, every row's logits kept up to glm_logit_rows
	// --calibrate with ENGINE_CALIB_MTP set (Flash-Next): the MTP head runs after every forward on the same rows (hidden stack of position p with the token
	// of p + 1), so ENGINE_HESSIAN_DIR also collects the head's sites (layers 48 and 49 of the file names); the head keeps its own KV like in serving
	const bool mtp_calib = calibrate && flash && std::getenv( "ENGINE_CALIB_MTP" ) != nullptr;
	if ( mtp_calib ) setenv( "ENGINE_SPECULATOR", "mtp", 1 );
	if ( !calibrate && prompts_dir.empty() && chunk > pod::MAX_BATCH && !flash && !( layered && engine::runtime::options().glm_logit_rows >= chunk ) ) {
		// (Flash-Next gathers the logits of any chunk, GLM those of glm_logit_rows rows)
		std::printf( "[test_ppl] chunk %d clamped to %d: the gathered logits hold a decode batch (--calibrate reads none and takes any chunk; GLM: set glm_logit_rows)\n", chunk, pod::MAX_BATCH );
		chunk = pod::MAX_BATCH;
	}
	const char* model_dir = tm.dir.c_str();
	engine::loader::Tokenizer tok;
	ENGINE_ASSERT( tok.load( model_dir ), "tokenizer load failed" );

	if ( !prompts_dir.empty() ) {
		std::vector<std::pair<std::string, std::string>> all;   // (name, text)
		for ( const auto& e : std::filesystem::directory_iterator( prompts_dir ) ) {
			const std::string name = e.path().filename().string();
			if ( name.size() < 11 || name.compare( name.size() - 11, 11, ".prompt.txt" ) != 0 ) continue;
			std::ifstream f( e.path() );
			std::stringstream ss;
			ss << f.rdbuf();
			all.emplace_back( name, ss.str() );
		}
		std::sort( all.begin(), all.end(), []( const auto& a, const auto& b ) { return a.second.size() > b.second.size(); } );
		std::vector<const std::string*> leaves;   // session tips: prompts that are not the start of a longer one
		for ( const auto& a : all ) {
			bool covered = false;
			for ( const std::string* l : leaves ) covered = covered || ( l->size() >= a.second.size() && l->compare( 0, a.second.size(), a.second ) == 0 );
			if ( !covered ) leaves.push_back( &a.second );
		}
		std::sort( leaves.begin(), leaves.end(), []( const std::string* a, const std::string* b ) { return *a < *b; } );
		if ( !select.empty() ) {
			std::vector<const std::string*> kept;
			// hold: every 10th session; train: the rest; train-a / train-b: every other session of train (the first, third, .. / the second, fourth, ..)
			ENGINE_ASSERT( select == "hold" || select == "train" || select == "train-a" || select == "train-b", "test_ppl: --select is hold, train, train-a or train-b" );
			size_t t = 0;
			for ( size_t i = 0; i < leaves.size(); ++i ) {
				const bool hold = i % 10 == 0;
				if ( select == "hold" ) { if ( hold ) kept.push_back( leaves[i] ); continue; }
				if ( hold ) continue;
				if ( select == "train" || ( select == "train-a" ) == ( t % 2 == 0 ) ) kept.push_back( leaves[i] );
				++t;
			}
			leaves = kept;
		}
		if ( max_sessions > 0 && static_cast<int>( leaves.size() ) > max_sessions ) leaves.resize( max_sessions );
		std::printf( "[*] %zu prompt dumps, %zu sessions\n", all.size(), leaves.size() );
		ModelCluster mc;
		ClusterConfig cfg;
		cfg.model_type = tm.type;
		cfg.model_dir = model_dir;
		cfg.speculate = mtp_calib;
		ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
		std::vector<std::vector<int>> done;
		long counted = 0, replayed = 0;
		struct PrefixSnap { ModelCluster::SeqSnapshot snap; std::vector<int> ids; };   // the start that a family of sessions shares (their system prompt), restored instead of replayed
		std::vector<PrefixSnap> snaps;
		bool use_snap = !mtp_calib;
		// GLM's turns are <|assistant|> ... up to the next role tag (<|user|>, <|observation|> or <|system|>, which the model emits to end its turn); Qwen's are <|im_start|>assistant\n ... <|im_end|>
		const std::vector<int> open_assistant = tok.encode( glm ? "<|assistant|>" : ds ? "<｜Assistant｜>" : "<|im_start|>assistant\n", false );
		std::vector<int> turn_end;
		if ( ds ) { for ( const char* t : { "<｜end▁of▁sentence｜>", "<｜User｜>" } ) turn_end.push_back( tok.get_special_token( t ) ); }
		else if ( glm ) { for ( const char* t : { "<|user|>", "<|observation|>", "<|system|>" } ) { const std::vector<int> e = tok.encode( t, false ); ENGINE_ASSERT( e.size() == 1, "test_ppl: a GLM role tag is not one token" ); turn_end.push_back( e[0] ); } }
		else turn_end.push_back( tok.im_end_id() );
		// the target tokens a session's assistant turns hold (after the opening tag, the turn's end included)
		auto assistant_rows = [&]( const std::vector<int>& ids ) {
			std::vector<char> in( ids.size(), 0 );
			bool inside = false;
			for ( size_t j = 0; j < ids.size(); ++j ) {
				if ( inside ) {
					in[j] = 1;
					if ( std::find( turn_end.begin(), turn_end.end(), ids[j] ) != turn_end.end() ) inside = false;
				}
				else if ( j + open_assistant.size() <= ids.size() && std::equal( open_assistant.begin(), open_assistant.end(), ids.begin() + j ) ) {
					inside = true;
					j += open_assistant.size() - 1;
				}
			}
			return in;
		};
		// route_rows (debug): the model's routing records name each row's slot and position; a marker {-1, slot, session, 0} goes into the same file
		// when a slot takes a session (between forwards), and <file>.sessions lists each session's length and assistant-turn spans
		const std::string& route_rows = engine::runtime::options().route_rows;
		bool rr_first = true;
		auto rr_session = [&]( int si, const std::vector<int>& ids ) {
			if ( route_rows.empty() ) return;
			if ( FILE* f = std::fopen( ( route_rows + ".sessions" ).c_str(), rr_first ? "w" : "a" ) ) {
				const std::vector<char> in = assistant_rows( ids );
				std::fprintf( f, "%d %zu", si, ids.size() );
				for ( size_t j = 0; j < ids.size(); ++j ) {
					if ( !in[j] || ( j > 0 && in[j - 1] ) ) continue;
					size_t e = j;
					while ( e < ids.size() && in[e] ) ++e;
					std::fprintf( f, " %zu %zu", j, e );
				}
				std::fprintf( f, "\n" );
				std::fclose( f );
			}
			rr_first = false;
		};
		auto rr_marker = [&]( int slot, int si ) {
			if ( route_rows.empty() ) return;
			if ( FILE* f = std::fopen( route_rows.c_str(), "ab" ) ) {
				const int mk[4] = { -1, slot, si, 0 };
				std::fwrite( mk, sizeof( int ), 4, f );
				std::fclose( f );
			}
		};
		if ( !calibrate ) {
			// perplexity of the rows after the prefix the sessions share
			std::vector<std::vector<int>> all_ids;
			for ( const std::string* text : leaves ) {
				std::vector<int> ids;
				for ( size_t at = 0; at < text->size(); ) {
					size_t end = std::min( text->size(), at + 4096 );
					if ( end < text->size() ) {
						const size_t nl = text->find( '\n', end );
						end = nl == std::string::npos ? text->size() : nl + 1;
					}
					const std::vector<int> part = tok.encode( text->substr( at, end - at ), false );
					ids.insert( ids.end(), part.begin(), part.end() );
					at = end;
				}
				all_ids.push_back( std::move( ids ) );
			}
			for ( size_t si = 0; si < all_ids.size(); ++si ) rr_session( static_cast<int>( si ), all_ids[si] );
			size_t skip = all_ids.empty() ? 0 : all_ids[0].size();
			for ( const auto& v : all_ids ) {
				size_t k = 0;
				while ( k < v.size() && k < all_ids[0].size() && v[k] == all_ids[0][k] ) ++k;
				skip = std::min( skip, k );
			}
			if ( skip_override > 0 ) skip = static_cast<size_t>( skip_override );
			const int V = mc.metadata().vocab_size;
			// (Flash-Next gathers the logits of any chunk; GLM and DeepSeek those of a chunk with glm_logit_rows >= chunk)
			const int score_rows = flash || ( layered && engine::runtime::options().glm_logit_rows >= chunk ) ? chunk : pod::MAX_BATCH;
			std::vector<backend::half_t> logits( static_cast<size_t>( score_rows ) * V );
			double total = 0.0;
			long n = 0;
			PosBins sess_bins;
			sess_bins.init( bin_edges );
			// GLM / DeepSeek with a prefill window, several slots and glm_logit_rows over a window: the sessions packed one a slot, every window's
			// chunks with all their logits (a streamed expert is read once a window), each row's NLL on the device where the logits are
			const int sw = std::min( { mc.window_chunks(), engine::runtime::options().glm_logit_rows / std::max( chunk, 1 ), 16 } ),
				ss = std::min( engine::runtime::options().max_slots, 16 );
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
			if ( layered && sw > 1 && ss > 1 && chunk > pod::MAX_BATCH ) {
				std::vector<std::vector<char>> mask( all_ids.size() );
				for ( size_t si = 0; si < all_ids.size(); ++si ) {
					const std::vector<int>& ids = all_ids[si];
					mask[si].assign( ids.size(), 0 );
					bool inside = false;
					for ( size_t j = 0; j < ids.size(); ++j ) {
						if ( inside ) {
							mask[si][j] = 1;
							if ( std::find( turn_end.begin(), turn_end.end(), ids[j] ) != turn_end.end() ) inside = false;
						}
						else if ( j + open_assistant.size() <= ids.size() && std::equal( open_assistant.begin(), open_assistant.end(), ids.begin() + j ) ) {
							inside = true;
							j += open_assistant.size() - 1;
						}
					}
				}
				// --think-probe: per session, the depth into a <think> span after each position (0: outside one; the row at a position inside
				// predicts the next token, </think> where the span ends)
				const int think_open = think_probe ? tok.think_start_id() : -1, think_close = think_probe ? tok.think_end_id() : -1;
				ENGINE_ASSERT( !think_probe || ( think_open >= 0 && think_close >= 0 ), "test_ppl: --think-probe needs <think> and </think> tokens" );
				std::vector<std::vector<int>> think_depth( think_probe ? all_ids.size() : 0 );
				for ( size_t si = 0; si < think_depth.size(); ++si ) {
					const std::vector<int>& ids = all_ids[si];
					think_depth[si].assign( ids.size(), 0 );
					int d = 0;
					for ( size_t j = 0; j < ids.size(); ++j ) {
						if ( ids[j] == think_open ) d = 1;
						else if ( ids[j] == think_close ) d = 0;
						else if ( d > 0 ) ++d;
						think_depth[si][j] = d;
					}
				}
				struct ProbeSum { double n = 0, m = 0, t_lo = 0, t_hi = 0; };
				static constexpr int kDepthEdges[] = { 64, 256, 1024 };
				ProbeSum pr_all, pr_end, pr_bins[4];
				struct SpanSum { ProbeSum s; int ended = 0; double end_m = 0, end_t = 0; };   // its sums, and p( </think> ) of both where it ends (if it does)
				std::map<std::pair<int, size_t>, SpanSum> pr_span;                       // per span: (session, position of its <think>)
				double pr_end_lm = 0.0, pr_end_lt = 0.0, pr_end_lm_hit = 0.0;
				long pr_end_miss = 0;
				const size_t cap = static_cast<size_t>( mc.metadata().max_seq_len );
				std::vector<double> s_tot( all_ids.size(), 0.0 );
				std::vector<long> s_n( all_ids.size(), 0 );
				std::vector<size_t> s_off( all_ids.size(), 0 );
				std::vector<int> slot_of( ss, -1 );
				size_t next = 0;
				auto take = [&]( int k ) {
					slot_of[k] = next < all_ids.size() ? static_cast<int>( next++ ) : -1;
					if ( slot_of[k] >= 0 ) {
						mc.reset_slot( k );
						rr_marker( k, slot_of[k] );
					}
				};
				for ( int k = 0; k < ss; ++k ) take( k );
				const size_t R = static_cast<size_t>( sw ) * chunk;
				int* d_tgt = static_cast<int*>( backend::device_malloc( R * sizeof( int ) ) );
				float* d_nll = static_cast<float*>( backend::device_malloc( R * sizeof( float ) ) );
				// --topk-out: the model's top entries of every scored row, per session in position order (a teacher file of the scored turns:
				// int32 magic 'KTPS', sessions, K, then per session int32 rows and per row K ids, K probabilities, the mass outside them);
				// --kl-teacher: such a file of the same sessions and settings, read back in the same order for KL, EAR and top-1 agreement
				const int tk_out = topk_out.empty() ? 0 : std::min( topk, engine::modules::LogitRows::MAX_K );
				std::vector<std::vector<int>> o_ids( all_ids.size() );
				std::vector<std::vector<float>> o_p( all_ids.size() );
				int tk_in = 0;
				std::vector<std::vector<int>> t_ids( all_ids.size() );
				std::vector<std::vector<float>> t_p( all_ids.size() );
				std::vector<size_t> t_cur( all_ids.size(), 0 ), t_rows( all_ids.size(), 0 );
				if ( !kl_teacher.empty() ) {
					FILE* kf = std::fopen( kl_teacher.c_str(), "rb" );
					ENGINE_ASSERT( kf != nullptr, "test_ppl: cannot read --kl-teacher" );
					int hdr[3] = {};
					ENGINE_ASSERT( std::fread( hdr, sizeof( int ), 3, kf ) == 3 && hdr[0] == 0x5350544b && hdr[1] == static_cast<int>( all_ids.size() ),
						"test_ppl: --kl-teacher is not a teacher of these sessions (packed --prompts scoring writes them)" );
					tk_in = hdr[2];
					for ( size_t si = 0; si < all_ids.size(); ++si ) {
						int rows = 0;
						ENGINE_ASSERT( std::fread( &rows, sizeof( int ), 1, kf ) == 1, "test_ppl: --kl-teacher truncated" );
						t_rows[si] = static_cast<size_t>( rows );
						t_ids[si].resize( static_cast<size_t>( rows ) * tk_in );
						t_p[si].resize( static_cast<size_t>( rows ) * ( tk_in + 1 ) );
						for ( int r = 0; r < rows; ++r )
							ENGINE_ASSERT( std::fread( t_ids[si].data() + static_cast<size_t>( r ) * tk_in, sizeof( int ), tk_in, kf ) == static_cast<size_t>( tk_in ) &&
								std::fread( t_p[si].data() + static_cast<size_t>( r ) * ( tk_in + 1 ), sizeof( float ), tk_in + 1, kf ) == static_cast<size_t>( tk_in + 1 ),
								"test_ppl: --kl-teacher truncated" );
					}
					std::fclose( kf );
				}
				const size_t KM = static_cast<size_t>( std::max( tk_out, tk_in ) );
				auto dalloc = [&]( size_t bytes ) { return backend::device_malloc( std::max<size_t>( bytes, 16 ) ); };
				int* d_ids = static_cast<int*>( dalloc( R * tk_out * sizeof( int ) ) );
				float* d_p = static_cast<float*>( dalloc( R * tk_out * sizeof( float ) ) );
				float* d_tail = static_cast<float*>( dalloc( R * sizeof( float ) ) );
				int* d_tids = static_cast<int*>( dalloc( R * tk_in * sizeof( int ) ) );
				float* d_tp = static_cast<float*>( dalloc( R * tk_in * sizeof( float ) ) );
				float* d_ttail = static_cast<float*>( dalloc( R * sizeof( float ) ) );
				float* d_kl = static_cast<float*>( dalloc( R * sizeof( float ) ) );
				float* d_ear = static_cast<float*>( dalloc( R * 2 * sizeof( float ) ) );
				int* d_top = static_cast<int*>( dalloc( R * sizeof( int ) ) );
				int* d_ptgt = static_cast<int*>( dalloc( R * sizeof( int ) ) );     // --think-probe: </think> as every thinking row's target
				float* d_pnll = static_cast<float*>( dalloc( R * sizeof( float ) ) );
				(void) KM;
				double kl_sum = 0.0, ear_sum = 0.0, ear_hi_sum = 0.0;
				long kl_n = 0, top1_n = 0;
				std::printf( "[*] packed scoring: %d sessions at a time, %d chunks of %d rows a window\n", ss, sw, chunk );
				// the rows of a forward: (session, position) of each, in the order the logits come back
				std::vector<std::pair<int, size_t>> who;
				auto score = [&]( int rows ) {
					std::vector<int> tgt( rows );
					for ( int r = 0; r < rows; ++r ) {
						const int si = who[r].first;
						const size_t p = who[r].second;
						const std::vector<int>& ids = all_ids[si];
						tgt[r] = p + 1 < ids.size() && p + 1 < cap && p + 1 >= skip && mask[si][p + 1] ? ids[p + 1] : -1;
					}
					backend::stream_t ls = nullptr;
					const backend::half_t* dl = mc.device_logits( rows, &ls );
					backend::memcpy_async( d_tgt, tgt.data(), rows * sizeof( int ), backend::Copy::H2D, ls );
					// the teacher's entries of the scored rows, in their sessions' order (rows without a target get empty ones)
					std::vector<int> h_tids( static_cast<size_t>( rows ) * tk_in, 0 );
					std::vector<float> h_tp( static_cast<size_t>( rows ) * tk_in, 0.0f ), h_ttail( rows, 1.0f );
					if ( tk_in > 0 ) {
						for ( int r = 0; r < rows; ++r ) {
							if ( tgt[r] < 0 ) continue;
							const int si = who[r].first;
							const size_t c = t_cur[si]++;
							ENGINE_ASSERT( c < t_rows[si], "test_ppl: --kl-teacher has fewer rows than this run scores (other settings?)" );
							std::copy( t_ids[si].begin() + c * tk_in, t_ids[si].begin() + ( c + 1 ) * tk_in, h_tids.begin() + static_cast<size_t>( r ) * tk_in );
							std::copy( t_p[si].begin() + c * ( tk_in + 1 ), t_p[si].begin() + c * ( tk_in + 1 ) + tk_in, h_tp.begin() + static_cast<size_t>( r ) * tk_in );
							h_ttail[r] = t_p[si][c * ( tk_in + 1 ) + tk_in];
						}
						backend::memcpy_async( d_tids, h_tids.data(), h_tids.size() * sizeof( int ), backend::Copy::H2D, ls );
						backend::memcpy_async( d_tp, h_tp.data(), h_tp.size() * sizeof( float ), backend::Copy::H2D, ls );
						backend::memcpy_async( d_ttail, h_ttail.data(), h_ttail.size() * sizeof( float ), backend::Copy::H2D, ls );
					}
					engine::modules::LogitRows::score( dl, rows, V, d_tgt, tk_out, tk_out ? d_ids : nullptr, tk_out ? d_p : nullptr, tk_out ? d_tail : nullptr,
						tk_in ? d_tids : nullptr, d_tp, d_ttail, tk_in, nullptr, d_nll, d_top, tk_in ? d_kl : nullptr, ls, tk_in ? d_ear : nullptr );
					std::vector<int> ptgt( think_probe ? rows : 0, -1 );
					std::vector<float> h_pnll( ptgt.size(), 0.0f );
					if ( think_probe ) {
						for ( int r = 0; r < rows; ++r )
							if ( tgt[r] >= 0 && think_depth[who[r].first][who[r].second] > 0 ) ptgt[r] = think_close;
						backend::memcpy_async( d_ptgt, ptgt.data(), rows * sizeof( int ), backend::Copy::H2D, ls );
						engine::modules::LogitRows::score( dl, rows, V, d_ptgt, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, d_pnll, nullptr, nullptr, ls );
						backend::memcpy_async( h_pnll.data(), d_pnll, rows * sizeof( float ), backend::Copy::D2H, ls );
					}
					std::vector<float> h( rows ), h_kl( tk_in ? rows : 0 ), h_ear( tk_in ? 2 * rows : 0 ), h_tail( tk_out ? rows : 0 );
					std::vector<int> h_top( rows ), h_ids( static_cast<size_t>( rows ) * tk_out );
					std::vector<float> h_p( static_cast<size_t>( rows ) * tk_out );
					backend::memcpy_async( h.data(), d_nll, rows * sizeof( float ), backend::Copy::D2H, ls );
					backend::memcpy_async( h_top.data(), d_top, rows * sizeof( int ), backend::Copy::D2H, ls );
					if ( tk_in ) {
						backend::memcpy_async( h_kl.data(), d_kl, rows * sizeof( float ), backend::Copy::D2H, ls );
						backend::memcpy_async( h_ear.data(), d_ear, 2 * rows * sizeof( float ), backend::Copy::D2H, ls );
					}
					if ( tk_out ) {
						backend::memcpy_async( h_ids.data(), d_ids, h_ids.size() * sizeof( int ), backend::Copy::D2H, ls );
						backend::memcpy_async( h_p.data(), d_p, h_p.size() * sizeof( float ), backend::Copy::D2H, ls );
						backend::memcpy_async( h_tail.data(), d_tail, rows * sizeof( float ), backend::Copy::D2H, ls );
					}
					backend::stream_sync( ls );
					for ( int r = 0; r < rows; ++r ) {
						if ( tgt[r] < 0 ) continue;
						const int si = who[r].first;
						s_tot[si] += h[r];
						++s_n[si];
						sess_bins.add( static_cast<int>( who[r].second ), h[r] );
						if ( tk_out ) {
							o_ids[si].insert( o_ids[si].end(), h_ids.begin() + static_cast<size_t>( r ) * tk_out, h_ids.begin() + static_cast<size_t>( r + 1 ) * tk_out );
							o_p[si].insert( o_p[si].end(), h_p.begin() + static_cast<size_t>( r ) * tk_out, h_p.begin() + static_cast<size_t>( r + 1 ) * tk_out );
							o_p[si].push_back( h_tail[r] );
						}
						if ( tk_in ) {
							kl_sum += h_kl[r];
							ear_sum += h_ear[2 * static_cast<size_t>( r )];
							ear_hi_sum += h_ear[2 * static_cast<size_t>( r ) + 1];
							top1_n += h_top[r] == h_tids[static_cast<size_t>( r ) * tk_in];   // the teacher's entries are larger first
							++kl_n;
						}
						if ( think_probe && ptgt[r] >= 0 ) {
							const double pm = std::exp( -static_cast<double>( h_pnll[r] ) );
							double lo = 0.0, hi = 0.0;   // the teacher's p( </think> ): exact when among its top K, else at most its K-th entry and its tail
							bool hit = false;
							if ( tk_in > 0 ) {
								const size_t b = static_cast<size_t>( r ) * tk_in;
								for ( int e = 0; e < tk_in && !hit; ++e )
									if ( h_tids[b + e] == think_close ) { lo = hi = h_tp[b + e]; hit = true; }
								if ( !hit ) hi = std::min( h_tp[b + tk_in - 1], h_ttail[r] );
							}
							const int dep = think_depth[si][who[r].second];
							const int bin = static_cast<int>( std::upper_bound( std::begin( kDepthEdges ), std::end( kDepthEdges ), dep - 1 ) - std::begin( kDepthEdges ) );
							auto& sp = pr_span[{ si, who[r].second + 1 - static_cast<size_t>( dep ) }];
							for ( ProbeSum* s : { &pr_all, &pr_bins[bin], &sp.s } ) { s->n += 1; s->m += pm; s->t_lo += lo; s->t_hi += hi; }
							if ( tgt[r] == think_close ) { sp.ended = 1; sp.end_m = pm; sp.end_t = hit ? lo : -1.0; }
							if ( tgt[r] == think_close ) {
								pr_end.n += 1; pr_end.m += pm; pr_end.t_lo += lo; pr_end.t_hi += hi;
								pr_end_lm += std::log( std::max( pm, 1e-30 ) );
								if ( hit ) { pr_end_lt += std::log( std::max( lo, 1e-30 ) ); pr_end_lm_hit += std::log( std::max( pm, 1e-30 ) ); }
								else ++pr_end_miss;
							}
						}
					}
				};
				for ( ;; ) {
					pod::BatchRows w[16];
					std::vector<int> toks;
					who.clear();
					int nw = 0;
					std::vector<char> in_win( ss, 0 );   // a session with a chunk waiting in this window: its tail waits for the next one
					for ( bool progress = true; progress && nw < sw; ) {
						progress = false;
						for ( int k = 0; k < ss && nw < sw; ++k ) {
							const int si = slot_of[k];
							if ( si < 0 ) continue;
							const std::vector<int>& ids = all_ids[si];
							const size_t len = std::min( ids.size(), cap );
							if ( s_off[si] >= len ) continue;
							const size_t off = s_off[si], end = std::min( len, off + static_cast<size_t>( chunk ) );
							const int c = static_cast<int>( end - off );
							if ( c <= pod::MAX_BATCH && in_win[k] ) continue;
							if ( c <= pod::MAX_BATCH ) {
								// a decode-sized piece runs and is scored on its own
								who.clear();
								for ( int r = 0; r < c; ++r ) who.emplace_back( si, off + r );
								mc.forward( ids.data() + off, pod::BatchRows::causal( c, static_cast<int>( off ), k, pod::BatchRows::LOGITS_ALL ) );
								score( c );
								who.clear();
								for ( int i = 0; i < nw; ++i ) for ( int r = 0; r < w[i].count; ++r ) who.emplace_back( slot_of[w[i].slot[0]], static_cast<size_t>( w[i].pos[r] ) );
								s_off[si] = end;
								progress = true;
								continue;
							}
							w[nw++] = pod::BatchRows::causal( c, static_cast<int>( off ), k, pod::BatchRows::LOGITS_ALL );
							in_win[k] = 1;
							toks.insert( toks.end(), ids.begin() + off, ids.begin() + end );
							for ( int r = 0; r < c; ++r ) who.emplace_back( si, off + r );
							s_off[si] = end;
							progress = true;
						}
					}
					if ( nw > 0 ) {
						if ( nw >= 2 ) mc.forward_window( toks.data(), w, nw );
						else mc.forward( toks.data(), w[0] );
						score( static_cast<int>( who.size() ) );
					}
					bool any = false;
					for ( int k = 0; k < ss; ++k ) {
						const int si = slot_of[k];
						if ( si < 0 ) continue;
						if ( s_off[si] >= std::min( all_ids[si].size(), cap ) ) {
							std::printf( "[*] session %d: %zu tokens, %ld scored, NLL %.4f\n", si, all_ids[si].size(), s_n[si], s_n[si] ? s_tot[si] / s_n[si] : 0.0 );
							take( k );
						}
						any = any || slot_of[k] >= 0;
					}
					if ( !any ) break;
				}
				for ( void* q : { static_cast<void*>( d_tgt ), static_cast<void*>( d_nll ), static_cast<void*>( d_ids ), static_cast<void*>( d_p ), static_cast<void*>( d_tail ),
						 static_cast<void*>( d_tids ), static_cast<void*>( d_tp ), static_cast<void*>( d_ttail ), static_cast<void*>( d_kl ), static_cast<void*>( d_ear ),
						 static_cast<void*>( d_top ), static_cast<void*>( d_ptgt ), static_cast<void*>( d_pnll ) } )
					backend::device_free( q );
				for ( size_t si = 0; si < all_ids.size(); ++si ) {
					total += s_tot[si];
					n += s_n[si];
					ENGINE_ASSERT( tk_in == 0 || t_cur[si] == t_rows[si], "test_ppl: --kl-teacher has more rows than this run scores (other settings?)" );
				}
				if ( tk_out ) {
					FILE* of = std::fopen( topk_out.c_str(), "wb" );
					ENGINE_ASSERT( of != nullptr, "test_ppl: cannot write --topk-out" );
					const int hdr[3] = { 0x5350544b, static_cast<int>( all_ids.size() ), tk_out };
					std::fwrite( hdr, sizeof( int ), 3, of );
					for ( size_t si = 0; si < all_ids.size(); ++si ) {
						const int rows = static_cast<int>( s_n[si] );
						std::fwrite( &rows, sizeof( int ), 1, of );
						for ( int r = 0; r < rows; ++r ) {
							std::fwrite( o_ids[si].data() + static_cast<size_t>( r ) * tk_out, sizeof( int ), tk_out, of );
							std::fwrite( o_p[si].data() + static_cast<size_t>( r ) * ( tk_out + 1 ), sizeof( float ), tk_out + 1, of );
						}
					}
					std::fclose( of );
					std::printf( "[*] teacher: top %d of %ld scored rows written to %s\n", tk_out, n, topk_out.c_str() );
				}
				if ( kl_n > 0 )
					std::printf( "[*] against the teacher over %ld rows: KL %.5f, EAR %.4f (upper bound %.4f), top-1 agreement %.4f\n", kl_n, kl_sum / kl_n, ear_sum / kl_n,
						ear_hi_sum / kl_n, static_cast<double>( top1_n ) / kl_n );
				if ( think_probe && pr_all.n > 0 ) {
					auto line = [&]( const char* what, const ProbeSum& s ) {
						if ( s.n == 0 ) return;
						std::printf( "[*]   %s (%.0f rows): model %.6f", what, s.n, s.m / s.n );
						if ( kl_n > 0 ) std::printf( ", teacher %.6f-%.6f", s.t_lo / s.n, s.t_hi / s.n );
						std::printf( "\n" );
					};
					const ProbeSum rest { pr_all.n - pr_end.n, pr_all.m - pr_end.m, pr_all.t_lo - pr_end.t_lo, pr_all.t_hi - pr_end.t_hi };
					std::printf( "[*] think probe: p( </think> ) at %.0f scored rows inside <think> spans, %.0f of which end there (one end per %.1f rows)\n", pr_all.n, pr_end.n,
						pr_all.n / std::max( pr_end.n, 1.0 ) );
					line( "all span rows", pr_all );
					line( "rows where the span ends", pr_end );
					line( "the other span rows", rest );
					const char* bin_name[4] = { "depth 0-63", "depth 64-255", "depth 256-1023", "depth 1024-" };
					for ( int b = 0; b < 4; ++b ) line( bin_name[b], pr_bins[b] );
					// per span: the summed p( </think> ) is the number of ends each expects over the span's rows
					for ( const auto& [key, v] : pr_span )
						std::printf( "[*]   span: session %d at %zu, %.0f rows, %s: expected ends model %.4f, teacher %.4f-%.4f; p at the end model %.4f, teacher %.4f\n",
							key.first, key.second, v.s.n, v.ended ? "ends" : "open", v.s.m, v.s.t_lo, v.s.t_hi, v.end_m, v.end_t );
					if ( pr_end.n > 0 ) {
						std::printf( "[*]   mean log p( </think> ) where the span ends: model %.4f", pr_end_lm / pr_end.n );
						if ( kl_n > 0 && pr_end.n > pr_end_miss )
							std::printf( "; over the %.0f ends among the teacher's top K (%ld not): model %.4f, teacher %.4f", pr_end.n - pr_end_miss, pr_end_miss,
								pr_end_lm_hit / ( pr_end.n - pr_end_miss ), pr_end_lt / ( pr_end.n - pr_end_miss ) );
						std::printf( "\n" );
					}
				}
				std::printf( "[*] %ld predicted tokens in %zu sessions (assistant turns only, after a prefix of %zu tokens): mean NLL %.4f, perplexity %.3f\n", n, all_ids.size(), skip,
					total / std::max( n, 1L ), std::exp( total / std::max( n, 1L ) ) );
				sess_bins.print( "NLL" );
				mc.shutdown();
				return 0;
			}
#endif
			ENGINE_ASSERT( !think_probe, "test_ppl: --think-probe is in the packed --prompts scoring (CUDA; GLM or DeepSeek with glm_logit_rows over a window, several slots)" );
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
			// --topk-out / --kl-teacher on one slot's sessions in turn (the packed branch's files: int32 'KTPS', sessions, K, then per session int32 rows
			// and per row K ids, K probabilities, the mass outside them)
			const int f_out = topk_out.empty() ? 0 : std::min( topk, engine::modules::LogitRows::MAX_K );
			int f_in = 0;
			std::vector<std::vector<int>> f_oids( all_ids.size() ), f_tids( all_ids.size() );
			std::vector<std::vector<float>> f_op( all_ids.size() ), f_tp( all_ids.size() );
			std::vector<size_t> f_cur( all_ids.size(), 0 ), f_trows( all_ids.size(), 0 );
			if ( !kl_teacher.empty() ) {
				FILE* kf = std::fopen( kl_teacher.c_str(), "rb" );
				ENGINE_ASSERT( kf != nullptr, "test_ppl: cannot read --kl-teacher" );
				int hdr[3] = {};
				ENGINE_ASSERT( std::fread( hdr, sizeof( int ), 3, kf ) == 3 && hdr[0] == 0x5350544b && hdr[1] == static_cast<int>( all_ids.size() ),
					"test_ppl: --kl-teacher is not a teacher of these sessions (--prompts scoring writes them)" );
				f_in = hdr[2];
				for ( size_t si = 0; si < all_ids.size(); ++si ) {
					int rows = 0;
					ENGINE_ASSERT( std::fread( &rows, sizeof( int ), 1, kf ) == 1, "test_ppl: --kl-teacher truncated" );
					f_trows[si] = static_cast<size_t>( rows );
					f_tids[si].resize( static_cast<size_t>( rows ) * f_in );
					f_tp[si].resize( static_cast<size_t>( rows ) * ( f_in + 1 ) );
					for ( int r = 0; r < rows; ++r )
						ENGINE_ASSERT( std::fread( f_tids[si].data() + static_cast<size_t>( r ) * f_in, sizeof( int ), f_in, kf ) == static_cast<size_t>( f_in ) &&
							std::fread( f_tp[si].data() + static_cast<size_t>( r ) * ( f_in + 1 ), sizeof( float ), f_in + 1, kf ) == static_cast<size_t>( f_in + 1 ),
							"test_ppl: --kl-teacher truncated" );
				}
				std::fclose( kf );
			}
			auto f_alloc = [&]( size_t bytes ) { return backend::device_malloc( std::max<size_t>( bytes, 16 ) ); };
			const size_t FR = static_cast<size_t>( score_rows );
			int* f_d_ids = static_cast<int*>( f_alloc( FR * f_out * sizeof( int ) ) );
			float* f_d_p = static_cast<float*>( f_alloc( FR * f_out * sizeof( float ) ) );
			float* f_d_tail = static_cast<float*>( f_alloc( FR * sizeof( float ) ) );
			int* f_d_tids = static_cast<int*>( f_alloc( FR * f_in * sizeof( int ) ) );
			float* f_d_tp = static_cast<float*>( f_alloc( FR * f_in * sizeof( float ) ) );
			float* f_d_ttail = static_cast<float*>( f_alloc( FR * sizeof( float ) ) );
			float* f_d_kl = static_cast<float*>( f_alloc( FR * sizeof( float ) ) );
			float* f_d_ear = static_cast<float*>( f_alloc( FR * 2 * sizeof( float ) ) );
			int* f_d_top = static_cast<int*>( f_alloc( FR * sizeof( int ) ) );
			double f_kl_sum = 0.0, f_ear_sum = 0.0, f_ear_hi_sum = 0.0;
			long f_kl_n = 0, f_top1_n = 0;
#else
			ENGINE_ASSERT( topk_out.empty() && kl_teacher.empty(), "test_ppl: --topk-out / --kl-teacher with --prompts are in the CUDA build" );
#endif
			for ( size_t si = 0; si < all_ids.size(); ++si ) {
				const std::vector<int>& ids = all_ids[si];
				std::vector<char> in_assistant( ids.size(), 0 );   // target tokens that the model itself produced: the assistant turns, their <|im_end|> included
				bool inside = false;
				for ( size_t j = 0; j < ids.size(); ++j ) {
					if ( inside ) {
						in_assistant[j] = 1;
						if ( std::find( turn_end.begin(), turn_end.end(), ids[j] ) != turn_end.end() ) inside = false;
					}
					else if ( j + open_assistant.size() <= ids.size() && std::equal( open_assistant.begin(), open_assistant.end(), ids.begin() + j ) ) {
						inside = true;
						j += open_assistant.size() - 1;
					}
				}
				mc.reset_slot( 0 );
				rr_marker( 0, static_cast<int>( si ) );
				// option keep: the rows whose input the model generated (an assistant turn's tokens but its last) are decode rows and route among the
				// set the turn's prompt predicts (keep_select before them); the other rows are prompt rows on every expert (keep_clear), counted
				const bool keep = mc.keep_enabled();
				std::vector<char> decode_row( keep ? ids.size() : 0, 0 );
				for ( size_t j = 0; keep && j < ids.size(); ++j ) decode_row[j] = in_assistant[j] && j + 1 < ids.size() && in_assistant[j + 1];
				bool keep_on = false;
				double st = 0.0;
				long sn = 0;
				for ( size_t off = 0; off + 1 < ids.size(); ) {
					const bool scoring = off + 1 >= skip;
					const size_t step = scoring ? static_cast<size_t>( score_rows ) : static_cast<size_t>( chunk );
					size_t end = std::min( ids.size(), off + step );
					if ( !scoring && end + 1 > skip ) end = skip - 1;
					if ( keep ) {
						for ( size_t j = off + 1; j < end; ++j ) if ( decode_row[j] != decode_row[off] ) { end = j; break; }
						if ( decode_row[off] != keep_on ) {
							keep_on = decode_row[off];
							if ( keep_on ) mc.keep_select( 0 ); else mc.keep_clear( 0, false );
						}
					}
					const int count = static_cast<int>( end - off );
					mc.forward( ids.data() + off, pod::BatchRows::causal( count, static_cast<int>( off ), 0, scoring ? pod::BatchRows::LOGITS_ALL : pod::BatchRows::LOGITS_NONE ) );
					if ( scoring ) {
						std::vector<double> row_nl( count, 0.0 );
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
						// the rows' NLL on the device where the logits are (engine::modules::LogitRows)
						{
							static int* d_tgt = nullptr;
							static float* d_nll = nullptr;
							static int cap = 0;
							if ( count > cap ) {
								if ( d_tgt ) { backend::device_free( d_tgt ); backend::device_free( d_nll ); }
								d_tgt = static_cast<int*>( backend::device_malloc( count * sizeof( int ) ) );
								d_nll = static_cast<float*>( backend::device_malloc( count * sizeof( float ) ) );
								cap = count;
							}
							std::vector<int> tgt( count );
							for ( int r = 0; r < count; ++r ) tgt[r] = off + r + 1 < ids.size() && in_assistant[off + r + 1] ? ids[off + r + 1] : -1;
							backend::stream_t ls = nullptr;
							const backend::half_t* dl = mc.device_logits( count, &ls );
							backend::memcpy_async( d_tgt, tgt.data(), count * sizeof( int ), backend::Copy::H2D, ls );
							// the teacher's entries of the scored rows, in the session's order (rows without a target get empty ones)
							std::vector<int> h_tids( static_cast<size_t>( count ) * f_in, 0 );
							std::vector<float> h_tp( static_cast<size_t>( count ) * f_in, 0.0f ), h_ttail( count, 1.0f );
							if ( f_in > 0 ) {
								for ( int r = 0; r < count; ++r ) {
									if ( tgt[r] < 0 ) continue;
									const size_t c = f_cur[si]++;
									ENGINE_ASSERT( c < f_trows[si], "test_ppl: --kl-teacher has fewer rows than this run scores (other settings?)" );
									std::copy( f_tids[si].begin() + c * f_in, f_tids[si].begin() + ( c + 1 ) * f_in, h_tids.begin() + static_cast<size_t>( r ) * f_in );
									std::copy( f_tp[si].begin() + c * ( f_in + 1 ), f_tp[si].begin() + c * ( f_in + 1 ) + f_in, h_tp.begin() + static_cast<size_t>( r ) * f_in );
									h_ttail[r] = f_tp[si][c * ( f_in + 1 ) + f_in];
								}
								backend::memcpy_async( f_d_tids, h_tids.data(), h_tids.size() * sizeof( int ), backend::Copy::H2D, ls );
								backend::memcpy_async( f_d_tp, h_tp.data(), h_tp.size() * sizeof( float ), backend::Copy::H2D, ls );
								backend::memcpy_async( f_d_ttail, h_ttail.data(), h_ttail.size() * sizeof( float ), backend::Copy::H2D, ls );
							}
							engine::modules::LogitRows::score( dl, count, V, d_tgt, f_out, f_out ? f_d_ids : nullptr, f_out ? f_d_p : nullptr, f_out ? f_d_tail : nullptr,
								f_in ? f_d_tids : nullptr, f_d_tp, f_d_ttail, f_in, nullptr, d_nll, f_d_top, f_in ? f_d_kl : nullptr, ls, f_in ? f_d_ear : nullptr );
							std::vector<float> h( count ), h_kl( f_in ? count : 0 ), h_ear( f_in ? 2 * count : 0 ), h_tail( f_out ? count : 0 );
							std::vector<int> h_top( count ), h_ids( static_cast<size_t>( count ) * f_out );
							std::vector<float> h_p( static_cast<size_t>( count ) * f_out );
							backend::memcpy_async( h.data(), d_nll, count * sizeof( float ), backend::Copy::D2H, ls );
							backend::memcpy_async( h_top.data(), f_d_top, count * sizeof( int ), backend::Copy::D2H, ls );
							if ( f_in ) {
								backend::memcpy_async( h_kl.data(), f_d_kl, count * sizeof( float ), backend::Copy::D2H, ls );
								backend::memcpy_async( h_ear.data(), f_d_ear, 2 * count * sizeof( float ), backend::Copy::D2H, ls );
							}
							if ( f_out ) {
								backend::memcpy_async( h_ids.data(), f_d_ids, h_ids.size() * sizeof( int ), backend::Copy::D2H, ls );
								backend::memcpy_async( h_p.data(), f_d_p, h_p.size() * sizeof( float ), backend::Copy::D2H, ls );
								backend::memcpy_async( h_tail.data(), f_d_tail, count * sizeof( float ), backend::Copy::D2H, ls );
							}
							backend::stream_sync( ls );
							for ( int r = 0; r < count; ++r ) {
								row_nl[r] = h[r];
								if ( tgt[r] < 0 ) continue;
								if ( f_out ) {
									f_oids[si].insert( f_oids[si].end(), h_ids.begin() + static_cast<size_t>( r ) * f_out, h_ids.begin() + static_cast<size_t>( r + 1 ) * f_out );
									f_op[si].insert( f_op[si].end(), h_p.begin() + static_cast<size_t>( r ) * f_out, h_p.begin() + static_cast<size_t>( r + 1 ) * f_out );
									f_op[si].push_back( h_tail[r] );
								}
								if ( f_in ) {
									f_kl_sum += h_kl[r];
									f_ear_sum += h_ear[2 * static_cast<size_t>( r )];
									f_ear_hi_sum += h_ear[2 * static_cast<size_t>( r ) + 1];
									f_top1_n += h_top[r] == h_tids[static_cast<size_t>( r ) * f_in];   // the teacher's entries are larger first
									++f_kl_n;
								}
							}
						}
#else
						mc.read_logits( count, logits.data() );
						// the rows' softmax over the vocabulary in parallel over the process's cores, summed in row order
						auto score_row = [&]( int r ) {
							if ( off + r + 1 >= ids.size() || !in_assistant[off + r + 1] ) return;
							const backend::half_t* l = logits.data() + static_cast<size_t>( r ) * V;
							float mx = -1e30f;
							for ( int v = 0; v < V; ++v ) mx = std::fmax( mx, backend::to_float( l[v] ) );
							double sum = 0.0;
							for ( int v = 0; v < V; ++v ) sum += std::exp( static_cast<double>( backend::to_float( l[v] ) - mx ) );
							row_nl[r] = std::log( sum ) + mx - backend::to_float( l[ids[off + r + 1]] );
						};
						const int nw = std::max( 1, std::min( count, 16 ) );
						std::vector<std::thread> th;
						for ( int w = 1; w < nw; ++w ) th.emplace_back( [&, w] { for ( int r = w; r < count; r += nw ) score_row( r ); } );
						for ( int r = 0; r < count; r += nw ) score_row( r );
						for ( auto& t : th ) t.join();
#endif
						for ( int r = 0; r < count; ++r ) {
							if ( off + r + 1 >= ids.size() || !in_assistant[off + r + 1] ) continue;
							st += row_nl[r];
							++sn;
							sess_bins.add( static_cast<int>( off ) + r, row_nl[r] );
						}
					}
					off = end;
				}
				total += st;
				n += sn;
				std::printf( "[*] session %zu: %zu tokens, %ld scored, NLL %.4f\n", si, ids.size(), sn, sn ? st / sn : 0.0 );
			}
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
			if ( f_out ) {
				FILE* of = std::fopen( topk_out.c_str(), "wb" );
				ENGINE_ASSERT( of != nullptr, "test_ppl: cannot write --topk-out" );
				const int hdr[3] = { 0x5350544b, static_cast<int>( all_ids.size() ), f_out };
				std::fwrite( hdr, sizeof( int ), 3, of );
				for ( size_t si = 0; si < all_ids.size(); ++si ) {
					const int rows = static_cast<int>( f_oids[si].size() / f_out );
					std::fwrite( &rows, sizeof( int ), 1, of );
					for ( int r = 0; r < rows; ++r ) {
						std::fwrite( f_oids[si].data() + static_cast<size_t>( r ) * f_out, sizeof( int ), f_out, of );
						std::fwrite( f_op[si].data() + static_cast<size_t>( r ) * ( f_out + 1 ), sizeof( float ), f_out + 1, of );
					}
				}
				std::fclose( of );
				std::printf( "[*] teacher: top %d of %ld scored rows written to %s\n", f_out, n, topk_out.c_str() );
			}
			for ( size_t si = 0; f_in && si < all_ids.size(); ++si ) ENGINE_ASSERT( f_cur[si] == f_trows[si], "test_ppl: --kl-teacher has more rows than this run scores (other settings?)" );
			if ( f_kl_n > 0 )
				std::printf( "[*] against the teacher over %ld rows: KL %.5f, EAR %.4f (upper bound %.4f), top-1 agreement %.4f\n", f_kl_n, f_kl_sum / f_kl_n, f_ear_sum / f_kl_n,
					f_ear_hi_sum / f_kl_n, static_cast<double>( f_top1_n ) / f_kl_n );
#endif
			std::printf( "[*] %ld predicted tokens in %zu sessions (assistant turns only, after a prefix of %zu tokens): mean NLL %.4f, perplexity %.3f\n", n, all_ids.size(), skip, total / std::max( n, 1L ), std::exp( total / std::max( n, 1L ) ) );
			sess_bins.print( "NLL" );
			mc.shutdown();
			return 0;
		}
		// GLM / DeepSeek with a prefill window and several slots: sessions packed side by side, one a slot, every window filled with their next
		// chunks (a streamed expert is read once a window, so short sessions no longer pay a whole pass each). A window's chunks share the capture
		// flag: the prefix a session shares with an earlier one runs, uncounted, in windows of its own kind. A session is cut at a slot's length
		const int pack_w = std::min( mc.window_chunks(), 16 ), pack_s = std::min( engine::runtime::options().max_slots, 16 );
		if ( layered && !mtp_calib && pack_w > 1 && pack_s > 1 && chunk > pod::MAX_BATCH ) {
			const size_t cap = static_cast<size_t>( mc.metadata().max_seq_len );
			struct Job { std::vector<int> ids; size_t shared = 0, off = 0; int leaf = -1; };
			size_t next_leaf = 0;
			long planned = 0;
			auto next_job = [&]( Job& j ) {
				while ( next_leaf < leaves.size() && planned < n_tokens ) {
					const int leaf = static_cast<int>( next_leaf );
					const std::string* text = leaves[next_leaf++];
					j = Job{};
					j.leaf = leaf;
					for ( size_t at = 0; at < text->size(); ) {
						size_t end = std::min( text->size(), at + 4096 );
						if ( end < text->size() ) {
							const size_t nl = text->find( '\n', end );
							end = nl == std::string::npos ? text->size() : nl + 1;
						}
						const std::vector<int> part = tok.encode( text->substr( at, end - at ), false );
						j.ids.insert( j.ids.end(), part.begin(), part.end() );
						at = end;
					}
					if ( cap > 0 && j.ids.size() > cap ) j.ids.resize( cap );
					for ( const auto& d : done ) {
						size_t k = 0;
						while ( k < d.size() && k < j.ids.size() && d[k] == j.ids[k] ) ++k;
						j.shared = std::max( j.shared, k );
					}
					if ( j.shared >= j.ids.size() ) continue;   // nothing of its own
					planned += static_cast<long>( j.ids.size() - j.shared );
					done.push_back( j.ids );
					rr_session( j.leaf, j.ids );
					return true;
				}
				return false;
			};
			std::vector<Job> act( pack_s );
			std::vector<char> live( pack_s, 0 );
			for ( int k = 0; k < pack_s; ++k ) if ( next_job( act[k] ) ) { live[k] = 1; mc.reset_slot( k ); rr_marker( k, act[k].leaf ); }
			std::printf( "[*] packed replay: %d sessions at a time, %d chunks of %d rows a window\n", pack_s, pack_w, chunk );
			size_t sessions = 0;
			for ( ;; ) {
				pod::BatchRows w[16];
				std::vector<int> toks;
				int n = 0, flag = -1, rows = 0;
				std::vector<char> in_win( pack_s, 0 );   // a session with a chunk waiting in this window: its next piece waits for the next window
				for ( bool progress = true; progress && n < pack_w; ) {
					progress = false;
					for ( int k = 0; k < pack_s && n < pack_w; ++k ) {
						Job& j = act[k];
						if ( !live[k] || j.off >= j.ids.size() ) continue;
						size_t end = std::min( j.ids.size(), j.off + static_cast<size_t>( chunk ) );
						const bool cnt = j.off >= j.shared;
						if ( !cnt && end > j.shared ) end = j.shared;
						const int c = static_cast<int>( end - j.off );
						if ( c <= pod::MAX_BATCH && in_win[k] ) continue;
						if ( c <= pod::MAX_BATCH ) {
							// a decode-sized piece (a session's tail) runs on its own; the capture skips rows this few anyway
							mc.set_hessian_capture( false );
							mc.forward( j.ids.data() + j.off, pod::BatchRows::causal( c, static_cast<int>( j.off ), k, pod::BatchRows::LOGITS_NONE ) );
							replayed += c;
							j.off = end;
							progress = true;
							continue;
						}
						if ( flag < 0 ) flag = cnt ? 1 : 0;
						else if ( ( flag == 1 ) != cnt ) continue;
						w[n++] = pod::BatchRows::causal( c, static_cast<int>( j.off ), k, pod::BatchRows::LOGITS_NONE );
						in_win[k] = 1;
						toks.insert( toks.end(), j.ids.begin() + j.off, j.ids.begin() + end );
						rows += c;
						j.off = end;
						progress = true;
					}
				}
				if ( n > 0 ) {
					mc.set_hessian_capture( flag == 1 );
					if ( n >= 2 ) mc.forward_window( toks.data(), w, n );
					else mc.forward( toks.data(), w[0] );
					if ( flag == 1 ) counted += rows;
					replayed += rows;
				}
				bool any = false;
				for ( int k = 0; k < pack_s; ++k ) {
					if ( !live[k] ) continue;
					if ( act[k].off >= act[k].ids.size() ) {
						++sessions;
						std::printf( "[*] session %zu: %zu tokens, %zu shared; counted %ld, replayed %ld\n", sessions, act[k].ids.size(), act[k].shared, counted, replayed );
						if ( next_job( act[k] ) ) { mc.reset_slot( k ); rr_marker( k, act[k].leaf ); }
						else live[k] = 0;
					}
					any = any || live[k];
				}
				if ( !any ) break;
			}
			mc.set_hessian_capture( true );
			mc.shutdown();
			return 0;
		}
		for ( const std::string* text : leaves ) {
			if ( counted >= n_tokens ) break;
			std::vector<int> ids;
			for ( size_t at = 0; at < text->size(); ) {
				size_t end = std::min( text->size(), at + 4096 );
				if ( end < text->size() ) {
					const size_t nl = text->find( '\n', end );
					end = nl == std::string::npos ? text->size() : nl + 1;
				}
				const std::vector<int> part = tok.encode( text->substr( at, end - at ), false );
				ids.insert( ids.end(), part.begin(), part.end() );
				at = end;
			}
			size_t shared = 0;   // longest common prefix with a session already replayed
			for ( const auto& d : done ) {
				size_t k = 0;
				while ( k < d.size() && k < ids.size() && d[k] == ids[k] ) ++k;
				shared = std::max( shared, k );
			}
			mc.reset_slot( 0 );
			size_t start = 0, snap_at = 0;
			if ( use_snap ) {
				int best = -1;   // the longest snapshot whose tokens are the start of this session
				for ( size_t i = 0; i < snaps.size(); ++i )
					if ( ids.size() > snaps[i].ids.size() && std::equal( snaps[i].ids.begin(), snaps[i].ids.end(), ids.begin() ) && ( best < 0 || snaps[i].ids.size() > snaps[best].ids.size() ) ) best = static_cast<int>( i );
				if ( best >= 0 ) {
					if ( mc.load_snapshot( 0, snaps[best].snap ) ) start = snaps[best].ids.size(); else { use_snap = false; mc.reset_slot( 0 ); }   // the prefix a family of sessions starts with (their system prompt) comes back from a snapshot instead of a replay
					if ( use_snap && snaps.size() < 24 && shared >= start + 2048 ) snap_at = shared / static_cast<size_t>( mc.snapshot_align() ) * static_cast<size_t>( mc.snapshot_align() );   // a longer prefix shared with an earlier session: a deeper snapshot
				}
				else if ( shared >= 1024 && snaps.size() < 24 ) {   // a prefix shared with an earlier session that no snapshot covers: save the slot there (aligned down) while replaying it
					const size_t al = static_cast<size_t>( mc.snapshot_align() );
					snap_at = shared / al * al;
					if ( snap_at < 1024 ) snap_at = 0;
				}
			}
			int chunk_i = 0;   // chunks past the shared prefix, for --stride
			for ( size_t off = start; off < ids.size(); ) {
				bool counting = off >= shared;
				if ( counting && stride > 1 ) counting = chunk_i++ % stride == 0;
				size_t end = std::min( ids.size(), off + static_cast<size_t>( chunk ) );
				if ( off < shared && end > shared ) end = shared;
				if ( snap_at && off < snap_at && end > snap_at ) end = snap_at;
				const int count = static_cast<int>( end - off );
				mc.set_hessian_capture( counting );
				mc.forward( ids.data() + off, pod::BatchRows::causal( count, static_cast<int>( off ), 0, calibrate && !flash ? pod::BatchRows::LOGITS_NONE : pod::BatchRows::LOGITS_ALL ) );
				if ( mtp_calib && off + 1 < ids.size() ) mc.mtp_step( 0, static_cast<int>( off ), static_cast<int>( std::min<size_t>( count, ids.size() - off - 1 ) ), ids.data() + off + 1, 0, 0, false );   // the prefix rows too: the head's KV stays continuous
				if ( counting ) counted += count;
				replayed += count;
				off = end;
				if ( snap_at && off == snap_at ) {
					snaps.emplace_back();
					if ( mc.save_snapshot( 0, 0, static_cast<int>( snap_at ), &snaps.back().snap, false ) ) { snaps.back().ids.assign( ids.begin(), ids.begin() + snap_at ); std::printf( "[*] snapshot %zu of the first %zu tokens: later sessions with this start restore it\n", snaps.size(), snap_at ); }
					else { snaps.pop_back(); use_snap = false; }
					snap_at = 0;
				}
			}
			done.push_back( std::move( ids ) );
			std::printf( "[*] session %zu: %zu tokens, %zu shared; counted %ld, replayed %ld\n", done.size(), done.back().size(), shared, counted, replayed );
		}
		mc.shutdown();
		return 0;
	}

	if ( !qbench.empty() ) {
		// rows: "### Input (N tokens)" fenced block, then "### Response (N tokens)" up to the next "## Row"
		std::ifstream f( qbench );
		std::stringstream ss;
		ss << f.rdbuf();
		std::string md = ss.str();
		md.erase( std::remove( md.begin(), md.end(), '\r' ), md.end() );  // the trace file has CRLF line endings
		struct Row { std::string in, out; int out_tokens; };
		std::vector<Row> rows;
		// rows are separated by "## Row" headings; inside one row the first "### Input" / "### Response (" headings are the real ones
		// (the model's own text may contain such headings)
		std::vector<size_t> starts;
		for ( size_t at = md.find( "## Row " ); at != std::string::npos; at = md.find( "\n## Row ", at + 1 ) ) starts.push_back( at == 0 ? 0 : at + 1 );
		starts.push_back( md.size() );
		for ( size_t k = 0; k + 1 < starts.size(); ++k ) {
			const std::string row = md.substr( starts[k], starts[k + 1] - starts[k] );
			Row r;
			const size_t in_head = row.find( "### Input" );
			const size_t out_head = row.find( "### Response (" );
			ENGINE_ASSERT( in_head != std::string::npos && out_head != std::string::npos, "row headings not found" );
			size_t a = row.find( "```", in_head );
			size_t ifl = 0;
			while ( row[a + ifl] == '`' ) ++ifl;
			a = row.find( '\n', a ) + 1;
			const size_t b = row.find( "\n" + std::string( ifl, '`' ) + "\n", a );
			r.in = row.substr( a, b - a );
			r.out_tokens = std::atoi( row.c_str() + out_head + 14 );
			// the fence is longer than any backtick run inside the text (four backticks when the response has code blocks)
			a = row.find( "```", out_head );
			size_t fl = 0;
			while ( row[a + fl] == '`' ) ++fl;
			a = row.find( '\n', a ) + 1;
			std::string body = row.substr( a );
			while ( !body.empty() && body.back() == '\n' ) body.pop_back();
			ENGINE_ASSERT( body.size() >= fl && body.find_first_not_of( '`', body.size() - fl ) == std::string::npos, "response fence not found" );
			body.resize( body.size() - fl );
			if ( !body.empty() && body.back() == '\n' ) body.pop_back();
			r.out = body;
			rows.push_back( r );
		}
		std::printf( "[*] qbench: %zu rows parsed\n", rows.size() );
		ModelCluster mc;
		ClusterConfig cfg;
		cfg.model_type = tm.type;
		cfg.model_dir = model_dir;
		ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
		const int V = mc.metadata().vocab_size;
		std::vector<backend::half_t> logits( static_cast<size_t>( chunk ) * V );
		double total = 0.0;
		size_t count_all = 0;
		for ( size_t ri = 0; ri < rows.size(); ++ri ) {
			std::vector<int> ids = tok.encode( rows[ri].in, true );
			const int n_in = static_cast<int>( ids.size() );
			std::vector<int> o = tok.encode( rows[ri].out, false );
			ids.insert( ids.end(), o.begin(), o.end() );
			const int n = static_cast<int>( ids.size() );
			mc.reset_slot( 0 );
			double row_total = 0.0;
			int row_count = 0;
			for ( int off = 0; off + 1 < n; off += chunk ) {
				const int count = std::min( chunk, n - off );
				mc.forward( ids.data() + off, pod::BatchRows::causal( count, off, 0, calibrate && !flash ? pod::BatchRows::LOGITS_NONE : pod::BatchRows::LOGITS_ALL ) );   // the logits buffers hold a decode batch; a calibration pass reads none
				if ( calibrate ) continue;   // forward only (ENGINE_HESSIAN_DIR collects its statistics in the layers); the host scoring below is the slow part
		mc.read_logits( count, logits.data() );
				for ( int r = 0; r < count && off + r + 1 < n; ++r ) {
					if ( off + r + 1 < n_in ) continue;
					const backend::half_t* l = logits.data() + static_cast<size_t>( r ) * V;
					float mx = -1e30f;
					for ( int v = 0; v < V; ++v ) mx = std::fmax( mx, backend::to_float( l[v] ) );
					double sum = 0.0;
					for ( int v = 0; v < V; ++v ) sum += std::exp( static_cast<double>( backend::to_float( l[v] ) - mx ) );
					row_total += std::log( sum ) + mx - backend::to_float( l[ids[off + r + 1]] );
					++row_count;
				}
			}
			std::printf( "[*] row %zu: input %d tokens, response %d tokens (trace says %d), ppl %.4f\n", ri, n_in, static_cast<int>( o.size() ), rows[ri].out_tokens, std::exp( row_total / row_count ) );
			total += row_total;
			count_all += row_count;
		}
		std::printf( "[*] qbench: %zu response tokens, mean NLL %.5f, perplexity %.4f\n", count_all, total / count_all, std::exp( total / count_all ) );
		mc.shutdown();
		return 0;
	}

	std::string text;
	if ( !file.empty() ) {
		std::ifstream f( file );
		std::stringstream ss;
		ss << f.rdbuf();
		text = ss.str();
	}
	else if ( ids_file.empty() ) {   // the default text: docs/ (from the repo root)
		std::vector<std::string> paths;
		for ( const auto& e : std::filesystem::directory_iterator( "docs" ) ) if ( e.path().extension() == ".md" ) paths.push_back( e.path().string() );
		std::sort( paths.begin(), paths.end() );
		for ( const auto& p : paths ) {
			std::ifstream f( p );
			std::stringstream ss;
			ss << f.rdbuf();
			text += ss.str() + "\n\n";
		}
	}
	// Encode in pieces of ~4 KB cut at line ends (the tokenizer is quadratic in the length of a run of text without a split point); --ids: the
	// token ids as given (another engine's tokens, so a comparison of the two sees the same rows)
	std::vector<int> ids;
	if ( !ids_file.empty() ) {
		std::ifstream f( ids_file );
		for ( int t; f >> t; ) ids.push_back( t );
		text.clear();
	}
	else if ( tm.is( "gemma4" ) ) ids.push_back( tok.get_special_token( "<bos>" ) );   // Gemma's text starts at its <bos>, without which it degrades
	else if ( ds ) ids.push_back( tok.get_special_token( "<｜begin▁of▁sentence｜>" ) );   // DeepSeek's every sequence starts at its BOS
	else if ( tm.is( "nemochonk" ) ) ids.push_back( tok.get_special_token( "<s>" ) );   // Mistral's sequences start at <s>
	for ( size_t at = 0; at < text.size(); ) {
		size_t end = std::min( text.size(), at + 4096 );
		if ( end < text.size() ) {
			const size_t nl = text.find( '\n', end );
			end = nl == std::string::npos ? text.size() : nl + 1;
		}
		const std::vector<int> part = tok.encode( text.substr( at, end - at ), false );
		ids.insert( ids.end(), part.begin(), part.end() );
		at = end;
	}
	ENGINE_ASSERT( static_cast<int>( ids.size() ) >= n_tokens, "text too short for --tokens" );
	ids.resize( n_tokens );

	ModelCluster mc;
	ClusterConfig cfg;
	cfg.model_type = tm.type;
	cfg.model_dir = model_dir;
	cfg.speculate = mtp_calib;
	ENGINE_ASSERT( mc.init( cfg ), "ModelCluster init failed" );
	const int V = mc.metadata().vocab_size;
	mc.reset_slot( 0 );
	// GLM (or a model with a prefill window) and glm_logit_rows for it: several chunks per forward, layer by layer (the routed experts of a layer read once
	// per window: streamed experts are read from disk once per window instead of once per chunk), every row's logits kept
	const int win = ( layered || mc.window_chunks() > 1 ) && chunk > pod::MAX_BATCH ? std::max( 1, std::min( { mc.window_chunks(), engine::runtime::options().glm_logit_rows / chunk, 16 } ) ) : 1;
	const int span = win * chunk;   // rows of one forward at most
	if ( win > 1 ) std::printf( "[test_ppl] %d chunks of %d rows per forward (prefill window)\n", win, chunk );
	std::vector<backend::half_t> logits( static_cast<size_t>( span ) * V );
	FILE* tf = nullptr;
	if ( !topk_out.empty() ) {
		tf = std::fopen( topk_out.c_str(), "wb" );
		ENGINE_ASSERT( tf != nullptr, "test_ppl: cannot write --topk-out" );
		const int hdr[4] = { 0x4b504f54, n_tokens, seq, topk };
		std::fwrite( hdr, sizeof( int ), 4, tf );
		std::fwrite( ids.data(), sizeof( int ), n_tokens, tf );
	}
	// A stored teacher to measure against: its tokens must be these
	std::vector<int> kt_ids;
	std::vector<float> kt_p, kt_tail;
	int kt_k = 0;
	if ( !kl_teacher.empty() ) {
		FILE* kf = std::fopen( kl_teacher.c_str(), "rb" );
		int hdr[4] = {};
		ENGINE_ASSERT( kf && std::fread( hdr, sizeof( int ), 4, kf ) == 4 && hdr[0] == 0x4b504f54 && hdr[1] == n_tokens && hdr[2] == seq,
			"test_ppl: --kl-teacher is not a --topk-out file of this text and settings" );
		kt_k = hdr[3];
		std::vector<int> toks( n_tokens );
		ENGINE_ASSERT( std::fread( toks.data(), sizeof( int ), n_tokens, kf ) == static_cast<size_t>( n_tokens ) && toks == ids, "test_ppl: --kl-teacher holds other tokens" );
		kt_ids.resize( static_cast<size_t>( n_tokens ) * kt_k );
		kt_p.resize( kt_ids.size() );
		kt_tail.resize( n_tokens );
		for ( int r = 0; r < n_tokens; ++r ) {
			ENGINE_ASSERT( std::fread( kt_ids.data() + static_cast<size_t>( r ) * kt_k, sizeof( int ), kt_k, kf ) == static_cast<size_t>( kt_k ) &&
				std::fread( kt_p.data() + static_cast<size_t>( r ) * kt_k, sizeof( float ), kt_k, kf ) == static_cast<size_t>( kt_k ) &&
				std::fread( &kt_tail[r], sizeof( float ), 1, kf ) == 1, "test_ppl: --kl-teacher is short" );
		}
		std::fclose( kf );
	}
	// --think-probe over independent --seq rows: per position the start of the <think> span it lies in (-1: none), spans only inside an
	// assistant turn (DeepSeek <｜Assistant｜> to <｜end▁of▁sentence｜> / <｜User｜>, GLM <|assistant|> to <|user|> / <|observation|> / <|system|>;
	// <think> text in a system prompt, user turn or tool result is no span; a row whose first tag of all is </think> starts inside one), as
	// volta_e2e --think-term counts them; per span the model's summed p( </think> ) and the teacher's (exact where </think> is among its top K,
	// else between 0 and its K-th entry)
	const int think_open = think_probe ? tok.think_start_id() : -1, think_close = think_probe ? tok.think_end_id() : -1;
	ENGINE_ASSERT( !think_probe || ( seq > 0 && kt_k > 0 && think_open >= 0 && think_close >= 0 ), "test_ppl: --think-probe with --ids / --file needs --seq, --kl-teacher and <think> tokens" );
	std::vector<int> span_start( think_probe ? n_tokens : 0, -1 );
	auto one_token = [&]( const char* t ) { const int v = tok.get_special_token( t ); if ( v >= 0 ) return v; const std::vector<int> e = tok.encode( t, false ); return e.size() == 1 ? e[0] : -1; };
	const int asst = think_probe ? one_token( ds ? "<｜Assistant｜>" : glm ? "<|assistant|>" : "<|im_start|>" ) : -1;
	std::vector<int> turn_ends;
	if ( think_probe ) {
		if ( ds ) turn_ends = { one_token( "<｜end▁of▁sentence｜>" ), one_token( "<｜User｜>" ), one_token( "<｜begin▁of▁sentence｜>" ) };
		else if ( glm ) turn_ends = { one_token( "<|user|>" ), one_token( "<|observation|>" ), one_token( "<|system|>" ) };
		else turn_ends = { tok.im_end_id() };
	}
	auto ends_turn = [&]( int x ) { return std::find( turn_ends.begin(), turn_ends.end(), x ) != turn_ends.end(); };
	for ( int b = 0; think_probe && b < n_tokens; b += seq ) {
		const int e = std::min( n_tokens, b + seq );
		int at = -1;
		bool turn = false;
		for ( int i = b; i < e; ++i )
			if ( ids[i] == think_open || ids[i] == think_close || ids[i] == asst || ends_turn( ids[i] ) ) {
				if ( ids[i] == think_close ) at = b, turn = true;
				break;
			}
		for ( int i = b; i < e; ++i ) {
			if ( ids[i] == asst ) turn = true, at = -1;
			else if ( ends_turn( ids[i] ) ) turn = false, at = -1;
			else if ( ids[i] == think_open ) at = turn ? i : -1;
			else if ( ids[i] == think_close ) at = -1;
			span_start[i] = at;
		}
	}
	struct SeqSpan { double n = 0, m = 0, lo = 0, hi = 0, n_hit = 0, m_hit = 0; int ended = 0; double end_m = 0, end_t = -1; };
	std::map<std::pair<int, int>, SeqSpan> seq_spans;   // per (row, start)
	double kl_sum = 0.0, ear_sum = 0.0, ear_hi_sum = 0.0;
	size_t kl_n = 0, top1_n = 0;
	PosBins nll_bins, kl_bins;
	nll_bins.init( bin_edges );
	kl_bins.init( bin_edges );
	std::vector<float> nll;
	nll.reserve( n_tokens );
	double total = 0.0;
	// Per row of a chunk: the softmax's max and sum once, then the teacher's top K and the rest (--topk-out), the KL against a stored teacher
	// and the NLL; the rows run in parallel over the process's cores (the GPUs wait on this host work otherwise), the results are written and
	// summed in row order
	struct RowOut {
		std::vector<int> ids;
		std::vector<float> p;
		float tail = 0.0f, nl = 0.0f;
		double kl = 0.0, ear = 0.0, ear_hi = 0.0;   // against the teacher: KL, and the expected acceptance rate's lower and upper bound
		bool has_kl = false, has_nl = false;
		int top = 0;
		float pm = -1.0f;   // --think-probe: the model's p( </think> ) at a thinking row (-1: not one)
	};
	std::vector<RowOut> outs( span );
	for ( RowOut& o : outs ) {
		o.ids.resize( topk );
		o.p.resize( topk );
	}
	int workers = 1;
	{
		cpu_set_t cs;
		if ( sched_getaffinity( 0, sizeof( cs ), &cs ) == 0 ) workers = CPU_COUNT( &cs );
		workers = std::max( 1, std::min( { workers, chunk, 16 } ) );
	}
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
	// The rows' statistics on the device where the logits are (engine::modules::LogitRows): only they come back to the host
	const size_t kmax = static_cast<size_t>( std::max( tf ? topk : 0, kt_k ) );
	auto dev = [&]( size_t bytes ) { return backend::device_malloc( std::max<size_t>( bytes, 16 ) ); };
	int *d_tgt = static_cast<int*>( dev( span * sizeof( int ) ) ), *d_ids = static_cast<int*>( dev( span * kmax * sizeof( int ) ) );
	int *d_top = static_cast<int*>( dev( span * sizeof( int ) ) ), *d_tids = static_cast<int*>( dev( span * kmax * sizeof( int ) ) );
	float *d_p = static_cast<float*>( dev( span * kmax * sizeof( float ) ) ), *d_tail = static_cast<float*>( dev( span * sizeof( float ) ) );
	float *d_tp = static_cast<float*>( dev( span * kmax * sizeof( float ) ) ), *d_ttail = static_cast<float*>( dev( span * sizeof( float ) ) );
	float *d_nll = static_cast<float*>( dev( span * sizeof( float ) ) ), *d_kl = static_cast<float*>( dev( span * sizeof( float ) ) );
	float* d_ear = static_cast<float*>( dev( span * 2 * sizeof( float ) ) );
	std::vector<int> h_tgt( span ), h_ids( span * kmax ), h_top( span );
	std::vector<float> h_p( span * kmax ), h_tail( span ), h_nll( span ), h_kl( span ), h_ear( span * 2 );
	int* d_ptgt = static_cast<int*>( dev( span * sizeof( int ) ) );   // --think-probe: </think> as each thinking row's target
	float* d_pnll = static_cast<float*>( dev( span * sizeof( float ) ) );
	std::vector<int> h_ptgt( span, -1 );
	std::vector<float> h_pnll( span, 0.0f );
	// GLM gathers the full-vocabulary rows of a window in slices (its gather buffer holds 1024 rows); the other models a forward's rows at once
	const int gather_rows = glm ? 1024 : span;
	auto device_rows = [&]( int count, int off ) {
		const int k = tf ? topk : 0;
		backend::stream_t ls = nullptr;
		for ( int r0 = 0; r0 < count; r0 += gather_rows ) {
			const int n = std::min( gather_rows, count - r0 ), o0 = off + r0;
			const backend::half_t* dl = mc.device_logits( n, &ls, r0 );
			for ( int r = 0; r < n; ++r ) h_tgt[r0 + r] = o0 + r + 1 < n_tokens ? ids[o0 + r + 1] : -1;
			backend::memcpy_async( d_tgt + r0, h_tgt.data() + r0, n * sizeof( int ), backend::Copy::H2D, ls );
			if ( kt_k > 0 ) {
				const size_t o = static_cast<size_t>( o0 ) * kt_k, d = static_cast<size_t>( r0 ) * kt_k;
				backend::memcpy_async( d_tids + d, kt_ids.data() + o, n * kt_k * sizeof( int ), backend::Copy::H2D, ls );
				backend::memcpy_async( d_tp + d, kt_p.data() + o, n * kt_k * sizeof( float ), backend::Copy::H2D, ls );
				backend::memcpy_async( d_ttail + r0, kt_tail.data() + o0, n * sizeof( float ), backend::Copy::H2D, ls );
			}
			const size_t dk = static_cast<size_t>( r0 ) * k, dt = static_cast<size_t>( r0 ) * kt_k;
			engine::modules::LogitRows::score( dl, n, V, d_tgt + r0, k, d_ids + dk, d_p + dk, d_tail + r0, kt_k > 0 ? d_tids + dt : nullptr, d_tp + dt, d_ttail + r0,
				kt_k, nullptr, d_nll + r0, d_top + r0, kt_k > 0 ? d_kl + r0 : nullptr, ls, kt_k > 0 ? d_ear + 2 * static_cast<size_t>( r0 ) : nullptr );
			if ( think_probe ) {
				for ( int r = 0; r < n; ++r ) h_ptgt[r0 + r] = h_tgt[r0 + r] >= 0 && span_start[o0 + r] >= 0 ? think_close : -1;
				backend::memcpy_async( d_ptgt + r0, h_ptgt.data() + r0, n * sizeof( int ), backend::Copy::H2D, ls );
				engine::modules::LogitRows::score( dl, n, V, d_ptgt + r0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, d_pnll + r0, nullptr, nullptr, ls );
			}
			backend::stream_sync( ls );   // the next slice's gather reuses the buffer
		}
		backend::memcpy_async( h_nll.data(), d_nll, count * sizeof( float ), backend::Copy::D2H, ls );
		backend::memcpy_async( h_top.data(), d_top, count * sizeof( int ), backend::Copy::D2H, ls );
		if ( k > 0 ) {
			backend::memcpy_async( h_ids.data(), d_ids, count * k * sizeof( int ), backend::Copy::D2H, ls );
			backend::memcpy_async( h_p.data(), d_p, count * k * sizeof( float ), backend::Copy::D2H, ls );
			backend::memcpy_async( h_tail.data(), d_tail, count * sizeof( float ), backend::Copy::D2H, ls );
		}
		if ( kt_k > 0 ) {
			backend::memcpy_async( h_kl.data(), d_kl, count * sizeof( float ), backend::Copy::D2H, ls );
			backend::memcpy_async( h_ear.data(), d_ear, count * 2 * sizeof( float ), backend::Copy::D2H, ls );
		}
		if ( think_probe ) backend::memcpy_async( h_pnll.data(), d_pnll, count * sizeof( float ), backend::Copy::D2H, ls );
		backend::stream_sync( ls );
		for ( int r = 0; r < count; ++r ) {
			RowOut& o = outs[r];
			o.top = h_top[r];
			if ( k > 0 ) {
				std::copy( h_ids.begin() + static_cast<size_t>( r ) * k, h_ids.begin() + static_cast<size_t>( r + 1 ) * k, o.ids.begin() );
				std::copy( h_p.begin() + static_cast<size_t>( r ) * k, h_p.begin() + static_cast<size_t>( r + 1 ) * k, o.p.begin() );
				o.tail = h_tail[r];
			}
			o.has_kl = kt_k > 0 && off + r >= kl_from;
			o.kl = h_kl[r];
			o.ear = h_ear[2 * static_cast<size_t>( r )];
			o.ear_hi = h_ear[2 * static_cast<size_t>( r ) + 1];
			o.has_nl = off + r + 1 < n_tokens;
			o.nl = h_nll[r];
			o.pm = think_probe && h_ptgt[r] >= 0 ? static_cast<float>( std::exp( -static_cast<double>( h_pnll[r] ) ) ) : -1.0f;
		}
	};
#endif
	std::vector<std::vector<float>> w_all( workers, std::vector<float>( V ) );
	std::vector<std::vector<int>> w_order( tf ? workers : 0, std::vector<int>( V ) );
	auto row_work = [&]( int w, int r, int off ) {
		RowOut& o = outs[r];
		const backend::half_t* l = logits.data() + static_cast<size_t>( r ) * V;
		std::vector<float>& t_all = w_all[w];
		float mx = -1e30f;
		int top = 0;
		for ( int v = 0; v < V; ++v ) {
			t_all[v] = backend::to_float( l[v] );
			if ( t_all[v] > mx ) {
				mx = t_all[v];
				top = v;
			}
		}
		double sum = 0.0;
		for ( int v = 0; v < V; ++v ) sum += std::exp( static_cast<double>( t_all[v] - mx ) );
		o.top = top;
		if ( tf ) {
			// the teacher at this position: softmax over the vocabulary, the top K and the rest
			std::vector<int>& order = w_order[w];
			for ( int v = 0; v < V; ++v ) order[v] = v;
			auto better = [&]( int a, int b ) { return t_all[a] > t_all[b] || ( t_all[a] == t_all[b] && a < b ); };
			std::nth_element( order.begin(), order.begin() + topk, order.end(), better );
			std::sort( order.begin(), order.begin() + topk, better );
			double in = 0.0;
			for ( int j = 0; j < topk; ++j ) {
				o.ids[j] = order[j];
				o.p[j] = static_cast<float>( std::exp( static_cast<double>( t_all[order[j]] - mx ) ) / sum );
				in += o.p[j];
			}
			o.tail = static_cast<float>( std::max( 0.0, 1.0 - in ) );
		}
		const size_t row = static_cast<size_t>( off + r );
		o.has_kl = kt_k > 0 && off + r >= kl_from;
		if ( o.has_kl ) {
			// KL( teacher || model ) at this position: the teacher's top entries and its tail against the model's mass outside them
			const double lse = std::log( sum ) + mx;
			double k = 0.0, qs = 0.0, agree = 0.0;
			for ( int j = 0; j < kt_k; ++j ) {
				const double lq = t_all[kt_ids[row * kt_k + j]] - lse, pp = kt_p[row * kt_k + j];
				qs += std::exp( lq );
				if ( pp > 0.0 ) k += pp * ( std::log( pp ) - lq );
				agree += std::min( pp, std::exp( lq ) );
			}
			const double pt = kt_tail[row], qt = std::max( 1.0 - qs, 1e-12 );
			if ( pt > 0.0 ) k += pt * ( std::log( pt ) - std::log( qt ) );
			o.kl = k;
			o.ear = agree;
			o.ear_hi = agree + std::min( pt, std::max( 1.0 - qs, 0.0 ) );
		}
		o.has_nl = off + r + 1 < n_tokens;
		if ( o.has_nl ) o.nl = static_cast<float>( std::log( sum ) + mx - t_all[ids[off + r + 1]] );
		o.pm = think_probe && o.has_nl && span_start[row] >= 0 ? static_cast<float>( std::exp( static_cast<double>( t_all[think_close] - mx ) ) / sum ) : -1.0f;
	};
	int adapt_forwards = 0;
	for ( int off = 0; off + 1 < n_tokens; ) {
		const int pos = seq > 0 ? off % seq : off;   // --seq: independent rows, the slot restarts at each
		// --kl-from over independent rows (no teacher written): a whole row before the measured positions adds nothing, skip it
		if ( seq > 0 && pos == 0 && kt_k > 0 && !tf && off + seq <= kl_from ) {
			off += seq;
			continue;
		}
		// --seq rows shorter than a window (GLM): several whole rows in one window, row k in slot k (at most max_slots rows), every chunk above the
		// decode sizes. A calibration pass takes the windows too (the same rows reach the statistics; streamed experts are read once a window)
		const int cpr = seq > 0 ? ( seq + chunk - 1 ) / chunk : 0;   // chunks per row
		const int group = seq > 0 && pos == 0 && win > 1 && seq > pod::MAX_BATCH && ( seq % chunk == 0 || seq % chunk > pod::MAX_BATCH )
			? std::min( { win / std::max( cpr, 1 ), std::max( 1, engine::runtime::options().max_slots ), ( n_tokens - off ) / seq } ) : 0;
		int count = 0;
		if ( group >= 2 ) {
			pod::BatchRows w[16];
			int n = 0;
			for ( int k = 0; k < group; ++k ) {
				mc.reset_slot( k );
				for ( int p = 0; p < seq; p += chunk ) w[n++] = pod::BatchRows::causal( std::min( chunk, seq - p ), p, k, pod::BatchRows::LOGITS_ALL );
			}
			count = group * seq;
			mc.forward_window( ids.data() + off, w, n );
		}
		else {
			if ( seq > 0 && pos == 0 ) mc.reset_slot( 0 );
			count = std::min( { win > 1 ? span : chunk, n_tokens - off, seq > 0 ? seq - pos : span } );
			if ( count > chunk ) {
				// a window of whole chunks above the decode sizes (a short tail runs on its own next)
				pod::BatchRows w[16];
				int n = 0, rows = 0;
				while ( n < win && count - rows > pod::MAX_BATCH ) {
					const int c = std::min( chunk, count - rows );
					w[n++] = pod::BatchRows::causal( c, pos + rows, 0, pod::BatchRows::LOGITS_ALL );
					rows += c;
				}
				count = rows;
				if ( n >= 2 ) mc.forward_window( ids.data() + off, w, n );
				else mc.forward( ids.data() + off, w[0] );
			}
			else mc.forward( ids.data() + off, pod::BatchRows::causal( count, pos, 0, calibrate && !flash ? pod::BatchRows::LOGITS_NONE : pod::BatchRows::LOGITS_ALL ) );
		}
		// tiered experts: fold the routing so far into the residency every expert_adapt_every forwards (the server does so between decode steps)
		if ( const int adapt = engine::runtime::options().expert_adapt_every; adapt > 0 && ++adapt_forwards % adapt == 0 ) mc.rebalance_experts();
		if ( mtp_calib ) {
			const int c = std::min( { count, n_tokens - off - 1, seq > 0 ? seq - pos - 1 : count } );   // a row's last position has no next token inside the row
			if ( c >= 1 ) mc.mtp_step( 0, pos, c, ids.data() + off + 1, 0, 0, false );
		}
		if ( calibrate ) { off += count; continue; }   // forward only: ENGINE_HESSIAN_DIR collects its statistics in the layers
#if defined( ENGINE_BACKEND_CUDA ) && ENGINE_BACKEND_CUDA == 1
		device_rows( count, off );
#else
		mc.read_logits( count, logits.data() );
		{
			const int nw = std::min( workers, count );
			std::vector<std::thread> th;
			for ( int w = 1; w < nw; ++w ) th.emplace_back( [&, w] { for ( int r = w; r < count; r += nw ) row_work( w, r, off ); } );
			for ( int r = 0; r < count; r += nw ) row_work( 0, r, off );
			for ( auto& t : th ) t.join();
		}
#endif
		for ( int r = 0; r < count; ++r ) {
			const RowOut& o = outs[r];
			if ( tf ) {
				std::fwrite( o.ids.data(), sizeof( int ), topk, tf );
				std::fwrite( o.p.data(), sizeof( float ), topk, tf );
				std::fwrite( &o.tail, sizeof( float ), 1, tf );
			}
			if ( o.has_kl ) {
				kl_sum += o.kl;
				ear_sum += o.ear;
				ear_hi_sum += o.ear_hi;
				top1_n += o.top == kt_ids[static_cast<size_t>( off + r ) * kt_k];   // the teacher's entries are larger first
				++kl_n;
				kl_bins.add( seq > 0 ? ( off + r ) % seq : off + r, o.kl );
			}
			if ( think_probe && o.pm >= 0.0f ) {
				const size_t row = static_cast<size_t>( off + r );
				double lo = 0.0, hi = 0.0;
				bool hit = false;
				for ( int j = 0; j < kt_k && !hit; ++j )
					if ( kt_ids[row * kt_k + j] == think_close ) { lo = hi = kt_p[row * kt_k + j]; hit = true; }
				if ( !hit ) hi = std::min( kt_p[row * kt_k + kt_k - 1], kt_tail[row] );
				SeqSpan& sp = seq_spans[{ static_cast<int>( row / seq ), span_start[row] }];
				sp.n += 1; sp.m += o.pm; sp.lo += lo; sp.hi += hi;
				if ( hit ) { sp.n_hit += 1; sp.m_hit += o.pm; }
				if ( ( row + 1 ) % seq != 0 && ids[row + 1] == think_close ) { sp.ended = 1; sp.end_m = o.pm; sp.end_t = hit ? lo : -1.0; }
			}
			if ( !o.has_nl ) continue;
			if ( show_miss > 0 && o.nl > 10.0f && static_cast<int>( nll.size() ) % 25 == 0 ) {   // every 25th position of the badly predicted ones: the target and the model's top guess
				std::printf( "[miss] pos %d target %d (%s) top %d (%s) nll %.1f\n", off + r + 1, ids[off + r + 1], tok.decode( { ids[off + r + 1] } ).c_str(), o.top,
					tok.decode( { o.top } ).c_str(), o.nl );
				if ( --show_miss == 0 ) show_miss = -1;
			}
			nll.push_back( o.nl );
			total += o.nl;
			nll_bins.add( seq > 0 ? ( off + r ) % seq : off + r, o.nl );
		}
		off += count;
	}
	if ( tf ) std::fclose( tf );
	if ( calibrate ) { mc.shutdown(); return 0; }
	const double mean = total / nll.size();
	std::printf( "[*] %zu predicted tokens: mean NLL %.4f, perplexity %.3f\n", nll.size(), mean, std::exp( mean ) );
	if ( kl_n > 0 ) {
		std::printf( "[*] KL( teacher || model ) over %zu positions: %.6f per token\n", kl_n, kl_sum / kl_n );
		std::printf( "[*] EAR against the teacher over %zu positions: %.4f (with the tails' overlap %.4f), top-1 agreement %.2f%%\n", kl_n, ear_sum / kl_n,
			ear_hi_sum / kl_n, 100.0 * top1_n / kl_n );
	}
	nll_bins.print( "NLL" );
	if ( kl_n > 0 ) kl_bins.print( "KL" );
	if ( think_probe && !seq_spans.empty() ) {
		// the same span lines as the packed --prompts probe (session = the --seq row), then the totals over all span rows and over the rows
		// whose teacher holds </think> among its top K (the rows volta_e2e --think-term counts)
		SeqSpan all;
		long ended = 0;
		for ( const auto& [key, v] : seq_spans ) {
			std::printf( "[*]   span: session %d at %d, %.0f rows, %s: expected ends model %.4f, teacher %.4f-%.4f; p at the end model %.4f, teacher %.4f\n", key.first,
				key.second, v.n, v.ended ? "ends" : "open", v.m, v.lo, v.hi, v.end_m, v.end_t );
			all.n += v.n; all.m += v.m; all.lo += v.lo; all.hi += v.hi; all.n_hit += v.n_hit; all.m_hit += v.m_hit;
			ended += v.ended;
		}
		std::printf( "[*] think probe: %zu spans in %d-token rows (%ld end inside their row), %.0f rows: expected ends model %.2f, teacher %.2f-%.2f; over the %.0f rows "
			"with </think> among the teacher's top %d: model %.2f, teacher %.2f (x%.3f)\n", seq_spans.size(), seq, ended, all.n, all.m, all.lo, all.hi, all.n_hit, kt_k,
			all.m_hit, all.lo, all.lo > 0.0 ? all.m_hit / all.lo : 0.0 );
	}
	if ( !nll_out.empty() ) {
		if ( FILE* f = std::fopen( nll_out.c_str(), "wb" ) ) {
			std::fwrite( nll.data(), sizeof( float ), nll.size(), f );
			std::fclose( f );
		}
	}
	mc.shutdown();
	return 0;
}
