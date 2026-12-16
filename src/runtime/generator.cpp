#include "engine/core/utf8.h"
#include "engine/runtime/generator.h"
#include "engine/runtime/cand_log.h"
#include "engine/runtime/target_spool.h"
#include "engine/core/log.h"
#include "engine/core/platform.h"
#include "engine/runtime/options.h"
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <future>

namespace engine::runtime {

Generator::Generator() = default;

Generator::~Generator() {
	shutdown();
}

bool Generator::init( const engine::server::ServerConfig& config ) {
	config_ = config;
	boot_time_ = std::chrono::steady_clock::now();
	hist_last_ = heat_last_ = boot_time_;
	LOG_INFO( "Generator initializing: model=%s dir=%s\n", config_.model_type.c_str(), config_.model_dir.c_str() );

	if ( !config_.load_weights ) {
		LOG_ERROR( "Generator requires real weights (load_weights=false is no longer supported)\n" );
		return false;
	}
	if ( tokenizer_.load( config_.model_dir.c_str() ) ) {
		chat_template_.load( config_.model_dir.c_str() );
		LOG_INFO( "Tokenizer loaded. Vocab size: %zu\n", tokenizer_.vocab_size() );
	}
	else {
		LOG_ERROR( "Warning: failed to load tokenizer from %s\n", config_.model_dir.c_str() );
	}

	ClusterConfig cc;
	cc.model_type = config_.model_type;
	cc.model_dir = config_.model_dir;
	cc.tp = config_.tp_size;
	cc.speculate = config_.use_speculation;
	if ( config_.use_speculation ) cc.draft_model_dir = config_.draft_model_dir;
	if ( !cluster_.init( cc ) ) {
		LOG_ERROR( "Generator: model cluster init failed\n" );
		return false;
	}
	num_slots_ = MIN( MIN( config_.max_batch_size, MAX_SLOTS ), cluster_.metadata().max_slots );
	num_slots_ = MAX( num_slots_, 1 );
	// Mode B uses m <= num_slots_; speculative verify uses m <= 7 draft rows
	cluster_.warm_graphs( MAX( num_slots_, cluster_.has_speculator() ? ( cluster_.speculator().joint() ? pod::MAX_BATCH : 7 ) : 1 ) );   // joint rounds verify the blocks of several slots at once
	{
		// the warm-up forwards route dummy rows through every expert: drop what they counted
		std::vector<std::vector<uint32_t>> discard;
		int layers = 0, experts = 0;
		if ( runtime::options().expert_stats ) cluster_.expert_heat( discard, layers, experts );
	}
	if ( cluster_.steer_enabled() ) build_penalty_ids();
	LOG_INFO( "Generator ready: %d slots, speculation %s\n", num_slots_, cluster_.has_speculator() ? "on" : "off" );

	if ( !runtime::options().spec_cand_log.empty() ) CandLog::get().open( runtime::options().spec_cand_log );
	if ( !runtime::options().tap_spool.empty() ) TargetSpool::get().enable();
	const size_t cache_budget = static_cast<size_t>( std::max( 0, runtime::options().prefix_cache_gib ) ) << 30;
	if ( cache_budget > 0 && cluster_.snapshot_bytes( 0, cluster_.snapshot_align() ) > 0 ) {
		prefix_cache_ = std::make_unique<PrefixCache>( cluster_, cache_budget );
		LOG_INFO( "Prefix cache: %.0f GiB pinned host budget\n", cache_budget / 1073741824.0 );
		if ( const std::string& dir = runtime::options().prefix_cache_dir; !dir.empty() ) {
			// everything the snapshot bytes depend on: the checkpoint's files, the weight-format options, the KV format, the ranks and the layout sizes
			const auto& opt = runtime::options();
			std::string fp = "volta-engine prefix snapshots v1\nmodel " + std::filesystem::weakly_canonical( config.model_dir ).string() + "\n";
			std::error_code ec;
			std::vector<std::string> files;
			for ( const auto& de : std::filesystem::directory_iterator( config.model_dir, ec ) ) {
				const std::string ext = de.path().extension().string();
				if ( ext == ".safetensors" || ext == ".gguf" || ext == ".json" ) files.push_back( de.path().filename().string() + " " + std::to_string( de.file_size( ec ) ) + " " +
					std::to_string( std::filesystem::last_write_time( de.path(), ec ).time_since_epoch().count() ) );
			}
			std::sort( files.begin(), files.end() );
			for ( const std::string& f : files ) fp += f + "\n";
			fp += "kv_format " + opt.kv_format + ( opt.kv_shard ? "\nkv_shard" : "" ) + "\nnvfp4_experts " + opt.nvfp4_experts + "\nmtp_head_dir " + opt.mtp_head_dir + "\nnvfp4_dense_dir " + opt.nvfp4_dense_dir + "\nnvfp4_dense " + opt.nvfp4_dense +
				"\nranks " + std::to_string( cluster_.tp() ) + "\nalign " + std::to_string( cluster_.snapshot_align() ) + "\nbytes " +
				std::to_string( cluster_.snapshot_bytes( 0, cluster_.snapshot_align() ) ) + " " + std::to_string( cluster_.snapshot_bytes( 0, cluster_.snapshot_align(), true ) ) + "\n";
			prefix_cache_->enable_disk( dir, fp, static_cast<size_t>( std::max( 1, opt.prefix_cache_disk_gib ) ) << 30 );
		}
	}
	else {
		LOG_INFO( "Prefix cache off\n" );
	}

	running_.store( true );
	scheduler_thread_ = std::thread( &Generator::scheduler_loop, this );
	scheduler_id_ = scheduler_thread_.get_id();
	if ( runtime::options().pin_threads ) {
		cpu_set_t cpuset;
		CPU_ZERO( &cpuset );
		CPU_SET( 4, &cpuset );
		pthread_setaffinity_np( scheduler_thread_.native_handle(), sizeof( cpu_set_t ), &cpuset );
	}
	return true;
}

void Generator::shutdown() {
	const bool was_running = running_.exchange( false );
	queue_cv_.notify_all();
	if ( scheduler_thread_.joinable() ) {
		scheduler_thread_.join();
	}
	run_tasks();   // what was queued before the scheduler stopped (nothing is queued once running_ is false)
	prefix_cache_.reset();
	cluster_.shutdown();
	if ( was_running ) {
		LOG_INFO( "Generator shutdown complete.\n" );
	}
}

// Tokens a request is given beyond its prompt when it starts out of a shared KV pool; it takes more as it decodes
static constexpr int kPoolHeadroom = 1024;

bool Generator::submit_request( GenerationRequest req ) {
	if ( !running_.load() ) return false;
	if ( req.prompt_tokens.empty() || static_cast<int>( req.prompt_tokens.size() ) >= cluster_.metadata().max_seq_len ) return false;
	// A prompt the whole pool cannot hold would wait for room forever
	if ( const int pool = cluster_.pool_tokens(); pool > 0 && static_cast<int>( req.prompt_tokens.size() ) + kPoolHeadroom > pool ) return false;
	{
		std::unique_lock<std::mutex> lock( queue_mtx_ );
		req.submit_time = std::chrono::steady_clock::now();
		// lower priority values are admitted first; equal ones keep their order
		auto at = std::find_if( pending_queue_.begin(), pending_queue_.end(), [&]( const GenerationRequest& q ) { return q.priority > req.priority; } );
		pending_queue_.insert( at, std::move( req ) );
	}
	queue_cv_.notify_one();
	std::unique_lock<std::mutex> mlock( metrics_mtx_ );
	total_requests_++;
	return true;
}

void Generator::admit_pending() {
	std::unique_lock<std::mutex> lock( queue_mtx_ );
	for ( int s = 0; s < num_slots_ && !pending_queue_.empty(); ++s ) {
		Slot& slot = slots_[s];
		if ( slot.active ) continue;
		// With a shared KV pool the request starts when the pool has room for its prompt; until a running request frees pages it stays queued
		if ( cluster_.pool_tokens() > 0 && !cluster_.reserve_tokens( s, static_cast<int>( pending_queue_.front().prompt_tokens.size() ) + kPoolHeadroom ) ) break;
		slot = Slot();
		slot.active = true;
		slot.req = std::move( pending_queue_.front() );
		pending_queue_.erase( pending_queue_.begin() );
		slot.all_tokens = slot.req.prompt_tokens;
		if ( !slot.req.images.empty() ) {
			slot.key_tokens = slot.req.prompt_tokens;
			for ( const GenerationRequest::Image& im : slot.req.images ) {
				for ( int i = 0; i < im.count; ++i ) slot.key_tokens[im.start + i] = mm_key_token( im.hash, i, cluster_.metadata().vocab_size );
			}
		}
		slot.sp.temperature = slot.req.temperature;
		slot.sp.top_p = slot.req.top_p;
		slot.sp.top_k = MAX( 1, MIN( slot.req.top_k, kSampleTopK ) );
		slot.sp.seed = slot.req.seed != 0 ? slot.req.seed : ( 0x51ED270B0F5A8C3DULL ^ slot.req.req_id );
		slot.rng.reseed( slot.sp.seed );
		slot.sp.logprobs = slot.req.logprobs < 0 ? -1 : MIN( slot.req.logprobs, kSampleTopK );
		slot.sp.presence_penalty = slot.req.presence_penalty;
		slot.sp.frequency_penalty = slot.req.frequency_penalty;
		slot.sp.repetition_penalty = slot.req.repetition_penalty > 0.0f ? slot.req.repetition_penalty : 1.0f;
		if ( slot.sp.presence_penalty != 0.0f || slot.sp.frequency_penalty != 0.0f || slot.sp.repetition_penalty != 1.0f ) {
			slot.history.init( cluster_.metadata().vocab_size, slot.req.prompt_tokens, slot.sp.repetition_penalty != 1.0f );
			slot.sp.history = &slot.history;
		}
		slot.sp.bias = slot.req.logit_bias.empty() ? nullptr : &slot.req.logit_bias;
		slot.in_reasoning = slot.req.starts_in_reasoning;
		slot.sp.reasoning = slot.in_reasoning;
		slot.loop_mode = slot.req.loop_detect >= 0 ? slot.req.loop_detect : loop_detect_mode();
		if ( slot.loop_mode > 0 ) {
			slot.loop = std::make_unique<LoopDetector>();
			slot.loop->prime( slot.req.prompt_tokens.data(), static_cast<int>( slot.req.prompt_tokens.size() ) );
		}
		if ( cluster_.steer_enabled() ) steer_admit( s );
		if ( prefix_cache_ && !slot.steer_prompt && static_cast<int>( slot.req.prompt_tokens.size() ) >= kPrefixMinTokens )
			slot.pf_hint = static_cast<int>( prefix_cache_->cached_prefix( slot.key_tokens.empty() ? slot.req.prompt_tokens : slot.key_tokens ) );
		slot.metrics.start_time = std::chrono::steady_clock::now();
		slot.metrics.queue_ms = std::chrono::duration<double, std::milli>( slot.metrics.start_time - slot.req.submit_time ).count();
	}
}

int Generator::next_prefill_slot() const {
	const double aging = runtime::options().prefill_aging;
	const auto now = std::chrono::steady_clock::now();
	// smaller first: the tokens left to prefill less the waiting credit (aging < 0: arrival order alone, the tie-break below)
	auto left = [&]( const Slot& sl ) {
		if ( aging < 0.0 ) return 0.0;
		const double waited = std::chrono::duration<double>( now - sl.req.submit_time ).count();
		const int done = sl.pf_started ? sl.pf_pos : MAX( sl.pf_pos, sl.pf_hint );   // a prompt not started yet: what the prefix cache will restore
		return static_cast<double>( sl.req.prompt_tokens.size() ) - done - aging * waited;
	};
	int best = -1;
	double best_left = 0.0;
	for ( int s = 0; s < num_slots_; ++s ) {
		const Slot& sl = slots_[s];
		if ( !sl.active || sl.prefill_done ) continue;
		const double l = left( sl );
		if ( best >= 0 ) {
			const GenerationRequest &a = sl.req, &b = slots_[best].req;
			if ( a.priority != b.priority ? a.priority > b.priority : l != best_left ? l > best_left : a.submit_time != b.submit_time ? a.submit_time > b.submit_time : a.req_id > b.req_id ) continue;
		}
		best = s;
		best_left = l;
	}
	return best;
}

void Generator::run_tasks() {
	std::deque<std::function<void()>> run;
	{
		std::lock_guard<std::mutex> lock( queue_mtx_ );
		run.swap( tasks_ );
	}
	for ( auto& t : run ) t();
}

bool Generator::run_on_scheduler( std::function<void()> fn ) {
	if ( std::this_thread::get_id() == scheduler_id_ ) {
		fn();
		return true;
	}
	auto done = std::make_shared<std::promise<void>>();
	std::future<void> ready = done->get_future();
	{
		std::lock_guard<std::mutex> lock( queue_mtx_ );
		if ( !running_.load() ) return false;
		tasks_.push_back( [fn = std::move( fn ), done]() {
			fn();
			done->set_value();
		} );
	}
	queue_cv_.notify_one();
	ready.wait();
	return true;
}

void Generator::scheduler_loop() {
	while ( running_.load() ) {
		run_tasks();
		admit_pending();
		bool any_active = false;
		for ( int s = 0; s < num_slots_; ++s ) {
			any_active = any_active || slots_[s].active;
		}
		if ( !any_active ) {
			const bool settle = published_active_ || heat_pending_;
			if ( published_active_ ) publish_slots();
			if ( settle ) fold_expert_heat( true );   // the last second of a short request would otherwise wait for the next one
			std::unique_lock<std::mutex> lock( queue_mtx_ );
			queue_cv_.wait_for( lock, std::chrono::milliseconds( 2 ), [&]() {
				return !pending_queue_.empty() || !tasks_.empty() || !running_.load();
			} );
			continue;
		}
		bool want_logprobs = false;
		for ( int s = 0; s < num_slots_; ++s ) want_logprobs = want_logprobs || ( slots_[s].active && slots_[s].sp.logprobs >= 0 );
		cluster_.set_logprobs( want_logprobs );
		poll_waiting();
		step_batch();
		heat_pending_ = true;
		for ( int s = 0; s < num_slots_; ++s ) apply_forced_close( s );
		publish_slots();
		fold_expert_heat();
	}
}

// loop_detect option: off / report / stop -> 0 / 1 / 2
int Generator::loop_detect_mode() {
	const std::string& m = runtime::options().loop_detect;
	return m == "stop" ? 2 : m == "report" ? 1 : 0;
}

bool Generator::emit_token( int s, int tok, const Candidates* row ) {
	Slot& slot = slots_[s];
	if ( slot.sp.logprobs >= 0 && row != nullptr ) slot.pending_logprobs.push_back( token_logprob( *row, tok, slot.sp.logprobs ) );
	probe_collect( s, false );
	slot.all_tokens.push_back( tok );
	if ( slot.sp.history ) slot.history.add( tok, !slot.in_reasoning );
	slot.tokens_generated++;
	tokens_out_.fetch_add( 1, std::memory_order_relaxed );
	{
		// the gap a client sees between bursts of tokens (the tokens of one speculation round arrive together)
		const auto now = std::chrono::steady_clock::now();
		const double gap_ms = std::chrono::duration<double, std::milli>( now - slot.last_emit ).count();
		if ( slot.tokens_generated > 1 && gap_ms > 1.0 ) {
			std::unique_lock<std::mutex> mlock( metrics_mtx_ );
			gap_ring_[gap_n_++ % gap_ring_.size()] = static_cast<float>( gap_ms );
		}
		slot.last_emit = now;
	}

	const bool eos = cluster_.is_eos( tok ) || tok == tokenizer_.eos_id() || tok == tokenizer_.im_end_id();
	FinishReason reason = FinishReason::Stop;
	bool finish = eos;
	if ( eos ) LOG_DEBUG( "[gen] slot %d stops on token %d after %d tokens%s\n", s, tok, slot.tokens_generated, slot.in_reasoning ? " (inside the reasoning)" : "" );
	// The next round writes up to MAX_BATCH positions past current_pos (a draft chain a few more); a full KV pool ends the request like a full context
	if ( !finish && ( slot.tokens_generated >= slot.req.max_tokens || slot.current_pos + pod::MAX_BATCH >= cluster_.metadata().max_seq_len ||
		( cluster_.pool_tokens() > 0 && !cluster_.reserve_tokens( s, slot.current_pos + 2 * pod::MAX_BATCH ) ) ) ) {
		finish = true;
		reason = FinishReason::Length;
	}

	if ( !finish && slot.loop && !slot.loop->detected() && slot.loop->feed( tok ) ) {
		LOG_WARN( "[gen] slot %d (req %llu): the output repeats itself (period %d tokens, found at token %lld)%s\n", s, static_cast<unsigned long long>( slot.req.req_id ),
			slot.loop->period(), static_cast<long long>( slot.loop->detected_at() ), slot.loop_mode == 2 ? ", request stopped" : "" );
		if ( slot.loop_mode == 2 ) {
			finish = true;
			reason = FinishReason::Loop;
		}
	}

	if ( slot.steer_think_open && tok == tokenizer_.think_end_id() ) {
		// the reasoning block ends here: rows from the next position on are answer rows (no more marker penalty)
		slot.steer_think_open = false;
		cluster_.steer_control( s, slot.steer_scope, static_cast<int>( slot.req.prompt_tokens.size() ), static_cast<int>( slot.all_tokens.size() ) );
	}
	if ( slot.in_reasoning && !eos ) {
		if ( tok == slot.req.think_close_id ) {
			slot.in_reasoning = false;
			slot.sp.reasoning = false;
			slot.soft_close = false;
		}
		else if ( slot.soft_close ) {
			// past the budget: close after the token that ends a sentence or a line, or when the wait runs out
			const std::string t = tokenizer_.decode_token_fast( tok );
			size_t e = t.find_last_not_of( " \t" );
			const char last = e == std::string::npos ? 0 : t[e];
			const char before = e == std::string::npos || e == 0 ? slot.prev_char : t[e - 1];
			const bool ends = t.find( '\n' ) != std::string::npos || last == '!' || last == '?' || ( last == '.' && !( before >= '0' && before <= '9' ) );
			if ( ends || ++slot.soft_close_tokens >= runtime::options().thinking_soft_close ) {
				slot.soft_close = false;
				slot.force_close = true;
			}
		}
		else if ( slot.req.reasoning_budget > 0 && ++slot.reasoning_tokens >= slot.req.reasoning_budget ) {
			if ( runtime::options().thinking_soft_close > 0 ) {
				slot.soft_close = true;
				slot.soft_close_tokens = 0;
			}
			else slot.force_close = true;
		}
		if ( slot.in_reasoning ) {
			const std::string t = tokenizer_.decode_token_fast( tok );
			if ( !t.empty() ) slot.prev_char = t.back();
		}
	}
	std::string out;
	if ( !eos ) slot.held_text += tokenizer_.decode_token_fast( tok );
	if ( !slot.req.stop_strings.empty() ) {
		// earliest stop string wins; otherwise hold back a tail that could still grow into one
		size_t hit = std::string::npos;
		for ( const std::string& stop : slot.req.stop_strings ) {
			const size_t p = stop.empty() ? std::string::npos : slot.held_text.find( stop );
			if ( p != std::string::npos && p < hit ) {
				hit = p;
				slot.req.matched_stop = stop;
			}
		}
		if ( hit != std::string::npos ) {
			out = slot.held_text.substr( 0, hit );
			slot.held_text.clear();
			finish = true;
			reason = FinishReason::StopString;
		}
		else {
			size_t hold = 0;
			if ( !finish ) {
				for ( const std::string& stop : slot.req.stop_strings ) {
					const size_t max = std::min( slot.held_text.size(), stop.size() - 1 );
					for ( size_t n = max; n > hold; --n ) {
						if ( slot.held_text.compare( slot.held_text.size() - n, n, stop, 0, n ) == 0 ) {
							hold = n;
							break;
						}
					}
				}
			}
			out = slot.held_text.substr( 0, slot.held_text.size() - hold );
			slot.held_text.erase( 0, out.size() );
		}
	}
	else {
		out = std::move( slot.held_text );
		slot.held_text.clear();
	}
	if ( !finish ) {
		// A token can end inside a multi-byte character: send up to the boundary and keep the rest for the next token
		const size_t cut = engine::core::utf8_incomplete_tail( out );
		if ( cut > 0 ) {
			slot.held_text.insert( 0, out, out.size() - cut, cut );
			out.erase( out.size() - cut );
		}
	}
	if ( finish ) {
		out += slot.held_text;
		slot.held_text.clear();
	}
	if ( ( !out.empty() || finish ) && !slot.pending_logprobs.empty() ) {
		if ( slot.req.on_logprobs ) slot.req.on_logprobs( slot.pending_logprobs );
		slot.pending_logprobs.clear();
	}
	if ( slot.round_batch ) {
		// a round's text goes out in one call (emit_round), and before the finish
		slot.round_text += out;
		out.clear();
		if ( finish ) out.swap( slot.round_text );
	}
	if ( !out.empty() && slot.req.on_text && !slot.req.on_text( out ) ) {
		finish = true;
		reason = FinishReason::Cancelled;
	}
	if ( finish ) {
		slot.round_batch = false;
		finish_slot( s, reason );
	}
	return finish;
}

bool Generator::emit_round( int s, const int* toks, int n, const Candidates* rows ) {
	Slot& slot = slots_[s];
	// logprobs follow their text delta by delta: those requests keep a call a token
	slot.round_batch = n > 1 && slot.sp.logprobs < 0;
	for ( int i = 0; i < n; ++i ) {
		if ( emit_token( s, toks[i], rows != nullptr ? &rows[i] : nullptr ) ) return true;
	}
	if ( !slot.round_batch ) return false;
	slot.round_batch = false;
	std::string out;
	out.swap( slot.round_text );
	if ( !out.empty() && slot.req.on_text && !slot.req.on_text( out ) ) {
		finish_slot( s, FinishReason::Cancelled );
		return true;
	}
	return false;
}

void Generator::probe_collect( int s, bool final ) {
	Slot& slot = slots_[s];
	if ( slot.metrics.probes.empty() ) return;
	const int prompt_len = static_cast<int>( slot.req.prompt_tokens.size() );
	// rows forwarded so far whose input is an emitted token (a speculation round may forward drafts past a max_tokens cut)
	const int end = std::min( slot.current_pos, prompt_len + slot.tokens_generated );
	int from = slot.probe_read < 0 ? prompt_len - 1 : slot.probe_read;
	if ( from >= end || ( !final && end - from < 256 ) ) return;
	const int np = static_cast<int>( slot.metrics.probes.size() );
	std::vector<float> buf;
	while ( from < end ) {
		const int count = std::min( end - from, engine::modules::kProbeRing / 2 );
		buf.resize( static_cast<size_t>( engine::modules::kProbes ) * count );
		if ( !cluster_.probe_read( s, from, count, buf.data() ) ) return;
		for ( int p = 0; p < np; ++p ) {
			ProbeSummary& ps = slot.metrics.probes[p];
			for ( int i = 0; i < count; ++i ) {
				const float v = buf[static_cast<size_t>( p ) * count + i];
				if ( from + i == prompt_len - 1 ) { ps.prompt = v; continue; }
				ps.max = ps.n == 0 ? v : std::max( ps.max, v );
				ps.last = v;
				slot.probe_sum[p] += v;
				slot.probe_above[p] += v > 0.5f ? 1 : 0;
				++ps.n;
			}
			if ( ps.n > 0 ) {
				ps.mean = static_cast<float>( slot.probe_sum[p] / ps.n );
				ps.above = static_cast<float>( slot.probe_above[p] ) / ps.n;
			}
		}
		from += count;
	}
	slot.probe_read = end;
}

void Generator::poll_waiting() {
	constexpr auto kEvery = std::chrono::seconds( 2 );
	const auto now = std::chrono::steady_clock::now();
	auto due = [&]( GenerationRequest& r ) {
		if ( !r.on_wait || now - r.last_wait < kEvery ) return false;
		r.last_wait = now;
		return true;
	};
	for ( int s = 0; s < num_slots_; ++s ) {
		Slot& slot = slots_[s];
		if ( !slot.active || slot.prefill_done || !due( slot.req ) || slot.req.on_wait() ) continue;
		LOG_INFO( "[req %llu] client gone during the prefill (%d of %zu prompt tokens): cancelled\n", static_cast<unsigned long long>( slot.req.req_id ), slot.pf_pos, slot.req.prompt_tokens.size() );
		finish_slot( s, FinishReason::Cancelled );
	}
	std::vector<GenerationRequest> gone;
	{
		std::unique_lock<std::mutex> lock( queue_mtx_ );
		for ( size_t i = 0; i < pending_queue_.size(); ) {
			if ( due( pending_queue_[i] ) && !pending_queue_[i].on_wait() ) {
				gone.push_back( std::move( pending_queue_[i] ) );
				pending_queue_.erase( pending_queue_.begin() + static_cast<long>( i ) );
			}
			else ++i;
		}
	}
	for ( GenerationRequest& r : gone ) {
		LOG_INFO( "[req %llu] client gone while queued: cancelled\n", static_cast<unsigned long long>( r.req_id ) );
		if ( r.on_finish ) r.on_finish( FinishReason::Cancelled, std::string(), SlotMetrics() );
	}
}

void Generator::finish_slot( int s, FinishReason reason ) {
	Slot& slot = slots_[s];
	probe_collect( s, true );
	auto now = std::chrono::steady_clock::now();
	double decode_s = std::chrono::duration<double>( now - slot.metrics.first_token_time ).count();
	slot.metrics.generated_tokens = slot.tokens_generated;
	slot.metrics.decode_tok_s = ( decode_s > 0.0 && slot.tokens_generated > 1 ) ? static_cast<float>( ( slot.tokens_generated - 1 ) / decode_s ) : 0.0f;
	// Tap spool: int32 0x7A950002, request id, prompt tokens, n tokens, first position, count W; then the tokens [first, n) (int32), then the taps of
	// positions [first, first + W) (W x 5 x hidden FP16; only drafters of 5 taps are spooled), then int32 R and R rows of the target's top-16 at the positions speculation emitted
	// (int32 pos, int32 n, float logits[16], int32 ids[16]; logits unscaled, sorted descending). The last token is not forwarded yet, so taps exist up to n - 2
	if ( const std::string& spool = runtime::options().tap_spool; !spool.empty() && cluster_.has_speculator() ) {
		const std::vector<TargetSpool::Row> rows = TargetSpool::get().take( s );
		static std::FILE* f = std::fopen( spool.c_str(), "ab" );
		const int n = static_cast<int>( slot.all_tokens.size() );
		const int W = std::max( 0, std::min( std::min( runtime::options().tap_spool_window, n - 1 ), 2048 ) );
		const int first = n - 1 - W;
		const int taps_n = cluster_.model( 0 ).draft_hooks().taps_n;
		if ( taps_n != 5 ) {
			static bool warned = false;
			if ( !warned ) LOG_WARN( "tap_spool: the record layout holds 5 taps per position, this target publishes %d; nothing spooled\n", taps_n );
			warned = true;
		}
		if ( f && W > 0 && slot.prefill_done && taps_n == 5 ) {
			std::vector<backend::half_t> taps( static_cast<size_t>( W ) * taps_n * cluster_.metadata().hidden_size );
			if ( cluster_.read_taps( s, first, W, taps.data() ) ) {
				const int32_t head[6] = { static_cast<int32_t>( 0x7A950002 ), static_cast<int32_t>( slot.req.req_id ), static_cast<int32_t>( slot.req.prompt_tokens.size() ), n, first, W };
				std::fwrite( head, sizeof( int32_t ), 6, f );
				std::fwrite( slot.all_tokens.data() + first, sizeof( int ), static_cast<size_t>( n - first ), f );
				std::fwrite( taps.data(), sizeof( backend::half_t ), taps.size(), f );
				std::vector<int32_t> tr;
				for ( const TargetSpool::Row& r : rows ) {
					if ( r.pos < first || r.pos >= n ) continue;
					tr.push_back( r.pos );
					tr.push_back( r.c.n );
					for ( int k = 0; k < kSampleTopK; ++k ) { int32_t v; std::memcpy( &v, &r.c.logits[k], 4 ); tr.push_back( v ); }
					for ( int k = 0; k < kSampleTopK; ++k ) tr.push_back( r.c.ids[k] );
				}
				const int32_t R = static_cast<int32_t>( tr.size() / ( 2 + 2 * kSampleTopK ) );
				std::fwrite( &R, sizeof( int32_t ), 1, f );
				std::fwrite( tr.data(), sizeof( int32_t ), tr.size(), f );
				std::fflush( f );
			}
		}
	}
	if ( const std::string& dump = runtime::options().dump_requests; !dump.empty() ) {
		// next to the request's body and prompt: int32 prompt tokens, int32 n, then the n token ids (prompt and generated)
		if ( FILE* f = std::fopen( ( dump + "/req_" + std::to_string( slot.req.req_id ) + ".tokens" ).c_str(), "wb" ) ) {
			const int32_t head[2] = { static_cast<int32_t>( slot.req.prompt_tokens.size() ), static_cast<int32_t>( slot.all_tokens.size() ) };
			std::fwrite( head, sizeof( int32_t ), 2, f );
			std::fwrite( slot.all_tokens.data(), sizeof( int ), slot.all_tokens.size(), f );
			std::fclose( f );
		}
	}
	// The reply: an agent's next request re-renders it (reasoning, text and tool calls) after the turn boundary, so a snapshot of everything the slot
	// has read lets that request resume after the reply instead of reading it again. Keyed by exactly the tokens fed (the last sampled token is
	// fed or not, depending on the round that ended the request); a next prompt that renders the reply differently simply does not match
	if ( prefix_cache_ && runtime::options().prefix_cache_reply && reason != FinishReason::Cancelled && slot.prefill_done && !slot.steer_prompt &&
		slot.steer_scope == 0 && slot.key_tokens.empty() && slot.req.images.empty() ) {
		const int fed = std::min( slot.current_pos, static_cast<int>( slot.all_tokens.size() ) );
		if ( fed > static_cast<int>( slot.req.prompt_tokens.size() ) && fed >= kPrefixMinTokens && fed % cluster_.snapshot_align() == 0 ) {
			const std::vector<int> key( slot.all_tokens.begin(), slot.all_tokens.begin() + fed );
			// the parent is looked up again: the prompt's own nodes may have been evicted while the reply was decoding. A node of exactly this
			// prefix that lost its state gets it back
			PrefixCache::Entry* same = prefix_cache_->exact( key );
			PrefixCache::Entry* parent = same ? same->parent : prefix_cache_->deepest( key );
			const int parent_tokens = parent ? static_cast<int>( parent->tokens.size() ) : 0;
			if ( !same || same->snap.rows_only ) {
				const auto t_store = std::chrono::steady_clock::now();
				ModelCluster::SeqSnapshot snap;
				if ( cluster_.save_snapshot( s, parent_tokens, fed, &snap, true ) ) {
					if ( same ) prefix_cache_->refill( same, snap );
					else prefix_cache_->insert( parent, key, snap, false );
				}
				LOG_DEBUG( "[gen] slot %d: reply snapshot at %d stored in %.0f ms\n", s, fed,
					std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_store ).count() );
			}
		}
	}
	if ( CandLog::get().on() ) {
		const int32_t head[3] = { static_cast<int32_t>( 0xC0DE0002 ), s, static_cast<int32_t>( slot.all_tokens.size() ) };
		CandLog::get().write( head, sizeof( head ) );
		CandLog::get().write( slot.all_tokens.data(), slot.all_tokens.size() * sizeof( int ) );
		CandLog::get().flush();
	}
	if ( slot.req.on_finish ) {
		slot.req.on_finish( reason, slot.req.matched_stop, slot.metrics );
	}
	{
		std::unique_lock<std::mutex> mlock( metrics_mtx_ );
		sum_ttft_ms_ += std::chrono::duration<double, std::milli>( slot.metrics.first_token_time - slot.metrics.start_time ).count();
		sum_prefill_tok_s_ += slot.metrics.prefill_tok_s;
		sum_decode_tok_s_ += slot.metrics.decode_tok_s;
		completed_requests_++;
		const double ttft = std::chrono::duration<double, std::milli>( slot.metrics.first_token_time - slot.metrics.start_time ).count();
		finished_[static_cast<int>( reason )]++;
		prompt_tokens_total_ += static_cast<uint64_t>( slot.metrics.prompt_tokens );
		cached_tokens_total_ += static_cast<uint64_t>( slot.metrics.cached_tokens );
		ttft_ring_[ttft_n_++ % ttft_ring_.size()] = static_cast<float>( ttft );
		RequestRecord rec;
		rec.req_id = slot.req.req_id;
		rec.end_s = std::chrono::duration<double>( now - boot_time_ ).count();
		rec.prompt_tokens = slot.metrics.prompt_tokens;
		rec.cached_tokens = slot.metrics.cached_tokens;
		rec.generated = slot.tokens_generated;
		rec.ttft_ms = ttft;
		rec.queue_ms = slot.metrics.queue_ms;
		rec.restore_ms = slot.metrics.restore_ms;
		rec.prefill_ms = slot.metrics.prefill_ms;
		rec.store_ms = slot.metrics.store_ms;
		const char* why = reason == FinishReason::Stop ? "stop" : reason == FinishReason::Length ? "length" : reason == FinishReason::StopString ? "stop string" : reason == FinishReason::Loop ? "loop" : "cancelled";
		if ( slot.prefill_done ) {
			char probe[48] = "";
			if ( slot.metrics.probe_ms > 0.0 ) std::snprintf( probe, sizeof( probe ), " + steering probe %.2f", slot.metrics.probe_ms / 1000.0 );
			LOG_INFO( "[req %llu] slot %d %s: %d tokens in %.1f s (%.0f tok/s) | first token after %.1f s = restore %.2f + prefill %.2f + checkpoints %.2f%s + other slots %.2f\n",
				static_cast<unsigned long long>( rec.req_id ), s, why, slot.tokens_generated, std::chrono::duration<double>( now - slot.metrics.first_token_time ).count(),
				slot.metrics.decode_tok_s, ttft / 1000.0, rec.restore_ms / 1000.0, rec.prefill_ms / 1000.0, rec.store_ms / 1000.0, probe,
				( ttft - rec.restore_ms - rec.prefill_ms - rec.store_ms - slot.metrics.probe_ms ) / 1000.0 );
		}
		else {
			LOG_INFO( "[req %llu] slot %d %s before the first token (%.1f s after admission)\n", static_cast<unsigned long long>( rec.req_id ), s, why,
				std::chrono::duration<double>( now - slot.metrics.start_time ).count() );
		}
		rec.total_ms = std::chrono::duration<double, std::milli>( now - slot.metrics.start_time ).count();
		rec.decode_tok_s = slot.metrics.decode_tok_s;
		rec.reason = reason;
		recent_.push_back( rec );
		while ( recent_.size() > 40 ) recent_.pop_front();
	}
	slot.active = false;
	cluster_.release_tokens( s );
	if ( !slot.req.images.empty() ) cluster_.set_slot_mm( s, MmLayout() );
	slot.key_tokens.clear();
	slot.req.images.clear();
}

void Generator::prefetch_image( const GenerationRequest::Image& im ) {
	if ( cluster_.host_vision() && !im.audio ) image_embeddings( im );   // audio encodes on the device, from the scheduler thread
}

std::shared_ptr<const std::vector<backend::half_t>> Generator::image_embeddings( const GenerationRequest::Image& im ) {
	std::lock_guard<std::mutex> lock( image_mtx_ );
	auto it = image_cache_.find( im.hash );
	if ( it != image_cache_.end() ) {
		image_cache_lru_.remove( im.hash );
		image_cache_lru_.push_front( im.hash );
		return it->second;
	}
	if ( !im.prepared && !im.audio ) return nullptr;
	auto out = std::make_shared<std::vector<backend::half_t>>();
	const auto t0 = std::chrono::steady_clock::now();
	if ( im.audio ) {
		if ( !cluster_.encode_audio( *im.audio, out.get() ) ) return nullptr;
		LOG_INFO( "[audio] encoded %d frames -> %d tokens in %.0f ms\n", im.audio->frames, im.count,
			std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count() );
	}
	else {
		if ( !cluster_.encode_image( *im.prepared, out.get() ) ) return nullptr;
		LOG_INFO( "[vision] encoded %dx%d patches -> %d tokens in %.0f ms\n", im.prepared->grid_h, im.prepared->grid_w, im.count,
			std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count() );
	}
	constexpr size_t kCacheBytes = 1024ULL << 20;
	image_cache_bytes_ += out->size() * sizeof( backend::half_t );
	image_cache_[im.hash] = out;
	image_cache_lru_.push_front( im.hash );
	while ( image_cache_bytes_ > kCacheBytes && image_cache_lru_.size() > 1 ) {
		const uint64_t victim = image_cache_lru_.back();
		image_cache_lru_.pop_back();
		image_cache_bytes_ -= image_cache_[victim]->size() * sizeof( backend::half_t );
		image_cache_.erase( victim );
	}
	return out;
}

bool Generator::prefill_slot( int s, int budget ) {
	Slot& slot = slots_[s];
	heat_pending_ = true;
	const std::vector<int>& prompt = slot.req.prompt_tokens;
	const int n = static_cast<int>( prompt.size() );
	if ( !slot.pf_started ) {
		slot.pf_started = true;
		// steer_probe: the probe runs from the real prefill's state a row or two short of the prompt's end when that state can be saved and loaded
		// back (an unedited prompt without images, long enough to be cached), so the prompt is read once; else it runs first and reads the prompt
		// itself
		slot.pf_probe_at = -1;
		if ( slot.req.steer_probe && cluster_.steer_enabled() && !slot.pf_probe_done ) {
			const int align = cluster_.snapshot_align();
			const int at = ( n - 1 ) / align * align;
			if ( !slot.steer_prompt && slot.req.images.empty() && n >= kPrefixMinTokens && at > 0 && cluster_.snapshot_bytes( 0, align ) > 0 ) slot.pf_probe_at = at;
			else {
				const auto t_probe = std::chrono::steady_clock::now();
				probe_slot( s );
				slot.pf_probe_done = true;
				slot.metrics.probe_ms += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_probe ).count();
			}
		}
		// Prefix-cache keys: image placeholders are keyed by the image content, so the same prompt with another picture never matches
		const std::vector<int>& key_prompt = slot.key_tokens.empty() ? prompt : slot.key_tokens;
		// Resume from the deepest cached prefix of the prompt, else start cold (which also hands the drafter to this slot)
		int pos = 0;
		if ( prefix_cache_ && !slot.steer_prompt && n >= kPrefixMinTokens ) {
			if ( PrefixCache::Entry* hit = prefix_cache_->find( key_prompt ) ) {
				const auto t_restore = std::chrono::steady_clock::now();
				const bool restored = prefix_cache_->restore( s, hit );
				slot.metrics.restore_ms += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_restore ).count();
				if ( restored ) pos = static_cast<int>( hit->tokens.size() );
			}
		}
		slot.pf_resumed = pos;
		if ( !slot.pf_restarted ) {
			LOG_INFO( "[req %llu] slot %d: %d prompt tokens, %d from the prefix cache, waited %.1f s for the slot\n", static_cast<unsigned long long>( slot.req.req_id ), s, n, pos,
				slot.metrics.queue_ms / 1000.0 );
			if ( slot.req.on_admit ) slot.req.on_admit( pos );
		}
		else LOG_INFO( "[req %llu] slot %d: the prompt read again after the probe, %d tokens from the prefix cache\n", static_cast<unsigned long long>( slot.req.req_id ), s, pos );
		if ( pos == 0 ) cluster_.reset_slot( s );
		// option keep: the prompt routes on every expert and its rows add to the counts (zeroed by the reset; a prefix-cache hit restored the
		// counts of the rows it covers with them)
		if ( cluster_.keep_enabled() ) cluster_.keep_clear( s, false );
		if ( !slot.req.images.empty() ) {
			MmLayout layout;
			for ( const GenerationRequest::Image& im : slot.req.images ) {
				MmImage mi;
				mi.start = im.start;
				mi.count = im.count;
				mi.grid_h = im.grid_h;
				mi.grid_w = im.grid_w;
				mi.hash = im.hash;
				mi.bidir = !im.audio;
				// Rows before the resume point are already in the restored KV; only images that reach past it need embeddings
				if ( im.start + im.count > pos ) {
					mi.embeds = image_embeddings( im );
					if ( !mi.embeds ) {
						LOG_ERROR( "[vision] slot %d: image encoding failed; finishing the request\n", s );
						slot.metrics.prompt_tokens = n;
						slot.metrics.first_token_time = std::chrono::steady_clock::now();
						finish_slot( s, FinishReason::Cancelled );
						return true;
					}
				}
				layout.images.push_back( std::move( mi ) );
			}
			cluster_.set_slot_mm( s, std::move( layout ) );
		}
		// Checkpoints on the way through: the requested ones (end of the system prompt, turn boundary) plus one every
		// prefix_interval tokens of a long prompt. Each stores only the KV rows since the previous one.
		slot.pf_cps.clear();
		if ( prefix_cache_ && !slot.steer_prompt && n >= kPrefixMinTokens ) {
			slot.pf_cps = slot.req.checkpoint_at;
			const int align = cluster_.snapshot_align();
			for ( auto& cp : slot.pf_cps ) cp.pos -= cp.pos % align;
			const int interval = runtime::options().prefix_interval;
			for ( int p = interval; interval > 0 && p < n - kPrefixMinTokens; p += interval ) slot.pf_cps.push_back( { p, false, cluster_.has_speculator() && cluster_.speculator().cheap_snapshot_taps() } );
			// the prompt parts from a cached chain below a node that lost its state: the prefill stores it there again (a resume point at the fork)
			if ( PrefixCache::Entry* d = prefix_cache_->deepest( key_prompt ); d && d->snap.rows_only && static_cast<int>( d->tokens.size() ) > pos )
				slot.pf_cps.push_back( { static_cast<int>( d->tokens.size() ), false, true } );
			std::sort( slot.pf_cps.begin(), slot.pf_cps.end(), []( const GenerationRequest::Checkpoint& a, const GenerationRequest::Checkpoint& b ) { return a.pos < b.pos || ( a.pos == b.pos && a.pinned > b.pinned ); } );
		}
		if ( prefix_cache_ && !slot.pf_cps.empty() ) {
			std::vector<ModelCluster::SnapshotPlan> plan;
			int from = pos;
			for ( const auto& c : slot.pf_cps ) {
				if ( c.pos <= from || c.pos >= n ) continue;
				plan.push_back( { from, c.pos, c.taps } );
				from = c.pos;
			}
			cluster_.prewarm_snapshots( plan );
		}
		slot.pf_cp_next = 0;
		slot.pf_last_cp = -1;
		slot.pf_chain_ok = true;
		slot.pf_pos = pos;
	}

	int pos = slot.pf_pos;
	int fed = 0;
	for ( ;; ) {
		// The next stop: a checkpoint to store, else the end of the prompt
		int end = n;
		bool is_cp = false;
		const GenerationRequest::Checkpoint* cp = nullptr;
		while ( slot.pf_cp_next < slot.pf_cps.size() ) {
			const GenerationRequest::Checkpoint& c = slot.pf_cps[slot.pf_cp_next];
			if ( c.pos <= pos || c.pos >= n || c.pos == slot.pf_last_cp || !slot.pf_chain_ok ) {
				++slot.pf_cp_next;
				continue;
			}
			// a checkpoint inside an image (bidirectional images) moves to its edge: a forward holds whole images
			end = MIN( cluster_.span_safe_end( s, pos, c.pos ), n );
			is_cp = true;
			cp = &c;
			break;
		}
		// steer_probe from the prefill's state: the prefill stops at the probe's row, the probe runs from there and the slot goes back to that row
		if ( slot.pf_probe_at >= 0 && !slot.pf_probe_done ) {
			if ( pos >= slot.pf_probe_at ) {
				slot.pf_probe_done = true;
				const auto t_probe = std::chrono::steady_clock::now();
				// the state at pos with the last rows of KV and taps (the drafter re-reads its last 128 from the taps after a load)
				const int align = cluster_.snapshot_align();
				ModelCluster::SeqSnapshot back;
				const bool saved = cluster_.save_snapshot( s, std::max( 0, ( pos - 256 ) / align * align ), pos, &back, cluster_.has_speculator() );
				probe_slot( s, pos );
				const bool resumed = saved && cluster_.load_snapshot( s, back, false );
				if ( saved ) cluster_.free_snapshot( &back );
				slot.metrics.probe_ms += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_probe ).count();
				if ( !resumed || slot.steer_prompt ) {
					// the gate fired with clamps on the prompt (its unedited rows are not what the request reads now), or the slot could not go
					// back: the prefill starts over, without the probe
					if ( !resumed ) LOG_WARN( "[steer] slot %d: the state at %d could not be %s; the prompt is read again\n", s, pos, saved ? "loaded" : "saved" );
					slot.pf_started = false;
					slot.pf_restarted = true;
					return false;
				}
				continue;
			}
			if ( slot.pf_probe_at < end ) {
				end = slot.pf_probe_at;
				is_cp = false;
				cp = nullptr;
			}
		}
		int seg_end = end;
		if ( budget > 0 ) seg_end = MIN( end, cluster_.span_safe_end( s, pos, pos + MAX( 1, budget - fed ) ) );
		if ( seg_end >= n ) {
			Candidates first_cands, first_raw;
			const auto t_pf = std::chrono::steady_clock::now();
			int first = cluster_.prefill( prompt.data() + pos, n - pos, s, 0, slot.sp.host() ? &first_cands : nullptr, pos );
			slot.metrics.prefill_ms += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_pf ).count();
			tokens_prefilled_.fetch_add( static_cast<uint64_t>( n - pos ), std::memory_order_relaxed );
			note_prefill( t_pf, n - pos );
			if ( slot.sp.host() ) {
				first_raw = first_cands;
				penalize( first_cands, slot.sp, nullptr, 0 );
				first = sample_token( first_cands, slot.sp, slot.rng );
			}
			slot.current_pos = n;
			slot.prefill_done = true;
			if ( cluster_.keep_enabled() ) cluster_.keep_select( s );   // option keep: decode in the set the prompt predicts (with the tier: resident first)
			slot.metrics.first_token_time = std::chrono::steady_clock::now();
			const double ttft_ms = std::chrono::duration<double, std::milli>( slot.metrics.first_token_time - slot.metrics.start_time ).count();
			slot.metrics.prompt_tokens = n;
			slot.metrics.cached_tokens = slot.pf_resumed;
			slot.metrics.prefill_tok_s = ( ttft_ms > 0.0 ) ? static_cast<float>( n / ( ttft_ms / 1000.0 ) ) : 0.0f;
			slot.last_token = first;
			emit_token( s, first, slot.sp.logprobs >= 0 ? &first_raw : nullptr );
			return true;
		}
		const auto t_pf = std::chrono::steady_clock::now();
		cluster_.prefill( prompt.data() + pos, seg_end - pos, s, 0, nullptr, pos );
		slot.metrics.prefill_ms += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_pf ).count();
		tokens_prefilled_.fetch_add( static_cast<uint64_t>( seg_end - pos ), std::memory_order_relaxed );
		note_prefill( t_pf, seg_end - pos );
		fed += seg_end - pos;
		pos = seg_end;
		if ( is_cp && seg_end == end ) {
			slot.pf_last_cp = end;
			++slot.pf_cp_next;
			const auto t_cp = std::chrono::steady_clock::now();
			slot.pf_chain_ok = store_prefix( s, pos, cp->pinned, cp->taps ) != nullptr;
			const double cp_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_cp ).count();
			slot.metrics.store_ms += cp_ms;
			LOG_DEBUG( "[gen] slot %d checkpoint at %d stored in %.0f ms\n", s, pos, cp_ms );
		}
		slot.pf_pos = pos;
		if ( budget > 0 && fed >= budget ) return false;
	}
}

// Snapshots slot s's prompt up to `tokens` as a child of `parent` (KV rows since the parent only). Returns the cache node for
// that prefix, an existing one if present, or nullptr if it could not be stored.
PrefixCache::Entry* Generator::store_prefix( int s, int tokens, bool pinned, bool with_taps ) {
	const std::vector<int>& full = slots_[s].key_tokens.empty() ? slots_[s].req.prompt_tokens : slots_[s].key_tokens;
	const std::vector<int> key( full.begin(), full.begin() + tokens );
	// the parent is looked up by its tokens: another slot's store may have evicted the node this prefill resumed from or stored last
	// (a prefill spans scheduler iterations), and a node with no state further down the prompt holds rows this one need not repeat
	PrefixCache::Entry* parent = prefix_cache_->deepest( key );
	if ( PrefixCache::Entry* e = prefix_cache_->exact( key ) ) {
		// a node that lost its state (its descendants restore through its KV rows) is a resume point again once the prefill passes it
		ModelCluster::SeqSnapshot snap;
		if ( e->snap.rows_only && cluster_.save_snapshot( s, e->parent ? static_cast<int>( e->parent->tokens.size() ) : 0, tokens, &snap, with_taps ) ) prefix_cache_->refill( e, snap );
		return e;
	}
	ModelCluster::SeqSnapshot snap;
	if ( !cluster_.save_snapshot( s, parent ? static_cast<int>( parent->tokens.size() ) : 0, tokens, &snap, with_taps ) ) return nullptr;
	return prefix_cache_->insert( parent, key, snap, pinned );
}

// The reasoning budget ran out: feed the closing tokens as if the model had written them (anchor first, then all but the
// last close token as a short prefill), emit them, and let the model continue with the answer.
// The words of think_penalty as token ids: the first token of each spelling (as is, space-prefixed, after a newline; capitalised and lower case).
// The list is the option's (a comma list or a file of one word per line) or Wait, Hmm, Alternatively, But.
void Generator::build_penalty_ids() {
	std::vector<std::string> words;
	const std::string& spec = runtime::options().think_penalty_words;
	auto split = [&]( const std::string& text, char sep ) {
		size_t i = 0;
		while ( i <= text.size() ) {
			size_t j = text.find( sep, i );
			if ( j == std::string::npos ) j = text.size();
			std::string w = text.substr( i, j - i );
			while ( !w.empty() && ( w.back() == '\r' || w.back() == ' ' ) ) w.pop_back();
			if ( !w.empty() ) words.push_back( w );
			i = j + 1;
		}
	};
	if ( spec.empty() ) words = { "Wait", "Hmm", "Alternatively", "But" };
	else if ( FILE* f = std::fopen( spec.c_str(), "rb" ) ) {
		std::string text;
		char buf[4096];
		size_t n;
		while ( ( n = std::fread( buf, 1, sizeof( buf ), f ) ) > 0 ) text.append( buf, n );
		std::fclose( f );
		split( text, '\n' );
	}
	else split( spec, ',' );
	std::vector<std::string> spellings;
	for ( const std::string& w : words ) {
		std::string lower = w, upper = w;
		for ( char& c : lower ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
		if ( !upper.empty() ) upper[0] = static_cast<char>( std::toupper( static_cast<unsigned char>( upper[0] ) ) );
		for ( const std::string& v : { w, lower, upper } ) {
			for ( const char* prefix : { "", " ", "\n" } ) spellings.push_back( prefix + v );
		}
	}
	penalty_ids_.clear();
	std::string shown;
	for ( const std::string& sp : spellings ) {
		const std::vector<int> ids = tokenizer_.encode_plain( sp );
		if ( ids.empty() || ids[0] < 0 || ids[0] >= cluster_.metadata().vocab_size ) continue;
		// only a token that is a word piece of its own: "\nWait" starts with the bare newline token and "hmm" with "h", which would be penalised everywhere
		int letters = 0;
		for ( unsigned char c : tokenizer_.decode_token( ids[0] ) ) letters += std::isalpha( c ) ? 1 : 0;
		if ( letters < 3 ) continue;
		if ( std::find( penalty_ids_.begin(), penalty_ids_.end(), ids[0] ) != penalty_ids_.end() ) continue;
		penalty_ids_.push_back( ids[0] );
		shown += " [" + tokenizer_.decode_token( ids[0] ) + "]";
	}
	if ( penalty_ids_.size() > static_cast<size_t>( engine::modules::kSteerPenaltyIds ) ) penalty_ids_.resize( engine::modules::kSteerPenaltyIds );
	LOG_INFO( "[steer] think_penalty tokens (%zu):%s\n", penalty_ids_.size(), shown.c_str() );
}

// A control-vector file by request name: "file" is the steer_file option, anything else a name in steer_dir. Loaded once and checked against the model.
const SteerFile* Generator::steer_file( const std::string& vector, std::string* err ) {
	std::unique_lock<std::mutex> lock( steer_mtx_ );
	auto it = steer_files_.find( vector );
	if ( it != steer_files_.end() ) return &it->second;
	std::string path;
	if ( vector == "file" ) path = runtime::options().steer_file;
	else if ( vector.find( '/' ) != std::string::npos || vector.find( ".." ) != std::string::npos || vector[0] == '.' ) { *err = "steer_vector must be a plain name"; return nullptr; }
	else if ( runtime::options().steer_dir.empty() ) { *err = "the server has no steer_dir"; return nullptr; }
	else path = runtime::options().steer_dir + "/" + vector + ".steer";
	if ( path.empty() ) { *err = "the server has no steer_file"; return nullptr; }
	SteerFile f;
	if ( !load_steer_file( path, &f, err ) ) return nullptr;
	int first = 0, count = 0;
	cluster_.steer_range( &first, &count );
	if ( f.hidden != cluster_.metadata().hidden_size ) { *err = path + ": built for hidden size " + std::to_string( f.hidden ); return nullptr; }
	std::vector<int> per_layer( cluster_.metadata().num_layers, 0 );
	for ( const auto& e : f.entries ) {
		if ( e.kind == engine::modules::STEER_ROUTE ) {
			// a router bias may sit on any MoE layer, outside the steered range
			if ( cluster_.steer_route_experts() <= 0 ) { *err = path + ": router entries, but this model has no router steering"; return nullptr; }
			if ( e.layer < 0 || e.layer >= cluster_.metadata().num_layers || e.expert < 0 || e.expert >= cluster_.steer_route_experts() ) { *err = path + ": router entry out of range (layer " + std::to_string( e.layer ) + ", expert " + std::to_string( e.expert ) + ")"; return nullptr; }
			continue;
		}
		if ( e.layer < first || e.layer >= first + count ) { *err = path + ": layer " + std::to_string( e.layer ) + " is outside the steered layers " + std::to_string( first ) + "-" + std::to_string( first + count - 1 ) + " (steer_layers)"; return nullptr; }
		if ( ( e.kind != engine::modules::STEER_ADD && e.kind != engine::modules::STEER_CLAMP && e.kind != engine::modules::STEER_CLAMP_KEEP && e.kind != engine::modules::STEER_PROBE ) ||
			++per_layer[e.layer] > engine::modules::kSteerEntries ) { *err = path + ": bad entry on layer " + std::to_string( e.layer ); return nullptr; }
	}
	return &steer_files_.emplace( vector, std::move( f ) ).first->second;
}

bool Generator::check_steer( const std::string& vector, const std::string& scope, std::string* err ) {
	if ( !cluster_.steer_enabled() ) { if ( vector.empty() && scope.empty() ) return true; *err = "steering is off (steer option)"; return false; }
	int bits = 0;
	if ( !scope.empty() && !parse_steer_scope( scope, &bits ) ) { *err = "steer_scope: use prompt, think, answer, generated or all"; return false; }
	if ( vector.empty() || vector == "none" ) return true;
	return steer_file( vector, err ) != nullptr;
}

// The probes of a request: its own list, else the probe option's
std::vector<std::string> Generator::probe_names( const std::vector<std::string>& requested ) const {
	if ( !requested.empty() ) return requested;
	std::vector<std::string> out;
	const std::string& spec = runtime::options().probe;
	for ( size_t p = 0; p < spec.size(); ) {
		const size_t q = std::min( spec.find( ',', p ), spec.size() );
		if ( q > p ) out.push_back( spec.substr( p, q - p ) );
		p = q + 1;
	}
	return out;
}

bool Generator::check_probes( const std::vector<std::string>& names, std::string* err ) {
	const std::vector<std::string> list = probe_names( names );
	if ( list.empty() ) return true;
	if ( !cluster_.steer_enabled() ) { *err = "probes need the steer option"; return false; }
	if ( list.size() > static_cast<size_t>( engine::modules::kProbes ) ) { *err = "at most " + std::to_string( engine::modules::kProbes ) + " probes"; return false; }
	for ( const std::string& n : list ) {
		const SteerFile* f = steer_file( n, err );
		if ( !f ) return false;
		for ( const auto& e : f->entries ) if ( e.kind != engine::modules::STEER_PROBE ) { *err = n + ": not a probe file (steer_build --probe)"; return false; }
	}
	return true;
}

std::vector<engine::modules::SteerEntry> Generator::request_steer_entries( int s, int* scope_out ) {
	Slot& slot = slots_[s];
	const auto& opt = runtime::options();
	std::vector<engine::modules::SteerEntry> entries;
	int scope = 0;
	std::string name = slot.req.steer_vector;
	if ( name.empty() && opt.steer == "file" ) name = "file";
	if ( !name.empty() && name != "none" ) {
		std::string err;
		if ( const SteerFile* f = steer_file( name, &err ) ) {
			const float scale = ( slot.req.steer_scale >= 0.0f ? slot.req.steer_scale : static_cast<float>( opt.steer_scale ) ) * f->scale;
			for ( const auto& e : f->entries ) if ( e.kind != engine::modules::STEER_PROBE ) entries.push_back( e );
			for ( auto& e : entries ) if ( e.kind == engine::modules::STEER_ADD ) e.par *= scale;
			scope = f->scope;
			const std::string& sc = !slot.req.steer_scope.empty() ? slot.req.steer_scope : opt.steer_scope;
			if ( !sc.empty() ) parse_steer_scope( sc, &scope );
		}
		else LOG_ERROR( "[steer] request %llu runs unsteered: %s\n", static_cast<unsigned long long>( slot.req.req_id ), err.c_str() );
	}
	if ( scope_out ) *scope_out = entries.empty() ? 0 : scope;
	// the probes, after the edits (SteerHost::set runs them first on their layer, so they read the unedited state)
	const std::vector<std::string> probes = probe_names( slot.req.probes );
	for ( size_t p = 0; p < probes.size() && p < static_cast<size_t>( engine::modules::kProbes ); ++p ) {
		std::string err;
		const SteerFile* f = steer_file( probes[p], &err );
		if ( !f ) { LOG_ERROR( "[probe] request %llu: %s\n", static_cast<unsigned long long>( slot.req.req_id ), err.c_str() ); continue; }
		for ( const auto& e : f->entries ) {
			if ( e.kind != engine::modules::STEER_PROBE ) continue;
			entries.push_back( e );
			entries.back().probe = static_cast<int>( p );
		}
	}
	return entries;
}

void Generator::steer_admit( int s ) {
	Slot& slot = slots_[s];
	const auto& opt = runtime::options();
	int scope = 0;
	const std::vector<engine::modules::SteerEntry> entries = request_steer_entries( s, &scope );
	slot.steer_scope = scope;
	slot.steer_prompt = ( slot.steer_scope & engine::modules::STEER_PROMPT ) != 0;
	slot.steer_think_open = slot.in_reasoning;
	slot.metrics.probes.clear();   // steer_admit runs again after the gate's probe
	for ( const std::string& n : probe_names( slot.req.probes ) ) {
		if ( slot.metrics.probes.size() >= static_cast<size_t>( engine::modules::kProbes ) ) break;
		slot.metrics.probes.push_back( ProbeSummary{ n } );
	}
	const float penalty = slot.req.think_penalty >= 0.0f ? slot.req.think_penalty : static_cast<float>( opt.think_penalty );
	cluster_.steer_set( s, entries );
	cluster_.steer_control( s, slot.steer_scope, static_cast<int>( slot.req.prompt_tokens.size() ), slot.in_reasoning ? INT_MAX : 0 );
	cluster_.steer_penalty( s, penalty != 0.0f ? penalty_ids_ : std::vector<int>(), penalty );
}

void Generator::apply_forced_close( int s ) {
	Slot& slot = slots_[s];
	if ( !slot.active || !slot.force_close ) return;
	slot.force_close = false;
	slot.in_reasoning = false;
	slot.sp.reasoning = false;
	const std::vector<int>& close = slot.req.reasoning_close;
	if ( close.empty() || slot.current_pos + static_cast<int>( close.size() ) + pod::MAX_BATCH >= cluster_.metadata().max_seq_len ) return;
	std::vector<int> feed = { slot.last_token };
	feed.insert( feed.end(), close.begin(), close.end() - 1 );
	cluster_.prefill( feed.data(), static_cast<int>( feed.size() ), s, 0, nullptr, slot.current_pos );
	slot.current_pos += static_cast<int>( feed.size() );
	slot.last_token = close.back();
	for ( int t : close ) {
		if ( emit_token( s, t ) ) return;
	}
}

void Generator::offer_suffix( int s ) {
	Slot& slot = slots_[s];
	slot.suffix_offered = false;
	const int k = runtime::options().spec_suffix;
	if ( k <= 0 || !cluster_.has_speculator() || !cluster_.speculator().takes_offered_draft() ) return;
	slot.suffix.sync( slot.all_tokens, k );
	int toks[8], len = 0;
	// A match must reach k tokens (the index is hashed) and continue for a few: a short continuation would cost the drafter's longer block
	const int kMinTokens = std::max( 1, std::min( 7, runtime::options().spec_suffix_min ) );
	const int n = slot.suffix.propose( 7, 64, toks, &len );
	if ( n < kMinTokens || len < k ) {
		cluster_.speculator().offer_draft( s, nullptr, 0 );
		return;
	}
	cluster_.speculator().offer_draft( s, toks, n );
	slot.suffix_offered = true;
}

void Generator::note_round( int s, const SpecResult& r ) {
	Slot& slot = slots_[s];
	if ( !slot.suffix_offered ) return;
	slot.suffix_offered = false;
	std::unique_lock<std::mutex> mlock( metrics_mtx_ );
	suffix_rounds_++;
	suffix_proposed_ += r.proposed;
	suffix_accepted_ += r.accepted;
}

void Generator::step_batch() {
	// Tiered experts: fold the routing since the last pass into the residency every so often (a device sync per rank)
	const int adapt_every = runtime::options().expert_adapt_every;
	if ( adapt_every > 0 && ++adapt_steps_ >= adapt_every ) {
		adapt_steps_ = 0;
		const auto t_ad = std::chrono::steady_clock::now();
		const bool moved = cluster_.rebalance_experts();
		const double ad_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_ad ).count();
		if ( ad_ms > 50.0 ) LOG_DEBUG( "[gen] expert rebalance took %.0f ms%s\n", ad_ms, moved ? "" : " (nothing moved)" );
	}

	// New prompts, the first in line (next_prefill_slot) first: while other requests are decoding (and the speculator has no single shared
	// context that a decode step could disturb), it is fed a piece per step and the decode steps run in between; with nobody decoding, a
	// bounded piece per step, so a request that arrives meanwhile is admitted and may go first; beside a speculator's shared context, the
	// pending prompts are fed in full
	bool decoding = false;
	for ( int s = 0; s < num_slots_; ++s ) decoding = decoding || ( slots_[s].active && slots_[s].prefill_done );
	const int chunk_max = runtime::options().prefill_chunk;
	const double budget_ms = runtime::options().prefill_budget_ms;
	if ( budget_ms > 0.0 && pf_rows_ <= 0.0 ) pf_rows_ = chunk_max;
	const int chunk = ( decoding && ( !cluster_.has_speculator() || cluster_.speculator().per_slot() ) ) ? ( budget_ms > 0.0 ? static_cast<int>( pf_rows_ ) : chunk_max ) : 0;
	if ( chunk > 0 && pf_cooldown_left_ > 0 ) --pf_cooldown_left_;   // the decoding requests take this step on their own
	else if ( chunk > 0 && std::chrono::steady_clock::now() < pf_decode_until_ ) {}   // their share of the time (prefill_decode_share)
	else if ( chunk > 0 ) {
		// The first prompt in line takes the piece: the shortest one left first, so a short prompt does not wait behind a long one
		if ( const int s = next_prefill_slot(); s >= 0 ) {
			const auto t0 = std::chrono::steady_clock::now();
			const int pos0 = slots_[s].pf_pos;
			prefill_slot( s, chunk );
			const double ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
			// A full piece tells how long this many rows take: steer the next one toward the budget (a short piece, cut at a checkpoint or the end
			// of a prompt, says nothing)
			if ( budget_ms > 0.0 && slots_[s].pf_pos - pos0 >= chunk && ms > 1.0 ) {
				const double step = std::min( 1.3, std::max( 0.7, budget_ms / ms ) );
				pf_rows_ = std::min( static_cast<double>( chunk_max ), std::max( 64.0, pf_rows_ * step ) );
			}
			if ( ms > 300.0 ) LOG_DEBUG( "[gen] slot %d prefill piece at %d (%d rows) took %.0f ms\n", s, pos0, slots_[s].pf_pos - pos0, ms );
			pf_cooldown_left_ = runtime::options().prefill_cooldown;
			const double share = std::min( 0.9, std::max( 0.0, runtime::options().prefill_decode_share ) );
			pf_decode_until_ = std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>( std::chrono::duration<double, std::milli>( ms * share / ( 1.0 - share ) ) );
		}
	}
	else {
		pf_cooldown_left_ = 0;
		// bounded pieces (a multiple of the 512-row chunk, so the chunking and any prefill window are unchanged): a client that goes away
		// cancels a long prompt between them and a streaming client gets its keepalives
		constexpr int kPiece = 8192;
		if ( !decoding ) {
			if ( const int s = next_prefill_slot(); s >= 0 ) prefill_slot( s, kPiece );
		}
		else {
			for ( int s = next_prefill_slot(); s >= 0; s = next_prefill_slot() ) {
				while ( slots_[s].active && !slots_[s].prefill_done ) {
					prefill_slot( s, kPiece );
					if ( slots_[s].active && !slots_[s].prefill_done ) poll_waiting();
				}
			}
		}
	}

	int ids[MAX_SLOTS];
	int n = 0;
	for ( int s = 0; s < num_slots_; ++s ) {
		if ( slots_[s].active && slots_[s].prefill_done ) ids[n++] = s;
	}
	if ( n == 0 ) return;

	// Per-slot speculators (MTP): any number of slots keep a context, and one slot's round runs per step (a round costs about a plain
	// step, so interleaving rounds returns more tokens per GPU-ms than a batched plain step). Slots whose controller found plain
	// decoding faster take a plain step together, alternating with the rounds.
	const bool per_slot = cluster_.has_speculator() && cluster_.speculator().per_slot() && ( n == 1 || runtime::options().spec_interleave );
	int spec_slot = -1;
	int e_ids[MAX_SLOTS], d_ids[MAX_SLOTS], ne = 0, nd = 0;
	int group[MAX_SLOTS], ng = 0;   // slots of a joint round
	// Joint rounds: the speculator's own default unless spec_joint says otherwise (-1: its default, 0 off, 1 on), at most joint_max slots to a round
	const bool joint_on = per_slot && cluster_.speculator().joint() && ( runtime::options().spec_joint > 0 || ( runtime::options().spec_joint < 0 && cluster_.speculator().joint_default() ) );
	if ( per_slot ) {
		// A slot's own controller weighs its single-slot rounds against its share of a plain step, which a joint round beats where the single
		// round does not: with joint rounds and two slots or more every slot that keeps a context takes part, and the rates below choose between
		// joint rounds and plain steps
		for ( int i = 0; i < n; ++i ) {
			const int s = ids[i];
			if ( cluster_.spec_owns( s ) && ( ( joint_on && n >= 2 ) || !slots_[s].ctrl.dense_mode() ) && !slots_[s].soft_close ) e_ids[ne++] = s;
			else d_ids[nd++] = s;
		}
	}
	const int nj = per_slot ? MIN( ne, cluster_.speculator().joint_max() ) : 0;
	const bool joint_rounds = joint_on && nj >= 2;
	// With several slots decoding, a plain step over all of them returns n tokens for little more than the cost of one, while a round returns
	// a few tokens of one slot (or of several, as a joint round): compare the measured rates (and re-measure the unused side now and then)
	bool agg_dense = false;
	if ( per_slot && n >= 2 && n <= MAX_SLOTS ) {
		const bool probe = ( ++agg_steps_ % 64 ) == 0;
		const double rate = spec_tok_ms_n_[joint_rounds ? nj : 1];
		agg_dense = dense_ms_n_[n] <= 0.0 || ( rate > 0.0 && n / dense_ms_n_[n] > rate * 1.1 );
		if ( probe ) agg_dense = !agg_dense;
		if ( runtime::options().spec_agg_dense >= 0 ) agg_dense = runtime::options().spec_agg_dense > 0;
		static const bool ctrl_log = runtime::options().spec_ctrl_log;
		if ( ctrl_log && probe )
			LOG_INFO( "[ctrl] %d slots: plain step %.2f ms = %.1f tok/ms, %s rounds %.3f tok/ms -> %s\n", n, dense_ms_n_[n], dense_ms_n_[n] > 0.0 ? n / dense_ms_n_[n] : 0.0,
				joint_rounds ? "joint" : "single", rate, agg_dense ? "plain" : "rounds" );
	}
	if ( per_slot && !agg_dense ) {
		// A slot in plain mode gets its probe round when its counter says so
		for ( int i = 0; i < nd && spec_slot < 0; ++i ) {
			if ( cluster_.spec_owns( d_ids[i] ) && slots_[d_ids[i]].ctrl.use_spec() && !slots_[d_ids[i]].soft_close ) spec_slot = d_ids[i];
		}
		if ( spec_slot < 0 && ne > 0 && ( nd == 0 || spec_turn_ ) ) {
			if ( joint_rounds ) {
				for ( int i = 0; i < nj; ++i ) group[ng++] = e_ids[i];
				spec_slot = group[0];
			}
			else {
				spec_slot = e_ids[0];
				for ( int i = 0; i < ne; ++i ) {
					if ( e_ids[i] > spec_rr_ ) { spec_slot = e_ids[i]; break; }
				}
				spec_rr_ = spec_slot;
			}
			spec_turn_ = ( nd == 0 );
		}
		else if ( spec_slot < 0 ) {
			spec_turn_ = true;
		}
		if ( spec_slot >= 0 ) {
			ids[0] = spec_slot;
			n = 1;
		}
		else {
			for ( int i = 0; i < nd; ++i ) ids[i] = d_ids[i];
			n = nd;
		}
	}

	if ( ng >= 2 ) {
		// Joint round: one draft chain and one verify forward for the blocks of every eligible slot
		int anchors[MAX_SLOTS], poss[MAX_SLOTS];
		const SamplingParams* sps[MAX_SLOTS];
		Rng* rngs[MAX_SLOTS];
		SpecResult res[MAX_SLOTS];
		for ( int i = 0; i < ng; ++i ) {
			Slot& sl = slots_[group[i]];
			anchors[i] = sl.last_token;
			poss[i] = sl.current_pos;
			sps[i] = &sl.sp;
			rngs[i] = &sl.rng;
		}
		for ( int i = 0; i < ng; ++i ) offer_suffix( group[i] );
		const auto t0 = std::chrono::steady_clock::now();
		cluster_.speculator().speculate_joint( ng, group, anchors, poss, sps, rngs, res );
		const double round_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
		int total_tokens = 0;
		for ( int i = 0; i < ng; ++i ) total_tokens += res[i].emitted_count;
		if ( round_ms > 0.0 ) spec_tok_ms_n_[ng] = spec_tok_ms_n_[ng] > 0.0 ? 0.8 * spec_tok_ms_n_[ng] + 0.2 * ( total_tokens / round_ms ) : total_tokens / round_ms;
		for ( int i = 0; i < ng; ++i ) {
			const int s = group[i];
			Slot& slot = slots_[s];
			slot.ctrl.observe_spec( res[i].emitted_count, round_ms / ng );
			note_round( s, res[i] );
			slot.current_pos = res[i].next_pos;
			slot.last_token = res[i].emitted[res[i].emitted_count - 1];
			{
				std::unique_lock<std::mutex> mlock( metrics_mtx_ );
				spec_rounds_++;
				spec_proposals_ += res[i].proposed;
				spec_accepted_ += res[i].accepted;
			}
			emit_round( s, res[i].emitted, res[i].emitted_count, res[i].has_rows ? res[i].rows : nullptr );
		}
		return;
	}

	const bool single_spec = ( n == 1 && cluster_.spec_owns( ids[0] ) );
	if ( per_slot ? ( spec_slot >= 0 ) : ( single_spec && slots_[ids[0]].ctrl.use_spec() && !slots_[ids[0]].soft_close ) ) {
		// Case A: single request that owns the drafter context, DFlash2 speculative round (Mode A
		// causal verify block). A slot that lost ownership to a newer request decodes normally.
		const int s = ids[0];
		Slot& slot = slots_[s];
		offer_suffix( s );
		const auto t0 = std::chrono::steady_clock::now();
		// A slot in plain mode probes with the whole block: cut by the survival estimates, which only the steps a round proposes update, a probe
		// after a stretch of poor acceptance proposed one draft, returned at most two tokens and kept the slot in plain mode
		const float depth = slot.ctrl.dense_mode() ? Speculator::kFullBlock : -1.0f;
		const SpecResult r = cluster_.speculate( s, slot.last_token, slot.current_pos, depth, &slot.sp, &slot.rng );
		const double round_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
		slot.ctrl.observe_spec( r.emitted_count, round_ms );
		note_round( s, r );
		if ( per_slot && round_ms > 0.0 ) spec_tok_ms_n_[1] = spec_tok_ms_n_[1] > 0.0 ? 0.8 * spec_tok_ms_n_[1] + 0.2 * ( r.emitted_count / round_ms ) : r.emitted_count / round_ms;
		slot.current_pos = r.next_pos;
		slot.last_token = r.emitted[r.emitted_count - 1];
		{
			std::unique_lock<std::mutex> mlock( metrics_mtx_ );
			spec_rounds_++;
			spec_proposals_ += r.proposed;
			spec_accepted_ += r.accepted;
		}
		emit_round( s, r.emitted, r.emitted_count, r.has_rows ? r.rows : nullptr );
		return;
	}

	// Case B (n == 1) / Case C (n > 1): one token per active slot in a single Mode B forward
	const auto dense_t0 = std::chrono::steady_clock::now();
	int tokens[MAX_SLOTS];
	int positions[MAX_SLOTS];
	for ( int i = 0; i < n; ++i ) {
		tokens[i] = slots_[ids[i]].last_token;
		positions[i] = slots_[ids[i]].current_pos;
	}
	int preds[MAX_SLOTS];
	cluster_.forward_sample( tokens, pod::BatchRows::batched( n, ids, positions ), preds );
	bool any_sampled = false, any_banned = false;
	for ( int i = 0; i < n; ++i ) any_sampled = any_sampled || slots_[ids[i]].sp.host_step();
	for ( int i = 0; i < n; ++i ) any_banned = any_banned || ( !slots_[ids[i]].sp.host_step() && slots_[ids[i]].sp.banned( preds[i] ) );
	Candidates raw[MAX_SLOTS];
	if ( any_sampled || any_banned ) {
		Candidates cs[MAX_SLOTS];
		cluster_.sample_topk( n, cs );
		std::copy( cs, cs + n, raw );
		for ( int i = 0; i < n; ++i ) {
			Slot& sl = slots_[ids[i]];
			// a greedy row with bans only keeps the device's argmax unless it is banned
			if ( !sl.sp.host_step() && !sl.sp.banned( preds[i] ) ) continue;
			penalize( cs[i], sl.sp, nullptr, 0 );
			preds[i] = sample_token( cs[i], sl.sp, sl.rng );
		}
	}
	if ( per_slot ) {
		// Plain-step cost per token, for the slots that keep a speculator context (compared with their rounds' tokens per ms)
		const double total_ms = std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - dense_t0 ).count();
		const double ms = total_ms / n;
		for ( int i = 0; i < n; ++i ) {
			if ( cluster_.spec_owns( ids[i] ) ) slots_[ids[i]].ctrl.observe_dense( ms );
		}
		if ( n <= MAX_SLOTS ) dense_ms_n_[n] = dense_ms_n_[n] > 0.0 ? 0.7 * dense_ms_n_[n] + 0.3 * total_ms : total_ms;
	}
	else if ( single_spec ) {
		slots_[ids[0]].ctrl.observe_dense( std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - dense_t0 ).count() );
	}
	if ( cluster_.has_speculator() ) {
		for ( int i = 0; i < n; ++i ) cluster_.speculator().on_dense_row( ids[i], tokens[i], positions[i], i );
	}
	for ( int i = 0; i < n; ++i ) {
		Slot& slot = slots_[ids[i]];
		slot.current_pos++;
		slot.last_token = preds[i];
		emit_token( ids[i], preds[i], any_sampled && slot.sp.logprobs >= 0 ? &raw[i] : nullptr );
	}
}

EngineMetrics Generator::get_metrics() const {
	EngineMetrics m;
	auto now = std::chrono::steady_clock::now();
	m.uptime_seconds = std::chrono::duration<double>( now - boot_time_ ).count();
	for ( int s = 0; s < MAX_SLOTS; ++s ) {
		if ( slots_[s].active ) m.active_slots++;
	}

	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	m.total_requests = total_requests_;
	if ( completed_requests_ > 0 ) {
		m.avg_ttft_ms = sum_ttft_ms_ / completed_requests_;
		m.avg_prefill_tok_s = sum_prefill_tok_s_ / completed_requests_;
		m.avg_decode_tok_s = sum_decode_tok_s_ / completed_requests_;
	}
	m.spec_proposals = spec_proposals_;
	m.spec_accepted = spec_accepted_;
	if ( spec_proposals_ > 0 ) {
		m.spec_acceptance_rate = static_cast<double>( spec_accepted_ ) / spec_proposals_;
	}
	lock.unlock();

	if ( prefix_cache_ ) {
		m.prefix_enabled = true;
		m.prefix = prefix_cache_->stats();
	}
	m.gpu_vram_used_bytes.resize( cluster_.tp() );
	for ( int d = 0; d < cluster_.tp(); ++d ) {
		m.gpu_vram_used_bytes[d] = cluster_.arena( d ).total_bytes;
	}
	return m;
}

// ---- monitor page data ----

void Generator::publish_slots() {
	const auto now = std::chrono::steady_clock::now();
	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	bool any = false;
	for ( int s = 0; s < MAX_SLOTS; ++s ) {
		SlotView& v = slot_view_[s];
		const Slot& slot = slots_[s];
		v = SlotView();
		if ( s >= num_slots_ || !slot.active ) continue;
		any = true;
		v.active = true;
		v.prefilling = !slot.prefill_done;
		v.reasoning = slot.in_reasoning;
		v.req_id = slot.req.req_id;
		v.pos = slot.prefill_done ? slot.current_pos : slot.pf_pos;
		v.prompt_tokens = static_cast<int>( slot.req.prompt_tokens.size() );
		v.cached_tokens = slot.pf_resumed;
		v.generated = slot.tokens_generated;
		v.max_tokens = slot.req.max_tokens;
		v.age_s = std::chrono::duration<double>( now - slot.metrics.start_time ).count();
		if ( slot.prefill_done && slot.tokens_generated > 1 ) {
			const double d = std::chrono::duration<double>( now - slot.metrics.first_token_time ).count();
			if ( d > 0.0 ) v.decode_tok_s = ( slot.tokens_generated - 1 ) / d;
		}
	}
	published_active_ = any;
	tick_history_locked( now );
}

void Generator::note_prefill( std::chrono::steady_clock::time_point t0, int tokens ) {
	if ( tokens <= 0 ) return;
	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	pf_spans_.push_back( { t0, std::chrono::steady_clock::now(), static_cast<double>( tokens ) } );
}

void Generator::tick_history_locked( std::chrono::steady_clock::time_point now ) const {
	int active = 0;
	for ( int s = 0; s < MAX_SLOTS; ++s ) active += slot_view_[s].active ? 1 : 0;
	const double behind = std::chrono::duration<double>( now - hist_last_ ).count();
	if ( behind < 1.0 ) return;
	const uint64_t out = tokens_out_.load( std::memory_order_relaxed ), pf = tokens_prefilled_.load( std::memory_order_relaxed );
	// the decode counter over the seconds since the last sample (seconds with nothing in them are zero rate); the prefill comes from the calls'
	// spans below
	const int secs = static_cast<int>( MIN( behind, 3600.0 ) );
	for ( int i = 0; i < secs; ++i ) {
		HistorySample h;
		h.t = std::chrono::duration<double>( hist_last_ - boot_time_ ).count() + i + 1;
		const bool last = i == secs - 1;
		h.decode_tok_s = last ? static_cast<float>( ( out - hist_out_ ) / behind ) : 0.0f;
		h.active = last ? active : 0;
		history_.push_back( h );
	}
	// each finished prefill call's tokens over the seconds it ran, the samples already written included; the part past the last written
	// second waits for the next one
	const double t_end = history_.empty() ? 0.0 : history_.back().t;
	std::vector<PrefillSpan> keep;
	for ( const PrefillSpan& sp : pf_spans_ ) {
		const double s0 = std::chrono::duration<double>( sp.t0 - boot_time_ ).count(), s1 = std::max( s0 + 1e-3, std::chrono::duration<double>( sp.t1 - boot_time_ ).count() );
		const double rate = sp.tokens / ( s1 - s0 );
		for ( auto it = history_.rbegin(); it != history_.rend() && it->t > s0; ++it ) {
			const double ov = std::min( it->t, s1 ) - std::max( it->t - 1.0, s0 );
			if ( ov > 0.0 ) it->prefill_tok_s += static_cast<float>( rate * ov );
		}
		if ( s1 > t_end ) {
			PrefillSpan rest = sp;
			rest.t0 = boot_time_ + std::chrono::duration_cast<std::chrono::steady_clock::duration>( std::chrono::duration<double>( std::max( s0, t_end ) ) );
			rest.tokens = rate * ( s1 - std::max( s0, t_end ) );
			keep.push_back( rest );
		}
	}
	pf_spans_.swap( keep );
	while ( history_.size() > 900 ) history_.pop_front();
	hist_last_ += std::chrono::seconds( secs );
	hist_out_ = out;
	hist_pf_ = pf;
}

void Generator::fold_expert_heat( bool force ) {
	if ( heat_off_ || !runtime::options().expert_stats ) return;
	const auto now = std::chrono::steady_clock::now();
	if ( !force && std::chrono::duration<double>( now - heat_last_ ).count() < 1.0 ) return;
	heat_last_ = now;
	heat_pending_ = false;
	std::vector<std::vector<uint32_t>> per_rank;
	int layers = 0, experts = 0;
	if ( !cluster_.expert_heat( per_rank, layers, experts ) ) {
		heat_off_ = true;
		return;
	}
	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	const size_t per = static_cast<size_t>( layers ) * experts;
	if ( experts_.layers != layers || experts_.experts != experts || experts_.ranks != static_cast<int>( per_rank.size() ) ) {
		experts_.ranks = static_cast<int>( per_rank.size() );
		experts_.layers = layers;
		experts_.experts = experts;
		experts_.total.assign( per * per_rank.size(), 0 );
		experts_.recent.assign( per * per_rank.size(), 0.0f );
	}
	for ( size_t r = 0; r < per_rank.size(); ++r ) {
		if ( per_rank[r].size() != per ) continue;
		for ( size_t i = 0; i < per; ++i ) {
			experts_.total[r * per + i] += per_rank[r][i];
			experts_.recent[r * per + i] = experts_.recent[r * per + i] * 0.95f + static_cast<float>( per_rank[r][i] );
		}
	}
}

ExpertStats Generator::get_expert_stats() const {
	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	return experts_;
}

static void percentiles( std::vector<float> v, const double* q, double* out, int n ) {
	if ( v.empty() ) return;
	std::sort( v.begin(), v.end() );
	for ( int i = 0; i < n; ++i ) out[i] = v[MIN( v.size() - 1, static_cast<size_t>( q[i] * ( v.size() - 1 ) + 0.5 ) )];
}

MonitorSnapshot Generator::get_monitor() const {
	MonitorSnapshot m;
	const auto now = std::chrono::steady_clock::now();
	m.uptime_seconds = std::chrono::duration<double>( now - boot_time_ ).count();
	m.num_slots = num_slots_;
	m.max_context = cluster_.metadata().max_seq_len;
	m.tp = cluster_.tp();
	{
		std::unique_lock<std::mutex> qlock( queue_mtx_ );
		m.queued = pending_queue_.size();
	}
	std::unique_lock<std::mutex> lock( metrics_mtx_ );
	tick_history_locked( now );
	m.requests = total_requests_;
	m.completed = completed_requests_;
	m.tokens_out = tokens_out_.load( std::memory_order_relaxed );
	m.tokens_prefilled = tokens_prefilled_.load( std::memory_order_relaxed );
	m.prompt_tokens = prompt_tokens_total_;
	m.cached_tokens = cached_tokens_total_;
	for ( int i = 0; i < kFinishReasons; ++i ) m.finished[i] = finished_[i];
	m.spec_rounds = spec_rounds_;
	m.spec_proposed = spec_proposals_;
	m.spec_accepted = spec_accepted_;
	m.suffix_rounds = suffix_rounds_;
	m.suffix_proposed = suffix_proposed_;
	m.suffix_accepted = suffix_accepted_;
	if ( cluster_.has_speculator() ) cluster_.speculator().step_stats( m.step_attempts, m.step_hits );
	for ( int s = 0; s < num_slots_; ++s ) m.slots.push_back( slot_view_[s] );
	m.recent.assign( recent_.begin(), recent_.end() );
	m.history.assign( history_.begin(), history_.end() );
	const size_t ng = MIN( gap_n_, gap_ring_.size() ), nt = MIN( ttft_n_, ttft_ring_.size() );
	std::vector<float> gaps( gap_ring_.begin(), gap_ring_.begin() + ng ), ttfts( ttft_ring_.begin(), ttft_ring_.begin() + nt );
	lock.unlock();
	m.gap_samples = ng;
	const double gq[4] = { 0.5, 0.9, 0.99, 0.999 }, tq[3] = { 0.5, 0.9, 0.99 };
	percentiles( gaps, gq, m.gap_ms, 4 );
	if ( !gaps.empty() ) m.gap_ms[4] = *std::max_element( gaps.begin(), gaps.end() );
	percentiles( ttfts, tq, m.ttft_ms, 3 );
	m.gap_hist.assign( 12, 0.0f );
	for ( float g : gaps ) {
		int b = 0;
		for ( float t = 2.0f; g >= t && b < 11; t *= 2.0f ) ++b;
		m.gap_hist[b] += 1.0f;
	}
	return m;
}

// ---- contexts (libvolta) ----------------------------------------------------------------------------------------------------------------

namespace {

constexpr char kContextMagic[4] = { 'V', 'C', 'T', 'X' };
constexpr int32_t kContextVersion = 1;

uint64_t fnv1a( const char* p, size_t n, uint64_t h = 1469598103934665603ULL ) {
	for ( size_t i = 0; i < n; ++i ) h = ( h ^ static_cast<uint8_t>( p[i] ) ) * 1099511628211ULL;
	return h;
}

}   // namespace

// What a context's snapshots depend on, without the paths or file times of the disk tier's fingerprint (a context may move to another machine
// with the same files): the model directory's weight and config files by name and size, a hash of the first MiB of each weight file, the
// options that change the snapshot layout, the ranks and the snapshot sizes
const std::string& Generator::context_fingerprint() {
	if ( !context_fp_.empty() ) return context_fp_;
	const auto& opt = runtime::options();
	std::vector<std::filesystem::path> files;
	std::error_code ec;
	for ( const auto& de : std::filesystem::directory_iterator( config_.model_dir, ec ) ) {
		const std::string ext = de.path().extension().string();
		if ( ext == ".safetensors" || ext == ".gguf" || ext == ".json" ) files.push_back( de.path() );
	}
	std::sort( files.begin(), files.end() );
	std::string fp = "volta-engine context v1\n";
	std::vector<char> head( size_t( 1 ) << 20 );
	for ( const auto& f : files ) {
		std::ifstream in( f, std::ios::binary );
		in.read( head.data(), static_cast<std::streamsize>( head.size() ) );
		char hash[32];
		std::snprintf( hash, sizeof( hash ), "%016llx", static_cast<unsigned long long>( fnv1a( head.data(), static_cast<size_t>( in.gcount() ) ) ) );
		fp += f.filename().string() + " " + std::to_string( std::filesystem::file_size( f, ec ) ) + " " + hash + "\n";
	}
	fp += "kv_format " + opt.kv_format + ( opt.kv_shard ? "\nkv_shard" : "" ) + "\nnvfp4_experts " + std::filesystem::path( opt.nvfp4_experts ).filename().string() +
		"\nnvfp4_dense " + opt.nvfp4_dense + "\nranks " + std::to_string( cluster_.tp() ) + "\nalign " + std::to_string( cluster_.snapshot_align() ) + "\nbytes " +
		std::to_string( cluster_.snapshot_bytes( 0, cluster_.snapshot_align() ) ) + " " + std::to_string( cluster_.snapshot_bytes( 0, cluster_.snapshot_align(), true ) ) + "\n";
	context_fp_ = fp;
	return context_fp_;
}

bool Generator::export_context( const std::vector<int>& prompt, const std::vector<GenerationRequest::Image>& images, std::vector<int>* tokens,
	std::vector<uint8_t>* data, std::string* err ) {
	if ( !prefix_cache_ ) {
		*err = "the prefix cache is off (prefix_cache_gib 0, or a model that cannot snapshot)";
		return false;
	}
	std::vector<int> key = prompt;
	for ( const GenerationRequest::Image& im : images ) {
		for ( int i = 0; i < im.count && im.start + i < static_cast<int>( key.size() ); ++i ) key[im.start + i] = mm_key_token( im.hash, i, cluster_.metadata().vocab_size );
	}
	bool found = false;
	const bool ran = run_on_scheduler( [&]() {
		const PrefixCache::Entry* e = prefix_cache_->find( key );
		if ( !e ) return;
		found = true;
		*tokens = e->tokens;
		const std::string& fp = context_fingerprint();
		data->clear();
		data->insert( data->end(), kContextMagic, kContextMagic + 4 );
		const int32_t head[2] = { kContextVersion, static_cast<int32_t>( fp.size() ) };
		data->insert( data->end(), reinterpret_cast<const uint8_t*>( head ), reinterpret_cast<const uint8_t*>( head ) + sizeof( head ) );
		data->insert( data->end(), fp.begin(), fp.end() );
		prefix_cache_->export_chain( e, data );
	} );
	if ( !ran ) *err = "the engine is not running";
	else if ( !found ) *err = "nothing of this prompt is cached (prompts of at least " + std::to_string( kPrefixMinTokens ) + " tokens are)";
	return ran && found;
}

bool Generator::import_context( const std::vector<uint8_t>& data, bool pinned, std::vector<int>* tokens, std::string* err ) {
	if ( !prefix_cache_ ) {
		*err = "the prefix cache is off (prefix_cache_gib 0, or a model that cannot snapshot)";
		return false;
	}
	int32_t head[2] = {};
	if ( data.size() < 4 + sizeof( head ) || std::memcmp( data.data(), kContextMagic, 4 ) != 0 ) {
		*err = "not a context";
		return false;
	}
	std::memcpy( head, data.data() + 4, sizeof( head ) );
	const size_t body = 4 + sizeof( head ) + static_cast<size_t>( head[1] );
	if ( head[0] != kContextVersion || head[1] < 0 || body > data.size() ) {
		*err = "a context of another version, or malformed";
		return false;
	}
	bool ok = false;
	const bool ran = run_on_scheduler( [&]() {
		const std::string& fp = context_fingerprint();
		if ( static_cast<size_t>( head[1] ) != fp.size() || std::memcmp( data.data() + 4 + sizeof( head ), fp.data(), fp.size() ) != 0 ) {
			*err = "the context was made by another model, KV format or device layout";
			return;
		}
		if ( PrefixCache::Entry* e = prefix_cache_->import_chain( data.data() + body, data.size() - body, pinned, err ) ) {
			*tokens = e->tokens;
			ok = true;
		}
	} );
	if ( !ran ) *err = "the engine is not running";
	return ran && ok;
}

bool Generator::release_context( const std::vector<int>& tokens, bool drop, std::string* err ) {
	if ( !prefix_cache_ ) {
		*err = "the prefix cache is off";
		return false;
	}
	bool ok = false;
	const bool ran = run_on_scheduler( [&]() {
		PrefixCache::Entry* e = prefix_cache_->exact( tokens );
		if ( !e ) {
			*err = "no cached prefix of exactly these tokens";
			return;
		}
		prefix_cache_->set_pinned( e, false );
		if ( drop && !prefix_cache_->drop( e ) ) {
			*err = "unpinned, but longer cached prefixes hang from it, so it stays";
			return;
		}
		ok = true;
	} );
	if ( !ran ) *err = "the engine is not running";
	return ran && ok;
}

} // namespace engine::runtime
