#include "engine/runtime/dflash2_runner.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include "engine/runtime/cand_log.h"
#include "engine/runtime/target_spool.h"
#include "engine/backend/runtime.h"
#include "engine/runtime/cluster.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>

namespace engine::runtime {

namespace impl {

double now_ms() {
	return std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}

} // namespace impl

// Geometry from the drafter checkpoint's own config.json (DFlashConfig's defaults describe the Qwen drafter).
// Missing keys keep the defaults.
void load_draft_config( const std::string& dir, pod::DFlashConfig& cfg ) {
	std::ifstream f( dir + "/config.json" );
	if ( !f ) return;
	const nlohmann::json j = nlohmann::json::parse( f, nullptr, false );
	if ( j.is_discarded() || !j.is_object() ) return;
	const auto geti = [&]( const nlohmann::json& o, const char* key, int& out ) {
		if ( o.contains( key ) && o[key].is_number_integer() ) out = o[key].get<int>();
	};
	geti( j, "hidden_size", cfg.hidden_size );
	geti( j, "intermediate_size", cfg.intermediate_size );
	geti( j, "num_attention_heads", cfg.num_q_heads );
	geti( j, "num_key_value_heads", cfg.num_kv_heads );
	geti( j, "head_dim", cfg.head_dim );
	geti( j, "num_hidden_layers", cfg.num_hidden_layers );
	geti( j, "num_target_layers", cfg.num_target_layers );
	geti( j, "sliding_window", cfg.sliding_window );
	if ( j.contains( "rms_norm_eps" ) && j["rms_norm_eps"].is_number() ) cfg.rms_norm_eps = j["rms_norm_eps"].get<float>();
	if ( j.contains( "rope_theta" ) && j["rope_theta"].is_number() ) cfg.rope_theta = j["rope_theta"].get<float>();
	if ( j.contains( "rope_parameters" ) && j["rope_parameters"].is_object() && j["rope_parameters"].contains( "rope_theta" ) ) {
		cfg.rope_theta = j["rope_parameters"]["rope_theta"].get<float>();
	}
	// DFlash v1 (DFlashDraftModel): no convs or selector, block_size at the top level, sliding and full-attention layers
	if ( j.contains( "architectures" ) && j["architectures"].is_array() && !j["architectures"].empty() && j["architectures"][0] == "DFlashDraftModel" ) {
		cfg.version = 1;
		geti( j, "block_size", cfg.block_size );
		if ( j.contains( "layer_types" ) && j["layer_types"].is_array() ) {
			int l = 0;
			for ( const auto& t : j["layer_types"] ) {
				ENGINE_ASSERT( l < 8, "DFlash2Runner: a drafter of at most 8 layers" );
				cfg.layer_full[l++] = t == "full_attention";
			}
		}
	}
	if ( j.contains( "dflash_config" ) && j["dflash_config"].is_object() ) {
		const auto& d = j["dflash_config"];
		geti( d, "block_size", cfg.block_size );
		geti( d, "conv_group_size", cfg.conv_group_size );
		geti( d, "conv_kernel_size", cfg.conv_kernel_size );
		geti( d, "mask_token_id", cfg.mask_token_id );
		geti( d, "selector_rank", cfg.selector_rank );
		geti( d, "selector_top_k", cfg.selector_top_k );
		if ( d.contains( "target_layer_ids" ) && d["target_layer_ids"].is_array() ) {
			int n = 0;
			for ( const auto& v : d["target_layer_ids"] ) {
				if ( n < 8 && v.is_number_integer() ) cfg.target_layer_ids[n++] = v.get<int>();
			}
			cfg.num_target_layer_ids = n;
		}
	}
	if ( j.contains( "specforge_artifact" ) && j["specforge_artifact"].is_object() ) {
		const auto& a = j["specforge_artifact"];
		cfg.tap_site_mix = a.contains( "format" ) && a["format"].is_string() && a["format"].get<std::string>() == "sglang";
	}
}

bool DFlash2Runner::init( ModelCluster& mc, const std::string& draft_dir ) {
	mc_ = &mc;
	for ( int d = 0; d < mc.tp(); ++d ) {
		ENGINE_ASSERT( mc.model( d ).draft_hooks().valid(), "DFlash2Runner: model exposes no draft hooks" );
	}
	const auto& meta = mc.metadata();
	pod::DFlashConfig cfg;
	load_draft_config( draft_dir, cfg );
	ENGINE_ASSERT( cfg.hidden_size == meta.hidden_size, "DFlash2Runner: drafter hidden size does not match the target" );
	cfg.hidden_size = meta.hidden_size;
	cfg.vocab_size = meta.vocab_size;
	// DFlash2 drafts exactly the verify block; a DFlash v1 block may be wider (its extra rows only shape the block attention)
	ENGINE_ASSERT( cfg.version < 2 ? ( cfg.block_size >= models::kDraftM && cfg.block_size <= 16 ) : cfg.block_size == models::kDraftM,
		"DFlash2Runner: drafter block size != kDraftM (DFlash v1: 8 to 16)" );
	cfg.max_ctx = meta.max_seq_len;
	ENGINE_ASSERT( mc.model( 0 ).draft_hooks().taps_n == cfg.num_target_layer_ids, "DFlash2Runner: the target publishes a different number of taps than the drafter reads" );
	if ( runtime::options().dflash_embed_scale ) cfg.embed_scale = mc.model( 0 ).draft_hooks().embed_scale;
	// DFlash2 blocks are bidirectional on every layer (is_causal false); only a DFlash v1 drafter takes the causal sliding layers
	cfg.sliding_causal = cfg.version < 2 && runtime::options().dflash_sliding_causal;
	// Full rotary over head_dim: the drafter checkpoint declares rope_type "default" with no
	// partial_rotary_factor, and a partial-rotation default would quietly poison every prediction.
	cfg.rope_dim_sections[0] = cfg.head_dim;
	cfg.rope_dim_sections[1] = 0;
	cfg.rope_dim_sections[2] = 0;
	cfg.rope_dim_sections[3] = 0;
	ENGINE_ASSERT( cfg.selector_top_k == models::kDraftTopK, "DFlash2Runner: selector_top_k != kDraftTopK" );   // v1: the default, the merged candidate count

	tp_ = runtime::options().draft_tp ? mc.tp() : 1;
	per_slot_ = runtime::options().draft_per_slot && mc.model( 0 ).draft_hooks().taps_slot_stride > 0 && meta.max_slots <= kMaxSlots;
	// a sharded tap ring (every rank keeps its share of the tap rows) needs the drafter on every rank, where fc is row-parallel over the shares
	ENGINE_ASSERT( mc.model( 0 ).draft_hooks().tap_slice.whole() || tp_ == mc.tp(), "DFlash2Runner: a sharded tap ring needs the tensor-parallel drafter" );
	bool loaded = true;
	for ( int d = 0; d < tp_; ++d ) {
		backend::set_device( d );
		if ( per_slot_ ) spec_[d].set_contexts( meta.max_slots );
		spec_[d].set_candidate_ranks( mc.tp() );
		spec_[d].set_tap_slice( mc.model( d ).draft_hooks().tap_slice );
		if ( tp_ > 1 ) spec_[d].set_vocab_shard( mc.model( d ).draft_hooks().shard_offset, mc.model( d ).draft_hooks().shard_real_cols );
		if ( tp_ > 1 ) spec_[d].set_ring( mc.ring( d ) );
		const size_t mem0 = mc.arena( d ).offset_bytes;
		if ( !spec_[d].init( cfg, d, mc.arena( d ), mc.stream( d ), d, tp_ ) ) return false;
		const size_t mem1 = mc.arena( d ).offset_bytes;
		loaded = spec_[d].load_weights( draft_dir.c_str(), mc.stream( d ) ) && loaded;
		if ( d <= 1 && runtime::options().mem_log ) LOG_INFO( "[mem] drafter rank %d: scratch, KV ring and codebooks %.3f GiB, weights %.3f GiB\n", d, ( mem1 - mem0 ) / 1073741824.0,
			( mc.arena( d ).offset_bytes - mem1 ) / 1073741824.0 );
	}
	LOG_INFO( "DFlash2 speculator: %s (%s), drafter tp=%d\n", loaded ? "loaded" : "STANDALONE", draft_dir.c_str(), tp_ );
	if ( runtime::options().sparse_head > 0 ) LOG_WARN( "sparse_head: the sparse drafter head serves the MTP speculator only; DFlash2 drafts through its own head, option ignored\n" );
	return true;
}

void DFlash2Runner::shutdown() {
	for ( int d = 0; d < tp_; ++d ) {
		backend::set_device( d );
		spec_[d].destroy();
	}
	if ( h_draft_ != nullptr ) backend::host_free_pinned( h_draft_ );
	h_draft_ = nullptr;
	mc_ = nullptr;
	owner_ = -1;
	for ( bool& o : owned_ ) o = false;
}

void DFlash2Runner::claim( int slot ) {
	if ( per_slot_ ) {
		ENGINE_ASSERT( slot >= 0 && slot < kMaxSlots, "DFlash2Runner::claim: slot out of range" );
		owned_[slot] = true;
		for ( int d = 0; d < tp_; ++d ) {
			spec_[d].set_context( slot );
			spec_[d].reset_context();
		}
		return;   // every slot's rows publish to its own tap ring: nothing to redirect
	}
	owner_ = slot;
	for ( int d = 0; d < tp_; ++d ) spec_[d].reset_context();
	// cond_ survives: per-step survival is a property of the drafter against this target, not of the
	// sequence being decoded, so resetting it per request would re-learn it at full depth every time.
	mc_->run_ranks( [&]( int d ) {
		const int v = slot;
		const auto& hk = mc_->model( d ).draft_hooks();
		// Pageable source: staged before return, and the sync below orders it before any forward.
		backend::memcpy_async( hk.taps_owner, &v, sizeof( int ), backend::Copy::H2D, mc_->stream( d ) );
		backend::stream_sync( mc_->stream( d ) );
	} );
}

void DFlash2Runner::on_prefill_chunk( int slot, const int* tokens, int rows, int pos0 ) {
	(void) tokens;
	if ( mc_ == nullptr || !spec_[0].wants_prefill_context() || !owns( slot ) ) return;
	auto ingest = [&]( int d ) {
		const auto& hk = mc_->model( d ).draft_hooks();
		if ( per_slot_ ) spec_[d].set_context( slot );
		spec_[d].prefill_context( hk.taps + static_cast<size_t>( per_slot_ ? slot : 0 ) * hk.taps_slot_stride, pos0 + rows, hk.taps_cap, mc_->stream( d ) );
		backend::stream_sync( mc_->stream( d ) );
	};
	if ( tp_ > 1 ) mc_->run_ranks( ingest );
	else {
		backend::set_device( 0 );
		ingest( 0 );
	}
}

void DFlash2Runner::release( int slot ) {
	if ( per_slot_ ) {
		if ( slot >= 0 && slot < kMaxSlots ) owned_[slot] = false;
		return;
	}
	if ( owner_ != slot ) return;
	owner_ = -1;
	mc_->run_ranks( [&]( int d ) {
		const int v = -1;
		const auto& hk = mc_->model( d ).draft_hooks();
		backend::memcpy_async( hk.taps_owner, &v, sizeof( int ), backend::Copy::H2D, mc_->stream( d ) );
		backend::stream_sync( mc_->stream( d ) );
	} );
}

void DFlash2Runner::step_stats( int* attempts, int* hits ) const {
	for ( int i = 0; i < 8; ++i ) {
		attempts[i] = att_[i];
		hits[i] = hit_[i];
	}
}

// The draft half of a round: the drafter backbone over the block [anchor, mask x K] and the slot's tapped context, each rank's head shard and local top-k,
// the merge, the selector walk. h_draft receives [anchor, draft tokens...]; returns how many drafts the verify block carries (below 1: no room)
int DFlash2Runner::draft_block( int slot, int anchor, int pos, float depth_threshold, int* h_draft ) {
	const int active = draft_queue( slot, anchor, pos, depth_threshold );
	backend::set_device( 0 );
	backend::stream_sync( mc_->stream( 0 ) );
	backend::check_last_error();
	std::copy( h_draft_, h_draft_ + models::kDraftM, h_draft );
	return active;
}

int DFlash2Runner::draft_queue( int slot, int anchor, int pos, float depth_threshold ) {
	constexpr int M = models::kDraftM;
	constexpr int K = M - 1;
	ModelCluster& mc = *mc_;
	const auto& meta = mc.metadata();
	const backend::stream_t s0 = mc.stream( 0 );

	// 1. Drafter backbone over the block [anchor, mask x K] and the target's tapped context, then each rank's
	// head shard + local top-k over the drafter hidden. Every rank's candidate set is the top-k of its
	// vocabulary shard (exact: a rank's local top-k is a superset of the global top-k restricted to its shard).
	const auto& hk0 = mc.model( 0 ).draft_hooks();
	const size_t hid_bytes = static_cast<size_t>( M ) * mc.metadata().hidden_size * sizeof( backend::half_t );
	if ( tp_ > 1 ) {
		// Sharded drafter: all ranks run the backbone in lockstep and end with the same full hidden.
		mc.run_ranks( [&]( int d ) {
			const auto& hk = mc.model( d ).draft_hooks();
			if ( per_slot_ ) spec_[d].set_context( slot );
			spec_[d].draft_backbone( *hk.embedding, anchor, hk.taps + static_cast<size_t>( per_slot_ ? slot : 0 ) * hk.taps_slot_stride, pos, hk.taps_cap, mc.stream( d ) );
			backend::memcpy_async( hk.lm_in, spec_[d].draft_hidden().data, hid_bytes, backend::Copy::D2D, mc.stream( d ) );
			mc.model( d ).draft_head_topk( M, mc.stream( d ) );
			// the codebook rows of this rank's candidates (and of the anchor when its shard holds it) for the walk on rank 0
			if ( spec_[d].books_sharded() ) spec_[d].stage_book_rows( hk.cand_idx, anchor, mc.stream( d ) );
		} );
	}
	else {
		backend::set_device( 0 );
		if ( per_slot_ ) spec_[0].set_context( slot );
		spec_[0].draft_backbone( *hk0.embedding, anchor, hk0.taps + static_cast<size_t>( per_slot_ ? slot : 0 ) * hk0.taps_slot_stride, pos, hk0.taps_cap, s0 );
		// Peer the hidden rows to every rank, then run each rank's head shard on its own worker/stream once its copy has landed.
		const pod::TensorView& dh = spec_[0].draft_hidden();
		for ( int d = 0; d < mc.tp(); ++d ) {
			backend::peer_copy_async( mc.model( d ).draft_hooks().lm_in, d, dh.ptr<const backend::half_t>(), 0, hid_bytes, s0 );
		}
		for ( int d = 0; d < mc.tp(); ++d ) {
			backend::set_device( d );
			backend::stream_wait_peer( mc.stream( d ), s0, 0 );
		}
		mc.run_ranks( [&]( int d ) { mc.model( d ).draft_head_topk( M, mc.stream( d ) ); } );
	}
	// Rank 0's stream waits for every rank's head on the device (no host round trip until the drafted tokens are read)
	backend::set_device( 0 );
	for ( int d = 1; d < mc.tp(); ++d ) backend::stream_wait_peer( s0, mc.stream( d ), d );

	// Diagnostic (debug option dump_draft_round = <round>): writes that round's inputs and the drafter hidden to
	// /tmp/draft_dump.bin for comparison against an independent implementation (tests/2_parity/draft_oracle.py). Header (int32): pos, anchor,
	// hidden, taps_cap; then the tap ring rows for positions [0, pos) as FP16 [pos, taps_n * hidden]
	// (only valid while pos <= taps_cap), then the drafter hidden FP16 [M, hidden].
	{
		const int dump_round = runtime::options().dump_draft_round;
		static int round_no = 0;
		if ( dump_round >= 0 && round_no++ == dump_round ) {
			const int H = mc.metadata().hidden_size;
			ENGINE_ASSERT( pos <= hk0.taps_cap, "dump: context longer than the tap ring" );
			std::vector<backend::half_t> taps( static_cast<size_t>( pos ) * hk0.taps_n * H ), hid( static_cast<size_t>( M ) * H );
			ENGINE_ASSERT( pos == 0 || mc.read_taps( per_slot_ ? slot : 0, 0, pos, taps.data() ), "dump: the tap ring could not be read" );
			backend::set_device( 0 );
			backend::stream_sync( s0 );
			backend::memcpy_sync( hid.data(), spec_[0].draft_hidden().data, hid.size() * sizeof( backend::half_t ), backend::Copy::D2H );
			FILE* f = std::fopen( "/tmp/draft_dump.bin", "wb" );
			if ( f == nullptr ) LOG_ERROR( "[dump] cannot write /tmp/draft_dump.bin\n" );
			else {
				const int hdr[4] = { pos, anchor, H, hk0.taps_cap };
				std::fwrite( hdr, sizeof( int ), 4, f );
				std::fwrite( taps.data(), sizeof( backend::half_t ), taps.size(), f );
				std::fwrite( hid.data(), sizeof( backend::half_t ), hid.size(), f );
				std::fclose( f );
				LOG_INFO( "[dump] round %d: pos %d anchor %d\n", dump_round, pos, anchor );
			}
		}
	}

	// Bring the small [M, k] results to rank 0 and merge.
	const size_t val_bytes = static_cast<size_t>( M ) * models::kDraftTopK * sizeof( float );
	const size_t idx_bytes = static_cast<size_t>( M ) * models::kDraftTopK * sizeof( int );
	// one launch reading every rank's candidates (and codebook rows) over the links: each peer copy through the copy engines cost ~15 us of setup,
	// nine of them ~140 us a round with the GPUs idle
	backend::set_device( 0 );
	int anchor_rank = 0;
	engine::spec::DFlashCopy cp[engine::spec::kDFlashGatherMax];
	int cp_dev[engine::spec::kDFlashGatherMax], ncp = 0;
	for ( int d = 0; d < mc.tp(); ++d ) {
		const auto& hk = mc.model( d ).draft_hooks();
		cp_dev[ncp] = d;
		cp[ncp++] = { spec_[0].merged_cand_values_ptr( d ), hk.cand_vals, val_bytes };
		cp_dev[ncp] = d;
		cp[ncp++] = { spec_[0].merged_cand_indices_ptr( d ), hk.cand_idx, idx_bytes };
		if ( spec_[0].books_sharded() && d > 0 ) {
			cp_dev[ncp] = d;
			cp[ncp++] = { spec_[0].book_stage( d ), spec_[d].book_stage( 0 ), spec_[0].book_stage_elems() * sizeof( backend::half_t ) };
		}
		if ( anchor >= hk.shard_offset && anchor < hk.shard_offset + hk.shard_real_cols ) anchor_rank = d;
	}
	if ( !engine::spec::dflash_gather( cp, ncp, s0 ) ) {
		for ( int i = 0; i < ncp; ++i ) backend::peer_copy_async( cp[i].dst, 0, cp[i].src, cp_dev[i], cp[i].bytes, s0 );
	}
	engine::spec::dflash2_topk_merge(
		spec_[0].merged_cand_values_ptr( 0 ), spec_[0].merged_cand_indices_ptr( 0 ),
		mc.tp(), M, models::kDraftTopK,
		spec_[0].merged_final_values_ptr(), spec_[0].merged_final_indices_ptr(), spec_[0].merge_stride() / models::kDraftTopK, s0 );

	// 3. Selector gate + bilinear lattice walk over the merged candidates.
	mark( SpecProfile::WALK );
	spec_[0].project_gate( M, s0 );
	spec_[0].set_walk_anchor( anchor, s0 );
	spec_[0].set_walk_anchor_rank( anchor_rank );
	spec_[0].draft_select( spec_[0].merged_final_values_ptr(), spec_[0].merged_final_indices_ptr(), K, s0 );
	if ( h_draft_ == nullptr ) {
		h_draft_ = static_cast<int*>( backend::host_alloc_pinned( M * sizeof( int ), backend::Pin::Default ) );
		ENGINE_ASSERT( h_draft_ != nullptr, "DFlash2Runner: pinned draft buffer" );
	}
	backend::memcpy_async( h_draft_, spec_[0].d_draft_tokens(), M * sizeof( int ), backend::Copy::D2H, s0 );

	// Depth: the whole block by default (what DFlash2 does natively). spec_depth_rate picks the size with the most expected tokens per
	// millisecond; depth_threshold > 0 enables the survival-EMA truncation. Both are throughput options, off by default so acceptance is measurable.
	int active = K;
	static const std::vector<int> cycle = [] {
		std::vector<int> v;
		const std::string& s = runtime::options().spec_block_cycle;
		for ( size_t p = 0; p < s.size(); ) { v.push_back( std::atoi( s.c_str() + p ) ); p = s.find( ',', p ); if ( p == std::string::npos ) break; ++p; }
		return v;
	}();
	if ( !cycle.empty() ) active = cycle[static_cast<size_t>( cost_.rounds ) % cycle.size()];
	else if ( runtime::options().spec_depth_rate ) active = rate_block( K );
	else if ( depth_threshold > 0.0f ) {
		active = 1;
		float run = cond_[0];
		for ( int k = 1; k < K && run >= depth_threshold; ++k ) {
			run *= cond_[k];
			active = k + 1;
		}
	}
	active = MIN( MAX( active, 1 ), meta.max_seq_len - pos - 2 );
	return active;
}

void DFlash2Runner::offer_draft( int slot, const int* tokens, int n ) {
	constexpr int K = models::kDraftM - 1;
	if ( slot < 0 || slot >= kMaxSlots ) return;
	offer_n_[slot] = MIN( MAX( n, 0 ), K );
	for ( int i = 0; i < offer_n_[slot]; ++i ) offer_tok_[slot][i] = tokens[i];
}

int DFlash2Runner::round_block( int slot, int anchor, int pos, float depth_threshold, int* h_draft, bool* offered, bool* queued ) {
	*offered = false;
	if ( queued != nullptr ) *queued = false;
	if ( slot >= 0 && slot < kMaxSlots && offer_n_[slot] > 0 ) {
		const int n = offer_n_[slot];
		offer_n_[slot] = 0;
		// The offered tokens follow the anchor; the target verifies them like the drafter's. The tap ring of the skipped rounds is
		// written by the verify forward, so the drafter's context stays whole.
		h_draft[0] = anchor;
		for ( int i = 0; i < n; ++i ) h_draft[1 + i] = offer_tok_[slot][i];
		*offered = true;
		return MIN( n, mc_->metadata().max_seq_len - pos - 2 );
	}
	// An explicit threshold from the caller wins; otherwise the option
	const float dt = depth_threshold > 0.0f ? depth_threshold : static_cast<float>( runtime::options().spec_depth );
	if ( queued == nullptr ) return draft_block( slot, anchor, pos, dt, h_draft );
	*queued = true;
	return draft_queue( slot, anchor, pos, dt );
}

void DFlash2Runner::observe( int proposed, int accepted ) {
	// cond_: per-step survival EMA over every proposed step (a step past a rejection counts as a miss; the survival cut is tuned on this).
	// reach_: the chance a step survives given the steps before it did, observed only on steps the verify reached.
	constexpr float kEma = 0.25f, kReachEma = 0.1f;
	for ( int k = 0; k < proposed; ++k ) cond_[k] = ( 1.0f - kEma ) * cond_[k] + kEma * ( k < accepted ? 1.0f : 0.0f );
	for ( int k = 0; k < proposed && k <= accepted; ++k ) reach_[k] = ( 1.0f - kReachEma ) * reach_[k] + kReachEma * ( k < accepted ? 1.0f : 0.0f );
}

void DFlash2Runner::RoundCost::add( int size, double t ) {
	if ( size < 1 || size > 15 ) return;
	++rounds;
	last[size] = rounds;
	if ( seen[size]++ == 0 ) return;   // a size's first round pays one-time costs (graph capture, workspace growth)
	const int n = MIN( seen[size] - 1, kKeep );
	recent[size][( seen[size] - 2 ) % kKeep] = t;
	double v[kKeep];
	std::copy( recent[size], recent[size] + n, v );
	std::nth_element( v, v + n / 2, v + n );
	ms[size] = v[n / 2];
}

int DFlash2Runner::rate_block( int K ) {
	K = MIN( K, 15 );
	// warm-up: every size four times (its first round is discarded), so each has a measured time
	if ( cost_.rounds < 4 * K ) return 1 + static_cast<int>( cost_.rounds % K );

	// every 16th round the size measured longest ago, so a time measured early (or on a different context) gets refreshed
	if ( cost_.rounds % 16 == 0 ) {
		int stale = 1;
		for ( int s = 2; s <= K; ++s ) if ( cost_.last[s] < cost_.last[stale] ) stale = s;
		return stale;
	}
	// expected tokens of a block of s drafts: the bonus or correction token plus each draft's chance of surviving to it
	int best = K;
	double best_rate = -1.0, surv = 1.0, expect = 1.0;
	for ( int s = 1; s <= K; ++s ) {
		surv *= reach_[s - 1];
		expect += surv;
		if ( cost_.seen[s] < 2 ) continue;
		const double rate = expect / cost_.ms[s];
		if ( rate > best_rate ) { best_rate = rate; best = s; }
	}
	return best;
}

SpecResult DFlash2Runner::speculate( int slot, int anchor, int pos, float depth_threshold,
	const SamplingParams* sp, Rng* rng ) {
	const double t_round = impl::now_ms();
	ENGINE_ASSERT( owns( slot ), "DFlash2Runner::speculate: slot does not own the drafter context" );
	constexpr int M = models::kDraftM;
	constexpr int K = M - 1;
	ModelCluster& mc = *mc_;
	const auto& meta = mc.metadata();
	const backend::stream_t s0 = mc.stream( 0 );
	SpecResult res;
	const bool sampled = sp != nullptr && sp->host();
	ENGINE_ASSERT( !sampled || rng != nullptr, "DFlash2Runner::speculate: sampling needs an Rng" );
	prof_last_ = SpecProfile::DRAFT;
	prof_t0_ = impl::now_ms();

	int h_draft[M];
	bool offered = false, queued = false;
	int active = round_block( slot, anchor, pos, depth_threshold, h_draft, &offered, &queued );
	// a queued block's tokens reach the host only with the verify (forward_device), or here when there is none
	auto drafted = [&]() {
		backend::set_device( 0 );
		backend::stream_sync( s0 );
		backend::check_last_error();
		std::copy( h_draft_, h_draft_ + M, h_draft );
	};
	if ( active < 1 && queued ) drafted();
	if ( active < 1 ) {
		// No room to verify a block: fall back to the target's own prediction for the anchor.
		mc.forward( &anchor, 1, pos, slot );
		if ( sampled ) {
			Candidates c1[1];
			mc.sample_topk( 1, c1 );
			if ( sp->logprobs >= 0 ) { res.rows[0] = c1[0]; res.has_rows = true; }
			penalize( c1[0], *sp, nullptr, 0 );
			res.emitted[res.emitted_count++] = sample_token( c1[0], *sp, *rng );
		}
		else {
			res.emitted[res.emitted_count++] = mc.sample_one();
		}
		res.next_pos = pos + 1;
		return res;
	}
	res.proposed = active;
	const int* cands = h_draft + 1;

	// 4. Batched verify of [anchor, c1..c_active] at positions [pos, pos + active]. Row 0 re-feeds the
	// anchor (exllamav3 generator/job.py:384), so one forward yields both the draft verification and
	// the anchor's own successor: row j's logits predict position pos+j+1, so cands[k] is checked
	// against preds[k] with no shift. A queued block is verified straight from the drafter's device tokens (d_draft_tokens holds
	// [anchor, c1 ..]), the greedy argmax in the same queue; h_draft is read after it
	mark( SpecProfile::CHECKPOINT );
	mc.set_spec_snapshot( true );
	mark( SpecProfile::VERIFY );
	int preds[pod::MAX_BATCH];
	bool have_preds = false;
	if ( queued && mc.forward_device( spec_[0].d_draft_tokens(), pod::BatchRows::causal( active + 1, pos, slot ), sampled ? nullptr : preds ) ) {
		have_preds = !sampled;
		std::copy( h_draft_, h_draft_ + M, h_draft );
	}
	else {
		if ( queued ) drafted();
		int block[pod::MAX_BATCH];
		block[0] = anchor;
		for ( int i = 0; i < active; ++i ) block[1 + i] = cands[i];
		if ( sampled ) mc.forward( block, active + 1, pos, slot );
		else {
			mc.forward_sample( block, pod::BatchRows::causal( active + 1, pos, slot ), preds );
			have_preds = true;
		}
	}
	mark( SpecProfile::SAMPLE );
	Candidates cs[pod::MAX_BATCH];
	const bool spool = TargetSpool::get().on();
	if ( sampled ) mc.sample_topk( active + 1, cs );
	else if ( !have_preds ) mc.sample( preds, active + 1 );
	if ( sampled && sp->logprobs >= 0 ) {
		std::copy( cs, cs + active + 1, res.rows );
		res.has_rows = true;
	}
	if ( sampled ) penalize_block( cs, active + 1, *sp, cands );   // row k follows the k drafts before it
	if ( spool && !sampled ) mc.sample_topk( active + 1, cs );
	mark( SpecProfile::REPAIR );
	++prof_.rounds;

	// 5. Acceptance. Greedy: the draft must equal the target's argmax. Sampled: accept with the target's
	// probability of the draft token (speculative sampling against a point-mass proposal), else draw the
	// correction from the target's distribution with that token removed.
	for ( int k = 0; k < active; ++k ) {
		if ( !offered ) ++att_[k];
		if ( sampled ) {
			bool acc = false;
			const int tok = spec_step( cs[k], *sp, cands[k], *rng, &acc );
			if ( !acc ) {
				res.emitted[res.emitted_count++] = tok; // correction token
				break;
			}
		}
		else if ( cands[k] != preds[k] ) {
			res.emitted[res.emitted_count++] = preds[k]; // correction token
			break;
		}
		if ( !offered ) ++hit_[k];
		res.emitted[res.emitted_count++] = cands[k];
		res.accepted++;
	}
	if ( !sampled && !offered && CandLog::get().on() ) {
		constexpr int kTop = models::kDraftTopK;
		float hv[M * kTop];
		int hi[M * kTop];
		backend::set_device( 0 );
		backend::memcpy_sync( hv, spec_[0].merged_final_values_ptr(), sizeof( hv ), backend::Copy::D2H );
		backend::memcpy_sync( hi, spec_[0].merged_final_indices_ptr(), sizeof( hi ), backend::Copy::D2H );
		const int valid = MIN( active, res.accepted + 1 );
		const int32_t head[6] = { static_cast<int32_t>( 0xC0DE0001 ), slot, pos, anchor, active, valid };
		CandLog::get().write( head, sizeof( head ) );
		for ( int k = 0; k < valid; ++k ) {
			const int32_t tk[2] = { cands[k], preds[k] };
			CandLog::get().write( tk, sizeof( tk ) );
			CandLog::get().write( hv + ( k + 1 ) * kTop, kTop * sizeof( float ) );
			CandLog::get().write( hi + ( k + 1 ) * kTop, kTop * sizeof( int ) );
		}
	}
	if ( diag_on_ && !sampled && !offered ) {
		constexpr int kTop = models::kDraftTopK;
		float hv[M * kTop];
		int hi[M * kTop];
		backend::set_device( 0 );
		backend::memcpy_sync( hv, spec_[0].merged_final_values_ptr(), sizeof( hv ), backend::Copy::D2H );
		backend::memcpy_sync( hi, spec_[0].merged_final_indices_ptr(), sizeof( hi ), backend::Copy::D2H );
		for ( int k = 0; k < active && k <= res.accepted; ++k ) {
			// Draft token k is chosen from candidate row k + 1 (row 0 is the anchor and is never scored).
			const int row = k + 1;
			int best = 0;
			bool any = false;
			for ( int j = 0; j < kTop; ++j ) {
				if ( hv[row * kTop + j] > hv[row * kTop + best] ) best = j;
				any = any || ( hi[row * kTop + j] == preds[k] );
			}
			++diag_.seen[k];
			diag_.top1[k] += ( hi[row * kTop + best] == preds[k] ) ? 1 : 0;
			diag_.in_topk[k] += any ? 1 : 0;
			diag_.walk[k] += ( cands[k] == preds[k] ) ? 1 : 0;
		}
	}
	if ( !offered ) observe( res.proposed, res.accepted );
	// rows 0..accepted were verified on the emitted prefix: row k holds the target's logits for position pos + 1 + k
	if ( spool ) for ( int k = 0; k <= res.accepted; ++k ) TargetSpool::get().add( slot, pos + 1 + k, cs[k] );
	// Bonus token: the target's prediction just past the accepted prefix.
	if ( res.accepted == active ) {
		res.emitted[res.emitted_count++] = sampled ? sample_token( cs[active], *sp, *rng ) : preds[active];
	}

	// 6. State repair. The next round expects exactly accepted + 1 rows consumed ([anchor, c1..c_accepted]),
	// which is the snapshot published after row `accepted` of the verify forward. A full accept already
	// leaves the live state there, so only a partial accept copies it in. No re-forward.
	if ( res.accepted < active ) ++prof_.commits;
	if ( res.accepted < active || mc.spec_commit_always() ) mc.commit_spec_rows( slot, 0, res.accepted );
	mc.set_spec_snapshot( false );
	res.next_pos = pos + 1 + res.accepted;
	if ( !offered ) cost_.add( active, impl::now_ms() - t_round );
	if ( !offered && cost_.rounds % 200 == 0 ) {
		char line[256];
		int n = 0;
		for ( int k = 1; k <= 7; ++k ) n += std::snprintf( line + n, sizeof( line ) - n, " %d:%.2f/%d/%.2f", k, cost_.ms[k], cost_.seen[k], reach_[k - 1] );
		LOG_DEBUG( "[spec] round ms / rounds / reach per block size:%s\n", line );
	}
	// Close the round: account the trailing segment and rewind the cursor.
	if ( profile_on_ ) {
		const double now = impl::now_ms();
		prof_cur_->ms[prof_last_] += now - prof_t0_;
		prof_last_ = SpecProfile::DRAFT;
		prof_t0_ = now;
	}
	return res;
}

int DFlash2Runner::joint_max() const {
	// by default four slots (their blocks cut to fit a 16-row forward), or as many whole blocks as a larger verify forward holds
	const int opt = runtime::options().spec_joint_max, whole = ( mc_ != nullptr ? mc_->verify_rows() : pod::MAX_BATCH ) / models::kDraftM;
	return MIN( MAX( opt > 0 ? opt : MAX( 4, whole ), 1 ), pod::MAX_VERIFY / 2 );
}

bool DFlash2Runner::joint() const {
	return per_slot_ && mc_ != nullptr && ( mc_->spec_commit_always() || mc_->spec_joint_rows() );
}

void DFlash2Runner::speculate_joint( int n, const int* slots, const int* anchors, const int* poss, const SamplingParams* const* sps, Rng* const* rngs, SpecResult* out ) {
	constexpr int M = models::kDraftM;
	constexpr int K = M - 1;
	constexpr int kMaxJoint = pod::MAX_VERIFY / 2;   // every block keeps its anchor and one draft token
	ModelCluster& mc = *mc_;
	const auto& meta = mc.metadata();
	const int cap = mc.verify_rows();
	ENGINE_ASSERT( joint() && n >= 1 && n <= kMaxJoint && 2 * n <= cap, "DFlash2Runner::speculate_joint: needs per-slot contexts, a joint commit (journaled or per-row snapshots) and two rows a slot" );
	prof_cur_ = &prof_joint_;
	prof_last_ = SpecProfile::DRAFT;
	prof_t0_ = impl::now_ms();

	// 1. Draft each slot's block in turn. A slot too close to the end of the context for a block takes a round of its own.
	int hd[kMaxJoint][M], active[kMaxJoint], base[kMaxJoint], who[kMaxJoint], k = 0, total = 0;
	bool offered[kMaxJoint] = {};
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( owns( slots[i] ), "DFlash2Runner::speculate_joint: slot does not own the drafter context" );
		if ( poss[i] + K + 2 >= meta.max_seq_len ) {
			out[i] = speculate( slots[i], anchors[i], poss[i], -1.0f, sps[i], rngs[i] );
			continue;
		}
		active[k] = round_block( slots[i], anchors[i], poss[i], -1.0f, hd[k], &offered[k] );
		who[k] = i;
		base[k] = total;
		total += active[k] + 1;
		++k;
	}
	if ( k == 0 ) {
		prof_cur_ = &prof_;
		return;
	}
	// The blocks share one forward of at most the model's verify rows: cut the longest blocks (down to one draft token) until they fit
	while ( total > cap ) {
		int longest = 0;
		for ( int j = 1; j < k; ++j ) longest = active[j] > active[longest] ? j : longest;
		ENGINE_ASSERT( active[longest] > 1, "DFlash2Runner::speculate_joint: the blocks exceed one forward" );
		--active[longest];
		--total;
	}
	for ( int j = 0, b = 0; j < k; ++j ) {
		base[j] = b;
		b += active[j] + 1;
	}

	// 2. One verify forward over [anchor, c1 .. c_active] of every slot, the blocks one after the other
	int vtok[pod::MAX_VERIFY], vslot[pod::MAX_VERIFY], vpos[pod::MAX_VERIFY];
	bool any_sampled = false;
	for ( int j = 0; j < k; ++j ) {
		const int i = who[j];
		vtok[base[j]] = anchors[i];
		for ( int t = 0; t < active[j]; ++t ) vtok[base[j] + 1 + t] = hd[j][1 + t];
		for ( int t = 0; t <= active[j]; ++t ) {
			vslot[base[j] + t] = slots[i];
			vpos[base[j] + t] = poss[i] + t;
		}
		any_sampled = any_sampled || ( sps[i] != nullptr && sps[i]->host() );
	}
	mark( SpecProfile::CHECKPOINT );
	mc.set_spec_snapshot( true );
	mark( SpecProfile::VERIFY );
	mc.forward( vtok, pod::BatchRows::batched( total, vslot, vpos ) );
	mark( SpecProfile::SAMPLE );
	int vpred[pod::MAX_VERIFY];
	Candidates cs[pod::MAX_VERIFY];
	mc.sample( vpred, total );
	const bool spool = TargetSpool::get().on();
	if ( any_sampled || spool ) mc.sample_topk( total, cs );
	mark( SpecProfile::REPAIR );
	++prof_joint_.rounds;

	// 3. Acceptance per slot (as in speculate), then the slot's state is the one after its last accepted row
	for ( int j = 0; j < k; ++j ) {
		const int i = who[j];
		SpecResult& res = out[i];
		res = SpecResult();
		const bool sampled = sps[i] != nullptr && sps[i]->host();
		ENGINE_ASSERT( !sampled || rngs[i] != nullptr, "DFlash2Runner::speculate_joint: sampling needs an Rng" );
		const int* cands = hd[j] + 1;
		const int b = base[j], act = active[j];
		res.proposed = act;
		if ( sampled && sps[i]->logprobs >= 0 ) {
			std::copy( cs + b, cs + b + act + 1, res.rows );
			res.has_rows = true;
		}
		if ( sampled ) penalize_block( cs + b, act + 1, *sps[i], cands );
		for ( int t = 0; t < act; ++t ) {
			if ( !offered[j] ) ++att_[t];
			if ( sampled ) {
				bool acc = false;
				const int tok = spec_step( cs[b + t], *sps[i], cands[t], *rngs[i], &acc );
				if ( !acc ) {
					res.emitted[res.emitted_count++] = tok;
					break;
				}
			}
			else if ( cands[t] != vpred[b + t] ) {
				res.emitted[res.emitted_count++] = vpred[b + t];
				break;
			}
			if ( !offered[j] ) ++hit_[t];
			res.emitted[res.emitted_count++] = cands[t];
			res.accepted++;
		}
		if ( !offered[j] ) observe( res.proposed, res.accepted );
		if ( spool ) for ( int t = 0; t <= res.accepted; ++t ) TargetSpool::get().add( slots[i], poss[i] + 1 + t, cs[b + t] );
		if ( res.accepted == act ) res.emitted[res.emitted_count++] = sampled ? sample_token( cs[b + act], *sps[i], *rngs[i] ) : vpred[b + act];
		if ( res.accepted < act ) ++prof_joint_.commits;
		// a journaled model replays the accepted rows every round; with per-row snapshots a whole accepted block is the slot's state already
		if ( mc.spec_commit_always() ) mc.commit_spec_rows( slots[i], b, b + res.accepted );
		else if ( res.accepted < act ) mc.commit_spec_row( slots[i], b + res.accepted );
		res.next_pos = poss[i] + 1 + res.accepted;
	}
	mc.set_spec_snapshot( false );
	if ( profile_on_ ) {
		const double now = impl::now_ms();
		prof_joint_.ms[prof_last_] += now - prof_t0_;
		prof_last_ = SpecProfile::DRAFT;
		prof_t0_ = now;
	}
	prof_cur_ = &prof_;
}

// Closes the segment that began at the previous mark, attributing it to the stage just finished, and
// arms the clock for `stage`. Only accumulates when profiling is on.
void DFlash2Runner::mark( SpecProfile::Stage stage ) {
	if ( !profile_on_ ) return;
	const double now = impl::now_ms();
	if ( stage != prof_last_ ) prof_cur_->ms[prof_last_] += now - prof_t0_;
	prof_last_ = stage;
	prof_t0_ = now;
}

void DFlash2Runner::profile_dump() {
	static const char* names[SpecProfile::COUNT] = {
		"draft(backbone+head+merge)", "walk(gate+lattice)", "snapshot_on", "verify_fwd", "sample(sync+merge)", "accept+commit"
	};
	for ( SpecProfile* p : { &prof_, &prof_joint_ } ) {
		const int n = p->rounds;
		if ( p == &prof_joint_ && n == 0 ) continue;
		double total = 0.0;
		for ( int i = 0; i < SpecProfile::COUNT; ++i ) total += p->ms[i];
		LOG_INFO( "\n--- speculative round profile%s: %d rounds, %d commits (%.0f%%) ---\n", p == &prof_joint_ ? " (joint rounds)" : "",
			n, p->commits, n ? 100.0 * p->commits / n : 0.0 );
		for ( int i = 0; i < SpecProfile::COUNT; ++i ) {
			LOG_INFO( "%-26s %8.2f ms total  %7.3f ms/round  %5.1f%%\n", names[i], p->ms[i],
				n ? p->ms[i] / n : 0.0, total > 0.0 ? 100.0 * p->ms[i] / total : 0.0 );
		}
		LOG_INFO( "%-26s %8.2f ms total  %7.3f ms/round\n", "TOTAL", total, n ? total / n : 0.0 );
		*p = SpecProfile{};
	}
	std::fflush( stdout );
}

} // namespace engine::runtime
