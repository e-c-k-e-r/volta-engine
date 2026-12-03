#include <chrono>
#include <cmath>
#include <algorithm>
#include "engine/runtime/dspark_runner.h"
#include "engine/runtime/cluster.h"
#include "engine/runtime/options.h"
#include "engine/core/log.h"

namespace engine::runtime {

bool DSparkRunner::init( ModelCluster& mc, bool dfly2 ) {
	mc_ = &mc;
	dfly2_ = dfly2;
	block_ = dfly2 ? mc.model( 0 ).dfly2_block() - 1 : mc.model( 0 ).dspark_block();
	ENGINE_ASSERT( block_ >= 1 && block_ <= 7, "DSparkRunner: the drafter's block must be 1 to 7 tokens" );
	conf_th_ = static_cast<float>( runtime::options().dspark_conf );
	LOG_INFO( "%s speculator: blocks of %d tokens, confidence threshold %.2f\n", dfly2_ ? "DFly2" : "DSpark", block_, conf_th_ );
	return true;
}

void DSparkRunner::claim( int slot ) {
	ENGINE_ASSERT( slot >= 0 && slot < kMaxSlots, "DSparkRunner::claim: slot out of range" );
	st_[slot] = SlotState();
	st_[slot].owned = true;
}

void DSparkRunner::release( int slot ) {
	if ( slot >= 0 && slot < kMaxSlots ) st_[slot] = SlotState();
}

void DSparkRunner::offer_draft( int slot, const int* tokens, int n ) {
	if ( !owns( slot ) ) return;
	SlotState& S = st_[slot];
	S.n = n < 0 ? 0 : n > 7 ? 7 : n;
	for ( int i = 0; i < S.n; ++i ) S.tok[i] = tokens[i];
}

// The taps of a resumed prefill start at its first position
void DSparkRunner::on_prefill_chunk( int slot, const int* tokens, int rows, int pos0 ) {
	( void ) tokens;
	( void ) rows;
	if ( !owns( slot ) ) return;
	SlotState& S = st_[slot];
	S.stale = false;
	if ( S.fresh ) {
		S.fresh = false;
		S.valid_from = pos0;
		S.ingested = pos0;
	}
}

// The taps of the last WINDOW positions before `tokens` are back in the ring: the window KV is derived from them at the first round
void DSparkRunner::on_restore( int slot, int tokens ) {
	if ( !owns( slot ) ) return;
	SlotState& S = st_[slot];
	S.stale = true;
	S.fresh = false;
	S.valid_from = MAX( 0, tokens - 128 );
	S.ingested = S.valid_from;
}

void DSparkRunner::step_stats( int* attempts, int* hits ) const {
	for ( int i = 0; i < 8; ++i ) {
		attempts[i] = att_[i];
		hits[i] = hit_[i];
	}
}

void DSparkRunner::profile_dump() {
	if ( rounds_ == 0 ) return;
	LOG_INFO( "DSpark: %ld rounds, %ld drafted (%.1f ms each), %ld from an offer, %ld proposed, %ld accepted (%.2f per round), verify %.1f ms per round\n", rounds_, drafted_rounds_,
		drafted_rounds_ ? draft_ms_ / drafted_rounds_ : 0.0, offered_rounds_, proposed_, accepted_, static_cast<double>( accepted_ ) / rounds_, verify_ms_ / rounds_ );
	char line[160] = {};
	int at = 0;
	for ( int i = 0; i < block_ && i < 8 && at < 140; ++i ) at += std::snprintf( line + at, sizeof( line ) - at, " %.2f", att_[i] ? static_cast<double>( hit_[i] ) / att_[i] : 0.0 );
	LOG_INFO( "DSpark: draft token k accepted given k - 1 were (rate per position):%s\n", line );
	if ( dfly2_ ) {
		const auto& t = mc_->dfly2_timing();
		if ( t.drafts > 0 && t.step_count > 0 )
			LOG_INFO( "DSpark: DFly2 draft, per draft: backbone %.2f ms, steps %.2f ms (%.2f a step, %.2f steps), merge after each step %.3f ms\n", t.backbone / t.drafts, t.steps / t.drafts,
				t.steps / t.step_count, static_cast<double>( t.step_count ) / t.drafts, t.merge / t.step_count );
		char cal[320] = {};
		int cat = 0;
		for ( int b = 0; b < 10 && cat < 290; ++b ) if ( calib_n_[b] ) cat += std::snprintf( cal + cat, sizeof( cal ) - cat, " %d0%%:%.2f(%ld)", b, static_cast<double>( calib_hit_[b] ) / calib_n_[b], calib_n_[b] );
		LOG_INFO( "DSpark: block right up to a slot, by the drafter's probability of it (probability tenth: share that held (slots)):%s\n", cal );
	}
}

SpecResult DSparkRunner::speculate( int slot, int anchor, int pos, float depth_threshold, const SamplingParams* sp, Rng* rng ) {
	ENGINE_ASSERT( owns( slot ), "DSparkRunner::speculate: slot does not own the speculator" );
	SlotState& S = st_[slot];
	ModelCluster& mc = *mc_;
	SpecResult res;
	const bool sampled = sp != nullptr && sp->host();
	ENGINE_ASSERT( !sampled || rng != nullptr, "DSparkRunner::speculate: sampling needs an Rng" );
	const int room = mc.metadata().max_seq_len - pos - 2;
	int active = MIN( S.n, room );
	int cands[8];
	float dconf[8] = {};
	const auto t0 = std::chrono::steady_clock::now();
	if ( active >= 1 ) {
		for ( int i = 0; i < active; ++i ) cands[i] = S.tok[i];
		++offered_rounds_;
	}
	else if ( room >= block_ + 1 && pos >= 1 && !( dfly2_ && S.stale ) ) {
		int drafts[8] = {};
		float conf[8] = {};
		int n = 0;
		if ( dfly2_ ) {
			// a round's length follows the drafter's own confidence: slots stop once the chance that the block is right that far falls below the depth
			const float depth = depth_threshold > 0.0f ? depth_threshold : static_cast<float>( runtime::options().spec_depth );
			n = mc.dfly2_draft( slot, pos, anchor, drafts, conf, depth );
			for ( int i = 0; i < block_; ++i ) dconf[i] = conf[i];
		}
		else {
			mc.dspark_draft( slot, pos, MAX( S.ingested, S.valid_from ), S.valid_from, anchor, drafts, conf );
			S.ingested = pos;
			while ( n < block_ && 1.0f / ( 1.0f + std::exp( -conf[n] ) ) >= conf_th_ ) ++n;
		}
		for ( int i = 0; i < n; ++i ) cands[i] = drafts[i];
		active = n;
		++drafted_rounds_;
		draft_ms_ += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
	}
	S.n = 0;
	++rounds_;
	if ( active < 1 ) {
		// nothing worth verifying: one plain step
		S.stale = false;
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
	proposed_ += active;
	// Batched verify of [anchor, d0 .. d_{active-1}] at [pos, pos + active]: row j's logits predict position pos + j + 1
	const auto t1 = std::chrono::steady_clock::now();
	int block[pod::MAX_BATCH];
	block[0] = anchor;
	for ( int i = 0; i < active; ++i ) block[1 + i] = cands[i];
	// Recurrent layers (GLM's KDA) step through every verified row: they publish per-row state to repair from
	const bool repair = mc.has_spec_state();
	if ( repair ) mc.set_spec_snapshot( true );
	mc.forward( block, active + 1, pos, slot );
	int preds[pod::MAX_BATCH];
	Candidates cs[pod::MAX_BATCH];
	if ( sampled ) mc.sample_topk( active + 1, cs );
	else mc.sample( preds, active + 1 );
	if ( sampled && sp->logprobs >= 0 ) {
		std::copy( cs, cs + active + 1, res.rows );
		res.has_rows = true;
	}
	if ( sampled ) penalize_block( cs, active + 1, *sp, cands );   // row k follows the k drafts before it
	verify_ms_ += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t1 ).count();
	for ( int k = 0; k < active; ++k ) {
		++att_[k];
		if ( sampled ) {
			bool acc = false;
			const int tok = spec_step( cs[k], *sp, cands[k], *rng, &acc );
			if ( !acc ) {
				res.emitted[res.emitted_count++] = tok;
				break;
			}
		}
		else if ( cands[k] != preds[k] ) {
			res.emitted[res.emitted_count++] = preds[k];
			break;
		}
		++hit_[k];
		res.emitted[res.emitted_count++] = cands[k];
		res.accepted++;
	}
	if ( res.accepted == active ) res.emitted[res.emitted_count++] = sampled ? sample_token( cs[active], *sp, *rng ) : preds[active];
	if ( dfly2_ ) {
		float reach = 1.0f;
		for ( int k = 1; k <= active; ++k ) {
			reach *= dconf[k - 1];
			const int b = std::min( 9, static_cast<int>( reach * 10.0f ) );
			++calib_n_[b];
			if ( res.accepted >= k ) ++calib_hit_[b];
		}
	}
	accepted_ += res.accepted;
	// State repair: the next round expects exactly accepted + 1 rows consumed ([anchor, c1 .. c_accepted])
	if ( repair ) {
		if ( res.accepted < active || mc.spec_commit_always() ) mc.commit_spec_rows( slot, 0, res.accepted );
		mc.set_spec_snapshot( false );
	}
	res.next_pos = pos + 1 + res.accepted;
	return res;
}

bool DSparkRunner::joint() const {
	// a model with recurrent state (GLM's KDA layers) needs the verify to journal its rows and every round to commit each slot's accepted ones
	return dfly2_ && mc_ != nullptr && ( !mc_->has_spec_state() || mc_->spec_commit_always() );
}

int DSparkRunner::joint_max() const {
	return std::min( std::max( runtime::options().spec_joint_max, 1 ), pod::MAX_BATCH / 2 );
}

void DSparkRunner::speculate_joint( int n, const int* slots, const int* anchors, const int* poss, const SamplingParams* const* sps, Rng* const* rngs, SpecResult* out ) {
	ENGINE_ASSERT( joint() && n >= 1 && n <= pod::MAX_BATCH, "DSparkRunner::speculate_joint: DFly2 rounds only, and on a model with recurrent state only with a verify journal" );
	ModelCluster& mc = *mc_;
	const float depth = static_cast<float>( runtime::options().spec_depth );
	const int max_seq = mc.metadata().max_seq_len;
	// 1. Draft each slot's block in turn (the drafter's scratch is shared); a slot too close to the end of the context takes a round of its own
	int hd[pod::MAX_BATCH][8] = {}, active[pod::MAX_BATCH], base[pod::MAX_BATCH], who[pod::MAX_BATCH], k = 0, total = 0;
	float dconf[pod::MAX_BATCH][8] = {};
	bool offered[pod::MAX_BATCH] = {};
	const auto t0 = std::chrono::steady_clock::now();
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( owns( slots[i] ), "DSparkRunner::speculate_joint: slot does not own the speculator" );
		SlotState& S = st_[slots[i]];
		const int room = max_seq - poss[i] - 2;
		if ( room < block_ + 1 || poss[i] < 1 ) {
			out[i] = speculate( slots[i], anchors[i], poss[i], -1.0f, sps[i], rngs[i] );
			continue;
		}
		int drafts[8] = {};
		float conf[8] = {};
		int act = 0;
		if ( S.n >= 1 ) {
			act = std::min( S.n, room );
			for ( int t = 0; t < act; ++t ) drafts[t] = S.tok[t];
			offered[k] = true;
			++offered_rounds_;
		}
		else if ( !S.stale ) {
			act = mc.dfly2_draft( slots[i], poss[i], anchors[i], drafts, conf, depth );
			++drafted_rounds_;
			for ( int t = 0; t < block_; ++t ) dconf[k][t] = conf[t];
		}
		S.stale = false;   // a block of the anchor alone is the plain step that records the row
		S.n = 0;
		for ( int t = 0; t < act; ++t ) hd[k][t] = drafts[t];
		active[k] = act;
		who[k] = i;
		total += act + 1;
		++k;
	}
	if ( k == 0 ) return;
	draft_ms_ += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count();
	// the blocks share one forward of at most MAX_BATCH rows: cut the longest ones (down to the anchor alone) until they fit
	while ( total > pod::MAX_BATCH ) {
		int longest = 0;
		for ( int j = 1; j < k; ++j ) longest = active[j] > active[longest] ? j : longest;
		ENGINE_ASSERT( active[longest] > 0, "DSparkRunner::speculate_joint: the blocks exceed one forward" );
		--active[longest];
		--total;
	}
	for ( int j = 0, b = 0; j < k; ++j ) {
		base[j] = b;
		b += active[j] + 1;
	}
	// 2. One verify forward over [anchor, c1 .. c_active] of every slot, the blocks one after the other
	const auto t1 = std::chrono::steady_clock::now();
	int vtok[pod::MAX_BATCH], vslot[pod::MAX_BATCH], vpos[pod::MAX_BATCH];
	bool any_sampled = false;
	for ( int j = 0; j < k; ++j ) {
		const int i = who[j];
		vtok[base[j]] = anchors[i];
		for ( int t = 0; t < active[j]; ++t ) vtok[base[j] + 1 + t] = hd[j][t];
		for ( int t = 0; t <= active[j]; ++t ) {
			vslot[base[j] + t] = slots[i];
			vpos[base[j] + t] = poss[i] + t;
		}
		any_sampled = any_sampled || ( sps[i] != nullptr && sps[i]->host() );
	}
	const bool repair = mc.has_spec_state();
	if ( repair ) mc.set_spec_snapshot( true );
	mc.forward( vtok, pod::BatchRows::batched( total, vslot, vpos ) );
	int vpred[pod::MAX_BATCH];
	Candidates cs[pod::MAX_BATCH];
	mc.sample( vpred, total );
	if ( any_sampled ) mc.sample_topk( total, cs );
	verify_ms_ += std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t1 ).count();
	// 3. Acceptance per slot, as in speculate
	for ( int j = 0; j < k; ++j ) {
		const int i = who[j];
		SpecResult& res = out[i];
		res = SpecResult();
		const bool sampled = sps[i] != nullptr && sps[i]->host();
		ENGINE_ASSERT( !sampled || rngs[i] != nullptr, "DSparkRunner::speculate_joint: sampling needs an Rng" );
		const int* cands = hd[j];
		const int b = base[j], act = active[j];
		++rounds_;
		res.proposed = act;
		proposed_ += act;
		if ( sampled && sps[i]->logprobs >= 0 ) {
			std::copy( cs + b, cs + b + act + 1, res.rows );
			res.has_rows = true;
		}
		if ( sampled ) penalize_block( cs + b, act + 1, *sps[i], cands );
		for ( int t = 0; t < act; ++t ) {
			++att_[t];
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
			++hit_[t];
			res.emitted[res.emitted_count++] = cands[t];
			res.accepted++;
		}
		if ( res.accepted == act ) res.emitted[res.emitted_count++] = sampled ? sample_token( cs[b + act], *sps[i], *rngs[i] ) : vpred[b + act];
		if ( !offered[j] ) {
			float reach = 1.0f;
			for ( int t = 1; t <= act; ++t ) {
				reach *= dconf[j][t - 1];
				const int bk = std::min( 9, static_cast<int>( reach * 10.0f ) );
				++calib_n_[bk];
				if ( res.accepted >= t ) ++calib_hit_[bk];
			}
		}
		accepted_ += res.accepted;
		if ( repair ) mc.commit_spec_rows( slots[i], b, b + res.accepted );   // the slot's state is the one after its last accepted row
		res.next_pos = poss[i] + 1 + res.accepted;
	}
	if ( repair ) mc.set_spec_snapshot( false );
}

} // namespace engine::runtime
