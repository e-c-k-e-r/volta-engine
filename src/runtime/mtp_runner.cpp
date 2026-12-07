#include <chrono>
#include <algorithm>
#include "engine/runtime/mtp_runner.h"
#include "engine/runtime/cluster.h"
#include "engine/runtime/options.h"
#include "engine/core/log.h"

namespace engine::runtime {

namespace {
constexpr int kHalf = models::kDraftM + 1;   // rows per half of the model's saved-hidden buffer
}

bool MtpRunner::init( ModelCluster& mc ) {
	mc_ = &mc;
	depth_ = MIN( MAX( runtime::options().mtp_depth, 1 ), models::kDraftM - 1 );
	LOG_INFO( "MTP speculator: depth %d\n", depth_ );
	if ( const int c = runtime::options().sparse_head; c > 0 ) {
		if ( mc.sparse_head_cap() == 0 ) LOG_WARN( "sparse_head: this model has no sparse drafter head; option ignored\n" );
		else {
			SparseHeadPolicy::Params p;
			p.capacity = c;
			p.interval = runtime::options().sparse_head_interval;
			sh_.init( mc.metadata().vocab_size, p );
			if ( sh_.load( runtime::options().sparse_head_file.c_str() ) ) LOG_INFO( "MTP speculator: sparse head token counts read from %s\n", runtime::options().sparse_head_file.c_str() );
			LOG_INFO( "MTP speculator: sparse drafter head of up to %d columns, rebuilt every %d generated tokens\n", c, p.interval );
		}
	}
	return true;
}

void MtpRunner::shutdown() {
	if ( sh_.active() && !runtime::options().sparse_head_file.empty() ) {
		if ( sh_.save( runtime::options().sparse_head_file.c_str() ) ) LOG_INFO( "MTP speculator: sparse head token counts saved to %s\n", runtime::options().sparse_head_file.c_str() );
	}
	mc_ = nullptr;
}

// Round start: extract a new subset when due, and choose the head the draft steps use
bool MtpRunner::sparse_round_begin() {
	if ( !sh_.active() ) return false;
	if ( sh_.rebuild_due() ) {
		const auto t0 = std::chrono::steady_clock::now();
		const std::vector<int> kept = mc_->sparse_head_set( sh_.ranked() );
		sh_.set_subset( kept );
		sh_cur_ = false;   // a new subset leaves the models on the full head
		LOG_INFO( "[mtp] sparse head: %d columns extracted in %.0f ms (miss rate %.3f, draft step %.3f ms full / %.3f ms sparse)\n", static_cast<int>( kept.size() ),
			std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count(), sh_.miss_rate(), sh_.full_step_ms(), sh_.sparse_step_ms() );
	}
	const bool use = sh_.use_sparse() || ( runtime::options().sparse_head_force && sh_.subset_size() > 0 );
	if ( use != sh_cur_ ) {
		mc_->sparse_head_use( use );
		sh_cur_ = use;
	}
	return use;
}

void MtpRunner::sparse_round_end( bool sparse, const SpecResult* res, int n, double draft_ms, int draft_steps, double round_ms ) {
	if ( !sh_.active() ) return;
	for ( int i = 0; i < n; ++i )
		for ( int t = 0; t < res[i].emitted_count; ++t ) sh_.observe_generated( res[i].emitted[t] );
	if ( draft_steps > 0 ) sh_.draft_step_time( sparse, draft_ms / draft_steps );
	if ( sh_.save_due() ) sh_.save( runtime::options().sparse_head_file.c_str() );
	sh_.round_time( round_ms, draft_steps );
}

void MtpRunner::claim( int slot ) {
	ENGINE_ASSERT( slot >= 0 && slot < kMaxSlots, "MtpRunner::claim: slot out of range" );
	st_[slot] = SlotState();
	st_[slot].owned = true;
}

void MtpRunner::release( int slot ) {
	if ( slot >= 0 && slot < kMaxSlots ) st_[slot] = SlotState();
}

void MtpRunner::step_stats( int* attempts, int* hits ) const {
	for ( int i = 0; i < 8; ++i ) {
		attempts[i] = att_[i];
		hits[i] = hit_[i];
	}
}

// Brings the head's KV along with a prompt: rows for the positions of this chunk (and the previous chunk's last position, whose
// hidden was kept), the chunk's own last hidden becomes the pending row.
void MtpRunner::on_prefill_chunk( int slot, const int* tokens, int count, int pos0 ) {
	if ( !owns( slot ) || count < 1 ) return;
	sh_.observe_prompt( tokens, count );
	SlotState& S = st_[slot];
	const int off = hist_off( slot );
	const int other = kHalf - S.hist_base;
	mc_->mtp_save_hist( count - 1, 1, off + other );   // before the step, which reuses the target's hidden rows as scratch
	const bool carry = S.pend_n == 1 && S.pend_pos == pos0 - 1;
	const int rows = carry ? count : count - 1;
	if ( rows >= 1 ) {
		mc_->mtp_step( slot, carry ? pos0 - 1 : pos0, rows, carry ? tokens : tokens + 1, carry ? 1 : 0, off + S.hist_base, false );
	}
	S.hist_base = other;
	S.pend_pos = pos0 + count - 1;
	S.pend_n = 1;
}

// A plain decode step of the slot (speculation is paused): feed the previous position's row now that its following token
// is known, and keep this step's hidden as the pending row.
void MtpRunner::on_dense_row( int slot, int token, int pos, int row ) {
	if ( !owns( slot ) ) return;
	SlotState& S = st_[slot];
	const int off = hist_off( slot );
	const int other = kHalf - S.hist_base;
	mc_->mtp_save_hist( row, 1, off + other );
	if ( S.pend_n == 1 && S.pend_pos + 1 == pos ) mc_->mtp_step( slot, S.pend_pos, 1, &token, 2, off + S.hist_base, false );
	S.hist_base = other;
	S.pend_pos = pos;
	S.pend_n = 1;
}

void MtpRunner::offer_draft( int slot, const int* tokens, int n ) {
	if ( !owns( slot ) ) return;
	SlotState& S = st_[slot];
	S.offer_n = MIN( MAX( n, 0 ), models::kDraftM - 1 );
	for ( int i = 0; i < S.offer_n; ++i ) S.offer_tok[i] = tokens[i];
}

SpecResult MtpRunner::speculate( int slot, int anchor, int pos, float depth_threshold, const SamplingParams* sp, Rng* rng ) {
	( void ) depth_threshold;
	ENGINE_ASSERT( owns( slot ), "MtpRunner::speculate: slot does not own the speculator" );
	SlotState& S = st_[slot];
	const int off = hist_off( slot );
	ModelCluster& mc = *mc_;
	const auto& meta = mc.metadata();
	SpecResult res;
	const bool sampled = sp != nullptr && sp->host();
	ENGINE_ASSERT( !sampled || rng != nullptr, "MtpRunner::speculate: sampling needs an Rng" );

	int active = MIN( depth_, meta.max_seq_len - pos - 2 );
	const int offered = MIN( S.offer_n, meta.max_seq_len - pos - 2 );
	S.offer_n = 0;
	if ( S.pend_n < 1 || S.pend_pos + S.pend_n != pos || active < 1 ) {
		// No pending hidden to draft from (cold start, a restored prefix, or no room): one plain target step for the anchor, which
		// leaves its hidden as the pending row of the next round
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
		S.hist_base = kHalf - S.hist_base;
		mc.mtp_save_hist( 0, 1, off + S.hist_base );
		S.pend_pos = pos;
		S.pend_n = 1;
		return res;
	}

	// 1. Catch-up over the pending rows (true hidden), the last of which takes the anchor as its following token; its output
	// predicts the successor of the anchor. Then chain the head on its own output for the rest of the block.
	int toks[models::kDraftM + 1];
	for ( int j = 0; j < S.pend_n - 1; ++j ) toks[j] = S.pend_tok[j];
	toks[S.pend_n - 1] = anchor;
	const int catch_rows = S.pend_n;
	const bool sparse = sparse_round_begin();
	const auto t_round = std::chrono::steady_clock::now();
	// A draft step costs about as much as 1/6 of a token; stop chaining once the chance that the block is still alive drops below that. The
	// survival estimate does not depend on the drafted tokens, so the round's length is known before the first step and the chain runs on the device.
	constexpr float kMinSurvival = 0.3f;
	float alive = 1.0f;
	int drafted = 1;
	for ( int k = 1; k < active; ++k ) {
		alive *= cond_[k - 1];
		if ( alive < kMinSurvival ) break;
		++drafted;
	}
	int cands[pod::MAX_BATCH];
	auto t_catch = std::chrono::steady_clock::now();
	if ( offered >= 1 ) {
		// an offered draft: the head only catches up over the pending rows (its KV of those positions), and the offer is verified as a chain would be
		mc.mtp_step( slot, S.pend_pos, S.pend_n, toks, 2, off + S.hist_base, false );
		for ( int i = 0; i < offered; ++i ) cands[i] = S.offer_tok[i];
		drafted = offered;
		t_catch = std::chrono::steady_clock::now();
	}
	else if ( !mc.mtp_chain( slot, S.pend_pos, S.pend_n, toks, off + S.hist_base, pos, drafted, cands ) ) {
		mc.mtp_step( slot, S.pend_pos, S.pend_n, toks, 2, off + S.hist_base, true );
		cands[0] = mc.sample_one();
		t_catch = std::chrono::steady_clock::now();
		for ( int k = 1; k < drafted; ++k ) {
			mc.mtp_step( slot, pos - 1 + k, 1, &cands[k - 1], 3, 0, true );
			cands[k] = mc.sample_one();
		}
	}
	else t_catch = t_round;   // the chain runs the catch-up with the steps: its time counts as draft time
	active = drafted;
	res.proposed = active;
	const auto t_draft = std::chrono::steady_clock::now();

	// 2. Batched verify of [anchor, c0 .. c_{active-1}] at [pos, pos + active]: row j's logits predict position pos + j + 1
	int block[pod::MAX_BATCH];
	block[0] = anchor;
	for ( int i = 0; i < active; ++i ) block[1 + i] = cands[i];
	mc.set_spec_snapshot( true );
	int preds[pod::MAX_BATCH];
	Candidates cs[pod::MAX_BATCH];
	if ( sampled ) {
		mc.forward( block, active + 1, pos, slot );
		mc.sample_topk( active + 1, cs );
	}
	else mc.forward_sample( block, pod::BatchRows::causal( active + 1, pos, slot ), preds );
	if ( sampled && sp->logprobs >= 0 ) {
		std::copy( cs, cs + active + 1, res.rows );
		res.has_rows = true;
	}
	if ( sampled ) penalize_block( cs, active + 1, *sp, cands );   // row k follows the k drafts before it

	const auto t_verify = std::chrono::steady_clock::now();
	// 3. Acceptance (see DFlash2Runner::speculate)
	for ( int k = 0; k < active; ++k ) {
		if ( offered < 1 ) ++att_[k];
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
		if ( offered < 1 ) ++hit_[k];
		res.emitted[res.emitted_count++] = cands[k];
		res.accepted++;
	}
	if ( res.accepted == active ) {
		res.emitted[res.emitted_count++] = sampled ? sample_token( cs[active], *sp, *rng ) : preds[active];
	}

	// Survival of draft step k given that the steps before it were accepted (observed only where it was reached; the head's own chains only)
	constexpr float kEma = 0.2f;
	if ( offered < 1 )
		for ( int k = 0; k <= res.accepted && k < active; ++k ) cond_[k] = ( 1.0f - kEma ) * cond_[k] + kEma * ( k < res.accepted ? 1.0f : 0.0f );

	// 4. Keep the committed rows' hidden for the next round's catch-up; repair the recurrent state when a draft was rejected
	S.hist_base = kHalf - S.hist_base;
	mc.mtp_save_hist( 0, res.accepted + 1, off + S.hist_base );
	S.pend_pos = pos;
	S.pend_n = res.accepted + 1;
	for ( int j = 0; j < res.accepted; ++j ) S.pend_tok[j] = cands[j];
	if ( res.accepted < active ) mc.commit_spec_row( slot, res.accepted );
	mc.set_spec_snapshot( false );
	res.next_pos = pos + 1 + res.accepted;
	{
		const auto t_end = std::chrono::steady_clock::now();
		auto ms = []( auto a, auto b ) { return std::chrono::duration<double, std::milli>( b - a ).count(); };
		LOG_DEBUG( "[mtp] round: catch-up %.1f ms (%d rows), %d draft steps %.1f ms, verify %.1f ms, tail %.1f ms; accepted %d of %d\n", ms( t_round, t_catch ), catch_rows, active - 1,
			ms( t_catch, t_draft ), ms( t_draft, t_verify ), ms( t_verify, t_end ), res.accepted, active );
	}
	sparse_round_end( sparse, &res, 1, std::chrono::duration<double, std::milli>( t_draft - t_catch ).count(), offered >= 1 ? 0 : active - 1,
		std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_round ).count() );
	return res;
}

bool MtpRunner::joint() const {
	return mc_ != nullptr && mc_->mtp_joint();
}

// A round for several slots: one catch-up step over all their pending rows, one draft-chain step per depth for all of them, and one verify
// forward over their blocks (mixed-slot rows; the recurrent states are snapshotted per row and committed per slot). Slots without a pending
// hidden (cold start, a restored prefix) take their plain step through speculate().
void MtpRunner::speculate_joint( int n, const int* slots, const int* anchors, const int* poss, const SamplingParams* const* sps, Rng* const* rngs, SpecResult* out ) {
	ModelCluster& mc = *mc_;
	const auto& meta = mc.metadata();
	ENGINE_ASSERT( n >= 1 && n <= kMaxSlots, "MtpRunner::speculate_joint: slot count out of range" );
	int J[kMaxSlots], k = 0, catch_rows = 0, depth = depth_;
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( owns( slots[i] ), "MtpRunner::speculate_joint: slot does not own the speculator" );
		const SlotState& S = st_[slots[i]];
		const int active = MIN( depth_, meta.max_seq_len - poss[i] - 2 );
		if ( S.pend_n >= 1 && S.pend_pos + S.pend_n == poss[i] && active >= 1 && S.offer_n == 0 ) {   // (a slot with an offered draft runs on its own)
			J[k++] = i;
			catch_rows += S.pend_n;
			depth = MIN( depth, active );
		}
		else out[i] = SpecResult();
	}
	// Block rows: k blocks of depth + 1 in one forward
	depth = MIN( depth, pod::MAX_BATCH / MAX( 1, k ) - 1 );
	const bool joint_ok = k >= 2 && depth >= 1 && catch_rows <= pod::MAX_BATCH;
	for ( int i = 0; i < n; ++i ) {
		bool in_joint = false;
		for ( int j = 0; j < k && joint_ok; ++j ) in_joint = in_joint || J[j] == i;
		if ( !in_joint ) out[i] = speculate( slots[i], anchors[i], poss[i], -1.0f, sps[i], rngs[i] );
	}
	if ( !joint_ok ) return;

	// 1. catch-up over every slot's pending rows (true hidden); the last row of a run takes the anchor as its following token and predicts its successor
	pod::BatchRows crows;
	crows.count = catch_rows;
	int ctok[pod::MAX_BATCH], csrc[pod::MAX_BATCH], cout_rows[kMaxSlots], r = 0;
	for ( int j = 0; j < k; ++j ) {
		const int i = J[j];
		SlotState& S = st_[slots[i]];
		for ( int t = 0; t < S.pend_n; ++t, ++r ) {
			crows.slot[r] = slots[i];
			crows.pos[r] = S.pend_pos + t;
			ctok[r] = ( t < S.pend_n - 1 ) ? S.pend_tok[t] : anchors[i];
			csrc[r] = hist_off( slots[i] ) + S.hist_base + t;
		}
		cout_rows[j] = r - 1;
	}
	const bool sparse = sparse_round_begin();
	const auto t_round = std::chrono::steady_clock::now();
	mc.mtp_gather_hist( csrc, catch_rows );
	mc.mtp_step_rows( crows, ctok, 4, 0, cout_rows, k );
	int cands[kMaxSlots][pod::MAX_BATCH], preds[pod::MAX_BATCH];
	mc.sample( preds, k );
	for ( int j = 0; j < k; ++j ) cands[j][0] = preds[j];
	const auto t_catch = std::chrono::steady_clock::now();

	// 2. chain the head on its own output for the rest of the block (the depth is the same for every slot: the survival estimate is shared)
	constexpr float kMinSurvival = 0.3f;
	float alive = 1.0f;
	int drafted = 1;
	int ident[kMaxSlots];
	for ( int j = 0; j < k; ++j ) ident[j] = j;
	for ( int step = 1; step < depth; ++step ) {
		alive *= cond_[step - 1];
		if ( alive < kMinSurvival ) break;
		pod::BatchRows drows;
		drows.count = k;
		int dtok[kMaxSlots];
		for ( int j = 0; j < k; ++j ) {
			drows.slot[j] = slots[J[j]];
			drows.pos[j] = poss[J[j]] - 1 + step;
			dtok[j] = cands[j][step - 1];
		}
		mc.mtp_step_rows( drows, dtok, 3, 0, ident, k );
		mc.sample( preds, k );
		for ( int j = 0; j < k; ++j ) cands[j][step] = preds[j];
		++drafted;
	}
	depth = drafted;
	const auto t_draft = std::chrono::steady_clock::now();

	// 3. one verify forward over [anchor, c0 .. c_{depth-1}] of every slot
	const int B = depth + 1, total = k * B;
	int vtok[pod::MAX_BATCH], vslot[pod::MAX_BATCH], vpos[pod::MAX_BATCH];
	bool any_sampled = false;
	for ( int j = 0; j < k; ++j ) {
		const int i = J[j];
		vtok[j * B] = anchors[i];
		for ( int t = 0; t < depth; ++t ) vtok[j * B + 1 + t] = cands[j][t];
		for ( int t = 0; t < B; ++t ) {
			vslot[j * B + t] = slots[i];
			vpos[j * B + t] = poss[i] + t;
		}
		any_sampled = any_sampled || ( sps[i] != nullptr && sps[i]->host() );
	}
	mc.set_spec_snapshot( true );
	mc.forward( vtok, pod::BatchRows::batched( total, vslot, vpos ) );
	int vpred[pod::MAX_BATCH];
	Candidates cs[pod::MAX_BATCH];
	mc.sample( vpred, total );
	if ( any_sampled ) mc.sample_topk( total, cs );

	// 4. acceptance per slot (see speculate)
	for ( int j = 0; j < k; ++j ) {
		const int i = J[j];
		SpecResult& res = out[i];
		res = SpecResult();
		const bool sampled = sps[i] != nullptr && sps[i]->host();
		ENGINE_ASSERT( !sampled || rngs[i] != nullptr, "MtpRunner::speculate_joint: sampling needs an Rng" );
		const int base = j * B;
		res.proposed = depth;
		if ( sampled && sps[i]->logprobs >= 0 ) {
			std::copy( cs + base, cs + base + depth + 1, res.rows );
			res.has_rows = true;
		}
		if ( sampled ) penalize_block( cs + base, depth + 1, *sps[i], cands[j] );
		for ( int t = 0; t < depth; ++t ) {
			++att_[t];
			if ( sampled ) {
				bool acc = false;
				const int tok = spec_step( cs[base + t], *sps[i], cands[j][t], *rngs[i], &acc );
				if ( !acc ) {
					res.emitted[res.emitted_count++] = tok;
					break;
				}
			}
			else if ( cands[j][t] != vpred[base + t] ) {
				res.emitted[res.emitted_count++] = vpred[base + t];
				break;
			}
			++hit_[t];
			res.emitted[res.emitted_count++] = cands[j][t];
			res.accepted++;
		}
		if ( res.accepted == depth ) {
			res.emitted[res.emitted_count++] = sampled ? sample_token( cs[base + depth], *sps[i], *rngs[i] ) : vpred[base + depth];
		}
		constexpr float kEma = 0.2f;
		for ( int t = 0; t <= res.accepted && t < depth; ++t ) cond_[t] = ( 1.0f - kEma ) * cond_[t] + kEma * ( t < res.accepted ? 1.0f : 0.0f );
		res.next_pos = poss[i] + 1 + res.accepted;
	}

	// 5. keep the committed rows' hidden for the next round's catch-up; repair the recurrent state of slots that rejected a draft
	for ( int j = 0; j < k; ++j ) {
		const int i = J[j];
		SlotState& S = st_[slots[i]];
		const SpecResult& res = out[i];
		S.hist_base = kHalf - S.hist_base;
		mc.mtp_save_hist( j * B, res.accepted + 1, hist_off( slots[i] ) + S.hist_base );
		S.pend_pos = poss[i];
		S.pend_n = res.accepted + 1;
		for ( int t = 0; t < res.accepted; ++t ) S.pend_tok[t] = cands[j][t];
		if ( res.accepted < depth ) mc.commit_spec_row( slots[i], j * B + res.accepted );
	}
	mc.set_spec_snapshot( false );
	SpecResult joint_res[kMaxSlots];
	for ( int j = 0; j < k; ++j ) joint_res[j] = out[J[j]];
	sparse_round_end( sparse, joint_res, k, std::chrono::duration<double, std::milli>( t_draft - t_catch ).count(), depth - 1,
		std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t_round ).count() );
}

} // namespace engine::runtime
