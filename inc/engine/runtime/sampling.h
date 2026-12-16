#pragma once

#include "engine/config.h"
#include <cmath>
#include <cstdint>
#include <vector>

namespace engine::runtime {

// Token sampling over a per-row candidate set (the top kSampleTopK logits across the vocabulary shards, sorted
// descending). top_k is capped at kSampleTopK and top_p is applied inside the candidate set, so the target
// distribution is "softmax(logits / T) over the top min(top_k, 16) tokens, cut at cumulative top_p, renormalised".
// Qwen's recommended top_k = 20 is therefore approximated by 16; the mass outside the top 16 is negligible at the
// recommended temperatures, and this definition is exact for the speculative acceptance below.
static constexpr int kSampleTopK = 16;

// A request's token history for the penalties: how often each token was generated in the reply (the reasoning not counted), and
// which tokens the prompt or the output holds
struct TokenHistory {
	std::vector<uint16_t> out;      // per token id: times generated in the reply (saturating; presence / frequency penalties)
	std::vector<uint8_t> seen;      // per token id: 1 if it occurs in the prompt or anywhere in the output (repetition penalty only)
	void init( int vocab, const std::vector<int>& prompt_tokens, bool with_seen ) {
		out.assign( static_cast<size_t>( vocab ), 0 );
		seen.clear();
		if ( with_seen ) {
			seen.assign( static_cast<size_t>( vocab ), 0 );
			for ( int t : prompt_tokens ) if ( t >= 0 && t < vocab ) seen[t] = 1;
		}
	}
	void add( int tok, bool reply ) {
		if ( tok < 0 || static_cast<size_t>( tok ) >= out.size() ) return;
		if ( reply && out[tok] < 0xFFFF ) ++out[tok];
		if ( !seen.empty() ) seen[tok] = 1;
	}
};

// A logit bias (OpenAI logit_bias): added to a token's logit when it is among the row's candidates; -100 or less bans it
struct LogitBias {
	int id = 0;
	float value = 0.0f;
};

struct SamplingParams {
	float temperature = 0.0f;   // 0 = greedy
	float top_p = 1.0f;
	int top_k = kSampleTopK;
	uint64_t seed = 0;
	// OpenAI presence / frequency penalties over the reply's tokens (inside the reasoning they neither apply nor count, as with the
	// reasoning APIs that ignore them there), and the multiplicative repetition penalty over prompt and output
	float presence_penalty = 0.0f;
	float frequency_penalty = 0.0f;
	float repetition_penalty = 1.0f;
	bool reasoning = false;     // the next token is inside the reasoning
	const TokenHistory* history = nullptr;
	const std::vector<LogitBias>* bias = nullptr;   // non-empty: applied over the candidates (the top kSampleTopK)
	int logprobs = -1;          // >= 0: report each token's log-probability and this many alternatives
	bool greedy() const { return temperature <= 0.0f; }
	bool reply_penalties() const { return !reasoning && ( presence_penalty != 0.0f || frequency_penalty != 0.0f ); }
	bool penalized() const {
		return ( history != nullptr && ( reply_penalties() || repetition_penalty != 1.0f ) ) || ( bias != nullptr && !bias->empty() );
	}
	// the token is chosen on the host from the top-k candidates (sampling, or greedy over penalized logits) instead of the device argmax
	bool host() const { return !greedy() || penalized() || logprobs >= 0; }
	// Bans only (every bias -100): a greedy plain decode step keeps the device's argmax and takes the candidates only when it is banned
	bool bans_only() const {
		if ( bias == nullptr || bias->empty() ) return false;
		for ( const LogitBias& b : *bias ) if ( b.value > -100.0f ) return false;
		return true;
	}
	bool banned( int tok ) const {
		if ( bias == nullptr ) return false;
		for ( const LogitBias& b : *bias ) if ( b.id == tok && b.value <= -100.0f ) return true;
		return false;
	}
	bool host_step() const {
		const bool penalties = history != nullptr && ( reply_penalties() || repetition_penalty != 1.0f );
		return !greedy() || logprobs >= 0 || penalties || ( bias != nullptr && !bias->empty() && !bans_only() );
	}
};

struct Candidates {
	int n = 0;                  // valid entries, sorted by logit descending
	int ids[kSampleTopK] = {};
	float logits[kSampleTopK] = {};
	float lse = NAN;            // log-sum-exp of the row over the whole vocabulary, when log-probabilities were asked for
};

// A generated token's log-probability under the model (raw logits: before temperature, truncation and penalties) and the top alternatives
struct TokenLogprob {
	int id = 0;
	float logprob = 0.0f;
	int n = 0;
	int ids[kSampleTopK] = {};
	float logprobs[kSampleTopK] = {};
};

// The entry for token `tok` from its row's candidates (tok is always among them: tokens are chosen from the top kSampleTopK)
inline TokenLogprob token_logprob( const Candidates& c, int tok, int top ) {
	TokenLogprob e;
	e.id = tok;
	e.logprob = -INFINITY;
	for ( int i = 0; i < c.n; ++i ) if ( c.ids[i] == tok ) e.logprob = c.logits[i] - c.lse;
	e.n = top < c.n ? top : c.n;
	for ( int i = 0; i < e.n; ++i ) {
		e.ids[i] = c.ids[i];
		e.logprobs[i] = c.logits[i] - c.lse;
	}
	return e;
}

// splitmix64-seeded xoshiro256++: small, fast, and reproducible across runs for a given seed.
class Rng {
public:
	explicit Rng( uint64_t seed = 0x9E3779B97F4A7C15ULL ) { reseed( seed ); }
	void reseed( uint64_t seed ) {
		for ( auto& w : s_ ) {
			seed += 0x9E3779B97F4A7C15ULL;
			uint64_t z = seed;
			z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ULL;
			z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBULL;
			w = z ^ ( z >> 31 );
		}
	}
	// Uniform in [0, 1).
	double uniform() { return ( next() >> 11 ) * ( 1.0 / 9007199254740992.0 ); }

private:
	uint64_t next() {
		const uint64_t r = rotl( s_[0] + s_[3], 23 ) + s_[0];
		const uint64_t t = s_[1] << 17;
		s_[2] ^= s_[0];
		s_[3] ^= s_[1];
		s_[1] ^= s_[2];
		s_[0] ^= s_[3];
		s_[2] ^= t;
		s_[3] = rotl( s_[3], 45 );
		return r;
	}
	static uint64_t rotl( uint64_t x, int k ) { return ( x << k ) | ( x >> ( 64 - k ) ); }
	uint64_t s_[4];
};

// Probability of each candidate under the truncated, temperature-scaled distribution. probs[i] pairs with ids[i];
// entries cut by top_k / top_p are exactly 0. Requires !params.greedy().
inline void make_dist( const Candidates& c, const SamplingParams& p, double probs[kSampleTopK] ) {
	const int k = MAX( 1, MIN( MIN( p.top_k, kSampleTopK ), c.n ) );
	const double inv_t = 1.0 / static_cast<double>( p.temperature );
	double mx = c.logits[0];
	for ( int i = 1; i < k; ++i ) mx = c.logits[i] > mx ? c.logits[i] : mx;
	double sum = 0.0;
	for ( int i = 0; i < k; ++i ) {
		probs[i] = std::exp( ( c.logits[i] - mx ) * inv_t );
		sum += probs[i];
	}
	// Candidates are sorted descending, so the nucleus is a prefix.
	double cum = 0.0;
	int keep = k;
	for ( int i = 0; i < k; ++i ) {
		cum += probs[i] / sum;
		if ( cum >= p.top_p ) {
			keep = i + 1;
			break;
		}
	}
	double kept = 0.0;
	for ( int i = 0; i < keep; ++i ) kept += probs[i];
	for ( int i = 0; i < kSampleTopK; ++i ) probs[i] = ( i < keep ) ? probs[i] / kept : 0.0;
}

// Apply the penalties to a row's candidates and restore the descending order. `drafted` are the tokens of the speculative block before
// this row (they precede it in the text the row's logits condition on); n_drafted of them count as generated. `p.reasoning` holds for
// the whole block: a block that starts in the reasoning and closes it leaves its reply rows without presence / frequency penalties.
inline void penalize( Candidates& c, const SamplingParams& p, const int* drafted, int n_drafted ) {
	if ( !p.penalized() ) return;
	if ( p.history != nullptr ) {
		const TokenHistory& h = *p.history;
		const bool reply = p.reply_penalties();
		for ( int i = 0; i < c.n; ++i ) {
			const int id = c.ids[i];
			const bool known = id >= 0 && static_cast<size_t>( id ) < h.out.size();
			int in_block = 0;
			for ( int j = 0; j < n_drafted; ++j ) in_block += drafted[j] == id ? 1 : 0;
			float l = c.logits[i];
			if ( p.repetition_penalty != 1.0f && ( in_block > 0 || ( known && !h.seen.empty() && h.seen[id] ) ) )
				l = l > 0.0f ? l / p.repetition_penalty : l * p.repetition_penalty;
			if ( reply ) {
				const int cnt = ( known ? h.out[id] : 0 ) + in_block;
				l -= p.frequency_penalty * static_cast<float>( cnt ) + ( cnt > 0 ? p.presence_penalty : 0.0f );
			}
			c.logits[i] = l;
		}
	}
	if ( p.bias != nullptr && !p.bias->empty() ) {
		// biases, then the banned candidates dropped (all of them banned: the row keeps its candidates)
		int kept = 0;
		for ( int i = 0; i < c.n; ++i ) {
			bool banned = false;
			for ( const LogitBias& b : *p.bias ) {
				if ( b.id != c.ids[i] ) continue;
				if ( b.value <= -100.0f ) banned = true;
				else c.logits[i] += b.value;
			}
			kept += banned ? 0 : 1;
		}
		if ( kept > 0 && kept < c.n ) {
			int w = 0;
			for ( int i = 0; i < c.n; ++i ) {
				bool banned = false;
				for ( const LogitBias& b : *p.bias ) banned = banned || ( b.id == c.ids[i] && b.value <= -100.0f );
				if ( banned ) continue;
				c.ids[w] = c.ids[i];
				c.logits[w] = c.logits[i];
				++w;
			}
			c.n = w;
		}
	}
	for ( int i = 1; i < c.n; ++i ) {
		const float l = c.logits[i];
		const int id = c.ids[i];
		int j = i - 1;
		for ( ; j >= 0 && c.logits[j] < l; --j ) {
			c.logits[j + 1] = c.logits[j];
			c.ids[j + 1] = c.ids[j];
		}
		c.logits[j + 1] = l;
		c.ids[j + 1] = id;
	}
}

// The rows of a verified block: row k follows the k drafted tokens before it
inline void penalize_block( Candidates* cs, int rows, const SamplingParams& p, const int* drafts ) {
	if ( !p.penalized() ) return;
	for ( int k = 0; k < rows; ++k ) penalize( cs[k], p, drafts, k );
}

inline int sample_dist( const Candidates& c, const double probs[kSampleTopK], Rng& rng ) {
	const double u = rng.uniform();
	double cum = 0.0;
	int last = 0;
	for ( int i = 0; i < c.n; ++i ) {
		if ( probs[i] <= 0.0 ) continue;
		cum += probs[i];
		last = i;
		if ( u < cum ) return c.ids[i];
	}
	return c.ids[last];   // rounding: u landed past the accumulated mass
}

inline int sample_token( const Candidates& c, const SamplingParams& p, Rng& rng ) {
	if ( p.greedy() ) return c.ids[0];
	double probs[kSampleTopK];
	make_dist( c, p, probs );
	return sample_dist( c, probs, rng );
}

// One verification step of speculative sampling against a deterministic draft token `d` (a point-mass proposal,
// which is what the DFlash2 walk produces). Accept d with probability p(d); otherwise draw from p with d removed
// and renormalised. The returned token is distributed exactly as a sample from p. Sets *accepted.
inline int spec_step( const Candidates& c, const SamplingParams& p, int d, Rng& rng, bool* accepted ) {
	if ( p.greedy() ) {
		// greedy over penalized candidates: the draft must be the best one
		*accepted = c.ids[0] == d;
		return c.ids[0];
	}
	double probs[kSampleTopK];
	make_dist( c, p, probs );
	double pd = 0.0;
	for ( int i = 0; i < c.n; ++i ) {
		if ( c.ids[i] == d ) pd = probs[i];
	}
	if ( rng.uniform() < pd ) {
		*accepted = true;
		return d;
	}
	*accepted = false;
	// p(d) < 1 here (u < 1 always accepts when pd == 1), so the residual has positive mass.
	for ( int i = 0; i < c.n; ++i ) {
		if ( c.ids[i] == d ) probs[i] = 0.0;
	}
	double rest = 0.0;
	for ( int i = 0; i < c.n; ++i ) rest += probs[i];
	for ( int i = 0; i < c.n; ++i ) probs[i] /= rest;
	return sample_dist( c, probs, rng );
}

} // namespace engine::runtime
