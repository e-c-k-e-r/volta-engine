// Host-only checks of the sampler: (1) sample_token reproduces the truncated distribution, (2) speculative
// acceptance against a deterministic draft returns tokens distributed exactly as the target, whatever the draft
// token is (including one outside the candidate set), (3) the penalties (arithmetic, order, drafted tokens, greedy and
// sampled acceptance on penalized rows), and (4) the same seed gives the same stream.
#include "engine/runtime/sampling.h"
#include <cstdio>
#include <map>

using namespace engine::runtime;

namespace {

int g_fail = 0;

Candidates make_cands() {
	Candidates c;
	c.n = 16;
	for ( int i = 0; i < 16; ++i ) {
		c.ids[i] = 1000 + 7 * i;
		c.logits[i] = 12.0f - 0.9f * i + ( i % 3 ) * 0.2f;
	}
	// sorted descending
	for ( int i = 1; i < 16; ++i ) {
		for ( int j = i; j > 0 && c.logits[j] > c.logits[j - 1]; --j ) {
			std::swap( c.logits[j], c.logits[j - 1] );
			std::swap( c.ids[j], c.ids[j - 1] );
		}
	}
	return c;
}

void check_freq( const char* name, const std::map<int, long>& hist, long n, const Candidates& c, const double* probs ) {
	double worst = 0.0;
	for ( int i = 0; i < c.n; ++i ) {
		const auto it = hist.find( c.ids[i] );
		const double f = ( it == hist.end() ? 0.0 : static_cast<double>( it->second ) ) / n;
		const double sd = std::sqrt( probs[i] * ( 1.0 - probs[i] ) / n ) + 1e-12;
		const double z = std::fabs( f - probs[i] ) / sd;
		worst = z > worst ? z : worst;
		if ( probs[i] == 0.0 && f != 0.0 ) worst = 1e9;
	}
	const bool ok = worst < 4.5;
	g_fail += ok ? 0 : 1;
	std::printf( "  %-44s worst z %.2f  %s\n", name, worst, ok ? "PASS" : "FAIL" );
}

} // namespace

int main() {
	const Candidates c = make_cands();
	const long N = 400000;
	const SamplingParams params[] = {
		{ 1.0f, 1.0f, 16, 1 }, { 0.7f, 0.95f, 16, 1 }, { 1.0f, 0.9f, 8, 1 }, { 1.5f, 1.0f, 4, 1 },
	};
	for ( const auto& p : params ) {
		double probs[kSampleTopK];
		make_dist( c, p, probs );
		char name[96];

		Rng rng( 42 );
		std::map<int, long> h;
		for ( long i = 0; i < N; ++i ) ++h[sample_token( c, p, rng )];
		std::snprintf( name, sizeof( name ), "sample  T=%.1f p=%.2f k=%d", p.temperature, p.top_p, p.top_k );
		check_freq( name, h, N, c, probs );

		// Drafts: the mode, a mid-rank token, a rank the truncation removes, and a token not in the set.
		const int drafts[] = { c.ids[0], c.ids[3], c.ids[12], 424242 };
		for ( int d : drafts ) {
			Rng r2( 7 );
			std::map<int, long> hs;
			long acc = 0;
			for ( long i = 0; i < N; ++i ) {
				bool a = false;
				++hs[spec_step( c, p, d, r2, &a )];
				acc += a ? 1 : 0;
			}
			std::snprintf( name, sizeof( name ), "spec    T=%.1f p=%.2f k=%d draft=%d", p.temperature, p.top_p, p.top_k, d );
			check_freq( name, hs, N, c, probs );
		}
	}

	// Penalties: the arithmetic, the restored order, drafted tokens counting like generated ones, and exact acceptance on penalized rows.
	{
		TokenHistory h;
		h.init( 2000, { c.ids[1] }, true );
		h.add( c.ids[0], true );
		h.add( c.ids[0], true );
		SamplingParams p{ 1.0f, 1.0f, 16, 1 };
		p.presence_penalty = 1.5f;
		p.frequency_penalty = 0.3f;
		p.repetition_penalty = 1.2f;
		p.history = &h;
		Candidates pc = c;
		penalize( pc, p, nullptr, 0 );
		auto logit_of = []( const Candidates& x, int id ) { for ( int i = 0; i < x.n; ++i ) if ( x.ids[i] == id ) return x.logits[i]; return -1e30f; };
		const float want0 = c.logits[0] / 1.2f - 0.3f * 2 - 1.5f, want1 = c.logits[1] / 1.2f, want2 = c.logits[2];
		bool math = std::fabs( logit_of( pc, c.ids[0] ) - want0 ) < 1e-5f && std::fabs( logit_of( pc, c.ids[1] ) - want1 ) < 1e-5f &&
			logit_of( pc, c.ids[2] ) == want2;
		bool sorted = true;
		for ( int i = 1; i < pc.n; ++i ) sorted = sorted && pc.logits[i] <= pc.logits[i - 1];
		g_fail += math && sorted ? 0 : 1;
		std::printf( "  %-44s %s\n", "penalty arithmetic and order", math && sorted ? "PASS" : "FAIL" );

		// a drafted token counts as generated: penalizing with c.ids[2] drafted equals a history that generated it
		TokenHistory h2 = h;
		h2.add( c.ids[2], true );
		SamplingParams p2 = p;
		p2.history = &h2;
		Candidates a = c, b = c;
		const int drafted[] = { c.ids[2] };
		penalize( a, p, drafted, 1 );
		penalize( b, p2, nullptr, 0 );
		bool same = true;
		for ( int i = 0; i < a.n; ++i ) same = same && a.ids[i] == b.ids[i] && a.logits[i] == b.logits[i];
		g_fail += same ? 0 : 1;
		std::printf( "  %-44s %s\n", "drafted tokens count as generated", same ? "PASS" : "FAIL" );

		// the reasoning: a token generated there counts for the repetition penalty only, and inside it presence / frequency do not apply
		TokenHistory h3 = h;
		h3.add( c.ids[2], false );
		SamplingParams p3 = p;
		p3.history = &h3;
		Candidates r = c;
		penalize( r, p3, nullptr, 0 );
		SamplingParams p4 = p;
		p4.reasoning = true;
		Candidates t = c;
		penalize( t, p4, nullptr, 0 );
		const bool think = std::fabs( logit_of( r, c.ids[2] ) - c.logits[2] / 1.2f ) < 1e-5f && std::fabs( logit_of( r, c.ids[0] ) - want0 ) < 1e-5f &&
			std::fabs( logit_of( t, c.ids[0] ) - c.logits[0] / 1.2f ) < 1e-5f && std::fabs( logit_of( t, c.ids[1] ) - want1 ) < 1e-5f;
		g_fail += think ? 0 : 1;
		std::printf( "  %-44s %s\n", "reasoning: repetition only", think ? "PASS" : "FAIL" );

		// greedy over penalized rows: the draft is accepted only when it is the penalized best
		SamplingParams g = p;
		g.temperature = 0.0f;
		Rng r0( 1 );
		bool acc_best = false, acc_old = true;
		const int t_best = spec_step( pc, g, pc.ids[0], r0, &acc_best );
		const int t_old = spec_step( pc, g, c.ids[0], r0, &acc_old );
		const bool greedy_ok = g.host() && acc_best && t_best == pc.ids[0] && ( pc.ids[0] == c.ids[0] || ( !acc_old && t_old == pc.ids[0] ) );
		g_fail += greedy_ok ? 0 : 1;
		std::printf( "  %-44s %s\n", "greedy acceptance on penalized rows", greedy_ok ? "PASS" : "FAIL" );

		// sampled: speculative acceptance on the penalized row reproduces the penalized distribution
		double probs[kSampleTopK];
		make_dist( pc, p, probs );
		Rng r2( 9 );
		std::map<int, long> hs;
		for ( long i = 0; i < N; ++i ) {
			bool acc = false;
			++hs[spec_step( pc, p, c.ids[0], r2, &acc )];
		}
		check_freq( "spec    penalized T=1.0 draft=old best", hs, N, pc, probs );
	}

	// Logit bias (no history): a bias moves its token, -100 drops it from the candidates, and a row whose candidates are all banned keeps them
	{
		const std::vector<LogitBias> bias = { { c.ids[0], -100.0f }, { c.ids[3], 50.0f } };
		SamplingParams p{ 0.0f, 1.0f, 16, 1 };
		p.bias = &bias;
		Candidates bc = c;
		penalize( bc, p, nullptr, 0 );
		bool gone = true;
		for ( int i = 0; i < bc.n; ++i ) gone = gone && bc.ids[i] != c.ids[0];
		Rng r0( 1 );
		const bool ok = p.host() && gone && bc.n == c.n - 1 && bc.ids[0] == c.ids[3] && bc.logits[0] == c.logits[3] + 50.0f && sample_token( bc, p, r0 ) == c.ids[3];
		std::vector<LogitBias> all;
		for ( int i = 0; i < c.n; ++i ) all.push_back( { c.ids[i], -100.0f } );
		SamplingParams pa = p;
		pa.bias = &all;
		Candidates ac = c;
		penalize( ac, pa, nullptr, 0 );
		const bool kept = ac.n == c.n;
		g_fail += ok && kept ? 0 : 1;
		std::printf( "  %-44s %s\n", "logit bias and bans", ok && kept ? "PASS" : "FAIL" );
	}

	// Reproducibility.
	{
		Rng a( 123 ), b( 123 );
		bool same = true;
		for ( int i = 0; i < 1000; ++i ) same = same && ( a.uniform() == b.uniform() );
		g_fail += same ? 0 : 1;
		std::printf( "  %-44s %s\n", "same seed, same stream", same ? "PASS" : "FAIL" );
	}
	std::printf( "=== SAMPLING: %s ===\n", g_fail ? "FAIL" : "PASS" );
	return g_fail ? 1 : 0;
}
