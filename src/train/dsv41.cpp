// The deepseek_v41 training model (engine/train/dsv41.h): loading a range of layers of a DeepSeek-V4.1-Flash EXL3 checkpoint (tensor
// parallel: a rank's share of them), each layer's forward and its backward (the forward recomputed) carrying the streams and the lagged pre,
// the Engram constants from the token history, the teacher's compressed-entry picks and the head's collapse; the routed experts, the loss
// over the vocabulary and Adam are moe_core.h's.
#include "engine/train/dsv41.h"
#include "engine/train/glm5_mhc.h"
#include "moe_core.h"
#include "engine/config.h"
#include "engine/core/log.h"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

namespace engine::train::dsv41 {

namespace q4 = engine::train::qwen4_exp;
namespace g5 = engine::train::glm5_next;

bool Config::read( const std::string& model_dir ) {
	std::ifstream f( model_dir + "/config.json" );
	if ( !f ) return false;
	std::stringstream ss;
	ss << f.rdbuf();
	const auto j = nlohmann::json::parse( ss.str(), nullptr, false );
	if ( j.is_discarded() ) return false;
	const auto& t = j.contains( "text_config" ) ? j["text_config"] : j;
	hidden = t.value( "hidden_size", hidden );
	hc = t.value( "hc_mult", hc );
	layers = t.value( "num_hidden_layers", layers );
	heads = t.value( "num_attention_heads", heads );
	head_dim = t.value( "head_dim", head_dim );
	rope_dim = t.value( "qk_rope_head_dim", rope_dim );
	q_rank = t.value( "q_lora_rank", q_rank );
	o_rank = t.value( "o_lora_rank", o_rank );
	o_groups = t.value( "o_groups", o_groups );
	window = t.value( "sliding_window", window );
	index_topk = t.value( "index_topk", index_topk );
	experts = t.value( "n_routed_experts", experts );
	top_k = t.value( "num_experts_per_tok", top_k );
	inter = t.value( "moe_intermediate_size", inter );
	shared_inter = inter * t.value( "n_shared_experts", 1 );
	route_scale = t.value( "routed_scaling_factor", route_scale );
	swiglu_limit = t.value( "swiglu_limit", swiglu_limit );
	vocab = t.value( "vocab_size", vocab );
	eps = t.value( "rms_norm_eps", eps );
	hc_eps = t.value( "hc_eps", hc_eps );
	sinkhorn = t.value( "hc_sinkhorn_iters", sinkhorn );
	rope_theta = t.value( "rope_theta", rope_theta );
	comp_theta = t.value( "compress_rope_theta", comp_theta );
	if ( t.contains( "rope_scaling" ) && t["rope_scaling"].is_object() ) {
		const auto& rs = t["rope_scaling"];
		rope_factor = rs.value( "factor", rope_factor );
		rope_original = rs.value( "original_max_position_embeddings", rope_original );
		beta_fast = rs.value( "beta_fast", beta_fast );
		beta_slow = rs.value( "beta_slow", beta_slow );
	}
	auto ints = [&]( const char* key, std::vector<int>& out ) {
		if ( t.contains( key ) && t[key].is_array() ) out = t[key].get<std::vector<int>>();
	};
	ints( "compress_ratios", ratios );
	ints( "kv_source_layer_ids", kv_sources );
	ints( "index_source_layer_ids", index_sources );
	ints( "engram_layer_ids", engram_layers );
	engram_heads = t.value( "engram_n_heads", engram_heads );
	engram_dim = t.value( "engram_head_dim", engram_dim );
	engram_ngram = t.value( "engram_max_ngram_size", engram_ngram );
	if ( static_cast<int>( ratios.size() ) < layers ) return false;
	ratios.resize( layers );   // (the MTP blocks' entries follow)
	std::sort( kv_sources.begin(), kv_sources.end() );
	std::sort( index_sources.begin(), index_sources.end() );
	// the training forms' fixed shapes: four streams, one shared key / value head, the rotary part on the last 64 dims, groups of whole heads,
	// a kv source's ratio shared by the layers reading it, at most two Engram layers
	bool ok = hc == kHc && t.value( "num_key_value_heads", 1 ) == 1 && rope_dim == 64 && head_dim % 64 == 0 && head_dim <= 512 && heads % o_groups == 0 &&
		static_cast<int>( engram_layers.size() ) <= 2 && engram_ngram <= 8;
	for ( int L = 0; L < layers && ok; ++L ) {
		if ( ratio( L ) == 0 ) continue;
		ok = kv_source( L ) >= 0 && index_source( L ) >= 0 && ratio( kv_source( L ) ) == ratio( L ) && ratio( L ) <= 2;
	}
	return ok;
}

int Config::kv_source( int layer ) const {
	if ( ratio( layer ) == 0 ) return -1;
	int s = -1;
	for ( int v : kv_sources ) if ( v <= layer ) s = v;
	return s;
}

int Config::index_source( int layer ) const {
	if ( ratio( layer ) == 0 ) return -1;
	int s = -1;
	for ( int v : index_sources ) if ( v <= layer ) s = v;
	return s;
}

int Config::index_slot( int layer ) const {
	const int s = index_source( layer );
	for ( size_t i = 0; i < index_sources.size(); ++i ) if ( index_sources[i] == s ) return static_cast<int>( i );
	return -1;
}

int Config::engram( int layer ) const {
	for ( size_t i = 0; i < engram_layers.size(); ++i ) if ( engram_layers[i] == layer ) return static_cast<int>( i );
	return -1;
}

namespace {

float e4m3_value( uint8_t b ) {
	const int s = b >> 7, e = ( b >> 3 ) & 15, m = b & 7;
	float v;
	if ( e == 15 && m == 7 ) v = NAN;
	else if ( e == 0 ) v = std::ldexp( static_cast<float>( m ) / 8.0f, -6 );
	else v = std::ldexp( 1.0f + static_cast<float>( m ) / 8.0f, e - 7 );
	return s ? -v : v;
}

// The Engram lookups on the host, one per process (deepseek_v41.cpp's load_engram / engram_prepare / engram_hash, self-contained here): the
// n-gram hash tables of engram_hash.bin and the two FP8 E4M3 tables with their E8M0 block scales, mapped from the checkpoint's shards (random
// reads: the tables are ~100 GB each), rows dequantized to FP32 (the engine rounds them to FP16)
struct EngramHost {
	std::mutex mu;
	bool tried = false, ok = false;
	engine::loader::SafeTensorsRepo repo;
	int vocab = 0, layers = 0, ngram = 0, heads = 0, pad = 0, dim = 256, block = 32;
	std::vector<int32_t> token_map;
	std::vector<int64_t> mult, primes, offsets;
	const uint8_t* table[2] = { nullptr, nullptr };
	const uint8_t* scale[2] = { nullptr, nullptr };
	size_t table_rows[2] = { 0, 0 };
	float e4m3[256];
	size_t page = 4096;

	bool open( const std::string& dir, const Config& c ) {
		std::lock_guard<std::mutex> lk( mu );
		if ( tried ) return ok;
		tried = true;
		const std::string path = dir + "/engram_hash.bin";
		std::ifstream f( path, std::ios::binary );
		if ( !f ) {
			LOG_ERROR( "[train] %s missing: run tests/tools/dsv41/engram_hash_tables.py on the model directory", path.c_str() );
			return false;
		}
		char magic[4];
		int32_t hdr[6];
		f.read( magic, 4 );
		f.read( reinterpret_cast<char*>( hdr ), sizeof( hdr ) );
		if ( !f || std::memcmp( magic, "DSEH", 4 ) != 0 || hdr[0] != 1 ) {
			LOG_ERROR( "[train] %s: unknown format", path.c_str() );
			return false;
		}
		vocab = hdr[1];
		layers = hdr[2];
		ngram = hdr[3];
		heads = hdr[4];
		pad = hdr[5];
		if ( layers != static_cast<int>( c.engram_layers.size() ) || ngram != c.engram_ngram || heads != c.engram_heads || dim != c.engram_dim || layers > 2 ) {
			LOG_ERROR( "[train] %s: layout differs from config.json's Engram", path.c_str() );
			return false;
		}
		std::vector<int32_t> ids( layers );
		f.read( reinterpret_cast<char*>( ids.data() ), ids.size() * 4 );
		token_map.resize( vocab );
		f.read( reinterpret_cast<char*>( token_map.data() ), token_map.size() * 4 );
		mult.resize( static_cast<size_t>( layers ) * ngram );
		primes.resize( static_cast<size_t>( layers ) * ( ngram - 1 ) * heads );
		offsets.resize( primes.size() );
		f.read( reinterpret_cast<char*>( mult.data() ), mult.size() * 8 );
		f.read( reinterpret_cast<char*>( primes.data() ), primes.size() * 8 );
		f.read( reinterpret_cast<char*>( offsets.data() ), offsets.size() * 8 );
		if ( !f ) {
			LOG_ERROR( "[train] %s truncated", path.c_str() );
			return false;
		}
		for ( int i = 0; i < 256; ++i ) e4m3[i] = e4m3_value( static_cast<uint8_t>( i ) );
		if ( !repo.open( dir.c_str() ) ) return false;
		page = static_cast<size_t>( sysconf( _SC_PAGESIZE ) );
		for ( int e = 0; e < layers; ++e ) {
			const std::string pre = "layers." + std::to_string( c.engram_layers[e] ) + ".engram.embed.";
			const pod::SafeTensorMeta* mw = repo.find( ( pre + "weight" ).c_str() );
			const pod::SafeTensorMeta* ms = repo.find( ( pre + "scale" ).c_str() );
			if ( mw == nullptr || ms == nullptr || mw->ndim != 2 || mw->shape[1] != dim || ms->shape[1] * block != dim ||
				mw->size_bytes != static_cast<size_t>( mw->shape[0] ) * dim ) {
				LOG_ERROR( "[train] Engram table %s: missing or not FP8 rows of %d with E8M0 block scales", pre.c_str(), dim );
				return false;
			}
			table[e] = static_cast<const uint8_t*>( repo.cpu_data( ( pre + "weight" ).c_str() ) );
			scale[e] = static_cast<const uint8_t*>( repo.cpu_data( ( pre + "scale" ).c_str() ) );
			table_rows[e] = static_cast<size_t>( mw->shape[0] );
			if ( table[e] == nullptr || scale[e] == nullptr ) return false;
			// random 4 KB reads of the rows (a fault's default readahead would read mostly unrelated rows); the scales (8 bytes a row, ~3 GB a
			// table) read ahead into the page cache
			const uintptr_t a = reinterpret_cast<uintptr_t>( table[e] ) & ~( page - 1 );
			madvise( reinterpret_cast<void*>( a ), reinterpret_cast<uintptr_t>( table[e] ) + mw->size_bytes - a, MADV_RANDOM );
			const uintptr_t sa = reinterpret_cast<uintptr_t>( scale[e] ) & ~( page - 1 );
			madvise( reinterpret_cast<void*>( sa ), reinterpret_cast<uintptr_t>( scale[e] ) + ms->size_bytes - sa, MADV_WILLNEED );
		}
		ok = true;
		return true;
	}
	int cols() const { return ( ngram - 1 ) * heads * dim; }
	// The table rows of one position of Engram layer e from its ngram compressed ids, newest first (engram_hash: the rolling hash of the
	// n-grams, a prime and offset per head)
	void hash( const int64_t* toks, int e, int64_t* out ) const {
		const int N = ngram, NH = heads, per = ( N - 1 ) * NH;
		int64_t rolling = toks[0] * mult[static_cast<size_t>( e ) * N];
		for ( int i = 1; i < N; ++i ) {
			rolling ^= toks[i] * mult[static_cast<size_t>( e ) * N + i];
			for ( int h = 0; h < NH; ++h ) {
				const size_t c = static_cast<size_t>( i - 1 ) * NH + h;
				out[c] = rolling % primes[static_cast<size_t>( e ) * per + c] + offsets[static_cast<size_t>( e ) * per + c];
			}
		}
	}
	// Rows [r0, r0 + n) of sequences of seq_len laid end to end (ids: all rows' tokens, each sequence from position 0): per row its
	// ( ngram - 1 ) * heads table rows of layer e, FP32 [n, cols()]. The history before position 0 is blocked (the pad id), as a slot's
	// after a reset
	void rows( const int* ids, int seq_len, int r0, int n, int e, float* out ) const {
		const int N = ngram, per = ( N - 1 ) * heads, nb = dim / block;
		std::vector<int64_t> idx( static_cast<size_t>( n ) * per );
		auto map = [&]( int tok ) -> int64_t { return tok >= 0 && tok < vocab ? token_map[tok] : pad; };
		for ( int i = 0; i < n; ++i ) {
			const int r = r0 + i, s = r / seq_len, p = r % seq_len;
			const int* sq = ids + static_cast<size_t>( s ) * seq_len;
			int64_t toks[8];
			bool blocked = false;
			for ( int k = 0; k < N; ++k ) {
				const int64_t hv = p - k >= 0 ? map( sq[p - k] ) : -1;
				blocked = blocked || hv < 0;
				toks[k] = blocked ? pad : hv;
			}
			hash( toks, e, idx.data() + static_cast<size_t>( i ) * per );
		}
		// the rows' pages requested all at once (a miss is an NVMe read: asked together they overlap)
		const uintptr_t pg = static_cast<uintptr_t>( page );
		for ( int64_t row : idx ) {
			ENGINE_ASSERT( row >= 0 && static_cast<size_t>( row ) < table_rows[e], "dsv41 training model: an Engram hash outside its table" );
			const uintptr_t w = reinterpret_cast<uintptr_t>( table[e] + static_cast<size_t>( row ) * dim );
			madvise( reinterpret_cast<void*>( w & ~( pg - 1 ) ), ( ( w + dim - 1 ) & ~( pg - 1 ) ) - ( w & ~( pg - 1 ) ) + pg, MADV_WILLNEED );
		}
		for ( size_t k = 0; k < idx.size(); ++k ) {
			const uint8_t* w = table[e] + static_cast<size_t>( idx[k] ) * dim;
			const uint8_t* sc = scale[e] + static_cast<size_t>( idx[k] ) * nb;
			float* o = out + k * dim;
			for ( int b = 0; b < nb; ++b ) {
				const float f = std::ldexp( 1.0f, static_cast<int>( sc[b] ) - 127 );
				for ( int d = b * block; d < ( b + 1 ) * block; ++d ) o[d] = e4m3[w[d]] * f;
			}
		}
	}
};

EngramHost& engram_host() {
	static EngramHost h;
	return h;
}

struct Layer {
	int L = 0, ratio = 0, src = -1, isl = -1, engram = -1;
	bool is_src = false;
	MhcSite hcA, hcF;                  // the attention and FFN sites (frozen)
	float *attn_norm = nullptr, *g_attn_norm = nullptr, *ffn_norm = nullptr, *g_ffn_norm = nullptr;
	// attention: this rank's heads h0 .. h0 + hl and wo_a groups g0 .. g0 + gl
	int h0 = 0, hl = 0, g0 = 0, gl = 0;
	Tuned qa, qb, kv, ob;              // wq_a, wq_b (this rank's columns used), wkv, wo_b (this rank's rows used)
	std::vector<Tuned> oa;             // this rank's wo_a groups
	float *q_norm = nullptr, *g_q_norm = nullptr, *kv_norm = nullptr, *g_kv_norm = nullptr;
	const float* sink = nullptr;       // all heads
	// a kv source: the compressor (frozen) and its entries of the current call [n_comp, head_dim]
	const float *c_wkv = nullptr, *c_wgate = nullptr, *c_norm = nullptr;
	float* comp = nullptr;
	// (the MoE: MoeCore::moe_l)
	// Engram: the projection (frozen), w = q_weight * k_weight [4, hidden], the rank's rows' keys [rows, 4, hidden] and values [rows, hidden]
	// of the tokens they were made from (generation, rows, sequences)
	Tuned ewkv;
	float *ew = nullptr, *ekey = nullptr, *evalue = nullptr;
	long long e_gen = -1;
	int e_rows = 0, e_seqs = 0;
	// the sublayer outputs of a kept forward (the rank's rows), for the next backward
	float *cyA = nullptr, *cyF = nullptr;
	bool cached = false;
};

} // namespace

struct Model::Impl : MoeCore {
	Config cfg;
	std::vector<Layer> layers;
	// RoPE tables [max_rows, rope_dim / 2, 2]: plain (ratio 0 layers) and YaRN (the others)
	float *rope_plain = nullptr, *rope_yarn = nullptr;
	// The row maps of the current rows / sequences (seq_map): positions, and per ratio 1 / 2 the rows' entry base, the entries' first rows and
	// their indices
	struct Maps {
		int rows = -1, seqs = -1;
		int* pos = nullptr;
		int *base[3] = {}, *crow[3] = {}, *cpos[3] = {};
		int nc[3] = {};
	} maps;
	float* ident = nullptr;          // the identity pre [max_rows / ranks, 4]
	// the tokens of the current rows (host, all of them) and their generation
	std::vector<int> tokens;
	long long tok_gen = 0;
	// the teacher's picks of the current rows on the device: [index sources][sel_rows][index_topk]
	int* sel = nullptr;
	int sel_rows = 0;
	static constexpr float kEngramClamp = 1e-6f;

	// The row maps for rows of n_seqs sequences (uploaded when they change)
	void ensure_maps( int T, int n_seqs ) {
		if ( maps.rows == T && maps.seqs == n_seqs ) return;
		const std::vector<int> lens( n_seqs, T / n_seqs );
		for ( int r = 1; r <= 2; ++r ) {
			const SeqMap sm = seq_map( lens, r );
			if ( r == 1 ) upload( sm.pos.data(), sm.pos.size() * sizeof( int ), maps.pos );
			upload( sm.comp_base.data(), sm.comp_base.size() * sizeof( int ), maps.base[r] );
			maps.nc[r] = static_cast<int>( sm.comp_row.size() );
			if ( maps.nc[r] > 0 ) {
				upload( sm.comp_row.data(), sm.comp_row.size() * sizeof( int ), maps.crow[r] );
				upload( sm.comp_pos.data(), sm.comp_pos.size() * sizeof( int ), maps.cpos[r] );
			}
		}
		maps.rows = T;
		maps.seqs = n_seqs;
	}

	void run( int L, const float* x_in, const float* pre_in, float* x_out, float* pre_out, int T, const float* dx_out, const float* dpre_out, float* dx_in,
		float* dpre_in, bool keep, int n_seqs );
	// The Engram keys and values of the rank's rows of the current tokens (made when the tokens or the rows changed)
	void engram_kv( Layer& lw, int T );
	// The attention on a [T, hidden] (all rows) -> y [T, hidden], with ranks > 1 the rank's partial sum; with dy (all rows), the backward into
	// da (+=, partial) after the forward
	void attention( Layer& lw, const float* a, int T, float* y, const float* dy, float* da );
};

Model::Model() : p_( std::make_unique<Impl>() ) {
	core_ = p_.get();
	p_->who = "dsv41 training model";
}

Model::~Model() = default;

bool Model::load( const std::string& dir, int first, int last, int device, int max_rows, int rank, int ranks, void* comm ) {
	Impl& m = *p_;
	if ( !cfg_.read( dir ) ) {
		LOG_ERROR( "[train] %s: no readable DeepSeek-V4.1-Flash config.json (or a shape the training forms do not cover)", dir.c_str() );
		return false;
	}
	m.cfg = cfg_;
	first_ = first;
	last_ = last;
	device_ = device;
	rank_ = rank;
	ranks_ = ranks;
	const Config& c = cfg_;
	if ( !MoeCore::tp_supported( ranks ) ) return false;
	if ( c.heads % ranks || c.o_groups % ranks || c.experts % ranks || max_rows % ranks || c.vocab % 128 || c.vocab / 128 < ranks ||
		( ranks > 1 && comm == nullptr ) ) {
		LOG_ERROR( "[train] %d ranks do not divide the model's heads, groups, experts, vocabulary or %d rows", ranks, max_rows );
		return false;
	}
	for ( int L = first; L < last; ++L ) {
		if ( c.ratio( L ) > 0 && c.kv_source( L ) < first ) {
			LOG_ERROR( "[train] layer %d reads the compressed entries of layer %d, outside the range [%d, %d)", L, c.kv_source( L ), first, last );
			return false;
		}
	}
	bool any_engram = false;
	for ( int L = first; L < last; ++L ) any_engram = any_engram || c.engram( L ) >= 0;
	if ( any_engram && !engram_host().open( dir, c ) ) return false;
	m.hidden = c.hidden;
	m.experts = c.experts;
	m.top_k = c.top_k;
	m.inter = c.inter;
	m.shared_inter = c.shared_inter;
	m.vocab = c.vocab;
	m.route_scale = c.route_scale;
	m.swiglu_limit = c.swiglu_limit;
	m.routing = Routing::SqrtSoftplus;
	m.own_label = "own";
	auto prefix = []( int L ) { return "layers." + std::to_string( L ); };
	m.ffn_prefix = [prefix]( int L ) { return prefix( L ) + ".ffn"; };
	m.expert_kinds[0] = "w1";
	m.expert_kinds[1] = "w3";
	m.expert_kinds[2] = "w2";
	m.bias_name = "gate.bias";
	if ( !m.open( dir, first, last, c.layers, device, max_rows, rank, ranks, comm ) ) return false;
	const int H = c.hidden, D = c.head_dim, gl = c.o_groups / ranks, g0 = rank * gl;
	const size_t Rl = static_cast<size_t>( max_rows ) / ranks;
	{
		std::vector<int> moe_layers;   // every layer
		for ( int L = first; L < last; ++L ) moe_layers.push_back( L );
		m.plan_host_layers( last, moe_layers, "layers" );
	}
	// Besides the shared reservations, the state pool holds the compressed entries, the Engram rows, the row maps and picks, the RoPE tables
	{
		MoeCore::Reserve R{ m };
		for ( int L = first; L < last; ++L ) {
			const std::string pre = prefix( L ), at = pre + ".attn.";
			for ( const char* s : { "attn", "ffn" } )
				for ( const char* p : { "_fn", "_base", "_scale" } ) R.dense_w( pre + ".hc_" + s + p );
			R.norm( pre + ".attn_norm.weight" );
			R.norm( pre + ".ffn_norm.weight" );
			for ( const char* p : { "wq_a", "wq_b", "wkv", "wo_b" } ) R.linear( at + p, Kind::Shared );
			for ( int g = g0; g < g0 + gl; ++g ) R.linear( at + "wo_a.slice." + std::to_string( g ), Kind::Own );
			R.norm( at + "q_norm.weight" );
			R.norm( at + "kv_norm.weight" );
			R.dense_w( at + "attn_sink" );
			if ( c.kv_source( L ) == L ) {
				R.dense_w( at + "compressor.wkv.weight" );
				if ( c.ratio( L ) > 1 ) R.dense_w( at + "compressor.wgate.weight" );
				R.dense_w( at + "compressor.norm.weight" );
				R.extra += R.al( static_cast<size_t>( max_rows / c.ratio( L ) ) * D * sizeof( float ) );
			}
			R.moe( L, m.host_layer[L - first] );
			if ( c.engram( L ) >= 0 ) {
				R.linear( pre + ".engram.wkv", Kind::Frozen );
				R.dense_w( pre + ".engram.q_weight" );
				R.dense_w( pre + ".engram.k_weight" );
				R.extra += R.al( static_cast<size_t>( kHc ) * H * sizeof( float ) ) + R.al( Rl * kHc * H * sizeof( float ) ) + R.al( Rl * H * sizeof( float ) );
			}
			R.extra += m.keep_outputs ? 2 * R.al( Rl * H * sizeof( float ) ) : 0;
		}
		if ( m.head ) {
			R.norm( "norm.weight" );
			R.linear( "head", Kind::Shared );
		}
		// the row maps, the picks, the identity pre, the RoPE tables
		R.extra += 7 * R.al( static_cast<size_t>( max_rows ) * sizeof( int ) ) +
			R.al( c.index_sources.size() * static_cast<size_t>( max_rows ) * c.index_topk * sizeof( int ) ) + R.al( Rl * kHc * sizeof( float ) ) +
			2 * R.al( static_cast<size_t>( max_rows ) * c.rope_dim * sizeof( float ) );
		if ( !m.allocate( R, true ) ) return false;
		m.dense_t.reserve( static_cast<size_t>( last - first ) * 4 + 4 );
	}
	// the row maps, the picks, the identity pre, the RoPE tables
	{
		m.maps.pos = static_cast<int*>( m.state.raw( static_cast<size_t>( max_rows ) * sizeof( int ) ) );
		for ( int r = 1; r <= 2; ++r ) {
			m.maps.base[r] = static_cast<int*>( m.state.raw( static_cast<size_t>( max_rows ) * sizeof( int ) ) );
			m.maps.crow[r] = static_cast<int*>( m.state.raw( static_cast<size_t>( max_rows ) * sizeof( int ) ) );
			m.maps.cpos[r] = static_cast<int*>( m.state.raw( static_cast<size_t>( max_rows ) * sizeof( int ) ) );
		}
		m.sel = static_cast<int*>( m.state.raw( std::max<size_t>( c.index_sources.size(), 1 ) * static_cast<size_t>( max_rows ) * c.index_topk * sizeof( int ) ) );
		std::vector<float> id( Rl * kHc, 0.0f );
		for ( size_t r = 0; r < Rl; ++r ) id[r * kHc] = 1.0f;
		m.ident = m.state.f( id.size() );
		CUDA_CHECK( cudaMemcpy( m.ident, id.data(), id.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		const std::vector<float> plain = rope_table( c.rope_dim, max_rows, c.rope_theta );
		const std::vector<float> yarn = rope_table( c.rope_dim, max_rows, c.comp_theta, c.rope_original, c.rope_factor, c.beta_fast, c.beta_slow );
		m.rope_plain = m.state.f( plain.size() );
		m.rope_yarn = m.state.f( yarn.size() );
		CUDA_CHECK( cudaMemcpy( m.rope_plain, plain.data(), plain.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
		CUDA_CHECK( cudaMemcpy( m.rope_yarn, yarn.data(), yarn.size() * sizeof( float ), cudaMemcpyHostToDevice ) );
	}
	for ( int L = first; L < last; ++L ) {
		Layer lw;
		const std::string pre = prefix( L ), at = pre + ".attn.";
		lw.L = L;
		lw.ratio = c.ratio( L );
		lw.src = c.kv_source( L );
		lw.is_src = lw.src == L;
		lw.isl = c.index_slot( L );
		lw.engram = c.engram( L );
		auto site = [&]( const char* s ) {
			MhcSite w;
			w.hidden = H;
			w.fn = m.dense( pre + ".hc_" + s + "_fn" );
			w.base = m.dense( pre + ".hc_" + s + "_base" );
			w.scale = m.dense( pre + ".hc_" + s + "_scale" );
			w.iters = c.sinkhorn;
			w.rms_eps = c.eps;
			w.hc_eps = c.hc_eps;
			return w;
		};
		lw.hcA = site( "attn" );
		lw.hcF = site( "ffn" );
		lw.attn_norm = m.norm_weights( pre + ".attn_norm.weight", &lw.g_attn_norm );
		lw.ffn_norm = m.norm_weights( pre + ".ffn_norm.weight", &lw.g_ffn_norm );
		// attention
		lw.hl = c.heads / ranks;
		lw.h0 = rank * lw.hl;
		lw.gl = gl;
		lw.g0 = g0;
		lw.qa = m.tuned( at + "wq_a", Kind::Shared );
		lw.qb = m.tuned( at + "wq_b", Kind::Shared );
		lw.kv = m.tuned( at + "wkv", Kind::Shared );
		lw.ob = m.tuned( at + "wo_b", Kind::Shared );
		for ( int g = g0; g < g0 + gl; ++g ) lw.oa.push_back( m.tuned( at + "wo_a.slice." + std::to_string( g ), Kind::Own ) );
		lw.q_norm = m.norm_weights( at + "q_norm.weight", &lw.g_q_norm );
		lw.kv_norm = m.norm_weights( at + "kv_norm.weight", &lw.g_kv_norm );
		lw.sink = m.dense( at + "attn_sink" );
		if ( lw.is_src ) {
			lw.c_wkv = m.dense( at + "compressor.wkv.weight" );
			if ( lw.ratio > 1 ) lw.c_wgate = m.dense( at + "compressor.wgate.weight" );
			lw.c_norm = m.dense( at + "compressor.norm.weight" );
			lw.comp = m.state.f( static_cast<size_t>( max_rows / lw.ratio ) * D );
		}
		// MoE
		m.moe_l.push_back( m.load_moe( L ) );
		// Engram
		if ( lw.engram >= 0 ) {
			lw.ewkv = m.tuned( pre + ".engram.wkv", Kind::Frozen );
			ENGINE_ASSERT( lw.ewkv.k == engram_host().cols() && lw.ewkv.n == ( kHc + 1 ) * H, "dsv41 training model: the Engram projection's shape" );
			const float* qw = m.dense( pre + ".engram.q_weight" );
			const float* kw = m.dense( pre + ".engram.k_weight" );
			lw.ew = m.state.f( static_cast<size_t>( kHc ) * H );
			mul( qw, kw, lw.ew, static_cast<size_t>( kHc ) * H, m.st );
			lw.ekey = m.state.f( Rl * kHc * H );
			lw.evalue = m.state.f( Rl * H );
		}
		if ( m.keep_outputs ) {
			lw.cyA = m.state.f( Rl * H );
			lw.cyF = m.state.f( Rl * H );
			m.kept_bytes += 2 * Rl * H * sizeof( float );
		}
		m.layers.push_back( std::move( lw ) );
		m.last_ids.emplace_back();
		CUDA_CHECK( cudaStreamSynchronize( m.st ) );
		LOG_INFO( "[train] device %d: layer %d loaded (ratio %d%s%s), arena %.2f GiB, host codes %.2f GiB, state %.2f GiB", device, L, c.ratio( L ),
			c.kv_source( L ) == L ? ", kv source" : "", c.engram( L ) >= 0 ? ", Engram" : "", m.arena.offset_bytes / 1073741824.0,
			m.host_codes.offset_bytes / 1073741824.0, m.state.off / 1073741824.0 );
	}
	m.finish_load( "norm.weight", "head", max_rows, c.hc * c.hidden );
	return true;
}

void Model::Impl::engram_kv( Layer& lw, int T ) {
	if ( lw.e_gen == tok_gen && lw.e_rows == T && lw.e_seqs == seqs ) return;
	ENGINE_ASSERT( static_cast<int>( tokens.size() ) == T, "dsv41 training model: the tokens (set_tokens) are not the call's rows" );
	const EngramHost& eh = engram_host();
	const int H = cfg.hidden, Tl = T / ranks, K = eh.cols();
	const size_t TL = static_cast<size_t>( Tl ), mark = ws.off;
	// the rank's rows' table rows on the host, then through the frozen projection column block by column block: the four keys, then the value
	std::vector<float> rows_h( TL * K );
	eh.rows( tokens.data(), T / seqs, rank * Tl, Tl, lw.engram, rows_h.data() );
	phase( "engram rows (host)" );
	float* X = ws.f( TL * K );
	upload( rows_h.data(), rows_h.size() * sizeof( float ), X );
	float *Tw = ws.f( static_cast<size_t>( K ) * H ), *Z = ws.f( TL * H ), *Y = ws.f( TL * H );
	for ( int b = 0; b <= kHc; ++b ) {
		lin_fwd( lw.ewkv, Tw, X, Tl, Z, Y, View{ 0, K, b * H, H } );
		if ( b < kHc ) q4::copy_cols( Y, H, 0, lw.ekey, kHc * H, b * H, Tl, H, false, st );
		else CUDA_CHECK( cudaMemcpyAsync( lw.evalue, Y, TL * H * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );
	ws.off = mark;
	lw.e_gen = tok_gen;
	lw.e_rows = T;
	lw.e_seqs = seqs;
	phase( "engram projection" );
}

void Model::Impl::attention( Layer& lw, const float* a, int T, float* y, const float* dy, float* da ) {
	// this rank's hl heads of D (the rotary part the last R dims), its gl output groups of GH heads each
	const int H = cfg.hidden, D = cfg.head_dim, R = cfg.rope_dim, hl = lw.hl, QR = cfg.q_rank, QD = hl * D, O = cfg.o_rank, gl = lw.gl;
	const int GH = cfg.heads / cfg.o_groups, G = GH * D, W = cfg.window, K = cfg.index_topk, ratio = lw.ratio;
	const View vqb{ 0, QR, lw.h0 * D, QD }, vob{ lw.g0 * O, gl * O, 0, H };
	const size_t mark = ws.off, TR = static_cast<size_t>( T );
	const float* table = ratio > 0 ? rope_yarn : rope_plain;
	const int* pos = maps.pos;
	float *Tqa = ws.f( static_cast<size_t>( H ) * QR ), *Tqb = ws.f( static_cast<size_t>( QR ) * QD ), *Tkv = ws.f( static_cast<size_t>( H ) * D ),
		*Tob = ws.f( static_cast<size_t>( gl ) * O * H );
	std::vector<float*> Toa( gl );
	for ( float*& p : Toa ) p = ws.f( static_cast<size_t>( G ) * O );
	// queries: q = rope( wq_b( q_norm( wq_a a ) ) )
	float *Zqa = ws.f( TR * QR ), *qa = ws.f( TR * QR ), *iq = ws.f( TR ), *qn = ws.f( TR * QR );
	lin_fwd( lw.qa, Tqa, a, T, Zqa, qa );
	q4::rms_forward( qa, lw.q_norm, 1, false, true, T, QR, cfg.eps, iq, qn, st );
	float *Zqb = ws.f( TR * QD ), *q = ws.f( TR * QD );
	lin_fwd( lw.qb, Tqb, qn, T, Zqb, q, vqb );
	rope_forward( q, q, T, hl, D, R, pos, 1, table, false, st );
	// the window's keys / values: kv = rope( kv_norm( wkv a ) ), one shared head
	float *Zkv = ws.f( TR * D ), *kr = ws.f( TR * D ), *ik = ws.f( TR ), *kv = ws.f( TR * D );
	lin_fwd( lw.kv, Tkv, a, T, Zkv, kr );
	q4::rms_forward( kr, lw.kv_norm, 1, false, true, T, D, cfg.eps, ik, kv, st );
	rope_forward( kv, kv, T, 1, D, R, pos, 1, table, false, st );
	phase( "attention projections" );
	// compressed entries: a source makes its own (kept for the layers after it), the others read their source's, detached
	const int nc = ratio > 0 ? maps.nc[ratio] : 0;
	const float* comp = nullptr;
	int* idx_comp = nullptr;
	float *ck = nullptr, *cg = nullptr, *cp = nullptr, *ic = nullptr;
	if ( ratio > 0 ) {
		const Layer& srcl = layers[lw.src - first];
		if ( lw.is_src && nc > 0 ) {
			ck = ws.f( TR * D );
			blas->gemm( false, true, T, D, H, 1.0f, a, lw.c_wkv, 0.0f, ck );
			if ( ratio > 1 ) {
				cg = ws.f( TR * D );
				blas->gemm( false, true, T, D, H, 1.0f, a, lw.c_wgate, 0.0f, cg );
				cp = ws.f( static_cast<size_t>( nc ) * D );
				pool_forward( ck, cg, maps.crow[ratio], nc, D, ratio, cp, st );
			}
			else cp = ck;   // ratio 1: an entry per row
			ic = ws.f( nc );
			q4::rms_forward( cp, lw.c_norm, 1, false, true, nc, D, cfg.eps, ic, lw.comp, st );
			rope_forward( lw.comp, lw.comp, nc, 1, D, R, maps.cpos[ratio], ratio, table, false, st );
		}
		comp = srcl.comp;
		ENGINE_ASSERT( sel_rows == T, "dsv41 training model: the picks (set_selection) are not the call's rows" );
		idx_comp = ws.i( TR * K );
		CUDA_CHECK( cudaMemcpyAsync( idx_comp, sel + static_cast<size_t>( lw.isl ) * sel_rows * K, TR * K * sizeof( int ), cudaMemcpyDeviceToDevice, st ) );
		comp_index_globalize( idx_comp, T, K, maps.base[ratio], st );
		phase( "attention compressed entries" );
	}
	int* idx_win = ws.i( TR * W );
	window_index( pos, T, W, idx_win, st );
	AttnArgs args;
	args.q = q;
	args.kv = kv;
	args.comp = comp;
	args.idx_win = idx_win;
	args.idx_comp = idx_comp;
	args.sink = lw.sink + lw.h0;
	args.rows = T;
	args.heads = hl;
	args.D = D;
	args.n_win = W;
	args.n_comp = ratio > 0 ? K : 0;
	args.scale = 1.0f / std::sqrt( static_cast<float>( D ) );
	float *o = ws.f( TR * QD ), *lse = ws.f( TR * hl );
	attn_forward( args, o, lse, st );
	phase( "attention core" );
	// the output: inverse rope, per group wo_a of its heads, wo_b of the groups' concatenation (this rank's rows of it)
	float* ob = ws.f( TR * QD );
	rope_forward( o, ob, T, hl, D, R, pos, 1, table, true, st );
	std::vector<float*> og( gl ), Zoa( gl );
	float *zg = ws.f( TR * O ), *zc = ws.f( TR * gl * O ), *Zob = ws.f( TR * H );
	for ( int g = 0; g < gl; ++g ) {
		og[g] = ws.f( TR * G );
		Zoa[g] = ws.f( TR * O );
		q4::copy_cols( ob, QD, g * G, og[g], G, 0, T, G, false, st );
		lin_fwd( lw.oa[g], Toa[g], og[g], T, Zoa[g], zg );
		q4::copy_cols( zg, O, 0, zc, gl * O, g * O, T, O, false, st );
	}
	lin_fwd( lw.ob, Tob, zc, T, Zob, y, vob );
	phase( "attention projections" );
	if ( dy ) {
		float *dzc = ws.f( TR * gl * O ), *dzg = ws.f( TR * O ), *dog = ws.f( TR * G ), *dob = ws.f( TR * QD );
		lin_bwd( lw.ob, Tob, zc, Zob, dy, T, dzc, false, vob );
		for ( int g = 0; g < gl; ++g ) {
			q4::copy_cols( dzc, gl * O, g * O, dzg, O, 0, T, O, false, st );
			lin_bwd( lw.oa[g], Toa[g], og[g], Zoa[g], dzg, T, dog, false );
			q4::copy_cols( dog, G, 0, dob, QD, g * G, T, G, false, st );
		}
		rope_backward( dob, dob, T, hl, D, R, pos, 1, table, true, st );
		phase( "attention projections" );
		float *dq = ws.f( TR * QD ), *dkv = ws.fz( TR * D, st );
		float* dcomp = lw.is_src && nc > 0 ? ws.fz( static_cast<size_t>( nc ) * D, st ) : nullptr;
		attn_backward( args, o, lse, dob, dq, dkv, dcomp, nullptr, st );
		phase( "attention core" );
		if ( dcomp ) {
			// the source's entries back into its input: rope, the compressor's norm (frozen), the pool, the compressor's projections
			rope_backward( dcomp, dcomp, nc, 1, D, R, maps.cpos[ratio], ratio, table, false, st );
			float* dcp = ws.fz( static_cast<size_t>( nc ) * D, st );
			q4::rms_backward( cp, lw.c_norm, 1, false, true, nc, D, ic, dcomp, dcp, st );
			if ( ratio > 1 ) {
				float *dck = ws.fz( TR * D, st ), *dcg = ws.fz( TR * D, st );
				pool_backward( ck, cg, maps.crow[ratio], nc, D, ratio, dcp, dck, dcg, st );
				blas->gemm( false, false, T, H, D, 1.0f, dck, lw.c_wkv, 1.0f, da );
				blas->gemm( false, false, T, H, D, 1.0f, dcg, lw.c_wgate, 1.0f, da );
			}
			else blas->gemm( false, false, T, H, D, 1.0f, dcp, lw.c_wkv, 1.0f, da );
			phase( "attention compressed entries" );
		}
		rope_backward( dkv, dkv, T, 1, D, R, pos, 1, table, false, st );
		float* dkr = ws.fz( TR * D, st );
		q4::rms_backward( kr, lw.kv_norm, 1, false, true, T, D, ik, dkv, dkr, st, lw.g_kv_norm );
		lin_bwd( lw.kv, Tkv, a, Zkv, dkr, T, da, true );
		rope_backward( dq, dq, T, hl, D, R, pos, 1, table, false, st );
		float *dqn = ws.f( TR * QR ), *dqa = ws.fz( TR * QR, st );
		lin_bwd( lw.qb, Tqb, qn, Zqb, dq, T, dqn, false, vqb );
		q4::rms_backward( qa, lw.q_norm, 1, false, true, T, QR, iq, dqn, dqa, st, lw.g_q_norm );
		lin_bwd( lw.qa, Tqa, a, Zqa, dqa, T, da, true );
		phase( "attention projections" );
	}
	ws.off = mark;
}

void Model::Impl::run( int L, const float* x_in, const float* pre_in, float* x_out, float* pre_out, int T, const float* dx_out, const float* dpre_out,
	float* dx_in, float* dpre_in, bool keep, int n_seqs ) {
	const int li = L - first;
	ENGINE_ASSERT( li >= 0 && li < static_cast<int>( layers.size() ), "dsv41 training model: a layer outside the range" );
	Layer& lw = layers[li];
	const bool bwd = dx_out != nullptr;
	begin_call( T, n_seqs );
	keep = keep && keep_outputs;
	ensure_maps( T, n_seqs );
	const int H = cfg.hidden, Tl = T / ranks;
	const size_t TR = static_cast<size_t>( T ), TL = static_cast<size_t>( Tl ), flat = static_cast<size_t>( kHc ) * H;
	const bool cached = bwd && lw.cached;
	const float* pin = pre_in ? pre_in : ident;
	ENGINE_ASSERT( bwd || ( x_out != nullptr && pre_out != nullptr ), "dsv41 training model: a forward needs x_out and pre_out" );
	mark_start();
	const int sb = stage_call( li, bwd, keep );
	// Engram on the input streams (X0: the layer's streams after it)
	const float* X0 = x_in;
	if ( lw.engram >= 0 ) {
		engram_kv( lw, T );
		float* Xe = ws.f( TL * flat );
		engram_forward( x_in, lw.ekey, lw.evalue, lw.ew, nullptr, Tl, H, cfg.eps, kEngramClamp, Xe, nullptr, nullptr, st );
		X0 = Xe;
		phase( "engram gate" );
	}
	// Attention site: its pre / post / comb from X0, the attention's input the collapse of X0 with the previous pre
	const MhcSiteCache ca = mhc_site_cache( ws.f( TL * kMhcSiteCacheFloats ), Tl );
	float *preA = ws.f( TL * kHc ), *postA = ws.f( TL * kHc ), *combA = ws.f( TL * kHcComb ), *invA = ws.f( TL ), *aA_l = ws.f( TL * H );
	mhc_site_forward( *blas, lw.hcA, X0, Tl, ca, preA, postA, combA );
	mhc_collapse_forward( X0, pin, lw.attn_norm, Tl, H, cfg.eps, invA, aA_l, st );
	phase( "mhc sites" );
	const float* aA = gather( aA_l, TL * H );
	float* yA = lw.cyA;
	if ( !cached ) {
		// the FFN site's inputs need yA first: the sublayer's forward alone here (in the backward its forward and backward run after the FFN's)
		float* part = ws.f( TR * H );
		attention( lw, aA, T, part, nullptr, nullptr );
		yA = reduce_rows( part, TL * H );
		if ( keep ) CUDA_CHECK( cudaMemcpyAsync( lw.cyA, yA, TL * H * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
	}
	float* X1 = ws.f( TL * flat );
	g5::mhc_post_forward( X0, postA, combA, yA, Tl, H, X1, st );
	// FFN site: its pre goes out (pre_out), the FFN's input the collapse of X1 with the attention site's pre
	const MhcSiteCache cf = mhc_site_cache( ws.f( TL * kMhcSiteCacheFloats ), Tl );
	float *preF = bwd ? ws.f( TL * kHc ) : pre_out, *postF = ws.f( TL * kHc ), *combF = ws.f( TL * kHcComb ), *invF = ws.f( TL ), *aF_l = ws.f( TL * H );
	mhc_site_forward( *blas, lw.hcF, X1, Tl, cf, preF, postF, combF );
	mhc_collapse_forward( X1, preA, lw.ffn_norm, Tl, H, cfg.eps, invF, aF_l, st );
	phase( "mhc sites" );
	const float* aF = gather( aF_l, TL * H );
	if ( !bwd ) {
		float* yF = ffn_forward( li, sb, aF, aF_l, T );
		if ( keep ) {
			CUDA_CHECK( cudaMemcpyAsync( lw.cyF, yF, TL * H * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
			lw.cached = true;
		}
		g5::mhc_post_forward( X1, postF, combF, yF, Tl, H, x_out, st );
		phase( "mhc sites" );
		return;
	}
	lw.cached = false;
	// Backward. FFN post step: dX1 = comb^T dx_out, dyF = sum_h post_h dx_out_h and dcombF need no yF (yA stands in); dpostF once yF is there
	float *dX1 = ws.fz( TL * flat, st ), *dyF_l = ws.f( TL * H ), *dpostF = ws.f( TL * kHc ), *dcombF = ws.f( TL * kHcComb );
	float* yF = cached ? lw.cyF : nullptr;
	g5::mhc_post_backward( X1, postF, combF, cached ? yF : yA, dx_out, Tl, H, dX1, dyF_l, dpostF, dcombF, st );
	const float* dyF = gather( dyF_l, TL * H );
	{
		float* daF_l = ffn_backward( li, sb, aF, aF_l, T, dyF, dyF_l, &yF );
		if ( !cached ) {
			float* dy_unused = ws.f( TL * H );
			q4::apply_backward( dx_out, postF, yF, Tl, H, kHc, dy_unused, dpostF, st );
		}
		// the FFN's collapse (its pre is the attention site's: dpreA), then the FFN site from dpre_out, dpostF, dcombF
		float* dpreA = ws.f( TL * kHc );
		mhc_collapse_backward( X1, preA, lw.ffn_norm, invF, daF_l, Tl, H, dX1, dpreA, lw.g_ffn_norm, st );
		float* hscr = ws.f( mhc_site_scratch_floats( lw.hcF, Tl ) );
		mhc_site_backward( *blas, lw.hcF, X1, Tl, cf, dpre_out, dpostF, dcombF, dX1, hscr );
		phase( "mhc sites bwd" );
		// Attention post step, the attention, its collapse (pre_in's gradient out) and the attention site from dpreA
		float* dX0 = lw.engram >= 0 ? ws.fz( TL * flat, st ) : dx_in;
		if ( lw.engram < 0 ) CUDA_CHECK( cudaMemsetAsync( dx_in, 0, TL * flat * sizeof( float ), st ) );
		float *dyA_l = ws.f( TL * H ), *dpostA = ws.f( TL * kHc ), *dcombA = ws.f( TL * kHcComb );
		g5::mhc_post_backward( X0, postA, combA, yA, dX1, Tl, H, dX0, dyA_l, dpostA, dcombA, st );
		const float* dyA = gather( dyA_l, TL * H );
		float* partA = ws.f( TR * H );   // the sublayer's output again (not needed)
		float* dpartA = ws.fz( TR * H, st );
		phase( "mhc sites bwd" );
		attention( lw, aA, T, partA, dyA, dpartA );
		float* daA_l = reduce_rows( dpartA, TL * H );
		mhc_collapse_backward( X0, pin, lw.attn_norm, invA, daA_l, Tl, H, dX0, pre_in ? dpre_in : nullptr, lw.g_attn_norm, st );
		if ( !pre_in && dpre_in ) CUDA_CHECK( cudaMemsetAsync( dpre_in, 0, TL * kHc * sizeof( float ), st ) );
		float* hscrA = ws.f( mhc_site_scratch_floats( lw.hcA, Tl ) );
		mhc_site_backward( *blas, lw.hcA, X0, Tl, ca, dpreA, dpostA, dcombA, dX0, hscrA );
		phase( "mhc sites bwd" );
		if ( lw.engram >= 0 ) {
			engram_backward( x_in, lw.ekey, lw.evalue, lw.ew, nullptr, dX0, Tl, H, cfg.eps, kEngramClamp, dx_in, st );
			phase( "engram gate" );
		}
	}
}

void Model::set_tokens( const int* ids, int rows ) {
	p_->tokens.assign( ids, ids + rows );
	++p_->tok_gen;
}

void Model::set_selection( const int* sel, int rows ) {
	Impl& m = *p_;
	ENGINE_ASSERT( rows <= m.max_rows, "dsv41 training model: more rows of picks than the model holds" );
	CUDA_CHECK( cudaSetDevice( device_ ) );
	const size_t n = cfg_.index_sources.size() * static_cast<size_t>( rows ) * cfg_.index_topk;
	CUDA_CHECK( cudaStreamSynchronize( m.st ) );   // the layer calls reading the previous picks are done
	CUDA_CHECK( cudaMemcpy( m.sel, sel, n * sizeof( int ), cudaMemcpyHostToDevice ) );
	m.sel_rows = rows;
}

void Model::forward( int L, const float* x_in, const float* pre_in, float* x_out, float* pre_out, int rows, bool keep, int seqs ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	p_->run( L, x_in, pre_in, x_out, pre_out, rows, nullptr, nullptr, nullptr, nullptr, keep, seqs );
}

void Model::backward( int L, const float* x_in, const float* pre_in, const float* dx_out, const float* dpre_out, float* dx_in, float* dpre_in, int rows,
	int seqs ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	p_->run( L, x_in, pre_in, nullptr, nullptr, rows, dx_out, dpre_out, dx_in, dpre_in, false, seqs );
}

double Model::head( const float* x, const float* pre, int rows, const Teacher& t, float* dx, float* dpre, double* tv_sum ) {
	Impl& m = *p_;
	CUDA_CHECK( cudaSetDevice( device_ ) );
	m.head_begin( rows );
	const int H = cfg_.hidden, Tl = rows / m.ranks;
	const size_t TL = static_cast<size_t>( Tl );
	// h = norm( the streams collapsed with the last pre ) on the rank's rows, then all rows for the vocabulary slice
	const float* pin = pre ? pre : m.ident;
	float *inv = m.ws.f( TL ), *hn_l = m.ws.f( TL * H );
	mhc_collapse_forward( x, pin, m.fnorm, Tl, H, cfg_.eps, inv, hn_l, m.st );
	const float* hn = m.gather( hn_l, TL * H );
	float* dhn = nullptr;
	const double total = m.vocab_loss( hn, rows, t, tv_sum, dx ? &dhn : nullptr );
	if ( dx == nullptr ) return total;
	CUDA_CHECK( cudaMemsetAsync( dx, 0, TL * kHc * H * sizeof( float ), m.st ) );
	mhc_collapse_backward( x, pin, m.fnorm, inv, dhn, Tl, H, dx, pre ? dpre : nullptr, m.g_fnorm, m.st );
	if ( !pre && dpre ) CUDA_CHECK( cudaMemsetAsync( dpre, 0, TL * kHc * sizeof( float ), m.st ) );
	m.phase( "head bwd" );
	return total;
}

std::vector<Tuned*> Model::tensors() {
	std::vector<Tuned*> v;
	for ( size_t li = 0; li < p_->layers.size(); ++li ) {
		Layer& lw = p_->layers[li];
		for ( Tuned* t : { &lw.qa, &lw.qb, &lw.kv, &lw.ob } ) if ( t->k > 0 ) v.push_back( t );
		p_->shared_tensors( static_cast<int>( li ), v );
		for ( Tuned& t : lw.oa ) if ( t.k > 0 ) v.push_back( &t );
		p_->routed_tensors( static_cast<int>( li ), v );
	}
	if ( p_->head ) v.push_back( &p_->lm );
	return v;
}

void Model::best_scales( std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out ) {
	p_->best_scales( tensors(), out );
}

// ---- the teacher's picks ----

bool Selections::open( const std::string& path, const Config& c, int seq ) {
	path_ = path;
	seq_ = seq;
	topk_ = c.index_topk;
	sources_ = c.index_sources;
	ratios_.clear();
	for ( int s : sources_ ) ratios_.push_back( c.ratio( s ) );
	recs_.clear();
	rows_ = 0;
	const int S = static_cast<int>( sources_.size() );
	if ( S == 0 || seq <= 0 ) return false;
	FILE* f = std::fopen( path.c_str(), "rb" );
	if ( !f ) {
		LOG_ERROR( "[train] %s: cannot open the index selections", path.c_str() );
		return false;
	}
	long long off = 0;
	int base = 0, slots = 0;
	bool opened = false;
	long n_rec = 0;
	int hdr[5];
	while ( std::fread( hdr, sizeof( int ), 5, f ) == 5 ) {
		const int layer = hdr[0], m = hdr[1], slot = hdr[2], pos = hdr[3], k = hdr[4];
		off += 5 * static_cast<long long>( sizeof( int ) );
		if ( k != topk_ || m <= 0 || slot < 0 || pos < 0 ) {
			LOG_ERROR( "[train] %s: a record of %d rows x %d picks at slot %d, position %d (the model picks %d)", path.c_str(), m, k, slot, pos, topk_ );
			std::fclose( f );
			return false;
		}
		if ( layer == sources_[0] && slot == 0 && pos == 0 ) {
			// the next group of rows, side by side one a slot
			base += slots;
			slots = 0;
			opened = true;
		}
		int s = -1;
		for ( int i = 0; i < S; ++i ) if ( sources_[i] == layer ) s = i;
		if ( !opened || s < 0 ) {
			LOG_ERROR( "[train] %s: a record of layer %d before the first group (or not an index source)", path.c_str(), layer );
			std::fclose( f );
			return false;
		}
		slots = std::max( slots, slot + 1 );
		const int row = base + slot;
		if ( static_cast<size_t>( row + 1 ) * S > recs_.size() ) recs_.resize( static_cast<size_t>( row + 1 ) * S );
		Rec r;
		r.pos = pos;
		r.rows = m;
		r.off = off;
		recs_[static_cast<size_t>( row ) * S + s].push_back( r );
		off += static_cast<long long>( m ) * k * sizeof( int );
		if ( fseeko( f, static_cast<off_t>( off ), SEEK_SET ) != 0 ) break;
		++n_rec;
	}
	std::fclose( f );
	rows_ = base + slots;
	recs_.resize( static_cast<size_t>( rows_ ) * S );
	// every row's positions covered by each source
	long gaps = 0;
	for ( int r = 0; r < rows_; ++r )
		for ( int s = 0; s < S; ++s ) {
			std::vector<char> cov( seq, 0 );
			for ( const Rec& e : recs_[static_cast<size_t>( r ) * S + s] )
				for ( int i = 0; i < e.rows && e.pos + i < seq; ++i ) cov[e.pos + i] = 1;
			for ( char v : cov ) gaps += !v;
		}
	LOG_INFO( "[train] %s: %ld records, %d rows of %d positions, %d index sources%s", path.c_str(), n_rec, rows_, seq, S,
		gaps ? " (some positions without picks: they attend their window alone)" : "" );
	if ( gaps ) LOG_WARN( "[train] %s: %ld (row, source, position) entries without a record", path.c_str(), gaps );
	return rows_ > 0;
}

long Selections::read( const std::vector<int>& sqs, std::vector<int>& out ) const {
	const int S = static_cast<int>( sources_.size() ), n = static_cast<int>( sqs.size() );
	const size_t K = static_cast<size_t>( topk_ ), rows = static_cast<size_t>( n ) * seq_;
	out.assign( static_cast<size_t>( S ) * rows * K, -1 );
	FILE* f = std::fopen( path_.c_str(), "rb" );
	ENGINE_ASSERT( f != nullptr, "dsv41 selections: the index file went away" );
	std::vector<int> buf;
	long dropped = 0;
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( sqs[i] >= 0 && sqs[i] < rows_, "dsv41 selections: a sequence past the index file's rows" );
		for ( int s = 0; s < S; ++s ) {
			int* dst = out.data() + ( static_cast<size_t>( s ) * rows + static_cast<size_t>( i ) * seq_ ) * K;
			for ( const Rec& e : recs_[static_cast<size_t>( sqs[i] ) * S + s] ) {
				const int m = std::min( e.rows, seq_ - e.pos );
				if ( m <= 0 ) continue;
				buf.resize( static_cast<size_t>( m ) * K );
				const bool ok = fseeko( f, static_cast<off_t>( e.off ), SEEK_SET ) == 0 && std::fread( buf.data(), sizeof( int ), buf.size(), f ) == buf.size();
				ENGINE_ASSERT( ok, "dsv41 selections: a short read of the index file" );
				std::memcpy( dst + static_cast<size_t>( e.pos ) * K, buf.data(), buf.size() * sizeof( int ) );
			}
			// the picks a position may see: entry j of ratio r is visible to position p when j < ( p + 1 ) / r
			const int ratio = std::max( ratios_[s], 1 );
			for ( int p = 0; p < seq_; ++p ) {
				const int lim = ( p + 1 ) / ratio;
				int* row = dst + static_cast<size_t>( p ) * K;
				for ( size_t j = 0; j < K; ++j ) {
					if ( row[j] < 0 ) continue;
					if ( row[j] >= lim ) {
						row[j] = -1;
						++dropped;
					}
				}
			}
		}
	}
	std::fclose( f );
	return dropped;
}

} // namespace engine::train::dsv41
