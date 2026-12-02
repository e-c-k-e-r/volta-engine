// The deepseek_v41 training model (engine/train/dsv41.h): loading a range of layers of a DeepSeek-V4.1-Flash EXL3 checkpoint (tensor
// parallel: a rank's share of them), each layer's forward and its backward (the forward recomputed) carrying the streams and the lagged pre,
// the Engram constants from the token history, the teacher's compressed-entry picks, the KL head and Adam on the scales.
#include "engine/train/dsv41.h"
#include "engine/train/glm5_moe.h"
#include "pools.h"
#include "engine/config.h"
#include "engine/core/arena.h"
#include "engine/core/log.h"
#include "engine/loader/safetensors.h"
#include "reconstruct.cuh"
#include "exl3_vl.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if defined( ENGINE_HAVE_NCCL )
#include <nccl.h>
#endif
#include <nlohmann/json.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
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

#if defined( ENGINE_HAVE_NCCL )
#define DS_NCCL( x ) \
	do { \
		const ncclResult_t r_ = ( x ); \
		ENGINE_ASSERT( r_ == ncclSuccess, "dsv41 training model: an NCCL call failed" ); \
	} while ( 0 )
#endif

// Rows r0 .. r0 + k and columns c0 .. c0 + n of a tensor (k, n < 0: to the end)
struct View {
	int r0 = 0, k = -1, c0 = 0, n = -1;
};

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

enum class Kind { Shared, Own, Frozen };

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
	// MoE: the router [experts, hidden] and its selection bias, this rank's experts (indexed by expert, the others empty), the shared expert
	const float *router = nullptr, *bias = nullptr;
	std::vector<Tuned> eg, eu, ed;
	float** etab = nullptr;            // device: per expert, (kind * 4 + q) * experts + e for kind gate / up / down and q su / sv / gu / gv
	Tuned sg, su, sd;
	size_t code_lo = 0, code_hi = 0;   // with host codes: the experts' codes' range of the host arena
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

struct Model::Impl {
	Config cfg;
	cudaStream_t st = nullptr;
	std::unique_ptr<Blas> blas;
	engine::loader::SafeTensorsRepo repo;
	pod::MemoryArena arena{};        // codes, FP16 scales, the dense loads' room (with expert_host: the routed experts' codes elsewhere)
	pod::MemoryArena host_codes{};   // with expert_host: the routed experts' codes, pinned host memory
	bool expert_host = true;
	double expert_device_gib = 0.0;  // with expert_host: whole layers' codes kept on the device up to this size
	std::vector<bool> host_layer;    // per layer of the range: its experts' codes in host memory
	// Two device stages of one layer's expert codes each (expert_host), copied on their own stream; ready: the copy landed, done: the last
	// layer call reading it finished
	struct Stage {
		char* base = nullptr;
		int layer = -1;
		cudaEvent_t ready = nullptr, done = nullptr;
	};
	Stage stage[2];
	cudaStream_t cst = nullptr;
	size_t stage_bytes = 0;
	int stage_last = 0;
	// A layer call's small tables (the routes, the decode jobs, the row maps, the Engram rows) go to the device through mapped pinned memory
	// and a kernel (upload_words): a copy would wait on the copy engine behind the stage copy of the next layer's codes. The offset restarts at
	// each layer call (the previous call's uploads were read: its routed experts synchronized after its last upload)
	char* up_host = nullptr;
	size_t up_cap = 0, up_off = 0;
	void upload( const void* src, size_t bytes, void* dst ) {
		const size_t at = ( up_off + 15 ) / 16 * 16;
		if ( at + bytes > up_cap ) {
			// grown before anything of this call is written past the old room (the uploads queued so far read it: wait for them)
			CUDA_CHECK( cudaStreamSynchronize( st ) );
			if ( up_host ) CUDA_CHECK( cudaFreeHost( up_host ) );
			up_cap = std::max<size_t>( 2 * ( at + bytes ), 1 << 20 );
			CUDA_CHECK( cudaHostAlloc( reinterpret_cast<void**>( &up_host ), up_cap, cudaHostAllocMapped | cudaHostAllocPortable ) );
		}
		std::memcpy( up_host + at, src, bytes );
		void* mapped = nullptr;
		CUDA_CHECK( cudaHostGetDevicePointer( &mapped, up_host + at, 0 ) );
		g5::upload_words( mapped, dst, ( bytes + 3 ) / 4 * 4, st );
		up_off = at + bytes;
	}
	Pool state;                      // the FP32 dense copies, the expert tables, the kept outputs, the row maps, the picks, the Engram rows
	size_t dense_bytes = 0, kept_bytes = 0;
	Workspace ws;
	ParamPool shared_p;              // the scales of the tensors every rank holds
	ParamPool own_p;                 // the scales of this rank's experts and wo_a groups
	ParamPool frozen_p;              // the Engram projections' scales (never stepped)
	ParamPool norm_p;                // the norm weights (s0: the checkpoint's, a: log deltas, s: current)
	std::vector<Dense> dense_t;
	bool train_norms = true;
	bool keep_outputs = true;
	bool opt_host = false;
	int opt_bits = 32;
	std::vector<Layer> layers;
	int first = 0;
	int rank = 0, ranks = 1;
	void* comm = nullptr;
	int e0 = 0, e1 = 0;              // this rank's experts
	float *fnorm = nullptr, *g_fnorm = nullptr;
	Tuned lm;
	bool head = false;
	int max_rows = 0;
	int seqs = 1;                    // the current layer call's sequences
	bool frozen = false;
	bool fp16 = true;
	bool timing = false;
	float tv_weight = 0.0f;          // the head's objective ( 1 - w ) KL + w TV
	std::map<std::string, double> times;
	std::chrono::steady_clock::time_point t_mark;
	std::vector<std::vector<int>> last_ids;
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
	static constexpr int kLmChunk = 8192;
	static constexpr int kGroupExperts = 8;   // routed experts per group (their decoded cores: 8 x 3 x hidden x inter)
	static constexpr int kGroupRows = 4096;
	static constexpr float kEngramClamp = 1e-6f;

	void phase( const char* name ) {
		if ( !timing ) return;
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		const auto now = std::chrono::steady_clock::now();
		times[name] += std::chrono::duration<double>( now - t_mark ).count();
		t_mark = now;
	}
	void mark_start() {
		if ( !timing ) return;
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		t_mark = std::chrono::steady_clock::now();
	}

	// ---- collectives (ranks > 1), the time of each counted as comm rather than the phase around it ----
	template <class F>
	void collective( F&& f ) {
		if ( !timing ) {
			f();
			return;
		}
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		const auto t0 = std::chrono::steady_clock::now();
		f();
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		const auto t1 = std::chrono::steady_clock::now();
		times["comm (and waits for the other ranks)"] += std::chrono::duration<double>( t1 - t0 ).count();
		t_mark += t1 - t0;
	}
#if defined( ENGINE_HAVE_NCCL )
	ncclComm_t nc() const { return static_cast<ncclComm_t>( comm ); }
#endif
	// All ranks' blocks of per_rank values (a row-sharded [rows / ranks, cols]) as one [ranks * per_rank] in rank order
	const float* gather( const float* mine, size_t per_rank ) {
		if ( ranks == 1 ) return mine;
		float* all = ws.f( per_rank * ranks );
#if defined( ENGINE_HAVE_NCCL )
		collective( [&] { DS_NCCL( ncclAllGather( mine, all, per_rank, ncclFloat, nc(), st ) ); } );
#endif
		return all;
	}
	// The rank's block of the sum over the ranks of a [ranks * per_rank] partial
	float* reduce_rows( float* part, size_t per_rank ) {
		if ( ranks == 1 ) return part;
		float* mine = ws.f( per_rank );
#if defined( ENGINE_HAVE_NCCL )
		collective( [&] { DS_NCCL( ncclReduceScatter( part, mine, per_rank, ncclFloat, ncclSum, nc(), st ) ); } );
#endif
		return mine;
	}
	void sum_ranks( float* buf, size_t n ) {
		if ( ranks == 1 || n == 0 ) return;
#if defined( ENGINE_HAVE_NCCL )
		collective( [&] { DS_NCCL( ncclAllReduce( buf, buf, n, ncclFloat, ncclSum, nc(), st ) ); } );
#endif
	}
	void bcast_ints( int* buf, size_t n ) {
		if ( ranks == 1 ) return;
#if defined( ENGINE_HAVE_NCCL )
		collective( [&] { DS_NCCL( ncclBroadcast( buf, buf, n, ncclInt32, 0, nc(), st ) ); } );
#endif
	}

	// ---- loading ----
	// A dense tensor as FP32 in the state pool: blocks of its rows (first row, rows; a 1-D tensor's rows are its values) end to end, or
	// with none the whole tensor (its load into the arena only the copy's source: the arena is rewound after)
	const float* dense( const std::string& name, const std::vector<std::pair<size_t, size_t>>& blocks = {} ) {
		const size_t mark = arena.offset_bytes;
		pod::TensorView t = repo.load( name.c_str(), arena, st, pod::DType::FP32 );
		ENGINE_ASSERT( t.data != nullptr, "dsv41 training model: a dense tensor is missing" );
		const size_t n = t.numel(), rows = static_cast<size_t>( t.shape[0] ), row_len = n / rows;
		size_t total = 0;
		for ( const auto& b : blocks ) {
			ENGINE_ASSERT( b.first + b.second <= rows, "dsv41 training model: a dense tensor's rows out of range" );
			total += b.second;
		}
		if ( blocks.empty() ) total = rows;
		float* p = state.f( total * row_len );
		dense_bytes += total * row_len * sizeof( float );
		const float* src = static_cast<const float*>( t.data );
		if ( blocks.empty() ) CUDA_CHECK( cudaMemcpyAsync( p, src, n * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
		size_t o = 0;
		for ( const auto& b : blocks ) {
			CUDA_CHECK( cudaMemcpyAsync( p + o * row_len, src + b.first * row_len, b.second * row_len * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
			o += b.second;
		}
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		arena.offset_bytes = mark;
		return p;
	}
	// A trainable dense tensor in pool P: its current values (returned; the checkpoint's become the pool's reference after the
	// load), its gradient into *grad
	float* pooled( ParamPool& P, const std::string& name, float** grad ) {
		const size_t mark = arena.offset_bytes;
		pod::TensorView t = repo.load( name.c_str(), arena, st, pod::DType::FP32 );
		ENGINE_ASSERT( t.data != nullptr, "dsv41 training model: a trainable dense tensor is missing" );
		const size_t n = t.numel(), o = P.take( n );
		CUDA_CHECK( cudaMemcpyAsync( P.s + o, t.data, n * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		arena.offset_bytes = mark;
		Dense d;
		d.name = name;
		d.w = P.s + o;
		d.g = P.g + o;
		d.n = static_cast<int>( n );
		dense_t.push_back( d );
		if ( grad ) *grad = P.g + o;
		return P.s + o;
	}
	float* norm_weights( const std::string& name, float** grad ) { return pooled( norm_p, name, grad ); }

	ParamPool& pool_of( Kind kind ) { return kind == Kind::Own ? own_p : kind == Kind::Frozen ? frozen_p : shared_p; }

	// host: a routed expert's codes go to the host arena
	Tuned tuned( const std::string& name, Kind kind, bool host = false ) {
		Tuned t;
		t.name = name;
		const size_t mark = arena.offset_bytes;
		t.w = repo.load_linear( name.c_str(), arena, 4, st, host ? &host_codes : nullptr );
		ENGINE_ASSERT( t.w.w0.data != nullptr && t.w.type == pod::QuantType::TRELLIS, "dsv41 training model: an EXL3 tensor is missing" );
		t.k = t.w.w1.shape[0];
		t.n = t.w.w2.shape[0];
		ParamPool& P = pool_of( kind );
		const size_t ou = P.take( t.k ), ov = P.take( t.n );
		t.su = P.s + ou;
		t.gu = P.g + ou;
		t.sv = P.s + ov;
		t.gv = P.g + ov;
		q4::half_to_float( t.w.w1.data, t.su, t.k, st );   // the checkpoint's values (the pool's reference copy taken after the load)
		q4::half_to_float( t.w.w2.data, t.sv, t.n, st );
		if ( host && t.w.w3.data == nullptr && t.w.w4.data == nullptr ) {
			// the codes in host memory and the scales copied: the FP16 scales' room back
			CUDA_CHECK( cudaStreamSynchronize( st ) );
			arena.offset_bytes = mark;
			t.w.w1.data = t.w.w2.data = nullptr;
		}
		return t;
	}

	View whole( const Tuned& t, View v ) const {
		if ( v.k < 0 ) v.k = t.k - v.r0;
		if ( v.n < 0 ) v.n = t.n - v.c0;
		return v;
	}

	// The core of t (unit scales) over the view into T [k, n], FP16 with fp16 (the buffer sized for floats either way), else FP32
	void decode( const Tuned& t, float* T, const View& v ) {
		const auto* codes = static_cast<const uint16_t*>( t.w.w0.data );
		const auto* starts = static_cast<const uint16_t*>( t.w.w3.data );
		const auto* gains = static_cast<const uint8_t*>( t.w.w4.data );
		std::chrono::steady_clock::time_point t0;
		if ( timing ) {
			CUDA_CHECK( cudaStreamSynchronize( st ) );
			t0 = std::chrono::steady_clock::now();
		}
		EXL3_TILES_CALL( t.w.volta_tiles, reconstruct_had_block, T, codes, starts, gains, t.w.bits, t.w.mcg, t.w.mul1, v.r0, v.k, v.c0, v.n, t.n, fp16, st );
		if ( timing ) {
			CUDA_CHECK( cudaStreamSynchronize( st ) );
			times["(decode, inside the phases)"] += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
		}
	}

	ScaledLinear sl( Tuned& t, const float* T, const View& v ) {
		ScaledLinear l;
		l.k = v.k;
		l.n = v.n;
		if ( fp16 ) l.T16 = T;
		else l.T = T;
		l.su = t.su + v.r0;
		l.sv = t.sv + v.c0;
		l.dsu = t.gu + v.r0;
		l.dsv = t.gv + v.c0;
		return l;
	}

	// Y = X W_t over the view (X [rows, k], Y [rows, n]), Z kept for the backward; T [k, n] decoded here
	void lin_fwd( Tuned& t, float* T, const float* X, int rows, float* Z, float* Y, View v = {} ) {
		v = whole( t, v );
		decode( t, T, v );
		float* scr = ws.f( static_cast<size_t>( rows ) * v.k );
		scaled_linear_forward( *blas, sl( t, T, v ), X, rows, Z, Y, scr );
	}
	void lin_bwd( Tuned& t, const float* T, const float* X, const float* Z, const float* dY, int rows, float* dX, bool add, View v = {} ) {
		v = whole( t, v );
		float* sn = ws.f( static_cast<size_t>( rows ) * v.n );
		float* sk = ws.f( static_cast<size_t>( rows ) * v.k );
		scaled_linear_backward( *blas, sl( t, T, v ), X, Z, dY, rows, dX, sn, sk, add );
	}

	// ---- the expert stages ----
	// The stage holding layer li's codes; when none does, the copy into one started (the stage other than avoid's, else the one used less
	// recently)
	int stage_load( int li, int avoid ) {
		for ( int b = 0; b < 2; ++b ) if ( stage[b].layer == li ) return b;
		const int b = avoid >= 0 ? 1 - avoid : 1 - stage_last;
		const Layer& lw = layers[li];
		CUDA_CHECK( cudaStreamWaitEvent( cst, stage[b].done, 0 ) );
		CUDA_CHECK( cudaMemcpyAsync( stage[b].base, static_cast<const char*>( host_codes.base_ptr ) + lw.code_lo, lw.code_hi - lw.code_lo,
			cudaMemcpyHostToDevice, cst ) );
		CUDA_CHECK( cudaEventRecord( stage[b].ready, cst ) );
		stage[b].layer = li;
		return b;
	}
	// At a layer call's start: the stage of layer li's codes (-1: on the device) and the copy of the layer expected next (next, -1: none)
	// started
	int stage_start( int li, int next ) {
		const int b = host_layer[li] ? stage_load( li, -1 ) : -1;
		if ( b >= 0 ) stage_last = b;
		if ( next >= 0 && next != li ) stage_load( next, b );
		return b;
	}
	// Before the routed experts: the stream waits for the stage's copy
	void stage_wait( int b ) {
		if ( b < 0 ) return;
		CUDA_CHECK( cudaStreamWaitEvent( st, stage[b].ready, 0 ) );
		phase( "expert stage waits" );
	}
	// The next layer of the range with its codes in host memory from li in direction dir (-1: none)
	int next_moe( int li, int dir ) const {
		for ( int j = li + dir; j >= 0 && j < static_cast<int>( layers.size() ); j += dir ) if ( host_layer[j] ) return j;
		return -1;
	}
	// A routed expert projection's codes as the decode reads them: in the stage sb (host codes), else where they were loaded
	const void* codes( const Layer& lw, const Tuned& t, int sb ) const {
		if ( sb < 0 ) return t.w.w0.data;
		const size_t off = static_cast<size_t>( static_cast<const char*>( t.w.w0.data ) - static_cast<const char*>( host_codes.base_ptr ) );
		return stage[sb].base + ( off - lw.code_lo );
	}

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
	// Sublayers on a [T, hidden] (all rows) -> y [T, hidden], with ranks > 1 the rank's partial sum; with dy (all rows), the backward into da
	// (+=, partial) after the forward
	void attention( Layer& lw, const float* a, int T, float* y, const float* dy, float* da );
	// The router and this rank's routed experts (y: overwritten, null: not wanted; sb: the stage of their codes, -1: none)
	void moe( Layer& lw, int sb, const float* a, int T, float* y, const float* dy, float* da );
	// Y = down( act( X gate ) ( X up ) ) on rows of this rank (Y overwritten), with dY its backward into dX (+=): the shared expert (the clamp
	// before the SiLU)
	void mlp( Tuned& g, Tuned& u, Tuned& d, const float* X, int rows, float* Y, const float* dY, float* dX, int inter );
};

Model::Model() : p_( std::make_unique<Impl>() ) {}

Model::~Model() {
	if ( !p_ ) return;
	cudaSetDevice( device_ );
	if ( p_->st ) cudaStreamSynchronize( p_->st );
	if ( p_->cst ) cudaStreamSynchronize( p_->cst );
	p_->state.release();
	p_->ws.release();
	p_->shared_p.release();
	p_->own_p.release();
	p_->frozen_p.release();
	p_->norm_p.release();
	for ( Impl::Stage& s : p_->stage ) {
		if ( s.base ) cudaFree( s.base );
		if ( s.ready ) cudaEventDestroy( s.ready );
		if ( s.done ) cudaEventDestroy( s.done );
	}
	if ( p_->up_host ) cudaFreeHost( p_->up_host );
	engine::core::arena_destroy( p_->arena );
	engine::core::arena_destroy( p_->host_codes );
	if ( p_->cst ) cudaStreamDestroy( p_->cst );
	if ( p_->st ) cudaStreamDestroy( p_->st );
}

backend::stream_t Model::stream() const { return p_->st; }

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
	m.first = first;
	m.max_rows = max_rows;
	m.rank = rank;
	m.ranks = ranks;
	m.comm = comm;
	const Config& c = cfg_;
#if !defined( ENGINE_HAVE_NCCL )
	if ( ranks > 1 ) {
		LOG_ERROR( "[train] tensor-parallel training needs NCCL" );
		return false;
	}
#endif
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
	CUDA_CHECK( cudaSetDevice( device ) );
	CUDA_CHECK( cudaStreamCreateWithFlags( &m.st, cudaStreamNonBlocking ) );
	m.blas = std::make_unique<Blas>( m.st );
	if ( !m.repo.open( dir.c_str() ) ) return false;
	m.head = last == c.layers;
	m.e0 = c.experts * rank / ranks;
	m.e1 = c.experts * ( rank + 1 ) / ranks;
	const int E = c.experts, H = c.hidden, D = c.head_dim, gl = c.o_groups / ranks, g0 = rank * gl;
	const size_t Rl = static_cast<size_t>( max_rows ) / ranks;
	auto prefix = []( int L ) { return "layers." + std::to_string( L ); };
	// With expert_host, the layers whose codes stay on the device: up to expert_device_gib of them, spread evenly (layer i of M of them is
	// resident when floor( ( i + 1 ) R / M ) passes an integer)
	m.host_layer.assign( static_cast<size_t>( last - first ), false );
	if ( m.expert_host && last > first ) {
		size_t per = 0;   // a layer's codes of this rank's experts
		for ( int e = m.e0; e < m.e1; ++e )
			for ( const char* p : { "w1", "w3", "w2" } )
				per += ( m.repo.trellis_bytes( ( prefix( first ) + ".ffn.experts." + std::to_string( e ) + "." + p ).c_str() ) + 255 ) / 256 * 256;
		const int M = last - first;
		const int R = per > 0 ? std::min( M, static_cast<int>( m.expert_device_gib * 1073741824.0 / static_cast<double>( per ) ) ) : 0;
		for ( int i = 0; i < M; ++i ) m.host_layer[i] = ( i + 1 ) * R / M == i * R / M;
		LOG_INFO( "[train] device %d: routed experts' codes of %d of %d layers on the device (%.2f GiB each), the others staged from host memory", device, R, M,
			per / 1073741824.0 );
	}
	// Exact reservations from the checkpoint's tensors. The arena: the range's EXL3 tensors (codes, FP16 scales, tile starts and gains; of the
	// experts this rank's share, their codes in the host arena with expert_host) and room for the largest dense tensor's FP32 load (rewound
	// after its copy). The state pool: the dense copies, the kept sublayer outputs, the expert tables, the compressed entries, the Engram rows,
	// the row maps and picks, the RoPE tables. The scale pools: every tuned tensor's two vectors, the norm weights
	{
		auto al = []( size_t b ) { return ( b + 255 ) / 256 * 256; };
		auto r4 = []( size_t n ) { return ( n + 3 ) / 4 * 4; };
		auto numel = [&]( const std::string& name ) -> size_t {
			const pod::SafeTensorMeta* t = m.repo.find( name.c_str() );
			if ( t == nullptr ) return 0;
			size_t n = 1;
			for ( int d = 0; d < t->ndim; ++d ) n *= static_cast<size_t>( t->shape[d] );
			return n;
		};
		size_t codes = 0, host_b = 0, dense_b = 0, dense_max = 0, n_shared = 0, n_own = 0, n_frozen = 0, n_norm = 0, extra = 0;
		auto linear = [&]( const std::string& base, Kind kind, bool host = false ) {
			bool companions = false;
			for ( const char* s : { ".tstart", ".tgain" } )
				if ( const pod::SafeTensorMeta* t = m.repo.find( ( base + s ).c_str() ) ) {
					codes += al( t->size_bytes );
					companions = true;
				}
			( host ? host_b : codes ) += al( m.repo.trellis_bytes( base.c_str() ) );
			const size_t k = numel( base + ".suh" ), n = numel( base + ".svh" );
			if ( !host || companions ) codes += al( k * 2 ) + al( n * 2 );   // (else rewound after each load)
			( kind == Kind::Own ? n_own : kind == Kind::Frozen ? n_frozen : n_shared ) += r4( k ) + r4( n );
		};
		auto dense_w = [&]( const std::string& name, size_t kept ) {
			dense_max = std::max( dense_max, numel( name ) );
			dense_b += al( kept * sizeof( float ) );
		};
		auto norm = [&]( const std::string& name ) {
			dense_max = std::max( dense_max, numel( name ) );
			n_norm += r4( numel( name ) );
		};
		for ( int L = first; L < last; ++L ) {
			const std::string pre = prefix( L ), at = pre + ".attn.";
			for ( const char* s : { "attn", "ffn" } )
				for ( const char* p : { "_fn", "_base", "_scale" } ) dense_w( pre + ".hc_" + s + p, numel( pre + ".hc_" + s + p ) );
			norm( pre + ".attn_norm.weight" );
			norm( pre + ".ffn_norm.weight" );
			for ( const char* p : { "wq_a", "wq_b", "wkv", "wo_b" } ) linear( at + p, Kind::Shared );
			for ( int g = g0; g < g0 + gl; ++g ) linear( at + "wo_a.slice." + std::to_string( g ), Kind::Own );
			norm( at + "q_norm.weight" );
			norm( at + "kv_norm.weight" );
			dense_w( at + "attn_sink", numel( at + "attn_sink" ) );
			if ( c.kv_source( L ) == L ) {
				dense_w( at + "compressor.wkv.weight", numel( at + "compressor.wkv.weight" ) );
				if ( c.ratio( L ) > 1 ) dense_w( at + "compressor.wgate.weight", numel( at + "compressor.wgate.weight" ) );
				dense_w( at + "compressor.norm.weight", numel( at + "compressor.norm.weight" ) );
				extra += al( static_cast<size_t>( max_rows / c.ratio( L ) ) * D * sizeof( float ) );
			}
			dense_w( pre + ".ffn.gate.weight", numel( pre + ".ffn.gate.weight" ) );
			dense_w( pre + ".ffn.gate.bias", numel( pre + ".ffn.gate.bias" ) );
			for ( int e = m.e0; e < m.e1; ++e )
				for ( const char* p : { "w1", "w3", "w2" } ) linear( pre + ".ffn.experts." + std::to_string( e ) + "." + p, Kind::Own, m.host_layer[L - first] );
			for ( const char* p : { "w1", "w3", "w2" } ) linear( pre + ".ffn.shared_experts." + p, Kind::Shared );
			extra += al( static_cast<size_t>( 12 ) * E * sizeof( float* ) );
			if ( c.engram( L ) >= 0 ) {
				linear( pre + ".engram.wkv", Kind::Frozen );
				dense_w( pre + ".engram.q_weight", numel( pre + ".engram.q_weight" ) );
				dense_w( pre + ".engram.k_weight", numel( pre + ".engram.k_weight" ) );
				extra += al( static_cast<size_t>( kHc ) * H * sizeof( float ) ) + al( Rl * kHc * H * sizeof( float ) ) + al( Rl * H * sizeof( float ) );
			}
			extra += m.keep_outputs ? 2 * al( Rl * H * sizeof( float ) ) : 0;
		}
		if ( m.head ) {
			norm( "norm.weight" );
			linear( "head", Kind::Shared );
		}
		// the row maps, the picks, the identity pre, the RoPE tables
		extra += 7 * al( static_cast<size_t>( max_rows ) * sizeof( int ) ) + al( c.index_sources.size() * static_cast<size_t>( max_rows ) * c.index_topk * sizeof( int ) ) +
			al( Rl * kHc * sizeof( float ) ) + 2 * al( static_cast<size_t>( max_rows ) * c.rope_dim * sizeof( float ) );
		const size_t arena_b = codes + al( dense_max * sizeof( float ) ) + ( 16ull << 20 );
		if ( !engine::core::arena_create( m.arena, device, arena_b ) ) {
			LOG_ERROR( "[train] device %d: no arena of %.2f GiB", device, arena_b / 1073741824.0 );
			return false;
		}
		if ( host_b > 0 && !engine::core::arena_create_pinned( m.host_codes, host_b + ( 1ull << 20 ) ) ) {
			LOG_ERROR( "[train] no pinned host memory of %.2f GiB for the routed experts' codes", host_b / 1073741824.0 );
			return false;
		}
		m.state.init( dense_b + extra + ( 16ull << 20 ) );
		m.shared_p.init( n_shared + 64, m.opt_host, m.opt_bits );
		m.own_p.init( n_own + 64, m.opt_host, m.opt_bits );
		m.frozen_p.init( n_frozen + 64, false, 32 );
		m.norm_p.init( n_norm + 64, m.opt_host, m.opt_bits );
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
	char nm[256];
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
		lw.router = m.dense( pre + ".ffn.gate.weight" );
		lw.bias = m.dense( pre + ".ffn.gate.bias" );
		lw.eg.resize( E );
		lw.eu.resize( E );
		lw.ed.resize( E );
		size_t lo = SIZE_MAX, hi = 0;
		const bool host = m.host_layer[L - first];
		for ( int e = m.e0; e < m.e1; ++e ) {
			std::snprintf( nm, sizeof( nm ), "%s.ffn.experts.%d", pre.c_str(), e );
			lw.eg[e] = m.tuned( std::string( nm ) + ".w1", Kind::Own, host );
			lw.eu[e] = m.tuned( std::string( nm ) + ".w3", Kind::Own, host );
			lw.ed[e] = m.tuned( std::string( nm ) + ".w2", Kind::Own, host );
			if ( !host ) continue;
			for ( const Tuned* t : { &lw.eg[e], &lw.eu[e], &lw.ed[e] } ) {
				const size_t off = static_cast<size_t>( static_cast<const char*>( t->w.w0.data ) - static_cast<const char*>( m.host_codes.base_ptr ) );
				lo = std::min( lo, off );
				hi = std::max( hi, off + t->w.w0.numel() * 2 );
			}
		}
		if ( host && hi > lo ) {
			lw.code_lo = lo;
			lw.code_hi = hi;
			m.stage_bytes = std::max( m.stage_bytes, hi - lo );
		}
		std::vector<float*> tab( static_cast<size_t>( 12 ) * E, nullptr );
		const std::vector<Tuned>* kinds[] = { &lw.eg, &lw.eu, &lw.ed };
		for ( int kd = 0; kd < 3; ++kd ) for ( int e = m.e0; e < m.e1; ++e ) {
			const Tuned& t = ( *kinds[kd] )[e];
			float* q[] = { t.su, t.sv, t.gu, t.gv };
			for ( int j = 0; j < 4; ++j ) tab[static_cast<size_t>( kd * 4 + j ) * E + e] = q[j];
		}
		lw.etab = static_cast<float**>( m.state.raw( tab.size() * sizeof( float* ) ) );
		CUDA_CHECK( cudaMemcpyAsync( lw.etab, tab.data(), tab.size() * sizeof( float* ), cudaMemcpyHostToDevice, m.st ) );
		lw.sg = m.tuned( pre + ".ffn.shared_experts.w1", Kind::Shared );
		lw.su = m.tuned( pre + ".ffn.shared_experts.w3", Kind::Shared );
		lw.sd = m.tuned( pre + ".ffn.shared_experts.w2", Kind::Shared );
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
	if ( m.head ) {
		m.fnorm = m.norm_weights( "norm.weight", &m.g_fnorm );
		m.lm = m.tuned( "head", Kind::Shared );
	}
	if ( m.stage_bytes > 0 ) {
		CUDA_CHECK( cudaStreamCreateWithFlags( &m.cst, cudaStreamNonBlocking ) );
		for ( Impl::Stage& s : m.stage ) {
			CUDA_CHECK( cudaMalloc( &s.base, m.stage_bytes ) );
			CUDA_CHECK( cudaEventCreateWithFlags( &s.ready, cudaEventDisableTiming ) );
			CUDA_CHECK( cudaEventCreateWithFlags( &s.done, cudaEventDisableTiming ) );
			CUDA_CHECK( cudaEventRecord( s.done, m.st ) );
		}
	}
	CUDA_CHECK( cudaStreamSynchronize( m.st ) );
	for ( ParamPool* P : { &m.shared_p, &m.own_p, &m.frozen_p, &m.norm_p } ) P->start( m.st );
	CUDA_CHECK( cudaStreamSynchronize( m.st ) );
	// The workspace starts at a layer's streams and grows to what the calls need
	m.ws.init( static_cast<size_t>( max_rows ) * c.hc * c.hidden * sizeof( float ) * 4 );
	return true;
}

void Model::Impl::mlp( Tuned& g, Tuned& u, Tuned& d, const float* X, int rows, float* Y, const float* dY, float* dX, int I ) {
	const int H = cfg.hidden;
	const size_t mark = ws.off, RI = static_cast<size_t>( rows ) * I;
	float* Tg = ws.f( static_cast<size_t>( H ) * I );
	float* Tu = ws.f( static_cast<size_t>( H ) * I );
	float* Td = ws.f( static_cast<size_t>( I ) * H );
	float *Zg = ws.f( RI ), *G = ws.f( RI ), *Zu = ws.f( RI ), *U = ws.f( RI ), *A = ws.f( RI ), *Zd = ws.f( static_cast<size_t>( rows ) * H );
	lin_fwd( g, Tg, X, rows, Zg, G );
	lin_fwd( u, Tu, X, rows, Zu, U );
	swiglu_forward( G, U, A, RI, cfg.swiglu_limit, st );
	lin_fwd( d, Td, A, rows, Zd, Y );
	if ( dY ) {
		float *dA = ws.f( RI ), *dG = ws.f( RI ), *dU = ws.f( RI );
		lin_bwd( d, Td, A, Zd, dY, rows, dA, false );
		swiglu_backward( G, U, dA, dG, dU, RI, cfg.swiglu_limit, st );
		lin_bwd( g, Tg, X, Zg, dG, rows, dX, true );
		lin_bwd( u, Tu, X, Zu, dU, rows, dX, true );
	}
	ws.off = mark;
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

void Model::Impl::moe( Layer& lw, int sb, const float* a, int T, float* y, const float* dy, float* da ) {
	const int H = cfg.hidden, E = cfg.experts, K = cfg.top_k, I = cfg.inter;
	const size_t mark = ws.off, TR = static_cast<size_t>( T );
	if ( y ) CUDA_CHECK( cudaMemsetAsync( y, 0, TR * H * sizeof( float ), st ) );
	// Routing (every rank on all rows; rank 0's selection broadcast, so that the ranks' routes partition the routes)
	float* logits = ws.f( TR * E );
	blas->gemm( false, true, T, E, H, 1.0f, a, lw.router, 0.0f, logits );
	int* ids = ws.i( TR * K );
	float* w = ws.f( TR * K );
	std::vector<int>& kept = last_ids[&lw - layers.data()];
	std::vector<int> h_ids( TR * K );
	if ( frozen && kept.size() == h_ids.size() ) {
		h_ids = kept;
		upload( h_ids.data(), h_ids.size() * sizeof( int ), ids );
		ds_route_given( logits, ids, T, E, K, cfg.route_scale, w, st );
	}
	else {
		ds_route_forward( logits, lw.bias, T, E, K, cfg.route_scale, ids, w, st );
		if ( ranks > 1 ) {
			bcast_ints( ids, h_ids.size() );
			ds_route_given( logits, ids, T, E, K, cfg.route_scale, w, st );
		}
		CUDA_CHECK( cudaMemcpyAsync( h_ids.data(), ids, h_ids.size() * sizeof( int ), cudaMemcpyDeviceToHost, st ) );
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		kept = h_ids;
	}
	// This rank's routed experts in groups of similar route counts (largest first): a group's routes are padded to its largest count (zero
	// rows), so that each of its products is one strided batch over its experts' cores, decoded together (FP16 with fp16, else FP32)
	std::vector<int> cnt( E, 0 ), order;
	for ( int id : h_ids ) cnt[id]++;
	for ( int e = e0; e < e1; ++e ) if ( cnt[e] > 0 ) order.push_back( e );
	std::stable_sort( order.begin(), order.end(), [&]( int x, int z ) { return cnt[x] > cnt[z]; } );
	struct Group { int first, count, m, p0; };   // experts order[first, first + count), padded rows from p0, m per expert
	std::vector<Group> groups;
	int P = 0, Pmax = 0;
	for ( size_t i = 0; i < order.size(); ) {
		Group g{ static_cast<int>( i ), 0, cnt[order[i]], P };
		while ( i < order.size() && g.count < kGroupExperts && ( g.count == 0 || ( ( g.count + 1 ) * g.m <= kGroupRows &&
			( cnt[order[i]] * 4 >= g.m * 3 || g.m - cnt[order[i]] <= 8 ) ) ) ) {
			++g.count;
			++i;
		}
		P += g.count * g.m;
		Pmax = std::max( Pmax, g.count * g.m );
		groups.push_back( g );
	}
	// per padded row its source row and slot, per slot its padded row (-1: another rank's expert); per group its experts and decode jobs
	std::vector<int> ints( static_cast<size_t>( 2 ) * P + h_ids.size() + order.size(), -1 );
	int *prow_h = ints.data(), *pslot_h = prow_h + P, *inv_h = pslot_h + P, *gexp_h = inv_h + h_ids.size();
	{
		std::vector<int> base( E, -1 ), fill( E, 0 );
		for ( const Group& g : groups ) for ( int i = 0; i < g.count; ++i ) {
			base[order[g.first + i]] = g.p0 + i * g.m;
			gexp_h[g.first + i] = order[g.first + i];
		}
		for ( int r = 0; r < T; ++r ) for ( int j = 0; j < K; ++j ) {
			const int s = r * K + j, e = h_ids[s];
			if ( base[e] < 0 ) continue;
			const int p = base[e] + fill[e]++;
			prow_h[p] = r;
			pslot_h[p] = s;
			inv_h[s] = p;
		}
	}
	float* Wk[3];   // the group's cores per kind: [count, H, I] gate and up, [count, I, H] down (FP16 or FP32 elements)
	const size_t esz = fp16 ? 2 : 4;
	for ( float*& p : Wk ) p = static_cast<float*>( ws.raw( static_cast<size_t>( kGroupExperts ) * H * I * esz ) );
	struct Job { int off, count, bits, kind; bool mcg, mul1, volta; };
	std::vector<std::vector<Job>> jobs( groups.size() );
	std::vector<const void*> tab_h;
	{
		const std::vector<Tuned>* kinds[] = { &lw.eg, &lw.eu, &lw.ed };
		for ( size_t gi = 0; gi < groups.size(); ++gi ) for ( int kd = 0; kd < 3; ++kd ) {
			const Group& g = groups[gi];
			std::vector<bool> done( g.count, false );
			for ( int i = 0; i < g.count; ++i ) {
				if ( done[i] ) continue;
				const pod::LinearWeight& w0 = ( *kinds[kd] )[order[g.first + i]].w;
				std::vector<int> same;
				for ( int j = i; j < g.count; ++j ) {
					const pod::LinearWeight& wj = ( *kinds[kd] )[order[g.first + j]].w;
					if ( !done[j] && wj.bits == w0.bits && wj.mcg == w0.mcg && wj.mul1 == w0.mul1 && wj.volta_tiles == w0.volta_tiles ) {
						same.push_back( j );
						done[j] = true;
					}
				}
				Job jb{ static_cast<int>( tab_h.size() ), static_cast<int>( same.size() ), w0.bits, kd, w0.mcg, w0.mul1, w0.volta_tiles };
				for ( int q = 0; q < 4; ++q ) for ( int j : same ) {
					const Tuned& tj = ( *kinds[kd] )[order[g.first + j]];
					tab_h.push_back( q == 0 ? codes( lw, tj, sb ) : q == 1 ? tj.w.w3.data : q == 2 ? tj.w.w4.data :
						static_cast<const void*>( reinterpret_cast<char*>( Wk[kd] ) + static_cast<size_t>( j ) * H * I * esz ) );
				}
				jobs[gi].push_back( jb );
			}
		}
	}
	int* d_ints = ws.i( ints.size() );
	const void** d_tab = static_cast<const void**>( ws.raw( std::max<size_t>( tab_h.size(), 1 ) * sizeof( void* ) ) );
	upload( ints.data(), ints.size() * sizeof( int ), d_ints );
	if ( !tab_h.empty() ) upload( tab_h.data(), tab_h.size() * sizeof( void* ), d_tab );
	const int *d_prow = d_ints, *d_pslot = d_prow + P, *d_inv = d_pslot + P, *d_gexp = d_inv + h_ids.size();
	float* dw = dy ? ws.fz( TR * K, st ) : nullptr;   // dy against each slot's expert output
	phase( "moe routing" );
	// Routed experts, group by group (tables: su, sv, gu, gv per kind)
	{
		auto tab = [&]( int kind, int q ) { return lw.etab + static_cast<size_t>( kind * 4 + q ) * E; };
		const size_t PH = static_cast<size_t>( Pmax ) * H, PI = static_cast<size_t>( Pmax ) * I;
		float *Xg = ws.f( PH ), *Zd = ws.f( PH ), *Yr = ws.f( PH );
		float *Zg = ws.f( PI ), *Zu = ws.f( PI ), *Gm = ws.f( PI ), *Um = ws.f( PI ), *Am = ws.f( PI );
		float *dYr = nullptr, *dXg = nullptr, *dXu = nullptr, *dAk = nullptr, *dG = nullptr, *dU = nullptr;
		if ( dy ) {
			dYr = ws.f( PH ); dXg = ws.f( PH ); dXu = ws.f( PH );
			dAk = ws.f( PI ); dG = ws.f( PI ); dU = ws.f( PI );
		}
		// a product's input times its experts' column scales: FP16 rows at their own scales (A16, rinv), or FP32 (Xs)
		void* A16 = fp16 ? ws.raw( PH * 2 ) : nullptr;
		float* rinv = fp16 ? ws.f( Pmax ) : nullptr;
		float* Xs = fp16 ? nullptr : ws.f( PH );
		for ( size_t gi = 0; gi < groups.size(); ++gi ) {
			const Group& g = groups[gi];
			const int Pg = g.count * g.m, m = g.m, n = g.count;
			const int *gx = d_gexp + g.first, *pr = d_prow + g.p0, *ps = d_pslot + g.p0;
			const long long sW = static_cast<long long>( H ) * I;
			{
				std::chrono::steady_clock::time_point t0;
				if ( timing ) {
					CUDA_CHECK( cudaStreamSynchronize( st ) );
					t0 = std::chrono::steady_clock::now();
				}
				for ( const Job& j : jobs[gi] ) {
					const bool down = j.kind == 2;   // down cores are [I, H], the others [H, I]
					EXL3_TILES_CALL( j.volta, reconstruct_had_batch, d_tab + j.off, j.count, j.bits, j.mcg, j.mul1, down ? I : H, down ? H : I, fp16, st );
				}
				if ( timing ) {
					CUDA_CHECK( cudaStreamSynchronize( st ) );
					times["(decode, inside the phases)"] += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
				}
			}
			// C [Pg, nn] = ( A [Pg, kk] times the experts' column scales cs ) W_e per expert slab (tb: W_e stored transposed, [nn, kk])
			auto prod = [&]( const float* A, const float* const* cs, int kk, int nn, bool tb, const float* W, float* C ) {
				const long long sa = static_cast<long long>( m ) * kk, sc = static_cast<long long>( m ) * nn;
				if ( fp16 ) {
					q4::route_scale_half( A, gx, m, cs, Pg, kk, A16, rinv, st );
					blas->gemm_h_strided( false, tb, m, nn, kk, A16, sa, W, sW, 0.0f, C, sc, n );
					scale_rows( C, rinv, Pg, nn, st );
				}
				else {
					q4::route_scale( A, gx, m, cs, Pg, kk, Xs, false, st );
					blas->gemm_strided( false, tb, m, nn, kk, 1.0f, Xs, sa, W, sW, 0.0f, C, sc, n );
				}
			};
			q4::route_gather( a, pr, ps, nullptr, Pg, H, Xg, st );
			prod( Xg, tab( 0, 0 ), H, I, false, Wk[0], Zg );
			prod( Xg, tab( 1, 0 ), H, I, false, Wk[1], Zu );
			ds_route_swiglu( Zg, Zu, gx, m, tab( 0, 1 ), tab( 1, 1 ), Pg, I, cfg.swiglu_limit, Gm, Um, Am, st );
			prod( Am, tab( 2, 0 ), I, H, false, Wk[2], Zd );
			q4::route_scale( Zd, gx, m, tab( 2, 1 ), Pg, H, Yr, false, st );
			if ( y ) q4::route_combine( Yr, d_inv, g.p0, Pg, w, T, K, H, y, st );
			if ( !dy ) continue;
			// down: dsv += colsum( dY Zd ), dAk = ( dY sv ) Td^T, dsu += colsum( dAk A )
			q4::route_gather( dy, pr, ps, w, Pg, H, dYr, st );
			q4::route_dots_pad( dy, pr, ps, Yr, Pg, H, dw, st );
			q4::seg_colsum_prod( dYr, Zd, m, H, n, gx, tab( 2, 3 ), st );
			prod( dYr, tab( 2, 1 ), H, I, true, Wk[2], dAk );
			q4::seg_colsum_prod( dAk, Am, m, I, n, gx, tab( 2, 2 ), st );
			ds_route_swiglu_backward( dAk, Gm, Um, gx, m, tab( 2, 0 ), Pg, I, cfg.swiglu_limit, dG, dU, st );
			// gate and up: dsv += colsum( dG Zg ), dXk = ( dG sv ) T^T, dsu += colsum( dXk X ), dX = dXk su
			q4::seg_colsum_prod( dG, Zg, m, I, n, gx, tab( 0, 3 ), st );
			q4::seg_colsum_prod( dU, Zu, m, I, n, gx, tab( 1, 3 ), st );
			prod( dG, tab( 0, 1 ), I, H, true, Wk[0], dXg );
			prod( dU, tab( 1, 1 ), I, H, true, Wk[1], dXu );
			q4::seg_colsum_prod( dXg, Xg, m, H, n, gx, tab( 0, 2 ), st );
			q4::seg_colsum_prod( dXu, Xg, m, H, n, gx, tab( 1, 2 ), st );
			q4::route_scale( dXg, gx, m, tab( 0, 0 ), Pg, H, dYr, false, st );
			q4::route_scale( dXu, gx, m, tab( 1, 0 ), Pg, H, dYr, true, st );
			q4::route_combine( dYr, d_inv, g.p0, Pg, nullptr, T, K, H, da, st );
		}
	}
	phase( dy ? "moe routed experts fwd+bwd" : "moe routed experts fwd" );
	if ( dy ) {
		// The routing weights' gradient (this rank's routes) into the router input (the router itself frozen)
		float* dl = ws.f( TR * K );
		ds_route_backward( logits, ids, T, E, K, cfg.route_scale, dw, dl, st );
		q4::router_input_backward( dl, ids, lw.router, T, K, H, da, st );
		phase( "moe router bwd" );
	}
	CUDA_CHECK( cudaStreamSynchronize( st ) );   // the host route lists above are released with the stack (and the uploads were read)
	ws.off = mark;
}

void Model::Impl::run( int L, const float* x_in, const float* pre_in, float* x_out, float* pre_out, int T, const float* dx_out, const float* dpre_out,
	float* dx_in, float* dpre_in, bool keep, int n_seqs ) {
	const int li = L - first;
	ENGINE_ASSERT( li >= 0 && li < static_cast<int>( layers.size() ), "dsv41 training model: a layer outside the range" );
	Layer& lw = layers[li];
	const bool bwd = dx_out != nullptr;
	ENGINE_ASSERT( T % ranks == 0 && T <= max_rows, "dsv41 training model: the rows exceed the workspace or do not split over the ranks" );
	ENGINE_ASSERT( n_seqs > 0 && T % n_seqs == 0, "dsv41 training model: the rows do not hold whole sequences" );
	seqs = n_seqs;
	keep = keep && keep_outputs;
	ws.reset( st );
	// the previous call's uploads were read (its routed experts synchronized after its last one)
	up_off = 0;
	ensure_maps( T, n_seqs );
	const int H = cfg.hidden, Tl = T / ranks;
	const size_t TR = static_cast<size_t>( T ), TL = static_cast<size_t>( Tl ), flat = static_cast<size_t>( kHc ) * H;
	const bool cached = bwd && lw.cached;
	const float* pin = pre_in ? pre_in : ident;
	ENGINE_ASSERT( bwd || ( x_out != nullptr && pre_out != nullptr ), "dsv41 training model: a forward needs x_out and pre_out" );
	mark_start();
	// the stage of this layer's expert codes, and the next one's copy: the forward goes on to the next layer (after the range's last, the
	// backward of the same layer when kept, else the next pass's first), the backward back to the one before
	int sb = -1;
	if ( stage_bytes > 0 ) {
		int next = next_moe( li, bwd ? -1 : 1 );
		if ( next < 0 ) next = !bwd && keep && host_layer[li] ? li : next_moe( -1, 1 );
		sb = stage_start( li, next );
	}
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
		float* part = ws.f( TR * H );
		stage_wait( sb );
		moe( lw, sb, aF, T, part, nullptr, nullptr );
		float* yF = reduce_rows( part, TL * H );
		float* Sh = ws.f( TL * H );
		mlp( lw.sg, lw.su, lw.sd, aF_l, Tl, Sh, nullptr, nullptr, cfg.shared_inter );
		q4::add_scaled( yF, Sh, 1.0f, TL * H, st );
		phase( "shared expert" );
		if ( sb >= 0 ) CUDA_CHECK( cudaEventRecord( stage[sb].done, st ) );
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
		float* part = cached ? nullptr : ws.f( TR * H );
		float* dpart = ws.fz( TR * H, st );
		stage_wait( sb );
		moe( lw, sb, aF, T, part, dyF, dpart );
		if ( sb >= 0 ) CUDA_CHECK( cudaEventRecord( stage[sb].done, st ) );
		if ( !cached ) yF = reduce_rows( part, TL * H );
		float* daF_l = reduce_rows( dpart, TL * H );
		float* Sh = ws.f( TL * H );
		mlp( lw.sg, lw.su, lw.sd, aF_l, Tl, Sh, dyF_l, daF_l, cfg.shared_inter );
		if ( !cached ) q4::add_scaled( yF, Sh, 1.0f, TL * H, st );
		phase( "shared expert" );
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
	ENGINE_ASSERT( m.head, "dsv41 training model: this range has no head" );
	ENGINE_ASSERT( rows % m.ranks == 0 && rows <= m.max_rows, "dsv41 training model: the rows exceed the workspace or do not split over the ranks" );
	// vocabulary chunks of up to kLmChunk columns, narrower for many rows (a chunk's buffers hold at most kLmChunk^2 values each)
	const int NC = std::max( 1024, std::min( Impl::kLmChunk, Impl::kLmChunk / 128 * Impl::kLmChunk / std::max( rows, 1 ) * 128 ) );
	const int H = cfg_.hidden, V = cfg_.vocab, Tl = rows / m.ranks;
	const size_t TR = static_cast<size_t>( rows ), TL = static_cast<size_t>( Tl );
	// this rank's vocabulary columns (whole 128-column blocks)
	const int vb = V / 128, v0 = vb * m.rank / m.ranks * 128, v1 = vb * ( m.rank + 1 ) / m.ranks * 128;
	m.ws.reset( m.st );
	m.mark_start();
	// h = norm( the streams collapsed with the last pre ) on the rank's rows, then all rows for the vocabulary slice
	const float* pin = pre ? pre : m.ident;
	float *inv = m.ws.f( TL ), *hn_l = m.ws.f( TL * H );
	mhc_collapse_forward( x, pin, m.fnorm, Tl, H, cfg_.eps, inv, hn_l, m.st );
	const float* hn = m.gather( hn_l, TL * H );
	float *Tc = m.ws.f( static_cast<size_t>( H ) * NC ), *Zc = m.ws.f( TR * NC ), *Lc = m.ws.f( TR * NC ), *scr = m.ws.f( TR * H );
	float *mx = m.ws.f( TR ), *sx = m.ws.fz( TR, m.st ), *sl = m.ws.fz( TR * t.tk, m.st );
	{
		std::vector<float> ninf( TR, -INFINITY );
		m.up_off = 0;   // (the layer calls' uploads were read: their routed experts synchronized after them)
		m.upload( ninf.data(), TR * sizeof( float ), mx );
	}
	for ( int c0 = v0; c0 < v1; c0 += NC ) {
		const View v{ 0, H, c0, std::min( NC, v1 - c0 ) };
		m.decode( m.lm, Tc, v );
		scaled_linear_forward( *m.blas, m.sl( m.lm, Tc, v ), hn, rows, Zc, Lc, scr );
		q4::kl_gather( Lc, rows, v.n, c0, t.ids, t.tk, sl, m.st );   // the teacher's top masked out of Lc after
		q4::kl_lse_update( Lc, rows, v.n, mx, sx, m.st );
	}
	if ( m.ranks > 1 ) {
		// the ranks' slices combined: the running max and sum, the teacher's top logits (each from the rank holding its column)
		const float* m_all = m.gather( mx, TR );
		const float* s_all = m.gather( sx, TR );
		q4::kl_lse_combine( m_all, s_all, m.ranks, rows, mx, sx, m.st );
		m.sum_ranks( sl, TR * t.tk );
	}
	m.phase( "head fwd" );
	float *lt = m.ws.f( TR ), *gq = m.ws.f( TR * t.tk ), *kl = m.ws.f( TR ), *ut = m.ws.f( TR ), *tvr = m.ws.f( TR );
	q4::kl_finish( mx, sx, sl, t.p, t.tail, rows, t.tk, lt, gq, ut, kl, m.st, m.tv_weight, tvr );
	std::vector<float> h_kl( TR ), h_tv( TR );
	CUDA_CHECK( cudaMemcpyAsync( h_kl.data(), kl, TR * sizeof( float ), cudaMemcpyDeviceToHost, m.st ) );
	CUDA_CHECK( cudaMemcpyAsync( h_tv.data(), tvr, TR * sizeof( float ), cudaMemcpyDeviceToHost, m.st ) );
	CUDA_CHECK( cudaStreamSynchronize( m.st ) );
	double total = 0.0, tv_total = 0.0;
	for ( float v : h_kl ) total += v;
	for ( float v : h_tv ) tv_total += v;
	if ( tv_sum ) *tv_sum = tv_total;
	if ( dx == nullptr ) return total;
	float *dhn_part = m.ws.fz( TR * H, m.st ), *dl = m.ws.f( TR * NC ), *sn = m.ws.f( TR * NC ), *sk = m.ws.f( TR * H );
	for ( int c0 = v0; c0 < v1; c0 += NC ) {
		const View v{ 0, H, c0, std::min( NC, v1 - c0 ) };
		m.decode( m.lm, Tc, v );
		scaled_linear_forward( *m.blas, m.sl( m.lm, Tc, v ), hn, rows, Zc, Lc, scr );
		q4::kl_grad( Lc, rows, v.n, c0, lt, ut, t.ids, gq, t.tk, dl, m.st );
		scaled_linear_backward( *m.blas, m.sl( m.lm, Tc, v ), hn, Zc, dl, rows, dhn_part, sn, sk, true );
	}
	float* dhn = m.reduce_rows( dhn_part, TL * H );
	CUDA_CHECK( cudaMemsetAsync( dx, 0, TL * kHc * H * sizeof( float ), m.st ) );
	mhc_collapse_backward( x, pin, m.fnorm, inv, dhn, Tl, H, dx, pre ? dpre : nullptr, m.g_fnorm, m.st );
	if ( !pre && dpre ) CUDA_CHECK( cudaMemsetAsync( dpre, 0, TL * kHc * sizeof( float ), m.st ) );
	m.phase( "head bwd" );
	return total;
}

void Model::freeze_routing( bool on ) { p_->frozen = on; }

const std::vector<int>& Model::selection( int L ) const { return p_->last_ids.at( static_cast<size_t>( L - first_ ) ); }

void Model::set_fp16( bool on ) { p_->fp16 = on; }

void Model::set_tv_weight( float w ) {
	ENGINE_ASSERT( w >= 0.0f && w <= 1.0f, "dsv41 training model: the TV weight is in [0, 1]" );
	p_->tv_weight = w;
}

void Model::set_expert_host( bool on, double device_gib ) {
	p_->expert_host = on;
	p_->expert_device_gib = device_gib;
}

void Model::set_timing( bool on ) { p_->timing = on; }

std::string Model::timing_report( bool reset ) {
	std::vector<std::pair<double, std::string>> v;
	double total = 0.0;
	for ( const auto& kv : p_->times ) {
		v.push_back( { kv.second, kv.first } );
		if ( kv.first[0] != '(' ) total += kv.second;
	}
	std::sort( v.rbegin(), v.rend() );
	std::string out;
	char line[160];
	for ( const auto& e : v ) {
		std::snprintf( line, sizeof( line ), "  %-40s %8.2f s  %5.1f%%\n", e.second.c_str(), e.first, total > 0 ? 100.0 * e.first / total : 0.0 );
		out += line;
	}
	if ( reset ) p_->times.clear();
	return out;
}

std::string Model::memory_report() const {
	const Impl& m = *p_;
	const double G = 1073741824.0;
	size_t fr = 0, tot = 0, pd = 0, ph = 0;
	for ( const ParamPool* P : { &m.shared_p, &m.own_p, &m.frozen_p, &m.norm_p } ) {
		pd += P->device_bytes();
		ph += P->host_bytes();
	}
	CUDA_CHECK( cudaSetDevice( device_ ) );
	CUDA_CHECK( cudaMemGetInfo( &fr, &tot ) );
	char out[900];
	std::snprintf( out, sizeof( out ),
		"  codes and FP16 scales (arena)   %6.2f GiB of %.2f\n"
		"  routed experts' codes (host)    %6.2f GiB, device stages 2 x %.2f GiB\n"
		"  dense copies (FP32)             %6.2f GiB\n"
		"  kept sublayer outputs           %6.2f GiB\n"
		"  state pool                      %6.2f GiB of %.2f\n"
		"  workspace (peak)                %6.2f GiB of %.2f\n"
		"  scale pools                     %6.2f GiB (shared %zu, own %zu, norms %zu values; Adam state %s, %d-bit moments; %.2f GiB on the host)\n"
		"  device in use                   %6.2f GiB of %.2f\n",
		m.arena.offset_bytes / G, m.arena.total_bytes / G, m.host_codes.offset_bytes / G, m.stage_bytes / G, m.dense_bytes / G, m.kept_bytes / G,
		m.state.off / G, m.state.cap / G, m.ws.peak / G, m.ws.cap() / G, pd / G, m.shared_p.used, m.own_p.used, m.norm_p.used,
		m.opt_host ? "on the host" : "on the device", m.opt_bits, ph / G, ( tot - fr ) / G, tot / G );
	return out;
}

std::vector<Tuned*> Model::tensors() {
	std::vector<Tuned*> v;
	for ( Layer& lw : p_->layers ) {
		for ( Tuned* t : { &lw.qa, &lw.qb, &lw.kv, &lw.ob, &lw.sg, &lw.su, &lw.sd } ) if ( t->k > 0 ) v.push_back( t );
		for ( Tuned& t : lw.oa ) if ( t.k > 0 ) v.push_back( &t );
		for ( auto* list : { &lw.eg, &lw.eu, &lw.ed } ) for ( Tuned& t : *list ) if ( t.k > 0 ) v.push_back( &t );
	}
	if ( p_->head ) v.push_back( &p_->lm );
	return v;
}

std::vector<Dense*> Model::dense_tensors() {
	std::vector<Dense*> v;
	for ( Dense& d : p_->dense_t ) v.push_back( &d );
	return v;
}

void Model::set_train_norms( bool on ) { p_->train_norms = on; }

void Model::set_keep_outputs( bool on ) { p_->keep_outputs = on; }

void Model::set_optimizer( bool host, int moment_bits ) {
	ENGINE_ASSERT( moment_bits == 32 || moment_bits == 8, "dsv41 training model: Adam's moments are 32 or 8 bits" );
	p_->opt_host = host;
	p_->opt_bits = moment_bits;
}

void Model::zero_grads() {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	for ( ParamPool* P : { &p_->shared_p, &p_->own_p, &p_->frozen_p, &p_->norm_p } )
		if ( P->used ) CUDA_CHECK( cudaMemsetAsync( P->g, 0, P->used * sizeof( float ), p_->st ) );
}

void Model::adam( const AdamOptions& o, int step, float grad_scale ) {
	Impl& m = *p_;
	CUDA_CHECK( cudaSetDevice( device_ ) );
	m.sum_ranks( m.shared_p.g, m.shared_p.used );
	for ( ParamPool* P : { &m.shared_p, &m.own_p } ) P->step( true, o, step, grad_scale, m.st );
	if ( m.train_norms ) {
		// log deltas like the scales: the norm weights are plain (no 1 + w)
		m.sum_ranks( m.norm_p.g, m.norm_p.used );
		m.norm_p.step( true, o, step, grad_scale, m.st );
	}
	CUDA_CHECK( cudaStreamSynchronize( m.st ) );
}

void Model::keep_best() {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	for ( ParamPool* P : { &p_->shared_p, &p_->own_p, &p_->norm_p } ) P->keep_best( p_->st );
	CUDA_CHECK( cudaStreamSynchronize( p_->st ) );
}

namespace {

std::vector<uint16_t> to_fp16( const float* src, int n ) {
	std::vector<uint16_t> h( n );
	for ( int j = 0; j < n; ++j ) {
		const __half v = __float2half( src[j] );
		std::memcpy( &h[j], &v, 2 );
	}
	return h;
}

} // namespace

void Model::best_scales( std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	std::vector<float> hb[2];
	ParamPool* pools[] = { &p_->shared_p, &p_->own_p };
	for ( int i = 0; i < 2; ++i ) hb[i] = pools[i]->best_values();
	auto fp16 = [&]( const float* dev, int n ) {
		const int i = pools[0]->holds( dev ) ? 0 : 1;
		return to_fp16( hb[i].data() + ( dev - pools[i]->s ), n );
	};
	for ( Tuned* t : tensors() ) out.push_back( { t->name, { fp16( t->su, t->k ), fp16( t->sv, t->n ) } } );
}

void Model::best_dense( std::vector<std::pair<std::string, std::vector<uint16_t>>>& out ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	const std::vector<float> hb = p_->norm_p.best_values();
	for ( const Dense& d : p_->dense_t ) out.push_back( { d.name, to_fp16( hb.data() + ( d.w - p_->norm_p.s ), d.n ) } );
}

// ---- the token embeddings ----

struct Embedding::Impl {
	std::vector<uint16_t> table;   // BF16 [vocab, hidden]
	int vocab = 0, hidden = 0;
};

Embedding::Embedding() : p_( std::make_unique<Impl>() ) {}

Embedding::~Embedding() = default;

bool Embedding::open( const std::string& model_dir ) {
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir.c_str() ) ) return false;
	const char* name = "embed.weight";
	const pod::SafeTensorMeta* t = repo.find( name );
	if ( t == nullptr || t->ndim != 2 ) return false;
	p_->vocab = t->shape[0];
	p_->hidden = t->shape[1];
	p_->table.resize( static_cast<size_t>( p_->vocab ) * p_->hidden );
	return repo.copy_host_bf16( name, p_->table.data(), p_->table.size() );
}

int Embedding::hidden() const { return p_->hidden; }

void Embedding::rows( const int* ids, int n, float* out ) const {
	const size_t H = static_cast<size_t>( p_->hidden );
	for ( int i = 0; i < n; ++i ) {
		ENGINE_ASSERT( ids[i] >= 0 && ids[i] < p_->vocab, "dsv41 embedding: a token id outside the vocabulary" );
		const uint16_t* r = p_->table.data() + static_cast<size_t>( ids[i] ) * H;
		for ( size_t j = 0; j < H; ++j ) {
			const uint32_t b = static_cast<uint32_t>( r[j] ) << 16;
			std::memcpy( out + i * H + j, &b, 4 );
		}
	}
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
