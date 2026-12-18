#include "engine/models/nemochonk.h"
#include "engine/core/log.h"
#include "engine/core/scratch.h"
#include "engine/runtime/options.h"
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/attention.h"
#include "engine/modules/embedding.h"
#include "engine/modules/fp4_moe.h"
#include "engine/modules/gdn.h"
#include "engine/modules/norm.h"
#include "engine/spec/dflash.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <type_traits>

namespace engine::models {

using engine::modules::NemoChonk;

namespace {

constexpr int kIdxRows = 32;   // rows of a prefill chunk the indexer scores at a time (the score buffer holds kIdxRows x max_seq)

nlohmann::json read_params( const std::string& dir ) {
	std::ifstream in( dir + "/params.json" );
	if ( !in ) return nlohmann::json();
	std::stringstream ss;
	ss << in.rdbuf();
	return nlohmann::json::parse( ss.str(), nullptr, false );
}

float sigmoidf( float x ) { return 1.0f / ( 1.0f + std::exp( -x ) ); }

// A [n] BF16 / FP16 / FP32 tensor read on the host as floats
bool host_floats( engine::loader::SafeTensorsRepo& repo, const char* name, std::vector<float>& out ) {
	const pod::SafeTensorMeta* m = repo.find( name );
	if ( m == nullptr ) return false;
	const void* p = repo.cpu_data( name );
	if ( p == nullptr ) return false;
	size_t n = 1;
	for ( int d = 0; d < m->ndim; ++d ) n *= static_cast<size_t>( m->shape[d] );
	out.resize( n );
	for ( size_t i = 0; i < n; ++i ) {
		if ( m->dtype == pod::DType::FP32 ) out[i] = static_cast<const float*>( p )[i];
		else if ( m->dtype == pod::DType::BF16 ) {
			const uint32_t u = static_cast<uint32_t>( static_cast<const uint16_t*>( p )[i] ) << 16;
			std::memcpy( &out[i], &u, 4 );
		}
		else if ( m->dtype == pod::DType::FP16 ) out[i] = backend::to_float( static_cast<const backend::half_t*>( p )[i] );
		else return false;
	}
	return true;
}

// The router [experts, hidden] (BF16 / FP16 / FP32) in FP16, as stored
pod::TensorView load_router_rows( engine::loader::SafeTensorsRepo& repo, const char* name, pod::MemoryArena& arena ) {
	std::vector<float> f;
	const pod::SafeTensorMeta* m = repo.find( name );
	if ( m == nullptr || m->ndim != 2 || !host_floats( repo, name, f ) ) return pod::TensorView{};
	std::vector<backend::half_t> t( f.size() );
	for ( size_t i = 0; i < f.size(); ++i ) t[i] = backend::from_float_half( f[i] );
	int shape[2] = { static_cast<int>( m->shape[0] ), static_cast<int>( m->shape[1] ) };
	pod::TensorView tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shape, 2 );
	if ( tv.data != nullptr ) backend::memcpy_sync( tv.data, t.data(), t.size() * sizeof( backend::half_t ), backend::Copy::H2D );
	return tv;
}

pod::TensorView view2( void* p, pod::DType t, int rows, int cols ) { return pod::make_tensor_2d( p, t, rows, cols ); }

} // namespace

bool is_nemochonk_checkpoint( const std::string& dir ) {
	const nlohmann::json p = read_params( dir );
	return !p.is_discarded() && p.is_object() && p.contains( "hybrid_layer_pattern" ) && p.contains( "gdp" );
}

bool NemoChonkConfig::load( const std::string& dir, bool log ) {
	const nlohmann::json p = read_params( dir );
	auto fail = [&]( const char* what ) {
		if ( log ) LOG_ERROR( "[nemochonk] %s/params.json: %s\n", dir.c_str(), what );
		return false;
	};
	if ( p.is_discarded() || !p.is_object() ) return fail( "missing or not JSON" );
	// Checked readers (the build has no exceptions): false when the key is missing or of another type
	auto obj = []( const nlohmann::json& j, const char* k ) -> const nlohmann::json* {
		return j.is_object() && j.contains( k ) && j[k].is_object() ? &j[k] : nullptr;
	};
	auto num = []( const nlohmann::json* j, const char* k, auto& out ) {
		if ( j == nullptr || !j->contains( k ) || !( *j )[k].is_number() ) return false;
		out = ( *j )[k].get<std::remove_reference_t<decltype( out )>>();
		return true;
	};
	auto str = []( const nlohmann::json* j, const char* k ) -> std::string {
		return j != nullptr && j->contains( k ) && ( *j )[k].is_string() ? ( *j )[k].get<std::string>() : std::string();
	};
	auto flag = []( const nlohmann::json* j, const char* k, bool def ) {
		return j != nullptr && j->contains( k ) && ( *j )[k].is_boolean() ? ( *j )[k].get<bool>() : def;
	};
	auto set = []( const nlohmann::json* j, const char* k ) { return j != nullptr && j->contains( k ) && !( *j )[k].is_null(); };
	const nlohmann::json* P = &p;
	int kv_heads = 0;
	if ( !num( P, "dim", dim ) || !num( P, "vocab_size", vocab_size ) || !num( P, "norm_eps", norm_eps ) || !num( P, "n_heads", n_heads ) ||
		!num( P, "head_dim", head_dim ) || !num( P, "hidden_dim", ffn_hidden ) || !num( P, "n_kv_heads", kv_heads ) )
		return fail( "dim, vocab_size, norm_eps, n_heads, head_dim, hidden_dim or n_kv_heads missing" );
	pattern = str( P, "hybrid_layer_pattern" );
	if ( pattern.empty() ) return fail( "hybrid_layer_pattern missing" );
	if ( kv_heads != 1 ) return fail( "n_kv_heads must be 1 (MQA)" );
	if ( str( P, "nope" ) != "nope" ) return fail( "only NoPE attention is implemented" );
	if ( flag( P, "tied_embeddings", false ) ) return fail( "tied embeddings are not implemented" );
	if ( set( P, "kv_lora_rank" ) || set( P, "q_lora_rank" ) ) return fail( "MLA is not implemented" );
	if ( str( P, "ffn_type" ) != "squared_relu" ) return fail( "ffn_type must be squared_relu" );
	clamp = 16.0f;
	num( P, "squared_relu_tanh_clamp_scale", clamp );
	const nlohmann::json* ds = obj( p, "dsa" );
	int rope_dim = 0;
	if ( !num( ds, "topk", idx_topk ) || !num( ds, "n_heads", idx_heads ) || !num( ds, "head_dim", idx_dim ) ) return fail( "dsa.topk, n_heads or head_dim missing" );
	num( ds, "norm_eps", idx_eps );
	num( ds, "rope_head_dim", rope_dim );
	if ( rope_dim != 0 ) return fail( "a rotated indexer is not implemented" );
	if ( idx_dim != 128 || idx_heads > 16 ) return fail( "the indexer must have 128-wide heads, at most 16" );
	if ( const std::string sh = str( ds, "sharing" ); !sh.empty() ) {
		std::vector<std::string> parts;
		for ( size_t a = 0; a <= sh.size(); ) {
			const size_t b = std::min( sh.find( ',', a ), sh.size() );
			parts.push_back( sh.substr( a, b - a ) );
			a = b + 1;
		}
		if ( parts.size() != pattern.size() ) return fail( "dsa.sharing does not match the layer pattern" );
		for ( size_t i = 0; i < parts.size(); ++i ) {
			const bool attn = pattern[i] == '*';
			if ( ( attn && parts[i] != "full" ) || ( !attn && parts[i] != "off" ) ) return fail( "shared indexer selections are not implemented" );
		}
	}
	const nlohmann::json* g = obj( p, "gdp" );
	int qk_heads = 0, conv = 0;
	if ( !num( g, "n_v_heads", gdp_heads ) || !num( g, "n_qk_heads", qk_heads ) || !num( g, "qk_head_dim", gdp_dk ) || !num( g, "v_head_dim", gdp_dv ) ||
		!num( g, "num_householder", gdp_nh ) || !num( g, "conv_kernel_size", conv ) )
		return fail( "gdp: heads, head dims, num_householder or conv_kernel_size missing" );
	if ( qk_heads != gdp_heads ) return fail( "GDP query / key heads must equal value heads" );
	if ( conv != 4 ) return fail( "the GDP convolution must be 4 wide" );
	if ( str( g, "output_gate" ) != "mamba2" ) return fail( "the GDP output gate must be mamba2's" );
	if ( gdp_dk != 128 || gdp_dv % 4 != 0 || gdp_dv > 128 ) return fail( "GDP key heads must be 128 wide, value heads a multiple of 4 up to 128" );
	if ( ( gdp_heads * ( 1 + gdp_nh ) ) % 2 != 0 ) return fail( "GDP query and key heads must be an even count" );
	const nlohmann::json* dec = g != nullptr ? obj( *g, "decay" ) : nullptr;
	if ( str( dec, "activation" ) != "softplus" ) return fail( "the GDP decay must be softplus" );
	gdp_lower = -1e30f;
	num( dec, "lower_bound", gdp_lower );
	const nlohmann::json* m = obj( p, "moe" );
	int groups = 1, dense_first = 0;
	if ( !num( m, "num_experts", num_experts ) || !num( m, "num_experts_per_tok", top_k ) || !num( m, "routed_scale", routed_scale ) ||
		!num( m, "expert_hidden_dim", expert_hidden ) || !num( m, "expert_latent_dim", latent ) || !num( m, "num_shared_experts", shared_experts ) )
		return fail( "moe: experts, routing or widths missing" );
	num( m, "num_expert_groups", groups );
	num( m, "first_k_dense_replace", dense_first );
	const std::string space = str( m, "router_bias_space" );
	bias_on_logits = space.empty() || space == "logit";
	if ( str( m, "renorm_strategy" ) != "NORMALIZED_SIGMOID" ) return fail( "the router must be the normalized sigmoid" );
	if ( !flag( m, "use_load_balancing_bias", true ) ) return fail( "a router without its bias is not implemented" );
	if ( !flag( m, "expert_latent_rms_norm", false ) || !flag( m, "shortcut_moe_pos1", false ) ) return fail( "the MoE must be the shortcut latent MoE" );
	if ( groups != 1 || dense_first != 0 ) return fail( "expert groups are not implemented" );
	const nlohmann::json* res = obj( p, "residual" );
	const nlohmann::json* wr = res != nullptr ? obj( *res, "wide_residual" ) : nullptr;
	const nlohmann::json* ret = wr != nullptr ? obj( *wr, "retention" ) : nullptr;
	if ( !num( wr, "num_residuals", streams ) || !num( ret, "max_forget", max_forget ) ) return fail( "residual.wide_residual missing" );
	if ( flag( wr, "wide_embedding", false ) ) return fail( "wide embeddings are not implemented" );
	if ( streams < 1 || streams > NemoChonk::kMaxStreams ) return fail( "residual stream count out of range" );
	// MTP head: a single MoE layer with the trunk's indexer shape
	mtp = false;
	if ( const nlohmann::json* mt = obj( p, "mtp" ) ) {
		int layers = 0;
		num( mt, "n_layers", layers );
		num( mt, "depth", mtp_depth );
		const nlohmann::json* mds = obj( *mt, "dsa" );
		int mtopk = 0, mheads = 0, mdim = 0;
		const bool same_idx = num( mds, "topk", mtopk ) && num( mds, "n_heads", mheads ) && num( mds, "head_dim", mdim ) && mtopk == idx_topk && mheads == idx_heads &&
			mdim == idx_dim;
		mtp = layers == 1 && flag( mt, "is_moe", false ) && str( mt, "nope" ) == "nope" && str( mt, "norm_strategy" ) == "megatron" && same_idx;
		mtp_shortcut = flag( mt, "shortcut_moe", false );
		if ( !mtp && log ) LOG_WARN( "[nemochonk] %s/params.json: an MTP head of another layout; speculator=mtp is unavailable\n", dir.c_str() );
	}
	// the pattern: blocks of a mixer and at most one feed-forward
	bool open = false;
	for ( size_t i = 0; i < pattern.size(); ++i ) {
		const char c = pattern[i];
		if ( c == 'M' || c == '*' ) open = true;
		else if ( ( c == 'E' || c == '-' ) && open ) open = false;
		else return fail( "hybrid_layer_pattern: a feed-forward must follow a mixer" );
	}
	return true;
}

NemoChonkPipeline::NemoChonkPipeline() = default;

NemoChonkPipeline::~NemoChonkPipeline() {
	if ( arena_ != nullptr ) {
		backend::set_device( rank_ );
		graphs_.reset();
		if ( side_stream_ != nullptr ) backend::stream_destroy( side_stream_ );
	}
	if ( host_arena_.base_ptr != nullptr ) engine::core::arena_destroy( host_arena_ );
	if ( hess_.on() ) hess_.dump( runtime::options().hessian_dir, rank_ );
}

bool NemoChonkPipeline::check_config( bool log ) { return config_.load( checkpoint_dir_, log ); }

bool NemoChonkPipeline::init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) {
	const size_t mem_start = arena.offset_bytes;
	rank_ = device_id;
	arena_ = &arena;
	ring_ = ring;
	tp_ = ring != nullptr ? requested_tp_ : 1;
	if ( !checkpoint_dir_.empty() && !check_config( rank_ == 0 ) ) return false;
	if ( runtime::options().max_seq > 0 ) config_.max_seq = runtime::options().max_seq;
	if ( runtime::options().max_slots > 0 ) config_.max_slots = runtime::options().max_slots;
	const NemoChonkConfig& c = config_;
	if ( tp_ != 1 && tp_ != 2 && tp_ != 4 ) {
		LOG_ERROR( "NemoChonkPipeline: tp=%d unsupported (1, 2 or 4)\n", tp_ );
		return false;
	}
	if ( c.gdp_heads % tp_ != 0 || c.n_heads % tp_ != 0 || c.num_experts % tp_ != 0 || ( c.expert_hidden * c.shared_experts ) % ( 64 * tp_ ) != 0 ||
		c.ffn_hidden % ( 64 * tp_ ) != 0 || c.vocab_size % tp_ != 0 ) {
		LOG_ERROR( "NemoChonkPipeline: the model's heads, experts or widths do not split over %d ranks\n", tp_ );
		return false;
	}
	backend::set_device( rank_ );
#if defined(ENGINE_BACKEND_CUDA) && ENGINE_BACKEND_CUDA == 1
	if ( runtime::options().side_streams ) side_stream_ = backend::stream_create();
#endif
	// blocks
	blocks_.clear();
	gdp_layers_ = attn_layers_ = 0;
	for ( size_t i = 0; i < c.pattern.size(); ++i ) {
		const char ch = c.pattern[i];
		if ( ch == 'M' || ch == '*' ) {
			NemoChonkBlock b;
			b.attn = ch == '*';
			b.sub = static_cast<int>( i );
			b.idx = b.attn ? attn_layers_++ : gdp_layers_++;
			blocks_.push_back( std::move( b ) );
		}
		else {
			blocks_.back().ffn = ch;
			blocks_.back().ffn_sub = static_cast<int>( i );
		}
	}
	gdp_heads_ = c.gdp_heads / tp_;
	gdp_ch_ = gdp_heads_ * ( c.gdp_dk + c.gdp_nh * ( c.gdp_dk + c.gdp_dv ) );
	gdp_v_ = gdp_heads_ * c.gdp_dv;
	q_heads_ = c.n_heads / tp_;
	expert_inter_ = c.expert_hidden / tp_;
	sh_inter_ = c.expert_hidden * c.shared_experts / tp_;
	lat_k_ = c.latent / tp_;
	ffn_inter_ = c.ffn_hidden / tp_;
	lm_shard_real_cols_ = c.vocab_size / tp_;
	lm_shard_cols_ = lm_shard_real_cols_ + ( 256 - lm_shard_real_cols_ % 256 ) % 256;

	const int R = pod::MAX_ROWS, H = c.dim, S = c.max_slots;
	auto t16 = [&]( int rows, int cols ) {
		int shape[2] = { rows, cols };
		return engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shape, 2 );
	};
	// recurrent state
	state_.slot_gdp = static_cast<size_t>( gdp_layers_ ) * gdp_heads_ * c.gdp_dv * c.gdp_dk;
	state_.slot_conv = static_cast<size_t>( gdp_layers_ ) * gdp_ch_ * 3;
	state_.gdp = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * state_.slot_gdp * sizeof( float ) ) );
	state_.conv = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * state_.slot_conv * sizeof( float ) ) );
	backend::memset_sync( state_.gdp, 0, static_cast<size_t>( S ) * state_.slot_gdp * sizeof( float ) );
	backend::memset_sync( state_.conv, 0, static_cast<size_t>( S ) * state_.slot_conv * sizeof( float ) );
	state_.gdp_ckpt = static_cast<float*>( engine::core::arena_alloc( arena, state_.slot_gdp * sizeof( float ) ) );
	state_.conv_ckpt = static_cast<float*>( engine::core::arena_alloc( arena, state_.slot_conv * sizeof( float ) ) );
	state_.d_snap_on = static_cast<int*>( engine::core::arena_alloc( arena, sizeof( int ) ) );
	backend::memset_sync( state_.d_snap_on, 0, sizeof( int ) );
	if ( speculation_ != Speculation::None ) {
		state_.gdp_snap = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( kSnapRows ) * state_.slot_gdp * sizeof( float ) ) );
		state_.conv_snap = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( kSnapRows ) * state_.slot_conv * sizeof( float ) ) );
	}
	// attention: one KV head on every rank, the indexer's keys and selection; the MTP head's attention is the layer after the trunk's
	mtp_on_ = runtime::options().speculator == "mtp" && c.mtp;
	const int kv_layers = attn_layers_ + ( mtp_on_ ? 1 : 0 );
	kv_pool_.init( rank_, arena, S, c.max_seq, kv_layers, 1, c.head_dim );
	idx_slot_ = static_cast<size_t>( kv_layers ) * c.max_seq * c.idx_dim;
	idx_keys_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * idx_slot_ * sizeof( backend::half_t ) ) );
	idx_scores_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( kIdxRows ) * c.max_seq * sizeof( float ) ) );
	sel_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * c.idx_topk * sizeof( int ) ) );
	sel_n_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * sizeof( int ) ) );

	d_token_ids_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
	d_rows_ = static_cast<pod::BatchRows*>( engine::core::arena_alloc( arena, sizeof( pod::BatchRows ) ) );
	embed_rows_ = t16( R, H );
	{
		int shape[3] = { R, c.streams, H };
		streams_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, shape, 3 );
	}
	xin_ = t16( R, H );
	sc_ = t16( R, H );
	fin_ = t16( R, H );
	y_ = t16( R, H + c.latent );
	y2_ = t16( R, H );
	ffn_in_ = t16( R, sh_inter_ + lat_k_ );
	inter_ = t16( R, std::max( sh_inter_, ffn_inter_ ) );
	qkv_ = t16( R, gdp_ch_ + gdp_v_ );   // [m, q | k | v] then the output gate's [m, gdp_v_] (one row: side by side)
	conv_out_ = t16( R, gdp_ch_ );
	gout_ = t16( R, gdp_v_ );
	g_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * gdp_heads_ * sizeof( float ) ) );
	beta_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * gdp_heads_ * c.gdp_nh * sizeof( float ) ) );
	q_ = t16( R, q_heads_ * c.head_dim );
	att_ = t16( R, q_heads_ * c.head_dim );
	k_ = t16( R, c.head_dim );
	v_ = t16( R, c.head_dim );
	iq_in_ = t16( R, H );
	iq_ = t16( R, c.idx_heads * c.idx_dim );
	ik_ = t16( R, c.idx_dim );
	iw_ = t16( R, std::max( c.idx_heads, 8 ) );
	lat_in_ = t16( R, c.latent );
	lat_out_ = t16( R, c.latent );
	lat_n_ = t16( R, c.latent );
	logits_r_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * c.num_experts * sizeof( float ) ) );
	topk_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * c.top_k * sizeof( int ) ) );
	topk_w_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * c.top_k * sizeof( backend::half_t ) ) );
	moe_scratch_ = pod::MoEScratch{};
	moe_scratch_.fp4_ws = fp4_ws_ = engine::core::arena_alloc( arena, engine::modules::FP4MoE::scratch_bytes( c.top_k, c.latent, expert_inter_ ) );
	hfin_ = t16( R, H );
	if ( mtp_on_ ) {
		mtp_emb_ = t16( R, H );
		mtp_e_ = t16( R, H );
		mtp_h_ = t16( R, H );
		mtp_x_ = t16( R, H );
		mtp_stream_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * H * sizeof( float ) ) );
		mtp_hist_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * 2 * ( kDraftM + 1 ) * H * sizeof( backend::half_t ) ) );
		mtp_chain_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( kSnapRows ) * H * sizeof( backend::half_t ) ) );
	}
	// logits (vocabulary-parallel head) and the sampling scratch
	logits_ = t16( R, lm_shard_cols_ );
	d_argmax_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
	d_argmax_val_ = static_cast<float*>( engine::core::arena_alloc( arena, R * sizeof( float ) ) );
	h_argmax_idx_ = static_cast<int*>( engine::core::host_alloc_pinned( R * sizeof( int ) ) );
	h_argmax_val_ = static_cast<float*>( engine::core::host_alloc_pinned( R * sizeof( float ) ) );
	{
		const int splits = ( lm_shard_cols_ + kTopkTile - 1 ) / kTopkTile;
		const size_t per = static_cast<size_t>( R ) * splits * 16;
		samp_part_v_ = static_cast<float*>( engine::core::arena_alloc( arena, per * sizeof( float ) ) );
		samp_part_i_ = static_cast<int*>( engine::core::arena_alloc( arena, per * sizeof( int ) ) );
		samp_counters_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
		d_samp_vals_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * 16 * sizeof( float ) ) );
		d_samp_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * 16 * sizeof( int ) ) );
		backend::memset_sync( samp_counters_, 0, R * sizeof( int ) );
	}

	alloc_hessians( arena, nullptr );

	metadata_.model_name = "nemochonk";
	metadata_.hidden_size = H;
	metadata_.vocab_size = c.vocab_size;
	metadata_.num_layers = static_cast<int>( blocks_.size() );
	metadata_.num_heads = c.n_heads;
	metadata_.num_kv_heads = 1;
	metadata_.head_dim = c.head_dim;
	metadata_.max_seq_len = c.max_seq;
	metadata_.tp_size = tp_;
	metadata_.max_slots = c.max_slots;
	metadata_.max_rows = pod::MAX_ROWS;
	metadata_.eos_ids[0] = 2;   // </s>
	if ( runtime::options().mem_log && rank_ <= 1 ) {
		LOG_INFO( "[mem] rank %d: buffers, caches and workspaces %.2f GiB (KV, index keys, GDP state, activations, scratch)\n", rank_,
			( arena.offset_bytes - mem_start ) / 1073741824.0 );
	}
	return true;
}

bool NemoChonkPipeline::load_weights( const char* model_dir, backend::stream_t stream ) {
	const size_t mem_start = arena_->offset_bytes;
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir ) ) {
		LOG_ERROR( "[loader] FAILED to open model directory %s\n", model_dir );
		return false;
	}
	backend::set_device( rank_ );
	const NemoChonkConfig& c = config_;
	const int H = c.dim, tp = tp_;
	int missing = 0;
	char nm[256];
	auto miss = [&]( const char* name ) {
		LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, name );
		++missing;
	};
	auto dense = [&]( const char* name ) {
		const pod::TensorView t = repo.load( name, *arena_, stream, pod::DType::FP16 );
		if ( !t.data ) miss( name );
		return t;
	};
	auto dense_slice = [&]( const char* name ) {
		const pod::TensorView t = repo.load_slice( name, *arena_, 0, rank_, tp, stream, pod::DType::FP16 );
		if ( !t.data ) miss( name );
		return t;
	};
	auto check = [&]( const pod::LinearWeight& w, const char* name ) {
		if ( !w.is_valid() ) miss( name );
		return w;
	};
	auto load_col = [&]( const char* base ) { return check( repo.load_linear_slice( base, *arena_, 16, 1, rank_, tp, stream ), base ); };   // output rows split
	auto load_row = [&]( const char* base ) { return check( repo.load_linear_slice( base, *arena_, 16, 0, rank_, tp, stream ), base ); };   // input columns split
	auto load_full = [&]( const char* base ) { return check( repo.load_linear( base, *arena_, 16, stream ), base ); };
	// This rank's rows of several [n_i, k] tensors, one after the other in one [sum n_i / tp, k] FP16 matrix
	auto rows_concat = [&]( const std::vector<std::string>& names, int k, int* out_rows ) -> void* {
		size_t total = 0;
		for ( const auto& n : names ) {
			const pod::SafeTensorMeta* m = repo.find( n.c_str() );
			if ( m == nullptr || m->ndim < 1 || m->shape[0] % tp != 0 ) {
				miss( n.c_str() );
				return nullptr;
			}
			total += static_cast<size_t>( m->shape[0] / tp );
		}
		const size_t bytes = total * k * sizeof( backend::half_t );
		char* base = static_cast<char*>( engine::core::arena_alloc( *arena_, bytes, 256 ) );
		pod::MemoryArena sub{ base, bytes, 0, false };
		size_t at = 0;
		for ( const auto& n : names ) {
			const pod::TensorView t = repo.load_slice( n.c_str(), sub, 0, rank_, tp, stream, pod::DType::FP16 );
			if ( t.data != base + at ) {
				LOG_ERROR( "[RANK %d] %s: the slice did not land after the previous one\n", rank_, n.c_str() );
				++missing;
				return nullptr;
			}
			at += static_cast<size_t>( t.shape[0] ) * k * sizeof( backend::half_t );
		}
		*out_rows = static_cast<int>( total );
		return base;
	};
	// This rank's input columns of several linears (an [n, k_i] weight each, the same n, loaded as dense FP16) side by side: one [n, sum k_i / tp]
	// FP16 linear, whose product with the inputs placed side by side is the sum of theirs. The parts load above the combined matrix and their space
	// is freed again
	auto cols_concat = [&]( const std::vector<std::string>& bases ) -> pod::LinearWeight {
		int n = -1, kt = 0;
		for ( const auto& b : bases ) {
			const std::string wn = b + ".weight";
			const pod::SafeTensorMeta* m = repo.find( wn.c_str() );
			if ( m == nullptr || m->ndim != 2 || m->shape[1] % tp != 0 || ( n >= 0 && m->shape[0] != n ) ) {
				miss( wn.c_str() );
				return pod::LinearWeight{};
			}
			n = static_cast<int>( m->shape[0] );
			kt += static_cast<int>( m->shape[1] / tp );
		}
		const size_t pitch = static_cast<size_t>( kt ) * sizeof( backend::half_t );
		char* base = static_cast<char*>( engine::core::arena_alloc( *arena_, static_cast<size_t>( n ) * pitch, 256 ) );
		const size_t mark = arena_->offset_bytes;
		size_t off = 0;
		for ( const auto& b : bases ) {
			const pod::LinearWeight w = load_row( b.c_str() );
			if ( !w.is_valid() ) return pod::LinearWeight{};
			ENGINE_ASSERT( w.type == pod::QuantType::FP16 && w.w0.shape[1] == n, "NemoChonkPipeline: a column-concatenated part must load as dense FP16" );
			const size_t kb = static_cast<size_t>( w.w0.shape[0] ) * sizeof( backend::half_t );
			backend::memcpy2d_async( base + off, pitch, w.w0.data, kb, kb, static_cast<size_t>( n ), backend::Copy::D2D, stream );
			off += kb;
		}
		backend::stream_sync( stream );
		arena_->offset_bytes = mark;
		return pod::LinearWeight::make_fp16( view2( base, pod::DType::FP16, kt, n ) );
	};
	// nvfp4_dense: groups of the BF16 dense weights quantized to NVFP4 at load (round to nearest): gdp (the Gated DeltaProduct projections),
	// head, latent (the routed experts' latent down projection), or all
	const std::string& nv_groups = runtime::options().nvfp4_dense;
	auto nv_on = [&]( const char* g ) { return nv_groups == "all" || ( "," + nv_groups + "," ).find( std::string( "," ) + g + "," ) != std::string::npos; };
	auto nv_check = [&]( const pod::LinearWeight& w, const std::string& name ) {
		if ( !w.is_valid() ) miss( name.c_str() );
		return w;
	};
	auto wide_read = [&]( const char* name, NemoChonk::WideRead& rd ) {
		std::vector<float> f;
		if ( !host_floats( repo, name, f ) || static_cast<int>( f.size() ) != c.streams ) { miss( name ); return; }
		for ( int s = 0; s < c.streams; ++s ) rd.f[s] = sigmoidf( f[s] );
	};
	auto wide_write = [&]( const char* pre, NemoChonk::WideWrite& wr ) {
		std::vector<float> w, r;
		char a[256], b[256];
		std::snprintf( a, sizeof( a ), "%s.writer.write_logit", pre );
		std::snprintf( b, sizeof( b ), "%s.writer.discount.retention_logit", pre );
		if ( !host_floats( repo, a, w ) || static_cast<int>( w.size() ) != c.streams ) { miss( a ); return; }
		if ( !host_floats( repo, b, r ) || static_cast<int>( r.size() ) != c.streams ) { miss( b ); return; }
		for ( int s = 0; s < c.streams; ++s ) {
			wr.put[s] = 2.0f * sigmoidf( w[s] );
			wr.keep[s] = 1.0f - c.max_forget * sigmoidf( -r[s] );
		}
	};

	// embedding, head, final readout
	if ( runtime::options().embed_host ) embed_table_ = repo.shared_host_bf16( "tok_embeddings.weight", stream );
	if ( !embed_table_.data ) embed_table_ = repo.load( "tok_embeddings.weight", *arena_, stream, pod::DType::BF16 );
	if ( !embed_table_.data ) miss( "tok_embeddings.weight" );
	lm_head_ = nv_on( "head" ) ? nv_check( repo.quantize_nvfp4_slice( "output", *arena_, true, rank_, tp, lm_shard_cols_, stream ), "output" )
	                           : check( repo.load_linear_slice_padded( "output", *arena_, 16, rank_, tp, lm_shard_cols_ - lm_shard_real_cols_, stream ), "output" );
	final_norm_ = dense( "norm.weight" );
	wide_read( "wide_residual_readout.read_logit", final_read_ );

	// One block's tensors: the mixer's under mpre ("layers.<sublayer>", "mtp_layers.0"), the feed-forward's under fpre (the dense FFN's own
	// sublayer, the MoE's mixer's). single: the MTP head's block on one residual stream (no wide connections)
	size_t expert_bytes = 0;
	std::vector<MoeLayer> moe_layers;
	auto load_block = [&]( NemoChonkBlock& b, const std::string& mpre, const std::string& fpre, bool single ) {
		auto at = [&]( const std::string& pre, const char* suffix ) {
			std::snprintf( nm, sizeof( nm ), "%s.%s", pre.c_str(), suffix );
			return static_cast<const char*>( nm );
		};
		if ( single ) {
			b.mix_read.f[0] = b.sc_read.f[0] = b.ffn_read.f[0] = 1.0f;
			b.mix_write.put[0] = b.mix_write.keep[0] = b.ffn_write.put[0] = b.ffn_write.keep[0] = 1.0f;
		}
		else {
			wide_read( at( mpre, "attention_connection.reader.read_logit" ), b.mix_read );
			wide_write( at( mpre, "attention_connection" ), b.mix_write );
		}
		b.mix_norm = dense( at( mpre, "attention_norm.weight" ) );
		if ( !b.attn ) {
			int rows = 0;
			if ( nv_on( "gdp" ) ) {   // [q | k | v] of this rank's heads under one global scale, the output gate and the out projection apart
				const std::string base[3] = { mpre + ".attention.wq", mpre + ".attention.wk", mpre + ".attention.wv" };
				const char* names[3] = { base[0].c_str(), base[1].c_str(), base[2].c_str() };
				int nb[3] = {}, nc[3] = {};
				for ( int i = 0; i < 3; ++i ) {
					const pod::SafeTensorMeta* m = repo.find( ( base[i] + ".weight" ).c_str() );
					nc[i] = m != nullptr ? static_cast<int>( m->shape[0] ) / tp : 0;
					nb[i] = rank_ * nc[i];
				}
				b.qkv = nv_check( repo.quantize_nvfp4_concat( names, nb, nc, 3, 0, H, 0, *arena_, stream ), base[0] );
				b.z = nv_check( repo.quantize_nvfp4_slice( at( mpre, "attention.wo_gate" ), *arena_, true, rank_, tp, 0, stream ), mpre + ".attention.wo_gate" );
				b.wo = nv_check( repo.quantize_nvfp4_slice( at( mpre, "attention.wo" ), *arena_, false, rank_, tp, 0, stream ), mpre + ".attention.wo" );
			}
			else {
				// [q | k | v | output gate] rows: one GEMV at a decode row, the [q | k | v] and gate row ranges apart at more rows (the same sums)
				const std::vector<std::string> qkvz = { mpre + ".attention.wq.weight", mpre + ".attention.wk.weight", mpre + ".attention.wv.weight",
					mpre + ".attention.wo_gate.weight" };
				if ( void* p = rows_concat( qkvz, H, &rows ) ) {
					ENGINE_ASSERT( rows == gdp_ch_ + gdp_v_, "NemoChonkPipeline: the GDP projection rows do not match the heads" );
					b.qkvz = pod::LinearWeight::make_fp16( view2( p, pod::DType::FP16, H, rows ) );
					b.qkv = pod::LinearWeight::make_fp16( view2( p, pod::DType::FP16, H, gdp_ch_ ) );
					b.z = pod::LinearWeight::make_fp16( view2( static_cast<backend::half_t*>( p ) + static_cast<size_t>( gdp_ch_ ) * H, pod::DType::FP16, H, gdp_v_ ) );
				}
				b.wo = load_row( at( mpre, "attention.wo" ) );
			}
			const std::vector<std::string> conv = { mpre + ".attention.q_conv1d.weight", mpre + ".attention.k_conv1d.weight", mpre + ".attention.v_conv1d.weight" };
			if ( void* p = rows_concat( conv, 4, &rows ) ) b.conv_w = view2( p, pod::DType::FP16, rows, 4 );
			const std::vector<std::string> gates = { mpre + ".attention.w_decay.weight", mpre + ".attention.w_beta.weight" };
			if ( void* p = rows_concat( gates, H, &rows ) ) b.gates_w = view2( p, pod::DType::FP16, rows, H );
			b.A_log = dense_slice( at( mpre, "attention.decay.A_log" ) );
			b.dt_bias = dense_slice( at( mpre, "attention.decay.dt_bias" ) );
			b.o_norm = dense_slice( at( mpre, "attention.o_norm.weight" ) );
		}
		else {
			b.wq = load_col( at( mpre, "attention.wq" ) );
			b.wk = load_full( at( mpre, "attention.wk" ) );
			b.wv = load_full( at( mpre, "attention.wv" ) );
			b.wo = load_row( at( mpre, "attention.wo" ) );
			b.iq = load_full( at( mpre, "attention.indexer.wq_b" ) );
			b.ik = load_full( at( mpre, "attention.indexer.wk" ) );
			b.iw = load_full( at( mpre, "attention.indexer.weights_proj" ) );
			b.iq_norm_w = dense( at( mpre, "attention.indexer.q_input_norm.weight" ) );
			b.iq_norm_b = dense( at( mpre, "attention.indexer.q_input_norm.bias" ) );
			b.ik_norm_w = dense( at( mpre, "attention.indexer.k_norm.weight" ) );
			b.ik_norm_b = dense( at( mpre, "attention.indexer.k_norm.bias" ) );
		}
		if ( b.ffn == 0 ) return;
		if ( !single ) {
			wide_read( at( fpre, "ffn_connection.reader.read_logit" ), b.ffn_read );
			wide_write( at( fpre, "ffn_connection" ), b.ffn_write );
		}
		b.ffn_norm = dense( at( fpre, "ffn_norm.weight" ) );
		if ( b.ffn == '-' ) {
			b.w1 = load_col( at( fpre, "ffn.ffn.w1" ) );
			b.w2 = load_row( at( fpre, "ffn.ffn.w2" ) );
			return;
		}
		if ( b.shortcut ) {
			if ( !single ) wide_read( at( fpre, "shortcut_moe_reader.read_logit" ), b.sc_read );
			b.sc_norm = dense( at( fpre, "shortcut_moe_pre_norm.weight" ) );
		}
		b.router_rows = load_router_rows( repo, at( fpre, "gate.weight" ), *arena_ );
		if ( !b.router_rows.data ) miss( at( fpre, "gate.weight" ) );
		b.router_bias = repo.load( at( fpre, "router_biases" ), *arena_, stream, pod::DType::FP32 );
		if ( !b.router_bias.data ) miss( at( fpre, "router_biases" ) );
		b.down = nv_on( "latent" ) ? nv_check( repo.quantize_nvfp4_slice( at( fpre, "routed_expert_down_proj" ), *arena_, true, 0, 1, 0, stream ), fpre + ".routed_expert_down_proj" )
		                           : load_full( at( fpre, "routed_expert_down_proj" ) );
		b.lat_norm = dense( at( fpre, "routed_expert_norm.weight" ) );
		b.sh_w1 = load_col( at( fpre, "shared_experts.w1" ) );
		b.ffn_out = cols_concat( { fpre + ".shared_experts.w2", fpre + ".routed_expert_up_proj" } );
		// the routed experts, MXFP4 as the checkpoint stores them: every rank holds this rank's slice of every expert's intermediate width (up its
		// output rows, down its input columns), so a route runs on every rank at a quarter of the bytes and the ranks' latent partials meet in the
		// all-reduce (whole experts a rank would leave the rank with the most of a token's routes to finish last)
		pod::MoELayerWeights& ex = b.experts;
		ex.type = pod::QuantType::MXFP4;
		ex.num_local_experts = c.num_experts;
		ex.num_experts = c.num_experts;
		ex.top_k = c.top_k;
		ex.act = 1;
		moe_layers.push_back( { &ex, fpre } );   // loaded once every dense weight is in (their residency depends on what is left)
	};
	for ( auto& b : blocks_ ) {
		const std::string mpre = "layers." + std::to_string( b.sub );
		std::string fpre = mpre;
		if ( b.ffn != 0 ) {
			std::snprintf( nm, sizeof( nm ), "layers.%d.ffn_norm.weight", b.ffn_sub );
			if ( repo.find( nm ) != nullptr ) fpre = "layers." + std::to_string( b.ffn_sub );
		}
		load_block( b, mpre, fpre, false );
	}
	if ( mtp_on_ ) {
		mtp_block_ = NemoChonkBlock{};
		mtp_block_.attn = true;
		mtp_block_.ffn = 'E';
		mtp_block_.shortcut = c.mtp_shortcut;
		mtp_block_.sub = -1;   // no checkpoint sublayer: the calibration sites and the route dump skip it
		mtp_block_.idx = attn_layers_;
		load_block( mtp_block_, "mtp_layers.0", "mtp_layers.0", true );
		// mtp_linear [H, 2H]: the embedding's half (input columns 0 .. H) and the hidden's (H .. 2H), as two dense halves on every rank
		mtp_we_ = check( repo.load_linear_slice( "mtp_linear", *arena_, 16, 0, 0, 2, stream ), "mtp_linear" );
		mtp_wh_ = check( repo.load_linear_slice( "mtp_linear", *arena_, 16, 0, 1, 2, stream ), "mtp_linear" );
		mtp_norm_e_ = dense( "mtp_norm_e.weight" );
		mtp_norm_h_ = dense( "mtp_norm_h.weight" );
		mtp_norm_ = dense( "mtp_norm.weight" );
	}
	if ( missing == 0 && !load_experts( repo, model_dir, moe_layers, stream, &expert_bytes ) ) return false;
	backend::stream_sync( stream );
	if ( missing > 0 ) {
		LOG_ERROR( "[RANK %d] %d tensors missing\n", rank_, missing );
		return false;
	}
	weights_loaded_ = true;
	if ( runtime::options().mem_log && rank_ <= 1 ) {
		LOG_INFO( "[mem] rank %d weights %.2f GiB (routed experts %.2f)\n", rank_, ( arena_->offset_bytes - mem_start ) / 1073741824.0, expert_bytes / 1073741824.0 );
	}
	return true;
}

// The routed experts of every MoE layer, MXFP4 as the checkpoint stores them: every rank holds this rank's slice of every expert's intermediate width
// (up its output rows, down its input columns), so a route runs on every rank at a quarter of the bytes and the ranks' latent partials meet in
// the all-reduce. expert_cache sets how many experts of each layer keep their codes in the arena: 1 all (the default), a fraction, or auto (what
// the arena holds after the dense weights, a 0.25 GiB margin and rank 0's image tower); the others' codes go to pinned host memory, which the
// kernels read over PCIe (the scales stay in the arena)
bool NemoChonkPipeline::load_experts( engine::loader::SafeTensorsRepo& repo, const char* model_dir, const std::vector<MoeLayer>& layers, backend::stream_t stream,
	size_t* bytes ) {
	const NemoChonkConfig& c = config_;
	const int E = c.num_experts, L = static_cast<int>( layers.size() );
	if ( L == 0 ) return true;
	// EXL3 experts (volta_quantize: <expert>.w1 / .w2 as trellises) or the release's MXFP4
	char nm[256];
	std::snprintf( nm, sizeof( nm ), "%s.experts.0.w1.trellis", layers[0].fpre.c_str() );
	const pod::SafeTensorMeta* tm = repo.find( nm );
	const bool trellis = tm != nullptr;   // the residency plan sizes the experts as the first layer stores them
	size_t codes = static_cast<size_t>( expert_inter_ ) * c.latent;   // MXFP4: up [inter, latent / 2] and down [latent, inter / 2] code bytes
	size_t scales = codes / 16;                                         // one E8M0 byte per 32 values of each
	if ( trellis ) {   // a rank's slice of both trellises; the suh / svh vectors beside them
		std::snprintf( nm, sizeof( nm ), "%s.experts.0.w2.trellis", layers[0].fpre.c_str() );
		const pod::SafeTensorMeta* dm = repo.find( nm );
		codes = ( tm->size_bytes + ( dm != nullptr ? dm->size_bytes : tm->size_bytes ) ) / tp_;
		scales = static_cast<size_t>( 2 ) * ( expert_inter_ + c.latent ) * sizeof( backend::half_t ) * 2;
	}
	size_t reserve = 256ull << 20;
	if ( rank_ == 0 ) reserve += engine::models::NemoChonkVisionTower::arena_bytes( model_dir, runtime::options().max_image_tokens );
	const size_t left = arena_->total_bytes > arena_->offset_bytes ? arena_->total_bytes - arena_->offset_bytes : 0;
	const size_t fixed = static_cast<size_t>( L ) * E * ( scales + 1024 ) + static_cast<size_t>( L ) * 4096;   // the scales, alignment, pointer tables
	const int fit = left > reserve + fixed ? static_cast<int>( std::min<size_t>( E, ( left - reserve - fixed ) / ( static_cast<size_t>( L ) * ( codes + 512 ) ) ) ) : 0;
	const double f = runtime::options().expert_cache;
	int resident = f >= 1.0 ? E : f < 0.0 ? fit : std::min( fit, static_cast<int>( f * E ) );
	if ( resident > fit ) {
		LOG_ERROR( "[RANK %d] the routed experts need %.1f GiB but the arena has %.1f GiB left; set expert_cache=auto (or a fraction) to keep some in host memory\n",
			rank_, ( static_cast<double>( L ) * E * ( codes + scales ) + reserve ) / 1073741824.0, left / 1073741824.0 );
		return false;
	}
	experts_resident_ = resident;
	if ( resident < E ) {
		const size_t host = static_cast<size_t>( L ) * ( E - resident ) * ( codes + 1024 ) + ( 64ull << 20 );
		if ( !engine::core::arena_create_pinned( host_arena_, host ) ) {
			LOG_ERROR( "[RANK %d] pinned host memory for the cold experts (%.1f GiB) failed\n", rank_, host / 1073741824.0 );
			return false;
		}
		LOG_INFO( "[RANK %d] routed experts: %d of %d a layer resident, the codes of the others in %.1f GiB of pinned host memory\n", rank_, resident, E,
			host / 1073741824.0 );
	}
	const int i0 = rank_ * expert_inter_;
	int missing = 0;
	const size_t before = arena_->offset_bytes;
	bool any_trellis = false;
	for ( const MoeLayer& ml : layers ) {
		pod::MoELayerWeights& ex = *ml.ex;
		std::snprintf( nm, sizeof( nm ), "%s.experts.0.w1.trellis", ml.fpre.c_str() );
		const bool trellis = repo.find( nm ) != nullptr;   // per layer: a checkpoint may hold some layers quantized (volta_quantize --only)
		any_trellis = any_trellis || trellis;
		if ( trellis ) ex.type = pod::QuantType::TRELLIS;
		for ( int e = 0; e < E; ++e ) {
			pod::MemoryArena* code_arena = e < resident ? nullptr : &host_arena_;
			std::snprintf( nm, sizeof( nm ), "%s.experts.%d.w1", ml.fpre.c_str(), e );
			ex.up[e] = trellis ? repo.load_linear_slice( nm, *arena_, 4, 1, rank_, tp_, stream, code_arena ) : repo.load_mxfp4( nm, *arena_, 1, i0, expert_inter_, stream, code_arena );
			if ( !ex.up[e].is_valid() ) { LOG_ERROR( "[RANK %d] MISSING: %s\n", rank_, nm ); ++missing; }
			std::snprintf( nm, sizeof( nm ), "%s.experts.%d.w2", ml.fpre.c_str(), e );
			ex.down[e] = trellis ? repo.load_linear_slice( nm, *arena_, 4, 0, rank_, tp_, stream, code_arena ) : repo.load_mxfp4( nm, *arena_, 0, i0, expert_inter_, stream, code_arena );
			if ( !ex.down[e].is_valid() ) { LOG_ERROR( "[RANK %d] MISSING: %s\n", rank_, nm ); ++missing; }
			if ( trellis ) ex.gate[e] = ex.up[e];   // non-gated: the kernels' width and tile checks read the gate, which names the up projection
		}
		ex.host_experts = resident < E;
		if ( missing == 0 ) engine::modules::MoE::init_device_ptrs( ex, *arena_, stream );
	}
	if ( any_trellis && missing == 0 ) {   // the trellis kernels' scratch (the MXFP4 one stays for the layers still MXFP4)
		const NemoChonkConfig& cc = config_;
		moe_scratch_ = engine::modules::MoE::alloc_scratch( *arena_, E, cc.top_k, cc.latent, expert_inter_, pod::MAX_ROWS, false );
		moe_scratch_.fp4_ws = fp4_ws_;
		if ( rank_ == 0 ) LOG_INFO( "[nemochonk] routed experts: EXL3 trellises in some or all layers\n" );
	}
	*bytes = arena_->offset_bytes - before + host_arena_.offset_bytes;
	return missing == 0;
}

// The calibration sites (hessian_dir; hessian_layers "lo-hi" limits the sublayers): the replicated inputs on rank L % tp, named r0; the inputs
// split by columns (4, 5) on every rank, each its own; the head's on rank 0
void NemoChonkPipeline::alloc_hessians( pod::MemoryArena& arena, backend::stream_t stream ) {
	if ( runtime::options().hessian_dir.empty() ) return;
	const NemoChonkConfig& c = config_;
	const int L = static_cast<int>( c.pattern.size() ), H = c.dim;
	int lo = 0, hi = L - 1;
	if ( const std::string& hl = runtime::options().hessian_layers; !hl.empty() ) std::sscanf( hl.c_str(), "%d-%d", &lo, &hi );
	const size_t mark = arena.offset_bytes;
	hess_.init( L + 1, kHessStride );
	auto in = [&]( int l ) { return l >= lo && l <= hi; };
	for ( const NemoChonkBlock& b : blocks_ ) {
		const bool mine = rank_ == b.sub % tp_;
		if ( in( b.sub ) ) {
			if ( mine ) hess_.add( b.sub, 0, H, arena, stream, 0 );
			hess_.add( b.sub, 4, b.attn ? q_heads_ * c.head_dim : gdp_v_, arena, stream );
			if ( b.attn && mine ) hess_.add( b.sub, 6, H, arena, stream, 0 );
		}
		if ( b.ffn == 0 ) continue;
		const int fl = b.ffn == 'E' ? b.sub : b.ffn_sub;
		if ( !in( fl ) ) continue;
		const bool fmine = rank_ == fl % tp_;
		if ( fmine ) hess_.add( fl, 3, H, arena, stream, 0 );
		hess_.add( fl, 5, b.ffn == 'E' ? sh_inter_ : ffn_inter_, arena, stream );
		if ( b.ffn == 'E' && fmine ) {
			hess_.add( fl, 1, c.latent, arena, stream, 0 );
			hess_.add( fl, 2, H, arena, stream, 0 );
			hess_.add( fl, 7, c.latent, arena, stream, 0 );
		}
	}
	if ( rank_ == 0 && hi >= L - 1 ) hess_.add( L, 0, H, arena, stream, 0 );
	backend::stream_sync( stream );
	LOG_INFO( "[RANK %d] [nemochonk] Hessian accumulators for sublayers %d-%d: %.2f GiB\n", rank_, lo, std::min( hi, L - 1 ), ( arena.offset_bytes - mark ) / 1073741824.0 );
}

// route_dump, as DeepSeek's and GLM's: {sublayer, rows, first position, K}, the rows' expert ids (int32), the experts' input rows (the latent,
// FP16); the routing weights (FP32, rows x K) to <route_dump>.w in the same record order. Prefill rows on rank 0, while the capture is on
void NemoChonkPipeline::route_dump( int layer, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().route_dump;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH || !hess_.enabled() || layer < 0 ) return;
	static std::vector<int64_t> dumped( config_.pattern.size(), 0 );   // rows recorded per sublayer (route_dump_rows)
	const int cap = runtime::options().route_dump_rows;
	if ( cap > 0 && dumped[layer] >= cap ) return;
	dumped[layer] += m;
	const int K = config_.top_k, D = config_.latent;
	std::vector<int> ids( static_cast<size_t>( m ) * K );
	std::vector<backend::half_t> xr( static_cast<size_t>( m ) * D ), wr( ids.size() );
	backend::memcpy_async( ids.data(), topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( wr.data(), topk_w_, wr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::memcpy_async( xr.data(), lat_in_.data, xr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { layer, m, key_hint_ - m, K };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids.data(), sizeof( int ), ids.size(), f );
		std::fwrite( xr.data(), sizeof( backend::half_t ), xr.size(), f );
		std::fclose( f );
	}
	if ( FILE* f = std::fopen( ( path + ".w" ).c_str(), "ab" ) ) {
		std::vector<float> wf( wr.size() );
		for ( size_t i = 0; i < wr.size(); ++i ) wf[i] = backend::to_float( wr[i] );
		std::fwrite( wf.data(), sizeof( float ), wf.size(), f );
		std::fclose( f );
	}
}

void NemoChonkPipeline::set_rows( int m ) {
	embed_rows_.shape[0] = m;
	logits_.shape[0] = m;
}

bool NemoChonkPipeline::load_vision( const char* model_dir, backend::stream_t stream ) {
	if ( rank_ != 0 || runtime::options().max_image_tokens <= 0 ) return false;
	backend::set_device( rank_ );
	return vision_.load( model_dir, *arena_, runtime::options().max_image_tokens, stream );
}

bool NemoChonkPipeline::encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream ) {
	if ( rank_ != 0 || !vision_.loaded() ) return false;
	backend::set_device( rank_ );
	return vision_.encode( image, out, stream );
}

// Overwrites rows of the last embed_tokens (every rank holds the whole embedded rows) before the streams start
bool NemoChonkPipeline::inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream ) {
	ENGINE_ASSERT( dst_row >= 0 && rows >= 1 && dst_row + rows <= pod::MAX_ROWS, "NemoChonkPipeline::inject_embeddings: rows out of range" );
	backend::set_device( rank_ );
	const size_t row_bytes = static_cast<size_t>( config_.dim ) * sizeof( backend::half_t );
	backend::memcpy_async( embed_rows_.ptr<char>() + static_cast<size_t>( dst_row ) * row_bytes, host_rows, static_cast<size_t>( rows ) * row_bytes, backend::Copy::H2D, stream );
	return true;
}

void NemoChonkPipeline::embed_tokens( const int* token_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= pod::MAX_ROWS, "NemoChonkPipeline::embed_tokens: count out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( d_token_ids_, token_ids, count * sizeof( int ), backend::Copy::H2D, stream );
	set_rows( count );
	engine::modules::Embedding::forward( embed_table_, d_token_ids_, count, embed_rows_, stream );
}

void NemoChonkPipeline::forward( const pod::BatchRows& rows, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_, "NemoChonkPipeline::forward: weights not loaded" );
	ENGINE_ASSERT( rows.count >= 1 && rows.count <= pod::MAX_ROWS, "NemoChonkPipeline::forward: row count out of range" );
	backend::set_device( rank_ );
	const int m = rows.count;
	per_row_ = rows.per_row != 0;
	key_hint_ = rows.pos[m - 1] + 1;
	lm_mode_ = m > pod::MAX_BATCH ? rows.logits_mode : pod::BatchRows::LOGITS_ALL;
	last_rows_ = lm_mode_ == pod::BatchRows::LOGITS_NONE ? 0 : lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : m;
	set_rows( m );
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );
	if ( !runtime::options().trace_layers.empty() ) forward_body( m, stream );
	else graphs_.run( m, stream, [&]( backend::stream_t s ) { forward_body( m, s ); }, 0, per_row_ );
}

void NemoChonkPipeline::reduce( pod::TensorView& y, int m, backend::stream_t stream ) {
	if ( ring_ == nullptr ) return;
	const int cols = y.shape[1];
	const int per = static_cast<int>( engine::comm::kAllReduceBytes / ( static_cast<size_t>( cols ) * sizeof( backend::half_t ) ) );
	for ( int r0 = 0; r0 < m; r0 += per ) {
		pod::TensorView part = view2( y.ptr<backend::half_t>() + static_cast<size_t>( r0 ) * cols, pod::DType::FP16, std::min( per, m - r0 ), cols );
		ring_->all_reduce( part, stream );
	}
}

void NemoChonkPipeline::defer( const NemoChonk::WideWrite& wr, const backend::half_t* upd, const backend::half_t* upd2 ) {
	ENGINE_ASSERT( pending_.upd == nullptr, "NemoChonkPipeline::defer: a write is already waiting" );
	pending_.wr = wr;
	pending_.upd = upd;
	pending_.upd2 = upd2;
}

void NemoChonkPipeline::site( float* streams, int ns, int m, int upd_row0, const NemoChonk::WideRead& rd, const backend::half_t* w, backend::half_t* out,
	const NemoChonk::WideRead& rd2, const backend::half_t* w2, backend::half_t* out2, backend::stream_t stream ) {
	const int H = config_.dim;
	const size_t off = static_cast<size_t>( upd_row0 ) * H;
	NemoChonk::wide_site( streams, pending_.wr, pending_.upd != nullptr ? pending_.upd + off : nullptr, H, pending_.upd2 != nullptr ? pending_.upd2 + off : nullptr, H,
		rd, w, out, rd2, w2, out2, m, H, ns, config_.norm_eps, stream );
	pending_ = PendingWrite{};
}

void NemoChonkPipeline::trace_rows( int tag, const void* dev, bool f32, int cols, int m, backend::stream_t stream ) {
	const std::string& path = runtime::options().trace_layers;
	if ( path.empty() || rank_ != 0 ) return;
	const size_t es = f32 ? 4 : 2, bytes = static_cast<size_t>( m ) * cols * es;
	std::vector<char> host( bytes );
	backend::memcpy_async( host.data(), dev, bytes, backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	FILE* f = std::fopen( path.c_str(), "ab" );
	if ( f == nullptr ) return;
	const int hdr[4] = { tag, m, cols, f32 ? 1 : 0 };
	std::fwrite( hdr, sizeof( hdr ), 1, f );
	std::fwrite( host.data(), 1, bytes, f );
	std::fclose( f );
}

void NemoChonkPipeline::linear( const pod::TensorView& x, const pod::LinearWeight& w, pod::TensorView& out, backend::stream_t stream ) {
	const int m = x.shape[0], k = x.shape[1];
	if ( w.type == pod::QuantType::FP16 && w.w0.shape[1] < 2048 && engine::spec::dflash_f16_gemv_splitk_ok( m, k ) ) {
		engine::spec::dflash_f16_gemv_splitk( w.w0.ptr<const backend::half_t>(), x.ptr<const backend::half_t>(), out.ptr<backend::half_t>(), m, w.w0.shape[1], k, stream );
		return;
	}
	engine::modules::Linear::forward( x, w, out, stream );
}

void NemoChonkPipeline::multi_linear( const backend::half_t* x, int m, int k, const pod::LinearWeight* const* w, backend::half_t* const* out, int count,
	backend::stream_t stream ) {
	bool rows = m <= 8 && count <= engine::spec::kDFlashRowsMax && k % 8 == 0;
	for ( int i = 0; i < count && rows; ++i ) rows = w[i]->type == pod::QuantType::FP16;
	if ( rows ) {
		engine::spec::DFlashRowsProj pr[engine::spec::kDFlashRowsMax];
		for ( int i = 0; i < count; ++i ) pr[i] = { w[i]->w0.ptr<const backend::half_t>(), out[i], w[i]->w0.shape[1] };
		engine::spec::dflash_f16_rows( pr, count, x, m, k, false, stream );
		return;
	}
	pod::TensorView xv = view2( const_cast<backend::half_t*>( x ), pod::DType::FP16, m, k );
	for ( int i = 0; i < count; ++i ) {
		pod::TensorView o = view2( out[i], pod::DType::FP16, m, w[i]->w0.shape[1] );
		engine::modules::Linear::forward( xv, *w[i], o, stream );
	}
}

void NemoChonkPipeline::gdp_forward( const NemoChonkBlock& b, int m, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim;
	const bool seq = m > pod::MAX_BATCH && !per_row_;
	pod::TensorView x = view2( xin_.data, pod::DType::FP16, m, H );
	pod::TensorView qkv = view2( qkv_.data, pod::DType::FP16, m, gdp_ch_ );
	backend::half_t* zp = qkv_.ptr<backend::half_t>() + static_cast<size_t>( m == 1 ? 1 : m ) * gdp_ch_;
	if ( m == 1 && b.qkvz.is_valid() ) {
		pod::TensorView qz = view2( qkv_.data, pod::DType::FP16, 1, gdp_ch_ + gdp_v_ );
		engine::modules::Linear::forward( x, b.qkvz, qz, stream );
	}
	else {
		pod::TensorView z = view2( zp, pod::DType::FP16, m, gdp_v_ );
		engine::modules::Linear::forward( x, b.qkv, qkv, stream );
		engine::modules::Linear::forward( x, b.z, z, stream );
	}
	NemoChonk::gdp_gates( xin_.ptr<const backend::half_t>(), b.gates_w.ptr<const backend::half_t>(), b.A_log.ptr<const backend::half_t>(), b.dt_bias.ptr<const backend::half_t>(),
		c.gdp_lower, g_, beta_, gdp_heads_, c.gdp_nh, H, m, stream );
	float* hist = state_.conv + static_cast<size_t>( b.idx ) * gdp_ch_ * 3;
	float* st = state_.gdp + static_cast<size_t>( b.idx ) * gdp_heads_ * c.gdp_dv * c.gdp_dk;
	const int snap_rows = std::min( m, kSnapRows );
	float* conv_snap = state_.conv_snap ? state_.conv_snap + static_cast<size_t>( b.idx ) * gdp_ch_ * 3 : nullptr;
	float* gdp_snap = state_.gdp_snap ? state_.gdp_snap + static_cast<size_t>( b.idx ) * gdp_heads_ * c.gdp_dv * c.gdp_dk : nullptr;
	pod::TensorView src = qkv;
	if ( seq ) {
		src = view2( conv_out_.data, pod::DType::FP16, m, gdp_ch_ );
		engine::modules::GDN::causal_conv1d_silu_tiled( qkv, src, hist, b.conv_w, gdp_ch_, m, d_rows_, state_.slot_conv, stream );
	}
	else engine::modules::GDN::causal_conv1d_silu_rows( qkv, hist, b.conv_w, gdp_ch_, m, d_rows_, state_.slot_conv, conv_snap, state_.slot_conv, snap_rows, state_.d_snap_on, stream );
	// q and every key: 4 x heads heads of 128 at the start of each row
	engine::modules::GDN::l2_norm_heads( src, gdp_heads_ * ( 1 + c.gdp_nh ) / 2, c.gdp_dk, stream, false, m, static_cast<size_t>( gdp_ch_ ) );
	NemoChonk::gdp_rows( st, src.ptr<const backend::half_t>(), static_cast<size_t>( gdp_ch_ ), g_, beta_, gout_.ptr<backend::half_t>(), gdp_heads_, c.gdp_nh, c.gdp_dk, c.gdp_dv, m,
		d_rows_, state_.slot_gdp, gdp_snap, state_.slot_gdp, snap_rows, state_.d_snap_on, stream );
	NemoChonk::gdp_gated_norm( gout_.ptr<backend::half_t>(), zp, b.o_norm.ptr<const backend::half_t>(), gdp_heads_, c.gdp_dv, c.norm_eps, m, stream );
	hess_.accumulate( b.sub, 4, gout_.data, gdp_v_, m, stream );
	pod::TensorView o = view2( gout_.data, pod::DType::FP16, m, gdp_v_ );
	pod::TensorView y = view2( y_.data, pod::DType::FP16, m, H );
	engine::modules::Linear::forward( o, b.wo, y, stream );
}

void NemoChonkPipeline::indexer( const NemoChonkBlock& b, int m, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim;
	backend::half_t* keys = idx_keys_ + static_cast<size_t>( b.idx ) * c.max_seq * c.idx_dim;
	NemoChonk::index_keys( ik_.ptr<const backend::half_t>(), b.ik_norm_w.ptr<const backend::half_t>(), b.ik_norm_b.ptr<const backend::half_t>(), c.idx_eps, keys, idx_slot_,
		c.idx_dim, m, d_rows_, stream );
	NemoChonk::layer_norm( xin_.ptr<const backend::half_t>(), b.iq_norm_w.ptr<const backend::half_t>(), b.iq_norm_b.ptr<const backend::half_t>(), iq_in_.ptr<backend::half_t>(), m, H,
		c.idx_eps, stream );
	hess_.accumulate( b.sub, 6, iq_in_.data, H, m, stream );
	pod::TensorView qi = view2( iq_in_.data, pod::DType::FP16, m, H );
	pod::TensorView iq = view2( iq_.data, pod::DType::FP16, m, c.idx_heads * c.idx_dim );
	linear( qi, b.iq, iq, stream );
	const float scale = 1.0f / std::sqrt( static_cast<float>( c.idx_dim ) * c.idx_heads );
	for ( int r0 = 0; r0 < m; r0 += kIdxRows ) {
		const int n = std::min( kIdxRows, m - r0 );
		NemoChonk::index_scores( iq_.ptr<const backend::half_t>(), iw_.ptr<const backend::half_t>(), keys, idx_slot_, c.idx_heads, c.idx_dim, scale, idx_scores_, c.max_seq, r0, n,
			d_rows_, stream );
		NemoChonk::index_select( idx_scores_, c.max_seq, c.idx_topk, sel_idx_, c.idx_topk, sel_n_, r0, n, d_rows_, stream );
	}
}

void NemoChonkPipeline::attn_forward( const NemoChonkBlock& b, int m, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim, hd = c.head_dim;
	const bool seq = m > pod::MAX_BATCH && !per_row_;
	pod::TensorView x = view2( xin_.data, pod::DType::FP16, m, H );
	pod::TensorView q = view2( q_.data, pod::DType::FP16, m, q_heads_ * hd );
	pod::TensorView k = view2( k_.data, pod::DType::FP16, m, hd );
	pod::TensorView v = view2( v_.data, pod::DType::FP16, m, hd );
	pod::TensorView att = view2( att_.data, pod::DType::FP16, m, q_heads_ * hd );
	{   // q, k, v and the indexer's key and head weights from the same rows
		const pod::LinearWeight* w[5] = { &b.wq, &b.wk, &b.wv, &b.ik, &b.iw };
		backend::half_t* out[5] = { q_.ptr<backend::half_t>(), k_.ptr<backend::half_t>(), v_.ptr<backend::half_t>(), ik_.ptr<backend::half_t>(),
			iw_.ptr<backend::half_t>() };
		multi_linear( xin_.ptr<const backend::half_t>(), m, H, w, out, 5, stream );
	}
	const pod::KVRef kv = kv_pool_.ref();
	const size_t slot_stride = kv_pool_.slot_stride_elems;
	engine::modules::Attention::store_kv_cache( kv, k, v, slot_stride, b.idx, d_rows_, m, 1, hd, c.max_seq, stream );
	// The indexer keeps every row's key; it selects once a row sees more than topk positions. Decode-sized rows always take the sparse
	// kernel (rows below topk run densely there), so a captured graph does not depend on the position
	const bool sparse = !seq || key_hint_ > c.idx_topk;
	if ( sparse ) indexer( b, m, stream );
	else {
		NemoChonk::index_keys( ik_.ptr<const backend::half_t>(), b.ik_norm_w.ptr<const backend::half_t>(), b.ik_norm_b.ptr<const backend::half_t>(), c.idx_eps,
			idx_keys_ + static_cast<size_t>( b.idx ) * c.max_seq * c.idx_dim, idx_slot_, c.idx_dim, m, d_rows_, stream );
	}
	const pod::TensorView no_gate{};
	if ( sparse ) {
		engine::modules::Attention::forward_sparse( kv, q, no_gate, att, slot_stride, b.idx, d_rows_, m, q_heads_, 1, hd, c.max_seq, sel_idx_, sel_n_, c.idx_topk, stream,
			per_row_ );
	}
	else engine::modules::Attention::forward_prefill( kv, q, no_gate, att, slot_stride, b.idx, d_rows_, m, q_heads_, 1, hd, c.max_seq, stream, key_hint_, false );
	hess_.accumulate( b.sub, 4, att_.data, q_heads_ * hd, m, stream );
	pod::TensorView y = view2( y_.data, pod::DType::FP16, m, H );
	engine::modules::Linear::forward( att, b.wo, y, stream );
}

void NemoChonkPipeline::moe_routed( const NemoChonkBlock& b, int m, backend::half_t* lat, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim;
	hess_.accumulate( b.sub, 2, sc_.data, H, m, stream );
	pod::TensorView sc = view2( sc_.data, pod::DType::FP16, m, H );
	// the logits in FP32 (decode rows: the split-k GEMV; a chunk: the tensor-core GEMM), then the selection with the bias on the scores (Nano) or
	// the logits (Flash)
	if ( engine::spec::dflash_f16_gemv_splitk_ok( m, H ) )
		engine::spec::dflash_f16_gemv_splitk_f32( b.router_rows.ptr<const backend::half_t>(), sc_.ptr<const backend::half_t>(), logits_r_, m, c.num_experts, H, stream );
	else NemoChonk::gemm_f32( sc_.ptr<const backend::half_t>(), b.router_rows.ptr<const backend::half_t>(), logits_r_, m, c.num_experts, H, 0.0f, stream );
	engine::modules::MoERouter::select_topk( logits_r_, b.router_bias, topk_idx_, topk_w_, c.num_experts, c.top_k, c.routed_scale, m, c.bias_on_logits, stream );
	pod::TensorView lin = view2( lat_in_.data, pod::DType::FP16, m, c.latent );
	linear( sc, b.down, lin, stream );
	pod::TensorView lout = view2( lat, pod::DType::FP16, m, c.latent );
	hess_.accumulate( b.sub, 1, lat_in_.data, c.latent, m, stream );
	route_dump( b.sub, m, stream );
	engine::modules::MoE::forward( lin, b.experts, topk_idx_, topk_w_, lout, 0, c.num_experts, moe_scratch_, c.clamp, stream );
}

void NemoChonkPipeline::block_forward( const NemoChonkBlock& b, float* st, int ns, int m, int tag, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim;
	const NemoChonk::WideRead none{};
	const bool moe = b.ffn == 'E', shortcut = moe && b.shortcut;
	// a shortcut MoE's partial latent goes right after the mixer's m rows of y_, so one all-reduce sums both
	backend::half_t* lat = shortcut ? y_.ptr<backend::half_t>() + static_cast<size_t>( m ) * H : lat_out_.ptr<backend::half_t>();
	// the mixer's input and (the shortcut MoE) the routed experts' input, both from the streams before the mixer (the previous sublayer's write of
	// the streams runs in the same launch)
	site( st, ns, m, 0, b.mix_read, b.mix_norm.ptr<const backend::half_t>(), xin_.ptr<backend::half_t>(), shortcut ? b.sc_read : none,
		shortcut ? b.sc_norm.ptr<const backend::half_t>() : nullptr, shortcut ? sc_.ptr<backend::half_t>() : nullptr, stream );
	if ( tag >= 0 ) trace_rows( 100 + tag, xin_.data, false, H, m, stream );
	const int fl = moe ? b.sub : b.ffn_sub;   // the FFN's checkpoint sublayer
	if ( tag >= 0 ) hess_.accumulate( b.sub, 0, xin_.data, H, m, stream );
	if ( shortcut ) moe_routed( b, m, lat, stream );
	if ( b.attn ) attn_forward( b, m, stream );
	else gdp_forward( b, m, stream );
	pod::TensorView y = view2( y_.data, pod::DType::FP16, m, shortcut ? H + c.latent : H );
	reduce( y, m, stream );
	if ( tag >= 0 ) trace_rows( 200 + tag, y_.data, false, H, m, stream );
	defer( b.mix_write, y_.ptr<const backend::half_t>(), nullptr );
	if ( b.ffn == 0 ) return;
	site( st, ns, m, 0, b.ffn_read, b.ffn_norm.ptr<const backend::half_t>(), fin_.ptr<backend::half_t>(), none, nullptr, nullptr, stream );
	if ( tag >= 0 ) hess_.accumulate( fl, 3, fin_.data, H, m, stream );
	if ( moe && !shortcut ) {   // the routed experts read the FFN's input
		backend::memcpy_async( sc_.data, fin_.data, static_cast<size_t>( m ) * H * sizeof( backend::half_t ), backend::Copy::D2D, stream );
		moe_routed( b, m, lat, stream );
		pod::TensorView lv = view2( lat, pod::DType::FP16, m, c.latent );
		reduce( lv, m, stream );
	}
	pod::TensorView fin = view2( fin_.data, pod::DType::FP16, m, H );
	pod::TensorView y2 = view2( y2_.data, pod::DType::FP16, m, H );
	if ( moe ) {
		// the shared expert's activation beside this rank's columns of the normed latent, through the shared expert's w2 and the latent up
		// projection's share in one GEMV: this rank's part of both updates
		const int kw = sh_inter_ + lat_k_;
		pod::TensorView in = view2( inter_.data, pod::DType::FP16, m, sh_inter_ );
		linear( fin, b.sh_w1, in, stream );
		NemoChonk::relu2_rows( inter_.ptr<const backend::half_t>(), ffn_in_.ptr<backend::half_t>(), m, sh_inter_, kw, c.clamp, stream );
		NemoChonk::rms_norm_slice( lat, b.lat_norm.ptr<const backend::half_t>(), ffn_in_.ptr<backend::half_t>() + sh_inter_, m, c.latent, rank_ * lat_k_, lat_k_, kw,
			c.norm_eps, stream );
		if ( tag >= 0 && hess_.enabled() && hess_.on() && m > pod::MAX_BATCH ) {   // calibration: the inputs as whole rows (inter_ is free again)
			NemoChonk::relu2( inter_.ptr<backend::half_t>(), static_cast<size_t>( m ) * sh_inter_, c.clamp, stream );
			hess_.accumulate( fl, 5, inter_.data, sh_inter_, m, stream );
			NemoChonk::rms_norm_slice( lat, b.lat_norm.ptr<const backend::half_t>(), lat_n_.ptr<backend::half_t>(), m, c.latent, 0, c.latent, c.latent, c.norm_eps, stream );
			hess_.accumulate( fl, 7, lat_n_.data, c.latent, m, stream );
		}
		pod::TensorView fi = view2( ffn_in_.data, pod::DType::FP16, m, kw );
		engine::modules::Linear::forward( fi, b.ffn_out, y2, stream );
	}
	else {
		pod::TensorView in = view2( inter_.data, pod::DType::FP16, m, ffn_inter_ );
		engine::modules::Linear::forward( fin, b.w1, in, stream );
		NemoChonk::relu2( inter_.ptr<backend::half_t>(), static_cast<size_t>( m ) * ffn_inter_, c.clamp, stream );
		if ( tag >= 0 ) hess_.accumulate( fl, 5, inter_.data, ffn_inter_, m, stream );
		engine::modules::Linear::forward( in, b.w2, y2, stream );
	}
	reduce( y2, m, stream );
	defer( b.ffn_write, y2_.ptr<const backend::half_t>(), nullptr );
	if ( tag >= 0 ) trace_rows( 300 + tag, y2_.data, false, H, m, stream );   // the FFN's update (an MoE's: shared and routed experts together)
}

void NemoChonkPipeline::forward_body( int m, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	float* st = streams_.ptr<float>();
	NemoChonk::wide_init( embed_rows_.ptr<const backend::half_t>(), st, m, c.dim, c.streams, stream );
	for ( size_t bi = 0; bi < blocks_.size(); ++bi ) block_forward( blocks_[bi], st, c.streams, m, static_cast<int>( bi ), stream );
	head_forward( m, stream );
}

// The final readout of the streams, normed, into hfin_ (every row while the MTP head reads them, else the rows that need logits), then the
// vocabulary shard of the rows that need logits
void NemoChonkPipeline::head_forward( int m, backend::stream_t stream ) {
	const NemoChonkConfig& c = config_;
	const int H = c.dim, ns = c.streams;
	const bool head_hess = hess_.on() && hess_.enabled() && m > pod::MAX_BATCH;   // calibration: the head's input rows
	if ( lm_mode_ == pod::BatchRows::LOGITS_NONE && !mtp_on_ && !head_hess ) {   // the last write's streams are not read
		pending_ = PendingWrite{};
		return;
	}
	const int first = lm_mode_ == pod::BatchRows::LOGITS_LAST ? m - 1 : 0;
	const int n = lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : m;
	const int r0 = mtp_on_ || head_hess ? 0 : first, rn = mtp_on_ || head_hess ? m : n;
	const NemoChonk::WideRead none{};
	site( streams_.ptr<float>() + static_cast<size_t>( r0 ) * ns * H, ns, rn, r0, final_read_, final_norm_.ptr<const backend::half_t>(),
		hfin_.ptr<backend::half_t>() + static_cast<size_t>( r0 ) * H, none, nullptr, nullptr, stream );
	if ( head_hess ) hess_.accumulate( static_cast<int>( c.pattern.size() ), 0, hfin_.data, H, m, stream );
	if ( lm_mode_ == pod::BatchRows::LOGITS_NONE ) return;
	trace_rows( 900, hfin_.ptr<backend::half_t>() + static_cast<size_t>( first ) * H, false, H, n, stream );
	pod::TensorView hin = view2( hfin_.ptr<backend::half_t>() + static_cast<size_t>( first ) * H, pod::DType::FP16, n, H );
	pod::TensorView lout = view2( logits_.data, pod::DType::FP16, n, lm_shard_cols_ );
	engine::modules::Linear::forward( hin, lm_head_, lout, stream );
}

// Keeps the final normed rows [src_row, src_row + rows) of the last forward as history rows dst_row ..
void NemoChonkPipeline::mtp_save_hist( int src_row, int rows, int dst_row, backend::stream_t stream ) {
	ENGINE_ASSERT( mtp_on_ && rows >= 1 && dst_row + rows <= config_.max_slots * 2 * ( kDraftM + 1 ), "NemoChonkPipeline::mtp_save_hist: rows out of range" );
	backend::set_device( rank_ );
	const size_t row = static_cast<size_t>( config_.dim ) * sizeof( backend::half_t );
	backend::memcpy_async( reinterpret_cast<char*>( mtp_hist_ ) + static_cast<size_t>( dst_row ) * row, hfin_.ptr<const char>() + static_cast<size_t>( src_row ) * row,
		static_cast<size_t>( rows ) * row, backend::Copy::D2D, stream );
}

// One head step over rows.count rows of one slot: row j's hidden (hidden_mode: 0 the last forward's final rows, 1 history row hist_row0 then the last
// forward's rows 0 .. m - 2, 2 history rows from hist_row0, 3 the previous step's last output) and the token following its position
void NemoChonkPipeline::mtp_step( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, bool logits_last, backend::stream_t stream ) {
	ENGINE_ASSERT( mtp_on_ && weights_loaded_, "NemoChonkPipeline::mtp_step: no MTP head" );
	backend::set_device( rank_ );
	const NemoChonkConfig& c = config_;
	const int m = rows.count, H = c.dim;
	const size_t row = static_cast<size_t>( H ) * sizeof( backend::half_t );
	ENGINE_ASSERT( m >= 1 && m <= pod::MAX_ROWS, "NemoChonkPipeline::mtp_step: rows out of range" );
	per_row_ = rows.per_row != 0;
	key_hint_ = rows.pos[m - 1] + 1;
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );
	backend::memcpy_async( d_token_ids_, tokens, m * sizeof( int ), backend::Copy::H2D, stream );
	// the hidden rows
	backend::half_t* hs = mtp_h_.ptr<backend::half_t>();
	switch ( hidden_mode ) {
		case 0: backend::memcpy_async( hs, hfin_.data, m * row, backend::Copy::D2D, stream ); break;
		case 1:
			backend::memcpy_async( hs, reinterpret_cast<const char*>( mtp_hist_ ) + static_cast<size_t>( hist_row0 ) * row, row, backend::Copy::D2D, stream );
			if ( m > 1 ) backend::memcpy_async( reinterpret_cast<char*>( hs ) + row, hfin_.data, ( m - 1 ) * row, backend::Copy::D2D, stream );
			break;
		case 2: backend::memcpy_async( hs, reinterpret_cast<const char*>( mtp_hist_ ) + static_cast<size_t>( hist_row0 ) * row, m * row, backend::Copy::D2D, stream ); break;
		default: ENGINE_ASSERT( m == 1, "NemoChonkPipeline::mtp_step: a chained step has one row" ); backend::memcpy_async( hs, mtp_chain_, row, backend::Copy::D2D, stream ); break;
	}
	pod::TensorView emb = view2( mtp_emb_.data, pod::DType::FP16, m, H ), e = view2( mtp_e_.data, pod::DType::FP16, m, H ), h = view2( mtp_h_.data, pod::DType::FP16, m, H );
	pod::TensorView x = view2( mtp_x_.data, pod::DType::FP16, m, H ), tmp = view2( y2_.data, pod::DType::FP16, m, H );
	engine::modules::Embedding::forward( embed_table_, d_token_ids_, m, emb, stream );
	engine::modules::RMSNorm::forward( emb, mtp_norm_e_, e, c.norm_eps, 0.0f, stream );
	engine::modules::RMSNorm::forward( h, mtp_norm_h_, h, c.norm_eps, 0.0f, stream );
	engine::modules::Linear::forward( e, mtp_we_, x, stream );
	engine::modules::Linear::forward( h, mtp_wh_, tmp, stream );
	engine::modules::Elementwise::add_residual( x, tmp, stream );
	// the block on one stream, then mtp_norm
	NemoChonk::wide_init( mtp_x_.ptr<const backend::half_t>(), mtp_stream_, m, H, 1, stream );
	block_forward( mtp_block_, mtp_stream_, 1, m, -1, stream );
	NemoChonk::WideRead one{};
	one.f[0] = 1.0f;
	backend::half_t* out = mtp_x_.ptr<backend::half_t>();
	site( mtp_stream_, 1, m, 0, one, mtp_norm_.ptr<const backend::half_t>(), out, NemoChonk::WideRead{}, nullptr, nullptr, stream );
	// the last row is the next chained step's hidden and gives the draft logits
	backend::memcpy_async( mtp_chain_, reinterpret_cast<const char*>( out ) + static_cast<size_t>( m - 1 ) * row, row, backend::Copy::D2D, stream );
	if ( logits_last ) {
		pod::TensorView hin = view2( mtp_chain_, pod::DType::FP16, 1, H );
		pod::TensorView lout = view2( logits_.data, pod::DType::FP16, 1, lm_shard_cols_ );
		engine::modules::Linear::forward( hin, lm_head_, lout, stream );
		logits_.shape[0] = 1;
		last_rows_ = 1;
	}
}

void NemoChonkPipeline::sample_tokens( int* out_preds, int count, backend::stream_t stream ) {
	float* vals = nullptr;
	ENGINE_ASSERT( tp_ == 1, "nemochonk: the vocabulary is sharded, use sample_local" );
	sample_local( out_preds, vals, count, stream );
}

bool NemoChonkPipeline::sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "NemoChonkPipeline::sample_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	logits_.shape[0] = count;
	engine::modules::Elementwise::batched_argmax_range( logits_, d_argmax_idx_, d_argmax_val_, lm_shard_real_cols_, count, rank_ * lm_shard_real_cols_, stream );
	backend::memcpy_async( h_argmax_idx_, d_argmax_idx_, count * sizeof( int ), backend::Copy::D2H, stream );
	if ( out_vals != nullptr ) backend::memcpy_async( h_argmax_val_, d_argmax_val_, count * sizeof( float ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::memcpy( out_tokens, h_argmax_idx_, count * sizeof( int ) );
	if ( out_vals != nullptr ) std::memcpy( out_vals, h_argmax_val_, count * sizeof( float ) );
	return true;
}

bool NemoChonkPipeline::lse_local( float* out, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "NemoChonkPipeline::lse_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	engine::spec::logits_lse_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, d_samp_vals_, stream );
	backend::memcpy_async( out, d_samp_vals_, static_cast<size_t>( count ) * 2 * sizeof( float ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

bool NemoChonkPipeline::topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "NemoChonkPipeline::topk_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	engine::spec::dflash2_topk_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, 16, d_samp_vals_, d_samp_idx_, rank_ * lm_shard_real_cols_,
		samp_part_v_, samp_part_i_, samp_counters_, stream );
	backend::memcpy_async( out_vals, d_samp_vals_, static_cast<size_t>( count ) * 16 * sizeof( float ), backend::Copy::D2H, stream );
	backend::memcpy_async( out_ids, d_samp_idx_, static_cast<size_t>( count ) * 16 * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

const pod::TensorView& NemoChonkPipeline::gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream ) {
	ENGINE_ASSERT( rank_ == 0, "NemoChonkPipeline::gather_logits: only rank 0 materializes the full vocabulary" );
	ENGINE_ASSERT( rows >= 1 && rows <= last_rows_ && peer_shard_cols == lm_shard_cols_, "NemoChonkPipeline::gather_logits: rows or shard width" );
	backend::set_device( rank_ );
	const size_t V = config_.vocab_size;
	if ( rows > full_logits_rows_ ) {
		full_logits_mem_ = engine::core::scratch( "nemochonk.full_logits", static_cast<size_t>( rows ) * V * sizeof( backend::half_t ) );
		full_logits_rows_ = rows;
		full_logits_ = view2( full_logits_mem_, pod::DType::FP16, rows, config_.vocab_size );
	}
	full_logits_.shape[0] = rows;
	for ( int d = 0; d < tp_; ++d ) {
		const backend::half_t* src_base = d == rank_ ? logits_.ptr<const backend::half_t>() : peer_shard_ptrs[d];
		ENGINE_ASSERT( src_base != nullptr, "NemoChonkPipeline::gather_logits: missing peer shard pointer" );
		for ( int r = 0; r < rows; ++r ) {
			backend::peer_copy_async( full_logits_.ptr<backend::half_t>() + static_cast<size_t>( r ) * V + static_cast<size_t>( d ) * lm_shard_real_cols_, rank_,
				src_base + static_cast<size_t>( r ) * lm_shard_cols_, d, static_cast<size_t>( lm_shard_real_cols_ ) * sizeof( backend::half_t ), stream );
		}
	}
	return full_logits_;
}

void NemoChonkPipeline::checkpoint_state( int slot_id, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "NemoChonkPipeline::checkpoint_state: slot out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdp_ckpt, state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, state_.slot_gdp * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv_ckpt, state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, state_.slot_conv * sizeof( float ), backend::Copy::D2D, stream );
}

void NemoChonkPipeline::rollback_state( int slot_id, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "NemoChonkPipeline::rollback_state: slot out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, state_.gdp_ckpt, state_.slot_gdp * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, state_.conv_ckpt, state_.slot_conv * sizeof( float ), backend::Copy::D2D, stream );
}

void NemoChonkPipeline::set_spec_snapshot( bool on, backend::stream_t stream ) {
	backend::set_device( rank_ );
	const int v = on ? 1 : 0;
	backend::memcpy_async( state_.d_snap_on, &v, sizeof( int ), backend::Copy::H2D, stream );
}

void NemoChonkPipeline::commit_spec_row( int slot_id, int row, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots && row >= 0 && row < kSnapRows && state_.gdp_snap != nullptr, "NemoChonkPipeline::commit_spec_row: out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, state_.gdp_snap + static_cast<size_t>( row ) * state_.slot_gdp,
		state_.slot_gdp * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, state_.conv_snap + static_cast<size_t>( row ) * state_.slot_conv,
		state_.slot_conv * sizeof( float ), backend::Copy::D2D, stream );
}

void NemoChonkPipeline::reset_state( int slot_id ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "NemoChonkPipeline::reset_state: slot out of range" );
	backend::set_device( rank_ );
	kv_pool_.reset_slot( slot_id );
	backend::memset_sync( state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, 0, state_.slot_gdp * sizeof( float ) );
	backend::memset_sync( state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, 0, state_.slot_conv * sizeof( float ) );
}

namespace {
constexpr size_t kSeqAlign = 256;
}

size_t NemoChonkPipeline::seq_state_bytes( int from, int tokens, bool with_taps ) const {
	( void ) with_taps;
	if ( !kv_pool_.k_data || from < 0 || tokens < from || tokens > config_.max_seq ) return 0;
	const size_t recurrent = ( state_.slot_gdp + state_.slot_conv ) * sizeof( float );
	const size_t row_elems = static_cast<size_t>( kv_pool_.num_heads ) * kv_pool_.head_dim, n = static_cast<size_t>( tokens - from );
	const pod::KVQ kq = pod::kv_k_quant( kv_pool_.format ), vq = pod::kv_v_quant( kv_pool_.format );
	auto seg = [&]( pod::KVQ q ) { return pod::kv_data_bytes( q, row_elems * n ) + pod::kv_scale_bytes( q, row_elems * n ); };
	const size_t per_layer = seg( kq ) + seg( vq ) + n * config_.idx_dim * sizeof( backend::half_t );
	return recurrent + static_cast<size_t>( attn_layers_ ) * per_layer + kSeqAlign;
}

// Host <-> device copy of the snapshot's rows: per attention layer its K and V rows [from, tokens) (data, then scales when the format has them)
// and its index keys
size_t NemoChonkPipeline::copy_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream ) {
	char* const host0 = host;
	const size_t row_elems = static_cast<size_t>( kv_pool_.num_heads ) * kv_pool_.head_dim, count = static_cast<size_t>( tokens - from );
	if ( count == 0 ) return 0;
	const pod::KVQ kqs[2] = { pod::kv_k_quant( kv_pool_.format ), pod::kv_v_quant( kv_pool_.format ) };
	char* data_base[2] = { static_cast<char*>( kv_pool_.k_data ), static_cast<char*>( kv_pool_.v_data ) };
	char* scale_base[2] = { static_cast<char*>( kv_pool_.k_scale ), static_cast<char*>( kv_pool_.v_scale ) };
	const size_t slot_data[2] = { kv_pool_.k_slot_bytes, kv_pool_.v_slot_bytes };
	const size_t slot_scale[2] = { kv_pool_.k_scale_slot_bytes, kv_pool_.v_scale_slot_bytes };
	const backend::Copy dir = to_host ? backend::Copy::D2H : backend::Copy::H2D;
	auto move = [&]( char* dev, size_t bytes ) {
		if ( to_host ) backend::memcpy_async( host, dev, bytes, dir, stream );
		else backend::memcpy_async( dev, host, bytes, dir, stream );
		host += bytes;
	};
	for ( int layer = 0; layer < kv_pool_.num_layers; ++layer ) {
		const size_t elem0 = ( static_cast<size_t>( layer ) * kv_pool_.max_seq_len + from ) * row_elems;
		for ( int kv = 0; kv < 2; ++kv ) {
			move( data_base[kv] + static_cast<size_t>( slot_id ) * slot_data[kv] + pod::kv_data_bytes( kqs[kv], elem0 ), pod::kv_data_bytes( kqs[kv], row_elems * count ) );
			if ( const size_t sb = pod::kv_scale_bytes( kqs[kv], row_elems * count ) )
				move( scale_base[kv] + static_cast<size_t>( slot_id ) * slot_scale[kv] + pod::kv_scale_bytes( kqs[kv], elem0 ), sb );
		}
		backend::half_t* keys = idx_keys_ + static_cast<size_t>( slot_id ) * idx_slot_ + ( static_cast<size_t>( layer ) * config_.max_seq + from ) * config_.idx_dim;
		move( reinterpret_cast<char*>( keys ), count * config_.idx_dim * sizeof( backend::half_t ) );
	}
	return static_cast<size_t>( host - host0 );
}

bool NemoChonkPipeline::save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	char* dst = static_cast<char*>( host_dst );
	const size_t gdp = state_.slot_gdp * sizeof( float ), conv = state_.slot_conv * sizeof( float );
	backend::memcpy_async( dst, state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, gdp, backend::Copy::D2H, stream );
	backend::memcpy_async( dst + gdp, state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, conv, backend::Copy::D2H, stream );
	copy_rows( slot_id, from, tokens, dst + gdp + conv, true, stream );
	return true;
}

bool NemoChonkPipeline::load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	const char* src = static_cast<const char*>( host_src );
	const size_t gdp = state_.slot_gdp * sizeof( float ), conv = state_.slot_conv * sizeof( float );
	if ( !kv_only ) {
		backend::memcpy_async( state_.gdp + static_cast<size_t>( slot_id ) * state_.slot_gdp, src, gdp, backend::Copy::H2D, stream );
		backend::memcpy_async( state_.conv + static_cast<size_t>( slot_id ) * state_.slot_conv, src + gdp, conv, backend::Copy::H2D, stream );
	}
	copy_rows( slot_id, from, tokens, const_cast<char*>( src ) + gdp + conv, false, stream );
	return true;
}

bool NemoChonkPipeline::seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const {
	const size_t all = seq_state_bytes( from, tokens, with_taps );
	if ( all == 0 ) return false;
	*offset = ( state_.slot_gdp + state_.slot_conv ) * sizeof( float );
	*bytes = all - *offset;
	return true;
}

bool NemoChonkPipeline::load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, false ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	copy_rows( slot_id, from, tokens, const_cast<char*>( static_cast<const char*>( rows ) ), false, stream );
	return true;
}

} // namespace engine::models
