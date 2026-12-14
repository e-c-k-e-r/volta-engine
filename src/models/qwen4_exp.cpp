#include "engine/core/scratch.h"
#include <condition_variable>
#include "engine/models/qwen4_exp.h"
#include "engine/models/config_check.h"
#include "engine/modules/gguf.h"
#include "engine/modules/sparse_head.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include "engine/modules/hessian.h"
#include "engine/modules/cpu_experts.h"
#include <memory>
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/gdn.h"
#include "engine/modules/gated_residual.h"
#include "engine/modules/vision.h"
#include "engine/modules/embedding.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/ple.h"
#include "engine/quant/fp4_fp8.h"
#include <atomic>
#include <functional>
#include <limits>
#include "engine/modules/qsa.h"
#include "engine/modules/dsa.h"
#include "engine/modules/attention.h"
#include "engine/spec/dflash.h"
#include "engine/spec/tap_ring.h"
#include "engine/modules/norm.h"
#include "engine/modules/rope.h"
#include <map>
#include <mutex>
#include "engine/modules/linear.h"
#include "engine/modules/trellis.h"
#if ENGINE_BACKEND_CUDA
#include "trellis_context.h"
#endif
#include <vector>
#include <nlohmann/json.hpp>
#include "engine/modules/fp16_moe.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <fstream>
#include <sstream>

namespace engine::models {

namespace {
// Row count of the dense fp16 GEMMs of a prefill chunk. CUDA runs them at the full row capacity (one tile size and split, so a row's result does not depend on its
// chunk); the CPU and Vulkan GEMMs have no algorithm choice and run the rows there are (the full capacity costs hundreds of times the work)
// Rows up to which the gated residual runs on its decode kernels (in groups of 8) instead of the prefill GEMMs: the blocks of two slots verified together
constexpr int kGrDecodeRows = 16;
constexpr int kHcxRows = 32;   // the fused site's row capacity (decode and verify forwards up to it skip row ownership)

inline int gemm_rows( int m ) {
#if defined(ENGINE_BACKEND_CUDA) && ENGINE_BACKEND_CUDA == 1
	( void )m;
	return pod::MAX_ROWS;
#else
	return m;
#endif
}
} // namespace

namespace {

// A modelopt NVFP4 checkpoint (config.json's quantization_config names the method): the routed experts NVFP4, the other tensors BF16
bool modelopt_checkpoint( const char* model_dir ) {
	std::ifstream in( std::string( model_dir ) + "/config.json" );
	if ( !in ) return false;
	std::stringstream ss;
	ss << in.rdbuf();
	const auto j = nlohmann::json::parse( ss.str(), nullptr, false );
	if ( j.is_discarded() || !j.contains( "quantization_config" ) || !j["quantization_config"].is_object() ) return false;
	return j["quantization_config"].value( "quant_method", std::string() ) == "modelopt";
}

// The checkpoint's config.json: the sizes of the architecture are read into c (Flash-Next's are the defaults; Qwen4-35B-A3B is the same layout
// at other sizes), the rest of the layout is checked against what Qwen4ExpConfig implements (ConfigCheck)
bool check_layout( const char* model_dir, Qwen4ExpConfig& c, bool log ) {
	ConfigCheck k( model_dir, "qwen4_exp", log );
	k.read_int( "num_hidden_layers", &c.num_layers );
	k.read_int( "hidden_size", &c.hidden_size );
	k.read_int( "vocab_size", &c.vocab_size );
	k.read_int( "hc_lowrank", &c.hc_rank );
	k.read_int( "num_attention_heads", &c.num_q_heads );
	k.read_int( "linear_num_key_heads", &c.linear_num_k_heads );
	k.read_int( "linear_num_value_heads", &c.linear_num_v_heads );
	k.read_int( "num_experts", &c.num_experts );
	k.read_int( "num_experts_per_tok", &c.top_k );
	k.read_int( "moe_intermediate_size", &c.moe_intermediate );
	k.read_int( "shared_expert_intermediate_size", &c.shared_intermediate );
	k.read_int( "ple_embed_dim", &c.ple_embed_dim );
	c.linear_channels = ( 2 * c.linear_num_k_heads + c.linear_num_v_heads ) * c.linear_head_dim;
	k.expect_int( "num_hidden_layers", c.num_layers );
	k.expect_int( "hidden_size", c.hidden_size );
	k.expect_int( "vocab_size", c.vocab_size );
	k.expect_int( "hc_count", c.hc_mult );
	k.expect_int( "hc_lowrank", c.hc_rank );
	k.expect_int( "num_attention_heads", c.num_q_heads );
	k.expect_int( "num_key_value_heads", c.num_kv_heads );
	k.expect_int( "head_dim", c.head_dim );
	k.expect_num( "partial_rotary_factor", static_cast<double>( c.rot_dim ) / c.head_dim );
	k.expect_num( "rope_parameters.rope_theta", c.rope_theta );
	k.expect_int( "full_attention_interval", 4 );
	std::vector<std::string> types( c.num_layers );
	for ( int L = 0; L < c.num_layers; ++L ) types[L] = c.is_full_attention( L ) ? "full_attention" : "linear_attention";
	k.expect_strs( "layer_types", types );
	k.expect_int( "linear_num_key_heads", c.linear_num_k_heads );
	k.expect_int( "linear_num_value_heads", c.linear_num_v_heads );
	k.expect_int( "linear_key_head_dim", c.linear_head_dim );
	k.expect_int( "linear_value_head_dim", c.linear_head_dim );
	k.expect_int( "linear_conv_kernel_dim", 4 );
	k.expect_int( "num_experts", c.num_experts );
	k.expect_int( "num_experts_per_tok", c.top_k );
	k.expect_int( "moe_intermediate_size", c.moe_intermediate );
	k.expect_int( "shared_expert_intermediate_size", c.shared_intermediate );
	k.expect_int( "indexer_n_heads", c.indexer_heads );
	k.expect_int( "indexer_head_dim", c.indexer_head_dim );
	k.expect_int( "indexer_kv_heads", 1 );
	k.expect_int( "indexer_budget", c.indexer_budget );
	k.expect_int( "indexer_compress_ratio", c.indexer_compress );
	k.expect_ints( "ple_layer_ids", { c.ple_layer + 1 } );   // the config counts the n-gram layer one past the decoder layer its tensors sit in
	k.expect_int( "ple_embed_dim", c.ple_embed_dim );
	k.expect_int( "ple_conv_kernel_size", 4 );
	k.expect_int( "ngram_size", 3 );
	k.expect_int( "heads_per_ngram", 8 );
	k.expect_num( "rms_norm_eps", c.rms_norm_eps );
	k.expect_str( "hidden_act", "silu" );
	k.expect_str( "output_gate_type", "sigmoid" );
	k.expect_bool( "attention_bias", false );
	k.expect_bool( "tie_word_embeddings", false );
	return k.ok();
}

// The router kernel reads the gate as [hidden, experts]; the checkpoint stores [experts, hidden]. rows (not null): also the stored layout,
// [experts, hidden], for router_dump's logits GEMM (out = x w^T)
// 2 to 4 EXL3 projections of the same input in one launch (the GEMV over their columns together) at up to 16 rows, when they are of one width, codebook and tile
// order: false when they do not qualify, nothing launched (the caller runs them one by one)
bool trellis_multi( const pod::TensorView& x, int n, const pod::LinearWeight* const* w, pod::TensorView* const* out, backend::stream_t stream ) {
	if ( x.ndim < 2 ) return false;
	pod::TensorView tr[4], su[4], sv[4], in[4];
	for ( int i = 0; i < n; ++i ) {
		if ( w[i]->type != pod::QuantType::TRELLIS || w[i]->extended() || w[i]->bits != w[0]->bits || w[i]->mcg != w[0]->mcg || w[i]->volta_tiles != w[0]->volta_tiles ) return false;
		in[i] = x;
		tr[i] = w[i]->w0;
		su[i] = w[i]->w1;
		sv[i] = w[i]->w2;
	}
	return engine::modules::trellis_forward_multi( in, n, tr, su, sv, out, w[0]->bits, w[0]->mcg, !w[0]->mcg, stream, w[0]->volta_tiles );
}

pod::TensorView load_router_transposed( engine::loader::SafeTensorsRepo& repo, const char* name, pod::MemoryArena& arena, pod::TensorView* rows = nullptr ) {
	int shard_idx = -1;
	const auto* meta = repo.find( name, &shard_idx );
	if ( !meta || shard_idx < 0 ) return pod::TensorView{};
	const int E = meta->shape[0], H = meta->shape[1];
	const void* raw = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard_idx ), meta );
	if ( !raw || ( meta->dtype != pod::DType::FP16 && meta->dtype != pod::DType::BF16 && meta->dtype != pod::DType::FP32 ) ) return pod::TensorView{};
	// FP16 as stored, or BF16 (the NVFP4 checkpoint) or FP32 (a GGUF conversion's router) converted: a BF16 gate read as FP16 routes every token to the wrong experts
	std::vector<backend::half_t> conv;
	const backend::half_t* src = static_cast<const backend::half_t*>( raw );
	if ( meta->dtype == pod::DType::FP32 ) {
		conv.resize( static_cast<size_t>( E ) * H );
		const float* f32 = static_cast<const float*>( raw );
		for ( size_t i = 0; i < conv.size(); ++i ) conv[i] = backend::from_float_half( f32[i] );
		src = conv.data();
	}
	else if ( meta->dtype == pod::DType::BF16 ) {
		conv.resize( static_cast<size_t>( E ) * H );
		const uint16_t* bf = static_cast<const uint16_t*>( raw );
		for ( size_t i = 0; i < conv.size(); ++i ) {
			const uint32_t u = static_cast<uint32_t>( bf[i] ) << 16;
			float f;
			std::memcpy( &f, &u, 4 );
			conv[i] = backend::from_float_half( f );
		}
		src = conv.data();
	}
	int shape[2] = { H, E };
	pod::TensorView tv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shape, 2 );
	if ( tv.data != nullptr ) {
		std::vector<backend::half_t> t( static_cast<size_t>( H ) * E );
		for ( int e = 0; e < E; ++e ) for ( int d = 0; d < H; ++d ) t[static_cast<size_t>( d ) * E + e] = src[static_cast<size_t>( e ) * H + d];
		backend::memcpy_sync( tv.data, t.data(), t.size() * sizeof( backend::half_t ), backend::Copy::H2D );
	}
	if ( rows ) {
		int rshape[2] = { E, H };
		*rows = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, rshape, 2 );
		if ( rows->data ) backend::memcpy_sync( rows->data, src, static_cast<size_t>( E ) * H * sizeof( backend::half_t ), backend::Copy::H2D );
	}
	return tv;
}

engine::loader::NgramTable& ngram_table() {
	static engine::loader::NgramTable table;
	return table;
}

constexpr int kPleEos = 248044;   // text_config eos_token_id: n-grams never span it

// The first forward index whose n-gram rows every rank gathers on the device (set by the first rank to see the table pinned, one forward ahead)
std::atomic<long long> g_ple_device_from{ std::numeric_limits<long long>::max() };

} // namespace

Qwen4ExpPipeline::Qwen4ExpPipeline() = default;
Qwen4ExpPipeline::~Qwen4ExpPipeline() {
	hcx_prof_dump();
	if ( cpu_.on() ) engine::cpu_moe::detach_cpu_experts();
	if ( arena_ != nullptr ) {
		backend::set_device( rank_ );
		hessian_dump();
		graphs_.reset();
		if ( side_stream_ != nullptr ) backend::stream_destroy( side_stream_ );
		if ( side_stream2_ != nullptr ) backend::stream_destroy( side_stream2_ );
		if ( trace_dev_ != nullptr ) backend::device_free( trace_dev_ );
		tier_.stream_wait();
		engine::core::arena_destroy( host_arena_ );
	}
}

bool Qwen4ExpPipeline::check_config( bool log ) { return check_layout( checkpoint_dir_.c_str(), config_, log ); }

void Qwen4ExpPipeline::set_model_dir( const char* dir ) {
	ModelPipeline::set_model_dir( dir );
	nv_model_ = dir != nullptr && modelopt_checkpoint( dir );
}

bool Qwen4ExpPipeline::init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) {
	const size_t mem_start = arena.offset_bytes;
	rank_ = device_id;
	arena_ = &arena;
	ring_ = ring;
#if defined(ENGINE_BACKEND_CUDA) && ENGINE_BACKEND_CUDA == 1
	if ( runtime::options().side_streams ) {
		side_stream_ = backend::stream_create();
		side_stream2_ = backend::stream_create();
	}
#endif
	tp_ = ( ring != nullptr ) ? requested_tp_ : 1;
	if ( !checkpoint_dir_.empty() && !check_config( rank_ == 0 ) ) return false;
	if ( runtime::options().max_seq > 0 ) config_.max_seq = runtime::options().max_seq;
	if ( runtime::options().max_slots > 0 ) config_.max_slots = runtime::options().max_slots;
	if ( tp_ != 1 && tp_ != 2 && tp_ != 4 ) {
		LOG_ERROR( "Qwen4ExpPipeline: tp=%d unsupported (experts are placed whole, num_experts / tp per rank: tp 1, 2 or 4)\n", tp_ );
		return false;
	}
	// the DFlash2 drafter's tap layers (Flash-Next's built-in ones; another size's drafter names its own)
	if ( draft_taps_n_ > 0 ) {
		if ( draft_taps_n_ != 5 ) {
			LOG_ERROR( "Qwen4ExpPipeline: the DFlash2 drafter reads %d target layers, this model publishes 5\n", draft_taps_n_ );
			return false;
		}
		for ( int t = 0; t < 5; ++t ) config_.tap_layers[t] = draft_taps_[t];
	}
	if ( speculation_ == Speculation::DFlash ) {
		const int tap_opt = runtime::options().dflash2_tap;
		tap_site_mix_ = tap_opt >= 0 ? tap_opt == 1 : draft_tap_mix_;
		// the next layer's attention site reads the boundary after a tap layer as its mix: the last layer has none
		const int last = tap_site_mix_ ? config_.num_layers - 1 : config_.num_layers;
		for ( int t = 0; t < 5; ++t ) {
			if ( config_.tap_layers[t] < 0 || config_.tap_layers[t] >= last ) {
				LOG_ERROR( "Qwen4ExpPipeline: DFlash2 tap layer %d is outside the model's %d layers\n", config_.tap_layers[t], last );
				return false;
			}
		}
	}
	backend::set_device( rank_ );
	layers_.assign( config_.num_layers, Qwen4ExpLayerWeights{} );
	for ( int L = 0; L < config_.num_layers; ++L ) layers_[L].is_full_attention = config_.is_full_attention( L );

	// Vocabulary-parallel head, padded to a multiple of 256 columns like the other models
	lm_shard_real_cols_ = config_.vocab_size / tp_;
	lm_shard_cols_ = lm_shard_real_cols_ + ( 256 - lm_shard_real_cols_ % 256 ) % 256;

	const int R = pod::MAX_ROWS;
	const int H = config_.hidden_size;
	const int S = config_.max_slots;
	q_heads_ = config_.num_q_heads / tp_;
	kv_heads_ = tp_ >= 2 ? 1 : 2;   // 2 KV heads: with tp 4 ranks 2j and 2j + 1 each hold head j, with tp 2 rank j holds head j, with tp 1 the one rank holds both
	lin_k_heads_ = config_.linear_num_k_heads / tp_;
	lin_v_heads_ = config_.linear_num_v_heads / tp_;
	lin_channels_ = config_.linear_channels / tp_;
	int linear_layers = 0;
	for ( int L = 0; L < config_.num_layers; ++L ) linear_layers += config_.is_full_attention( L ) ? 0 : 1;
	int loop_extra_linear = 0, loop_extra_attn = 0;
	loop_init( arena, &loop_extra_linear, &loop_extra_attn );
	linear_layers += loop_extra_linear;   // a looped core's extra passes keep their own GDN state and KV (virtual layers after the trunk's)

	// Recurrent GDN state and conv history per slot
	state_.slot_gdn_floats = static_cast<size_t>( linear_layers ) * lin_v_heads_ * 128 * 128;
	state_.gdn_states = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * state_.slot_gdn_floats * sizeof( float ) ) );
	backend::memset_sync( state_.gdn_states, 0, static_cast<size_t>( S ) * state_.slot_gdn_floats * sizeof( float ) );
	state_.slot_conv_floats = static_cast<size_t>( linear_layers ) * lin_channels_ * 3;
	state_.conv_history = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * state_.slot_conv_floats * sizeof( float ) ) );
	backend::memset_sync( state_.conv_history, 0, static_cast<size_t>( S ) * state_.slot_conv_floats * sizeof( float ) );
	// Only with a speculator: nothing else commits a row's state. Where every verify forward runs the GDN rows in one launch (gdn_rows_fused, the
	// blocks within its rows; not with MTP, whose runner commits only partial accepts) the verify leaves the state as it was and journals the rows
	if ( speculation_ != Speculation::None ) {
		verify_rows_ = MIN( MAX( runtime::options().spec_verify_rows, pod::MAX_BATCH ), pod::MAX_VERIFY );
		const bool journal = runtime::options().gdn_rows_fused && engine::modules::GDN::rows_fused_supported( config_.hidden_size, config_.linear_head_dim ) &&
			verify_rows_ <= engine::modules::GDN::kRowsFusedMax && runtime::options().speculator != "mtp";
		if ( journal ) {
			state_.journal_row_stride = engine::modules::GDN::rows_journal_row_bytes( lin_k_heads_, lin_v_heads_, config_.linear_head_dim );
			state_.gdn_journal = static_cast<unsigned char*>( engine::core::arena_alloc( arena, static_cast<size_t>( linear_layers ) * verify_rows_ * state_.journal_row_stride, 128 ) );
		}
		else state_.gdn_snap = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( verify_rows_ ) * state_.slot_gdn_floats * sizeof( float ) ) );
		state_.conv_snap = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( verify_rows_ ) * state_.slot_conv_floats * sizeof( float ) ) );
	}
	state_.d_snap_on = static_cast<int*>( engine::core::arena_alloc( arena, sizeof( int ) ) );
	backend::memset_sync( state_.d_snap_on, 0, sizeof( int ) );

	int full_layers = 0;
	for ( int L = 0; L < config_.num_layers; ++L ) full_layers += config_.is_full_attention( L ) ? 1 : 0;
	mtp_on_ = runtime::options().speculator == "mtp";
	attn_layers_ = full_layers + loop_extra_attn + ( mtp_on_ ? 1 : 0 );   // the MTP block's attention is the last layer of the KV pool and the QSA state
	kv_pool_.init( rank_, arena, S, config_.max_seq, attn_layers_, kv_heads_, config_.head_dim );
	d_token_ids_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
	d_rows_ = static_cast<pod::BatchRows*>( engine::core::arena_alloc( arena, sizeof( pod::BatchRows ) ) );
	steer_.init( arena, config_.hidden_size, config_.num_layers, S, rank_, R );
	keep_.init( arena, config_.num_layers, config_.num_experts, config_.top_k, S, rank_, engine::modules::ExpertTier::resident_fraction() < 1.0 ? tp_ : 1 );
	// Prefill window: with the routed experts all resident, consecutive chunks of a prompt run layer by layer, everything but the sequence's
	// own kernels (GDN, the QSA indexer and attention, PLE) once over all their rows (NVFP4 experts on the tiled kernels: 8 chunks give
	// Qwen4-35B-A3B 128 routes an expert; EXL3, GGUF and FP16 experts on their prefill kernels in passes over the window). Not with readers of every chunk's rows between layers (a
	// looped core, steering, Hessians, traces, the route / QSA dumps and replays, training-input dumps; a DFlash2 drafter's taps are published per chunk)
	{
		const auto& o = runtime::options();
		const int pw = o.prefill_window < 0 ? 8 : o.prefill_window;
		const bool nv_experts = nv_model_ || !o.nvfp4_experts.empty();
		const bool readers = loop_.on || steer_.on() || !o.hessian_dir.empty() || !o.trace_layers.empty() || !o.route_dump.empty() || !o.router_dump.empty() ||
			!o.qsa_dump.empty() || !o.route_replay.empty() || !o.qsa_replay.empty() || !o.train_inputs.empty() || !o.route_rows.empty();
#if defined(ENGINE_BACKEND_CUDA) && ENGINE_BACKEND_CUDA == 1
		const bool cuda = true;
#else
		const bool cuda = false;
#endif
		window_ = ( cuda && pw > 1 && !readers && o.expert_cache >= 1.0 && o.cpu_experts <= 0.0 ) ? MIN( pw, 16 ) : 1;
		win_tiled_ = window_ > 1 && nv_experts && o.moe_tiled_routes > 0 && H % 128 == 0 && config_.moe_intermediate % 128 == 0;
	}
	// A window's rows run through the row-independent kernels at once: their buffers hold window_ chunks
	const int RW = R * window_;
	int h_shape[2] = { R, H };
	embed_rows_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, h_shape, 2 );
	mixed_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, h_shape, 2 );
	if ( !runtime::options().router_dump.empty() )
		router_logits_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.num_experts * sizeof( backend::half_t ) ) );
	y_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, h_shape, 2 );
	int st_shape[3] = { R, config_.hc_mult, H };
	streams_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, st_shape, 3 );
	post_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.hc_mult * sizeof( float ) ) );
	gr_scratch_ = static_cast<float*>( engine::core::arena_alloc( arena,
		engine::modules::GatedResidual::scratch_floats( R, H, config_.hc_mult, config_.hc_rank ) * sizeof( float ) ) );
	exact_rows_ = runtime::exact_rows_level() >= 1;
#if ENGINE_BACKEND_CUDA
	// hcx: the decode and verify sites as one fused kernel (CollectiveRing::hc_site, tp 4, up to kHcxRows rows)
	if ( runtime::options().hcx && ring != nullptr && tp_ == 4 && config_.hc_mult == 4 && ring->hc_site_fits( kHcxRows, H, config_.hc_rank ) )
		hcx_scratch_ = static_cast<float*>( engine::core::arena_alloc( arena, engine::comm::CollectiveRing::hc_site_scratch_floats( kHcxRows, H, config_.hc_rank ) * sizeof( float ) ) );
	if ( hcx_scratch_ != nullptr && runtime::options().hcx_prof ) hcx_prof_ = static_cast<unsigned long long*>( engine::core::arena_alloc( arena, 256 * 32 * sizeof( unsigned long long ) ) );
#endif
	{
		const int flat = config_.hc_mult * H;
		int s_flat[2] = { R, flat }, s_z[2] = { R, config_.hc_rank + 8 }, s_t[2] = { R, config_.hc_rank };
		gr16_hi_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_flat, 2 );
		gr16_lo_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_flat, 2 );
		gr16_u_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, s_flat, 2 );
		gr16_z_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, s_z, 2 );
		gr16_thi_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_t, 2 );
		gr16_tlo_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_t, 2 );
	}
	int qg_shape[2] = { RW, q_heads_ * config_.head_dim * 2 };
	q_gate_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qg_shape, 2 );
	int q_shape[2] = { RW, q_heads_ * config_.head_dim };
	q_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, q_shape, 2 );
	gate_attn_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, q_shape, 2 );
	attn_out_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, q_shape, 2 );
	int kv_shape[2] = { RW, kv_heads_ * config_.head_dim };
	k_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_shape, 2 );
	v_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, kv_shape, 2 );
	state_.gdn_checkpoint = static_cast<float*>( engine::core::arena_alloc( arena, state_.slot_gdn_floats * sizeof( float ) ) );
	state_.conv_checkpoint = static_cast<float*>( engine::core::arena_alloc( arena, state_.slot_conv_floats * sizeof( float ) ) );
	if ( mtp_on_ ) {
		int e_shape[2] = { R, H };
		mtp_emb_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, e_shape, 2 );
		mtp_xe_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, e_shape, 2 );
		mtp_e2_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, e_shape, 2 );
		int s_shape[2] = { R * config_.hc_mult, H };
		mtp_hn_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_shape, 2 );
		mtp_h2_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, s_shape, 2 );
		const size_t stack = static_cast<size_t>( config_.hc_mult ) * H * sizeof( float );
		mtp_src_ = static_cast<float*>( engine::core::arena_alloc( arena, R * stack ) );
		mtp_hist_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( config_.max_slots ) * 2 * ( kDraftM + 1 ) * stack ) );   // a region per slot (the runner offsets by slot)
		mtp_chain_ = static_cast<float*>( engine::core::arena_alloc( arena, kSnapRows * stack ) );
		sparse_.init( arena, H, lm_shard_real_cols_, lm_shard_cols_, kSnapRows );
	}
	// QSA indexer state
	{
		qsa_max_pools_ = config_.max_seq / engine::modules::QSA::POOL;
		qsa_ring_slot_ = static_cast<size_t>( attn_layers_ ) * engine::modules::QSA::RING * engine::modules::QSA::DIM;
		qsa_pool_slot_ = static_cast<size_t>( attn_layers_ ) * qsa_max_pools_ * engine::modules::QSA::DIM;
		qsa_ring_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * qsa_ring_slot_ * sizeof( backend::half_t ) ) );
		qsa_pool_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * qsa_pool_slot_ * sizeof( backend::half_t ) ) );
		backend::memset_sync( qsa_ring_, 0, static_cast<size_t>( S ) * qsa_ring_slot_ * sizeof( backend::half_t ) );
		backend::memset_sync( qsa_pool_, 0, static_cast<size_t>( S ) * qsa_pool_slot_ * sizeof( backend::half_t ) );
		int qk_shape[2] = { RW, engine::modules::QSA::PROJ };
		qsa_qk_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qk_shape, 2 );
		int qq_shape[2] = { R, engine::modules::QSA::HEADS * engine::modules::QSA::DIM };
		qsa_q_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qq_shape, 2 );
		qsa_scores_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * qsa_max_pools_ * sizeof( backend::half_t ) ) );
		qsa_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * engine::modules::DSA::KPAD * sizeof( int ) ) );
		qsa_nkeys_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * sizeof( int ) ) );
		if ( runtime::options().qsa_wide > 0 && config_.max_seq > runtime::options().qsa_wide )
			qsa_wide_scratch_ = static_cast<int*>( engine::core::arena_alloc( arena, engine::modules::DSA::select_wide_scratch_ints( pod::MAX_BATCH, qsa_max_pools_ ) * sizeof( int ) ) );
	}
	// Logits (vocabulary-parallel head) and the sampling scratch
	{
		// glm_logit_rows: a scoring tool keeps every row's logits of a prefill window
		int logit_shape[2] = { MAX( R, runtime::options().glm_logit_rows ), lm_shard_cols_ };
		logits_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, logit_shape, 2 );
		logit_rows_ = logit_shape[0];
		d_argmax_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
		d_argmax_val_ = static_cast<float*>( engine::core::arena_alloc( arena, R * sizeof( float ) ) );
		h_argmax_idx_ = static_cast<int*>( engine::core::host_alloc_pinned( R * sizeof( int ) ) );
		std::memset( h_argmax_idx_, 0, R * sizeof( int ) );
		h_argmax_val_ = static_cast<float*>( engine::core::host_alloc_pinned( R * sizeof( float ) ) );
		// the MTP draft chain: the token each step feeds the next, the drafted tokens, the cross-rank argmax row
		chain_tok_ = static_cast<int*>( engine::core::arena_alloc( arena, sizeof( int ) ) );
		chain_out_ = static_cast<int*>( engine::core::arena_alloc( arena, pod::MAX_BATCH * sizeof( int ) ) );
		int chain_row_shape[2] = { 1, kChainRowWidth };
		chain_row_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, chain_row_shape, 2 );
		const int splits = ( lm_shard_cols_ + kTopkTile - 1 ) / kTopkTile;
		const size_t per = static_cast<size_t>( R ) * splits * 16;
		samp_part_v_ = static_cast<float*>( engine::core::arena_alloc( arena, per * sizeof( float ) ) );
		samp_part_i_ = static_cast<int*>( engine::core::arena_alloc( arena, per * sizeof( int ) ) );
		samp_counters_ = static_cast<int*>( engine::core::arena_alloc( arena, R * sizeof( int ) ) );
		d_samp_vals_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * 16 * sizeof( float ) ) );
		d_samp_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * 16 * sizeof( int ) ) );
		backend::memset_sync( samp_counters_, 0, R * sizeof( int ) );
	}
	// DFlash2 attachment: a position-indexed tap ring per slot (every slot's rows publish to its own, so each can feed the drafter), head scratch and the
	// per-rank candidate top-k scratch. The MTP head has no use for them
	draft_taps_on_ = !mtp_on_ && speculation_ == Speculation::DFlash;
	if ( draft_taps_on_ ) {
		engine::models::alloc_draft_taps( arena, draft_hooks_, draft_, config_.max_seq, H, S, true, rank_, tp_ );
		draft_hooks_.embedding = &embed_table_;   // loaded by load_weights; the hooks point at the member
		int tap_shape[2] = { R, H };
		tap_tmp_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, tap_shape, 2 );
		engine::models::alloc_draft_head( arena, draft_hooks_, draft_, H, lm_shard_cols_, kTopkTile, rank_ * lm_shard_real_cols_, lm_shard_real_cols_ );
	}
	// N-gram embedding layer buffers and per-slot histories
	{
		int e_shape[2] = { RW, config_.ple_embed_dim };
		ple_emb_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, e_shape, 2 );
		int k_shape[2] = { R, config_.hc_mult * H };
		ple_key_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, k_shape, 2 );
		int v_shape[2] = { R, H };
		ple_value_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, v_shape, 2 );
		ple_gated_ = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.hc_mult * H * sizeof( float ) ) );
		ple_normed_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.hc_mult * H * sizeof( backend::half_t ) ) );
		const size_t ring_bytes = static_cast<size_t>( S ) * engine::modules::PLE::RING * config_.hc_mult * H * sizeof( backend::half_t );
		ple_ring_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, ring_bytes ) );
		backend::memset_sync( ple_ring_, 0, ring_bytes );
		hist_tok_.assign( S, std::vector<int>( config_.max_seq, 0 ) );
#if ENGINE_BACKEND_CUDA
		d_hist_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( S ) * config_.max_seq * sizeof( int ) ) );
		backend::memset_sync( d_hist_, 0, static_cast<size_t>( S ) * config_.max_seq * sizeof( int ) );
#endif
	}
	// MoE: router outputs, the dispatch / expert scratch for this rank's experts, and the shared expert's buffers. expert_shard=1: the NVFP4 routed
	// experts and the shared expert cut over the ranks, a 128-wide slice of every expert's intermediate width a rank (resident experts, no CPU
	// experts, the shared expert NVFP4 too; the MTP head's experts stay whole)
	{
		const std::string& dg = runtime::options().nvfp4_dense;
		auto listed = [&]( const char* g ) { return ( "," + dg + "," ).find( std::string( "," ) + g + "," ) != std::string::npos; };
		const bool sh_nv = dg == "all" || listed( "shared" ) || ( listed( "shared_gate" ) && listed( "shared_up" ) && listed( "shared_down" ) );
		expert_shard_ = runtime::options().expert_shard == 1 && tp_ > 1 && ( nv_model_ || !runtime::options().nvfp4_experts.empty() ) && sh_nv &&
			engine::modules::ExpertTier::resident_fraction() >= 1.0 && runtime::options().cpu_experts <= 0.0 && config_.moe_intermediate == 128 * tp_ &&
			config_.shared_intermediate == config_.moe_intermediate && runtime::options().hessian_dir.empty() && runtime::options().loop_dir.empty();
		if ( runtime::options().expert_shard == 1 && !expert_shard_ && rank_ == 0 )
			LOG_WARN( "Qwen4ExpPipeline: expert_shard=1 needs NVFP4 experts and shared expert (nvfp4_dense), all experts resident, no cpu_experts, tp > 1 and a 128-wide slice a rank; whole experts\n" );
	}
	const int local_experts = expert_shard_ ? config_.num_experts : config_.num_experts / tp_;
	topk_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.top_k * sizeof( int ) ) );
	topk_w_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( R ) * config_.top_k * sizeof( backend::half_t ) ) );
	sh_route_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, static_cast<size_t>( pod::MAX_BATCH ) * ( config_.top_k + 1 ) * sizeof( int ) ) );
	sh_route_w_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, static_cast<size_t>( pod::MAX_BATCH ) * ( config_.top_k + 1 ) * sizeof( backend::half_t ) ) );
	moe_scratch_ = engine::modules::MoE::alloc_scratch( arena, local_experts, config_.top_k, H, config_.moe_intermediate, R, nv_model_ || !runtime::options().nvfp4_experts.empty() || !runtime::options().mtp_head_dir.empty() );
	streams_base_ = streams_.ptr<float>();
	if ( window_ > 1 ) {
		const size_t W = static_cast<size_t>( window_ ), hc = static_cast<size_t>( config_.hc_mult ), K = static_cast<size_t>( config_.top_k );
		win_streams_ = static_cast<float*>( engine::core::arena_alloc( arena, W * R * hc * H * sizeof( float ) ) );
		win_mixed_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, W * R * H * sizeof( backend::half_t ) ) );
		win_y_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, W * R * H * sizeof( backend::half_t ) ) );
		win_post_ = static_cast<float*>( engine::core::arena_alloc( arena, W * R * hc * sizeof( float ) ) );
		win_topk_idx_ = static_cast<int*>( engine::core::arena_alloc( arena, W * R * K * sizeof( int ) ) );
		win_topk_w_ = static_cast<backend::half_t*>( engine::core::arena_alloc( arena, W * R * K * sizeof( backend::half_t ) ) );
#if defined(ENGINE_BACKEND_CUDA) && ENGINE_BACKEND_CUDA == 1
		if ( win_tiled_ ) engine::modules::MoE::alloc_tiled( arena, moe_scratch_, window_ * R, config_.top_k, local_experts, H, config_.moe_intermediate );
#endif
	}
	int sh_shape[2] = { RW, expert_shard_ ? config_.shared_intermediate / tp_ : config_.shared_intermediate };
	sh_gate_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, sh_shape, 2 );
	sh_up_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, sh_shape, 2 );
	sh_inter_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, sh_shape, 2 );
	int shw_shape[2] = { RW, H };
	sh_out_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shw_shape, 2 );
	sh_gate_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, h_shape, 1 );
	int qkv_shape[2] = { RW, lin_channels_ };
	qkv_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qkv_shape, 2 );
	conv_out_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qkv_shape, 2 );
	{
		const size_t chunk_bytes = engine::modules::GDN::recurrent_step_chunked_scratch_bytes( R, lin_k_heads_, lin_v_heads_ );
		if ( chunk_bytes > 0 ) gdn_chunk_scratch_ = engine::core::arena_alloc( arena, chunk_bytes );
	}
	if ( runtime::options().gdn_rows_fused && engine::modules::GDN::rows_fused_supported( config_.hidden_size, config_.linear_head_dim ) ) {
		const size_t bytes = static_cast<size_t>( lin_v_heads_ + lin_k_heads_ ) * sizeof( int );
		gdn_counters_ = static_cast<int*>( engine::core::arena_alloc( arena, bytes ) );
		backend::memset_sync( gdn_counters_, 0, bytes );
	}
	int z_shape[2] = { RW, lin_v_heads_ * config_.linear_head_dim };
	z_buf_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, z_shape, 2 );
	gdn_out_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, z_shape, 2 );
	int gp_shape[1] = { RW * lin_v_heads_ };
	gdn_gate_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, gp_shape, 1 );
	gdn_beta_ = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, gp_shape, 1 );
#if ENGINE_BACKEND_CUDA
	engine::modules::trellis_get_workspace( rank_, 16 * 1024 * 1024 );
	engine::modules::trellis_get_locks( rank_ );
#endif

	metadata_.model_name = "qwen4_exp";
	metadata_.hidden_size = config_.hidden_size;
	metadata_.vocab_size = config_.vocab_size;
	metadata_.num_layers = config_.num_layers;
	metadata_.num_heads = config_.num_q_heads;
	metadata_.num_kv_heads = config_.num_kv_heads;
	metadata_.head_dim = config_.head_dim;
	metadata_.max_seq_len = config_.max_seq;
	metadata_.tp_size = tp_;
	metadata_.max_slots = config_.max_slots;
	metadata_.max_rows = pod::MAX_ROWS;
	metadata_.eos_ids[0] = 248044;
	metadata_.eos_ids[1] = 248046;
	if ( runtime::options().mem_log && rank_ <= 1 ) {
		LOG_INFO( "[mem] rank %d: buffers, caches and workspaces %.2f GiB (KV and QSA pools, states, activations, scratch)\n", rank_, ( arena.offset_bytes - mem_start ) / 1073741824.0 );
	}
	return true;
}

bool Qwen4ExpPipeline::load_weights( const char* model_dir, backend::stream_t stream ) {
	const size_t mem_weights_start = arena_->offset_bytes;
	size_t wb_experts = 0, wb_shared = 0;   // [mem] weights breakdown (mem_log)
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir ) ) {
		LOG_ERROR( "[loader] FAILED to open model directory %s\n", model_dir );
		return false;
	}
	if ( !nv_model_ && modelopt_checkpoint( model_dir ) ) {
		LOG_ERROR( "[RANK %d] %s is an NVFP4 checkpoint, but set_model_dir() was not called before init(): its expert scratch is missing\n", rank_, model_dir );
		return false;
	}
	// The NVFP4 routed experts: another checkpoint's (nvfp4_experts), or the model directory's own when it is the NVFP4 checkpoint
	std::unique_ptr<engine::loader::SafeTensorsRepo> nv_repo;
	const std::string nv_dir = !runtime::options().nvfp4_experts.empty() ? runtime::options().nvfp4_experts : nv_model_ ? std::string( model_dir ) : std::string();
	if ( !nv_dir.empty() ) {
		nv_repo = std::make_unique<engine::loader::SafeTensorsRepo>();
		if ( !nv_repo->open( nv_dir.c_str() ) ) {
			LOG_ERROR( "[loader] FAILED to open the NVFP4 expert directory %s\n", nv_dir.c_str() );
			return false;
		}
		if ( nv_model_ && runtime::options().nvfp4_experts.empty() ) LOG_INFO( "[RANK %d] NVFP4 checkpoint: routed experts NVFP4, the BF16 tensors as FP16\n", rank_ );
		else LOG_INFO( "[RANK %d] routed experts from the NVFP4 checkpoint %s\n", rank_, nv_dir.c_str() );
	}
	// mtp_head_dir: a checkpoint that holds only the MTP head (the routed experts of the main layers stay the model's own)
	std::unique_ptr<engine::loader::SafeTensorsRepo> head_repo;
	if ( const std::string& head_dir = runtime::options().mtp_head_dir; !head_dir.empty() && runtime::options().speculator == "mtp" ) {
		head_repo = std::make_unique<engine::loader::SafeTensorsRepo>();
		if ( !head_repo->open( head_dir.c_str() ) ) {
			LOG_ERROR( "[loader] FAILED to open the MTP head directory %s\n", head_dir.c_str() );
			return false;
		}
		LOG_INFO( "[RANK %d] MTP head from the NVFP4 checkpoint %s\n", rank_, head_dir.c_str() );
	}
	std::unique_ptr<engine::loader::SafeTensorsRepo> ov_repo;
	if ( const std::string& ov_dir = runtime::options().nvfp4_dense_dir; !ov_dir.empty() ) {
		ov_repo = std::make_unique<engine::loader::SafeTensorsRepo>();
		if ( !ov_repo->open( ov_dir.c_str() ) ) {
			LOG_ERROR( "[loader] FAILED to open the calibrated NVFP4 directory %s\n", ov_dir.c_str() );
			return false;
		}
	}
	backend::set_device( rank_ );
	const int H = config_.hidden_size;
	const int tp = tp_;
	int missing = 0;
	char nm[256];
	if ( !runtime::options().hessian_dir.empty() ) {
		// Calibration accumulators (sites per layer: see hessian()); the replicated sites live on rank 0, the o_proj / out_proj inputs on every rank
		hess_.assign( static_cast<size_t>( config_.num_layers + 2 ) * 5, HessianSite{} );   // + the MTP block (layer num_layers: the block's sites) and its two input projections (num_layers + 1: site 0 = fc_embedding input, 1 = fc_hidden input)
		auto site = [&]( int layer, int idx, int k ) {
			HessianSite& hs = hess_[static_cast<size_t>( layer ) * 5 + idx];
			hs.k = k;
			hs.h = static_cast<float*>( engine::core::arena_alloc( *arena_, static_cast<size_t>( k ) * k * sizeof( float ), 128 ) );
			backend::memset_async( hs.h, 0, static_cast<size_t>( k ) * k * sizeof( float ), stream );
		};
		for ( int L = 0; L < config_.num_layers; ++L ) {
			if ( rank_ == 0 ) { site( L, 0, config_.hidden_size ); site( L, 1, config_.hidden_size ); site( L, 3, config_.shared_intermediate ); }
			site( L, 2, config_.is_full_attention( L ) ? q_heads_ * config_.head_dim : lin_v_heads_ * 128 );
		}
		if ( rank_ == 0 ) site( 0, 4, config_.hidden_size );
		if ( mtp_on_ ) {
			const int Lm = config_.num_layers;
			if ( rank_ == 0 ) { site( Lm, 0, H ); site( Lm, 1, H ); site( Lm, 3, config_.shared_intermediate ); site( Lm + 1, 0, H ); site( Lm + 1, 1, H ); }
			site( Lm, 2, q_heads_ * config_.head_dim );
		}
		backend::stream_sync( stream );
	}

	// The MTP head comes from the NVFP4 checkpoint when mtp_nvfp4 is set or the model directory is that checkpoint: its dense tensors are BF16
	// there and its experts FP8 with block scales. The experts are quantized to NVFP4; the dense tensors too when the head comes from another
	// checkpoint, and as nvfp4_dense says for the trunk when the whole model is the NVFP4 checkpoint (FP16 by default)
	const bool mtp_nv = mtp_on_ && ( runtime::options().mtp_nvfp4 || head_repo || nv_model_ );
	const bool mtp_dense_nv = mtp_nv && ( !nv_model_ || runtime::options().nvfp4_dense == "all" );   // the head's input projections
	if ( mtp_nv && !nv_repo && !head_repo ) {
		LOG_ERROR( "[RANK %d] mtp_nvfp4 needs nvfp4_experts (the checkpoint that holds the head)\n", rank_ );
		return false;
	}
	engine::loader::SafeTensorsRepo* src = &repo;   // where dense tensors are read from: the model directory, or the NVFP4 checkpoint for the MTP head
	auto dense = [&]( const char* name ) {
		const pod::TensorView t = src->load( name, *arena_, stream, pod::DType::FP16 );
		if ( !t.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, name ); ++missing; }
		return t;
	};
	auto dense_slice = [&]( const char* name ) {
		const pod::TensorView t = src->load_slice( name, *arena_, 0, rank_, tp, stream, pod::DType::FP16 );
		if ( !t.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, name ); ++missing; }
		return t;
	};
	auto check = [&]( const pod::LinearWeight& w, const char* name ) {
		if ( !w.is_valid() ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, name ); ++missing; }
		return w;
	};
	auto load_gr = [&]( const char* prefix_in, bool inject ) {
		Qwen4ExpGatedResidual g;
		char prefix[200], n2[256];
		std::snprintf( prefix, sizeof( prefix ), "%s", prefix_in );   // callers pass nm itself
		std::snprintf( n2, sizeof( n2 ), "%s.hc_norm.weight", prefix ); g.norm = dense( n2 );
		std::snprintf( n2, sizeof( n2 ), "%s.input_mix_weight_up.weight", prefix ); g.up = dense( n2 );
		// down and inject are read in place by the decode kernels and, as one [down; inject; zero pad] matrix ([rank (+ hc, padded to 8), flat]
		// row-major = an [n, k] matrix tagged [k, n]), by the tensor-core path: loaded once, straight into that matrix
		const int flat = config_.hc_mult * config_.hidden_size, rank = config_.hc_rank;
		const int n_cat = inject ? rank + 8 : rank;
		const size_t row_bytes = static_cast<size_t>( flat ) * sizeof( backend::half_t );
		auto* cat = static_cast<char*>( engine::core::arena_alloc( *arena_, static_cast<size_t>( n_cat ) * row_bytes, 256 ) );
		pod::MemoryArena in_cat{ cat, static_cast<size_t>( n_cat ) * row_bytes, 0, false };
		std::snprintf( n2, sizeof( n2 ), "%s.input_mix_weight_down.weight", prefix );
		g.down = src->load( n2, in_cat, stream, pod::DType::FP16 );
		if ( !g.down.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, n2 ); ++missing; }
		if ( inject ) {
			std::snprintf( n2, sizeof( n2 ), "%s.block_inject_weight.weight", prefix );
			g.inject = src->load( n2, in_cat, stream, pod::DType::FP16 );
			if ( !g.inject.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, n2 ); ++missing; }
			ENGINE_ASSERT( !g.inject.data || g.inject.data == cat + static_cast<size_t>( rank ) * row_bytes, "Qwen4ExpPipeline: the inject rows do not follow the down rows" );
			backend::memset_async( cat + static_cast<size_t>( rank + config_.hc_mult ) * row_bytes, 0, static_cast<size_t>( 8 - config_.hc_mult ) * row_bytes, stream );
		}
		if ( g.down.data && g.up.data ) {
			g.down_lw = pod::LinearWeight::make_fp16( pod::make_tensor_2d( cat, pod::DType::FP16, flat, n_cat ) );
			g.up_lw = pod::LinearWeight::make_fp16( pod::make_tensor_2d( g.up.data, pod::DType::FP16, rank, flat ) );
		}
		return g;
	};
	// Column-parallel (output split) and row-parallel (input split) trellis projections
	auto load_col = [&]( const char* name, int bits ) { return check( repo.load_linear_slice( name, *arena_, bits, 1, rank_, tp, stream ), name ); };
	auto load_row = [&]( const char* name, int bits ) { return check( repo.load_linear_slice( name, *arena_, bits, 0, rank_, tp, stream ), name ); };
	// Dense groups quantized to NVFP4 at load from the BF16 tensors of the NVFP4 checkpoint (nvfp4_dense); otherwise the trellis tensors
	const std::string& nv_groups = runtime::options().nvfp4_dense;
	bool in_mtp = false;   // the MTP head keeps its own tensors: EXL3, or (mtp_nvfp4) quantized from the NVFP4 checkpoint's FP8 / BF16 ones
	// A group is on when named in the list, or "all"; `shared` also covers its parts shared_gate / shared_up / shared_down
	auto nv_listed = [&]( const std::string& g ) { return ( "," + nv_groups + "," ).find( "," + g + "," ) != std::string::npos; };
	auto nv_on = [&]( const char* group ) {
		if ( !nv_repo ) return false;
		if ( in_mtp && !nv_model_ ) return mtp_nv && std::strcmp( group, "head" ) != 0;   // another checkpoint's head: every projection
		if ( nv_groups.empty() ) return false;
		const std::string g = group;
		return nv_groups == "all" || nv_listed( g ) || ( g.rfind( "shared_", 0 ) == 0 && nv_listed( "shared" ) );
	};
	int nv_calibrated = 0, nv_rtn = 0;
	auto nv_slice = [&]( const char* name, bool split_n, int rank, int parts, int pad_n ) -> pod::LinearWeight {
		const std::string key = std::string( name ) + ".weight_scale_2";
		if ( ov_repo && ov_repo->find( key.c_str() ) ) {
			++nv_calibrated;
			return check( ov_repo->load_nvfp4_slice( name, *arena_, split_n, rank, parts, stream, pad_n ), name );
		}
		++nv_rtn;
		return check( nv_repo->quantize_nvfp4_slice( name, *arena_, split_n, rank, parts, pad_n, stream ), name );
	};
	auto load_col_g = [&]( const char* group, const char* name, int bits ) {
		return nv_on( group ) ? nv_slice( name, true, rank_, tp, 0 ) : load_col( name, bits );
	};
	auto load_row_g = [&]( const char* group, const char* name, int bits ) {
		return nv_on( group ) ? nv_slice( name, false, rank_, tp, 0 ) : load_row( name, bits );
	};
	auto load_full_g = [&]( const char* group, const char* name, int bits ) {
		return nv_on( group ) ? nv_slice( name, true, 0, 1, 0 ) : check( repo.load_linear( name, *arena_, bits, stream ), name );
	};

	const char* P = "model.language_model";
	std::snprintf( nm, sizeof( nm ), "%s.embed_tokens.weight", P );
	if ( runtime::options().embed_host ) embed_table_ = repo.shared_host_bf16( nm, stream );
	if ( !embed_table_.data ) embed_table_ = repo.load( nm, *arena_, stream, pod::DType::BF16 );
	if ( !embed_table_.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, nm ); ++missing; }
	std::snprintf( nm, sizeof( nm ), "%s.hyper_connection_mixer", P );
	final_mixer_ = load_gr( nm, false );
	if ( nv_on( "head" ) ) {
		const int cnt = lm_shard_real_cols_, beg = rank_ * cnt;
		const std::string key = "lm_head.weight_scale_2";
		const bool cal = ov_repo && ov_repo->find( key.c_str() );
		++( cal ? nv_calibrated : nv_rtn );
		lm_head_ = cal ? check( ov_repo->load_nvfp4( "lm_head", *arena_, &beg, &cnt, 1, 0, config_.hidden_size, stream, lm_shard_cols_ ), "lm_head" )
			: check( nv_repo->quantize_nvfp4( "lm_head", *arena_, &beg, &cnt, 1, 0, config_.hidden_size, lm_shard_cols_, stream ), "lm_head" );
	}
	else lm_head_ = check( repo.load_linear_slice_padded( "lm_head", *arena_, 6, rank_, tp, lm_shard_cols_ - lm_shard_real_cols_, stream ), "lm_head" );

	// GDN projections: q / k / v row groups of 128 / 128 / 384 blocks of 16, every rank takes its share of each
	const int GQK = config_.gdn_qk(), GV = config_.gdn_v();
	const int QKV_BLOCKS[3] = { GQK / 16, GQK / 16, GV / 16 };
	const int qkv_rank_blocks[3] = { GQK / 16 / tp, GQK / 16 / tp, GV / 16 / tp };
	const int CONV_CHANNELS[3] = { GQK, GQK, GV };
	const int conv_rank_channels[3] = { GQK / tp, GQK / tp, GV / tp };

	{
		char pre[160];
		std::snprintf( pre, sizeof( pre ), "%s.layers.%d.ple", P, config_.ple_layer );
		std::snprintf( nm, sizeof( nm ), "%s.key_proj", pre ); ple_.key_proj = check( repo.load_linear( nm, *arena_, 16, stream ), nm );
		std::snprintf( nm, sizeof( nm ), "%s.value_proj", pre ); ple_.value_proj = check( repo.load_linear( nm, *arena_, 16, stream ), nm );
		std::snprintf( nm, sizeof( nm ), "%s.norm_key.weight", pre ); ple_.norm_key = dense( nm );
		std::snprintf( nm, sizeof( nm ), "%s.norm_query.weight", pre ); ple_.norm_query = dense( nm );
		std::snprintf( nm, sizeof( nm ), "%s.norm_conv.weight", pre ); ple_.norm_conv = dense( nm );
		std::snprintf( nm, sizeof( nm ), "%s.conv1d.weight", pre ); ple_.conv_w = dense( nm );
		static std::once_flag once;
		static bool table_ok = true;
		std::call_once( once, [&]() {
			// The conversion's own file (trellis rows), or, for the normal NVFP4 checkpoint used as the model directory, its FP8 rows
			const std::string file = std::string( model_dir ) + "/ngram_embedding.safetensors";
			if ( ::access( file.c_str(), R_OK ) == 0 ) table_ok = ngram_table().open( file );
			else {
				// The rows stay mapped for the life of the process, like the trellis file: a repo of their own that is never closed. A GGUF
				// conversion holds the table as one tensor of block-quantized rows, the NVFP4 checkpoint as FP8 shards
				static engine::loader::SafeTensorsRepo table_repo;
				const std::string ple = std::string( P ) + ".layers." + std::to_string( config_.ple_layer ) + ".ple";
				table_ok = table_repo.open( model_dir ) &&
					( table_repo.find( ( ple + ".ngram_table" ).c_str() ) ? ngram_table().open_gguf( table_repo, ple + ".ngram_table" ) : ngram_table().open_fp8( table_repo, ple + ".ple_embedding" ) );
			}
			if ( table_ok && runtime::options().ngram_resident ) {
				std::function<bool( const void*, size_t )> pin;
#if ENGINE_BACKEND_CUDA
				// An FP8 table of at most a quarter of the host's memory (Qwen4-35B-A3B's 20.5 GB) is pinned, and the devices gather its rows
				const auto& t = ngram_table();
				size_t bytes = 0;
				for ( size_t s = 0; s < t.fp8_shards().size(); ++s ) bytes += static_cast<size_t>( t.rows_per_shard() ) * t.row_dim();
				const size_t host = static_cast<size_t>( sysconf( _SC_PHYS_PAGES ) ) * static_cast<size_t>( sysconf( _SC_PAGESIZE ) );
				if ( t.fp8() && bytes > 0 && bytes <= host / 4 ) pin = []( const void* p, size_t n ) {
					backend::set_device( 0 );
					return backend::host_register_readonly( p, n );
				};
#endif
				ngram_table().make_resident( std::move( pin ) );
			}
		} );
		if ( !table_ok ) { LOG_ERROR( "[RANK %d] the n-gram table failed to open\n", rank_ ); ++missing; }
#if ENGINE_BACKEND_CUDA
		// This rank's copy of the device gather's parameters (an FP8 table whose rows are word-aligned, ngram up to 8)
		const auto& t = ngram_table();
		bool aligned = true;
		for ( const uint8_t* s : t.fp8_shards() ) aligned = aligned && ( reinterpret_cast<uintptr_t>( s ) & 3 ) == 0;
		if ( table_ok && runtime::options().ngram_resident && t.fp8() && aligned && t.row_dim() % 4 == 0 && t.ngram_size() <= 8 && d_hist_ != nullptr ) {
			const int heads = t.num_heads(), ng = t.ngram_size(), nshards = static_cast<int>( t.fp8_shards().size() );
			auto upload = [&]( const void* src, size_t n ) {
				void* d = engine::core::arena_alloc( *arena_, n );
				backend::memcpy_sync( d, src, n, backend::Copy::H2D );
				return d;
			};
			std::vector<float> lut( 256 );
			for ( int b = 0; b < 256; ++b ) lut[b] = quant::e4m3_to_float( static_cast<unsigned>( b ) );
			ple_gt_.shards = static_cast<const uint8_t* const*>( upload( t.fp8_shards().data(), nshards * sizeof( const uint8_t* ) ) );
			ple_gt_.mult = static_cast<const long long*>( upload( t.multipliers().data(), ng * sizeof( long long ) ) );
			ple_gt_.sizes = static_cast<const long long*>( upload( t.head_sizes().data(), heads * sizeof( long long ) ) );
			ple_gt_.offsets = static_cast<const long long*>( upload( t.head_offsets().data(), heads * sizeof( long long ) ) );
			ple_gt_.lut = static_cast<const float*>( upload( lut.data(), lut.size() * sizeof( float ) ) );
			ple_gt_.rows_per_shard = t.rows_per_shard();
			ple_gt_.ngram = ng;
			ple_gt_.heads_per_ngram = t.heads_per_ngram();
			ple_gt_.heads = heads;
			ple_gt_.row_dim = t.row_dim();
			ple_gt_.eos = kPleEos;
			ple_gt_.scale = t.fp8_scale();
			ple_gt_ok_ = heads * t.row_dim() == config_.ple_embed_dim && heads <= 32;
		}
#endif
	}
	// One decoder block (a trunk layer or the MTP head's): gated residual sites, attention or GDN, MoE
	auto load_block = [&]( Qwen4ExpLayerWeights& lw, const char* pre ) {
		std::snprintf( nm, sizeof( nm ), "%s.attn_hyper_connection", pre ); lw.attn_hc = load_gr( nm, true );
		std::snprintf( nm, sizeof( nm ), "%s.mlp_hyper_connection", pre ); lw.mlp_hc = load_gr( nm, true );

		if ( lw.is_full_attention ) {
			const int kv_slices = tp >= 2 ? 2 : 1, kv_slice = tp >= 2 ? rank_ / ( tp / 2 ) : 0;
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.q_proj", pre ); lw.q_proj = load_col_g( "attn", nm, 8 );
			// 2 KV heads: ranks 2j and 2j + 1 (tp 4) or rank j (tp 2) take head j (256 of the 512 columns), a single rank takes both
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.k_proj", pre );
			lw.k_proj = nv_on( "attn" ) ? nv_slice( nm, true, kv_slice, kv_slices, 0 ) : check( repo.load_linear_slice( nm, *arena_, 8, 1, kv_slice, kv_slices, stream ), nm );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.v_proj", pre );
			lw.v_proj = nv_on( "attn" ) ? nv_slice( nm, true, kv_slice, kv_slices, 0 ) : check( repo.load_linear_slice( nm, *arena_, 8, 1, kv_slice, kv_slices, stream ), nm );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.o_proj", pre ); lw.o_proj = load_row_g( "attn", nm, 8 );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.q_norm.weight", pre ); lw.q_norm = dense( nm );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.k_norm.weight", pre ); lw.k_norm = dense( nm );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.indexer.index_qk_proj", pre );
			lw.idx_qk_proj = load_full_g( "idx", nm, 8 );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.indexer.q_layernorm.weight", pre ); lw.idx_q_norm = dense( nm );
			std::snprintf( nm, sizeof( nm ), "%s.self_attn.indexer.k_layernorm.weight", pre ); lw.idx_k_norm = dense( nm );
		}
		else {
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.in_proj_qkv", pre );
			if ( nv_on( "gdn" ) ) {
				// q / k / v row groups (2048 / 2048 / 6144 on Flash-Next), every rank takes its share of each
				const int rows[3] = { GQK / tp, GQK / tp, GV / tp }, begin[3] = { rank_ * rows[0], GQK + rank_ * rows[1], 2 * GQK + rank_ * rows[2] };
				const std::string key = std::string( nm ) + ".weight_scale_2";
				const bool cal = ov_repo && ov_repo->find( key.c_str() );
				++( cal ? nv_calibrated : nv_rtn );
				lw.in_proj_qkv = cal ? check( ov_repo->load_nvfp4( nm, *arena_, begin, rows, 3, 0, config_.hidden_size, stream ), nm )
					: check( nv_repo->quantize_nvfp4( nm, *arena_, begin, rows, 3, 0, config_.hidden_size, 0, stream ), nm );
			}
			else lw.in_proj_qkv = check( repo.load_grouped_trellis_slice( nm, *arena_, QKV_BLOCKS, qkv_rank_blocks, 3, rank_, stream ), nm );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.in_proj_z", pre ); lw.in_proj_z = load_col_g( "gdn", nm, 8 );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.out_proj", pre ); lw.out_proj = load_row_g( "gdn", nm, 8 );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.conv1d.weight", pre );
			lw.conv1d_w = repo.load_grouped_slice( nm, *arena_, CONV_CHANNELS, conv_rank_channels, 3, rank_, 0, stream );
			if ( !lw.conv1d_w.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, nm ); ++missing; }
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.A_log", pre ); lw.A_log = dense_slice( nm );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.dt_bias", pre ); lw.dt_bias = dense_slice( nm );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.in_proj_a.weight", pre ); lw.in_proj_a = dense_slice( nm );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.in_proj_b.weight", pre ); lw.in_proj_b = dense_slice( nm );
			std::snprintf( nm, sizeof( nm ), "%s.linear_attn.norm.weight", pre ); lw.linear_norm = dense( nm );
		}

		// MoE: replicated router, 128 whole experts per rank, shared expert (replicated, run on one rank) and its gate
		std::snprintf( nm, sizeof( nm ), "%s.mlp.gate.weight", pre );
		lw.router = load_router_transposed( *src, nm, *arena_, runtime::options().router_dump.empty() ? nullptr : &lw.router_rows );
		if ( !lw.router.data ) { LOG_ERROR( "[RANK %d] MISSING %s\n", rank_, nm ); ++missing; }
		auto& mw = lw.experts;
		// An NVFP4 checkpoint's MTP block holds per-expert FP8 experts (Flash-Next), quantized to NVFP4 at load, or the stacked BF16 ones left
		// unquantized (Qwen4-35B-A3B), which run as dense FP16 like the original's
		std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.gate_up_proj", pre );
		const bool mtp_stacked = in_mtp && mtp_nv && nv_model_ && repo.find( nm ) != nullptr;
		const bool nv_experts = nv_repo && ( !in_mtp || ( mtp_nv && !mtp_stacked ) );
		// GGUF conversions hold the experts as block-quantized weights (the stacked tensors, read expert by expert)
		std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.0.gate_proj.weight", pre );
		const pod::SafeTensorMeta* em = nv_experts ? nullptr : repo.find( nm );
		const bool gguf_experts = em != nullptr && em->dtype == pod::DType::GGUF;
		// A Hugging Face checkpoint's own experts (Qwen4-35B-A3B): the stacked gate_up_proj [E, 2 I, H] and down_proj [E, H, I] in BF16, run as dense FP16
		std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.gate_up_proj", pre );
		const bool fused_experts = !nv_experts && !gguf_experts && repo.find( nm ) != nullptr;
		mw.type = nv_experts ? pod::QuantType::NVFP4 : gguf_experts ? pod::QuantType::GGUF : fused_experts ? pod::QuantType::FP16 : pod::QuantType::TRELLIS;
		if ( gguf_experts && moe_scratch_.gguf_ws == nullptr ) {
			moe_scratch_.gguf_ws = engine::core::arena_alloc( *arena_, engine::modules::MoEGguf::scratch_bytes( config_.top_k, H, config_.moe_intermediate ), 256 );
		}
		const bool shard = expert_shard_ && nv_experts && !in_mtp;   // a 1 / tp slice of every expert
		const int per_rank = shard ? config_.num_experts : config_.num_experts / tp;
		ENGINE_ASSERT( per_rank <= MOE_MAX_EXPERTS, "Qwen4ExpPipeline: experts per rank exceed MOE_MAX_EXPERTS" );
		mw.num_local_experts = per_rank;
		mw.sliced = shard;
		mw.num_experts = config_.num_experts;
		mw.host_experts = engine::modules::ExpertTier::resident_fraction() < 1.0;
		mw.top_k = config_.top_k;
		// Tiered experts (expert_cache < 1): the codes of resident experts go to device slots, the rest to pinned host memory; the scales
		// (NVFP4) and sign vectors (trellis) stay on the device
		const size_t wb_experts_start = arena_->offset_bytes;   // [mem]: the tier slots count as experts
		const double tier_fraction = engine::modules::ExpertTier::resident_fraction();
		ENGINE_ASSERT( tier_fraction > 0.0, "Qwen4Exp: expert_cache=auto is for GLM; give the resident fraction" );
		int tier_layer = -1;
		if ( tier_fraction < 1.0 && !in_mtp ) {
			if ( tier_layers_ == 0 ) {
				// one expert's gate / up / down code bytes, layer by layer (a GGUF conversion's block types differ between layers)
				std::vector<std::array<size_t, 3>> bytes( config_.num_layers );
				const char* kinds[3] = { "gate_proj", "up_proj", "down_proj" };
				for ( int L = 0; L < config_.num_layers; ++L ) {
					for ( int p = 0; p < 3; ++p ) {
						if ( nv_experts ) bytes[L][p] = static_cast<size_t>( config_.hidden_size ) * config_.moe_intermediate / 2;
						else {
							std::snprintf( nm, sizeof( nm ), "%s.layers.%d.mlp.experts.%d.%s", P, L, rank_ * per_rank, kinds[p] );
							bytes[L][p] = repo.trellis_bytes( nm );
							if ( bytes[L][p] == 0 && runtime::options().expert_synth >= 2 ) bytes[L][p] = repo.synth_trellis_bytes( nm );
							ENGINE_ASSERT( bytes[L][p] > 0, "Qwen4ExpPipeline: expert codes not found for the tier" );
						}
					}
				}
				tier_.start( per_rank, tier_fraction, bytes[0].data(), rank_, tp_, config_.num_layers, false, host_arena_, &bytes );
			}
			tier_.add_layer( &mw, *arena_, host_arena_, tier_.initial_set( tier_layers_ ) );
			tier_layer = tier_layers_++;
		}
		pod::TensorView fused_gu, fused_down;
		if ( fused_experts ) {
			ENGINE_ASSERT( tier_layer < 0 && tier_fraction >= 1.0, "Qwen4ExpPipeline: dense FP16 experts are not tiered" );
			if ( moe_scratch_.fp16_ws == nullptr ) moe_scratch_.fp16_ws = engine::core::arena_alloc( *arena_, engine::modules::FP16MoE::scratch_bytes( config_.top_k, H, config_.moe_intermediate ), 256 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.gate_up_proj", pre );
			fused_gu = repo.load_expert_stack_fp16( nm, *arena_, rank_ * per_rank, per_rank, stream );
			ENGINE_ASSERT( fused_gu.data != nullptr, "Qwen4ExpPipeline: the stacked gate_up_proj did not load (3-D BF16 / FP16 expected, or the arena is full)" );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.down_proj", pre );
			fused_down = repo.load_expert_stack_fp16( nm, *arena_, rank_ * per_rank, per_rank, stream );
			ENGINE_ASSERT( fused_down.data != nullptr, "Qwen4ExpPipeline: the stacked down_proj did not load (3-D BF16 / FP16 expected, or the arena is full)" );
		}
		// resident GGUF experts: one stack per part (expert-indexed kernels address them by stride)
		ExpertStacks stacks;
		const bool stacked = tier_layer < 0 && gguf_experts && runtime::options().expert_synth < 2 && alloc_expert_stacks( repo, *arena_, pre, rank_ * per_rank, per_rank, stacks );
		for ( int e = 0; e < per_rank; ++e ) {
			const int gid = shard ? e : rank_ * per_rank + e;
			if ( fused_experts ) {
				// gate_up_proj rows: the gate's I rows, then the up's (chunk( 2 ) of the fused projection); each [n, k] as the dense FP16 form (tagged k, n)
				const size_t I = config_.moe_intermediate;
				backend::half_t* gu = fused_gu.ptr<backend::half_t>() + static_cast<size_t>( e ) * 2 * I * H;
				backend::half_t* dn = fused_down.ptr<backend::half_t>() + static_cast<size_t>( e ) * H * I;
				mw.gate[e] = pod::LinearWeight::make_fp16( pod::make_tensor_2d( gu, pod::DType::FP16, H, static_cast<int>( I ) ) );
				mw.up[e] = pod::LinearWeight::make_fp16( pod::make_tensor_2d( gu + I * H, pod::DType::FP16, H, static_cast<int>( I ) ) );
				mw.down[e] = pod::LinearWeight::make_fp16( pod::make_tensor_2d( dn, pod::DType::FP16, static_cast<int>( I ), H ) );
				continue;
			}
			pod::MemoryArena ca[3];
			if ( tier_layer >= 0 ) for ( int p = 0; p < 3; ++p ) tier_.code_arena( tier_layer, e, p, ca[p] );
			else if ( stacked ) for ( int p = 0; p < 3; ++p ) ca[p] = stacks.slot( e, p );
			const bool own = tier_layer >= 0 || stacked;
			pod::MemoryArena* cp[3] = { own ? &ca[0] : nullptr, own ? &ca[1] : nullptr, own ? &ca[2] : nullptr };
			if ( runtime::options().expert_synth >= 2 && !nv_experts && tier_layer >= 0 ) {
				// Timing only: experts that are not in the checkpoint. The resident ones are generated, a cold one is a copy of a resident one
				if ( e >= tier_.resident ) {
					mw.gate[e] = mw.gate[e % tier_.resident];
					mw.up[e] = mw.up[e % tier_.resident];
					mw.down[e] = mw.down[e % tier_.resident];
					continue;
				}
				static const char* const kinds[3] = { "gate_proj", "up_proj", "down_proj" };
				pod::LinearWeight* dst[3] = { &mw.gate[e], &mw.up[e], &mw.down[e] };
				for ( int p = 0; p < 3; ++p ) {
					std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.%s", pre, gid, kinds[p] );
					*dst[p] = repo.synth_linear( nm, *arena_, stream, cp[p] );
					ENGINE_ASSERT( dst[p]->w0.data != nullptr, "Qwen4ExpPipeline: no entry for a generated expert in quantization_config.json" );
				}
				continue;
			}
			if ( nv_experts && in_mtp ) {
				// The head's experts are FP8 with 128 x 128 block scales: dequantized and quantized to NVFP4 (round to nearest) here
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.gate_proj", pre, gid ); mw.gate[e] = check( nv_repo->quantize_nvfp4_slice( nm, *arena_, true, 0, 1, 0, stream ), nm );
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.up_proj", pre, gid ); mw.up[e] = check( nv_repo->quantize_nvfp4_slice( nm, *arena_, true, 0, 1, 0, stream ), nm );
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.down_proj", pre, gid ); mw.down[e] = check( nv_repo->quantize_nvfp4_slice( nm, *arena_, true, 0, 1, 0, stream ), nm );
				continue;
			}
			if ( nv_experts ) {
				// modelopt NVFP4 experts: [N, K/2] codes, E4M3 block scales, one FP32 global scale per matrix; sliced: this rank's rows of gate / up and
				// the matching K columns of down
				const int part = shard ? rank_ : 0, parts = shard ? tp : 1;
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.gate_proj", pre, gid ); mw.gate[e] = check( nv_repo->load_nvfp4_slice( nm, *arena_, true, part, parts, stream, 0, cp[0] ), nm );
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.up_proj", pre, gid ); mw.up[e] = check( nv_repo->load_nvfp4_slice( nm, *arena_, true, part, parts, stream, 0, cp[1] ), nm );
				std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.down_proj", pre, gid ); mw.down[e] = check( nv_repo->load_nvfp4_slice( nm, *arena_, !shard, part, parts, stream, 0, cp[2] ), nm );
				continue;
			}
			std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.gate_proj", pre, gid ); mw.gate[e] = check( repo.load_linear( nm, *arena_, 4, stream, cp[0] ), nm );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.up_proj", pre, gid ); mw.up[e] = check( repo.load_linear( nm, *arena_, 4, stream, cp[1] ), nm );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.experts.%d.down_proj", pre, gid ); mw.down[e] = check( repo.load_linear( nm, *arena_, 4, stream, cp[2] ), nm );
		}
		engine::modules::MoE::init_device_ptrs( mw, *arena_, stream );
		wb_experts += arena_->offset_bytes - wb_experts_start;
		mw.heat = static_cast<uint32_t*>( engine::core::arena_alloc( *arena_, static_cast<size_t>( per_rank ) * sizeof( uint32_t ), 128 ) );
		backend::memset_async( mw.heat, 0, static_cast<size_t>( per_rank ) * sizeof( uint32_t ), stream );
		// The shared expert runs on rank 0 only (moe_forward), so only rank 0 holds it; routed with the experts at decode rows (moe_shared_routed,
		// NVFP4 experts and shared expert, resident) every rank does, the owner chosen per call. Sliced experts: every rank its slice of the shared
		// expert too, a route of every rank at decode rows
		const size_t wb_shared_start = arena_->offset_bytes;
		const bool sh_routed = ( runtime::options().moe_shared_routed || shard ) && tp > 1 && nv_experts && tier_layer < 0 && nv_on( "shared_gate" ) &&
			nv_on( "shared_up" ) && nv_on( "shared_down" ) && config_.shared_intermediate == config_.moe_intermediate;
		ENGINE_ASSERT( !shard || sh_routed, "Qwen4ExpPipeline: sliced experts need the shared expert in NVFP4" );
		if ( shard ) {
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.gate_proj", pre ); lw.shared_gate = nv_slice( nm, true, rank_, tp, 0 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.up_proj", pre ); lw.shared_up = nv_slice( nm, true, rank_, tp, 0 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.down_proj", pre ); lw.shared_down = nv_slice( nm, false, rank_, tp, 0 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert_gate.weight", pre ); lw.shared_expert_gate = dense( nm );
		}
		else if ( rank_ == 0 || sh_routed ) {
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.gate_proj", pre ); lw.shared_gate = load_full_g( "shared_gate", nm, 4 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.up_proj", pre ); lw.shared_up = load_full_g( "shared_up", nm, 4 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert.down_proj", pre ); lw.shared_down = load_full_g( "shared_down", nm, 4 );
			std::snprintf( nm, sizeof( nm ), "%s.mlp.shared_expert_gate.weight", pre ); lw.shared_expert_gate = dense( nm );
		}
		if ( sh_routed ) engine::modules::MoE::init_shared_ptrs( mw, lw.shared_gate, lw.shared_up, lw.shared_down, *arena_, stream );
		wb_shared += arena_->offset_bytes - wb_shared_start;
	};
	for ( int L = 0; L < config_.num_layers; ++L ) {
		char pre[160];
		std::snprintf( pre, sizeof( pre ), "%s.layers.%d", P, L );
		load_block( layers_[L], pre );
	}
	if ( mtp_on_ ) {
		// MTP head: one full-attention block with its own gated-residual sites and MoE, the input combine and its own mixer
		mtp_layer_.is_full_attention = true;
		in_mtp = true;
		if ( head_repo ) nv_repo = std::move( head_repo );   // from here on only the head reads the NVFP4 checkpoint (the experts of the main layers are loaded)
		if ( mtp_nv ) {
			src = nv_repo.get();
			LOG_INFO( "[RANK %d] MTP head from the NVFP4 checkpoint (FP8 experts quantized to NVFP4, or stacked BF16 ones as FP16; its BF16 dense tensors %s)\n",
				rank_, nv_model_ ? "as the trunk's: FP16 unless nvfp4_dense quantizes their group" : "quantized too" );
		}
		load_block( mtp_layer_, "mtp.layers.0" );
		mtp_pre_norm_hidden_ = dense( "mtp.pre_fc_norm_hidden.weight" );
		mtp_pre_norm_embedding_ = dense( "mtp.pre_fc_norm_embedding.weight" );
		mtp_fc_hidden_ = mtp_dense_nv ? check( nv_repo->quantize_nvfp4_slice( "mtp.fc_hidden", *arena_, true, 0, 1, 0, stream ), "mtp.fc_hidden" ) : check( repo.load_linear( "mtp.fc_hidden", *arena_, 4, stream ), "mtp.fc_hidden" );
		mtp_fc_embedding_ = mtp_dense_nv ? check( nv_repo->quantize_nvfp4_slice( "mtp.fc_embedding", *arena_, true, 0, 1, 0, stream ), "mtp.fc_embedding" ) : check( repo.load_linear( "mtp.fc_embedding", *arena_, 4, stream ), "mtp.fc_embedding" );
		mtp_mixer_ = load_gr( "mtp.hyper_connection_mixer", false );
	}
	(void) H;
	if ( stream ) backend::stream_sync( stream );
	repo.close();
	if ( nv_calibrated + nv_rtn > 0 ) LOG_INFO( "[RANK %d] NVFP4 dense tensors: %d calibrated, %d round-to-nearest\n", rank_, nv_calibrated, nv_rtn );
	if ( missing > 0 ) {
		LOG_ERROR( "[RANK %d] %d tensors missing\n", rank_, missing );
		return false;
	}
	tier_.stage_auto_off = !layers_.empty() && layers_[0].experts.type != pod::QuantType::NVFP4;   // trellis experts: the persistent kernel's tiles read each cold expert about once, staging does not pay
	if ( tier_.active() && runtime::options().cpu_experts > 0.0 ) cpu_ = engine::cpu_moe::attach_cpu_experts( tier_, rank_, rank_ * ( config_.num_experts / tp_ ), config_.hidden_size, 0.0f, *arena_, stream );
	tier_.stage_init( *arena_ );   // prefill staging scratch for the cold experts (turns itself off when the arena has no room)
	if ( runtime::options().mem_log && rank_ <= 1 ) {
		constexpr double kGiB = 1073741824.0;
		const size_t total = arena_->offset_bytes - mem_weights_start;
		LOG_INFO( "[mem] rank %d weights %.3f GiB: experts %.3f (codes, scales, tier slots), shared experts %.3f, attention, router, norms, hyper-connections, embeddings and the rest %.3f\n",
			rank_, total / kGiB, wb_experts / kGiB, wb_shared / kGiB, ( total - wb_experts - wb_shared ) / kGiB );
	}
	if ( loop_.on ) loop_upload( stream );
	// A prefill window hands the trellis experts all its rows at once: their scratch holds them (NVFP4 has its tiled buffers, GGUF and FP16 experts
	// run passes of a fixed size)
	if ( window_ > 1 && !layers_.empty() && layers_[0].experts.type == pod::QuantType::TRELLIS ) {
		const pod::MoEScratch loaded = moe_scratch_;   // keeps the workspaces the load attached (the MTP head's FP16, FP8, MXFP4 or GGUF experts)
		moe_scratch_ = engine::modules::MoE::alloc_scratch( *arena_, config_.num_experts / tp_, config_.top_k, config_.hidden_size, config_.moe_intermediate,
			pod::MAX_ROWS * window_, !runtime::options().mtp_head_dir.empty() );
		moe_scratch_.gguf_ws = loaded.gguf_ws;
		moe_scratch_.fp8_ws = loaded.fp8_ws;
		moe_scratch_.fp16_ws = loaded.fp16_ws;
		moe_scratch_.fp4_ws = loaded.fp4_ws;
	}
	// a dense trunk left in FP16 (no nvfp4_dense, an unquantized checkpoint's groups): exact_rows=auto keeps its 9-16-row projections on the GEMM
	for ( const auto& lw : layers_ )
		if ( !lw.is_full_attention && lw.in_proj_qkv.type == pod::QuantType::FP16 ) { engine::modules::LinearPlainGEMV::fp16_trunk = true; break; }
	weights_loaded_ = true;
	return true;
}

bool Qwen4ExpPipeline::load_vision( const char* model_dir, backend::stream_t stream ) {
	if ( rank_ != 0 || runtime::options().max_image_tokens <= 0 ) return false;
	backend::set_device( rank_ );
	return vision_.load( model_dir, *arena_, runtime::options().max_image_tokens * 4, stream );
}

bool Qwen4ExpPipeline::encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream ) {
	if ( rank_ != 0 || !vision_.loaded() ) return false;
	backend::set_device( rank_ );
	return vision_.encode( image, out, stream );
}

bool Qwen4ExpPipeline::inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream ) {
	ENGINE_ASSERT( dst_row >= 0 && rows >= 1 && dst_row + rows <= pod::MAX_ROWS, "Qwen4ExpPipeline::inject_embeddings: rows out of range" );
	backend::set_device( rank_ );
	const size_t row_bytes = static_cast<size_t>( config_.hidden_size ) * sizeof( backend::half_t );
	backend::memcpy_async( embed_rows_.ptr<char>() + static_cast<size_t>( dst_row ) * row_bytes, host_rows, static_cast<size_t>( rows ) * row_bytes, backend::Copy::H2D, stream );
	return true;
}

void Qwen4ExpPipeline::set_rows( int m ) {
	embed_rows_.shape[0] = m;
	mixed_.shape[0] = m;
	y_.shape[0] = m;
	streams_.shape[0] = m;
	qkv_buf_.shape[0] = m;
	z_buf_.shape[0] = m;
	gdn_out_.shape[0] = m;
	sh_gate_buf_.shape[0] = m;
	sh_up_buf_.shape[0] = m;
	sh_inter_buf_.shape[0] = m;
	sh_out_.shape[0] = m;
	ple_emb_.shape[0] = m;
	ple_key_.shape[0] = m;
	ple_value_.shape[0] = m;
	if ( logits_.data ) logits_.shape[0] = m;
	qsa_qk_.shape[0] = m;
	qsa_q_.shape[0] = m;
	q_gate_buf_.shape[0] = m;
	q_buf_.shape[0] = m;
	gate_attn_buf_.shape[0] = m;
	attn_out_.shape[0] = m;
	k_buf_.shape[0] = m;
	v_buf_.shape[0] = m;
}

void Qwen4ExpPipeline::embed_tokens( const int* token_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= pod::MAX_ROWS, "Qwen4ExpPipeline::embed_tokens: count out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( d_token_ids_, token_ids, count * sizeof( int ), backend::Copy::H2D, stream );
	host_tokens_.assign( token_ids, token_ids + count );
	set_rows( count );
	engine::modules::Embedding::forward( embed_table_, d_token_ids_, count, embed_rows_, stream );
}

bool Qwen4ExpPipeline::embeds_device_tokens() const {
	return ple_gt_ok_ && fwd_seq_ >= g_ple_device_from.load( std::memory_order_acquire );
}

void Qwen4ExpPipeline::embed_tokens_device( const int* d_tokens, int src_dev, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= pod::MAX_ROWS && embeds_device_tokens(), "Qwen4ExpPipeline::embed_tokens_device: count out of range, or the n-gram rows are looked up on the host" );
	backend::set_device( rank_ );
	backend::peer_copy_async( d_token_ids_, rank_, d_tokens, src_dev, count * sizeof( int ), stream );
	set_rows( count );
	engine::modules::Embedding::forward( embed_table_, d_token_ids_, count, embed_rows_, stream );
}

bool Qwen4ExpPipeline::ple_device() {
	const long long k = fwd_seq_++;
	if ( !ple_gt_ok_ ) return false;
	// The first rank to see the table pinned moves every rank to the device from the next forward: the ranks run a forward together, so all of
	// them have seen the switch before any starts it (the host lookup's barriers need every rank on one path)
	if ( ngram_table().pinned() ) {
		long long cur = g_ple_device_from.load( std::memory_order_acquire );
		while ( k + 1 < cur && !g_ple_device_from.compare_exchange_weak( cur, k + 1, std::memory_order_acq_rel ) ) {}
	}
	if ( k < g_ple_device_from.load( std::memory_order_acquire ) ) return false;
	if ( !ple_seeded_ ) {   // the host histories so far, then every forward's tokens on the device
		backend::set_device( rank_ );
		for ( int s = 0; s < config_.max_slots; ++s )
			backend::memcpy_sync( d_hist_ + static_cast<size_t>( s ) * config_.max_seq, hist_tok_[s].data(), static_cast<size_t>( config_.max_seq ) * sizeof( int ), backend::Copy::H2D );
		ple_seeded_ = true;
		if ( rank_ == 0 ) LOG_INFO( "[qwen4_exp] the n-gram rows are gathered on the devices from forward %lld\n", k );
	}
	return true;
}

namespace {

// ple_log: rank 0's time in ple_prepare per row-count class (decode 1 row, verify blocks 2..MAX_BATCH, prefill chunks), against the time between forwards
struct PleTimes {
	using clock = std::chrono::steady_clock;
	double part[3][4] = {};   // lookup and decode, first barrier, upload and sync, second barrier (ms)
	double step[3] = {};      // time from this forward's start to the next one's (ms; decode and verify classes)
	int calls[3] = {};
	int steps[3] = {};
	clock::time_point last_start{};
	int last_cls = -1;
	static int cls( int m ) { return m == 1 ? 0 : m <= pod::MAX_BATCH ? 1 : 2; }
	void forward_start( int m ) {
		const auto now = clock::now();
		if ( last_cls >= 0 && last_cls < 2 ) {
			step[last_cls] += std::chrono::duration<double, std::milli>( now - last_start ).count();
			++steps[last_cls];
		}
		last_start = now;
		last_cls = cls( m );
	}
	void add( int m, const clock::time_point* t ) {
		const int c = cls( m );
		for ( int i = 0; i < 4; ++i ) part[c][i] += std::chrono::duration<double, std::milli>( t[i + 1] - t[i] ).count();
		if ( ++calls[c] % 256 != 0 ) return;
		static const char* name[3] = { "decode (1 row)", "verify (2-8 rows)", "prefill chunks" };
		const double n = calls[c], tot = part[c][0] + part[c][1] + part[c][2] + part[c][3];
		if ( c < 2 && steps[c] > 0 ) {
			LOG_INFO( "[ple] %s: %.3f ms per forward = lookup %.3f + barrier %.3f + upload/sync %.3f + barrier %.3f; %.1f%% of the %.2f ms between forwards (%d forwards)\n",
				name[c], tot / n, part[c][0] / n, part[c][1] / n, part[c][2] / n, part[c][3] / n, 100.0 * tot / step[c] * steps[c] / n, step[c] / steps[c], calls[c] );
		}
		else LOG_INFO( "[ple] %s: %.3f ms per chunk = lookup %.3f + barrier %.3f + upload/sync %.3f + barrier %.3f (%d chunks)\n",
			name[c], tot / n, part[c][0] / n, part[c][1] / n, part[c][2] / n, part[c][3] / n, calls[c] );
		for ( double& v : part[c] ) v = 0.0;   // each line covers the last 256 forwards of its class
		step[c] = 0.0;
		calls[c] = 0;
		steps[c] = 0;
	}
};

PleTimes& ple_times() {
	static PleTimes t;
	return t;
}

} // namespace

void Qwen4ExpPipeline::forward( const pod::BatchRows& rows, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_, "Qwen4ExpPipeline::forward: weights not loaded" );
	ENGINE_ASSERT( rows.count >= 1 && rows.count <= pod::MAX_ROWS, "Qwen4ExpPipeline::forward: row count out of range" );
	backend::set_device( rank_ );
	const int m = rows.count;
	per_row_ = rows.per_row != 0;
	ENGINE_ASSERT( !per_row_ || m <= verify_rows_ || m <= pod::MAX_BATCH, "Qwen4ExpPipeline::forward: per-row rows above the verify capacity" );
	streams_.data = streams_base_;   // a prefill window may have left a later chunk's streams selected
	static const bool ple_timing = runtime::options().ple_log;
	if ( ple_timing && rank_ == 0 ) ple_times().forward_start( m );
	key_hint_ = rows.pos[m - 1] + 1;
	lm_mode_ = ( m > pod::MAX_BATCH || ( steer_.capturing() && rows.logits_mode == pod::BatchRows::LOGITS_NONE ) ) ? rows.logits_mode : pod::BatchRows::LOGITS_ALL;   // a probe runs eagerly, so its blocks may skip the head (decode-size blocks otherwise compute every row's logits, which the cluster samples)
	last_rows_ = ( lm_mode_ == pod::BatchRows::LOGITS_NONE ) ? 0 : ( lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : m );
	set_rows( m );
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );
	attn_tc_ = true;
	for ( int r = 1; r < m; ++r ) attn_tc_ = attn_tc_ && rows.slot[r] == rows.slot[0];
	qsa_wide_ = false;
	if ( qsa_wide_scratch_ != nullptr && m <= pod::MAX_BATCH )
		for ( int r = 0; r < m; ++r ) qsa_wide_ = qsa_wide_ || rows.pos[r] + 1 > runtime::options().qsa_wide;
	// The n-gram rows: gathered on the device (the table pinned), or decoded on the host, prefill rows while the GPU runs the layers before the PLE
	// layer (forward_body); decode rows (replayed graph) have them ready up front
	const bool ple_dev = ple_device();
	ple_rows_ = !ple_dev && seq_rows( m ) ? &rows : nullptr;
	if ( ple_dev ) {
#if ENGINE_BACKEND_CUDA
		// a slot's rows at consecutive positions in row order read the block's own tokens straight from the ids (one launch)
		bool runs = true;
		for ( int r = 1; r < m && runs; ++r ) {
			const bool same = rows.slot[r] == rows.slot[r - 1];
			runs = same ? rows.pos[r] == rows.pos[r - 1] + 1 : true;
			for ( int q = 0; q + 1 < r && runs && !same; ++q ) runs = rows.slot[q] != rows.slot[r];
		}
		if ( !runs ) engine::modules::PLE::history( d_token_ids_, d_rows_, m, d_hist_, config_.max_seq, stream );
		engine::modules::PLE::gather( ple_gt_, d_rows_, m, runs ? d_token_ids_ : nullptr, d_hist_, config_.max_seq, ple_emb_.ptr<backend::half_t>(), stream );
#endif
	}
	else if ( !ple_rows_ ) ple_prepare( rows, m, stream );
	// Decode-sized forwards replay a per-row-count graph (the body reads slots, positions and the n-gram rows from device memory)
	if ( steer_.capturing() ) forward_body( m, stream );   // a probe: the capture list is host state a graph would freeze
	else graphs_.run( m, stream, [&]( backend::stream_t s ) { forward_body( m, s ); }, ( attn_tc_ ? 1 : 0 ) | ( qsa_wide_ ? 2 : 0 ), per_row_ );   // the attention path differs for rows of one slot, the QSA selection past qsa_wide; verify blocks past MAX_BATCH replay too
}

void Qwen4ExpPipeline::trace_rows( int tag, const void* dev, bool streams, int m, backend::stream_t stream, int cols ) {
	static const std::string& path = runtime::options().trace_layers;
	static const bool on_device = runtime::options().trace_device;
	if ( path.empty() || ( rank_ != 0 && !on_device ) || m <= pod::MAX_BATCH ) return;
	if ( streams ) flush_apply( m, stream );
	const int H = config_.hidden_size;
	if ( cols <= 0 ) cols = H;
	if ( on_device ) {
		// every row of the first four layers' records (and of the PLE layer's and the final ones), the last row of the others; copied on the stream,
		// nothing synchronized until the forward's last record
		constexpr size_t kTraceBytes = size_t( 1536 ) << 20;
		if ( trace_dev_ == nullptr ) trace_dev_ = backend::device_malloc( kTraceBytes );
		const int layer = tag < 700 ? tag % 100 : -1;
		const int rows = ( layer >= 0 && layer < 4 ) || tag >= 700 ? m : 1;
		const size_t row_bytes = streams ? static_cast<size_t>( config_.hc_mult ) * H * sizeof( float ) : static_cast<size_t>( cols ) * sizeof( backend::half_t );
		const size_t bytes = rows * row_bytes;
		if ( trace_used_ + bytes <= kTraceBytes ) {
			backend::memcpy_async( static_cast<char*>( trace_dev_ ) + trace_used_, static_cast<const char*>( dev ) + ( m - rows ) * row_bytes, bytes, backend::Copy::D2D, stream );
			trace_recs_.push_back( { tag, rows, m, trace_used_, row_bytes, streams } );
			trace_used_ += bytes;
		}
		if ( tag != 600 + config_.num_layers - 1 ) return;   // the forward's last record
		backend::stream_sync( stream );
		std::vector<char> host( trace_used_ );
		backend::memcpy_async( host.data(), trace_dev_, trace_used_, backend::Copy::D2H, stream );
		backend::stream_sync( stream );
		const std::string file = rank_ == 0 ? path : path + ".r" + std::to_string( rank_ );
		if ( FILE* f = std::fopen( file.c_str(), "ab" ) ) {
			for ( const TraceRec& r : trace_recs_ ) {
				const int hdr[5] = { r.tag, r.rows, r.m, r.f32 ? 1 : 0, static_cast<int>( r.row_bytes ) };
				std::fwrite( hdr, sizeof( int ), 5, f );
				std::fwrite( host.data() + r.off, 1, r.rows * r.row_bytes, f );
			}
			std::fclose( f );
		}
		trace_recs_.clear();
		trace_used_ = 0;
		return;
	}
	const size_t elems = static_cast<size_t>( m ) * ( streams ? config_.hc_mult * H : cols );
	std::vector<float> out( elems );
	backend::stream_sync( stream );
	if ( streams ) {
		backend::memcpy_async( out.data(), dev, elems * sizeof( float ), backend::Copy::D2H, stream );
		backend::stream_sync( stream );
	}
	else {
		std::vector<backend::half_t> h( elems );
		backend::memcpy_async( h.data(), dev, elems * sizeof( backend::half_t ), backend::Copy::D2H, stream );
		backend::stream_sync( stream );
		for ( size_t i = 0; i < elems; ++i ) out[i] = backend::to_float( h[i] );
	}
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[3] = { tag, m, key_hint_ - m };
		std::fwrite( hdr, sizeof( int ), 3, f );
		std::fwrite( out.data(), sizeof( float ), elems, f );
		std::fclose( f );
	}
}

// Debug (train_inputs): record {kind, rows, first position, cols a, cols b}, then the rows of a (FP16) and of b (FP16, cols b may be 0). Kind 0: the
// token embeddings; 1: the PLE layer's n-gram key and value rows
void Qwen4ExpPipeline::dump_train_input( int kind, const void* a, int m, int cols_a, const void* b, int cols_b, backend::stream_t stream ) {
	static const std::string& path = runtime::options().train_inputs;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH ) return;
	std::vector<backend::half_t> ha( static_cast<size_t>( m ) * cols_a ), hb( static_cast<size_t>( m ) * cols_b );
	backend::stream_sync( stream );
	backend::memcpy_async( ha.data(), a, ha.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	if ( cols_b > 0 ) backend::memcpy_async( hb.data(), b, hb.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[5] = { kind, m, key_hint_ - m, cols_a, cols_b };
		std::fwrite( hdr, sizeof( int ), 5, f );
		std::fwrite( ha.data(), sizeof( backend::half_t ), ha.size(), f );
		if ( cols_b > 0 ) std::fwrite( hb.data(), sizeof( backend::half_t ), hb.size(), f );
		std::fclose( f );
	}
}

// Router output of the m rows: per row top_k expert ids then top_k weights, as floats
// Debug (route_dump): record {layer, rows, first position, K}, the rows' expert ids (int32) and the router's input rows (FP16); the rows' routing
// weights (FP32, rows x K) go to <route_dump>.w in the same record order
void Qwen4ExpPipeline::dump_router( int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().route_dump;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH || !hess_on_ || hess_layer_ < runtime::options().route_dump_from ) return;      // a replay that switched capture off (the prefix shared with an earlier session) writes nothing
	static std::vector<int64_t> dumped( 128, 0 );   // rows recorded per layer (route_dump_rows)
	if ( const int cap = runtime::options().route_dump_rows; hess_layer_ >= 0 && hess_layer_ < static_cast<int>( dumped.size() ) ) {
		if ( cap > 0 && dumped[hess_layer_] >= cap ) return;
		dumped[hess_layer_] += m;
	}
	const int K = config_.top_k, H = config_.hidden_size;
	std::vector<int> ids( static_cast<size_t>( m ) * K );
	std::vector<backend::half_t> x( static_cast<size_t>( m ) * H ), w( ids.size() );
	backend::stream_sync( stream );
	backend::memcpy_async( ids.data(), topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( w.data(), topk_w_, w.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::memcpy_async( x.data(), mixed_.data, x.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { hess_layer_, m, key_hint_ - m, K };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids.data(), sizeof( int ), ids.size(), f );
		std::fwrite( x.data(), sizeof( backend::half_t ), x.size(), f );
		std::fclose( f );
	}
	if ( FILE* f = std::fopen( ( path + ".w" ).c_str(), "ab" ) ) {
		std::vector<float> wf( w.size() );
		for ( size_t i = 0; i < w.size(); ++i ) wf[i] = backend::to_float( w[i] );
		std::fwrite( wf.data(), sizeof( float ), wf.size(), f );
		std::fclose( f );
	}
}

// Debug (route_rows): record {layer, rows, first position, K}, the rows' expert ids (int16) and routing weights (FP16), every forward of the
// stack's layers (the MTP block's are left out)
void Qwen4ExpPipeline::dump_route_rows( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().route_rows;
	if ( path.empty() || rank_ != 0 || &lw < layers_.data() || &lw >= layers_.data() + layers_.size() ) return;
	const int K = config_.top_k;
	std::vector<int> ids( static_cast<size_t>( m ) * K );
	std::vector<backend::half_t> w( ids.size() );
	backend::stream_sync( stream );
	backend::memcpy_async( ids.data(), topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( w.data(), topk_w_, w.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::vector<int16_t> ids16( ids.begin(), ids.end() );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { static_cast<int>( &lw - layers_.data() ), m, key_hint_ - m, K };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids16.data(), sizeof( int16_t ), ids16.size(), f );
		std::fwrite( w.data(), sizeof( backend::half_t ), w.size(), f );
		std::fclose( f );
	}
}

// Debug (router_dump): record {layer, rows, first position, 16}, the rows' 16 largest router logits as expert ids (int16, rows x 16) and logits
// (FP16, rows x 16), then each row's log-sum-exp over all experts (FP32)
void Qwen4ExpPipeline::dump_router_logits( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().router_dump;
	if ( path.empty() || router_logits_ == nullptr || rank_ != 0 || m <= pod::MAX_BATCH ) return;
	constexpr int TK = 16;
	const int E = config_.num_experts, H = config_.hidden_size;
	if ( lw.router_rows.data == nullptr ) return;   // the MTP block's router is not kept in rows
	engine::modules::Vision::dense_gemm( mixed_.ptr<const backend::half_t>(), lw.router_rows.ptr<const backend::half_t>(), router_logits_, gemm_rows( m ), E, H, stream );
	std::vector<backend::half_t> lg( static_cast<size_t>( m ) * E );
	backend::stream_sync( stream );
	backend::memcpy_async( lg.data(), router_logits_, lg.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::vector<int16_t> ids( static_cast<size_t>( m ) * TK );
	std::vector<backend::half_t> top( ids.size() );
	std::vector<float> lse( m ), row( E );
	std::vector<int> ord( E );
	for ( int r = 0; r < m; ++r ) {
		float mx = -INFINITY;
		for ( int e = 0; e < E; ++e ) mx = std::max( mx, row[e] = backend::to_float( lg[static_cast<size_t>( r ) * E + e] ) );
		double s = 0.0;
		for ( int e = 0; e < E; ++e ) s += std::exp( static_cast<double>( row[e] - mx ) );
		lse[r] = mx + static_cast<float>( std::log( s ) );
		for ( int e = 0; e < E; ++e ) ord[e] = e;
		std::partial_sort( ord.begin(), ord.begin() + TK, ord.end(), [&]( int a, int b ) { return row[a] > row[b] || ( row[a] == row[b] && a < b ); } );
		for ( int j = 0; j < TK; ++j ) {
			ids[static_cast<size_t>( r ) * TK + j] = static_cast<int16_t>( ord[j] );
			top[static_cast<size_t>( r ) * TK + j] = lg[static_cast<size_t>( r ) * E + ord[j]];
		}
	}
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { hess_layer_, m, key_hint_ - m, TK };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids.data(), sizeof( int16_t ), ids.size(), f );
		std::fwrite( top.data(), sizeof( backend::half_t ), top.size(), f );
		std::fwrite( lse.data(), sizeof( float ), lse.size(), f );
		std::fclose( f );
	}
}

// Debug (qsa_dump): record {attention layer, rows, first position, words}, then per row its key count (-1: within the budget, dense) and
// words of its selected pools as bits (pool p: bit p % 32 of word p / 32)
void Qwen4ExpPipeline::dump_qsa( int attn_idx, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().qsa_dump;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH ) return;
	using engine::modules::DSA;
	const int words = ( key_hint_ / DSA::POOL + 31 ) / 32;
	std::vector<int> idx( static_cast<size_t>( m ) * DSA::KPAD ), nk( m );
	backend::stream_sync( stream );
	backend::memcpy_async( idx.data(), qsa_idx_, idx.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( nk.data(), qsa_nkeys_, nk.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::vector<uint32_t> bits( static_cast<size_t>( m ) * words, 0u );
	for ( int r = 0; r < m; ++r ) {
		if ( nk[r] < 0 ) continue;
		for ( int s = 0; s < DSA::SEL_POOLS; ++s ) {
			const int p = idx[static_cast<size_t>( r ) * DSA::KPAD + s * DSA::POOL] / DSA::POOL;
			if ( p >= 0 && p / 32 < words ) bits[static_cast<size_t>( r ) * words + p / 32] |= 1u << ( p % 32 );
		}
	}
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { attn_idx, m, key_hint_ - m, words };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( nk.data(), sizeof( int ), nk.size(), f );
		std::fwrite( bits.data(), sizeof( uint32_t ), bits.size(), f );
		std::fclose( f );
	}
}

namespace {

// The recorded selections a replay reads (loaded once for every rank): per layer the route_dump records' ids and weights in order, per
// attention layer the qsa_dump records (first position, rows' key counts, words of pool bits)
struct ReplayFiles {
	std::mutex mu;
	bool routes_loaded = false, qsa_loaded = false;
	std::map<int, std::vector<std::pair<std::vector<int>, std::vector<backend::half_t>>>> routes;
	struct Qsa { int pos0 = 0, words = 0; std::vector<int> nk; std::vector<uint32_t> bits; };
	std::map<int, std::vector<Qsa>> qsa;
};

ReplayFiles& replay_files() {
	static ReplayFiles f;
	return f;
}

} // namespace

void Qwen4ExpPipeline::replay_routes( int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().route_replay;
	if ( path.empty() || m <= pod::MAX_BATCH ) return;
	auto& rf = replay_files();
	const int K = config_.top_k, H = config_.hidden_size;
	{
		std::lock_guard<std::mutex> lk( rf.mu );
		if ( !rf.routes_loaded ) {
			rf.routes_loaded = true;
			FILE* f = std::fopen( path.c_str(), "rb" );
			FILE* fw = std::fopen( ( path + ".w" ).c_str(), "rb" );
			int hdr[4];
			while ( f && fw && std::fread( hdr, sizeof( int ), 4, f ) == 4 ) {
				std::vector<int> ids( static_cast<size_t>( hdr[1] ) * hdr[3] );
				std::vector<float> wf( ids.size() );
				if ( std::fread( ids.data(), sizeof( int ), ids.size(), f ) != ids.size() || std::fseek( f, static_cast<long>( hdr[1] ) * H * 2, SEEK_CUR ) != 0 ||
					std::fread( wf.data(), sizeof( float ), wf.size(), fw ) != wf.size() ) break;
				std::vector<backend::half_t> w( wf.size() );
				for ( size_t i = 0; i < wf.size(); ++i ) w[i] = backend::from_float_half( wf[i] );
				rf.routes[hdr[0]].emplace_back( std::move( ids ), std::move( w ) );
			}
			if ( f ) std::fclose( f );
			if ( fw ) std::fclose( fw );
			size_t n = 0;
			for ( const auto& e : rf.routes ) n += e.second.size();
			LOG_INFO( "[route replay] %zu records over %zu layers from %s", n, rf.routes.size(), path.c_str() );
		}
	}
	const auto it = rf.routes.find( hess_layer_ );
	const int at = replay_next_[hess_layer_]++;
	if ( it == rf.routes.end() || at >= static_cast<int>( it->second.size() ) ) return;
	const auto& rec = it->second[at];
	ENGINE_ASSERT( rec.first.size() == static_cast<size_t>( m ) * K, "route replay: a record's rows differ from the forward's (another text or chunking)" );
	backend::memcpy_async( topk_idx_, rec.first.data(), rec.first.size() * sizeof( int ), backend::Copy::H2D, stream );
	backend::memcpy_async( topk_w_, rec.second.data(), rec.second.size() * sizeof( backend::half_t ), backend::Copy::H2D, stream );
	backend::stream_sync( stream );
}

void Qwen4ExpPipeline::replay_qsa( int attn_idx, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().qsa_replay;
	if ( path.empty() || m <= pod::MAX_BATCH ) return;
	using engine::modules::DSA;
	auto& rf = replay_files();
	{
		std::lock_guard<std::mutex> lk( rf.mu );
		if ( !rf.qsa_loaded ) {
			rf.qsa_loaded = true;
			if ( FILE* f = std::fopen( path.c_str(), "rb" ) ) {
				int hdr[4];
				while ( std::fread( hdr, sizeof( int ), 4, f ) == 4 ) {
					ReplayFiles::Qsa q;
					q.pos0 = hdr[2];
					q.words = hdr[3];
					q.nk.resize( hdr[1] );
					q.bits.resize( static_cast<size_t>( hdr[1] ) * hdr[3] );
					if ( std::fread( q.nk.data(), sizeof( int ), q.nk.size(), f ) != q.nk.size() ||
						std::fread( q.bits.data(), sizeof( uint32_t ), q.bits.size(), f ) != q.bits.size() ) break;
					rf.qsa[hdr[0]].push_back( std::move( q ) );
				}
				std::fclose( f );
			}
			LOG_INFO( "[qsa replay] %zu attention layers from %s", rf.qsa.size(), path.c_str() );
		}
	}
	const auto it = rf.qsa.find( attn_idx );
	const int at = replay_next_[128 + attn_idx]++;
	if ( it == rf.qsa.end() || at >= static_cast<int>( it->second.size() ) ) return;
	const ReplayFiles::Qsa& q = it->second[at];
	ENGINE_ASSERT( static_cast<int>( q.nk.size() ) == m && q.pos0 == key_hint_ - m, "qsa replay: a record's rows differ from the forward's (another text or chunking)" );
	// each row's recorded pools as token lists (pools ascending, then the incomplete tail), as DSA::select lays them out
	std::vector<int> idx( static_cast<size_t>( m ) * DSA::KPAD, 0 ), nk( m );
	for ( int r = 0; r < m; ++r ) {
		nk[r] = q.nk[r];
		if ( q.nk[r] < 0 ) continue;
		int* out = idx.data() + static_cast<size_t>( r ) * DSA::KPAD;
		int n = 0;
		for ( int w = 0; w < q.words; ++w ) {
			for ( uint32_t b = q.bits[static_cast<size_t>( r ) * q.words + w]; b; b &= b - 1 ) {
				const int p = w * 32 + __builtin_ctz( b );
				for ( int j = 0; j < DSA::POOL && n < DSA::SEL_POOLS * DSA::POOL; ++j ) out[n++] = p * DSA::POOL + j;
			}
		}
		const int vis = q.pos0 + r + 1, tail = vis % DSA::POOL;
		for ( int j = 0; j < tail; ++j ) out[n++] = vis - tail + j;
		nk[r] = n;
	}
	backend::memcpy_async( qsa_idx_, idx.data(), idx.size() * sizeof( int ), backend::Copy::H2D, stream );
	backend::memcpy_async( qsa_nkeys_, nk.data(), nk.size() * sizeof( int ), backend::Copy::H2D, stream );
	backend::stream_sync( stream );
}

void Qwen4ExpPipeline::trace_route( int tag, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().trace_layers;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH || runtime::options().trace_device ) return;
	const int K = config_.top_k;
	std::vector<int> ids( static_cast<size_t>( m ) * K );
	std::vector<backend::half_t> w( ids.size() );
	backend::stream_sync( stream );
	backend::memcpy_async( ids.data(), topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( w.data(), topk_w_, w.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::vector<float> out( static_cast<size_t>( m ) * 2 * K );
	for ( int r = 0; r < m; ++r ) {
		for ( int k = 0; k < K; ++k ) {
			out[static_cast<size_t>( r ) * 2 * K + k] = static_cast<float>( ids[static_cast<size_t>( r ) * K + k] );
			out[static_cast<size_t>( r ) * 2 * K + K + k] = backend::to_float( w[static_cast<size_t>( r ) * K + k] );
		}
	}
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[3] = { tag, m, key_hint_ - m };
		std::fwrite( hdr, sizeof( int ), 3, f );
		std::fwrite( out.data(), sizeof( float ), out.size(), f );
		std::fclose( f );
	}
}

void Qwen4ExpPipeline::gr_mix( const Qwen4ExpGatedResidual& g, bool with_post, int m, backend::stream_t stream ) {
	// Prefill rows: the gate and up projections run on the tensor cores with fp32 accumulation, their fp32 operands rounded to fp16 (gr_hilo: as fp16
	// hi / lo pairs, two GEMMs a product; one GEMM moved KL as much as cutting the prompt into other chunks does, and prefill went +11%); decode
	// rows (up to kGrDecodeRows, the blocks of a joint verify) keep the fp32 kernels, whose reads of the 13 MB of weights are the floor there. The
	// GEMMs always run at the full row capacity: Gemm then picks one tile size and split and a row's result is bit-identical whatever its position
	// in the chunk or the chunk size (test_gr_tc); the rows past m are stale but never read.
	if ( hcx_pending_ ) {
		// the previous sublayer's reduction, the gated add, the norm and this site's mix in one kernel
		ENGINE_ASSERT( with_post && g.norm.ptr<const backend::half_t>() == hcx_norm_, "Qwen4ExpPipeline::gr_mix: a deferred site meets another site" );
		ring_->hc_site( y_.ptr<const backend::half_t>(), hcx_shared_ ? sh_out_.ptr<const backend::half_t>() : nullptr, hcx_shared_ ? sh_gate_.ptr<const float>() : nullptr,
			streams_.ptr<float>(), post_, g.norm.ptr<const backend::half_t>(), g.down.ptr<const backend::half_t>(), g.inject.ptr<const backend::half_t>(),
			g.up.ptr<const backend::half_t>(), mixed_.ptr<backend::half_t>(), hcx_scratch_, m, config_.hidden_size, config_.hc_rank, config_.rms_norm_eps, stream,
			hcx_prof_ != nullptr ? hcx_prof_ + static_cast<size_t>( MIN( hcx_site_, 255 ) ) * 32 : nullptr );
		hcx_sites_ = MAX( hcx_sites_, ++hcx_site_ );
		hcx_pending_ = false;
		return;
	}
	if ( with_post && m > kGrDecodeRows && g.down_lw.is_valid() ) {
		using GR = engine::modules::GatedResidual;
		using half_t = backend::half_t;
		static const bool hilo = runtime::options().gr_hilo;
		const int H = config_.hidden_size, hc = config_.hc_mult, flat = hc * H, rank = config_.hc_rank;
		// row ownership: this rank's rows [own0_, own1_) only, then the mixed rows gathered. The rows run in pieces of up to MAX_ROWS (a prefill
		// window's share is larger), the GEMMs at a fixed capacity: a rank's share of MAX_ROWS for a chunk's share, else MAX_ROWS
		const int r0 = row_own_ ? own0_ : 0, mr = row_own_ ? own1_ - own0_ : m, own_cap = ( ( pod::MAX_ROWS + tp_ - 1 ) / tp_ + 15 ) / 16 * 16;
		const bool pend = apply_pending_;
		apply_pending_ = false;
		normed_ready_ = false;   // a resolved hcx site left its normed rows in gr_scratch_: these kernels norm the streams themselves
		const half_t* wd = g.down_lw.w0.ptr<const half_t>();
		const half_t* wu = g.up_lw.w0.ptr<const half_t>();
		for ( int p0 = r0; p0 < r0 + mr; p0 += pod::MAX_ROWS ) {
			const int pn = MIN( pod::MAX_ROWS, r0 + mr - p0 ), cap = row_own_ && pn <= own_cap ? own_cap : gemm_rows( pn );
			GR::norm( streams_.ptr<float>() + static_cast<size_t>( p0 ) * hc * H, g.norm.ptr<const half_t>(), gr_scratch_, gr16_hi_.ptr<half_t>(),
				hilo ? gr16_lo_.ptr<half_t>() : nullptr, pn, H, hc, config_.rms_norm_eps, pend ? post_ + static_cast<size_t>( p0 ) * hc : nullptr,
				pend ? y_.ptr<const half_t>() + static_cast<size_t>( p0 ) * H : nullptr, stream );
			GR::gemm_f32( gr16_hi_.ptr<const half_t>(), wd, gr16_z_.ptr<float>(), cap, rank + 8, flat, false, stream );
			if ( hilo ) GR::gemm_f32( gr16_lo_.ptr<const half_t>(), wd, gr16_z_.ptr<float>(), cap, rank + 8, flat, true, stream );
			GR::gate_act( gr16_z_.ptr<const float>(), rank + 8, gr16_thi_.ptr<half_t>(), hilo ? gr16_tlo_.ptr<half_t>() : nullptr, post_ + static_cast<size_t>( p0 ) * hc, pn,
				rank, hc, true, stream );
			GR::gemm_f32( gr16_thi_.ptr<const half_t>(), wu, gr16_u_.ptr<float>(), cap, flat, rank, false, stream );
			if ( hilo ) GR::gemm_f32( gr16_tlo_.ptr<const half_t>(), wu, gr16_u_.ptr<float>(), cap, flat, rank, true, stream );
			GR::up_epilogue( gr16_u_.ptr<const float>(), gr_scratch_, mixed_.ptr<half_t>() + static_cast<size_t>( p0 ) * H, pn, H, hc, stream );
		}
		if ( row_own_ ) ring_->all_gather_rows( mixed_.data, static_cast<size_t>( H ) * sizeof( half_t ), m, own_per_, stream );
		return;
	}
	ENGINE_ASSERT( !row_own_, "Qwen4ExpPipeline::gr_mix: row ownership needs the tensor-core gated residual" );
#if ENGINE_BACKEND_CUDA
	if ( normed_ready_ ) {
		// The fused all-reduce wrote the normed rows of all m
		engine::modules::GatedResidual::mix_prenormed( g.down.ptr<const backend::half_t>(), g.up.ptr<const backend::half_t>(), with_post ? g.inject.ptr<const backend::half_t>() : nullptr,
			mixed_.ptr<backend::half_t>(), post_, gr_scratch_, m, config_.hidden_size, config_.hc_mult, config_.hc_rank, stream, nullptr, gr_row_invariant() );
		normed_ready_ = false;
		return;
	}
#endif
	engine::modules::GatedResidual::mix( streams_.ptr<const float>(), g.norm.ptr<const backend::half_t>(), g.down.ptr<const backend::half_t>(), g.up.ptr<const backend::half_t>(),
		with_post ? g.inject.ptr<const backend::half_t>() : nullptr, mixed_.ptr<backend::half_t>(), post_, gr_scratch_, m, config_.hidden_size, config_.hc_mult, config_.hc_rank,
		config_.rms_norm_eps, stream, apply_pending_ ? post_ : nullptr, apply_pending_ ? y_.ptr<const backend::half_t>() : nullptr, gr_row_invariant() );
	apply_pending_ = false;
}

// The gated add after a sublayer is deferred into the next mix's norm pass (one fewer launch and one fewer sweep of the streams per site); anything
// else that reads or writes the streams flushes it first, and every captured body ends flushed
void Qwen4ExpPipeline::defer_apply() {
	apply_pending_ = true;
}

// A deferred hcx site resolved the unfused way (something reads the streams before the next site): the fused all-reduce, gated add and norm
void Qwen4ExpPipeline::hcx_resolve( backend::stream_t stream ) {
	if ( !hcx_pending_ ) return;
	ring_->all_reduce_gated_norm( y_, streams_.ptr<float>(), post_, hcx_norm_, gr_scratch_, config_.hc_mult, config_.rms_norm_eps, stream,
		hcx_shared_ ? sh_out_.ptr<const backend::half_t>() : nullptr, sh_gate_.ptr<const float>() );
	normed_ready_ = true;
	hcx_pending_ = false;
}

void Qwen4ExpPipeline::flush_apply( int m, backend::stream_t stream ) {
	hcx_resolve( stream );
	if ( !apply_pending_ ) return;
	const int r0 = row_own_ ? own0_ : 0, mr = row_own_ ? own1_ - own0_ : m, H = config_.hidden_size, hc = config_.hc_mult;   // row ownership: this rank's rows
	engine::modules::GatedResidual::apply( streams_.ptr<float>() + static_cast<size_t>( r0 ) * hc * H, post_ + static_cast<size_t>( r0 ) * hc,
		y_.ptr<const backend::half_t>() + static_cast<size_t>( r0 ) * H, mr, H, hc, stream );
	apply_pending_ = false;
}

// Full-attention sublayer: mixed_ in, the rank's partial o_proj result in y_. Dense causal attention; the QSA block selection only
// restricts it once a row sees more than indexer_budget tokens.
void Qwen4ExpPipeline::attention_forward( const Qwen4ExpLayerWeights& lw, int attn_idx, int m, backend::stream_t stream ) {
	const pod::KVRef kv = kv_pool_.ref();
	const size_t kv_slot_stride = kv_pool_.slot_stride_elems;
	const int hd = config_.head_dim;
	using engine::modules::QSA;
	static const bool qsa_off = runtime::options().qsa_off;
	// Decode rows: three chains that read only the normed input run side by side, the way GLM's MLA layers do. Main: q_proj, q norm. First side stream: k_proj,
	// k norm, v_proj (joined before the rope). Second side stream: the QSA indexer (queries and ring, pooled keys, scores, selection; joined before the
	// sparse attention). The trellis projections share one workspace per device, so only NVFP4 / FP16 projections overlap
	static const bool overlap_on = runtime::options().hessian_dir.empty();
	const bool overlap = overlap_on && side_stream_ != nullptr && side_stream2_ != nullptr && m <= pod::MAX_BATCH && !qsa_off &&
		!lw.q_proj.shares_workspace() && !lw.k_proj.shares_workspace() && !lw.v_proj.shares_workspace() && !lw.idx_qk_proj.shares_workspace();
	backend::stream_t sk = overlap ? side_stream_ : stream;
	backend::stream_t sx = overlap ? side_stream2_ : stream;
	if ( overlap ) {
		backend::stream_fork( stream, sk );
		backend::stream_fork( stream, sx );
	}
	// QSA indexer: the raw-key ring and the pooled keys are kept for every row; the selection only changes the attention once a row sees more
	// than the budget (indexer_budget tokens = 512 complete pools): rows below it stay dense
	// Note: the indexer ropes queries and pooled keys at the plain KV positions (rows->pos), as the exllamav3 reference does; only the attention above
	// uses the M-RoPE positions (rope_pos). If long contexts with images (past the budget) select the wrong blocks, try the M-RoPE positions here
	// and in qsa.cu (prep / pool_update); there is no image oracle for it yet
	engine::modules::Linear::forward( mixed_, lw.idx_qk_proj, qsa_qk_, sx );
	QSA::prep( qsa_qk_.ptr<const backend::half_t>(), lw.idx_q_norm.ptr<const backend::half_t>(), qsa_q_.ptr<backend::half_t>(), qsa_ring_, attn_idx, m, d_rows_,
		qsa_ring_slot_, config_.rot_dim, config_.rope_theta, config_.rms_norm_eps, sx );
	QSA::pool_update( qsa_ring_, qsa_pool_, lw.idx_k_norm.ptr<const backend::half_t>(), attn_idx, m, d_rows_, qsa_ring_slot_, qsa_pool_slot_, qsa_max_pools_,
		config_.rot_dim, config_.rope_theta, config_.rms_norm_eps, sx );
	// Decode-sized rows always take the sparse path (it runs rows below the budget densely): the captured graph cannot depend on the position
	const bool sparse = !qsa_off && ( !seq_rows( m ) || key_hint_ >= ( config_.indexer_budget / QSA::POOL + 1 ) * QSA::POOL );
	if ( sparse ) {
		// the tensor-core scorer from 4 rows (a 16-row fragment holds 4 rows' heads), and for every row count past qsa_wide; one to three rows
		// below it score faster on the scalar kernel (bench_qsa: 18 against 26 us a layer at 128K tokens, 46 against 36 at 256K)
		static const bool qsa_tc = runtime::options().qsa_tc;
		if ( qsa_tc && qsa_max_pools_ % 16 == 0 && ( m >= 4 || qsa_wide_ ) )
			QSA::score_tc( qsa_q_.ptr<const backend::half_t>(), qsa_pool_, qsa_scores_, qsa_max_pools_, attn_idx, qsa_max_pools_, m, d_rows_, qsa_pool_slot_, sx );
		else QSA::score( qsa_q_.ptr<const backend::half_t>(), qsa_pool_, qsa_scores_, qsa_max_pools_, attn_idx, qsa_max_pools_, m, d_rows_, qsa_pool_slot_, sx );
		if ( qsa_wide_ ) engine::modules::DSA::select_wide( qsa_scores_, qsa_max_pools_, qsa_idx_, qsa_nkeys_, m, d_rows_, qsa_max_pools_, qsa_wide_scratch_, sx );
		else engine::modules::DSA::select( qsa_scores_, qsa_max_pools_, qsa_idx_, qsa_nkeys_, m, d_rows_, sx );
		dump_qsa( attn_idx, m, sx );
		replay_qsa( attn_idx, m, sx );
	}
	// not overlapped (the trellis projections share a workspace): k, v and q of the normed input in one launch at decode rows
	bool fused3 = false;
	if ( !overlap && !lora_ ) {
		const pod::LinearWeight* ws[3] = { &lw.k_proj, &lw.v_proj, &lw.q_proj };
		pod::TensorView* outs[3] = { &k_buf_, &v_buf_, &q_gate_buf_ };
		fused3 = trellis_multi( mixed_, 3, ws, outs, stream );
	}
	if ( !fused3 ) engine::modules::Linear::forward( mixed_, lw.k_proj, k_buf_, sk );
	if ( lora_ ) lora_site( lora_->k, mixed_.data, k_buf_.data, m, sk, true );
	engine::modules::RMSNorm::forward_heads( k_buf_, lw.k_norm, kv_heads_, hd, config_.rms_norm_eps, 1.0f, sk );
	if ( !fused3 ) engine::modules::Linear::forward( mixed_, lw.v_proj, v_buf_, sk );
	if ( lora_ ) lora_site( lora_->v, mixed_.data, v_buf_.data, m, sk, true );
	if ( !fused3 ) engine::modules::Linear::forward( mixed_, lw.q_proj, q_gate_buf_, stream );
	if ( lora_ ) lora_site( lora_->q, mixed_.data, q_gate_buf_.data, m, stream, false );
	engine::modules::Attention::unpack_q_gate( q_gate_buf_, q_buf_, gate_attn_buf_, q_heads_, hd, stream );
	engine::modules::RMSNorm::forward_heads( q_buf_, lw.q_norm, q_heads_, hd, config_.rms_norm_eps, 1.0f, stream );
	if ( overlap ) backend::stream_join( stream, sk );
	engine::modules::RoPE::forward( q_buf_, k_buf_, q_heads_, kv_heads_, hd, config_.rot_dim, d_rows_, m, config_.rope_theta, stream );
	engine::modules::Attention::store_kv_cache( kv, k_buf_, v_buf_, kv_slot_stride, attn_idx, d_rows_, m, kv_heads_, hd, config_.max_seq, stream );
	// The indexer chain is ready before the attention reads its selection
	if ( overlap ) backend::stream_join( stream, sx );
	if ( sparse ) {
		engine::modules::Attention::forward_sparse( kv, q_buf_, gate_attn_buf_, attn_out_, kv_slot_stride, attn_idx, d_rows_, m, q_heads_, kv_heads_, hd,
			config_.max_seq, qsa_idx_, qsa_nkeys_, engine::modules::DSA::KPAD, stream, per_row_ );
	}
	else {
		engine::modules::Attention::forward_prefill( kv, q_buf_, gate_attn_buf_, attn_out_, kv_slot_stride, attn_idx, d_rows_, m, q_heads_, kv_heads_, hd,
			config_.max_seq, stream, seq_rows( m ) ? key_hint_ : 0, !seq_rows( m ) && !attn_tc_ );
	}
	hessian( hess_layer_, 2, attn_out_.data, q_heads_ * hd, m, stream );
	engine::modules::Linear::forward( attn_out_, lw.o_proj, y_, stream );
	if ( lora_ ) lora_site( lora_->o, attn_out_.data, y_.data, m, stream, false );
}

// Linear-attention sublayer: mixed_ in, the rank's partial out_proj result in y_
void Qwen4ExpPipeline::gdn_forward( const Qwen4ExpLayerWeights& lw, int linear_idx, int m, backend::stream_t stream ) {
	const int k_heads = lin_k_heads_, v_heads = lin_v_heads_, channels = lin_channels_;
	// Decode rows: the z projection and the gate projections read only the normed input, so they run on the side stream beside the qkv projection, conv and
	// l2 norm; the recurrent step waits for both (with gdn_rows_fused the gate projections run on a second side stream, and the one launch of the conv, norms
	// and recurrence waits for all three; NVFP4 qkv and z: one launch of all the projections, no side streams). The trellis projections share one workspace
	// per device, so only NVFP4 / FP16 weights overlap
	static const bool overlap_on = runtime::options().hessian_dir.empty();
	// Decode / verify rows: gates, conv, norms, recurrence and gated norm in one launch after the projections (gdn_rows_fused)
	const bool rows_fused = gdn_counters_ != nullptr && !seq_rows( m ) && m <= engine::modules::GDN::kRowsFusedMax;
	pod::TensorView gate_rows = pod::make_tensor_2d( gdn_gate_.ptr<float>(), pod::DType::FP32, m, v_heads );
	pod::TensorView beta_rows = pod::make_tensor_2d( gdn_beta_.ptr<float>(), pod::DType::FP32, m, v_heads );
	const pod::TensorView& in_a = lora_ && lora_->in_a.data ? lora_->in_a : lw.in_proj_a;
	const pod::TensorView& in_b = lora_ && lora_->in_b.data ? lora_->in_b : lw.in_proj_b;
	// fused rows of NVFP4 projections: qkv, z and the gate projections in one launch (no side streams to fork and join)
	const bool in_proj_one = rows_fused && !lora_ && engine::modules::GDN::in_proj_nvfp4( mixed_, lw.in_proj_qkv, qkv_buf_, lw.in_proj_z, z_buf_, in_a, in_b,
		lw.A_log, lw.dt_bias, gate_rows, beta_rows, v_heads, config_.hidden_size, m, stream );
	const bool overlap = !in_proj_one && overlap_on && side_stream_ != nullptr && m <= pod::MAX_BATCH && !lw.in_proj_z.shares_workspace() &&
		!lw.in_proj_qkv.shares_workspace();
	backend::stream_t sk = overlap ? side_stream_ : stream;
	if ( overlap ) backend::stream_fork( stream, sk );
	// not overlapped (the trellis projections share a workspace): z and qkv of the normed input in one launch at decode rows
	bool fused2 = in_proj_one;
	if ( !fused2 && !overlap && !lora_ ) {
		const pod::LinearWeight* ws[2] = { &lw.in_proj_z, &lw.in_proj_qkv };
		pod::TensorView* outs[2] = { &z_buf_, &qkv_buf_ };
		fused2 = trellis_multi( mixed_, 2, ws, outs, stream );
	}
	if ( !fused2 ) engine::modules::Linear::forward( mixed_, lw.in_proj_z, z_buf_, sk );
	if ( lora_ ) lora_site( lora_->z, mixed_.data, z_buf_.data, m, sk, true );
	// fused rows: the gate projections on a second side stream beside both projections (else in the fused launch)
	const bool gates_side = rows_fused && overlap && side_stream2_ != nullptr;
	if ( gates_side ) {
		backend::stream_fork( stream, side_stream2_ );
		engine::modules::GDN::project_gates( mixed_, in_a, in_b, lw.A_log, lw.dt_bias, gate_rows, beta_rows, v_heads, config_.hidden_size, side_stream2_, m );
	}
	else if ( !rows_fused ) engine::modules::GDN::project_gates( mixed_, in_a, in_b, lw.A_log, lw.dt_bias, gate_rows, beta_rows, v_heads, config_.hidden_size, sk, m );
	if ( !fused2 ) engine::modules::Linear::forward( mixed_, lw.in_proj_qkv, qkv_buf_, stream );
	if ( lora_ ) lora_site( lora_->qkv, mixed_.data, qkv_buf_.data, m, stream, false );

	float* hist = state_.conv_history + static_cast<size_t>( linear_idx ) * channels * 3;
	float* layer_state = state_.gdn_states + static_cast<size_t>( linear_idx ) * v_heads * 128 * 128;
	const int snap_rows = MIN( m, verify_rows_ );
	float* conv_snap = state_.conv_snap ? state_.conv_snap + static_cast<size_t>( linear_idx ) * channels * 3 : nullptr;
	float* gdn_snap = state_.gdn_snap ? state_.gdn_snap + static_cast<size_t>( linear_idx ) * v_heads * 128 * 128 : nullptr;

	pod::TensorView qkv_rows = pod::make_tensor_2d( qkv_buf_.ptr<backend::half_t>(), pod::DType::FP16, m, channels );
	pod::TensorView out_rows = pod::make_tensor_2d( gdn_out_.ptr<backend::half_t>(), pod::DType::FP16, m, v_heads * 128 );
	pod::TensorView z_rows = pod::make_tensor_2d( z_buf_.ptr<backend::half_t>(), pod::DType::FP16, m, v_heads * 128 );

	if ( rows_fused ) {
		if ( overlap ) backend::stream_join( stream, sk );
		if ( gates_side ) backend::stream_join( stream, side_stream2_ );
		engine::modules::GDN::rows_fused( mixed_, in_a, in_b, lw.A_log, lw.dt_bias, qkv_rows, hist, lw.conv1d_w, layer_state, z_rows, lw.linear_norm, out_rows, k_heads, v_heads,
			config_.linear_head_dim, config_.hidden_size, m, d_rows_, state_.slot_conv_floats, state_.slot_gdn_floats, conv_snap, state_.slot_conv_floats, gdn_snap,
			state_.slot_gdn_floats, snap_rows, state_.d_snap_on, gdn_counters_,
			state_.gdn_journal ? state_.gdn_journal + static_cast<size_t>( linear_idx ) * verify_rows_ * state_.journal_row_stride : nullptr, state_.journal_row_stride,
			gates_side || in_proj_one ? &gate_rows : nullptr, gates_side || in_proj_one ? &beta_rows : nullptr, stream );
	}
	else {
		if ( seq_rows( m ) ) {
			pod::TensorView conv_rows = pod::make_tensor_2d( conv_out_.ptr<backend::half_t>(), pod::DType::FP16, m, channels );
			engine::modules::GDN::causal_conv1d_silu_tiled( qkv_rows, conv_rows, hist, lw.conv1d_w, channels, m, d_rows_, state_.slot_conv_floats, stream );
			qkv_rows = conv_rows;
		}
		else {
			engine::modules::GDN::causal_conv1d_silu_rows( qkv_rows, hist, lw.conv1d_w, channels, m, d_rows_, state_.slot_conv_floats,
				conv_snap, state_.slot_conv_floats, snap_rows, state_.d_snap_on, stream );
		}
		engine::modules::GDN::l2_norm_heads( qkv_rows, k_heads, config_.linear_head_dim, stream, false, m, channels );
		if ( overlap ) backend::stream_join( stream, sk );
		if ( seq_rows( m ) && runtime::options().gdn_chunked ) {
			engine::modules::GDN::recurrent_step_chunked( layer_state, qkv_rows, gate_rows, beta_rows, out_rows, k_heads, v_heads, config_.linear_head_dim, m, d_rows_,
				state_.slot_gdn_floats, gdn_chunk_scratch_, stream );
		}
		else {
			engine::modules::GDN::recurrent_step_rows( layer_state, qkv_rows, gate_rows, beta_rows, out_rows, k_heads, v_heads, config_.linear_head_dim, m, d_rows_,
				state_.slot_gdn_floats, gdn_snap, state_.slot_gdn_floats, snap_rows, state_.d_snap_on, stream );
		}
		// Sigmoid-gated RMSNorm (the KDA flavor): rmsnorm(out) * w * sigmoid(z)
		engine::modules::GDN::gated_rmsnorm( out_rows, z_rows, lw.linear_norm, v_heads, config_.linear_head_dim, stream, true, m );
	}
	hessian( hess_layer_, 2, gdn_out_.data, v_heads * 128, m, stream );
	engine::modules::Linear::forward( gdn_out_, lw.out_proj, y_, stream );
	if ( lora_ ) lora_site( lora_->out, gdn_out_.data, y_.data, m, stream, false );
}

// Hashes each row's n-gram (token, previous tokens within the eos segment) into the table rows and uploads the decoded embedding
namespace {

// The n-gram rows are the same for every rank (the layer is replicated), so the ranks split the decode of a forward's rows between them (row r by rank r % tp)
// and share the host buffer through a few counting barriers instead of each decoding all rows
struct PleHostShare {
	std::mutex mu;
	std::condition_variable cv;
	int arrived = 0;
	unsigned generation = 0;
	std::vector<backend::half_t> emb;

	void barrier( int parties ) {
		std::unique_lock<std::mutex> lk( mu );
		const unsigned gen = generation;
		if ( ++arrived == parties ) {
			arrived = 0;
			++generation;
			cv.notify_all();
		}
		else cv.wait( lk, [&] { return generation != gen; } );
	}
};

PleHostShare& ple_share() {
	static PleHostShare share;
	return share;
}

} // namespace


// The host part of the n-gram rows: the token history, then this rank's share of the rows (row r by rank r % tp) decoded into dst, D halves a row
void Qwen4ExpPipeline::ple_decode( const pod::BatchRows& rows, int m, backend::half_t* dst ) {
	auto& table = ngram_table();
	ENGINE_ASSERT( table.is_open() && static_cast<int>( host_tokens_.size() ) >= m, "Qwen4ExpPipeline: n-gram table or token ids missing" );
	const int eos = kPleEos;
	const int D = config_.ple_embed_dim;
	for ( int r = 0; r < m; ++r ) hist_tok_[rows.slot[r]][rows.pos[r]] = host_tokens_[r];
	const int RD = table.row_dim();
	std::vector<float> row( RD );
	const int NH = table.num_heads();
	std::vector<uint64_t> all_uids( static_cast<size_t>( m ) * NH );
	// this rank's rows: every row id first, their pages requested together (a cold row is a random NVMe read), then the decode
	for ( int r = ( tp_ > 1 ? rank_ : 0 ); r < m; r += ( tp_ > 1 ? tp_ : 1 ) ) {
		const int slot = rows.slot[r], pos = rows.pos[r];
		// the token s positions back, the eos id from the first eos back (or before position 0) on: n-grams never span an eos
		int64_t tokens[8];
		bool cut = false;
		tokens[0] = hist_tok_[slot][pos];
		for ( int s = 1; s < table.ngram_size(); ++s ) {
			tokens[s] = !cut && pos - s >= 0 ? hist_tok_[slot][pos - s] : eos;
			cut = cut || tokens[s] == eos;
		}
		table.row_ids( tokens, all_uids.data() + static_cast<size_t>( r ) * NH );
		for ( int h = 0; h < NH; ++h ) table.prefetch_row( all_uids[static_cast<size_t>( r ) * NH + h] );
	}
	for ( int r = ( tp_ > 1 ? rank_ : 0 ); r < m; r += ( tp_ > 1 ? tp_ : 1 ) ) {
		const uint64_t* uids = all_uids.data() + static_cast<size_t>( r ) * NH;
		for ( int h = 0; h < NH; ++h ) {
			table.decode_row( uids[h], h, row.data() );
			for ( int i = 0; i < RD; ++i ) dst[static_cast<size_t>( r ) * D + static_cast<size_t>( h ) * RD + i] = backend::from_float_half( row[i] );
		}
	}
}

void Qwen4ExpPipeline::ple_prepare( const pod::BatchRows& rows, int m, backend::stream_t stream ) {
	static const bool timing = runtime::options().ple_log;
	const bool timed = timing && rank_ == 0;
	PleTimes::clock::time_point t[5];
	if ( timed ) t[0] = PleTimes::clock::now();
	const int D = config_.ple_embed_dim;
	std::vector<backend::half_t> emb( tp_ > 1 ? 0 : static_cast<size_t>( m ) * D );
	auto& share = ple_share();
	if ( tp_ > 1 && share.emb.size() < static_cast<size_t>( pod::MAX_ROWS ) * D ) {
		// Sized once, before any rank writes: the first barrier below also publishes the size
		std::lock_guard<std::mutex> lk( share.mu );
		if ( share.emb.size() < static_cast<size_t>( pod::MAX_ROWS ) * D ) share.emb.resize( static_cast<size_t>( pod::MAX_ROWS ) * D );
	}
	backend::half_t* shared_emb = tp_ > 1 ? share.emb.data() : emb.data();
	ple_decode( rows, m, shared_emb );
	if ( timed ) t[1] = PleTimes::clock::now();
	if ( tp_ > 1 ) share.barrier( tp_ );   // every rank's rows are in
	if ( timed ) t[2] = PleTimes::clock::now();
	backend::memcpy_async( ple_emb_.data, shared_emb, static_cast<size_t>( m ) * D * sizeof( backend::half_t ), backend::Copy::H2D, stream );
#if !ENGINE_HOST_COPY_AT_CALL
	backend::stream_sync( stream );   // the host buffer is reused by the next call
#endif
	if ( timed ) t[3] = PleTimes::clock::now();
	if ( tp_ > 1 ) share.barrier( tp_ );   // every rank has copied it
	if ( timed ) {
		t[4] = PleTimes::clock::now();
		ple_times().add( m, t );
	}
}

// A prefill window's n-gram rows: every chunk's host part back to back (while the device runs the layers before the PLE layer), then one upload
void Qwen4ExpPipeline::ple_prepare_window( const int* tokens, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream ) {
	const int D = config_.ple_embed_dim, total = off[n];
	auto& share = ple_share();
	{
		std::lock_guard<std::mutex> lk( share.mu );
		if ( share.emb.size() < static_cast<size_t>( total ) * D ) share.emb.resize( static_cast<size_t>( total ) * D );
	}
	if ( tp_ > 1 ) share.barrier( tp_ );   // sized before any rank writes
	for ( int c = 0; c < n; ++c ) {
		host_tokens_.assign( tokens + off[c], tokens + off[c] + chunks[c].count );
		ple_decode( chunks[c], chunks[c].count, share.emb.data() + static_cast<size_t>( off[c] ) * D );
	}
	if ( tp_ > 1 ) share.barrier( tp_ );   // every rank's rows are in
	backend::memcpy_async( ple_emb_.data, share.emb.data(), static_cast<size_t>( total ) * D * sizeof( backend::half_t ), backend::Copy::H2D, stream );
#if !ENGINE_HOST_COPY_AT_CALL
	backend::stream_sync( stream );   // the host buffer is reused by the next call
#endif
	if ( tp_ > 1 ) share.barrier( tp_ );   // every rank has copied it
}

void Qwen4ExpPipeline::ple_forward( int m, backend::stream_t stream ) {
	flush_apply( m, stream );
	const int H = config_.hidden_size, hc = config_.hc_mult;
	if ( m > pod::MAX_BATCH ) {
		// Prefill rows: the dense fp16 projections as tensor-core GEMMs at the full row capacity (one tile size and split, so a row does not depend on the chunking);
		// the plain GEMV behind Linear::forward takes 20 ms per 512-row chunk here, but a verify block (up to MAX_BATCH rows) is cheaper on it than a 512-row GEMM
		const int R = gemm_rows( m ), H = config_.hidden_size, hc = config_.hc_mult;
		engine::modules::Vision::dense_gemm( ple_emb_.ptr<const backend::half_t>(), ple_.key_proj.w0.ptr<const backend::half_t>(), ple_key_.ptr<backend::half_t>(), R, hc * H, config_.ple_embed_dim, stream );
		engine::modules::Vision::dense_gemm( ple_emb_.ptr<const backend::half_t>(), ple_.value_proj.w0.ptr<const backend::half_t>(), ple_value_.ptr<backend::half_t>(), R, H, config_.ple_embed_dim, stream );
	}
	else {
		engine::modules::Linear::forward( ple_emb_, ple_.key_proj, ple_key_, stream );
		engine::modules::Linear::forward( ple_emb_, ple_.value_proj, ple_value_, stream );
	}
	dump_train_input( 1, ple_key_.data, m, hc * H, ple_value_.data, H, stream );
	engine::modules::PLE::gate_and_norm( ple_key_.ptr<const backend::half_t>(), ple_value_.ptr<const backend::half_t>(), streams_.ptr<const float>(),
		ple_.norm_key.ptr<const backend::half_t>(), ple_.norm_query.ptr<const backend::half_t>(), ple_.norm_conv.ptr<const backend::half_t>(),
		ple_gated_, ple_normed_, m, H, hc, config_.rms_norm_eps, 1.0f / std::sqrt( static_cast<float>( H ) ), stream );
	engine::modules::PLE::conv_apply( ple_normed_, ple_.conv_w.ptr<const backend::half_t>(), ple_ring_, d_rows_, ple_gated_, streams_.ptr<float>(), m, hc * H, 3, stream );
	engine::modules::PLE::ring_update( ple_normed_, ple_ring_, d_rows_, m, hc * H, stream );
}

void Qwen4ExpPipeline::shared_expert( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t sh_stream, bool defer_shared ) {
	const int H = config_.hidden_size;
	// one launch for gate and up (on the side stream beside the routed experts when it overlaps: the fused MoE kernels use no trellis workspace)
	bool fused_sh = false;
	if ( !lora_ ) {
		const pod::LinearWeight* ws[2] = { &lw.shared_gate, &lw.shared_up };
		pod::TensorView* outs[2] = { &sh_gate_buf_, &sh_up_buf_ };
		fused_sh = trellis_multi( mixed_, 2, ws, outs, sh_stream );
	}
	if ( !fused_sh ) {
		engine::modules::Linear::forward( mixed_, lw.shared_gate, sh_gate_buf_, sh_stream );
		engine::modules::Linear::forward( mixed_, lw.shared_up, sh_up_buf_, sh_stream );
	}
	if ( lora_ ) {
		lora_site( lora_->sh_gate, mixed_.data, sh_gate_buf_.data, m, sh_stream, true );
		lora_site( lora_->sh_up, mixed_.data, sh_up_buf_.data, m, sh_stream, true );
	}
	engine::modules::SwiGLU::forward( sh_gate_buf_, sh_up_buf_, sh_inter_buf_, sh_stream );
	hessian( hess_layer_, 3, sh_inter_buf_.data, config_.shared_intermediate, m, sh_stream );
	engine::modules::Linear::forward( sh_inter_buf_, lw.shared_down, sh_out_, sh_stream );
	if ( lora_ ) lora_site( lora_->sh_down, sh_inter_buf_.data, sh_out_.data, m, sh_stream, true );
	// the fused all-reduce adds gate * shared output when it reduces y_, so only the gate is computed here (beside the experts)
#if ENGINE_BACKEND_CUDA
	if ( defer_shared ) engine::modules::GatedResidual::shared_gate( mixed_.ptr<const backend::half_t>(), lw.shared_expert_gate.ptr<const backend::half_t>(), sh_gate_.ptr<float>(), m, H, sh_stream );
#else
	( void ) defer_shared;
	( void ) H;
#endif
}

void Qwen4ExpPipeline::moe_route( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream, engine::modules::MoERouter::Dispatch* dispatch ) {
	const int li = ( &lw >= layers_.data() && &lw < layers_.data() + layers_.size() ) ? static_cast<int>( &lw - layers_.data() ) : -1;
	engine::modules::MoERouter::route_softmax_topk( mixed_, lora_ && lora_->router.data ? lora_->router : lw.router, topk_idx_, topk_w_, config_.hidden_size, config_.num_experts, config_.top_k, stream, m,
		dispatch, false, keep_.mask( li ), d_rows_, keep_.mask_stride(), keep_.counts( li ), keep_.active(), keep_.counts_stride() );
	if ( &lw == &layers_[0] ) trace_route( 700, m, stream );
	dump_route_rows( lw, m, stream );
	dump_router( m, stream );
	dump_router_logits( lw, m, stream );
	replay_routes( m, stream );
}

bool Qwen4ExpPipeline::moe_forward( const Qwen4ExpLayerWeights& lw, int m, backend::stream_t stream, bool defer_shared ) {
	const int H = config_.hidden_size;
	// sliced experts (expert_shard): every rank all experts, a slice of each, and its slice of the shared expert
	const bool sliced = lw.experts.sliced;
	const int per_rank = lw.experts.num_local_experts, e_beg = sliced ? 0 : rank_ * per_rank;
	// Decode rows with the shared expert routed (moe_shared_routed): one more route a row, filled and run by the expert kernels of the rank that drew
	// the fewest distinct experts (sliced: of every rank, at any decode rows; the router's dispatch up to its fused rows)
	const bool sh_routed = lw.experts.shared_ptrs != nullptr && !lora_ && !seq_rows( m ) && m <= pod::MAX_BATCH && !tier_.active() && runtime::options().route_rows.empty() &&
		( sliced || engine::modules::MoERouter::shared_route_ok( m, H, config_.num_experts, config_.top_k ) );
	// Decode rows on CUDA: the shared expert (rank 0) runs on a side stream beside the router and the fused MoE kernels; neither side touches the
	// other's scratch (the fused kernels use no trellis workspace), and the gated add waits for both
	const bool overlap = !sh_routed && ( rank_ == 0 || sliced ) && side_stream_ != nullptr && engine::modules::MoE::fused_decode( lw.experts, moe_scratch_, m );
	backend::stream_t sh_stream = overlap ? side_stream_ : stream;
	if ( overlap ) backend::stream_fork( stream, sh_stream );
	if ( ( rank_ == 0 || sliced ) && !sh_routed ) shared_expert( lw, m, sh_stream, defer_shared );
	// Grouped NVFP4 decode rows (2 or more; resident experts): the router's launch builds the expert dispatch too
	engine::modules::MoERouter::Dispatch dispatch;
	const bool want_disp = lw.experts.type == pod::QuantType::NVFP4 && m >= 2 && !seq_rows( m ) && !tier_.active();
	if ( want_disp ) dispatch = { moe_scratch_.nv_disp, e_beg, per_rank, lw.experts.heat };
	if ( sh_routed ) {
		const int li = ( &lw >= layers_.data() && &lw < layers_.data() + layers_.size() ) ? static_cast<int>( &lw - layers_.data() ) : -1;
		engine::modules::MoERouter::route_softmax_topk( mixed_, lw.router, sh_route_idx_, sh_route_w_, H, config_.num_experts, config_.top_k, stream, m,
			want_disp ? &dispatch : nullptr, true, keep_.mask( li ), d_rows_, keep_.mask_stride(), keep_.counts( li ), keep_.active(), keep_.counts_stride() );
	}
	else moe_route( lw, m, stream, want_disp ? &dispatch : nullptr );
	// Plain SiLU gating (no swiglu limit): act_limit 0
	// A prefill chunk reads the layer's cold experts from device scratch, copied a layer ahead (the tier's explicit copy; reading them from host memory per
	// tile of rows re-reads every cold expert once per tile)
	const int tier_li = ( &lw >= layers_.data() && &lw < layers_.data() + layers_.size() ) ? static_cast<int>( &lw - layers_.data() ) : -1;
	const bool staged = seq_rows( m ) && tier_li >= 0 && tier_.prefill_staging() && tier_.stage_begin( tier_li, stream );
	if ( staged && tier_li + 1 < tier_layers_ ) tier_.stage_prefetch( tier_li + 1, stream );
	const bool on_cpu = cpu_.usable( tier_, tier_li, m );
	if ( on_cpu ) engine::modules::CpuExperts::post( mixed_.ptr<const backend::half_t>(), topk_idx_, topk_w_, m, config_.top_k, H, e_beg, e_beg + per_rank,
		tier_.layers[tier_li].cpu_owner_dev, cpu_.frac, lw.experts.heat, cpu_.mb, cpu_.ctl, tier_li, stream );
	engine::modules::MoE::forward( mixed_, lw.experts, sh_routed ? sh_route_idx_ : topk_idx_, sh_routed ? sh_route_w_ : topk_w_, y_, e_beg,
		e_beg + per_rank, moe_scratch_, 0.0f, stream, dispatch.built, sh_routed ? lw.shared_expert_gate.ptr<const backend::half_t>() : nullptr );
	if ( on_cpu ) engine::modules::CpuExperts::wait_add( y_.ptr<backend::half_t>(), m, H, cpu_.mb, cpu_.ctl, stream );
	if ( staged ) tier_.stage_end( tier_li, stream );
	if ( overlap ) backend::stream_join( stream, sh_stream );
	if ( ( rank_ == 0 || sliced ) && !defer_shared && !sh_routed ) {
		engine::modules::GatedResidual::add_sigmoid_gated( y_.ptr<backend::half_t>(), sh_out_.ptr<const backend::half_t>(), mixed_.ptr<const backend::half_t>(),
			lw.shared_expert_gate.ptr<const backend::half_t>(), m, H, stream );
	}
	return sh_routed;
}

// ---- Looped core (loop_dir) ---------------------------------------------------------------------------------------------------------------

// loop_dir holds the merged adapter (ckpt_final.safetensors and ckpt_final.json, or one version 3 pair under another name). The extra passes' GDN state and KV are virtual layers after the trunk's
void Qwen4ExpPipeline::loop_init( pod::MemoryArena& arena, int* extra_linear, int* extra_attn ) {
	const std::string& dir = runtime::options().loop_dir;
	if ( dir.empty() ) return;
	const int T = std::max( 1, runtime::options().loop_passes );
	auto ad = std::make_unique<engine::loop::Adapter>();
	std::string err;
	std::string stem;
	ENGINE_ASSERT( engine::loop::load_qwen4_exp_dir( dir, T, *ad, &err, &stem ), ( "Qwen4ExpPipeline: loop_dir: " + err ).c_str() );
	if ( runtime::options().loop_zero ) engine::loop::zero_extra_passes( *ad );
	const int H = config_.hidden_size, hc = config_.hc_mult, R = pod::MAX_ROWS;
	ENGINE_ASSERT( ad->hidden == H && ad->hc == hc && ad->core_end <= config_.num_layers && ad->core_start > config_.ple_layer, "Qwen4ExpPipeline: the loop adapter does not fit this model" );
	ENGINE_ASSERT( !steer_.on(), "Qwen4ExpPipeline: a looped core runs without steering" );
	int nlin = 0, nattn = 0, total_lin = 0, total_attn = 0;
	for ( int L = 0; L < config_.num_layers; ++L ) {
		const bool full = config_.is_full_attention( L );
		( full ? total_attn : total_lin )++;
		if ( L >= ad->core_start && L < ad->core_end ) ( full ? nattn : nlin )++;
	}
	loop_.on = true;
	loop_.passes = T;
	loop_.core0 = ad->core_start;
	loop_.core1 = ad->core_end;
	loop_.nlin = nlin;
	loop_.nattn = nattn;
	loop_.lin_base = total_lin;
	loop_.attn_base = total_attn;
	loop_.rank = ad->entry.rank;
	loop_.cd_omega = static_cast<float>( runtime::options().loop_cd_omega );
	loop_.cd_groups = ad->cd_mode == engine::loop::CdMode::PerStream ? hc : 1;
	loop_.s_hat_rms = !ad->entry.s_hat_mul_ref_rms;
	loop_.delta_rms = ad->delta_rms_match;
	*extra_linear = ( T - 1 ) * nlin;
	*extra_attn = ( T - 1 ) * nattn;
	const size_t n = static_cast<size_t>( R ) * hc * H;
	if ( T > 1 ) {
		loop_.anchor = static_cast<float*>( engine::core::arena_alloc( arena, n * sizeof( float ) ) );
		loop_.sprev = static_cast<float*>( engine::core::arena_alloc( arena, n * sizeof( float ) ) );
		if ( T > 2 && ad->cd_ref_first && loop_.cd_omega != 0.0f ) loop_.sfirst = static_cast<float*>( engine::core::arena_alloc( arena, n * sizeof( float ) ) );
		loop_.scratch = static_cast<float*>( engine::core::arena_alloc( arena, engine::modules::Loop::entry_flat_scratch_floats( hc, H, ad->entry.rank ) * sizeof( float ) ) );
	}
	loop_.lora_main = static_cast<float*>( engine::core::arena_alloc( arena, engine::modules::Loop::lora_scratch_floats( R, 128 ) * sizeof( float ) ) );
	loop_.lora_side = static_cast<float*>( engine::core::arena_alloc( arena, engine::modules::Loop::lora_scratch_floats( R, 128 ) * sizeof( float ) ) );
	loop_.host = std::move( ad );
	if ( rank_ == 0 )
		LOG_INFO( "[loop] core layers %d-%d x %d passes (%s): %d GDN and %d attention layers of extra state, %.0f MiB of stream buffers\n", loop_.core0, loop_.core1 - 1, T, stem.c_str(),
			*extra_linear, *extra_attn, T > 1 ? 2.0 * n * sizeof( float ) / 1048576.0 : 0.0 );
}

// The adapter's tensors on the device, this rank's slices of the sharded sites; the router and the GDN gate projections carry their LoRA folded into per-pass copies
void Qwen4ExpPipeline::loop_upload( backend::stream_t stream ) {
	using engine::loop::Lora;
	const auto& ad = *loop_.host;
	const int tp = tp_, hd = config_.head_dim, H = config_.hidden_size, hc = config_.hc_mult, D = hc * H, qh = q_heads_, kvh = kv_heads_;
	auto up = [&]( const std::vector<float>& v ) {
		float* d = static_cast<float*>( engine::core::arena_alloc( *arena_, v.size() * sizeof( float ) ) );
		backend::memcpy_sync( d, v.data(), v.size() * sizeof( float ), backend::Copy::H2D );
		return static_cast<const float*>( d );
	};
	using Span = std::pair<int, int>;
	// rows [a0, a0 + an) of A, the column spans of B (concatenated)
	auto slice = [&]( const Lora& l, int pass, int a0, int an, const std::vector<Span>& cols ) {
		LoopLora o;
		if ( an < 0 ) an = l.in;
		int bn = 0;
		for ( const Span& c : cols ) bn += c.second;
		if ( cols.empty() ) bn = l.out;
		const std::vector<float> a( l.a.begin() + static_cast<size_t>( a0 ) * l.rank, l.a.begin() + static_cast<size_t>( a0 + an ) * l.rank );
		const std::vector<float>& bf = l.b_for( pass );
		std::vector<float> b( static_cast<size_t>( l.rank ) * bn );
		for ( int j = 0; j < l.rank; ++j ) {
			size_t at = 0;
			if ( cols.empty() ) { for ( int c = 0; c < l.out; ++c ) b[static_cast<size_t>( j ) * bn + at++] = bf[static_cast<size_t>( j ) * l.out + c]; }
			else for ( const Span& c : cols )
				for ( int q = 0; q < c.second; ++q ) b[static_cast<size_t>( j ) * bn + at++] = bf[static_cast<size_t>( j ) * l.out + c.first + q];
		}
		o.a = up( a ); o.b = up( b ); o.in = an; o.rank = l.rank; o.out = bn;
		return o;
	};
	const int kv_slice = tp >= 2 ? rank_ / ( tp / 2 ) : 0;
	const int qkv_q = config_.gdn_qk() / tp, qkv_k = config_.gdn_qk() / tp, qkv_v = config_.gdn_v() / tp, z_n = config_.gdn_v() / tp;
	auto fold_half = [&]( const pod::TensorView& base, const std::vector<float>& delta ) {   // base + delta, fp16, same shape
		const size_t n = static_cast<size_t>( base.shape[0] ) * base.shape[1];
		std::vector<backend::half_t> w( n );
		backend::memcpy_sync( w.data(), base.data, n * sizeof( backend::half_t ), backend::Copy::D2H );
		for ( size_t i = 0; i < n; ++i ) w[i] = backend::from_float_half( backend::to_float( w[i] ) + delta[i] );
		int shape[2] = { static_cast<int>( base.shape[0] ), static_cast<int>( base.shape[1] ) };
		pod::TensorView t = engine::core::arena_alloc_tensor( *arena_, pod::DType::FP16, shape, 2 );
		backend::memcpy_sync( t.data, w.data(), n * sizeof( backend::half_t ), backend::Copy::H2D );
		return t;
	};
	auto build = [&]( const std::map<std::string, Lora>& sites, int layer, int pass ) {
		LoopLayer w;
		const auto find = [&]( const std::string& sub ) -> const Lora* {
			const auto it = sites.find( "layers." + std::to_string( layer ) + "." + sub );
			return it == sites.end() ? nullptr : &it->second;
		};
		const auto& lw = layers_[layer];
		if ( const Lora* l = find( "self_attn.q_proj" ) ) w.q = slice( *l, pass, 0, -1, { { rank_ * qh * hd * 2, qh * hd * 2 } } );
		if ( const Lora* l = find( "self_attn.k_proj" ) ) w.k = slice( *l, pass, 0, -1, { { kv_slice * hd, kvh * hd } } );
		if ( const Lora* l = find( "self_attn.v_proj" ) ) w.v = slice( *l, pass, 0, -1, { { kv_slice * hd, kvh * hd } } );
		if ( const Lora* l = find( "self_attn.o_proj" ) ) w.o = slice( *l, pass, rank_ * qh * hd, qh * hd, {} );
		if ( const Lora* l = find( "linear_attn.in_proj_qkv" ) )
			w.qkv = slice( *l, pass, 0, -1, { { rank_ * qkv_q, qkv_q }, { config_.gdn_qk() + rank_ * qkv_k, qkv_k }, { 2 * config_.gdn_qk() + rank_ * qkv_v, qkv_v } } );
		if ( const Lora* l = find( "linear_attn.in_proj_z" ) ) w.z = slice( *l, pass, 0, -1, { { rank_ * z_n, z_n } } );
		if ( const Lora* l = find( "linear_attn.out_proj" ) ) w.out = slice( *l, pass, rank_ * z_n, z_n, {} );
		for ( int which = 0; which < 2; ++which ) {   // in_proj_a, in_proj_b: W[o, i] += sum_j B[j, o0 + o] A[i, j]
			const Lora* l = find( which == 0 ? "linear_attn.in_proj_a" : "linear_attn.in_proj_b" );
			if ( !l ) continue;
			const pod::TensorView& base = which == 0 ? lw.in_proj_a : lw.in_proj_b;
			const int rows = static_cast<int>( base.shape[0] ), cols = static_cast<int>( base.shape[1] ), o0 = rank_ * rows;
			const std::vector<float>& bf = l->b_for( pass );
			std::vector<float> delta( static_cast<size_t>( rows ) * cols, 0.0f );
			for ( int o = 0; o < rows; ++o )
				for ( int i = 0; i < cols; ++i ) {
					float acc = 0.0f;
					for ( int j = 0; j < l->rank; ++j ) acc += bf[static_cast<size_t>( j ) * l->out + o0 + o] * l->a[static_cast<size_t>( i ) * l->rank + j];
					delta[static_cast<size_t>( o ) * cols + i] = acc;
				}
			( which == 0 ? w.in_a : w.in_b ) = fold_half( base, delta );
		}
		if ( const Lora* l = find( "mlp.gate" ) ) {   // the router [hidden, experts]: W[h, e] += sum_j A[h, j] B[j, e]
			const int rows = static_cast<int>( lw.router.shape[0] ), cols = static_cast<int>( lw.router.shape[1] );
			const std::vector<float>& bf = l->b_for( pass );
			std::vector<float> delta( static_cast<size_t>( rows ) * cols, 0.0f );
			for ( int h = 0; h < rows; ++h )
				for ( int j = 0; j < l->rank; ++j ) {
					const float av = l->a[static_cast<size_t>( h ) * l->rank + j];
					for ( int e = 0; e < cols; ++e ) delta[static_cast<size_t>( h ) * cols + e] += av * bf[static_cast<size_t>( j ) * l->out + e];
				}
			w.router = fold_half( lw.router, delta );
		}
		if ( rank_ == 0 ) {
			if ( const Lora* l = find( "mlp.shared_expert.gate_proj" ) ) w.sh_gate = slice( *l, pass, 0, -1, {} );
			if ( const Lora* l = find( "mlp.shared_expert.up_proj" ) ) w.sh_up = slice( *l, pass, 0, -1, {} );
			if ( const Lora* l = find( "mlp.shared_expert.down_proj" ) ) w.sh_down = slice( *l, pass, 0, -1, {} );
		}
		return w;
	};
	const int nc = loop_.core1 - loop_.core0;
	// coda layers that carry LoRAs: the leading ones of the coda
	int coda_n = 0;
	for ( const auto& kv : ad.coda ) coda_n = std::max( coda_n, std::atoi( kv.first.c_str() + 7 ) - loop_.core1 + 1 );
	for ( int l = loop_.core1; l < loop_.core1 + coda_n; ++l ) loop_.coda.push_back( build( ad.coda, l, 1 ) );
	if ( loop_.passes > 1 ) {
		for ( int p = 1; p < loop_.passes; ++p )
			for ( int l = loop_.core0; l < loop_.core1; ++l ) loop_.core.push_back( build( ad.core, l, p ) );
		loop_.norm_s = up( ad.entry.norm_s );
		loop_.norm_a = up( ad.entry.norm_a );
		loop_.ea = up( *ad.entry.pass[0].a );
		loop_.eb = up( *ad.entry.pass[0].b );
		for ( const auto& e : ad.entry.pass ) loop_.entry.push_back( { up( e.gs_tanh ), up( e.gm ) } );
		loop_.mixer.resize( nc );
		for ( const auto& kv : ad.mixers ) {
			LoopMixer& mx = loop_.mixer[kv.first - loop_.core0];
			mx.norm = up( kv.second.norm );
			mx.a = up( *kv.second.a );
			mx.b = up( *kv.second.b );
			for ( const auto& g : kv.second.gamma ) mx.gamma.push_back( up( g ) );
			for ( const auto& k : kv.second.one_plus_dkappa ) mx.opk.push_back( up( k ) );
		}
	}
	(void) D;
	if ( rank_ == 0 ) LOG_INFO( "[loop] adapter on the device: %zu extra-pass layers, %zu coda layers with LoRAs, %zu mixers\n", loop_.core.size(), loop_.coda.size(), ad.mixers.size() );
	loop_.host.reset();
}

void Qwen4ExpPipeline::lora_site( const LoopLora& l, const void* x, void* y, int m, backend::stream_t stream, bool side ) {
	if ( !l.valid() ) return;
	engine::modules::Loop::lora_add( static_cast<const backend::half_t*>( x ), l.a, l.b, static_cast<backend::half_t*>( y ), side ? loop_.lora_side : loop_.lora_main, m, l.in, l.rank, l.out, stream );
}

// The looped layers: pass 0 as the stock model, then each extra pass from the workspace entry of the anchor and the previous pass's exit, a mixer before every layer.
// The entry and the mixers rewrite the streams, so the site before each of them must not hand the next site pre-normed streams (next_norm = null) and the pending
// gated add is flushed first
void Qwen4ExpPipeline::core_passes( int m, backend::stream_t stream, int& linear_idx, int& attn_idx ) {
	const int H = config_.hidden_size, hc = config_.hc_mult, nc = loop_.core1 - loop_.core0, T = loop_.passes;
	const size_t bytes = static_cast<size_t>( m ) * hc * H * sizeof( float );
	flush_apply( m, stream );
	if ( T > 1 ) backend::memcpy_async( loop_.anchor, streams_.data, bytes, backend::Copy::D2D, stream );
	const int lin0 = linear_idx, attn0 = attn_idx;
	for ( int p = 0; p < T; ++p ) {
		tap_pass0_ = p == 0;   // the drafter was trained on the stock model's features: taps inside the core read pass 0
		if ( p > 0 ) {
			const auto& g = loop_.entry[p - 1];
			engine::modules::Loop::entry_flat( loop_.anchor, loop_.sprev, streams_.ptr<float>(), loop_.norm_s, loop_.norm_a, loop_.ea, loop_.eb, g.gs, g.gm, loop_.scratch, m, hc, H,
				loop_.rank, config_.rms_norm_eps, loop_.s_hat_rms, loop_.delta_rms, stream );
		}
		int li = p == 0 ? lin0 : loop_.lin_base + ( p - 1 ) * loop_.nlin, ai = p == 0 ? attn0 : loop_.attn_base + ( p - 1 ) * loop_.nattn;
		for ( int L = loop_.core0; L < loop_.core1; ++L ) {
			auto& lw = layers_[L];
			lora_ = p > 0 ? &loop_.core[( p - 1 ) * nc + ( L - loop_.core0 )] : nullptr;
			if ( p > 0 && loop_.mixer[L - loop_.core0].norm ) {
				const LoopMixer& mx = loop_.mixer[L - loop_.core0];
				flush_apply( m, stream );
				engine::modules::Loop::mixer( streams_.ptr<float>(), loop_.sprev, mx.norm, mx.a, mx.b, mx.gamma[p - 1], mx.opk[p - 1], loop_.scratch, m, hc, H, loop_.rank, config_.rms_norm_eps,
					loop_.delta_rms, stream );
			}
			attn_site( lw, lw.is_full_attention ? ai++ : li++, L, m, stream, lw.mlp_hc.norm.ptr<const backend::half_t>() );
			// the next site's pre-normed streams are only valid when nothing edits the streams in between
			const bool last = L + 1 == loop_.core1;
			const bool edits = p > 0 || ( last && p + 1 < T ) || ( last && p + 1 == T && T > 1 && loop_.cd_omega != 0.0f );
			const backend::half_t* next = nullptr;
			if ( !edits && !last ) next = layers_[L + 1].attn_hc.norm.ptr<const backend::half_t>();
			else if ( !edits && last && L + 1 != config_.ple_layer ) next = layers_[L + 1].attn_hc.norm.ptr<const backend::half_t>();
			mlp_site( lw, L, m, stream, next );
			if ( p == 0 ) publish_taps( L, m, stream );
			trace_rows( 600 + L, streams_.data, true, m, stream );
		}
		if ( p + 1 < T ) {
			flush_apply( m, stream );
			backend::memcpy_async( loop_.sprev, streams_.data, bytes, backend::Copy::D2D, stream );
			if ( p == 0 && loop_.sfirst ) backend::memcpy_async( loop_.sfirst, streams_.data, bytes, backend::Copy::D2D, stream );
		}
	}
	tap_pass0_ = true;   // the site after the core reads the last core layer's boundary off the looped streams
	if ( T > 1 && loop_.cd_omega != 0.0f ) {   // the reference: pass 0's exit (loop_cd_ref first) or the previous pass's
		flush_apply( m, stream );
		engine::modules::Loop::loop_cd( streams_.ptr<float>(), loop_.sfirst ? loop_.sfirst : loop_.sprev, loop_.cd_omega, m, hc * H / loop_.cd_groups, loop_.cd_groups,
			config_.rms_norm_eps, stream );
	}
	lora_ = nullptr;
	linear_idx = lin0 + loop_.nlin;
	attn_idx = attn0 + loop_.nattn;
}

// Option keep: the slot decodes in its predicted set from now on; with the expert tier, every layer's slots then hold the selected slots' experts
// (the kept sets are equal shares of the ranks' experts, so a rank's part fits its slots when expert_cache covers 1 - keep_sparsity)
void Qwen4ExpPipeline::keep_select( int slot_id, backend::stream_t stream ) {
	if ( !keep_.on() ) return;
	backend::set_device( rank_ );
	keep_.select( slot_id, stream );
	if ( !tier_.active() ) {
		if ( runtime::options().expert_log && rank_ == 0 ) LOG_INFO( "[keep rank 0] slot %d: set %016llx\n", slot_id, static_cast<unsigned long long>( keep_.set_hash( slot_id ) ) );
		return;
	}
	const auto t0 = std::chrono::steady_clock::now();
	std::vector<uint8_t> want;
	int moved = 0, cold = 0;   // cold: wanted experts the slots could not hold (the selected slots' sets together exceed expert_cache)
	for ( int l = 0; l < tier_layers_; ++l ) {
		keep_.wanted( l, rank_ * tier_.experts, tier_.experts, want );
		moved += tier_.make_resident( l, want, stream );
		for ( int e = 0; e < tier_.experts; ++e ) cold += want[e] && tier_.layers[l].slot_of[e] < 0 ? 1 : 0;
	}
	if ( runtime::options().expert_log )
		LOG_INFO( "[keep rank %d] slot %d: set %016llx, %d experts moved in, %d wanted left cold, %.1f ms\n", rank_, slot_id, static_cast<unsigned long long>( keep_.set_hash( slot_id ) ),
			moved, cold, std::chrono::duration<double, std::milli>( std::chrono::steady_clock::now() - t0 ).count() );
}

bool Qwen4ExpPipeline::rebalance_experts( backend::stream_t stream ) {
	if ( !tier_.active() || keep_.on() ) return false;   // (keep: the selected sets decide the residency)
	backend::set_device( rank_ );
	tier_.reset_window();
	int moved = 0;
	for ( int l = 0; l < tier_layers_; ++l ) moved += tier_.rebalance( l, stream );
	if ( ++tier_.rebalances % 8 == 0 ) tier_.save_heat();
	if ( runtime::options().expert_log ) {
		LOG_INFO( "[experts rank %d] window hit rate %.3f over %llu routes, %d swaps (%llu total)\n", rank_, tier_.hit_rate(),
			static_cast<unsigned long long>( tier_.window_routes ), moved, static_cast<unsigned long long>( tier_.swaps ) );
	}
	return true;
}

void Qwen4ExpPipeline::hessian( int layer, int site, const void* x, int k, int m, backend::stream_t stream ) {
	if ( hess_.empty() || !hess_on_ || m <= pod::MAX_BATCH || layer < 0 ) return;
	HessianSite& hs = hess_[static_cast<size_t>( layer ) * 5 + site];
	if ( hs.h == nullptr ) return;
	ENGINE_ASSERT( hs.k == k, "Qwen4ExpPipeline::hessian: site width changed" );
	engine::modules::Hessian::accumulate( hs.h, static_cast<const backend::half_t*>( x ), m, k, stream );
	hs.rows += m;
}

// One file per site: int32 magic, int32 k, int64 rows, then k * k fp32 (x^T x summed over the rows)
void Qwen4ExpPipeline::hessian_dump() {
	if ( hess_.empty() ) return;
	const std::string& dir = runtime::options().hessian_dir;
	backend::stream_sync( nullptr );
	std::vector<float> host;
	for ( size_t i = 0; i < hess_.size(); ++i ) {
		const HessianSite& hs = hess_[i];
		if ( hs.h == nullptr || hs.rows == 0 ) continue;
		host.resize( static_cast<size_t>( hs.k ) * hs.k );
		backend::memcpy_sync( host.data(), hs.h, host.size() * sizeof( float ), backend::Copy::D2H );
		char path[512];
		std::snprintf( path, sizeof( path ), "%s/L%02d_s%d_r%d.f32", dir.c_str(), static_cast<int>( i / 5 ), static_cast<int>( i % 5 ), rank_ );
		if ( FILE* f = std::fopen( path, "wb" ) ) {
			const int32_t hdr[2] = { 0x48455353, hs.k };
			std::fwrite( hdr, sizeof( int32_t ), 2, f );
			std::fwrite( &hs.rows, sizeof( int64_t ), 1, f );
			std::fwrite( host.data(), sizeof( float ), host.size(), f );
			std::fclose( f );
		}
		else LOG_ERROR( "[RANK %d] hessian: cannot write %s\n", rank_, path );
	}
	LOG_INFO( "[RANK %d] hessians written to %s\n", rank_, dir.c_str() );
}

// The all-reduce of a sublayer's output y_ (after which the gated add is deferred into the next site's norm). With a ring, decode-sized rows and the next
// site's norm weight, one kernel reduces y_, adds it to the streams and writes the next site's normed streams; the next gr_mix then starts at the gate
// Whether site_reduce will run the fused all-reduce (so the shared expert's gated add can ride in it)
bool Qwen4ExpPipeline::fuses_site( int m, const backend::half_t* next_norm ) const {
#if ENGINE_BACKEND_CUDA
	static const bool fuse = runtime::options().gr_fuse && runtime::options().trace_layers.empty() &&
		runtime::options().hessian_dir.empty();
	return ring_ != nullptr && fuse && next_norm != nullptr && m <= ( hcx_scratch_ != nullptr ? kHcxRows : kGrDecodeRows ) && !apply_pending_;
#else
	return false;
#endif
}

void Qwen4ExpPipeline::site_reduce( int m, const backend::half_t* next_norm, backend::stream_t stream, bool shared_deferred ) {
	if ( !ring_ ) return;
#if ENGINE_BACKEND_CUDA
	if ( hcx_scratch_ != nullptr && fuses_site( m, next_norm ) && ring_->hc_site_fits( m, config_.hidden_size, config_.hc_rank ) ) {
		// the reduction and the next site's mix run as one kernel in that site's gr_mix
		hcx_pending_ = true;
		hcx_shared_ = shared_deferred;
		hcx_norm_ = next_norm;
		return;
	}
	if ( fuses_site( m, next_norm ) ) {
		ring_->all_reduce_gated_norm( y_, streams_.ptr<float>(), post_, next_norm, gr_scratch_, config_.hc_mult, config_.rms_norm_eps, stream,
			shared_deferred ? sh_out_.ptr<const backend::half_t>() : nullptr, sh_gate_.ptr<const float>() );
		normed_ready_ = true;
		return;
	}
#endif
	if ( row_own_ ) ring_->reduce_scatter_rows( y_, own_per_, stream );   // this rank's rows summed (it applies only those)
	else if ( m <= pod::MAX_ROWS ) ring_->all_reduce( y_, stream );
	else {
		// a prefill window's rows without row ownership: pieces of a chunk's rows, which one staging slot holds
		for ( int r0 = 0; r0 < m; r0 += pod::MAX_ROWS ) {
			pod::TensorView part = pod::make_tensor_2d( y_.ptr<backend::half_t>() + static_cast<size_t>( r0 ) * config_.hidden_size, pod::DType::FP16,
				MIN( pod::MAX_ROWS, m - r0 ), config_.hidden_size );
			ring_->all_reduce( part, stream );
		}
	}
}

void Qwen4ExpPipeline::attn_site( const Qwen4ExpLayerWeights& lw, int idx, int L, int m, backend::stream_t stream, const backend::half_t* next_norm ) {
	const int H = config_.hidden_size, hc = config_.hc_mult;
	gr_mix( lw.attn_hc, true, m, stream );
	hess_layer_ = L >= 0 ? L : config_.num_layers;   // the MTP block (L < 0) accumulates under the layer index after the last one
	hessian( hess_layer_, 0, mixed_.data, H, m, stream );
	if ( L >= 0 ) trace_rows( 100 + L, mixed_.data, false, m, stream );
	if ( L > 0 && tap_pass0_ ) publish_taps( L - 1, m, stream, true );   // the boundary after layer L - 1, as this site's mix
	if ( lw.is_full_attention ) attention_forward( lw, idx, m, stream );
	else gdn_forward( lw, idx, m, stream );
	site_reduce( m, next_norm, stream );
	if ( L >= 0 ) trace_rows( 200 + L, y_.data, false, m, stream );
	if ( !normed_ready_ && !hcx_pending_ ) defer_apply();   // a deferred hcx site applies the add itself
	if ( L >= 0 ) trace_rows( 300 + L, streams_.data, true, m, stream );
}

void Qwen4ExpPipeline::mlp_site( const Qwen4ExpLayerWeights& lw, int L, int m, backend::stream_t stream, const backend::half_t* next_norm ) {
	const int H = config_.hidden_size, hc = config_.hc_mult;
	gr_mix( lw.mlp_hc, true, m, stream );
	hess_layer_ = L >= 0 ? L : config_.num_layers;
	hessian( hess_layer_, 1, mixed_.data, H, m, stream );
	if ( L >= 0 ) trace_rows( 400 + L, mixed_.data, false, m, stream );
	const bool defer_shared = fuses_site( m, next_norm ) && !lw.experts.sliced;   // sliced: every rank adds its slice's share itself
	const bool sh_routed = moe_forward( lw, m, stream, defer_shared );
	site_reduce( m, next_norm, stream, defer_shared && rank_ == 0 && !sh_routed );
	if ( L >= 0 ) trace_rows( 500 + L, y_.data, false, m, stream );
	if ( !normed_ready_ && !hcx_pending_ ) defer_apply();   // a deferred hcx site applies the add itself
}

void Qwen4ExpPipeline::own_rows( int m ) {
#if ENGINE_BACKEND_CUDA
	static const bool rows_on = runtime::options().gr_rows && runtime::options().hessian_dir.empty() && runtime::options().trace_layers.empty();
#else
	constexpr bool rows_on = false;   // the CUDA collectives only
#endif
	row_own_ = rows_on && ring_ != nullptr && tp_ > 1 && m > ( hcx_scratch_ != nullptr ? kHcxRows : kGrDecodeRows ) && !steer_.on() && !loop_.on;
	if ( row_own_ ) {
		own_per_ = ( m + tp_ - 1 ) / tp_;
		own0_ = MIN( m, rank_ * own_per_ );
		own1_ = rank_ == tp_ - 1 ? m : MIN( m, own0_ + own_per_ );
	}
}

void Qwen4ExpPipeline::hcx_prof_dump() {
	if ( hcx_prof_ == nullptr || hcx_sites_ == 0 ) return;
	backend::set_device( rank_ );
	std::vector<unsigned long long> h( 256 * 32 );
	backend::memcpy_sync( h.data(), hcx_prof_, h.size() * sizeof( unsigned long long ), backend::Copy::D2H );
	const int n = MIN( hcx_sites_, 256 );
	// sites alternate: even ones follow an attention / GDN sublayer, odd ones an MLP sublayer; the time from a site's end to the next one's start
	// is this rank's sublayer
	for ( int par = 0; par < 2; ++par ) {
		double acc[2][11] = {}, gap = 0.0;
		int cnt = 0, ngap = 0;
		for ( int st = par; st < n; st += 2 ) {
			++cnt;
			for ( int blk = 0; blk < 2; ++blk ) {
				const unsigned long long* q = h.data() + st * 32 + blk * 16;
				for ( int k = 1; k <= 10; ++k ) acc[blk][k] += ( q[k] - q[0] ) / 1e3;
			}
			if ( st > 0 && h[( st - 1 ) * 32 + 10] != 0 && h[st * 32] > h[( st - 1 ) * 32 + 10] ) {
				gap += ( h[st * 32] - h[( st - 1 ) * 32 + 10] ) / 1e3;
				++ngap;
			}
		}
		std::string line;
		char buf[64];
		for ( int k = 1; k <= 10; ++k ) {
			std::snprintf( buf, sizeof( buf ), " M%d %.1f|%.1f", k, acc[0][k] / MAX( cnt, 1 ), acc[1][k] / MAX( cnt, 1 ) );
			line += buf;
		}
		LOG_INFO( "[hcx] rank %d, %d sites after %s (sublayer %.1f us), mean us from the kernel's start (block 0 | last):%s\n", rank_, cnt,
			par == 0 ? "attention / GDN" : "the MLP", gap / MAX( ngap, 1 ), line.c_str() );
	}
}

void Qwen4ExpPipeline::forward_body( int m, backend::stream_t stream ) {
	hcx_site_ = 0;
	const int H = config_.hidden_size, hc = config_.hc_mult;
	apply_pending_ = false;
	normed_ready_ = false;   // no site state crosses a forward (nor into a graph captured after one)
	hcx_pending_ = false;
	// Prefill chunks without readers of every row's streams mid-forward (steering, a looped core, layer traces / Hessians): row ownership (drafter taps
	// read the gathered mixed rows, or gather the streams first).
	// Each rank mixes its own rows of every gated residual; the sublayer outputs are reduce-scattered by row (instead of all-reduced) and the mixed rows
	// all-gathered (the same bytes over the links), the streams gathered whole before the PLE layer and after the last layer
	own_rows( m );
	dump_train_input( 0, embed_rows_.data, m, H, nullptr, 0, stream );
	engine::modules::GatedResidual::init_streams( embed_rows_.ptr<const backend::half_t>(), streams_.ptr<float>(), m, H, hc, stream );
	trace_rows( 1000, streams_.data, true, m, stream );
	int linear_idx = 0, attn_idx = 0;
	lora_ = nullptr;
	for ( int L = 0; L < config_.num_layers; ++L ) {
		auto& lw = layers_[L];
		if ( loop_.on ) {
			if ( L == loop_.core0 ) {
				core_passes( m, stream, linear_idx, attn_idx );
				L = loop_.core1 - 1;
				continue;
			}
			lora_ = L >= loop_.core1 && L - loop_.core1 < static_cast<int>( loop_.coda.size() ) ? &loop_.coda[L - loop_.core1] : nullptr;
		}
		if ( L == config_.ple_layer ) {
			if ( ple_rows_ ) ple_prepare( *ple_rows_, m, stream );
			if ( row_own_ ) {   // the PLE layer reads and updates every row's streams
				flush_apply( m, stream );
				ring_->all_gather_rows( streams_.data, static_cast<size_t>( hc ) * H * sizeof( float ), m, own_per_, stream );
			}
			ple_forward( m, stream );
			trace_rows( 800, streams_.data, true, m, stream );
		}
		attn_site( lw, lw.is_full_attention ? attn_idx++ : linear_idx++, L, m, stream, lw.mlp_hc.norm.ptr<const backend::half_t>() );
		// The next site is the next layer's attention, unless the PLE layer comes first (it changes the streams) or this is the last layer (the head's mixer follows)
		// A steered or captured layer edits the finished streams, so the fused all-reduce must not hand the next site pre-normed streams
		const bool steered = steer_.on() && ( steer_.index( L ) >= 0 || steer_.capture_dst( L ) != nullptr );
		const bool next_is_site = L + 1 < config_.num_layers && L + 1 != config_.ple_layer && !steered;
		mlp_site( lw, L, m, stream, next_is_site ? layers_[L + 1].attn_hc.norm.ptr<const backend::half_t>() : nullptr );
		if ( steered ) steer_layer( L, m, stream );
		publish_taps( L, m, stream );
		trace_rows( 600 + L, streams_.data, true, m, stream );
	}
	lora_ = nullptr;
	flush_apply( m, stream );
	if ( row_own_ ) {   // every row's streams for the head's mixer and the MTP head
		ring_->all_gather_rows( streams_.data, static_cast<size_t>( hc ) * H * sizeof( float ), m, own_per_, stream );
		row_own_ = false;
	}

	head_forward( m, stream );
}

// Final mixer (the gated residual without the post gate) collapses the streams into the head's input; every rank projects its vocabulary shard
void Qwen4ExpPipeline::head_forward( int m, backend::stream_t stream, int out_row0 ) {
	const int H = config_.hidden_size, hc = config_.hc_mult;
	if ( lm_mode_ == pod::BatchRows::LOGITS_NONE ) return;
	const int first = ( lm_mode_ == pod::BatchRows::LOGITS_LAST ) ? m - 1 : 0;
	const int n = ( lm_mode_ == pod::BatchRows::LOGITS_LAST ) ? 1 : m;
	engine::modules::GatedResidual::mix(
		streams_.ptr<const float>() + static_cast<size_t>( first ) * hc * H, final_mixer_.norm.ptr<const backend::half_t>(), final_mixer_.down.ptr<const backend::half_t>(),
		final_mixer_.up.ptr<const backend::half_t>(), nullptr, mixed_.ptr<backend::half_t>(), post_, gr_scratch_, n, H, hc, config_.hc_rank, config_.rms_norm_eps, stream,
		nullptr, nullptr, gr_row_invariant() );
	pod::TensorView hin = pod::make_tensor_2d( mixed_.ptr<backend::half_t>(), pod::DType::FP16, n, H );
	pod::TensorView lout = pod::make_tensor_2d( logits_.ptr<backend::half_t>() + static_cast<size_t>( out_row0 ) * lm_shard_cols_, pod::DType::FP16, n, lm_shard_cols_ );
	hessian( 0, 4, hin.data, H, n, stream );
	engine::modules::Linear::forward( hin, lm_head_, lout, stream );
	steer_.penalize( lout.ptr<backend::half_t>(), lm_shard_cols_, d_rows_, first, n, rank_ * lm_shard_real_cols_, lm_shard_real_cols_, stream );
}

// A prefill window: consecutive chunks of one slot, layer by layer, as one forward of all their rows except for the kernels that run along the
// sequence. Every gated residual, projection, norm, the shared and routed experts and the collectives run once over the window's rows (the
// row ownership split over the window, the experts on the tiled kernels); the GDN conv and scan, the QSA indexer and attention (with RoPE and
// the KV store) and the PLE layer run chunk by chunk, each with its chunk's rows on the device. A route's and a projection's results do not
// depend on the rows around them, so the logits match chunk-by-chunk prefill up to the GEMMs' tile choice. Only the last chunk's head runs
// (every chunk's for a scoring pass with glm_logit_rows); window_select hands a speculator's prompt pass each chunk's streams afterwards.
void Qwen4ExpPipeline::forward_window( const int* tokens, const pod::BatchRows* chunks, int n, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_ && window_ > 1 && n >= 1 && n <= window_, "Qwen4ExpPipeline::forward_window: no window configured" );
	backend::set_device( rank_ );
	const int H = config_.hidden_size, hc = config_.hc_mult, R = pod::MAX_ROWS;
	int off[17] = {};
	for ( int c = 0; c < n; ++c ) {
		ENGINE_ASSERT( chunks[c].count > pod::MAX_BATCH && chunks[c].count <= R, "Qwen4ExpPipeline::forward_window: chunk size out of range" );
		off[c + 1] = off[c] + chunks[c].count;
		win_rows_[c] = chunks[c].count;
		win_off_[c] = off[c];
	}
	win_n_ = n;
	per_row_ = false;
	const int total = off[n];
	const bool ple_dev = ple_device();
	void* const mixed0 = mixed_.data;
	void* const y0 = y_.data;
	float* const post0 = post_;
	int* const ti0 = topk_idx_;
	backend::half_t* const tw0 = topk_w_;
	// the window's views: every row of every chunk
	auto wide = [&]() {
		streams_.data = win_streams_;
		mixed_.data = win_mixed_;
		y_.data = win_y_;
		post_ = win_post_;
		topk_idx_ = win_topk_idx_;
		topk_w_ = win_topk_w_;
		set_rows( total );
		own_rows( total );
	};
	lm_mode_ = chunks[n - 1].logits_mode;
	last_rows_ = ( lm_mode_ == pod::BatchRows::LOGITS_NONE ) ? 0 : ( lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : chunks[n - 1].count );
	attn_tc_ = true;
	qsa_wide_ = false;
	ple_rows_ = nullptr;
	lora_ = nullptr;
	normed_ready_ = false;
	apply_pending_ = false;
	for ( int c = 0; c < n; ++c ) {
		embed_tokens( tokens + off[c], chunks[c].count, stream );
#if ENGINE_BACKEND_CUDA
		if ( ple_dev ) {   // the chunk's tokens into the slot's history (a prefill chunk: one slot, consecutive positions), gathered at the PLE layer
			for ( int r = 1; r < chunks[c].count; ++r ) ENGINE_ASSERT( chunks[c].slot[r] == chunks[c].slot[0] && chunks[c].pos[r] == chunks[c].pos[0] + r, "Qwen4ExpPipeline::forward_window: a chunk's rows are not one slot's consecutive positions" );
			engine::modules::PLE::history_span( d_token_ids_, chunks[c].slot[0], chunks[c].pos[0], chunks[c].count, d_hist_, config_.max_seq, stream );
		}
#endif
		engine::modules::GatedResidual::init_streams( embed_rows_.ptr<const backend::half_t>(), win_streams_ + static_cast<size_t>( off[c] ) * hc * H, chunks[c].count, H, hc, stream );
	}
	wide();
	int linear_idx = 0, attn_idx = 0;
	for ( int L = 0; L < config_.num_layers; ++L ) {
		auto& lw = layers_[L];
		if ( L == config_.ple_layer ) {
			// the PLE layer reads and updates every row's streams, chunk by chunk
			flush_apply( total, stream );
			if ( row_own_ ) ring_->all_gather_rows( win_streams_, static_cast<size_t>( hc ) * H * sizeof( float ), total, own_per_, stream );
			row_own_ = false;
			if ( !ple_dev ) ple_prepare_window( tokens, chunks, n, off, stream );
			void* const emb0 = ple_emb_.data;
			for ( int c = 0; c < n; ++c ) {
				const int m = window_chunk( chunks[c], stream );
				streams_.data = win_streams_ + static_cast<size_t>( off[c] ) * hc * H;
				set_rows( m );
				ple_emb_.data = static_cast<backend::half_t*>( emb0 ) + static_cast<size_t>( off[c] ) * config_.ple_embed_dim;
#if ENGINE_BACKEND_CUDA
				if ( ple_dev ) engine::modules::PLE::gather( ple_gt_, d_rows_, m, nullptr, d_hist_, config_.max_seq, ple_emb_.ptr<backend::half_t>(), stream );
#endif
				ple_forward( m, stream );
			}
			ple_emb_.data = emb0;
			wide();
		}
		const int idx = lw.is_full_attention ? attn_idx++ : linear_idx++;
		gr_mix( lw.attn_hc, true, total, stream );
		if ( L > 0 ) publish_taps_window( L - 1, true, chunks, n, off, stream );
		if ( lw.is_full_attention ) attention_window( lw, idx, chunks, n, off, stream );
		else gdn_window( lw, idx, chunks, n, off, stream );
		site_reduce( total, nullptr, stream );
		defer_apply();
		gr_mix( lw.mlp_hc, true, total, stream );
		// the router a chunk at a time (its kernels take up to MAX_ROWS rows), the experts over the window
		for ( int c = 0; c < n; ++c ) {
			mixed_.data = win_mixed_ + static_cast<size_t>( off[c] ) * H;
			topk_idx_ = win_topk_idx_ + static_cast<size_t>( off[c] ) * config_.top_k;
			topk_w_ = win_topk_w_ + static_cast<size_t>( off[c] ) * config_.top_k;
			set_rows( chunks[c].count );
			if ( keep_.on() ) window_chunk( chunks[c], stream );   // option keep: the router counts the routes by the rows' slots (d_rows_ holds the last chunk's)
			moe_route( lw, chunks[c].count, stream );
		}
		wide();
		const int per_rank = lw.experts.num_local_experts, e_beg = lw.experts.sliced ? 0 : rank_ * per_rank;
		engine::modules::MoE::forward( mixed_, lw.experts, topk_idx_, topk_w_, y_, e_beg, e_beg + per_rank, moe_scratch_, 0.0f, stream );
		if ( rank_ == 0 || lw.experts.sliced ) {   // sliced: every rank its slice of the shared expert
			shared_expert( lw, total, stream, false );
			engine::modules::GatedResidual::add_sigmoid_gated( y_.ptr<backend::half_t>(), sh_out_.ptr<const backend::half_t>(), mixed_.ptr<const backend::half_t>(),
				lw.shared_expert_gate.ptr<const backend::half_t>(), total, H, stream );
		}
		site_reduce( total, nullptr, stream );
		defer_apply();
		publish_taps_window( L, false, chunks, n, off, stream );
	}
	flush_apply( total, stream );
	if ( row_own_ ) ring_->all_gather_rows( win_streams_, static_cast<size_t>( hc ) * H * sizeof( float ), total, own_per_, stream );
	// The head over the last chunk (its streams and rows selected), the other views back on their own buffers; a scoring pass (every chunk
	// LOGITS_ALL, glm_logit_rows covering the window) keeps every chunk's logits, chunk c's from row off[c]
	mixed_.data = mixed0;
	y_.data = y0;
	post_ = post0;
	topk_idx_ = ti0;
	topk_w_ = tw0;
	apply_pending_ = false;
	row_own_ = false;
	bool all = true;
	for ( int c = 0; c < n; ++c ) all = all && chunks[c].logits_mode == pod::BatchRows::LOGITS_ALL;
	if ( all && n > 1 ) {
		ENGINE_ASSERT( total <= logit_rows_, "Qwen4ExpPipeline::forward_window: the logits of every row need glm_logit_rows covering the window" );
		for ( int c = 0; c < n; ++c ) {
			window_chunk( chunks[c], stream );
			streams_.data = win_streams_ + static_cast<size_t>( off[c] ) * hc * H;
			set_rows( chunks[c].count );
			head_forward( chunks[c].count, stream, off[c] );
		}
		last_rows_ = total;
		logits_.shape[0] = total;
		return;
	}
	window_chunk( chunks[n - 1], stream );
	streams_.data = win_streams_ + static_cast<size_t>( off[n - 1] ) * hc * H;
	set_rows( chunks[n - 1].count );
	head_forward( chunks[n - 1].count, stream );
}

// A window chunk's rows on the device for the kernels that run along the sequence
int Qwen4ExpPipeline::window_chunk( const pod::BatchRows& rows, backend::stream_t stream ) {
	const int m = rows.count;
	key_hint_ = rows.pos[m - 1] + 1;
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );
	return m;
}

// GDN sublayer of a window: the projections, gates and norms over every row, the conv and the scan chunk by chunk (the state carries over)
void Qwen4ExpPipeline::gdn_window( const Qwen4ExpLayerWeights& lw, int linear_idx, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream ) {
	const int k_heads = lin_k_heads_, v_heads = lin_v_heads_, channels = lin_channels_, hd = config_.linear_head_dim, total = off[n];
	engine::modules::Linear::forward( mixed_, lw.in_proj_z, z_buf_, stream );
	pod::TensorView gate_rows = pod::make_tensor_2d( gdn_gate_.ptr<float>(), pod::DType::FP32, total, v_heads );
	pod::TensorView beta_rows = pod::make_tensor_2d( gdn_beta_.ptr<float>(), pod::DType::FP32, total, v_heads );
	engine::modules::GDN::project_gates( mixed_, lw.in_proj_a, lw.in_proj_b, lw.A_log, lw.dt_bias, gate_rows, beta_rows, v_heads, config_.hidden_size, stream, total );
	engine::modules::Linear::forward( mixed_, lw.in_proj_qkv, qkv_buf_, stream );
	float* hist = state_.conv_history + static_cast<size_t>( linear_idx ) * channels * 3;
	float* layer_state = state_.gdn_states + static_cast<size_t>( linear_idx ) * v_heads * 128 * 128;
	static const bool chunked = runtime::options().gdn_chunked;
	for ( int c = 0; c < n; ++c ) {
		const int m = window_chunk( chunks[c], stream );
		const size_t r0 = static_cast<size_t>( off[c] );
		pod::TensorView qkv_rows = pod::make_tensor_2d( qkv_buf_.ptr<backend::half_t>() + r0 * channels, pod::DType::FP16, m, channels );
		pod::TensorView conv_rows = pod::make_tensor_2d( conv_out_.ptr<backend::half_t>() + r0 * channels, pod::DType::FP16, m, channels );
		pod::TensorView g_rows = pod::make_tensor_2d( gdn_gate_.ptr<float>() + r0 * v_heads, pod::DType::FP32, m, v_heads );
		pod::TensorView b_rows = pod::make_tensor_2d( gdn_beta_.ptr<float>() + r0 * v_heads, pod::DType::FP32, m, v_heads );
		pod::TensorView out_rows = pod::make_tensor_2d( gdn_out_.ptr<backend::half_t>() + r0 * v_heads * 128, pod::DType::FP16, m, v_heads * 128 );
		engine::modules::GDN::causal_conv1d_silu_tiled( qkv_rows, conv_rows, hist, lw.conv1d_w, channels, m, d_rows_, state_.slot_conv_floats, stream );
		engine::modules::GDN::l2_norm_heads( conv_rows, k_heads, hd, stream, false, m, channels );
		if ( chunked ) {
			engine::modules::GDN::recurrent_step_chunked( layer_state, conv_rows, g_rows, b_rows, out_rows, k_heads, v_heads, hd, m, d_rows_, state_.slot_gdn_floats,
				gdn_chunk_scratch_, stream );
		}
		else {
			engine::modules::GDN::recurrent_step_rows( layer_state, conv_rows, g_rows, b_rows, out_rows, k_heads, v_heads, hd, m, d_rows_, state_.slot_gdn_floats, nullptr,
				state_.slot_gdn_floats, 0, state_.d_snap_on, stream );
		}
	}
	pod::TensorView out_all = pod::make_tensor_2d( gdn_out_.ptr<backend::half_t>(), pod::DType::FP16, total, v_heads * 128 );
	pod::TensorView z_all = pod::make_tensor_2d( z_buf_.ptr<backend::half_t>(), pod::DType::FP16, total, v_heads * 128 );
	engine::modules::GDN::gated_rmsnorm( out_all, z_all, lw.linear_norm, v_heads, hd, stream, true, total );
	engine::modules::Linear::forward( gdn_out_, lw.out_proj, y_, stream );
}

// Attention sublayer of a window: the projections and head norms over every row; per chunk the QSA indexer (ring, pooled keys, selection), RoPE,
// the KV store and the attention (each chunk's queries see the keys of the chunks before it, stored by then)
void Qwen4ExpPipeline::attention_window( const Qwen4ExpLayerWeights& lw, int attn_idx, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream ) {
	using engine::modules::QSA;
	const pod::KVRef kv = kv_pool_.ref();
	const size_t kv_slot_stride = kv_pool_.slot_stride_elems;
	const int hd = config_.head_dim;
	static const bool qsa_off = runtime::options().qsa_off;
	static const bool qsa_tc = runtime::options().qsa_tc;
	engine::modules::Linear::forward( mixed_, lw.idx_qk_proj, qsa_qk_, stream );
	engine::modules::Linear::forward( mixed_, lw.k_proj, k_buf_, stream );
	engine::modules::RMSNorm::forward_heads( k_buf_, lw.k_norm, kv_heads_, hd, config_.rms_norm_eps, 1.0f, stream );
	engine::modules::Linear::forward( mixed_, lw.v_proj, v_buf_, stream );
	engine::modules::Linear::forward( mixed_, lw.q_proj, q_gate_buf_, stream );
	engine::modules::Attention::unpack_q_gate( q_gate_buf_, q_buf_, gate_attn_buf_, q_heads_, hd, stream );
	engine::modules::RMSNorm::forward_heads( q_buf_, lw.q_norm, q_heads_, hd, config_.rms_norm_eps, 1.0f, stream );
	const int qw = q_heads_ * hd, kvw = kv_heads_ * hd;
	for ( int c = 0; c < n; ++c ) {
		const int m = window_chunk( chunks[c], stream );
		const size_t r0 = static_cast<size_t>( off[c] );
		QSA::prep( qsa_qk_.ptr<const backend::half_t>() + r0 * QSA::PROJ, lw.idx_q_norm.ptr<const backend::half_t>(), qsa_q_.ptr<backend::half_t>(), qsa_ring_, attn_idx, m,
			d_rows_, qsa_ring_slot_, config_.rot_dim, config_.rope_theta, config_.rms_norm_eps, stream );
		QSA::pool_update( qsa_ring_, qsa_pool_, lw.idx_k_norm.ptr<const backend::half_t>(), attn_idx, m, d_rows_, qsa_ring_slot_, qsa_pool_slot_, qsa_max_pools_,
			config_.rot_dim, config_.rope_theta, config_.rms_norm_eps, stream );
		const bool sparse = !qsa_off && key_hint_ >= ( config_.indexer_budget / QSA::POOL + 1 ) * QSA::POOL;
		if ( sparse ) {
			if ( qsa_tc && qsa_max_pools_ % 16 == 0 )
				QSA::score_tc( qsa_q_.ptr<const backend::half_t>(), qsa_pool_, qsa_scores_, qsa_max_pools_, attn_idx, qsa_max_pools_, m, d_rows_, qsa_pool_slot_, stream );
			else QSA::score( qsa_q_.ptr<const backend::half_t>(), qsa_pool_, qsa_scores_, qsa_max_pools_, attn_idx, qsa_max_pools_, m, d_rows_, qsa_pool_slot_, stream );
			engine::modules::DSA::select( qsa_scores_, qsa_max_pools_, qsa_idx_, qsa_nkeys_, m, d_rows_, stream );
		}
		pod::TensorView q = pod::make_tensor_2d( q_buf_.ptr<backend::half_t>() + r0 * qw, pod::DType::FP16, m, qw );
		pod::TensorView g = pod::make_tensor_2d( gate_attn_buf_.ptr<backend::half_t>() + r0 * qw, pod::DType::FP16, m, qw );
		pod::TensorView o = pod::make_tensor_2d( attn_out_.ptr<backend::half_t>() + r0 * qw, pod::DType::FP16, m, qw );
		pod::TensorView k = pod::make_tensor_2d( k_buf_.ptr<backend::half_t>() + r0 * kvw, pod::DType::FP16, m, kvw );
		pod::TensorView v = pod::make_tensor_2d( v_buf_.ptr<backend::half_t>() + r0 * kvw, pod::DType::FP16, m, kvw );
		engine::modules::RoPE::forward( q, k, q_heads_, kv_heads_, hd, config_.rot_dim, d_rows_, m, config_.rope_theta, stream );
		engine::modules::Attention::store_kv_cache( kv, k, v, kv_slot_stride, attn_idx, d_rows_, m, kv_heads_, hd, config_.max_seq, stream );
		if ( sparse ) {
			engine::modules::Attention::forward_sparse( kv, q, g, o, kv_slot_stride, attn_idx, d_rows_, m, q_heads_, kv_heads_, hd, config_.max_seq, qsa_idx_, qsa_nkeys_,
				engine::modules::DSA::KPAD, stream );
		}
		else engine::modules::Attention::forward_prefill( kv, q, g, o, kv_slot_stride, attn_idx, d_rows_, m, q_heads_, kv_heads_, hd, config_.max_seq, stream, key_hint_, false );
	}
	engine::modules::Linear::forward( attn_out_, lw.o_proj, y_, stream );
}

// A window's DFlash2 taps (publish_taps over every chunk, each with its own rows): the attention-site mix over the window's rows (site_input), or
// the mean of the streams after the layer
void Qwen4ExpPipeline::publish_taps_window( int L, bool site_input, const pod::BatchRows* chunks, int n, const int* off, backend::stream_t stream ) {
	if ( !snap_taps_ || site_input != tap_site_mix_ ) return;
	bool any = false;
	for ( int tap = 0; tap < 5; ++tap ) any = any || L == config_.tap_layers[tap];
	if ( !any ) return;
	const int H = config_.hidden_size, hc = config_.hc_mult, total = off[n];
	if ( !site_input ) {
		flush_apply( total, stream );
		if ( row_own_ ) ring_->all_gather_rows( win_streams_, static_cast<size_t>( hc ) * H * sizeof( float ), total, own_per_, stream );
	}
	for ( int c = 0; c < n; ++c ) {
		const int m = window_chunk( chunks[c], stream );
		const size_t r0 = static_cast<size_t>( off[c] );
		for ( int tap = 0; tap < 5; ++tap ) {
			if ( L != config_.tap_layers[tap] ) continue;
			int src0, dst0, cols;
			if ( !draft_hooks_.tap_slice.span( tap, &src0, &dst0, &cols ) ) continue;
			const backend::half_t* src = win_mixed_ + r0 * H;
			if ( !site_input ) {
				engine::spec::dflash_reduce_streams( win_streams_ + r0 * hc * H, tap_tmp_.ptr<backend::half_t>(), m, H, 0, stream );
				src = tap_tmp_.ptr<const backend::half_t>();
			}
			engine::spec::dflash_publish_taps_slots( draft_.taps.ptr<backend::half_t>(), src, d_rows_, m, tap, draft_hooks_.tap_slice, draft_hooks_.taps_cap,
				draft_hooks_.taps_slot_stride, stream );
		}
	}
}

void Qwen4ExpPipeline::window_select( int c ) {
	if ( c < 0 || c >= win_n_ ) return;
	streams_.data = win_streams_ + static_cast<size_t>( win_off_[c] ) * config_.hc_mult * config_.hidden_size;
	set_rows( win_rows_[c] );
}

// DFlash2 taps into the slot's ring, the boundary after layer L as the drafter was trained on it: the mean of the streams (the completed output of
// the layer, the gated add of its MLP site applied), or with tap_site_mix_ the next layer's attention-site input (site_input: the mixed rows that
// sublayer reads; an SGLang / SpecForge capture). The drafter of the other kind reads its features off by a wide margin (Qwen4-35B-A3B's SpecForge
// drafter: 2.8 against 4.4 tokens a round on code; Flash-Next's: 6.0 against 3.8).
void Qwen4ExpPipeline::publish_taps( int L, int m, backend::stream_t stream, bool site_input ) {
	if ( !snap_taps_ || site_input != tap_site_mix_ ) return;
	const int H = config_.hidden_size;
	bool any = false;
	for ( int tap = 0; tap < 5; ++tap ) any = any || L == config_.tap_layers[tap];
	if ( !any ) return;
	if ( !site_input ) {
		flush_apply( m, stream );   // on every rank, so the ranks' streams take the same path to the next site
		if ( row_own_ ) ring_->all_gather_rows( streams_.data, static_cast<size_t>( config_.hc_mult ) * H * sizeof( float ), m, own_per_, stream );
	}
	for ( int tap = 0; tap < 5; ++tap ) {
		if ( L != config_.tap_layers[tap] ) continue;
		int src0, dst0, n;
		if ( site_input ) {   // the mixed rows are every row's, gathered by gr_mix under row ownership
			if ( !draft_hooks_.tap_slice.span( tap, &src0, &dst0, &n ) ) continue;
			engine::spec::dflash_publish_taps_slots( draft_.taps.ptr<backend::half_t>(), mixed_.ptr<const backend::half_t>(), d_rows_,
				m, tap, draft_hooks_.tap_slice, draft_hooks_.taps_cap, draft_hooks_.taps_slot_stride, stream );
			continue;
		}
		if ( !draft_hooks_.tap_slice.span( tap, &src0, &dst0, &n ) ) continue;   // a sharded ring keeps none of this tap here
		engine::spec::dflash_reduce_streams( streams_.ptr<const float>(), tap_tmp_.ptr<backend::half_t>(), m, H, 0, stream );
		engine::spec::dflash_publish_taps_slots( draft_.taps.ptr<backend::half_t>(), tap_tmp_.ptr<const backend::half_t>(), d_rows_,
			m, tap, draft_hooks_.tap_slice, draft_hooks_.taps_cap, draft_hooks_.taps_slot_stride, stream );
	}
}

void Qwen4ExpPipeline::steer_layer( int L, int m, backend::stream_t stream ) {
	flush_apply( m, stream );
	steer_.layer_streams( streams_.ptr<float>(), d_rows_, m, L, stream );
}

void Qwen4ExpPipeline::checkpoint_state( int slot_id, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "Qwen4ExpPipeline::checkpoint_state: slot out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdn_checkpoint, state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, state_.slot_gdn_floats * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv_checkpoint, state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, state_.slot_conv_floats * sizeof( float ), backend::Copy::D2D, stream );
}

void Qwen4ExpPipeline::rollback_state( int slot_id, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "Qwen4ExpPipeline::rollback_state: slot out of range" );
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, state_.gdn_checkpoint, state_.slot_gdn_floats * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, state_.conv_checkpoint, state_.slot_conv_floats * sizeof( float ), backend::Copy::D2D, stream );
}

void Qwen4ExpPipeline::set_spec_snapshot( bool on, backend::stream_t stream ) {
	backend::set_device( rank_ );
	const int v = on ? 1 : 0;
	backend::memcpy_async( state_.d_snap_on, &v, sizeof( int ), backend::Copy::H2D, stream );
}

void Qwen4ExpPipeline::commit_spec_rows( int slot_id, int first_row, int last_row, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots && first_row >= 0 && last_row >= first_row && last_row < verify_rows_,
		"Qwen4ExpPipeline::commit_spec_rows: out of range" );
	if ( !state_.gdn_journal ) {
		commit_spec_row( slot_id, last_row, stream );   // the snapshots hold every row of a joint verify
		return;
	}
	backend::set_device( rank_ );
	// The slot's GDN state is still the one before its rows: apply them from the journal; the conv history after the last one is its snapshot
	const int layers = static_cast<int>( state_.slot_gdn_floats / ( static_cast<size_t>( lin_v_heads_ ) * 128 * 128 ) );
	engine::modules::GDN::rows_replay( state_.gdn_states, state_.slot_gdn_floats, static_cast<size_t>( lin_v_heads_ ) * 128 * 128, layers, slot_id, state_.gdn_journal,
		static_cast<size_t>( verify_rows_ ) * state_.journal_row_stride, state_.journal_row_stride, first_row, last_row - first_row + 1, lin_k_heads_, lin_v_heads_, stream );
	backend::memcpy_async( state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, state_.conv_snap + static_cast<size_t>( last_row ) * state_.slot_conv_floats,
		state_.slot_conv_floats * sizeof( float ), backend::Copy::D2D, stream );
}

void Qwen4ExpPipeline::commit_spec_row( int slot_id, int row, backend::stream_t stream ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots && row >= 0 && row < verify_rows_, "Qwen4ExpPipeline::commit_spec_row: out of range" );
	if ( state_.gdn_journal ) {
		commit_spec_rows( slot_id, 0, row, stream );
		return;
	}
	backend::set_device( rank_ );
	backend::memcpy_async( state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, state_.gdn_snap + static_cast<size_t>( row ) * state_.slot_gdn_floats,
		state_.slot_gdn_floats * sizeof( float ), backend::Copy::D2D, stream );
	backend::memcpy_async( state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, state_.conv_snap + static_cast<size_t>( row ) * state_.slot_conv_floats,
		state_.slot_conv_floats * sizeof( float ), backend::Copy::D2D, stream );
}

// One MTP forward (see llama.cpp's qwen4exp MTP graph): per row, the target's pre-collapse stream stack h (4 x hidden) and the token that follows the row's
// position. streams[s] = fc_hidden( rmsnorm_s( h[s] ) ) + fc_embedding( rmsnorm( embed( token ) ) ); then the usual block (attention site, MLP site) on those
// streams with the head's own weights; the streams after the block are the next step's h and, through the head's mixer and the shared LM head, the draft logits.
// hidden_mode: 0 = the last forward's stacks, 1 = saved row hist_row0 then the last forward's rows 0 .. m - 2, 2 = saved rows from hist_row0, 3 = the previous step's output.
void Qwen4ExpPipeline::mtp_step( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, bool logits_last, backend::stream_t stream ) {
	const int last = rows.count - 1;
	mtp_step_impl( rows, tokens, hidden_mode, hist_row0, &last, 1, logits_last, stream );
}

void Qwen4ExpPipeline::mtp_step_rows( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, const int* out_rows, int n_out, backend::stream_t stream ) {
	mtp_step_impl( rows, tokens, hidden_mode, hist_row0, out_rows, n_out, true, stream );
}

// Stages saved stacks (rows of the history buffer, any slots) as the hidden input of the next joint step (hidden_mode 4)
void Qwen4ExpPipeline::mtp_gather_hist( const int* src_rows, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( mtp_on_ && count >= 1 && count <= pod::MAX_BATCH, "Qwen4ExpPipeline::mtp_gather_hist: rows out of range" );
	backend::set_device( rank_ );
	const size_t stack = static_cast<size_t>( config_.hc_mult ) * config_.hidden_size * sizeof( float );
	for ( int i = 0; i < count; ++i ) {
		ENGINE_ASSERT( src_rows[i] >= 0 && src_rows[i] < config_.max_slots * 2 * ( kDraftM + 1 ), "Qwen4ExpPipeline::mtp_gather_hist: history row out of range" );
		backend::memcpy_async( reinterpret_cast<char*>( mtp_src_ ) + static_cast<size_t>( i ) * stack, reinterpret_cast<const char*>( mtp_hist_ ) + static_cast<size_t>( src_rows[i] ) * stack, stack, backend::Copy::D2D, stream );
	}
}

// The MTP draft chain without a host round trip per step: the catch-up over the pending rows, then steps - 1 head steps, each fed the token the one
// before picked on the device (shard argmax, a cross-rank all-reduce of the winners, pick); the drafted tokens collect in chain_out_ for
// mtp_chain_read. rows[0] is the catch-up (hidden mode 2 from the history at hist_row0), rows[k] the single row of step k (hidden mode 3). The head
// steps themselves replay graphs (mtp_step_impl).
bool Qwen4ExpPipeline::mtp_chain( const pod::BatchRows* rows, const int* catch_tokens, int hist_row0, int steps, backend::stream_t stream ) {
#if ENGINE_BACKEND_CUDA || ENGINE_BACKEND_VULKAN
	ENGINE_ASSERT( steps >= 1 && steps <= pod::MAX_BATCH && 3 * tp_ <= kChainRowWidth, "Qwen4ExpPipeline::mtp_chain: steps out of range" );
	const int last = rows[0].count - 1, zero = 0;
	auto pick = [&]( int step ) {
		logits_.shape[0] = 1;
		engine::modules::Elementwise::batched_argmax_range( logits_, d_argmax_idx_, d_argmax_val_, lm_shard_real_cols_, 1, rank_ * lm_shard_real_cols_, stream );
		engine::spec::shard_argmax_pack( d_argmax_idx_, d_argmax_val_, chain_row_.ptr<backend::half_t>(), ring_ ? rank_ : 0, kChainRowWidth, stream );
		if ( ring_ ) ring_->all_reduce( chain_row_, stream );
		engine::spec::shard_argmax_pick( chain_row_.ptr<const backend::half_t>(), ring_ ? tp_ : 1, chain_tok_, chain_out_, step, stream );
	};
	mtp_step_impl( rows[0], catch_tokens, 2, hist_row0, &last, 1, true, stream );
	pick( 0 );
	for ( int k = 1; k < steps; ++k ) {
		mtp_step_impl( rows[k], nullptr, 3, 0, &zero, 1, true, stream, chain_tok_ );
		pick( k );
	}
	return true;
#else
	( void ) rows; ( void ) catch_tokens; ( void ) hist_row0; ( void ) steps; ( void ) stream;
	return false;
#endif
}

void Qwen4ExpPipeline::mtp_chain_read( int* out, int steps, backend::stream_t stream ) {
	backend::set_device( rank_ );
	backend::memcpy_async( h_argmax_idx_, chain_out_, steps * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::memcpy( out, h_argmax_idx_, steps * sizeof( int ) );
}

void Qwen4ExpPipeline::mtp_step_impl( const pod::BatchRows& rows, const int* tokens, int hidden_mode, int hist_row0, const int* out_rows, int n_out, bool logits, backend::stream_t stream,
	const int* d_tokens ) {
	ENGINE_ASSERT( mtp_on_ && weights_loaded_, "Qwen4ExpPipeline::mtp_step: no MTP head" );
	backend::set_device( rank_ );
	const int m = rows.count;
	const int H = config_.hidden_size, hc = config_.hc_mult;
	const size_t stack = static_cast<size_t>( hc ) * H * sizeof( float );
	ENGINE_ASSERT( m >= 1 && m <= pod::MAX_ROWS, "Qwen4ExpPipeline::mtp_step: rows out of range" );
	key_hint_ = rows.pos[m - 1] + 1;
	attn_tc_ = true;
	for ( int r = 1; r < m; ++r ) attn_tc_ = attn_tc_ && rows.slot[r] == rows.slot[0];
	qsa_wide_ = false;
	if ( qsa_wide_scratch_ != nullptr && m <= pod::MAX_BATCH )
		for ( int r = 0; r < m; ++r ) qsa_wide_ = qsa_wide_ || rows.pos[r] + 1 > runtime::options().qsa_wide;
	set_rows( m );
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );

	// 1. embedding branch
	if ( d_tokens != nullptr ) backend::memcpy_async( d_token_ids_, d_tokens, m * sizeof( int ), backend::Copy::D2D, stream );
	else backend::memcpy_async( d_token_ids_, tokens, m * sizeof( int ), backend::Copy::H2D, stream );
	// Decode-sized head steps replay graphs (the body reads only device state once the rows and tokens are uploaded): a chain step (one row
	// from the previous step's output) and a catch-up over history rows, which are staged into mtp_src_ first so no per-call pointer is captured.
	// One output row, its logits; the sparse head's subset size is a launch argument, so a rebuilt subset drops the graphs.
	const bool graph = runtime::options().mtp_graph && logits && n_out == 1 && out_rows[0] == m - 1 && m <= pod::MAX_BATCH
		&& ( ( hidden_mode == 3 && m == 1 ) || hidden_mode == 2 );
	if ( graph ) {
		if ( sparse_.count() != mtp_graph_cols_ ) {
			mtp_graphs_.reset();
			mtp_catch_graphs_.reset();
			mtp_graph_cols_ = sparse_.count();
		}
		int mode = hidden_mode;
		if ( hidden_mode == 2 ) {
			backend::memcpy_async( mtp_src_, mtp_hist_ + static_cast<size_t>( hist_row0 ) * hc * H, static_cast<size_t>( m ) * stack, backend::Copy::D2D, stream );
			mode = 4;
		}
		const int out_row = m - 1;
		( hidden_mode == 2 ? mtp_catch_graphs_ : mtp_graphs_ ).run( m, stream, [&]( backend::stream_t s ) { mtp_body( m, mode, 0, &out_row, 1, true, s ); }, sparse_.in_use() ? 1 : 0 );
		logits_.shape[0] = 1;
		last_rows_ = 1;
		return;
	}
	mtp_body( m, hidden_mode, hist_row0, out_rows, n_out, logits, stream );
}

void Qwen4ExpPipeline::mtp_body( int m, int hidden_mode, int hist_row0, const int* out_rows, int n_out, bool logits, backend::stream_t stream ) {
	const int H = config_.hidden_size, hc = config_.hc_mult;
	const size_t stack = static_cast<size_t>( hc ) * H * sizeof( float );
	pod::TensorView emb = pod::make_tensor_2d( mtp_emb_.data, pod::DType::FP16, m, H );
	pod::TensorView xe = pod::make_tensor_2d( mtp_xe_.data, pod::DType::FP16, m, H );
	pod::TensorView e2 = pod::make_tensor_2d( mtp_e2_.data, pod::DType::FP16, m, H );
	engine::modules::Embedding::forward( embed_table_, d_token_ids_, m, emb, stream );
	engine::modules::RMSNorm::forward( emb, mtp_pre_norm_embedding_, xe, config_.rms_norm_eps, 1.0f, stream );
	hessian( config_.num_layers + 1, 0, xe.data, H, m, stream );
	engine::modules::Linear::forward( xe, mtp_fc_embedding_, e2, stream );

	// 2. hidden branch: per-stream norm, fc_hidden on every stream
	const float* src = nullptr;
	switch ( hidden_mode ) {
		case 0: src = streams_.ptr<const float>(); break;
		case 1: {
			backend::memcpy_async( mtp_src_, mtp_hist_ + static_cast<size_t>( hist_row0 ) * hc * H, stack, backend::Copy::D2D, stream );
			if ( m > 1 ) backend::memcpy_async( mtp_src_ + static_cast<size_t>( hc ) * H, streams_.data, static_cast<size_t>( m - 1 ) * stack, backend::Copy::D2D, stream );
			src = mtp_src_;
		} break;
		case 2: src = mtp_hist_ + static_cast<size_t>( hist_row0 ) * hc * H; break;
		case 4: src = mtp_src_; break;
		default: src = mtp_chain_; break;
	}
	for ( int r0 = 0; r0 < m; r0 += 128 ) {   // chunks of at most 512 stream rows
		const int n = MIN( 128, m - r0 );
		engine::modules::GatedResidual::stream_norm( src + static_cast<size_t>( r0 ) * hc * H, mtp_pre_norm_hidden_.ptr<const backend::half_t>(),
			mtp_hn_.ptr<backend::half_t>(), n, H, hc, config_.rms_norm_eps, stream );
		pod::TensorView hn = pod::make_tensor_2d( mtp_hn_.data, pod::DType::FP16, n * hc, H );
		hessian( config_.num_layers + 1, 1, hn.data, H, n * hc, stream );
		pod::TensorView h2 = pod::make_tensor_2d( mtp_h2_.ptr<backend::half_t>() + static_cast<size_t>( r0 ) * hc * H, pod::DType::FP16, n * hc, H );
		engine::modules::Linear::forward( hn, mtp_fc_hidden_, h2, stream );
	}
	engine::modules::GatedResidual::add_broadcast( mtp_h2_.ptr<const backend::half_t>(), e2.ptr<const backend::half_t>(), streams_.ptr<float>(), m, H, hc, stream );

	// 3. the head's block (its attention is the last layer of the KV pool)
	attn_site( mtp_layer_, attn_layers_ - 1, -1, m, stream, mtp_layer_.mlp_hc.norm.ptr<const backend::half_t>() );
	mlp_site( mtp_layer_, -1, m, stream );
	flush_apply( m, stream );

	// 4. the output stacks of the requested rows feed the next step; the mixer and the shared head give their draft logits
	ENGINE_ASSERT( n_out >= 1 && n_out <= kSnapRows, "Qwen4ExpPipeline::mtp_step: output rows out of range" );
	for ( int j = 0; j < n_out; ++j ) {
		backend::memcpy_async( reinterpret_cast<char*>( mtp_chain_ ) + static_cast<size_t>( j ) * stack, streams_.ptr<const char>() + static_cast<size_t>( out_rows[j] ) * stack, stack, backend::Copy::D2D, stream );
	}
	if ( logits ) {
		engine::modules::GatedResidual::mix( mtp_chain_, mtp_mixer_.norm.ptr<const backend::half_t>(), mtp_mixer_.down.ptr<const backend::half_t>(),
			mtp_mixer_.up.ptr<const backend::half_t>(), nullptr, mixed_.ptr<backend::half_t>(), post_, gr_scratch_, n_out, H, hc, config_.hc_rank, config_.rms_norm_eps, stream );
		pod::TensorView hin = pod::make_tensor_2d( mixed_.ptr<backend::half_t>(), pod::DType::FP16, n_out, H );
		pod::TensorView lout = pod::make_tensor_2d( logits_.ptr<backend::half_t>(), pod::DType::FP16, n_out, lm_shard_cols_ );
		if ( sparse_.in_use() && n_out <= 8 ) sparse_.logits( mixed_.ptr<const backend::half_t>(), n_out, logits_.ptr<backend::half_t>(), stream );   // the argmax that follows reads the shard as usual
		else engine::modules::Linear::forward( hin, lm_head_, lout, stream );
		logits_.shape[0] = n_out;
		last_rows_ = n_out;
	}
}

// Keeps the stacks of rows [src_row, src_row + rows) of the last forward for later steps (row dst_row onwards)
void Qwen4ExpPipeline::mtp_save_hist( int src_row, int rows, int dst_row, backend::stream_t stream ) {
	ENGINE_ASSERT( mtp_on_ && rows >= 1 && dst_row + rows <= config_.max_slots * 2 * ( kDraftM + 1 ), "Qwen4ExpPipeline::mtp_save_hist: rows out of range" );
	backend::set_device( rank_ );
	const size_t stack = static_cast<size_t>( config_.hc_mult ) * config_.hidden_size * sizeof( float );
	backend::memcpy_async( reinterpret_cast<char*>( mtp_hist_ ) + static_cast<size_t>( dst_row ) * stack, streams_.ptr<const char>() + static_cast<size_t>( src_row ) * stack,
		static_cast<size_t>( rows ) * stack, backend::Copy::D2D, stream );
}

void Qwen4ExpPipeline::sample_tokens( int* out_preds, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( false, "qwen4_exp: the vocabulary is sharded, use sample_local" );
	(void) out_preds; (void) count; (void) stream;
}

const pod::TensorView& Qwen4ExpPipeline::gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream ) {
	ENGINE_ASSERT( rank_ == 0, "Qwen4ExpPipeline::gather_logits: only rank 0 materializes the full vocabulary" );
	ENGINE_ASSERT( rows >= 1 && rows <= last_rows_ && peer_shard_cols == lm_shard_cols_, "Qwen4ExpPipeline::gather_logits: rows or shard width" );
	backend::set_device( rank_ );
	const size_t V = config_.vocab_size;
	if ( rows > full_logits_rows_ ) {
		full_logits_mem_ = engine::core::scratch( "qwen4_exp.full_logits", static_cast<size_t>( rows ) * V * sizeof( backend::half_t ) );
		full_logits_rows_ = rows;
		const int shape[2] = { rows, config_.vocab_size };
		full_logits_ = pod::make_tensor_2d( full_logits_mem_, pod::DType::FP16, shape[0], shape[1] );
	}
	full_logits_.shape[0] = rows;
	for ( int d = 0; d < tp_; ++d ) {
		const backend::half_t* src_base = ( d == rank_ ) ? logits_.ptr<const backend::half_t>() : peer_shard_ptrs[d];
		ENGINE_ASSERT( src_base != nullptr, "Qwen4ExpPipeline::gather_logits: missing peer shard pointer" );
		// One copy per row and rank: rows are lm_shard_cols_ apart at the source, vocab_size apart at the destination. A peer copy, not a 2-D
		// copy by address: another rank's pointer is only meaningful on its own device (Vulkan devices share an address space layout)
		for ( int r = 0; r < rows; ++r ) {
			backend::peer_copy_async( full_logits_.ptr<backend::half_t>() + static_cast<size_t>( r ) * V + static_cast<size_t>( d ) * lm_shard_real_cols_, rank_,
				src_base + static_cast<size_t>( r ) * lm_shard_cols_, d, static_cast<size_t>( lm_shard_real_cols_ ) * sizeof( backend::half_t ), stream );
		}
	}
	return full_logits_;
}

bool Qwen4ExpPipeline::expert_heat( std::vector<uint32_t>& out, int& layers, int& experts, bool reset ) {
	backend::set_device( rank_ );
	backend::device_sync();
	layers = 0;
	experts = 0;
	out.clear();
	for ( auto& lw : layers_ ) {
		if ( lw.experts.heat == nullptr || lw.experts.num_local_experts <= 0 ) continue;
		experts = lw.experts.num_local_experts;
		const size_t at = out.size();
		out.resize( at + static_cast<size_t>( experts ) );
		backend::memcpy_sync( out.data() + at, lw.experts.heat, static_cast<size_t>( experts ) * sizeof( uint32_t ), backend::Copy::D2H );
		if ( reset ) backend::memset_sync( lw.experts.heat, 0, static_cast<size_t>( experts ) * sizeof( uint32_t ) );
		++layers;
	}
	return layers > 0;
}

bool Qwen4ExpPipeline::sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "Qwen4ExpPipeline::sample_local: count exceeds last forward rows" );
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

bool Qwen4ExpPipeline::lse_local( float* out, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "Qwen4ExpPipeline::lse_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	// the top-k value scratch is free here (topk_local copies it out and syncs on this stream first)
	engine::spec::logits_lse_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, d_samp_vals_, stream );
	backend::memcpy_async( out, d_samp_vals_, static_cast<size_t>( count ) * 2 * sizeof( float ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

bool Qwen4ExpPipeline::topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "Qwen4ExpPipeline::topk_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	engine::spec::dflash2_topk_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, 16, d_samp_vals_, d_samp_idx_,
		rank_ * lm_shard_real_cols_, samp_part_v_, samp_part_i_, samp_counters_, stream );
	backend::memcpy_async( out_vals, d_samp_vals_, static_cast<size_t>( count ) * 16 * sizeof( float ), backend::Copy::D2H, stream );
	backend::memcpy_async( out_ids, d_samp_idx_, static_cast<size_t>( count ) * 16 * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

// Runs this rank's head shard over the drafter's hidden rows and leaves the local top-k in the hooks' cand buffers (not a target forward: no slot or position)
void Qwen4ExpPipeline::draft_head_topk( int rows, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_ && draft_taps_on_, "Qwen4ExpPipeline::draft_head_topk: weights not loaded, or the MTP head owns the speculator" );
	ENGINE_ASSERT( rows >= 1 && rows <= kDraftM, "Qwen4ExpPipeline::draft_head_topk: rows out of range" );
	backend::set_device( rank_ );
	// All kDraftM rows whatever `rows` is: the head's fast path covers m in {1, 2, 4, 8} only
	pod::TensorView in = pod::make_tensor_2d( draft_hooks_.lm_in, pod::DType::FP16, kDraftM, config_.hidden_size );
	engine::modules::Linear::forward( in, lm_head_, draft_.lm_logits, stream );
	engine::spec::dflash2_topk_shard( draft_.lm_logits.ptr<const backend::half_t>(), kDraftM, lm_shard_cols_, lm_shard_real_cols_, kDraftTopK,
		draft_hooks_.cand_vals, draft_hooks_.cand_idx, draft_hooks_.shard_offset,
		draft_.cand_part_v, draft_.cand_part_i, draft_.cand_counters, stream );
}

bool Qwen4ExpPipeline::read_taps( int slot_id, int first_pos, int count, backend::half_t* host_dst, backend::stream_t stream ) {
	backend::set_device( rank_ );
	return read_draft_taps( draft_hooks_, slot_id, config_.max_slots, first_pos, count, host_dst, stream );
}

void Qwen4ExpPipeline::reset_state( int slot_id ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "Qwen4ExpPipeline::reset_state: slot out of range" );
	backend::set_device( rank_ );
	kv_pool_.reset_slot( slot_id );
	backend::memset_sync( qsa_ring_ + static_cast<size_t>( slot_id ) * qsa_ring_slot_, 0, qsa_ring_slot_ * sizeof( backend::half_t ) );
	backend::memset_sync( state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, 0, state_.slot_gdn_floats * sizeof( float ) );
	backend::memset_sync( state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, 0, state_.slot_conv_floats * sizeof( float ) );
	const size_t ring = static_cast<size_t>( engine::modules::PLE::RING ) * config_.hc_mult * config_.hidden_size;
	backend::memset_sync( ple_ring_ + static_cast<size_t>( slot_id ) * ring, 0, ring * sizeof( backend::half_t ) );
	std::fill( hist_tok_[slot_id].begin(), hist_tok_[slot_id].end(), 0 );
	if ( keep_.on() ) {
		keep_.reset( slot_id, nullptr );
		backend::stream_sync( nullptr );
	}
}

namespace {

constexpr size_t kSeqAlign = 256;
constexpr size_t kCtxBytes = 16;   // two token ids and the eos segment start of the last position, padded

size_t kv_segment_bytes( pod::KVQ q, size_t row_elems, int rows ) {
	return pod::kv_data_bytes( q, row_elems * rows ) + pod::kv_scale_bytes( q, row_elems * rows );
}

} // namespace

size_t Qwen4ExpPipeline::tap_snapshot_bytes( int tokens ) const {
	if ( !snap_taps_ ) return 0;
	return static_cast<size_t>( std::min( tokens, draft_hooks_.taps_cap ) ) * draft_hooks_.tap_slice.cols * sizeof( backend::half_t );
}

size_t Qwen4ExpPipeline::seq_state_bytes( int from, int tokens, bool with_taps ) const {
	if ( !kv_pool_.k_data || from < 0 || tokens < from || tokens > config_.max_seq ) return 0;
	const size_t recurrent = ( state_.slot_gdn_floats + state_.slot_conv_floats ) * sizeof( float );
	const size_t ring = static_cast<size_t>( engine::modules::PLE::RING ) * config_.hc_mult * config_.hidden_size * sizeof( backend::half_t );
	const size_t row_elems = static_cast<size_t>( kv_pool_.num_heads ) * kv_pool_.head_dim;
	const pod::KVQ kq = pod::kv_k_quant( kv_pool_.format ), vq = pod::kv_v_quant( kv_pool_.format );
	const size_t kv = static_cast<size_t>( kv_pool_.num_layers ) * ( kv_segment_bytes( kq, row_elems, tokens - from ) + kv_segment_bytes( vq, row_elems, tokens - from ) );
	const size_t pool_rows = static_cast<size_t>( tokens / engine::modules::QSA::POOL - from / engine::modules::QSA::POOL );
	const size_t pools = static_cast<size_t>( kv_pool_.num_layers ) * pool_rows * engine::modules::QSA::DIM * sizeof( backend::half_t );
	return recurrent + ring + kCtxBytes + keep_.counts_bytes() + ( with_taps ? tap_snapshot_bytes( tokens ) : 0 ) + kv + pools + kSeqAlign;
}

// Host <-> device copy of every KV range of the snapshot, in layout order
size_t Qwen4ExpPipeline::copy_kv_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream ) {
	char* const host0 = host;
	const size_t row_elems = static_cast<size_t>( kv_pool_.num_heads ) * kv_pool_.head_dim;
	const size_t count = static_cast<size_t>( tokens - from );
	if ( count == 0 ) return 0;
	const pod::KVQ kqs[2] = { pod::kv_k_quant( kv_pool_.format ), pod::kv_v_quant( kv_pool_.format ) };
	char* data_base[2] = { static_cast<char*>( kv_pool_.k_data ), static_cast<char*>( kv_pool_.v_data ) };
	char* scale_base[2] = { static_cast<char*>( kv_pool_.k_scale ), static_cast<char*>( kv_pool_.v_scale ) };
	const size_t slot_data[2] = { kv_pool_.k_slot_bytes, kv_pool_.v_slot_bytes };
	const size_t slot_scale[2] = { kv_pool_.k_scale_slot_bytes, kv_pool_.v_scale_slot_bytes };
	const backend::Copy dir = to_host ? backend::Copy::D2H : backend::Copy::H2D;
	for ( int layer = 0; layer < kv_pool_.num_layers; ++layer ) {
		const size_t elem0 = ( static_cast<size_t>( layer ) * kv_pool_.max_seq_len + from ) * row_elems;
		for ( int kv = 0; kv < 2; ++kv ) {
			const size_t db = pod::kv_data_bytes( kqs[kv], row_elems * count );
			char* dev = data_base[kv] + static_cast<size_t>( slot_id ) * slot_data[kv] + pod::kv_data_bytes( kqs[kv], elem0 );
			if ( to_host ) backend::memcpy_async( host, dev, db, dir, stream );
			else backend::memcpy_async( dev, host, db, dir, stream );
			host += db;
			if ( const size_t sb = pod::kv_scale_bytes( kqs[kv], row_elems * count ) ) {
				char* sdev = scale_base[kv] + static_cast<size_t>( slot_id ) * slot_scale[kv] + pod::kv_scale_bytes( kqs[kv], elem0 );
				if ( to_host ) backend::memcpy_async( host, sdev, sb, dir, stream );
				else backend::memcpy_async( sdev, host, sb, dir, stream );
				host += sb;
			}
		}
	}
	return static_cast<size_t>( host - host0 );
}

// Pooled index keys [from / 4, tokens / 4) of every attention layer (the snapshot positions are multiples of seq_align)
void Qwen4ExpPipeline::copy_pool_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream ) {
	const int P = engine::modules::QSA::POOL, D = engine::modules::QSA::DIM;
	const size_t rows = static_cast<size_t>( tokens / P - from / P );
	if ( rows == 0 ) return;
	const backend::Copy dir = to_host ? backend::Copy::D2H : backend::Copy::H2D;
	for ( int layer = 0; layer < kv_pool_.num_layers; ++layer ) {
		backend::half_t* dev = qsa_pool_ + static_cast<size_t>( slot_id ) * qsa_pool_slot_ + ( static_cast<size_t>( layer ) * qsa_max_pools_ + from / P ) * D;
		const size_t bytes = rows * D * sizeof( backend::half_t );
		if ( to_host ) backend::memcpy_async( host, dev, bytes, dir, stream );
		else backend::memcpy_async( dev, host, bytes, dir, stream );
		host += bytes;
	}
}

bool Qwen4ExpPipeline::save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	char* dst = static_cast<char*>( host_dst );
	const size_t gdn = state_.slot_gdn_floats * sizeof( float ), conv = state_.slot_conv_floats * sizeof( float );
	const size_t ring = static_cast<size_t>( engine::modules::PLE::RING ) * config_.hc_mult * config_.hidden_size * sizeof( backend::half_t );
	backend::memcpy_async( dst, state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, gdn, backend::Copy::D2H, stream );
	backend::memcpy_async( dst + gdn, state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, conv, backend::Copy::D2H, stream );
	backend::memcpy_async( dst + gdn + conv, ple_ring_ + static_cast<size_t>( slot_id ) * ( ring / sizeof( backend::half_t ) ), ring, backend::Copy::D2H, stream );
	dst += gdn + conv + ring;
	// Token context of the last position: what the n-gram hash of the next position reads
	// (ctx[2], once the start of the eos segment, is unused: the segment follows from the tokens)
	int ctx[4] = { 0, 0, 0, 0 };
	if ( tokens >= 1 ) ctx[0] = hist_tok_[slot_id][tokens - 1];
	if ( tokens >= 2 ) ctx[1] = hist_tok_[slot_id][tokens - 2];
	std::memcpy( dst, ctx, kCtxBytes );
	if ( ple_seeded_ ) {   // the device history holds every forward's tokens since the switch (a speculation round's are on the device only)
		const int* h = d_hist_ + static_cast<size_t>( slot_id ) * config_.max_seq;
		if ( tokens >= 1 ) backend::memcpy_async( dst, h + tokens - 1, sizeof( int ), backend::Copy::D2H, stream );
		if ( tokens >= 2 ) backend::memcpy_async( dst + sizeof( int ), h + tokens - 2, sizeof( int ), backend::Copy::D2H, stream );
	}
	dst += kCtxBytes;
	keep_.save_counts( slot_id, dst, stream );   // option keep: the route counts of the rows so far (the next prompt's predictor input)
	dst += keep_.counts_bytes();
	if ( const size_t tap_bytes = with_taps ? tap_snapshot_bytes( tokens ) : 0 ) {
		backend::memcpy_async( dst, draft_.taps.ptr<backend::half_t>() + static_cast<size_t>( slot_id ) * draft_hooks_.taps_slot_stride, tap_bytes, backend::Copy::D2H, stream );
		dst += tap_bytes;
	}
	dst += copy_kv_rows( slot_id, from, tokens, dst, true, stream );
	copy_pool_rows( slot_id, from, tokens, dst, true, stream );
	return true;
}

bool Qwen4ExpPipeline::load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	const char* src = static_cast<const char*>( host_src );
	const size_t gdn = state_.slot_gdn_floats * sizeof( float ), conv = state_.slot_conv_floats * sizeof( float );
	const size_t ring = static_cast<size_t>( engine::modules::PLE::RING ) * config_.hc_mult * config_.hidden_size * sizeof( backend::half_t );
	const size_t tap_bytes = with_taps ? tap_snapshot_bytes( tokens ) : 0;
	if ( !kv_only ) {
		backend::memcpy_async( state_.gdn_states + static_cast<size_t>( slot_id ) * state_.slot_gdn_floats, src, gdn, backend::Copy::H2D, stream );
		backend::memcpy_async( state_.conv_history + static_cast<size_t>( slot_id ) * state_.slot_conv_floats, src + gdn, conv, backend::Copy::H2D, stream );
		backend::memcpy_async( ple_ring_ + static_cast<size_t>( slot_id ) * ( ring / sizeof( backend::half_t ) ), src + gdn + conv, ring, backend::Copy::H2D, stream );
		int ctx[4];
		std::memcpy( ctx, src + gdn + conv + ring, kCtxBytes );
		if ( tokens >= 1 ) hist_tok_[slot_id][tokens - 1] = ctx[0];
		if ( tokens >= 2 ) hist_tok_[slot_id][tokens - 2] = ctx[1];
		if ( d_hist_ != nullptr ) {
			int* h = d_hist_ + static_cast<size_t>( slot_id ) * config_.max_seq;
			if ( tokens >= 1 ) backend::memcpy_async( h + tokens - 1, src + gdn + conv + ring, sizeof( int ), backend::Copy::H2D, stream );
			if ( tokens >= 2 ) backend::memcpy_async( h + tokens - 2, src + gdn + conv + ring + sizeof( int ), sizeof( int ), backend::Copy::H2D, stream );
		}
		keep_.load_counts( slot_id, src + gdn + conv + ring + kCtxBytes, stream );
		if ( tap_bytes ) backend::memcpy_async( draft_.taps.ptr<backend::half_t>() + static_cast<size_t>( slot_id ) * draft_hooks_.taps_slot_stride, src + gdn + conv + ring + kCtxBytes + keep_.counts_bytes(), tap_bytes, backend::Copy::H2D, stream );
	}
	char* kv_src = const_cast<char*>( src ) + gdn + conv + ring + kCtxBytes + keep_.counts_bytes() + tap_bytes;
	kv_src += copy_kv_rows( slot_id, from, tokens, kv_src, false, stream );
	copy_pool_rows( slot_id, from, tokens, kv_src, false, stream );
	return true;
}

bool Qwen4ExpPipeline::seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const {
	const size_t all = seq_state_bytes( from, tokens, with_taps );
	if ( all == 0 ) return false;
	const size_t ring = static_cast<size_t>( engine::modules::PLE::RING ) * config_.hc_mult * config_.hidden_size * sizeof( backend::half_t );
	*offset = ( state_.slot_gdn_floats + state_.slot_conv_floats ) * sizeof( float ) + ring + kCtxBytes + keep_.counts_bytes() + ( with_taps ? tap_snapshot_bytes( tokens ) : 0 );
	*bytes = all - *offset;
	return true;
}

bool Qwen4ExpPipeline::load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, false ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	char* kv_src = const_cast<char*>( static_cast<const char*>( rows ) );
	kv_src += copy_kv_rows( slot_id, from, tokens, kv_src, false, stream );
	copy_pool_rows( slot_id, from, tokens, kv_src, false, stream );
	return true;
}

} // namespace engine::models
