// Mistral 5 Nano's image encoder (Pixtral) on rank 0: engine/models/nemochonk_vision.h
#include "engine/models/nemochonk_vision.h"
#include "engine/core/log.h"
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/nemochonk.h"
#include "engine/modules/vision.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace engine::models {

namespace {

constexpr float kMlpScale = 1.0f / 64.0f;   // the MLP activation's scale (w2 carries the inverse)

// The 2-D rotary of a patch grid in merge-block order, rotate-half layout over the reordered head ([even dims | odd dims]): pair i of the head
// turns by row * f[2 i] (i < head_dim / 4) or column * f[2 ( i - head_dim / 4 ) + 1], f[j] = theta^( -2 j / head_dim )
void rotary_tables( int gh, int gw, int merge, int hd, float theta, std::vector<float>* cs, std::vector<float>* sn ) {
	const int half = hd / 2, quarter = hd / 4;
	cs->assign( static_cast<size_t>( gh ) * gw * hd, 0.0f );
	sn->assign( cs->size(), 0.0f );
	size_t row = 0;
	for ( int by = 0; by < gh / merge; ++by ) {
		for ( int bx = 0; bx < gw / merge; ++bx ) {
			for ( int my = 0; my < merge; ++my ) {
				for ( int mx = 0; mx < merge; ++mx, ++row ) {
					const int y = by * merge + my, x = bx * merge + mx;
					for ( int i = 0; i < half; ++i ) {
						const int j = i < quarter ? 2 * i : 2 * ( i - quarter ) + 1;
						const double f = std::pow( static_cast<double>( theta ), -2.0 * j / hd );
						const double a = ( i < quarter ? y : x ) * f;
						const float c = static_cast<float>( std::cos( a ) ), s = static_cast<float>( std::sin( a ) );
						( *cs )[row * hd + i] = ( *cs )[row * hd + i + half] = c;
						( *sn )[row * hd + i] = ( *sn )[row * hd + i + half] = s;
					}
				}
			}
		}
	}
}

} // namespace

bool nemochonk_vision_config( const char* model_dir, NemoChonkVisionConfig* cfg ) {
	const nlohmann::json p = read_json( std::string( model_dir ) + "/params.json" );
	if ( p.is_discarded() || !p.is_object() || !p.contains( "vision_encoder" ) || !p["vision_encoder"].is_object() ) return false;
	const nlohmann::json& v = p["vision_encoder"];
	auto num = [&]( const nlohmann::json& j, const char* k, auto& out ) {
		if ( j.contains( k ) && j[k].is_number() ) out = j[k].get<std::remove_reference_t<decltype( out )>>();
	};
	num( v, "num_hidden_layers", cfg->depth );
	num( v, "hidden_size", cfg->hidden );
	num( v, "num_attention_heads", cfg->heads );
	num( v, "intermediate_size", cfg->intermediate );
	num( v, "patch_size", cfg->patch );
	num( v, "spatial_merge_size", cfg->merge );
	num( v, "max_image_size", cfg->max_image_size );
	num( v, "image_token_id", cfg->image_token );
	num( v, "image_break_token_id", cfg->break_token );
	num( v, "image_end_token_id", cfg->end_token );
	num( v, "rope_theta", cfg->theta );
	num( p, "dim", cfg->out_hidden );
	num( p, "norm_eps", cfg->eps );
	const bool shape = cfg->hidden % cfg->heads == 0 && cfg->head_dim() == 128 && cfg->merge == 2 && v.value( "num_channels", 3 ) == 3;
	const bool layout = v.value( "mm_projector_id", std::string() ) == "patch_merge" && v.value( "add_pre_mm_projector_layer_norm", false ) &&
		!v.value( "adapter_bias", true ) && v.value( "projector_gelu_tanh_approximate", false );
	if ( !shape || !layout ) {
		LOG_WARN( "[vision] %s: a NemoChonk vision_encoder this tower does not implement (head size 128, 2 x 2 patch merge, bias-free GELU-tanh adapter)\n", model_dir );
		return false;
	}
	return true;
}

namespace {
// weights and scratch of the tower for max_patches patches (a multiple of 64)
void tower_bytes( const NemoChonkVisionConfig& c, int max_patches, size_t* weights, size_t* scratch ) {
	const int H = c.hidden, I = c.intermediate, O = c.out_hidden, hd = c.head_dim(), Pc = c.patch_cols();
	const size_t P = max_patches, T = static_cast<size_t>( max_patches ) / 4;
	*weights = static_cast<size_t>( c.depth ) * ( 4 * static_cast<size_t>( H ) * H + 3 * static_cast<size_t>( H ) * I + 2 * H ) * 2 +
		( static_cast<size_t>( H ) * Pc + 4 * static_cast<size_t>( H ) * H + static_cast<size_t>( O ) * H + static_cast<size_t>( O ) * O + 3 * H ) * 2;
	*scratch = P * ( 4 * Pc + 4 * H + 2 * 4 * hd + 5 * 2 * H + 2 * 2 * I ) + T * ( 2 * 4 * H + 2 * H + 2 * 2 * O ) + ( 1 << 20 );
}
} // namespace

size_t NemoChonkVisionTower::arena_bytes( const char* model_dir, int max_tokens ) {
	NemoChonkVisionConfig c;
	if ( max_tokens <= 0 || !nemochonk_vision_config( model_dir, &c ) ) return 0;
	size_t w = 0, s = 0;
	tower_bytes( c, ( max_tokens * 4 + 63 ) / 64 * 64, &w, &s );
	return w + s;
}

bool NemoChonkVisionTower::load( const char* model_dir, pod::MemoryArena& arena, int max_tokens, backend::stream_t stream ) {
	if ( max_tokens <= 0 || !nemochonk_vision_config( model_dir, &cfg_ ) ) return false;
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( model_dir ) || repo.find( "vision_encoder.patch_conv.weight" ) == nullptr ) {
		LOG_WARN( "[vision] %s: no vision_encoder tensors\n", model_dir );
		return false;
	}
	const NemoChonkVisionConfig& c = cfg_;
	const int H = c.hidden, I = c.intermediate, O = c.out_hidden, hd = c.head_dim(), Pc = c.patch_cols();
	max_patches_ = ( max_tokens * 4 + 63 ) / 64 * 64;
	const size_t P = max_patches_, T = static_cast<size_t>( max_patches_ ) / 4;
	size_t weights = 0, scratch = 0;
	tower_bytes( c, max_patches_, &weights, &scratch );
	if ( !vision_fits( arena, weights + scratch, "the NemoChonk vision tower" ) ) return false;

	auto fp16 = [&]( const std::string& name ) {
		pod::TensorView t = repo.load( name.c_str(), arena, stream, pod::DType::FP16 );
		ENGINE_ASSERT( t.data != nullptr, "vision: missing tensor" );
		return t;
	};
	// [n, k] FP16 from host floats
	auto upload = [&]( const std::vector<float>& f, int n, int k ) {
		std::vector<backend::half_t> h( f.size() );
		for ( size_t i = 0; i < f.size(); ++i ) h[i] = backend::from_float_half( f[i] );
		int shape[2] = { n, k };
		pod::TensorView t = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, shape, 2 );
		backend::memcpy_sync( t.data, h.data(), h.size() * sizeof( backend::half_t ), backend::Copy::H2D );
		return t;
	};
	auto host = [&]( const std::string& name, size_t expect ) {
		std::vector<float> f;
		ENGINE_ASSERT( repo_host_floats( repo, name, &f ) && f.size() == expect, "vision: missing or misshapen tensor" );
		return f;
	};
	{   // the patch convolution [hidden, 3 * 14 * 14] padded to patch_cols
		const std::vector<float> w = host( "vision_encoder.patch_conv.weight", static_cast<size_t>( H ) * c.patch_dim() );
		std::vector<float> p( static_cast<size_t>( H ) * Pc, 0.0f );
		for ( int r = 0; r < H; ++r ) std::copy( w.begin() + static_cast<size_t>( r ) * c.patch_dim(), w.begin() + static_cast<size_t>( r + 1 ) * c.patch_dim(), p.begin() + static_cast<size_t>( r ) * Pc );
		patch_w_ = upload( p, H, Pc );
	}
	ln_pre_w_ = fp16( "vision_encoder.ln_pre.weight" );
	// q and k rows of each head as [even dims | odd dims]: the interleaved rotary's pairs (2 i, 2 i + 1) become (i, i + hd / 2)
	auto qk_rows = [&]( const std::string& name ) {
		const std::vector<float> w = host( name, static_cast<size_t>( H ) * H );
		std::vector<float> p( w.size() );
		for ( int h = 0; h < c.heads; ++h ) {
			for ( int d = 0; d < hd; ++d ) {
				const int src = h * hd + d, dst = h * hd + ( d % 2 == 0 ? d / 2 : hd / 2 + d / 2 );
				std::copy( w.begin() + static_cast<size_t>( src ) * H, w.begin() + static_cast<size_t>( src + 1 ) * H, p.begin() + static_cast<size_t>( dst ) * H );
			}
		}
		return upload( p, H, H );
	};
	blocks_.resize( c.depth );
	for ( int l = 0; l < c.depth; ++l ) {
		const std::string pre = "vision_encoder.transformer.layers." + std::to_string( l ) + ".";
		Block& b = blocks_[l];
		b.attn_norm = fp16( pre + "attention_norm.weight" );
		b.ffn_norm = fp16( pre + "ffn_norm.weight" );
		b.wq = qk_rows( pre + "attention.wq.weight" );
		b.wk = qk_rows( pre + "attention.wk.weight" );
		b.wv = fp16( pre + "attention.wv.weight" );
		b.wo = fp16( pre + "attention.wo.weight" );
		b.w1 = fp16( pre + "feed_forward.w1.weight" );
		b.w3 = fp16( pre + "feed_forward.w3.weight" );
		std::vector<float> w2 = host( pre + "feed_forward.w2.weight", static_cast<size_t>( H ) * I );
		for ( float& x : w2 ) x /= kMlpScale;
		b.w2 = upload( w2, H, I );
	}
	pre_mm_norm_w_ = fp16( "pre_mm_projector_norm.weight" );
	merge_w_ = fp16( "patch_merger.merging_layer.weight" );   // [hidden, 4 * hidden]
	ad_in_ = fp16( "vision_language_adapter.w_in.weight" );
	ad_out_ = fp16( "vision_language_adapter.w_out.weight" );
	// the [IMG_BREAK] and [IMG_END] rows of the token embedding, as the language model looks them up (BF16 to FP16)
	{
		const pod::SafeTensorMeta* m = repo.find( "tok_embeddings.weight" );
		const auto* e = m ? static_cast<const uint16_t*>( repo.cpu_data( "tok_embeddings.weight" ) ) : nullptr;
		ENGINE_ASSERT( e != nullptr && m->dtype == pod::DType::BF16 && m->shape[1] == O, "vision: the token embedding must be BF16 [vocab, dim]" );
		auto row = [&]( int tok, std::vector<backend::half_t>* out ) {
			out->resize( O );
			for ( int i = 0; i < O; ++i ) {
				const uint32_t u = static_cast<uint32_t>( e[static_cast<size_t>( tok ) * O + i] ) << 16;
				float f;
				std::memcpy( &f, &u, 4 );
				( *out )[i] = backend::from_float_half( f );
			}
		};
		row( c.break_token, &break_row_ );
		row( c.end_token, &end_row_ );
	}

	d_zero_ = take<backend::half_t>( arena, H );
	backend::memset_async( d_zero_, 0, static_cast<size_t>( H ) * sizeof( backend::half_t ), stream );
	d_patches_ = take<backend::half_t>( arena, P * Pc );
	d_hidden_ = take<float>( arena, P * H );
	d_cos_ = take<float>( arena, P * hd );
	d_sin_ = take<float>( arena, P * hd );
	d_ln_ = take<backend::half_t>( arena, P * H );
	d_q_ = take<backend::half_t>( arena, P * H );
	d_k_ = take<backend::half_t>( arena, P * H );
	d_v_ = take<backend::half_t>( arena, P * H );
	d_attn_ = take<backend::half_t>( arena, P * H );
	d_gate_ = take<backend::half_t>( arena, P * std::max( I, 2 * Pc ) );   // also the FP32 patch staging
	d_up_ = take<backend::half_t>( arena, P * I );
	d_gathered_ = take<backend::half_t>( arena, T * 4 * H );
	d_merged_ = take<backend::half_t>( arena, T * H );
	d_ad_ = take<backend::half_t>( arena, T * O );
	d_out_ = take<backend::half_t>( arena, T * O );
	if ( d_out_ == nullptr ) return false;
	backend::stream_sync( stream );

	params_ = engine::loader::VisionParams{};
	params_.patch_size = c.patch;
	params_.merge_size = c.merge;
	params_.temporal_patch_size = 1;
	params_.mistral = true;
	params_.max_image_size = c.max_image_size;
	params_.max_tokens = max_tokens;
	const float mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f }, sd[3] = { 0.26862954f, 0.26130258f, 0.27577711f };   // mistral_common's DATASET_MEAN / STD
	for ( int i = 0; i < 3; ++i ) {
		params_.mean[i] = mean[i];
		params_.stddev[i] = sd[i];
	}
	loaded_ = true;
	LOG_INFO( "[vision] NemoChonk (Pixtral) tower: %d blocks of %d, images up to %d tokens (%d px sides), %.2f GiB\n", c.depth, H, max_tokens, c.max_image_size,
		( weights + scratch ) / 1073741824.0 );
	return true;
}

bool NemoChonkVisionTower::encode( const engine::loader::PreparedImage& img, std::vector<backend::half_t>* out, backend::stream_t stream ) {
	if ( !loaded_ ) return false;
	const NemoChonkVisionConfig& c = cfg_;
	const int m = img.num_patches(), gh = img.grid_h, gw = img.grid_w;
	if ( m < 4 || m > max_patches_ || gh % c.merge != 0 || gw % c.merge != 0 ) {
		LOG_WARN( "[vision] image has %d patches, limit is %d\n", m, max_patches_ );
		return false;
	}
	const int H = c.hidden, I = c.intermediate, O = c.out_hidden, hd = c.head_dim(), P = c.patch_dim(), Pc = c.patch_cols();
	const int tokens = m / 4, mh = gh / c.merge, mw = gw / c.merge;
	using engine::modules::Vision;
	using engine::modules::NemoChonk;

	// patches padded to patch_cols, staged as FP32 in the gate buffer and narrowed on the device; the rotary tables
	std::vector<float> padded( static_cast<size_t>( m ) * Pc, 0.0f ), cs, sn;
	for ( int r = 0; r < m; ++r ) std::copy( img.patches.begin() + static_cast<size_t>( r ) * P, img.patches.begin() + static_cast<size_t>( r + 1 ) * P, padded.begin() + static_cast<size_t>( r ) * Pc );
	rotary_tables( gh, gw, c.merge, hd, c.theta, &cs, &sn );
	backend::memcpy_async( d_gate_, padded.data(), padded.size() * sizeof( float ), backend::Copy::H2D, stream );
	backend::memcpy_async( d_cos_, cs.data(), cs.size() * sizeof( float ), backend::Copy::H2D, stream );
	backend::memcpy_async( d_sin_, sn.data(), sn.size() * sizeof( float ), backend::Copy::H2D, stream );
	backend::stream_sync( stream );   // the staging vectors die at return
	Vision::f32_to_f16( reinterpret_cast<const float*>( d_gate_ ), d_patches_, padded.size(), stream );
	// hidden = RMSNorm( patches . conv ): the convolution into FP32, normed to FP16, back into the FP32 stream
	Vision::patch_embed( d_patches_, patch_w_.ptr<const backend::half_t>(), d_zero_, nullptr, d_hidden_, m, H, Pc, stream );
	Vision::rms_norm( d_hidden_, ln_pre_w_.ptr<const backend::half_t>(), d_ln_, m, H, c.eps, stream );
	backend::memset_async( d_hidden_, 0, static_cast<size_t>( m ) * H * sizeof( float ), stream );
	Vision::bias_residual( d_hidden_, d_ln_, d_zero_, m, H, stream );

	const float scale = 1.0f / std::sqrt( static_cast<float>( hd ) );
	auto gemm16 = [&]( const backend::half_t* a, const pod::TensorView& w, backend::half_t* o, int rows, int n, int k ) {
		Vision::dense_gemm( a, w.ptr<const backend::half_t>(), o, rows, n, k, stream );
	};
	for ( const Block& b : blocks_ ) {
		Vision::rms_norm( d_hidden_, b.attn_norm.ptr<const backend::half_t>(), d_ln_, m, H, c.eps, stream );
		gemm16( d_ln_, b.wq, d_q_, m, H, H );
		gemm16( d_ln_, b.wk, d_k_, m, H, H );
		gemm16( d_ln_, b.wv, d_v_, m, H, H );
		Vision::qkv_bias_rope( d_q_, d_k_, d_v_, d_zero_, d_zero_, d_zero_, d_cos_, d_sin_, m, c.heads, hd, stream );
		Vision::attention( d_q_, d_k_, d_v_, d_attn_, m, c.heads, hd, scale, stream );
		NemoChonk::gemm_f32( d_attn_, b.wo.ptr<const backend::half_t>(), d_hidden_, m, H, H, 1.0f, stream );   // hidden += attn . wo (FP32)
		Vision::rms_norm( d_hidden_, b.ffn_norm.ptr<const backend::half_t>(), d_ln_, m, H, c.eps, stream );
		gemm16( d_ln_, b.w1, d_gate_, m, I, H );
		gemm16( d_ln_, b.w3, d_up_, m, I, H );
		NemoChonk::vision_swiglu( d_gate_, d_up_, d_gate_, static_cast<size_t>( m ) * I, kMlpScale, stream );
		NemoChonk::gemm_f32( d_gate_, b.w2.ptr<const backend::half_t>(), d_hidden_, m, H, I, 1.0f, stream );   // hidden += mlp . w2 (FP32)
	}
	Vision::rms_norm( d_hidden_, pre_mm_norm_w_.ptr<const backend::half_t>(), d_ln_, m, H, c.eps, stream );
	// the 2 x 2 merge: a cell's four patches channel-major (F.unfold's order), one linear; then the adapter
	Vision::merge_gather( d_ln_, d_gathered_, tokens, H, 4, stream );
	gemm16( d_gathered_, merge_w_, d_merged_, tokens, H, 4 * H );
	gemm16( d_merged_, ad_in_, d_ad_, tokens, O, H );
	Vision::bias_act( d_ad_, nullptr, tokens, O, Vision::ACT_GELU_TANH, stream );
	gemm16( d_ad_, ad_out_, d_out_, tokens, O, O );

	std::vector<backend::half_t> rows( static_cast<size_t>( tokens ) * O );
	backend::memcpy_async( rows.data(), d_out_, rows.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	out->resize( static_cast<size_t>( span_tokens( mh, mw ) ) * O );
	for ( int y = 0; y < mh; ++y ) {
		backend::half_t* dst = out->data() + static_cast<size_t>( y ) * ( mw + 1 ) * O;
		std::copy( rows.begin() + static_cast<size_t>( y ) * mw * O, rows.begin() + static_cast<size_t>( y + 1 ) * mw * O, dst );
		const std::vector<backend::half_t>& tail = y + 1 < mh ? break_row_ : end_row_;
		std::copy( tail.begin(), tail.end(), dst + static_cast<size_t>( mw ) * O );
	}
	return true;
}

} // namespace engine::models
