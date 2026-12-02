#include "engine/spec/dfly2.h"
#include "engine/loader/safetensors.h"
#include <nlohmann/json.hpp>
#include <fstream>

namespace engine::spec {

namespace {

using json = nlohmann::json;

bool fail( std::string* err, const std::string& what ) {
	if ( err ) *err = what;
	return false;
}

template <typename T> bool take( const json& j, const char* key, T& out ) {
	if ( !j.contains( key ) || j[key].is_null() ) return false;
	out = j[key].get<T>();
	return true;
}

}   // namespace

bool read_dfly2_config( const std::string& dir, DFly2Config& c, std::string* err ) {
	std::ifstream f( dir + "/config.json" );
	const json cfg = f ? json::parse( f, nullptr, false ) : json();
	if ( cfg.is_discarded() || !cfg.is_object() ) return fail( err, dir + "/config.json is missing or not JSON" );
	const bool ds = cfg.contains( "dfly_config" );
	const bool glm = cfg.contains( "dflash_config" );
	if ( ds == glm ) return fail( err, "config.json has neither or both of dfly_config (DSV4.1) and dflash_config (GLM)" );
	c = DFly2Config();
	c.kind = ds ? DFly2Config::Kind::DSV41 : DFly2Config::Kind::GLM;
	const json& t = ds ? cfg.value( "text_config", json::object() ) : cfg;
	const json& d = ds ? cfg["dfly_config"] : cfg["dflash_config"];
	if ( !t.is_object() ) return fail( err, "text_config is not an object" );

	take( d, "block_size", c.block_size );
	take( d, "mask_token_id", c.mask_token_id );
	if ( ds ) {
		bool cb = false;
		c.causal_block = take( d, "causal_block", cb ) ? cb : true;
	}
	else {
		bool cb = true;
		take( d, "causal", cb );
		c.causal_block = cb;
	}
	take( d, "target_kv_layers", c.kv_layers );
	if ( ds ) take( d, "target_index_layers", c.index_layers );
	else if ( d.contains( "target_index_layer" ) && d["target_index_layer"].is_array() ) take( d, "target_index_layer", c.index_layers );
	else if ( d.contains( "target_index_layer" ) ) c.index_layers.assign( c.kv_layers.size(), d["target_index_layer"].get<int>() );
	else c.index_layers = c.kv_layers;
	take( d, ds ? "index_topk" : "target_index_topk", c.index_topk );
	if ( c.index_topk == 0 ) take( t, "index_topk", c.index_topk );
	take( d, "context_local_window", c.local_window );
	if ( ds ) take( t, "sliding_window", c.local_window );
	const json& hcj = d.value( "hidden_correction", json::object() );
	take( hcj, "intermediate_size", c.corr_intermediate );
	const json& att = ds ? d.value( "attentive_correction", json::object() ) : hcj.value( "attentive", json::object() );
	int src = -1;
	take( att, "source_layer", src );
	take( att, "max_block_slots", c.max_block_slots );
	const std::string fusion = d.value( "mtp_fusion", "" );
	const std::string mode = att.value( "block_mode", "" ), kvin = att.value( "block_kv_in", "" );

	take( t, "num_hidden_layers", c.layers );
	c.layers = static_cast<int>( c.kv_layers.size() );   // the drafter has one layer per paired target layer
	take( t, "hidden_size", c.hidden );
	take( t, "num_attention_heads", c.heads );
	take( t, "q_lora_rank", c.q_lora );
	take( t, "vocab_size", c.vocab );
	take( t, "num_experts_per_tok", c.top_k );
	take( t, "moe_intermediate_size", c.moe_inter );
	take( t, "n_shared_experts", c.shared_experts );
	take( t, "hc_mult", c.hc_mult );
	take( t, "hc_sinkhorn_iters", c.hc_iters );
	take( t, "rms_norm_eps", c.rms_eps );
	take( t, "hc_eps", c.hc_eps );
	take( t, "routed_scaling_factor", c.routed_scale );
	take( t, "swiglu_limit", c.swiglu_limit );
	if ( !ds ) {
		take( t, "n_routed_experts", c.experts );
		take( t, "kv_lora_rank", c.kv_lora );
		take( t, "qk_nope_head_dim", c.nope );
		take( t, "v_head_dim", c.v_dim );
		int rope = 0;
		take( t, "qk_rope_head_dim", rope );
		if ( rope != 0 ) return fail( err, "the GLM drafter is NoPE (qk_rope_head_dim 0)" );
		if ( !t.value( "mla_use_nope", false ) ) return fail( err, "the GLM drafter needs mla_use_nope" );
	}
	else {
		take( t, "head_dim", c.head_dim );
		take( t, "o_groups", c.o_groups );
		take( t, "o_lora_rank", c.o_lora );
		take( t, "qk_rope_head_dim", c.rope_dim );
		c.window = c.local_window;
		const json& r = d.value( "rope", json::object() );
		take( r, "theta", c.rope_theta );
		take( r, "factor", c.rope_factor );
		take( r, "beta_fast", c.rope_beta_fast );
		take( r, "beta_slow", c.rope_beta_slow );
		take( r, "original_seq_len", c.rope_orig_len );
		// the experts are not in the config (its n_routed_experts is the target's): dfly2_check_checkpoint reads them from the router
	}

	if ( c.block_size < 2 || c.block_size > c.max_block_slots ) return fail( err, "block_size out of range" );
	if ( c.kv_layers.empty() || c.index_layers.size() != c.kv_layers.size() ) return fail( err, "target_kv_layers / index layers do not pair up" );
	if ( c.index_topk <= 0 || c.corr_intermediate <= 0 ) return fail( err, "index_topk or the hidden correction's width is missing" );
	if ( fusion != "slot0" ) return fail( err, "mtp_fusion must be slot0" );
	if ( mode != "gated" || kvin != "hidden_embed" ) return fail( err, "the attentive correction must be block_mode gated, block_kv_in hidden_embed" );
	if ( src < -c.layers || src >= c.layers ) return fail( err, "attentive source_layer out of range" );
	c.attentive_source = ( src + c.layers ) % c.layers;
	if ( c.hidden <= 0 || c.heads <= 0 || c.q_lora <= 0 || c.hc_mult <= 1 || c.top_k <= 0 || c.moe_inter <= 0 ) return fail( err, "the text geometry is incomplete" );
	if ( ds ) {
		if ( c.head_dim <= 0 || c.o_groups <= 0 || c.o_lora <= 0 || c.rope_dim <= 0 || c.rope_theta <= 0 ) return fail( err, "the DSV4.1 attention geometry is incomplete" );
		if ( ( c.index_topk + c.local_window ) % 128 != 0 ) return fail( err, "index_topk + sliding_window must be a multiple of 128" );
	}
	else if ( c.kv_lora <= 0 || c.nope <= 0 || c.v_dim <= 0 || c.experts <= 0 ) return fail( err, "the GLM attention geometry is incomplete" );
	return true;
}

std::vector<DFly2Tensor> dfly2_tensors( const DFly2Config& c, int experts ) {
	std::vector<DFly2Tensor> v;
	const int64_t D = c.hidden, H = c.heads, Q = c.q_lora, C = c.corr_intermediate, S = c.max_block_slots;
	const int64_t M = c.mix(), W = static_cast<int64_t>( c.hc_mult ) * D, I = c.moe_inter, E = experts;
	const bool ds = c.kind == DFly2Config::Kind::DSV41;
	auto add = [&]( const std::string& n, std::vector<int64_t> s, bool opt = false ) { v.push_back( { n, std::move( s ), opt } ); };

	add( "model.final_norm.weight", { D } );
	add( "model.mtp_fusion.eh_proj.weight", { D, 2 * D } );
	add( "model.mtp_fusion.enorm.weight", { D } );
	add( "model.mtp_fusion.hnorm.weight", { D } );
	add( "model.mtp_fusion.gate", { D } );
	const std::string hc = "model.hidden_correction.";
	add( hc + "hidden_norm.weight", { D } );
	add( hc + "embed_norm.weight", { D } );
	add( hc + "gate_proj.weight", { C, 2 * D } );
	add( hc + "up_proj.weight", { C, 2 * D } );
	add( hc + "down_proj.weight", { D, C } );
	const std::string a = hc + "attention.";
	add( a + "block_sink", { H } );
	add( a + "block_rel_bias", { H, S } );
	add( a + "block_gate.weight", { H, 2 * D } );
	add( a + "block_gate_bias", { H, S } );
	if ( ds ) {
		const int64_t HD = c.head_dim, G = c.o_groups, R = c.o_lora;
		add( a + "attn_sink", { H } );
		add( a + "q_in.weight", { Q, 2 * D } );
		add( a + "q_norm.weight", { Q } );
		add( a + "wq_b.weight", { H * HD, Q } );
		add( a + "kv_in.weight", { HD, 2 * D } );
		add( a + "kv_norm.weight", { HD } );
		add( a + "wo_a.weight", { G * R, H * HD / G } );
		add( a + "wo_b.weight", { D, G * R } );
	}
	else {
		const int64_t L = c.kv_lora, P = c.nope, V = c.v_dim;
		add( a + "q_in.weight", { Q, 2 * D } );
		add( a + "q_a_layernorm.weight", { Q } );
		add( a + "q_b_proj.weight", { H * P, Q } );
		add( a + "kv_in.weight", { L, 2 * D } );
		add( a + "kv_a_layernorm.weight", { L } );
		add( a + "kv_b_proj.weight", { H * ( P + V ), L } );
		add( a + "o_proj.weight", { D, H * V } );
	}
	for ( int i = 0; i < c.layers; ++i ) {
		const std::string p = "model.layers." + std::to_string( i ) + ".";
		for ( const char* h : { "hc_attn_fn", "hc_ffn_fn" } ) add( p + h, { M, W } );
		for ( const char* h : { "hc_attn_base", "hc_ffn_base" } ) add( p + h, { M } );
		for ( const char* h : { "hc_attn_scale", "hc_ffn_scale" } ) add( p + h, { 3 } );
		if ( ds ) {
			const int64_t HD = c.head_dim, G = c.o_groups, R = c.o_lora;
			add( p + "attn_norm.weight", { D } );
			add( p + "ffn_norm.weight", { D } );
			add( p + "attn.attn_sink", { H } );
			add( p + "attn.q_norm.weight", { Q } );
			add( p + "attn.kv_norm.weight", { HD } );
			add( p + "attn.wq_a.weight", { Q, D } );
			add( p + "attn.wq_b.weight", { H * HD, Q } );
			add( p + "attn.wkv.weight", { HD, D } );
			add( p + "attn.wo_a.weight", { G * R, H * HD / G } );
			add( p + "attn.wo_b.weight", { D, G * R } );
			add( p + "ffn.gate.weight", { E, D } );
			add( p + "ffn.gate.bias", { E } );
			add( p + "ffn.gate.bias_vl", { E }, true );
			add( p + "ffn.shared_experts.w1.weight", { I, D } );
			add( p + "ffn.shared_experts.w3.weight", { I, D } );
			add( p + "ffn.shared_experts.w2.weight", { D, I } );
			for ( int e = 0; e < E; ++e ) {
				const std::string x = p + "ffn.experts." + std::to_string( e ) + ".";
				add( x + "w1.weight", { I, D / 2 } );
				add( x + "w3.weight", { I, D / 2 } );
				add( x + "w2.weight", { D, I / 2 } );
				add( x + "w1.scale", { I, D / 32 } );
				add( x + "w3.scale", { I, D / 32 } );
				add( x + "w2.scale", { D, I / 32 } );
			}
		}
		else {
			const int64_t L = c.kv_lora, P = c.nope, V = c.v_dim, SI = I * c.shared_experts;
			add( p + "input_layernorm.weight", { D } );
			add( p + "post_attention_layernorm.weight", { D } );
			add( p + "self_attn.q_a_proj.weight", { Q, D } );
			add( p + "self_attn.q_a_layernorm.weight", { Q } );
			add( p + "self_attn.q_b_proj.weight", { H * P, Q } );
			add( p + "self_attn.kv_a_proj_with_mqa.weight", { L, D } );
			add( p + "self_attn.kv_a_layernorm.weight", { L } );
			add( p + "self_attn.kv_b_proj.weight", { H * ( P + V ), L } );
			add( p + "self_attn.o_proj.weight", { D, H * V } );
			add( p + "mlp.gate.weight", { E, D } );
			add( p + "mlp.gate.e_score_correction_bias", { E } );
			add( p + "mlp.shared_experts.gate_proj.weight", { SI, D } );
			add( p + "mlp.shared_experts.up_proj.weight", { SI, D } );
			add( p + "mlp.shared_experts.down_proj.weight", { D, SI } );
			for ( int e = 0; e < E; ++e ) {
				const std::string x = p + "mlp.experts." + std::to_string( e ) + ".";
				add( x + "gate_proj.weight", { I, D } );
				add( x + "up_proj.weight", { I, D } );
				add( x + "down_proj.weight", { D, I } );
			}
		}
	}
	return v;
}

bool dfly2_check_checkpoint( const std::string& dir, DFly2Config& c, std::vector<std::string>* problems ) {
	engine::loader::SafeTensorsRepo repo;
	if ( !repo.open( dir.c_str() ) ) {
		if ( problems ) problems->push_back( "cannot open the checkpoint " + dir );
		return false;
	}
	int experts = c.experts;
	if ( c.kind == DFly2Config::Kind::DSV41 ) {
		const auto* g = repo.find( "model.layers.0.ffn.gate.weight" );
		if ( !g || g->ndim != 2 ) {
			if ( problems ) problems->push_back( "model.layers.0.ffn.gate.weight is missing" );
			return false;
		}
		experts = c.experts = g->shape[0];
	}
	bool ok = true;
	for ( const auto& t : dfly2_tensors( c, experts ) ) {
		const auto* m = repo.find( t.name.c_str() );
		// quantized by volta_quantize (EXL3): a .trellis in place of the .weight (and of a DeepSeek expert's .scale)
		if ( !m && t.name.size() > 7 && t.name.compare( t.name.size() - 7, 7, ".weight" ) == 0 && repo.find( ( t.name.substr( 0, t.name.size() - 7 ) + ".trellis" ).c_str() ) ) continue;
		if ( !m && t.name.size() > 6 && t.name.compare( t.name.size() - 6, 6, ".scale" ) == 0 && repo.find( ( t.name.substr( 0, t.name.size() - 6 ) + ".trellis" ).c_str() ) ) continue;
		if ( !m ) {
			if ( !t.optional ) { ok = false; if ( problems ) problems->push_back( "missing " + t.name ); }
			continue;
		}
		bool same = m->ndim == static_cast<int>( t.shape.size() );
		for ( int d = 0; same && d < m->ndim; ++d ) same = m->shape[d] == t.shape[d];
		if ( !same ) {
			ok = false;
			if ( problems ) {
				std::string got;
				for ( int d = 0; d < m->ndim; ++d ) got += ( d ? "x" : "" ) + std::to_string( m->shape[d] );
				std::string want;
				for ( size_t d = 0; d < t.shape.size(); ++d ) want += ( d ? "x" : "" ) + std::to_string( t.shape[d] );
				problems->push_back( t.name + ": shape " + got + ", expected " + want );
			}
		}
	}
	return ok;
}

} // namespace engine::spec
