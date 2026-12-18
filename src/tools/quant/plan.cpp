#include "plan.h"
#include "engine/core/log.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <sys/stat.h>

namespace engine::tools::quant {

namespace {

bool exists( const std::string& p ) {
	struct stat st {};
	return stat( p.c_str(), &st ) == 0;
}

std::string site_file( const std::string& dir, int layer, int site, int rank ) {
	char buf[64];
	std::snprintf( buf, sizeof( buf ), "/L%02d_s%d_r%d.f32", layer, site, rank );
	return dir + buf;
}

// One file (rank 0), or every rank's (a row-parallel input); none when any is missing
std::vector<std::string> site_files( const std::string& dir, int layer, int site, bool per_rank, int ranks ) {
	std::vector<std::string> out;
	for ( int r = 0; r < ( per_rank ? ranks : 1 ); ++r ) {
		const std::string p = site_file( dir, layer, site, r );
		if ( !exists( p ) ) return {};
		out.push_back( p );
	}
	return out;
}

struct Site {
	int site = -1;
	bool per_rank = false;
	bool expert_down = false;
};

bool ends( const std::string& s, const char* suffix ) {
	const size_t n = std::strlen( suffix );
	return s.size() >= n && s.compare( s.size() - n, n, suffix ) == 0;
}

// The capture site of a decoder layer's projection (rest = the name after "<layers>.<L>.")
Site layer_site( const std::string& type, const std::string& rest ) {
	static const std::regex expert( R"(^mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$)" );
	std::smatch m;
	const bool is_expert = std::regex_match( rest, m, expert );
	if ( is_expert && m[1].str() == "down_proj" ) return { -1, false, true };
	const bool attn_in = ends( rest, "self_attn.q_proj" ) || ends( rest, "self_attn.k_proj" ) || ends( rest, "self_attn.v_proj" ) ||
		rest == "self_attn.indexer.index_qk_proj" || rest == "linear_attn.in_proj_qkv" || rest == "linear_attn.in_proj_z" ||
		rest == "self_attn.qkv_proj" || rest == "self_attn.q_a_proj" || rest == "self_attn.kv_a_proj_with_mqa";
	if ( attn_in ) return { 0, false, false };
	if ( rest == "self_attn.o_proj" || rest == "linear_attn.out_proj" ) return { 2, true, false };
	const bool mlp_in = is_expert || rest == "mlp.gate_proj" || rest == "mlp.up_proj" || rest == "mlp.shared_expert.gate_proj" ||
		rest == "mlp.shared_expert.up_proj" || rest == "mlp.shared_experts.gate_proj" || rest == "mlp.shared_experts.up_proj";
	if ( mlp_in ) return { 1, false, false };
	if ( type == "glm5_next" ) {
		if ( rest == "self_attn.q_b_proj" || rest == "self_attn.indexer.wq_b" ) return { 4, false, false };
		if ( rest == "mlp.shared_experts.down_proj" || rest == "mlp.down_proj" ) return { 3, false, false };
	} else if ( type == "qwen4_exp" ) {
		if ( rest == "mlp.shared_expert.down_proj" ) return { 3, false, false };
	} else {
		// Qwen3.5-family dense: down_proj's input channels are split over the ranks
		if ( rest == "mlp.down_proj" ) return { 3, true, false };
	}
	return {};
}

} // namespace

bool Model::read( const std::string& dir ) {
	std::ifstream f( dir + "/config.json" );
	if ( !f ) {
		// NemoChonk (Mistral's release): params.json; its routed experts read the latent and are non-gated (the clamped squared ReLU)
		std::ifstream pf( dir + "/params.json" );
		if ( pf ) {
			std::stringstream ps;
			ps << pf.rdbuf();
			const auto p = nlohmann::json::parse( ps.str(), nullptr, false );
			if ( !p.is_discarded() && p.is_object() && p.contains( "hybrid_layer_pattern" ) && p.contains( "moe" ) && p["moe"].is_object() ) {
				type = "nemochonk";
				pattern = p.value( "hybrid_layer_pattern", "" );
				layers = static_cast<int>( pattern.size() );
				hidden = p["moe"].value( "expert_latent_dim", 0 );
				experts = p["moe"].value( "num_experts", 0 );
				gated = false;
				relu2_clamp = p.value( "squared_relu_tanh_clamp_scale", 0.0f );
				return hidden > 0 && experts > 0 && relu2_clamp > 0.0f;
			}
		}
		LOG_ERROR( "[volta_quantize] %s has no config.json", dir.c_str() );
		return false;
	}
	std::stringstream ss;
	ss << f.rdbuf();
	const auto c = nlohmann::json::parse( ss.str(), nullptr, false );
	if ( c.is_discarded() ) return false;
	type = c.value( "model_type", "" );
	if ( type == "qwen4_moe" ) type = "qwen4_exp";   // Qwen4-35B-A3B: the same layout at other sizes
	const bool dfly = type == "deepseek_v41" && c.contains( "dfly_config" );
	if ( dfly ) type = "deepseek_v41_dfly2";   // AngelSlim's DFly2 drafter: the target's model type, its own tensor names
	const auto& t = c.contains( "text_config" ) ? c["text_config"] : c;
	layers = t.value( "num_hidden_layers", 0 );
	hidden = t.value( "hidden_size", 0 );
	experts = t.value( "num_experts", t.value( "n_routed_experts", 0 ) );
	swiglu_limit = t.value( "swiglu_limit", 0.0f );
	o_groups = t.value( "o_groups", 0 );
	if ( dfly ) layers = static_cast<int>( c["dfly_config"].value( "target_kv_layers", nlohmann::json::array() ).size() );   // the config's layer and expert counts are the target's
	return !type.empty();
}

namespace {

// DeepSeek-V4.1 (the original's names; deepseek_v41.cpp's capture): per layer site 0 the attention input (wq_a, wkv), 1 the FFN input (the
// shared and routed experts' w1 / w3), 2 wo_b's input (its input rows split over the ranks), 3 the shared expert's w2 input (whole, rank 0),
// 4 wq_b's input (q_norm's output), 5 engram.wkv's input, 6 + g the input of wo_a's output group g (on the rank that owns the group); the head's
// input is layer <layers>, site 0. A routed expert's w2 takes its activation's Hessian (route dump)
void deepseek_sources( const Model& m, const std::string& dir, int ranks, PlanTensor& t ) {
	if ( t.base == "head" ) {
		t.hess = site_files( dir, m.layers, 0, false, ranks );
		return;
	}
	static const std::regex layer_re( R"(^layers\.(\d+)\.(.+)$)" );
	std::smatch mm;
	if ( !std::regex_match( t.base, mm, layer_re ) ) return;
	const int layer = std::stoi( mm[1].str() );
	t.layer = layer;
	const std::string rest = mm[2].str(), pre = "layers." + mm[1].str() + ".ffn.experts";
	static const std::regex expert( R"(^ffn\.experts\.(\d+)\.(w1|w2|w3)$)" ), wo_a( R"(^attn\.wo_a\.slice\.(\d+)$)" );
	std::smatch em;
	if ( std::regex_match( rest, em, expert ) ) {
		const int e = std::stoi( em[1].str() );
		if ( em[2].str() == "w2" ) {
			t.down_layer = layer;
			t.down_expert = e;
			t.src_layer_prefix = pre;
			t.src_gate = pre + "." + em[1].str() + ".w1";
			t.src_up = pre + "." + em[1].str() + ".w3";
			return;
		}
		t.gate_up_expert = e;
		t.hess = site_files( dir, layer, 1, false, ranks );
		return;
	}
	if ( std::regex_match( rest, em, wo_a ) ) {
		const int g = std::stoi( em[1].str() ), per_rank = m.o_groups > 0 && ranks > 0 ? std::max( 1, m.o_groups / ranks ) : 1;
		const std::string p = site_file( dir, layer, 6 + g, g / per_rank );
		if ( exists( p ) ) t.hess = { p };
		return;
	}
	int site = -1;
	bool per_rank = false;
	if ( rest == "attn.wq_a" || rest == "attn.wkv" ) site = 0;
	else if ( rest == "ffn.shared_experts.w1" || rest == "ffn.shared_experts.w3" ) site = 1;
	else if ( rest == "attn.wo_b" ) site = 2, per_rank = true;
	else if ( rest == "ffn.shared_experts.w2" ) site = 3;
	else if ( rest == "attn.wq_b" ) site = 4;
	else if ( rest == "engram.wkv" ) site = 5;
	if ( site >= 0 ) t.hess = site_files( dir, layer, site, per_rank, ranks );
}

// NemoChonk (nemochonk.cpp's capture, per checkpoint sublayer; an MoE's tensors under its mixer's index): a routed expert's w1 reads the latent
// (site 1); its w2 the activation of its own rows (route dump: the latent rows, the up projection w1, no gate)
void nemochonk_sources( const Model& m, const std::string& dir, int ranks, PlanTensor& t ) {
	(void) m;
	static const std::regex expert( R"(^layers\.(\d+)\.experts\.(\d+)\.(w1|w2)$)" );
	std::smatch em;
	if ( !std::regex_match( t.base, em, expert ) ) return;
	const int layer = std::stoi( em[1].str() ), e = std::stoi( em[2].str() );
	t.layer = layer;
	if ( em[3].str() == "w2" ) {
		const std::string pre = "layers." + em[1].str() + ".experts";
		t.down_layer = layer;
		t.down_expert = e;
		t.src_layer_prefix = pre;
		t.src_up = pre + "." + em[2].str() + ".w1";
		return;
	}
	t.gate_up_expert = e;
	t.hess = site_files( dir, layer, 1, false, ranks );
}

// The GLM DFly2 drafter (glm5_next_text, AngelSlim's names; glm5_next.cpp's dfly2_hessian_dir capture): per draft layer site 1 the FFN input, which
// every expert's gate / up projection reads; a down projection takes its activation's Hessian (route dump, the drafter's layers are 0 to 2)
void glm_dfly2_sources( const Model& m, const std::string& dir, int ranks, PlanTensor& t ) {
	static const std::regex re( R"(^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)$)" );
	std::smatch mm;
	if ( !std::regex_match( t.base, mm, re ) ) return;
	const int layer = std::stoi( mm[1].str() ), e = std::stoi( mm[2].str() );
	t.layer = layer;
	if ( mm[3].str() == "down_proj" ) {
		t.down_layer = layer;
		t.down_expert = e;
		t.src_layer_prefix = "model.layers." + mm[1].str() + ".mlp.experts";
		return;
	}
	t.gate_up_expert = e;
	t.hess = site_files( dir, layer, 1, false, ranks );
	( void ) m;
}

// The DeepSeek DFly2 drafter (deepseek_v41_dfly2, "model.layers.L.ffn.experts.E.w1 / w3 / w2"; deepseek_v41.cpp's dfly2_hessian_dir capture): per draft layer
// site 1 the FFN input, which every expert's w1 / w3 reads; w2 takes its activation's Hessian (route dump, the drafter's layers are 0 to 2)
void deepseek_dfly2_sources( const Model& m, const std::string& dir, int ranks, PlanTensor& t ) {
	static const std::regex re( R"(^model\.layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)$)" );
	std::smatch mm;
	if ( !std::regex_match( t.base, mm, re ) ) return;
	const int layer = std::stoi( mm[1].str() ), e = std::stoi( mm[2].str() );
	const std::string pre = "model.layers." + mm[1].str() + ".ffn.experts";
	t.layer = layer;
	if ( mm[3].str() == "w2" ) {
		t.down_layer = layer;
		t.down_expert = e;
		t.src_layer_prefix = pre;
		t.src_gate = pre + "." + mm[2].str() + ".w1";
		t.src_up = pre + "." + mm[2].str() + ".w3";
		return;
	}
	t.gate_up_expert = e;
	t.hess = site_files( dir, layer, 1, false, ranks );
	( void ) m;
}

} // namespace

void hessian_sources( const Model& m, const std::string& dir, int ranks, PlanTensor& t ) {
	t.hess.clear();
	t.down_layer = t.down_expert = t.gate_up_expert = -1;
	if ( dir.empty() ) return;
	if ( m.type == "deepseek_v41_dfly2" ) {
		deepseek_dfly2_sources( m, dir, ranks, t );
		return;
	}
	if ( m.type == "nemochonk" ) {
		nemochonk_sources( m, dir, ranks, t );
		return;
	}
	if ( m.type == "deepseek_v41" ) {
		deepseek_sources( m, dir, ranks, t );
		return;
	}
	if ( m.type == "glm5_next_text" ) {
		glm_dfly2_sources( m, dir, ranks, t );
		return;
	}
	// The LM head's input: site 5 on GLM, site 4 otherwise, recorded under layer 0
	if ( t.base == "lm_head" ) {
		t.hess = site_files( dir, 0, m.type == "glm5_next" ? 5 : 4, false, ranks );
		return;
	}
	// Flash-Next's MTP head: its block is layer N (the decoder's layer count), its input projections layer N + 1
	if ( m.type == "qwen4_exp" && t.base == "mtp.fc_embedding" ) {
		t.hess = site_files( dir, m.layers + 1, 0, false, ranks );
		return;
	}
	if ( m.type == "qwen4_exp" && t.base == "mtp.fc_hidden" ) {
		t.hess = site_files( dir, m.layers + 1, 1, false, ranks );
		return;
	}
	static const std::regex layer_re( R"(^(model\.language_model\.layers|mtp\.layers)\.(\d+)\.(.+)$)" );
	std::smatch mm;
	if ( !std::regex_match( t.base, mm, layer_re ) ) return;
	const bool mtp = mm[1].str() == "mtp.layers";
	int layer = std::stoi( mm[2].str() );
	if ( mtp ) {
		if ( m.type != "qwen4_exp" ) return;
		layer = m.layers + layer;
	} else if ( m.type == "glm5_next" && layer >= m.layers ) {
		return;   // GLM's NVFP4-only MTP layer
	}
	t.layer = layer;
	const std::string rest = mm[3].str();
	const Site s = layer_site( m.type, rest );
	if ( s.expert_down ) {
		static const std::regex e_re( R"(^mlp\.experts\.(\d+)\.down_proj$)" );
		std::smatch em;
		std::regex_match( rest, em, e_re );
		t.down_layer = layer;
		t.down_expert = std::stoi( em[1].str() );
		t.src_layer_prefix = mm[1].str() + "." + mm[2].str() + ".mlp.experts";
		return;
	}
	if ( s.site < 0 ) return;
	static const std::regex gu_re( R"(^mlp\.experts\.(\d+)\.(gate_proj|up_proj)$)" );
	std::smatch gm;
	if ( std::regex_match( rest, gm, gu_re ) ) t.gate_up_expert = std::stoi( gm[1].str() );
	t.hess = site_files( dir, layer, s.site, s.per_rank, ranks );
}

} // namespace engine::tools::quant
