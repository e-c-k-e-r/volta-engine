// The glm5_next training model (engine/train/glm5_next.h): loading a range of layers of a GLM-5.3-Flash EXL3 checkpoint (tensor parallel: a
// rank's share of them), each layer's forward and its backward (the forward recomputed) and the head's norm; the routed experts, the loss over
// the vocabulary and Adam are moe_core.h's.
#include "engine/train/glm5_next.h"
#include "moe_core.h"
#include "engine/config.h"
#include "engine/core/log.h"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>

namespace engine::train::glm5_next {

namespace q4 = engine::train::qwen4_exp;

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
	dense_layers = t.value( "first_k_dense_replace", dense_layers );
	int kda_dim = kKdaDim;
	if ( t.contains( "linear_attn_config" ) ) {
		const auto& la = t["linear_attn_config"];
		kda_heads = la.value( "num_heads", kda_heads );
		kda_dim = la.value( "head_dim", kda_dim );
		gate_lower = la.value( "gate_lower_bound", gate_lower );
		if ( la.contains( "full_attn_layers" ) ) full_layers = la["full_attn_layers"].get<std::vector<int>>();
	}
	heads = t.value( "num_attention_heads", heads );
	head_dim = t.value( "qk_nope_head_dim", head_dim );
	const int rope = t.value( "qk_rope_head_dim", 0 ), v_dim = t.value( "v_head_dim", head_dim );
	q_rank = t.value( "q_lora_rank", q_rank );
	kv_rank = t.value( "kv_lora_rank", kv_rank );
	experts = t.value( "n_routed_experts", experts );
	top_k = t.value( "num_experts_per_tok", top_k );
	inter = t.value( "moe_intermediate_size", inter );
	dense_inter = t.value( "intermediate_size", dense_inter );
	shared_inter = inter * t.value( "n_shared_experts", 1 );
	route_scale = t.value( "routed_scaling_factor", route_scale );
	swiglu_limit = t.value( "swiglu_limit", swiglu_limit );
	vocab = t.value( "vocab_size", vocab );
	eps = t.value( "rms_norm_eps", eps );
	hc_eps = t.value( "hc_eps", hc_eps );
	sinkhorn = t.value( "hc_sinkhorn_iters", sinkhorn );
	// the training forms' fixed shapes: four streams, KDA heads of 128, MLA without a rotary part and value heads as wide as the keys
	return hc == kHc && kda_dim == kKdaDim && rope == 0 && v_dim == head_dim;
}

bool Config::full_attention( int layer ) const { return std::find( full_layers.begin(), full_layers.end(), layer ) != full_layers.end(); }

namespace {

struct Layer {
	int L = 0;
	bool mla = false, moe = false;
	MhcSite hcA, hcF;                  // the attention and FFN sites
	int h0 = 0, hl = 0;                // this rank's attention heads (KDA or MLA)
	Tuned o;                           // the attention's o_proj (this rank's input rows)
	// KDA: qkv_proj ([q | k | v] columns), the gates' dense projections (b_proj, f_b, g_b and the convolution: this rank's rows; f_a, g_a whole)
	Tuned qkv;
	const float *b_l = nullptr, *fa = nullptr, *fb_l = nullptr, *ga = nullptr, *gb_l = nullptr, *conv_l = nullptr, *alog_l = nullptr, *dt_l = nullptr;
	int fr = 0, gr = 0;                // f_a's and g_a's rows
	float *onorm = nullptr, *g_onorm = nullptr;
	// MLA: kv_b's rows of this rank's heads, their K rows and then their V rows ([2 hl head_dim, kv_rank])
	Tuned qa, qb, kva;
	const float* kvb_l = nullptr;
	float *qa_norm = nullptr, *g_qa_norm = nullptr, *kva_norm = nullptr, *g_kva_norm = nullptr;
	// the dense MLP (the MoE: MoeCore::moe_l)
	Tuned mg, mu, md;
	// the sublayer outputs of a kept forward (the rank's rows), for the next backward
	float *cyA = nullptr, *cyF = nullptr;
	bool cached = false;
};

} // namespace

struct Model::Impl : MoeCore {
	Config cfg;
	std::vector<Layer> layers;
	static constexpr int kKdaChunk = 64;
	static constexpr int kAttnBlock = 1024;

	void run( int L, const float* x_in, float* x_out, int T, const float* dx_out, float* dx_in, bool keep, int n_seqs );
	// Sublayers on a [T, hidden] (all rows) -> y [T, hidden], with ranks > 1 the rank's partial sum; with dy (all rows), the backward into da
	// (+=, partial) after the forward
	void kda( Layer& lw, const float* a, int T, float* y, const float* dy, float* da );
	void mla( Layer& lw, const float* a, int T, float* y, const float* dy, float* da );
};

Model::Model() : p_( std::make_unique<Impl>() ) {
	core_ = p_.get();
	p_->who = "glm5_next training model";
}

Model::~Model() = default;

bool Model::load( const std::string& dir, int first, int last, int device, int max_rows, int rank, int ranks, void* comm ) {
	Impl& m = *p_;
	if ( !cfg_.read( dir ) ) {
		LOG_ERROR( "[train] %s: no readable GLM-5.3-Flash config.json (or a shape the training forms do not cover)", dir.c_str() );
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
	if ( ranks > 1 && ( comm == nullptr || c.kda_heads % ranks || c.heads % ranks || c.experts % ranks || max_rows % ranks || c.vocab % 128 ||
		c.vocab / 128 < ranks ) ) {
		LOG_ERROR( "[train] %d ranks do not divide the model's heads, experts, vocabulary or %d rows", ranks, max_rows );
		return false;
	}
	m.hidden = c.hidden;
	m.experts = c.experts;
	m.top_k = c.top_k;
	m.inter = c.inter;
	m.shared_inter = c.shared_inter;
	m.vocab = c.vocab;
	m.route_scale = c.route_scale;
	m.swiglu_limit = c.swiglu_limit;
	m.routing = Routing::Sigmoid;
	m.own_label = "experts";
	const std::string P0 = "model.language_model.layers.";
	m.ffn_prefix = [P0]( int L ) { return P0 + std::to_string( L ) + ".mlp"; };
	m.expert_kinds[0] = "gate_proj";
	m.expert_kinds[1] = "up_proj";
	m.expert_kinds[2] = "down_proj";
	m.bias_name = "gate.e_score_correction_bias";
	if ( !m.open( dir, first, last, c.layers, device, max_rows, rank, ranks, comm ) ) return false;
	const int H = c.hidden;
	const size_t Rl = static_cast<size_t>( max_rows ) / ranks;
	{
		std::vector<int> moe_layers;
		for ( int L = first; L < last; ++L ) if ( c.moe( L ) ) moe_layers.push_back( L );
		m.plan_host_layers( last, moe_layers, "MoE layers" );
	}
	{
		MoeCore::Reserve R{ m };
		for ( int L = first; L < last; ++L ) {
			const std::string pre = P0 + std::to_string( L );
			for ( const char* s : { "attn", "ffn" } )
				for ( const char* p : { "_fn", "_base", "_scale" } ) R.dense_w( pre + ".hc_" + s + p );
			R.norm( pre + ".input_layernorm.weight" );
			R.norm( pre + ".post_attention_layernorm.weight" );
			if ( !c.full_attention( L ) ) {
				for ( const char* p : { "qkv_proj", "o_proj" } ) R.linear( pre + ".self_attn." + p, Kind::Shared );
				const std::string sa = pre + ".self_attn.";
				R.dense_w( sa + "b_proj.weight", R.numel( sa + "b_proj.weight" ) / ranks );
				R.dense_w( sa + "f_a_proj.weight" );
				R.dense_w( sa + "g_a_proj.weight" );
				R.dense_w( sa + "f_b_proj.weight", R.numel( sa + "f_b_proj.weight" ) / ranks );
				R.dense_w( sa + "g_b_proj.weight", R.numel( sa + "g_b_proj.weight" ) / ranks );
				R.dense_w( sa + "conv1d.weight", R.numel( sa + "conv1d.weight" ) / ranks );
				R.dense_w( sa + "A_log", R.numel( sa + "A_log" ) / ranks );
				R.dense_w( sa + "dt_bias", R.numel( sa + "dt_bias" ) / ranks );
				R.norm( sa + "o_norm.weight" );
			}
			else {
				for ( const char* p : { "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj" } ) R.linear( pre + ".self_attn." + p, Kind::Shared );
				R.norm( pre + ".self_attn.q_a_layernorm.weight" );
				R.norm( pre + ".self_attn.kv_a_layernorm.weight" );
				R.dense_w( pre + ".self_attn.kv_b_proj.weight", R.numel( pre + ".self_attn.kv_b_proj.weight" ) / ranks );
			}
			if ( !c.moe( L ) ) {
				for ( const char* p : { "gate_proj", "up_proj", "down_proj" } ) R.linear( pre + ".mlp." + p, Kind::Shared );
			}
			else R.moe( L, m.host_layer[L - first] );
			R.extra += m.keep_outputs ? 2 * R.al( Rl * H * sizeof( float ) ) : 0;
		}
		if ( m.head ) {
			R.norm( "model.language_model.norm.weight" );
			R.linear( "lm_head", Kind::Shared );
		}
		if ( !m.allocate( R, false ) ) return false;
		m.dense_t.reserve( static_cast<size_t>( last - first ) * 8 + 4 );
	}
	for ( int L = first; L < last; ++L ) {
		Layer lw;
		const std::string pre = P0 + std::to_string( L ), sa = pre + ".self_attn.";
		lw.L = L;
		lw.mla = c.full_attention( L );
		lw.moe = c.moe( L );
		auto site = [&]( const char* s, const char* norm ) {
			MhcSite w;
			w.hidden = H;
			w.fn = m.dense( pre + ".hc_" + s + "_fn" );
			w.base = m.dense( pre + ".hc_" + s + "_base" );
			w.scale = m.dense( pre + ".hc_" + s + "_scale" );
			w.norm_w = m.norm_weights( pre + "." + norm + ".weight", &w.gnorm );
			w.iters = c.sinkhorn;
			w.hc_eps = c.hc_eps;
			w.norm_eps = c.eps;
			return w;
		};
		lw.hcA = site( "attn", "input_layernorm" );
		lw.hcF = site( "ffn", "post_attention_layernorm" );
		if ( !lw.mla ) {
			lw.hl = c.kda_heads / ranks;
			lw.h0 = rank * lw.hl;
			const size_t D = kKdaDim, C = lw.hl * D, G = static_cast<size_t>( c.kda_heads ) * D, c0 = lw.h0 * D;
			lw.qkv = m.tuned( sa + "qkv_proj", Kind::Shared );
			lw.o = m.tuned( sa + "o_proj", Kind::Shared );
			lw.b_l = m.dense( sa + "b_proj.weight", { { lw.h0, lw.hl } } );
			lw.fa = m.dense( sa + "f_a_proj.weight" );
			lw.ga = m.dense( sa + "g_a_proj.weight" );
			lw.fr = m.rows_of( sa + "f_a_proj.weight" );
			lw.gr = m.rows_of( sa + "g_a_proj.weight" );
			lw.fb_l = m.dense( sa + "f_b_proj.weight", { { c0, C } } );
			lw.gb_l = m.dense( sa + "g_b_proj.weight", { { c0, C } } );
			// the convolution's channels of this rank's heads: their q, k and v blocks, [3 C, 4]
			lw.conv_l = m.dense( sa + "conv1d.weight", { { c0, C }, { G + c0, C }, { 2 * G + c0, C } } );
			lw.alog_l = m.dense( sa + "A_log", { { lw.h0, lw.hl } } );
			lw.dt_l = m.dense( sa + "dt_bias", { { c0, C } } );
			lw.onorm = m.norm_weights( sa + "o_norm.weight", &lw.g_onorm );
		}
		else {
			lw.hl = c.heads / ranks;
			lw.h0 = rank * lw.hl;
			lw.qa = m.tuned( sa + "q_a_proj", Kind::Shared );
			lw.qb = m.tuned( sa + "q_b_proj", Kind::Shared );
			lw.kva = m.tuned( sa + "kv_a_proj_with_mqa", Kind::Shared );
			lw.o = m.tuned( sa + "o_proj", Kind::Shared );
			lw.qa_norm = m.norm_weights( sa + "q_a_layernorm.weight", &lw.g_qa_norm );
			lw.kva_norm = m.norm_weights( sa + "kv_a_layernorm.weight", &lw.g_kva_norm );
			// kv_b holds per head its K rows then its V rows (head_dim each): this rank's heads' K rows, then their V rows
			const size_t hd = c.head_dim;
			std::vector<std::pair<size_t, size_t>> blocks;
			for ( int part = 0; part < 2; ++part )
				for ( int h = lw.h0; h < lw.h0 + lw.hl; ++h ) blocks.push_back( { static_cast<size_t>( h ) * 2 * hd + part * hd, hd } );
			lw.kvb_l = m.dense( sa + "kv_b_proj.weight", blocks );
		}
		if ( !lw.moe ) {
			lw.mg = m.tuned( pre + ".mlp.gate_proj", Kind::Shared );
			lw.mu = m.tuned( pre + ".mlp.up_proj", Kind::Shared );
			lw.md = m.tuned( pre + ".mlp.down_proj", Kind::Shared );
			m.moe_l.emplace_back();
		}
		else m.moe_l.push_back( m.load_moe( L ) );
		if ( m.keep_outputs ) {
			lw.cyA = m.state.f( Rl * H );
			lw.cyF = m.state.f( Rl * H );
			m.kept_bytes += 2 * Rl * H * sizeof( float );
		}
		m.layers.push_back( std::move( lw ) );
		m.last_ids.emplace_back();
		CUDA_CHECK( cudaStreamSynchronize( m.st ) );
		LOG_INFO( "[train] device %d: layer %d loaded (%s, %s), arena %.2f GiB, host codes %.2f GiB, state %.2f GiB", device, L, c.full_attention( L ) ? "MLA" : "KDA",
			c.moe( L ) ? "MoE" : "dense MLP", m.arena.offset_bytes / 1073741824.0, m.host_codes.offset_bytes / 1073741824.0, m.state.off / 1073741824.0 );
	}
	m.finish_load( "model.language_model.norm.weight", "lm_head", max_rows, c.hc * c.hidden );
	return true;
}

void Model::Impl::kda( Layer& lw, const float* a, int T, float* y, const float* dy, float* da ) {
	// this rank's hl heads: qkv_proj's q, k and v column blocks of them side by side as [T, 3 C]
	const int H = cfg.hidden, D = kKdaDim, hl = lw.hl, C = hl * D, G = cfg.kda_heads * D, C3 = 3 * C, FR = lw.fr, GR = lw.gr;
	const View vq{ 0, H, lw.h0 * D, C }, vk{ 0, H, G + lw.h0 * D, C }, vv{ 0, H, 2 * G + lw.h0 * D, C }, vo{ lw.h0 * D, C, 0, H };
	const size_t mark = ws.off, TR = static_cast<size_t>( T ), HC = static_cast<size_t>( H ) * C;
	float *Tq = ws.f( HC ), *Tk = ws.f( HC ), *Tv = ws.f( HC ), *To = ws.f( HC );
	float *Zq = ws.f( TR * C ), *Zk = ws.f( TR * C ), *Zv = ws.f( TR * C ), *Yp = ws.f( TR * C ), *QKV = ws.f( TR * C3 );
	lin_fwd( lw.qkv, Tq, a, T, Zq, Yp, vq );
	q4::copy_cols( Yp, C, 0, QKV, C3, 0, T, C, false, st );
	lin_fwd( lw.qkv, Tk, a, T, Zk, Yp, vk );
	q4::copy_cols( Yp, C, 0, QKV, C3, C, T, C, false, st );
	lin_fwd( lw.qkv, Tv, a, T, Zv, Yp, vv );
	q4::copy_cols( Yp, C, 0, QKV, C3, 2 * C, T, C, false, st );
	const int S = T / seqs;   // a sequence's rows
	float *sconv = ws.f( TR * C3 ), *Cv = ws.f( TR * C3 );
	q4::conv4_silu_forward( QKV, lw.conv_l, T, C3, 1, sconv, Cv, st, S );
	float *qr = ws.f( TR * C ), *kr = ws.f( TR * C ), *v = ws.f( TR * C ), *qn = ws.f( TR * C ), *kn = ws.f( TR * C );
	float *iq = ws.f( TR * hl ), *ik = ws.f( TR * hl );
	q4::copy_cols( Cv, C3, 0, qr, C, 0, T, C, false, st );
	q4::copy_cols( Cv, C3, C, kr, C, 0, T, C, false, st );
	q4::copy_cols( Cv, C3, 2 * C, v, C, 0, T, C, false, st );
	const float qscale = 1.0f / std::sqrt( static_cast<float>( D ) );
	l2norm_forward( qr, T * hl, D, 1e-6f, qscale, iq, qn, st );
	l2norm_forward( kr, T * hl, D, 1e-6f, 1.0f, ik, kn, st );
	// the gates: beta = sigmoid( a b^T ), the decay from f_b( f_a a ); the output gate z = g_b( g_a a )
	float *b = ws.f( TR * hl ), *fa = ws.f( TR * FR ), *fpre = ws.f( TR * C ), *beta = ws.f( TR * hl ), *g = ws.f( TR * C );
	blas->gemm( false, true, T, hl, H, 1.0f, a, lw.b_l, 0.0f, b );
	blas->gemm( false, true, T, FR, H, 1.0f, a, lw.fa, 0.0f, fa );
	blas->gemm( false, true, T, C, FR, 1.0f, fa, lw.fb_l, 0.0f, fpre );
	kda_gates_forward( b, fpre, lw.dt_l, lw.alog_l, T, hl, D, cfg.gate_lower, beta, g, st );
	float *gaz = ws.f( TR * GR ), *z = ws.f( TR * C );
	blas->gemm( false, true, T, GR, H, 1.0f, a, lw.ga, 0.0f, gaz );
	blas->gemm( false, true, T, C, GR, 1.0f, gaz, lw.gb_l, 0.0f, z );
	phase( "kda projections" );
	float* ck = ws.f( kda_ckpt_floats( T, hl, kKdaChunk, seqs ) );
	float* oraw = ws.f( TR * C );
	kda_forward( qn, kn, v, g, beta, T, hl, kKdaChunk, ck, oraw, st, seqs );
	phase( "kda recurrence" );
	float *io = ws.f( TR * hl ), *o = ws.f( TR * C ), *Zo = ws.f( TR * H );
	q4::gated_rms_forward( oraw, z, lw.onorm, T * hl, D, cfg.eps, io, o, st );
	lin_fwd( lw.o, To, o, T, Zo, y, vo );
	if ( dy ) {
		float* dO = ws.f( TR * C );
		lin_bwd( lw.o, To, o, Zo, dy, T, dO, false, vo );
		float *doraw = ws.fz( TR * C, st ), *dz = ws.fz( TR * C, st );
		q4::gated_rms_backward( oraw, z, lw.onorm, T * hl, D, io, dO, doraw, dz, st, lw.g_onorm );
		phase( "kda projections" );
		float *dqn = ws.fz( TR * C, st ), *dkn = ws.fz( TR * C, st ), *dv = ws.fz( TR * C, st ), *dg = ws.fz( TR * C, st ), *dbeta = ws.fz( TR * hl, st );
		float* scr = ws.f( kda_scratch_floats( hl, kKdaChunk, seqs ) );
		kda_backward( qn, kn, v, g, beta, T, hl, kKdaChunk, ck, doraw, dqn, dkn, dv, dg, dbeta, scr, st, seqs );
		phase( "kda recurrence" );
		// dC [T, 3 C]: the q, k and v column blocks (the norms' gradients through blocks of their own)
		float *dqr = ws.fz( TR * C, st ), *dkr = ws.fz( TR * C, st ), *dC = ws.f( TR * C3 );
		l2norm_backward( qr, T * hl, D, iq, qscale, dqn, dqr, st );
		l2norm_backward( kr, T * hl, D, ik, 1.0f, dkn, dkr, st );
		q4::copy_cols( dqr, C, 0, dC, C3, 0, T, C, false, st );
		q4::copy_cols( dkr, C, 0, dC, C3, C, T, C, false, st );
		q4::copy_cols( dv, C, 0, dC, C3, 2 * C, T, C, false, st );
		float* dQKV = ws.fz( TR * C3, st );
		q4::conv4_silu_backward( sconv, lw.conv_l, T, C3, 1, dC, dQKV, st, S );
		float *db = ws.f( TR * hl ), *dfpre = ws.f( TR * C ), *dfa = ws.f( TR * FR ), *dgaz = ws.f( TR * GR );
		kda_gates_backward( b, fpre, lw.dt_l, lw.alog_l, T, hl, D, cfg.gate_lower, dbeta, dg, db, dfpre, nullptr, nullptr, st );
		blas->gemm( false, false, T, H, hl, 1.0f, db, lw.b_l, 1.0f, da );
		blas->gemm( false, false, T, FR, C, 1.0f, dfpre, lw.fb_l, 0.0f, dfa );
		blas->gemm( false, false, T, H, FR, 1.0f, dfa, lw.fa, 1.0f, da );
		blas->gemm( false, false, T, GR, C, 1.0f, dz, lw.gb_l, 0.0f, dgaz );
		blas->gemm( false, false, T, H, GR, 1.0f, dgaz, lw.ga, 1.0f, da );
		// qkv_proj per column block: its slice of dQKV
		q4::copy_cols( dQKV, C3, 0, Yp, C, 0, T, C, false, st );
		lin_bwd( lw.qkv, Tq, a, Zq, Yp, T, da, true, vq );
		q4::copy_cols( dQKV, C3, C, Yp, C, 0, T, C, false, st );
		lin_bwd( lw.qkv, Tk, a, Zk, Yp, T, da, true, vk );
		q4::copy_cols( dQKV, C3, 2 * C, Yp, C, 0, T, C, false, st );
		lin_bwd( lw.qkv, Tv, a, Zv, Yp, T, da, true, vv );
		phase( "kda projections" );
	}
	ws.off = mark;
}

void Model::Impl::mla( Layer& lw, const float* a, int T, float* y, const float* dy, float* da ) {
	// this rank's hl heads of head_dim: q from the low-rank query, k and v from the latent through kv_b's rows of those heads
	const int H = cfg.hidden, hd = cfg.head_dim, hl = lw.hl, QD = hl * hd, QR = cfg.q_rank, KR = cfg.kv_rank;
	const View vqb{ 0, QR, lw.h0 * hd, QD }, vo{ lw.h0 * hd, QD, 0, H };
	const size_t mark = ws.off, TR = static_cast<size_t>( T );
	float *Tqa = ws.f( static_cast<size_t>( H ) * QR ), *Tqb = ws.f( static_cast<size_t>( QR ) * QD ), *Tkv = ws.f( static_cast<size_t>( H ) * KR ),
		*To = ws.f( static_cast<size_t>( QD ) * H );
	float *Zqa = ws.f( TR * QR ), *cqr = ws.f( TR * QR ), *icq = ws.f( TR ), *cq = ws.f( TR * QR );
	lin_fwd( lw.qa, Tqa, a, T, Zqa, cqr );
	q4::rms_forward( cqr, lw.qa_norm, 1, false, true, T, QR, cfg.eps, icq, cq, st );
	float *Zqb = ws.f( TR * QD ), *q = ws.f( TR * QD );
	lin_fwd( lw.qb, Tqb, cq, T, Zqb, q, vqb );
	float *Zkv = ws.f( TR * KR ), *cr = ws.f( TR * KR ), *ic = ws.f( TR ), *cl = ws.f( TR * KR );
	lin_fwd( lw.kva, Tkv, a, T, Zkv, cr );
	q4::rms_forward( cr, lw.kva_norm, 1, false, true, T, KR, cfg.eps, ic, cl, st );
	float *KV = ws.f( TR * 2 * QD ), *K = ws.f( TR * QD ), *V = ws.f( TR * QD );
	blas->gemm( false, true, T, 2 * QD, KR, 1.0f, cl, lw.kvb_l, 0.0f, KV );
	q4::copy_cols( KV, 2 * QD, 0, K, QD, 0, T, QD, false, st );
	q4::copy_cols( KV, 2 * QD, QD, V, QD, 0, T, QD, false, st );
	phase( "mla projections" );
	// per sequence of SL rows the causal attention within it (dense: the DSA selection keeps every key up to its budget)
	const int SL = T / seqs;
	const size_t SR = static_cast<size_t>( SL );
	const int QB = SL > kAttnBlock ? kAttnBlock : SL;
	float *S = ws.f( static_cast<size_t>( QB ) * SR ), *O = ws.f( TR * QD ), *Zo = ws.f( TR * H );
	const float scale = 1.0f / std::sqrt( static_cast<float>( hd ) );
	for ( int s = 0; s < seqs; ++s ) {
		const size_t r0 = static_cast<size_t>( s ) * SR * QD;
		q4::attention_forward( *blas, q + r0, K + r0, V + r0, SL, hl, hl, hd, scale, S, O + r0, {}, QB );
	}
	phase( "mla attention" );
	lin_fwd( lw.o, To, O, T, Zo, y, vo );
	if ( dy ) {
		float* dO = ws.f( TR * QD );
		lin_bwd( lw.o, To, O, Zo, dy, T, dO, false, vo );
		float *dq = ws.fz( TR * QD, st ), *dK = ws.fz( TR * QD, st ), *dV = ws.fz( TR * QD, st ), *dP = ws.f( static_cast<size_t>( QB ) * SR );
		phase( "mla projections" );
		for ( int s = 0; s < seqs; ++s ) {
			const size_t r0 = static_cast<size_t>( s ) * SR * QD;
			q4::attention_backward( *blas, q + r0, K + r0, V + r0, SL, hl, hl, hd, scale, dO + r0, dq + r0, dK + r0, dV + r0, S, dP, {}, QB );
		}
		phase( "mla attention" );
		float *dKV = ws.f( TR * 2 * QD ), *dc = ws.f( TR * KR ), *dcr = ws.fz( TR * KR, st );
		q4::copy_cols( dK, QD, 0, dKV, 2 * QD, 0, T, QD, false, st );
		q4::copy_cols( dV, QD, 0, dKV, 2 * QD, QD, T, QD, false, st );
		blas->gemm( false, false, T, KR, 2 * QD, 1.0f, dKV, lw.kvb_l, 0.0f, dc );
		q4::rms_backward( cr, lw.kva_norm, 1, false, true, T, KR, ic, dc, dcr, st, lw.g_kva_norm );
		lin_bwd( lw.kva, Tkv, a, Zkv, dcr, T, da, true );
		float *dcq = ws.f( TR * QR ), *dcqr = ws.fz( TR * QR, st );
		lin_bwd( lw.qb, Tqb, cq, Zqb, dq, T, dcq, false, vqb );
		q4::rms_backward( cqr, lw.qa_norm, 1, false, true, T, QR, icq, dcq, dcqr, st, lw.g_qa_norm );
		lin_bwd( lw.qa, Tqa, a, Zqa, dcqr, T, da, true );
		phase( "mla projections" );
	}
	ws.off = mark;
}

void Model::Impl::run( int L, const float* x_in, float* x_out, int T, const float* dx_out, float* dx_in, bool keep, int n_seqs ) {
	const int li = L - first;
	Layer& lw = layers[li];
	const bool bwd = dx_out != nullptr;
	begin_call( T, n_seqs );
	keep = keep && keep_outputs;
	const int H = cfg.hidden, Tl = T / ranks;
	const size_t TR = static_cast<size_t>( T ), TL = static_cast<size_t>( Tl ), flat = static_cast<size_t>( kHc ) * H;
	const bool cached = bwd && lw.cached;
	mark_start();
	const int sb = stage_call( li, bwd, keep );
	auto sublayer = [&]( const float* a, float* y, const float* dy, float* da ) {
		if ( lw.mla ) mla( lw, a, T, y, dy, da );
		else kda( lw, a, T, y, dy, da );
	};
	// Attention site
	const MhcCache ca = mhc_cache( ws.f( TL * kMhcCacheFloats ), Tl );
	float *aA_l = ws.f( TL * H ), *postA = ws.f( TL * kHc ), *combA = ws.f( TL * kHcComb );
	mhc_pre_forward( *blas, lw.hcA, x_in, Tl, ca, aA_l, postA, combA );
	phase( "mhc sites" );
	const float* aA = gather( aA_l, TL * H );
	float* yA = lw.cyA;
	if ( !cached ) {
		// the FFN site's inputs need yA first: the sublayer's forward alone here (in the backward its forward and backward run after the FFN site's)
		float* part = ws.f( TR * H );
		sublayer( aA, part, nullptr, nullptr );
		yA = reduce_rows( part, TL * H );
		if ( keep ) CUDA_CHECK( cudaMemcpyAsync( lw.cyA, yA, TL * H * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
	}
	float* X1 = ws.f( TL * flat );
	mhc_post_forward( x_in, postA, combA, yA, Tl, H, X1, st );
	// FFN site
	const MhcCache cf = mhc_cache( ws.f( TL * kMhcCacheFloats ), Tl );
	float *aF_l = ws.f( TL * H ), *postF = ws.f( TL * kHc ), *combF = ws.f( TL * kHcComb );
	mhc_pre_forward( *blas, lw.hcF, X1, Tl, cf, aF_l, postF, combF );
	phase( "mhc sites" );
	const float* aF = lw.moe ? gather( aF_l, TL * H ) : nullptr;
	if ( !bwd ) {
		float* yF = nullptr;
		if ( lw.moe ) yF = ffn_forward( li, sb, aF, aF_l, T );
		else {
			yF = ws.f( TL * H );
			mlp( lw.mg, lw.mu, lw.md, aF_l, Tl, yF, nullptr, nullptr, cfg.dense_inter );
			phase( "dense mlp" );
		}
		if ( keep ) {
			CUDA_CHECK( cudaMemcpyAsync( lw.cyF, yF, TL * H * sizeof( float ), cudaMemcpyDeviceToDevice, st ) );
			lw.cached = true;
		}
		mhc_post_forward( X1, postF, combF, yF, Tl, H, x_out, st );
		phase( "mhc sites" );
		return;
	}
	lw.cached = false;
	// Backward. FFN site: dX1 = comb^T dx_out, dyF = sum_h post_h dx_out_h and dcombF need no yF (yA stands in); dpostF once yF is there
	float *dX1 = ws.fz( TL * flat, st ), *dyF_l = ws.f( TL * H ), *dpostF = ws.f( TL * kHc ), *dcombF = ws.f( TL * kHcComb );
	float* yF = cached ? lw.cyF : nullptr;
	mhc_post_backward( X1, postF, combF, cached ? yF : yA, dx_out, Tl, H, dX1, dyF_l, dpostF, dcombF, st );
	float* daF_l = nullptr;
	if ( lw.moe ) {
		const float* dyF = gather( dyF_l, TL * H );
		daF_l = ffn_backward( li, sb, aF, aF_l, T, dyF, dyF_l, &yF );
	}
	else {
		daF_l = ws.fz( TL * H, st );
		float* Y = ws.f( TL * H );
		mlp( lw.mg, lw.mu, lw.md, aF_l, Tl, Y, dyF_l, daF_l, cfg.dense_inter );
		if ( !cached ) yF = Y;
		phase( "dense mlp" );
	}
	if ( !cached ) {
		float* dy_unused = ws.f( TL * H );
		q4::apply_backward( dx_out, postF, yF, Tl, H, kHc, dy_unused, dpostF, st );
	}
	float* hscr = ws.f( mhc_pre_scratch_floats( lw.hcF, Tl ) );
	mhc_pre_backward( *blas, lw.hcF, X1, Tl, cf, daF_l, dpostF, dcombF, dX1, hscr );
	phase( "mhc sites bwd" );
	// Attention site
	CUDA_CHECK( cudaMemsetAsync( dx_in, 0, TL * flat * sizeof( float ), st ) );
	float *dyA_l = ws.f( TL * H ), *dpostA = ws.f( TL * kHc ), *dcombA = ws.f( TL * kHcComb );
	mhc_post_backward( x_in, postA, combA, yA, dX1, Tl, H, dx_in, dyA_l, dpostA, dcombA, st );
	const float* dyA = gather( dyA_l, TL * H );
	{
		float* part = ws.f( TR * H );   // the sublayer's output again (not needed)
		float* dpart = ws.fz( TR * H, st );
		phase( "mhc sites bwd" );
		sublayer( aA, part, dyA, dpart );
		float* daA_l = reduce_rows( dpart, TL * H );
		mhc_pre_backward( *blas, lw.hcA, x_in, Tl, ca, daA_l, dpostA, dcombA, dx_in, hscr );
	}
	phase( "mhc sites bwd" );
}

void Model::forward( int L, const float* x_in, float* x_out, int rows, bool keep, int seqs ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	p_->run( L, x_in, x_out, rows, nullptr, nullptr, keep, seqs );
}

void Model::backward( int L, const float* x_in, const float* dx_out, float* dx_in, int rows, int seqs ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	p_->run( L, x_in, nullptr, rows, dx_out, dx_in, false, seqs );
}

double Model::head( const float* x, int rows, const Teacher& t, float* dx, double* tv_sum ) {
	Impl& m = *p_;
	CUDA_CHECK( cudaSetDevice( device_ ) );
	m.head_begin( rows );
	const int H = cfg_.hidden, Tl = rows / m.ranks;
	const size_t TL = static_cast<size_t>( Tl );
	// h = RMSNorm( mean of the streams ) on the rank's rows, then all rows for the vocabulary slice
	float *hm = m.ws.f( TL * H ), *inv = m.ws.f( TL ), *hn_l = m.ws.f( TL * H );
	hc_mean_forward( x, Tl, H, hm, m.st );
	q4::rms_forward( hm, m.fnorm, 1, false, true, Tl, H, cfg_.eps, inv, hn_l, m.st );
	const float* hn = m.gather( hn_l, TL * H );
	float* dhn = nullptr;
	const double total = m.vocab_loss( hn, rows, t, tv_sum, dx ? &dhn : nullptr );
	if ( dx == nullptr ) return total;
	float* dhm = m.ws.fz( TL * H, m.st );
	q4::rms_backward( hm, m.fnorm, 1, false, true, Tl, H, inv, dhn, dhm, m.st, m.g_fnorm );
	CUDA_CHECK( cudaMemsetAsync( dx, 0, TL * kHc * H * sizeof( float ), m.st ) );
	hc_mean_backward( dhm, Tl, H, dx, m.st );
	m.phase( "head bwd" );
	return total;
}

std::vector<Tuned*> Model::tensors() {
	std::vector<Tuned*> v;
	for ( size_t li = 0; li < p_->layers.size(); ++li ) {
		Layer& lw = p_->layers[li];
		for ( Tuned* t : { &lw.qkv, &lw.o, &lw.qa, &lw.qb, &lw.kva, &lw.mg, &lw.mu, &lw.md } ) if ( t->k > 0 ) v.push_back( t );
		p_->shared_tensors( static_cast<int>( li ), v );
		p_->routed_tensors( static_cast<int>( li ), v );
	}
	if ( p_->head ) v.push_back( &p_->lm );
	return v;
}

void Model::best_scales( std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out ) {
	p_->best_scales( tensors(), out );
}

} // namespace engine::train::glm5_next
