#include "engine/loader/loop_adapter.h"
#include "engine/loader/safetensors.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>

namespace engine::loop {

namespace {

struct Tensor {
	std::vector<int> shape;
	Floats v;
};

// One safetensors file read into fp32 host tensors on demand
struct File {
	pod::SafeTensorsFile st;
	bool open = false;
	~File() { if ( open ) engine::loader::safetensors_close( st ); }
	bool init( const std::string& path ) { open = engine::loader::safetensors_open( st, path.c_str() ); return open; }
	bool has( const std::string& n ) const { return engine::loader::safetensors_find( st, n.c_str() ) != nullptr; }
	std::vector<std::string> names() const {
		std::vector<std::string> r;
		for ( int i = 0; i < st.tensor_count; ++i ) r.emplace_back( st.tensors[i].name );
		return r;
	}
	bool get( const std::string& n, Tensor& t, std::string* err ) const {
		const pod::SafeTensorMeta* m = engine::loader::safetensors_find( st, n.c_str() );
		if ( !m ) { if ( err ) *err = "missing tensor " + n; return false; }
		if ( m->dtype != pod::DType::FP32 ) { if ( err ) *err = "tensor " + n + " is not F32"; return false; }
		t.shape.assign( m->shape, m->shape + m->ndim );
		const float* p = static_cast<const float*>( engine::loader::safetensors_get_data_cpu( st, m ) );
		const size_t count = m->size_bytes / sizeof( float );
		t.v.assign( p, p + count );
		return true;
	}
};

Floats transpose( const Floats& w, int rows, int cols ) {   // [rows, cols] -> [cols, rows]
	Floats t( w.size() );
	for ( int r = 0; r < rows; ++r )
		for ( int c = 0; c < cols; ++c ) t[static_cast<size_t>( c ) * rows + r] = w[static_cast<size_t>( r ) * cols + c];
	return t;
}

int clamp_slot( int idx, int n_slots, int max_trained ) {
	if ( n_slots <= 0 ) return 0;
	int cap = n_slots - 1;
	if ( max_trained >= 0 ) cap = std::min( cap, max_trained );
	return std::max( 0, std::min( idx, cap ) );
}

bool read_json( const std::string& path, nlohmann::json& j, std::string* err ) {
	std::ifstream f( path );
	if ( !f ) { if ( err ) *err = "cannot read " + path; return false; }
	j = nlohmann::json::parse( f, nullptr, false );
	if ( j.is_discarded() ) { if ( err ) *err = path + " is not valid JSON"; return false; }
	return true;
}

#define LOOP_TRY( expr ) do { if ( !( expr ) ) return false; } while ( 0 )

} // namespace

PassSlots pass_slots( int pass, int passes, int max_passes, int max_trained_passes ) {
	const int max_extra = max_passes - 1;
	const int max_trained_slot = std::max( 0, max_trained_passes - 2 );
	return { clamp_slot( pass - 1, max_extra, max_trained_slot ), clamp_slot( passes - 1 - pass, max_extra, max_trained_slot ) };
}

bool load_qwen4_exp( const std::string& ckpt, const std::string& config, int passes, Adapter& ad, std::string* err ) {
	nlohmann::json j;
	LOOP_TRY( read_json( config, j, err ) );
	const nlohmann::json& c = j.contains( "loop_config" ) ? j["loop_config"] : j;
	const bool v3 = j.value( "version", 0 ) == 3 || c.contains( "lora_moe_router" ) || c.value( "mode", "" ) == "gated_workspace";
	if ( !v3 ) { if ( err ) *err = "only the version 3 (gated_workspace) checkpoint schema is read; the native v1 layout is not supported yet"; return false; }
	if ( passes < 1 ) { if ( err ) *err = "passes must be >= 1"; return false; }

	ad = Adapter();
	ad.model = "qwen4_exp";
	for ( const char* k : { "core_start", "core_end", "hc_count", "hidden_size" } )
		if ( !c.contains( k ) ) { if ( err ) *err = std::string( "config lacks " ) + k; return false; }
	ad.core_start = c.value( "core_start", 0 );
	ad.core_end = c.value( "core_end", 0 );
	ad.hc = c.value( "hc_count", 4 );
	ad.hidden = c.value( "hidden_size", 0 );
	ad.passes = passes;
	ad.coda_needs_loop = false;
	ad.cd_omega = c.value( "loop_cd_omega", 0.0f );
	ad.cd_ref_first = c.value( "loop_cd_ref", "prev" ) == "first";
	ad.cd_mode = c.value( "loop_cd_rms_mode", "global" ) == "per_stream" ? CdMode::PerStream : CdMode::Global;
	if ( !c.value( "loop_cd_rms_match", true ) ) { if ( err ) *err = "loop_cd_rms_match false is not supported"; return false; }
	if ( c.value( "mixer_source", "core_exit" ) != "core_exit" ) { if ( err ) *err = "mixer_source " + c.value( "mixer_source", "" ) + " is not supported (core_exit only)"; return false; }
	const std::string s_hat_mode = c.value( "s_hat_mode", "mul_ref_rms" );
	if ( s_hat_mode != "mul_ref_rms" && s_hat_mode != "rms_match" ) { if ( err ) *err = "unknown s_hat_mode " + s_hat_mode; return false; }
	ad.delta_rms_match = c.value( "delta_rms_match", false );
	// passes beyond the trained ones reuse the last trained slot; a v3 file without the key trained every slot
	const int max_passes = c.value( "max_passes", 8 ), max_trained = c.value( "max_trained_passes", j.value( "T_max", max_passes + 1 ) );
	const float alpha = c.value( "lora_alpha", 32.0f );
	const int D = ad.stream_dim();

	File f;
	if ( !f.init( ckpt ) ) { if ( err ) *err = "cannot open " + ckpt; return false; }

	auto vec = [&]( const std::string& n, Tensor& t ) { return f.get( n, t, err ); };
	auto minus_one = []( Floats& w ) { for ( float& x : w ) x -= 1.0f; };   // v3 norm weights are stored 1-centered

	// entry
	{
		Tensor ea, eb, ns, na, gsb, gmb;
		LOOP_TRY( vec( "workspace_entry.entry_a", ea ) );
		LOOP_TRY( vec( "workspace_entry.entry_b", eb ) );
		LOOP_TRY( vec( "workspace_entry.norm_s.weight", ns ) );
		LOOP_TRY( vec( "workspace_entry.norm_a.weight", na ) );
		LOOP_TRY( vec( "workspace_entry.g_state_base", gsb ) );
		LOOP_TRY( vec( "workspace_entry.g_mix_base", gmb ) );
		Tensor gsp, gsr, gmp, gmr;
		const bool per_pass = f.has( "workspace_entry.g_state_pass" );
		if ( per_pass ) {
			LOOP_TRY( vec( "workspace_entry.g_state_pass", gsp ) );
			LOOP_TRY( vec( "workspace_entry.g_state_rem", gsr ) );
			LOOP_TRY( vec( "workspace_entry.g_mix_pass", gmp ) );
			LOOP_TRY( vec( "workspace_entry.g_mix_rem", gmr ) );
		}
		ad.entry.kind = EntryKind::Flat;
		ad.entry.rank = ea.shape[0];
		ad.entry.s_hat_mul_ref_rms = s_hat_mode == "mul_ref_rms";
		ad.entry.norm_s = ns.v; minus_one( ad.entry.norm_s );
		ad.entry.norm_a = na.v; minus_one( ad.entry.norm_a );
		auto a = std::make_shared<Floats>( transpose( ea.v, ea.shape[0], ea.shape[1] ) );   // [2D, rank]
		auto b = std::make_shared<Floats>( transpose( eb.v, eb.shape[0], eb.shape[1] ) );   // [rank, D]
		for ( int p = 1; p < passes; ++p ) {
			const PassSlots s = pass_slots( p, passes, max_passes, max_trained );
			EntryPass e;
			e.a = a; e.b = b;
			e.gs_tanh.resize( D ); e.gm.resize( D );
			for ( int i = 0; i < D; ++i ) {
				float gs = gsb.v[i], gm = gmb.v[i];
				if ( per_pass ) {
					gs += gsp.v[static_cast<size_t>( s.p_eff ) * D + i] + gsr.v[static_cast<size_t>( s.rem_eff ) * D + i];
					gm += gmp.v[static_cast<size_t>( s.p_eff ) * D + i] + gmr.v[static_cast<size_t>( s.rem_eff ) * D + i];
				}
				e.gs_tanh[i] = std::tanh( gs );
				e.gm[i] = ad.delta_rms_match ? std::tanh( gm ) : gm;
			}
			ad.entry.pass.push_back( std::move( e ) );
		}
	}

	// mixers and LoRA sites
	const std::vector<std::string> names = f.names();
	for ( const std::string& n : names ) {
		if ( n.rfind( "dflash_bridges.", 0 ) == 0 ) {
			Tensor t;
			LOOP_TRY( vec( n, t ) );
			ad.bridges[n] = { t.shape, t.v };
			continue;
		}
		const char* kMixNorm = ".mixer.norm.weight";
		if ( n.rfind( "core_steps.", 0 ) == 0 && n.size() > std::strlen( kMixNorm ) && n.compare( n.size() - std::strlen( kMixNorm ), std::string::npos, kMixNorm ) == 0 ) {
			const int step = std::atoi( n.substr( 11, n.find( '.', 11 ) - 11 ).c_str() );
			const int layer = ad.core_start + step;
			const std::string pfx = "core_steps." + std::to_string( step ) + ".mixer.";
			Tensor nw, ma, mb, g, dk, gp, gr, dp, dr;
			LOOP_TRY( vec( n, nw ) ); LOOP_TRY( vec( pfx + "mix_a", ma ) ); LOOP_TRY( vec( pfx + "mix_b", mb ) );
			LOOP_TRY( vec( pfx + "gamma", g ) ); LOOP_TRY( vec( pfx + "delta_kappa", dk ) );
			const bool pp = f.has( pfx + "gamma_pass" );
			if ( pp ) { LOOP_TRY( vec( pfx + "gamma_pass", gp ) ); LOOP_TRY( vec( pfx + "gamma_rem", gr ) ); LOOP_TRY( vec( pfx + "dkappa_pass", dp ) ); LOOP_TRY( vec( pfx + "dkappa_rem", dr ) ); }
			Mixer m;
			m.norm = nw.v; minus_one( m.norm );
			m.a = std::make_shared<Floats>( transpose( ma.v, ma.shape[0], ma.shape[1] ) );
			m.b = std::make_shared<Floats>( transpose( mb.v, mb.shape[0], mb.shape[1] ) );
			for ( int p = 1; p < passes; ++p ) {
				const PassSlots s = pass_slots( p, passes, max_passes, max_trained );
				Floats gamma( D ), opk( D );
				for ( int i = 0; i < D; ++i ) {
					float gg = g.v[i], kk = dk.v[i];
					if ( pp ) {
						gg += gp.v[static_cast<size_t>( s.p_eff ) * D + i] + gr.v[static_cast<size_t>( s.rem_eff ) * D + i];
						kk += dp.v[static_cast<size_t>( s.p_eff ) * D + i] + dr.v[static_cast<size_t>( s.rem_eff ) * D + i];
					}
					if ( ad.delta_rms_match ) { gg = std::tanh( gg ); kk = std::tanh( kk ); }
					gamma[i] = gg; opk[i] = 1.0f + kk;
				}
				m.gamma.push_back( std::move( gamma ) );
				m.one_plus_dkappa.push_back( std::move( opk ) );
			}
			ad.mixers[layer] = std::move( m );
			continue;
		}
		const char* kA = ".lora_a";
		if ( n.size() <= std::strlen( kA ) || n.compare( n.size() - std::strlen( kA ), std::string::npos, kA ) != 0 ) continue;
		const std::string base = n.substr( 0, n.size() - std::strlen( kA ) );
		Tensor ta, tb;
		LOOP_TRY( vec( n, ta ) );
		LOOP_TRY( vec( base + ".lora_b", tb ) );
		if ( std::all_of( tb.v.begin(), tb.v.end(), []( float x ) { return x == 0.0f; } ) ) continue;   // B = 0 (a LoRA still at its init) adds exactly nothing
		const int rank = ta.shape[0];
		const float scale = alpha / static_cast<float>( std::max( 1, rank ) );
		Lora l;
		l.rank = rank; l.in = ta.shape[1]; l.out = tb.shape[0];
		l.a = transpose( ta.v, rank, l.in );
		const Floats bt = transpose( tb.v, l.out, rank );   // [rank, out]
		auto fold = [&]( const Floats& gate ) {
			Floats b( bt.size() );
			for ( int r = 0; r < rank; ++r )
				for ( int o = 0; o < l.out; ++o ) b[static_cast<size_t>( r ) * l.out + o] = bt[static_cast<size_t>( r ) * l.out + o] * gate[r] * scale;
			return b;
		};
		if ( base.rfind( "core_steps.", 0 ) == 0 ) {
			const int step = std::atoi( base.substr( 11, base.find( '.', 11 ) - 11 ).c_str() );
			const int layer = ad.core_start + step;
			const std::string rest = base.substr( base.find( ".layer.", 11 ) + 7 );   // e.g. linear_attn.in_proj_qkv
			const bool gated = f.has( base + ".pass_delta" );
			Tensor pd, rd;
			if ( gated ) { LOOP_TRY( vec( base + ".pass_delta", pd ) ); LOOP_TRY( vec( base + ".rem_delta", rd ) ); }
			for ( int p = 1; p < passes; ++p ) {
				const PassSlots s = pass_slots( p, passes, max_passes, max_trained );
				Floats gate( rank, 1.0f );
				if ( gated ) for ( int r = 0; r < rank; ++r ) gate[r] += pd.v[static_cast<size_t>( s.p_eff ) * rank + r] + rd.v[static_cast<size_t>( s.rem_eff ) * rank + r];
				l.b.push_back( fold( gate ) );
			}
			if ( passes > 1 ) ad.core["layers." + std::to_string( layer ) + "." + rest] = std::move( l );
		} else if ( base.rfind( "coda.", 0 ) == 0 ) {
			const int layer = ad.core_end + std::atoi( base.substr( 5, base.find( '.', 5 ) - 5 ).c_str() );   // coda.N counts from the first coda layer
			const std::string rest = base.substr( base.find( '.', 5 ) + 1 );
			l.b.push_back( fold( Floats( rank, 1.0f ) ) );
			ad.coda["layers." + std::to_string( layer ) + "." + rest] = std::move( l );
		}
	}
	return true;
}

bool load_qwen4_exp_dir( const std::string& dir, int passes, Adapter& ad, std::string* err, std::string* stem ) {
	namespace fs = std::filesystem;
	std::string pick = dir + "/ckpt_final";
	if ( !fs::exists( pick + ".json" ) ) {   // otherwise the one v3-schema .json with a .safetensors beside it (published bundles name it after the run)
		std::vector<std::string> found;
		std::error_code ec;
		for ( const auto& e : fs::directory_iterator( dir, ec ) ) {
			if ( e.path().extension() != ".json" ) continue;
			const std::string st = ( e.path().parent_path() / e.path().stem() ).string();
			if ( !fs::exists( st + ".safetensors" ) ) continue;
			nlohmann::json j;
			if ( !read_json( e.path().string(), j, nullptr ) ) continue;
			const nlohmann::json& c = j.contains( "loop_config" ) ? j["loop_config"] : j;
			if ( j.value( "version", 0 ) == 3 || c.contains( "lora_moe_router" ) || c.value( "mode", "" ) == "gated_workspace" ) found.push_back( st );
		}
		if ( found.size() != 1 ) {
			if ( err ) *err = dir + ": " + ( found.empty() ? "no ckpt_final.json nor a version 3 adapter .json with its .safetensors" : "more than one version 3 adapter .json" );
			return false;
		}
		pick = found[0];
	}
	if ( stem ) *stem = pick;
	return load_qwen4_exp( pick + ".safetensors", pick + ".json", passes, ad, err );
}

bool load_deepseek_v41( const std::string& dir, int passes, Adapter& ad, std::string* err ) {
	nlohmann::json j;
	LOOP_TRY( read_json( dir + "/loop.json", j, err ) );
	if ( j.value( "format", "" ) != "sushi-dsv41-loop-v1" ) { if ( err ) *err = "unknown loop format " + j.value( "format", "" ); return false; }
	if ( passes < 1 ) { if ( err ) *err = "passes must be >= 1"; return false; }
	ad = Adapter();
	ad.model = "deepseek_v41";
	if ( !j.contains( "core" ) || !j["core"].is_array() || j["core"].size() != 2 || !j.contains( "hidden" ) ) { if ( err ) *err = "loop.json lacks core / hidden"; return false; }
	ad.core_start = j["core"][0].get<int>();
	ad.core_end = j["core"][1].get<int>();
	ad.hc = j.value( "hc_mult", 4 );
	ad.hidden = j.value( "hidden", 0 );
	ad.passes = passes;
	ad.coda_needs_loop = !j.value( "control", false );
	ad.cd_mode = CdMode::PerStream;
	ad.cd_ref_first = false;
	const int trained = j.value( "passes", 2 );
	const float scale = j.value( "lora_scale", 2.0f );
	const int H = ad.hidden, D = ad.stream_dim();

	{
		File f;
		if ( !f.init( dir + "/entry.safetensors" ) ) { if ( err ) *err = "cannot open " + dir + "/entry.safetensors"; return false; }
		ad.entry.kind = EntryKind::PerStream;
		ad.entry.s_hat_mul_ref_rms = false;
		for ( int p = 1; p < passes; ++p ) {
			const int slot = std::min( p, trained - 1 );
			const std::string pfx = "entry.p" + std::to_string( slot ) + ".";
			Tensor a, b, gs, gm;
			LOOP_TRY( f.get( pfx + "a", a, err ) ); LOOP_TRY( f.get( pfx + "b", b, err ) );
			LOOP_TRY( f.get( pfx + "gs", gs, err ) ); LOOP_TRY( f.get( pfx + "gm", gm, err ) );
			if ( static_cast<int>( gs.v.size() ) != D ) { if ( err ) *err = "entry gate size mismatch"; return false; }
			ad.entry.rank = a.shape[1];
			EntryPass e;
			e.a = std::make_shared<Floats>( std::move( a.v ) );   // [2H, rank], used as x @ a
			e.b = std::make_shared<Floats>( std::move( b.v ) );   // [rank, H]
			e.gs_tanh.resize( D );
			for ( int i = 0; i < D; ++i ) e.gs_tanh[i] = std::tanh( gs.v[i] );
			e.gm = std::move( gm.v );
			ad.entry.pass.push_back( std::move( e ) );
		}
		(void)H;
	}

	for ( const char* part : { "core", "coda" } ) {
		File f;
		if ( !f.init( dir + "/" + part + "/adapter.safetensors" ) ) { if ( err ) *err = std::string( "cannot open " ) + part + "/adapter.safetensors"; return false; }
		auto& sites = std::string( part ) == "core" ? ad.core : ad.coda;
		for ( const std::string& n : f.names() ) {
			const char* kA = ".lora_a";
			if ( n.size() <= std::strlen( kA ) || n.compare( n.size() - std::strlen( kA ), std::string::npos, kA ) != 0 ) continue;
			const std::string base = n.substr( 0, n.size() - std::strlen( kA ) );   // blocks.N.attn.linears.wq_a[.gG]
			if ( base.rfind( "blocks.", 0 ) != 0 ) continue;
			const size_t dot = base.find( '.', 7 );
			const int layer = std::atoi( base.substr( 7, dot - 7 ).c_str() );
			Tensor ta, tb;
			LOOP_TRY( f.get( n, ta, err ) );
			LOOP_TRY( f.get( base + ".lora_b", tb, err ) );
			Lora l;
			l.in = ta.shape[0]; l.rank = ta.shape[1]; l.out = tb.shape[1];
			l.a = std::move( ta.v );
			for ( float& x : tb.v ) x *= scale;
			l.b.push_back( std::move( tb.v ) );
			sites["layers." + std::to_string( layer ) + "." + base.substr( dot + 1 )] = std::move( l );
		}
	}
	return true;
}

void zero_extra_passes( Adapter& ad ) {
	for ( EntryPass& e : ad.entry.pass ) {
		std::fill( e.gs_tanh.begin(), e.gs_tanh.end(), 0.0f );
		std::fill( e.gm.begin(), e.gm.end(), 0.0f );
	}
	for ( auto& kv : ad.mixers ) {
		for ( Floats& g : kv.second.gamma ) std::fill( g.begin(), g.end(), 0.0f );
		for ( Floats& k : kv.second.one_plus_dkappa ) std::fill( k.begin(), k.end(), 1.0f );
	}
	for ( auto& kv : ad.core )
		for ( Floats& b : kv.second.b ) std::fill( b.begin(), b.end(), 0.0f );
	if ( ad.coda_needs_loop )   // the coda's LoRAs act only because the core loops (DeepSeek)
		for ( auto& kv : ad.coda )
			for ( Floats& b : kv.second.b ) std::fill( b.begin(), b.end(), 0.0f );
}

// ---- reference math ----

namespace {

float rms_of( const float* x, int n, float eps ) {
	double s = 0;
	for ( int i = 0; i < n; ++i ) s += static_cast<double>( x[i] ) * x[i];
	return static_cast<float>( std::sqrt( s / n + eps ) );
}

// y[out] = x[in] @ w[in, out]
void vec_mat( const float* x, const float* w, int in, int out, float* y ) {
	std::fill( y, y + out, 0.0f );
	for ( int i = 0; i < in; ++i ) {
		const float xi = x[i];
		const float* row = w + static_cast<size_t>( i ) * out;
		for ( int o = 0; o < out; ++o ) y[o] += xi * row[o];
	}
}

// x * rsqrt(mean(x^2) + eps) * (1 + w), per stream of `hidden` values
void stream_norm( const float* x, const Floats& w, int hc, int hidden, float eps, float* out ) {
	for ( int s = 0; s < hc; ++s ) {
		const float inv = 1.0f / rms_of( x + static_cast<size_t>( s ) * hidden, hidden, eps );
		for ( int i = 0; i < hidden; ++i ) {
			const size_t k = static_cast<size_t>( s ) * hidden + i;
			out[k] = x[k] * inv * ( w.empty() ? 1.0f : 1.0f + w[k] );
		}
	}
}

} // namespace

void entry_apply( const Adapter& ad, int pass, const float* anchor, const float* s_prev, int rows, float* out ) {
	const EntryPass& e = ad.entry.pass[static_cast<size_t>( pass - 1 )];
	const int hc = ad.hc, H = ad.hidden, D = ad.stream_dim(), r = ad.entry.rank;
	Floats ns( D ), na( D ), s_hat( D ), cat, tmp( r ), delta( D );
	for ( int row = 0; row < rows; ++row ) {
		const float* af = anchor + static_cast<size_t>( row ) * D;
		const float* sf = s_prev + static_cast<size_t>( row ) * D;
		float* o = out + static_cast<size_t>( row ) * D;
		stream_norm( sf, ad.entry.norm_s, hc, H, ad.eps, ns.data() );
		stream_norm( af, ad.entry.norm_a, hc, H, ad.eps, na.data() );
		for ( int s = 0; s < hc; ++s ) {
			const size_t off = static_cast<size_t>( s ) * H;
			const float rms_af = rms_of( af + off, H, ad.eps );
			const float k = ad.entry.s_hat_mul_ref_rms ? rms_af : rms_af / rms_of( ns.data() + off, H, ad.eps );
			for ( int i = 0; i < H; ++i ) s_hat[off + i] = ns[off + i] * k;
		}
		if ( ad.entry.kind == EntryKind::Flat ) {
			cat.assign( 2 * static_cast<size_t>( D ), 0.0f );
			std::copy( ns.begin(), ns.end(), cat.begin() );
			std::copy( na.begin(), na.end(), cat.begin() + D );
			vec_mat( cat.data(), e.a->data(), 2 * D, r, tmp.data() );
			vec_mat( tmp.data(), e.b->data(), r, D, delta.data() );
		} else {
			cat.assign( 2 * static_cast<size_t>( H ), 0.0f );
			for ( int s = 0; s < hc; ++s ) {
				const size_t off = static_cast<size_t>( s ) * H;
				std::copy( ns.begin() + off, ns.begin() + off + H, cat.begin() );
				std::copy( na.begin() + off, na.begin() + off + H, cat.begin() + H );
				vec_mat( cat.data(), e.a->data(), 2 * H, r, tmp.data() );
				vec_mat( tmp.data(), e.b->data(), r, H, delta.data() + off );
			}
		}
		if ( ad.delta_rms_match )
			for ( int s = 0; s < hc; ++s ) {
				const size_t off = static_cast<size_t>( s ) * H;
				const float k = rms_of( af + off, H, ad.eps ) / rms_of( delta.data() + off, H, ad.eps );
				for ( int i = 0; i < H; ++i ) delta[off + i] *= k;
			}
		for ( int i = 0; i < D; ++i ) o[i] = af[i] + e.gs_tanh[i] * ( s_hat[i] - af[i] ) + e.gm[i] * delta[i];
	}
}

void mixer_apply( const Adapter& ad, int layer, int pass, const float* x, const float* m_source, int rows, float* out ) {
	const auto it = ad.mixers.find( layer );
	const int D = ad.stream_dim();
	if ( it == ad.mixers.end() ) {
		if ( out != x ) std::copy( x, x + static_cast<size_t>( rows ) * D, out );
		return;
	}
	const Mixer& m = it->second;
	const int r = static_cast<int>( m.a->size() / D );
	Floats u( D ), tmp( r ), delta( D );
	for ( int row = 0; row < rows; ++row ) {
		stream_norm( m_source + static_cast<size_t>( row ) * D, m.norm, ad.hc, ad.hidden, ad.eps, u.data() );
		vec_mat( u.data(), m.a->data(), D, r, tmp.data() );
		vec_mat( tmp.data(), m.b->data(), r, D, delta.data() );
		const float* xr = x + static_cast<size_t>( row ) * D;
		float* o = out + static_cast<size_t>( row ) * D;
		if ( ad.delta_rms_match )
			for ( int s = 0; s < ad.hc; ++s ) {
				const size_t off = static_cast<size_t>( s ) * ad.hidden;
				const float k = rms_of( xr + off, ad.hidden, ad.eps ) / rms_of( delta.data() + off, ad.hidden, ad.eps );
				for ( int i = 0; i < ad.hidden; ++i ) delta[off + i] *= k;
			}
		const Floats& g = m.gamma[static_cast<size_t>( pass - 1 )];
		const Floats& k = m.one_plus_dkappa[static_cast<size_t>( pass - 1 )];
		for ( int i = 0; i < D; ++i ) o[i] = k[i] * xr[i] + g[i] * delta[i];
	}
}

bool lora_delta( const Lora& l, int pass, const float* x, int rows, float* y ) {
	if ( l.rank <= 0 ) return false;
	const Floats& b = l.b_for( std::max( pass, 1 ) );
	Floats tmp( l.rank );
	for ( int row = 0; row < rows; ++row ) {
		vec_mat( x + static_cast<size_t>( row ) * l.in, l.a.data(), l.in, l.rank, tmp.data() );
		vec_mat( tmp.data(), b.data(), l.rank, l.out, y + static_cast<size_t>( row ) * l.out );
	}
	return true;
}

void loop_cd( const Adapter& ad, const float* final_s, const float* ref_s, int rows, float* out ) {
	const int D = ad.stream_dim();
	if ( ad.cd_omega == 0.0f ) {
		if ( out != final_s ) std::copy( final_s, final_s + static_cast<size_t>( rows ) * D, out );
		return;
	}
	Floats pushed( D );
	const int groups = ad.cd_mode == CdMode::Global ? 1 : ad.hc;
	const int span = D / groups;
	for ( int row = 0; row < rows; ++row ) {
		const float* mf = final_s + static_cast<size_t>( row ) * D;
		const float* rf = ref_s + static_cast<size_t>( row ) * D;
		float* o = out + static_cast<size_t>( row ) * D;
		for ( int i = 0; i < D; ++i ) pushed[i] = mf[i] + ad.cd_omega * ( mf[i] - rf[i] );
		for ( int g = 0; g < groups; ++g ) {
			const size_t off = static_cast<size_t>( g ) * span;
			const float k = rms_of( mf + off, span, ad.eps ) / rms_of( pushed.data() + off, span, ad.eps );
			for ( int i = 0; i < span; ++i ) o[off + i] = pushed[off + i] * k;
		}
	}
}

} // namespace engine::loop
