// The looped-core adapter loader and reference math (engine/loader/loop_adapter.h) against goldens from an independent numpy implementation
// (tests/tools/loop/gen_loop_golden.py, which reads the raw checkpoints and folds them its own way). Host only, no device.
//   python3 -I tests/tools/loop/gen_loop_golden.py qwen <ckpt.safetensors> <ckpt.json> qwen.safetensors
//   python3 -I tests/tools/loop/gen_loop_golden.py dsv41 <loop dir> dsv41.safetensors
//   test_loop_adapter qwen <ckpt.safetensors> <ckpt.json> qwen.safetensors
//   test_loop_adapter dsv41 <loop dir> dsv41.safetensors
#include "engine/loader/loop_adapter.h"
#include "engine/loader/safetensors.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace engine::loop;

static int fails = 0;
static void check( bool ok, const std::string& what ) { std::printf( "[%s] %s\n", ok ? "ok" : "FAIL", what.c_str() ); if ( !ok ) ++fails; }

struct Golden {
	pod::SafeTensorsFile st;
	const float* get( const std::string& n, size_t* count = nullptr ) const {
		const pod::SafeTensorMeta* m = engine::loader::safetensors_find( st, n.c_str() );
		if ( !m ) return nullptr;
		if ( count ) *count = m->size_bytes / sizeof( float );
		return static_cast<const float*>( engine::loader::safetensors_get_data_cpu( st, m ) );
	}
};

// max |a - b| / (max |b| + tiny)
static double rel_err( const float* a, const float* b, size_t n ) {
	double mx = 0, ref = 1e-12;
	for ( size_t i = 0; i < n; ++i ) { mx = std::max( mx, std::fabs( static_cast<double>( a[i] ) - b[i] ) ); ref = std::max( ref, std::fabs( static_cast<double>( b[i] ) ) ); }
	return mx / ref;
}

static void run_cases( const std::string& model, const std::string& golden_path, const std::function<bool( int, Adapter&, std::string* )>& load ) {
	Golden g;
	if ( !engine::loader::safetensors_open( g.st, golden_path.c_str() ) ) { check( false, "open " + golden_path ); return; }
	const std::string* cases_s = engine::loader::safetensors_metadata( g.st, "cases" );
	check( cases_s != nullptr, "golden lists its cases" );
	if ( !cases_s ) return;
	const nlohmann::json cases = nlohmann::json::parse( *cases_s, nullptr, false );
	Adapter ad;
	int loaded_T = 0;
	const double tol = 2e-4;   // fp32 accumulation order only
	for ( const auto& c : cases ) {
		const std::string name = c.value( "name", "" ), kind = c.value( "kind", "" );
		const int T = c.value( "T", 2 ), pass = c.value( "pass", 1 );
		if ( ( kind == "lora_coda" || kind == "cd" ) && loaded_T == 0 ) {}
		const int want_T = kind == "lora_coda" || kind == "cd" ? 2 : T;
		if ( want_T != loaded_T ) {
			std::string err;
			if ( !load( want_T, ad, &err ) ) { check( false, "load T=" + std::to_string( want_T ) + ": " + err ); return; }
			loaded_T = want_T;
		}
		size_t n = 0;
		const float* expect = g.get( name + ".out", &n );
		if ( !expect ) { check( false, name + ": golden missing" ); continue; }
		std::vector<float> out( n );
		bool ran = true;
		const int D = ad.stream_dim();
		if ( kind == "entry" ) {
			entry_apply( ad, pass, g.get( name + ".anchor" ), g.get( name + ".s" ), static_cast<int>( n / D ), out.data() );
		} else if ( kind == "mixer" ) {
			mixer_apply( ad, c.value( "layer", 0 ), pass, g.get( name + ".x" ), g.get( name + ".m" ), static_cast<int>( n / D ), out.data() );
		} else if ( kind == "lora_core" || kind == "lora_coda" ) {
			const auto& sites = kind == "lora_core" ? ad.core : ad.coda;
			const auto it = sites.find( c.value( "site", "" ) );
			if ( it == sites.end() ) { check( false, name + ": site " + c.value( "site", "" ) + " not loaded" ); continue; }
			size_t xn = 0;
			const float* x = g.get( name + ".x", &xn );
			ran = lora_delta( it->second, pass, x, static_cast<int>( xn / it->second.in ), out.data() );
		} else if ( kind == "cd" ) {
			ad.cd_omega = c.value( "omega", 0.0f );
			loop_cd( ad, g.get( name + ".final" ), g.get( name + ".ref" ), static_cast<int>( n / D ), out.data() );
		} else {
			check( false, name + ": unknown kind " + kind );
			continue;
		}
		// the entry and the mixers are judged on their edit of the input (out - anchor, out - x): published gates are small (Qwen4-35B-A3B: |tanh(gs)| ~ 0.015,
		// |gm| ~ 0.002), so the full output would hide an error in the s_hat or delta terms
		std::vector<float> want( expect, expect + n );
		const float* base = kind == "entry" ? g.get( name + ".anchor" ) : kind == "mixer" ? g.get( name + ".x" ) : nullptr;
		if ( base )
			for ( size_t i = 0; i < n; ++i ) { out[i] -= base[i]; want[i] -= base[i]; }
		double mag = 0;
		for ( size_t i = 0; i < n; ++i ) mag = std::max( mag, static_cast<double>( std::fabs( want[i] ) ) );
		const double e = ran && mag > 0 ? rel_err( out.data(), want.data(), n ) : 1.0;   // an all-zero golden proves nothing
		char buf[160];
		std::snprintf( buf, sizeof buf, "%s %s (rel err %.2e)", model.c_str(), name.c_str(), e );
		check( ran && e < tol, buf );
	}
	engine::loader::safetensors_close( g.st );
}

int main( int argc, char** argv ) {
	if ( argc < 4 ) {
		std::printf( "usage: test_loop_adapter qwen <ckpt> <config.json> <golden> | dsv41 <loop dir> <golden>\n" );
		return 2;
	}
	const std::string kind = argv[1];
	// pass-slot clamping (Flash-Next pass_indices, 9 trained passes, 8 max)
	{
		const PassSlots a = pass_slots( 1, 2, 8, 9 ), b = pass_slots( 2, 3, 8, 9 ), c = pass_slots( 11, 12, 8, 9 );
		check( a.p_eff == 0 && a.rem_eff == 0, "pass_slots T=2 p=1 -> (0, 0)" );
		check( b.p_eff == 1 && b.rem_eff == 0, "pass_slots T=3 p=2 -> (1, 0)" );
		check( c.p_eff == 6 && c.rem_eff == 0, "pass_slots T=12 p=11 clamps to slot 6" );
	}
	if ( kind == "qwen" && argc >= 5 ) {
		run_cases( "qwen4_exp", argv[4], [&]( int T, Adapter& ad, std::string* err ) { return load_qwen4_exp( argv[2], argv[3], T, ad, err ); } );
		Adapter ad;
		std::string err;
		check( load_qwen4_exp( argv[2], argv[3], 1, ad, &err ), "T=1 loads" );
		check( ad.entry.pass.empty() && ad.core.empty(), "T=1 has no extra-pass entry or core LoRA" );
		check( load_qwen4_exp( argv[2], argv[3], 2, ad, &err ), "T=2 loads" );
		// a mixer before every core layer unless the adapter lists its mixer layers (Qwen4-35B-A3B: 4)
		std::ifstream cf( argv[3] );
		const nlohmann::json cj = nlohmann::json::parse( cf, nullptr, false );
		const nlohmann::json& lc = cj.contains( "loop_config" ) ? cj["loop_config"] : cj;
		const size_t want_mixers = lc.contains( "mixer_layers" ) ? lc["mixer_layers"].size() : static_cast<size_t>( ad.core_end - ad.core_start );
		check( ad.mixers.size() == want_mixers && ad.entry.pass.size() == 1, std::to_string( want_mixers ) + " mixers, 1 entry pass" );
		std::printf( "   core sites %zu, coda sites %zu, bridges %zu\n", ad.core.size(), ad.coda.size(), ad.bridges.size() );
	} else if ( kind == "dsv41" ) {
		run_cases( "deepseek_v41", argv[3], [&]( int T, Adapter& ad, std::string* err ) { return load_deepseek_v41( argv[2], T, ad, err ); } );
		Adapter ad;
		std::string err;
		check( load_deepseek_v41( argv[2], 2, ad, &err ), "T=2 loads" );
		check( ad.core.size() == 12 * 15 && ad.coda.size() == 4 * 15, "12 core and 4 coda layers x 15 sites (wo_a per group)" );
		std::printf( "   core sites %zu, coda sites %zu, entry rank %d\n", ad.core.size(), ad.coda.size(), ad.entry.rank );
	} else {
		std::printf( "bad arguments\n" );
		return 2;
	}
	std::printf( fails ? "%d FAILED\n" : "all passed\n", fails );
	return fails ? 1 : 0;
}
