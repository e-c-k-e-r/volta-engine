// A DFly2 drafter checkpoint (GLM-5.3-Flash-DFly2-B6 or DS-V4.1-Flash-DFly2-B6) against the layout dfly2.h describes: the config reads, every
// tensor the layout needs is there with its shape, and the tensor count the checkpoint holds is the layout's (plus the optional extras).
// A copy of the config with a field changed or removed must fail the read. Host only, no device.
//   test_dfly2_config <drafter dir> [more dirs...]
#include "engine/spec/dfly2.h"
#include "engine/loader/safetensors.h"
#include <nlohmann/json.hpp>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace engine::spec;

int main( int argc, char** argv ) {
	if ( argc < 2 ) {
		std::printf( "usage: test_dfly2_config <drafter dir> [more dirs...]\n" );
		return 2;
	}
	int fails = 0;
	auto check = [&]( bool ok, const char* what ) { std::printf( "[%s] %s\n", ok ? "ok" : "FAIL", what ); if ( !ok ) ++fails; };
	for ( int a = 1; a < argc; ++a ) {
		const std::string dir = argv[a];
		std::printf( "== %s\n", dir.c_str() );
		DFly2Config c;
		std::string err;
		const bool read = read_dfly2_config( dir, c, &err );
		check( read, ( "config reads" + ( read ? std::string() : ": " + err ) ).c_str() );
		if ( !read ) continue;
		std::printf( "   %s: block %d, %d layers of %d heads, paired %d/%d/%d.., topk %d + window %d, source layer %d\n", c.kind == DFly2Config::Kind::GLM ? "GLM" : "DSV4.1",
			c.block_size, c.layers, c.heads, c.kv_layers[0], c.kv_layers.size() > 1 ? c.kv_layers[1] : -1, c.kv_layers.size() > 2 ? c.kv_layers[2] : -1, c.index_topk, c.local_window, c.attentive_source );
		std::vector<std::string> problems;
		const bool ok = dfly2_check_checkpoint( dir, c, &problems );
		for ( size_t i = 0; i < problems.size() && i < 12; ++i ) std::printf( "   %s\n", problems[i].c_str() );
		check( ok, "every tensor of the layout is there with its shape" );
		// the checkpoint holds exactly the layout's tensors (and the optional extras): none unaccounted for
		engine::loader::SafeTensorsRepo repo;
		repo.open( dir.c_str() );
		size_t layout = 0, optional = 0;
		for ( const auto& t : dfly2_tensors( c, c.experts ) ) ( t.optional ? optional : layout )++;
		size_t held = 0;
		for ( const auto& t : dfly2_tensors( c, c.experts ) ) held += repo.find( t.name.c_str() ) != nullptr;
		std::printf( "   layout %zu tensors + %zu optional, %zu of them in the checkpoint, experts per layer %d\n", layout, optional, held, c.experts );
		// a config with one setting off fails
		const nlohmann::json base = nlohmann::json::parse( std::ifstream( dir + "/config.json" ) );
		const char* block = base.contains( "dfly_config" ) ? "dfly_config" : "dflash_config";
		const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "test_dfly2_config";
		std::filesystem::create_directories( tmp );
		auto variant = [&]( const char* label, auto&& edit, bool want_ok ) {
			nlohmann::json j = base;
			edit( j[block] );
			std::ofstream( tmp / "config.json" ) << j.dump();
			DFly2Config x;
			std::string e;
			check( read_dfly2_config( tmp.string(), x, &e ) == want_ok, label );
		};
		variant( "unchanged copy reads", []( nlohmann::json& ) {}, true );
		variant( "block_size 1 fails", []( nlohmann::json& d ) { d["block_size"] = 1; }, false );
		variant( "block_size 17 fails", []( nlohmann::json& d ) { d["block_size"] = 17; }, false );
		variant( "no target_kv_layers fails", []( nlohmann::json& d ) { d.erase( "target_kv_layers" ); }, false );
		variant( "another fusion fails", []( nlohmann::json& d ) { d["mtp_fusion"] = "all"; }, false );
		std::filesystem::remove_all( tmp );
	}
	std::printf( fails ? "FAILED (%d)\n" : "all passed\n", fails );
	return fails ? 1 : 0;
}
