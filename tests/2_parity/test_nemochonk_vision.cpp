// Mistral 5 Nano's image path against mistral_common and an FP32 numpy reference (tests/tools/nemochonk/ref_vision.py writes the golden dirs):
//   test_nemochonk_vision <model dir> <golden dir> [<golden dir> ...]
// For each golden dir: 1. the engine's preprocessing of its image gives mistral_common's patch grid, pixels (OpenCV's INTER_AREA resize) and
// [IMG] / [IMG_BREAK] / [IMG_END] layout; 2. where the dir has the reference's embeddings, the tower on the reference's patches and 3. on the
// engine's own match them (row cosines: mean above 0.999, at most 1% of the rows under 0.99), and the span has the prompt's length.
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/core/arena.h"
#include "engine/loader/image.h"
#include "engine/models/nemochonk_vision.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace engine;

namespace {

template <typename T>
std::vector<T> read_raw( const std::string& path ) {
	std::ifstream f( path, std::ios::binary );
	std::vector<char> b( ( std::istreambuf_iterator<char>( f ) ), std::istreambuf_iterator<char>() );
	std::vector<T> v( b.size() / sizeof( T ) );
	std::memcpy( v.data(), b.data(), v.size() * sizeof( T ) );
	return v;
}

std::string image_file( const std::string& dir ) {
	for ( const char* ext : { ".png", ".jpg", ".jpeg", ".bmp", ".gif" } ) {
		if ( std::filesystem::exists( dir + "/image" + ext ) ) return dir + "/image" + ext;
	}
	return std::string();
}

struct Golden {
	std::string dir;
	int gh = 0, gw = 0, mh = 0, mw = 0, hidden = 0;
	std::vector<int> tokens;
	std::vector<float> patches, emb;
};

} // namespace

int main( int argc, char** argv ) {
	if ( argc < 3 ) {
		std::fprintf( stderr, "usage: test_nemochonk_vision <model dir> <golden dir> [<golden dir> ...]\n" );
		return 2;
	}
	const std::string model = argv[1];
	std::vector<Golden> golds;
	int max_tokens = 1024;
	for ( int a = 2; a < argc; ++a ) {
		Golden g;
		g.dir = argv[a];
		std::ifstream m( g.dir + "/meta.txt" );
		m >> g.gh >> g.gw >> g.mh >> g.mw >> g.hidden;
		g.tokens = read_raw<int>( g.dir + "/tokens.i32" );
		g.patches = read_raw<float>( g.dir + "/patches.f32" );
		if ( std::filesystem::exists( g.dir + "/emb32.f32" ) ) {
			g.emb = read_raw<float>( g.dir + "/emb32.f32" );
			max_tokens = std::max( max_tokens, g.mh * g.mw );
		}
		if ( g.gh <= 0 || g.patches.size() != static_cast<size_t>( g.gh ) * g.gw * 588 || ( !g.emb.empty() && g.emb.size() != static_cast<size_t>( g.mh ) * g.mw * g.hidden ) ) {
			std::printf( "test_nemochonk_vision: FAIL (%s: golden sizes)\n", g.dir.c_str() );
			return 1;
		}
		golds.push_back( std::move( g ) );
	}

	backend::set_device( 0 );
	pod::MemoryArena arena;
	engine::core::arena_create( arena, 0, 6ULL << 30 );
	auto stream = backend::stream_create();
	models::NemoChonkVisionTower tower;
	if ( !tower.load( model.c_str(), arena, max_tokens, stream ) ) {
		std::printf( "test_nemochonk_vision: FAIL (load)\n" );
		return 1;
	}
	models::NemoChonkVisionConfig cfg;
	models::nemochonk_vision_config( model.c_str(), &cfg );
	bool all = true;
	for ( const Golden& g : golds ) {
		const std::string name = std::filesystem::path( g.dir ).filename().string();
		// 1. preprocessing (mistral_common has no token budget: the check lifts the engine's)
		const std::string path = image_file( g.dir );
		std::ifstream pf( path, std::ios::binary );
		const std::vector<uint8_t> bytes( ( std::istreambuf_iterator<char>( pf ) ), std::istreambuf_iterator<char>() );
		loader::DecodedImage dec;
		loader::PreparedImage mine;
		std::string err;
		loader::VisionParams vp = tower.params();
		vp.max_tokens = 1 << 20;
		if ( !loader::decode_image( bytes.data(), bytes.size(), &dec, &err ) || !loader::prepare_image( dec, vp, &mine, &err ) ) {
			std::printf( "%s: FAIL (preprocessing: %s)\n", name.c_str(), err.c_str() );
			all = false;
			continue;
		}
		bool ok = mine.grid_h == g.gh && mine.grid_w == g.gw && mine.patches.size() == g.patches.size();
		double maxd = 0.0, sum = 0.0;
		for ( size_t i = 0; ok && i < g.patches.size(); ++i ) {
			const double d = std::fabs( mine.patches[i] - g.patches[i] );
			maxd = std::max( maxd, d );
			sum += d;
		}
		std::vector<int> layout;
		for ( int y = 0; y < g.mh; ++y ) {
			layout.insert( layout.end(), g.mw, cfg.image_token );
			layout.push_back( y + 1 < g.mh ? cfg.break_token : cfg.end_token );
		}
		const bool tok_ok = layout == g.tokens && static_cast<int>( layout.size() ) == models::NemoChonkVisionTower::span_tokens( g.mh, g.mw );
		ok = ok && maxd < 1e-3 && tok_ok;
		std::printf( "%s: %dx%d image -> patch grid %dx%d (mistral_common %dx%d), pixels max |diff| %.2e mean %.2e, token layout %s: %s\n", name.c_str(), dec.width,
			dec.height, mine.grid_h, mine.grid_w, g.gh, g.gw, maxd, g.patches.empty() ? 0.0 : sum / g.patches.size(), tok_ok ? "ok" : "WRONG", ok ? "PASS" : "FAIL" );
		all = all && ok;
		if ( !ok || g.emb.empty() ) continue;

		// 2. the tower on the reference's patches, 3. on the engine's
		for ( int pass = 0; pass < 2; ++pass ) {
			loader::PreparedImage im = mine;
			if ( pass == 0 ) im.patches = g.patches;
			std::vector<backend::half_t> span;
			if ( !tower.encode( im, &span, stream ) || span.size() != layout.size() * static_cast<size_t>( g.hidden ) ) {
				std::printf( "%s: FAIL (encode)\n", name.c_str() );
				all = false;
				break;
			}
			double worst = 1.0, mean = 0.0, worst_rel = 0.0;
			std::vector<std::pair<double, int>> rank;
			for ( int y = 0; y < g.mh; ++y ) {
				for ( int x = 0; x < g.mw; ++x ) {
					const float* r = g.emb.data() + ( static_cast<size_t>( y ) * g.mw + x ) * g.hidden;
					const backend::half_t* e = span.data() + ( static_cast<size_t>( y ) * ( g.mw + 1 ) + x ) * g.hidden;
					double dot = 0, na = 0, nb = 0, md = 0;
					for ( int c = 0; c < g.hidden; ++c ) {
						const double a = r[c], b = backend::to_float( e[c] );
						dot += a * b;
						na += a * a;
						nb += b * b;
						md = std::max( md, std::fabs( a - b ) );
					}
					const double cs = dot / ( std::sqrt( na ) * std::sqrt( nb ) + 1e-30 );
					rank.push_back( { cs, y * g.mw + x } );
					worst = std::min( worst, cs );
					mean += cs;
					worst_rel = std::max( worst_rel, md / ( std::sqrt( na / g.hidden ) + 1e-30 ) );
				}
			}
			mean /= static_cast<double>( g.mh ) * g.mw;
			std::sort( rank.begin(), rank.end() );
			std::printf( "  worst rows (y, x: cosine):" );
			for ( size_t i = 0; i < std::min<size_t>( 6, rank.size() ); ++i ) std::printf( " (%d, %d: %.4f)", rank[i].second / g.mw, rank[i].second % g.mw, rank[i].first );
			std::printf( "; rows under 0.999: %zu of %zu\n", static_cast<size_t>( std::count_if( rank.begin(), rank.end(), []( const auto& r ) { return r.first < 0.999; } ) ), rank.size() );
			// A few rows (the cells that carry the encoder's outlier activations) are chaotic: the model's own BF16 arithmetic leaves the reference's
			// rows at a mean cosine of 0.988 and a fifth of them under 0.999 (ref_vision.py --bf16), so the bar is the mean and the rare rows
			const size_t loose = static_cast<size_t>( std::count_if( rank.begin(), rank.end(), []( const auto& r ) { return r.first < 0.99; } ) );
			const bool pass_ok = mean > 0.999 && loose * 100 <= rank.size();
			std::printf( "%s: tower on the %s patches: row cosine worst %.5f mean %.6f, worst error %.3f row rms: %s\n", name.c_str(),
				pass == 0 ? "reference's" : "engine's", worst, mean, worst_rel, pass_ok ? "PASS" : "FAIL" );
			all = all && pass_ok;
		}
	}
	std::printf( "test_nemochonk_vision: %s\n", all ? "PASS" : "FAIL" );
	return all ? 0 : 1;
}
