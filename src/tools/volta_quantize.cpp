// volta_quantize: EXL3 quantization of a checkpoint by the engine. A template EXL3 checkpoint of the same model names the tensors to quantize,
// their widths and codebooks, and supplies everything else; the original weights (BF16 / FP16 / FP32, FP8 E4M3 with block scales, fused experts)
// are quantized with the Hessians of an engine capture (test_ppl --calibrate with hessian_dir), the routed experts' down projections with the
// Hessians of their own activations over the route dump's rows. Work items (the projections of one input, in chunks, or a layer's expert down
// projections) are spread over the devices; every finished tensor is kept in <out>/.partial, so a run continues where it stopped; the shards are
// written at the end in the template's layout (--no-assemble stops before, a later run without it writes them). The devices' seconds by phase
// are logged at the end.
//
//   volta_quantize --src <original> [--template <exl3 dir> | --widths FILE [--codebook mul1|mcg|3inst]] --out <dir> [--hess <capture dir>] [--route <route dump>] [--order volta|stock]
//                  [--devices 0,1,2,3] [--only A,B] [--skip A,B] [--bits B] [--widths FILE] [--only-widths] [--ranks 4] [--route-rows N] [--budget-mb 8192] [--seed N] [--redo]
//                  [--plan] [--no-scaled-hessian] [--affinity-eps E] [--ldl-metric] [--open-trellis] [--tile-gain] [--scale-search full|light|hint]
//                  [--workers 1] [--no-assemble]
//
// Without --template (DeepSeek-V4.1): the tensors the model's loader reads as EXL3 (src_candidates: the original's names, wo_a cut into its output
// groups' slices) are quantized at the width of the first --widths pattern they match (or --bits; neither: kept as the original has them), and the
// output is the original's directory with those tensors' weights and scales replaced (assemble_src)
//
// --workers N: N threads per device, each on its own stream (one's host work and small kernels overlap another's encoder), each holding an
// item's buffers
//
// --scale-search: how a tensor whose global scale starts from a like one's (the next projection of a group, a layer's next expert down
// projection) searches it: full (the fine grid of five on the whole sample), light (three scales on a lighter sample, the full grid when the
// minimum is at an edge) or hint (that scale as it is; the default)
//
// --open-trellis stores each tile's start state (<base>.tstart) instead of wrapping its stream, --tile-gain an 8-bit gain per tile (<base>.tgain):
// the extended trellis, for the routed experts only (the engine's MoE kernels decode it; every other tensor stays plain)
//
// --affinity-eps weights each routed expert's Hessians by routing (exllamav3 1.6.7's --moe_affinity_eps, see quant/expert_hessian.h): its gate
// and up projections get their own input Hessian from the route dump's rows routed to it, so they are quantized expert by expert; needs the
// dump's routing weights (<route dump>.w)
//
// --bits sets every quantized tensor's width (1 to 8, or 1.5 / 2.5 / 3.5 with the mul1 codebook) instead of the template's: rate ladders on a
// sample (--only) for screening the quantizer. --widths FILE sets them per tensor: lines of "<regex> <bits>" ('#' starts a comment), a tensor
// taking the first pattern its name matches (the others: --bits or the template's); --only-widths requantizes the tensors a pattern matches
// only (the rest kept from the template, as with --only): another width allocation of an existing checkpoint
#include "engine/config.h"
#include "engine/core/log.h"
#include "engine/modules/trellis_bits.h"
#include "engine/quant/exl3_quantize.h"
#include "quant/exl3_read.h"
#include "quant/expert_hessian.h"
#include "quant/plan.h"
#include "quant/source.h"
#include "quant/st_io.h"
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <map>
#include <regex>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace q = engine::tools::quant;
using engine::quant::Exl3InputFactor;
using engine::quant::Exl3QuantOptions;
using engine::quant::Exl3Tensor;

namespace {

struct Args {
	std::string src, tmpl, out, hess, route;
	std::vector<std::string> only, skip;
	int code = 0;   // --bits as a width code, 0: the template's
	std::vector<std::pair<std::regex, int>> widths;   // --widths: per tensor name pattern a width code (the first match; none: --bits or the template's)
	bool only_widths = false;                         // --only-widths: the tensors a --widths pattern matches only (as --only)
	std::vector<int> devices = { 0 };
	bool volta = true;
	int ranks = 4;
	int workers = 1;   // --workers: threads per device, each on its own stream (one's host work overlaps another's kernels)
	int64_t route_rows = 0;
	size_t budget = size_t( 8192 ) << 20;
	uint64_t seed = 0;
	bool redo = false;
	bool plan = false;
	bool assemble = true;
	bool scaled = true;
	float aff_eps = 0.0f;
	bool ldl_metric = false, open_trellis = false, tile_gain = false;
	float sigma_reg = 0.025f;
	int scale_search = 0;   // --scale-search full / light / hint (the default; Exl3QuantOptions::scale_search)
	int codebook = 2;       // without a template: --codebook mul1 (2, the default), mcg (1) or 3inst (0)
};

// A width in bits as a trellis width code (1 to 8, or 1.5 / 2.5 / 3.5), 0: none of them
int width_code( float b ) {
	const int K = static_cast<int>( b );
	if ( K < 1 || K > 8 || ( b != static_cast<float>( K ) && ( b - K != 0.5f || K > 3 ) ) ) return 0;
	return b == static_cast<float>( K ) ? K : K + engine::modules::TRELLIS_HALF_CODE;
}

std::vector<std::string> split( const std::string& s, char sep ) {
	std::vector<std::string> out;
	std::stringstream ss( s );
	std::string item;
	while ( std::getline( ss, item, sep ) ) {
		if ( !item.empty() ) out.push_back( item );
	}
	return out;
}

bool parse( int argc, char** argv, Args& a ) {
	for ( int i = 1; i < argc; ++i ) {
		const std::string k = argv[i];
		auto val = [&]() -> std::string {
			if ( i + 1 >= argc ) {
				LOG_ERROR( "[volta_quantize] %s needs a value", k.c_str() );
				std::exit( 2 );
			}
			return argv[++i];
		};
		if ( k == "--src" ) a.src = val();
		else if ( k == "--template" ) a.tmpl = val();
		else if ( k == "--out" ) a.out = val();
		else if ( k == "--hess" ) a.hess = val();
		else if ( k == "--route" ) a.route = val();
		else if ( k == "--only" ) a.only = split( val(), ',' );
		else if ( k == "--bits" ) {
			if ( ( a.code = width_code( std::stof( val() ) ) ) == 0 ) {
				LOG_ERROR( "[volta_quantize] --bits %s: 1 to 8, or 1.5, 2.5, 3.5", argv[i] );
				return false;
			}
		}
		else if ( k == "--widths" ) {
			const std::string path = val();
			std::ifstream f( path );
			if ( !f ) {
				LOG_ERROR( "[volta_quantize] --widths %s: cannot read", path.c_str() );
				return false;
			}
			std::string line;
			while ( std::getline( f, line ) ) {
				std::istringstream ls( line );
				std::string re;
				float b = 0.0f;
				if ( !( ls >> re ) || re[0] == '#' ) continue;
				const int c = ( ls >> b ) ? width_code( b ) : 0;
				if ( c == 0 ) {
					LOG_ERROR( "[volta_quantize] --widths %s: '%s': a pattern and a width (1 to 8, or 1.5, 2.5, 3.5)", path.c_str(), line.c_str() );
					return false;
				}
				a.widths.emplace_back( std::regex( re ), c );
			}
		}
		else if ( k == "--only-widths" ) a.only_widths = true;
		else if ( k == "--skip" ) a.skip = split( val(), ',' );
		else if ( k == "--order" ) a.volta = val() != "stock";
		else if ( k == "--ranks" ) a.ranks = std::stoi( val() );
		else if ( k == "--route-rows" ) a.route_rows = std::stoll( val() );
		else if ( k == "--budget-mb" ) a.budget = size_t( std::stoll( val() ) ) << 20;
		else if ( k == "--seed" ) a.seed = std::stoull( val() );
		else if ( k == "--sigma-reg" ) a.sigma_reg = std::stof( val() );
		else if ( k == "--redo" ) a.redo = true;
		else if ( k == "--plan" ) a.plan = true;
		else if ( k == "--no-scaled-hessian" ) a.scaled = false;
		else if ( k == "--no-assemble" ) a.assemble = false;
		else if ( k == "--affinity-eps" ) a.aff_eps = std::stof( val() );
		else if ( k == "--ldl-metric" ) a.ldl_metric = true;
		else if ( k == "--open-trellis" ) a.open_trellis = true;
		else if ( k == "--tile-gain" ) a.tile_gain = true;
		else if ( k == "--scale-search" ) {
			const std::string v = val();
			a.scale_search = v == "full" ? 2 : v == "light" ? 1 : v == "hint" ? 0 : -1;
			if ( a.scale_search < 0 ) {
				LOG_ERROR( "[volta_quantize] --scale-search %s: full, light or hint", v.c_str() );
				return false;
			}
		}
		else if ( k == "--workers" ) a.workers = std::max( 1, std::stoi( val() ) );
		else if ( k == "--codebook" ) {
			const std::string v = val();
			a.codebook = v == "mul1" ? 2 : v == "mcg" ? 1 : v == "3inst" ? 0 : -1;
			if ( a.codebook < 0 ) {
				LOG_ERROR( "[volta_quantize] --codebook %s: mul1, mcg or 3inst", v.c_str() );
				return false;
			}
		}
		else if ( k == "--devices" ) {
			a.devices.clear();
			for ( const auto& d : split( val(), ',' ) ) a.devices.push_back( std::stoi( d ) );
		} else {
			LOG_ERROR( "[volta_quantize] unknown argument %s", k.c_str() );
			return false;
		}
	}
	if ( a.tmpl.empty() && a.widths.empty() && a.code == 0 ) {
		LOG_ERROR( "[volta_quantize] without --template the widths come from --widths (or --bits)" );
		return false;
	}
	if ( a.tmpl.empty() && a.only_widths ) {
		LOG_ERROR( "[volta_quantize] --only-widths keeps the rest from a template: it needs --template" );
		return false;
	}
	if ( a.src.empty() || ( a.out.empty() && !a.plan ) ) {
		LOG_ERROR( "usage: volta_quantize --src <original> [--template <exl3 dir> | --widths FILE [--codebook mul1|mcg|3inst]] --out <dir> [--hess <capture dir>] [--route <route dump>] "
				   "[--order volta|stock] [--devices 0,1] [--only A,B] [--skip A,B] [--bits B] [--widths FILE] [--only-widths] [--ranks 4] [--route-rows N] [--budget-mb 8192] [--seed N] "
				   "[--redo] [--plan] [--no-scaled-hessian] [--affinity-eps E] [--ldl-metric] [--open-trellis] [--tile-gain] [--scale-search full|light|hint] [--workers 1] "
				   "[--no-assemble]" );
		return false;
	}
	return true;
}

bool exists( const std::string& p ) {
	struct stat st {};
	return stat( p.c_str(), &st ) == 0;
}

bool ends_with( const std::string& s, const std::string& suf ) { return s.size() >= suf.size() && s.compare( s.size() - suf.size(), suf.size(), suf ) == 0; }

uint64_t hash64( const std::string& s, uint64_t seed ) {
	uint64_t h = 1469598103934665603ull ^ ( seed * 0x9E3779B97F4A7C15ull );
	for ( unsigned char c : s ) {
		h ^= c;
		h *= 1099511628211ull;
	}
	return h;
}

std::string read_text( const std::string& path ) {
	std::ifstream f( path );
	std::stringstream ss;
	ss << f.rdbuf();
	return ss.str();
}

// A capture file of the engine's Hessian format: int32 magic, int32 k, int64 rows, k x k fp32 sums
bool read_hessian( const std::string& path, int& k, int64_t& rows, std::vector<float>& h ) {
	FILE* f = std::fopen( path.c_str(), "rb" );
	if ( !f ) return false;
	int32_t hdr[2];
	bool ok = std::fread( hdr, 4, 2, f ) == 2 && hdr[0] == 0x48455353 && std::fread( &rows, 8, 1, f ) == 1;
	if ( ok ) {
		k = hdr[1];
		h.resize( static_cast<size_t>( k ) * k );
		ok = std::fread( h.data(), 4, h.size(), f ) == h.size();
	}
	std::fclose( f );
	return ok;
}

// A work item: tensors that share one input factor (or one layer's expert down projections, each its own)
struct Item {
	std::vector<int> tensors;       // indices into the plan
	bool expert_down = false;
	bool expert_gate_up = false;    // affinity-weighted: a layer's expert gate / up projections, expert by expert
	int layer = -1;
	std::string key;                // Hessian files joined, or "" (none)
	int64_t tiles = 0;
};

struct Shared {
	const Args* a = nullptr;
	const q::Model* model = nullptr;
	std::vector<q::PlanTensor> plan;
	std::vector<Item> items;
	std::atomic<size_t> next{ 0 };
	std::atomic<int64_t> tiles_done{ 0 };
	int64_t tiles_total = 0;
	std::atomic<int> failures{ 0 };
	std::mutex log_mu;
	std::chrono::steady_clock::time_point t0;
	q::RouteRows route;
	// seconds per phase over the workers (under log_mu)
	std::vector<std::pair<std::string, double>> phases;
	void add_phase( const std::string& name, double s ) {
		for ( auto& p : phases ) if ( p.first == name ) {
			p.second += s;
			return;
		}
		phases.emplace_back( name, s );
	}
};

std::string partial_path( const Args& a, const std::string& base ) { return a.out + "/.partial/" + base + ".safetensors"; }

// A routed expert's projection (".experts.<e>." in its name; a shared expert's is ".shared_expert." or ".shared_experts.")
bool routed_expert( const std::string& base ) { return base.find( ".experts." ) != std::string::npos; }

bool write_partial( const Args& a, const q::PlanTensor& t, const Exl3Tensor& r ) {
	char err[32];
	std::snprintf( err, sizeof( err ), "%.8g", r.proxy_err );
	return q::exl3_write_partial( partial_path( a, t.base ), t.base, r, t.code, t.cb, a.volta, { { "proxy_err", err } } );
}

struct DBuf {
	float* p = nullptr;
	size_t n = 0;
	~DBuf() {
		if ( p ) cudaFree( p );
	}
	bool fit( size_t count ) {
		if ( count <= n ) return true;
		if ( p ) CUDA_CHECK( cudaFree( p ) );
		p = nullptr;
		n = 0;
		if ( cudaMalloc( &p, count * sizeof( float ) ) != cudaSuccess ) {
			(void) cudaGetLastError();
			return false;
		}
		n = count;
		return true;
	}
};

// The capture's Hessian of a tensor's input (k x k) on the device: its file, or the per-rank blocks of a row-parallel input on the diagonal (the
// cross-rank covariance is not captured); the sum over the rows, or with `mean` divided by them
bool read_capture( const q::PlanTensor& t, int k, bool mean, int64_t& rows, float* d_dst, cudaStream_t stream ) {
	std::vector<float> full( static_cast<size_t>( k ) * k, 0.0f ), part;
	int off = 0;
	rows = 0;
	for ( const auto& path : t.hess ) {
		int kr = 0;
		int64_t r = 0;
		if ( !read_hessian( path, kr, r, part ) || off + kr > k ) return false;
		for ( int i = 0; i < kr; ++i ) std::memcpy( &full[static_cast<size_t>( off + i ) * k + off], &part[static_cast<size_t>( i ) * kr], kr * 4 );
		off += kr;
		rows = r;
	}
	if ( off != k ) return false;
	if ( mean && rows > 0 ) {
		const float s = static_cast<float>( 1.0 / static_cast<double>( rows ) );
		for ( auto& v : full ) v *= s;
	}
	CUDA_CHECK( cudaMemcpyAsync( d_dst, full.data(), full.size() * 4, cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaStreamSynchronize( stream ) );
	return true;
}

// One device: takes items until none are left
void worker( Shared& sh, int device, const Exl3QuantOptions& base_opts ) {
	const Args& a = *sh.a;
	CUDA_CHECK( cudaSetDevice( device ) );
	cudaStream_t stream = nullptr;
	CUDA_CHECK( cudaStreamCreateWithFlags( &stream, cudaStreamNonBlocking ) );
	q::SourceWeights src;
	if ( !src.open( a.src ) ) {
		sh.failures++;
		return;
	}
	src.set_slice_groups( sh.model->o_groups );
	q::ExpertHessian eh;
	Exl3InputFactor factor;
	std::string factor_key;
	int x_layer = -1;
	void* d_x = nullptr;
	int64_t x_rows = 0;
	DBuf hsum, gate, up, hin, row_w, d_rw;
	std::vector<float*> weights;
	// The layer's route-dump rows on the device; with affinity weights, per expert its routed rows and their weights
	std::vector<std::vector<int>> e_rows;
	std::vector<std::vector<float>> e_w;
	auto ensure_layer = [&]( int layer ) {
		if ( x_layer == layer ) return true;
		if ( d_x ) CUDA_CHECK( cudaFree( d_x ) );
		d_x = nullptr;
		x_layer = -1;
		std::vector<uint16_t> rows;
		if ( !sh.route.read( layer, a.route_rows, rows ) ) {
			LOG_ERROR( "[volta_quantize] the route dump has no rows of layer %d", layer );
			return false;
		}
		x_rows = static_cast<int64_t>( rows.size() / sh.model->hidden );
		CUDA_CHECK( cudaMalloc( &d_x, rows.size() * 2 ) );
		CUDA_CHECK( cudaMemcpyAsync( d_x, rows.data(), rows.size() * 2, cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		e_rows.assign( std::max( sh.model->experts, 0 ), {} );
		e_w.assign( e_rows.size(), {} );
		if ( a.aff_eps > 0.0f ) {
			std::vector<int> ids;
			std::vector<float> w;
			int K = 0;
			if ( !sh.route.routes( layer, a.route_rows, ids, w, K ) ) {
				LOG_ERROR( "[volta_quantize] the route dump has no routing weights for layer %d", layer );
				return false;
			}
			for ( int64_t r = 0; r < x_rows; ++r ) {
				for ( int j = 0; j < K; ++j ) {
					const int e = ids[static_cast<size_t>( r ) * K + j];
					if ( e < 0 || e >= static_cast<int>( e_rows.size() ) ) continue;
					e_rows[e].push_back( static_cast<int>( r ) );
					e_w[e].push_back( w[static_cast<size_t>( r ) * K + j] );
				}
			}
		}
		x_layer = layer;
		return true;
	};
	auto w_sum = [&]( int e ) {
		double s = 0.0;
		for ( float v : e_w[e] ) s += v;
		return s;
	};
	// Phase times: the source loads, the Hessians (read or computed), the input factors, the partials written, and exl3_quantize_group's own
	double t_load = 0.0, t_hess = 0.0, t_factor = 0.0, t_write = 0.0;
	engine::quant::Exl3QuantTimes qt;
	auto timed = [&]( double& slot, auto&& f ) {
		const auto t0 = std::chrono::steady_clock::now();
		const bool r = f();
		CUDA_CHECK( cudaStreamSynchronize( stream ) );
		slot += std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
		return r;
	};

	for ( size_t idx; ( idx = sh.next.fetch_add( 1 ) ) < sh.items.size(); ) {
		const Item& it = sh.items[idx];
		const auto t_item = std::chrono::steady_clock::now();
		const q::PlanTensor& first = sh.plan[it.tensors[0]];
		Exl3QuantOptions o = base_opts;
		o.code = first.code;
		o.cb = first.cb;
		if ( !routed_expert( first.base ) ) o.open_trellis = o.tile_gain = false;   // the extended trellis decodes in the MoE kernels only
		std::vector<std::pair<int, Exl3Tensor>> done;
		bool ok = true;

		if ( it.expert_down ) {
			// The layer's rows on the device, then per expert: its activation's Hessian, the factor, the down projection
			if ( !ensure_layer( it.layer ) ) {
				sh.failures++;
				continue;
			}
			for ( int ti : it.tensors ) {
				const q::PlanTensor& t = sh.plan[ti];
				const int inter = t.k, hidden = t.n;
				const std::string pre = t.src_layer_prefix + "." + std::to_string( t.down_expert );
				// Affinity: the expert's routing weight per row (0 where it is not routed); never routed: the plain Hessian
				const double ws = a.aff_eps > 0.0f ? w_sum( t.down_expert ) : 0.0;
				const float* rw = nullptr;
				if ( ws > 0.0 && row_w.fit( static_cast<size_t>( x_rows ) ) ) {
					std::vector<float> h( static_cast<size_t>( x_rows ), 0.0f );
					for ( size_t j = 0; j < e_rows[t.down_expert].size(); ++j ) h[e_rows[t.down_expert][j]] = e_w[t.down_expert][j];
					CUDA_CHECK( cudaMemcpyAsync( row_w.p, h.data(), h.size() * 4, cudaMemcpyHostToDevice, stream ) );
					CUDA_CHECK( cudaStreamSynchronize( stream ) );
					rw = row_w.p;
				}
				ok = gate.fit( static_cast<size_t>( hidden ) * inter ) && up.fit( static_cast<size_t>( hidden ) * inter ) &&
					hsum.fit( static_cast<size_t>( inter ) * inter ) &&
					timed( t_load, [&] {
						return ( !sh.model->gated || src.load( t.src_gate.empty() ? pre + ".gate_proj" : t.src_gate, gate.p, stream ) ) &&
							src.load( t.src_up.empty() ? pre + ".up_proj" : t.src_up, up.p, stream );
					} ) &&
					timed( t_hess, [&] {
						return eh.compute( d_x, x_rows, hidden, sh.model->gated ? gate.p : nullptr, up.p, inter, sh.model->gated ? sh.model->swiglu_limit : sh.model->relu2_clamp,
							hsum.p, stream, rw, ws, a.aff_eps );
					} ) &&
					timed( t_factor, [&] {
						return engine::quant::exl3_input_factor( factor, hsum.p, inter, x_rows, a.sigma_reg, hash64( t.base + "#in", a.seed ), stream, !a.scaled );
					} );
				factor_key.clear();
				float* w = nullptr;
				ok = ok && cudaMalloc( &w, static_cast<size_t>( inter ) * hidden * sizeof( float ) ) == cudaSuccess &&
					timed( t_load, [&] { return src.load( t.base, w, stream ); } );
				std::vector<Exl3Tensor> out;
				ok = ok && engine::quant::exl3_quantize_group( factor, { w }, { hidden }, { hash64( t.base, a.seed ) }, o, out, stream, &qt );
				if ( w ) CUDA_CHECK( cudaFree( w ) );
				if ( !ok ) break;
				o.scale_hint = out[0].g_scale;   // the next expert's scale search starts from this one's
				done.emplace_back( ti, std::move( out[0] ) );
			}
		} else if ( it.expert_gate_up ) {
			// Affinity: the layer input's mean Hessian, then per expert its own Hessian (routed rows weighted, plus eps of the mean), its factor,
			// its gate and up projections
			const int k = first.k;
			int64_t rows = 0;
			ok = ensure_layer( it.layer ) && hin.fit( static_cast<size_t>( k ) * k ) && hsum.fit( static_cast<size_t>( k ) * k ) &&
				timed( t_hess, [&] { return read_capture( first, k, true, rows, hin.p, stream ); } );
			std::map<int, std::vector<int>> by_expert;
			for ( int ti : it.tensors ) by_expert[sh.plan[ti].gate_up_expert].push_back( ti );
			for ( const auto& kv : by_expert ) {
				if ( !ok ) break;
				const int e = kv.first;
				const double ws = w_sum( e );
				const int nr = static_cast<int>( e_rows[e].size() );
				int* d_idx = nullptr;
				if ( ws > 0.0 ) {
					ok = cudaMalloc( &d_idx, static_cast<size_t>( nr ) * sizeof( int ) ) == cudaSuccess && d_rw.fit( static_cast<size_t>( nr ) );
					if ( ok ) {
						CUDA_CHECK( cudaMemcpyAsync( d_idx, e_rows[e].data(), static_cast<size_t>( nr ) * sizeof( int ), cudaMemcpyHostToDevice, stream ) );
						CUDA_CHECK( cudaMemcpyAsync( d_rw.p, e_w[e].data(), static_cast<size_t>( nr ) * sizeof( float ), cudaMemcpyHostToDevice, stream ) );
						ok = timed( t_hess, [&] { return eh.affinity_input( d_x, x_rows, k, d_idx, d_rw.p, nr, ws, a.aff_eps, hin.p, hsum.p, stream ); } );
					}
				} else {
					// Never routed in the calibration: the layer input's Hessian as it is
					CUDA_CHECK( cudaMemcpyAsync( hsum.p, hin.p, static_cast<size_t>( k ) * k * 4, cudaMemcpyDeviceToDevice, stream ) );
				}
				if ( d_idx ) CUDA_CHECK( cudaFree( d_idx ) );
				// The same input sign flips as the shared factor of the plain recipe (one seed per input)
				ok = ok && timed( t_factor, [&] {
					return engine::quant::exl3_input_factor( factor, hsum.p, k, 1, a.sigma_reg, hash64( it.key, a.seed ), stream, !a.scaled );
				} );
				factor_key.clear();
				std::vector<const float*> ws_;
				std::vector<int> ns;
				std::vector<uint64_t> seeds;
				for ( int ti : kv.second ) {
					if ( !ok ) break;
					const q::PlanTensor& t = sh.plan[ti];
					float* w = nullptr;
					ok = cudaMalloc( &w, static_cast<size_t>( t.k ) * t.n * sizeof( float ) ) == cudaSuccess &&
						timed( t_load, [&] { return src.load( t.base, w, stream ); } );
					if ( w ) weights.push_back( w );
					ws_.push_back( w );
					ns.push_back( t.n );
					seeds.push_back( hash64( t.base, a.seed ) );
				}
				std::vector<Exl3Tensor> out;
				ok = ok && engine::quant::exl3_quantize_group( factor, ws_, ns, seeds, o, out, stream, &qt );
				for ( float* w : weights ) CUDA_CHECK( cudaFree( w ) );
				weights.clear();
				if ( !ok ) break;
				o.scale_hint = out.front().g_scale;
				for ( size_t i = 0; i < kv.second.size(); ++i ) done.emplace_back( kv.second[i], std::move( out[i] ) );
			}
		} else {
			// The shared input factor, kept while consecutive items use it
			if ( it.key != factor_key || it.key.empty() ) {
				factor_key.clear();
				const int k = first.k;
				int64_t rows = 0;
				if ( !it.key.empty() )
					ok = hsum.fit( static_cast<size_t>( k ) * k ) && timed( t_hess, [&] { return read_capture( first, k, false, rows, hsum.p, stream ); } );
				const uint64_t fseed = hash64( it.key.empty() ? first.base + "#in" : it.key, a.seed );
				ok = ok && timed( t_factor, [&] {
					return engine::quant::exl3_input_factor( factor, it.key.empty() ? nullptr : hsum.p, k, rows, a.sigma_reg, fseed, stream, !a.scaled );
				} );
				if ( ok ) factor_key = it.key;
			}
			std::vector<const float*> ws;
			std::vector<int> ns;
			std::vector<uint64_t> seeds;
			for ( float* w : weights ) CUDA_CHECK( cudaFree( w ) );
			weights.clear();
			for ( int ti : it.tensors ) {
				if ( !ok ) break;
				const q::PlanTensor& t = sh.plan[ti];
				float* w = nullptr;
				ok = cudaMalloc( &w, static_cast<size_t>( t.k ) * t.n * sizeof( float ) ) == cudaSuccess &&
					timed( t_load, [&] { return src.load( t.base, w, stream ); } );
				if ( w ) weights.push_back( w );
				ws.push_back( w );
				ns.push_back( t.n );
				seeds.push_back( hash64( t.base, a.seed ) );
			}
			std::vector<Exl3Tensor> out;
			ok = ok && engine::quant::exl3_quantize_group( factor, ws, ns, seeds, o, out, stream, &qt );
			for ( float* w : weights ) CUDA_CHECK( cudaFree( w ) );
			weights.clear();
			if ( ok ) {
				for ( size_t i = 0; i < it.tensors.size(); ++i ) done.emplace_back( it.tensors[i], std::move( out[i] ) );
			}
		}

		double err_sum = 0.0;
		for ( const auto& d : done ) {
			if ( !timed( t_write, [&] { return write_partial( a, sh.plan[d.first], d.second ); } ) ) ok = false;
			err_sum += d.second.proxy_err;
		}
		const int64_t tiles = sh.tiles_done += it.tiles;
		const double secs = std::chrono::duration<double>( std::chrono::steady_clock::now() - t_item ).count();
		const double total = std::chrono::duration<double>( std::chrono::steady_clock::now() - sh.t0 ).count();
		std::lock_guard<std::mutex> lock( sh.log_mu );
		if ( !ok ) {
			sh.failures++;
			LOG_ERROR( "[volta_quantize] GPU %d: %s (%zu tensors) failed", device, first.base.c_str(), it.tensors.size() );
			continue;
		}
		const double rate = tiles / std::max( total, 1e-9 );
		LOG_INFO( "[volta_quantize] GPU %d: %s%s, %zu tensors, %d%s bits, mean proxy error %.5f, %.1f s (%.0f%%, %.0f tiles/s, %.0f min left)", device,
			first.base.c_str(), it.tensors.size() > 1 ? " ..." : "", done.size(), engine::modules::trellis_k2( o.code ) / 2,
			engine::modules::trellis_k2( o.code ) % 2 ? ".5" : "", err_sum / std::max<size_t>( done.size(), 1 ), secs,
			100.0 * tiles / std::max<int64_t>( sh.tiles_total, 1 ), rate, ( sh.tiles_total - tiles ) / std::max( rate, 1e-9 ) / 60.0 );
	}
	engine::quant::exl3_input_factor_free( factor );
	if ( d_x ) CUDA_CHECK( cudaFree( d_x ) );
	CUDA_CHECK( cudaStreamDestroy( stream ) );
	std::lock_guard<std::mutex> lock( sh.log_mu );
	const std::pair<const char*, double> ph[] = { { "source loads", t_load }, { "Hessians (read or computed)", t_hess }, { "input factors", t_factor },
		{ "regularize and the scale search", qt.regularize }, { "scaled Hessian factors", qt.factor }, { "LDLQ through the encoder", qt.ldlq },
		{ "back rotation, refit, packing", qt.finish }, { "partials written", t_write } };
	for ( const auto& p : ph ) sh.add_phase( p.first, p.second );
}

// The output's quantization_config.json: the template's, with the tile order of what was quantized. From a stock template, what stays as the
// template has it (the --skip patterns, the tensors the original lacks or shapes differently, the ones without a result) keeps the stock order:
// "tile_layout_stock" lists them (the loader matches substrings)
std::string layout_config( const Args& a, const std::string& text, const std::vector<std::string>& stock_kept ) {
	auto cfg = nlohmann::json::parse( text.empty() ? std::string( "{\"quant_method\": \"exl3\"}" ) : text, nullptr, false );
	if ( cfg.is_discarded() ) cfg = nlohmann::json::object( { { "quant_method", "exl3" } } );
	const bool template_volta = cfg.value( "tile_layout", "" ) == "volta";
	if ( a.volta ) {
		cfg["tile_layout"] = "volta";
		if ( !template_volta ) {
			std::vector<std::string> stock = a.skip;
			stock.insert( stock.end(), stock_kept.begin(), stock_kept.end() );
			if ( !stock.empty() ) cfg["tile_layout_stock"] = stock;
		}
	} else {
		cfg.erase( "tile_layout" );
		cfg.erase( "tile_layout_stock" );
	}
	return cfg.dump( 4 );
}

bool copy_file( const std::string& from, const std::string& to ) {
	std::ifstream in( from, std::ios::binary );
	std::ofstream out( to, std::ios::binary );
	if ( !in || !out ) return false;
	out << in.rdbuf();
	return static_cast<bool>( out );
}

// The output shards in the template's layout: every quantized tensor from its partial file, everything else as the template has it
bool assemble( const Args& a, const std::vector<q::PlanTensor>& plan, std::vector<std::string> stock_kept, int& kept ) {
	std::set<std::string> quantized;
	for ( const auto& t : plan ) {
		quantized.insert( t.base );
		if ( !exists( partial_path( a, t.base ) ) ) stock_kept.push_back( t.base );
	}
	std::vector<std::string> files;
	if ( DIR* d = opendir( a.tmpl.c_str() ) ) {
		while ( dirent* de = readdir( d ) ) {
			if ( de->d_name[0] != '.' ) files.push_back( de->d_name );
		}
		closedir( d );
	}
	std::sort( files.begin(), files.end() );
	kept = 0;
	for ( const auto& fn : files ) {
		const std::string from = a.tmpl + "/" + fn, to = a.out + "/" + fn;
		if ( fn == "ngram_embedding.safetensors" ) {
			// Flash-Next's n-gram table: its own large file, linked as it is
			if ( !exists( to ) && symlink( from.c_str(), to.c_str() ) != 0 ) return false;
			continue;
		}
		if ( !ends_with( fn, ".safetensors" ) ) {
			struct stat st {};
			if ( stat( from.c_str(), &st ) != 0 || !S_ISREG( st.st_mode ) ) continue;
			if ( fn == "quantization_config.json" ) {
				std::ofstream( to ) << layout_config( a, read_text( from ), stock_kept ) << "\n";
			} else if ( !copy_file( from, to ) ) {
				return false;
			}
			continue;
		}
		if ( exists( to ) && !a.redo ) continue;
		q::StFile tf;
		if ( !tf.open( from ) ) return false;
		std::map<std::string, std::unique_ptr<q::StFile>> parts;
		std::vector<q::StOut> outs;
		for ( const auto& name : tf.names() ) {
			const q::StEntry* e = tf.find( name );
			const size_t dot = name.rfind( '.' );
			const std::string base = name.substr( 0, dot ), suf = name.substr( dot + 1 );
			const q::StEntry* use = e;
			if ( quantized.count( base ) && ( suf == "trellis" || suf == "suh" || suf == "svh" ) ) {
				auto& pf = parts[base];
				if ( !pf && exists( partial_path( a, base ) ) ) {
					pf = std::make_unique<q::StFile>();
					if ( !pf->open( partial_path( a, base ) ) ) pf.reset();
				}
				if ( pf && pf->find( name ) ) use = pf->find( name );
				else if ( suf == "trellis" ) ++kept;
			}
			q::StOut o;
			o.name = name;
			o.dtype = use->dtype;
			o.shape = use->shape;
			o.view = use->data;
			o.view_bytes = use->bytes;
			outs.push_back( std::move( o ) );
			// An extended trellis' tile companions follow its trellis
			if ( suf == "trellis" && quantized.count( base ) && parts[base] ) {
				for ( const char* c : { ".tstart", ".tgain" } ) {
					const q::StEntry* ce = parts[base]->find( base + c );
					if ( !ce ) continue;
					q::StOut oc;
					oc.name = base + c;
					oc.dtype = ce->dtype;
					oc.shape = ce->shape;
					oc.view = ce->data;
					oc.view_bytes = ce->bytes;
					outs.push_back( std::move( oc ) );
				}
			}
		}
		if ( !q::st_write( to, outs, tf.metadata() ) ) return false;
		LOG_INFO( "[volta_quantize] wrote %s", fn.c_str() );
	}
	// The index names every tensor of the shards it lists (the tile companions are not in the template's); files it does not list (a vision
	// tower's own file, the n-gram table) stay out of it
	if ( exists( a.out + "/model.safetensors.index.json" ) ) {
		auto idx = nlohmann::json::parse( read_text( a.out + "/model.safetensors.index.json" ), nullptr, false );
		if ( !idx.is_discarded() && idx.contains( "weight_map" ) ) {
			std::set<std::string> listed;
			for ( auto it = idx["weight_map"].begin(); it != idx["weight_map"].end(); ++it ) if ( it.value().is_string() ) listed.insert( it.value().get<std::string>() );
			nlohmann::json wm = nlohmann::json::object();
			for ( const auto& fn : files ) {
				if ( !listed.count( fn ) ) continue;
				q::StFile of;
				if ( !of.open( a.out + "/" + fn ) ) return false;
				for ( const auto& name : of.names() ) wm[name] = fn;
			}
			for ( auto it = idx["weight_map"].begin(); it != idx["weight_map"].end(); ++it ) if ( !wm.contains( it.key() ) ) wm[it.key()] = it.value();
			idx["weight_map"] = wm;
			std::ofstream( a.out + "/model.safetensors.index.json" ) << idx.dump( 2 ) << "\n";
		}
	}
	// A template without a quantization_config.json (the GLM drafter): a minimal one
	if ( !exists( a.tmpl + "/quantization_config.json" ) ) std::ofstream( a.out + "/quantization_config.json" ) << layout_config( a, "", stock_kept ) << "\n";
	return true;
}

// Without a template: the tensors of the original that the model's loader reads as EXL3 when they are (their names as the original's, wo_a cut
// into its output groups' slices), in layer order; empty for a model without such a list
std::vector<std::string> src_candidates( const q::Model& m, q::SourceWeights& src ) {
	std::vector<std::string> out;
	if ( m.type == "glm5_next_text" ) {
		// the GLM DFly2 drafter: its three layers' routed experts (the dense tensors stay as the original has them)
		for ( int l = 0; l < m.layers; ++l )
			for ( int e = 0; e < m.experts; ++e )
				for ( const char* w : { ".gate_proj", ".up_proj", ".down_proj" } ) out.push_back( "model.layers." + std::to_string( l ) + ".mlp.experts." + std::to_string( e ) + w );
		return out;
	}
	if ( m.type == "deepseek_v41_dfly2" ) {
		// the DeepSeek DFly2 drafter: its three layers' routed experts (MXFP4 in the original; the dense tensors stay as it has them)
		for ( int l = 0; l < m.layers; ++l )
			for ( int e = 0; e < m.experts; ++e ) {   // the drafter has 128 of the config's (the target's) experts: up to the last one the original holds
				const std::string b = "model.layers." + std::to_string( l ) + ".ffn.experts." + std::to_string( e );
				if ( !src.has( b + ".w1" ) ) break;
				for ( const char* w : { ".w1", ".w3", ".w2" } ) out.push_back( b + w );
			}
		return out;
	}
	if ( m.type == "qwen4_exp" ) {
		// Flash-Next layout at any size (Qwen4-35B-A3B too): the decoder layers' attention, GDN, shared-expert and routed-expert projections and the head
		// (the MTP block, the router, the gates and the small mixers stay as the original has them)
		for ( int l = 0; l < m.layers; ++l ) {
			const std::string p = "model.language_model.layers." + std::to_string( l ) + ".";
			for ( const char* n : { "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.indexer.index_qk_proj", "linear_attn.in_proj_qkv",
					 "linear_attn.in_proj_z", "linear_attn.out_proj", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj" } )
				if ( src.has( p + n ) ) out.push_back( p + n );
			for ( int e = 0; e < m.experts; ++e )
				for ( const char* w : { ".gate_proj", ".up_proj", ".down_proj" } ) out.push_back( p + "mlp.experts." + std::to_string( e ) + w );
		}
		out.push_back( "lm_head" );
		return out;
	}
	if ( m.type == "nemochonk" ) {
		// NemoChonk: the routed experts of every MoE (under its mixer's sublayer, the character before the E); the dense tensors stay BF16
		for ( int l = 1; l < static_cast<int>( m.pattern.size() ); ++l ) {
			if ( m.pattern[l] != 'E' ) continue;
			for ( int e = 0; e < m.experts; ++e )
				for ( const char* w : { ".w1", ".w2" } ) out.push_back( "layers." + std::to_string( l - 1 ) + ".experts." + std::to_string( e ) + w );
		}
		return out;
	}
	if ( m.type != "deepseek_v41" ) return out;
	for ( int l = 0; l < m.layers; ++l ) {
		const std::string p = "layers." + std::to_string( l ) + ".";
		for ( const char* n : { "attn.wq_a", "attn.wq_b", "attn.wkv", "attn.wo_b", "ffn.shared_experts.w1", "ffn.shared_experts.w3", "ffn.shared_experts.w2",
				 "engram.wkv" } )
			if ( src.has( p + n ) ) out.push_back( p + n );
		for ( int g = 0; g < m.o_groups; ++g ) out.push_back( p + "attn.wo_a.slice." + std::to_string( g ) );
		for ( int e = 0; e < m.experts; ++e )
			for ( const char* w : { ".w1", ".w3", ".w2" } ) out.push_back( p + "ffn.experts." + std::to_string( e ) + w );
	}
	out.push_back( "head" );
	return out;
}

// The prefixes of the original's stacked expert tensors (assemble_src fills it from the original's index)
std::set<std::string> g_stacked;

// The original tensor a planned base is read from ("<X>.slice.<g>": X), so its .weight / .scale leave the output once every planned base of it is there
std::string src_owner( const std::string& base ) {
	const size_t at = base.find( ".slice." );
	if ( at != std::string::npos ) return base.substr( 0, at );
	// a routed expert of a stacked original (<prefix>.experts.gate_up_proj [E, 2 I, H] and .down_proj [E, H, I]): the stacked tensor, which leaves the
	// output once every expert of it is there (the gate and up projections of an expert share the gate_up tensor)
	static const std::regex fused( R"(^(.*\.mlp\.experts)\.\d+\.(gate_proj|up_proj|down_proj)$)" );
	std::smatch m;
	if ( std::regex_match( base, m, fused ) && g_stacked.count( m[1].str() ) )
		return m[1].str() + ( m[2].str() == "down_proj" ? ".down_proj" : ".gate_up_proj" );
	return base;
}

// Without a template: the output is the original's directory with every quantized tensor's .weight (and .scale) replaced by its partial's
// trellis, scales and companions plus the codebook flag; a shard without a quantized tensor is linked, the subdirectories too
bool assemble_src( const Args& a, const std::vector<q::PlanTensor>& plan, int& kept ) {
	g_stacked.clear();
	{
		std::ifstream f( a.src + "/model.safetensors.index.json" );
		const auto j = nlohmann::json::parse( f, nullptr, false );
		if ( !j.is_discarded() && j.contains( "weight_map" ) )
			for ( const auto& kv : j["weight_map"].items() ) {
				const std::string& n = kv.key();
				if ( ends_with( n, ".mlp.experts.gate_up_proj" ) ) g_stacked.insert( n.substr( 0, n.size() - 13 ) );
			}
	}
	std::map<std::string, std::vector<const q::PlanTensor*>> by_owner;
	for ( const auto& t : plan ) by_owner[src_owner( t.base )].push_back( &t );
	std::set<std::string> done_owner;   // every planned base of it has a partial
	kept = 0;
	double bits = 0.0, elems = 0.0;
	for ( const auto& kv : by_owner ) {
		bool all = true;
		for ( const auto* t : kv.second ) all = all && exists( partial_path( a, t->base ) );
		if ( all ) {
			done_owner.insert( kv.first );
			for ( const auto* t : kv.second ) {
				bits += static_cast<double>( t->k ) * t->n * engine::modules::trellis_k2( t->code ) / 2.0;
				elems += static_cast<double>( t->k ) * t->n;
			}
		}
		else kept += static_cast<int>( kv.second.size() );
	}
	std::vector<std::string> files;
	if ( DIR* d = opendir( a.src.c_str() ) ) {
		while ( dirent* de = readdir( d ) ) if ( de->d_name[0] != '.' ) files.push_back( de->d_name );
		closedir( d );
	}
	std::sort( files.begin(), files.end() );
	const char* const flag = a.codebook == 2 ? ".mul1" : a.codebook == 1 ? ".mcg" : nullptr;
	const uint32_t flag_val = a.codebook == 2 ? 0x83DCD12Du : 0xCBAC1FEDu;
	nlohmann::json wm = nlohmann::json::object();
	for ( const auto& fn : files ) {
		const std::string from = a.src + "/" + fn, to = a.out + "/" + fn;
		struct stat st {};
		if ( stat( from.c_str(), &st ) != 0 ) continue;
		if ( S_ISDIR( st.st_mode ) ) {
			if ( !exists( to ) && symlink( from.c_str(), to.c_str() ) != 0 ) return false;
			continue;
		}
		if ( !ends_with( fn, ".safetensors" ) ) {
			if ( fn == "model.safetensors.index.json" || fn == "quantization_config.json" ) continue;
			if ( !copy_file( from, to ) ) return false;
			continue;
		}
		q::StFile sf;
		if ( !sf.open( from ) ) return false;
		auto owner_of = [&]( const std::string& name ) {
			if ( done_owner.count( name ) ) return name;   // a stacked expert tensor whose experts are all quantized
			const size_t dot = name.rfind( '.' );
			const std::string base = name.substr( 0, dot ), suf = name.substr( dot + 1 );
			return ( suf == "weight" || suf == "scale" || suf == "weight_scale_inv" || suf == "weight_scale" ) && done_owner.count( base ) ? base : std::string();
		};
		bool any = false;
		size_t untouched = 0;
		for ( const auto& name : sf.names() ) {
			any = any || !owner_of( name ).empty();
			if ( owner_of( name ).empty() ) untouched += sf.find( name )->bytes;
		}
		// a shard that is mostly something else (DeepSeek's Engram tables beside engram.wkv) stays linked, its quantized tensors go to a companion
		// file the index lists for them (the loader takes a trellis over the original weight it still holds)
		const bool split = any && untouched >= ( size_t( 16 ) << 30 );
		if ( !any || split ) {
			// nothing quantized in it (the Engram tables' shards): linked as it is
			if ( !exists( to ) && symlink( from.c_str(), to.c_str() ) != 0 ) return false;
			for ( const auto& name : sf.names() ) wm[name] = fn;
			if ( !split ) continue;
		}
		const std::string out_fn = split ? fn.substr( 0, fn.size() - 12 ) + ".exl3.safetensors" : fn, out_to = a.out + "/" + out_fn;
		if ( exists( out_to ) && !a.redo ) {
			q::StFile of;
			if ( of.open( out_to ) ) {
				for ( const auto& name : of.names() ) wm[name] = out_fn;
				continue;
			}
		}
		std::vector<std::unique_ptr<q::StFile>> parts;
		std::vector<q::StOut> outs;
		std::set<std::string> emitted;
		for ( const auto& name : sf.names() ) {
			const std::string owner = owner_of( name );
			if ( owner.empty() ) {
				if ( split ) continue;
				const q::StEntry* e = sf.find( name );
				q::StOut o;
				o.name = name;
				o.dtype = e->dtype;
				o.shape = e->shape;
				o.view = e->data;
				o.view_bytes = e->bytes;
				outs.push_back( std::move( o ) );
				continue;
			}
			if ( !emitted.insert( owner ).second ) continue;
			for ( const auto* t : by_owner[owner] ) {
				parts.push_back( std::make_unique<q::StFile>() );
				if ( !parts.back()->open( partial_path( a, t->base ) ) ) return false;
				for ( const char* c : { ".trellis", ".suh", ".svh", ".tstart", ".tgain" } ) {
					const q::StEntry* pe = parts.back()->find( t->base + c );
					if ( !pe ) continue;
					q::StOut o;
					o.name = t->base + c;
					o.dtype = pe->dtype;
					o.shape = pe->shape;
					o.view = pe->data;
					o.view_bytes = pe->bytes;
					outs.push_back( std::move( o ) );
				}
				if ( flag ) {
					q::StOut o;
					o.name = t->base + flag;
					o.dtype = "I32";
					o.owned.resize( 4 );
					std::memcpy( o.owned.data(), &flag_val, 4 );
					outs.push_back( std::move( o ) );
				}
			}
		}
		if ( !q::st_write( out_to, outs, sf.metadata() ) ) return false;
		for ( const auto& o : outs ) wm[o.name] = out_fn;
		LOG_INFO( "[volta_quantize] wrote %s", out_fn.c_str() );
	}
	nlohmann::json idx;
	idx["metadata"] = nlohmann::json::object();
	idx["weight_map"] = wm;
	std::ofstream( a.out + "/model.safetensors.index.json" ) << idx.dump( 2 ) << "\n";
	nlohmann::json qc = { { "quant_method", "exl3" }, { "bits", elems > 0.0 ? std::round( bits / elems * 100.0 ) / 100.0 : 0.0 },
		{ "codebook", a.codebook == 2 ? "mul1" : a.codebook == 1 ? "mcg" : "3inst" } };
	if ( a.volta ) qc["tile_layout"] = "volta";
	std::ofstream( a.out + "/quantization_config.json" ) << qc.dump( 4 ) << "\n";
	return true;
}

} // namespace

int main( int argc, char** argv ) {
	// A run takes hours and is usually redirected to a file: one progress line at a time
	std::setvbuf( stdout, nullptr, _IOLBF, 0 );
	Args a;
	if ( !parse( argc, argv, a ) ) return 2;
	const bool from_src = a.tmpl.empty();   // no template: the tensors the model's loader reads as EXL3, widths from --widths / --bits
	q::Model model;
	if ( !model.read( from_src ? a.src : a.tmpl ) ) return 1;
	q::StRepo tmpl;
	if ( !from_src && !tmpl.open( a.tmpl ) ) return 1;
	q::SourceWeights src;
	if ( !src.open( a.src ) ) return 1;
	src.set_slice_groups( model.o_groups );
	const auto qtext = !from_src && exists( a.tmpl + "/quantization_config.json" ) ? read_text( a.tmpl + "/quantization_config.json" ) : std::string();
	const auto qcfg = nlohmann::json::parse( qtext.empty() ? std::string( "{}" ) : qtext, nullptr, false );
	Exl3QuantOptions opts;
	opts.volta = a.volta;
	opts.sigma_reg = a.sigma_reg;
	opts.scaled_hessian = a.scaled;
	opts.ldl_metric = a.ldl_metric;
	opts.open_trellis = a.open_trellis;
	opts.tile_gain = a.tile_gain;
	opts.scale_search = a.scale_search;
	const std::string os = qcfg.is_discarded() ? "auto" : qcfg.value( "out_scales", "auto" );
	opts.out_scales = os == "always" ? 1 : os == "never" ? 0 : -1;
	// Tile orders: a stock output from a Volta template cannot mark what stays in the Volta order, and --only with an order other than the template's
	// would keep most of the model in the other one
	const bool tmpl_volta = !qcfg.is_discarded() && qcfg.value( "tile_layout", "" ) == "volta";
	std::vector<std::string> tmpl_stock;
	if ( tmpl_volta && qcfg.contains( "tile_layout_stock" ) ) {
		for ( const auto& v : qcfg["tile_layout_stock"] ) if ( v.is_string() ) tmpl_stock.push_back( v.get<std::string>() );
	}
	if ( tmpl_volta && !a.volta ) {
		LOG_ERROR( "[volta_quantize] the template is in the Volta tile order: --order stock cannot mark the tensors that stay as the template has them" );
		return 2;
	}
	if ( !from_src && !a.only.empty() && a.volta != tmpl_volta ) {
		LOG_ERROR( "[volta_quantize] --only with a tile order other than the template's would leave the rest of the model in the other order: use --order %s",
			tmpl_volta ? "volta" : "stock" );
		return 2;
	}
	std::vector<std::string> stock_kept;

	// The plan: every template tensor with a trellis, its source and its Hessian
	Shared sh;
	sh.a = &a;
	sh.model = &model;
	std::map<std::string, int> counts;
	if ( from_src ) {
		const std::vector<std::string> cand = src_candidates( model, src );
		if ( cand.empty() ) {
			LOG_ERROR( "[volta_quantize] %s: no template-free plan for this architecture (--template)", model.type.c_str() );
			return 2;
		}
		for ( const auto& base : cand ) {
			q::PlanTensor t;
			t.base = base;
			bool skipped = !a.only.empty();
			for ( const auto& s : a.only ) skipped = skipped && t.base.find( s ) == std::string::npos;
			for ( const auto& s : a.skip ) skipped = skipped || t.base.find( s ) != std::string::npos;
			int code = a.code;
			for ( const auto& w : a.widths ) {
				if ( std::regex_search( t.base, w.first ) ) {
					code = w.second;
					break;
				}
			}
			int so = 0, si = 0;
			if ( skipped || code == 0 || !src.shape( t.base, &so, &si ) ) {
				counts["kept as the original has it"]++;
				continue;
			}
			if ( so % 128 != 0 || si % 128 != 0 ) {
				LOG_WARN( "[volta_quantize] %s: %d x %d is not in 128-wide tiles: kept as the original has it", t.base.c_str(), so, si );
				counts["kept as the original has it"]++;
				continue;
			}
			t.cb = a.codebook;
			if ( code > engine::modules::TRELLIS_HALF_CODE && t.cb != 2 ) {
				LOG_ERROR( "[volta_quantize] %s: a half-integer width needs the mul1 codebook", t.base.c_str() );
				return 2;
			}
			t.code = code;
			t.k = si;
			t.n = so;
			q::hessian_sources( model, a.hess, a.ranks, t );
			if ( t.down_layer >= 0 && a.route.empty() ) t.down_layer = t.down_expert = -1;
			counts[t.down_layer >= 0 ? "quantize, Hessian of its own activation (route dump)" : t.hess.empty() ? "quantize without a Hessian"
																												  : "quantize with a captured Hessian"]++;
			sh.plan.push_back( std::move( t ) );
		}
	}
	for ( const auto& kv : tmpl.weight_map() ) {
		if ( from_src ) break;
		if ( !ends_with( kv.first, ".trellis" ) ) continue;
		q::PlanTensor t;
		t.base = kv.first.substr( 0, kv.first.size() - 8 );
		if ( t.base.find( "ngram_embedding" ) != std::string::npos ) continue;
		bool skipped = !a.only.empty() || a.only_widths;
		for ( const auto& s : a.only ) skipped = skipped && t.base.find( s ) == std::string::npos;
		if ( a.only_widths )
			for ( const auto& w : a.widths ) skipped = skipped && !std::regex_search( t.base, w.first );
		for ( const auto& s : a.skip ) skipped = skipped || t.base.find( s ) != std::string::npos;
		// A Volta template's stock-order exceptions stay as they are (a requantization would be in the Volta order)
		for ( const auto& s : tmpl_stock ) skipped = skipped || t.base.find( s ) != std::string::npos;
		if ( skipped ) {
			counts["kept from the template (--only / --skip)"]++;
			continue;
		}
		const q::StEntry* e = tmpl.find( kv.first );
		if ( !e || e->shape.size() != 3 ) continue;
		t.code = engine::modules::trellis_code_from_u16( static_cast<int>( e->shape[2] ) );
		t.cb = tmpl.has( t.base + ".mul1" ) ? 2 : tmpl.has( t.base + ".mcg" ) ? 1 : 0;
		int code = a.code;
		for ( const auto& w : a.widths ) {
			if ( std::regex_search( t.base, w.first ) ) {
				code = w.second;
				break;
			}
		}
		if ( code ) {
			if ( code > engine::modules::TRELLIS_HALF_CODE && t.cb != 2 ) {
				LOG_ERROR( "[volta_quantize] %s: a half-integer width needs the mul1 codebook", t.base.c_str() );
				return 2;
			}
			t.code = code;
		}
		t.k = static_cast<int>( e->shape[0] ) * 16;
		t.n = static_cast<int>( e->shape[1] ) * 16;
		int so = 0, si = 0;
		if ( !src.shape( t.base, &so, &si ) ) {
			counts["kept from the template (no such tensor in the original)"]++;
			stock_kept.push_back( t.base );
			continue;
		}
		if ( so != t.n || si != t.k ) {
			LOG_WARN( "[volta_quantize] %s: %d x %d in the original, %d x %d in the template: kept from the template", t.base.c_str(), so, si, t.n,
				t.k );
			counts["kept from the template (shape differs)"]++;
			stock_kept.push_back( t.base );
			continue;
		}
		q::hessian_sources( model, a.hess, a.ranks, t );
		if ( t.down_layer >= 0 && a.route.empty() ) t.down_layer = t.down_expert = -1;
		counts[t.down_layer >= 0 ? "quantize, Hessian of its own activation (route dump)" : t.hess.empty() ? "quantize without a Hessian"
																												  : "quantize with a captured Hessian"]++;
		sh.plan.push_back( std::move( t ) );
	}
	std::sort( sh.plan.begin(), sh.plan.end(), []( const q::PlanTensor& x, const q::PlanTensor& y ) {
		return x.layer != y.layer ? x.layer < y.layer : x.base < y.base;
	} );
	for ( const auto& kv : counts ) LOG_INFO( "[volta_quantize] %7d  %s", kv.second, kv.first.c_str() );
	if ( a.plan ) return 0;

	if ( !a.route.empty() && !sh.route.open( a.route, model.hidden ) ) return 1;
	if ( a.aff_eps > 0.0f && ( a.route.empty() || !sh.route.has_weights() ) ) {
		LOG_ERROR( "[volta_quantize] --affinity-eps needs a route dump with its routing weights (<route dump>.w)" );
		return 2;
	}
	mkdir( a.out.c_str(), 0755 );
	mkdir( ( a.out + "/.partial" ).c_str(), 0755 );

	// Work items: tensors still to do, grouped by input (Hessian files, rate, codebook), in chunks of the memory budget (the group quantizer
	// holds about five fp32 copies of the columns it works on); a layer's expert down projections in chunks of 32
	std::map<std::string, Item> by_key;
	std::vector<std::string> key_order;
	for ( int i = 0; i < static_cast<int>( sh.plan.size() ); ++i ) {
		const auto& t = sh.plan[i];
		if ( !a.redo && exists( partial_path( a, t.base ) ) ) continue;
		std::string files;
		for ( const auto& h : t.hess ) files += h + ";";
		const bool aff = a.aff_eps > 0.0f && t.gate_up_expert >= 0 && !files.empty();
		const std::string rate = std::to_string( t.code ) + ":" + std::to_string( t.cb );
		const std::string key = t.down_layer >= 0 ? "down:" + std::to_string( t.down_layer ) + ":" + rate
			: aff                 ? "aff:" + files + rate
			: files.empty()       ? "none:" + t.base
								  : files + rate;
		if ( !by_key.count( key ) ) {
			key_order.push_back( key );
			Item it;
			it.expert_down = t.down_layer >= 0;
			it.expert_gate_up = aff;
			it.layer = t.down_layer >= 0 ? t.down_layer : t.layer;
			it.key = files;
			by_key[key] = it;
		}
		by_key[key].tensors.push_back( i );
	}
	for ( const auto& key : key_order ) {
		const Item& g = by_key[key];
		Item cur = g;
		cur.tensors.clear();
		size_t bytes = 0;
		for ( int ti : g.tensors ) {
			const auto& t = sh.plan[ti];
			// about five fp32 copies of its columns, and with scaled Hessians its own k x k factor
			const size_t tb = static_cast<size_t>( t.k ) * t.n * 4 * 5 + ( a.scaled ? static_cast<size_t>( t.k ) * t.k * 4 : 0 );
			// (affinity gate / up: 32 experts' pairs, which the plan's name order keeps together)
			const bool full = g.expert_down ? cur.tensors.size() >= 32 : g.expert_gate_up ? cur.tensors.size() >= 64
															: ( !cur.tensors.empty() && bytes + tb > a.budget );
			if ( full ) {
				sh.items.push_back( cur );
				cur.tensors.clear();
				cur.tiles = 0;
				bytes = 0;
			}
			cur.tensors.push_back( ti );
			cur.tiles += static_cast<int64_t>( t.k / 16 ) * ( t.n / 16 );
			bytes += tb;
		}
		if ( !cur.tensors.empty() ) sh.items.push_back( cur );
	}
	for ( const auto& it : sh.items ) sh.tiles_total += it.tiles;
	LOG_INFO( "[volta_quantize] %zu work items, %lld tiles, on %zu device(s)", sh.items.size(), static_cast<long long>( sh.tiles_total ),
		a.devices.size() );

	sh.t0 = std::chrono::steady_clock::now();
	std::vector<std::thread> threads;
	for ( int w = 0; w < a.workers; ++w )
		for ( int d : a.devices ) threads.emplace_back( worker, std::ref( sh ), d, opts );
	for ( auto& t : threads ) t.join();
	{
		// the devices' seconds per phase (each device's sum; the stream synchronized at every boundary)
		double total = 0.0;
		for ( const auto& p : sh.phases ) total += p.second;
		std::string rep;
		char line[160];
		for ( const auto& p : sh.phases ) {
			std::snprintf( line, sizeof( line ), "\n  %-36s %9.1f s  %5.1f%%", p.first.c_str(), p.second, total > 0 ? 100.0 * p.second / total : 0.0 );
			rep += line;
		}
		LOG_INFO( "[volta_quantize] device seconds by phase, over %zu device(s):%s", a.devices.size(), rep.c_str() );
	}
	if ( sh.failures ) {
		LOG_ERROR( "[volta_quantize] %d work items failed: the shards are not written (a rerun continues with what is missing)", sh.failures.load() );
		return 1;
	}
	if ( !a.assemble ) {
		LOG_INFO( "[volta_quantize] quantized into %s/.partial (%.1f min), shards not written (--no-assemble)", a.out.c_str(),
			std::chrono::duration<double>( std::chrono::steady_clock::now() - sh.t0 ).count() / 60.0 );
		return 0;
	}
	int kept = 0;
	if ( from_src ? !assemble_src( a, sh.plan, kept ) : !assemble( a, sh.plan, a.volta && !tmpl_volta ? stock_kept : std::vector<std::string>(), kept ) ) {
		LOG_ERROR( "[volta_quantize] writing the output failed" );
		return 1;
	}
	if ( kept ) LOG_WARN( "[volta_quantize] %d planned tensors had no result and kept the %s version", kept, from_src ? "original's" : "template's" );
	LOG_INFO( "[volta_quantize] done: %s (%.1f min)", a.out.c_str(),
		std::chrono::duration<double>( std::chrono::steady_clock::now() - sh.t0 ).count() / 60.0 );
	return 0;
}
