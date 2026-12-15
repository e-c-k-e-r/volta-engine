#include "engine/models/deepseek_v41.h"
#include "engine/modules/loop.h"
#include "engine/models/config_check.h"
#include "engine/core/log.h"
#include "engine/core/platform.h"
#include "engine/runtime/options.h"
#include "engine/backend/runtime.h"
#include "engine/backend/numeric.h"
#include "engine/loader/safetensors.h"
#include "engine/modules/norm.h"
#include "engine/modules/mhc.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/embedding.h"
#include "engine/modules/dsv4.h"
#include "engine/modules/gguf.h"
#include "engine/modules/fp4_moe.h"
#include "engine/modules/hessian.h"
#include "engine/modules/trellis_bits.h"
#include "engine/spec/dflash.h"
#include "engine/spec/tap_ring.h"
#if ENGINE_BACKEND_CUDA
#include "trellis_context.h"
#endif
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <chrono>
#include <condition_variable>
#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace engine::models {

using engine::modules::DSV4;
using engine::modules::DSPool;

namespace {

pod::TensorView g_embed_table;   // host BF16 [vocab, hidden], shared by the ranks

// Engram rows of a prefill window, read ahead by rank 0 and used by every rank: the raw FP8 rows [window row][layer][head x n-gram][dim] for the
// table indices idx (same layout). The scale tables (8 bytes a row) are held in memory, once for all ranks
struct EngramStage {
	int slot = -1, from = 0, rows = 0;
	uint64_t key = 0;                    // stage_key of idx: a later prompt that starts at the same slot and position has other rows
	bool ready = false;
	std::vector<int64_t> idx;
	std::vector<uint8_t> raw;
};
std::mutex g_stage_mu;
std::condition_variable g_stage_cv;
std::vector<std::shared_ptr<EngramStage>> g_stages;
std::once_flag g_scale_once[2];
std::vector<uint8_t> g_scale_mem[2];

// FNV-1a over table-row ids, continued from `h` (a window folds its chunks in order)
uint64_t stage_key( const int64_t* idx, size_t n, uint64_t h = 1469598103934665603ull ) {
	for ( size_t i = 0; i < n; ++i ) {
		uint64_t v = static_cast<uint64_t>( idx[i] );
		for ( int b = 0; b < 8; ++b, v >>= 8 ) h = ( h ^ ( v & 0xff ) ) * 1099511628211ull;
	}
	return h;
}

// A found stage becomes the most recent one: the stages its caller adds next (the hint's) evict older ones, never the one its window then waits on
// (a prompt prefilled again finds its first window's stage from before, and four stages later it was gone: the wait never ended)
std::shared_ptr<EngramStage> stage_find( int slot, int from, uint64_t key ) {
	std::lock_guard<std::mutex> lk( g_stage_mu );
	for ( size_t i = 0; i < g_stages.size(); ++i ) {
		if ( g_stages[i]->slot != slot || g_stages[i]->from != from || g_stages[i]->key != key ) continue;
		std::shared_ptr<EngramStage> s = g_stages[i];
		g_stages.erase( g_stages.begin() + static_cast<std::ptrdiff_t>( i ) );
		g_stages.push_back( s );
		return s;
	}
	return nullptr;
}

void stage_add( const std::shared_ptr<EngramStage>& s ) {
	std::lock_guard<std::mutex> lk( g_stage_mu );
	if ( g_stages.size() >= 4 ) g_stages.erase( g_stages.begin() );
	g_stages.push_back( s );
}

std::shared_ptr<EngramStage> stage_wait( int slot, int from, uint64_t key ) {
	std::unique_lock<std::mutex> lk( g_stage_mu );
	std::shared_ptr<EngramStage> found;
	const bool ok = g_stage_cv.wait_for( lk, std::chrono::seconds( 600 ), [&]() {
		for ( auto& s : g_stages ) if ( s->slot == slot && s->from == from && s->key == key && s->ready ) { found = s; return true; }
		return false;
	} );
	ENGINE_ASSERT( ok, "DeepseekV41Pipeline: the Engram rows of a prefill window were never read" );
	return found;
}

// The cores the Engram read threads may use: the process's own (the main thread's mask) without those of the rank workers, which the pool pins one to a
// core (a thread inherits its creator's mask, so the read threads of rank 0 would all share its core), and without the scheduler thread's core 4
cpu_set_t engram_io_cpus( int ranks ) {
	cpu_set_t all, io;
	CPU_ZERO( &all );
	if ( sched_getaffinity( getpid(), sizeof all, &all ) != 0 ) { CPU_ZERO( &io ); return io; }
	io = all;
	for ( int c = 0; c < CPU_SETSIZE; ++c ) if ( c < ranks || c == 4 ) CPU_CLR( c, &io );
	return CPU_COUNT( &io ) > 0 ? io : all;
}

// Reads the stage's rows with a pool of threads (the drive wants a queue depth of 64 or more; one faulting thread gets 7K reads a second, 128 get 200K)
void fetch_stage( const std::shared_ptr<EngramStage>& s, const int* fd, const size_t* toff, int layers, int per, int dim ) {
	const size_t total = s->idx.size();
	s->raw.resize( total * dim );
	std::atomic<size_t> next{ 0 };
	std::vector<std::thread> ts;
	for ( int t = 0; t < 96; ++t ) {
		ts.emplace_back( [&]() {
			for ( ;; ) {
				const size_t k0 = next.fetch_add( 256 );
				if ( k0 >= total ) break;
				const size_t k1 = std::min( total, k0 + 256 );
				for ( size_t k = k0; k < k1; ++k ) {
					const int e = static_cast<int>( ( k / per ) % layers );
					const ssize_t got = pread( fd[e], s->raw.data() + k * dim, dim, static_cast<off_t>( toff[e] + static_cast<size_t>( s->idx[k] ) * dim ) );
					ENGINE_ASSERT( got == dim, "DeepseekV41Pipeline: short read of an Engram table row" );
				}
			}
		} );
	}
	for ( auto& t : ts ) t.join();
	{
		std::lock_guard<std::mutex> lk( g_stage_mu );
		s->ready = true;
	}
	g_stage_cv.notify_all();
}

float bf16_to_float( uint16_t b ) {
	const uint32_t u = static_cast<uint32_t>( b ) << 16;
	float f;
	std::memcpy( &f, &u, 4 );
	return f;
}

// Element i of a BF16, FP16 or FP32 tensor as a float
float elem_to_float( pod::DType dtype, const void* src, size_t i ) {
	return dtype == pod::DType::BF16 ? bf16_to_float( static_cast<const uint16_t*>( src )[i] )
		: dtype == pod::DType::FP16 ? backend::to_float( static_cast<const backend::half_t*>( src )[i] )
		: static_cast<const float*>( src )[i];
}

float e4m3_to_float( uint8_t b ) {
	const int s = b >> 7, e = ( b >> 3 ) & 15, m = b & 7;
	float v;
	if ( e == 15 && m == 7 ) v = NAN;
	else if ( e == 0 ) v = std::ldexp( static_cast<float>( m ), -9 );
	else v = std::ldexp( 1.0f + m / 8.0f, e - 7 );
	return s ? -v : v;
}

// The rotary frequencies of one table (YaRN-corrected when original_len > 0): ROPE / 2 float2 with the frequency in x; the kernels form the (cos, sin) of
// position * frequency where they use it (DSV4's RopeRow), so no table of max_seq positions is kept
std::vector<float> rope_table( int max_pos, float theta, int original_len, float factor, float beta_fast, float beta_slow ) {
	( void ) max_pos;
	const int dim = DSV4::ROPE, half = dim / 2;
	std::vector<float> freqs( half );
	for ( int i = 0; i < half; ++i ) freqs[i] = 1.0f / std::pow( theta, static_cast<float>( 2 * i ) / dim );
	if ( original_len > 0 ) {
		auto corr = [&]( float rot ) { return dim * std::log( original_len / ( rot * 2.0 * M_PI ) ) / ( 2.0 * std::log( theta ) ); };
		const double low = std::max( std::floor( corr( beta_fast ) ), 0.0 ), high = std::min( std::ceil( corr( beta_slow ) ), static_cast<double>( dim - 1 ) );
		for ( int i = 0; i < half; ++i ) {
			const double ramp = std::clamp( ( i - low ) / std::max( high - low, 1e-3 ), 0.0, 1.0 );
			const float smooth = static_cast<float>( 1.0 - ramp );
			freqs[i] = freqs[i] / factor * ( 1.0f - smooth ) + freqs[i] * smooth;
		}
	}
	std::vector<float> t( static_cast<size_t>( half ) * 2, 0.0f );
	for ( int i = 0; i < half; ++i ) t[static_cast<size_t>( i ) * 2] = freqs[i];
	return t;
}

// The most chunks prefill_window -1 takes: with every expert resident a wider window prefills no faster (the routed experts already run over
// enough rows at 4 chunks)
constexpr int kAutoWindow = 4;

template <typename T> T* dev_alloc( pod::MemoryArena& arena, size_t n, bool zero = true ) {
	T* p = static_cast<T*>( engine::core::arena_alloc( arena, n * sizeof( T ), 256 ) );
	ENGINE_ASSERT( p != nullptr, "DeepseekV41Pipeline: arena exhausted" );
	if ( zero ) backend::memset_sync( p, 0, n * sizeof( T ) );
	return p;
}

pod::TensorView dev_tensor( pod::MemoryArena& arena, pod::DType dt, int rows, int cols ) {
	int shape[2] = { rows, cols };
	pod::TensorView t = engine::core::arena_alloc_tensor( arena, dt, shape, 2 );
	ENGINE_ASSERT( t.data != nullptr, "DeepseekV41Pipeline: arena exhausted" );
	return t;
}

pod::TensorView view( const pod::TensorView& base, size_t elem_offset, int rows, int cols ) {
	const size_t es = base.dtype == pod::DType::FP32 ? 4 : 2;
	return pod::make_tensor_2d( static_cast<char*>( base.data ) + elem_offset * es, base.dtype, rows, cols );
}

void scale_device_half( backend::half_t* p, size_t n, float f, backend::stream_t stream ) {
	std::vector<backend::half_t> h( n );
	backend::stream_sync( stream );
	backend::memcpy_sync( h.data(), p, n * sizeof( backend::half_t ), backend::Copy::D2H );
	for ( auto& v : h ) v = backend::from_float_half( backend::to_float( v ) * f );
	backend::memcpy_sync( p, h.data(), n * sizeof( backend::half_t ), backend::Copy::H2D );
}

#if defined(__x86_64__)
// One Engram table row (FP8 E4M3 with a power-of-two scale per block) to halves, 8 values at a time: the same products and roundings as the scalar loop
__attribute__(( target( "avx2,f16c" ) )) void dequant_row_avx2( const uint8_t* w, const uint8_t* sc, int nb, int block, const float* lut, uint16_t* out ) {
	for ( int b = 0; b < nb; ++b ) {
		float f;
		if ( sc[b] ) { const uint32_t bits = static_cast<uint32_t>( sc[b] ) << 23; std::memcpy( &f, &bits, 4 ); }
		else f = std::ldexp( 1.0f, -127 );
		const __m256 vf = _mm256_set1_ps( f );
		for ( int d = b * block; d < ( b + 1 ) * block; d += 8 ) {
			const __m256i ix = _mm256_cvtepu8_epi32( _mm_loadl_epi64( reinterpret_cast<const __m128i*>( w + d ) ) );
			const __m256 v = _mm256_mul_ps( _mm256_i32gather_ps( lut, ix, 4 ), vf );
			_mm_storeu_si128( reinterpret_cast<__m128i*>( out + d ), _mm256_cvtps_ph( v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC ) );
		}
	}
}
const bool g_avx2 = __builtin_cpu_supports( "avx2" ) && __builtin_cpu_supports( "f16c" );
#endif

// A [N, K] tensor (BF16 / FP16 / F32) as FP16 on the device, or FP8 E4M3 with [N/32, K/32] E8M0 block scales dequantized to FP16.
// An FP8 or FP16 window [row0, row0 + rows) x [col0, col0 + cols) of it (a rank's share of a projection, or one of wo_a's groups) times `scale`
// can be taken instead of the whole tensor. A projection an exllamav3 conversion quantized (a .trellis group) loads as that, whole
pod::LinearWeight load_dense( engine::loader::SafeTensorsRepo& repo, const std::string& base, pod::MemoryArena& arena, backend::stream_t stream,
	int row0 = 0, int rows = -1, int col0 = 0, int cols = -1, float scale = 1.0f ) {
	int shard = -1;
	const auto* meta = repo.find( ( base + ".weight" ).c_str(), &shard );
	if ( meta == nullptr && repo.find( ( base + ".trellis" ).c_str() ) ) {
		ENGINE_ASSERT( row0 == 0 && rows < 0 && col0 == 0 && cols < 0 && scale == 1.0f, "load_dense: windows are for FP8 tensors" );
		return repo.load_linear( base.c_str(), arena, 4, stream );
	}
	if ( meta == nullptr || meta->ndim != 2 ) return {};
	if ( meta->dtype == pod::DType::GGUF ) {
		ENGINE_ASSERT( row0 == 0 && rows < 0 && col0 == 0 && cols < 0 && scale == 1.0f, "load_dense: windows are for FP8 tensors" );
		return repo.load_linear( base.c_str(), arena, 4, stream );   // a GGUF conversion's block weight
	}
	const int n_all = meta->shape[0], k_all = meta->shape[1];
	const int n = rows < 0 ? n_all : rows, k = cols < 0 ? k_all : cols;
	const uint8_t* src = static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta ) );
	std::vector<backend::half_t> h( static_cast<size_t>( n ) * k );
	const auto* smeta = repo.find( ( base + ".scale" ).c_str(), &shard );
	if ( smeta != nullptr ) {
		const uint8_t* sc = static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), smeta ) );
		const int sk = smeta->shape[1];
		ENGINE_ASSERT( meta->size_bytes == static_cast<size_t>( n_all ) * k_all && smeta->shape[0] == ( n_all + 31 ) / 32 && sk == ( k_all + 31 ) / 32, "load_dense: FP8 block layout" );
		ENGINE_ASSERT( row0 >= 0 && col0 >= 0 && row0 + n <= n_all && col0 + k <= k_all, "load_dense: FP8 window" );
		float lut[256];
		for ( int i = 0; i < 256; ++i ) lut[i] = e4m3_to_float( static_cast<uint8_t>( i ) );
		for ( int r = 0; r < n; ++r ) {
			const uint8_t* srow = src + static_cast<size_t>( row0 + r ) * k_all + col0;
			const uint8_t* srows = sc + static_cast<size_t>( ( row0 + r ) / 32 ) * sk;
			backend::half_t* drow = h.data() + static_cast<size_t>( r ) * k;
			int c = 0;
			while ( c < k ) {
				const int blk = ( col0 + c ) / 32;
				const int end = std::min( k, blk * 32 + 32 - col0 );
				const float s = std::ldexp( scale, static_cast<int>( srows[blk] ) - 127 );
				for ( ; c < end; ++c ) drow[c] = backend::from_float_half( lut[srow[c]] * s );
			}
		}
	}
	else if ( meta->dtype == pod::DType::FP16 ) {
		ENGINE_ASSERT( scale == 1.0f && row0 >= 0 && col0 >= 0 && row0 + n <= n_all && col0 + k <= k_all, "load_dense: FP16 window" );
		const backend::half_t* f = reinterpret_cast<const backend::half_t*>( src );
		for ( int r = 0; r < n; ++r ) std::memcpy( h.data() + static_cast<size_t>( r ) * k, f + static_cast<size_t>( row0 + r ) * k_all + col0, static_cast<size_t>( k ) * sizeof( backend::half_t ) );
	}
	else if ( meta->dtype == pod::DType::BF16 ) {
		ENGINE_ASSERT( row0 >= 0 && col0 >= 0 && row0 + n <= n_all && col0 + k <= k_all, "load_dense: BF16 window" );
		const uint16_t* b = reinterpret_cast<const uint16_t*>( src );
		for ( int r = 0; r < n; ++r )
			for ( int c = 0; c < k; ++c ) h[static_cast<size_t>( r ) * k + c] = backend::from_float_half( bf16_to_float( b[static_cast<size_t>( row0 + r ) * k_all + col0 + c] ) * scale );
	}
	else {
		ENGINE_ASSERT( meta->dtype == pod::DType::FP32 && rows < 0 && cols < 0 && scale == 1.0f, "load_dense: unsupported dtype" );
		const float* f = reinterpret_cast<const float*>( src );
		for ( size_t i = 0; i < h.size(); ++i ) h[i] = backend::from_float_half( f[i] );
	}
	backend::half_t* d = dev_alloc<backend::half_t>( arena, h.size(), false );
	backend::memcpy_sync( d, h.data(), h.size() * sizeof( backend::half_t ), backend::Copy::H2D );
	(void) stream;
	return pod::LinearWeight::make_fp16( pod::make_tensor_2d( d, pod::DType::FP16, k, n ) );   // Linear takes k from shape[0], n from shape[1]
}

// An FP8 window [row0, row0 + rows) x [col0, col0 + cols) of an [N, K] block-scaled tensor kept as it is (FP8 bytes and E8M0 scales on the
// device), with 2^shift folded into the scales; the window is whole 32 x 32 blocks. Empty when the tensor is not FP8 or the window is not
pod::LinearWeight load_fp8_resident( engine::loader::SafeTensorsRepo& repo, const std::string& base, pod::MemoryArena& arena, int row0, int rows, int col0, int cols, int shift ) {
	int shard = -1;
	const auto* meta = repo.find( ( base + ".weight" ).c_str(), &shard );
	int sshard = -1;   // the scales may sit in another shard file than the weight
	const auto* smeta = repo.find( ( base + ".scale" ).c_str(), &sshard );
	if ( meta == nullptr || smeta == nullptr || meta->ndim != 2 || meta->size_bytes != static_cast<size_t>( meta->shape[0] ) * meta->shape[1] ) return {};
	const int n_all = meta->shape[0], k_all = meta->shape[1];
	if ( rows < 0 ) rows = n_all;
	if ( cols < 0 ) cols = k_all;
	if ( row0 % 32 || col0 % 32 || rows % 32 || cols % 32 || row0 + rows > n_all || col0 + cols > k_all || smeta->shape[0] != ( n_all + 31 ) / 32 || smeta->shape[1] != ( k_all + 31 ) / 32 ) return {};
	const uint8_t* src = static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta ) );
	const uint8_t* sc = static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo.get_shard( sshard ), smeta ) );
	std::vector<uint8_t> w( static_cast<size_t>( rows ) * cols ), s( static_cast<size_t>( rows / 32 ) * ( cols / 32 ) );
	for ( int r = 0; r < rows; ++r ) std::memcpy( w.data() + static_cast<size_t>( r ) * cols, src + static_cast<size_t>( row0 + r ) * k_all + col0, cols );
	const int sk = smeta->shape[1];
	for ( int r = 0; r < rows / 32; ++r )
		for ( int c = 0; c < cols / 32; ++c ) {
			const int e = static_cast<int>( sc[static_cast<size_t>( row0 / 32 + r ) * sk + col0 / 32 + c] ) + shift;
			s[static_cast<size_t>( r ) * ( cols / 32 ) + c] = static_cast<uint8_t>( std::min( std::max( e, 1 ), 254 ) );
		}
	uint8_t* dw = dev_alloc<uint8_t>( arena, w.size(), false );
	uint8_t* ds = dev_alloc<uint8_t>( arena, s.size(), false );
	backend::memcpy_sync( dw, w.data(), w.size(), backend::Copy::H2D );
	backend::memcpy_sync( ds, s.data(), s.size(), backend::Copy::H2D );
	return pod::LinearWeight::make_fp8( pod::make_tensor_2d( dw, pod::DType::UINT8, cols, rows ), pod::make_tensor_2d( ds, pod::DType::UINT8, rows / 32, cols / 32 ) );
}

// A projection through the weight's own format: the FP8 form (DSV4::linear_fp8, scratch for the dequantized weight above 16 rows) or Linear
void lin_fwd( const pod::TensorView& x, const pod::LinearWeight& w, pod::TensorView& out, backend::half_t* scratch, backend::stream_t stream ) {
	if ( w.type != pod::QuantType::FP8 ) engine::modules::Linear::forward( x, w, out, stream );
	else engine::modules::DSV4::linear_fp8( x.ptr<const backend::half_t>(), w.w0.ptr<const uint8_t>(), w.w1.ptr<const uint8_t>(), out.ptr<backend::half_t>(), x.shape[0], w.w0.shape[1], w.w0.shape[0], scratch, stream );
}

// 2 to 4 projections in one launch when they are EXL3 weights of one width, codebook and tile order at up to 16 rows (the GEMV over their
// columns together): of the same input x, or projection i of xs[i]
bool lin_trellis_multi( const pod::TensorView& x, int n, const pod::LinearWeight* const* w, pod::TensorView* const* out, backend::stream_t stream,
	const pod::TensorView* xs = nullptr ) {
	pod::TensorView tr[4], su[4], sv[4], in[4];
	for ( int i = 0; i < n; ++i ) {
		in[i] = xs != nullptr ? xs[i] : x;
		if ( w[i]->type != pod::QuantType::TRELLIS || w[i]->bits != w[0]->bits || w[i]->mcg != w[0]->mcg || w[i]->volta_tiles != w[0]->volta_tiles ) return false;
		tr[i] = w[i]->w0;
		su[i] = w[i]->w1;
		sv[i] = w[i]->w2;
	}
	return engine::modules::trellis_forward_multi( in, n, tr, su, sv, out, w[0]->bits, w[0]->mcg, !w[0]->mcg, stream, w[0]->volta_tiles );
}

// Two projections of the same input: one GGUF launch when both are GGUF weights of one block type and width (and untiled) at decode rows,
// one EXL3 launch as lin_trellis_multi
void lin_fwd2( const pod::TensorView& x, const pod::LinearWeight& wa, pod::TensorView& a, const pod::LinearWeight& wb, pod::TensorView& b, backend::half_t* scratch,
	backend::stream_t stream ) {
	{
		const pod::LinearWeight* w[2] = { &wa, &wb };
		pod::TensorView* o[2] = { &a, &b };
		if ( lin_trellis_multi( x, 2, w, o, stream ) ) return;
	}
	if ( wa.type == pod::QuantType::GGUF && wb.type == pod::QuantType::GGUF && wa.gguf_type == wb.gguf_type && wa.gguf_k == wb.gguf_k && wa.gguf_tile_heads == 0 &&
		wb.gguf_tile_heads == 0 && engine::modules::LinearGguf::forward2( x, wa.w0.data, wa.gguf_n, a, wb.w0.data, wb.gguf_n, b,
			static_cast<engine::modules::GgmlType>( wa.gguf_type ), wa.gguf_k, stream ) )
		return;
	lin_fwd( x, wa, a, scratch, stream );
	lin_fwd( x, wb, b, scratch, stream );
}

// A 1-D tensor (BF16 / F32) as FP16 or FP32 on the device, optionally elements [begin, begin + count)
pod::TensorView load_vec( engine::loader::SafeTensorsRepo& repo, const std::string& name, pod::MemoryArena& arena, pod::DType to, int begin = 0, int count = -1 ) {
	int shard = -1;
	const auto* meta = repo.find( name.c_str(), &shard );
	if ( meta == nullptr ) return {};
	size_t total = 1;
	for ( int i = 0; i < meta->ndim; ++i ) total *= static_cast<size_t>( meta->shape[i] );
	if ( count < 0 ) count = static_cast<int>( total ) - begin;
	const void* src = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta );
	std::vector<float> f( count );
	for ( int i = 0; i < count; ++i ) {
		const size_t j = static_cast<size_t>( begin ) + i;
		f[i] = elem_to_float( meta->dtype, src, j );
	}
	if ( to == pod::DType::FP32 ) {
		pod::TensorView t = dev_tensor( arena, pod::DType::FP32, 1, count );
		backend::memcpy_sync( t.data, f.data(), f.size() * sizeof( float ), backend::Copy::H2D );
		return t;
	}
	std::vector<backend::half_t> h( count );
	for ( int i = 0; i < count; ++i ) h[i] = backend::from_float_half( f[i] );
	pod::TensorView t = dev_tensor( arena, pod::DType::FP16, 1, count );
	backend::memcpy_sync( t.data, h.data(), h.size() * sizeof( backend::half_t ), backend::Copy::H2D );
	return t;
}

} // namespace

DeepseekV41Pipeline::DeepseekV41Pipeline() {
	config_.compress_ratios.assign( 40, 1 );
	config_.compress_ratios[0] = config_.compress_ratios[1] = 0;
	for ( int l = 2; l < 20; ++l ) config_.compress_ratios[l] = 2;
	config_.kv_sources = { 2, 8, 14, 20 };
	config_.index_sources = { 2, 8, 14, 20, 24, 28, 32, 36 };
	config_.engram_layers = { 1, 14 };
}

DeepseekV41Pipeline::~DeepseekV41Pipeline() {
	dfly_hessian_dump();
	if ( side_stream_ != nullptr ) {
		backend::set_device( rank_ );
		backend::stream_destroy( side_stream_ );
	}
	if ( dec_calls_ > 0 ) LOG_INFO( "[RANK %d] decode forwards (%ld): Engram lookups %.3f ms each, the rest up to the launch returning %.3f ms each (Engram phases per forward since the last window log: hashes + page requests %.3f, wait %.3f, gather + dequantize %.3f, upload %.3f)\n", rank_, dec_calls_, dec_eg_ms_ / dec_calls_, dec_launch_ms_ / dec_calls_, eg_.t_ms[0] / dec_calls_, eg_.t_ms[1] / dec_calls_, eg_.t_ms[2] / dec_calls_, eg_.t_ms[3] / dec_calls_ );
	if ( eg_.fetcher.joinable() ) eg_.fetcher.join();
	if ( hess_.on() ) hess_.dump( runtime::options().hessian_dir, rank_ );
	// route counts of this rank's experts since the start (checkpoint ids) to expert_heat_file.r<rank>, for the next run's placement
	const std::string& hf = runtime::options().expert_heat_file;
	if ( hf.empty() || !weights_loaded_ ) return;
	std::vector<uint32_t> tmp;
	int l = 0, e = 0;
	expert_heat( tmp, l, e, true );
	if ( FILE* f = std::fopen( ( hf + ".r" + std::to_string( rank_ ) ).c_str(), "wb" ) ) {
		const int32_t dims[2] = { config_.num_layers, config_.num_experts };
		std::fwrite( dims, sizeof( dims ), 1, f );
		std::fwrite( heat_total_.data(), sizeof( uint64_t ), heat_total_.size(), f );
		std::fclose( f );
	}
}

bool DeepseekV41Pipeline::expert_heat( std::vector<uint32_t>& out, int& layers, int& experts, bool reset ) {
	if ( !weights_loaded_ ) return false;
	backend::set_device( rank_ );
	backend::device_sync();
	layers = config_.num_layers;
	experts = expert_tp_ ? config_.num_experts : config_.num_experts / config_.tp_size;
	out.assign( static_cast<size_t>( layers ) * experts, 0 );
	for ( int l = 0; l < layers; ++l ) {
		size_t at = static_cast<size_t>( l ) * experts;
		for ( auto& g : layers_[l].groups ) {
			backend::memcpy_sync( out.data() + at, g.mw->heat, static_cast<size_t>( g.count ) * sizeof( uint32_t ), backend::Copy::D2H );
			if ( reset ) backend::memset_sync( g.mw->heat, 0, static_cast<size_t>( g.count ) * sizeof( uint32_t ) );
			at += g.count;
		}
		if ( reset ) {
			for ( int i = 0; i < experts && i < static_cast<int>( mine_[l].size() ); ++i ) {
				const size_t id = static_cast<size_t>( l ) * config_.num_experts + mine_[l][i];
				heat_total_[id] += out[static_cast<size_t>( l ) * experts + i];
				pending_[id] += out[static_cast<size_t>( l ) * experts + i];
			}
		}
	}
	return true;
}

// The checkpoint's config.json against the implemented layout (ConfigCheck), and the few values taken from it (the routing scale, the SwiGLU
// limit, the norm eps, the eos id)
bool DeepseekV41Pipeline::read_config( const char* model_dir, bool log ) {
	ConfigCheck k( model_dir, "deepseek_v41", log );
	auto ints = []( const std::vector<int>& v ) { return std::vector<int64_t>( v.begin(), v.end() ); };
	k.expect_int( "num_hidden_layers", config_.num_layers );
	k.expect_int( "hidden_size", config_.hidden_size );
	k.expect_int( "num_attention_heads", config_.num_heads );
	k.expect_int( "num_key_value_heads", 1 );
	k.expect_int( "head_dim", DSV4::HD );
	k.expect_int( "qk_rope_head_dim", DSV4::ROPE );
	k.expect_int( "q_lora_rank", config_.q_lora_rank );
	k.expect_int( "o_groups", config_.o_groups );
	k.expect_int( "o_lora_rank", config_.o_lora_rank );
	k.expect_int( "n_routed_experts", config_.num_experts );
	k.expect_int( "n_shared_experts", 1 );
	k.expect_int( "num_experts_per_tok", config_.top_k );
	k.expect_int( "moe_intermediate_size", config_.intermediate_size );
	k.expect_int( "vocab_size", config_.vocab_size );
	k.expect_int( "sliding_window", DSV4::WINDOW );
	k.expect_int( "index_n_heads", DSV4::IDX_HEADS );
	k.expect_int( "index_head_dim", DSV4::IDX_DIM );
	k.expect_int( "index_topk", DSV4::TOPK );
	k.expect_int( "hc_mult", 4 );
	k.expect_int( "hc_sinkhorn_iters", 20 );
	k.expect_ints( "compress_ratios", ints( config_.compress_ratios ), true );   // the MTP layers' entries follow
	k.expect_ints( "kv_source_layer_ids", ints( config_.kv_sources ) );
	k.expect_ints( "index_source_layer_ids", ints( config_.index_sources ) );
	k.expect_ints( "engram_layer_ids", ints( config_.engram_layers ) );
	k.expect_int( "candidate_source_layer_id", config_.candidate_source );
	k.expect_int( "candidate_topk_blocks", config_.candidate_blocks );
	k.expect_int( "candidate_block_size", config_.candidate_block );
	k.expect_int( "engram_n_heads", config_.engram_heads );
	k.expect_int( "engram_head_dim", config_.engram_head_dim );
	k.expect_int( "engram_max_ngram_size", config_.engram_ngram );
	k.expect_num( "rope_theta", config_.rope_theta );
	k.expect_num( "compress_rope_theta", config_.compress_rope_theta );
	k.expect_str( "rope_scaling.rope_type", "yarn" );
	k.expect_num( "rope_scaling.factor", config_.rope_factor );
	k.expect_int( "rope_scaling.original_max_position_embeddings", config_.rope_original_len );
	k.expect_num( "rope_scaling.beta_fast", config_.beta_fast );
	k.expect_num( "rope_scaling.beta_slow", config_.beta_slow );
	k.expect_str( "scoring_func", "sqrtsoftplus" );
	k.expect_str( "topk_method", "noaux_tc" );
	k.expect_bool( "norm_topk_prob", true );
	k.expect_str( "hidden_act", "silu" );
	k.expect_bool( "attention_bias", false );
	k.read_num( "routed_scaling_factor", &config_.route_scale );
	k.read_num( "swiglu_limit", &config_.swiglu_limit );
	k.read_num( "rms_norm_eps", &config_.norm_eps );
	k.read_int( "eos_token_id", &config_.eos_id );
	return k.ok();
}

bool DeepseekV41Pipeline::init( int device_id, pod::MemoryArena& arena, engine::comm::CollectiveRing* ring ) {
	rank_ = device_id;
	arena_ = &arena;
	ring_ = ring;
#if ENGINE_BACKEND_CUDA
	if ( runtime::options().side_streams ) side_stream_ = backend::stream_create();
#endif
	config_.tp_size = ring != nullptr ? requested_tp_ : 1;
	if ( !checkpoint_dir_.empty() && !read_config( checkpoint_dir_.c_str(), rank_ == 0 ) ) return false;
	ENGINE_ASSERT( config_.tp_size == 1 || config_.tp_size == 2 || config_.tp_size == 4, "DeepSeek-V4.1 runs on 1, 2 or 4 ranks" );
	if ( runtime::options().max_seq > 0 ) config_.max_seq = runtime::options().max_seq;
	if ( runtime::options().max_slots > 0 ) config_.max_slots = runtime::options().max_slots;
	ENGINE_ASSERT( config_.max_seq % 64 == 0, "DeepseekV41Pipeline: max_seq must be a multiple of 64" );
	lh_ = config_.num_heads / config_.tp_size;
	gl_ = config_.o_groups / config_.tp_size;
	backend::set_device( rank_ );
	const int R = pod::MAX_ROWS, H = config_.hidden_size, S = config_.max_slots, L = config_.num_layers;
	const size_t mark = arena.offset_bytes;

	// rotary tables
	{
		const auto plain = rope_table( config_.max_seq, config_.rope_theta, 0, 1.0f, 0.0f, 0.0f );
		const auto comp = rope_table( config_.max_seq, config_.compress_rope_theta, config_.rope_original_len, config_.rope_factor, config_.beta_fast, config_.beta_slow );
		rope_plain_ = dev_alloc<float>( arena, plain.size(), false );
		rope_comp_ = dev_alloc<float>( arena, comp.size(), false );
		backend::memcpy_sync( rope_plain_, plain.data(), plain.size() * sizeof( float ), backend::Copy::H2D );
		backend::memcpy_sync( rope_comp_, comp.data(), comp.size() * sizeof( float ), backend::Copy::H2D );
	}
	const size_t mb_rope = arena.offset_bytes - mark;   // [mem] breakdown (mem_log)
	// caches: the checkpoint's own FP8 / FP4 codes (DSV4), whatever kv_format says
	if ( rank_ == 0 && !runtime::options().kv_format.empty() ) LOG_WARN( "[deepseek_v41] kv_format ignored: the caches keep the checkpoint's FP8 / FP4 codes\n" );
	ds_.enabled = runtime::options().speculator == "dspark";
	win_layers_ = L + ( ds_.enabled ? ds_.blocks : 0 );   // the drafter's blocks keep the main-KV rows of the window in the layers after the trunk's
	loop_init( arena );   // a looped core adds the extra passes' window rows after those
	win_slot_stride_ = static_cast<size_t>( win_layers_ ) * DSV4::RING * DSV4::WIN_ROW;
	win_ring_ = dev_alloc<uint8_t>( arena, S * win_slot_stride_ );
	cring_slot_stride_ = static_cast<size_t>( DSV4::RING ) * DSV4::HD;
	int max_cap = 0;
	// kv_pool: the compressed KV and index keys of all slots out of one pool of pages (tokens), not max_seq tokens a slot
	if ( const int pool_opt = runtime::options().kv_pool; pool_opt > 0 ) {
		const int page = 1 << kKvPageShift;
		kv_pool_tokens_ = ( pool_opt + page - 1 ) / page * page;
		kv_pages_per_slot_ = ( config_.max_seq + page - 1 ) / page;
		kv_table_.assign( static_cast<size_t>( S ) * kv_pages_per_slot_, 0 );
		kv_slot_pages_.assign( S, 0 );
		for ( int p = kv_pool_tokens_ / page - 1; p >= 0; --p ) kv_free_.push_back( p );
		d_kv_table_ = dev_alloc<int>( arena, kv_table_.size() );
		backend::memset_sync( d_kv_table_, 0, kv_table_.size() * sizeof( int ) );
		if ( rank_ == 0 ) LOG_INFO( "[kv] shared token pool: %d tokens in pages of %d for %d slots of up to %d tokens\n", kv_pool_tokens_, page, S, config_.max_seq );
	}
	for ( int s : config_.kv_sources ) {
		const int ratio = config_.compress_ratios[s];
		const int cap = config_.max_seq / ratio;
		src_cap_.push_back( cap );
		max_cap = std::max( max_cap, cap );
		int lg = 0;
		while ( ( 1 << lg ) < ratio ) ++lg;
		ENGINE_ASSERT( ( 1 << lg ) == ratio && lg <= kKvPageShift, "DeepseekV41Pipeline::init: kv_pool needs power-of-two compression ratios of at most the page" );
		src_shift_.push_back( kKvPageShift - lg );
		const size_t rows = kv_pool_tokens_ > 0 ? static_cast<size_t>( kv_pool_tokens_ ) / ratio : static_cast<size_t>( S ) * cap;
		comp_slot_stride_.push_back( static_cast<size_t>( cap ) * DSV4::COMP_ROW );
		comp_kv_.push_back( dev_alloc<uint8_t>( arena, rows * DSV4::COMP_ROW ) );
		idx_slot_stride_.push_back( static_cast<size_t>( cap ) * DSV4::IDX_ROW );
		idx_k_.push_back( dev_alloc<uint8_t>( arena, rows * DSV4::IDX_ROW ) );
		cring_kv_.push_back( ratio > 1 ? dev_alloc<float>( arena, S * cring_slot_stride_ ) : nullptr );
		cring_sc_.push_back( ratio > 1 ? dev_alloc<float>( arena, S * cring_slot_stride_ ) : nullptr );
	}
	if ( rank_ == 0 ) LOG_INFO( "[deepseek_v41] caches for %d slots of %d tokens%s: %.2f GiB per rank\n", S, config_.max_seq, kv_pool_tokens_ > 0 ? " (shared pool)" : "", ( arena.offset_bytes - mark ) / 1073741824.0 );
	const size_t mb_caches = arena.offset_bytes - mark - mb_rope;

	// row buffers
	d_rows_ = dev_alloc<pod::BatchRows>( arena, 1 );
	d_token_ids_ = dev_alloc<int>( arena, R );
	embed_rows_ = dev_tensor( arena, pod::DType::FP16, R, H );
	streams_ = dev_tensor( arena, pod::DType::FP32, 4 * R, H );
	steer_.init( arena, H, L, S, rank_, R );
	keep_.init( arena, L, config_.num_experts, config_.top_k, S, rank_, config_.tp_size );   // option keep: an equal share of each rank's experts (engine ids in rank blocks)
	norm_x_ = dev_tensor( arena, pod::DType::FP16, R, H );
	collapsed_ = dev_tensor( arena, pod::DType::FP16, R, H );
	attn_out_ = dev_tensor( arena, pod::DType::FP16, R, H );
	moe_out_ = dev_tensor( arena, pod::DType::FP16, R, H );
	moe_tmp_ = dev_tensor( arena, pod::DType::FP16, R, H );
	sh_out_ = dev_tensor( arena, pod::DType::FP16, R, H );
	mhc_inv_rms_ = dev_tensor( arena, pod::DType::FP32, 1, R );
	mhc_mix_ = dev_tensor( arena, pod::DType::FP32, 1, 24 * R );
	mhc_post_ = dev_tensor( arena, pod::DType::FP32, 1, 4 * R );
	mhc_comb_ = dev_tensor( arena, pod::DType::FP32, 4 * R, 4 );
	pre_[0] = dev_alloc<float>( arena, 4 * R );
	pre_[1] = dev_alloc<float>( arena, 4 * R );
	qr_ = dev_tensor( arena, pod::DType::FP16, R, config_.q_lora_rank );
	qr_n_ = dev_tensor( arena, pod::DType::FP16, R, config_.q_lora_rank );
	q_ = dev_tensor( arena, pod::DType::FP16, R, lh_ * DSV4::HD );
	kv_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::HD );
	kv_n_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::HD );
	ckv_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::HD );
	csc_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::HD );
	latent_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::HD );
	kraw_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::IDX_DIM );
	qi_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::IDX_HEADS * DSV4::IDX_DIM );
	wi_ = dev_tensor( arena, pod::DType::FP16, R, DSV4::IDX_HEADS );
	o_g_ = dev_tensor( arena, pod::DType::FP16, R, lh_ * DSV4::HD );
	woa_out_ = dev_tensor( arena, pod::DType::FP16, R, gl_ * config_.o_lora_rank );
	woa_cat_ = dev_tensor( arena, pod::DType::FP16, R, gl_ * config_.o_lora_rank );
	sh_g_ = dev_tensor( arena, pod::DType::FP16, R, config_.intermediate_size );
	sh_u_ = dev_tensor( arena, pod::DType::FP16, R, config_.intermediate_size );
	sh_i_ = dev_tensor( arena, pod::DType::FP16, R, config_.intermediate_size );
	idx_scores_ = dev_alloc<float>( arena, static_cast<size_t>( DSV4::SCORE_ROWS ) * max_cap, false );
	cand_row_bytes_ = static_cast<size_t>( max_cap / config_.candidate_block );
	// prefill truncation: from the first layer that reads the shared compressed KV of a ratio-1 source on, nothing a later row needs comes from an
	// earlier row except that source's KV and index keys and each layer's window; it needs no KV source and no Engram layer after that layer
	// (a calibration capture or a route dump needs every row in every layer)
	if ( runtime::options().prefill_truncate != 0 && runtime::options().hessian_dir.empty() && runtime::options().route_dump.empty() && runtime::options().route_rows.empty() && !loop_.on ) {
		const auto& cr = config_.compress_ratios;
		int b = -1;
		for ( int l = 0; l < config_.num_layers && b < 0; ++l ) if ( cr[l] == 1 ) b = l;
		bool ok = b > 0;
		for ( int s : config_.kv_sources ) ok = ok && s <= b;
		for ( int e : config_.engram_layers ) ok = ok && e < b;
		if ( ok && std::find( config_.kv_sources.begin(), config_.kv_sources.end(), b ) != config_.kv_sources.end() ) {
			trunc_layer_ = b;
			// exact (-1): each layer after b reads one window further back than the one before (b's own window entries are written for every row)
			const int exact = ( config_.num_layers - b - 1 ) * ( DSV4::WINDOW - 1 ) + DSV4::WINDOW;
			trunc_keep_ = runtime::options().prefill_truncate < 0 ? exact : std::max( runtime::options().prefill_truncate, DSV4::WINDOW );
			if ( rank_ == 0 ) LOG_INFO( "[prefill] truncation: layers %d-%d run the last %d rows of a prefill call (%s)\n", b, config_.num_layers - 1, trunc_keep_,
				trunc_keep_ >= exact ? "exact" : "approximate" );
		}
		else if ( rank_ == 0 ) LOG_WARN( "[prefill] prefill_truncate ignored: the layer layout does not allow it\n" );
	}
	idx_cand_ = dev_alloc<uint8_t>( arena, static_cast<size_t>( R ) * cand_row_bytes_ );
	idx_sel_ = dev_alloc<int>( arena, static_cast<size_t>( R ) * DSV4::TOPK );
	idx_nsel_ = dev_alloc<int>( arena, R );
	d_img_flag_ = dev_alloc<uint8_t>( arena, R );
	d_topk_idx_ = dev_alloc<int>( arena, static_cast<size_t>( R ) * config_.top_k );
	d_topk_w_ = dev_alloc<backend::half_t>( arena, static_cast<size_t>( R ) * config_.top_k );
	attend_ws_ = dev_alloc<float>( arena, DSV4::attend_ws_floats( lh_ ), false );
	route_scratch_ = dev_alloc<float>( arena, DSV4::route_scratch_floats( R, config_.num_experts ), false );
	const int ecols = config_.engram_heads * ( config_.engram_ngram - 1 ) * config_.engram_head_dim;
	e_rows_[0] = dev_tensor( arena, pod::DType::FP16, R, ecols );
	e_rows_[1] = dev_tensor( arena, pod::DType::FP16, R, ecols );
	e_kv_ = dev_tensor( arena, pod::DType::FP16, R, 5 * H );
	const size_t mark_ds = arena.offset_bytes;
	if ( ds_.enabled ) {
		ds_.tap_stride = static_cast<size_t>( DSV4::WINDOW ) * ds_.taps * H;
		ds_.tap_ring = dev_alloc<backend::half_t>( arena, S * ds_.tap_stride );
		ds_.blk_ring = dev_alloc<uint8_t>( arena, static_cast<size_t>( DSV4::RING ) * DSV4::WIN_ROW );
		ds_.d_ing_rows = dev_alloc<pod::BatchRows>( arena, 1 );
		ds_.d_blk_rows = dev_alloc<pod::BatchRows>( arena, 1 );
		ds_.taps_in = dev_tensor( arena, pod::DType::FP16, DSV4::WINDOW, ds_.taps * H );
		ds_.mx_pre = dev_tensor( arena, pod::DType::FP16, DSV4::WINDOW, H );
		ds_.mx = dev_tensor( arena, pod::DType::FP16, DSV4::WINDOW, H );
		ds_.dkv = dev_tensor( arena, pod::DType::FP16, DSV4::WINDOW, DSV4::HD );
		ds_.dkvn = dev_tensor( arena, pod::DType::FP16, DSV4::WINDOW, DSV4::HD );
	}
	df_.enabled = runtime::options().speculator == "dfly2";
	if ( df_.enabled ) {
		// the target's per-position state the DFly2 drafter reads (the last WINDOW positions of every slot), the block's key rings and the correction's scratch
		const int Bc = 16;
		df_.hid_ring = dev_alloc<backend::half_t>( arena, static_cast<size_t>( S ) * DSV4::WINDOW * H );
		for ( int i = 0; i < 3; ++i ) {
			df_.sel_ring[i] = dev_alloc<int>( arena, static_cast<size_t>( S ) * DSV4::WINDOW * DSV4::TOPK );
			df_.nsel_ring[i] = dev_alloc<int>( arena, static_cast<size_t>( S ) * DSV4::WINDOW );
		}
		df_.blk_ring = dev_alloc<uint8_t>( arena, static_cast<size_t>( DSV4::RING ) * DSV4::WIN_ROW );
		df_.cblk_ring = dev_alloc<uint8_t>( arena, static_cast<size_t>( DSV4::RING ) * DSV4::WIN_ROW );
		df_.d_blk_rows = dev_alloc<pod::BatchRows>( arena, 1 );
		df_.d_row = dev_alloc<pod::BatchRows>( arena, 1 );
		const int QH = lh_ * DSV4::HD;
		df_.hid = dev_tensor( arena, pod::DType::FP16, Bc, H );
		for ( pod::TensorView* t : { &df_.a_emb, &df_.prev_emb, &df_.cn, &df_.cg, &df_.cu, &df_.ci, &df_.cdelta, &df_.h_out } ) *t = dev_tensor( arena, pod::DType::FP16, 1, H );
		df_.comb = dev_tensor( arena, pod::DType::FP16, 1, 2 * H );
		df_.cq = dev_tensor( arena, pod::DType::FP16, 1, config_.q_lora_rank );
		df_.cq_n = dev_tensor( arena, pod::DType::FP16, 1, config_.q_lora_rank );
		for ( pod::TensorView* t : { &df_.cqb, &df_.cctx, &df_.cblk } ) *t = dev_tensor( arena, pod::DType::FP16, 1, QH );
		df_.cgate = dev_tensor( arena, pod::DType::FP16, 1, lh_ );
		df_.ckv = dev_tensor( arena, pod::DType::FP16, 1, DSV4::HD );
		df_.ckvn = dev_tensor( arena, pod::DType::FP16, 1, DSV4::HD );
		df_.lat = dev_tensor( arena, pod::DType::FP16, Bc, QH );
		df_.ws = dev_alloc<float>( arena, static_cast<size_t>( Bc ) * DFlyState::kSplits * lh_ * ( DSV4::HD + 2 ), false );
	}
	const size_t mb_dspark = arena.offset_bytes - mark_ds;
	// expert_shard -1 (auto) decides once the checkpoint shows the experts' format (load_weights): sharded for GGUF experts
	expert_tp_ = runtime::options().expert_shard > 0 && config_.tp_size > 1;
	shard_auto_ = runtime::options().expert_shard < 0 && config_.tp_size > 1;
	{
		const int spans = config_.intermediate_size / 128, tp = config_.tp_size;
		ENGINE_ASSERT( config_.intermediate_size % 128 == 0 && spans >= tp, "DeepseekV41Pipeline: the expert width must split into 128-wide spans for every rank" );
	}
	max_group_ = expert_tp_ || shard_auto_ ? config_.num_experts : ( config_.num_experts + config_.tp_size - 1 ) / config_.tp_size;
	// prefill_window N: N chunks, allocated now (before the weights). -1 (the default): sized once every routed expert is resident (load_experts),
	// from what the arena has left (a chunk at a time when an expert stays in host memory: decode pays for those); its cost per chunk is
	// measured here, in space the weights take next
	auto_window_ = runtime::options().prefill_window < 0;
	const size_t mark_win = arena.offset_bytes;
	if ( auto_window_ ) {
		const size_t mark = arena.offset_bytes;
		size_t b[2] = {};
		for ( int i = 0; i < 2; ++i ) {
			alloc_window( arena, 2 + i, true );
			b[i] = arena.offset_bytes - mark;
			arena.offset_bytes = mark;
		}
		win_chunk_bytes_ = b[1] - b[0];
		win_two_bytes_ = b[0];
		win_.clear();
		moe_scratch_ = {};
		window_ = 1;
	}
	else alloc_window( arena, std::max( 1, std::min( runtime::options().prefill_window, 16 ) ) );
	const size_t mb_window = arena.offset_bytes - mark_win;

	// logits: vocabulary-parallel head, shards padded to 256 columns
	lm_shard_real_cols_ = 128 * lm_shard_spans( config_.vocab_size, config_.tp_size, rank_ );
	lm_shard_offset_ = lm_shard_offset( config_.vocab_size, config_.tp_size, rank_ );
	{
		const int widest = 128 * lm_shard_spans( config_.vocab_size, config_.tp_size, 0 );
		lm_shard_cols_ = widest + ( 256 - widest % 256 ) % 256;
	}
	const int B = pod::MAX_BATCH;
	logit_rows_ = std::max( B, runtime::options().glm_logit_rows );
	const size_t mark_logits = arena.offset_bytes;
	logits_ = dev_tensor( arena, pod::DType::FP16, logit_rows_, lm_shard_cols_ );
	d_argmax_idx_ = dev_alloc<int>( arena, B );
	d_argmax_val_ = dev_alloc<float>( arena, B );
	h_argmax_idx_ = static_cast<int*>( engine::core::host_alloc_pinned( B * sizeof( int ) ) );
	{
		const int splits = ( lm_shard_cols_ + kTopkTile - 1 ) / kTopkTile;
		const size_t per = static_cast<size_t>( B ) * splits * 16;
		samp_part_v_ = dev_alloc<float>( arena, per );
		samp_part_i_ = dev_alloc<int>( arena, per );
		samp_counters_ = dev_alloc<int>( arena, B );
		d_samp_vals_ = dev_alloc<float>( arena, static_cast<size_t>( B ) * 16 );
		d_samp_idx_ = dev_alloc<int>( arena, static_cast<size_t>( B ) * 16 );
	}
	if ( rank_ == 0 ) full_logits_ = dev_tensor( arena, pod::DType::FP16, logit_rows_, config_.vocab_size );
	const size_t mb_logits = arena.offset_bytes - mark_logits;
#if ENGINE_BACKEND_CUDA
	engine::modules::trellis_get_workspace( rank_, 16 * 1024 * 1024 );
	engine::modules::trellis_get_locks( rank_ );
#endif
	metadata_.model_name = "deepseek_v41";
	metadata_.hidden_size = H;
	metadata_.vocab_size = config_.vocab_size;
	metadata_.num_layers = L;
	metadata_.num_heads = lh_;
	metadata_.num_kv_heads = 1;
	metadata_.head_dim = DSV4::HD;
	metadata_.max_seq_len = config_.max_seq;
	metadata_.tp_size = config_.tp_size;
	metadata_.max_slots = S;
	metadata_.max_rows = R;
	metadata_.eos_ids[0] = config_.eos_id;
	if ( rank_ == 0 ) LOG_INFO( "[deepseek_v41] rank buffers and caches: %.2f GiB\n", ( arena.offset_bytes - mark ) / 1073741824.0 );
	if ( runtime::options().mem_log ) {
		constexpr double M = 1048576.0;
		const size_t all = arena.offset_bytes - mark, scores = static_cast<size_t>( DSV4::SCORE_ROWS ) * max_cap * sizeof( float );
		LOG_INFO( "[mem] rank %d buffers %.0f MiB: caches %.0f (window ring, compressed KV, index keys, compressor state), rope tables %.0f, indexer scores %.0f, "
			"DSpark taps and block ring %.0f, prefill window %.0f (MoE scratch, chunk buffers), logits %.0f, activations and the rest %.0f\n", rank_, all / M, mb_caches / M, mb_rope / M,
			scores / M, mb_dspark / M, mb_window / M, mb_logits / M, ( all - mb_caches - mb_rope - scores - mb_dspark - mb_window - mb_logits ) / M );
	}
	return true;
}

bool DeepseekV41Pipeline::load_engram( const char* model_dir ) {
	const std::string path = std::string( model_dir ) + "/engram_hash.bin";
	std::ifstream f( path, std::ios::binary );
	if ( !f ) {
		LOG_ERROR( "[deepseek_v41] %s missing: run tests/tools/dsv41/engram_hash_tables.py on the model directory\n", path.c_str() );
		return false;
	}
	char magic[4];
	int32_t hdr[6];
	f.read( magic, 4 );
	f.read( reinterpret_cast<char*>( hdr ), sizeof( hdr ) );
	if ( std::memcmp( magic, "DSEH", 4 ) != 0 || hdr[0] != 1 ) { LOG_ERROR( "[deepseek_v41] %s: unknown format\n", path.c_str() ); return false; }
	eg_.vocab = hdr[1]; eg_.layers = hdr[2]; eg_.ngram = hdr[3]; eg_.heads = hdr[4]; eg_.pad = hdr[5];
	ENGINE_ASSERT( eg_.layers == static_cast<int>( config_.engram_layers.size() ) && eg_.ngram == config_.engram_ngram && eg_.heads == config_.engram_heads, "engram_hash.bin layout" );
	std::vector<int32_t> ids( eg_.layers );
	f.read( reinterpret_cast<char*>( ids.data() ), ids.size() * 4 );
	eg_.token_map.resize( eg_.vocab );
	f.read( reinterpret_cast<char*>( eg_.token_map.data() ), eg_.token_map.size() * 4 );
	eg_.mult.resize( static_cast<size_t>( eg_.layers ) * eg_.ngram );
	eg_.primes.resize( static_cast<size_t>( eg_.layers ) * ( eg_.ngram - 1 ) * eg_.heads );
	eg_.offsets.resize( eg_.primes.size() );
	f.read( reinterpret_cast<char*>( eg_.mult.data() ), eg_.mult.size() * 8 );
	f.read( reinterpret_cast<char*>( eg_.primes.data() ), eg_.primes.size() * 8 );
	f.read( reinterpret_cast<char*>( eg_.offsets.data() ), eg_.offsets.size() * 8 );
	if ( !f ) { LOG_ERROR( "[deepseek_v41] %s truncated\n", path.c_str() ); return false; }
	for ( int i = 0; i < 256; ++i ) eg_.e4m3[i] = e4m3_to_float( static_cast<uint8_t>( i ) );
	for ( int e = 0; e < eg_.layers; ++e ) {
		const std::string pre = "layers." + std::to_string( config_.engram_layers[e] ) + ".engram.embed.";
		int sw = -1, ss = -1;
		const auto* mw = repo_->find( ( pre + "weight" ).c_str(), &sw );
		const auto* ms = repo_->find( ( pre + "scale" ).c_str(), &ss );
		// a GGUF conversion: IQ4_NL rows (a scale per 32 values inside the row), no scale table
		eg_.iq4nl = mw != nullptr && mw->dtype == pod::DType::GGUF && mw->gguf_type == static_cast<uint32_t>( engine::modules::GgmlType::IQ4_NL );
		if ( mw == nullptr || ( ms == nullptr && !eg_.iq4nl ) ) {
			LOG_ERROR( "[deepseek_v41] Engram table %s not found: DeepSeek-V4.1-Flash shards 47 / 48 (or the GGUF Engram file, linked as the last part) belong in the model directory\n", pre.c_str() );
			return false;
		}
		ENGINE_ASSERT( mw->shape[1] == eg_.dim && ( eg_.iq4nl || ms->shape[1] * eg_.block == eg_.dim ), "Engram table shape" );
		eg_.row_bytes = eg_.iq4nl ? static_cast<size_t>( eg_.dim / 32 ) * 18 : static_cast<size_t>( eg_.dim );
		eg_.table[e] = static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo_->get_shard( sw ), mw ) );
		eg_.scale[e] = eg_.iq4nl ? nullptr : static_cast<const uint8_t*>( engine::loader::safetensors_get_data_cpu( *repo_->get_shard( ss ), ms ) );
		// random 4 KB reads: the default readahead of a fault (128 KB and up) would read mostly unrelated rows
		eg_.page = static_cast<size_t>( sysconf( _SC_PAGESIZE ) );
		{
			const uintptr_t a = reinterpret_cast<uintptr_t>( eg_.table[e] ) & ~( eg_.page - 1 );
			madvise( reinterpret_cast<void*>( a ), reinterpret_cast<uintptr_t>( eg_.table[e] ) + mw->size_bytes - a, MADV_RANDOM );
		}
		// the weight rows are read through the shard's descriptor; the scales (8 bytes a row, 3 GB a table) are read once into memory, so that a row
		// costs one random read instead of two
		int fdw = -1, fds = -1;
		size_t offw = 0, offs = 0, bytesw = 0, bytess = 0;
		ENGINE_ASSERT( repo_->file_ref( ( pre + "weight" ).c_str(), &fdw, &offw, &bytesw ) && ( eg_.iq4nl || repo_->file_ref( ( pre + "scale" ).c_str(), &fds, &offs, &bytess ) ),
			"Engram table files" );
		eg_.fd[e] = fdw;
		eg_.toff[e] = offw;
		posix_fadvise( fdw, 0, 0, POSIX_FADV_RANDOM );
		if ( eg_.iq4nl ) continue;
		std::call_once( g_scale_once[e], [&]() {
			g_scale_mem[e].resize( bytess );
			for ( size_t at = 0; at < bytess; ) {
				const size_t n = std::min<size_t>( bytess - at, 64ull << 20 );
				const ssize_t got = pread( fds, g_scale_mem[e].data() + at, n, static_cast<off_t>( offs + at ) );
				ENGINE_ASSERT( got > 0, "Engram scale table read failed" );
				at += static_cast<size_t>( got );
			}
			posix_fadvise( fds, static_cast<off_t>( offs ), static_cast<off_t>( bytess ), POSIX_FADV_DONTNEED );
		} );
		eg_.scale[e] = g_scale_mem[e].data();
	}
	eg_.hist.assign( config_.max_slots, std::vector<int>( config_.max_seq, eg_.pad ) );
	const size_t cols = static_cast<size_t>( eg_.heads ) * ( eg_.ngram - 1 ) * eg_.dim;
	const int chunks = auto_window_ ? kAutoWindow : window_;   // the window is sized after the experts
	eg_.host_rows = static_cast<backend::half_t*>( engine::core::host_alloc_pinned( 2 * static_cast<size_t>( chunks ) * pod::MAX_ROWS * cols * sizeof( backend::half_t ) ) );
	return true;
}

namespace {

// The smallest of every rank's value, returned to all once the last has given its own: load_experts runs on every rank at once (the cluster's
// rank threads)
int all_ranks_min( int mine, int ranks ) {
	static std::mutex m;
	static std::condition_variable cv;
	static int arrived = 0, low = 0, round = 0, result = 0;
	std::unique_lock<std::mutex> lock( m );
	const int r = round;
	low = arrived == 0 ? mine : std::min( low, mine );
	if ( ++arrived == ranks ) {
		result = low;
		arrived = 0;
		++round;
		cv.notify_all();
		return result;
	}
	cv.wait( lock, [&] { return round != r; } );
	return result;
}

} // namespace

bool DeepseekV41Pipeline::load_weights( const char* model_dir, backend::stream_t stream ) {
	backend::set_device( rank_ );
	model_dir_ = model_dir;
	repo_ = std::make_unique<engine::loader::SafeTensorsRepo>();
	if ( !repo_->open( model_dir ) ) { LOG_ERROR( "[deepseek_v41] cannot open %s\n", model_dir ); return false; }
	auto& repo = *repo_;
	auto& arena = *arena_;
	const int H = config_.hidden_size, L = config_.num_layers, tp = config_.tp_size;
	int missing = 0;
	auto need = [&]( bool ok, const std::string& what ) { if ( !ok ) { LOG_ERROR( "[RANK %d] MISSING: %s\n", rank_, what.c_str() ); ++missing; } };
	const size_t bytes0 = arena.offset_bytes;
	// [mem] breakdown (mem_log): head, attention (replicated / sliced), compressors + indexers, routers, shared expert, Engram, norms + hyper-connections
	enum { kHead, kAttnRep, kAttnSlice, kCompIdx, kRouter, kShared, kEngram, kNorms, kKinds };
	size_t wb[kKinds] = {};
	size_t wmark = arena.offset_bytes;
	auto took = [&]( int kind ) { wb[kind] += arena.offset_bytes - wmark; wmark = arena.offset_bytes; };

	// embedding (host, rank 0), final norm, head shard
	if ( rank_ == 0 ) {
		int shard = -1;
		const auto* meta = repo.find( "embed.weight", &shard );
		need( meta != nullptr && ( meta->dtype == pod::DType::BF16 || meta->dtype == pod::DType::GGUF ), "embed.weight (BF16 or GGUF)" );
		if ( meta != nullptr ) {
			const size_t bytes = static_cast<size_t>( config_.vocab_size ) * H * sizeof( uint16_t );
			if ( g_embed_table.data == nullptr ) {
				void* host = backend::host_alloc_pinned( bytes, backend::Pin::MappedPortable );
				ENGINE_ASSERT( host != nullptr, "DeepseekV41Pipeline: pinned embedding allocation failed" );
				g_embed_table = pod::make_tensor_2d( host, pod::DType::BF16, config_.vocab_size, H );
			}
			if ( meta->dtype == pod::DType::BF16 ) std::memcpy( g_embed_table.data, engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta ), bytes );
			else need( repo.copy_host_bf16( "embed.weight", static_cast<uint16_t*>( g_embed_table.data ), static_cast<size_t>( config_.vocab_size ) * H, stream ), "embed.weight (GGUF blocks)" );   // dequantized, rounded to BF16
		}
	}
	embed_table_ = g_embed_table;
	final_norm_ = load_vec( repo, "norm.weight", arena, pod::DType::FP16 );
	need( final_norm_.data != nullptr, "norm.weight" );
	lm_head_ = repo.load_linear_cols_padded( "head", arena, 4, lm_shard_offset_ / 16, lm_shard_real_cols_ / 16, lm_shard_cols_ - lm_shard_real_cols_, stream );
	need( lm_head_.is_valid(), "head" );
	took( kHead );

	// attention, norms, routers, hyper-connections, compressors, indexers, shared experts, Engram projections
	layers_.resize( L );
	auto src_index = [&]( int layer ) {   // the kv source a compressing layer reads: the last source at or before it
		int s = -1;
		for ( size_t i = 0; i < config_.kv_sources.size(); ++i ) if ( config_.kv_sources[i] <= layer ) s = static_cast<int>( i );
		return s;
	};
	const bool fp8_resident = runtime::options().fp8_resident;   // keep the pack's FP8 attention / shared-expert weights as they are (else dequantized to FP16)
	for ( int l = 0; l < L; ++l ) {
		auto& lw = layers_[l];
		const std::string p = "layers." + std::to_string( l ) + ".";
		lw.ratio = config_.compress_ratios[l];
		lw.kv_src = lw.ratio > 0 ? src_index( l ) : -1;
		lw.is_kv_source = std::find( config_.kv_sources.begin(), config_.kv_sources.end(), l ) != config_.kv_sources.end();
		lw.is_index_source = std::find( config_.index_sources.begin(), config_.index_sources.end(), l ) != config_.index_sources.end();
		for ( size_t e = 0; e < config_.engram_layers.size(); ++e ) if ( config_.engram_layers[e] == l ) lw.engram = static_cast<int>( e );
		lw.attn_norm = load_vec( repo, p + "attn_norm.weight", arena, pod::DType::FP16 );
		lw.ffn_norm = load_vec( repo, p + "ffn_norm.weight", arena, pod::DType::FP16 );
		lw.q_norm = load_vec( repo, p + "attn.q_norm.weight", arena, pod::DType::FP16 );
		lw.kv_norm = load_vec( repo, p + "attn.kv_norm.weight", arena, pod::DType::FP16 );
		lw.sink = load_vec( repo, p + "attn.attn_sink", arena, pod::DType::FP32, rank_ * lh_, lh_ );
		need( lw.attn_norm.data && lw.ffn_norm.data && lw.q_norm.data && lw.kv_norm.data && lw.sink.data, p + "norms / sink" );
		took( kNorms );
		// a projection of the pack: EXL3 (the trellis tensors, `bits` wide; slice_dim 1 / 0 = this rank's output columns / input rows, -1 whole), or the
		// original FP8 weight with block scales (SAGE packs), dequantized to FP16; out_scale is the output scale folded into the weights (EXL3: into svh).
		// begin >= 0: the slice is [begin, begin + count) of those columns / rows instead of this rank's even share
		auto lin = [&]( const std::string& name, int bits, int slice_dim, float out_scale, int begin = -1, int count = 0 ) -> pod::LinearWeight {
			if ( repo.find( ( name + ".trellis" ).c_str() ) ) {
				pod::LinearWeight w = slice_dim < 0 ? repo.load_linear( name.c_str(), arena, bits, stream )
					: begin >= 0 ? repo.load_linear_range( name.c_str(), arena, slice_dim, begin / 16, count / 16, stream )
					: repo.load_linear_slice( name.c_str(), arena, bits, slice_dim, rank_, tp, stream );
				if ( out_scale != 1.0f && w.is_valid() ) scale_device_half( w.w2.ptr<backend::half_t>(), static_cast<size_t>( H ), out_scale, stream );
				return w;
			}
			const auto* meta = repo.find( ( name + ".weight" ).c_str() );
			if ( meta == nullptr || meta->ndim != 2 ) return {};
			if ( meta->dtype == pod::DType::GGUF ) {
				// a GGUF conversion's block weight, the same slices; the output scale goes into the blocks' FP16 scales
				pod::LinearWeight w = slice_dim < 0 ? repo.load_linear( name.c_str(), arena, bits, stream )
					: begin >= 0 ? repo.load_linear_range( name.c_str(), arena, slice_dim, begin / 16, count / 16, stream )
					: repo.load_linear_slice( name.c_str(), arena, bits, slice_dim, rank_, tp, stream );
				if ( out_scale != 1.0f && w.is_valid() )
					engine::modules::LinearGguf::scale_weight( w.w0.data, static_cast<engine::modules::GgmlType>( w.gguf_type ), w.gguf_n, w.gguf_k, out_scale, stream );
				return w;
			}
			const int n = meta->shape[0], k = meta->shape[1];
			const int d = slice_dim == 1 ? n : k, b = begin >= 0 ? begin : rank_ * ( d / tp ), c = begin >= 0 ? count : d / tp;
			if ( fp8_resident ) {
				// the output scale is a power of two: it goes into the block scales' exponents
				const int shift = out_scale == 1.0f ? 0 : static_cast<int>( std::lround( std::log2( out_scale ) ) );
				pod::LinearWeight w;
				if ( slice_dim == 1 ) w = load_fp8_resident( repo, name, arena, b, c, 0, k, shift );
				else if ( slice_dim == 0 ) w = load_fp8_resident( repo, name, arena, 0, n, b, c, shift );
				else w = load_fp8_resident( repo, name, arena, 0, n, 0, k, shift );
				if ( w.is_valid() ) { fp8_scratch_elems_ = std::max<size_t>( fp8_scratch_elems_, static_cast<size_t>( w.w0.shape[0] ) * w.w0.shape[1] ); return w; }
			}
			if ( slice_dim == 1 ) return load_dense( repo, name, arena, stream, b, c, 0, k, out_scale );
			if ( slice_dim == 0 ) return load_dense( repo, name, arena, stream, 0, n, b, c, out_scale );
			return load_dense( repo, name, arena, stream, 0, n, 0, k, out_scale );
		};
		lw.wq_a = lin( p + "attn.wq_a", 4, -1, 1.0f );
		took( kAttnRep );
		lw.wq_b = lin( p + "attn.wq_b", 4, 1, 1.0f );
		took( kAttnSlice );
		lw.wkv = lin( p + "attn.wkv", 4, -1, 1.0f );
		took( kAttnRep );
		lw.wo_b = lin( p + "attn.wo_b", 4, 0, 1.0f / kOutScale );
		need( lw.wq_a.is_valid() && lw.wq_b.is_valid() && lw.wkv.is_valid() && lw.wo_b.is_valid(), p + "attention linears" );
		for ( int g = 0; g < gl_; ++g ) {
			const std::string slice = p + "attn.wo_a.slice." + std::to_string( rank_ * gl_ + g );
			if ( repo.find( ( slice + ".trellis" ).c_str() ) ) lw.wo_a.push_back( repo.load_linear( slice.c_str(), arena, 5, stream ) );
			else {
				// the whole [groups x rank, input] weight: group g is its g-th band of rows
				const auto* meta = repo.find( ( p + "attn.wo_a.weight" ).c_str() );
				const int band = meta != nullptr ? meta->shape[0] / ( gl_ * tp ) : 0;
				pod::LinearWeight w;
				if ( meta != nullptr && meta->dtype == pod::DType::GGUF ) w = repo.load_linear_range( ( p + "attn.wo_a" ).c_str(), arena, 1, ( rank_ * gl_ + g ) * band / 16, band / 16, stream );
				else if ( meta != nullptr && fp8_resident ) w = load_fp8_resident( repo, p + "attn.wo_a", arena, ( rank_ * gl_ + g ) * band, band, 0, meta->shape[1], 0 );
				if ( w.is_valid() ) fp8_scratch_elems_ = std::max<size_t>( fp8_scratch_elems_, static_cast<size_t>( w.w0.shape[0] ) * w.w0.shape[1] );
				else if ( meta != nullptr ) w = load_dense( repo, p + "attn.wo_a", arena, stream, ( rank_ * gl_ + g ) * band, band, 0, meta->shape[1] );
				lw.wo_a.push_back( w );
			}
			need( lw.wo_a.back().is_valid(), p + "attn.wo_a slice" );
		}
		took( kAttnSlice );
		if ( lw.is_kv_source ) {
			lw.c_wkv = load_dense( repo, p + "attn.compressor.wkv", arena, stream );
			if ( lw.ratio > 1 ) lw.c_wgate = load_dense( repo, p + "attn.compressor.wgate", arena, stream );
			lw.c_norm = load_vec( repo, p + "attn.compressor.norm.weight", arena, pod::DType::FP16 );
			lw.idx_wk = load_dense( repo, p + "attn.indexer.wk", arena, stream );
			lw.idx_knorm = load_vec( repo, p + "attn.indexer.k_norm.weight", arena, pod::DType::FP16 );
			need( lw.c_wkv.is_valid() && ( lw.ratio == 1 || lw.c_wgate.is_valid() ) && lw.c_norm.data && lw.idx_wk.is_valid() && lw.idx_knorm.data, p + "compressor / index keys" );
		}
		if ( lw.is_index_source ) {
			lw.idx_wq_b = load_dense( repo, p + "attn.indexer.wq_b", arena, stream );
			lw.idx_wproj = load_dense( repo, p + "attn.indexer.weights_proj", arena, stream );
			need( lw.idx_wq_b.is_valid() && lw.idx_wproj.is_valid(), p + "indexer" );
		}
		took( kCompIdx );
		// router [E, H] BF16 / FP16 -> [H, E] FP16
		{
			int shard = -1;
			const auto* meta = repo.find( ( p + "ffn.gate.weight" ).c_str(), &shard );
			need( meta != nullptr && meta->shape[0] == config_.num_experts && meta->shape[1] == H, p + "ffn.gate.weight" );
			if ( meta != nullptr ) {
				const void* src = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta );
				std::vector<backend::half_t> t( static_cast<size_t>( H ) * config_.num_experts );
				for ( int e = 0; e < config_.num_experts; ++e )
					for ( int d = 0; d < H; ++d ) t[static_cast<size_t>( d ) * config_.num_experts + e] = backend::from_float_half( elem_to_float( meta->dtype, src, static_cast<size_t>( e ) * H + d ) );
				lw.router_w_t = dev_tensor( arena, pod::DType::FP16, H, config_.num_experts );
				backend::memcpy_sync( lw.router_w_t.data, t.data(), t.size() * sizeof( backend::half_t ), backend::Copy::H2D );
			}
			lw.router_bias = load_vec( repo, p + "ffn.gate.bias", arena, pod::DType::FP32 );
			need( lw.router_bias.data != nullptr, p + "ffn.gate.bias" );
			if ( repo.find( ( p + "ffn.gate.bias_vl" ).c_str() ) ) lw.router_bias_vl = load_vec( repo, p + "ffn.gate.bias_vl", arena, pod::DType::FP32 );
		}
		took( kRouter );
		// The shared expert is cut over the ranks in 128-wide spans (gate / up by output width, down by input width), each rank's partial output
		// joining its routed experts' before the MoE all-reduce, instead of rank 0 running all of it while the others wait at that all-reduce. The
		// spans split as expert 2's do (18 over 4 ranks: the two wider slices on ranks 2 and 3, rank 0 has the head and the sampling)
		// (a GGUF conversion's K-quant blocks span 256 inputs of the down projection, and the EXL3 one-row GEMV takes 256 output columns at a time:
		// 9 spans of 256 there, the wider slice on rank 2)
		const auto* sh_meta = repo.find( ( p + "ffn.shared_experts.w2.weight" ).c_str() );
		const bool sh_256 = ( sh_meta != nullptr && sh_meta->dtype == pod::DType::GGUF ) || repo.find( ( p + "ffn.shared_experts.w1.trellis" ).c_str() ) != nullptr;
		const int span = sh_256 && config_.intermediate_size % 256 == 0 ? 256 : 128, spans = config_.intermediate_size / span;
		// (a calibration capture keeps it whole on rank 0: its w2 input is one Hessian)
		const bool sh_slice = runtime::options().shared_slice && runtime::options().hessian_dir.empty() && tp > 1 && ring_ != nullptr && config_.intermediate_size % span == 0 &&
			spans >= tp;
		if ( sh_slice || rank_ == 0 ) {
			int s0 = 0, sn = spans;
			if ( sh_slice ) {
				auto width = [&]( int r ) { return spans / tp + ( ( r - 2 + tp ) % tp < spans % tp ? 1 : 0 ); };
				s0 = 0;
				for ( int r = 0; r < rank_; ++r ) s0 += width( r );
				sn = width( rank_ );
			}
			const int sd = sh_slice ? 1 : -1, si = sh_slice ? 0 : -1;
			lw.sh_gate = lin( p + "ffn.shared_experts.w1", 4, sd, 1.0f, s0 * span, sn * span );
			lw.sh_up = lin( p + "ffn.shared_experts.w3", 4, sd, 1.0f, s0 * span, sn * span );
			lw.sh_down = lin( p + "ffn.shared_experts.w2", 4, si, 1.0f / kOutScale, s0 * span, sn * span );
			need( lw.sh_gate.is_valid() && lw.sh_up.is_valid() && lw.sh_down.is_valid(), p + "shared expert" );
			lw.sh_cols = sn * span;
			lw.sh_col0 = s0 * span;
			need( lw.sh_gate.type != pod::QuantType::TRELLIS || static_cast<int>( lw.sh_gate.w2.numel() ) == lw.sh_cols, p + "shared expert width" );
		}
		took( kShared );
		if ( lw.engram >= 0 ) {
			// a GGUF, EXL3, FP16 or FP8 projection loads a rank's share of its output columns (an all-reduce of the zero-padded rows gathers them)
			const auto* em = repo.find( ( p + "engram.wkv.weight" ).c_str() );
			const bool trellis = repo.find( ( p + "engram.wkv.trellis" ).c_str() ) != nullptr;
			const bool windowed = em != nullptr && ( em->dtype == pod::DType::FP16 || repo.find( ( p + "engram.wkv.scale" ).c_str() ) != nullptr );   // FP16, or FP8 with block scales
			const bool sliced = tp > 1 && ( 5 * H ) % ( 256 * tp ) == 0 && ( trellis || ( em != nullptr && em->dtype == pod::DType::GGUF ) || windowed );
			if ( l == config_.engram_layers[0] ) e_split_ = sliced;
			ENGINE_ASSERT( sliced == e_split_, "DeepseekV41Pipeline: the Engram projections differ in format" );
			if ( sliced ) {
				const int u = 5 * H / 16 / tp;
				lw.e_wkv = windowed ? load_dense( repo, p + "engram.wkv", arena, stream, rank_ * u * 16, u * 16, 0, -1 )
					: repo.load_linear_range( ( p + "engram.wkv" ).c_str(), arena, 1, rank_ * u, u, stream );
				if ( e_kv_part_.data == nullptr ) e_kv_part_ = dev_tensor( arena, pod::DType::FP16, pod::MAX_ROWS, 5 * H / tp );
			}
			else lw.e_wkv = load_dense( repo, p + "engram.wkv", arena, stream );
			if ( repo.find( ( p + "engram.gate" ).c_str() ) ) {
				lw.e_w = load_vec( repo, p + "engram.gate", arena, pod::DType::FP32 );   // a GGUF conversion stores q_weight * k_weight
				need( lw.e_wkv.is_valid() && lw.e_w.data, p + "engram projection" );
			}
			else {
			const pod::TensorView q = load_vec( repo, p + "engram.q_weight", arena, pod::DType::FP32 );
			const pod::TensorView k = load_vec( repo, p + "engram.k_weight", arena, pod::DType::FP32 );
			need( lw.e_wkv.is_valid() && q.data && k.data, p + "engram projection (shards 47 / 48)" );
			if ( q.data && k.data ) {
				std::vector<float> a( 4 * static_cast<size_t>( H ) ), b( a.size() );
				backend::memcpy_sync( a.data(), q.data, a.size() * 4, backend::Copy::D2H );
				backend::memcpy_sync( b.data(), k.data, b.size() * 4, backend::Copy::D2H );
				for ( size_t i = 0; i < a.size(); ++i ) a[i] *= b[i];   // only ever used as a product
				lw.e_w = q;
				backend::memcpy_sync( lw.e_w.data, a.data(), a.size() * 4, backend::Copy::H2D );
			}
			}
		}
		took( kEngram );
		lw.hc_attn_fn = load_vec( repo, p + "hc_attn_fn", arena, pod::DType::FP32 );
		lw.hc_attn_base = load_vec( repo, p + "hc_attn_base", arena, pod::DType::FP32 );
		lw.hc_attn_scale = load_vec( repo, p + "hc_attn_scale", arena, pod::DType::FP32 );
		lw.hc_ffn_fn = load_vec( repo, p + "hc_ffn_fn", arena, pod::DType::FP32 );
		lw.hc_ffn_base = load_vec( repo, p + "hc_ffn_base", arena, pod::DType::FP32 );
		lw.hc_ffn_scale = load_vec( repo, p + "hc_ffn_scale", arena, pod::DType::FP32 );
		need( lw.hc_attn_fn.data && lw.hc_attn_base.data && lw.hc_attn_scale.data && lw.hc_ffn_fn.data && lw.hc_ffn_base.data && lw.hc_ffn_scale.data, p + "hc" );
		took( kNorms );
	}
	if ( !load_engram( model_dir ) ) return false;
	alloc_hessians( arena, stream );
	if ( fp8_scratch_elems_ > 0 ) fp8_scratch_ = dev_alloc<backend::half_t>( arena, fp8_scratch_elems_, false );   // above 16 rows a dequantized copy of the weight in use
	dense_bytes_ = arena.offset_bytes - bytes0;
	if ( runtime::options().mem_log ) {
		constexpr double M = 1048576.0;
		LOG_INFO( "[mem] rank %d dense weights %.0f MiB: head %.0f, attention %.0f replicated (wq_a, wkv) + %.0f sliced (wq_b, wo_a, wo_b), compressors + indexers %.0f, "
			"routers %.0f, shared expert %.0f, Engram projections %.0f, norms + hyper-connections %.0f, FP8 scratch %.0f\n", rank_, dense_bytes_ / M, wb[kHead] / M, wb[kAttnRep] / M,
			wb[kAttnSlice] / M, wb[kCompIdx] / M, wb[kRouter] / M, wb[kShared] / M, wb[kEngram] / M, wb[kNorms] / M, ( arena.offset_bytes - wmark ) / M );
	}
	if ( missing == 0 && loop_.on ) loop_upload( stream );
	backend::stream_sync( stream );
	weights_loaded_ = missing == 0;
	if ( !weights_loaded_ || defer_experts_ ) return weights_loaded_;
	return load_experts( stream );
}

// The routed experts, placed in what the arena has left: after the drafter when the cluster defers them (defer_experts), so every rank's
// share is sized from its own remainder
bool DeepseekV41Pipeline::load_experts( backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_, "DeepseekV41Pipeline::load_experts: the dense weights are not loaded" );
	backend::set_device( rank_ );
	auto& repo = *repo_;
	auto& arena = *arena_;
	const int H = config_.hidden_size, L = config_.num_layers, tp = config_.tp_size;
	int missing = 0;
	auto need = [&]( bool ok, const std::string& what ) { if ( !ok ) { LOG_ERROR( "[RANK %d] MISSING: %s\n", rank_, what.c_str() ); ++missing; } };

	// routed experts. A rank's experts get consecutive engine ids grouped by bit width, so each width is one MoE call over an id range; perm
	// maps the router's ids to engine ids. Without route counts the experts are sorted by width and dealt round-robin; with the counts of
	// expert_heat_file (earlier runs) they are dealt hottest first to the rank with the least heat so far, which balances the work of a step
	const int E = config_.num_experts, per_rank = ( E + tp - 1 ) / tp;
	ENGINE_ASSERT( E % tp == 0, "DeepseekV41Pipeline: experts must split evenly over the ranks" );
	std::vector<std::vector<int>> bits( L, std::vector<int>( E ) );
	std::vector<uint64_t> heat;   // [layer][checkpoint expert] route counts, empty without a file
	if ( const std::string& hf = runtime::options().expert_heat_file; !hf.empty() ) {
		std::vector<uint64_t> sum( static_cast<size_t>( L ) * E, 0 );
		int found = 0;
		for ( int r = 0; r < tp; ++r ) {
			std::ifstream f( hf + ".r" + std::to_string( r ), std::ios::binary );
			int32_t dims[2] = {};
			if ( !f.read( reinterpret_cast<char*>( dims ), sizeof( dims ) ) || dims[0] != L || dims[1] != E ) continue;
			std::vector<uint64_t> part( sum.size() );
			if ( !f.read( reinterpret_cast<char*>( part.data() ), part.size() * sizeof( uint64_t ) ) ) continue;
			for ( size_t i = 0; i < sum.size(); ++i ) sum[i] += part[i];
			++found;
		}
		if ( found == tp ) heat = std::move( sum );
		if ( rank_ == 0 ) LOG_INFO( "[deepseek_v41] expert placement from %s: %s\n", hf.c_str(), heat.empty() ? "no complete set of route counts, default placement" : "hottest experts resident, heat balanced over the ranks" );
	}
	heat_total_.assign( static_cast<size_t>( L ) * E, 0 );
	pending_.assign( static_cast<size_t>( L ) * E, 0 );
	mine_.assign( L, {} );
	size_t code_bytes = 0;
	std::vector<std::vector<size_t>> expert_bytes( L, std::vector<size_t>( E, 0 ) );
	for ( int l = 0; l < L; ++l ) {
		const std::string p = "layers." + std::to_string( l ) + ".ffn.experts.";
		// a GGUF conversion: every expert of a layer holds the same block types, whole experts on each rank
		const auto* g0 = repo.find( ( p + "0.w1.weight" ).c_str() );
		layers_[l].gguf_experts = g0 != nullptr && g0->dtype == pod::DType::GGUF;
		// the original checkpoint: MXFP4 experts (e2m1 codes, E8M0 scales per 32 values), run as they are stored (FP4MoE)
		layers_[l].fp4_experts = !layers_[l].gguf_experts && repo.mxfp4_weight( ( p + "0.w1" ).c_str() );
		const bool raw = layers_[l].gguf_experts || layers_[l].fp4_experts;
		if ( raw ) expert_span_ = 256;   // slices of whole GGUF blocks / FP4MoE steps (every layer's experts are of one kind)
		if ( l == 0 && shard_auto_ ) {
			expert_tp_ = raw;
			if ( layers_[0].fp4_experts ) {
				// the original checkpoint: sharded when every expert fits the arena with its scales (a sixteenth of the codes), else whole experts in
				// the expert tier (as GLM's FP8 original)
				size_t slot = 0;
				for ( const char* w : { "0.w1", "0.w3", "0.w2" } ) slot += repo.trellis_bytes( ( p + w ).c_str() );
				const size_t want = static_cast<size_t>( L ) * E / tp * ( slot + slot / 16 ) + ( 1ull << 30 );
				expert_tp_ = !engine::modules::ExpertTier::stream_mode() && want < arena.total_bytes - arena.offset_bytes;
			}
			if ( rank_ == 0 ) LOG_INFO( "[deepseek_v41] expert_shard auto: %s\n", layers_[0].gguf_experts ? "GGUF experts, a slice of every expert on each rank" :
				!layers_[0].fp4_experts ? "EXL3 experts, whole experts dealt to the ranks" : expert_tp_ ? "MXFP4 experts, a slice of every expert on each rank" :
				"MXFP4 experts that do not all fit, whole experts dealt to the ranks in the expert tier" );
		}
		for ( int e = 0; e < E && !raw; ++e ) {
			// the widths of the three projections (a pack may give each its own): gate | up << 4 | down << 8, which orders and groups the experts
			int sig = 0, sh = 0;
			for ( const char* w : { ".w1", ".w3", ".w2" } ) {
				const auto* meta = repo.find( ( p + std::to_string( e ) + w + ".trellis" ).c_str() );
				need( meta != nullptr && meta->ndim == 3, p + std::to_string( e ) + w );
				sig |= ( meta ? engine::modules::trellis_code_from_u16( meta->shape[2] ) : 0 ) << sh;
				sh += 4;
			}
			bits[l][e] = sig;
		}
		if ( layers_[l].gguf_experts ) {
			// one signature per combination of block types (a layer's experts share theirs), so the swap staging is per size
			const auto type_of = [&]( const char* w ) { const auto* m = repo.find( ( p + "0" + w + ".weight" ).c_str() ); return m ? static_cast<int>( m->gguf_type ) & 63 : 0; };
			const int sig = 1 << 20 | type_of( ".w1" ) | type_of( ".w3" ) << 6 | type_of( ".w2" ) << 12;
			for ( int e = 0; e < E; ++e ) bits[l][e] = sig;
		}
		if ( layers_[l].fp4_experts ) {
			for ( int e = 0; e < E; ++e ) bits[l][e] = 2 << 20;   // one signature: the swap staging and the groups key on it
		}
		if ( layers_[l].gguf_experts && moe_scratch_.gguf_ws == nullptr ) {
			moe_scratch_.gguf_ws = engine::core::arena_alloc( arena, engine::modules::MoEGguf::scratch_bytes( config_.top_k, H, config_.intermediate_size ), 256 );
		}
		if ( layers_[l].fp4_experts && moe_scratch_.fp4_ws == nullptr ) {
			moe_scratch_.fp4_ws = engine::core::arena_alloc( arena, engine::modules::FP4MoE::scratch_bytes( config_.top_k, H, config_.intermediate_size ), 256 );
		}
		std::vector<std::vector<int>> per( tp );
		if ( expert_tp_ ) {
			// every rank holds all experts (a slice of each), in the same engine order
			for ( int e = 0; e < E; ++e ) per[rank_].push_back( e );
		}
		else if ( heat.empty() ) {
			std::vector<int> order( E );
			std::iota( order.begin(), order.end(), 0 );
			std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return bits[l][a] < bits[l][b]; } );
			for ( int i = 0; i < E; ++i ) per[i % tp].push_back( order[i] );
		}
		else {
			const uint64_t* h = heat.data() + static_cast<size_t>( l ) * E;
			std::vector<int> order( E );
			std::iota( order.begin(), order.end(), 0 );
			std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return h[a] > h[b]; } );
			std::vector<uint64_t> load( tp, 0 );
			for ( int e : order ) {
				int best = -1;
				for ( int r = 0; r < tp; ++r ) if ( static_cast<int>( per[r].size() ) < per_rank && ( best < 0 || load[r] < load[best] ) ) best = r;
				per[best].push_back( e );
				load[best] += h[e];
			}
		}
		std::vector<int> perm( E );
		for ( int r = 0; r < tp; ++r ) {
			std::stable_sort( per[r].begin(), per[r].end(), [&]( int a, int b ) {
				if ( bits[l][a] != bits[l][b] ) return bits[l][a] < bits[l][b];
				if ( !expert_tp_ ) return false;
				int b0, sa, sb;
				expert_slice( a, r, &b0, &sa );
				expert_slice( b, r, &b0, &sb );
				return sa < sb;   // a launch needs one width
			} );
			for ( int j = 0; j < static_cast<int>( per[r].size() ); ++j ) perm[per[r][j]] = ( expert_tp_ ? 0 : r * per_rank ) + j;
		}
		mine_[l] = per[rank_];
		if ( !heat.empty() ) for ( int e : mine_[l] ) heat_total_[static_cast<size_t>( l ) * E + e] = heat[static_cast<size_t>( l ) * E + e];   // the file keeps the history
		layers_[l].perm = dev_alloc<int>( arena, E, false );
		backend::memcpy_sync( layers_[l].perm, perm.data(), E * sizeof( int ), backend::Copy::H2D );
		for ( int e : mine_[l] ) {
			// a slice's codes are its share of the 18 spans of the whole tensor
			for ( const char* w : { ".w1", ".w2", ".w3" } ) expert_bytes[l][e] += repo.trellis_bytes( ( p + std::to_string( e ) + w ).c_str() ) / ( expert_tp_ ? config_.intermediate_size / expert_span_ : 1 ) * static_cast<size_t>( expert_tp_ ? [&]() { int b0, n; expert_slice( e, rank_, &b0, &n ); return n; }() : 1 );
			code_bytes += expert_bytes[l][e];
		}
	}
	if ( layers_[0].fp4_experts && !expert_tp_ ) return load_experts_tier( stream, heat, missing );
	// placement: as many expert codes on the device as the arena holds (the same share of every layer's bytes; the hottest experts first when the
	// route counts are known), the rest in pinned host memory
	// headroom kept free in the arena after the weights, for what the model allocates after the placement (the kernel modules' workspaces have
	// their own budget, taken before the model loads, and the prefill GEMMs' weight copies fit it)
	const size_t margin = static_cast<size_t>( 64 ) << 20;
	size_t meta_bytes = 16ull << 20;   // tables, plus the suh / svh of EXL3 experts (GGUF blocks have none)
	for ( int l = 0; l < L; ++l ) {
		if ( layers_[l].gguf_experts ) continue;
		if ( layers_[l].fp4_experts ) {   // the scales stay on the device for every expert (a sixteenth of the codes), as FP8's and NVFP4's
			for ( int e : mine_[l] ) meta_bytes += expert_bytes[l][e] / 16 + 3 * 256;
			continue;
		}
		meta_bytes += static_cast<size_t>( expert_tp_ ? E : per_rank ) * ( expert_tp_ ? 3 * H + 3 * ( config_.intermediate_size / tp + 128 ) : 3 * ( 2 * H + 2 * config_.intermediate_size ) ) * 2;
	}
	const size_t free_now = arena.total_bytes - arena.offset_bytes;
	if ( rank_ == 0 ) vision_reserve_ = DeepseekV41VisionTower::arena_bytes( model_dir_.c_str(), runtime::options().max_image_tokens );
	const size_t win1 = auto_window_ ? win_two_bytes_ - win_chunk_bytes_ : 0;   // the MoE scratch of a chunk, allocated after the experts (auto window)
	const size_t budget = free_now > margin + meta_bytes + vision_reserve_ + win1 ? free_now - margin - meta_bytes - vision_reserve_ - win1 : 0;
	const double frac = std::min( 1.0, static_cast<double>( budget ) / std::max<size_t>( code_bytes, 1 ) );
	// the resident set of a layer: experts in order of heat (else engine order) while the layer's device share of bytes lasts
	auto pick_resident = [&]( int l ) {
		std::vector<int> order = mine_[l];
		if ( !heat.empty() ) {
			const uint64_t* h = heat.data() + static_cast<size_t>( l ) * E;
			std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return h[a] > h[b]; } );
		}
		else std::stable_sort( order.begin(), order.end(), [&]( int a, int b ) { return expert_bytes[l][a] > expert_bytes[l][b]; } );
		size_t layer_bytes = 0;
		for ( int e : order ) layer_bytes += expert_bytes[l][e];
		std::vector<char> resident( E, 0 );
		size_t used = 0;
		for ( int e : order ) {
			if ( static_cast<double>( used + expert_bytes[l][e] ) > frac * static_cast<double>( layer_bytes ) + 1.0 ) continue;
			used += expert_bytes[l][e];
			resident[e] = 1;
		}
		// the experts left over, largest first, into the slack that remains (the first pass leaves a whole expert's worth at the end of an order sorted by size)
		std::vector<int> rest;
		for ( int e : order ) if ( !resident[e] ) rest.push_back( e );
		std::stable_sort( rest.begin(), rest.end(), [&]( int a, int b ) { return expert_bytes[l][a] > expert_bytes[l][b]; } );
		for ( int e : rest ) {
			if ( static_cast<double>( used + expert_bytes[l][e] ) > frac * static_cast<double>( layer_bytes ) + 1.0 ) continue;
			used += expert_bytes[l][e];
			resident[e] = 1;
		}
		return resident;
	};
	std::vector<std::vector<char>> resident( L );
	size_t placed = 0;
	for ( int l = 0; l < L; ++l ) {
		resident[l] = pick_resident( l );
		for ( int e : mine_[l] ) if ( resident[l][e] ) placed += expert_bytes[l][e];
	}
	// what the layers' whole-expert shares leave of the budget: first whole layers' remainders, the smallest first (a layer with any expert in host
	// memory runs its MoE on the path for host experts), then single experts, the hottest (else the largest) first
	if ( frac < 1.0 ) {
		auto cold_of = [&]( int l ) { size_t b = 0; for ( int e : mine_[l] ) if ( !resident[l][e] ) b += expert_bytes[l][e]; return b; };
		std::vector<int> layers( L );
		std::iota( layers.begin(), layers.end(), 0 );
		std::stable_sort( layers.begin(), layers.end(), [&]( int a, int b ) { return cold_of( a ) < cold_of( b ); } );
		for ( int l : layers ) {
			const size_t c = cold_of( l );
			if ( c == 0 || placed + c > budget ) continue;
			for ( int e : mine_[l] ) resident[l][e] = 1;
			placed += c;
		}
		std::vector<std::pair<int, int>> rest;
		for ( int l = 0; l < L; ++l ) for ( int e : mine_[l] ) if ( !resident[l][e] ) rest.push_back( { l, e } );
		std::stable_sort( rest.begin(), rest.end(), [&]( const std::pair<int, int>& a, const std::pair<int, int>& b ) {
			if ( !heat.empty() ) return heat[static_cast<size_t>( a.first ) * E + a.second] > heat[static_cast<size_t>( b.first ) * E + b.second];
			return expert_bytes[a.first][a.second] > expert_bytes[b.first][b.second];
		} );
		for ( const auto& [l, e] : rest ) {
			if ( placed + expert_bytes[l][e] > budget ) continue;
			resident[l][e] = 1;
			placed += expert_bytes[l][e];
		}
	}
	size_t cold_bytes = 0;
	for ( int l = 0; l < L; ++l ) for ( int e : mine_[l] ) if ( !resident[l][e] ) cold_bytes += expert_bytes[l][e];
	if ( cold_bytes > 0 ) {
		// plus one staging buffer per projection of every (width signature, slice width) a swap may touch (an upper bound: a full-width projection at its bits)
		std::set<int> sigs;
		for ( int l = 0; l < L; ++l ) for ( int e : mine_[l] ) sigs.insert( bits[l][e] );
		size_t staging = 0;
		for ( int sg : sigs ) {
			if ( sg >> 20 ) {   // GGUF block types: one expert's three projections, as a layer holding them has them
				for ( int l = 0; l < L; ++l ) if ( !mine_[l].empty() && bits[l][mine_[l][0]] == sg ) { staging += expert_bytes[l][mine_[l][0]] + 3 * 512; break; }
				continue;
			}
			staging += static_cast<size_t>( ( sg & 15 ) + ( ( sg >> 4 ) & 15 ) + ( ( sg >> 8 ) & 15 ) ) * ( static_cast<size_t>( H ) * config_.intermediate_size / 8 + 512 );
		}
		const size_t host_bytes = static_cast<size_t>( cold_bytes * 1.01 ) + 40 * 3 * 256 * 200 + ( 256ull << 20 ) + staging * ( expert_tp_ ? 4 : 1 );   // codes (each aligned to 256 B), the swap buffers, a margin
		ENGINE_ASSERT( engine::core::arena_create_pinned( host_arena_, host_bytes ), "DeepseekV41Pipeline: pinned host arena for the cold experts failed" );
	}
	size_t on_host = 0;
	const size_t mark_experts = arena.offset_bytes;   // [mem] (mem_log)
	for ( int l = 0; l < L; ++l ) {
		auto& lw = layers_[l];
		const std::string p = "layers." + std::to_string( l ) + ".ffn.experts.";
		const std::vector<char>& res = resident[l];
		const bool layer_cold = std::any_of( mine_[l].begin(), mine_[l].end(), [&]( int e ) { return !res[e]; } );
		int j = 0;
		while ( j < static_cast<int>( mine_[l].size() ) ) {
			int k = j;
			auto spans_of = [&]( int e ) { int b0, n = 0; if ( expert_tp_ ) expert_slice( e, rank_, &b0, &n ); return n; };
			while ( k < static_cast<int>( mine_[l].size() ) && bits[l][mine_[l][k]] == bits[l][mine_[l][j]] && spans_of( mine_[l][k] ) == spans_of( mine_[l][j] ) ) ++k;
			DeepseekV41ExpertGroup g;
			g.bits = bits[l][mine_[l][j]];
			g.first = ( expert_tp_ ? 0 : rank_ * per_rank ) + j;
			g.count = k - j;
			g.spans = spans_of( mine_[l][j] );
			g.mw = std::make_unique<pod::MoELayerWeights>();
			auto& mw = *g.mw;
			mw.type = lw.gguf_experts ? pod::QuantType::GGUF : lw.fp4_experts ? pod::QuantType::MXFP4 : pod::QuantType::TRELLIS;
			mw.num_local_experts = g.count;
			mw.num_experts = config_.num_experts;
			mw.host_experts = layer_cold;
			mw.top_k = config_.top_k;
			for ( int i = 0; i < g.count; ++i ) {
				const int e = mine_[l][j + i];
				const std::string b = p + std::to_string( e );
				pod::MemoryArena* codes = res[e] ? nullptr : &host_arena_;
				if ( lw.fp4_experts ) {
					// w1 / w3: this rank's output rows, w2: its input columns, in whole 256-wide spans; the codes of a cold expert in host memory
					int s0 = 0, sn = -1;
					if ( expert_tp_ ) expert_slice( e, rank_, &s0, &sn );
					const int b0 = s0 * expert_span_, bn = expert_tp_ ? sn * expert_span_ : -1;
					mw.gate[i] = repo.load_mxfp4( ( b + ".w1" ).c_str(), arena, 1, b0, bn, stream, codes );
					mw.up[i] = repo.load_mxfp4( ( b + ".w3" ).c_str(), arena, 1, b0, bn, stream, codes );
					mw.down[i] = repo.load_mxfp4( ( b + ".w2" ).c_str(), arena, 0, b0, bn, stream, codes );
					need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
					if ( codes ) on_host += expert_bytes[l][e];
					continue;
				}
				if ( lw.gguf_experts ) {
					if ( expert_tp_ ) {
						// w1 / w3: this rank's output rows, w2: its input columns, in whole 256-wide blocks
						int s0 = 0, sn = 0;
						expert_slice( e, rank_, &s0, &sn );
						mw.gate[i] = repo.load_linear_range( ( b + ".w1" ).c_str(), arena, 1, s0 * 16, sn * 16, stream, codes );
						mw.up[i] = repo.load_linear_range( ( b + ".w3" ).c_str(), arena, 1, s0 * 16, sn * 16, stream, codes );
						mw.down[i] = repo.load_linear_range( ( b + ".w2" ).c_str(), arena, 0, s0 * 16, sn * 16, stream, codes );
					}
					else {
						mw.gate[i] = repo.load_linear( ( b + ".w1" ).c_str(), arena, 4, stream, codes );
						mw.up[i] = repo.load_linear( ( b + ".w3" ).c_str(), arena, 4, stream, codes );
						mw.down[i] = repo.load_linear( ( b + ".w2" ).c_str(), arena, 4, stream, codes );
					}
					need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
					if ( codes ) on_host += expert_bytes[l][e];
					continue;
				}
				if ( expert_tp_ ) {
					// w1 / w3: [hidden, intermediate], this rank's output columns; w2: [intermediate, hidden], its input rows
					int s0 = 0, sn = 0;
					expert_slice( e, rank_, &s0, &sn );
					mw.gate[i] = repo.load_linear_range( ( b + ".w1" ).c_str(), arena, 1, s0 * 8, sn * 8, stream, codes );
					mw.up[i] = repo.load_linear_range( ( b + ".w3" ).c_str(), arena, 1, s0 * 8, sn * 8, stream, codes );
					mw.down[i] = repo.load_linear_range( ( b + ".w2" ).c_str(), arena, 0, s0 * 8, sn * 8, stream, codes );
				}
				else {
					mw.gate[i] = repo.load_linear( ( b + ".w1" ).c_str(), arena, g.bits & 15, stream, codes );
					mw.up[i] = repo.load_linear( ( b + ".w3" ).c_str(), arena, ( g.bits >> 4 ) & 15, stream, codes );
					mw.down[i] = repo.load_linear( ( b + ".w2" ).c_str(), arena, ( g.bits >> 8 ) & 15, stream, codes );
				}
				need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
				ENGINE_ASSERT( mw.gate[i].bits == ( g.bits & 15 ) && mw.up[i].bits == ( ( g.bits >> 4 ) & 15 ) && mw.down[i].bits == ( ( g.bits >> 8 ) & 15 ), "DeepseekV41Pipeline: an expert's projections differ from its group's bit widths" );
				scale_device_half( mw.down[i].w2.ptr<backend::half_t>(), static_cast<size_t>( H ), 1.0f / kOutScale, stream );
				if ( codes ) on_host += expert_bytes[l][e];
			}
			engine::modules::MoE::init_device_ptrs( mw, arena, stream );
			mw.heat = dev_alloc<uint32_t>( arena, g.count );
			g.resident.assign( g.count, 1 );
			g.score.assign( g.count, 0 );
			for ( int i = 0; i < g.count; ++i ) g.resident[i] = res[mine_[l][j + i]];
			lw.groups.push_back( std::move( g ) );
			j = k;
		}
		// experts whose widths differ: one launch over all of the rank's experts, each expert's widths in a table
		if ( !expert_tp_ && lw.groups.size() > 1 && runtime::options().merge_expert_groups ) {
			bool mixed = false;
			int bmax = 0;
			for ( auto& g : lw.groups ) {
				const int kg = g.bits & 15, ku = ( g.bits >> 4 ) & 15, kd = ( g.bits >> 8 ) & 15;
				mixed = mixed || kg != ku || ku != kd;
				bmax = std::max( bmax, std::max( kg, std::max( ku, kd ) ) );
			}
			if ( mixed && bmax <= 5 ) {
				int total = 0;
				for ( auto& g : lw.groups ) total += g.count;
				auto m = std::make_unique<pod::MoELayerWeights>();
				m->type = pod::QuantType::TRELLIS;
				m->num_local_experts = total;
				m->top_k = config_.top_k;
				std::vector<uint8_t> tab( 3 * static_cast<size_t>( total ) );
				int off = 0;
				for ( auto& g : lw.groups ) {
					for ( int i = 0; i < g.count; ++i ) {
						m->gate[off + i] = g.mw->gate[i];
						m->up[off + i] = g.mw->up[i];
						m->down[off + i] = g.mw->down[i];
						tab[off + i] = static_cast<uint8_t>( g.bits & 15 );
						tab[total + off + i] = static_cast<uint8_t>( ( g.bits >> 4 ) & 15 );
						tab[2 * total + off + i] = static_cast<uint8_t>( ( g.bits >> 8 ) & 15 );
					}
					off += g.count;
				}
				engine::modules::MoE::init_device_ptrs( *m, arena, stream );
				m->heat = dev_alloc<uint32_t>( arena, total );
				off = 0;
				for ( auto& g : lw.groups ) { g.mw->heat = m->heat + off; off += g.count; }   // the groups' counters are slices of the layer's
				m->bits_dev = dev_alloc<uint8_t>( arena, tab.size(), false );
				backend::memcpy_sync( m->bits_dev, tab.data(), tab.size(), backend::Copy::H2D );
				m->bits_max = bmax;
				lw.merged = std::move( m );
			}
		}
	}
	if ( rank_ == 0 || missing > 0 || runtime::options().mem_log ) {
		constexpr double G = 1073741824.0;
		LOG_INFO( "[RANK %d] deepseek_v41 weights: dense %.2f GiB, expert codes %.2f GiB (%.2f GiB in pinned host memory, %.1f%% resident), arena %.2f / %.2f GiB, missing %d\n",
			rank_, dense_bytes_ / G, code_bytes / G, on_host / G, 100.0 * static_cast<double>( placed ) / std::max<size_t>( code_bytes, 1 ), arena.offset_bytes / G, arena.total_bytes / G, missing );
	}
	if ( cold_bytes > 0 ) {
		LOG_INFO( "[RANK %d] cold experts: %.3f GiB used of the %.3f GiB pinned arena before the swap buffers (frac %.3f)\n", rank_, host_arena_.offset_bytes / 1073741824.0, host_arena_.total_bytes / 1073741824.0, frac );
		for ( int l = 0; l < L; ++l ) {
			for ( auto& g0 : layers_[l].groups ) {
				const pod::LinearWeight* set[3] = { g0.mw->gate, g0.mw->up, g0.mw->down };
				for ( int q = 0; q < 3; ++q ) {
					uint8_t*& stg = swap_staging_[( g0.bits * 32 + g0.spans ) * 4 + q];
					if ( !stg ) stg = static_cast<uint8_t*>( engine::core::arena_alloc( host_arena_, set[q][0].w0.size_bytes(), 256 ) );
				}
			}
		}
	}
	const size_t mark_window = arena.offset_bytes;
	if ( auto_window_ ) {
		// the prefill window: chunks for what the arena holds after the experts, the vision tower's reserve and the margin, the same on every rank
		int n = 1;
		const size_t left = arena.total_bytes - arena.offset_bytes, keep = margin + vision_reserve_ + win_two_bytes_;
		if ( cold_bytes == 0 && left >= keep ) n = static_cast<int>( std::min<size_t>( kAutoWindow, 2 + ( left - keep ) / std::max<size_t>( win_chunk_bytes_, 1 ) ) );
		alloc_window( arena, all_ranks_min( n, tp ) );
	}
	if ( runtime::options().mem_log ) {
		constexpr double M = 1048576.0;
		const size_t dev = mark_window - mark_experts, dev_codes = code_bytes - on_host;
		char win[96] = "";
		if ( auto_window_ ) std::snprintf( win, sizeof( win ), "; prefill window of %d chunks %.0f MiB", window_, ( arena.offset_bytes - mark_window ) / M );
		LOG_INFO( "[mem] rank %d routed experts %.0f MiB: codes %.0f, tables and suh / svh %.0f%s; arena left %.0f MiB\n", rank_, dev / M, dev_codes / M, ( dev - dev_codes ) / M, win,
			( arena.total_bytes - arena.offset_bytes ) / M );
	}
	backend::stream_sync( stream );
	weights_loaded_ = missing == 0;
	return weights_loaded_;
}

void DeepseekV41Pipeline::expert_slice( int expert, int rank, int* begin, int* spans ) const {
	const int total = config_.intermediate_size / expert_span_, tp = config_.tp_size, extra = total % tp;
	auto width = [&]( int r ) { return total / tp + ( ( r - expert % tp + tp ) % tp < extra ? 1 : 0 ); };
	int b = 0;
	for ( int r = 0; r < rank; ++r ) b += width( r );
	*begin = b;
	*spans = width( rank );
}

bool DeepseekV41Pipeline::load_experts_tier( backend::stream_t stream, const std::vector<uint64_t>& heat, int missing ) {
	using engine::modules::ExpertTier;
	auto& repo = *repo_;
	auto& arena = *arena_;
	const int L = config_.num_layers, E = config_.num_experts, tp = config_.tp_size, per_rank = E / tp;
	auto need = [&]( bool ok, const std::string& what ) { if ( !ok ) { LOG_ERROR( "[RANK %d] MISSING: %s\n", rank_, what.c_str() ); ++missing; } };
	static const char* const kParts[3] = { ".w1", ".w3", ".w2" };
	size_t bytes[3] = {};
	for ( int q = 0; q < 3; ++q ) bytes[q] = repo.trellis_bytes( ( std::string( "layers.0.ffn.experts.0" ) + kParts[q] ).c_str() );
	const size_t slot = bytes[0] + bytes[1] + bytes[2];
	// the resident share r of every layer's experts: L r slots per expert plus one layer's cold experts in the prefill staging, within the arena that
	// is left after every local expert's scales (a sixteenth of its codes), the pointer tables and counters, the vision tower's reserve and a margin
	if ( rank_ == 0 ) vision_reserve_ = DeepseekV41VisionTower::arena_bytes( model_dir_.c_str(), runtime::options().max_image_tokens );
	const size_t free_now = arena.total_bytes - arena.offset_bytes;
	const size_t fixed = static_cast<size_t>( L ) * per_rank * ( slot / 16 + 3 * 512 + 16 * sizeof( void* ) ) + vision_reserve_ + ( 256ull << 20 );
	// expert_cache in (0, 1) asks for a share; it is capped at what fits
	const double left = free_now > fixed ? static_cast<double>( free_now - fixed ) : 0.0, layer_bytes = static_cast<double>( per_rank ) * slot;
	const double fit = std::max( 0.0, std::min( 1.0, ( left - layer_bytes ) / ( layer_bytes * std::max( 1, L - 1 ) ) ) );
	double frac = ExpertTier::resident_fraction();
	if ( !( frac > 0.0 && frac < 1.0 ) ) frac = fit;
	else if ( frac > fit ) {
		if ( rank_ == 0 ) LOG_INFO( "[deepseek_v41] expert_cache %.3f does not fit: %.3f of the routed experts resident\n", frac, fit );
		frac = fit;
	}
	const int resident = all_ranks_min( std::max( 1, std::min( per_rank, static_cast<int>( frac * per_rank ) ) ), tp );
	tier_.start( per_rank, static_cast<double>( resident ) / per_rank, bytes, rank_, tp, L, ExpertTier::stream_mode(), host_arena_ );
	tier_.heat_path.clear();   // DeepSeek keeps expert_heat_file by checkpoint expert id: the resident sets come from its counts, and the tier writes none
	tier_.seed.clear();
	const size_t mark_experts = arena.offset_bytes;
	for ( int l = 0; l < L; ++l ) {
		auto& lw = layers_[l];
		const std::string p = "layers." + std::to_string( l ) + ".ffn.experts.";
		std::vector<int> set( per_rank );
		std::iota( set.begin(), set.end(), 0 );
		if ( !heat.empty() ) {
			const uint64_t* h = heat.data() + static_cast<size_t>( l ) * E;
			std::stable_sort( set.begin(), set.end(), [&]( int a, int b ) { return h[mine_[l][a]] > h[mine_[l][b]]; } );
		}
		set.resize( resident );
		std::sort( set.begin(), set.end() );
		DeepseekV41ExpertGroup g;
		g.bits = 2 << 20;
		g.first = rank_ * per_rank;
		g.count = per_rank;
		g.mw = std::make_unique<pod::MoELayerWeights>();
		auto& mw = *g.mw;
		mw.type = pod::QuantType::MXFP4;
		mw.num_local_experts = per_rank;
		mw.num_experts = E;
		mw.top_k = config_.top_k;
		tier_.add_layer( &mw, arena, host_arena_, set );
		mw.host_experts = resident < per_rank;
		lw.tier_layer = l;
		for ( int i = 0; i < per_rank; ++i ) {
			const std::string b = p + std::to_string( mine_[l][i] );
			pod::LinearWeight* dst[3] = { &mw.gate[i], &mw.up[i], &mw.down[i] };
			for ( int q = 0; q < 3; ++q ) {
				pod::MemoryArena ca{};
				tier_.code_arena( l, i, q, ca );
				if ( ExpertTier::stream_mode() ) {
					int fd = -1;
					size_t off = 0, nb = 0;
					ENGINE_ASSERT( repo.file_ref( ( b + kParts[q] + ".weight" ).c_str(), &fd, &off, &nb ), "DeepseekV41Pipeline: expert_stream: tensor not found" );
					tier_.set_source( l, i, q, fd, off, nb );
				}
				*dst[q] = repo.load_mxfp4( ( b + kParts[q] ).c_str(), arena, 1, 0, -1, stream, &ca );
			}
			need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
		}
		engine::modules::MoE::init_device_ptrs( mw, arena, stream );
		mw.heat = dev_alloc<uint32_t>( arena, per_rank );
		g.resident.assign( per_rank, 0 );
		for ( int i : set ) g.resident[i] = 1;
		g.score.assign( per_rank, 0 );
		lw.groups.push_back( std::move( g ) );
	}
	tier_.stage_init( arena );
	if ( rank_ == 0 || missing > 0 || runtime::options().mem_log ) {
		constexpr double G = 1073741824.0;
		LOG_INFO( "[RANK %d] deepseek_v41 weights: dense %.2f GiB, MXFP4 experts in the tier: %d of %d per layer resident (%.2f GiB of codes and scales on the "
			"device), %s, arena %.2f / %.2f GiB, missing %d\n", rank_, dense_bytes_ / G, resident, per_rank, ( arena.offset_bytes - mark_experts ) / G,
			ExpertTier::stream_mode() ? "the others read from the checkpoint before each layer (expert_stream)" : "the others in pinned host memory",
			arena.offset_bytes / G, arena.total_bytes / G, missing );
	}
	if ( auto_window_ ) alloc_window( arena, all_ranks_min( 1, tp ) );
	backend::stream_sync( stream );
	weights_loaded_ = missing == 0;
	return weights_loaded_;
}

void DeepseekV41Pipeline::reset_state( int slot_id ) {
	if ( !keep_.on() ) return;
	backend::set_device( rank_ );
	keep_.reset( slot_id, nullptr );
}

// Option keep: the slot decodes in its predicted set from now on (the residency stays with rebalance_experts, which the set's routes steer)
void DeepseekV41Pipeline::keep_select( int slot_id, backend::stream_t stream ) {
	if ( !keep_.on() ) return;
	backend::set_device( rank_ );
	keep_.select( slot_id, stream );
	if ( runtime::options().expert_log && rank_ == 0 ) LOG_INFO( "[keep rank 0] slot %d: set %016llx\n", slot_id, static_cast<unsigned long long>( keep_.set_hash( slot_id ) ) );
}

bool DeepseekV41Pipeline::rebalance_experts( backend::stream_t stream ) {
	if ( !weights_loaded_ || !host_arena_.base_ptr ) return false;
	backend::set_device( rank_ );
	backend::stream_sync( stream );
	const int L = config_.num_layers, E = config_.num_experts;
	const int cap_swaps = runtime::options().expert_swaps;
	const size_t budget = static_cast<size_t>( std::max( 1, runtime::options().expert_swap_mib ) ) << 20;
	const double cap_w = std::min( 100, std::max( 0, runtime::options().expert_history_pct ) ) / 100.0;
	const uint64_t margin = static_cast<uint64_t>( std::max( 0, runtime::options().expert_swap_margin ) );
	int moved = 0;
	for ( int l = 0; l < L; ++l ) {
		auto& groups = layers_[l].groups;
		if ( groups.empty() || groups[0].mw->heat == nullptr ) continue;
		const int first0 = groups[0].first;
		// drain the counters: what expert_heat took meanwhile (pending_) plus what the kernels counted since
		std::vector<uint32_t> cnt;
		double s_sum = 0.0, t_sum = 0.0;
		bool any_cold = false;
		for ( auto& g : groups ) {
			cnt.assign( g.count, 0 );
			backend::memcpy_sync( cnt.data(), g.mw->heat, static_cast<size_t>( g.count ) * sizeof( uint32_t ), backend::Copy::D2H );
			backend::memset_sync( g.mw->heat, 0, static_cast<size_t>( g.count ) * sizeof( uint32_t ) );
			for ( int i = 0; i < g.count; ++i ) {
				const size_t at = static_cast<size_t>( l ) * E + mine_[l][g.first - first0 + i];
				heat_total_[at] += cnt[i];
				const uint64_t n = static_cast<uint64_t>( cnt[i] ) + pending_[at];
				pending_[at] = 0;
				window_routes_ += n;
				if ( g.resident[i] ) window_hits_ += n; else any_cold = true;
				g.score[i] = g.score[i] / 2 + n;
				s_sum += static_cast<double>( g.score[i] );
				t_sum += static_cast<double>( heat_total_[at] );
			}
		}
		if ( !any_cold ) continue;
		// the decision blends the recent windows with the layer's long-run counts (as ExpertTier)
		const double w = ( s_sum > 0.0 && t_sum > 0.0 ) ? cap_w * t_sum / ( t_sum + 4.0 * s_sum ) : 0.0;
		size_t spent = 0;
		int done = 0;
		for ( auto& g : groups ) {
			if ( g.mw->type == pod::QuantType::MXFP4 ) continue;   // its swaps would move the codes alone (the table's scale rows stay): not taken
			std::vector<uint64_t> eff( g.count );
			for ( int i = 0; i < g.count; ++i ) {
				const double t = static_cast<double>( heat_total_[static_cast<size_t>( l ) * E + mine_[l][g.first - first0 + i]] );
				eff[i] = w > 0.0 ? static_cast<uint64_t>( ( 1.0 - w ) * static_cast<double>( g.score[i] ) + w * t * s_sum / t_sum + 0.5 ) : g.score[i];
			}
			const size_t part_of[3] = { g.mw->gate[0].w0.size_bytes(), g.mw->up[0].w0.size_bytes(), g.mw->down[0].w0.size_bytes() };   // the projections' widths may differ
			const size_t swap_bytes = 2 * ( part_of[0] + part_of[1] + part_of[2] );
			while ( true ) {
				if ( cap_swaps >= 0 ? done >= cap_swaps : ( done > 0 && spent + swap_bytes > budget / static_cast<size_t>( L ) ) ) break;
				int hot = -1, cool = -1;   // the hottest cold expert, the coldest resident one
				for ( int i = 0; i < g.count; ++i ) {
					if ( !g.resident[i] ) { if ( hot < 0 || eff[i] > eff[hot] ) hot = i; }
					else if ( cool < 0 || eff[i] < eff[cool] ) cool = i;
				}
				if ( hot < 0 || cool < 0 || eff[hot] < eff[cool] + eff[cool] / 2 + margin ) break;
				pod::LinearWeight* set[3] = { g.mw->gate, g.mw->up, g.mw->down };
				void** table = static_cast<void**>( g.mw->device_ptrs );
				const size_t rows_per_part = g.mw->type == pod::QuantType::GGUF ? 1 : 3;   // a trellis table holds codes, suh and svh per projection, a GGUF one the blocks
				for ( int p = 0; p < 3; ++p ) {
					uint8_t* dev = const_cast<uint8_t*>( static_cast<const uint8_t*>( set[p][cool].w0.data ) );
					uint8_t* host = const_cast<uint8_t*>( static_cast<const uint8_t*>( set[p][hot].w0.data ) );
					const size_t part = part_of[p];
					ENGINE_ASSERT( set[p][cool].w0.size_bytes() == part && set[p][hot].w0.size_bytes() == part, "DeepseekV41Pipeline::rebalance_experts: code sizes differ within a bit width" );
					uint8_t*& stg = swap_staging_[( g.bits * 32 + g.spans ) * 4 + p];
					backend::memcpy_sync( stg, dev, part, backend::Copy::D2H );
					backend::memcpy_sync( dev, host, part, backend::Copy::H2D );
					set[p][cool].w0.data = stg;     // the resident expert's bytes now sit in the staging buffer, the hot expert's in its device buffer
					set[p][hot].w0.data = dev;
					stg = host;
					void* nh = dev; void* nc = set[p][cool].w0.data;
					backend::memcpy_sync( table + rows_per_part * p * g.count + hot, &nh, sizeof( void* ), backend::Copy::H2D );
					backend::memcpy_sync( table + rows_per_part * p * g.count + cool, &nc, sizeof( void* ), backend::Copy::H2D );
					if ( layers_[l].merged ) {   // the layer's table follows
						void** mt = static_cast<void**>( layers_[l].merged->device_ptrs );
						const size_t total = layers_[l].merged->num_local_experts, off = g.first - first0;
						backend::memcpy_sync( mt + static_cast<size_t>( 3 * p ) * total + off + hot, &nh, sizeof( void* ), backend::Copy::H2D );
						backend::memcpy_sync( mt + static_cast<size_t>( 3 * p ) * total + off + cool, &nc, sizeof( void* ), backend::Copy::H2D );
					}
				}
				g.resident[hot] = 1;
				g.resident[cool] = 0;
				spent += swap_bytes;
				++done;
				++swaps_;
			}
		}
		moved += done;
	}
	if ( runtime::options().expert_log ) {
		LOG_INFO( "[experts rank %d] window hit rate %.3f over %llu routes, %d swaps (%llu total)\n", rank_, window_routes_ ? static_cast<double>( window_hits_ ) / window_routes_ : 1.0,
			static_cast<unsigned long long>( window_routes_ ), moved, static_cast<unsigned long long>( swaps_ ) );
	}
	window_routes_ = window_hits_ = 0;
	++rebalances_;
	return true;
}

void DeepseekV41Pipeline::embed_tokens( const int* token_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= pod::MAX_ROWS, "DeepseekV41Pipeline::embed_tokens: count out of range" );
	backend::set_device( rank_ );
	pending_tokens_.assign( token_ids, token_ids + count );
	img_rows_.assign( count, 0 );
	embed_rows_.shape[0] = count;
	if ( rank_ == 0 ) {
		backend::memcpy_async( d_token_ids_, token_ids, count * sizeof( int ), backend::Copy::H2D, stream );
		engine::modules::Embedding::forward( embed_table_, d_token_ids_, count, embed_rows_, stream );
	}
	else {
		backend::memset_async( embed_rows_.data, 0, embed_rows_.size_bytes(), stream );
	}
	if ( ring_ ) ring_->all_reduce( embed_rows_, stream );
}

// Host side of the Engram lookups: each row's compressed id joins its slot's history, its n-gram hashes pick rows of the two tables
// (FP8 with power-of-two block scales, read through the checkpoint mapping), dequantized to FP16 and uploaded
void DeepseekV41Pipeline::engram_prepare( const pod::BatchRows& rows, backend::stream_t stream, int chunk, bool upload, int phases ) {
	auto tick = std::chrono::steady_clock::now();
	auto lap = [&]( int slot ) {
		const auto now = std::chrono::steady_clock::now();
		eg_.t_ms[slot] += std::chrono::duration<double, std::milli>( now - tick ).count();
		tick = now;
	};
	const int m = ( phases & 1 ) ? rows.count : eg_.rows_c[chunk];
	std::vector<int64_t>& idx = eg_.idx[chunk];
	if ( phases & 1 ) ENGINE_ASSERT( static_cast<int>( pending_tokens_.size() ) == m, "DeepseekV41Pipeline: embed_tokens and forward disagree on the row count" );
	const int N = eg_.ngram, NH = eg_.heads, D = eg_.dim, nb = D / eg_.block;
	const int per = ( N - 1 ) * NH;   // table rows per position and Engram layer
	const size_t cols = static_cast<size_t>( per ) * D;
	backend::half_t* const host_rows = eg_.host_rows + static_cast<size_t>( chunk ) * 2 * pod::MAX_ROWS * cols;   // this chunk's region
	// 1. hashes (the history is updated row by row, so a chunk sees its own earlier rows)
	if ( phases & 1 ) {
	eg_.rows_c[chunk] = m;
	if ( phases == 1 ) {   // a window: where this chunk's rows start in the window's staging
		if ( chunk == 0 ) { eg_.win_slot = rows.slot[0]; eg_.win_from = rows.pos[0]; eg_.chunk_off[0] = 0; eg_.win_key = stage_key( nullptr, 0 ); }
		else eg_.chunk_off[chunk] = eg_.chunk_off[chunk - 1] + eg_.rows_c[chunk - 1];
	}
	idx.resize( static_cast<size_t>( m ) * eg_.layers * per );
	for ( int r = 0; r < m; ++r ) {
		const int s = rows.slot[r], pos = rows.pos[r];
		const int tok = pending_tokens_[r];
		eg_.hist[s][pos] = ( r < static_cast<int>( img_rows_.size() ) && img_rows_[r] ) ? -1 : ( tok >= 0 && tok < eg_.vocab ) ? eg_.token_map[tok] : eg_.pad;   // -1: an image token, dead
		int64_t toks[8];
		bool blocked = false;   // the look-back stops at the start of the sequence and at a dead token: from there on every term is the pad id
		for ( int k = 0; k < N; ++k ) {
			const int hv = pos - k >= 0 ? eg_.hist[s][pos - k] : -1;
			blocked = blocked || hv < 0;
			toks[k] = blocked ? eg_.pad : hv;
		}
		engram_hash( toks, idx.data() + static_cast<size_t>( r ) * eg_.layers * per );
	}
	if ( phases == 1 ) eg_.win_key = stage_key( idx.data(), idx.size(), eg_.win_key );
	// 2. the rows' pages are requested all at once (the tables are far larger than the page cache: a miss is an NVMe read, and serial
	// faults cost ~1 ms each; asked together they overlap)
	const uintptr_t pg = static_cast<uintptr_t>( eg_.page );
	auto advise = [this, &idx, pg, per, D, nb]() {
		for ( size_t k = 0; k < idx.size(); ++k ) {
			const int e = static_cast<int>( ( k / per ) % eg_.layers );
			const size_t rb = eg_.row_bytes;
			const uintptr_t w = reinterpret_cast<uintptr_t>( eg_.table[e] + static_cast<size_t>( idx[k] ) * rb );
			madvise( reinterpret_cast<void*>( w & ~( pg - 1 ) ), ( ( w + rb - 1 ) & ~( pg - 1 ) ) - ( w & ~( pg - 1 ) ) + pg, MADV_WILLNEED );
		}
	};
	if ( phases == 3 ) advise();                       // one forward (decode, a short chunk): every rank requests its pages; a window reads its rows through engram_stage_start
	}
	lap( 0 );
	if ( !( phases & 2 ) ) return;
	std::shared_ptr<EngramStage> stage;   // a window: the rows rank 0 read ahead
	if ( phases == 2 ) stage = stage_wait( eg_.win_slot, eg_.win_from, eg_.win_key );
	lap( 1 );
	// 3. gather and dequantize (FP8 with a power-of-two scale per block)
	for ( int r = 0; r < m; ++r ) {
		for ( int e = 0; e < eg_.layers; ++e ) {
			backend::half_t* dst = host_rows + ( static_cast<size_t>( e ) * pod::MAX_ROWS + r ) * cols;
			for ( int c = 0; c < per; ++c ) {
				const int64_t row = idx[( static_cast<size_t>( r ) * eg_.layers + e ) * per + c];
				const uint8_t* w = stage ? stage->raw.data() + ( ( ( static_cast<size_t>( eg_.chunk_off[chunk] ) + r ) * eg_.layers + e ) * per + c ) * eg_.row_bytes
				                         : eg_.table[e] + static_cast<size_t>( row ) * eg_.row_bytes;
				backend::half_t* o = dst + static_cast<size_t>( c ) * D;
				if ( eg_.iq4nl ) {
					// blocks of 32: an FP16 scale, then 16 bytes whose low nibbles are values 0..15 and high nibbles 16..31 (indices into the IQ4_NL grid)
					static constexpr int8_t kGrid[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
					for ( int b = 0; b < D / 32; ++b ) {
						const uint8_t* blk = w + static_cast<size_t>( b ) * 18;
						backend::half_t dh;
						std::memcpy( &dh, blk, sizeof( dh ) );
						const float d = backend::to_float( dh );
						for ( int j = 0; j < 16; ++j ) {
							o[b * 32 + j] = backend::from_float_half( d * kGrid[blk[2 + j] & 15] );
							o[b * 32 + 16 + j] = backend::from_float_half( d * kGrid[blk[2 + j] >> 4] );
						}
					}
					continue;
				}
				const uint8_t* sc = eg_.scale[e] + static_cast<size_t>( row ) * nb;
#if defined(__x86_64__)
				if ( g_avx2 ) {
					dequant_row_avx2( w, sc, nb, eg_.block, eg_.e4m3, reinterpret_cast<uint16_t*>( o ) );
					static bool checked = false;   // the first row once: the vector path must equal the scalar one bit for bit
					if ( !checked ) {
						checked = true;
						for ( int b = 0; b < nb; ++b ) {
							const float f = std::ldexp( 1.0f, static_cast<int>( sc[b] ) - 127 );
							for ( int d = b * eg_.block; d < ( b + 1 ) * eg_.block; ++d ) {
								const backend::half_t ref = backend::from_float_half( eg_.e4m3[w[d]] * f );
								ENGINE_ASSERT( std::memcmp( &ref, &o[d], sizeof( ref ) ) == 0, "Engram dequantizer: the AVX2 path differs from the scalar one" );
							}
						}
					}
					continue;
				}
#endif
				for ( int b = 0; b < nb; ++b ) {
					const float f = std::ldexp( 1.0f, static_cast<int>( sc[b] ) - 127 );
					for ( int d = b * eg_.block; d < ( b + 1 ) * eg_.block; ++d ) o[d] = backend::from_float_half( eg_.e4m3[w[d]] * f );
				}
			}
		}
	}
	lap( 2 );
	if ( !upload ) return;
	for ( int e = 0; e < eg_.layers; ++e ) {
		backend::memcpy_async( e_rows_[e].data, host_rows + static_cast<size_t>( e ) * pod::MAX_ROWS * cols, static_cast<size_t>( m ) * cols * sizeof( backend::half_t ),
			backend::Copy::H2D, stream );
	}
}

// A DFly2 draft step knows the token of one more row of the block: its n-gram's table rows are requested now, while the GPU runs the step, so the verify
// forward finds the pages resident (the row is written to the history as that forward writes it, so a rejected draft leaves nothing to undo)
void DeepseekV41Pipeline::engram_hint( int slot, int pos, int token ) {
	if ( eg_.layers == 0 || eg_.hist.empty() || slot < 0 || slot >= static_cast<int>( eg_.hist.size() ) || pos < 0 || pos >= config_.max_seq ) return;
	const int N = eg_.ngram, NH = eg_.heads, per = ( N - 1 ) * NH;
	eg_.hist[slot][pos] = ( token >= 0 && token < eg_.vocab ) ? eg_.token_map[token] : eg_.pad;
	int64_t toks[8];
	bool blocked = false;
	for ( int k = 0; k < N; ++k ) {
		const int hv = pos - k >= 0 ? eg_.hist[slot][pos - k] : -1;
		blocked = blocked || hv < 0;
		toks[k] = blocked ? eg_.pad : hv;
	}
	std::vector<int64_t> idx( static_cast<size_t>( eg_.layers ) * per );
	engram_hash( toks, idx.data() );
	const uintptr_t pg = static_cast<uintptr_t>( eg_.page );
	for ( size_t k = 0; k < idx.size(); ++k ) {
		const int e = static_cast<int>( k / per );
		const size_t rb = eg_.row_bytes;
		const uintptr_t w = reinterpret_cast<uintptr_t>( eg_.table[e] + static_cast<size_t>( idx[k] ) * rb );
		madvise( reinterpret_cast<void*>( w & ~( pg - 1 ) ), ( ( w + rb - 1 ) & ~( pg - 1 ) ) - ( w & ~( pg - 1 ) ) + pg, MADV_WILLNEED );
	}
}

// The table rows of one position from its N compressed ids (the rolling hash of the n-grams, one prime and offset per head)
void DeepseekV41Pipeline::engram_hash( const int64_t* toks, int64_t* out ) const {
	const int N = eg_.ngram, NH = eg_.heads, per = ( N - 1 ) * NH;
	for ( int e = 0; e < eg_.layers; ++e ) {
		int64_t rolling = toks[0] * eg_.mult[static_cast<size_t>( e ) * N];
		for ( int i = 1; i < N; ++i ) {
			rolling ^= toks[i] * eg_.mult[static_cast<size_t>( e ) * N + i];
			for ( int h = 0; h < NH; ++h ) {
				const size_t c = static_cast<size_t>( i - 1 ) * NH + h;
				out[static_cast<size_t>( e ) * per + c] = rolling % eg_.primes[static_cast<size_t>( e ) * per + c] + eg_.offsets[static_cast<size_t>( e ) * per + c];
			}
		}
	}
}

// Rank 0, once the history of the window's rows is set: the table rows of this window (when the window before did not already ask for them) and,
// from the hint, of the next one are read into shared staging on a thread, a queue of 96 reads deep. The ranks wait for their window's staging
// at the layer that needs it, and dequantize from it.
void DeepseekV41Pipeline::engram_stage_start( const pod::BatchRows* chunks, int n ) {
	if ( eg_.fetcher.joinable() ) eg_.fetcher.join();
	const int N = eg_.ngram, NH = eg_.heads, per = ( N - 1 ) * NH, D = eg_.dim, L = eg_.layers;
	const int slot = chunks[0].slot[0], from = chunks[0].pos[0];
	std::vector<std::shared_ptr<EngramStage>> todo;
	if ( !stage_find( slot, from, eg_.win_key ) ) {
		auto s = std::make_shared<EngramStage>();
		s->slot = slot;
		s->from = from;
		s->key = eg_.win_key;
		for ( int c = 0; c < n; ++c ) s->idx.insert( s->idx.end(), eg_.idx[c].begin(), eg_.idx[c].begin() + static_cast<size_t>( eg_.rows_c[c] ) * L * per );
		s->rows = static_cast<int>( s->idx.size() / ( static_cast<size_t>( L ) * per ) );
		stage_add( s );
		todo.push_back( s );
	}
	if ( hint_tokens_ != nullptr && hint_count_ > 0 ) {
		const int pos0 = hint_pos0_, count = hint_count_, slot2 = hint_slot_;
		auto s = std::make_shared<EngramStage>();
		s->slot = slot2;
		s->from = pos0;
		s->rows = count;
		s->idx.resize( static_cast<size_t>( count ) * L * per );
		std::vector<int> comp( N - 1 + count );   // the compressed ids of positions pos0 - (N - 1) .. pos0 + count - 1
		for ( int j = 0; j < N - 1; ++j ) { const int p = pos0 - ( N - 1 ) + j; comp[j] = p >= 0 ? eg_.hist[slot2][p] : -1; }
		for ( int j = 0; j < count; ++j ) { const int tok = hint_tokens_[j]; comp[N - 1 + j] = ( tok >= 0 && tok < eg_.vocab ) ? eg_.token_map[tok] : eg_.pad; }
		for ( int r = 0; r < count; ++r ) {
			int64_t toks[8];
			bool blocked = false;
			for ( int k = 0; k < N; ++k ) {
				const int hv = pos0 + r - k >= 0 ? comp[N - 1 + r - k] : -1;
				blocked = blocked || hv < 0;
				toks[k] = blocked ? eg_.pad : hv;
			}
			engram_hash( toks, s->idx.data() + static_cast<size_t>( r ) * L * per );
		}
		s->key = stage_key( s->idx.data(), s->idx.size() );
		if ( !stage_find( slot2, pos0, s->key ) ) {   // (the same rows already staged, or being read)
			stage_add( s );
			todo.push_back( s );
		}
	}
	if ( todo.empty() ) return;
	const int fds[2] = { eg_.fd[0], eg_.fd[1] };
	const size_t offs[2] = { eg_.toff[0], eg_.toff[1] };
	const cpu_set_t io = engram_io_cpus( config_.tp_size );
	const int row_bytes = static_cast<int>( eg_.row_bytes );
	eg_.fetcher = std::thread( [todo, fds, offs, L, per, row_bytes, io]() {
		if ( CPU_COUNT( &io ) > 0 ) pthread_setaffinity_np( pthread_self(), sizeof io, &io );   // the read threads it starts inherit this
		for ( const auto& s : todo ) fetch_stage( s, fds, offs, L, per, row_bytes );
	} );
}

void DeepseekV41Pipeline::sync_image_flags( backend::stream_t stream ) {
	const bool any = std::any_of( img_rows_.begin(), img_rows_.end(), []( char c ) { return c != 0; } );
	if ( !any && !img_flag_dirty_ ) return;
	std::vector<uint8_t> flags( pod::MAX_ROWS, 0 );
	for ( size_t r = 0; r < img_rows_.size() && r < flags.size(); ++r ) flags[r] = img_rows_[r] ? 1 : 0;
	backend::memcpy_async( d_img_flag_, flags.data(), flags.size(), backend::Copy::H2D, stream );
	img_flag_dirty_ = any;
}

bool DeepseekV41Pipeline::load_vision( const char* model_dir, backend::stream_t stream ) {
	if ( rank_ != 0 || runtime::options().max_image_tokens <= 0 ) return false;
	backend::set_device( rank_ );
	return vision_.load( model_dir, *arena_, runtime::options().max_image_tokens, stream );
}

bool DeepseekV41Pipeline::encode_image( const engine::loader::PreparedImage& image, std::vector<backend::half_t>* out, backend::stream_t stream ) {
	if ( rank_ != 0 || !vision_.loaded() ) return false;
	backend::set_device( rank_ );
	return vision_.encode( image, out, stream );
}

// Overwrites embedded rows (replicated on every rank after the embedding all-reduce) before the hyper-connection streams start
bool DeepseekV41Pipeline::inject_embeddings( const backend::half_t* host_rows, int dst_row, int rows, backend::stream_t stream ) {
	ENGINE_ASSERT( dst_row >= 0 && rows >= 1 && dst_row + rows <= pod::MAX_ROWS && dst_row + rows <= static_cast<int>( img_rows_.size() ), "DeepseekV41Pipeline::inject_embeddings: rows out of range" );
	backend::set_device( rank_ );
	const size_t row_bytes = static_cast<size_t>( config_.hidden_size ) * sizeof( backend::half_t );
	backend::memcpy_async( embed_rows_.ptr<char>() + static_cast<size_t>( dst_row ) * row_bytes, host_rows, static_cast<size_t>( rows ) * row_bytes, backend::Copy::H2D, stream );
	for ( int r = dst_row; r < dst_row + rows; ++r ) img_rows_[r] = 1;
	return true;
}

void DeepseekV41Pipeline::engram_project( const DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	hess_.accumulate( static_cast<int>( &lw - layers_.data() ), 5, e_rows_[lw.engram].data, static_cast<int>( e_rows_[lw.engram].shape[1] ), m, stream );
	if ( !e_split_ ) {
		engine::modules::Linear::forward( e_rows_[lw.engram], lw.e_wkv, e_kv_, stream );
		return;
	}
	const size_t row = static_cast<size_t>( 5 ) * config_.hidden_size, cols = row / static_cast<size_t>( config_.tp_size );
	e_kv_part_.shape[0] = m;
	engine::modules::Linear::forward( e_rows_[lw.engram], lw.e_wkv, e_kv_part_, stream );
	backend::memset_async( e_kv_.data, 0, static_cast<size_t>( m ) * row * sizeof( backend::half_t ), stream );
	backend::memcpy2d_async( e_kv_.ptr<backend::half_t>() + rank_ * cols, row * sizeof( backend::half_t ), e_kv_part_.data, cols * sizeof( backend::half_t ),
		cols * sizeof( backend::half_t ), static_cast<size_t>( m ), backend::Copy::D2D, stream );
	const int per = static_cast<int>( engine::comm::kAllReduceBytes / ( row * sizeof( backend::half_t ) ) );   // rows a call takes
	for ( int r0 = 0; r0 < m; r0 += per ) {
		pod::TensorView part = pod::make_tensor_2d( e_kv_.ptr<backend::half_t>() + static_cast<size_t>( r0 ) * row, pod::DType::FP16, std::min( per, m - r0 ), static_cast<int>( row ) );
		ring_->all_reduce( part, stream );
	}
}

// The MoE scratch for a window of n chunks and the window's per-chunk buffers (the first chunk uses the forward's own)
void DeepseekV41Pipeline::alloc_window( pod::MemoryArena& arena, int n, bool quiet ) {
	const int R = pod::MAX_ROWS, H = config_.hidden_size;
	void* const gguf_ws = moe_scratch_.gguf_ws;   // allocated with the experts (their size does not depend on the rows)
	void* const fp4_ws = moe_scratch_.fp4_ws;
	window_ = n;
	const size_t window_mark = arena.offset_bytes;
	moe_scratch_ = engine::modules::MoE::alloc_scratch( arena, max_group_, config_.top_k, H, config_.intermediate_size, R * window_, false );
	if ( window_ > 1 ) {
		win_.resize( window_ );
		for ( int c = 0; c < window_; ++c ) {
			WinChunk& w = win_[c];
			w.streams = c == 0 ? streams_.data : static_cast<void*>( dev_alloc<float>( arena, static_cast<size_t>( 4 ) * R * H, false ) );
			w.pre[0] = c == 0 ? pre_[0] : dev_alloc<float>( arena, 4 * R, false );
			w.pre[1] = c == 0 ? pre_[1] : dev_alloc<float>( arena, 4 * R, false );
			w.post = c == 0 ? mhc_post_.ptr<float>() : dev_alloc<float>( arena, 4 * R, false );
			w.comb = c == 0 ? mhc_comb_.ptr<float>() : dev_alloc<float>( arena, static_cast<size_t>( 16 ) * R, false );
			w.sel = c == 0 ? idx_sel_ : dev_alloc<int>( arena, static_cast<size_t>( R ) * DSV4::TOPK, false );
			w.nsel = c == 0 ? idx_nsel_ : dev_alloc<int>( arena, R, false );
			w.cand = c == 0 ? idx_cand_ : dev_alloc<uint8_t>( arena, static_cast<size_t>( R ) * cand_row_bytes_, false );
		}
		win_norm_ = dev_tensor( arena, pod::DType::FP16, R * window_, H );
		win_moe_out_ = dev_tensor( arena, pod::DType::FP16, R * window_, H );
		win_moe_tmp_ = dev_tensor( arena, pod::DType::FP16, R * window_, H );
		win_topk_idx_ = dev_alloc<int>( arena, static_cast<size_t>( R ) * window_ * config_.top_k, false );
		win_topk_w_ = dev_alloc<backend::half_t>( arena, static_cast<size_t>( R ) * window_ * config_.top_k, false );
		if ( rank_ == 0 && !quiet ) LOG_INFO( "[deepseek_v41] prefill window of %d chunks: %.2f GiB per rank\n", window_, ( arena.offset_bytes - window_mark ) / 1073741824.0 );
	}
	moe_scratch_.gguf_ws = gguf_ws;
	moe_scratch_.fp4_ws = fp4_ws;
}

void DeepseekV41Pipeline::set_rows( int m ) {
	for ( pod::TensorView* t : { &embed_rows_, &norm_x_, &collapsed_, &attn_out_, &moe_out_, &moe_tmp_, &sh_out_, &qr_, &qr_n_, &q_, &kv_, &kv_n_, &ckv_, &csc_,
			&latent_, &kraw_, &qi_, &wi_, &woa_cat_, &sh_g_, &sh_u_, &sh_i_, &e_kv_, &e_rows_[0], &e_rows_[1] } )
		t->shape[0] = m;
}

DSPool DeepseekV41Pipeline::comp_pool_of( size_t i ) const {
	DSPool p;
	p.slot_rows = static_cast<size_t>( src_cap_[i] );
	if ( kv_pool_tokens_ > 0 ) {
		p.table = d_kv_table_;
		p.per_slot = kv_pages_per_slot_;
		p.shift = src_shift_[i];
	}
	return p;
}

DSPool DeepseekV41Pipeline::idx_pool_of( size_t i ) const {
	return comp_pool_of( i );   // the index keys have the entries' addressing
}

bool DeepseekV41Pipeline::reserve_tokens( int slot_id, int tokens ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "DeepseekV41Pipeline::reserve_tokens: slot out of range" );
	if ( kv_pool_tokens_ == 0 ) return true;
	const int need = ( std::min( tokens, config_.max_seq ) + ( 1 << kKvPageShift ) - 1 ) >> kKvPageShift;
	int& have = kv_slot_pages_[slot_id];
	if ( need <= have ) return true;
	if ( static_cast<int>( kv_free_.size() ) < need - have ) return false;
	for ( ; have < need; ++have ) {
		kv_table_[static_cast<size_t>( slot_id ) * kv_pages_per_slot_ + have] = kv_free_.back();
		kv_free_.pop_back();
	}
	kv_dirty_ = true;
	return true;
}

void DeepseekV41Pipeline::release_tokens( int slot_id ) {
	ENGINE_ASSERT( slot_id >= 0 && slot_id < config_.max_slots, "DeepseekV41Pipeline::release_tokens: slot out of range" );
	if ( kv_pool_tokens_ == 0 ) return;
	// highest page first, so a slot that starts again takes the pool's lowest pages in order
	for ( int i = kv_slot_pages_[slot_id] - 1; i >= 0; --i ) {
		const size_t at = static_cast<size_t>( slot_id ) * kv_pages_per_slot_ + i;
		kv_free_.push_back( kv_table_[at] );
		kv_table_[at] = 0;
	}
	kv_slot_pages_[slot_id] = 0;
	kv_dirty_ = true;
}

// Pages for the rows about to run, and the table on the device
void DeepseekV41Pipeline::kv_prepare( const pod::BatchRows& rows, backend::stream_t stream ) {
	if ( kv_pool_tokens_ == 0 ) return;
	for ( int r = 0; r < rows.count; ++r )
		ENGINE_ASSERT( reserve_tokens( rows.slot[r], rows.pos[r] + 1 ), "DeepseekV41Pipeline: the shared token pool (option kv_pool) is full" );
	if ( !kv_dirty_ ) return;
	backend::memcpy_async( d_kv_table_, kv_table_.data(), kv_table_.size() * sizeof( int ), backend::Copy::H2D, stream );
	kv_dirty_ = false;
}

// [e0, e0 + n) of a source's entries as runs inside one page: fn( first entry, count, entry in the layer's array )
template <typename F>
void DeepseekV41Pipeline::for_pool_runs( size_t src, int slot_id, size_t e0, size_t n, F&& fn ) const {
	// (the host's copy of the page table: the pool's table pointer is a device address)
	const size_t page = kv_pool_tokens_ > 0 ? size_t( 1 ) << src_shift_[src] : n;
	for ( size_t e = e0; e < e0 + n; ) {
		const size_t run = kv_pool_tokens_ > 0 ? std::min( e0 + n - e, page - ( e & ( page - 1 ) ) ) : n;
		const size_t at = kv_pool_tokens_ > 0 ? ( static_cast<size_t>( kv_table_[static_cast<size_t>( slot_id ) * kv_pages_per_slot_ + ( e >> src_shift_[src] )] ) << src_shift_[src] ) + ( e & ( page - 1 ) )
			: static_cast<size_t>( slot_id ) * src_cap_[src] + e;
		fn( e, run, at );
		e += run;
	}
}

void DeepseekV41Pipeline::forward( const pod::BatchRows& rows, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_, "DeepseekV41Pipeline::forward: weights not loaded" );
	ENGINE_ASSERT( rows.count >= 1 && rows.count <= pod::MAX_ROWS, "DeepseekV41Pipeline::forward: row count out of range" );
	backend::set_device( rank_ );
	for ( int r = 0; r < rows.count; ++r ) {
		ENGINE_ASSERT( rows.slot[r] >= 0 && rows.slot[r] < config_.max_slots, "DeepseekV41Pipeline::forward: slot out of range" );
		ENGINE_ASSERT( rows.pos[r] >= 0 && rows.pos[r] < config_.max_seq, "DeepseekV41Pipeline::forward: position out of range" );
	}
	kv_prepare( rows, stream );
	const int m = rows.count;
	key_hint_ = rows.pos[m - 1] + 1;
	lm_mode_ = ( m > pod::MAX_BATCH || ( steer_.capturing() && rows.logits_mode == pod::BatchRows::LOGITS_NONE ) ) ? rows.logits_mode : pod::BatchRows::LOGITS_ALL;   // a probe runs eagerly, so its blocks may skip the head (decode-size blocks otherwise compute every row's logits, which the cluster samples)
	last_rows_ = lm_mode_ == pod::BatchRows::LOGITS_NONE ? 0 : lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : m;
	ENGINE_ASSERT( last_rows_ <= logit_rows_, "DeepseekV41Pipeline::forward: more logit rows than the buffer holds" );
	set_rows( m );
	tap_floor_ = m > pod::MAX_BATCH ? std::max( 0, rows.pos[m - 1] - DSV4::WINDOW + 1 ) : 0;   // decode blocks never wrap the tap ring (and run from a graph)
	cur_rows_ = &rows;
	trunc_k0_ = trunc_from( rows );
	ENGINE_ASSERT( trunc_k0_ < m || lm_mode_ == pod::BatchRows::LOGITS_NONE, "DeepseekV41Pipeline::forward: a truncated chunk dropped the row that wants logits" );
	const auto tf0 = std::chrono::steady_clock::now();
	sync_image_flags( stream );
	engram_prepare( rows, stream );
	const auto tf1 = std::chrono::steady_clock::now();
	backend::memcpy_async( d_rows_, &rows, rows.upload_bytes(), backend::Copy::H2D, stream );
	if ( steer_.capturing() ) forward_body( m, stream );   // a probe: the capture list is host state a graph would freeze
	else graphs_.run( m, stream, [&]( backend::stream_t s ) { forward_body( m, s ); } );
	if ( m <= pod::MAX_BATCH && runtime::options().spec_profile ) {
		const auto tf2 = std::chrono::steady_clock::now();
		dec_eg_ms_ += std::chrono::duration<double, std::milli>( tf1 - tf0 ).count();
		dec_launch_ms_ += std::chrono::duration<double, std::milli>( tf2 - tf1 ).count();
		++dec_calls_;
	}
}

void DeepseekV41Pipeline::forward_window( const int* tokens, const pod::BatchRows* chunks, int n, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_ && window_ > 1 && n >= 1 && n <= window_, "DeepseekV41Pipeline::forward_window: no window configured" );
	backend::set_device( rank_ );
	const int H = config_.hidden_size, R = pod::MAX_ROWS, K = config_.top_k;
	const size_t row_bytes = static_cast<size_t>( H ) * sizeof( backend::half_t );
	const size_t ecols = static_cast<size_t>( eg_.heads ) * ( eg_.ngram - 1 ) * eg_.dim;
	int off[17] = {};
	for ( int c = 0; c < n; ++c ) {
		ENGINE_ASSERT( chunks[c].count > pod::MAX_BATCH && chunks[c].count <= R, "DeepseekV41Pipeline::forward_window: chunk size out of range" );
		for ( int r = 0; r < chunks[c].count; ++r ) {
			ENGINE_ASSERT( chunks[c].slot[r] >= 0 && chunks[c].slot[r] < config_.max_slots && chunks[c].pos[r] >= 0 && chunks[c].pos[r] < config_.max_seq,
				"DeepseekV41Pipeline::forward_window: slot or position out of range" );
		}
		off[c + 1] = off[c] + chunks[c].count;
		kv_prepare( chunks[c], stream );
	}
	const int total = off[n];
	void* const norm0 = norm_x_.data;
	void* const out0 = moe_out_.data;
	void* const tmp0 = moe_tmp_.data;
	int* const ti0 = d_topk_idx_;
	backend::half_t* const tw0 = d_topk_w_;
	auto bind = [&]( int c ) {
		const int m = chunks[c].count;
		WinChunk& w = win_[c];
		streams_.data = w.streams;
		pre_[0] = w.pre[0];
		pre_[1] = w.pre[1];
		pre_cur_ = w.pre_cur;
		mhc_post_.data = w.post;
		mhc_comb_.data = w.comb;
		idx_sel_ = w.sel;
		idx_nsel_ = w.nsel;
		idx_cand_ = w.cand;
		norm_x_.data = win_norm_.ptr<char>() + static_cast<size_t>( off[c] ) * row_bytes;
		moe_out_.data = win_moe_out_.ptr<char>() + static_cast<size_t>( off[c] ) * row_bytes;
		moe_tmp_.data = win_moe_tmp_.ptr<char>() + static_cast<size_t>( off[c] ) * row_bytes;
		d_topk_idx_ = win_topk_idx_ + static_cast<size_t>( off[c] ) * K;
		d_topk_w_ = win_topk_w_ + static_cast<size_t>( off[c] ) * K;
		set_rows( m );
		key_hint_ = chunks[c].pos[m - 1] + 1;
		cur_rows_ = &chunks[c];
		backend::memcpy_async( d_rows_, &chunks[c], chunks[c].upload_bytes(), backend::Copy::H2D, stream );
		return m;
	};
	auto unbind = [&]( int c ) { win_[c].pre_cur = pre_cur_; };
	// prefill truncation: from trunc_layer_ on a chunk runs its rows from k0[c] on, packed at off2[c] in the window buffers
	int k0[16] = {}, off2[17] = {};
	bool trunc = false;
	for ( int c = 0; c < n; ++c ) {
		k0[c] = trunc_from( chunks[c] );
		trunc = trunc || k0[c] > 0;
		off2[c + 1] = off2[c] + chunks[c].count - k0[c];
	}
	ENGINE_ASSERT( !trunc || k0[n - 1] < chunks[n - 1].count || chunks[n - 1].logits_mode == pod::BatchRows::LOGITS_NONE,
		"DeepseekV41Pipeline::forward_window: a truncated chunk dropped the row that wants logits" );
	auto bind_kept = [&]( int c ) {
		const int k = k0[c], m = chunks[c].count - k;
		WinChunk& w = win_[c];
		streams_.data = static_cast<float*>( w.streams ) + static_cast<size_t>( k ) * 4 * H;
		pre_[0] = w.pre[0] + 4 * k;
		pre_[1] = w.pre[1] + 4 * k;
		pre_cur_ = w.pre_cur;
		mhc_post_.data = w.post + 4 * k;
		mhc_comb_.data = w.comb + 16 * k;
		idx_sel_ = w.sel + static_cast<size_t>( k ) * DSV4::TOPK;
		idx_nsel_ = w.nsel + k;
		idx_cand_ = w.cand + static_cast<size_t>( k ) * cand_row_bytes_;
		norm_x_.data = win_norm_.ptr<char>() + static_cast<size_t>( off2[c] ) * row_bytes;
		moe_out_.data = win_moe_out_.ptr<char>() + static_cast<size_t>( off2[c] ) * row_bytes;
		moe_tmp_.data = win_moe_tmp_.ptr<char>() + static_cast<size_t>( off2[c] ) * row_bytes;
		d_topk_idx_ = win_topk_idx_ + static_cast<size_t>( off2[c] ) * K;
		d_topk_w_ = win_topk_w_ + static_cast<size_t>( off2[c] ) * K;
		set_rows( m );
		key_hint_ = chunks[c].pos[chunks[c].count - 1] + 1;
		upload_sub_rows( chunks[c], k, chunks[c].count, stream );
		return m;
	};
	const pod::BatchRows& last = chunks[n - 1];
	tap_floor_ = std::max( 0, last.pos[last.count - 1] - DSV4::WINDOW + 1 );
	lm_mode_ = last.logits_mode;
	// every chunk asking for every row's logits (a scoring pass): the head runs on each chunk into its rows of the logits, window order
	bool all_rows = true;
	for ( int c = 0; c < n; ++c ) all_rows = all_rows && chunks[c].logits_mode == pod::BatchRows::LOGITS_ALL;
	last_rows_ = all_rows ? total : lm_mode_ == pod::BatchRows::LOGITS_NONE ? 0 : lm_mode_ == pod::BatchRows::LOGITS_LAST ? 1 : last.count;
	ENGINE_ASSERT( last_rows_ <= logit_rows_, "DeepseekV41Pipeline::forward_window: more logit rows than the buffer holds" );

	// embeddings, streams and Engram rows of every chunk (the hash history advances chunk by chunk)
	for ( int c = 0; c < n; ++c ) {
		const int m = bind( c );
		embed_tokens( tokens + off[c], m, stream );
		engine::modules::HyperConnection::init_streams( embed_rows_, streams_, H, stream, m );
		DSV4::hc_identity_pre( pre_[0], m, stream );
		pre_cur_ = 0;
		engram_prepare( chunks[c], stream, c, false, 1 );   // the pages are requested now, gathered when layer 1 needs them
		unbind( c );
	}
	if ( rank_ == 0 ) engram_stage_start( chunks, n );
	hint_tokens_ = nullptr;
	sync_image_flags( stream );   // every chunk is text: clears the flags an image prefill left
	for ( int l = 0; l < config_.num_layers; ++l ) {
		auto& lw = layers_[l];
		if ( trunc && l >= trunc_layer_ ) {
			if ( l == trunc_layer_ ) {
				// the rows before the kept tail stop here, after writing what the kept rows read of this layer
				for ( int c = 0; c < n; ++c ) {
					if ( k0[c] == 0 ) continue;
					bind( c );
					upload_sub_rows( chunks[c], 0, k0[c], stream );
					set_rows( k0[c] );
					attention_kv( l, lw, k0[c], stream );
					unbind( c );
				}
				win_floor_ = prefill_end_ - trunc_keep_;
			}
			for ( int c = 0; c < n; ++c ) {
				if ( k0[c] == chunks[c].count ) continue;
				const int m = bind_kept( c );
				if ( ds_.loaded && l >= ds_.tap0 && l < ds_.tap0 + ds_.taps )
					DSV4::tap_store( streams_.ptr<const float>(), ds_.tap_ring, l - ds_.tap0, ds_.taps, H, kTapScale, tap_floor_, m, d_rows_, ds_.tap_stride, stream );
				attention( l, lw, m, stream );
				ffn_front( lw, m, stream );
				unbind( c );
			}
			norm_x_.data = win_norm_.data;
			norm_x_.shape[0] = off2[n];
			moe_out_.data = win_moe_out_.data;
			moe_out_.shape[0] = off2[n];
			moe_tmp_.data = win_moe_tmp_.data;
			moe_tmp_.shape[0] = off2[n];
			d_topk_idx_ = win_topk_idx_;
			d_topk_w_ = win_topk_w_;
			ffn_experts( lw, off2[n], stream );
			for ( int c = 0; c < n; ++c ) {
				if ( k0[c] == chunks[c].count ) continue;
				const int m = bind_kept( c );
				ffn_back( lw, m, stream );
				reduce_update( moe_out_, m, stream );
				steer_layer( l, m, stream );
				unbind( c );
			}
			continue;
		}
		for ( int c = 0; c < n; ++c ) {
			const int m = bind( c );
			if ( lw.engram >= 0 ) {
				if ( lw.engram == 0 ) engram_prepare( chunks[c], stream, c, false, 2 );
				backend::memcpy_async( e_rows_[lw.engram].data, eg_.host_rows + ( static_cast<size_t>( c ) * 2 + lw.engram ) * R * ecols, static_cast<size_t>( m ) * ecols * sizeof( backend::half_t ),
					backend::Copy::H2D, stream );
				engram_project( lw, m, stream );
				DSV4::engram_gate( streams_.ptr<float>(), e_kv_.ptr<const backend::half_t>(), lw.e_w.ptr<const float>(), nullptr, H, config_.norm_eps, m, stream );
			}
			if ( ds_.loaded && l >= ds_.tap0 && l < ds_.tap0 + ds_.taps )
				DSV4::tap_store( streams_.ptr<const float>(), ds_.tap_ring, l - ds_.tap0, ds_.taps, H, kTapScale, tap_floor_, m, d_rows_, ds_.tap_stride, stream );
			attention( l, lw, m, stream );
			ffn_front( lw, m, stream );
			unbind( c );
		}
		// the routed experts over the whole window
		norm_x_.data = win_norm_.data;
		norm_x_.shape[0] = total;
		moe_out_.data = win_moe_out_.data;
		moe_out_.shape[0] = total;
		moe_tmp_.data = win_moe_tmp_.data;
		moe_tmp_.shape[0] = total;
		d_topk_idx_ = win_topk_idx_;
		d_topk_w_ = win_topk_w_;
		ffn_experts( lw, total, stream );
		for ( int c = 0; c < n; ++c ) {
			const int m = bind( c );
			ffn_back( lw, m, stream );
			reduce_update( moe_out_, m, stream );
			steer_layer( l, m, stream );
			unbind( c );
		}
	}
	if ( all_rows || ( hess_.on() && lm_mode_ == pod::BatchRows::LOGITS_NONE && !trunc ) ) {   // (a capture takes every chunk's head input)
		for ( int c = 0; c < n; ++c ) {
			const int m = bind( c );
			forward_head( m, stream, off[c] );
			unbind( c );
		}
	}
	else forward_head( trunc ? bind_kept( n - 1 ) : bind( n - 1 ), stream );
	win_floor_ = 0;

	if ( runtime::options().expert_log ) {
		LOG_INFO( "[engram rank %d] window of %d rows: hashes + page requests %.0f ms, waiting for the page-request thread %.0f ms, gather + dequantize %.0f ms\n", rank_, total, eg_.t_ms[0], eg_.t_ms[1], eg_.t_ms[2] );
		for ( double& t : eg_.t_ms ) t = 0.0;
	}
	// back to the single-chunk bindings
	streams_.data = win_[0].streams;
	pre_[0] = win_[0].pre[0];
	pre_[1] = win_[0].pre[1];
	mhc_post_.data = win_[0].post;
	mhc_comb_.data = win_[0].comb;
	idx_sel_ = win_[0].sel;
	idx_nsel_ = win_[0].nsel;
	idx_cand_ = win_[0].cand;
	norm_x_.data = norm0;
	moe_out_.data = out0;
	moe_tmp_.data = tmp0;
	d_topk_idx_ = ti0;
	d_topk_w_ = tw0;
}

void DeepseekV41Pipeline::trace( int tag, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().trace_layers;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH ) return;
	std::vector<float> h( static_cast<size_t>( m ) * 4 * config_.hidden_size );
	backend::stream_sync( stream );
	backend::memcpy_sync( h.data(), streams_.data, h.size() * sizeof( float ), backend::Copy::D2H );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[3] = { tag, m, key_hint_ - m };
		std::fwrite( hdr, sizeof( int ), 3, f );
		std::fwrite( h.data(), sizeof( float ), h.size(), f );
		std::fclose( f );
	}
}

void DeepseekV41Pipeline::trace_tensor( int tag, const pod::TensorView& t, int m, int cols, backend::stream_t stream ) {
	static const std::string& path = runtime::options().trace_layers;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH ) return;
	const size_t n = static_cast<size_t>( m ) * cols;
	std::vector<float> f( n );
	backend::stream_sync( stream );
	if ( t.dtype == pod::DType::FP32 ) backend::memcpy_sync( f.data(), t.data, n * sizeof( float ), backend::Copy::D2H );
	else {
		std::vector<backend::half_t> h( n );
		backend::memcpy_sync( h.data(), t.data, n * sizeof( backend::half_t ), backend::Copy::D2H );
		for ( size_t i = 0; i < n; ++i ) f[i] = backend::to_float( h[i] );
	}
	if ( FILE* fp = std::fopen( ( path + ".t" ).c_str(), "ab" ) ) {
		const int hdr[3] = { tag, m, cols };
		std::fwrite( hdr, sizeof( int ), 3, fp );
		std::fwrite( f.data(), sizeof( float ), n, fp );
		std::fclose( fp );
	}
}

void DeepseekV41Pipeline::upload_sub_rows( const pod::BatchRows& rows, int a, int b, backend::stream_t stream ) {
	sub_rows_ = pod::BatchRows{};
	sub_rows_.count = b - a;
	sub_rows_.logits_mode = rows.logits_mode;
	for ( int i = a; i < b; ++i ) {
		sub_rows_.slot[i - a] = rows.slot[i];
		sub_rows_.pos[i - a] = rows.pos[i];
	}
	backend::memcpy_async( d_rows_, &sub_rows_, sub_rows_.upload_bytes(), backend::Copy::H2D, stream );
}

void DeepseekV41Pipeline::forward_body( int m, backend::stream_t stream ) {
	const int H = config_.hidden_size;
	engine::modules::HyperConnection::init_streams( embed_rows_, streams_, H, stream, m );
	DSV4::hc_identity_pre( pre_[0], m, stream );
	pre_cur_ = 0;
	const int k0 = trunc_k0_;
	lora_ = nullptr;
	win_layer_ = -1;
	for ( int l = 0; l < config_.num_layers; ++l ) {
		auto& lw = layers_[l];
		if ( loop_.on ) {
			if ( l == loop_.core0 ) {
				core_passes( m, stream );
				l = loop_.core1 - 1;
				continue;
			}
			lora_ = loop_.passes > 1 && l >= loop_.core1 ? &loop_.coda[l - loop_.core1] : nullptr;
		}
		if ( l == trunc_layer_ && k0 > 0 ) {
			// prefill truncation: the rows before the kept tail stop here, after writing what the kept rows read of this layer
			upload_sub_rows( *cur_rows_, 0, k0, stream );
			set_rows( k0 );
			attention_kv( l, lw, k0, stream );
			if ( k0 == m ) return;   // nothing of this chunk runs further (and it wants no logits)
			shift_rows( k0 );
			upload_sub_rows( *cur_rows_, k0, m, stream );
			m -= k0;
			set_rows( m );
			win_floor_ = prefill_end_ - trunc_keep_;
		}
		if ( lw.engram >= 0 ) {
			engram_project( lw, m, stream );
			DSV4::engram_gate( streams_.ptr<float>(), e_kv_.ptr<const backend::half_t>(), lw.e_w.ptr<const float>(), d_img_flag_, H, config_.norm_eps, m, stream );
		}
		if ( ds_.loaded && l >= ds_.tap0 && l < ds_.tap0 + ds_.taps )
			DSV4::tap_store( streams_.ptr<const float>(), ds_.tap_ring, l - ds_.tap0, ds_.taps, H, kTapScale, tap_floor_, m, d_rows_, ds_.tap_stride, stream );
		attention( l, lw, m, stream );
		trace( 100 + l, m, stream );
		ffn( l, lw, m, stream );
		steer_layer( l, m, stream );
		trace( l, m, stream );
	}
	lora_ = nullptr;
	forward_head( m, stream );
	if ( k0 > 0 ) {
		shift_rows( -k0 );
		win_floor_ = 0;
	}
}

void DeepseekV41Pipeline::forward_head( int m, backend::stream_t stream, int row0 ) {
	const int H = config_.hidden_size;
	// the last pre-mix collapses the streams, then the final norm and this rank's vocabulary shard (a calibration capture takes the head's input
	// of every prefill row, also when no logits are asked for)
	const bool capture = hess_.on() && rank_ == 0 && m > pod::MAX_BATCH;
	if ( lm_mode_ == pod::BatchRows::LOGITS_NONE && !capture ) return;
	DSV4::hc_collapse_norm( streams_.ptr<const float>(), pre_[pre_cur_], final_norm_.ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(), nullptr, 1.0f, H,
		config_.norm_eps, m, stream );
	if ( df_.loaded ) DSV4::row_ring_store( norm_x_.data, df_.hid_ring, H * sizeof( backend::half_t ), tap_floor_, m, d_rows_, static_cast<size_t>( DSV4::WINDOW ) * H * sizeof( backend::half_t ), stream );
	if ( capture ) hess_.accumulate( config_.num_layers, 0, norm_x_.data, H, m, stream );
	if ( lm_mode_ == pod::BatchRows::LOGITS_NONE ) return;
	if ( lm_mode_ == pod::BatchRows::LOGITS_LAST ) {
		pod::TensorView n1 = view( norm_x_, static_cast<size_t>( m - 1 ) * H, 1, H );
		pod::TensorView l1 = view( logits_, 0, 1, lm_shard_cols_ );
		engine::modules::Linear::forward( n1, lm_head_, l1, stream );
		steer_penalize( l1, m - 1, 1, stream );
		return;
	}
	pod::TensorView lm = view( logits_, static_cast<size_t>( row0 ) * lm_shard_cols_, m, lm_shard_cols_ );   // row0: a window chunk's rows (scoring)
	engine::modules::Linear::forward( norm_x_, lm_head_, lm, stream );
	steer_penalize( lm, 0, m, stream );
	logits_.shape[0] = row0 + m;
}

void DeepseekV41Pipeline::steer_penalize( pod::TensorView& logits, int row0, int n, backend::stream_t stream ) {
	steer_.penalize( logits.ptr<backend::half_t>(), lm_shard_cols_, d_rows_, row0, n, lm_shard_offset_, lm_shard_real_cols_, stream );
}

void DeepseekV41Pipeline::steer_layer( int L, int m, backend::stream_t stream ) {
	steer_.layer_streams( streams_.ptr<float>(), d_rows_, m, L, stream );
}

int DeepseekV41Pipeline::trunc_from( const pod::BatchRows& rows ) const {
	if ( trunc_layer_ < 0 || prefill_end_ < 0 || rows.count <= pod::MAX_BATCH || rows.mrope || rows.logits_mode == pod::BatchRows::LOGITS_ALL ) return 0;
	const int keep_pos = prefill_end_ - trunc_keep_;
	int k = 0;
	while ( k < rows.count && rows.pos[k] < keep_pos ) ++k;
	return k;
}

void DeepseekV41Pipeline::shift_rows( int k ) {
	const ptrdiff_t d = k;
	streams_.data = streams_.ptr<float>() + d * 4 * config_.hidden_size;
	pre_[0] += d * 4;
	pre_[1] += d * 4;
	mhc_post_.data = mhc_post_.ptr<float>() + d * 4;
	mhc_comb_.data = mhc_comb_.ptr<float>() + d * 16;
	idx_sel_ += d * DSV4::TOPK;
	idx_nsel_ += d;
	idx_cand_ += d * static_cast<ptrdiff_t>( cand_row_bytes_ );
	d_img_flag_ += d;
}

// The sublayer's mHC mixes (the new pre into pre_view) and its input, the RMSNorm of the streams collapsed with the lagged pre: one launch for
// decode-sized rows, else collapse + DSV4::hc_collapse_norm (the same bits)
void DeepseekV41Pipeline::hc_input( const pod::TensorView& fn, const pod::TensorView& base, const pod::TensorView& scale, pod::TensorView& pre_view,
	const pod::TensorView& norm, float eps, int m, backend::stream_t stream ) {
	const int H = config_.hidden_size;
	if ( hc_input_done_ ) {   // the reduce_update before ran it
		hc_input_done_ = false;
		return;
	}
	if ( engine::modules::HyperConnection::collapse_lagged_norm( streams_.ptr<const float>(), fn.ptr<const float>(), base.ptr<const float>(), scale.ptr<const float>(),
		pre_[pre_cur_], norm.ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(), mhc_post_.ptr<float>(), mhc_comb_.ptr<float>(), mhc_inv_rms_.ptr<float>(),
		mhc_mix_.ptr<float>(), pre_view.ptr<float>(), H, config_.hc_sinkhorn_iters, config_.hc_eps, eps, kOutScale, stream, m ) )
		return;
	engine::modules::HyperConnection::collapse( streams_, fn, base, scale, collapsed_, mhc_post_, mhc_comb_, mhc_inv_rms_, mhc_mix_, pre_view, H, config_.hc_sinkhorn_iters,
		config_.hc_eps, stream, m );
	DSV4::hc_collapse_norm( streams_.ptr<const float>(), pre_[pre_cur_], norm.ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(), mhc_post_.ptr<float>(), kOutScale, H,
		eps, m, stream );
}

// Rows of a truncated prefill that skip the layers from this one on: only what the kept rows read of them, this layer's window entries and,
// as the KV source, its compressed KV and index keys. The pre-mix toggle is left alone (these rows go no further)
void DeepseekV41Pipeline::attention_kv( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	const int H = config_.hidden_size;
	const float eps = config_.norm_eps;
	pod::TensorView pre_view = pod::make_tensor_2d( pre_[pre_cur_ ^ 1], pod::DType::FP32, 1, 4 * m );
	hc_input( lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, pre_view, lw.attn_norm, eps, m, stream );
	const float* rope = lw.ratio > 0 ? rope_comp_ : rope_plain_;
	lin_fwd( norm_x_, lw.wkv, kv_, fp8_scratch_, stream );
	RMSNorm::forward( kv_, lw.kv_norm, kv_n_, eps, 0.0f, stream );
	DSV4::window_store( kv_n_.ptr<const backend::half_t>(), win_ring_, rope, layer, m, d_rows_, win_slot_stride_, stream );
	if ( lw.ratio > 0 && lw.is_kv_source ) {
		const int s = lw.kv_src;
		if ( lw.ratio > 1 ) lin_fwd2( norm_x_, lw.c_wkv, ckv_, lw.c_wgate, csc_, fp8_scratch_, stream );
		else Linear::forward( norm_x_, lw.c_wkv, ckv_, stream );
		DSV4::compress( ckv_.ptr<const backend::half_t>(), csc_.ptr<const backend::half_t>(), lw.c_norm.ptr<const backend::half_t>(), cring_kv_[s], cring_sc_[s],
			latent_.ptr<backend::half_t>(), comp_kv_[s], rope, lw.ratio, m, d_rows_, cring_slot_stride_, comp_pool_of( s ), eps, stream );
		Linear::forward( latent_, lw.idx_wk, kraw_, stream );
		DSV4::index_key_store( kraw_.ptr<const backend::half_t>(), lw.idx_knorm.ptr<const backend::half_t>(), idx_k_[s], rope, lw.ratio, m, d_rows_, idx_pool_of( s ), eps, stream );
	}
}

void DeepseekV41Pipeline::attention( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	const int H = config_.hidden_size;
	const float eps = config_.norm_eps;
	// mHC: this sublayer's mixes from the streams; its input uses the pre-mix of the sublayer before (lagged)
	float* pre_new = pre_[pre_cur_ ^ 1];
	pod::TensorView pre_view = pod::make_tensor_2d( pre_new, pod::DType::FP32, 1, 4 * m );
	hc_input( lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, pre_view, lw.attn_norm, eps, m, stream );
	pre_cur_ ^= 1;
	trace_tensor( 1000 + layer, norm_x_, m, H, stream );
	hess_.accumulate( layer, 0, norm_x_.data, H, m, stream );

	const float* rope = lw.ratio > 0 ? rope_comp_ : rope_plain_;
	// the projections of norm_x: the queries' and keys' (and a compressing source's two) in one launch where they allow it
	const bool comp_src = lw.ratio > 0 && lw.is_kv_source;
	bool comp_done = false;
	{
		const pod::LinearWeight* w[4] = { &lw.wq_a, &lw.wkv, &lw.c_wkv, &lw.c_wgate };
		pod::TensorView* o[4] = { &qr_, &kv_, &ckv_, &csc_ };
		const int n = comp_src ? ( lw.ratio > 1 ? 4 : 3 ) : 2;
		comp_done = n > 2 && lin_trellis_multi( norm_x_, n, w, o, stream );
		if ( !comp_done ) lin_fwd2( norm_x_, lw.wq_a, qr_, lw.wkv, kv_, fp8_scratch_, stream );
	}
	if ( lora_ ) {
		lora_site( lora_->wq_a, norm_x_, qr_, m, stream );
		lora_site( lora_->wkv, norm_x_, kv_, m, stream );
	}
	RMSNorm::forward( qr_, lw.q_norm, qr_n_, eps, 0.0f, stream );
	hess_.accumulate( layer, 4, qr_n_.data, static_cast<int>( qr_n_.shape[1] ), m, stream );
	// the queries' up-projection and an index source's (both of qr_n)
	bool idx_q_done = false;
	if ( lw.ratio > 0 && lw.is_index_source ) {
		const pod::LinearWeight* w[2] = { &lw.wq_b, &lw.idx_wq_b };
		pod::TensorView* o[2] = { &q_, &qi_ };
		idx_q_done = lin_trellis_multi( qr_n_, 2, w, o, stream );
	}
	if ( !idx_q_done ) lin_fwd( qr_n_, lw.wq_b, q_, fp8_scratch_, stream );
	if ( lora_ ) lora_site( lora_->wq_b, qr_n_, q_, m, stream );
	RMSNorm::forward( kv_, lw.kv_norm, kv_n_, eps, 0.0f, stream );
	trace_tensor( 3000 + layer, kv_n_, m, DSV4::HD, stream );
	trace_tensor( 6000 + layer, q_, m, lh_ * DSV4::HD, stream );
	const int wl = win_layer_ >= 0 ? win_layer_ : layer;   // a looped core's extra pass keeps its own window rows
	DSV4::window_store( kv_n_.ptr<const backend::half_t>(), win_ring_, rope, wl, m, d_rows_, win_slot_stride_, stream );
	const uint8_t* comp = nullptr;
	if ( lw.ratio > 0 ) {
		const int s = lw.kv_src;
		if ( lw.is_kv_source ) {
			if ( !comp_done && lw.ratio > 1 ) lin_fwd2( norm_x_, lw.c_wkv, ckv_, lw.c_wgate, csc_, fp8_scratch_, stream );
			else if ( !comp_done ) Linear::forward( norm_x_, lw.c_wkv, ckv_, stream );
			DSV4::compress( ckv_.ptr<const backend::half_t>(), csc_.ptr<const backend::half_t>(), lw.c_norm.ptr<const backend::half_t>(), cring_kv_[s], cring_sc_[s],
				latent_.ptr<backend::half_t>(), comp_kv_[s], rope, lw.ratio, m, d_rows_, cring_slot_stride_, comp_pool_of( s ), eps, stream );
			Linear::forward( latent_, lw.idx_wk, kraw_, stream );
			DSV4::index_key_store( kraw_.ptr<const backend::half_t>(), lw.idx_knorm.ptr<const backend::half_t>(), idx_k_[s], rope, lw.ratio, m, d_rows_, idx_pool_of( s ), eps, stream );
		}
		if ( lw.is_index_source ) {
			if ( !idx_q_done ) Linear::forward( qr_n_, lw.idx_wq_b, qi_, stream );
			Linear::forward( norm_x_, lw.idx_wproj, wi_, stream );
			const int cand_mode = layer == config_.candidate_source ? 1 : layer > config_.candidate_source ? 2 : 0;
			DSV4::indexer( qi_.ptr<const backend::half_t>(), wi_.ptr<const backend::half_t>(), idx_k_[s], idx_scores_, idx_cand_, idx_sel_, idx_nsel_, rope, lw.ratio, src_cap_[s],
				cand_mode, config_.candidate_blocks, config_.candidate_block, m, d_rows_, idx_pool_of( s ), runtime::options().indexer_tc, stream );
			index_dump( layer, m, stream );
			if ( df_.loaded )
				for ( int i = 0; i < static_cast<int>( df_.cfg.index_layers.size() ); ++i ) {
					if ( df_.cfg.index_layers[i] != layer || win_layer_ >= 0 ) continue;   // a looped core's extra pass leaves the stock pass's selection to the drafter
					DSV4::row_ring_store( idx_sel_, df_.sel_ring[i], DSV4::TOPK * sizeof( int ), tap_floor_, m, d_rows_, static_cast<size_t>( DSV4::WINDOW ) * DSV4::TOPK * sizeof( int ), stream );
					DSV4::row_ring_store( idx_nsel_, df_.nsel_ring[i], sizeof( int ), tap_floor_, m, d_rows_, static_cast<size_t>( DSV4::WINDOW ) * sizeof( int ), stream );
				}
		}
		comp = comp_kv_[s];
	}
	DSV4::attend( q_.ptr<const backend::half_t>(), win_ring_, comp, idx_sel_, idx_nsel_, lw.sink.ptr<const float>(), rope, o_g_.ptr<backend::half_t>(), lh_, wl, m, d_rows_,
		win_slot_stride_, lw.ratio > 0 ? comp_pool_of( lw.kv_src ) : DSPool{}, attend_ws_, stream, layer > trunc_layer_ ? win_floor_ : 0 );
	const int G = DSV4::GROUP_HEADS * DSV4::HD, O = config_.o_lora_rank;
	if ( hess_.on() )
		for ( int g = 0; g < gl_; ++g ) hess_.accumulate( layer, 6 + rank_ * gl_ + g, o_g_.ptr<backend::half_t>() + static_cast<size_t>( g ) * m * G, G, m, stream );
	{
		// the rank's output groups (each of its own heads) in one launch where they allow it
		pod::TensorView in[4], out[4];
		const pod::LinearWeight* w[4] = {};
		pod::TensorView* o[4] = {};
		for ( int g = 0; g < gl_ && g < 4; ++g ) {
			in[g] = view( o_g_, static_cast<size_t>( g ) * m * G, m, G );
			out[g] = view( woa_out_, static_cast<size_t>( g ) * m * O, m, O );
			w[g] = &lw.wo_a[g];
			o[g] = &out[g];
		}
		if ( gl_ < 2 || gl_ > 4 || !lin_trellis_multi( in[0], gl_, w, o, stream, in ) ) {
			for ( int g = 0; g < gl_; ++g ) {
				pod::TensorView gi = view( o_g_, static_cast<size_t>( g ) * m * G, m, G );
				pod::TensorView go = view( woa_out_, static_cast<size_t>( g ) * m * O, m, O );
				lin_fwd( gi, lw.wo_a[g], go, fp8_scratch_, stream );
			}
		}
	}
	if ( lora_ )
		for ( int g = 0; g < gl_; ++g ) lora_site( lora_->wo_a[g], view( o_g_, static_cast<size_t>( g ) * m * G, m, G ), view( woa_out_, static_cast<size_t>( g ) * m * O, m, O ), m, stream );
	DSV4::concat_groups( woa_out_.ptr<const backend::half_t>(), woa_cat_.ptr<backend::half_t>(), gl_, O, m, stream );
	hess_.accumulate( layer, 2, woa_cat_.data, gl_ * O, m, stream );
	lin_fwd( woa_cat_, lw.wo_b, attn_out_, fp8_scratch_, stream );
	if ( lora_ ) lora_site( lora_->wo_b, woa_cat_, attn_out_, m, stream );
	trace_tensor( 7000 + layer, o_g_, m, gl_ * DSV4::GROUP_HEADS * DSV4::HD, stream );
	const HcNext ffn_hc = { &lw.hc_ffn_fn, &lw.hc_ffn_base, &lw.hc_ffn_scale, &lw.ffn_norm };
	reduce_update( attn_out_, m, stream, 2000 + layer, &ffn_hc );
}

void DeepseekV41Pipeline::ffn( int layer, DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	ffn_front( lw, m, stream );
	trace_tensor( 4000 + layer, norm_x_, m, config_.hidden_size, stream );
	// One-row decode steps: the shared expert's slice runs on a side stream beside the routed experts (its own buffers; the fused MoE kernels
	// use no trellis workspace), added once both are done. From two rows on the routed experts fill the GPU and the two only compete
	if ( side_stream_ != nullptr && lw.sh_cols > 0 && m == 1 && !lora_ && !hess_.on() && moe_fused( lw, m ) ) {
		backend::stream_fork( stream, side_stream_ );
		shared_expert( lw, m, side_stream_ );
		ffn_experts( lw, m, stream );
		backend::stream_join( stream, side_stream_ );
		engine::modules::MoERouter::accumulate( moe_out_.ptr<backend::half_t>(), sh_out_.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), m * config_.hidden_size, stream );
	}
	else {
		ffn_experts( lw, m, stream );
		ffn_back( lw, m, stream );
	}
	// the next layer's attention pre-step when nothing runs on the streams in between (no Engram there, no steering) and the layer loop goes on
	// plainly (no looped core, no truncation step)
	const bool plain_next = layer + 1 < config_.num_layers && &lw == &layers_[layer] && layers_[layer + 1].engram < 0 && !steer_.on() && !loop_.on &&
		!( layer + 1 == trunc_layer_ && trunc_k0_ > 0 );
	const HcNext attn_hc = plain_next ? HcNext{ &layers_[layer + 1].hc_attn_fn, &layers_[layer + 1].hc_attn_base, &layers_[layer + 1].hc_attn_scale,
		&layers_[layer + 1].attn_norm } : HcNext{};
	reduce_update( moe_out_, m, stream, 5000 + layer, plain_next ? &attn_hc : nullptr );
}

bool DeepseekV41Pipeline::moe_fused( const DeepseekV41LayerWeights& lw, int m ) const {
	if ( lw.merged ) return engine::modules::MoE::fused_decode( *lw.merged, moe_scratch_, m );
	for ( const auto& g : lw.groups )
		if ( !engine::modules::MoE::fused_decode( *g.mw, moe_scratch_, m ) ) return false;
	return !lw.groups.empty();
}

void DeepseekV41Pipeline::ffn_front( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream, int experts, int top_k ) {
	const int H = config_.hidden_size;
	float* pre_new = pre_[pre_cur_ ^ 1];
	pod::TensorView pre_view = pod::make_tensor_2d( pre_new, pod::DType::FP32, 1, 4 * m );
	hc_input( lw.hc_ffn_fn, lw.hc_ffn_base, lw.hc_ffn_scale, pre_view, lw.ffn_norm, config_.norm_eps, m, stream );
	pre_cur_ ^= 1;
	const int layer = static_cast<int>( &lw - layers_.data() );
	if ( experts == 0 ) hess_.accumulate( layer, 1, norm_x_.data, H, m, stream );
	const int kl = experts == 0 ? layer : -1;   // option keep: the trunk's layers (the drafter's blocks route on all of theirs)
	DSV4::route( norm_x_.ptr<const backend::half_t>(), lw.router_w_t.ptr<const backend::half_t>(), lw.router_bias.ptr<const float>(), lw.router_bias_vl.data ? lw.router_bias_vl.ptr<const float>() : nullptr, experts > 0 ? nullptr : d_img_flag_, lw.perm, d_topk_idx_, d_topk_w_, route_scratch_,
		H, experts > 0 ? experts : config_.num_experts, top_k > 0 ? top_k : config_.top_k, config_.route_scale / ( ( experts == 0 || lw.fp4_experts ) && ( lw.gguf_experts || lw.fp4_experts ) ? kOutScale : 1.0f ), m, stream,
		keep_.mask( kl ), d_rows_, keep_.mask_stride(), keep_.counts( kl ), keep_.active(), keep_.counts_stride() );
	if ( experts == 0 ) route_dump( layer, m, stream );
	static const std::string& rr = runtime::options().route_rows;   // debug route_rows: the trunk's routing of every forward (rank 0)
	if ( experts == 0 && !rr.empty() && rank_ == 0 ) engine::models::dump_route_rows( rr.c_str(), layer, m, config_.top_k, config_.top_k, d_rows_, d_topk_idx_, d_topk_w_, stream );
}

// Debug (index_dump): the compressed entries an index source's indexer picked for each row of a prefill chunk, rank 0: int32 {layer, rows, slot,
// first position, TOPK}, then rows x TOPK entry ids (-1 past the row's picks); the chunk's rows are one slot's consecutive positions
void DeepseekV41Pipeline::index_dump( int layer, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().index_dump;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH || cur_rows_ == nullptr ) return;
	std::vector<int> sel( static_cast<size_t>( m ) * DSV4::TOPK ), nsel( m );
	backend::memcpy_async( sel.data(), idx_sel_, sel.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( nsel.data(), idx_nsel_, nsel.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	for ( int r = 0; r < m; ++r )
		for ( int j = std::max( nsel[r], 0 ); j < DSV4::TOPK; ++j ) sel[static_cast<size_t>( r ) * DSV4::TOPK + j] = -1;
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[5] = { layer, m, cur_rows_->slot[0], cur_rows_->pos[0], DSV4::TOPK };
		std::fwrite( hdr, sizeof( int ), 5, f );
		std::fwrite( sel.data(), sizeof( int ), sel.size(), f );
		std::fclose( f );
	}
}

// Debug (route_dump), as GLM's: {layer, rows, first position, K}, the rows' expert ids (int32), the router's input rows (FP16); the routing weights
// (FP32, rows x K) to <route_dump>.w in the same record order. Prefill rows on rank 0, while the capture is on
// Calibration of the DFly2 drafter's experts: the FFN input rows of a draft layer (x^T x, which every expert's w1 / w3 reads), and with route_dump the router's
// choices (the format of the trunk's dump), from which volta_quantize derives each expert's activation Hessian for w2
void DeepseekV41Pipeline::dfly_capture( int layer, int rows, backend::stream_t stream ) {
	if ( df_.hess[layer] == nullptr ) return;
	const int H = config_.hidden_size, K = df_.cfg.top_k;
	engine::modules::Hessian::accumulate( df_.hess[layer], norm_x_.ptr<const backend::half_t>(), rows, H, stream );
	if ( layer == 0 ) df_.hess_rows += rows;
	static const std::string& path = runtime::options().route_dump;
	static int64_t dumped[3] = {};
	const int64_t cap = runtime::options().route_dump_rows;
	if ( path.empty() || ( cap > 0 && dumped[layer] >= cap ) ) return;
	dumped[layer] += rows;
	std::vector<int> ids( static_cast<size_t>( rows ) * K );
	std::vector<backend::half_t> xr( static_cast<size_t>( rows ) * H ), wr( ids.size() );
	backend::stream_sync( stream );
	backend::memcpy_async( ids.data(), d_topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( wr.data(), d_topk_w_, wr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::memcpy_async( xr.data(), norm_x_.data, xr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { layer, rows, 0, K };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids.data(), sizeof( int ), ids.size(), f );
		std::fwrite( xr.data(), sizeof( backend::half_t ), xr.size(), f );
		std::fclose( f );
	}
	if ( FILE* f = std::fopen( ( path + ".w" ).c_str(), "ab" ) ) {
		std::vector<float> wf( wr.size() );
		for ( size_t i = 0; i < wr.size(); ++i ) wf[i] = backend::to_float( wr[i] );
		std::fwrite( wf.data(), sizeof( float ), wf.size(), f );
		std::fclose( f );
	}
}

void DeepseekV41Pipeline::dfly_hessian_dump() {
	if ( df_.hess[0] == nullptr || df_.hess_rows == 0 ) return;
	const std::string& dir = runtime::options().dfly2_hessian_dir;
	backend::set_device( rank_ );
	backend::stream_sync( nullptr );
	const int H = config_.hidden_size;
	std::vector<float> host( static_cast<size_t>( H ) * H );
	for ( int l = 0; l < 3; ++l ) {
		backend::memcpy_sync( host.data(), df_.hess[l], host.size() * sizeof( float ), backend::Copy::D2H );
		char path[512];
		std::snprintf( path, sizeof( path ), "%s/L%02d_s1_r0.f32", dir.c_str(), l );
		if ( FILE* f = std::fopen( path, "wb" ) ) {
			const int32_t hdr[2] = { 0x48455353, H };
			std::fwrite( hdr, sizeof( int32_t ), 2, f );
			std::fwrite( &df_.hess_rows, sizeof( int64_t ), 1, f );
			std::fwrite( host.data(), sizeof( float ), host.size(), f );
			std::fclose( f );
		}
		else LOG_ERROR( "dfly2 hessian: cannot write %s\n", path );
	}
	LOG_INFO( "DFly2 hessians (%lld rows) written to %s\n", static_cast<long long>( df_.hess_rows ), dir.c_str() );
}

void DeepseekV41Pipeline::route_dump( int layer, int m, backend::stream_t stream ) {
	static const std::string& path = runtime::options().route_dump;
	if ( path.empty() || rank_ != 0 || m <= pod::MAX_BATCH || !hess_.enabled() ) return;
	static std::vector<int64_t> dumped( config_.num_layers, 0 );   // rows recorded per layer (route_dump_rows)
	const int cap = runtime::options().route_dump_rows;
	if ( cap > 0 && dumped[layer] >= cap ) return;
	dumped[layer] += m;
	const int K = config_.top_k, H = config_.hidden_size;
	std::vector<int> ids( static_cast<size_t>( m ) * K );
	std::vector<backend::half_t> xr( static_cast<size_t>( m ) * H ), wr( ids.size() );
	backend::memcpy_async( ids.data(), d_topk_idx_, ids.size() * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( wr.data(), d_topk_w_, wr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::memcpy_async( xr.data(), norm_x_.data, xr.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	if ( FILE* f = std::fopen( path.c_str(), "ab" ) ) {
		const int hdr[4] = { layer, m, key_hint_ - m, K };
		std::fwrite( hdr, sizeof( int ), 4, f );
		std::fwrite( ids.data(), sizeof( int ), ids.size(), f );
		std::fwrite( xr.data(), sizeof( backend::half_t ), xr.size(), f );
		std::fclose( f );
	}
	if ( FILE* f = std::fopen( ( path + ".w" ).c_str(), "ab" ) ) {
		std::vector<float> wf( wr.size() );
		for ( size_t i = 0; i < wr.size(); ++i ) wf[i] = backend::to_float( wr[i] );
		std::fwrite( wf.data(), sizeof( float ), wf.size(), f );
		std::fclose( f );
	}
}

// The calibration sites (hessian_dir; hessian_layers "lo-hi" limits the layers): the replicated inputs (0, 1, 4, 5) on rank L % tp, named r0; the
// shared expert's w2 input on rank 0 (whole in a capture); wo_b's input rows and the wo_a groups' inputs on the ranks that hold them; the head's
// input (the final norm) as layer <layers>, site 0, on rank 0
void DeepseekV41Pipeline::alloc_hessians( pod::MemoryArena& arena, backend::stream_t stream ) {
	if ( runtime::options().hessian_dir.empty() ) return;
	const int L = config_.num_layers, tp = config_.tp_size, H = config_.hidden_size, G = DSV4::GROUP_HEADS * DSV4::HD;
	int lo = 0, hi = L - 1;
	if ( const std::string& hl = runtime::options().hessian_layers; !hl.empty() ) std::sscanf( hl.c_str(), "%d-%d", &lo, &hi );
	const size_t mark = arena.offset_bytes;
	hess_.init( L + 1, kHessStride );
	for ( int l = lo; l <= hi && l < L; ++l ) {
		if ( rank_ == l % tp ) {
			hess_.add( l, 0, H, arena, stream, 0 );
			hess_.add( l, 1, H, arena, stream, 0 );
			hess_.add( l, 4, config_.q_lora_rank, arena, stream, 0 );
			if ( layers_[l].engram >= 0 ) hess_.add( l, 5, config_.engram_heads * ( config_.engram_ngram - 1 ) * config_.engram_head_dim, arena, stream, 0 );
		}
		if ( rank_ == 0 ) hess_.add( l, 3, config_.intermediate_size, arena, stream, 0 );
		hess_.add( l, 2, gl_ * config_.o_lora_rank, arena, stream );
		for ( int g = 0; g < gl_; ++g ) hess_.add( l, 6 + rank_ * gl_ + g, G, arena, stream );
	}
	if ( rank_ == 0 && hi >= L - 1 ) hess_.add( L, 0, H, arena, stream, 0 );
	backend::stream_sync( stream );
	LOG_INFO( "[RANK %d] [deepseek_v41] Hessian accumulators for layers %d-%d: %.2f GiB\n", rank_, lo, std::min( hi, L - 1 ), ( arena.offset_bytes - mark ) / 1073741824.0 );
}

void DeepseekV41Pipeline::ffn_experts( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	const int H = config_.hidden_size;
	// tiered experts: with expert_stream the layer's cold experts are read from the checkpoint first; a prefill window's MoE reads them from a
	// device copy (staged once) instead of over PCIe from every row tile
	bool staged = false;
	if ( lw.tier_layer >= 0 ) {
		if ( engine::modules::ExpertTier::stream_mode() ) tier_.stream_fill( lw.tier_layer, stream );
		staged = m > pod::MAX_BATCH && tier_.prefill_staging() && tier_.stage_begin( lw.tier_layer, stream );
		if ( staged && !engine::modules::ExpertTier::stream_mode() && lw.tier_layer + 1 < static_cast<int>( tier_.layers.size() ) ) tier_.stage_prefetch( lw.tier_layer + 1, stream );
	}
	struct StageEnd {
		engine::modules::ExpertTier& t;
		int layer;
		bool on;
		backend::stream_t s;
		~StageEnd() { if ( on ) t.stage_end( layer, s ); }
	} stage_end{ tier_, lw.tier_layer, staged, stream };
	if ( lw.merged ) {
		engine::modules::MoE::forward( norm_x_, *lw.merged, d_topk_idx_, d_topk_w_, moe_out_, lw.groups[0].first, lw.groups[0].first + lw.merged->num_local_experts, moe_scratch_, config_.swiglu_limit, stream );
		return;
	}
	bool first = true;
	for ( auto& g : lw.groups ) {
		pod::TensorView& out = first ? moe_out_ : moe_tmp_;
		engine::modules::MoE::forward( norm_x_, *g.mw, d_topk_idx_, d_topk_w_, out, g.first, g.first + g.count, moe_scratch_, config_.swiglu_limit, stream );
		if ( !first ) engine::modules::MoERouter::accumulate( moe_out_.ptr<backend::half_t>(), moe_tmp_.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), m * H, stream );
		first = false;
	}
	if ( first ) backend::memset_async( moe_out_.data, 0, static_cast<size_t>( m ) * H * sizeof( backend::half_t ), stream );
}

void DeepseekV41Pipeline::shared_expert( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	pod::TensorView g = view( sh_g_, 0, sh_g_.shape[0], lw.sh_cols ), u = view( sh_u_, 0, sh_u_.shape[0], lw.sh_cols ), i = view( sh_i_, 0, sh_i_.shape[0], lw.sh_cols );
	lin_fwd2( norm_x_, lw.sh_gate, g, lw.sh_up, u, fp8_scratch_, stream );
	if ( lora_ ) {
		lora_site( lora_->w1, norm_x_, g, m, stream );
		lora_site( lora_->w3, norm_x_, u, m, stream );
	}
	engine::modules::SwiGLU::forward( g, u, i, stream, config_.swiglu_limit );
	hess_.accumulate( static_cast<int>( &lw - layers_.data() ), 3, i.data, lw.sh_cols, m, stream );
	lin_fwd( i, lw.sh_down, sh_out_, fp8_scratch_, stream );
	if ( lora_ ) lora_site( lora_->w2, i, sh_out_, m, stream );
}

void DeepseekV41Pipeline::ffn_back( DeepseekV41LayerWeights& lw, int m, backend::stream_t stream ) {
	if ( lw.sh_cols > 0 ) {
		shared_expert( lw, m, stream );
		engine::modules::MoERouter::accumulate( moe_out_.ptr<backend::half_t>(), sh_out_.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), m * config_.hidden_size, stream );
	}
}

// A sublayer output's all-reduce and the mHC post-step. Decode-sized rows take the one kernel that reduces y and applies the post-step
// (all_reduce_hc_apply, bit for bit HyperConnection::update after the reduction; y is not written back), prefill chunks the two launches,
// with the reduced output traced under trace_tag when trace_layers is on
void DeepseekV41Pipeline::reduce_update( pod::TensorView& y, int m, backend::stream_t stream, int trace_tag, const HcNext* next ) {
#if ENGINE_BACKEND_CUDA
	if ( ring_ && m <= pod::MAX_BATCH && runtime::options().hc_fuse ) {
		pod::TensorView v = pod::make_tensor_2d( y.data, y.dtype, m, config_.hidden_size );
		if ( next != nullptr && ring_->all_reduce_hc_lagged_norm( v, streams_.ptr<float>(), mhc_post_.ptr<float>(), mhc_comb_.ptr<float>(), next->fn->ptr<const float>(),
				next->base->ptr<const float>(), next->scale->ptr<const float>(), pre_[pre_cur_], next->norm->ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(),
				mhc_inv_rms_.ptr<float>(), mhc_mix_.ptr<float>(), pre_[pre_cur_ ^ 1], config_.hc_sinkhorn_iters, config_.hc_eps, config_.norm_eps, kOutScale, stream ) ) {
			hc_input_done_ = true;
			return;
		}
		ring_->all_reduce_hc_apply( v, streams_.ptr<float>(), mhc_post_.ptr<const float>(), mhc_comb_.ptr<const float>(), stream );
		return;
	}
#endif
	if ( ring_ ) ring_->all_reduce( y, stream );
	if ( trace_tag >= 0 ) trace_tensor( trace_tag, y, m, config_.hidden_size, stream );
	engine::modules::HyperConnection::update( streams_, y, mhc_post_, mhc_comb_, config_.hidden_size, stream, m );
}

// ---- Looped core (loop_dir) ---------------------------------------------------------------------------------------------------------------

void DeepseekV41Pipeline::loop_init( pod::MemoryArena& arena ) {
	const std::string& dir = runtime::options().loop_dir;
	if ( dir.empty() ) return;
	const int T = std::max( 1, runtime::options().loop_passes );
	auto ad = std::make_unique<engine::loop::Adapter>();
	std::string err;
	ENGINE_ASSERT( engine::loop::load_deepseek_v41( dir, T, *ad, &err ), ( "DeepseekV41Pipeline: loop_dir: " + err ).c_str() );
	if ( runtime::options().loop_zero ) engine::loop::zero_extra_passes( *ad );
	const int H = config_.hidden_size, R = pod::MAX_ROWS;
	ENGINE_ASSERT( ad->hidden == H && ad->hc == 4 && ad->core_end <= config_.num_layers, "DeepseekV41Pipeline: the loop adapter does not fit this model" );
	ENGINE_ASSERT( runtime::options().prefill_window <= 0 && ( config_.engram_layers.empty() || *std::max_element( config_.engram_layers.begin(), config_.engram_layers.end() ) < ad->core_start ),
		"DeepseekV41Pipeline: a looped core runs without window prefill (and the Engram layers before it)" );
	loop_.on = true;
	loop_.passes = T;
	loop_.core0 = ad->core_start;
	loop_.core1 = ad->core_end;
	loop_.cd_omega = static_cast<float>( runtime::options().loop_cd_omega );
	loop_.win0 = win_layers_;
	loop_.entry_rank = ad->entry.rank;
	win_layers_ += ( T - 1 ) * ( loop_.core1 - loop_.core0 );
	const size_t n = static_cast<size_t>( R ) * 4 * H;
	if ( T > 1 ) {
		loop_.anchor = dev_alloc<float>( arena, n, false );
		loop_.sprev = dev_alloc<float>( arena, n, false );
		loop_.anchor_pre = dev_alloc<float>( arena, static_cast<size_t>( R ) * 4, false );
		loop_.entry_scratch = dev_alloc<float>( arena, engine::modules::Loop::entry_scratch_floats( H, ad->entry.rank ), false );
	}
	loop_.lora_scratch = dev_alloc<float>( arena, engine::modules::Loop::lora_scratch_floats( R, 128 ), false );
	loop_.host = std::move( ad );
	if ( rank_ == 0 )
		LOG_INFO( "[loop] core layers %d-%d x %d passes (%s): window rows for %d extra layers, %.0f MiB of stream buffers\n", loop_.core0, loop_.core1 - 1, T, dir.c_str(),
			( T - 1 ) * ( loop_.core1 - loop_.core0 ), T > 1 ? 2.0 * n * sizeof( float ) / 1048576.0 : 0.0 );
}

// The adapter's tensors on the device, this rank's slices of the sharded sites (wq_b by heads, wo_a by groups, wo_b by input rows, the shared expert by its columns)
void DeepseekV41Pipeline::loop_upload( backend::stream_t stream ) {
	using engine::loop::Lora;
	const auto& ad = *loop_.host;
	const int H = config_.hidden_size, O = config_.o_lora_rank, hd = DSV4::HD;
	auto up = [&]( const std::vector<float>& v ) {
		float* d = dev_alloc<float>( *arena_, v.size(), false );
		backend::memcpy_sync( d, v.data(), v.size() * sizeof( float ), backend::Copy::H2D );
		return static_cast<const float*>( d );
	};
	// rows [a0, a0 + an) of A, columns [b0, b0 + bn) of B times bs
	auto slice = [&]( const Lora& l, int a0, int an, int b0, int bn, float bs ) {
		LoopLora o;
		if ( an < 0 ) an = l.in;
		if ( bn < 0 ) bn = l.out;
		const std::vector<float> a( l.a.begin() + static_cast<size_t>( a0 ) * l.rank, l.a.begin() + static_cast<size_t>( a0 + an ) * l.rank );
		const std::vector<float>& bf = l.b_for( 1 );
		std::vector<float> b( static_cast<size_t>( l.rank ) * bn );
		for ( int j = 0; j < l.rank; ++j )
			for ( int c = 0; c < bn; ++c ) b[static_cast<size_t>( j ) * bn + c] = bf[static_cast<size_t>( j ) * l.out + b0 + c] * bs;
		o.a = up( a ); o.b = up( b ); o.in = an; o.rank = l.rank; o.out = bn;
		return o;
	};
	auto build = [&]( const std::map<std::string, Lora>& sites, int layer ) {
		LoopLayerLora w;
		auto find = [&]( const std::string& sub ) -> const Lora* {
			const auto it = sites.find( "layers." + std::to_string( layer ) + "." + sub );
			return it == sites.end() ? nullptr : &it->second;
		};
		const auto& lw = layers_[layer];
		const float inv_scale = 1.0f / kOutScale;   // wo_b and the shared expert's down projection output the sublayer divided by kOutScale
		if ( const Lora* l = find( "attn.linears.wq_a" ) ) w.wq_a = slice( *l, 0, -1, 0, -1, 1.0f );
		if ( const Lora* l = find( "attn.linears.wkv" ) ) w.wkv = slice( *l, 0, -1, 0, -1, 1.0f );
		if ( const Lora* l = find( "attn.linears.wq_b" ) ) w.wq_b = slice( *l, 0, -1, rank_ * lh_ * hd, lh_ * hd, 1.0f );
		if ( const Lora* l = find( "attn.linears.wo_b" ) ) w.wo_b = slice( *l, rank_ * gl_ * O, gl_ * O, 0, -1, inv_scale );
		for ( int g = 0; g < gl_; ++g ) {
			const Lora* l = find( "attn.linears.wo_a.g" + std::to_string( rank_ * gl_ + g ) );
			ENGINE_ASSERT( l != nullptr, "DeepseekV41Pipeline::loop_upload: a wo_a group has no LoRA" );
			w.wo_a.push_back( slice( *l, 0, -1, 0, -1, 1.0f ) );
		}
		if ( lw.sh_cols > 0 ) {
			if ( const Lora* l = find( "ffn.shared_experts.w1" ) ) w.w1 = slice( *l, 0, -1, lw.sh_col0, lw.sh_cols, 1.0f );
			if ( const Lora* l = find( "ffn.shared_experts.w3" ) ) w.w3 = slice( *l, 0, -1, lw.sh_col0, lw.sh_cols, 1.0f );
			if ( const Lora* l = find( "ffn.shared_experts.w2" ) ) w.w2 = slice( *l, lw.sh_col0, lw.sh_cols, 0, -1, inv_scale );
		}
		return w;
	};
	for ( int l = loop_.core0; l < loop_.core1; ++l ) loop_.core.push_back( loop_.passes > 1 ? build( ad.core, l ) : LoopLayerLora{} );
	for ( int l = loop_.core1; l < config_.num_layers; ++l ) loop_.coda.push_back( loop_.passes > 1 ? build( ad.coda, l ) : LoopLayerLora{} );
	for ( const auto& e : ad.entry.pass ) {
		LoopState::Entry en;
		en.a = up( *e.a ); en.b = up( *e.b ); en.gs = up( e.gs_tanh ); en.gm = up( e.gm );
		loop_.entry.push_back( en );
	}
	loop_.host.reset();
	if ( rank_ == 0 ) LOG_INFO( "[loop] adapter on the device: %d core and %d coda layers of LoRAs, %zu entries\n", loop_.core1 - loop_.core0, config_.num_layers - loop_.core1, loop_.entry.size() );
}

void DeepseekV41Pipeline::lora_site( const LoopLora& l, const pod::TensorView& x, pod::TensorView y, int m, backend::stream_t stream ) {
	if ( !l.valid() ) return;
	ENGINE_ASSERT( static_cast<int>( x.shape[1] ) == l.in && static_cast<int>( y.shape[1] ) == l.out, "DeepseekV41Pipeline::lora_site: shape mismatch" );
	engine::modules::Loop::lora_add( x.ptr<const backend::half_t>(), l.a, l.b, y.ptr<backend::half_t>(), loop_.lora_scratch, m, l.in, l.rank, l.out, stream );
}

// The looped layers: pass 0 as the stock model, then each extra pass from the workspace entry of the anchor and the previous pass's exit
void DeepseekV41Pipeline::core_passes( int m, backend::stream_t stream ) {
	const int H = config_.hidden_size, nc = loop_.core1 - loop_.core0;
	const size_t stream_bytes = static_cast<size_t>( m ) * 4 * H * sizeof( float ), pre_bytes = static_cast<size_t>( m ) * 4 * sizeof( float );
	const int cur0 = pre_cur_;
	if ( loop_.passes > 1 ) {
		backend::memcpy_async( loop_.anchor, streams_.data, stream_bytes, backend::Copy::D2D, stream );
		backend::memcpy_async( loop_.anchor_pre, pre_[cur0], pre_bytes, backend::Copy::D2D, stream );
	}
	for ( int p = 0; p < loop_.passes; ++p ) {
		if ( p > 0 ) {
			const auto& e = loop_.entry[std::min( p, static_cast<int>( loop_.entry.size() ) ) - 1];
			engine::modules::Loop::entry( loop_.anchor, loop_.sprev, streams_.ptr<float>(), e.a, e.b, e.gs, e.gm, loop_.entry_scratch, m, H, loop_.entry_rank, config_.norm_eps, stream );
			pre_cur_ = cur0;
			backend::memcpy_async( pre_[cur0], loop_.anchor_pre, pre_bytes, backend::Copy::D2D, stream );
		}
		for ( int l = loop_.core0; l < loop_.core1; ++l ) {
			auto& lw = layers_[l];
			lora_ = p > 0 ? &loop_.core[l - loop_.core0] : nullptr;
			win_layer_ = p > 0 ? loop_.win0 + ( p - 1 ) * nc + ( l - loop_.core0 ) : -1;
			attention( l, lw, m, stream );
			trace( 100 + l, m, stream );
			ffn( l, lw, m, stream );
			if ( p == 0 ) steer_layer( l, m, stream );
			trace( l, m, stream );
		}
		if ( p + 1 < loop_.passes ) backend::memcpy_async( loop_.sprev, streams_.data, stream_bytes, backend::Copy::D2D, stream );
	}
	if ( loop_.passes > 1 && loop_.cd_omega != 0.0f ) engine::modules::Loop::loop_cd( streams_.ptr<float>(), loop_.sprev, loop_.cd_omega, m, H, 4, config_.norm_eps, stream );
	lora_ = nullptr;
	win_layer_ = -1;
}

// ---- DSpark drafter ---------------------------------------------------------------------------------------------------------------------

bool DeepseekV41Pipeline::load_dspark( const char* dir, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_ && ds_.enabled, "DeepseekV41Pipeline::load_dspark: the trunk is not loaded or speculator is not dspark" );
	backend::set_device( rank_ );
	ds_.repo = std::make_unique<engine::loader::SafeTensorsRepo>();
	if ( !ds_.repo->open( dir ) ) { LOG_ERROR( "[deepseek_v41] cannot open the drafter directory %s\n", dir ); return false; }
	auto& repo = *ds_.repo;
	auto& arena = *arena_;
	const int H = config_.hidden_size, tp = config_.tp_size, E = ds_.experts;
	const size_t bytes0 = arena.offset_bytes;
	int missing = 0;
	auto need = [&]( bool ok, const std::string& what ) { if ( !ok ) { LOG_ERROR( "[RANK %d] DSPARK MISSING: %s\n", rank_, what.c_str() ); ++missing; } };
	auto bits_of = [&]( const std::string& base ) { const auto* m = repo.find( ( base + ".trellis" ).c_str() ); return m != nullptr && m->ndim == 3 ? engine::modules::trellis_code_from_u16( m->shape[2] ) : 0; };
	ds_.layers.resize( ds_.blocks );
	for ( int l = 0; l < ds_.blocks; ++l ) {
		auto& lw = ds_.layers[l];
		const std::string p = "mtp." + std::to_string( l ) + ".";
		lw.attn_norm = load_vec( repo, p + "attn_norm.weight", arena, pod::DType::FP16 );
		lw.ffn_norm = load_vec( repo, p + "ffn_norm.weight", arena, pod::DType::FP16 );
		lw.q_norm = load_vec( repo, p + "attn.q_norm.weight", arena, pod::DType::FP16 );
		lw.kv_norm = load_vec( repo, p + "attn.kv_norm.weight", arena, pod::DType::FP16 );
		lw.sink = load_vec( repo, p + "attn.attn_sink", arena, pod::DType::FP32, rank_ * lh_, lh_ );
		need( lw.attn_norm.data && lw.ffn_norm.data && lw.q_norm.data && lw.kv_norm.data && lw.sink.data, p + "norms / sink" );
		lw.wq_a = repo.load_linear( ( p + "attn.wq_a" ).c_str(), arena, bits_of( p + "attn.wq_a" ), stream );
		lw.wq_b = repo.load_linear_slice( ( p + "attn.wq_b" ).c_str(), arena, bits_of( p + "attn.wq_b" ), 1, rank_, tp, stream );
		lw.wkv = repo.load_linear( ( p + "attn.wkv" ).c_str(), arena, bits_of( p + "attn.wkv" ), stream );
		lw.wo_b = repo.load_linear_slice( ( p + "attn.wo_b" ).c_str(), arena, bits_of( p + "attn.wo_b" ), 0, rank_, tp, stream );
		need( lw.wq_a.is_valid() && lw.wq_b.is_valid() && lw.wkv.is_valid() && lw.wo_b.is_valid(), p + "attention linears" );
		if ( lw.wo_b.is_valid() ) scale_device_half( lw.wo_b.w2.ptr<backend::half_t>(), static_cast<size_t>( H ), 1.0f / kOutScale, stream );
		for ( int g = 0; g < gl_; ++g ) {
			const std::string b = p + "attn.wo_a.slice." + std::to_string( rank_ * gl_ + g );
			lw.wo_a.push_back( repo.load_linear( b.c_str(), arena, bits_of( b ), stream ) );
			need( lw.wo_a.back().is_valid(), b );
		}
		{
			int shard = -1;
			const auto* meta = repo.find( ( p + "ffn.gate.weight" ).c_str(), &shard );
			need( meta != nullptr && meta->shape[0] == E && meta->shape[1] == H, p + "ffn.gate.weight" );
			if ( meta != nullptr ) {
				const void* src = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta );
				std::vector<backend::half_t> t( static_cast<size_t>( H ) * E );
				for ( int e = 0; e < E; ++e )
					for ( int d = 0; d < H; ++d ) t[static_cast<size_t>( d ) * E + e] = backend::from_float_half( elem_to_float( meta->dtype, src, static_cast<size_t>( e ) * H + d ) );
				lw.router_w_t = dev_tensor( arena, pod::DType::FP16, H, E );
				backend::memcpy_sync( lw.router_w_t.data, t.data(), t.size() * sizeof( backend::half_t ), backend::Copy::H2D );
			}
			lw.router_bias = load_vec( repo, p + "ffn.gate.bias", arena, pod::DType::FP32 );
			need( lw.router_bias.data != nullptr, p + "ffn.gate.bias" );
		}
		if ( rank_ == 0 ) {
			lw.sh_gate = repo.load_linear( ( p + "ffn.shared_experts.w1" ).c_str(), arena, bits_of( p + "ffn.shared_experts.w1" ), stream );
			lw.sh_up = repo.load_linear( ( p + "ffn.shared_experts.w3" ).c_str(), arena, bits_of( p + "ffn.shared_experts.w3" ), stream );
			lw.sh_down = repo.load_linear( ( p + "ffn.shared_experts.w2" ).c_str(), arena, bits_of( p + "ffn.shared_experts.w2" ), stream );
			need( lw.sh_gate.is_valid() && lw.sh_up.is_valid() && lw.sh_down.is_valid(), p + "shared expert" );
			if ( lw.sh_down.is_valid() ) scale_device_half( lw.sh_down.w2.ptr<backend::half_t>(), static_cast<size_t>( H ), 1.0f / kOutScale, stream );
			lw.sh_cols = config_.intermediate_size;
		}
		lw.hc_attn_fn = load_vec( repo, p + "hc_attn_fn", arena, pod::DType::FP32 );
		lw.hc_attn_base = load_vec( repo, p + "hc_attn_base", arena, pod::DType::FP32 );
		lw.hc_attn_scale = load_vec( repo, p + "hc_attn_scale", arena, pod::DType::FP32 );
		lw.hc_ffn_fn = load_vec( repo, p + "hc_ffn_fn", arena, pod::DType::FP32 );
		lw.hc_ffn_base = load_vec( repo, p + "hc_ffn_base", arena, pod::DType::FP32 );
		lw.hc_ffn_scale = load_vec( repo, p + "hc_ffn_scale", arena, pod::DType::FP32 );
		need( lw.hc_attn_fn.data && lw.hc_attn_base.data && lw.hc_attn_scale.data && lw.hc_ffn_fn.data && lw.hc_ffn_base.data && lw.hc_ffn_scale.data, p + "hc" );
		// experts: whole experts, in order, E / tp to a rank (all resident); the router's ids are the engine ids
		{
			ENGINE_ASSERT( E % tp == 0, "DeepseekV41Pipeline::load_dspark: experts must split evenly over the ranks" );
			std::vector<int> perm( E );
			std::iota( perm.begin(), perm.end(), 0 );
			lw.perm = dev_alloc<int>( arena, E, false );
			backend::memcpy_sync( lw.perm, perm.data(), E * sizeof( int ), backend::Copy::H2D );
			const int per = E / tp, e0 = rank_ * per;
			const int bits = bits_of( p + "ffn.experts." + std::to_string( e0 ) + ".w1" );
			DeepseekV41ExpertGroup g;
			g.bits = bits;
			g.first = e0;
			g.count = per;
			g.mw = std::make_unique<pod::MoELayerWeights>();
			auto& mw = *g.mw;
			mw.type = pod::QuantType::TRELLIS;
			mw.num_local_experts = per;
			mw.top_k = ds_.top_k;
			for ( int i = 0; i < per; ++i ) {
				const std::string b = p + "ffn.experts." + std::to_string( e0 + i );
				ENGINE_ASSERT( bits_of( b + ".w1" ) == bits && bits_of( b + ".w2" ) == bits && bits_of( b + ".w3" ) == bits, "DeepseekV41Pipeline::load_dspark: the drafter's experts differ in bit width" );
				mw.gate[i] = repo.load_linear( ( b + ".w1" ).c_str(), arena, bits, stream );
				mw.up[i] = repo.load_linear( ( b + ".w3" ).c_str(), arena, bits, stream );
				mw.down[i] = repo.load_linear( ( b + ".w2" ).c_str(), arena, bits, stream );
				need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
				scale_device_half( mw.down[i].w2.ptr<backend::half_t>(), static_cast<size_t>( H ), 1.0f / kOutScale, stream );
			}
			engine::modules::MoE::init_device_ptrs( mw, arena, stream );
			mw.heat = dev_alloc<uint32_t>( arena, per );
			g.resident.assign( per, 1 );
			g.score.assign( per, 0 );
			lw.groups.push_back( std::move( g ) );
		}
	}
	ds_.main_proj = repo.load_linear( "mtp.0.main_proj", arena, bits_of( "mtp.0.main_proj" ), stream );
	ds_.main_norm = load_vec( repo, "mtp.0.main_norm.weight", arena, pod::DType::FP16 );
	ds_.final_norm = load_vec( repo, "mtp.2.norm.weight", arena, pod::DType::FP16 );
	need( ds_.main_proj.is_valid() && ds_.main_norm.data && ds_.final_norm.data, "main_proj / main_norm / norm" );
	if ( rank_ == 0 ) {
		// the markov bigram head and the confidence head run on rank 0
		int shard = -1;
		const auto* me = repo.find( "mtp.2.markov_head.embed.weight", &shard );
		need( me != nullptr && me->dtype == pod::DType::BF16 && me->shape[0] == config_.vocab_size && me->shape[1] == ds_.markov_rank, "mtp.2.markov_head.embed.weight (BF16)" );
		if ( me != nullptr ) {
			ds_.markov_embed = dev_tensor( arena, pod::DType::BF16, config_.vocab_size, ds_.markov_rank );
			backend::memcpy_sync( ds_.markov_embed.data, engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), me ), me->size_bytes, backend::Copy::H2D );
		}
		ds_.markov_head = load_dense( repo, "mtp.2.markov_head.head", arena, stream );
		need( ds_.markov_head.is_valid(), "mtp.2.markov_head.head" );
		const auto* mc = repo.find( "mtp.2.confidence_head.proj.weight", &shard );
		need( mc != nullptr && static_cast<int>( mc->size_bytes / ( mc->dtype == pod::DType::FP32 ? 4 : 2 ) ) == H + ds_.markov_rank, "mtp.2.confidence_head.proj.weight" );
		if ( mc != nullptr ) {
			ds_.conf_w.resize( H + ds_.markov_rank );
			const void* src = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), mc );
			for ( size_t i = 0; i < ds_.conf_w.size(); ++i )
				ds_.conf_w[i] = elem_to_float( mc->dtype, src, i );
		}
		ds_.d_chain = dev_alloc<int>( arena, 8 );
		ds_.memb = dev_tensor( arena, pod::DType::FP16, 8, ds_.markov_rank );
		ds_.bias = dev_tensor( arena, pod::DType::FP16, 1, config_.vocab_size );
	}
	backend::stream_sync( stream );
	if ( rank_ == 0 || missing > 0 || runtime::options().mem_log ) LOG_INFO( "[RANK %d] DSpark drafter: %.2f GiB (experts at %d bits), missing %d\n", rank_, ( arena.offset_bytes - bytes0 ) / 1073741824.0, ds_.layers[0].groups.empty() ? 0 : ds_.layers[0].groups[0].bits, missing );
	ds_.loaded = missing == 0;
	return ds_.loaded;
}

// The embedding of rows that do not belong to a forward (the drafter's block): the same gather and reduction as embed_tokens, without its bookkeeping
void DeepseekV41Pipeline::embed_raw( const int* token_ids, int count, backend::stream_t stream ) {
	embed_rows_.shape[0] = count;
	if ( rank_ == 0 ) {
		backend::memcpy_async( d_token_ids_, token_ids, count * sizeof( int ), backend::Copy::H2D, stream );
		engine::modules::Embedding::forward( embed_table_, d_token_ids_, count, embed_rows_, stream );
	}
	else {
		backend::memset_async( embed_rows_.data, 0, embed_rows_.size_bytes(), stream );
	}
	if ( ring_ ) ring_->all_reduce( embed_rows_, stream );
}

// Main-KV rows of positions [from, to) of a slot for the drafter's blocks: main_x = main_norm(main_proj(taps)), then each block's wkv, kv_norm, rope
// and the E4M3 grid into its layer of the window ring. Only the last WINDOW positions can matter
void DeepseekV41Pipeline::dspark_ingest( int slot, int from, int to, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	from = std::max( std::max( from, 0 ), to - DSV4::WINDOW );
	const int n = to - from;
	if ( n <= 0 ) return;
	const int H = config_.hidden_size;
	pod::BatchRows br = pod::BatchRows::causal( n, from, slot );
	backend::memcpy_async( ds_.d_ing_rows, &br, br.upload_bytes(), backend::Copy::H2D, stream );
	DSV4::tap_gather( ds_.tap_ring, ds_.taps_in.ptr<backend::half_t>(), slot, from, n, ds_.taps, H, ds_.tap_stride, stream );
	for ( pod::TensorView* t : { &ds_.taps_in, &ds_.mx_pre, &ds_.mx, &ds_.dkv, &ds_.dkvn } ) t->shape[0] = n;
	Linear::forward( ds_.taps_in, ds_.main_proj, ds_.mx_pre, stream );
	RMSNorm::forward( ds_.mx_pre, ds_.main_norm, ds_.mx, config_.norm_eps, 0.0f, stream );
	for ( int l = 0; l < ds_.blocks; ++l ) {
		auto& lw = ds_.layers[l];
		lin_fwd( ds_.mx, lw.wkv, ds_.dkv, fp8_scratch_, stream );
		RMSNorm::forward( ds_.dkv, lw.kv_norm, ds_.dkvn, config_.norm_eps, 0.0f, stream );
		DSV4::window_store( ds_.dkvn.ptr<const backend::half_t>(), win_ring_, rope_plain_, config_.num_layers + l, n, ds_.d_ing_rows, win_slot_stride_, stream );
	}
}

void DeepseekV41Pipeline::dspark_forward( int slot, int pos, int from, int win_start, int anchor, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	ENGINE_ASSERT( ds_.loaded && slot >= 0 && slot < config_.max_slots && pos >= 1 && pos + ds_.block < config_.max_seq, "DeepseekV41Pipeline::dspark_forward: out of range" );
	backend::set_device( rank_ );
	const int H = config_.hidden_size, B = ds_.block, t = pos - 1, L = config_.num_layers;
	const float eps = config_.norm_eps;
	dspark_ingest( slot, from, pos, stream );

	// the block: [anchor, noise ...] at positions pos .. pos + B - 1 (the scratch slot 0 of the block's own keys)
	pod::BatchRows br = pod::BatchRows::causal( B, pos, 0 );
	backend::memcpy_async( ds_.d_blk_rows, &br, br.upload_bytes(), backend::Copy::H2D, stream );
	int tokens[8];
	tokens[0] = anchor;
	for ( int i = 1; i < B; ++i ) tokens[i] = ds_.noise;
	set_rows( B );
	embed_raw( tokens, B, stream );
	engine::modules::HyperConnection::init_streams( embed_rows_, streams_, H, stream, B );
	DSV4::hc_identity_pre( pre_[0], B, stream );
	pre_cur_ = 0;
	const int w0 = std::max( std::max( 0, win_start ), t - DSV4::WINDOW + 1 );
	const int G = DSV4::GROUP_HEADS * DSV4::HD, O = config_.o_lora_rank;
	for ( int l = 0; l < ds_.blocks; ++l ) {
		auto& lw = ds_.layers[l];
		// attention sublayer: the mHC mixes, the block's queries and keys, the window plus the block, the grouped output projection
		float* pre_new = pre_[pre_cur_ ^ 1];
		pod::TensorView pre_view = pod::make_tensor_2d( pre_new, pod::DType::FP32, 1, 4 * B );
		hc_input( lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, pre_view, lw.attn_norm, eps, B, stream );
		pre_cur_ ^= 1;
		lin_fwd2( norm_x_, lw.wq_a, qr_, lw.wkv, kv_, fp8_scratch_, stream );
		RMSNorm::forward( qr_, lw.q_norm, qr_n_, eps, 0.0f, stream );
		lin_fwd( qr_n_, lw.wq_b, q_, fp8_scratch_, stream );
		RMSNorm::forward( kv_, lw.kv_norm, kv_n_, eps, 0.0f, stream );
		DSV4::window_store( kv_n_.ptr<const backend::half_t>(), ds_.blk_ring, rope_plain_, 0, B, ds_.d_blk_rows, 0, stream );
		DSV4::dspark_attend( q_.ptr<const backend::half_t>(), win_ring_, ds_.blk_ring, lw.sink.ptr<const float>(), rope_plain_, o_g_.ptr<backend::half_t>(), lh_, L + l, B,
			ds_.d_blk_rows, slot, w0, t, win_slot_stride_, attend_ws_, stream );
		for ( int g = 0; g < gl_; ++g ) {
			pod::TensorView in = view( o_g_, static_cast<size_t>( g ) * B * G, B, G );
			pod::TensorView out = view( woa_out_, static_cast<size_t>( g ) * B * O, B, O );
			lin_fwd( in, lw.wo_a[g], out, fp8_scratch_, stream );
		}
		DSV4::concat_groups( woa_out_.ptr<const backend::half_t>(), woa_cat_.ptr<backend::half_t>(), gl_, O, B, stream );
		lin_fwd( woa_cat_, lw.wo_b, attn_out_, fp8_scratch_, stream );
		reduce_update( attn_out_, B, stream );
		// the MoE sublayer: 128 experts, 3 per token
		ffn_front( lw, B, stream, ds_.experts, ds_.top_k );
		ffn_experts( lw, B, stream );
		ffn_back( lw, B, stream );
		reduce_update( moe_out_, B, stream );
	}
	// the last pre-mix collapses the streams, the drafter's own final norm, the trunk's head over this rank's vocabulary shard
	DSV4::hc_collapse_norm( streams_.ptr<const float>(), pre_[pre_cur_], ds_.final_norm.ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(), nullptr, 1.0f, H, eps, B, stream );
	logits_.shape[0] = B;
	Linear::forward( norm_x_, lm_head_, logits_, stream );
}

void DeepseekV41Pipeline::dspark_chain( const backend::half_t* const* peer_shards, int peer_cols, int anchor, int* drafts, float* conf, backend::stream_t stream ) {
	using engine::modules::Linear;
	ENGINE_ASSERT( ds_.loaded && rank_ == 0, "DeepseekV41Pipeline::dspark_chain: rank 0 only" );
	backend::set_device( rank_ );
	const int B = ds_.block, V = config_.vocab_size, H = config_.hidden_size, R = ds_.markov_rank;
	last_rows_ = std::max( last_rows_, B );   // gather_logits reads up to the rows the last forward left
	pod::TensorView full = gather_logits( B, peer_shards, peer_cols, stream );
	backend::memcpy_async( ds_.d_chain, &anchor, sizeof( int ), backend::Copy::H2D, stream );
	for ( int i = 0; i < B; ++i ) {
		// logits[i] += markov bias of the previous token; its argmax is the next token
		pod::TensorView memb_i = view( ds_.memb, static_cast<size_t>( i ) * R, 1, R );
		engine::modules::Embedding::forward( ds_.markov_embed, ds_.d_chain + i, 1, memb_i, stream );
		Linear::forward( memb_i, ds_.markov_head, ds_.bias, stream );
		pod::TensorView row = view( full, static_cast<size_t>( i ) * V, 1, V );
		engine::modules::MoERouter::accumulate( row.ptr<backend::half_t>(), ds_.bias.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), V, stream );
		engine::modules::Elementwise::batched_argmax_range( row, d_argmax_idx_, nullptr, V, 1, 0, stream );
		backend::memcpy_async( ds_.d_chain + i + 1, d_argmax_idx_, sizeof( int ), backend::Copy::D2D, stream );
	}
	int chain[8] = {};
	std::vector<backend::half_t> memb( static_cast<size_t>( B ) * R );
	std::vector<float> st( static_cast<size_t>( B ) * 4 * H ), pre( static_cast<size_t>( B ) * 4 );
	backend::memcpy_async( chain, ds_.d_chain, ( B + 1 ) * sizeof( int ), backend::Copy::D2H, stream );
	backend::memcpy_async( memb.data(), ds_.memb.data, memb.size() * sizeof( backend::half_t ), backend::Copy::D2H, stream );
	backend::memcpy_async( st.data(), streams_.data, st.size() * sizeof( float ), backend::Copy::D2H, stream );
	backend::memcpy_async( pre.data(), pre_[pre_cur_], pre.size() * sizeof( float ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	for ( int i = 0; i < B; ++i ) {
		drafts[i] = chain[i + 1];
		// confidence: proj(cat(hc-collapsed hidden before the final norm, markov embedding of the token that fed this position))
		double acc = 0.0;
		for ( int d = 0; d < H; ++d ) {
			float x = 0.0f;
			for ( int k = 0; k < 4; ++k ) x += pre[static_cast<size_t>( i ) * 4 + k] * st[( static_cast<size_t>( i ) * 4 + k ) * H + d];
			acc += static_cast<double>( ds_.conf_w[d] ) * x;
		}
		for ( int c = 0; c < R; ++c ) acc += static_cast<double>( ds_.conf_w[H + c] ) * backend::to_float( memb[static_cast<size_t>( i ) * R + c] );
		conf[i] = static_cast<float>( acc );
	}
}


// ---- DFly2 drafter -----------------------------------------------------------------------------------------------------------------------

bool DeepseekV41Pipeline::load_dfly2( const char* dir, backend::stream_t stream ) {
	ENGINE_ASSERT( weights_loaded_ && df_.enabled, "DeepseekV41Pipeline::load_dfly2: the trunk is not loaded or speculator is not dfly2" );
	backend::set_device( rank_ );
	std::string err;
	auto& c = df_.cfg;
	if ( !engine::spec::read_dfly2_config( dir, c, &err ) ) { LOG_ERROR( "[deepseek_v41] DFly2 drafter %s: %s\n", dir, err.c_str() ); return false; }
	const int H = config_.hidden_size, tp = config_.tp_size, O = config_.o_lora_rank;
	if ( c.kind != engine::spec::DFly2Config::Kind::DSV41 || c.hidden != H || c.heads != config_.num_heads || c.head_dim != DSV4::HD || c.corr_intermediate != H ||
		c.layers != 3 || c.block_size > 16 || c.index_layers != c.kv_layers || c.local_window != DSV4::WINDOW || c.index_topk != DSV4::TOPK || c.top_k != config_.top_k ||
		c.swiglu_limit != config_.swiglu_limit ) {
		LOG_ERROR( "[deepseek_v41] DFly2 drafter %s does not fit this model\n", dir );
		return false;
	}
	std::vector<std::string> problems;
	if ( !engine::spec::dfly2_check_checkpoint( dir, c, &problems ) ) {
		for ( const auto& p : problems ) LOG_ERROR( "[deepseek_v41] DFly2 drafter: %s\n", p.c_str() );
		return false;
	}
	df_.repo = std::make_unique<engine::loader::SafeTensorsRepo>();
	if ( !df_.repo->open( dir ) ) { LOG_ERROR( "[deepseek_v41] cannot open the drafter directory %s\n", dir ); return false; }
	auto& repo = *df_.repo;
	auto& arena = *arena_;
	const size_t bytes0 = arena.offset_bytes;
	const int E = c.experts;
	int missing = 0;
	auto need = [&]( bool ok, const std::string& what ) { if ( !ok ) { LOG_ERROR( "[RANK %d] DFLY2 MISSING: %s\n", rank_, what.c_str() ); ++missing; } };
	const int QH = lh_ * DSV4::HD;
	// a dense projection (window of rows / columns, output scale): NVFP4 from the checkpoint's BF16 (round to nearest; dfly2_nvfp4_dense) when its shape suits the kernel, else FP16
	const bool dense_fp4 = runtime::options().dfly2_nvfp4_dense;
	auto dense = [&]( const std::string& name, int row0 = 0, int rows = -1, int col0 = 0, int cols = -1, float scale = 1.0f ) {
		if ( dense_fp4 ) {
			const auto* m = repo.find( ( name + ".weight" ).c_str() );
			if ( m != nullptr && m->ndim == 2 && ( m->dtype == pod::DType::BF16 || m->dtype == pod::DType::FP16 ) ) {
				const int n0 = row0, nc = rows < 0 ? m->shape[0] : rows, k0 = col0, kc = cols < 0 ? m->shape[1] : cols;
				if ( nc % 32 == 0 && kc % 64 == 0 ) {
					pod::LinearWeight q = repo.quantize_nvfp4( name.c_str(), arena, &n0, &nc, 1, k0, kc, 0, stream );
					if ( q.is_valid() ) {
						q.alpha *= scale;
						return q;
					}
				}
			}
		}
		return load_dense( repo, name, arena, stream, row0, rows, col0, cols, scale );
	};
	df_.layers.resize( c.layers );
	for ( int l = 0; l < c.layers; ++l ) {
		auto& lw = df_.layers[l];
		const std::string p = "model.layers." + std::to_string( l ) + ".";
		lw.attn_norm = load_vec( repo, p + "attn_norm.weight", arena, pod::DType::FP16 );
		lw.ffn_norm = load_vec( repo, p + "ffn_norm.weight", arena, pod::DType::FP16 );
		lw.q_norm = load_vec( repo, p + "attn.q_norm.weight", arena, pod::DType::FP16 );
		lw.kv_norm = load_vec( repo, p + "attn.kv_norm.weight", arena, pod::DType::FP16 );
		lw.sink = load_vec( repo, p + "attn.attn_sink", arena, pod::DType::FP32, rank_ * lh_, lh_ );
		need( lw.attn_norm.data && lw.ffn_norm.data && lw.q_norm.data && lw.kv_norm.data && lw.sink.data, p + "norms / sink" );
		lw.wq_a = dense( p + "attn.wq_a" );
		lw.wq_b = dense( p + "attn.wq_b", rank_ * QH, QH );
		lw.wkv = dense( p + "attn.wkv" );
		lw.wo_b = dense( p + "attn.wo_b", 0, -1, rank_ * gl_ * O, gl_ * O, 1.0f / kOutScale );
		need( lw.wq_a.is_valid() && lw.wq_b.is_valid() && lw.wkv.is_valid() && lw.wo_b.is_valid(), p + "attention linears" );
		for ( int g = 0; g < gl_; ++g ) {
			lw.wo_a.push_back( dense( p + "attn.wo_a", ( rank_ * gl_ + g ) * O, O ) );
			need( lw.wo_a.back().is_valid(), p + "attn.wo_a group" );
		}
		{
			int shard = -1;
			const auto* meta = repo.find( ( p + "ffn.gate.weight" ).c_str(), &shard );
			need( meta != nullptr && meta->shape[0] == E && meta->shape[1] == H, p + "ffn.gate.weight" );
			if ( meta != nullptr ) {
				const void* src = engine::loader::safetensors_get_data_cpu( *repo.get_shard( shard ), meta );
				std::vector<backend::half_t> t( static_cast<size_t>( H ) * E );
				for ( int e = 0; e < E; ++e )
					for ( int d = 0; d < H; ++d ) t[static_cast<size_t>( d ) * E + e] = backend::from_float_half( elem_to_float( meta->dtype, src, static_cast<size_t>( e ) * H + d ) );
				lw.router_w_t = dev_tensor( arena, pod::DType::FP16, H, E );
				backend::memcpy_sync( lw.router_w_t.data, t.data(), t.size() * sizeof( backend::half_t ), backend::Copy::H2D );
			}
			lw.router_bias = load_vec( repo, p + "ffn.gate.bias", arena, pod::DType::FP32 );
			need( lw.router_bias.data != nullptr, p + "ffn.gate.bias" );
		}
		if ( rank_ == 0 ) {
			lw.sh_gate = dense( p + "ffn.shared_experts.w1" );
			lw.sh_up = dense( p + "ffn.shared_experts.w3" );
			lw.sh_down = dense( p + "ffn.shared_experts.w2", 0, -1, 0, -1, 1.0f / kOutScale );
			need( lw.sh_gate.is_valid() && lw.sh_up.is_valid() && lw.sh_down.is_valid(), p + "shared expert" );
			lw.sh_cols = c.moe_inter;
		}
		lw.hc_attn_fn = load_vec( repo, p + "hc_attn_fn", arena, pod::DType::FP32 );
		lw.hc_attn_base = load_vec( repo, p + "hc_attn_base", arena, pod::DType::FP32 );
		lw.hc_attn_scale = load_vec( repo, p + "hc_attn_scale", arena, pod::DType::FP32 );
		lw.hc_ffn_fn = load_vec( repo, p + "hc_ffn_fn", arena, pod::DType::FP32 );
		lw.hc_ffn_base = load_vec( repo, p + "hc_ffn_base", arena, pod::DType::FP32 );
		lw.hc_ffn_scale = load_vec( repo, p + "hc_ffn_scale", arena, pod::DType::FP32 );
		need( lw.hc_attn_fn.data && lw.hc_attn_base.data && lw.hc_attn_scale.data && lw.hc_ffn_fn.data && lw.hc_ffn_base.data && lw.hc_ffn_scale.data, p + "hc" );
		// the MXFP4 experts as the checkpoint holds them: whole experts, E / tp to a rank, the router's ids are the engine ids
		ENGINE_ASSERT( E % tp == 0, "DeepseekV41Pipeline::load_dfly2: experts must split evenly over the ranks" );
		std::vector<int> perm( E );
		std::iota( perm.begin(), perm.end(), 0 );
		lw.perm = dev_alloc<int>( arena, E, false );
		backend::memcpy_sync( lw.perm, perm.data(), E * sizeof( int ), backend::Copy::H2D );
		// EXL3 (volta_quantize's output) or the MXFP4 of the checkpoint
		const bool trellis = repo.find( ( p + "ffn.experts.0.w1.trellis" ).c_str() ) != nullptr;
		lw.fp4_experts = !trellis;
		const int per = E / tp, e0 = rank_ * per;
		DeepseekV41ExpertGroup g;
		g.first = e0;
		g.count = per;
		g.mw = std::make_unique<pod::MoELayerWeights>();
		auto& mw = *g.mw;
		mw.type = trellis ? pod::QuantType::TRELLIS : pod::QuantType::MXFP4;
		mw.num_local_experts = per;
		mw.num_experts = E;
		mw.top_k = c.top_k;
		auto bits_of = [&]( const std::string& base ) { const auto* m = repo.find( ( base + ".trellis" ).c_str() ); return m != nullptr && m->ndim == 3 ? engine::modules::trellis_code_from_u16( m->shape[2] ) : 0; };
		for ( int i = 0; i < per; ++i ) {
			const std::string b = p + "ffn.experts." + std::to_string( e0 + i );
			if ( trellis ) {
				mw.gate[i] = repo.load_linear( ( b + ".w1" ).c_str(), arena, bits_of( b + ".w1" ), stream );
				mw.up[i] = repo.load_linear( ( b + ".w3" ).c_str(), arena, bits_of( b + ".w3" ), stream );
				mw.down[i] = repo.load_linear( ( b + ".w2" ).c_str(), arena, bits_of( b + ".w2" ), stream );
				if ( mw.down[i].is_valid() ) scale_device_half( mw.down[i].w2.ptr<backend::half_t>(), static_cast<size_t>( H ), 1.0f / kOutScale, stream );   // the stream's scale, as the trunk's EXL3 experts
			}
			else {
				mw.gate[i] = repo.load_mxfp4( ( b + ".w1" ).c_str(), arena, 1, 0, -1, stream, nullptr );
				mw.up[i] = repo.load_mxfp4( ( b + ".w3" ).c_str(), arena, 1, 0, -1, stream, nullptr );
				mw.down[i] = repo.load_mxfp4( ( b + ".w2" ).c_str(), arena, 0, 0, -1, stream, nullptr );
			}
			need( mw.gate[i].is_valid() && mw.up[i].is_valid() && mw.down[i].is_valid(), b );
		}
		if ( trellis && per > 0 ) g.bits = ( mw.gate[0].bits & 15 ) | ( ( mw.up[0].bits & 15 ) << 4 ) | ( ( mw.down[0].bits & 15 ) << 8 );
		engine::modules::MoE::init_device_ptrs( mw, arena, stream );
		mw.heat = dev_alloc<uint32_t>( arena, per );
		g.resident.assign( per, 1 );
		g.score.assign( per, 0 );
		lw.groups.push_back( std::move( g ) );
	}
	if ( moe_scratch_.fp4_ws == nullptr && !df_.layers.empty() && df_.layers[0].fp4_experts ) moe_scratch_.fp4_ws = engine::core::arena_alloc( arena, engine::modules::FP4MoE::scratch_bytes( config_.top_k, H, config_.intermediate_size ), 256 );
	// fusion and the hidden correction (small, replicated; the attention part sliced by heads and groups)
	// the fusion and the correction MLP are split over the ranks (eh_proj and down_proj by inputs, gate_proj and up_proj by outputs) and meet in an all-reduce
	const int Hs = H / tp;
	df_.eh_proj = dense( "model.mtp_fusion.eh_proj", 0, -1, rank_ * 2 * Hs, 2 * Hs );
	df_.enorm = load_vec( repo, "model.mtp_fusion.enorm.weight", arena, pod::DType::FP16 );
	df_.hnorm = load_vec( repo, "model.mtp_fusion.hnorm.weight", arena, pod::DType::FP16 );
	df_.fgate = load_vec( repo, "model.mtp_fusion.gate", arena, pod::DType::FP16 );
	df_.final_norm = load_vec( repo, "model.final_norm.weight", arena, pod::DType::FP16 );
	const std::string hc = "model.hidden_correction.", ha = hc + "attention.";
	df_.hidden_norm = load_vec( repo, hc + "hidden_norm.weight", arena, pod::DType::FP16 );
	df_.embed_norm = load_vec( repo, hc + "embed_norm.weight", arena, pod::DType::FP16 );
	df_.gate_proj = dense( hc + "gate_proj", rank_ * Hs, Hs );
	df_.up_proj = dense( hc + "up_proj", rank_ * Hs, Hs );
	df_.down_proj = dense( hc + "down_proj", 0, -1, rank_ * Hs, Hs );
	df_.q_in = dense( ha + "q_in" );
	df_.q_norm = load_vec( repo, ha + "q_norm.weight", arena, pod::DType::FP16 );
	df_.wq_b = dense( ha + "wq_b", rank_ * QH, QH );
	df_.kv_in = dense( ha + "kv_in" );
	df_.kv_norm = load_vec( repo, ha + "kv_norm.weight", arena, pod::DType::FP16 );
	df_.block_gate = dense( ha + "block_gate", rank_ * lh_, lh_ );
	df_.wo_b = dense( ha + "wo_b", 0, -1, rank_ * gl_ * O, gl_ * O );
	for ( int g = 0; g < gl_; ++g ) df_.wo_a.push_back( dense( ha + "wo_a", ( rank_ * gl_ + g ) * O, O ) );
	df_.attn_sink = load_vec( repo, ha + "attn_sink", arena, pod::DType::FP32, rank_ * lh_, lh_ );
	df_.block_sink = load_vec( repo, ha + "block_sink", arena, pod::DType::FP32, rank_ * lh_, lh_ );
	df_.rel_bias = load_vec( repo, ha + "block_rel_bias", arena, pod::DType::FP32, rank_ * lh_ * 16, lh_ * 16 );
	df_.gate_bias = load_vec( repo, ha + "block_gate_bias", arena, pod::DType::FP32, rank_ * lh_ * 16, lh_ * 16 );
	need( df_.eh_proj.is_valid() && df_.enorm.data && df_.hnorm.data && df_.fgate.data && df_.final_norm.data, "fusion / final norm" );
	need( df_.hidden_norm.data && df_.embed_norm.data && df_.gate_proj.is_valid() && df_.up_proj.is_valid() && df_.down_proj.is_valid(), "hidden correction" );
	need( df_.q_in.is_valid() && df_.q_norm.data && df_.wq_b.is_valid() && df_.kv_in.is_valid() && df_.kv_norm.data && df_.block_gate.is_valid() && df_.wo_b.is_valid() && !df_.wo_a.empty() &&
		df_.wo_a.back().is_valid(), "correction attention" );
	need( df_.attn_sink.data && df_.block_sink.data && df_.rel_bias.data && df_.gate_bias.data, "correction sinks / biases" );
	backend::stream_sync( stream );
	if ( rank_ == 0 || missing > 0 || runtime::options().mem_log ) LOG_INFO( "[RANK %d] DFly2 drafter: %.2f GiB (%s experts, %s dense), missing %d\n", rank_, ( arena.offset_bytes - bytes0 ) / 1073741824.0, df_.layers.empty() || df_.layers[0].fp4_experts ? "MXFP4" : "EXL3", dense_fp4 ? "NVFP4" : "FP16", missing );
	if ( !runtime::options().dfly2_hessian_dir.empty() && rank_ == 0 ) {
		for ( int l = 0; l < c.layers && l < 3; ++l ) {
			df_.hess[l] = static_cast<float*>( engine::core::arena_alloc( arena, static_cast<size_t>( H ) * H * sizeof( float ), 128 ) );
			backend::memset_sync( df_.hess[l], 0, static_cast<size_t>( H ) * H * sizeof( float ) );
		}
	}
	df_.loaded = missing == 0;
	return df_.loaded;
}

// The block's rows [anchor, mask ...] at positions pos .. pos + B - 1: slot 0 fuses the anchor with the target's final hidden of position pos - 1, the
// draft layers attend over the paired target layer's window and the selection of that row plus the block's own keys, and leave hid [B, hidden]
void DeepseekV41Pipeline::dfly2_backbone( int slot, int pos, int anchor, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	ENGINE_ASSERT( df_.loaded && slot >= 0 && slot < config_.max_slots && pos >= 1 && pos + df_.cfg.block_size < config_.max_seq, "DeepseekV41Pipeline::dfly2_backbone: out of range" );
	backend::set_device( rank_ );
	const auto& c = df_.cfg;
	const int H = config_.hidden_size, B = c.block_size, t = pos - 1;
	const float eps = c.rms_eps;
	pod::BatchRows br = pod::BatchRows::causal( B, pos, 0 );
	backend::memcpy_async( df_.d_blk_rows, &br, br.upload_bytes(), backend::Copy::H2D, stream );
	int tokens[16];
	tokens[0] = anchor;
	for ( int i = 1; i < B; ++i ) tokens[i] = c.mask_token_id;
	set_rows( B );
	embed_raw( tokens, B, stream );
	backend::memcpy_async( df_.a_emb.data, embed_rows_.data, static_cast<size_t>( H ) * sizeof( backend::half_t ), backend::Copy::D2D, stream );
	{
		// slot 0: anchor + gate * eh_proj([enorm(anchor embedding); hnorm(the final hidden of the row before it)])
		pod::TensorView c0 = view( df_.comb, 0, 1, H ), c1 = view( df_.comb, H, 1, H );
		pod::TensorView hrow = pod::make_tensor_2d( df_.hid_ring + ( static_cast<size_t>( slot ) * DSV4::WINDOW + t % DSV4::WINDOW ) * H, pod::DType::FP16, 1, H );
		RMSNorm::forward( df_.a_emb, df_.enorm, c0, eps, 0.0f, stream );
		RMSNorm::forward( hrow, df_.hnorm, c1, eps, 0.0f, stream );
		pod::TensorView comb_s = pod::make_tensor_2d( df_.comb.ptr<backend::half_t>() + static_cast<size_t>( rank_ ) * 2 * ( H / config_.tp_size ), pod::DType::FP16, 1, 2 * ( H / config_.tp_size ) );
		Linear::forward( comb_s, df_.eh_proj, df_.cn, stream );
		if ( ring_ ) ring_->all_reduce( df_.cn, stream );
		DSV4::gate_add( embed_rows_.ptr<backend::half_t>(), df_.a_emb.ptr<const backend::half_t>(), df_.fgate.ptr<const backend::half_t>(), df_.cn.ptr<const backend::half_t>(), H, stream );
	}
	engine::modules::HyperConnection::init_streams( embed_rows_, streams_, H, stream, B );
	DSV4::hc_identity_pre( pre_[0], B, stream );
	pre_cur_ = 0;
	const int w0 = std::max( 0, t - DSV4::WINDOW + 1 );
	const int O = config_.o_lora_rank, G = DSV4::GROUP_HEADS * DSV4::HD;
	for ( int l = 0; l < c.layers; ++l ) {
		auto& lw = df_.layers[l];
		const int P = c.kv_layers[l], src = layers_[P].kv_src;
		float* pre_new = pre_[pre_cur_ ^ 1];
		pod::TensorView pre_view = pod::make_tensor_2d( pre_new, pod::DType::FP32, 1, 4 * B );
		hc_input( lw.hc_attn_fn, lw.hc_attn_base, lw.hc_attn_scale, pre_view, lw.attn_norm, eps, B, stream );
		pre_cur_ ^= 1;
		lin_fwd2( norm_x_, lw.wq_a, qr_, lw.wkv, kv_, fp8_scratch_, stream );
		RMSNorm::forward( qr_, lw.q_norm, qr_n_, eps, 0.0f, stream );
		lin_fwd( qr_n_, lw.wq_b, q_, fp8_scratch_, stream );
		RMSNorm::forward( kv_, lw.kv_norm, kv_n_, eps, 0.0f, stream );
		DSV4::window_store( kv_n_.ptr<const backend::half_t>(), df_.blk_ring, rope_comp_, 0, B, df_.d_blk_rows, 0, stream );
		const size_t at = static_cast<size_t>( slot ) * DSV4::WINDOW + t % DSV4::WINDOW;
		DSV4::dfly_attend( q_.ptr<const backend::half_t>(), win_ring_, comp_kv_[src], df_.sel_ring[l] + at * DSV4::TOPK, df_.nsel_ring[l] + at, df_.blk_ring, nullptr,
			lw.sink.ptr<const float>(), rope_comp_, df_.lat.ptr<backend::half_t>(), lh_, P, B, df_.d_blk_rows, slot, w0, t, win_slot_stride_, comp_pool_of( src ), pos, B, df_.ws, DFlyState::kSplits, stream );
		DSV4::dfly_finish( df_.lat.ptr<const backend::half_t>(), nullptr, nullptr, nullptr, rope_comp_, o_g_.ptr<backend::half_t>(), lh_, B, df_.d_blk_rows, 0, stream );
		for ( int g = 0; g < gl_; ++g ) {
			pod::TensorView in = view( o_g_, static_cast<size_t>( g ) * B * G, B, G );
			pod::TensorView out = view( woa_out_, static_cast<size_t>( g ) * B * O, B, O );
			lin_fwd( in, lw.wo_a[g], out, fp8_scratch_, stream );
		}
		DSV4::concat_groups( woa_out_.ptr<const backend::half_t>(), woa_cat_.ptr<backend::half_t>(), gl_, O, B, stream );
		lin_fwd( woa_cat_, lw.wo_b, attn_out_, fp8_scratch_, stream );
		reduce_update( attn_out_, B, stream );
		ffn_front( lw, B, stream, c.experts, c.top_k );
		if ( df_.hess[l] != nullptr ) dfly_capture( l, B, stream );
		ffn_experts( lw, B, stream );
		ffn_back( lw, B, stream );
		reduce_update( moe_out_, B, stream );
	}
	DSV4::hc_collapse_norm( streams_.ptr<const float>(), pre_[pre_cur_], df_.final_norm.ptr<const backend::half_t>(), norm_x_.ptr<backend::half_t>(), nullptr, 1.0f, H, eps, B, stream );
	backend::memcpy_async( df_.hid.data, norm_x_.data, static_cast<size_t>( B ) * H * sizeof( backend::half_t ), backend::Copy::D2D, stream );
}

// The correction of block slot s: h = hid[s] + SwiGLU(norm(hid[s]), norm(previous token's embedding)) + the gated attention (the target layer's cache read
// and the block's keys of slots 0 .. s), then this rank's share of the head's argmax
void DeepseekV41Pipeline::dfly2_step( int slot, int pos, int s, int prev_token, int* tok, float* val, float* part, backend::stream_t stream ) {
	using engine::modules::Linear;
	using engine::modules::RMSNorm;
	ENGINE_ASSERT( df_.loaded && s >= 1 && s < df_.cfg.block_size, "DeepseekV41Pipeline::dfly2_step: out of range" );
	backend::set_device( rank_ );
	const auto& c = df_.cfg;
	const int H = config_.hidden_size, t = pos - 1, O = config_.o_lora_rank, G = DSV4::GROUP_HEADS * DSV4::HD;
	const float eps = c.rms_eps;
	const int lsrc = c.attentive_source, P = c.kv_layers[lsrc], src = layers_[P].kv_src;
	set_rows( 1 );
	pod::BatchRows br = pod::BatchRows::causal( 1, pos + s, 0 );
	backend::memcpy_async( df_.d_row, &br, br.upload_bytes(), backend::Copy::H2D, stream );
	embed_raw( &prev_token, 1, stream );
	backend::memcpy_async( df_.prev_emb.data, embed_rows_.data, static_cast<size_t>( H ) * sizeof( backend::half_t ), backend::Copy::D2D, stream );
	pod::TensorView c0 = view( df_.comb, 0, 1, H ), c1 = view( df_.comb, H, 1, H );
	auto norm_in = [&]( const pod::TensorView& h, const pod::TensorView& e ) {
		RMSNorm::forward( h, df_.hidden_norm, c0, eps, 0.0f, stream );
		RMSNorm::forward( e, df_.embed_norm, c1, eps, 0.0f, stream );
	};
	pod::TensorView hid_s = view( df_.hid, static_cast<size_t>( s ) * H, 1, H );
	if ( s == 1 ) {
		// the block's key of slot 0: kv_in of [hidden_norm(hid[0]); embed_norm(anchor embedding)]
		pod::TensorView hid_0 = view( df_.hid, 0, 1, H );
		norm_in( hid_0, df_.a_emb );
		Linear::forward( df_.comb, df_.kv_in, df_.ckv, stream );
		RMSNorm::forward( df_.ckv, df_.kv_norm, df_.ckvn, eps, 0.0f, stream );
		DSV4::window_store( df_.ckvn.ptr<const backend::half_t>(), df_.cblk_ring, rope_comp_, 0, 1, df_.d_blk_rows, 0, stream );
	}
	norm_in( hid_s, df_.prev_emb );
	{
		// this rank's quarter of the correction MLP: a partial of its output, summed with the attention's in the all-reduce below
		pod::TensorView g = df_.cg, u = df_.cu, i = df_.ci;
		g.shape[1] = u.shape[1] = i.shape[1] = H / config_.tp_size;
		Linear::forward( df_.comb, df_.gate_proj, g, stream );
		Linear::forward( df_.comb, df_.up_proj, u, stream );
		engine::modules::SwiGLU::forward( g, u, i, stream, 0.0f );
		Linear::forward( i, df_.down_proj, df_.cdelta, stream );
	}
	Linear::forward( df_.comb, df_.q_in, df_.cq, stream );
	RMSNorm::forward( df_.cq, df_.q_norm, df_.cq_n, eps, 0.0f, stream );
	Linear::forward( df_.cq_n, df_.wq_b, df_.cqb, stream );
	Linear::forward( df_.comb, df_.kv_in, df_.ckv, stream );
	RMSNorm::forward( df_.ckv, df_.kv_norm, df_.ckvn, eps, 0.0f, stream );
	DSV4::window_store( df_.ckvn.ptr<const backend::half_t>(), df_.cblk_ring, rope_comp_, 0, 1, df_.d_row, 0, stream );
	const size_t at = static_cast<size_t>( slot ) * DSV4::WINDOW + t % DSV4::WINDOW;
	const int w0 = std::max( 0, t - DSV4::WINDOW + 1 );
	DSV4::dfly_attend( df_.cqb.ptr<const backend::half_t>(), win_ring_, comp_kv_[src], df_.sel_ring[lsrc] + at * DSV4::TOPK, df_.nsel_ring[lsrc] + at, nullptr, nullptr,
		df_.attn_sink.ptr<const float>(), rope_comp_, df_.cctx.ptr<backend::half_t>(), lh_, P, 1, df_.d_row, slot, w0, t, win_slot_stride_, comp_pool_of( src ), 0, 0, df_.ws, DFlyState::kSplits, stream );
	DSV4::dfly_attend( df_.cqb.ptr<const backend::half_t>(), nullptr, nullptr, nullptr, nullptr, df_.cblk_ring, df_.rel_bias.ptr<const float>(), df_.block_sink.ptr<const float>(),
		rope_comp_, df_.cblk.ptr<backend::half_t>(), lh_, 0, 1, df_.d_row, slot, 0, -1, 0, DSPool{}, pos, -1, nullptr, 1, stream );
	Linear::forward( df_.comb, df_.block_gate, df_.cgate, stream );
	DSV4::dfly_finish( df_.cctx.ptr<const backend::half_t>(), df_.cblk.ptr<const backend::half_t>(), df_.cgate.ptr<const backend::half_t>(), df_.gate_bias.ptr<const float>(), rope_comp_,
		o_g_.ptr<backend::half_t>(), lh_, 1, df_.d_row, s, stream );
	for ( int g = 0; g < gl_; ++g ) {
		pod::TensorView in = view( o_g_, static_cast<size_t>( g ) * G, 1, G );
		pod::TensorView out = view( woa_out_, static_cast<size_t>( g ) * O, 1, O );
		lin_fwd( in, df_.wo_a[g], out, fp8_scratch_, stream );
	}
	DSV4::concat_groups( woa_out_.ptr<const backend::half_t>(), woa_cat_.ptr<backend::half_t>(), gl_, O, 1, stream );
	lin_fwd( woa_cat_, df_.wo_b, attn_out_, fp8_scratch_, stream );
	engine::modules::MoERouter::accumulate( attn_out_.ptr<backend::half_t>(), df_.cdelta.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), H, stream );
	if ( ring_ ) ring_->all_reduce( attn_out_, stream );
	backend::memcpy_async( df_.h_out.data, hid_s.data, static_cast<size_t>( H ) * sizeof( backend::half_t ), backend::Copy::D2D, stream );
	engine::modules::MoERouter::accumulate( df_.h_out.ptr<backend::half_t>(), attn_out_.ptr<const backend::half_t>(), backend::from_float_half( 1.0f ), H, stream );
	pod::TensorView l1 = view( logits_, 0, 1, lm_shard_cols_ );
	Linear::forward( df_.h_out, lm_head_, l1, stream );
	last_rows_ = std::max( last_rows_, 1 );
	engram_hint( slot, pos + s - 1, prev_token );   // while the GPU runs this step
	sample_local( tok, val, 1, stream );
	if ( part != nullptr ) lse_local( part, 1, stream );
}

// Snapshot layout (the caches' packed rows, DSV4): [window: layers x WINDOW rows, positions tokens - WINDOW .. tokens - 1] [option keep's route
// counts] then per kv source
// [compressed entries [from / r, tokens / r) | index keys of the same entries], then the Engram ids of [from, tokens) (int32)
size_t DeepseekV41Pipeline::seq_state_bytes( int from, int tokens, bool with_taps ) const {
	if ( from < 0 || tokens <= from || tokens > config_.max_seq || from % 2 || tokens % 2 || !weights_loaded_ ) return 0;
	size_t b = static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * DSV4::WIN_ROW + keep_.counts_bytes();
	for ( int s : config_.kv_sources ) {
		const int r = config_.compress_ratios[s];
		b += static_cast<size_t>( tokens / r - from / r ) * ( DSV4::COMP_ROW + DSV4::IDX_ROW );
	}
	b += static_cast<size_t>( tokens - from ) * sizeof( int32_t ) + 256;
	// the drafter's taps of the last WINDOW positions, in position order (the drafter re-derives its window KV from them)
	if ( with_taps && ds_.loaded ) b += static_cast<size_t>( DSV4::WINDOW ) * ds_.taps * config_.hidden_size * sizeof( backend::half_t );
	return b;
}

// Moves the tap rows of positions [tokens - WINDOW, tokens) of a slot between the tap ring and host memory
void DeepseekV41Pipeline::copy_taps( int slot_id, int tokens, char* host, bool to_host, backend::stream_t stream ) {
	const size_t row = static_cast<size_t>( ds_.taps ) * config_.hidden_size * sizeof( backend::half_t );
	const int first = std::max( 0, tokens - DSV4::WINDOW );
	char* ring = reinterpret_cast<char*>( ds_.tap_ring ) + static_cast<size_t>( slot_id ) * ds_.tap_stride * sizeof( backend::half_t );
	for ( int p = first; p < tokens; ) {
		const int r = p % DSV4::WINDOW, n = std::min( tokens - p, DSV4::WINDOW - r );
		char* dev = ring + static_cast<size_t>( r ) * row;
		char* at = host + static_cast<size_t>( p - first ) * row;
		if ( to_host ) backend::memcpy_async( at, dev, static_cast<size_t>( n ) * row, backend::Copy::D2H, stream );
		else backend::memcpy_async( dev, at, static_cast<size_t>( n ) * row, backend::Copy::H2D, stream );
		p += n;
	}
}

void DeepseekV41Pipeline::copy_seq_rows( int slot_id, int from, int tokens, char* host, bool to_host, backend::stream_t stream ) {
	auto move = [&]( void* dev, char* at, size_t bytes ) {
		if ( bytes == 0 ) return;
		if ( to_host ) backend::memcpy_async( at, dev, bytes, backend::Copy::D2H, stream );
		else backend::memcpy_async( dev, at, bytes, backend::Copy::H2D, stream );
	};
	for ( size_t i = 0; i < config_.kv_sources.size(); ++i ) {
		const int r = config_.compress_ratios[config_.kv_sources[i]];
		const size_t e0 = from / r, n = static_cast<size_t>( tokens / r ) - e0;
		const size_t kv_bytes = n * DSV4::COMP_ROW, idx_bytes = n * DSV4::IDX_ROW;
		for_pool_runs( i, slot_id, e0, n, [&]( size_t e, size_t run, size_t at ) {
			move( comp_kv_[i] + at * DSV4::COMP_ROW, host + ( e - e0 ) * DSV4::COMP_ROW, run * DSV4::COMP_ROW );
			move( idx_k_[i] + at * DSV4::IDX_ROW, host + kv_bytes + ( e - e0 ) * DSV4::IDX_ROW, run * DSV4::IDX_ROW );
		} );
		host += kv_bytes + idx_bytes;
	}
	// the Engram history is host memory
	int32_t* ids = reinterpret_cast<int32_t*>( host );
	std::vector<int>& hist = eg_.hist[slot_id];
	for ( int p = from; p < tokens; ++p ) {
		if ( to_host ) ids[p - from] = hist[p];
		else hist[p] = ids[p - from];
	}
}

bool DeepseekV41Pipeline::save_seq_state( int slot_id, int from, int tokens, bool with_taps, void* host_dst, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	char* dst = static_cast<char*>( host_dst );
	// the window: positions tokens - WINDOW .. tokens - 1 of every layer's ring (at most two contiguous runs)
	const size_t row = DSV4::WIN_ROW;
	const int first = std::max( 0, tokens - DSV4::WINDOW );
	for ( int l = 0; l < snap_win_layers(); ++l ) {
		const uint8_t* ring = win_ring_ + static_cast<size_t>( slot_id ) * win_slot_stride_ + static_cast<size_t>( snap_win_id( l ) ) * DSV4::RING * row;
		char* out = dst + static_cast<size_t>( l ) * DSV4::WINDOW * row;
		for ( int p = first; p < tokens; ) {
			const int r = p % DSV4::RING, n = std::min( tokens - p, DSV4::RING - r );
			backend::memcpy_async( out + static_cast<size_t>( p - first ) * row, ring + static_cast<size_t>( r ) * row, static_cast<size_t>( n ) * row, backend::Copy::D2H, stream );
			p += n;
		}
	}
	keep_.save_counts( slot_id, dst + static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * row, stream );   // option keep: the route counts so far
	copy_seq_rows( slot_id, from, tokens, dst + static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * row + keep_.counts_bytes(), true, stream );
	if ( with_taps && ds_.loaded ) copy_taps( slot_id, tokens, dst + seq_state_bytes( from, tokens, false ), true, stream );
	backend::stream_sync( stream );
	return true;
}

bool DeepseekV41Pipeline::load_seq_state( int slot_id, int from, int tokens, bool with_taps, const void* host_src, bool kv_only, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	if ( !reserve_tokens( slot_id, tokens ) ) return false;   // pages for the rows
	char* src = const_cast<char*>( static_cast<const char*>( host_src ) );
	const size_t row = DSV4::WIN_ROW;
	if ( !kv_only ) {
		const int first = std::max( 0, tokens - DSV4::WINDOW );
		for ( int l = 0; l < snap_win_layers(); ++l ) {
			uint8_t* ring = win_ring_ + static_cast<size_t>( slot_id ) * win_slot_stride_ + static_cast<size_t>( snap_win_id( l ) ) * DSV4::RING * row;
			const char* in = src + static_cast<size_t>( l ) * DSV4::WINDOW * row;
			for ( int p = first; p < tokens; ) {
				const int r = p % DSV4::RING, n = std::min( tokens - p, DSV4::RING - r );
				backend::memcpy_async( ring + static_cast<size_t>( r ) * row, in + static_cast<size_t>( p - first ) * row, static_cast<size_t>( n ) * row, backend::Copy::H2D, stream );
				p += n;
			}
		}
		keep_.load_counts( slot_id, src + static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * row, stream );
	}
	copy_seq_rows( slot_id, from, tokens, src + static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * row + keep_.counts_bytes(), false, stream );
	if ( !kv_only && with_taps && ds_.loaded ) copy_taps( slot_id, tokens, src + seq_state_bytes( from, tokens, false ), false, stream );
	backend::stream_sync( stream );
	return true;
}

// The KV rows sit between the window rings and route counts (before) and the drafter's taps (after)
bool DeepseekV41Pipeline::seq_rows_span( int from, int tokens, bool with_taps, size_t* offset, size_t* bytes ) const {
	if ( seq_state_bytes( from, tokens, with_taps ) == 0 ) return false;
	*offset = static_cast<size_t>( snap_win_layers() ) * DSV4::WINDOW * DSV4::WIN_ROW + keep_.counts_bytes();
	*bytes = seq_state_bytes( from, tokens, false ) - *offset;
	return true;
}

bool DeepseekV41Pipeline::load_seq_rows( int slot_id, int from, int tokens, const void* rows, backend::stream_t stream ) {
	if ( seq_state_bytes( from, tokens, false ) == 0 || slot_id < 0 || slot_id >= config_.max_slots ) return false;
	backend::set_device( rank_ );
	if ( !reserve_tokens( slot_id, tokens ) ) return false;
	copy_seq_rows( slot_id, from, tokens, const_cast<char*>( static_cast<const char*>( rows ) ), false, stream );
	backend::stream_sync( stream );
	return true;
}

void DeepseekV41Pipeline::sample_tokens( int* out_preds, int count, backend::stream_t stream ) {
	(void) out_preds; (void) count; (void) stream;
	ENGINE_ASSERT( false, "DeepseekV41Pipeline::sample_tokens: the vocabulary is sharded, use sample_local" );
}

bool DeepseekV41Pipeline::sample_local( int* out_tokens, float* out_vals, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "DeepseekV41Pipeline::sample_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	logits_.shape[0] = count;
	engine::modules::Elementwise::batched_argmax_range( logits_, d_argmax_idx_, d_argmax_val_, lm_shard_real_cols_, count, lm_shard_offset_, stream );
	backend::memcpy_async( h_argmax_idx_, d_argmax_idx_, count * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	std::memcpy( out_tokens, h_argmax_idx_, count * sizeof( int ) );
	if ( out_vals != nullptr ) {
		float h_vals[pod::MAX_BATCH];
		backend::memcpy_async( h_vals, d_argmax_val_, count * sizeof( float ), backend::Copy::D2H, stream );
		backend::stream_sync( stream );
		std::memcpy( out_vals, h_vals, count * sizeof( float ) );
	}
	return true;
}

bool DeepseekV41Pipeline::lse_local( float* out, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "DeepseekV41Pipeline::lse_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	// the top-k value scratch is free here (topk_local copies it out and syncs on this stream first)
	engine::spec::logits_lse_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, d_samp_vals_, stream );
	backend::memcpy_async( out, d_samp_vals_, static_cast<size_t>( count ) * 2 * sizeof( float ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

bool DeepseekV41Pipeline::topk_local( float* out_vals, int* out_ids, int count, backend::stream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= last_rows_, "DeepseekV41Pipeline::topk_local: count exceeds last forward rows" );
	backend::set_device( rank_ );
	engine::spec::dflash2_topk_shard( logits_.ptr<const backend::half_t>(), count, lm_shard_cols_, lm_shard_real_cols_, 16, d_samp_vals_, d_samp_idx_, lm_shard_offset_,
		samp_part_v_, samp_part_i_, samp_counters_, stream );
	backend::memcpy_async( out_vals, d_samp_vals_, static_cast<size_t>( count ) * 16 * sizeof( float ), backend::Copy::D2H, stream );
	backend::memcpy_async( out_ids, d_samp_idx_, static_cast<size_t>( count ) * 16 * sizeof( int ), backend::Copy::D2H, stream );
	backend::stream_sync( stream );
	return true;
}

const pod::TensorView& DeepseekV41Pipeline::gather_logits( int rows, const backend::half_t* const* peer_shard_ptrs, int peer_shard_cols, backend::stream_t stream ) {
	ENGINE_ASSERT( rank_ == 0 && rows >= 1 && rows <= last_rows_ && peer_shard_cols == lm_shard_cols_, "DeepseekV41Pipeline::gather_logits" );
	full_logits_.shape[0] = rows;
	for ( int d = 0; d < config_.tp_size; ++d ) {
		const size_t shard_elems = static_cast<size_t>( 128 * lm_shard_spans( config_.vocab_size, config_.tp_size, d ) );
		const size_t shard_off = static_cast<size_t>( lm_shard_offset( config_.vocab_size, config_.tp_size, d ) );
		const backend::half_t* src_base = d == rank_ ? logits_.ptr<const backend::half_t>() : peer_shard_ptrs[d];
		for ( int r = 0; r < rows; ++r ) {
			backend::peer_copy_async( full_logits_.ptr<backend::half_t>() + static_cast<size_t>( r ) * config_.vocab_size + shard_off, rank_,
				src_base + static_cast<size_t>( r ) * lm_shard_cols_, d, shard_elems * sizeof( backend::half_t ), stream );
		}
	}
	return full_logits_;
}

} // namespace engine::models
