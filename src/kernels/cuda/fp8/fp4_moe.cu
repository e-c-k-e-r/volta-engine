// MXFP4 routed experts on CUDA (FP4MoE in engine/modules/fp4_moe.h): the e2m1 weights of the checkpoint with their E8M0 scales per 32 values,
// dequantized inside the expert GEMM, laid out as fp8_moe.cu. A pass's routes are grouped by expert into work items of up to 16 or 32 routes
// (moe_items.cuh); per item a block takes a tile of 32 output rows, and per 128-wide input step decodes the tile's codes to FP16 in shared memory
// with each 32-value block's power of two folded in, copies the routes' input rows beside them and multiplies on the tensor cores (WMMA, FP32
// accumulation over the whole input).
#include "engine/modules/fp4_moe.h"
#include "engine/backend/runtime.h"
#include "../moe_items.cuh"
#include <mma.h>
#include <algorithm>

namespace engine::modules {

namespace {

constexpr int kRowsPerPass = 1024;   // rows of a pass
constexpr int kRoutesMax = 32;       // routes of an item: 16, or 32 when a pass gives the local experts more than about 12 routes each
constexpr int kTileN = 32;           // output rows of a block (of gate and up together under GU)
constexpr int kThreads = 256;        // 8 warps: two row halves x four quarters of a step's inputs
constexpr int kStep = 128;           // inputs per step (64 code bytes and 4 scales of a row)
constexpr int kLd = kStep + 16;      // halves per shared-memory row (rows 32-byte aligned for WMMA)
constexpr int kMaxK = 8192;          // the widest input

// One code byte (two e2m1 values, the even one low) as a half2: the sign to bit 15 and the 3-bit magnitude code to bits 9..11 of each half, which
// is the value times 2^-14 exactly (0.5 becomes the subnormal 2^-15)
__device__ __forceinline__ uint32_t e2m1x2_h( uint32_t b ) {
	const uint32_t t = b | ( b << 12 );   // the low nibble in bits 0..3, the high nibble in bits 16..19
	return ( ( t & 0x00070007u ) << 9 ) | ( ( t & 0x00080008u ) << 12 );
}

// The multiplier of a block's decoded halves: its E8M0 power of two 2^(e - 127) times the decode's 2^14, as FP16 (exact for e in 99 .. 128, which
// holds every block of DeepSeek-V4.1's experts; outside that the value rounds as FP16 does)
__device__ __forceinline__ half2 e8m0_mul( uint32_t e ) {
	const half h = __float2half_rn( __int_as_float( static_cast<int>( min( e + 14u, 254u ) ) << 23 ) );
	return __halves2half2( h, h );
}

// 8 code bytes (16 values) times the block multiplier, as 8 half2 into d (two uint4)
__device__ __forceinline__ void decode16( uint2 w, half2 s, uint4* d ) {
	uint32_t v[8];
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		v[i] = e2m1x2_h( ( w.x >> ( 8 * i ) ) & 0xffu );
		v[4 + i] = e2m1x2_h( ( w.y >> ( 8 * i ) ) & 0xffu );
	}
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) {
		const half2 h = __hmul2( *reinterpret_cast<const half2*>( &v[i] ), s );
		v[i] = *reinterpret_cast<const uint32_t*>( &h );
	}
	d[0] = make_uint4( v[0], v[1], v[2], v[3] );
	d[1] = make_uint4( v[4], v[5], v[6], v[7] );
}

__global__ void fp4_dispatch_kernel( const int* __restrict__ topk, int routes, int first, int num_local, Item* __restrict__ items, int* __restrict__ n_items,
	int* __restrict__ sorted, uint32_t* __restrict__ heat, int item_routes ) {
	moe_group_routes( topk, routes, first, num_local, items, n_items, sorted, heat, item_routes );
}

// out[route][row] = expert row `row` . the route's FP16 input row (the token's row of x, or the route's own row of the activation) for the item's
// routes and the tile's rows. GU: the tile's first 16 rows from the gate and the last 16 the same rows of the up projection, the epilogue writing
// SiLU( gate ) * up to out16 [route][n]; else the down projection's FP32 partials scaled by the route's weight (part32), or FP16 rows (out16),
// with relu2 the non-gated experts' activation relu( act_limit * tanh( v / act_limit ) )^2 of the FP16-rounded value
template <bool GU, int RT>
__global__ __launch_bounds__( kThreads, 4 )
void fp4_tile_kernel( const uint8_t* const* __restrict__ codes, const uint8_t* const* __restrict__ scales, const uint8_t* const* __restrict__ codes_up,
	const uint8_t* const* __restrict__ scales_up, const Item* __restrict__ items, const int* __restrict__ n_items, const int* __restrict__ sorted,
	const half* __restrict__ in, bool per_token, int k, int n, const half* __restrict__ topw, int top_k, float* __restrict__ part32, half* __restrict__ out16,
	float act_limit, bool relu2 ) {
	using namespace nvcuda;
	if ( static_cast<int>( blockIdx.y ) >= *n_items ) return;
	extern __shared__ __align__( 32 ) unsigned char fp4_smem[];
	half* sW = reinterpret_cast<half*>( fp4_smem );   // [kTileN][kLd]
	half* sX = sW + kTileN * kLd;                     // [RT][kLd]
	__shared__ int s_route[RT];
	const Item it = items[blockIdx.y];
	constexpr int kRows = GU ? kTileN / 2 : kTileN;   // output rows of the block (of each of gate and up)
	const int row0 = blockIdx.x * kRows, warp = threadIdx.x >> 5;
	const int steps = k / kStep;
	if ( threadIdx.x < RT ) s_route[threadIdx.x] = threadIdx.x < it.count ? sorted[it.begin + threadIdx.x] : -1;
	// this thread's 8 code bytes of each step (values 16 c .. 16 c + 15 of the step, one 32-value scale block): tile row tr (gate rows first under
	// GU); rows past n read zeros
	const int tr = threadIdx.x >> 3, c = threadIdx.x & 7;
	const int gr = row0 + ( GU ? tr % kRows : tr );
	const bool up_row = GU && tr >= kRows;
	const uint8_t* wsrc = gr < n ? ( up_row ? codes_up : codes )[it.expert] + static_cast<size_t>( gr ) * ( k / 2 ) + 8 * c : nullptr;
	const uint8_t* ssrc = gr < n ? ( up_row ? scales_up : scales )[it.expert] + static_cast<size_t>( gr ) * ( k / 32 ) + ( c >> 1 ) : nullptr;
	// the routes' input rows this thread copies (RT routes x 16 pieces of 8 halves a step)
	constexpr int XPER = RT * 16 / kThreads;
	const half* xsrc[XPER];
	#pragma unroll
	for ( int i = 0; i < XPER; ++i ) {
		const int v = threadIdx.x + i * kThreads, j = v >> 4, r = j < it.count ? sorted[it.begin + j] : -1;
		xsrc[i] = r >= 0 ? in + static_cast<size_t>( per_token ? r / top_k : r ) * k + ( v & 15 ) * 8 : nullptr;
	}
	uint2 wr = wsrc != nullptr ? *reinterpret_cast<const uint2*>( wsrc ) : make_uint2( 0, 0 );
	uint32_t er = ssrc != nullptr ? ssrc[0] : 127u;
	const int wn = ( warp & 1 ) * 16, kq = ( warp >> 1 ) * 32;   // the warp's rows and quarter of a step's inputs
	constexpr int RF = RT / 16;   // 16-route fragments
	wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[RF];
	#pragma unroll
	for ( int f = 0; f < RF; ++f ) wmma::fill_fragment( acc[f], 0.0f );
	for ( int kb = 0; kb < steps; ++kb ) {
		decode16( wr, e8m0_mul( er ), reinterpret_cast<uint4*>( sW + tr * kLd + 16 * c ) );
		#pragma unroll
		for ( int i = 0; i < XPER; ++i ) {
			const int v = threadIdx.x + i * kThreads;
			const uint4 val = xsrc[i] != nullptr ? *reinterpret_cast<const uint4*>( xsrc[i] + kb * kStep ) : make_uint4( 0, 0, 0, 0 );
			*reinterpret_cast<uint4*>( sX + ( v >> 4 ) * kLd + ( v & 15 ) * 8 ) = val;
		}
		if ( kb + 1 < steps && wsrc != nullptr ) {   // in flight during the multiply
			wr = *reinterpret_cast<const uint2*>( wsrc + ( kb + 1 ) * ( kStep / 2 ) );
			er = ssrc[( kb + 1 ) * ( kStep / 32 )];
		}
		__syncthreads();
		#pragma unroll
		for ( int kk = 0; kk < 32; kk += 16 ) {
			wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
			wmma::load_matrix_sync( b, sW + wn * kLd + kq + kk, kLd );
			#pragma unroll
			for ( int f = 0; f < RF; ++f ) {
				if ( f * 16 >= it.count ) break;
				wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
				wmma::load_matrix_sync( a, sX + f * 16 * kLd + kq + kk, kLd );
				wmma::mma_sync( acc[f], a, b, acc[f] );
			}
		}
		__syncthreads();
	}
	// the four input quarters' sums through shared memory, added in order, to the routes' rows
	float* sC = reinterpret_cast<float*>( fp4_smem );   // [4][RT][kTileN + 4]
	constexpr int ldc = kTileN + 4;
	#pragma unroll
	for ( int f = 0; f < RF; ++f ) wmma::store_matrix_sync( sC + ( ( warp >> 1 ) * RT + f * 16 ) * ldc + wn, acc[f], ldc, wmma::mem_row_major );
	__syncthreads();
	for ( int v = threadIdx.x; v < RT * kRows; v += kThreads ) {
		const int j = v / kRows, cc = v % kRows, r = s_route[j], g = row0 + cc;
		if ( r < 0 || g >= n ) continue;
		const float* q = sC + j * ldc + cc;
		const float val = ( q[0] + q[RT * ldc] ) + ( q[2 * RT * ldc] + q[3 * RT * ldc] );
		if constexpr ( GU ) {
			const float* qu = q + kRows;
			float gv = __half2float( __float2half_rn( val ) );
			float uv = __half2float( __float2half_rn( ( qu[0] + qu[RT * ldc] ) + ( qu[2 * RT * ldc] + qu[3 * RT * ldc] ) ) );
			if ( act_limit > 0.0f ) {
				gv = fminf( gv, act_limit );
				uv = fmaxf( -act_limit, fminf( uv, act_limit ) );
			}
			out16[static_cast<size_t>( r ) * n + g] = __float2half_rn( gv / ( 1.0f + __expf( -gv ) ) * uv );
		}
		else if ( part32 != nullptr ) part32[static_cast<size_t>( r ) * n + g] = val * __half2float( topw[r] );
		else if ( relu2 ) {
			const float u = __half2float( __float2half_rn( val ) );
			const float c = fmaxf( act_limit * tanhf( u / act_limit ), 0.0f );
			out16[static_cast<size_t>( r ) * n + g] = __float2half_rn( c * c );
		}
		else out16[static_cast<size_t>( r ) * n + g] = __float2half_rn( val );
	}
}

constexpr size_t tile_smem( int rt ) {
	return std::max( static_cast<size_t>( kTileN + rt ) * kLd * sizeof( half ), static_cast<size_t>( 4 ) * rt * ( kTileN + 4 ) * sizeof( float ) );
}

template <bool GU, int RT>
void launch_tile( const uint8_t* const* codes, const uint8_t* const* scales, const uint8_t* const* codes_up, const uint8_t* const* scales_up, const Item* items,
	const int* n_items, const int* sorted, int max_n, const half* in, bool per_token, int k, int n, const half* topw, int top_k, float* part32, half* out16,
	float act_limit, bool relu2, cudaStream_t stream ) {
	constexpr int rows = GU ? kTileN / 2 : kTileN;
	fp4_tile_kernel<GU, RT><<<dim3( ( n + rows - 1 ) / rows, max_n ), kThreads, tile_smem( RT ), stream>>>( codes, scales, codes_up, scales_up, items, n_items,
		sorted, in, per_token, k, n, topw, top_k, part32, out16, act_limit, relu2 );
}

void tile_proj( int rt, const uint8_t* const* codes, const uint8_t* const* scales, const uint8_t* const* codes_up, const uint8_t* const* scales_up,
	const Item* items, const int* n_items, const int* sorted, int max_n, const half* in, bool per_token, int k, int n, const half* topw, int top_k,
	float* part32, half* out16, float act_limit, cudaStream_t stream, bool relu2 = false ) {
	if ( codes_up != nullptr ) {
		if ( rt > 16 ) launch_tile<true, 32>( codes, scales, codes_up, scales_up, items, n_items, sorted, max_n, in, per_token, k, n, topw, top_k, part32, out16, act_limit, false, stream );
		else launch_tile<true, 16>( codes, scales, codes_up, scales_up, items, n_items, sorted, max_n, in, per_token, k, n, topw, top_k, part32, out16, act_limit, false, stream );
	}
	else {
		if ( rt > 16 ) launch_tile<false, 32>( codes, scales, nullptr, nullptr, items, n_items, sorted, max_n, in, per_token, k, n, topw, top_k, part32, out16, act_limit, relu2, stream );
		else launch_tile<false, 16>( codes, scales, nullptr, nullptr, items, n_items, sorted, max_n, in, per_token, k, n, topw, top_k, part32, out16, act_limit, relu2, stream );
	}
}

// The scratch of one pass: the activation in FP16, the down partials in FP32, the work items and the routes in expert order
struct Layout {
	size_t a, part, items, n_items, sorted, total;
};
Layout layout( int top_k, int hidden, int inter ) {
	const size_t routes = static_cast<size_t>( kRowsPerPass ) * top_k;
	auto up = []( size_t b ) { return ( b + 255 ) / 256 * 256; };
	Layout l{};
	l.a = 0;
	l.part = l.a + up( routes * inter * sizeof( half ) );
	l.items = l.part + up( routes * hidden * sizeof( float ) );
	l.n_items = l.items + up( routes * sizeof( Item ) );
	l.sorted = l.n_items + 256;
	l.total = l.sorted + up( routes * sizeof( int ) );
	return l;
}

} // namespace

size_t FP4MoE::scratch_bytes( int top_k, int hidden, int inter ) {
	return layout( top_k, hidden, inter ).total;
}

void FP4MoE::forward( const FP4ExpertTable& t, const half* x, int m, const int* topk_idx, const half* topk_w, int top_k, half* out, void* scratch, uint32_t* heat,
	float act_limit, cudaStream_t stream ) {
	ENGINE_ASSERT( t.hidden % kStep == 0 && t.inter % kStep == 0 && t.hidden <= kMaxK && t.inter <= kMaxK, "FP4MoE: widths must be whole 128-wide steps, at most 8192" );
	char* ws = static_cast<char*>( scratch );
	const Layout l = layout( top_k, t.hidden, t.inter );
	auto* a16 = reinterpret_cast<half*>( ws + l.a );
	auto* part = reinterpret_cast<float*>( ws + l.part );
	auto* items = reinterpret_cast<Item*>( ws + l.items );
	auto* n_items = reinterpret_cast<int*>( ws + l.n_items );
	auto* sorted = reinterpret_cast<int*>( ws + l.sorted );
	for ( int r0 = 0; r0 < m; r0 += kRowsPerPass ) {
		const int rn = std::min( kRowsPerPass, m - r0 ), routes = rn * top_k;
		// 32-route items once the local experts average more than about 12 routes in the pass (fewer decodes, at a lower occupancy)
		const int global = t.num_global > 0 ? t.num_global : 4 * t.num_local;
		const int rt = routes > 12 * global ? kRoutesMax : 16, mi = std::min( routes, t.num_local + routes / rt );
		const int* ti = topk_idx + static_cast<size_t>( r0 ) * top_k;
		const half* tw = topk_w + static_cast<size_t>( r0 ) * top_k;
		fp4_dispatch_kernel<<<1, 256, dispatch_smem( t.num_local ), stream>>>( ti, routes, t.min_expert, t.num_local, items, n_items, sorted, heat, rt );
		if ( t.gate_c == nullptr ) {
			ENGINE_ASSERT( act_limit > 0.0f, "FP4MoE: non-gated experts take their activation's clamp as act_limit" );
			tile_proj( rt, t.up_c, t.up_s, nullptr, nullptr, items, n_items, sorted, mi, x + static_cast<size_t>( r0 ) * t.hidden, true, t.hidden, t.inter, tw, top_k,
				nullptr, a16, act_limit, stream, true );
		}
		else tile_proj( rt, t.gate_c, t.gate_s, t.up_c, t.up_s, items, n_items, sorted, mi, x + static_cast<size_t>( r0 ) * t.hidden, true, t.hidden, t.inter, tw, top_k,
			nullptr, a16, act_limit, stream );
		tile_proj( rt, t.down_c, t.down_s, nullptr, nullptr, items, n_items, sorted, mi, a16, false, t.inter, t.hidden, tw, top_k, part, nullptr, 0.0f, stream );
		moe_combine_kernel<<<( rn * t.hidden + 255 ) / 256, 256, 0, stream>>>( part, ti, t.min_expert, t.num_local, out + static_cast<size_t>( r0 ) * t.hidden, rn, top_k,
			t.hidden );
	}
}

} // namespace engine::modules
