#include <cuda_fp16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "util.cuh"
#include "ptx.cuh"
#include "exl3_dq.cuh"
#include "exl3_dq_ext.cuh"
#include "engine/modules/trellis_bits.h"
#include "exl3_kernel_map.cuh"
#include "hadamard_inner.cuh"
#include "exl3_gemv_kernel.cuh"
#include "exl3_moe_coop.cuh"
#include "trellis_context.h"
#include "engine/runtime/options.h"

// 1: real Volta m8n8k4 tile (FP32 accumulate); 0: m16n8k16 (native on SM_80+, shuffle/HFMA2 emulation on SM_70). Per device pass:
// SM_80+ has no native m8n8k4 (ptxas expands each into ~80 FFMA / SHFL instructions)
#ifndef MOE_COOP_M8N8K4
	#if defined(USE_ROCM) || ( defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) )
		#define MOE_COOP_M8N8K4 0
	#else
		#define MOE_COOP_M8N8K4 1
	#endif
#endif

namespace exl3_moe_coop_ns {

constexpr int WK = 16;                          // warps per block
constexpr int WNT = MOE_COOP_WNT;               // adjacent n-tiles per warp
constexpr int PF = 4;                           // prefetch ring depth (int8 tiles)
// The tensor-core tile's ring in the kernels at two blocks an SM (Volta's m8n8k4 tile: 64 registers, 4 deep spilled and was 6-9% slower);
// the m16n8k16 tile of other targets keeps one block and 4
constexpr int PF_TC = MOE_COOP_M8N8K4 ? 2 : 4;
constexpr int FOLD = 4;                         // fp16 -> fp32 fold cadence
constexpr int THREADS = WK * 32;
constexpr int COLS = WNT * 16;                  // columns per warp
constexpr int ROWS = 8;                         // slots of one expert per block (MMA rows)
constexpr float R_SCALE = 0.088388347648f;      // 1/sqrt(128)

// Block geometry: WN warps along n (adjacent 32-column pieces), WK / WN along k
template <int WN> constexpr int tile_wk() { return WK / WN; }
template <int WN> constexpr int tile_cols() { return WN * COLS; }
template <int WN> constexpr int tile_gpc() { return tile_cols<WN>() >= 128 ? 1 : 128 / tile_cols<WN>(); }  // block groups per 128-chunk
template <int WN> constexpr int tile_cpb() { return tile_cols<WN>() >= 128 ? tile_cols<WN>() / 128 : 1; }  // 128-chunks per block

constexpr int smem_red_bytes() { return WK * ROWS * COLS * 4; }
constexpr int smem_part_bytes() { return WK * 128 * 4; }

__device__ __forceinline__ float act_silu( float x ) {
	return x * __fdividef( 1.0f, 1.0f + __expf( -x ) );
}

// Gated activation with the swiglu limit of the persistent kernel: up clamped both ways, the activated gate from above
__device__ __forceinline__ float act_gate( float g, float u, float limit ) {
	float x = act_silu( g );
	if ( limit != 0.0f ) {
		u = fminf( fmaxf( u, -limit ), limit );
		x = fminf( x, limit );
	}
	return x * u;
}

// The non-gated activation (NemoChonk): relu( c tanh( u / c ) )^2
__device__ __forceinline__ float act_relu2c( float u, float c ) {
	const float t = fmaxf( c * tanhf( u / c ), 0.0f );
	return t * t;
}

// 128-element Hadamard across the warp on 4 values per lane
__device__ __forceinline__ void had128( float& v0, float& v1, float& v2, float& v3, int lane ) {
	const float s0 = v0 + v1;
	const float d0 = v0 - v1;
	const float s1 = v2 + v3;
	const float d1 = v2 - v3;
	float h0 = s0 + s1;
	float h1 = d0 + d1;
	float h2 = s0 - s1;
	float h3 = d0 - d1;
	shuffle_had_f4x32( h0, h1, h2, h3, lane );
	v0 = h0 * R_SCALE;
	v1 = h1 * R_SCALE;
	v2 = h2 * R_SCALE;
	v3 = h3 * R_SCALE;
}

__device__ __forceinline__ void unpack_h4( uint2 u, float& v0, float& v1, float& v2, float& v3 ) {
	const half2 a = *reinterpret_cast<half2*>( &u.x );
	const half2 b = *reinterpret_cast<half2*>( &u.y );
	v0 = __low2float( a );
	v1 = __high2float( a );
	v2 = __low2float( b );
	v3 = __high2float( b );
}

__device__ __forceinline__ void load_h4( const half* p, float& v0, float& v1, float& v2, float& v3 ) {
	unpack_h4( *reinterpret_cast<const uint2*>( p ), v0, v1, v2, v3 );
}

// L2-coherent loads for data written by other blocks of the same launch
__device__ __forceinline__ void load_f4_cg( const float* p, float& v0, float& v1, float& v2, float& v3 ) {
	const float4 f = __ldcg( reinterpret_cast<const float4*>( p ) );
	v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
}

__device__ __forceinline__ void store_h4( half* p, float v0, float v1, float v2, float v3 ) {
	const half2 a = __floats2half2_rn( v0, v1 );
	const half2 b = __floats2half2_rn( v2, v3 );
	uint2 u;
	u.x = *reinterpret_cast<const uint32_t*>( &a );
	u.y = *reinterpret_cast<const uint32_t*>( &b );
	*reinterpret_cast<uint2*>( p ) = u;
}

__device__ __forceinline__ void scale_h4( const half* p, float& v0, float& v1, float& v2, float& v3 ) {
	float s0, s1, s2, s3;
	load_h4( p, s0, s1, s2, s3 );
	v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
}

struct SlotInfo {
	int row;
	int local;
	float w;
	bool active;
};

__device__ __forceinline__ SlotInfo slot_info( const MoeCoopParams& p, int s ) {
	SlotInfo si;
	si.row = s / p.topk;
	int e = p.sel[s];
	si.w = __half2float( p.rw[s] );
	const bool ok = si.w != 0.0f && e >= p.min_expert && e < p.max_expert;
	si.local = ok ? e - p.min_expert : 0;
	si.active = ok;
	return si;
}

// Slot grouping (rows > 1): active slots sorted by (local expert, slot) and cut into runs of at most ROWS slots of one expert,
// built once per call by block 0 of the rotation kernel into the run table [n_runs, -, run_start[0..], order[0..]]
__device__ __forceinline__ void build_runs( const MoeCoopParams& p, int16_t* sh_order, int16_t* sh_local, int* sh_scan, int* sh_res ) {
	const int slots = p.bsz * p.topk;
	const int t = threadIdx.x;
	const int lane = t % 32;
	const int warp = t / 32;
	int* run_start = p.runs + 2;
	int* order = p.runs + 2 + MOE_COOP_MAX_SLOTS + 1;

	if ( t < slots ) {
		const SlotInfo si = slot_info( p, t );
		sh_local[t] = si.active ? static_cast<int16_t>( si.local ) : static_cast<int16_t>( -1 );
	}
	if ( t == 0 ) sh_res[0] = 0;
	__syncthreads();

	const int my_e = t < slots ? sh_local[t] : -1;
	if ( my_e >= 0 ) {
		const int key = ( my_e << 8 ) | t;
		int rank = 0;
		for ( int u = 0; u < slots; ++u ) {
			const int eu = sh_local[u];
			rank += ( eu >= 0 && ( ( eu << 8 ) | u ) < key ) ? 1 : 0;
		}
		sh_order[rank] = static_cast<int16_t>( t );
		atomicMax( sh_res, rank + 1 );
	}
	__syncthreads();
	const int n_active = sh_res[0];

	int is_start = 0;
	if ( t < n_active ) {
		const int e_t = sh_local[sh_order[t]];
		int first = 0;
		for ( int u = 0; u < slots; ++u ) {
			const int eu = sh_local[u];
			first += ( eu >= 0 && eu < e_t ) ? 1 : 0;
		}
		is_start = ( t == 0 || sh_local[sh_order[t - 1]] != e_t || ( t - first ) % ROWS == 0 ) ? 1 : 0;
		order[t] = sh_order[t];
	}
	int v = is_start;
	#pragma unroll
	for ( int o = 1; o < 32; o <<= 1 ) {
		const int n = __shfl_up_sync( 0xffffffffu, v, o );
		if ( lane >= o ) v += n;
	}
	if ( lane == 31 ) sh_scan[warp] = v;
	__syncthreads();
	int base = 0, total_runs = 0;
	for ( int w = 0; w < WK; ++w ) {
		if ( w < warp ) base += sh_scan[w];
		total_runs += sh_scan[w];
	}
	const int run_id = base + v - is_start;
	if ( is_start ) run_start[run_id] = t;
	if ( t == 0 ) {
		run_start[total_runs] = n_active;
		p.runs[0] = total_runs;
	}
}

// The block's run: its slot indices into rows[] (shared) and the row count; false past the end
__device__ __forceinline__ bool read_run( const MoeCoopParams& p, int run_idx, int* rows, int& nrows ) {
	if ( !p.a_global ) {
		// One row: a run is a slot (inactive slots have no work)
		if ( run_idx >= p.bsz * p.topk ) return false;
		const SlotInfo si = slot_info( p, run_idx );
		if ( !si.active ) return false;
		if ( threadIdx.x == 0 ) rows[0] = run_idx;
		nrows = 1;
		__syncthreads();
		return true;
	}
	const int n_runs = p.runs[0];
	if ( run_idx >= n_runs ) return false;
	const int start = p.runs[2 + run_idx];
	const int end = p.runs[2 + run_idx + 1];
	nrows = end - start;
	if ( threadIdx.x < nrows ) rows[threadIdx.x] = p.runs[2 + MOE_COOP_MAX_SLOTS + 1 + start + threadIdx.x];
	__syncthreads();
	return true;
}

// Word idx (0 to 63) of a tile held by the warp in two registers (words 0 to 31 and 32 to 63 of the lanes), the index per lane
__device__ __forceinline__ uint32_t big_word( uint32_t r0, uint32_t r1, int idx ) {
	const uint32_t v0 = __shfl_sync( 0xffffffffu, r0, idx & 31 );
	const uint32_t v1 = __shfl_sync( 0xffffffffu, r1, idx & 31 );
	return idx < 32 ? v0 : v1;
}

// Four windows of a lane at 5 or 6 bpw from the two words that hold them (dq4, exl3_dq.cuh)
template <int cb, int bits>
__device__ __forceinline__ void dq4_regs( uint32_t a, uint32_t b, int s2, FragB& frag ) {
	const uint32_t w3 = fshift( b, a, s2 ) & 0xffff;
	const uint32_t w2 = fshift( b, a, s2 + bits ) & 0xffff;
	const uint32_t w1 = fshift( b, a, s2 + bits * 2 ) & 0xffff;
	const uint32_t w0 = fshift( b, a, s2 + bits * 3 ) & 0xffff;
	frag[0] = decode_3inst_2<cb>( w0, w1 );
	frag[1] = decode_3inst_2<cb>( w2, w3 );
}

// GEMV tile: one column group of an (nrows, k) x (k, n) product, the rows being the run's slots (row r reads A at
// A2 + rows[r] * a_stride2 half2 and writes C at rows[r] * c_stride), the whole block splitting k across its warps.
// Body follows exl3_gemv_kernel (MMODE 1, CFG 0) for 3 bpw with register dequant.
// EXT: the extended trellis, tile start states (tstart) and gain codes (tgain) indexed [k slice][column tile], either null
template <int BITS_, int cb, int WN_, bool EXT = false, int PFD = PF_TC>
__device__ __forceinline__ void gemv_tile(
	const uint32_t* __restrict__ B32,
	const half2* __restrict__ A2,
	size_t a_stride2,
	const int* __restrict__ rows,
	int nrows,
	float* __restrict__ C,
	size_t c_stride,
	int k_begin,                        // k-slice range of this block (split-k across blocks)
	int k_end,
	int ntiles,
	int group,                          // block column group of tile_cols<WN_>() columns
	float* __restrict__ sh_red,         // [WKK][ROWS][TCOLS]
	const uint16_t* __restrict__ tstart = nullptr,
	const uint8_t* __restrict__ tgain = nullptr
) {
	constexpr int WN = WN_;
	constexpr bool HALF = BITS_ > 8;             // the half-integer rates 1.5, 2.5 and 3.5 (width codes 9 to 11, mul1 only)
	static_assert( !HALF || ( BITS_ >= 9 && BITS_ <= 11 ), "the fused MoE tile covers the half-integer rates 1.5, 2.5 and 3.5" );
	constexpr int TW = engine::modules::trellis_tile_u32( BITS_ );   // uint32 per 16x16 tile
	constexpr int GW = WNT * TW;                 // uint32 per warp per k-slice
	constexpr int WKK = tile_wk<WN_>();
	constexpr int TCOLS = tile_cols<WN_>();
	// 2 bpw: a tile is 16 words, so one warp load (32 lanes) covers two adjacent tiles; the other widths load one tile per load, 24 or 32 lanes of it
	// 5 and 6 bpw: a tile is 40 or 48 words, so it takes two warp loads (words lane and 32 + lane); the eight windows of a lane span two words
	// of the tile (as at 3 bpw, dq8_regs_kbits), taken from the two loads by shuffles
	constexpr bool BIG = BITS_ == 5 || BITS_ == 6;
	static_assert( !BIG || !EXT, "the extended trellis is not decoded at 5 and 6 bpw" );
	constexpr int NL = BIG ? 2 * WNT : BITS_ == 2 ? WNT / 2 : WNT;
	constexpr int LW = BITS_ == 2 ? 32 : TW;
	static_assert( BITS_ != 2 || WNT % 2 == 0, "2 bpw packs two tiles per warp load" );

	const int warp = threadIdx.x / 32;
	const int lane = threadIdx.x % 32;
	const int wn = warp % WN;                   // adjacent warps read adjacent column pieces
	const int wk = warp / WN;

	const int kslices = k_end - k_begin;
	const int chunk = CEIL_DIVIDE( kslices, WKK );
	const int ks0 = k_begin + wk * chunk;
	const int myn = max( 0, min( chunk, k_end - ks0 ) );
	const size_t slice_stride = static_cast<size_t>( ntiles ) * TW;

	// A fragment row of this lane: rows[lane / 4] of the run
	const int r0 = lane >> 2;
	const bool r0_ok = r0 < nrows;
	const size_t a_row0 = r0_ok ? static_cast<size_t>( rows[r0] ) * a_stride2 : 0;
	const half2 hzero = __half2half2( __ushort_as_half( 0 ) );

	int x_src_a = 0, x_src_b = 0, x_s2 = 0;
	[[maybe_unused]] int big_a[2] = {}, big_b[2] = {}, big_s[2] = {};
	// Half-integer rates: the word indices (< TW <= 28) and funnel shifts (< 32) of the two window groups, six 5-bit fields in one register
	[[maybe_unused]] uint32_t x_pack = 0;
	if constexpr ( HALF ) {
		constexpr int KA = BITS_ - 8, bits2 = 2 * KA + 1, gspan = 18 + 3 * KA;
		const int e7 = ( ( ( lane << 3 ) >> 1 ) + 4 ) * bits2 + 128 * bits2;
		const int e3 = e7 - 2 * bits2;
		const uint32_t hi7 = ( ( e7 - 1 ) / 32 ) % TW, lo7 = ( ( e7 - gspan ) / 32 ) % TW, s7 = ( ( e7 - 1 ) / 32 + 1 ) * 32 - e7;
		const uint32_t hi3 = ( ( e3 - 1 ) / 32 ) % TW, lo3 = ( ( e3 - gspan ) / 32 ) % TW, s3 = ( ( e3 - 1 ) / 32 + 1 ) * 32 - e3;
		x_pack = lo7 | ( hi7 << 5 ) | ( s7 << 10 ) | ( lo3 << 15 ) | ( hi3 << 20 ) | ( s3 << 25 );
	}
	else if constexpr ( BITS_ == 3 || BITS_ == 1 ) {
		// 3 and 1 bpw: a lane's eight windows span two words of the tile (24 or 8 words), the funnel shift being lane dependent
		const int t_offset = lane << 3;
		const int b1 = ( t_offset + 257 ) * BITS_;
		const int b2 = b1 + 7 * BITS_;
		const int i0 = ( b1 - 16 ) / 32;
		const int i2 = ( b2 - 1 ) / 32;
		x_s2 = ( i2 + 1 ) * 32 - b2;
		x_src_a = i0 % TW;
		x_src_b = i2 % TW;
	}
	else if constexpr ( BIG ) {
		// 5 and 6 bpw (dq4 of exl3_dq.cuh): the lane's windows 0 to 3 and 4 to 7 each take two words of the 40 or 48 word tile
		#pragma unroll
		for ( int g = 0; g < 2; ++g ) {
			const int b0 = ( ( lane << 3 ) + 4 * g + 257 ) * BITS_ - 16;
			const int b2 = b0 + 3 * BITS_ + 16;
			const int i0 = b0 / 32, i2 = ( b2 - 1 ) / 32;
			big_a[g] = i0 % TW;
			big_b[g] = i2 % TW;
			big_s[g] = ( i2 + 1 ) * 32 - b2;
		}
	}
	else if constexpr ( BITS_ == 2 ) {
		// 2 bpw: the 16 words of a tile; a window spans the previous word and the lane's own, the funnel shift being lane dependent
		const int i1 = lane >> 1;
		x_src_b = i1;
		x_src_a = ( i1 + 15 ) & 15;
	}
	else {
		// 4 bpw: a tile is 32 words, one per lane; a window spans the previous lane's word and the lane's own
		x_src_a = ( lane + 31 ) & 31;
		x_src_b = lane;
	}
	// Extended trellis: the lanes whose low window word wraps around to the tile's end (a lane decodes positions 8 lane .. 8 lane + 7)
	[[maybe_unused]] bool wrap_a = false, wrap7 = false, wrap3 = false;
	if constexpr ( EXT ) {
		if constexpr ( HALF ) {
			constexpr int KA = BITS_ - 8, bits2 = 2 * KA + 1, gspan = 18 + 3 * KA;
			const int e7r = ( ( lane << 2 ) + 4 ) * bits2;
			wrap7 = e7r - gspan < 0;
			wrap3 = e7r - 2 * bits2 - gspan < 0;
		}
		else if constexpr ( BITS_ == 3 || BITS_ == 1 ) wrap_a = ( ( lane << 3 ) + 1 ) * BITS_ < 16;
		else if constexpr ( BITS_ == 2 ) wrap_a = ( lane >> 1 ) == 0;
		else wrap_a = lane == 0;
	}

	// The lanes past a tile's words (TW < 32) re-read its last word, which no shuffle takes: the loads need no lane test
	const uint32_t* bp = B32 + static_cast<size_t>( ks0 ) * slice_stride + ( group * WN + wn ) * GW + min( lane, LW - 1 );

	// 5 and 6 bpw: load l is tile l / 2's word l % 2 * 32 + lane (the last words of the tile re-read for the lanes past it)
	const uint32_t* bp_big = B32 + static_cast<size_t>( ks0 ) * slice_stride + ( group * WN + wn ) * GW;
	auto ld_b = [&]( int i, int l ) -> uint32_t {
		if constexpr ( BIG ) return __ldcs( bp_big + static_cast<size_t>( i ) * slice_stride + ( l >> 1 ) * TW + min( ( l & 1 ) * 32 + lane, TW - 1 ) );
		else return __ldcs( bp + static_cast<size_t>( i ) * slice_stride + l * LW );
	};

	uint32_t pf[PFD][NL];
	#pragma unroll
	for ( int d = 0; d < PFD; ++d ) {
		if ( d < myn ) {
			#pragma unroll
			for ( int l = 0; l < NL; ++l ) pf[d][l] = ld_b( d, l );
		}
	}

#if MOE_COOP_M8N8K4
	#if EXL3_VOLTA_LAYOUT
	float dacc[WNT][8] = {};   // the octet's own n8 half of each tile (nfrag q & 1) over its two k chunks
	#else
	float dacc[WNT][2][8] = {};
	#endif
	// The MMA rows past the run read its last row (their results are never stored), so the A loads need no row test
	const int r_v = min( ( lane & 3 ) + 4 * ( lane >= 16 ), nrows - 1 );
	const size_t a_row_v = static_cast<size_t>( rows[r_v] ) * a_stride2;
#else
	FragC_h ch[WNT][2] = {};
	float2 acc0[WNT][2] = {};
#endif

	// slices per loop iteration, unrolled past the ring (GLM's 3-bit experts, 1 to 16 rows, the 2-deep ring: 8 slices 9-10% less time than 2,
	// 4 slices 5-6%, 16 slices 4-6%; with the group's tile words below, 4 slices took 6-7% more time than 8)
	constexpr int UN = PFD >= 8 ? PFD : 8;
	static_assert( UN % PFD == 0, "the unrolled slices walk the ring in order" );

	// Extended trellis: the start word and gain of each tile of a group of UN slices, lane u + UN t holding slice u's tile t (start word in the
	// low half, the gain as a half above; shuffled to the tiles as they decode), loaded a group ahead: a load in the slice that decodes the
	// tile left the start word's select waiting on it (a fifth of the loop's stall samples), and the gain is converted once a group
	static_assert( !EXT || UN * WNT <= 32, "a group's tile words fit the warp's lanes" );
	[[maybe_unused]] const bool hs = tstart != nullptr;
	[[maybe_unused]] const bool hg = tgain != nullptr;
	[[maybe_unused]] uint32_t xw_nx = 0;
	[[maybe_unused]] auto ld_x = [&]( int ib_ ) -> uint32_t {
		const int i = ib_ + lane % UN;
		const int t = lane / UN;
		uint32_t v = 0;
		if ( t < WNT && i < myn ) {
			const size_t tidx = static_cast<size_t>( ks0 + i ) * ntiles + ( group * WN + wn ) * WNT + t;
			if ( hs ) v = tstart[tidx];
			if ( hg ) v |= static_cast<uint32_t>( __half_as_ushort( __low2half( tile_gain2( tgain[tidx] ) ) ) ) << 16;
		}
		return v;
	};
	if constexpr ( EXT ) xw_nx = ld_x( 0 );

	for ( int ib = 0; ib < myn; ib += UN ) {
		[[maybe_unused]] uint32_t xw = 0;
		if constexpr ( EXT ) {
			xw = xw_nx;
			xw_nx = ld_x( ib + UN );
		}
		#pragma unroll
		for ( int u = 0; u < UN; ++u ) {
			const int i = ib + u;
			if ( i >= myn ) break;
			const int d = u % PFD;

			uint32_t bw[NL];
			#pragma unroll
			for ( int l = 0; l < NL; ++l ) bw[l] = pf[d][l];

			// refill from PFD slices ahead, clamped to the warp's last slice (the re-reads past the end are never decoded): no branch
			{
				const int nx = min( i + PFD, myn - 1 );
				#pragma unroll
				for ( int l = 0; l < NL; ++l ) pf[d][l] = ld_b( nx, l );
			}

#if MOE_COOP_M8N8K4
			// Real Volta m8n8k4 with FP32 accumulation: lane row (lane&3)+4*(lane>=16), 4 k per step
#if EXL3_VOLTA_LAYOUT
			// Volta tile order: the octet works on the k chunks 2 * (q >> 1) and 2 * (q >> 1) + 1 of the k16 step
			uint32_t va[2][2];
			#pragma unroll
			for ( int s_ = 0; s_ < 2; ++s_ ) {
				const int c = 2 * ( ( lane >> 3 ) & 1 ) + s_;
				va[s_][0] = *reinterpret_cast<const uint32_t*>( &A2[a_row_v + static_cast<size_t>( ks0 + i ) * 8 + 2 * c + 0] );
				va[s_][1] = *reinterpret_cast<const uint32_t*>( &A2[a_row_v + static_cast<size_t>( ks0 + i ) * 8 + 2 * c + 1] );
			}
#else
			uint32_t va[4][2];
			#pragma unroll
			for ( int c = 0; c < 4; ++c ) {
				va[c][0] = *reinterpret_cast<const uint32_t*>( &A2[a_row_v + static_cast<size_t>( ks0 + i ) * 8 + 2 * c + 0] );
				va[c][1] = *reinterpret_cast<const uint32_t*>( &A2[a_row_v + static_cast<size_t>( ks0 + i ) * 8 + 2 * c + 1] );
			}
#endif
			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				FragB f0, f1;
				// Extended trellis: this tile's start word and gain from the group's lanes
				[[maybe_unused]] uint32_t sw = 0, xt = 0;
				if constexpr ( EXT ) {
					xt = __shfl_sync( 0xffffffffu, xw, u + UN * t );
					sw = xt & 0xffffu;
				}
				if constexpr ( HALF ) {
					// one tile per warp load, the trailing lanes idle (28 or 20 words of 32)
					#define XP( i ) ( ( x_pack >> ( 5 * ( i ) ) ) & 31u )   // 0: lo7, 1: hi7, 2: s7, 3: lo3, 4: hi3, 5: s3
					uint32_t a7 = __shfl_sync( 0xffffffffu, bw[t], XP( 0 ) );
					const uint32_t b7 = __shfl_sync( 0xffffffffu, bw[t], XP( 1 ) );
					uint32_t a3 = __shfl_sync( 0xffffffffu, bw[t], XP( 3 ) );
					const uint32_t b3 = __shfl_sync( 0xffffffffu, bw[t], XP( 4 ) );
					if constexpr ( EXT ) {
						if ( hs && wrap7 ) a7 = sw;
						if ( hs && wrap3 ) a3 = sw;
					}
					exl3_gemv_ns::dq8_regs_half<BITS_ - 8, cb>( a7, b7, XP( 2 ), a3, b3, XP( 5 ), f0, f1 );
					#undef XP
				}
				else if constexpr ( BIG ) {
					dq4_regs<cb, BITS_>( big_word( bw[2 * t], bw[2 * t + 1], big_a[0] ), big_word( bw[2 * t], bw[2 * t + 1], big_b[0] ), big_s[0], f0 );
					dq4_regs<cb, BITS_>( big_word( bw[2 * t], bw[2 * t + 1], big_a[1] ), big_word( bw[2 * t], bw[2 * t + 1], big_b[1] ), big_s[1], f1 );
				}
				else if constexpr ( BITS_ == 3 || BITS_ == 1 ) {
					uint32_t awv = __shfl_sync( 0xffffffffu, bw[t], x_src_a );
					const uint32_t bwv = __shfl_sync( 0xffffffffu, bw[t], x_src_b );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_kbits<cb, BITS_>( awv, bwv, x_s2, f0, f1 );
				}
				else if constexpr ( BITS_ == 2 ) {
					// tile t lives in lanes (t & 1) * 16 .. + 15 of load t / 2
					const uint32_t w = bw[t >> 1];
					const int base = ( t & 1 ) << 4;
					uint32_t awv = __shfl_sync( 0xffffffffu, w, base + x_src_a );
					const uint32_t bwv = __shfl_sync( 0xffffffffu, w, base + x_src_b );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_2bits<cb>( awv, bwv, lane << 3, f0, f1 );
				}
				else {
					uint32_t awv = __shfl_sync( 0xffffffffu, bw[t], x_src_a );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_4bits<cb>( awv, bw[t], f0, f1 );
				}
				if constexpr ( EXT ) {
					if ( hg ) {
						const half2 g = __high2half2( *reinterpret_cast<const half2*>( &xt ) );
						f0[0] = __hmul2( f0[0], g );
						f0[1] = __hmul2( f0[1], g );
						f1[0] = __hmul2( f1[0], g );
						f1[1] = __hmul2( f1[1], g );
					}
				}
#if EXL3_VOLTA_LAYOUT
				// the lane's eight decoded values are its m8n8k4 B operands (f0 = k chunk 2 * (q >> 1), f1 the next one)
				volta_mma_m8n8k4( va[0][0], va[0][1], *reinterpret_cast<const uint32_t*>( &f0[0] ), *reinterpret_cast<const uint32_t*>( &f0[1] ), dacc[t] );
				volta_mma_m8n8k4( va[1][0], va[1][1], *reinterpret_cast<const uint32_t*>( &f1[0] ), *reinterpret_cast<const uint32_t*>( &f1[1] ), dacc[t] );
#else
				const int cv = ( lane & 3 ) + 4 * ( lane >= 16 );
				#pragma unroll
				for ( int s = 0; s < 4; ++s ) {
					const int half_ = s >> 1;
					const int src = 4 * cv + 2 * ( s & 1 );
					const uint32_t e0 = *reinterpret_cast<const uint32_t*>( &f0[half_] );
					const uint32_t e1 = *reinterpret_cast<const uint32_t*>( &f1[half_] );
					volta_mma_m8n8k4( va[s][0], va[s][1], __shfl_sync( 0xffffffffu, e0, src ), __shfl_sync( 0xffffffffu, e0, src + 1 ), dacc[t][0] );
					volta_mma_m8n8k4( va[s][0], va[s][1], __shfl_sync( 0xffffffffu, e1, src ), __shfl_sync( 0xffffffffu, e1, src + 1 ), dacc[t][1] );
				}
#endif
			}
#else
			// A fragment: lane covers row lane/4, k pairs (2(lane%4), +1) and (+8, +9)
			const size_t a_col = static_cast<size_t>( ks0 + i ) * 8 + ( lane & 3 );
			FragB a01, a23;
			a01[0] = r0_ok ? A2[a_row0 + a_col] : hzero;
			a23[0] = r0_ok ? A2[a_row0 + a_col + 4] : hzero;
			a01[1] = hzero;
			a23[1] = hzero;

			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				FragB f0, f1;
				// Extended trellis: this tile's start word and gain from the group's lanes
				[[maybe_unused]] uint32_t sw = 0, xt = 0;
				if constexpr ( EXT ) {
					xt = __shfl_sync( 0xffffffffu, xw, u + UN * t );
					sw = xt & 0xffffu;
				}
				if constexpr ( HALF ) {
					// one tile per warp load, the trailing lanes idle (28 or 20 words of 32)
					#define XP( i ) ( ( x_pack >> ( 5 * ( i ) ) ) & 31u )   // 0: lo7, 1: hi7, 2: s7, 3: lo3, 4: hi3, 5: s3
					uint32_t a7 = __shfl_sync( 0xffffffffu, bw[t], XP( 0 ) );
					const uint32_t b7 = __shfl_sync( 0xffffffffu, bw[t], XP( 1 ) );
					uint32_t a3 = __shfl_sync( 0xffffffffu, bw[t], XP( 3 ) );
					const uint32_t b3 = __shfl_sync( 0xffffffffu, bw[t], XP( 4 ) );
					if constexpr ( EXT ) {
						if ( hs && wrap7 ) a7 = sw;
						if ( hs && wrap3 ) a3 = sw;
					}
					exl3_gemv_ns::dq8_regs_half<BITS_ - 8, cb>( a7, b7, XP( 2 ), a3, b3, XP( 5 ), f0, f1 );
					#undef XP
				}
				else if constexpr ( BIG ) {
					dq4_regs<cb, BITS_>( big_word( bw[2 * t], bw[2 * t + 1], big_a[0] ), big_word( bw[2 * t], bw[2 * t + 1], big_b[0] ), big_s[0], f0 );
					dq4_regs<cb, BITS_>( big_word( bw[2 * t], bw[2 * t + 1], big_a[1] ), big_word( bw[2 * t], bw[2 * t + 1], big_b[1] ), big_s[1], f1 );
				}
				else if constexpr ( BITS_ == 3 || BITS_ == 1 ) {
					uint32_t awv = __shfl_sync( 0xffffffffu, bw[t], x_src_a );
					const uint32_t bwv = __shfl_sync( 0xffffffffu, bw[t], x_src_b );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_kbits<cb, BITS_>( awv, bwv, x_s2, f0, f1 );
				}
				else if constexpr ( BITS_ == 2 ) {
					// tile t lives in lanes (t & 1) * 16 .. + 15 of load t / 2
					const uint32_t w = bw[t >> 1];
					const int base = ( t & 1 ) << 4;
					uint32_t awv = __shfl_sync( 0xffffffffu, w, base + x_src_a );
					const uint32_t bwv = __shfl_sync( 0xffffffffu, w, base + x_src_b );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_2bits<cb>( awv, bwv, lane << 3, f0, f1 );
				}
				else {
					uint32_t awv = __shfl_sync( 0xffffffffu, bw[t], x_src_a );
					if constexpr ( EXT ) {
						if ( hs && wrap_a ) awv = sw;
					}
					exl3_gemv_ns::dq8_regs_4bits<cb>( awv, bw[t], f0, f1 );
				}
				if constexpr ( EXT ) {
					if ( hg ) {
						const half2 g = __high2half2( *reinterpret_cast<const half2*>( &xt ) );
						f0[0] = __hmul2( f0[0], g );
						f0[1] = __hmul2( f0[1], g );
						f1[0] = __hmul2( f1[0], g );
						f1[1] = __hmul2( f1[1], g );
					}
				}
				exl3_gemv_ns::mma_ab_h( a01, a23, f0, ch[t][0] );
				exl3_gemv_ns::mma_ab_h( a01, a23, f1, ch[t][1] );
			}
#endif

#if !MOE_COOP_M8N8K4
			if ( ( i + 1 ) % FOLD == 0 || i + 1 == myn ) {
				#pragma unroll
				for ( int t = 0; t < WNT; ++t ) {
					#pragma unroll
					for ( int f = 0; f < 2; ++f ) {
						acc0[t][f].x += __low2float( ch[t][f][0] );
						acc0[t][f].y += __high2float( ch[t][f][0] );
						ch[t][f][0] = hzero;
					}
				}
			}
#endif
		}
	}

#if MOE_COOP_M8N8K4
	{
		float* red = sh_red + wk * ROWS * TCOLS + wn * COLS;
		#pragma unroll
		for ( int t = 0; t < WNT; ++t ) {
			#pragma unroll
			for ( int reg = 0; reg < 8; ++reg ) {
				int m, n;
				volta_d_slot( lane, reg, &m, &n );
#if EXL3_VOLTA_LAYOUT
				// the octet pair (q, q ^ 2) holds the two k halves of one n8 block: add them, the two lower octets write their halves
				float v = dacc[t][reg];
				v += __shfl_xor_sync( 0xffffffffu, v, 8 );
				if ( ( ( lane >> 2 ) & 3 ) < 2 && m < ROWS ) red[m * TCOLS + t * 16 + 8 * ( ( lane >> 2 ) & 1 ) + n] = v;
#else
				if ( m < ROWS ) {
					red[m * TCOLS + t * 16 + n] = dacc[t][0][reg];
					red[m * TCOLS + t * 16 + 8 + n] = dacc[t][1][reg];
				}
#endif
			}
		}
	}
#else
	// Cross-warp reduction over the k splits. Lane l holds row l/4, cols tile*16 + frag*8 + 2*(l%4) (+1)
	if ( r0_ok ) {
		const int c0 = 2 * ( lane & 3 );
		float* red = sh_red + ( wk * ROWS + r0 ) * TCOLS + wn * COLS;
		#pragma unroll
		for ( int t = 0; t < WNT; ++t ) {
			#pragma unroll
			for ( int f = 0; f < 2; ++f ) {
				const int col = t * 16 + f * 8 + c0;
				red[col + 0] = acc0[t][f].x;
				red[col + 1] = acc0[t][f].y;
			}
		}
	}
#endif
	__syncthreads();

	for ( int o = threadIdx.x; o < TCOLS * nrows; o += THREADS ) {
		const int r = o / TCOLS;
		const int c = o % TCOLS;
		float sum = 0.0f;
		#pragma unroll
		for ( int j = 0; j < WKK; ++j ) sum += sh_red[( j * ROWS + r ) * TCOLS + c];
		C[static_cast<size_t>( rows[r] ) * c_stride + group * TCOLS + c] = sum;
	}
	__syncthreads();
}

__device__ __forceinline__ int dp4a_us_c( uint32_t a, uint32_t b, int c ) {
#if defined(USE_ROCM)
	return static_cast<int>( rocm_dp4a_us( a, b, static_cast<unsigned int>( c ) ) );
#else
	int d;
	asm ( "dp4a.u32.s32 %0, %1, %2, %3;" : "=r"( d ) : "r"( a ), "r"( b ), "r"( c ) );
	return d;
#endif
}

// The lane constants that locate a lane's eight trellis windows in a 16x16 tile of width code BITS_ (the word sources of the shuffles and
// the funnel alignment), as gemv_tile computes them
template <int BITS_>
struct TileSrc {
	int a = 0, b = 0, s2 = 0;
	uint32_t pack = 0;   // half-integer rates: six 5-bit fields (lo7, hi7, s7, lo3, hi3, s3)
	__device__ __forceinline__ explicit TileSrc( int lane ) {
		constexpr int TW = engine::modules::trellis_tile_u32( BITS_ );
		if constexpr ( BITS_ > 8 ) {
			constexpr int KA = BITS_ - 8, bits2 = 2 * KA + 1, gspan = 18 + 3 * KA;
			const int e7 = ( ( ( lane << 3 ) >> 1 ) + 4 ) * bits2 + 128 * bits2;
			const int e3 = e7 - 2 * bits2;
			const uint32_t hi7 = ( ( e7 - 1 ) / 32 ) % TW, lo7 = ( ( e7 - gspan ) / 32 ) % TW, s7 = ( ( e7 - 1 ) / 32 + 1 ) * 32 - e7;
			const uint32_t hi3 = ( ( e3 - 1 ) / 32 ) % TW, lo3 = ( ( e3 - gspan ) / 32 ) % TW, s3 = ( ( e3 - 1 ) / 32 + 1 ) * 32 - e3;
			pack = lo7 | ( hi7 << 5 ) | ( s7 << 10 ) | ( lo3 << 15 ) | ( hi3 << 20 ) | ( s3 << 25 );
		}
		else if constexpr ( BITS_ == 3 || BITS_ == 1 ) {
			const int b1 = ( ( lane << 3 ) + 257 ) * BITS_, b2 = b1 + 7 * BITS_;
			const int i0 = ( b1 - 16 ) / 32, i2 = ( b2 - 1 ) / 32;
			s2 = ( i2 + 1 ) * 32 - b2;
			a = i0 % TW;
			b = i2 % TW;
		}
		else if constexpr ( BITS_ == 2 ) {
			b = lane >> 1;
			a = ( b + 15 ) & 15;
		}
		else {
			a = ( lane + 31 ) & 31;
			b = lane;
		}
	}
};

// A lane's eight raw 16-bit windows of n-tile t from the warp's loaded words bw (one tile per load, two for 2 bpw), in decode8's order
template <int BITS_>
__device__ __forceinline__ void tile_windows( const uint32_t* bw, int t, int lane, const TileSrc<BITS_>& src, uint32_t ( &w )[8] ) {
	if constexpr ( BITS_ > 8 ) {
		constexpr int KA = BITS_ - 8;
		#define XP( i ) ( ( src.pack >> ( 5 * ( i ) ) ) & 31u )   // 0: lo7, 1: hi7, 2: s7, 3: lo3, 4: hi3, 5: s3
		const uint32_t a7 = __shfl_sync( 0xffffffffu, bw[t], XP( 0 ) ), b7 = __shfl_sync( 0xffffffffu, bw[t], XP( 1 ) );
		const uint32_t a3 = __shfl_sync( 0xffffffffu, bw[t], XP( 3 ) ), b3 = __shfl_sync( 0xffffffffu, bw[t], XP( 4 ) );
		w[7] = fshift( b7, a7, XP( 2 ) ); w[6] = w[7] >> ( KA + 1 ); w[5] = w[6] >> KA; w[4] = w[5] >> ( KA + 1 );
		w[3] = fshift( b3, a3, XP( 5 ) ); w[2] = w[3] >> ( KA + 1 ); w[1] = w[2] >> KA; w[0] = w[1] >> ( KA + 1 );
		#undef XP
		#pragma unroll
		for ( int j = 0; j < 8; ++j ) w[j] &= 0xffffu;
	}
	else if constexpr ( BITS_ == 3 || BITS_ == 1 ) {
		const uint32_t aw = __shfl_sync( 0xffffffffu, bw[t], src.a ), bwv = __shfl_sync( 0xffffffffu, bw[t], src.b );
		w[7] = fshift( bwv, aw, src.s2 ); w[6] = w[7] >> BITS_; w[5] = w[6] >> BITS_; w[4] = w[5] >> BITS_;
		w[3] = fshift( bwv, aw, src.s2 + 4 * BITS_ ); w[2] = w[3] >> BITS_; w[1] = w[2] >> BITS_; w[0] = w[1] >> BITS_;
		#pragma unroll
		for ( int j = 0; j < 8; ++j ) w[j] &= 0xffffu;
	}
	else if constexpr ( BITS_ == 2 ) {
		// tile t lives in lanes (t & 1) * 16 .. + 15 of load t / 2
		const int base = ( t & 1 ) << 4;
		const uint32_t aw = __shfl_sync( 0xffffffffu, bw[t >> 1], base + src.a ), bwv = __shfl_sync( 0xffffffffu, bw[t >> 1], base + src.b );
		const uint32_t b = fshift( bwv, aw, ( ( ~( lane << 3 ) ) & 8 ) << 1 );
		w[7] = b & 0xffffu;
		BFE16_IMM( w[6], b, 2 ); BFE16_IMM( w[5], b, 4 ); BFE16_IMM( w[4], b, 6 ); BFE16_IMM( w[3], b, 8 );
		BFE16_IMM( w[2], b, 10 ); BFE16_IMM( w[1], b, 12 ); BFE16_IMM( w[0], b, 14 );
	}
	else {
		const uint32_t aw = __shfl_sync( 0xffffffffu, bw[t], src.a ), b = bw[t];
		uint32_t s_;
		FSHF_IMM( s_, b, aw, 20 );
		w[7] = b & 0xffffu;
		BFE16_IMM( w[6], b, 4 ); BFE16_IMM( w[5], b, 8 ); BFE16_IMM( w[4], b, 12 ); BFE16_IMM( w[3], b, 16 );
		w[2] = s_ & 0xffffu;
		BFE16_IMM( w[1], s_, 4 ); BFE16_IMM( w[0], s_, 8 );
	}
}

// GEMV tile on int8 activations for runs of up to R rows (the mul1 codebook is affine in the byte sum of x * 0x83DCD12D, so one
// dp4a against a splatted int8 activation evaluates codebook(x) * a, see exl3_gemv_int8_kernel.cuh). Each row quantizes every
// k-slab (the k range of one warp row) with its own scale q = max / 127 plus an int8 residual at q / 254 (~15 bit), so a row's
// result does not depend on the other rows of the run. The slab is staged in shared memory as the four bytes (k = 2m, 2m + 1,
// 2m + 8, 2m + 9) that every lane with lane % 4 = m needs. Warps of one slab quantize a quarter each and the sums come from the
// quantized values, so all warps of a slab agree bit-exactly.
// SPLAT (Volta tile order, R <= 2): the stage holds every activation byte splatted to a word, [R][2][WKK][chunk][16] words, so a lane
// reads its eight consecutive k as two 16-byte loads instead of building the splats with byte permutes (a Volta-order lane's splat
// serves one weight per tile, the stock order's two)
template <int BITS_, int cb, int WN_, int R, bool SPLAT = false>
__device__ __forceinline__ void gemv_tile_i8(
	const uint32_t* __restrict__ B32,
	const half2* __restrict__ A2,
	size_t a_stride2,
	const int* __restrict__ rows,
	int nrows,
	float* __restrict__ C,
	size_t c_stride,
	int k_begin,
	int k_end,
	int ntiles,
	int group,
	float* __restrict__ sh_red,         // [WKK][ROWS][TCOLS]
	uint32_t* __restrict__ sh_stage     // [R][2][WKK][chunk][4]
) {
	constexpr int WN = WN_;
	constexpr int WKK = tile_wk<WN_>();
	constexpr int TCOLS = tile_cols<WN_>();
	constexpr int TW = engine::modules::trellis_tile_u32( BITS_ );   // uint32 per 16x16 tile
	constexpr int GW = WNT * TW;                 // uint32 per warp per k-slice
	constexpr int NL = BITS_ == 2 ? WNT / 2 : WNT;   // 2 bpw: one warp load covers two adjacent 16-word tiles
	constexpr int LW = BITS_ == 2 ? 32 : TW;
	__shared__ int sh_si[WK][R][2];

	const int warp = threadIdx.x / 32;
	const int lane = threadIdx.x % 32;
	const int wn = warp % WN;
	const int wk = warp / WN;

	const int kslices = k_end - k_begin;
	const int chunk = CEIL_DIVIDE( kslices, WKK );
	const int ks0 = k_begin + wk * chunk;
	const int myn = max( 0, min( chunk, k_end - ks0 ) );
	const size_t slice_stride = static_cast<size_t>( ntiles ) * TW;
	const int npairs = myn * 8;

	float qr[R], q2r[R];
	#pragma unroll
	for ( int r = 0; r < R; ++r ) {
		qr[r] = 1.0f;
		q2r[r] = 1.0f / 254.0f;
		if ( r >= nrows ) continue;
		uint16_t* st_q = reinterpret_cast<uint16_t*>( sh_stage ) + ( ( r * 2 ) * WKK + wk ) * chunk * 8;
		uint16_t* st_r = reinterpret_cast<uint16_t*>( sh_stage ) + ( ( r * 2 + 1 ) * WKK + wk ) * chunk * 8;

		// Slab scale
		const half2* Ap = A2 + static_cast<size_t>( rows[r] ) * a_stride2 + static_cast<size_t>( ks0 ) * 8;
		float mx = 0.0f;
		for ( int i = lane; i < npairs; i += 32 ) {
			const half2 h = Ap[i];
			mx = fmaxf( mx, fmaxf( fabsf( __low2float( h ) ), fabsf( __high2float( h ) ) ) );
		}
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) mx = fmaxf( mx, __shfl_xor_sync( 0xffffffffu, mx, o ) );
		const float q = mx > 0.0f ? mx * ( 1.0f / 127.0f ) : 1.0f;
		const float rq = 1.0f / q;
		const float rq2 = rq * 254.0f;
		qr[r] = q;
		q2r[r] = q * ( 1.0f / 254.0f );

		// Quantize this warp's share of the slab (blocks of 32 pairs, wn, wn + WN, ...)
		int s1 = 0, s2 = 0;
		for ( int blk = wn; blk * 32 < npairs; blk += WN ) {
			const int i = blk * 32 + lane;
			if ( i >= npairs ) break;
			const half2 h = Ap[i];
			uint32_t pq = 0, pr = 0;
			#pragma unroll
			for ( int e = 0; e < 2; ++e ) {
				const float a = e == 0 ? __low2float( h ) : __high2float( h );
				const int v = max( -127, min( 127, __float2int_rn( a * rq ) ) );
				const int v2 = max( -127, min( 127, __float2int_rn( ( a - q * static_cast<float>( v ) ) * rq2 ) ) );
				pq |= ( static_cast<uint32_t>( v ) & 0xff ) << ( 8 * e );
				pr |= ( static_cast<uint32_t>( v2 ) & 0xff ) << ( 8 * e );
				s1 += v;
				s2 += v2;
			}
			const int tile = i >> 3, j = i & 7;
			if constexpr ( SPLAT ) {
				uint32_t* sq = sh_stage + ( ( r * 2 ) * WKK + wk ) * chunk * 16 + tile * 16 + 2 * j;
				uint32_t* sr = sh_stage + ( ( r * 2 + 1 ) * WKK + wk ) * chunk * 16 + tile * 16 + 2 * j;
				*reinterpret_cast<uint2*>( sq ) = make_uint2( ( pq & 0xffu ) * 0x01010101u, ( ( pq >> 8 ) & 0xffu ) * 0x01010101u );
				*reinterpret_cast<uint2*>( sr ) = make_uint2( ( pr & 0xffu ) * 0x01010101u, ( ( pr >> 8 ) & 0xffu ) * 0x01010101u );
				continue;
			}
#if EXL3_VOLTA_LAYOUT
			const int at = tile * 8 + j;   // natural k order: a lane's eight values are eight consecutive k (see below)
#else
			const int at = ( tile * 4 + ( j & 3 ) ) * 2 + ( j >> 2 );
#endif
			st_q[at] = static_cast<uint16_t>( pq );
			st_r[at] = static_cast<uint16_t>( pr );
		}
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) {
			s1 += __shfl_xor_sync( 0xffffffffu, s1, o );
			s2 += __shfl_xor_sync( 0xffffffffu, s2, o );
		}
		if ( lane == 0 ) { sh_si[warp][r][0] = s1; sh_si[warp][r][1] = s2; }
	}
	__syncthreads();

	const float k_inv = __half2float( __ushort_as_half( 0x1eee ) );
	const float k_bias = __half2float( __ushort_as_half( 0xc931 ) );
	float corr[R];
	#pragma unroll
	for ( int r = 0; r < R; ++r ) {
		int S1 = 0, S2 = 0;
		#pragma unroll
		for ( int w = 0; w < WN; ++w ) { S1 += sh_si[wk * WN + w][r][0]; S2 += sh_si[wk * WN + w][r][1]; }
		corr[r] = ( 1024.0f * k_inv + k_bias ) * ( qr[r] * static_cast<float>( S1 ) + q2r[r] * static_cast<float>( S2 ) );
	}

	const TileSrc<BITS_> src( lane );
	const uint32_t* bp = B32 + static_cast<size_t>( ks0 ) * slice_stride + ( group * WN + wn ) * GW + lane;
	auto ld_b = [&]( int i, int l ) -> uint32_t {
		return ( BITS_ == 2 || lane < TW ) ? __ldcs( bp + static_cast<size_t>( i ) * slice_stride + l * LW ) : 0;
	};

	uint32_t pf[PF][NL];
	#pragma unroll
	for ( int d = 0; d < PF; ++d ) {
		if ( d < myn ) {
			#pragma unroll
			for ( int l = 0; l < NL; ++l ) pf[d][l] = ld_b( d, l );
		}
	}

#if EXL3_VOLTA_LAYOUT
	int ia[R][WNT] = {}, ja[R][WNT] = {};   // Volta tile order: a lane's eight values are one column over eight consecutive k
	const int cs = ( lane >> 3 ) & 1;       // which half of the k16 slice
#else
	int ia[R][WNT][2] = {}, ja[R][WNT][2] = {};
#endif
	const int m = lane & 3;

	for ( int ib = 0; ib < myn; ib += PF ) {
		#pragma unroll
		for ( int d = 0; d < PF; ++d ) {
			const int i = ib + d;
			if ( i >= myn ) break;

			uint32_t bw[NL];
			#pragma unroll
			for ( int l = 0; l < NL; ++l ) bw[l] = pf[d][l];
			if ( i + PF < myn ) {
				#pragma unroll
				for ( int l = 0; l < NL; ++l ) pf[d][l] = ld_b( i + PF, l );
			}

#if EXL3_VOLTA_LAYOUT
			uint32_t pa[R][8], pb[R][8];
			#pragma unroll
			for ( int r = 0; r < R; ++r ) {
				if constexpr ( SPLAT ) {
					const uint4* sa = reinterpret_cast<const uint4*>( sh_stage + ( ( ( r * 2 ) * WKK + wk ) * chunk + i ) * 16 + 8 * cs );
					const uint4* sb = reinterpret_cast<const uint4*>( sh_stage + ( ( ( r * 2 + 1 ) * WKK + wk ) * chunk + i ) * 16 + 8 * cs );
					const uint4 a0 = sa[0], a1 = sa[1], b0 = sb[0], b1 = sb[1];
					pa[r][0] = a0.x; pa[r][1] = a0.y; pa[r][2] = a0.z; pa[r][3] = a0.w; pa[r][4] = a1.x; pa[r][5] = a1.y; pa[r][6] = a1.z; pa[r][7] = a1.w;
					pb[r][0] = b0.x; pb[r][1] = b0.y; pb[r][2] = b0.z; pb[r][3] = b0.w; pb[r][4] = b1.x; pb[r][5] = b1.y; pb[r][6] = b1.z; pb[r][7] = b1.w;
					continue;
				}
				#pragma unroll
				for ( int h = 0; h < 2; ++h ) {
					const uint32_t qa = reinterpret_cast<const uint32_t*>( sh_stage )[( ( ( r * 2 ) * WKK + wk ) * chunk + i ) * 4 + 2 * cs + h];
					const uint32_t qb = reinterpret_cast<const uint32_t*>( sh_stage )[( ( ( r * 2 + 1 ) * WKK + wk ) * chunk + i ) * 4 + 2 * cs + h];
					pa[r][4 * h + 0] = __byte_perm( qa, 0, 0x0000 ); pa[r][4 * h + 1] = __byte_perm( qa, 0, 0x1111 );
					pa[r][4 * h + 2] = __byte_perm( qa, 0, 0x2222 ); pa[r][4 * h + 3] = __byte_perm( qa, 0, 0x3333 );
					pb[r][4 * h + 0] = __byte_perm( qb, 0, 0x0000 ); pb[r][4 * h + 1] = __byte_perm( qb, 0, 0x1111 );
					pb[r][4 * h + 2] = __byte_perm( qb, 0, 0x2222 ); pb[r][4 * h + 3] = __byte_perm( qb, 0, 0x3333 );
				}
			}

			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				uint32_t w[8];
				tile_windows<BITS_>( bw, t, lane, src, w );
				#pragma unroll
				for ( int j = 0; j < 8; ++j ) w[j] *= 0x83DCD12Du;
				#pragma unroll
				for ( int r = 0; r < R; ++r ) {
					#pragma unroll
					for ( int j = 0; j < 8; ++j ) {
						ia[r][t] = dp4a_us_c( w[j], pa[r][j], ia[r][t] );
						ja[r][t] = dp4a_us_c( w[j], pb[r][j], ja[r][t] );
					}
				}
			}
		}
	}
#else
			uint32_t pa[R][4], pb[R][4];
			#pragma unroll
			for ( int r = 0; r < R; ++r ) {
				const uint32_t qa = reinterpret_cast<const uint32_t*>( sh_stage )[( ( ( r * 2 ) * WKK + wk ) * chunk + i ) * 4 + m];
				const uint32_t qb = reinterpret_cast<const uint32_t*>( sh_stage )[( ( ( r * 2 + 1 ) * WKK + wk ) * chunk + i ) * 4 + m];
				pa[r][0] = __byte_perm( qa, 0, 0x0000 ); pa[r][1] = __byte_perm( qa, 0, 0x1111 );
				pa[r][2] = __byte_perm( qa, 0, 0x2222 ); pa[r][3] = __byte_perm( qa, 0, 0x3333 );
				pb[r][0] = __byte_perm( qb, 0, 0x0000 ); pb[r][1] = __byte_perm( qb, 0, 0x1111 );
				pb[r][2] = __byte_perm( qb, 0, 0x2222 ); pb[r][3] = __byte_perm( qb, 0, 0x3333 );
			}

			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				uint32_t w[8];
				tile_windows<BITS_>( bw, t, lane, src, w );
				#pragma unroll
				for ( int j = 0; j < 8; ++j ) w[j] *= 0x83DCD12Du;
				#pragma unroll
				for ( int r = 0; r < R; ++r ) {
					#pragma unroll
					for ( int j = 0; j < 4; ++j ) {
						ia[r][t][0] = dp4a_us_c( w[j], pa[r][j], ia[r][t][0] );
						ia[r][t][1] = dp4a_us_c( w[4 + j], pa[r][j], ia[r][t][1] );
						ja[r][t][0] = dp4a_us_c( w[j], pb[r][j], ja[r][t][0] );
						ja[r][t][1] = dp4a_us_c( w[4 + j], pb[r][j], ja[r][t][1] );
					}
				}
			}
		}
	}
#endif
#if EXL3_VOLTA_LAYOUT
	// The lane pair (l, l ^ 8) holds the two k halves of one column
	#pragma unroll
	for ( int r = 0; r < R; ++r ) {
		#pragma unroll
		for ( int t = 0; t < WNT; ++t ) {
			ia[r][t] += __shfl_xor_sync( 0xffffffffu, ia[r][t], 8 );
			ja[r][t] += __shfl_xor_sync( 0xffffffffu, ja[r][t], 8 );
		}
	}
	if ( cs == 0 ) {
		const int col = 8 * ( ( lane >> 2 ) & 1 ) + ( lane & 3 ) + 4 * ( lane >> 4 );
		#pragma unroll
		for ( int r = 0; r < R; ++r ) {
			float* red = sh_red + ( wk * ROWS + r ) * TCOLS + wn * COLS;
			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				red[t * 16 + col] = k_inv * ( qr[r] * static_cast<float>( ia[r][t] ) + q2r[r] * static_cast<float>( ja[r][t] ) ) + corr[r];
			}
		}
	}
#else
	// Four lanes (lane % 4) share each column
	#pragma unroll
	for ( int r = 0; r < R; ++r ) {
		#pragma unroll
		for ( int t = 0; t < WNT; ++t ) {
			#pragma unroll
			for ( int f = 0; f < 2; ++f ) {
				#pragma unroll
				for ( int o = 1; o < 4; o <<= 1 ) {
					ia[r][t][f] += __shfl_xor_sync( 0xffffffffu, ia[r][t][f], o );
					ja[r][t][f] += __shfl_xor_sync( 0xffffffffu, ja[r][t][f], o );
				}
			}
		}
	}
	if ( m == 0 ) {
		#pragma unroll
		for ( int r = 0; r < R; ++r ) {
			float* red = sh_red + ( wk * ROWS + r ) * TCOLS + wn * COLS;
			#pragma unroll
			for ( int t = 0; t < WNT; ++t ) {
				#pragma unroll
				for ( int f = 0; f < 2; ++f ) {
					red[t * 16 + f * 8 + ( lane >> 2 )] = k_inv * ( qr[r] * static_cast<float>( ia[r][t][f] ) + q2r[r] * static_cast<float>( ja[r][t][f] ) ) + corr[r];
				}
			}
		}
	}
#endif
	__syncthreads();

	for ( int o = threadIdx.x; o < TCOLS * nrows; o += THREADS ) {
		const int r = o / TCOLS;
		const int c = o % TCOLS;
		float sum = 0.0f;
		#pragma unroll
		for ( int j = 0; j < WKK; ++j ) sum += sh_red[( j * ROWS + r ) * TCOLS + c];
		C[static_cast<size_t>( rows[r] ) * c_stride + group * TCOLS + c] = sum;
	}
	__syncthreads();
}

// A run of any width in passes of up to RMAX (1 or 4) rows, each in the smallest instantiation that holds it. Rows are
// independent, so a row's result is the same whichever pass it lands in.
template <int BITS_, int cb, int WN_, int RMAX>
__device__ __forceinline__ void gemv_tile_i8_rows(
	const uint32_t* __restrict__ B32, const half2* __restrict__ A2, size_t a_stride2, const int* __restrict__ rows, int nrows,
	float* __restrict__ C, size_t c_stride, int k_begin, int k_end, int ntiles, int group, float* __restrict__ sh_red, uint32_t* __restrict__ sh_stage, bool splat
) {
#if EXL3_VOLTA_LAYOUT
	if ( splat && nrows <= 2 ) {
		if ( nrows == 1 || RMAX == 1 ) {
			for ( int r0 = 0; r0 < nrows; ++r0 )
				gemv_tile_i8<BITS_, cb, WN_, 1, true>( B32, A2, a_stride2, rows + r0, 1, C, c_stride, k_begin, k_end, ntiles, group, sh_red, sh_stage );
		}
		else gemv_tile_i8<BITS_, cb, WN_, 2, true>( B32, A2, a_stride2, rows, 2, C, c_stride, k_begin, k_end, ntiles, group, sh_red, sh_stage );
		return;
	}
#else
	(void) splat;
#endif
	for ( int r0 = 0; r0 < nrows; r0 += RMAX ) {
		const int n = min( RMAX, nrows - r0 );
		if ( RMAX == 1 || n == 1 ) gemv_tile_i8<BITS_, cb, WN_, 1>( B32, A2, a_stride2, rows + r0, n, C, c_stride, k_begin, k_end, ntiles, group, sh_red, sh_stage );
		else if ( n == 2 ) gemv_tile_i8<BITS_, cb, WN_, 2>( B32, A2, a_stride2, rows + r0, n, C, c_stride, k_begin, k_end, ntiles, group, sh_red, sh_stage );
		else gemv_tile_i8<BITS_, cb, WN_, 4>( B32, A2, a_stride2, rows + r0, n, C, c_stride, k_begin, k_end, ntiles, group, sh_red, sh_stage );
	}
}

// Completion counter: every thread fences its own stores, then one thread arrives. Returns true (block-uniform) for the
// last arriving block, which may then read the other blocks' results through L2 (load_*_cg)
__device__ __forceinline__ bool arrive_last( int* counter, int expected, int* sh_flag ) {
	__threadfence();
	__syncthreads();
	if ( threadIdx.x == 0 ) *sh_flag = ( atomicAdd( counter, 1 ) == expected - 1 );
	__syncthreads();
	const bool last = *sh_flag;
	if ( last ) __threadfence();
	return last;
}

// Input rotation of one 128-chunk of a token's x row: * suh, Hadamard
__device__ __forceinline__ void rotate_chunk( const MoeCoopParams& p, int row, const half* suh, int c, half* dst, int lane ) {
	const int col = c * 128 + lane * 4;
	float v0, v1, v2, v3;
	load_h4( p.x + static_cast<size_t>( row ) * p.H + col, v0, v1, v2, v3 );
	scale_h4( suh + col, v0, v1, v2, v3 );
	had128( v0, v1, v2, v3, lane );
	store_h4( dst + col, v0, v1, v2, v3 );
}

// Rotation pre-kernel (rows > 1): warp per (slot, chunk, projection) into had_g / had_u; block 0 also builds the run table
__global__ __launch_bounds__( THREADS )
void rot_kernel( const MoeCoopParams p ) {
	__shared__ int16_t sh_order[MOE_COOP_MAX_SLOTS];
	__shared__ int16_t sh_local[MOE_COOP_MAX_SLOTS];
	__shared__ int sh_scan[WK];
	__shared__ int sh_res[4];
	const int warp = threadIdx.x / 32;
	const int lane = threadIdx.x % 32;
	const int chunks = p.H / 128;
	const int slots = p.bsz * p.topk;
	if ( blockIdx.x == 0 ) build_runs( p, sh_order, sh_local, sh_scan, sh_res );
	const int pairs = p.act == 1 ? 1 : 2;   // non-gated experts: the up projection's input alone
	const int item = blockIdx.x * ( THREADS / 32 ) + warp;
	if ( item >= slots * chunks * pairs ) return;
	const int s = item / ( chunks * pairs );
	const int rem = item % ( chunks * pairs );
	const int c = rem / pairs;
	const bool is_gate = pairs == 2 && ( rem % 2 ) == 0;
	const SlotInfo si = slot_info( p, s );
	if ( !si.active ) return;
	const half* suh = ( is_gate ? p.g_suh : p.u_suh )[si.local];
	half* dst = ( is_gate ? p.had_g : p.had_u ) + static_cast<size_t>( s ) * p.H;
	rotate_chunk( p, si.row, suh, c, dst, lane );
}

// Kernel A: gate/up GEMV per (expert run, group, projection) with the chunk epilogue (output rotation, svh, activation,
// down-input rotation) by the last arrival per (slot, chunk)
// gemv_tile at the width of the block's projection (BITS_ == 0 kernels: experts whose projections differ in width)
template <int cb, int WN_, bool EXT = false>
__device__ __forceinline__ void gemv_tile_dyn(
	int bits, const uint32_t* __restrict__ B32, const half2* __restrict__ A2, size_t a_stride2, const int* __restrict__ rows, int nrows,
	float* __restrict__ C, size_t c_stride, int k_begin, int k_end, int ntiles, int group, float* __restrict__ sh_red,
	const uint16_t* __restrict__ tstart = nullptr, const uint8_t* __restrict__ tgain = nullptr
) {
	switch ( bits ) {
		case 1: gemv_tile<1, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		case 2: gemv_tile<2, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		case 3: gemv_tile<3, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		case 9: gemv_tile<9, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		case 10: gemv_tile<10, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		case 11: gemv_tile<11, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
		default: gemv_tile<4, cb, WN_, EXT>( B32, A2, a_stride2, rows, nrows, C, c_stride, k_begin, k_end, ntiles, group, sh_red, tstart, tgain ); break;
	}
}

// Blocks per SM the gate / up and down kernels are compiled for: the tensor-core tile at two (64 registers, 32 warps an SM, its ring PF_TC
// deep): at one block of 16 warps it waited on its loads and on its own decode chain (GLM's extended-trellis 3-bit experts, 1 to 16 rows:
// 8 to 14% less time); the int8 tiles keep the register budget of one
constexpr int coop_min_blocks( int mode ) { return ( MOE_COOP_M8N8K4 && mode == 0 ) ? 2 : 1; }

template <int BITS_, int cb, int WN_, int MODE, bool EXT = false>
__global__ __launch_bounds__( THREADS, coop_min_blocks( MODE ) )
void a_kernel( const MoeCoopParams p ) {
	static_assert( !EXT || MODE == 0, "the extended trellis decodes on the tensor-core tile" );
	constexpr int TCOLS = tile_cols<WN_>();
	constexpr int GPC = tile_gpc<WN_>();
	constexpr int CPB = tile_cpb<WN_>();
	extern __shared__ uint32_t smem_dyn[];
	half* sh_A = reinterpret_cast<half*>( smem_dyn );
	float* sh_red = reinterpret_cast<float*>( smem_dyn + p.H / 2 );
	__shared__ int sh_flag;
	__shared__ int sh_rows[ROWS];

	const int warp = threadIdx.x / 32;
	const int lane = threadIdx.x % 32;
	const int ng = p.I / TCOLS;

	// Reset the down stage's counters for this call (its previous use finished in stream order)
	for ( int i = blockIdx.x * THREADS + threadIdx.x; i < p.ctr_b_len; i += gridDim.x * THREADS ) p.ctr_b[i] = 0;

	const int item = blockIdx.x;
	const int pairs = p.act == 1 ? 1 : 2;   // non-gated experts: up items alone
	const bool is_gate = pairs == 2 && ( item % 2 ) == 0;
	const int rem = item / pairs;
	const int ks = rem % p.ksplit_a;                 // split-k index: partial output rows
	const int rem2 = rem / p.ksplit_a;
	const int run_idx = rem2 / ng;
	const int group = rem2 % ng;
	int nrows = 0;
	if ( !read_run( p, run_idx, sh_rows, nrows ) ) return;
	const int local = slot_info( p, sh_rows[0] ).local;
	if ( p.heat != nullptr && threadIdx.x == 0 && ( is_gate || pairs == 1 ) && ks == 0 && group == 0 ) atomicAdd( &p.heat[local], static_cast<uint32_t>( nrows ) );
	const int kslices_all = p.H / 16;
	const int k_begin = kslices_all * ks / p.ksplit_a;
	const int k_end = kslices_all * ( ks + 1 ) / p.ksplit_a;

	const half* suh = ( is_gate ? p.g_suh : p.u_suh )[local];
	const half2* A2;
	size_t a_stride2;
	if ( p.a_global ) {
		A2 = reinterpret_cast<const half2*>( is_gate ? p.had_g : p.had_u );
		a_stride2 = static_cast<size_t>( p.H ) / 2;
	}
	else {
		// One row: every run is a single slot; rotate its input into shared memory here. A zero row stride makes the tile read
		// it whatever the slot index (which still selects the C row)
		const SlotInfo si = slot_info( p, sh_rows[0] );
		for ( int c = warp; c < p.H / 128; c += WK ) rotate_chunk( p, si.row, suh, c, sh_A, lane );
		__syncthreads();
		A2 = reinterpret_cast<const half2*>( sh_A );
		a_stride2 = 0;
	}

	{
		const uint32_t* B32 = reinterpret_cast<const uint32_t*>( ( is_gate ? p.g_trellis : p.u_trellis )[local] );
		[[maybe_unused]] const uint16_t* ts = nullptr;
		[[maybe_unused]] const uint8_t* tg = nullptr;
		if constexpr ( EXT ) {
			const uint16_t* const* tt = is_gate ? p.g_tstart : p.u_tstart;
			const uint8_t* const* gt = is_gate ? p.g_tgain : p.u_tgain;
			ts = tt ? tt[local] : nullptr;
			tg = gt ? gt[local] : nullptr;
		}
		// Partial output rows of split ks live at slot + ks * slots
		float* C = ( is_gate ? p.gu_g : p.gu_u ) + static_cast<size_t>( ks ) * ( p.bsz * p.topk ) * p.I;
		// Tile mode: 0 tensor core, 1 int8 one row, 2 int8 any width, 3 int8 up to 4 rows and tensor core above
		bool done = false;
		if constexpr ( MODE > 0 && BITS_ != 0 ) {
			if ( MODE != 3 || nrows <= 4 ) {
				uint32_t* sh_stage = reinterpret_cast<uint32_t*>( sh_red ) + smem_red_bytes() / 4;
				gemv_tile_i8_rows<BITS_, cb, WN_, MODE == 1 ? 1 : 4>( B32, A2, a_stride2, sh_rows, nrows, C, p.I, k_begin, k_end, p.I / 16, group, sh_red, sh_stage, p.i8_splat );
				done = true;
			}
		}
		if constexpr ( BITS_ == 0 ) {
			gemv_tile_dyn<cb, WN_, EXT>( p.bits_tab ? static_cast<int>( p.bits_tab[( is_gate ? 0 : p.num_local ) + local] ) : ( is_gate ? p.bits_g : p.bits_u ), B32, A2, a_stride2, sh_rows, nrows, C, p.I, k_begin, k_end, p.I / 16, group, sh_red, ts, tg );
		}
		else if constexpr ( MODE == 0 || MODE == 3 ) {
			if ( !done ) gemv_tile<BITS_, cb, WN_, EXT, MODE == 0 ? PF_TC : PF>( B32, A2, a_stride2, sh_rows, nrows, C, p.I, k_begin, k_end, p.I / 16, group, sh_red, ts, tg );
		}
	}

	for ( int r = 0; r < nrows; ++r ) {
		for ( int j = 0; j < CPB; ++j ) {
			const int s = sh_rows[r];
			const int chunk = ( group * CPB + j ) / GPC;
			if ( !arrive_last( p.ctr_a + static_cast<size_t>( s ) * ( p.I / 128 ) + chunk, GPC * pairs * p.ksplit_a, &sh_flag ) ) continue;
			if ( warp == 0 ) {
				const int col = chunk * 128 + lane * 4;
				const size_t off = static_cast<size_t>( s ) * p.I + col;
				const size_t pstride = static_cast<size_t>( p.bsz * p.topk ) * p.I;

				// Sum of the split-k partials (fixed order)
				auto load_sum = [&]( const float* buf, float& v0, float& v1, float& v2, float& v3 ) {
					v0 = v1 = v2 = v3 = 0.0f;
					for ( int q = 0; q < p.ksplit_a; ++q ) {
						float t0, t1, t2, t3;
						load_f4_cg( buf + q * pstride + off, t0, t1, t2, t3 );
						v0 += t0; v1 += t1; v2 += t2; v3 += t3;
					}
				};
				float u0, u1, u2, u3;
				load_sum( p.gu_u, u0, u1, u2, u3 );
				had128( u0, u1, u2, u3, lane );
				scale_h4( p.u_svh[local] + col, u0, u1, u2, u3 );

				float a0, a1, a2, a3;
				if ( pairs == 1 ) {
					a0 = act_relu2c( u0, p.act_limit );
					a1 = act_relu2c( u1, p.act_limit );
					a2 = act_relu2c( u2, p.act_limit );
					a3 = act_relu2c( u3, p.act_limit );
				}
				else {
					float g0, g1, g2, g3;
					load_sum( p.gu_g, g0, g1, g2, g3 );
					had128( g0, g1, g2, g3, lane );
					scale_h4( p.g_svh[local] + col, g0, g1, g2, g3 );
					a0 = act_gate( g0, u0, p.act_limit );
					a1 = act_gate( g1, u1, p.act_limit );
					a2 = act_gate( g2, u2, p.act_limit );
					a3 = act_gate( g3, u3, p.act_limit );
				}

				scale_h4( p.d_suh[local] + col, a0, a1, a2, a3 );
				had128( a0, a1, a2, a3, lane );
				store_h4( p.act_out + off, a0, a1, a2, a3 );
			}
			__syncthreads();
		}
	}
}

// Kernel B: down GEMV per (expert run, group); the last arrival of a (token, chunk) reduces the token's slots (rotation, svh,
// routing weight) in a fixed order and stores the row
template <int BITS_, int cb, int WN_, int MODE, bool EXT = false>
__global__ __launch_bounds__( THREADS, coop_min_blocks( MODE ) )
void b_kernel( const MoeCoopParams p ) {
	static_assert( !EXT || MODE == 0, "the extended trellis decodes on the tensor-core tile" );
	constexpr int TCOLS = tile_cols<WN_>();
	constexpr int GPC = tile_gpc<WN_>();
	constexpr int CPB = tile_cpb<WN_>();
	extern __shared__ uint32_t smem_dyn[];
	float* sh_red = reinterpret_cast<float*>( smem_dyn );
	float* sh_part = reinterpret_cast<float*>( smem_dyn + WK * ROWS * COLS );
	__shared__ int sh_flag;
	__shared__ int sh_n_active;
	__shared__ int sh_rows[ROWS];

	const int warp = threadIdx.x / 32;
	const int lane = threadIdx.x % 32;
	const int ng = p.H / TCOLS;

	// Reset the gate/up stage's counters for the next call
	for ( int i = blockIdx.x * THREADS + threadIdx.x; i < p.ctr_a_len; i += gridDim.x * THREADS ) p.ctr_a[i] = 0;

	const int item = blockIdx.x;
	const int run_idx = item / ng;
	const int group = item % ng;
	int nrows = 0;
	if ( !read_run( p, run_idx, sh_rows, nrows ) ) return;
	const int local = slot_info( p, sh_rows[0] ).local;

	{
		const uint32_t* B32 = reinterpret_cast<const uint32_t*>( p.d_trellis[local] );
		[[maybe_unused]] const uint16_t* ts = nullptr;
		[[maybe_unused]] const uint8_t* tg = nullptr;
		if constexpr ( EXT ) {
			ts = p.d_tstart ? p.d_tstart[local] : nullptr;
			tg = p.d_tgain ? p.d_tgain[local] : nullptr;
		}
		bool done = false;
		if constexpr ( MODE > 0 && BITS_ != 0 ) {
			if ( MODE != 3 || nrows <= 4 ) {
				uint32_t* sh_stage = reinterpret_cast<uint32_t*>( sh_part ) + smem_part_bytes() / 4;
				gemv_tile_i8_rows<BITS_, cb, WN_, MODE == 1 ? 1 : 4>( B32, reinterpret_cast<const half2*>( p.act_out ), static_cast<size_t>( p.I ) / 2, sh_rows, nrows, p.d_out, p.H,
					0, p.I / 16, p.H / 16, group, sh_red, sh_stage, p.i8_splat );
				done = true;
			}
		}
		if constexpr ( BITS_ == 0 ) {
			gemv_tile_dyn<cb, WN_, EXT>( p.bits_tab ? static_cast<int>( p.bits_tab[2 * p.num_local + local] ) : p.bits_d, B32, reinterpret_cast<const half2*>( p.act_out ), static_cast<size_t>( p.I ) / 2, sh_rows, nrows, p.d_out, p.H,
				0, p.I / 16, p.H / 16, group, sh_red, ts, tg );
		}
		else if constexpr ( MODE == 0 || MODE == 3 ) {
			if ( !done ) gemv_tile<BITS_, cb, WN_, EXT, MODE == 0 ? PF_TC : PF>( B32, reinterpret_cast<const half2*>( p.act_out ), static_cast<size_t>( p.I ) / 2, sh_rows, nrows, p.d_out, p.H,
				0, p.I / 16, p.H / 16, group, sh_red, ts, tg );
		}
	}

	for ( int r = 0; r < nrows; ++r ) {
		for ( int j = 0; j < CPB; ++j ) {
			const int s = sh_rows[r];
			const int row = s / p.topk;
			const int chunk = ( group * CPB + j ) / GPC;

			// Active slots of this token: the number of arrivals to expect for (row, chunk)
			if ( threadIdx.x == 0 ) {
				int n = 0;
				for ( int k = 0; k < p.topk; ++k ) n += slot_info( p, row * p.topk + k ).active ? 1 : 0;
				sh_n_active = n;
			}
			__syncthreads();
			if ( !arrive_last( p.ctr_b + static_cast<size_t>( row ) * ( p.H / 128 ) + chunk, sh_n_active * GPC, &sh_flag ) ) continue;

			const int col = chunk * 128 + lane * 4;

			// Each warp takes slots warp, warp + WK, ...; per-warp partials are summed in warp order
			float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
			for ( int k = warp; k < p.topk; k += WK ) {
				const int sk = row * p.topk + k;
				const SlotInfo sj = slot_info( p, sk );
				if ( !sj.active ) continue;
				float v0, v1, v2, v3;
				load_f4_cg( p.d_out + static_cast<size_t>( sk ) * p.H + col, v0, v1, v2, v3 );
				had128( v0, v1, v2, v3, lane );
				scale_h4( p.d_svh[sj.local] + col, v0, v1, v2, v3 );
				o0 += sj.w * v0;
				o1 += sj.w * v1;
				o2 += sj.w * v2;
				o3 += sj.w * v3;
			}
			float* part = sh_part + warp * 128 + lane * 4;
			part[0] = o0; part[1] = o1; part[2] = o2; part[3] = o3;
			__syncthreads();
			if ( warp == 0 ) {
				o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f;
				#pragma unroll
				for ( int w = 0; w < WK; ++w ) {
					const float* q = sh_part + w * 128 + lane * 4;
					o0 += q[0]; o1 += q[1]; o2 += q[2]; o3 += q[3];
				}
				store_h4( p.out + static_cast<size_t>( row ) * p.H + col, o0, o1, o2, o3 );
			}
			__syncthreads();
		}
	}
}

// Lets a kernel take dynamic shared memory up to the per-block opt-in limit (96 KB on SM70, less the kernel's static shared memory)
static void coop_smem_optin( void* fn ) {
	cudaFuncAttributes a;
	CUDA_CHECK( cudaFuncGetAttributes( &a, fn ) );
	CUDA_CHECK( cudaFuncSetAttribute( fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>( 96 * 1024 - a.sharedSizeBytes ) ) );
}

constexpr int LAUNCH_WN = 4;   // warps along n of both stages (other widths, 8 vs 16 warps and the split-k factor measured level)

// The gate / up and down launches of width code B (0: a width per expert from the table) and tile mode M, the kernels' shared-memory
// opt-in once per device
template <int B, int M, bool EXT = false>
void launch_ab( const MoeCoopParams& p, int grid_a, int grid_b, int smem_a, int smem_b, int device, cudaStream_t stream ) {
	static bool optin[ENGINE_NUM_GPUS] = {};
	if ( device >= 0 && device < ENGINE_NUM_GPUS && !optin[device] ) {
		coop_smem_optin( (void*) a_kernel<B, 2, LAUNCH_WN, M, EXT> );
		coop_smem_optin( (void*) b_kernel<B, 2, LAUNCH_WN, M, EXT> );
		optin[device] = true;
	}
	a_kernel<B, 2, LAUNCH_WN, M, EXT><<<dim3( grid_a ), dim3( THREADS ), smem_a, stream>>>( p );
	b_kernel<B, 2, LAUNCH_WN, M, EXT><<<dim3( grid_b ), dim3( THREADS ), smem_b, stream>>>( p );
	CUDA_CHECK( cudaGetLastError() );
}

} // namespace exl3_moe_coop_ns

namespace {

int tile_wk_rt( int wn ) { return exl3_moe_coop_ns::WK / wn; }

int pick_ksplit( int base, int kslices, int max_split, int num_sms ) {
	const int want = CEIL_DIVIDE( num_sms, MAX( base, 1 ) );
	const int kcap = MAX( kslices / 64, 1 );
	return MAX( 1, MIN( MIN( want, kcap ), max_split ) );
}

} // namespace

// 1 to 6 bpw and the half-integer rates 1.5, 2.5 and 3.5 (width codes 9 to 11)
static bool coop_bits_ok( int b ) { return ( b >= 1 && b <= 6 ) || ( b >= 9 && b <= 11 ); }

void exl3_moe_coop_launch( const MoeCoopParams& p_in, int device, cudaStream_t stream ) {
	using namespace exl3_moe_coop_ns;
	MoeCoopParams p = p_in;
	const int slots = p.bsz * p.topk;
	ENGINE_ASSERT( p.topk >= 1 && p.topk <= MOE_COOP_TOPK && p.bsz >= 1 && p.bsz <= MOE_COOP_MAX_ROWS && ( p.bits_tab != nullptr || coop_bits_ok( p.bits ) ) && ( p.bits_g == 0 || ( coop_bits_ok( p.bits_g ) && coop_bits_ok( p.bits_u ) && coop_bits_ok( p.bits_d ) ) ), "exl3_moe_coop: row count / topk / bits" );
	ENGINE_ASSERT( p.H % 128 == 0 && p.I % 128 == 0, "exl3_moe_coop: widths" );
	p.a_global = p.bsz > 1;
	p.ctr_a_len = MOE_COOP_MAX_SLOTS * ( p.I / 128 );
	p.ctr_b_len = MOE_COOP_MAX_ROWS * ( p.H / 128 );

	// Block geometry: 4 warps along n (128 columns per block) for both stages; other widths, 8 vs 16 warps and the split-k
	// factor all measured level
	constexpr int WN = LAUNCH_WN;
	const int num_sms = engine::modules::trellis_get_num_sms( device );
	constexpr int tcols = WN * COLS;
	ENGINE_ASSERT( p.I % tcols == 0 && p.H % tcols == 0, "exl3_moe_coop: tile width" );

	// The split-k factor is sized for the one-row grid and kept for every row count: it sets the order in which a row's partial
	// sums are added, and a row's result must not depend on how many other rows share the call (speculative verify == plain decode)
	const int pairs = p.act == 1 ? 1 : 2;   // non-gated experts: the up projection alone
	const int base_a = slots * pairs * ( p.I / tcols );
	p.ksplit_a = pick_ksplit( p.topk * pairs * ( p.I / tcols ), p.H / 16, MOE_COOP_KSPLIT_MAX, num_sms );
	// 4 bpw experts (Flash-Next, top 10): the base count already exceeds the SM count, but few of the slots are local to a rank, so the
	// resident blocks sit on long serial k-loops; two k-halves cut a call from ~76 to ~50 us at 1-4 local routes
	if ( p.bits == 4 ) p.ksplit_a = MAX( p.ksplit_a, MIN( 2, MOE_COOP_KSPLIT_MAX ) );
	p.ksplit_b = 1;
	const int grid_a = base_a * p.ksplit_a;
	const int grid_b = slots * ( p.H / tcols );

	// Tile: 1 int8 dp4a for one-row decode; with more rows 3 = dp4a for runs of up to 4 rows and fp16 tensor core above
	// (dp4a on wider runs re-reads the weights in 4-row passes and loses to the tensor core there). The Volta tile order takes the tensor
	// core from 3 rows: its lane's values are the m8n8k4 operands as they decode (2 MMAs a tile, no shuffles, against 8 and 16 in the stock
	// order), while its dp4a path splats every activation for one weight instead of two (GLM's 3-bit experts at 3 to 16 rows: 0.80 to 0.92
	// of the dp4a time, 2 rows 1.16)
	const bool mixed = p.bits_tab != nullptr || ( p.bits_g != 0 && ( p.bits_g != p.bits_u || p.bits_u != p.bits_d ) );
	const int forced = engine::runtime::options().moe_coop_mode;
	// The stock tile order takes the int8 tile at every width (DeepSeek-V4.1's 2 and 1.5 bpw experts, one row: 154 -> 77 and 137 -> 85 us
	// a forward at 1-2 local routes, 272 -> 142 at 3; 6 rows 0.66 -> 0.41 ms a layer; Flash-Next's 4 bpw at 1-4 routes 55 -> 35 us), the
	// Volta order at 3 bits only (its 4 bpw tensor-core tile is level with the int8 one to 4 routes and ahead above)
	const bool i8_tile = p.bits == 3 || !EXL3_VOLTA_LAYOUT;
	// The extended trellis (tile starts / gains) decodes on the tensor-core tile only
	const bool ext = p.extended();
	const int mode = mixed || ext ? 0 : forced >= 0 ? forced : !i8_tile ? 0 : p.bsz == 1 ? 1 : ( EXL3_VOLTA_LAYOUT && p.bsz >= 3 ) ? 0 : 3;
	// int8 activation staging: 2 x 16 B per k-tile per k-slab and row (stage_rows), or splatted words (4x) for runs of up to 2 rows in
	// the Volta tile order when that fits the opt-in limit (GLM's hidden 4096; DeepSeek-V4.1's 5120 keeps the bytes)
	constexpr int wkk = WK / WN;
	const int slabs_a = wkk * CEIL_DIVIDE( CEIL_DIVIDE( p.H / 16, p.ksplit_a ), wkk ), slabs_b = wkk * CEIL_DIVIDE( p.I / 16, wkk );
	const int packed_rows = mode == 1 ? 1 : ( mode >= 2 ? 4 : 0 );
	const int splat_rows = mode == 1 ? 4 : ( mode == 3 ? 8 : 0 );   // in packed-row units: 1 or 2 rows of splats
	auto smem_for = [&]( int rows_u, int& a, int& b ) {
		a = p.H * 2 + smem_red_bytes() + rows_u * slabs_a * 32;
		b = smem_red_bytes() + smem_part_bytes() + rows_u * slabs_b * 32;
	};
	int smem_a, smem_b;
	smem_for( packed_rows, smem_a, smem_b );
	p.i8_splat = false;
	if ( EXL3_VOLTA_LAYOUT && splat_rows > 0 ) {
		int sa, sb;
		smem_for( MAX( packed_rows, splat_rows ), sa, sb );
		if ( sa <= 96 * 1024 && sb <= 96 * 1024 ) {
			smem_a = sa;
			smem_b = sb;
			p.i8_splat = true;
		}
	}
	// The opt-in limit (96 KB on SM70): DeepSeek-V4.1's hidden 5120 with the 4-row int8 stage needs more than 64 KB for stage A
	ENGINE_ASSERT( smem_a <= 96 * 1024 && smem_b <= 96 * 1024, "exl3_moe_coop: shared memory above the opt-in limit" );
	if ( p.a_global ) {
		const int rot_warps = slots * ( p.H / 128 ) * pairs;
		rot_kernel<<<dim3( MAX( 1, CEIL_DIVIDE( rot_warps, THREADS / 32 ) ) ), dim3( THREADS ), 0, stream>>>( p );
	}
	using exl3_moe_coop_ns::launch_ab;
	if ( mixed ) {
		if ( ext ) launch_ab<0, 0, true>( p, grid_a, grid_b, smem_a, smem_b, device, stream );
		else launch_ab<0, 0>( p, grid_a, grid_b, smem_a, smem_b, device, stream );
		return;
	}
	auto by_mode = [&]( auto bits_c ) {
		constexpr int B = decltype( bits_c )::value;
		if constexpr ( B == 5 || B == 6 ) {   // the tensor-core tile on plain trellises only (MoE::fused_decode)
			launch_ab<B, 0>( p, grid_a, grid_b, smem_a, smem_b, device, stream );
		}
		else {
			if ( ext ) {
				launch_ab<B, 0, true>( p, grid_a, grid_b, smem_a, smem_b, device, stream );
				return;
			}
			switch ( mode ) {
				case 1: launch_ab<B, 1>( p, grid_a, grid_b, smem_a, smem_b, device, stream ); break;
				case 2:   // int8 at any run width: an A/B mode of the 3-bit tile
					if constexpr ( B == 3 ) { launch_ab<B, 2>( p, grid_a, grid_b, smem_a, smem_b, device, stream ); break; }
					[[fallthrough]];
				case 3: launch_ab<B, 3>( p, grid_a, grid_b, smem_a, smem_b, device, stream ); break;
				default: launch_ab<B, 0>( p, grid_a, grid_b, smem_a, smem_b, device, stream ); break;
			}
		}
	};
	switch ( p.bits ) {
		case 1: by_mode( std::integral_constant<int, 1>() ); break;
		case 2: by_mode( std::integral_constant<int, 2>() ); break;
		case 3: by_mode( std::integral_constant<int, 3>() ); break;
		case 5: by_mode( std::integral_constant<int, 5>() ); break;
		case 6: by_mode( std::integral_constant<int, 6>() ); break;
		case 9: by_mode( std::integral_constant<int, 9>() ); break;
		case 10: by_mode( std::integral_constant<int, 10>() ); break;
		case 11: by_mode( std::integral_constant<int, 11>() ); break;
		default: by_mode( std::integral_constant<int, 4>() ); break;
	}

}
