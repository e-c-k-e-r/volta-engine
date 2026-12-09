#include "engine/modules/nvfp4_moe.h"
#include "engine/backend/cuda/activation.cuh"
#include "engine/modules/moe.h"
#include "nvfp4_common.cuh"
#include <cstdint>

// Fused NVFP4 routed-expert kernels: all of a layer's routes in three launches (dispatch, gate/up/SiLU, down + ordered weighted sum).
// Routes are grouped by expert: a block streams one expert's weight tile once and multiplies it with up to 8 of the rows routed to it
// (the 8 rows of the Volta m8n8k4 A operand, or the N of the swapped SM_80+ m16n8k16); experts with more rows loop over chunks of 8.
// Weight layout per matrix: tiles of 32 output columns, each [K/16 groups][32 lanes] of uint2 codes (+ one E4M3 scale byte per lane and group).
//
// Dispatch buffer: nvfp4_moe.h (MOE_NVFP4_DISP_HDR)

using engine::modules::NVFP4ExpertTable;

#define DISP_HDR MOE_NVFP4_DISP_HDR
#define ROWS_CAP MOE_NVFP4_ROWS

__global__ __launch_bounds__( 1024 )
void nvfp4_moe_dispatch( const int* __restrict__ route_idx, int n_routes, int min_expert, int num_local, uint32_t* __restrict__ heat, int* __restrict__ disp ) {
	__shared__ int cnt[MOE_MAX_EXPERTS];
	__shared__ int nact;
	for ( int e = threadIdx.x; e < num_local; e += blockDim.x ) cnt[e] = 0;
	if ( threadIdx.x == 0 ) nact = 0;
	__syncthreads();
	int* list = disp + DISP_HDR + 2 * num_local;
	for ( int r = threadIdx.x; r < n_routes; r += blockDim.x ) {
		const int e = route_idx[r] - min_expert;
		if ( ( unsigned ) e < ( unsigned ) num_local ) {
			const int pos = atomicAdd( &cnt[e], 1 );
			list[e * ROWS_CAP + pos] = r;
		}
	}
	__syncthreads();
	for ( int e = threadIdx.x; e < num_local; e += blockDim.x ) {
		const int c = cnt[e];
		disp[DISP_HDR + e] = c;
		if ( c > 0 ) {
			disp[DISP_HDR + num_local + atomicAdd( &nact, 1 )] = e;
			if ( heat != nullptr ) atomicAdd( heat + e, ( uint32_t ) c );
		}
	}
	__syncthreads();
	if ( threadIdx.x == 0 ) disp[0] = nact;
}

// The shared expert routed by the row kernels (NVFP4ExpertTable::sh_gate): true on the rank whose range of chosen experts (the routed slots of
// every row) holds the fewest distinct ones, ties to the lowest rank. Every thread of the block calls it (barriers); s_m: 16 words of the
// kernel's dynamic shared memory (512 experts at most), free again on return
__device__ bool nvfp4_shared_owner( const NVFP4ExpertTable& t, const int* __restrict__ route_idx, int rows, int topk, unsigned* s_m ) {
	const int nl = t.num_local - 1, words = nl * t.sh_ranks / 32, k = topk - 1;
	if ( threadIdx.x < words ) s_m[threadIdx.x] = 0u;
	__syncthreads();
	for ( int i = threadIdx.x; i < rows * k; i += blockDim.x ) {
		const int ex = route_idx[( i / k ) * topk + i % k];
		atomicOr( &s_m[ex >> 5], 1u << ( ex & 31 ) );
	}
	__syncthreads();
	const int wpr = nl / 32;
	int best = 1 << 30, owner = 0;
	for ( int rk = 0; rk < t.sh_ranks; ++rk ) {
		int c = 0;
		for ( int w = rk * wpr; w < ( rk + 1 ) * wpr; ++w ) c += __popc( s_m[w] );
		if ( c < best ) {
			best = c;
			owner = rk;
		}
	}
	__syncthreads();
	return owner * nl == t.min_expert;
}

// The owner's shared-expert slot of every row (index local expert num_local - 1, weight sigmoid( x . sh_gate ): a warp a row), or the others' -1
__device__ void nvfp4_shared_slot( const NVFP4ExpertTable& t, const half* __restrict__ x, int rows, int topk, bool own ) {
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, K = t.hidden;
	if ( !own ) {
		if ( threadIdx.x < rows ) t.sh_idx[threadIdx.x * topk + topk - 1] = -1;
		return;
	}
	for ( int r = warp; r < rows; r += blockDim.x >> 5 ) {
		const uint4* xr = reinterpret_cast<const uint4*>( x + ( size_t ) r * K );
		const uint4* wr = reinterpret_cast<const uint4*>( t.sh_gate );
		float a = 0.0f;
		#pragma unroll 4
		for ( int c = lane; c < K / 8; c += 32 ) {
			const uint4 xv = __ldg( xr + c ), wv = __ldg( wr + c );
			const half2* xh = reinterpret_cast<const half2*>( &xv );
			const half2* wh = reinterpret_cast<const half2*>( &wv );
			#pragma unroll
			for ( int q = 0; q < 4; ++q ) {
				const float2 xf = __half22float2( xh[q] ), wf = __half22float2( wh[q] );
				a = fmaf( xf.x, wf.x, a );
				a = fmaf( xf.y, wf.y, a );
			}
		}
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) a += __shfl_xor_sync( 0xffffffffu, a, o );
		if ( lane == 0 ) {
			t.sh_idx[r * topk + topk - 1] = t.min_expert + t.num_local - 1;
			t.sh_wt[r * topk + topk - 1] = __float2half_rn( 1.0f / ( 1.0f + __expf( -a ) ) );
		}
	}
}

// Row 0..7 accumulator element (register i of lane) -> (row, col within the 32-column tile)
DEV_INLINE int acc_row( int i, int lane ) { return nvfp4_acc_row( i, lane ); }
DEV_INLINE int acc_col( int i, int lane ) { return nvfp4_acc_col( i, lane ); }

// Gate and up of one 32-column tile for the rows routed to one expert; epilogue silu(gate) * up -> h[route][col]. RG groups of 8 rows a pass
// (prefill chunks): each decoded weight fragment multiplies every group's rows, so an expert's tile is read once per 8 RG of its rows instead of
// once per 8. A row's sums run in the same order whatever RG (bit-identical results)
// SLICES: K slices summed in slice order (WARPS warps take SLICES / WARPS of them each: a row's bits do not depend on WARPS)
template <int WARPS, bool GROUPED, int RG = 1, int SLICES = WARPS, bool SH = false>
__global__ __launch_bounds__( WARPS * 32 )
void nvfp4_moe_gate_up( NVFP4ExpertTable t, const half* __restrict__ x, const int* __restrict__ disp, const int* __restrict__ route_idx, uint32_t* __restrict__ heat,
	int topk, float act_limit, half* __restrict__ h, int rows ) {
	static_assert( GROUPED || RG == 1, "one row: one group" );
	static_assert( SLICES % WARPS == 0 && ( RG == 1 || SLICES == WARPS ), "a warp takes whole slices; staged rows: a slice a warp" );
	// Ungrouped (one row): block row y is route y, no dispatch pass. The shared expert routed here (t.sh_gate): grouped, block row 0 (the routed
	// experts from 1, the dispatch's), ungrouped the last route's; its blocks find the owner, the owner's tile 0 fills the rows' slots. SH: the
	// instantiation for tables with the shared expert (t.sh_gate), the others compile without it
	constexpr bool sh = SH;
	const int E = t.num_local - ( sh ? 1 : 0 );   // the dispatch's experts
	int e, cnt;
	const int* list;
	bool sh_blk = false;
	extern __shared__ __align__( 16 ) unsigned char smem[];   // the chunk's input rows [8 RG][K] halves, then (after the loop) the per-warp partial sums
	if ( sh && blockIdx.y == ( GROUPED ? 0u : ( unsigned ) topk - 1 ) ) {
		const bool own = nvfp4_shared_owner( t, route_idx, rows, topk, reinterpret_cast<unsigned*>( smem ) );
		if ( blockIdx.x == 0 ) nvfp4_shared_slot( t, x, rows, topk, own );
		if ( !own ) return;
		sh_blk = true;
		e = E;
		cnt = rows;
		list = route_idx;   // unused
	}
	else if ( GROUPED ) {
		const int y = ( int ) blockIdx.y - ( sh ? 1 : 0 );
		if ( y >= disp[0] ) return;
		e = disp[DISP_HDR + E + y];
		cnt = disp[DISP_HDR + e];
		list = disp + DISP_HDR + 2 * E + e * ROWS_CAP;
	}
	else {
		e = route_idx[blockIdx.y] - t.min_expert;
		if ( ( unsigned ) e >= ( unsigned ) E ) return;
		if ( heat != nullptr && blockIdx.x == 0 && threadIdx.x == 0 ) atomicAdd( heat + e, 1u );
		cnt = 1;
		list = &route_idx[0];   // unused
	}
	#define ROUTE_OF( j ) ( sh_blk ? ( j ) * topk + topk - 1 : GROUPED ? list[j] : ( int ) blockIdx.y )
	half* sx = reinterpret_cast<half*>( smem );
	float* cs = reinterpret_cast<float*>( smem );   // [slice][gate / up][group][rows * 32] (one row when ungrouped)
	constexpr int CS = GROUPED ? 8 * 32 : 32;
	const int K = t.hidden, I = t.inter;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int tile = blockIdx.x;
	const int G = K >> 4, Gq = G / SLICES;
	const int r = nvfp4_x_row( lane );
	const size_t off = ( size_t ) tile * G * 32 + lane;
	const uint2* gc = reinterpret_cast<const uint2*>( t.gate_c[e] ) + off;
	const uint2* uc = reinterpret_cast<const uint2*>( t.up_c[e] ) + off;
	const uint8_t* gs = t.gate_s[e] + off;
	const uint8_t* us = t.up_s[e] + off;
	const half2 gmg = __float2half2_rn( t.gate_g[e] * 16384.f );
	const half2 gmu = __float2half2_rn( t.up_g[e] * 16384.f );

	const int CH = nvfp4_moe_chunk_rows( K ) * RG;
	for ( int c0 = 0; c0 < cnt; c0 += CH ) {
		const int m = min( CH, cnt - c0 );
		// one row group (decode) reads its rows straight from x (L1); more groups stage them once for all the warps
		if ( RG > 1 ) {
			for ( int i = threadIdx.x; i < m * ( K / 8 ); i += WARPS * 32 ) {
				const int j = i / ( K / 8 ), c = i % ( K / 8 );
				*reinterpret_cast<uint4*>( sx + ( size_t ) j * K + c * 8 ) = __ldg( reinterpret_cast<const uint4*>( x + ( size_t ) ( ROUTE_OF( c0 + j ) / topk ) * K ) + c );
			}
			__syncthreads();
		}
		const half* xr[RG];
		#pragma unroll
		for ( int q = 0; q < RG; q++ )
			xr[q] = 8 * q + r < m ? ( RG > 1 ? sx + ( size_t ) ( 8 * q + r ) * K : x + ( size_t ) ( ROUTE_OF( c0 + 8 * q + r ) / topk ) * K ) : nullptr;
		for ( int sl = warp; sl < SLICES; sl += WARPS ) {
		const int g0 = sl * Gq;
		float cg[RG][8], cu[RG][8];
		#pragma unroll
		for ( int q = 0; q < RG; q++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) { cg[q][i] = 0.f; cu[q][i] = 0.f; }
		}

#if NVFP4_MMA_SM80
		#pragma unroll 5
		for ( int g = g0; g < g0 + Gq; g++ ) {
			unsigned aw[2][4], bx[RG][2];
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) nvfp4_xfrag( xr[q] != nullptr ? xr[q] + g * 16 : nullptr, bx[q] );
			nvfp4_wfrag<true>( gc + ( size_t ) g * 32, gs + ( size_t ) g * 32, gmg, aw );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) nvfp4_step( cg[q], aw, bx[q] );
			nvfp4_wfrag<true>( uc + ( size_t ) g * 32, us + ( size_t ) g * 32, gmu, aw );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) nvfp4_step( cu[q], aw, bx[q] );
		}
#else
		// the next group's weight codes and scales loaded at the top of a group's step (software pipelined, as the compiler kept each group's loads
		// beside its MMAs: one latency a group); the MMAs in the same order
		uint2 qg_n = __ldcs( gc + ( size_t ) g0 * 32 ), qu_n = __ldcs( uc + ( size_t ) g0 * 32 );
		uint8_t sg_n = __ldcs( gs + ( size_t ) g0 * 32 ), su_n = __ldcs( us + ( size_t ) g0 * 32 );
		#pragma unroll
		for ( int g = g0; g < g0 + Gq; g++ ) {
			const uint2 qg = qg_n, qu = qu_n;
			const uint8_t sgc = sg_n, suc = su_n;
			if ( g + 1 < g0 + Gq ) {
				qg_n = __ldcs( gc + ( size_t ) ( g + 1 ) * 32 );
				qu_n = __ldcs( uc + ( size_t ) ( g + 1 ) * 32 );
				sg_n = __ldcs( gs + ( size_t ) ( g + 1 ) * 32 );
				su_n = __ldcs( us + ( size_t ) ( g + 1 ) * 32 );
			}
			const half2 scg = __hmul2( fp8e4m3_to_half2( sgc ), gmg );
			const half2 scu = __hmul2( fp8e4m3_to_half2( suc ), gmu );
			uint4 a01[RG], a23[RG];
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				a01[q] = make_uint4( 0, 0, 0, 0 );
				a23[q] = make_uint4( 0, 0, 0, 0 );
				if ( xr[q] != nullptr ) {
					a01[q] = RG > 1 ? *reinterpret_cast<const uint4*>( xr[q] + g * 16 ) : __ldg( reinterpret_cast<const uint4*>( xr[q] + g * 16 ) );
					a23[q] = RG > 1 ? *reinterpret_cast<const uint4*>( xr[q] + g * 16 + 8 ) : __ldg( reinterpret_cast<const uint4*>( xr[q] + g * 16 + 8 ) );
				}
			}
			half2 b[8];
			dequant8_tm( qg.x, scg, b + 0 );
			dequant8_tm( qg.y, scg, b + 4 );
			const unsigned* B = reinterpret_cast<const unsigned*>( b );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				if ( q > 0 && 8 * q >= m ) break;   // a group without rows (uniform over the block)
				const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01[q] );
				const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23[q] );
				MMA_8N8K4( cg[q], A0[0], A0[1], B[0], B[1] );
				MMA_8N8K4( cg[q], A0[2], A0[3], B[2], B[3] );
				MMA_8N8K4( cg[q], A1[0], A1[1], B[4], B[5] );
				MMA_8N8K4( cg[q], A1[2], A1[3], B[6], B[7] );
			}
			dequant8_tm( qu.x, scu, b + 0 );
			dequant8_tm( qu.y, scu, b + 4 );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				if ( q > 0 && 8 * q >= m ) break;
				const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01[q] );
				const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23[q] );
				MMA_8N8K4( cu[q], A0[0], A0[1], B[0], B[1] );
				MMA_8N8K4( cu[q], A0[2], A0[3], B[2], B[3] );
				MMA_8N8K4( cu[q], A1[0], A1[1], B[4], B[5] );
				MMA_8N8K4( cu[q], A1[2], A1[3], B[6], B[7] );
			}
		}
#endif

		if ( RG > 1 ) __syncthreads();   // every warp is done reading the staged rows, which cs overlays (one slice a warp)
		if ( GROUPED ) {
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				#pragma unroll
				for ( int i = 0; i < 8; i++ ) {
					cs[( ( sl * 2 + 0 ) * RG + q ) * CS + acc_row( i, lane ) * 32 + acc_col( i, lane )] = cg[q][i];
					cs[( ( sl * 2 + 1 ) * RG + q ) * CS + acc_row( i, lane ) * 32 + acc_col( i, lane )] = cu[q][i];
				}
			}
		}
#if NVFP4_MMA_SM80
		else if ( ( lane & 3 ) == 0 ) {   // row 0 only
			#pragma unroll
			for ( int i = 0; i < 8; i += 2 ) {   // registers 0, 2, 4, 6
				cs[( sl * 2 + 0 ) * CS + acc_col( i, lane )] = cg[0][i];
				cs[( sl * 2 + 1 ) * CS + acc_col( i, lane )] = cu[0][i];
			}
		}
#else
		else if ( ( lane & 17 ) == 0 ) {   // row 0 only
			#pragma unroll
			for ( int i = 0; i < 8; i += ( i & 1 ) ? 3 : 1 ) {   // registers 0, 1, 4, 5
				cs[( sl * 2 + 0 ) * CS + acc_col( i, lane )] = cg[0][i];
				cs[( sl * 2 + 1 ) * CS + acc_col( i, lane )] = cu[0][i];
			}
		}
#endif
		}
		__syncthreads();
		for ( int o = threadIdx.x; o < m * 32; o += WARPS * 32 ) {
			const int j = o >> 5, q = j >> 3, c = ( j & 7 ) * 32 + ( o & 31 );
			float g = 0.f, u = 0.f;
			#pragma unroll
			for ( int w = 0; w < SLICES; w++ ) { g += cs[( ( w * 2 + 0 ) * RG + q ) * CS + c]; u += cs[( ( w * 2 + 1 ) * RG + q ) * CS + c]; }
			const float gh = __half2float( __float2half( g ) ), uh = __half2float( __float2half( u ) );
			// act_limit > 0 (GLM): up clamped both ways, the activated gate from above (as exl3_moe_coop's act_gate)
			float act = engine::math::silu( gh ), up = uh;
			if ( act_limit > 0.0f ) { up = fminf( fmaxf( up, -act_limit ), act_limit ); act = fminf( act, act_limit ); }
			h[( size_t ) ROUTE_OF( c0 + j ) * I + tile * 32 + ( o & 31 )] = __float2half( act * up );
		}
		__syncthreads();
	}
}

// Down projection of one expert's rows for one 32-column tile into partial[route][col]; the last block to finish a tile sums every row's routes
// in order, weighted. RG groups of 8 rows a pass, as the gate / up kernel
template <int WARPS, bool GROUPED, int RG = 1, bool SH = false>
__global__ __launch_bounds__( WARPS * 32 )
void nvfp4_moe_down( NVFP4ExpertTable t, const half* __restrict__ h, const int* __restrict__ disp, const int* __restrict__ route_idx,
	const half* __restrict__ route_w, int rows, int topk, float* __restrict__ partial, int* __restrict__ counters, half* __restrict__ out ) {
	static_assert( GROUPED || RG == 1, "one row: one group" );
	// Grouped: block row y is the y-th active expert; with no local route block 0 of each tile still writes the zero output.
	// Ungrouped (one row): block row y is route y, every route's block takes part in the tile's completion count. The shared expert routed
	// here (t.sh_gate, its slots filled by the gate / up pass; SH): grouped, block row 0 (the owner's rows, else none), the routed experts from 1
	constexpr bool sh = SH;
	const int E = t.num_local - ( sh ? 1 : 0 );   // the dispatch's experts
	int nact, e, cnt;
	const int* list;
	bool sh_blk = false;
	if ( GROUPED ) {
		nact = max( disp[0], 1 ) + ( sh ? 1 : 0 );
		if ( ( int ) blockIdx.y >= nact ) return;
		if ( sh && blockIdx.y == 0 ) {
			sh_blk = true;
			e = E;
			cnt = route_idx[topk - 1] >= 0 ? rows : 0;
			list = route_idx;   // unused
		}
		else {
			const int y = ( int ) blockIdx.y - ( sh ? 1 : 0 );
			e = disp[0] > 0 ? disp[DISP_HDR + E + y] : 0;
			cnt = disp[0] > 0 ? disp[DISP_HDR + e] : 0;
			list = disp + DISP_HDR + 2 * E + e * ROWS_CAP;
		}
	}
	else if ( sh && blockIdx.y == ( unsigned ) topk - 1 ) {
		// the shared expert's slot (by position: its id would read as the next rank's first expert)
		nact = topk;
		e = E;
		cnt = route_idx[topk - 1] >= 0 ? 1 : 0;
		list = route_idx;   // unused
	}
	else {
		nact = topk;
		e = route_idx[blockIdx.y] - t.min_expert;
		cnt = ( unsigned ) e < ( unsigned ) E ? 1 : 0;
		list = route_idx;   // unused
	}
	const int H = t.hidden, K = t.inter;
	const int tile = blockIdx.x;
	extern __shared__ __align__( 16 ) unsigned char smem[];   // the chunk's input rows [8 RG][K] halves, then the per-warp partial sums
	half* sx = reinterpret_cast<half*>( smem );
	float* cs = reinterpret_cast<float*>( smem );   // [warp][group][rows * 32]
	constexpr int CS = GROUPED ? 8 * 32 : 32;
	__shared__ int last;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int G = K >> 4, Gq = G / WARPS, g0 = warp * Gq;
	const int r = nvfp4_x_row( lane );
	const size_t off = ( size_t ) tile * G * 32 + lane;
	const uint2* dc = reinterpret_cast<const uint2*>( t.down_c[e] ) + off;
	const uint8_t* ds = t.down_s[e] + off;
	const half2 gm = __float2half2_rn( t.down_g[e] * 16384.f );

	const int CH = nvfp4_moe_chunk_rows( K ) * RG;
	for ( int c0 = 0; c0 < cnt; c0 += CH ) {
		const int m = min( CH, cnt - c0 );
		if ( RG > 1 ) {
			for ( int i = threadIdx.x; i < m * ( K / 8 ); i += WARPS * 32 ) {
				const int j = i / ( K / 8 ), c = i % ( K / 8 );
				*reinterpret_cast<uint4*>( sx + ( size_t ) j * K + c * 8 ) = *( reinterpret_cast<const uint4*>( h + ( size_t ) ROUTE_OF( c0 + j ) * K ) + c );
			}
			__syncthreads();
		}
		const half* hr[RG];
		#pragma unroll
		for ( int q = 0; q < RG; q++ )
			hr[q] = 8 * q + r < m ? ( RG > 1 ? sx + ( size_t ) ( 8 * q + r ) * K : h + ( size_t ) ROUTE_OF( c0 + 8 * q + r ) * K ) : nullptr;
		float c[RG][8];
		#pragma unroll
		for ( int q = 0; q < RG; q++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) c[q][i] = 0.f;
		}
#if NVFP4_MMA_SM80
		#pragma unroll
		for ( int g = g0; g < g0 + Gq; g++ ) {
			unsigned aw[2][4], bx[RG][2];
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) nvfp4_xfrag( hr[q] != nullptr ? hr[q] + g * 16 : nullptr, bx[q] );
			nvfp4_wfrag<true>( dc + ( size_t ) g * 32, ds + ( size_t ) g * 32, gm, aw );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) nvfp4_step( c[q], aw, bx[q] );
		}
#else
		#pragma unroll
		for ( int g = g0; g < g0 + Gq; g++ ) {
			const uint2 qd = __ldcs( dc + ( size_t ) g * 32 );
			const half2 sc = __hmul2( fp8e4m3_to_half2( __ldcs( ds + ( size_t ) g * 32 ) ), gm );
			half2 b[8];
			dequant8_tm( qd.x, sc, b + 0 );
			dequant8_tm( qd.y, sc, b + 4 );
			const unsigned* B = reinterpret_cast<const unsigned*>( b );
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				if ( q > 0 && 8 * q >= m ) break;   // a group without rows (uniform over the block)
				uint4 a01 = make_uint4( 0, 0, 0, 0 ), a23 = make_uint4( 0, 0, 0, 0 );
				if ( hr[q] != nullptr ) {
					a01 = RG > 1 ? *reinterpret_cast<const uint4*>( hr[q] + g * 16 ) : __ldg( reinterpret_cast<const uint4*>( hr[q] + g * 16 ) );
					a23 = RG > 1 ? *reinterpret_cast<const uint4*>( hr[q] + g * 16 + 8 ) : __ldg( reinterpret_cast<const uint4*>( hr[q] + g * 16 + 8 ) );
				}
				const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01 );
				const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23 );
				MMA_8N8K4( c[q], A0[0], A0[1], B[0], B[1] );
				MMA_8N8K4( c[q], A0[2], A0[3], B[2], B[3] );
				MMA_8N8K4( c[q], A1[0], A1[1], B[4], B[5] );
				MMA_8N8K4( c[q], A1[2], A1[3], B[6], B[7] );
			}
		}
#endif
		if ( RG > 1 ) __syncthreads();   // every warp is done reading the staged rows, which cs overlays
		if ( GROUPED ) {
			#pragma unroll
			for ( int q = 0; q < RG; q++ ) {
				#pragma unroll
				for ( int i = 0; i < 8; i++ ) cs[( warp * RG + q ) * CS + acc_row( i, lane ) * 32 + acc_col( i, lane )] = c[q][i];
			}
		}
#if NVFP4_MMA_SM80
		else if ( ( lane & 3 ) == 0 ) {   // row 0 only: registers 0, 2, 4, 6
			#pragma unroll
			for ( int i = 0; i < 8; i += 2 ) cs[warp * CS + acc_col( i, lane )] = c[0][i];
		}
#else
		else if ( ( lane & 17 ) == 0 ) {   // row 0 only
			#pragma unroll
			for ( int i = 0; i < 8; i += ( i & 1 ) ? 3 : 1 ) cs[warp * CS + acc_col( i, lane )] = c[0][i];
		}
#endif
		__syncthreads();
		for ( int o = threadIdx.x; o < m * 32; o += WARPS * 32 ) {
			const int j = o >> 5, q = j >> 3, cc = ( j & 7 ) * 32 + ( o & 31 );
			float v = 0.f;
			#pragma unroll
			for ( int w = 0; w < WARPS; w++ ) v += cs[( w * RG + q ) * CS + cc];
			partial[( size_t ) ROUTE_OF( c0 + j ) * H + tile * 32 + ( o & 31 )] = __half2float( __float2half( v ) );
		}
		__syncthreads();
	}
	// Last block of the tile reduces over routes (fixed order)
	__threadfence();
	__syncthreads();
	if ( threadIdx.x == 0 ) last = atomicAdd( counters + tile, 1 ) == nact - 1;
	__syncthreads();
	if ( last ) {
		__threadfence();
		for ( int o = threadIdx.x; o < rows * 32; o += blockDim.x ) {
			const int row = o >> 5, col = o & 31;
			float acc = 0.f;
			for ( int k = 0; k < topk; k++ ) {
				const int rt = row * topk + k;
				// the shared expert's slot (the last, with t.sh_gate) by position, a routed one by its expert's range
				const bool loc = sh && k == topk - 1 ? route_idx[rt] >= 0 : ( unsigned ) ( route_idx[rt] - t.min_expert ) < ( unsigned ) E;
				if ( loc ) acc += __half2float( route_w[rt] ) * __ldcg( partial + ( size_t ) rt * H + tile * 32 + col );
			}
			out[( size_t ) row * H + tile * 32 + col] = __float2half( acc );
		}
		if ( threadIdx.x == 0 ) counters[tile] = 0;
	}
}

#if !defined(USE_ROCM)
// ---- Tiled prefill path (prefill windows: tens of rows an expert) --------------------------------------------------------------------------
// The routes are sorted by local expert into tiles of up to 64 (nvfp4_moe_tile_sort). A gate / up block multiplies one tile by 128 columns of both
// matrices: 8 warps, 2 row halves x 4 column tiles of 32, every warp over all of K, so an expert's weight fragment is decoded once per 32 of its rows
// (once per 8 or 16 in the row kernels) and gate and up meet in the same lane for the epilogue. A down block multiplies a tile by 128 columns of
// the down matrix into partial[route][col] (FP16, as the row kernels round it), and nvfp4_moe_finalize sums each row's routes in route order.
// The tile's input rows are staged in K slices of TL_KS halves, padded by 8 so the four rows a quarter-warp reads for an A fragment sit in
// different banks. A route's sums do not depend on its tile or position, so the results do not depend on the chunking; they are not
// bit-identical with forward_rows (whose warps split K).
#define TL_ROWS 64
#define TL_KS 128
#define TL_LD ( TL_KS + 8 )

__global__ __launch_bounds__( 1024 )
void nvfp4_moe_tile_sort( const int* __restrict__ route_idx, int n_routes, int min_expert, int num_local, uint32_t* __restrict__ heat,
	int* __restrict__ sorted, int4* __restrict__ tiles, int* __restrict__ hdr ) {
	__shared__ int cnt[MOE_MAX_EXPERTS], base[MOE_MAX_EXPERTS], tb[MOE_MAX_EXPERTS];
	for ( int e = threadIdx.x; e < num_local; e += blockDim.x ) cnt[e] = 0;
	__syncthreads();
	for ( int r = threadIdx.x; r < n_routes; r += blockDim.x ) {
		const int e = route_idx[r] - min_expert;
		if ( ( unsigned ) e < ( unsigned ) num_local ) atomicAdd( &cnt[e], 1 );
	}
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		int b = 0, nt = 0;
		for ( int e = 0; e < num_local; ++e ) {
			base[e] = b;
			tb[e] = nt;
			b += cnt[e];
			nt += ( cnt[e] + TL_ROWS - 1 ) / TL_ROWS;
		}
		hdr[0] = nt;
	}
	__syncthreads();
	for ( int e = threadIdx.x; e < num_local; e += blockDim.x ) {
		const int c = cnt[e];
		for ( int i = 0; i * TL_ROWS < c; ++i ) tiles[tb[e] + i] = make_int4( e, base[e] + i * TL_ROWS, min( TL_ROWS, c - i * TL_ROWS ), 0 );
		if ( heat != nullptr && c > 0 ) atomicAdd( heat + e, ( uint32_t ) c );
		cnt[e] = 0;   // the fill position below
	}
	__syncthreads();
	for ( int r = threadIdx.x; r < n_routes; r += blockDim.x ) {
		const int e = route_idx[r] - min_expert;
		if ( ( unsigned ) e < ( unsigned ) num_local ) sorted[base[e] + atomicAdd( &cnt[e], 1 )] = r;
	}
}

// Stages K slice s of the tile's rows (src row of tile row j: rows_of[j] * row_stride, or zeros past the tile): 64 rows x 16 uint4, 4 a thread
DEV_INLINE void tl_stage( half* sa, const half* __restrict__ src, const int* rows_of, size_t row_stride, int s ) {
	#pragma unroll
	for ( int j = 0; j < 4; ++j ) {
		const int idx = threadIdx.x + j * 256, row = idx >> 4, c = idx & 15;
		const int sr = rows_of[row];
		uint4 v = make_uint4( 0, 0, 0, 0 );
		if ( sr >= 0 ) v = __ldg( reinterpret_cast<const uint4*>( src + ( size_t ) sr * row_stride + s * TL_KS ) + c );
		*reinterpret_cast<uint4*>( sa + row * TL_LD + c * 8 ) = v;
	}
}

__global__ __launch_bounds__( 256, 2 )
void nvfp4_moe_gate_up_tiled( NVFP4ExpertTable t, const half* __restrict__ x, const int* __restrict__ sorted, const int4* __restrict__ tiles,
	const int* __restrict__ hdr, int topk, float act_limit, half* __restrict__ h ) {
#if !NVFP4_MMA_SM80
	if ( ( int ) blockIdx.y >= hdr[0] ) return;
	const int4 tl = tiles[blockIdx.y];
	const int e = tl.x, start = tl.y, n = tl.z;
	__shared__ __align__( 16 ) half sa[TL_ROWS * TL_LD];
	__shared__ int srow[TL_ROWS];
	const int K = t.hidden, I = t.inter, G = K >> 4;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rh = warp & 1;
	const int ct = blockIdx.x * 4 + ( warp >> 1 );   // this warp's 32-column tile
	if ( threadIdx.x < TL_ROWS ) srow[threadIdx.x] = ( int ) threadIdx.x < n ? sorted[start + threadIdx.x] / topk : -1;
	const int r = nvfp4_x_row( lane );
	const int nq = min( 4, max( 0, ( n - rh * 32 + 7 ) >> 3 ) );   // groups of 8 rows this warp has rows in (uniform over the warp)
	const size_t off = ( size_t ) ct * G * 32 + lane;
	const uint2* gc = reinterpret_cast<const uint2*>( t.gate_c[e] ) + off;
	const uint2* uc = reinterpret_cast<const uint2*>( t.up_c[e] ) + off;
	const uint8_t* gs = t.gate_s[e] + off;
	const uint8_t* us = t.up_s[e] + off;
	const half2 gmg = __float2half2_rn( t.gate_g[e] * 16384.f ), gmu = __float2half2_rn( t.up_g[e] * 16384.f );
	float cg[4][8], cu[4][8];
	#pragma unroll
	for ( int q = 0; q < 4; q++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) { cg[q][i] = 0.f; cu[q][i] = 0.f; }
	}
	__syncthreads();
	// the next k16 step's codes and scales are loaded one step ahead
	uint2 ng = make_uint2( 0, 0 ), nu = make_uint2( 0, 0 );
	uint8_t nsg = 0, nsu = 0;
	if ( nq > 0 ) {
		ng = __ldcs( gc );
		nu = __ldcs( uc );
		nsg = __ldcs( gs );
		nsu = __ldcs( us );
	}
	for ( int s = 0; s < K / TL_KS; ++s ) {
		tl_stage( sa, x, srow, K, s );
		__syncthreads();
		if ( nq > 0 ) {
			#pragma unroll 2
			for ( int gg = 0; gg < TL_KS / 16; ++gg ) {
				const int g = s * ( TL_KS / 16 ) + gg;
				const uint2 qg = ng, qu = nu;
				const half2 scg = __hmul2( fp8e4m3_to_half2( nsg ), gmg );
				const half2 scu = __hmul2( fp8e4m3_to_half2( nsu ), gmu );
				if ( g + 1 < G ) {
					ng = __ldcs( gc + ( size_t ) ( g + 1 ) * 32 );
					nu = __ldcs( uc + ( size_t ) ( g + 1 ) * 32 );
					nsg = __ldcs( gs + ( size_t ) ( g + 1 ) * 32 );
					nsu = __ldcs( us + ( size_t ) ( g + 1 ) * 32 );
				}
				half2 bg[8], bu[8];
				dequant8_tm( qg.x, scg, bg + 0 );
				dequant8_tm( qg.y, scg, bg + 4 );
				dequant8_tm( qu.x, scu, bu + 0 );
				dequant8_tm( qu.y, scu, bu + 4 );
				const unsigned* BG = reinterpret_cast<const unsigned*>( bg );
				const unsigned* BU = reinterpret_cast<const unsigned*>( bu );
				#pragma unroll
				for ( int q = 0; q < 4; q++ ) {
					if ( q >= nq ) break;
					const half* ar = sa + ( rh * 32 + q * 8 + r ) * TL_LD + gg * 16;
					const uint4 a01 = *reinterpret_cast<const uint4*>( ar ), a23 = *reinterpret_cast<const uint4*>( ar + 8 );
					const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01 );
					const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23 );
					MMA_8N8K4( cg[q], A0[0], A0[1], BG[0], BG[1] );
					MMA_8N8K4( cg[q], A0[2], A0[3], BG[2], BG[3] );
					MMA_8N8K4( cg[q], A1[0], A1[1], BG[4], BG[5] );
					MMA_8N8K4( cg[q], A1[2], A1[3], BG[6], BG[7] );
					MMA_8N8K4( cu[q], A0[0], A0[1], BU[0], BU[1] );
					MMA_8N8K4( cu[q], A0[2], A0[3], BU[2], BU[3] );
					MMA_8N8K4( cu[q], A1[0], A1[1], BU[4], BU[5] );
					MMA_8N8K4( cu[q], A1[2], A1[3], BU[6], BU[7] );
				}
			}
		}
		__syncthreads();
	}
	// silu(gate) * up as the row kernels: both sums rounded to FP16 first
	#pragma unroll
	for ( int q = 0; q < 4; q++ ) {
		if ( q >= nq ) break;
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) {
			const int row = rh * 32 + q * 8 + acc_row( i, lane );
			if ( row >= n ) continue;
			const float gh = __half2float( __float2half( cg[q][i] ) ), uh = __half2float( __float2half( cu[q][i] ) );
			float act = engine::math::silu( gh ), up = uh;
			if ( act_limit > 0.0f ) { up = fminf( fmaxf( up, -act_limit ), act_limit ); act = fminf( act, act_limit ); }
			h[( size_t ) sorted[start + row] * I + ct * 32 + acc_col( i, lane )] = __float2half( act * up );
		}
	}
#endif
}

// CT column tiles of 32 a warp (a block 128 * CT columns): each A fragment loaded from shared memory feeds CT tiles' MMAs
template <int CT>
__global__ __launch_bounds__( 256, 2 )
void nvfp4_moe_down_tiled( NVFP4ExpertTable t, const half* __restrict__ h, const int* __restrict__ sorted, const int4* __restrict__ tiles,
	const int* __restrict__ hdr, half* __restrict__ partial ) {
#if !NVFP4_MMA_SM80
	if ( ( int ) blockIdx.y >= hdr[0] ) return;
	const int4 tl = tiles[blockIdx.y];
	const int e = tl.x, start = tl.y, n = tl.z;
	__shared__ __align__( 16 ) half sa[TL_ROWS * TL_LD];
	__shared__ int srow[TL_ROWS];
	const int K = t.inter, H = t.hidden, G = K >> 4;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, rh = warp & 1;
	const int ct0 = ( blockIdx.x * 4 + ( warp >> 1 ) ) * CT;   // this warp's first 32-column tile
	if ( threadIdx.x < TL_ROWS ) srow[threadIdx.x] = ( int ) threadIdx.x < n ? sorted[start + threadIdx.x] : -1;
	const int r = nvfp4_x_row( lane );
	const int nq = min( 4, max( 0, ( n - rh * 32 + 7 ) >> 3 ) );
	const uint2* dc[CT];
	const uint8_t* ds[CT];
	#pragma unroll
	for ( int j = 0; j < CT; ++j ) {
		const size_t off = ( size_t ) ( ct0 + j ) * G * 32 + lane;
		dc[j] = reinterpret_cast<const uint2*>( t.down_c[e] ) + off;
		ds[j] = t.down_s[e] + off;
	}
	const half2 gm = __float2half2_rn( t.down_g[e] * 16384.f );
	float c[CT][4][8];
	#pragma unroll
	for ( int j = 0; j < CT; j++ ) {
		#pragma unroll
		for ( int q = 0; q < 4; q++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) c[j][q][i] = 0.f;
		}
	}
	__syncthreads();
	// the next k16 step's codes and scales are loaded one step ahead
	uint2 nd[CT];
	uint8_t nsd[CT];
	#pragma unroll
	for ( int j = 0; j < CT; ++j ) {
		nd[j] = nq > 0 ? __ldcs( dc[j] ) : make_uint2( 0, 0 );
		nsd[j] = nq > 0 ? __ldcs( ds[j] ) : 0;
	}
	for ( int s = 0; s < K / TL_KS; ++s ) {
		tl_stage( sa, h, srow, K, s );
		__syncthreads();
		if ( nq > 0 ) {
			#pragma unroll 2
			for ( int gg = 0; gg < TL_KS / 16; ++gg ) {
				const int g = s * ( TL_KS / 16 ) + gg;
				half2 b[CT][8];
				#pragma unroll
				for ( int j = 0; j < CT; ++j ) {
					const uint2 qd = nd[j];
					const half2 sc = __hmul2( fp8e4m3_to_half2( nsd[j] ), gm );
					if ( g + 1 < G ) {
						nd[j] = __ldcs( dc[j] + ( size_t ) ( g + 1 ) * 32 );
						nsd[j] = __ldcs( ds[j] + ( size_t ) ( g + 1 ) * 32 );
					}
					dequant8_tm( qd.x, sc, b[j] + 0 );
					dequant8_tm( qd.y, sc, b[j] + 4 );
				}
				#pragma unroll
				for ( int q = 0; q < 4; q++ ) {
					if ( q >= nq ) break;
					const half* ar = sa + ( rh * 32 + q * 8 + r ) * TL_LD + gg * 16;
					const uint4 a01 = *reinterpret_cast<const uint4*>( ar ), a23 = *reinterpret_cast<const uint4*>( ar + 8 );
					const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01 );
					const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23 );
					#pragma unroll
					for ( int j = 0; j < CT; ++j ) {
						const unsigned* B = reinterpret_cast<const unsigned*>( b[j] );
						MMA_8N8K4( c[j][q], A0[0], A0[1], B[0], B[1] );
						MMA_8N8K4( c[j][q], A0[2], A0[3], B[2], B[3] );
						MMA_8N8K4( c[j][q], A1[0], A1[1], B[4], B[5] );
						MMA_8N8K4( c[j][q], A1[2], A1[3], B[6], B[7] );
					}
				}
			}
		}
		__syncthreads();
	}
	#pragma unroll
	for ( int q = 0; q < 4; q++ ) {
		if ( q >= nq ) break;
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) {
			const int row = rh * 32 + q * 8 + acc_row( i, lane );
			if ( row >= n ) continue;
			half* dst = partial + ( size_t ) sorted[start + row] * H + acc_col( i, lane );
			#pragma unroll
			for ( int j = 0; j < CT; ++j ) dst[( ct0 + j ) * 32] = __float2half( c[j][q][i] );
		}
	}
#endif
}

// out[row] = sum over the row's local routes, in route order, of w * partial[route] (the row kernels' completion sum)
__global__ __launch_bounds__( 256 )
void nvfp4_moe_finalize( const half* __restrict__ partial, const int* __restrict__ route_idx, const half* __restrict__ route_w, int min_expert, int num_local,
	int topk, int H, half* __restrict__ out ) {
	const int row = blockIdx.x;
	for ( int c = threadIdx.x * 2; c < H; c += blockDim.x * 2 ) {
		float a0 = 0.f, a1 = 0.f;
		for ( int k = 0; k < topk; k++ ) {
			const int rt = row * topk + k;
			if ( ( unsigned ) ( route_idx[rt] - min_expert ) >= ( unsigned ) num_local ) continue;
			const float w = __half2float( route_w[rt] );
			const float2 p = __half22float2( *reinterpret_cast<const half2*>( partial + ( size_t ) rt * H + c ) );
			a0 += w * p.x;
			a1 += w * p.y;
		}
		*reinterpret_cast<half2*>( out + ( size_t ) row * H + c ) = __floats2half2_rn( a0, a1 );
	}
}
#endif

namespace engine::modules {

void NVFP4MoE::forward_rows( const NVFP4ExpertTable& t, const half* x, const int* route_idx, const half* route_w, int rows, int topk,
	half* h, float* partial, int* disp, int* counters, uint32_t* heat, float act_limit, half* out, backend::stream_t stream, bool disp_ready ) {
	ENGINE_ASSERT( t.hidden % 64 == 0 && t.inter % 64 == 0 && t.inter % 32 == 0 && t.hidden % 32 == 0, "NVFP4 MoE: dims" );
	ENGINE_ASSERT( ( t.hidden / 16 ) % 16 == 0 && ( t.inter / 16 ) % 8 == 0 && rows <= ROWS_CAP && t.num_local <= MOE_MAX_EXPERTS, "NVFP4 MoE: group counts / rows" );
	// Up to 8 staged rows of K halves: 64 KB at GLM's K = 4096, above the 48 KB default
	static bool opted[ENGINE_NUM_GPUS] = {};
	int device = 0;
	CUDA_CHECK( cudaGetDevice( &device ) );
	if ( !opted[device] ) {
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_gate_up<16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 ) );
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_gate_up<16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 ) );
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_gate_up<16, true, 1, 16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 ) );
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_gate_up<16, false, 1, 16, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 ) );
#if !defined(USE_ROCM)
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_gate_up<16, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 ) );
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_down<8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536 ) );
#endif
#if defined(USE_ROCM)
		// RDNA grants a workgroup 64 KB in all, static included (the down kernel keeps a flag): the Flash-Next shapes stage well under that
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_down<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536 - 64 ) );
#else
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_down<8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536 ) );
#endif
		opted[device] = true;
	}
	const bool sh = t.sh_gate != nullptr;   // the shared expert routed here: the SH instantiations (decode rows)
	ENGINE_ASSERT( !sh || ( rows <= 16 && disp_ready == ( rows > 1 ) ), "NVFP4 MoE: the shared expert's route needs decode rows and, from 2 rows, the router's dispatch" );
	if ( rows == 1 ) {
		( sh ? nvfp4_moe_gate_up<16, false, 1, 16, true> : nvfp4_moe_gate_up<16, false> )<<<dim3( t.inter / 32, topk ), 512, MAX( t.hidden * 2, 16 * 2 * 32 * 4 ), stream>>>(
			t, x, disp, route_idx, heat, topk, act_limit, h, rows );
		( sh ? nvfp4_moe_down<8, false, 1, true> : nvfp4_moe_down<8, false> )<<<dim3( t.hidden / 32, topk ), 256, MAX( t.inter * 2, 8 * 32 * 4 ), stream>>>(
			t, h, disp, route_idx, route_w, rows, topk, partial, counters, out );
		return;
	}
	// the shared expert routed here (t.sh_gate): one block row more (MIN( num_local, rows * topk ) covers it: its rows are one route a row)
	const int active_max = MIN( t.num_local, rows * topk );
	if ( !disp_ready ) nvfp4_moe_dispatch<<<1, 1024, 0, stream>>>( route_idx, rows * topk, t.min_expert, t.num_local, heat, disp );
	// Prefill chunks: gate / up 16 rows a pass from 256 rows (~10 routes an expert at Flash-Next's 512-row chunks), down from 512 (bench_nvfp4_moe:
	// 512 rows 1349 -> 1024 us a layer; fewer rows, or 32 rows a pass for down, measured level or slower). The 16 staged rows of gate / up need
	// hidden <= 3072 within the 96 KB of shared memory, down's inter <= 2048 within 64 KB beside its flag
	const dim3 gu_grid( t.inter / 32, active_max ), dn_grid( t.hidden / 32, active_max );
	const int gu_rows = nvfp4_moe_chunk_rows( t.hidden ), dn_rows = nvfp4_moe_chunk_rows( t.inter );
#if defined(USE_ROCM)
	const bool gu_two = false, dn_two = false;
#else
	const bool gu_two = rows >= 256 && gu_rows == 8 && 16 * t.hidden * 2 <= 98304, dn_two = rows >= 512 && dn_rows == 8 && 16 * t.inter * 2 <= 65536;
#endif
	if ( gu_two )
		nvfp4_moe_gate_up<16, true, 2><<<gu_grid, 512, MAX( MIN( rows, 16 ) * t.hidden * 2, 16 * 2 * 2 * 8 * 32 * 4 ), stream>>>( t, x, disp, route_idx, nullptr, topk, act_limit, h, rows );
	else
		( sh ? nvfp4_moe_gate_up<16, true, 1, 16, true> : nvfp4_moe_gate_up<16, true> )<<<gu_grid, 512, MAX( MIN( rows, gu_rows ) * t.hidden * 2, 16 * 2 * 8 * 32 * 4 ), stream>>>(
			t, x, disp, route_idx, nullptr, topk, act_limit, h, rows );
	if ( dn_two )
		nvfp4_moe_down<8, true, 2><<<dn_grid, 256, MAX( MIN( rows, 16 ) * t.inter * 2, 8 * 2 * 8 * 32 * 4 ), stream>>>( t, h, disp, route_idx, route_w, rows, topk, partial, counters, out );
	else
		( sh ? nvfp4_moe_down<8, true, 1, true> : nvfp4_moe_down<8, true> )<<<dn_grid, 256, MAX( MIN( rows, dn_rows ) * t.inter * 2, 8 * 8 * 32 * 4 ), stream>>>( t, h, disp,
			route_idx, route_w, rows, topk, partial, counters, out );
}

// ---- Expert slices (decode rows) ---------------------------------------------------------------------------------------------------------
// Every rank holds a 128-wide slice of every expert's intermediate width (gate / up: 128 output columns, down: 128 K rows), so every rank runs
// every route at a quarter of the bytes and the ranks finish together. A slice block reads little (72 KB for gate / up, 2.3 KB a route and
// tile for down), so these kernels are bound by the loads they keep in flight, and (run once a layer between other kernels) by their code
// fetched cold. All of them use the m8n8k4 fragment layout (mma884, every target).
//
// Gate / up, rows from 2 (one row runs nvfp4_moe_gate_up's 16-warp form): a block an (active expert, 32-column tile); warp w the K slices 2 w
// and 2 w + 1 (8 groups each) of both matrices in one chain with its weight loads two groups ahead, three blocks a multiprocessor. The 16
// slices are summed in slice order as nvfp4_moe_gate_up<16, ...> sums them, so a row's bits match the one-row form and do not depend on the
// other rows. Rows past the expert's count read the first row's input (their results are dropped), so no lane branches on its row. Block row
// y is the y-th active expert of the dispatch; with the shared expert routed here (SH) block row 0 is the shared expert, which every rank
// holds a slice of (its tile 0 blocks write the rows' slots)
constexpr int SG_GW = 16;   // K groups a warp: hidden 2048 over 8 warps, two slices of 8
template <bool SH>
__global__ __launch_bounds__( 256, 3 )
void nvfp4_moe_gate_up_slices( NVFP4ExpertTable t, const half* __restrict__ x, const int* __restrict__ disp, const int* __restrict__ route_idx,
	int topk, float act_limit, half* __restrict__ h, int rows ) {
	__shared__ __align__( 16 ) float cs[16][2][8 * 32];   // [slice][gate / up][row * 32 + col]
	const int E = t.num_local - ( SH ? 1 : 0 );           // the dispatch's experts
	int e, cnt;
	const int* list = route_idx;
	const bool sh_blk = SH && blockIdx.y == 0;
	if ( sh_blk ) {
		if ( blockIdx.x == 0 ) nvfp4_shared_slot( t, x, rows, topk, true );
		e = E;
		cnt = rows;
	}
	else {
		const int y = static_cast<int>( blockIdx.y ) - ( SH ? 1 : 0 );
		if ( y >= disp[0] ) return;
		e = disp[DISP_HDR + E + y];
		cnt = disp[DISP_HDR + e];
		list = disp + DISP_HDR + 2 * E + e * ROWS_CAP;
	}
	#define SG_ROUTE( j ) ( sh_blk ? ( j ) * topk + topk - 1 : list[j] )
	const int K = t.hidden, I = t.inter, G = K >> 4;
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tile = blockIdx.x;
	const int r = ( lane & 3 ) + ( ( lane & 16 ) ? 4 : 0 );   // the lane's A row (m8n8k4)
	const size_t off = ( static_cast<size_t>( tile ) * G + warp * SG_GW ) * 32 + lane;
	const uint2* gc = reinterpret_cast<const uint2*>( t.gate_c[e] ) + off;
	const uint2* uc = reinterpret_cast<const uint2*>( t.up_c[e] ) + off;
	const uint8_t* gs = t.gate_s[e] + off;
	const uint8_t* us = t.up_s[e] + off;
	const half2 gmg = __float2half2_rn( t.gate_g[e] * 16384.f );
	const half2 gmu = __float2half2_rn( t.up_g[e] * 16384.f );
	for ( int c0 = 0; c0 < cnt; c0 += 8 ) {
		const int m = min( 8, cnt - c0 );
		const uint4* xr = reinterpret_cast<const uint4*>( x + static_cast<size_t>( SG_ROUTE( c0 + ( r < m ? r : 0 ) ) / topk ) * K + warp * SG_GW * 16 );
		uint2 pg[2], pu[2];
		uint8_t psg[2], psu[2];
		#pragma unroll
		for ( int j = 0; j < 2; ++j ) {
			pg[j] = __ldcs( gc + j * 32 );
			pu[j] = __ldcs( uc + j * 32 );
			psg[j] = __ldcs( gs + j * 32 );
			psu[j] = __ldcs( us + j * 32 );
		}
		uint4 xa = __ldg( xr ), xb = __ldg( xr + 1 );
		#pragma unroll 1
		for ( int sl = 0; sl < 2; ++sl ) {
			float cg[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f }, cu[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
			// two groups an iteration (rolled: the chain unrolled was 2760 instructions), the loads two groups ahead across the slices
			#pragma unroll 1
			for ( int g2 = sl * ( SG_GW / 2 ); g2 < ( sl + 1 ) * ( SG_GW / 2 ); g2 += 2 ) {
				#pragma unroll
				for ( int j = 0; j < 2; ++j ) {
					const int g = g2 + j;
					const uint2 qg = pg[j], qu = pu[j];
					const uint8_t sgc = psg[j], suc = psu[j];
					if ( g + 2 < SG_GW ) {
						pg[j] = __ldcs( gc + ( g + 2 ) * 32 );
						pu[j] = __ldcs( uc + ( g + 2 ) * 32 );
						psg[j] = __ldcs( gs + ( g + 2 ) * 32 );
						psu[j] = __ldcs( us + ( g + 2 ) * 32 );
					}
					const uint4 a01 = xa, a23 = xb;
					if ( g + 1 < SG_GW ) {
						xa = __ldg( xr + 2 * ( g + 1 ) );
						xb = __ldg( xr + 2 * ( g + 1 ) + 1 );
					}
					const half2 scg = __hmul2( fp8e4m3_to_half2( sgc ), gmg ), scu = __hmul2( fp8e4m3_to_half2( suc ), gmu );
					half2 b[8];
					const unsigned* B = reinterpret_cast<const unsigned*>( b );
					dequant8_tm( qg.x, scg, b + 0 );
					dequant8_tm( qg.y, scg, b + 4 );
					mma884( cg, a01.x, a01.y, B[0], B[1] );
					mma884( cg, a01.z, a01.w, B[2], B[3] );
					mma884( cg, a23.x, a23.y, B[4], B[5] );
					mma884( cg, a23.z, a23.w, B[6], B[7] );
					dequant8_tm( qu.x, scu, b + 0 );
					dequant8_tm( qu.y, scu, b + 4 );
					mma884( cu, a01.x, a01.y, B[0], B[1] );
					mma884( cu, a01.z, a01.w, B[2], B[3] );
					mma884( cu, a23.x, a23.y, B[4], B[5] );
					mma884( cu, a23.z, a23.w, B[6], B[7] );
				}
			}
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) {
				const int o = nvfp4_acc_row_sm70( i, lane ) * 32 + nvfp4_acc_col_sm70( i, lane );
				cs[2 * warp + sl][0][o] = cg[i];
				cs[2 * warp + sl][1][o] = cu[i];
			}
		}
		__syncthreads();
		for ( int o = threadIdx.x; o < m * 32; o += 256 ) {
			float g = 0.f, u = 0.f;
			#pragma unroll
			for ( int w = 0; w < 16; w++ ) { g += cs[w][0][o]; u += cs[w][1][o]; }
			const float gh = __half2float( __float2half( g ) ), uh = __half2float( __float2half( u ) );
			float act = engine::math::silu( gh ), up = uh;
			if ( act_limit > 0.0f ) { up = fminf( fmaxf( up, -act_limit ), act_limit ); act = fminf( act, act_limit ); }
			h[static_cast<size_t>( SG_ROUTE( c0 + ( o >> 5 ) ) ) * I + tile * 32 + ( o & 31 )] = __float2half( act * up );
		}
		__syncthreads();
	}
	#undef SG_ROUTE
}

// Down: a block a 32-column output tile and a part of every row's routes (parts 1 or 2: route slots [0, KH) or [KH, W), KH = ceil( W / 2 )).
// The part's h rows and expert pointers are staged in shared memory once; a warp takes a route at a time with its 8 groups' loads issued
// before the first MMA (the route in row 0). A route's 32 outputs are rounded to FP16 (as nvfp4_moe_down rounds a route's partial) into
// shared memory. A row's sum is the two halves' sums in route order, added (two parts: each half's in FP32 partial, added by the tile's last
// part), so the bits do not depend on the part count: this rank's share of the down sums, which meet in the all-reduce
constexpr int DS_GROUPS = 8;
__global__ __launch_bounds__( 512 )
void nvfp4_moe_down_slices( NVFP4ExpertTable t, const half* __restrict__ h, const int* __restrict__ route_idx, const half* __restrict__ route_w,
	int rows, int W, float* __restrict__ partial, int* __restrict__ counters, half* __restrict__ out ) {
	extern __shared__ __align__( 16 ) unsigned char smem[];
	constexpr int K = DS_GROUPS * 16;
	__shared__ int s_last;
	const int H = t.hidden, parts = gridDim.y, p = blockIdx.y, KH = ( W + 1 ) >> 1;
	const int k0 = parts == 1 ? 0 : p * KH, kn = parts == 1 ? W : ( p == 0 ? KH : W - KH ), R = rows * kn;
	half* s_h = reinterpret_cast<half*>( smem );                                                     // [R][K]
	float* s_y = reinterpret_cast<float*>( s_h + static_cast<size_t>( R ) * K );                      // [R][32]
	const uint2** s_dc = reinterpret_cast<const uint2**>( s_y + static_cast<size_t>( R ) * 32 );   // [R]: the route's tile codes (null: no expert here)
	const uint8_t** s_ds = reinterpret_cast<const uint8_t**>( s_dc + R );
	half2* s_gm = reinterpret_cast<half2*>( s_ds + R );
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
	const size_t off = static_cast<size_t>( blockIdx.x ) * DS_GROUPS * 32;
	for ( int i = tid; i < R; i += blockDim.x ) {
		const int rt = ( i / kn ) * W + k0 + i % kn;
		const int e = route_idx[rt] - t.min_expert;
		const bool v = static_cast<unsigned>( e ) < static_cast<unsigned>( t.num_local );
		s_dc[i] = v ? reinterpret_cast<const uint2*>( t.down_c[e] ) + off : nullptr;
		s_ds[i] = v ? t.down_s[e] + off : nullptr;
		s_gm[i] = __float2half2_rn( v ? t.down_g[e] * 16384.f : 0.f );
	}
	for ( int j = tid; j < R * K / 8; j += blockDim.x ) {
		const int i = j / ( K / 8 ), rt = ( i / kn ) * W + k0 + i % kn;
		reinterpret_cast<uint4*>( s_h )[j] = __ldg( reinterpret_cast<const uint4*>( h + static_cast<size_t>( rt ) * K ) + j % ( K / 8 ) );
	}
	__syncthreads();
	const bool row0 = ( lane & 19 ) == 0;   // the route in A row 0: ( lane & 3 ) + 4 ( lane >> 4 & 1 )
	#pragma unroll 1
	for ( int i = warp; i < R; i += nw ) {
		const uint2* dc = s_dc[i];
		const uint8_t* ds = s_ds[i];
		if ( dc == nullptr ) continue;
		uint2 q[DS_GROUPS];
		uint8_t sc[DS_GROUPS];
		#pragma unroll
		for ( int g = 0; g < DS_GROUPS; ++g ) {
			q[g] = __ldcs( dc + lane + g * 32 );
			sc[g] = __ldcs( ds + lane + g * 32 );
		}
		const half2 gm = s_gm[i];
		const half* hr = s_h + static_cast<size_t>( i ) * K;
		float c[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		#pragma unroll
		for ( int g = 0; g < DS_GROUPS; ++g ) {
			const half2 s2 = __hmul2( fp8e4m3_to_half2( sc[g] ), gm );
			half2 bw[8];
			dequant8_tm( q[g].x, s2, bw + 0 );
			dequant8_tm( q[g].y, s2, bw + 4 );
			const unsigned* B = reinterpret_cast<const unsigned*>( bw );
			uint4 a01 = make_uint4( 0, 0, 0, 0 ), a23 = make_uint4( 0, 0, 0, 0 );
			if ( row0 ) {
				a01 = *reinterpret_cast<const uint4*>( hr + g * 16 );
				a23 = *reinterpret_cast<const uint4*>( hr + g * 16 + 8 );
			}
			mma884( c, a01.x, a01.y, B[0], B[1] );
			mma884( c, a01.z, a01.w, B[2], B[3] );
			mma884( c, a23.x, a23.y, B[4], B[5] );
			mma884( c, a23.z, a23.w, B[6], B[7] );
		}
		if ( ( lane & 17 ) == 0 ) {   // row 0: registers 0, 1, 4, 5
			#pragma unroll
			for ( int j = 0; j < 8; j += ( j & 1 ) ? 3 : 1 ) s_y[i * 32 + nvfp4_acc_col_sm70( j, lane )] = __half2float( __float2half( c[j] ) );
		}
	}
	__syncthreads();
	for ( int o = tid; o < rows * 32; o += blockDim.x ) {
		const int row = o >> 5, col = o & 31;
		float acc[2] = { 0.f, 0.f };
		for ( int k = 0; k < kn; ++k ) {
			const int i = row * kn + k;
			if ( s_dc[i] != nullptr ) acc[k0 + k >= KH] += __half2float( route_w[row * W + k0 + k] ) * s_y[i * 32 + col];
		}
		if ( parts == 1 ) out[static_cast<size_t>( row ) * H + blockIdx.x * 32 + col] = __float2half( acc[0] + acc[1] );
		else partial[( static_cast<size_t>( p ) * rows + row ) * H + blockIdx.x * 32 + col] = acc[p];
	}
	if ( parts == 1 ) return;
	__threadfence();
	__syncthreads();
	if ( tid == 0 ) s_last = atomicAdd( counters + blockIdx.x, 1 ) == parts - 1;
	__syncthreads();
	if ( !s_last ) return;
	__threadfence();
	for ( int o = tid; o < rows * 32; o += blockDim.x ) {
		const int row = o >> 5, col = o & 31;
		const float a0 = __ldcg( partial + static_cast<size_t>( row ) * H + blockIdx.x * 32 + col );
		const float a1 = __ldcg( partial + ( static_cast<size_t>( rows ) + row ) * H + blockIdx.x * 32 + col );
		out[static_cast<size_t>( row ) * H + blockIdx.x * 32 + col] = __float2half( a0 + a1 );
	}
	if ( tid == 0 ) counters[blockIdx.x] = 0;
}

bool NVFP4MoE::slices_ok( const NVFP4ExpertTable& t, int rows, int topk ) {
	return t.inter == DS_GROUPS * 16 && t.hidden == SG_GW * 16 * 8 && rows >= 1 && rows <= 16 && rows * topk <= 160;
}

void NVFP4MoE::forward_slices( const NVFP4ExpertTable& t, const half* x, const int* route_idx, const half* route_w, int rows, int topk, half* h,
	float* partial, int* disp, int* counters, uint32_t* heat, float act_limit, half* out, backend::stream_t stream, bool disp_ready ) {
	ENGINE_ASSERT( slices_ok( t, rows, topk ) && t.num_local <= MOE_MAX_EXPERTS + 1, "NVFP4MoE::forward_slices: shape" );
	const bool sh = t.sh_gate != nullptr;
	ENGINE_ASSERT( !sh || t.sh_ranks == 1, "NVFP4MoE::forward_slices: every rank holds a slice of the shared expert" );
	// the down in two blocks a tile from 2 rows (one row: its few routes in one)
	const int parts = rows == 1 ? 1 : 2;
	const size_t R = static_cast<size_t>( rows ) * ( parts == 1 ? topk : ( topk + 1 ) / 2 );
	const size_t smem = R * DS_GROUPS * 16 * sizeof( half ) + R * 32 * sizeof( float ) + R * 2 * sizeof( void* ) + R * sizeof( half2 );
	static bool opted[ENGINE_NUM_GPUS] = {};
	int device = 0;
	CUDA_CHECK( cudaGetDevice( &device ) );
	if ( !opted[device] ) {
		CUDA_CHECK( cudaFuncSetAttribute( nvfp4_moe_down_slices, cudaFuncAttributeMaxDynamicSharedMemorySize, 98304 - 1024 ) );
		opted[device] = true;
	}
	if ( rows == 1 && !disp_ready ) {
		// one row: nvfp4_moe_gate_up's 16-warp form a route (the slice kernel's sums; few blocks, so more warps a block)
		( sh ? nvfp4_moe_gate_up<16, false, 1, 16, true> : nvfp4_moe_gate_up<16, false> )<<<dim3( t.inter / 32, topk ), 512, MAX( t.hidden * 2, 16 * 2 * 32 * 4 ), stream>>>(
			t, x, disp, route_idx, heat, topk, act_limit, h, rows );
	}
	else {
		// the routed experts' dispatch (the shared expert's slots, -1 until its gate / up blocks fill them, fall outside)
		if ( !disp_ready ) nvfp4_moe_dispatch<<<1, 1024, 0, stream>>>( route_idx, rows * topk, t.min_expert, t.num_local - ( sh ? 1 : 0 ), heat, disp );
		( sh ? nvfp4_moe_gate_up_slices<true> : nvfp4_moe_gate_up_slices<false> )<<<dim3( t.inter / 32, MIN( t.num_local, rows * topk ) ), 256, 0, stream>>>(
			t, x, disp, route_idx, topk, act_limit, h, rows );
	}
	nvfp4_moe_down_slices<<<dim3( t.hidden / 32, parts ), 512, smem, stream>>>( t, h, route_idx, route_w, rows, topk, partial, counters, out );
}

void NVFP4MoE::forward_tiled( const NVFP4ExpertTable& t, const half* x, const int* route_idx, const half* route_w, int rows, int topk,
	half* h, half* partial, int* sorted, int* tiles_i, int* hdr, uint32_t* heat, float act_limit, half* out, backend::stream_t stream ) {
#if defined(USE_ROCM)
	( void ) t; ( void ) x; ( void ) route_idx; ( void ) route_w; ( void ) rows; ( void ) topk; ( void ) h; ( void ) partial; ( void ) sorted; ( void ) tiles_i;
	( void ) hdr; ( void ) heat; ( void ) act_limit; ( void ) out; ( void ) stream;
	ENGINE_ASSERT( false, "NVFP4MoE::forward_tiled: CUDA only" );
#else
	ENGINE_ASSERT( t.hidden % 128 == 0 && t.inter % 128 == 0 && t.num_local <= MOE_MAX_EXPERTS && rows >= 1, "NVFP4MoE::forward_tiled: dims" );
	const int n_routes = rows * topk, max_tiles = nvfp4_tiles_max( rows, topk, t.num_local );
	int4* tiles = reinterpret_cast<int4*>( tiles_i );
	nvfp4_moe_tile_sort<<<1, 1024, 0, stream>>>( route_idx, n_routes, t.min_expert, t.num_local, heat, sorted, tiles, hdr );
	nvfp4_moe_gate_up_tiled<<<dim3( t.inter / 128, max_tiles ), 256, 0, stream>>>( t, x, sorted, tiles, hdr, topk, act_limit, h );
	if ( t.hidden % 256 == 0 ) nvfp4_moe_down_tiled<2><<<dim3( t.hidden / 256, max_tiles ), 256, 0, stream>>>( t, h, sorted, tiles, hdr, partial );
	else nvfp4_moe_down_tiled<1><<<dim3( t.hidden / 128, max_tiles ), 256, 0, stream>>>( t, h, sorted, tiles, hdr, partial );
	nvfp4_moe_finalize<<<rows, 256, 0, stream>>>( partial, route_idx, route_w, t.min_expert, t.num_local, topk, t.hidden, out );
#endif
}

} // namespace engine::modules
