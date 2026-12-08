#pragma once
// The skinny NVFP4 kernels for decode rows over the prepacked fragment layout (nvfp4_linear_kernels.cuh includes them with the GEMM kernels):
// templates and inline device code only, so a module's own launch (GDN::in_proj_nvfp4) may include them as well
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdint>

#include "nvfp4_common.cuh"

#ifndef NVFP4_KERNEL
	#define NVFP4_KERNEL __global__
	#define NVFP4_KERNEL_BOUNDS( threads ) __global__ __launch_bounds__( threads )
#endif

template <int MT>
NVFP4_KERNEL void skinny_nvfp4_qpn(
	const uint8_t* __restrict__ qcodes,
	const uint8_t* __restrict__ qscales,
	const half* __restrict__ x,
	half* __restrict__ y,
	int N,
	int K,
	int M,
	float gscale
) {
	constexpr int WARPS = 4;
	__shared__ float cs[WARPS][MT * 256];

	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int tile = blockIdx.x;
	const int qp = ( lane >> 2 ) & 3;
	const int r = ( lane & 3 ) + ( ( lane & 16 ) ? 4 : 0 );
	const int G = K >> 4, Gq = G / WARPS;
	const int g0 = warp * Gq;
	const uint2* cb = reinterpret_cast<const uint2*>( qcodes ) +
					(size_t) tile * G * 32 + lane;
	const uint8_t* sb = qscales + (size_t) tile * G * 32 + lane;

	const half2 gm2 = __float2half2_rn( gscale * 16384.f );
	float c[MT][8];
	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) c[t][i] = 0.f;
	}

#if NVFP4_MMA_SM80
	const int xr0 = nvfp4_x_row( lane );
	#pragma unroll 4
	for ( int g = g0; g < g0 + Gq; g++ ) {
		unsigned aw[2][4];
		nvfp4_wfrag<false>( cb + (size_t) g * 32, sb + (size_t) g * 32, gm2, aw );
		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			const int ar = t * 8 + xr0;
			unsigned bx[2];
			nvfp4_xfrag( ar < M ? x + (size_t) ar * K + g * 16 : nullptr, bx );
			nvfp4_step( c[t], aw, bx );
		}
	}
	(void) qp;
	(void) r;

	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) cs[warp][( t * 8 + nvfp4_acc_row( i, lane ) ) * 32 + nvfp4_acc_col( i, lane )] = c[t][i];
	}
#else
	#pragma unroll 4
	for ( int g = g0; g < g0 + Gq; g++ ) {
		const uint2 q2 = __ldcs( cb + (size_t) g * 32 );
		const half2 sc2 = __hmul2( fp8e4m3_to_half2( __ldg( sb + (size_t) g * 32 ) ), gm2 );
		half2 b[8];
		dequant8_tm( q2.x, sc2, b + 0 );
		dequant8_tm( q2.y, sc2, b + 4 );
		const unsigned* B = reinterpret_cast<const unsigned*>( b );

		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			const int ar = t * 8 + r;
			uint4 a01 = make_uint4( 0, 0, 0, 0 ), a23 = make_uint4( 0, 0, 0, 0 );
			if ( ar < M ) {
				const half* xrow = x + (size_t) ar * K;
				a01 = *reinterpret_cast<const uint4*>( xrow + g * 16 );
				a23 = *reinterpret_cast<const uint4*>( xrow + g * 16 + 8 );
			}
			const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01 );
			const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23 );
			MMA_8N8K4( c[t], A0[0], A0[1], B[0], B[1] );
			MMA_8N8K4( c[t], A0[2], A0[3], B[2], B[3] );
			MMA_8N8K4( c[t], A1[0], A1[1], B[4], B[5] );
			MMA_8N8K4( c[t], A1[2], A1[3], B[6], B[7] );
		}
	}

	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) {
			const int row = ( i & 2 ) | ( ( lane & 16 ) ? 4 : 0 ) | ( lane & 1 );
			const int col = ( i & 1 ) | ( ( ( lane >> 1 ) & 1 ) << 1 ) | ( ( i >> 2 ) << 2 );
			cs[warp][( t * 8 + row ) * 32 + qp * 8 + col] = c[t][i];
		}
	}
#endif
	__syncthreads();

	for ( int e = threadIdx.x; e < MT * 256; e += blockDim.x ) {
		const float v = cs[0][e] + cs[1][e] + cs[2][e] + cs[3][e];
		const int row = e >> 5, col = e & 31;
		if ( row < M ) {
			y[(size_t) row * N + (size_t) tile * 32 + col] = __float2half( v );
		}
	}
}

// Split-K skinny kernel: SPLITK warps share one 32-column tile, each a slice of K; MT row tiles of 8 (up to 8 * MT rows) reuse every decoded weight
// fragment, and NACC accumulators per row tile keep the 1-tile Volta MMA chains independent. The block's body for one tile (skinny_nvfp4_multi runs it
// for the tiles of several projections)
template <int SPLITK, int NACC, int MT = 1>
__device__ __forceinline__ void skinny_nvfp4_qpn2_tile(
	const uint8_t* __restrict__ bcodes,
	const uint8_t* __restrict__ bscales,
	const half* __restrict__ x,
	half* __restrict__ y,
	int N,
	int K,
	int M,
	float gscale,
	int tile
) {
	__shared__ float cs[SPLITK > 1 ? SPLITK : 1][SPLITK > 1 ? MT * 256 : 1];

	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	const int qp = ( lane >> 2 ) & 3;
	const int r = ( lane & 3 ) + ( ( lane & 16 ) ? 4 : 0 );
	const int G = K >> 4, Gq = G / SPLITK;
	const int g0 = warp * Gq;
	const uint2* cb = reinterpret_cast<const uint2*>( bcodes ) +
					(size_t) tile * G * 32 + lane;
	const uint8_t* sb = bscales + (size_t) tile * G * 32 + lane;
	const half2 gm2 = __float2half2_rn( gscale * 16384.f );
	float c[MT][NACC][8];
	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int a = 0; a < NACC; a++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) c[t][a][i] = 0.f;
		}
	}

#if NVFP4_MMA_SM80
	const int xr0 = nvfp4_x_row( lane );
	const half* xrow[MT];
	#pragma unroll
	for ( int t = 0; t < MT; t++ ) xrow[t] = ( t * 8 + xr0 < M ) ? ( x + (size_t) ( t * 8 + xr0 ) * K ) : nullptr;
	(void) qp;
	(void) r;

	// One step per k16 group into c[t][0] (its two MMAs are already independent chains); the NACC split below then adds zeros
	#pragma unroll 4
	for ( int g = g0; g < g0 + Gq; g++ ) {
		unsigned aw[2][4];
		nvfp4_wfrag<true>( cb + (size_t) g * 32, sb + (size_t) g * 32, gm2, aw );
		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			unsigned bx[2];
			nvfp4_xfrag( xrow[t] != nullptr ? xrow[t] + g * 16 : nullptr, bx );
			nvfp4_step( c[t][0], aw, bx );
		}
	}
#else
	const half* xrow[MT];
	#pragma unroll
	for ( int t = 0; t < MT; t++ ) xrow[t] = ( t * 8 + r < M ) ? ( x + (size_t) ( t * 8 + r ) * K ) : nullptr;

	#pragma unroll 4
	for ( int g = g0; g < g0 + Gq; g++ ) {
		const uint2 q2 = __ldcs( cb + (size_t) g * 32 );
		const half2 sc2 = __hmul2( fp8e4m3_to_half2( __ldcs( sb + (size_t) g * 32 ) ), gm2 );
		half2 b[8];
		dequant8_tm( q2.x, sc2, b + 0 );
		dequant8_tm( q2.y, sc2, b + 4 );
		const unsigned* B = reinterpret_cast<const unsigned*>( b );
		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			uint4 a01 = make_uint4( 0, 0, 0, 0 ), a23 = make_uint4( 0, 0, 0, 0 );
			if ( xrow[t] != nullptr ) {
				a01 = *reinterpret_cast<const uint4*>( xrow[t] + g * 16 );
				a23 = *reinterpret_cast<const uint4*>( xrow[t] + g * 16 + 8 );
			}
			const unsigned* A0 = reinterpret_cast<const unsigned*>( &a01 );
			const unsigned* A1 = reinterpret_cast<const unsigned*>( &a23 );
			MMA_8N8K4( c[t][0], A0[0], A0[1], B[0], B[1] );
			MMA_8N8K4( c[t][1 % NACC], A0[2], A0[3], B[2], B[3] );
			MMA_8N8K4( c[t][2 % NACC], A1[0], A1[1], B[4], B[5] );
			MMA_8N8K4( c[t][3 % NACC], A1[2], A1[3], B[6], B[7] );
		}
	}
#endif

	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int a = 1; a < NACC; a++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) c[t][0][i] += c[t][a][i];
		}
	}

#if NVFP4_MMA_SM80
	if ( SPLITK == 1 ) {
		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) {
				const int row = t * 8 + nvfp4_acc_row( i, lane );
				if ( row < M ) y[(size_t) row * N + (size_t) tile * 32 + nvfp4_acc_col( i, lane )] = __float2half( c[t][0][i] );
			}
		}
		return;
	}

	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) cs[warp][( t * 8 + nvfp4_acc_row( i, lane ) ) * 32 + nvfp4_acc_col( i, lane )] = c[t][0][i];
	}
#else
	if ( SPLITK == 1 ) {
		#pragma unroll
		for ( int t = 0; t < MT; t++ ) {
			#pragma unroll
			for ( int i = 0; i < 8; i++ ) {
				const int row = t * 8 + ( ( i & 2 ) | ( ( lane & 16 ) ? 4 : 0 ) | ( lane & 1 ) );
				const int col = ( i & 1 ) | ( ( ( lane >> 1 ) & 1 ) << 1 ) | ( ( i >> 2 ) << 2 );
				if ( row < M ) {
					y[(size_t) row * N + (size_t) tile * 32 + qp * 8 + col] = __float2half( c[t][0][i] );
				}
			}
		}
		return;
	}

	#pragma unroll
	for ( int t = 0; t < MT; t++ ) {
		#pragma unroll
		for ( int i = 0; i < 8; i++ ) {
			const int row = t * 8 + ( ( i & 2 ) | ( ( lane & 16 ) ? 4 : 0 ) | ( lane & 1 ) );
			const int col = ( i & 1 ) | ( ( ( lane >> 1 ) & 1 ) << 1 ) | ( ( i >> 2 ) << 2 );
			cs[warp][row * 32 + qp * 8 + col] = c[t][0][i];
		}
	}
#endif
	__syncthreads();

	for ( int e = threadIdx.x; e < MT * 256; e += blockDim.x ) {
		float v = 0.f;
		#pragma unroll
		for ( int w = 0; w < SPLITK; w++ ) v += cs[w][e];
		const int row = e >> 5, col = e & 31;
		if ( row < M ) {
			y[(size_t) row * N + (size_t) tile * 32 + col] = __float2half( v );
		}
	}
}

template <int SPLITK, int NACC, int MT = 1>
NVFP4_KERNEL void skinny_nvfp4_qpn2(
	const uint8_t* __restrict__ bcodes,
	const uint8_t* __restrict__ bscales,
	const half* __restrict__ x,
	half* __restrict__ y,
	int N,
	int K,
	int M,
	float gscale
) {
	skinny_nvfp4_qpn2_tile<SPLITK, NACC, MT>( bcodes, bscales, x, y, N, K, M, gscale, blockIdx.x );
}

// Up to 4 projections of one input (the same K) in one launch of skinny_nvfp4_qpn2's tiles: the blocks run the projections' 32-column tiles in turn,
// each written as its own launch would; blocks past the last tile run tail( index past the tiles ) (block-uniform, so it may hold the block's barriers)
struct NVFP4MultiSeg {
	const uint8_t* codes;
	const uint8_t* scales;
	half* y;
	int n;
	float gscale;
};

struct NVFP4Multi {
	NVFP4MultiSeg seg[4];
	int count;
};

struct NVFP4NoTail {
	__device__ void operator()( int ) const {}
};

template <int SPLITK, int NACC, int MT, class Tail>
__global__ void skinny_nvfp4_multi( const NVFP4Multi p, const half* __restrict__ x, int K, int M, const Tail tail ) {
	int b = blockIdx.x;
	NVFP4MultiSeg q = p.seg[0];
	bool found = false;
	#pragma unroll
	for ( int i = 0; i < 4; i++ ) {
		if ( !found && i < p.count ) {
			const int t = p.seg[i].n >> 5;
			if ( b < t ) {
				q = p.seg[i];
				found = true;
			}
			else b -= t;
		}
	}
	if ( found ) skinny_nvfp4_qpn2_tile<SPLITK, NACC, MT>( q.codes, q.scales, x, q.y, q.n, K, M, q.gscale, b );
	else tail( b );
}
