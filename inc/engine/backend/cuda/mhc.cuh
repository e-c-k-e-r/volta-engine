#pragma once

// Hyper-connection (mHC) device math shared by the module's kernels and the fused decode site of the collectives
#include <cuda_fp16.h>

namespace engine::mhc {

// FP32 stream sums into FP16, saturated at the FP16 range (a row whose streams outgrow it, as a sink row's can, would turn into inf and,
// through the norm after it, NaN); a NaN stays NaN
__device__ __forceinline__ float sat_fp16( float x ) { return x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x; }
__device__ __forceinline__ half2 sat_half2( float a, float b ) { return __floats2half2_rn( sat_fp16( a ), sat_fp16( b ) ); }

// 1 / x without __fdividef's scaling of tiny operands: the same bits whenever the operand is a normal float, which every
// divisor of the Sinkhorn is (sums of positive terms and hc_eps); the chain on one thread is a third shorter
__device__ __forceinline__
float rcp_ftz( const float x ) {
#if defined(USE_ROCM)
	return __builtin_amdgcn_rcpf( x ); // v_rcp_f32
#else
	float r;
	asm( "rcp.approx.ftz.f32 %0, %1;" : "=f"( r ) : "f"( x ) );
	return r;
#endif
}

// comb of one row from its mix logits: softmax of each group of H, then the Sinkhorn normalization, on one thread in registers (the shuffle version
// spent ~0.3 us per iteration on its dependent chains); the sums are taken in the butterfly order of the shuffle reductions, so the bits are the same
template <int H>
__device__ __forceinline__
void sinkhorn_row( const float* __restrict__ mix, const float rmr, const float scale2, const float* __restrict__ base, const float hc_eps, const int sinkhorn_iters,
	float* __restrict__ comb_row ) {
	static_assert( H == 4, "the register Sinkhorn is written for 4 streams" );
	float v[H][H];
	#pragma unroll
	for ( int g = 0; g < H; ++g ) {
		float e[H];
		#pragma unroll
		for ( int k = 0; k < H; ++k ) e[k] = fmaf( mix[g * H + k] * rmr, scale2, base[g * H + k] );
		const float m = fmaxf( fmaxf( e[0], e[1] ), fmaxf( e[2], e[3] ) );   // softmax over a group of H
		#pragma unroll
		for ( int k = 0; k < H; ++k ) e[k] = __expf( e[k] - m );
		const float sum = ( e[0] + e[1] ) + ( e[2] + e[3] );
		#pragma unroll
		for ( int k = 0; k < H; ++k ) v[g][k] = e[k] * rcp_ftz( sum ) + hc_eps;
	}
	// column normalize, then (iters - 1) x (row, column)
	#pragma unroll
	for ( int k = 0; k < H; ++k ) {
		const float cs = ( v[0][k] + v[1][k] ) + ( v[2][k] + v[3][k] );
		#pragma unroll
		for ( int g = 0; g < H; ++g ) v[g][k] = v[g][k] * rcp_ftz( cs + hc_eps );
	}
	for ( int it = 0; it < sinkhorn_iters - 1; ++it ) {
		#pragma unroll
		for ( int g = 0; g < H; ++g ) {
			const float rs = ( v[g][0] + v[g][1] ) + ( v[g][2] + v[g][3] );
			#pragma unroll
			for ( int k = 0; k < H; ++k ) v[g][k] = v[g][k] * rcp_ftz( rs + hc_eps );
		}
		#pragma unroll
		for ( int k = 0; k < H; ++k ) {
			const float cs = ( v[0][k] + v[1][k] ) + ( v[2][k] + v[3][k] );
			#pragma unroll
			for ( int g = 0; g < H; ++g ) v[g][k] = v[g][k] * rcp_ftz( cs + hc_eps );
		}
	}
	float4* out = reinterpret_cast<float4*>( comb_row );
	#pragma unroll
	for ( int g = 0; g < H; ++g ) out[g] = make_float4( v[g][0], v[g][1], v[g][2], v[g][3] );
}

}  // namespace engine::mhc
