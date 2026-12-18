#include <type_traits>
#include "engine/core/scratch.h"
#include "engine/spec/dflash.h"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/backend/cuda/activation.cuh"
#include "engine/modules/norm.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/embedding.h"
#include "engine/runtime/options.h"
#include "engine/modules/linear.h"
#include "engine/backend/cuda/rope_math.cuh"
#include "../kernels/cuda/trellis/trellis_context.h"
#include "engine/modules/gemm.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <chrono>
#include <cstring>

namespace engine::spec {

namespace {

#define DYNCONV_THREADS 256

template <typename T> __device__ __forceinline__ float to_f( T v ) { return static_cast<float>( v ); }
template <> __device__ __forceinline__ float to_f( half v ) { return __half2float( v ); }
template <typename T> __device__ __forceinline__ T from_f( float v ) { return static_cast<T>( v ); }
template <> __device__ __forceinline__ half from_f( float v ) { return __float2half_rn( v ); }

// TD is the dynamic-coefficient type: FP32 everywhere in the engine.
template <typename TX, typename TD, typename TB, typename TO, bool accumulate>
__global__ __launch_bounds__(DYNCONV_THREADS)
void dflash2_dynconv_kernel(
	const TX* __restrict__ x,
	const TD* __restrict__ dyn,
	const TB* __restrict__ base,
	TO* __restrict__ out,
	const int seqlen,
	const int hidden,
	const int group_size,
	const int taps,
	const int64_t ds_b,
	const int64_t ds_t,
	const int64_t ds_k,
	const int64_t ds_g
) {
	int c = blockIdx.x * DYNCONV_THREADS + threadIdx.x;
	if ( c >= hidden ) return;
	int t = blockIdx.y;
	int b = blockIdx.z;
	int g = c / group_size;

	const TD* dyn_bt = dyn + b * ds_b + t * ds_t + g * ds_g;
	const TX* x_bt = x + ( static_cast<int64_t>( b ) * seqlen + t ) * hidden + c;

	float acc = 0.0f;
	#pragma unroll 4
	for ( int k = 0; k < taps; ++k ) {
		if ( k > t ) break;
		float w = to_f( base[k * hidden + c] ) + to_f( dyn_bt[k * ds_k] );
		acc += w * to_f( x_bt[-static_cast<int64_t>( k ) * hidden] );
	}

	TO* o = out + ( static_cast<int64_t>( b ) * seqlen + t ) * hidden + c;
	if constexpr ( accumulate ) {
		*o = from_f<TO>( to_f( *o ) + acc );
	}
	else {
		*o = from_f<TO>( acc );
	}
}

#define WALK_THREADS 256

// ---------------------------------------------------------------------------------------------------------
// Backbone building blocks.
//
// Plain FP16 GEMV, out[m, n] = sum_k w[n, k] * x[m, k] for m <= 8 rows. One warp per output column;
// lanes stride over k so the weight loads coalesce. Used for the drafter's two conv kernel projections
// and the selector's hidden projection, which are plain FP16 in the checkpoint rather than trellis.
// out[m][n] = sum_k w[n][k] * x[m][k], with w laid out [n, k] row-major (wcol = w + col * k).
//
// One warp owns one (row, col) pair, so m is unbounded. The previous shape -- one warp per column
// holding acc[8] for all 8 rows -- was fine for the 8-row query block but asserted at m > 8, which is
// exactly the context projection's shape: ctx_chunk_ is up to 256 rows, so any context longer than
// 8 rows hit the assert. The context path had therefore never executed.
__global__ __launch_bounds__(256)
void dflash_f16_gemv_nt_kernel(
	const half* __restrict__ w,
	const half* __restrict__ x,
	half* __restrict__ out,
	int n, int k, int m
) {
	const int warps_per_block = blockDim.x >> 5;
	const int warp_id = blockIdx.x * warps_per_block + ( threadIdx.x >> 5 );
	const int total = m * n;
	if ( warp_id >= total ) return;

	const int row = warp_id / n;
	const int col = warp_id - row * n;
	const int lane = threadIdx.x & 31;

	const half* wcol = w + static_cast<int64_t>( col ) * k;
	const half* xrow = x + static_cast<int64_t>( row ) * k;

	float acc = 0.0f;
	for ( int kk = lane; kk < k; kk += 32 )
		acc = fmaf( __half2float( wcol[kk] ), __half2float( xrow[kk] ), acc );
	#pragma unroll
	for ( int mask = 16; mask > 0; mask >>= 1 )
		acc += __shfl_xor_sync( 0xffffffff, acc, mask );

	if ( lane == 0 ) out[static_cast<int64_t>( row ) * n + col] = __float2half_rn( acc );
}

// Skinny variant for up to MR rows (the LM head at decode / verify): one warp per output column streams the weight
// row once with 128-bit loads and accumulates all rows, instead of re-reading it per row. k % 8 == 0. HOIST: the weight's values converted
// once a step and each group of 8 rows' activations loaded before the first is used (8 rows and more, or narrow weights, whose few warps wait
// on every load); every row's sums in the same order either way
template <int MR, bool HOIST>
__global__ __launch_bounds__(256)
void dflash_f16_gemv_skinny_kernel(
	const half* __restrict__ w,
	const half* __restrict__ x,
	half* __restrict__ out,
	int n, int k, int m
) {
	const int col = blockIdx.x * ( blockDim.x >> 5 ) + ( threadIdx.x >> 5 );
	if ( col >= n ) return;
	const int lane = threadIdx.x & 31;
	const half* wc = w + static_cast<int64_t>( col ) * k;
	float acc[MR];
	#pragma unroll
	for ( int r = 0; r < MR; ++r ) acc[r] = 0.0f;
	if constexpr ( !HOIST ) {
		for ( int k0 = lane * 8; k0 < k; k0 += 256 ) {
			const uint4 wv = __ldcs( reinterpret_cast<const uint4*>( wc + k0 ) );
			const half2* w2 = reinterpret_cast<const half2*>( &wv );
			#pragma unroll
			for ( int r = 0; r < MR; ++r ) {
				if ( r < m ) {
					const uint4 xv = __ldg( reinterpret_cast<const uint4*>( x + static_cast<int64_t>( r ) * k + k0 ) );
					const half2* x2 = reinterpret_cast<const half2*>( &xv );
					float a = acc[r];
					#pragma unroll
					for ( int j = 0; j < 4; ++j ) {
						const float2 wf = __half22float2( w2[j] ), xf = __half22float2( x2[j] );
						a = fmaf( wf.x, xf.x, a );
						a = fmaf( wf.y, xf.y, a );
					}
					acc[r] = a;
				}
			}
		}
	}
	else {
		for ( int k0 = lane * 8; k0 < k; k0 += 256 ) {
			const uint4 wv = __ldcs( reinterpret_cast<const uint4*>( wc + k0 ) );
			const half2* w2 = reinterpret_cast<const half2*>( &wv );
			float2 wf[4];
			#pragma unroll
			for ( int j = 0; j < 4; ++j ) wf[j] = __half22float2( w2[j] );
			constexpr int G = MR < 8 ? MR : 8;
			#pragma unroll
			for ( int r0 = 0; r0 < MR; r0 += G ) {
				uint4 xv[G];
				#pragma unroll
				for ( int r = 0; r < G; ++r ) if ( r0 + r < m ) xv[r] = __ldg( reinterpret_cast<const uint4*>( x + static_cast<int64_t>( r0 + r ) * k + k0 ) );
				#pragma unroll
				for ( int r = 0; r < G; ++r ) {
					if ( r0 + r < m ) {
						const half2* x2 = reinterpret_cast<const half2*>( &xv[r] );
						float a = acc[r0 + r];
						#pragma unroll
						for ( int j = 0; j < 4; ++j ) {
							const float2 xf = __half22float2( x2[j] );
							a = fmaf( wf[j].x, xf.x, a );
							a = fmaf( wf[j].y, xf.y, a );
						}
						acc[r0 + r] = a;
					}
				}
			}
		}
	}
	#pragma unroll
	for ( int r = 0; r < MR; ++r ) {
		float a = acc[r];
		a = engine::math::warp_sum( a );
		if ( lane == 0 && r < m ) out[static_cast<int64_t>( r ) * n + col] = __float2half_rn( a );
	}
}

// dflash_f16_gemv_splitk: a block 2 columns x 4 warps; warp w of a column the k quarter w, lane l its 8-value chunks l, l + 32, .. (PER of them at
// most, those past the quarter's end skipped, loaded before the first is used); the quarters' sums (warp butterflies) added in order through
// shared memory
template <int MR, int PER, typename OutT>
__global__ __launch_bounds__( 256 )
void dflash_f16_gemv_splitk_kernel( const half* __restrict__ w, const half* __restrict__ x, OutT* __restrict__ out, int n, int k, int m ) {
	constexpr int S = 4, CPB = 8 / S;
	__shared__ float s_p[8][MR];
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = blockIdx.x * CPB + warp / S, part = warp % S;
	const int kq = k / S, chunks = kq / 8;
	float acc[MR];
	#pragma unroll
	for ( int r = 0; r < MR; ++r ) acc[r] = 0.0f;
	if ( col < n ) {
		const uint4* wc = reinterpret_cast<const uint4*>( w + static_cast<int64_t>( col ) * k + part * kq ) + lane;
		uint4 wv[PER];
		#pragma unroll
		for ( int i = 0; i < PER; ++i ) wv[i] = lane + 32 * i < chunks ? __ldcs( wc + 32 * i ) : make_uint4( 0u, 0u, 0u, 0u );
		#pragma unroll
		for ( int r = 0; r < MR; ++r ) {
			if ( r >= m ) continue;
			const uint4* xr = reinterpret_cast<const uint4*>( x + static_cast<int64_t>( r ) * k + part * kq ) + lane;
			uint4 xv[PER];
			#pragma unroll
			for ( int i = 0; i < PER; ++i ) xv[i] = lane + 32 * i < chunks ? __ldg( xr + 32 * i ) : make_uint4( 0u, 0u, 0u, 0u );
			float a = 0.0f;
			#pragma unroll
			for ( int i = 0; i < PER; ++i ) {
				const half2* w2 = reinterpret_cast<const half2*>( &wv[i] );
				const half2* x2 = reinterpret_cast<const half2*>( &xv[i] );
				#pragma unroll
				for ( int j = 0; j < 4; ++j ) {
					const float2 wf = __half22float2( w2[j] ), xf = __half22float2( x2[j] );
					a = fmaf( wf.x, xf.x, a );
					a = fmaf( wf.y, xf.y, a );
				}
			}
			acc[r] = a;
		}
	}
	#pragma unroll
	for ( int r = 0; r < MR; ++r ) {
		const float a = engine::math::warp_sum( acc[r] );
		if ( lane == 0 ) s_p[warp][r] = a;
	}
	__syncthreads();
	if ( static_cast<int>( threadIdx.x ) < CPB * MR ) {
		const int c = threadIdx.x / MR, r = threadIdx.x % MR, oc = blockIdx.x * CPB + c;
		if ( oc < n && r < m ) {
			float s = 0.0f;
			#pragma unroll
			for ( int p = 0; p < S; ++p ) s += s_p[c * S + p][r];
			if constexpr ( std::is_same_v<OutT, float> ) out[static_cast<int64_t>( r ) * n + oc] = s;
			else out[static_cast<int64_t>( r ) * n + oc] = __float2half_rn( s );
		}
	}
}

// dflash_f16_rows: a group of WPC warps takes NC columns of one projection (SWIGLU: CPB columns of gate and the same of up); thread t of the
// group the k chunks (8 halves) t, t + 32 WPC, ..; acc [8 rows][NC]. In the warp the values are halved over the lanes (each lane ends with
// V / 32 of them, warp_sum's butterfly per value), then the group's warps are summed in order through shared memory
struct DFlashRowsArgs {
	const half* w[kDFlashRowsMax];
	half* out[kDFlashRowsMax];
	int n[kDFlashRowsMax];
	int blk0[kDFlashRowsMax + 1];   // a projection's first block
	int count;
};

template <int V, int O>
__device__ __forceinline__ void dflash_rows_halve( float* v, int lane ) {
	if constexpr ( O > 0 ) {
		if constexpr ( V > 1 ) {
			const bool hi = lane & O;
			#pragma unroll
			for ( int i = 0; i < V / 2; ++i ) {
				const float send = hi ? v[i] : v[i + V / 2];
				const float keep = hi ? v[i + V / 2] : v[i];
				v[i] = keep + __shfl_xor_sync( 0xffffffffu, send, O );
			}
			dflash_rows_halve<V / 2, O / 2>( v, lane );
		}
		else {
			v[0] += __shfl_xor_sync( 0xffffffffu, v[0], O );
			dflash_rows_halve<1, O / 2>( v, lane );
		}
	}
}

template <int WPC, int CPB, bool SWIGLU>
__global__ __launch_bounds__( 256 )
void dflash_f16_rows_kernel( const DFlashRowsArgs a, const half* __restrict__ x, int m, int k ) {
	constexpr int G = 8 / WPC, NC = SWIGLU ? 2 * CPB : CPB, V = 8 * NC, CNT = V / 32;
	static_assert( V % 32 == 0, "dflash_f16_rows: 32 lanes share the values" );
	__shared__ float s_red[8][V];
	int p = 0;
	while ( p + 1 < a.count && blockIdx.x >= static_cast<unsigned>( a.blk0[p + 1] ) ) ++p;
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, grp = warp / WPC, tg = ( warp % WPC ) * 32 + lane;
	const int n = a.n[p], col0 = ( ( blockIdx.x - a.blk0[p] ) * G + grp ) * CPB;
	const half* const w0 = a.w[p];
	const half* const w1 = SWIGLU ? a.w[1] : nullptr;
	float acc[V];
	#pragma unroll
	for ( int i = 0; i < V; ++i ) acc[i] = 0.0f;
	if ( col0 < n ) {
		for ( int c = tg; c < k / 8; c += 32 * WPC ) {
			uint4 xv[8];
			#pragma unroll
			for ( int r = 0; r < 8; ++r ) xv[r] = r < m ? __ldg( reinterpret_cast<const uint4*>( x + static_cast<size_t>( r ) * k ) + c ) : make_uint4( 0, 0, 0, 0 );
			uint4 wv[NC];
			#pragma unroll
			for ( int j = 0; j < NC; ++j ) {
				const int col = col0 + j % CPB;
				const half* wm = SWIGLU && j >= CPB ? w1 : w0;
				wv[j] = col < n ? __ldcs( reinterpret_cast<const uint4*>( wm + static_cast<size_t>( col ) * k ) + c ) : make_uint4( 0, 0, 0, 0 );
			}
			#pragma unroll
			for ( int j = 0; j < NC; ++j ) {
				const half2* w2 = reinterpret_cast<const half2*>( &wv[j] );
				float2 wf[4];
				#pragma unroll
				for ( int q = 0; q < 4; ++q ) wf[q] = __half22float2( w2[q] );
				#pragma unroll
				for ( int r = 0; r < 8; ++r ) {
					const half2* x2 = reinterpret_cast<const half2*>( &xv[r] );
					float s = acc[r * NC + j];
					#pragma unroll
					for ( int q = 0; q < 4; ++q ) {
						const float2 xf = __half22float2( x2[q] );
						s = fmaf( wf[q].x, xf.x, s );
						s = fmaf( wf[q].y, xf.y, s );
					}
					acc[r * NC + j] = s;
				}
			}
		}
	}
	dflash_rows_halve<V, 16>( acc, lane );
	int base = 0;
	{
		int cnt = V;
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) {
			if ( cnt > 1 ) {
				if ( lane & o ) base += cnt / 2;
				cnt /= 2;
			}
		}
	}
	#pragma unroll
	for ( int i = 0; i < CNT; ++i ) s_red[warp][base + i] = acc[i];
	__syncthreads();
	for ( int i = threadIdx.x; i < G * 8 * CPB; i += blockDim.x ) {
		const int g = i / ( 8 * CPB ), r = ( i / CPB ) % 8, j = i % CPB, col = ( ( blockIdx.x - a.blk0[p] ) * G + g ) * CPB + j;
		if ( r >= m || col >= n ) continue;
		float s0 = 0.0f, s1 = 0.0f;
		#pragma unroll
		for ( int q = 0; q < WPC; ++q ) {
			s0 += s_red[g * WPC + q][r * NC + j];
			if ( SWIGLU ) s1 += s_red[g * WPC + q][r * NC + CPB + j];
		}
		if ( SWIGLU ) {
			const float gh = __half2float( __float2half_rn( s0 ) ), uh = __half2float( __float2half_rn( s1 ) );
			a.out[0][static_cast<size_t>( r ) * n + col] = __float2half_rn( engine::math::silu( gh ) * uh );
		}
		else a.out[p][static_cast<size_t>( r ) * n + col] = __float2half_rn( s0 );
	}
}

// RMSNorm with the residual split the reference uses (qwen3_dflash2.py:294-299):
//   sum = x + residual_in;  normed = rmsnorm(sum) * (w + bias);  residual_out = sum
// One block per row. The residual is FP32 in and FP32 out: it accumulates across all layers and the
// reference keeps range there deliberately (dflash_sm70.py carries FP16 transport but rounds at the
// trained BF16 points, which needs the headroom). Pass a null residual_in for the first layer, where
// the reference sets residual = hidden and normalizes the embedding alone.
// Round an FP32 to BF16 with round-to-nearest-even, keeping the value in FP32 registers. The drafter
// is a BF16 model and vLLM's DFlashSM70RMSNorm emulates BF16 exactly this way on SM70, which has no
// native BF16. Matching the trained rounding points matters more than the extra mantissa bits.
__device__ __forceinline__ float dflash_bf16_rne( float v ) {
	unsigned int bits = __float_as_uint( v );
	bits = ( bits + 0x7FFFu + ( ( bits >> 16 ) & 1u ) ) & 0xFFFF0000u;
	return __uint_as_float( bits );
}

template <typename XT>
__global__ void dflash_rmsnorm_residual_kernel(
	const XT* __restrict__ x,
	const float* __restrict__ residual_in,
	const half* __restrict__ weight,
	half* __restrict__ normed_out,
	float* __restrict__ residual_out,
	int hidden_size,
	float eps,
	float constant_bias
) {
	const int row = blockIdx.x;
	const XT* row_src = x + static_cast<int64_t>( row ) * hidden_size;
	const float* row_res = ( residual_in != nullptr ) ? residual_in + static_cast<int64_t>( row ) * hidden_size : nullptr;
	half* row_dst = normed_out + static_cast<int64_t>( row ) * hidden_size;
	float* row_rop = residual_out + static_cast<int64_t>( row ) * hidden_size;
	const int tid = threadIdx.x;

	float local_sq = 0.0f;
	for ( int i = tid; i < hidden_size; i += blockDim.x ) {
		// The residual transport is BF16-rounded on the way in, matching DFlashSM70RMSNorm.
		const float val = dflash_bf16_rne( static_cast<float>( row_src[i] ) + ( row_res ? row_res[i] : 0.0f ) );
		row_rop[i] = val;
		local_sq = fmaf( val, val, local_sq );
	}

	local_sq = engine::math::warp_sum( local_sq );
	__shared__ float s_warp_sums[8];
	const int warp_id = tid >> 5;
	const int lane_id = tid & 31;
	if ( lane_id == 0 ) s_warp_sums[warp_id] = local_sq;
	__syncthreads();
	if ( warp_id == 0 ) {
		float b_sum = ( lane_id < ( blockDim.x >> 5 ) ) ? s_warp_sums[lane_id] : 0.0f;
		b_sum = engine::math::warp_sum<4>( b_sum );
		if ( lane_id == 0 ) s_warp_sums[0] = rsqrtf( b_sum / static_cast<float>( hidden_size ) + eps );
	}
	__syncthreads();
	const float inv_rms = s_warp_sums[0];

	for ( int i = tid; i < hidden_size; i += blockDim.x ) {
		// Both the weight and the product are BF16-rounded before the FP16 cast, as the reference does:
		// `output = (normalized * weight).to(bfloat16).to(orig_dtype)`.
		const float w = ( weight != nullptr )
			? dflash_bf16_rne( __half2float( weight[i] ) + constant_bias )
			: 1.0f;
		row_dst[i] = __float2half_rn( dflash_bf16_rne( row_rop[i] * w * inv_rms ) );
	}
}

// dflash_rmsnorm_residual_kernel with a thread's PER elements (i = tid + 256 j, the same order) held in registers: every load issued first,
// no second read of the residual it wrote (bit-identical)
template <typename XT, int PER>
__global__ __launch_bounds__( 256 )
void dflash_rmsnorm_residual_reg_kernel( const XT* __restrict__ x, const float* __restrict__ residual_in, const half* __restrict__ weight,
	half* __restrict__ normed_out, float* __restrict__ residual_out, int hidden_size, float eps, float constant_bias ) {
	const int row = blockIdx.x, tid = threadIdx.x;
	const XT* row_src = x + static_cast<int64_t>( row ) * hidden_size;
	const float* row_res = ( residual_in != nullptr ) ? residual_in + static_cast<int64_t>( row ) * hidden_size : nullptr;
	half* row_dst = normed_out + static_cast<int64_t>( row ) * hidden_size;
	float* row_rop = residual_out + static_cast<int64_t>( row ) * hidden_size;
	float v[PER], rv[PER];
	half wv[PER];
	#pragma unroll
	for ( int j = 0; j < PER; ++j ) {
		const int i = tid + 256 * j;
		v[j] = static_cast<float>( row_src[i] );
		rv[j] = row_res ? row_res[i] : 0.0f;
		wv[j] = weight != nullptr ? weight[i] : __float2half( 0.0f );
	}
	float local_sq = 0.0f;
	#pragma unroll
	for ( int j = 0; j < PER; ++j ) {
		v[j] = dflash_bf16_rne( v[j] + rv[j] );
		row_rop[tid + 256 * j] = v[j];
		local_sq = fmaf( v[j], v[j], local_sq );
	}
	local_sq = engine::math::warp_sum( local_sq );
	__shared__ float s_warp_sums[8];
	const int warp_id = tid >> 5, lane_id = tid & 31;
	if ( lane_id == 0 ) s_warp_sums[warp_id] = local_sq;
	__syncthreads();
	if ( warp_id == 0 ) {
		float b_sum = ( lane_id < ( blockDim.x >> 5 ) ) ? s_warp_sums[lane_id] : 0.0f;
		b_sum = engine::math::warp_sum<4>( b_sum );
		if ( lane_id == 0 ) s_warp_sums[0] = rsqrtf( b_sum / static_cast<float>( hidden_size ) + eps );
	}
	__syncthreads();
	const float inv_rms = s_warp_sums[0];
	#pragma unroll
	for ( int j = 0; j < PER; ++j ) {
		const float w = ( weight != nullptr ) ? dflash_bf16_rne( __half2float( wv[j] ) + constant_bias ) : 1.0f;
		row_dst[tid + 256 * j] = __float2half_rn( dflash_bf16_rne( v[j] * w * inv_rms ) );
	}
}

__global__ __launch_bounds__(WALK_THREADS)
void dflash2_selector_walk_kernel(
	const float* __restrict__ unary,        // [bsz, rows, k]
	const int* __restrict__ cands,          // [bsz, rows, k]
	const half* __restrict__ gate,          // [bsz, rows, rank]
	const half* __restrict__ pred_cb,       // [vocab, rank]
	const half* __restrict__ succ_cb,       // [vocab, rank]
	const int* __restrict__ anchor,         // [bsz]
	int* __restrict__ out,                  // [bsz, rows + 1]
	float* __restrict__ conf,               // [bsz, rows + 1] or nullptr
	const int rows,
	const int k,
	const int rank,
	const WalkStage st                      // st.part_ix: the codebook rows are staged (pred_cb = succ_cb = the stage)
) {
	extern __shared__ float smem[];
	float* a_g = smem;                      // [rank]: A[pred] * gate[i]
	float* scores = smem + rank;            // [k]
	__shared__ int s_pred;
	__shared__ int s_pred_row;              // the predecessor's row in pred_cb: its token id, or its stage row
	__shared__ int s_cand_row[32];          // staged: each candidate's predecessor-book stage row
	const bool staged = st.part_ix != nullptr;
	const int64_t book = staged ? static_cast<int64_t>( st.stage_rows ) * rank : 0;   // from a rank's predecessor rows to its successor rows

	const int b = blockIdx.x;
	const int t = threadIdx.x;
	const int warp = t / 32, lane = t % 32;

	if ( t == 0 ) {
		s_pred = anchor[b];
		s_pred_row = staged ? st.anchor_rank * 2 * st.stage_rows + st.stage_rows - 1 : s_pred;
		out[static_cast<int64_t>( b ) * ( rows + 1 )] = s_pred;
		if ( conf ) conf[static_cast<int64_t>( b ) * ( rows + 1 )] = 1.0f;
	}
	__syncthreads();

	for ( int i = 0; i < rows; ++i ) {
		const half* a_row = pred_cb + static_cast<int64_t>( s_pred_row ) * rank;
		const half* g_row = gate + ( static_cast<int64_t>( b ) * rows + i ) * rank;

		for ( int r = t; r < rank; r += WALK_THREADS ) {
			a_g[r] = __half2float( a_row[r] ) * __half2float( g_row[r] );
		}
		__syncthreads();

		const int* c_row = cands + ( static_cast<int64_t>( b ) * rows + i ) * k;
		const float* u_row = unary + ( static_cast<int64_t>( b ) * rows + i ) * k;

		for ( int c = warp; c < k; c += WALK_THREADS / 32 ) {
			int64_t row = c_row[c];
			if ( staged ) {
				// the candidate's place among the ranks' local top-k of its block row (exactly one rank's shard holds its id)
				const int prow = ( st.row0 + i ) * 16;
				int hit = -1;
				for ( int e = lane; e < st.ranks * 16; e += 32 ) {
					if ( st.part_ix[static_cast<int64_t>( e / 16 ) * st.part_rows * 16 + prow + e % 16] == c_row[c] ) hit = e;
				}
				const unsigned found = __ballot_sync( 0xffffffff, hit >= 0 );
				hit = found ? __shfl_sync( 0xffffffff, hit, __ffs( found ) - 1 ) : 0;
				row = static_cast<int64_t>( hit / 16 ) * 2 * st.stage_rows + prow + hit % 16;
				if ( lane == 0 ) s_cand_row[c] = static_cast<int>( row );
			}
			const half* b_row = succ_cb + book + row * rank;
			float dot = 0.0f;
			for ( int r = lane; r < rank; r += 32 ) {
				dot += a_g[r] * __half2float( b_row[r] );
			}
			#pragma unroll
			for ( int offset = 16; offset > 0; offset /= 2 ) {
				dot += __shfl_xor_sync( 0xffffffff, dot, offset );
			}
			if ( lane == 0 ) scores[c] = u_row[c] + dot;
		}
		__syncthreads();

		if ( t == 0 ) {
			int best = 0;
			float best_score = scores[0];
			for ( int c = 1; c < k; ++c ) {
				if ( scores[c] > best_score ) {
					best_score = scores[c];
					best = c;
				}
			}
			s_pred = c_row[best];
			s_pred_row = staged ? s_cand_row[best] : s_pred;
			out[static_cast<int64_t>( b ) * ( rows + 1 ) + i + 1] = s_pred;
			if ( conf ) {
				float sum_exp = 0.0f;
				for ( int c = 0; c < k; ++c ) {
					sum_exp += expf( scores[c] - best_score );
				}
				conf[static_cast<int64_t>( b ) * ( rows + 1 ) + i + 1] = 1.0f / sum_exp;
			}
		}
		__syncthreads();
	}
}

#define TOPK_THREADS 256
static_assert( TOPK_THREADS * 16 == kDflashTopkTile, "kDflashTopkTile must match the top-k tile" );

template <int N, int K>
__device__ __forceinline__ void warp_topk( float (&x)[N], int (&id)[N], float* out_v, int* out_ix ) {
	const int lane = threadIdx.x % 32;
	float cur = -INFINITY;
	int arg = 0;
	#pragma unroll
	for ( int i = 0; i < N; ++i ) {
		if ( x[i] > cur ) {
			cur = x[i];
			arg = i;
		}
	}
	for ( int k = 0; k < K; ++k ) {
		float best = cur;
		int best_lane = lane;
		#pragma unroll
		for ( int offset = 16; offset > 0; offset /= 2 ) {
			float o_best = __shfl_xor_sync( 0xffffffff, best, offset );
			int o_lane = __shfl_xor_sync( 0xffffffff, best_lane, offset );
			if ( o_best > best || ( o_best == best && o_lane < best_lane ) ) {
				best = o_best;
				best_lane = o_lane;
			}
		}
		int best_id = -1;
		#pragma unroll
		for ( int i = 0; i < N; ++i ) {
			if ( i == arg ) best_id = id[i];
		}
		best_id = __shfl_sync( 0xffffffff, best_id, best_lane );
		if ( lane == 0 ) {
			out_v[k] = best;
			out_ix[k] = best_id;
		}
		if ( lane == best_lane ) {
			#pragma unroll
			for ( int i = 0; i < N; ++i ) {
				if ( i == arg ) x[i] = -INFINITY;
			}
			cur = -INFINITY;
			arg = 0;
			#pragma unroll
			for ( int i = 0; i < N; ++i ) {
				if ( x[i] > cur ) {
					cur = x[i];
					arg = i;
				}
			}
		}
	}
}

template <int N, int K>
__device__ __forceinline__ void block_topk( float (&x)[N], int (&id)[N], float* out_v, int* out_ix, float* s_wv, int* s_wix ) {
	constexpr int M = K / 4;
	const int t = threadIdx.x, warp = t / 32, lane = t % 32;
	warp_topk<N, K>( x, id, s_wv + warp * K, s_wix + warp * K );
	__syncthreads();
	if ( warp == 0 ) {
		float y[M];
		int yid[M];
		#pragma unroll
		for ( int i = 0; i < M; ++i ) {
			y[i] = s_wv[lane * M + i];
			yid[i] = s_wix[lane * M + i];
		}
		warp_topk<M, K>( y, yid, out_v, out_ix );
	}
	__syncthreads();
}

template <typename T, int K, int E>
__global__ __launch_bounds__(TOPK_THREADS)
void dflash2_topk_kernel(
	const T* __restrict__ logits,
	const int64_t stride_b,
	const int64_t stride_r,
	const int rows,
	const int splits,
	const int vocab,
	const float scale,
	const float softcap,
	float* __restrict__ part_v,
	int* __restrict__ part_ix,
	int* __restrict__ counters,
	float* __restrict__ values,
	int* __restrict__ indices,
	int index_offset
) {
	constexpr int VEC = 16 / sizeof( T );
	constexpr int LOADS = E / VEC;
	constexpr int SPAN = TOPK_THREADS * VEC;

	__shared__ float s_wv[( TOPK_THREADS / 32 ) * K];
	__shared__ int s_wix[( TOPK_THREADS / 32 ) * K];
	__shared__ bool s_last;

	const int row_id = blockIdx.x / splits;
	const int split = blockIdx.x % splits;
	const int b = row_id / rows, r = row_id % rows;
	const int t = threadIdx.x;
	const T* row = logits + b * stride_b + r * stride_r;
	const int c0 = split * ( TOPK_THREADS * E );

	float x[E];
	int id[E];
	#pragma unroll
	for ( int l = 0; l < LOADS; ++l ) {
		const int c = c0 + l * SPAN + t * VEC;
		if ( c + VEC <= vocab ) {
			int4 raw = *( (const int4*) ( row + c ) );
			const T* xs = (const T*) &raw;
			#pragma unroll
			for ( int i = 0; i < VEC; ++i ) {
				float xv = to_f( xs[i] ) * scale;
				if ( softcap > 0.0f ) xv = tanhf( xv / softcap ) * softcap;
				x[l * VEC + i] = xv;
				id[l * VEC + i] = c + i;
			}
		}
		else {
			#pragma unroll
			for ( int i = 0; i < VEC; ++i ) {
				float xv = -INFINITY;
				if ( c + i < vocab ) {
					xv = to_f( row[c + i] ) * scale;
					if ( softcap > 0.0f ) xv = tanhf( xv / softcap ) * softcap;
				}
				x[l * VEC + i] = xv;
				id[l * VEC + i] = c + i;
			}
		}
	}

	float* pv = part_v + ( static_cast<int64_t>( row_id ) * splits + split ) * K;
	int* pix = part_ix + ( static_cast<int64_t>( row_id ) * splits + split ) * K;
	block_topk<E, K>( x, id, pv, pix, s_wv, s_wix );

	__threadfence();
	if ( t == 0 ) {
		int arrived = atomicAdd( &counters[row_id], 1 );
		s_last = ( arrived == splits - 1 );
	}
	__syncthreads();
	if ( !s_last ) return;
	__threadfence();

	constexpr int M = K / 4;
	float y[M];
	int yid[M];
	const float* rv = part_v + static_cast<int64_t>( row_id ) * splits * K;
	const int* rix = part_ix + static_cast<int64_t>( row_id ) * splits * K;
	#pragma unroll
	for ( int i = 0; i < M; ++i ) {
		int j = t * M + i;
		bool ok = ( j < splits * K );
		y[i] = ok ? __ldcg( rv + j ) : -INFINITY;
		yid[i] = ok ? __ldcg( rix + j ) : -1;
	}
	__shared__ float o_v[K];
	__shared__ int o_ix[K];
	block_topk<M, K>( y, yid, o_v, o_ix, s_wv, s_wix );
	if ( t < K ) {
		int64_t o = static_cast<int64_t>( row_id ) * K + t;
		values[o] = o_v[t];
		indices[o] = index_offset + o_ix[t];
	}
	if ( t == 0 ) counters[row_id] = 0;
}

__global__ __launch_bounds__(256)
void dflash_qk_norm_rope_kernel(
	half* __restrict__ x,               // [rows, heads, head_dim]
	const half* __restrict__ weight,    // [head_dim]
	float rope_theta,
	int rows,
	int heads,
	int head_dim,
	int pairs,
	int pos0,
	float eps,
	float constant_bias,
	const int* __restrict__ pos0_dev
) {
	const int row = blockIdx.y;
	const int head = blockIdx.x;
	if ( row >= rows || head >= heads ) return;
	const int pos = ( pos0_dev != nullptr ? *pos0_dev : pos0 ) + row;

	half* hrow = x + ( static_cast<int64_t>( row ) * heads + head ) * head_dim;
	const int tid = threadIdx.x;

	float local_sq = 0.0f;
	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		const float v = __half2float( hrow[i] );
		local_sq = fmaf( v, v, local_sq );
	}
	local_sq = engine::math::warp_sum( local_sq );
	__shared__ float s_warp_sums[8];
	__shared__ float s_inv;
	const int warp_id = tid >> 5;
	const int lane_id = tid & 31;
	if ( lane_id == 0 ) s_warp_sums[warp_id] = local_sq;
	__syncthreads();
	if ( tid == 0 ) {
		float b_sum = 0.0f;
		#pragma unroll
		for ( int w = 0; w < ( blockDim.x >> 5 ); ++w ) b_sum += s_warp_sums[w];
		s_inv = rsqrtf( b_sum / static_cast<float>( head_dim ) + eps );
	}
	__syncthreads();
	const float inv_rms = s_inv;

	// Stage the normalized values: each element needs its rotation partner's *normalized* value, and
	// reading hrow directly would race with the partner writing its own rotated result.
	__shared__ float s_norm[128];
	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		float v = __half2float( hrow[i] ) * inv_rms;
		if ( weight != nullptr ) v *= __half2float( weight[i] ) + constant_bias;
		s_norm[i] = v;
	}
	__syncthreads();

	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		if ( i >= 2 * pairs ) {
			hrow[i] = __float2half_rn( s_norm[i] );
			continue;
		}
		// NeoX layout (rotate-half): element i pairs with i + pairs, not with its neighbour. The drafter
		// checkpoint declares no other layout and both reference implementations (exllamav3 RopeStyle.NEOX,
		// vLLM is_neox_style=True) default to this one; adjacent-pair rotation halves later-row acceptance.
		const int p = ( i < pairs ) ? i : i - pairs;
		float c, s;
		engine::math::rope_cos_sin<false>( pos, p, 2 * pairs, rope_theta, c, s );
		hrow[i] = __float2half_rn( ( i < pairs ) ? ( s_norm[i] * c - s_norm[i + pairs] * s )
		                                         : ( s_norm[i] * c + s_norm[i - pairs] * s ) );
	}
}

// dflash_qk_norm_rope over the q heads (in place) and the k heads (into kcache), and the v heads copied into vcache: block x below q_heads a q head,
// then the k heads, then the v heads; the norm and rotation arithmetic is dflash_qk_norm_rope_kernel's
__global__ __launch_bounds__(256)
void dflash_qkv_rope_store_kernel(
	half* __restrict__ q,
	const half* __restrict__ q_norm,
	int q_heads,
	const half* __restrict__ k,
	const half* __restrict__ k_norm,
	const half* __restrict__ v,
	int kv_heads,
	int head_dim,
	int pairs,
	float rope_theta,
	int pos0,
	const int* __restrict__ pos0_dev,
	float eps,
	float constant_bias,
	half* __restrict__ kcache,
	half* __restrict__ vcache,
	int slot0,
	int layer,
	int stride_slot,
	int stride_layer,
	int ring
) {
	const int row = blockIdx.y;
	const int tid = threadIdx.x;
	int head = blockIdx.x;
	// the row's cache slot: past slot0, wrapped at ring when ring > 0 (context rows), else straight (the block's own rows past the ring)
	const int slot = ring > 0 && slot0 + row >= ring ? slot0 + row - ring : slot0 + row;
	if ( head >= q_heads + kv_heads ) {
		// v: a copy into the cache
		head -= q_heads + kv_heads;
		const half* src = v + ( static_cast<int64_t>( row ) * kv_heads + head ) * head_dim;
		half* dst = vcache + static_cast<int64_t>( slot ) * stride_slot + static_cast<int64_t>( layer ) * stride_layer + head * head_dim;
		for ( int i = tid; i < head_dim; i += blockDim.x ) dst[i] = src[i];
		return;
	}
	const bool is_q = head < q_heads;
	if ( !is_q ) head -= q_heads;
	const half* weight = is_q ? q_norm : k_norm;
	const int heads = is_q ? q_heads : kv_heads;
	const half* hrow = ( is_q ? q : k ) + ( static_cast<int64_t>( row ) * heads + head ) * head_dim;
	half* orow = is_q ? q + ( static_cast<int64_t>( row ) * heads + head ) * head_dim
	                  : kcache + static_cast<int64_t>( slot ) * stride_slot + static_cast<int64_t>( layer ) * stride_layer + head * head_dim;
	const int pos = ( pos0_dev != nullptr ? *pos0_dev : pos0 ) + row;

	float local_sq = 0.0f;
	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		const float val = __half2float( hrow[i] );
		local_sq = fmaf( val, val, local_sq );
	}
	local_sq = engine::math::warp_sum( local_sq );
	__shared__ float s_warp_sums[8];
	__shared__ float s_inv;
	const int warp_id = tid >> 5;
	const int lane_id = tid & 31;
	if ( lane_id == 0 ) s_warp_sums[warp_id] = local_sq;
	__syncthreads();
	if ( tid == 0 ) {
		float b_sum = 0.0f;
		#pragma unroll
		for ( int w = 0; w < ( blockDim.x >> 5 ); ++w ) b_sum += s_warp_sums[w];
		s_inv = rsqrtf( b_sum / static_cast<float>( head_dim ) + eps );
	}
	__syncthreads();
	const float inv_rms = s_inv;
	__shared__ float s_norm[128];
	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		float val = __half2float( hrow[i] ) * inv_rms;
		if ( weight != nullptr ) val *= __half2float( weight[i] ) + constant_bias;
		s_norm[i] = val;
	}
	__syncthreads();
	for ( int i = tid; i < head_dim; i += blockDim.x ) {
		if ( i >= 2 * pairs ) {
			orow[i] = __float2half_rn( s_norm[i] );
			continue;
		}
		const int p = ( i < pairs ) ? i : i - pairs;
		float c, s;
		engine::math::rope_cos_sin<false>( pos, p, 2 * pairs, rope_theta, c, s );
		orow[i] = __float2half_rn( ( i < pairs ) ? ( s_norm[i] * c - s_norm[i + pairs] * s )
		                                         : ( s_norm[i] * c + s_norm[i - pairs] * s ) );
	}
}

// GQA small-query attention for the drafter block: `rows` queries (<= 8, the anchor plus its mask
// tokens) against the projected target context plus the block's own K/V. One block per (row, q_head),
// one warp per key so the K/V loads coalesce along head_dim. The block is bidirectional -- the
// checkpoint's is_causal is false and all five draft layers are sliding_attention, so upstream's
// block_window() returns (sliding_window - 1, sliding_window - 1) for every layer and every query row
// sees every other row (triton_paged.py:121-127 applies the q_abs <= k bound only under CAUSAL, which
// prepare_inputs sets to `is_causal is True` = false here). The caller narrows the context side to the
// sliding_window by choosing first_ctx/nctx.
//
// Two-pass softmax with the scores in shared memory. Recomputing nothing keeps the reduction order
// independent of how keys map to warps, which matters because the draft round is graph-replayed.
__global__ __launch_bounds__(128)
void dflash_attn_kernel(
	const half* __restrict__ q,       // [rows, q_heads, head_dim]
	const half* __restrict__ kcache,  // [slots, layers, kv_heads, head_dim]
	const half* __restrict__ vcache,
	half* __restrict__ out,           // [rows, q_heads, head_dim]
	int rows,
	int q_heads,
	int kv_heads,
	int head_dim,
	int nctx,        // context keys, logical slots [first_ctx, first_ctx + nctx), positions 0..anchor
	int first_ctx,
	int ring_slots,  // context KV slots form a ring of this length
	int ctx_layer,
	int stride_slot,
	int stride_layer,
	int stride_head,
	int own_slot,    // cache slot holding the block's own K/V (row r at own_slot + r)
	int own_first_row, // 1: rows 1..rows-1 are keys (anchor comes from the context). 0: rows 0..rows-1.
	float scale,
	int causal       // 1: a row sees the block's own rows up to itself only
) {
	extern __shared__ float smem[];
	const int row = blockIdx.y;
	const int head = blockIdx.x;
	if ( row >= rows || head >= q_heads ) return;
	// The block contributes rows own_first_row..rows-1. With own_first_row = 1 the anchor's position is
	// already covered by the context, so upstream's tap write replaces the transient row-0 K/V there
	// and row 0 is not a key; counting it again would attend to the anchor position twice.
	const int nblk = rows - own_first_row;
	const int nkeys = nctx + nblk;
	const int warps = blockDim.x >> 5;
	float* s_scores = smem;                              // [nkeys]
	float* s_acc = smem + nkeys;                         // [warps, head_dim], one row per warp

	const int warp0 = threadIdx.x >> 5;
	const int lane = threadIdx.x & 31;
	const int warp = threadIdx.x >> 5;
	const int g = head / ( q_heads / kv_heads );

	const half* qrow = q + ( static_cast<int64_t>( row ) * q_heads + head ) * head_dim;

	// Key kk maps to a context slot first, then to the block's own rows.
	auto ptr_of = [&] ( const half* base, int kk ) {
		int slot;
		if ( kk < nctx ) {
			// The context is a ring; one conditional subtract is enough since kk < nctx <= ring_slots.
			slot = first_ctx + kk;
			if ( slot >= ring_slots ) slot -= ring_slots;
		}
		else slot = own_slot + own_first_row + ( kk - nctx );
		return base + static_cast<int64_t>( slot ) * stride_slot
			+ static_cast<int64_t>( ctx_layer ) * stride_layer
			+ static_cast<int64_t>( g ) * stride_head;
	};

	// Pass 1: scores.
	for ( int kk = warp; kk < nkeys; kk += warps ) {
		const half* krow = ptr_of( kcache, kk );
		float dot = 0.0f;
		for ( int d = lane; d < head_dim; d += 32 )
			dot = fmaf( __half2float( qrow[d] ), __half2float( krow[d] ), dot );
		dot = engine::math::warp_sum( dot );
		__syncwarp();
		const bool masked = causal && kk >= nctx && own_first_row + ( kk - nctx ) > row;
		if ( lane == 0 ) s_scores[kk] = masked ? -INFINITY : dot * scale;
	}
	__syncthreads();

	float m = -INFINITY;
	for ( int kk = threadIdx.x; kk < nkeys; kk += blockDim.x ) m = fmaxf( m, s_scores[kk] );
	m = engine::math::warp_max( m );
	__shared__ float s_warp_max[4];
	__shared__ float s_max;
	if ( ( threadIdx.x & 31 ) == 0 ) s_warp_max[threadIdx.x >> 5] = m;
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		float mm = s_warp_max[0];
		for ( int w = 1; w < warps; ++w ) mm = fmaxf( mm, s_warp_max[w] );
		s_max = mm;
	}
	__syncthreads();
	const float row_max = s_max;

	// Pass 2: exponentiate, blend the value vectors, and total the denominator.
	// One accumulator row per warp: the warps in a block accumulate into the same output vector, so
	// sharing one row would race.
	for ( int i = threadIdx.x; i < warps * head_dim; i += blockDim.x ) s_acc[i] = 0.0f;
	__syncthreads();
	for ( int kk = warp; kk < nkeys; kk += warps ) {
		const float p = expf( s_scores[kk] - row_max );
		// Volta has independent thread scheduling, so lanes of this warp need the value lane 0 just
		// stored before any of them reads it.
		__syncwarp();
		if ( lane == 0 ) s_scores[kk] = p;
		__syncwarp();
		const half* vrow = ptr_of( vcache, kk );
		float* acc_w = s_acc + static_cast<int64_t>( warp0 ) * head_dim;
		for ( int d = lane; d < head_dim; d += 32 )
			acc_w[d] = fmaf( p, __half2float( vrow[d] ), acc_w[d] );
	}
	__syncthreads();

	float l = 0.0f;
	for ( int kk = threadIdx.x; kk < nkeys; kk += blockDim.x ) l += s_scores[kk];
	l = engine::math::warp_sum( l );
	__shared__ float s_warp_sum[4];
	__shared__ float s_sum;
	if ( ( threadIdx.x & 31 ) == 0 ) s_warp_sum[threadIdx.x >> 5] = l;
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		float ls = s_warp_sum[0];
		for ( int w = 1; w < warps; ++w ) ls += s_warp_sum[w];
		s_sum = ls;
	}
	__syncthreads();
	const float inv_l = 1.0f / s_sum;

	half* orow = out + ( static_cast<int64_t>( row ) * q_heads + head ) * head_dim;
	for ( int d = threadIdx.x; d < head_dim; d += blockDim.x ) {
		float a = 0.0f;
		for ( int w = 0; w < warps; ++w ) a += s_acc[static_cast<int64_t>( w ) * head_dim + d];
		orow[d] = __float2half_rn( a * inv_l );
	}
}

// Take one side out of a conv kernel projection's [rows, 2*taps*groups] output and reinterpret it as
// the [rows, taps, groups] the grouped conv indexes. The projection emits both sides of the sandwich
// contiguously, side 0 first.
__global__ void dflash_conv_side_split_kernel(
	float* __restrict__ side,          // [rows, taps, groups]
	const half* __restrict__ proj,    // [rows, 2*taps*groups]
	int rows, int taps, int groups, int side_idx
) {
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = rows * taps * groups;
	if ( idx >= total ) return;
	// Layout, from the reference: kernel_projection output reshapes to (rows, 2, taps, groups), and
	// _grouped_conv does delta.unsqueeze(-1) against base.view(1, taps, groups, group_size) -- so the
	// coefficient tensor is [rows, taps, groups] with groups innermost, and the source index inside a
	// row is side*taps*groups + tap*groups + group.
	//
	// Decomposing idx with taps innermost instead produced [rows, groups, taps], transposing every tap
	// against every group in the sandwich. Both indices are below; only the decomposition differs.
	const int g = idx % groups;
	const int t = ( idx / groups ) % taps;
	const int row = idx / ( taps * groups );
	side[idx] = __half2float( proj[static_cast<int64_t>( row ) * 2 * taps * groups + side_idx * taps * groups + t * groups + g] );
}

// Scatter a [n, heads*head_dim] projection into one layer of the ring-shaped context cache.
__global__ void dflash_cache_store_kernel(
	half* __restrict__ cache,
	const half* __restrict__ src,
	int n,
	int width,
	int slot0,
	int ring_slots,
	int layer,
	int stride_slot,
	int stride_layer
) {
	const int idx = blockIdx.x * blockDim.x + threadIdx.x;
	const int total = n * width;
	if ( idx >= total ) return;
	const int row = idx / width;
	const int col = idx % width;
	int slot = slot0 + row;
	if ( slot >= ring_slots ) slot -= ring_slots;
	cache[static_cast<int64_t>( slot ) * stride_slot + static_cast<int64_t>( layer ) * stride_layer + col] = src[idx];
}


} // namespace

void dflash_conv_side_split(
	float* side,
	const half* proj,
	int rows,
	int taps,
	int groups,
	int side_idx,
	cudaStream_t stream
) {
	const int total = rows * taps * groups;
	const int threads = 256;
	dflash_conv_side_split_kernel<<<( total + threads - 1 ) / threads, threads, 0, stream >>>(
		side, proj, rows, taps, groups, side_idx );
}

void dflash_cache_store(
	half* cache,
	const half* src,
	int n,
	int heads,
	int head_dim,
	int slot0,
	int ring_slots,
	int layer,
	int stride_slot,
	int stride_layer,
	cudaStream_t stream
) {
	const int width = heads * head_dim;
	const int total = n * width;
	const int threads = 256;
	dflash_cache_store_kernel<<<( total + threads - 1 ) / threads, threads, 0, stream >>>(
		cache, src, n, width, slot0, ring_slots, layer, stride_slot, stride_layer );
}


void dflash_qk_norm_rope(
	half* x,
	const half* weight,
	float rope_theta,
	int rows,
	int heads,
	int head_dim,
	int pairs,
	int pos0,
	float eps,
	float constant_bias,
	cudaStream_t stream,
	const int* pos0_dev
) {
	if ( rows <= 0 || heads <= 0 ) return;
	dim3 grid( heads, rows );
	dflash_qk_norm_rope_kernel<<<grid, 256, 0, stream >>>(
		x, weight, rope_theta, rows, heads, head_dim, pairs, pos0, eps, constant_bias, pos0_dev );
}

#if defined(USE_ROCM)
#include "../kernels/rocm/dflash_attn_wmma.cuh"
#else
// Split-key attention for the drafter block on CUDA cores (head_dim 128). The scalar kernel above gives every (row, head) its own block that walks all the
// keys serially (64 blocks, 0.6 ms per layer on a 2048-key window); here a block owns one kv head, 32 query slots (row, head-in-group pairs) and a range of
// keys, so each K / V row is loaded once for all the slots of its group and the key range is spread over the SMs. A block keeps an online softmax
// (m, l) and the unnormalized O of its range; dflash_attn_split_reduce merges the ranges of a (row, head) in a fixed order, so the result does not depend
// on scheduling (the draft round is graph-replayed).
constexpr int DFS_HD = 128, DFS_SLOTS = 32, DFS_BK = 32, DFS_WS_STRIDE = DFS_HD + 2;
constexpr int DFS_MAX_ROWS = 16, DFS_MAX_QHEADS = 64, DFS_MAX_SPLIT = 64;
constexpr size_t DFS_SMEM = ( static_cast<size_t>( DFS_SLOTS ) * DFS_HD + static_cast<size_t>( DFS_BK ) * ( DFS_HD + 1 ) + static_cast<size_t>( DFS_SLOTS ) * DFS_BK + 3 * DFS_SLOTS ) * sizeof( float )
	+ static_cast<size_t>( DFS_BK ) * DFS_HD * sizeof( half );

// The key ranges of nkeys keys over base_blocks (kv head, query tile) blocks: about 160 blocks in all, whole 32-key tiles a range. cap (not null):
// the most ranges any key count up to nkeys splits into (a graph's grid, sized for the fullest ring, must hold the ranges of every shorter
// context: 2000 keys split into 63 ranges of 32, the full 2048-slot ring into 33 of 64)
__host__ __device__ inline int dfs_splits( int nkeys, int base_blocks, int* keys_per_split, int* cap = nullptr ) {
	const int ntiles = ( nkeys + DFS_BK - 1 ) / DFS_BK;
	const int ns = MAX( 1, MIN( ( 160 + base_blocks - 1 ) / base_blocks, MIN( ntiles, DFS_MAX_SPLIT ) ) );
	if ( cap != nullptr ) *cap = ns;
	*keys_per_split = ( ( ntiles + ns - 1 ) / ns ) * DFS_BK;
	return ( nkeys + *keys_per_split - 1 ) / *keys_per_split;
}

__global__ __launch_bounds__( 256 )
void dflash_attn_split_kernel(
	const half* __restrict__ q,        // [rows, q_heads, 128]
	const half* __restrict__ kcache,   // [slots, layers, kv_heads, 128]
	const half* __restrict__ vcache,
	float* __restrict__ ws,            // [rows * q_heads][nsplit][130]: m, l, unnormalized O
	int rows, int q_heads, int kv_heads,
	int nctx, int first_ctx, int ring_slots, int ctx_layer,
	int stride_slot, int stride_layer, int stride_head,
	int own_slot, int own_first_row,
	float scale, int nsplit, int keys_per_split, int causal,
	const int* __restrict__ ctx_dev, int base_blocks
) {
	// ctx_dev (graph replays): the context length and first slot come from the device and the split is derived here exactly as
	// dflash_attn_split_launch derives it on the host; the grid carries the most splits the ring can need and the rest mark themselves empty
	if ( ctx_dev != nullptr ) {
		nctx = ctx_dev[0];
		first_ctx = ctx_dev[1];
		nsplit = dfs_splits( nctx + max( rows - own_first_row, 0 ), base_blocks, &keys_per_split );
	}
	const int ws_splits = gridDim.z;   // the workspace stride (equals nsplit on host launches)
	extern __shared__ float dfs_smem[];
	float* sQ = dfs_smem;                                  // [32 slots][128]
	float* sK = sQ + DFS_SLOTS * DFS_HD;                   // [32 keys][129]
	float* sP = sK + DFS_BK * ( DFS_HD + 1 );              // [32 slots][32 keys]
	float* sM = sP + DFS_SLOTS * DFS_BK;
	float* sL = sM + DFS_SLOTS;
	float* sA = sL + DFS_SLOTS;
	half* sV = reinterpret_cast<half*>( sA + DFS_SLOTS );  // [32 keys][128]

	const int G = q_heads / kv_heads;
	const int kvh = blockIdx.x, qtile = blockIdx.y, split = blockIdx.z;
	const int nslots = rows * G;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int nkeys = nctx + ( rows - own_first_row );
	const int k0 = split * keys_per_split;
	const int k1 = min( nkeys, k0 + keys_per_split );
	if ( split >= nsplit ) {
		if ( tid < DFS_SLOTS ) {
			const int qi = qtile * DFS_SLOTS + tid;
			if ( qi < nslots ) {
				float* dst = ws + ( ( static_cast<int64_t>( qi / G ) * q_heads + kvh * G + qi % G ) * ws_splits + split ) * DFS_WS_STRIDE;
				dst[0] = -INFINITY;
				dst[1] = 0.0f;
			}
		}
		return;
	}

	// q: 16-byte loads, all of a thread's issued at once (a loop waited out a load latency per step)
	#pragma unroll
	for ( int t = 0; t < DFS_SLOTS * DFS_HD / 8 / 256; ++t ) {
		const int u = tid + 256 * t, s = u / ( DFS_HD / 8 ), c = u % ( DFS_HD / 8 );
		const int qi = qtile * DFS_SLOTS + s;
		const uint4 v = qi < nslots ? __ldg( reinterpret_cast<const uint4*>( q + ( static_cast<int64_t>( qi / G ) * q_heads + kvh * G + qi % G ) * DFS_HD ) + c )
			: make_uint4( 0, 0, 0, 0 );
		const half2* h = reinterpret_cast<const half2*>( &v );
		#pragma unroll
		for ( int e = 0; e < 4; ++e ) {
			const float2 f = __half22float2( h[e] );
			sQ[s * DFS_HD + c * 8 + 2 * e] = f.x;
			sQ[s * DFS_HD + c * 8 + 2 * e + 1] = f.y;
		}
	}
	if ( tid < DFS_SLOTS ) { sM[tid] = -INFINITY; sL[tid] = 0.0f; sA[tid] = 1.0f; }

	// Key kk maps to a context slot first (a ring), then to the block's own rows
	auto ptr_of = [&] ( const half* base, int kk ) {
		int slot;
		if ( kk < nctx ) {
			slot = first_ctx + kk;
			if ( slot >= ring_slots ) slot -= ring_slots;
		}
		else slot = own_slot + own_first_row + ( kk - nctx );
		return base + static_cast<int64_t>( slot ) * stride_slot + static_cast<int64_t>( ctx_layer ) * stride_layer + static_cast<int64_t>( kvh ) * stride_head;
	};

	const int pv_slot = tid >> 3, pv_d0 = ( tid & 7 ) * 16;   // the PV phase: thread owns 16 dims of one slot
	float o[16];
	#pragma unroll
	for ( int i = 0; i < 16; ++i ) o[i] = 0.0f;

	for ( int kt = k0; kt < k1; kt += DFS_BK ) {
		__syncthreads();
		// the tile's K and V rows: 16-byte loads, all issued before the first is stored
		{
			constexpr int T = DFS_BK * DFS_HD / 8 / 256;
			uint4 kv[T], vv[T];
			#pragma unroll
			for ( int t = 0; t < T; ++t ) {
				const int u = tid + 256 * t, j = u / ( DFS_HD / 8 ), c = u % ( DFS_HD / 8 ), kk = kt + j;
				kv[t] = kk < k1 ? *( reinterpret_cast<const uint4*>( ptr_of( kcache, kk ) ) + c ) : make_uint4( 0, 0, 0, 0 );
				vv[t] = kk < k1 ? *( reinterpret_cast<const uint4*>( ptr_of( vcache, kk ) ) + c ) : make_uint4( 0, 0, 0, 0 );
			}
			#pragma unroll
			for ( int t = 0; t < T; ++t ) {
				const int u = tid + 256 * t, j = u / ( DFS_HD / 8 ), c = u % ( DFS_HD / 8 );
				const half2* h = reinterpret_cast<const half2*>( &kv[t] );
				#pragma unroll
				for ( int e = 0; e < 4; ++e ) {
					const float2 f = __half22float2( h[e] );
					sK[j * ( DFS_HD + 1 ) + c * 8 + 2 * e] = f.x;
					sK[j * ( DFS_HD + 1 ) + c * 8 + 2 * e + 1] = f.y;
				}
				reinterpret_cast<uint4*>( sV )[j * ( DFS_HD / 8 ) + c] = vv[t];
			}
		}
		__syncthreads();
		{
			// Scores: lane = key, warp = 4 slots
			const float* kr = sK + lane * ( DFS_HD + 1 );
			const float* q0 = sQ + warp * 4 * DFS_HD;
			float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
			#pragma unroll 8
			for ( int d = 0; d < DFS_HD; ++d ) {
				const float kv = kr[d];
				a0 = fmaf( q0[d], kv, a0 );
				a1 = fmaf( q0[DFS_HD + d], kv, a1 );
				a2 = fmaf( q0[2 * DFS_HD + d], kv, a2 );
				a3 = fmaf( q0[3 * DFS_HD + d], kv, a3 );
			}
			const int kk = kt + lane;
			const bool valid = kk < k1;
			// causal: an own-row key past the slot's row is masked (slot s holds query row ( qtile * DFS_SLOTS + s ) / G)
			const int own_j = kk - nctx + own_first_row;
			auto ok = [&]( int s ) { return valid && !( causal && kk >= nctx && own_j > ( qtile * DFS_SLOTS + warp * 4 + s ) / G ); };
			// the online softmax of the warp's 4 slots (lane = key): the tile's max over the lanes (exact in any order), each key's weight, and
			// the slot's rescale; the running sum adds the weights in key order below (one thread a slot, as the sums always ran)
			const float sc[4] = { ok( 0 ) ? a0 * scale : -INFINITY, ok( 1 ) ? a1 * scale : -INFINITY, ok( 2 ) ? a2 * scale : -INFINITY, ok( 3 ) ? a3 * scale : -INFINITY };
			#pragma unroll
			for ( int x = 0; x < 4; ++x ) {
				const int slot = warp * 4 + x;
				float mt = sc[x];
				#pragma unroll
				for ( int off = 16; off > 0; off >>= 1 ) mt = fmaxf( mt, __shfl_xor_sync( 0xffffffffu, mt, off ) );
				const float m_old = sM[slot];
				const float m_new = fmaxf( m_old, mt );
				sP[slot * DFS_BK + lane] = m_new == -INFINITY ? 0.0f : expf( sc[x] - m_new );
				__syncwarp();
				if ( lane == 0 ) {
					sA[slot] = m_new == -INFINITY ? 1.0f : ( m_old == -INFINITY ? 0.0f : expf( m_old - m_new ) );
					sM[slot] = m_new;
				}
			}
		}
		__syncthreads();
		if ( tid < DFS_SLOTS ) {
			const float* pr = sP + tid * DFS_BK;
			float l = sL[tid] * sA[tid];
			#pragma unroll
			for ( int j = 0; j < DFS_BK; ++j ) l += pr[j];
			sL[tid] = l;
		}
		{
			const float alpha = sA[pv_slot];
			#pragma unroll
			for ( int i = 0; i < 16; ++i ) o[i] *= alpha;
			const float* pr = sP + pv_slot * DFS_BK;
			for ( int j = 0; j < DFS_BK; ++j ) {
				const float p = pr[j];
				const half2* vp = reinterpret_cast<const half2*>( sV + j * DFS_HD + pv_d0 );
				#pragma unroll
				for ( int c = 0; c < 8; ++c ) {
					const float2 v = __half22float2( vp[c] );
					o[2 * c] = fmaf( p, v.x, o[2 * c] );
					o[2 * c + 1] = fmaf( p, v.y, o[2 * c + 1] );
				}
			}
		}
	}

	__syncthreads();   // the last tile's running sums
	const int qi = qtile * DFS_SLOTS + pv_slot;
	if ( qi < nslots ) {
		float* dst = ws + ( ( static_cast<int64_t>( qi / G ) * q_heads + kvh * G + qi % G ) * ws_splits + split ) * DFS_WS_STRIDE;
		if ( ( tid & 7 ) == 0 ) { dst[0] = sM[pv_slot]; dst[1] = sL[pv_slot]; }
		#pragma unroll
		for ( int i = 0; i < 16; ++i ) dst[2 + pv_d0 + i] = o[i];
	}
}

// Merges the partials of one (row, head) in split order: grid (q_heads, rows), 128 threads. ws_splits: the split launch's grid depth (the workspace
// stride); ctx_dev (graph replays): only the splits the context fills are read (the rest are empty), derived as the split kernel derives them. The
// partials of 8 splits are loaded at once (a split at a time, the loop waited out a load latency per split of the grid sized for the whole ring)
__global__ void dflash_attn_split_reduce( const float* __restrict__ ws, half* __restrict__ out, int q_heads, int ws_splits, const int* __restrict__ ctx_dev,
	int own_first_row, int base_blocks ) {
	const int head = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
	const float* base = ws + ( static_cast<int64_t>( row ) * q_heads + head ) * ws_splits * DFS_WS_STRIDE;
	int kps = 0;
	const int n = ctx_dev != nullptr ? MIN( ws_splits, dfs_splits( ctx_dev[0] + max( static_cast<int>( gridDim.y ) - own_first_row, 0 ), base_blocks, &kps ) ) : ws_splits;
	float m_acc = -INFINITY, l_acc = 0.0f, o_acc = 0.0f;
	for ( int c0 = 0; c0 < n; c0 += 8 ) {
		float mc[8], lc[8], oc[8];
		#pragma unroll
		for ( int u = 0; u < 8; ++u ) {
			const float* p = base + static_cast<int64_t>( MIN( c0 + u, n - 1 ) ) * DFS_WS_STRIDE;
			mc[u] = p[0];
			lc[u] = p[1];
			oc[u] = p[2 + d];
		}
		#pragma unroll
		for ( int u = 0; u < 8; ++u ) {
			if ( c0 + u >= n || lc[u] == 0.0f ) continue;
			const float m_new = fmaxf( m_acc, mc[u] );
			const float alpha = m_acc == -INFINITY ? 0.0f : expf( m_acc - m_new );
			const float beta = expf( mc[u] - m_new );
			o_acc = fmaf( alpha, o_acc, beta * oc[u] );
			l_acc = fmaf( alpha, l_acc, beta * lc[u] );
			m_acc = m_new;
		}
	}
	out[( static_cast<int64_t>( row ) * q_heads + head ) * DFS_HD + d] = __float2half_rn( l_acc > 0.0f ? o_acc / l_acc : 0.0f );
}

static bool dflash_attn_split_launch(
	const half* q, const half* kcache, const half* vcache, half* out,
	int rows, int q_heads, int kv_heads, int head_dim,
	int nctx, int first_ctx, int ring_slots, int ctx_layer,
	int stride_slot, int stride_layer, int stride_head, int own_slot, int own_first_row, int causal, cudaStream_t stream, const int* ctx_dev = nullptr
) {
	if ( head_dim != DFS_HD || kv_heads <= 0 || q_heads % kv_heads != 0 || rows > DFS_MAX_ROWS || q_heads > DFS_MAX_QHEADS ) return false;
	const int G = q_heads / kv_heads;
	const int qtiles = ( rows * G + DFS_SLOTS - 1 ) / DFS_SLOTS;
	if ( ctx_dev != nullptr ) nctx = ring_slots;   // graph replays: size the grid for the fullest window the ring holds
	const int nkeys = nctx + MAX( rows - own_first_row, 0 );
	if ( nkeys < 1 ) return false;
	const int base_blocks = kv_heads * qtiles;
	int keys_per_split = 0, cap = 0;
	const int nsplit = dfs_splits( nkeys, base_blocks, &keys_per_split, &cap );
	// graph replays derive the ranges from the device's context length: the grid holds the most any context fills
	const int grid_splits = ctx_dev != nullptr ? cap : nsplit;
	// the split partials, sized for the most rows, heads and splits a launch takes, from the device's arena
	float* const ws = static_cast<float*>( engine::core::scratch( "dflash.attn_partials",
		static_cast<size_t>( DFS_MAX_ROWS ) * DFS_MAX_QHEADS * DFS_MAX_SPLIT * DFS_WS_STRIDE * sizeof( float ) ) );
	dflash_attn_split_kernel<<<dim3( kv_heads, qtiles, grid_splits ), 256, DFS_SMEM, stream>>>(
		q, kcache, vcache, ws, rows, q_heads, kv_heads, nctx, first_ctx, ring_slots, ctx_layer,
		stride_slot, stride_layer, stride_head, own_slot, own_first_row, rsqrtf( static_cast<float>( head_dim ) ), nsplit, keys_per_split, causal, ctx_dev, base_blocks );
	dflash_attn_split_reduce<<<dim3( q_heads, rows ), DFS_HD, 0, stream>>>( ws, out, q_heads, grid_splits, ctx_dev, own_first_row, base_blocks );
	return true;
}
#endif

void dflash_attn_scalar(
	const half* q, const half* kcache, const half* vcache, half* out,
	int rows, int q_heads, int kv_heads, int head_dim,
	int nctx, int first_ctx, int ring_slots, int ctx_layer,
	int stride_slot, int stride_layer, int stride_head,
	int own_slot,
	int own_first_row,
	cudaStream_t stream,
	int causal
) {
	if ( rows <= 0 || q_heads <= 0 ) return;
	const int nkeys = nctx + MAX( rows - own_first_row, 0 );
	const float scale = rsqrtf( static_cast<float>( head_dim ) );
	dim3 grid( q_heads, rows );
	const size_t smem = static_cast<size_t>( nkeys + ( 128 >> 5 ) * head_dim ) * sizeof( float );
	dflash_attn_kernel<<<grid, 128, smem, stream >>>(
		q, kcache, vcache, out, rows, q_heads, kv_heads, head_dim,
		nctx, first_ctx, ring_slots, ctx_layer, stride_slot, stride_layer, stride_head,
		own_slot, own_first_row, scale, causal );
}

void dflash_attn(
	const half* q, const half* kcache, const half* vcache, half* out,
	int rows, int q_heads, int kv_heads, int head_dim,
	int nctx, int first_ctx, int ring_slots, int ctx_layer,
	int stride_slot, int stride_layer, int stride_head,
	int own_slot,
	int own_first_row,
	cudaStream_t stream,
	int causal,
	const int* ctx_dev
) {
	if ( rows <= 0 || q_heads <= 0 ) return;
#if defined(USE_ROCM)
	ENGINE_ASSERT( ctx_dev == nullptr, "dflash_attn: device-side context arguments are CUDA only" );
	// RDNA3: the WMMA kernel (the scalar one spends 0.8 ms per layer on a 2048-key window); it has no causal block
	if ( !causal && ( head_dim == 128 || head_dim == 256 ) && kv_heads > 0 && q_heads % kv_heads == 0 && rows <= 16 && q_heads <= 64 ) {
		if ( head_dim == 128 ) dflash_attn_wmma_launch<128>( q, kcache, vcache, out, rows, q_heads, kv_heads, nctx, first_ctx, ring_slots, ctx_layer, stride_slot, stride_layer, stride_head, own_slot, own_first_row, stream );
		else dflash_attn_wmma_launch<256>( q, kcache, vcache, out, rows, q_heads, kv_heads, nctx, first_ctx, ring_slots, ctx_layer, stride_slot, stride_layer, stride_head, own_slot, own_first_row, stream );
		return;
	}
#else
	if ( ( ctx_dev != nullptr || !engine::runtime::options().dflash_attn_scalar ) && dflash_attn_split_launch( q, kcache, vcache, out, rows, q_heads, kv_heads, head_dim, nctx, first_ctx, ring_slots, ctx_layer,
		stride_slot, stride_layer, stride_head, own_slot, own_first_row, causal, stream, ctx_dev ) ) return;
	ENGINE_ASSERT( ctx_dev == nullptr, "dflash_attn: device-side context arguments need the split kernel's shapes" );
#endif
	dflash_attn_scalar( q, kcache, vcache, out, rows, q_heads, kv_heads, head_dim, nctx, first_ctx, ring_slots, ctx_layer,
		stride_slot, stride_layer, stride_head, own_slot, own_first_row, stream, causal );
}

bool dflash_f16_gemv_splitk_ok( int m, int k ) {
	return m >= 1 && m <= 8 && k % 32 == 0 && k <= 6144;
}

namespace {
template <typename OutT>
void splitk_launch( const half* w, const half* x, OutT* out, int m, int n, int k, cudaStream_t stream ) {
	ENGINE_ASSERT( dflash_f16_gemv_splitk_ok( m, k ) && n >= 1, "dflash_f16_gemv_splitk: m 1..8, k a multiple of 32 up to 6144" );
	const int blocks = ( n + 1 ) / 2, per = ( k + 1023 ) / 1024;   // a quarter of k in chunks of 8 over 32 lanes
	auto launch = [&]( auto kern ) { kern<<<blocks, 256, 0, stream>>>( w, x, out, n, k, m ); };
	if ( m <= 4 ) {
		switch ( per ) {
			case 1: launch( dflash_f16_gemv_splitk_kernel<4, 1, OutT> ); break;
			case 2: launch( dflash_f16_gemv_splitk_kernel<4, 2, OutT> ); break;
			case 3: launch( dflash_f16_gemv_splitk_kernel<4, 3, OutT> ); break;
			case 4: launch( dflash_f16_gemv_splitk_kernel<4, 4, OutT> ); break;
			case 5: launch( dflash_f16_gemv_splitk_kernel<4, 5, OutT> ); break;
			default: launch( dflash_f16_gemv_splitk_kernel<4, 6, OutT> ); break;
		}
	}
	else {
		switch ( per ) {
			case 1: launch( dflash_f16_gemv_splitk_kernel<8, 1, OutT> ); break;
			case 2: launch( dflash_f16_gemv_splitk_kernel<8, 2, OutT> ); break;
			case 3: launch( dflash_f16_gemv_splitk_kernel<8, 3, OutT> ); break;
			case 4: launch( dflash_f16_gemv_splitk_kernel<8, 4, OutT> ); break;
			case 5: launch( dflash_f16_gemv_splitk_kernel<8, 5, OutT> ); break;
			default: launch( dflash_f16_gemv_splitk_kernel<8, 6, OutT> ); break;
		}
	}
}
}   // namespace

void dflash_f16_gemv_splitk( const half* w, const half* x, half* out, int m, int n, int k, cudaStream_t stream ) {
	splitk_launch( w, x, out, m, n, k, stream );
}

void dflash_f16_gemv_splitk_f32( const half* w, const half* x, float* out, int m, int n, int k, cudaStream_t stream ) {
	splitk_launch( w, x, out, m, n, k, stream );
}

void dflash_f16_gemv_nt(
	const half* w, const half* x, half* out, int m, int n, int k, cudaStream_t stream
) {
	ENGINE_ASSERT( m >= 1 && n >= 1 && k >= 1, "dflash_f16_gemv_nt: degenerate shape" );
	const int threads = 256;
	const int warps = threads >> 5;
	if ( m <= 16 && k % 8 == 0 ) {
		const int blocks = ( n + warps - 1 ) / warps;
		const bool narrow = n < 2048;   // too few warps to hide a load each
		if ( m <= 4 && !narrow ) dflash_f16_gemv_skinny_kernel<4, false><<<blocks, threads, 0, stream>>>( w, x, out, n, k, m );
		else if ( m <= 4 ) dflash_f16_gemv_skinny_kernel<4, true><<<blocks, threads, 0, stream>>>( w, x, out, n, k, m );
		else if ( m <= 8 ) dflash_f16_gemv_skinny_kernel<8, true><<<blocks, threads, 0, stream>>>( w, x, out, n, k, m );
		else dflash_f16_gemv_skinny_kernel<16, true><<<blocks, threads, 0, stream>>>( w, x, out, n, k, m );
		return;
	}
	const int64_t warps_needed = static_cast<int64_t>( m ) * n;
	dflash_f16_gemv_nt_kernel<<<static_cast<int>( ( warps_needed + warps - 1 ) / warps ), threads, 0, stream >>>(
		w, x, out, n, k, m );
}

void dflash_f16_rows( const DFlashRowsProj* proj, int count, const half* x, int m, int k, bool swiglu, cudaStream_t stream ) {
	ENGINE_ASSERT( count >= 1 && count <= kDFlashRowsMax && m >= 1 && m <= 8 && k % 8 == 0 && ( !swiglu || ( count == 2 && proj[0].n == proj[1].n ) ),
		"dflash_f16_rows: shape" );
	// the k split: a warp's 32 chunks of 8 halves at least (k 512: one warp a group, 8 groups a block)
	const int wpc = k >= 2048 ? 8 : k >= 1024 ? 4 : k >= 512 ? 2 : 1;
	constexpr int CPB = 4;
	DFlashRowsArgs a{};
	a.count = swiglu ? 1 : count;
	// columns a block: 8 / wpc groups of CPB (SwiGLU: 2 of each side, the same 4 accumulated columns a group)
	const int per_block = ( 8 / wpc ) * ( swiglu ? 2 : CPB );
	int blocks = 0;
	for ( int i = 0; i < a.count; ++i ) {
		a.w[i] = proj[i].w;
		a.out[i] = proj[i].out;
		a.n[i] = proj[i].n;
		a.blk0[i] = blocks;
		blocks += ( proj[i].n + per_block - 1 ) / per_block;
	}
	a.blk0[a.count] = blocks;
	if ( swiglu ) {
		a.w[1] = proj[1].w;
		switch ( wpc ) {
			case 8: dflash_f16_rows_kernel<8, 2, true><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
			case 4: dflash_f16_rows_kernel<4, 2, true><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
			case 2: dflash_f16_rows_kernel<2, 2, true><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
			default: dflash_f16_rows_kernel<1, 2, true><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
		}
		return;
	}
	switch ( wpc ) {
		case 8: dflash_f16_rows_kernel<8, CPB, false><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
		case 4: dflash_f16_rows_kernel<4, CPB, false><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
		case 2: dflash_f16_rows_kernel<2, CPB, false><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
		default: dflash_f16_rows_kernel<1, CPB, false><<<blocks, 256, 0, stream>>>( a, x, m, k ); break;
	}
}

struct DFlashGatherArgs {
	uint4* dst[kDFlashGatherMax];
	const uint4* src[kDFlashGatherMax];
	unsigned n16[kDFlashGatherMax];
	int count;
};
__global__ __launch_bounds__( 256 )
void dflash_gather_kernel( const DFlashGatherArgs a ) {
	for ( int c = 0; c < a.count; ++c ) {
		for ( unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < a.n16[c]; i += gridDim.x * blockDim.x ) a.dst[c][i] = a.src[c][i];
	}
}

bool dflash_gather( const DFlashCopy* copies, int count, cudaStream_t stream ) {
	if ( count < 1 || count > kDFlashGatherMax ) return false;
	DFlashGatherArgs a{};
	a.count = count;
	size_t most = 0;
	for ( int c = 0; c < count; ++c ) {
		if ( ( reinterpret_cast<uintptr_t>( copies[c].dst ) | reinterpret_cast<uintptr_t>( copies[c].src ) | copies[c].bytes ) % 16 != 0 ) return false;
		a.dst[c] = static_cast<uint4*>( copies[c].dst );
		a.src[c] = static_cast<const uint4*>( copies[c].src );
		a.n16[c] = static_cast<unsigned>( copies[c].bytes / 16 );
		most = MAX( most, copies[c].bytes / 16 );
	}
	const int blocks = static_cast<int>( MIN( size_t( 80 ), ( most + 255 ) / 256 ) );
	dflash_gather_kernel<<<MAX( blocks, 1 ), 256, 0, stream>>>( a );
	return true;
}

void dflash_rmsnorm_residual(
	const pod::TensorView& x,
	const pod::TensorView& residual_in,
	const pod::TensorView& weight,
	pod::TensorView& normed_out,
	pod::TensorView& residual_out,
	int rows,
	float eps,
	float constant_bias,
	cudaStream_t stream
) {
	const int hidden = x.shape[1];
	if ( hidden == 2048 || hidden == 2560 || hidden == 4096 ) {
		// the drafters' hiddens (Qwen4-35B-A3B, Flash-Next, GLM): 8, 10 or 16 elements a thread in registers
		const float* rin = ( residual_in.data != nullptr ) ? residual_in.ptr<const float>() : nullptr;
		const half* w = ( weight.data != nullptr ) ? weight.ptr<const half>() : nullptr;
		#define DFLASH_NORM_REG( PER ) do { \
			if ( x.dtype == pod::DType::FP32 ) dflash_rmsnorm_residual_reg_kernel<float, PER><<<rows, 256, 0, stream>>>( x.ptr<const float>(), rin, w, \
				normed_out.ptr<half>(), residual_out.ptr<float>(), hidden, eps, constant_bias ); \
			else dflash_rmsnorm_residual_reg_kernel<half, PER><<<rows, 256, 0, stream>>>( x.ptr<const half>(), rin, w, normed_out.ptr<half>(), \
				residual_out.ptr<float>(), hidden, eps, constant_bias ); \
		} while ( 0 )
		if ( hidden == 2048 ) DFLASH_NORM_REG( 8 );
		else if ( hidden == 2560 ) DFLASH_NORM_REG( 10 );
		else DFLASH_NORM_REG( 16 );
		#undef DFLASH_NORM_REG
		return;
	}
	// The sublayer output arrives as FP32 whenever it can exceed FP16's 65504 ceiling. The drafter's
	// post-attention conv multiplies o_proj, which already peaks past 15000, so a single element
	// overflowed to inf and the next dot product turned that into NaN across a whole row.
	if ( x.dtype == pod::DType::FP32 ) {
		dflash_rmsnorm_residual_kernel<float><<<rows, 256, 0, stream >>>(
			x.ptr<const float>(),
			( residual_in.data != nullptr ) ? residual_in.ptr<const float>() : nullptr,
			( weight.data != nullptr ) ? weight.ptr<const half>() : nullptr,
			normed_out.ptr<half>(),
			residual_out.ptr<float>(),
			hidden, eps, constant_bias );
		return;
	}
	dflash_rmsnorm_residual_kernel<half><<<rows, 256, 0, stream >>>(
		x.ptr<const half>(),
		( residual_in.data != nullptr ) ? residual_in.ptr<const float>() : nullptr,
		( weight.data != nullptr ) ? weight.ptr<const half>() : nullptr,
		normed_out.ptr<half>(),
		residual_out.ptr<float>(),
		hidden, eps, constant_bias );
}


// Widen an FP16 sublayer output before it can overflow. The drafter's residual is FP32, but the
// tensors that feed it were FP16, so a value past 65504 became inf before the norm ever saw it.
__global__ void dflash_h2f_kernel( float* __restrict__ out, const half* __restrict__ in, int n ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i < n ) out[i] = __half2float( in[i] );
}

void dflash_h2f( const half* in, float* out, int n, cudaStream_t stream ) {
	if ( n <= 0 ) return;
	const int threads = 256;
	dflash_h2f_kernel<<<( n + threads - 1 ) / threads, threads, 0, stream >>>( out, in, n );
}

__global__ void dflash_scale_f32_kernel( float* __restrict__ x, int n, float s ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i < n ) x[i] *= s;
}

void dflash_scale_f32( float* x, int n, float s, cudaStream_t stream ) {
	if ( n <= 0 ) return;
	dflash_scale_f32_kernel<<<( n + 255 ) / 256, 256, 0, stream>>>( x, n, s );
}

// out[0] = the anchor, out[1 + i] = the best candidate of block row 1 + i (ix rows of k candidates, best first)
__global__ void dflash_argmax_draft_kernel( const int* __restrict__ ix, int k, const int* __restrict__ anchor, int* __restrict__ out, int rows ) {
	const int i = threadIdx.x;
	if ( i == 0 ) out[0] = *anchor;
	if ( i < rows ) out[1 + i] = ix[static_cast<size_t>( 1 + i ) * k];
}

void dflash_argmax_draft( const int* ix, int k, const int* d_anchor, int* out, int rows, cudaStream_t stream ) {
	dflash_argmax_draft_kernel<<<1, 32, 0, stream>>>( ix, k, d_anchor, out, rows );
}

// Copies a [rows, src_cols] slice into columns [col0, col0 + src_cols) of a [rows, dst_cols] matrix.
__global__ void dflash_place_cols_kernel( half* __restrict__ dst, const half* __restrict__ src,
	int rows, int dst_cols, int src_cols, int col0 ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i >= rows * src_cols ) return;
	const int r = i / src_cols;
	const int c = i - r * src_cols;
	dst[static_cast<size_t>( r ) * dst_cols + col0 + c] = src[i];
}

void dflash_place_cols( half* dst, const half* src, int rows, int dst_cols, int src_cols, int col0, cudaStream_t stream ) {
	const int n = rows * src_cols;
	if ( n <= 0 ) return;
	const int threads = 256;
	dflash_place_cols_kernel<<<( n + threads - 1 ) / threads, threads, 0, stream >>>( dst, src, rows, dst_cols, src_cols, col0 );
}

void dflash2_dynconv(
	const pod::TensorView& x,
	const pod::TensorView& dyn,
	const pod::TensorView& base,
	pod::TensorView& out,
	int group_size,
	bool accumulate,
	cudaStream_t stream
) {
	int bsz = ( x.ndim == 3 ) ? x.shape[0] : 1;
	int seqlen = ( x.ndim == 3 ) ? x.shape[1] : x.shape[0];
	int hidden = x.shape[x.ndim - 1];
	int taps = ( base.ndim >= 2 ) ? base.shape[0] : 2;

	int groups = hidden / group_size;
	int64_t ds_b = static_cast<int64_t>( seqlen ) * taps * groups;
	int64_t ds_t = taps * groups;
	int64_t ds_k = groups;
	int64_t ds_g = 1;

	dim3 grid( ( hidden + DYNCONV_THREADS - 1 ) / DYNCONV_THREADS, seqlen, bsz );

	// The dynamic coefficients are FP32 in the engine (bb_coef_*_ are FP32, and dflash_conv_side_split
	// writes floats). Dispatching on x/out dtype alone picked the <half, half, half> instantiation and
	// called dyn.ptr<const half>(), reinterpreting FP32 coefficients as FP16 garbage.
	const bool x_f32 = ( x.dtype == pod::DType::FP32 );
	const bool o_f32 = ( out.dtype == pod::DType::FP32 );
	ENGINE_ASSERT( !( x_f32 ^ o_f32 ), "dflash2_dynconv: x and out must share a dtype" );
	ENGINE_ASSERT( base.dtype == pod::DType::FP16, "dflash2_dynconv: base kernel must be FP16" );
	if ( x_f32 ) {
		if ( accumulate ) {
			dflash2_dynconv_kernel<float, float, half, float, true><<<grid, DYNCONV_THREADS, 0, stream>>>(
				x.ptr<const float>(), dyn.ptr<const float>(), base.ptr<const half>(),
				out.ptr<float>(), seqlen, hidden, group_size, taps,
				ds_b, ds_t, ds_k, ds_g
			);
		}
		else {
			dflash2_dynconv_kernel<float, float, half, float, false><<<grid, DYNCONV_THREADS, 0, stream>>>(
				x.ptr<const float>(), dyn.ptr<const float>(), base.ptr<const half>(),
				out.ptr<float>(), seqlen, hidden, group_size, taps,
				ds_b, ds_t, ds_k, ds_g
			);
		}
	}
	else {
		if ( accumulate ) {
			dflash2_dynconv_kernel<half, float, half, half, true><<<grid, DYNCONV_THREADS, 0, stream>>>(
				x.ptr<const half>(), dyn.ptr<const float>(), base.ptr<const half>(),
				out.ptr<half>(), seqlen, hidden, group_size, taps,
				ds_b, ds_t, ds_k, ds_g
			);
		}
		else {
			dflash2_dynconv_kernel<half, float, half, half, false><<<grid, DYNCONV_THREADS, 0, stream>>>(
				x.ptr<const half>(), dyn.ptr<const float>(), base.ptr<const half>(),
				out.ptr<half>(), seqlen, hidden, group_size, taps,
				ds_b, ds_t, ds_k, ds_g
			);
		}
	}
}

void dflash_qkv_rope_store( half* q, const half* q_norm, int q_heads, const half* k, const half* k_norm, const half* v, int kv_heads, int head_dim, int pairs, int rows,
	float rope_theta, int pos0, const int* pos0_dev, float eps, float constant_bias, half* kcache, half* vcache, int slot0, int layer, int stride_slot, int stride_layer,
	int ring, cudaStream_t stream ) {
	ENGINE_ASSERT( head_dim <= 128, "dflash_qkv_rope_store: head_dim at most 128" );
	if ( rows <= 0 ) return;
	dflash_qkv_rope_store_kernel<<<dim3( q_heads + 2 * kv_heads, rows ), 256, 0, stream>>>( q, q_norm, q_heads, k, k_norm, v, kv_heads, head_dim, pairs, rope_theta, pos0,
		pos0_dev, eps, constant_bias, kcache, vcache, slot0, layer, stride_slot, stride_layer, ring );
}

void dflash2_dynconv_proj( const void* x, bool x_f32, const half* proj, int side, const half* base, void* out, bool out_f32, int rows, int hidden,
	int group_size, int taps, cudaStream_t stream ) {
	const int groups = hidden / group_size;
	const half* dyn = proj + static_cast<size_t>( side ) * taps * groups;
	const int64_t ds_t = 2LL * taps * groups, ds_k = groups, ds_g = 1, ds_b = static_cast<int64_t>( rows ) * ds_t;
	const dim3 grid( ( hidden + DYNCONV_THREADS - 1 ) / DYNCONV_THREADS, rows, 1 );
	ENGINE_ASSERT( !( x_f32 && !out_f32 ), "dflash2_dynconv_proj: FP32 x needs an FP32 out" );
	if ( x_f32 )
		dflash2_dynconv_kernel<float, half, half, float, false><<<grid, DYNCONV_THREADS, 0, stream>>>( static_cast<const float*>( x ), dyn, base, static_cast<float*>( out ),
			rows, hidden, group_size, taps, ds_b, ds_t, ds_k, ds_g );
	else if ( out_f32 )
		dflash2_dynconv_kernel<half, half, half, float, false><<<grid, DYNCONV_THREADS, 0, stream>>>( static_cast<const half*>( x ), dyn, base, static_cast<float*>( out ),
			rows, hidden, group_size, taps, ds_b, ds_t, ds_k, ds_g );
	else
		dflash2_dynconv_kernel<half, half, half, half, false><<<grid, DYNCONV_THREADS, 0, stream>>>( static_cast<const half*>( x ), dyn, base, static_cast<half*>( out ),
			rows, hidden, group_size, taps, ds_b, ds_t, ds_k, ds_g );
}

void dflash2_selector_walk(
	const float* unary,
	const int* cands,
	const half* gate,
	const half* pred_cb,
	const half* succ_cb,
	const int* anchor,
	int* out_tokens,
	float* conf,
	int bsz,
	int rows,
	int k,
	int rank,
	cudaStream_t stream,
	const WalkStage* stage
) {
	if ( bsz <= 0 || rows <= 0 ) return;
	ENGINE_ASSERT( stage == nullptr || ( k <= 32 && bsz == 1 ), "dflash2_selector_walk: a staged walk takes one block of at most 32 candidates per row" );
	size_t smem = ( rank + k ) * sizeof( float );
	dim3 grid( bsz, 1 );
	dflash2_selector_walk_kernel<<<grid, WALK_THREADS, smem, stream>>>(
		unary, cands, gate, pred_cb, succ_cb, anchor, out_tokens, conf, rows, k, rank, stage ? *stage : WalkStage{}
	);
}

// One block per staged row: blocks 0..n-1 copy candidate j's two rows, block n the anchor's predecessor row (when this shard holds it)
__global__ void dflash2_stage_book_rows_kernel( const int4* __restrict__ pred_cb, const int4* __restrict__ succ_cb, int book_off, int book_cols,
	const int* __restrict__ cand, int n, int anchor, int4* __restrict__ stage, int vecs ) {
	const int j = blockIdx.x;
	const int id = j < n ? cand[j] : anchor;
	const int local = id - book_off;
	const bool own = local >= 0 && local < book_cols;
	if ( j == n && !own ) return;
	const int64_t book = static_cast<int64_t>( n + 1 ) * vecs;   // the predecessor rows, then the successor rows
	for ( int v = threadIdx.x; v < vecs; v += blockDim.x ) {
		// a candidate outside the shard cannot happen (the head's local top-k is its own shard); zeros keep a broken one finite
		stage[static_cast<int64_t>( j ) * vecs + v] = own ? pred_cb[static_cast<int64_t>( local ) * vecs + v] : make_int4( 0, 0, 0, 0 );
		if ( j < n ) stage[book + static_cast<int64_t>( j ) * vecs + v] = own ? succ_cb[static_cast<int64_t>( local ) * vecs + v] : make_int4( 0, 0, 0, 0 );
	}
}

void dflash2_stage_book_rows( const half* pred_cb, const half* succ_cb, int book_off, int book_cols, const int* cand, int n, int anchor, half* stage, int rank,
	cudaStream_t stream ) {
	ENGINE_ASSERT( rank % 8 == 0, "dflash2_stage_book_rows: the selector rank is a multiple of 8" );
	const int vecs = rank / 8;
	dflash2_stage_book_rows_kernel<<<n + 1, MIN( vecs, 256 ), 0, stream>>>( reinterpret_cast<const int4*>( pred_cb ), reinterpret_cast<const int4*>( succ_cb ),
		book_off, book_cols, cand, n, anchor, reinterpret_cast<int4*>( stage ), vecs );
}

void dflash2_topk(
	const half* logits,
	int bsz,
	int rows,
	int vocab,
	int k,
	float* values,
	int* indices,
	float scale,
	float softcap,
	cudaStream_t stream
) {
	if ( bsz <= 0 || rows <= 0 ) return;
	int E = 16;
	// Each block covers TOPK_THREADS * E columns: LOADS = E/VEC loads of SPAN = TOPK_THREADS*VEC.
	int splits = ( vocab + TOPK_THREADS * E - 1 ) / ( TOPK_THREADS * E );
	int num_rows = bsz * rows;
	int64_t stride_b = static_cast<int64_t>( rows ) * vocab;
	int64_t stride_r = vocab;

	// the blocks' partial top-k and the rows' completion counters, from the device's arena
	const size_t capacity = static_cast<size_t>( num_rows ) * splits * k;
	float* const s_part_v = static_cast<float*>( engine::core::scratch( "dflash.topk_values", capacity * sizeof( float ) ) );
	int* const s_part_ix = static_cast<int*>( engine::core::scratch( "dflash.topk_ids", capacity * sizeof( int ) ) );
	int* const s_counters = static_cast<int*>( engine::core::scratch( "dflash.topk_counters", static_cast<size_t>( num_rows ) * sizeof( int ) ) );

	CUDA_CHECK( cudaMemsetAsync( s_counters, 0, num_rows * sizeof( int ), stream ) );

	dflash2_topk_kernel<half, 16, 16><<<num_rows * splits, TOPK_THREADS, 0, stream>>>(
		logits, stride_b, stride_r, rows, splits, vocab, scale, softcap,
		s_part_v, s_part_ix, s_counters, values, indices, 0
	);
}

// Per row of a vocabulary shard: the max of the real columns and the sum of exp( x - max ), online, so the ranks' partials combine
// on the host into the log-sum-exp over the whole vocabulary (logprobs).
__global__ void logits_lse_shard_kernel( const half* __restrict__ logits, int row_stride, int columns, float* __restrict__ out ) {
	const half* x = logits + static_cast<size_t>( blockIdx.x ) * row_stride;
	float m = -INFINITY, sum = 0.0f;
	for ( int c = threadIdx.x; c < columns; c += blockDim.x ) {
		const float v = __half2float( x[c] );
		if ( v > m ) { sum = sum * __expf( m - v ) + 1.0f; m = v; }
		else sum += __expf( v - m );
	}
	__shared__ float sm[256], ss[256];
	sm[threadIdx.x] = m;
	ss[threadIdx.x] = sum;
	__syncthreads();
	for ( int w = blockDim.x / 2; w > 0; w >>= 1 ) {
		if ( threadIdx.x < w ) {
			const float m2 = sm[threadIdx.x + w], s2 = ss[threadIdx.x + w], m1 = sm[threadIdx.x], s1 = ss[threadIdx.x];
			const float mm = fmaxf( m1, m2 );
			sm[threadIdx.x] = mm;
			ss[threadIdx.x] = ( m1 == -INFINITY ? 0.0f : s1 * __expf( m1 - mm ) ) + ( m2 == -INFINITY ? 0.0f : s2 * __expf( m2 - mm ) );
		}
		__syncthreads();
	}
	if ( threadIdx.x == 0 ) {
		out[2 * blockIdx.x] = sm[0];
		out[2 * blockIdx.x + 1] = ss[0];
	}
}

namespace {

__global__ void shard_argmax_pack_kernel( const int* __restrict__ idx, const float* __restrict__ val, half* __restrict__ row, int rank, int width ) {
	const int i = threadIdx.x;
	if ( i >= width ) return;
	const int id = idx[0];
	float v = 0.0f;
	if ( i == 3 * rank ) v = val[0];
	else if ( i == 3 * rank + 1 ) v = static_cast<float>( id >> 11 );
	else if ( i == 3 * rank + 2 ) v = static_cast<float>( id & 2047 );
	row[i] = __float2half_rn( v );
}

__global__ void shard_argmax_pick_kernel( const half* __restrict__ row, int ranks, int* __restrict__ tok, int* __restrict__ out, int step ) {
	if ( threadIdx.x != 0 ) return;
	int best = -1;
	float best_val = 0.0f;
	for ( int r = 0; r < ranks; ++r ) {
		const float v = __half2float( row[3 * r] );
		const int id = ( static_cast<int>( __half2float( row[3 * r + 1] ) ) << 11 ) | static_cast<int>( __half2float( row[3 * r + 2] ) );
		if ( best < 0 || v > best_val || ( v == best_val && id < best ) ) { best = id; best_val = v; }
	}
	tok[0] = best;
	out[step] = best;
}

} // namespace

void shard_argmax_pack( const int* idx, const float* val, backend::half_t* row, int rank, int width, cudaStream_t stream ) {
	shard_argmax_pack_kernel<<<1, 128, 0, stream>>>( idx, val, reinterpret_cast<half*>( row ), rank, width );
}

void shard_argmax_pick( const backend::half_t* row, int ranks, int* tok, int* out, int step, cudaStream_t stream ) {
	shard_argmax_pick_kernel<<<1, 32, 0, stream>>>( reinterpret_cast<const half*>( row ), ranks, tok, out, step );
}

void logits_lse_shard( const half* logits, int rows, int row_stride, int columns, float* out, cudaStream_t stream ) {
	if ( rows <= 0 || columns <= 0 ) return;
	logits_lse_shard_kernel<<<rows, 256, 0, stream>>>( logits, row_stride, columns, out );
	CUDA_CHECK( cudaGetLastError() );
}

void dflash2_topk_shard(
	const half* logits,
	int rows,
	int row_stride,
	int columns,
	int k,
	float* values,
	int* indices,
	int index_offset,
	float* part_v,
	int* part_ix,
	int* counters,
	cudaStream_t stream
) {
if ( rows <= 0 || columns <= 0 ) return;
	// Each block covers TOPK_THREADS * 16 columns; see dflash2_topk.
	const int splits = ( columns + TOPK_THREADS * 16 - 1 ) / ( TOPK_THREADS * 16 );
	// The kernel is two-phase with a completion counter per row; the finishing block resets it, so
	// zeroing once here is enough and keeps the call free of host-side state between replays.
	CUDA_CHECK( cudaMemsetAsync( counters, 0, rows * sizeof( int ), stream ) );

	dflash2_topk_kernel<half, 16, 16><<<rows * splits, TOPK_THREADS, 0, stream>>>(
		logits, static_cast<int64_t>( rows ) * row_stride, row_stride, rows, splits, columns,
		1.0f, 0.0f, part_v, part_ix, counters, values, indices, index_offset
	);
	(void) k;
}

// Merge the per-rank local top-k into one global top-k, per row.
//
// The local top-k of a row is a superset of the global top-k of the same row restricted to that
// shard, so merging tp_size * k candidates is exact, not a heuristic: no token outside the union
// can be in the global top-k. This is what removes gather_logits -- only k values and k indices per
// rank cross the interconnect instead of the whole vocabulary.
//
// Tie-break: higher value wins, then lower global token id. Deterministic and identical on every
// rank, which matters because the lattice walk and the rejection sampler must see one ordering.
template <int K_T>
__global__ void dflash2_topk_merge_kernel(
	const float* __restrict__ part_vals,   // [tp_size, rows, k]
	const int* __restrict__ part_ix,      // [tp_size, rows, k]
	const int tp_size,
	const int rows,
	const int k,
	float* __restrict__ out_vals,         // [rows, k]
	int* __restrict__ out_ix,            // [rows, k]
	const int part_rows
) {
	const int row = blockIdx.x;
	const int t = threadIdx.x;
	if ( row >= rows ) return;
	// dflash2_topk_shard always emits 16 partials per row whatever k was requested, so the rank stride
	// is part_rows * 16 (the staging's rows per rank) and is independent of K_T.
	const int pstride = part_rows * 16;
	const float* pv = part_vals + static_cast<int64_t>( row ) * 16;
	const int* pix = part_ix + static_cast<int64_t>( row ) * 16;

	// One warp per row. The candidate set is tp_size * k entries, so lane l of the warp holds
	// MERGE_PER_LANE of them and warp_topk reduces the whole row in k rounds.
	constexpr int MERGE_PER_LANE = 4;   // 32 lanes * 4 = 128 = tp_size(4) * k(32) worst case
	if ( t < 32 ) {
		float x[MERGE_PER_LANE];
		int id[MERGE_PER_LANE];
		#pragma unroll
		for ( int i = 0; i < MERGE_PER_LANE; ++i ) {
			const int j = i * 32 + t;   // j enumerates the tp_size * k candidates
			const int d = j / k;
			const int pos = j % k;
			// rank d contributes its own top-k, so slot pos is live for pos < k.
			const bool live = ( d < tp_size ) && ( pos < k );
			x[i] = live ? pv[static_cast<int64_t>( d ) * pstride + pos] : -INFINITY;
			id[i] = live ? pix[static_cast<int64_t>( d ) * pstride + pos] : INT_MAX;
		}
		warp_topk<MERGE_PER_LANE, K_T>( x, id, out_vals + row * K_T, out_ix + row * K_T );
	}
}

void dflash2_topk_merge(
	const float* part_vals,
	const int* part_ix,
	int tp_size,
	int rows,
	int k,
	float* out_vals,
	int* out_ix,
	int part_rows,
	cudaStream_t stream
) {
	if ( rows <= 0 || k <= 0 ) return;
	ENGINE_ASSERT( tp_size * k <= 32 * 4, "dflash2_topk_merge: tp_size * k exceeds one warp's candidate capacity" );
	// The reduction count is a template parameter, so dispatch on the k values the engine uses.
	// k == 16 is the drafter's selector_top_k; the rest are exercised by the parity suite.
	switch ( k ) {
		case 1: dflash2_topk_merge_kernel<1><<<rows, 32, 0, stream>>>( part_vals, part_ix, tp_size, rows, k, out_vals, out_ix, part_rows ); break;
		case 4: dflash2_topk_merge_kernel<4><<<rows, 32, 0, stream>>>( part_vals, part_ix, tp_size, rows, k, out_vals, out_ix, part_rows ); break;
		case 8: dflash2_topk_merge_kernel<8><<<rows, 32, 0, stream>>>( part_vals, part_ix, tp_size, rows, k, out_vals, out_ix, part_rows ); break;
		case 16: dflash2_topk_merge_kernel<16><<<rows, 32, 0, stream>>>( part_vals, part_ix, tp_size, rows, k, out_vals, out_ix, part_rows ); break;
		case 32: dflash2_topk_merge_kernel<32><<<rows, 32, 0, stream>>>( part_vals, part_ix, tp_size, rows, k, out_vals, out_ix, part_rows ); break;
		default: ENGINE_ASSERT( false, "dflash2_topk_merge: unsupported k" );
	}
}

} // namespace engine::spec

void engine::modules::LinearPlainGEMV::forward(
	const half* w,
	const half* x,
	half* out,
	int m,
	int n,
	int k,
	cudaStream_t stream
) {
	// exact_rows: the GEMV to 16 rows (its rows compute as one row does), so a verify block of up to 16 rows matches single-row decoding; under
	// auto not for an FP16 dense trunk (LinearPlainGEMV::fp16_trunk), whose 12-16-row blocks it would cost up to 12%
	static const int level = engine::runtime::exact_rows_level();
	const bool gemv16 = level >= 2 || ( level == 1 && !LinearPlainGEMV::fp16_trunk );
	const int gemm_rows = gemv16 ? std::max( engine::runtime::options().f16_gemm_rows, 17 ) : engine::runtime::options().f16_gemm_rows;
	if ( ( m >= gemm_rows && k % 8 == 0 ) || m >= 128 ) {
		// From 9 rows on (verify blocks, prefill chunks, an unquantized vision tower): the tensor-core GEMM, which costs about what the skinny
		// GEMV does at 8 rows (the 16-row skinny form about twice that; past 16 rows a warp per row and column reads the weight once a row)
		engine::modules::Gemm::tn( x, k, w, k, out, n, false, m, n, k, 0.0f, stream );
		return;
	}
	engine::spec::dflash_f16_gemv_nt( w, x, out, m, n, k, stream );
}
