#include "engine/modules/loop.h"
#include "engine/backend/cuda/reduce.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>

namespace engine::modules {

namespace {

constexpr int kRT = 4;   // rows a skinny_mm block accumulates at once

// T[M, N] = X[M, K] @ W[K, N] (N <= 128, W row stride ldw): one block per kRT rows, 256 threads laid out as (k slice) x (output column); the slices'
// partial sums meet in shared memory. X is fp16 or fp32, the accumulation fp32.
template<typename TX>
__global__ __launch_bounds__( 256 )
void skinny_mm_kernel( const TX* __restrict__ x, const float* __restrict__ w, float* __restrict__ t, int M, int K, int N, int ldw, int np ) {
	extern __shared__ float part[];   // [slices][kRT][np]
	const int slices = 256 / np;
	const int n = threadIdx.x % np, ks = threadIdx.x / np;
	const int row0 = blockIdx.x * kRT;
	float acc[kRT] = {};
	if ( n < N ) {
		for ( int k = ks; k < K; k += slices ) {
			const float wv = w[static_cast<size_t>( k ) * ldw + n];
			#pragma unroll
			for ( int r = 0; r < kRT; ++r )
				if ( row0 + r < M ) acc[r] += static_cast<float>( x[static_cast<size_t>( row0 + r ) * K + k] ) * wv;
		}
	}
	#pragma unroll
	for ( int r = 0; r < kRT; ++r ) part[( ks * kRT + r ) * np + n] = acc[r];
	__syncthreads();
	if ( threadIdx.x < np ) {
		#pragma unroll
		for ( int r = 0; r < kRT; ++r ) {
			float s = 0.0f;
			for ( int q = 0; q < slices; ++q ) s += part[( q * kRT + r ) * np + threadIdx.x];
			if ( threadIdx.x < N && row0 + r < M ) t[static_cast<size_t>( row0 + r ) * N + threadIdx.x] = s;
		}
	}
}

template<typename TX>
void skinny_mm( const TX* x, const float* w, float* t, int M, int K, int N, int ldw, cudaStream_t stream ) {
	int np = 16;
	while ( np < N ) np <<= 1;
	const int slices = 256 / np;
	skinny_mm_kernel<TX><<<( M + kRT - 1 ) / kRT, 256, static_cast<size_t>( slices ) * kRT * np * sizeof( float ), stream>>>( x, w, t, M, K, N, ldw, np );
}

// y[r, o] = half( y + half( sum_j t[r, j] * b[j, o] ) ), grid (ceil(out / 256), rows)
__global__ void lora_out_kernel( const float* __restrict__ t, const float* __restrict__ b, half* __restrict__ y, int rank, int out ) {
	__shared__ float tr[128];
	const int r = blockIdx.y;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[static_cast<size_t>( r ) * rank + threadIdx.x];
	__syncthreads();
	const int o = blockIdx.x * blockDim.x + threadIdx.x;
	if ( o >= out ) return;
	float s = 0.0f;
	for ( int j = 0; j < rank; ++j ) s += tr[j] * b[static_cast<size_t>( j ) * out + o];
	half* p = y + static_cast<size_t>( r ) * out + o;
	*p = __float2half( __half2float( *p ) + __half2float( __float2half( s ) ) );
}

// cat[(r * 4 + s) * 2H ..] = [s / rms(s), a / rms(a)] for the tile's rows; grid (rows, 4), 256 threads
__global__ __launch_bounds__( 256 )
void entry_norm_kernel( const float* __restrict__ anchor, const float* __restrict__ sp, float* __restrict__ cat, int hidden, float eps ) {
	const int r = blockIdx.x, s = blockIdx.y;
	const float* a = anchor + ( static_cast<size_t>( r ) * 4 + s ) * hidden;
	const float* p = sp + ( static_cast<size_t>( r ) * 4 + s ) * hidden;
	float* c = cat + ( static_cast<size_t>( r ) * 4 + s ) * 2 * hidden;
	float sa = 0.0f, ss = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { sa += a[i] * a[i]; ss += p[i] * p[i]; }
	sa = engine::math::block_sum<8>( sa );
	__syncthreads();
	ss = engine::math::block_sum<8>( ss );
	__syncthreads();
	const float ia = rsqrtf( sa / hidden + eps ), is = rsqrtf( ss / hidden + eps );
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { c[i] = p[i] * is; c[hidden + i] = a[i] * ia; }
}

// out = a + tanh(gs) * (s_hat - a) + gm * delta, delta = t[row, stream] @ B; grid (rows, 4), 256 threads
__global__ __launch_bounds__( 256 )
void entry_out_kernel( const float* __restrict__ anchor, const float* __restrict__ cat, const float* __restrict__ t, const float* __restrict__ b, const float* __restrict__ gs,
	const float* __restrict__ gm, float* __restrict__ out, int hidden, int rank, float eps ) {
	__shared__ float tr[128];
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t row = static_cast<size_t>( r ) * 4 + s;
	const float* a = anchor + row * hidden;
	const float* ns = cat + row * 2 * hidden;
	if ( threadIdx.x < rank ) tr[threadIdx.x] = t[row * rank + threadIdx.x];
	float sa = 0.0f, sn = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) { sa += a[i] * a[i]; sn += ns[i] * ns[i]; }
	sa = engine::math::block_sum<8>( sa );
	__syncthreads();
	sn = engine::math::block_sum<8>( sn );
	__syncthreads();
	const float rms_a = sqrtf( sa / hidden + eps ), rms_n = sqrtf( sn / hidden + eps );
	const float k = rms_a / rms_n;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		float d = 0.0f;
		for ( int j = 0; j < rank; ++j ) d += tr[j] * b[static_cast<size_t>( j ) * hidden + i];
		const int gi = s * hidden + i;
		out[row * hidden + i] = a[i] + gs[gi] * ( ns[i] * k - a[i] ) + gm[gi] * d;
	}
}

// grid (rows, 4), 256 threads
__global__ __launch_bounds__( 256 )
void loop_cd_kernel( float* __restrict__ f, const float* __restrict__ ref, float omega, int hidden, float eps ) {
	const size_t row = static_cast<size_t>( blockIdx.x ) * 4 + blockIdx.y;
	float* m = f + row * hidden;
	const float* q = ref + row * hidden;
	float sm = 0.0f, sp = 0.0f;
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) {
		const float push = m[i] + omega * ( m[i] - q[i] );
		sm += m[i] * m[i];
		sp += push * push;
	}
	sm = engine::math::block_sum<8>( sm );
	__syncthreads();
	sp = engine::math::block_sum<8>( sp );
	__syncthreads();
	const float k = sqrtf( sm / hidden + eps ) / sqrtf( sp / hidden + eps );
	for ( int i = threadIdx.x; i < hidden; i += blockDim.x ) m[i] = ( m[i] + omega * ( m[i] - q[i] ) ) * k;
}

} // namespace

void Loop::lora_add( const half* x, const float* a, const float* b, half* y, float* scratch, int rows, int in, int rank, int out, cudaStream_t stream ) {
	skinny_mm<half>( x, a, scratch, rows, in, rank, rank, stream );
	lora_out_kernel<<<dim3( ( out + 255 ) / 256, rows ), 256, 0, stream>>>( scratch, b, y, rank, out );
}

void Loop::entry( const float* anchor, const float* s_prev, float* out, const float* a, const float* b, const float* gs_tanh, const float* gm, float* scratch, int rows, int hidden,
	int rank, float eps, cudaStream_t stream ) {
	float* cat = scratch;
	float* t = scratch + static_cast<size_t>( kEntryTile ) * 4 * 2 * hidden;
	for ( int r0 = 0; r0 < rows; r0 += kEntryTile ) {
		const int n = std::min( kEntryTile, rows - r0 );
		const size_t off = static_cast<size_t>( r0 ) * 4 * hidden;
		entry_norm_kernel<<<dim3( n, 4 ), 256, 0, stream>>>( anchor + off, s_prev + off, cat, hidden, eps );
		skinny_mm<float>( cat, a, t, n * 4, 2 * hidden, rank, rank, stream );
		entry_out_kernel<<<dim3( n, 4 ), 256, 0, stream>>>( anchor + off, cat, t, b, gs_tanh, gm, out + off, hidden, rank, eps );
	}
}

void Loop::loop_cd( float* f, const float* ref, float omega, int rows, int hidden, float eps, cudaStream_t stream ) {
	loop_cd_kernel<<<dim3( rows, 4 ), 256, 0, stream>>>( f, ref, omega, hidden, eps );
}

} // namespace engine::modules
