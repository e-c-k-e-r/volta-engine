#include "engine/modules/norm.h"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/core/scratch.h"
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace engine::modules {

namespace {

__device__ __forceinline__ float load_f( const half* p ) { return __half2float( *p ); }
__device__ __forceinline__ float load_f( const float* p ) { return *p; }

// T = half, or float for a residual stream kept in FP32 (Gemma 4)
template <typename T>
__global__ void rms_norm_kernel(
	const T* __restrict__ src,
	half* __restrict__ dst,
	const half* __restrict__ weight,
	int hidden_size,
	float eps,
	float constant_bias
) {
	int row = blockIdx.x;
	const T* row_src = src + static_cast<int64_t>( row ) * hidden_size;
	half* row_dst = dst + static_cast<int64_t>( row ) * hidden_size;
	int tid = threadIdx.x;
	float local_sq = 0.0f;

	// Element i belongs to thread i % blockDim.x and is accumulated in ascending order, exactly as the plain loop
	// did, so the result is bit-identical; but all of a thread's loads are issued before any is consumed (the row
	// stays in registers for the second pass) instead of one dependent global load per step.
	// The weights are loaded with the row, ahead of the reduction.
	constexpr int kMaxPer = 24;
	float v[kMaxPer], w[kMaxPer];
	const int per = ( hidden_size + static_cast<int>( blockDim.x ) - 1 ) / static_cast<int>( blockDim.x );
	if ( per <= kMaxPer ) {
		#pragma unroll
		for ( int k = 0; k < kMaxPer; ++k ) {
			const int i = tid + k * blockDim.x;
			v[k] = ( i < hidden_size ) ? load_f( row_src + i ) : 0.0f;
			w[k] = ( weight != nullptr && i < hidden_size ) ? ( __half2float( weight[i] ) + constant_bias ) : 1.0f;
		}
		#pragma unroll
		for ( int k = 0; k < kMaxPer; ++k ) {
			if ( tid + k * blockDim.x < hidden_size ) local_sq = fmaf( v[k], v[k], local_sq );
		}
	}
	else {
		for ( int i = tid; i < hidden_size; i += blockDim.x ) {
			float val = load_f( row_src + i );
			local_sq = fmaf( val, val, local_sq );
		}
	}

	float inv_rms = rsqrtf( engine::math::block_sum<8>( local_sq ) / static_cast<float>( hidden_size ) + eps );

	if ( per <= kMaxPer ) {
		#pragma unroll
		for ( int k = 0; k < kMaxPer; ++k ) {
			const int i = tid + k * blockDim.x;
			if ( i < hidden_size ) row_dst[i] = __float2half_rn( v[k] * w[k] * inv_rms );
		}
	}
	else {
		for ( int i = tid; i < hidden_size; i += blockDim.x ) {
			float val = load_f( row_src + i );
			float w = ( weight != nullptr ) ? ( __half2float( weight[i] ) + constant_bias ) : 1.0f;
			row_dst[i] = __float2half_rn( val * w * inv_rms );
		}
	}
}

__global__ void rms_norm_heads_kernel(
	half* __restrict__ qk,
	const half* __restrict__ weight,
	int num_heads,
	int head_dim,
	float eps,
	float constant_bias
) {
	// blockIdx.y = row: rows are [num_heads * head_dim] contiguous
	int head = blockIdx.x;
	int tid = threadIdx.x;
	if ( head >= num_heads || tid >= head_dim ) return;

	half* ptr = qk + ( static_cast<size_t>( blockIdx.y ) * num_heads + head ) * head_dim;
	float val = __half2float( ptr[tid] );
	float sq = val * val;

	float inv_rms = rsqrtf( engine::math::block_sum<16>( sq ) / static_cast<float>( head_dim ) + eps );
	float w = ( weight != nullptr ) ? ( __half2float( weight[tid] ) + constant_bias ) : 1.0f;
	ptr[tid] = __float2half_rn( val * w * inv_rms );
}

__global__ void add_residual_kernel(
	half* __restrict__ hidden,
	const half* __restrict__ residual,
	int hidden_size
) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	if ( tid < hidden_size ) {
		float h = __half2float( hidden[tid] );
		float r = __half2float( residual[tid] );
		hidden[tid] = __float2half_rn( h + r );
	}
}

// Does (ov, oi) beat (v, i)? Larger value wins; on equal values the lower index wins (ties resolve to the first maximum, as the CPU and
// Vulkan references do), and an empty slot (index -1) loses to any real one.
__device__ __forceinline__ bool argmax_better( float ov, int oi, float v, int i ) {
	return ov > v || ( ov == v && oi >= 0 && ( i < 0 || oi < i ) );
}

// Block-wide argmax of the per-thread (val, idx) pairs: a butterfly inside each warp, then the warp results through shared memory. True on
// thread 0, where val / idx hold the block's winner.
__device__ __forceinline__ bool block_argmax( float& max_val, int& max_idx ) {
	const int tid = threadIdx.x;
	#pragma unroll
	for ( int mask = 16; mask > 0; mask >>= 1 ) {
		float other_val = __shfl_xor_sync( 0xffffffff, max_val, mask );
		int other_idx = __shfl_xor_sync( 0xffffffff, max_idx, mask );
		if ( argmax_better( other_val, other_idx, max_val, max_idx ) ) {
			max_val = other_val;
			max_idx = other_idx;
		}
	}

	__shared__ float s_max_vals[32];
	__shared__ int s_max_idxs[32];
	const int warp_id = tid >> 5;
	const int lane_id = tid & 31;

	if ( lane_id == 0 ) {
		s_max_vals[warp_id] = max_val;
		s_max_idxs[warp_id] = max_idx;
	}
	__syncthreads();

	if ( warp_id != 0 ) return false;
	float b_max = ( lane_id < ( blockDim.x >> 5 ) ) ? s_max_vals[lane_id] : -1e30f;
	int b_idx = ( lane_id < ( blockDim.x >> 5 ) ) ? s_max_idxs[lane_id] : -1;
	#pragma unroll
	for ( int mask = 16; mask > 0; mask >>= 1 ) {
		float other_val = __shfl_xor_sync( 0xffffffff, b_max, mask );
		int other_idx = __shfl_xor_sync( 0xffffffff, b_idx, mask );
		if ( argmax_better( other_val, other_idx, b_max, b_idx ) ) {
			b_max = other_val;
			b_idx = other_idx;
		}
	}
	max_val = b_max;
	max_idx = b_idx;
	return lane_id == 0;
}

__global__ void argmax_kernel(
	const half* __restrict__ logits,
	int* __restrict__ out_idx,
	int numel
) {
	int gid = blockIdx.x * blockDim.x + threadIdx.x;

	float max_val = -1e30f;
	int max_idx = -1;

	for ( int i = gid; i < numel; i += blockDim.x * gridDim.x ) {
		float val = __half2float( logits[i] );
		if ( val > max_val ) {
			max_val = val;
			max_idx = i;
		}
	}

	if ( block_argmax( max_val, max_idx ) ) out_idx[0] = max_idx;
}

__global__ void batched_argmax_kernel(
	const half* __restrict__ logits,
	int* __restrict__ out_idx,
	float* __restrict__ out_val,
	int numel,
	int batch_size,
	int index_offset,
	int row_stride
) {
	int row = blockIdx.x;
	if ( row >= batch_size ) return;

	const half* row_logits = logits + static_cast<size_t>( row ) * row_stride;
	int tid = threadIdx.x;

	float max_val = -1e30f;
	int max_idx = -1;

	for ( int i = tid; i < numel; i += blockDim.x ) {
		float val = __half2float( row_logits[i] );
		if ( val > max_val ) {
			max_val = val;
			max_idx = i;
		}
	}

	if ( block_argmax( max_val, max_idx ) ) {
		out_idx[row] = max_idx < 0 ? -1 : max_idx + index_offset;
		if ( out_val ) out_val[row] = max_val;
	}
}

// Split argmax: a row's columns in spans of kArgmaxSpan, a block a span (16-byte loads, all of a thread's issued before its compares), each
// block's winner to part_v / part_i; batched_argmax_merge_kernel then takes a row's winners in span order. The comparisons are the one-block
// kernel's (a value above -1e30 wins over the running max, ties go to the smaller index), so the index is the same as its.
constexpr int kArgmaxThreads = 256, kArgmaxVec = 8, kArgmaxLoads = 2, kArgmaxSpan = kArgmaxThreads * kArgmaxVec * kArgmaxLoads;

__global__ __launch_bounds__( kArgmaxThreads ) void batched_argmax_split_kernel( const half* __restrict__ logits, int numel, int row_stride, bool vec,
	float* __restrict__ part_v, int* __restrict__ part_i ) {
	const int split = blockIdx.x, row = blockIdx.y, splits = gridDim.x, tid = threadIdx.x;
	const half* x = logits + static_cast<size_t>( row ) * row_stride;
	const int c0 = split * kArgmaxSpan;
	float max_val = -1e30f;
	int max_idx = -1;
	if ( vec ) {
		uint4 raw[kArgmaxLoads];
		#pragma unroll
		for ( int l = 0; l < kArgmaxLoads; ++l ) {
			const int c = c0 + ( l * kArgmaxThreads + tid ) * kArgmaxVec;
			raw[l] = c + kArgmaxVec <= numel ? __ldg( reinterpret_cast<const uint4*>( x + c ) ) : make_uint4( 0, 0, 0, 0 );
		}
		#pragma unroll
		for ( int l = 0; l < kArgmaxLoads; ++l ) {
			const int c = c0 + ( l * kArgmaxThreads + tid ) * kArgmaxVec;
			if ( c + kArgmaxVec <= numel ) {
				const half* h = reinterpret_cast<const half*>( &raw[l] );
				#pragma unroll
				for ( int i = 0; i < kArgmaxVec; ++i ) {
					const float v = __half2float( h[i] );
					if ( v > max_val ) { max_val = v; max_idx = c + i; }
				}
			}
			else {
				for ( int i = 0; c + i < numel && i < kArgmaxVec; ++i ) {   // the row's last, partial vector
					const float v = __half2float( x[c + i] );
					if ( v > max_val ) { max_val = v; max_idx = c + i; }
				}
			}
		}
	}
	else {
		const int c1 = min( c0 + kArgmaxSpan, numel );
		for ( int c = c0 + tid; c < c1; c += kArgmaxThreads ) {
			const float v = __half2float( x[c] );
			if ( v > max_val ) { max_val = v; max_idx = c; }
		}
	}
	if ( block_argmax( max_val, max_idx ) ) {
		part_v[row * splits + split] = max_val;
		part_i[row * splits + split] = max_idx;
	}
}

__global__ __launch_bounds__( 32 ) void batched_argmax_merge_kernel( const float* __restrict__ part_v, const int* __restrict__ part_i, int splits,
	int* __restrict__ out_idx, float* __restrict__ out_val, int index_offset ) {
	const int row = blockIdx.x, lane = threadIdx.x;
	float max_val = -1e30f;
	int max_idx = -1;
	for ( int s = lane; s < splits; s += 32 ) {
		const float v = part_v[row * splits + s];
		const int i = part_i[row * splits + s];
		if ( argmax_better( v, i, max_val, max_idx ) ) { max_val = v; max_idx = i; }
	}
	#pragma unroll
	for ( int mask = 16; mask > 0; mask >>= 1 ) {
		const float ov = __shfl_xor_sync( 0xffffffff, max_val, mask );
		const int oi = __shfl_xor_sync( 0xffffffff, max_idx, mask );
		if ( argmax_better( ov, oi, max_val, max_idx ) ) { max_val = ov; max_idx = oi; }
	}
	if ( lane == 0 ) {
		out_idx[row] = max_idx < 0 ? -1 : max_idx + index_offset;
		if ( out_val ) out_val[row] = max_val;
	}
}

// The argmax of each row's first `numel` columns: one block a row while that is enough blocks, else the split kernels
void launch_batched_argmax( const half* logits, int* out_idx, float* out_val, int numel, int batch_size, int index_offset, int row_stride,
	cudaStream_t stream ) {
	const int splits = ( numel + kArgmaxSpan - 1 ) / kArgmaxSpan;
	if ( splits <= 1 ) {
		batched_argmax_kernel<<<dim3( batch_size ), dim3( 512 ), 0, stream>>>( logits, out_idx, out_val, numel, batch_size, index_offset, row_stride );
		return;
	}
	const size_t n = static_cast<size_t>( batch_size ) * splits;
	float* const part_v = static_cast<float*>( engine::core::scratch( "argmax.part_v", n * sizeof( float ) ) );
	int* const part_i = static_cast<int*>( engine::core::scratch( "argmax.part_i", n * sizeof( int ) ) );
	const bool vec = reinterpret_cast<uintptr_t>( logits ) % 16 == 0 && row_stride % kArgmaxVec == 0;
	batched_argmax_split_kernel<<<dim3( splits, batch_size ), kArgmaxThreads, 0, stream>>>( logits, numel, row_stride, vec, part_v, part_i );
	batched_argmax_merge_kernel<<<dim3( batch_size ), 32, 0, stream>>>( part_v, part_i, splits, out_idx, out_val, index_offset );
}

#if defined(USE_ROCM)
#include "../../../kernels/rocm/rms_norm_vec.cuh"
#endif

} // namespace

void RMSNorm::forward(
	const pod::TensorView& x,
	const pod::TensorView& weight,
	pod::TensorView& out,
	float eps,
	float constant_bias,
	cudaStream_t stream
) {
	int hidden_size = x.shape[x.ndim - 1];
	int rows = 1;
	for ( int i = 0; i < x.ndim - 1; ++i ) {
		rows *= x.shape[i];
	}
	if ( x.dtype == pod::DType::FP32 ) {
		rms_norm_kernel<float><<<dim3( rows ), dim3( 256 ), 0, stream>>>( x.ptr<const float>(), out.ptr<half>(), weight.ptr<const half>(), hidden_size, eps, constant_bias );
		return;
	}
#if defined(USE_ROCM)
	if ( hidden_size % 8 == 0 && hidden_size <= 8192 && ( reinterpret_cast<uintptr_t>( x.data ) & 15 ) == 0 && ( reinterpret_cast<uintptr_t>( out.data ) & 15 ) == 0
		&& ( weight.data == nullptr || ( reinterpret_cast<uintptr_t>( weight.data ) & 15 ) == 0 ) ) {
		rms_norm_vec_kernel<<<dim3( rows ), dim3( 256 ), 0, stream>>>( x.ptr<const half>(), out.ptr<half>(), weight.ptr<const half>(), hidden_size, eps, constant_bias );
		return;
	}
#endif
	rms_norm_kernel<half><<<dim3( rows ), dim3( 256 ), 0, stream>>>(
		x.ptr<const half>(),
		out.ptr<half>(),
		weight.ptr<const half>(),
		hidden_size,
		eps,
		constant_bias
	);
}

void RMSNorm::forward_heads(
	pod::TensorView& qk,
	const pod::TensorView& weight,
	int num_heads,
	int head_dim,
	float eps,
	float constant_bias,
	cudaStream_t stream
) {
	const int rows = ( qk.ndim >= 2 && qk.shape[0] > 0 ) ? qk.shape[0] : 1;
	rms_norm_heads_kernel<<<dim3( num_heads, rows ), dim3( head_dim ), 0, stream>>>(
		qk.ptr<half>(),
		weight.ptr<const half>(),
		num_heads,
		head_dim,
		eps,
		constant_bias
	);
}

namespace {
__global__ void softcap_kernel( half* __restrict__ x, size_t n, float cap, float inv_cap ) {
	const size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
	if ( i < n ) x[i] = __float2half_rn( cap * tanhf( __half2float( x[i] ) * inv_cap ) );
}
// resid = ( resid + rms_norm( y ) * w ) * scale, a block per row; resid FP32, y FP16. With next (next_mode 1: as it is, 2: normalized with
// next_w as rms_norm_kernel does, element i a thread's in ascending order) the new row also as FP16
__global__ void add_normed_kernel( float* __restrict__ resid, const half* __restrict__ y, const half* __restrict__ weight, int hidden_size,
	float eps, float constant_bias, float scale, half* __restrict__ next, const half* __restrict__ next_w, int next_mode ) {
	const half* row_y = y + static_cast<int64_t>( blockIdx.x ) * hidden_size;
	float* row_r = resid + static_cast<int64_t>( blockIdx.x ) * hidden_size;
	float local_sq = 0.0f;
	for ( int i = threadIdx.x; i < hidden_size; i += blockDim.x ) {
		const float v = __half2float( row_y[i] );
		local_sq = fmaf( v, v, local_sq );
	}
	const float inv_rms = rsqrtf( engine::math::block_sum<8>( local_sq ) / static_cast<float>( hidden_size ) + eps );
	float next_sq = 0.0f;
	for ( int i = threadIdx.x; i < hidden_size; i += blockDim.x ) {
		const float w = weight != nullptr ? __half2float( weight[i] ) + constant_bias : 1.0f;
		const float r = ( row_r[i] + __half2float( row_y[i] ) * inv_rms * w ) * scale;
		row_r[i] = r;
		if ( next_mode == 1 ) next[static_cast<int64_t>( blockIdx.x ) * hidden_size + i] = __float2half_rn( r );
		next_sq = fmaf( r, r, next_sq );
	}
	if ( next_mode != 2 ) return;
	__syncthreads();   // block_sum's shared totals, read by every thread above
	const float next_inv = rsqrtf( engine::math::block_sum<8>( next_sq ) / static_cast<float>( hidden_size ) + eps );
	half* row_n = next + static_cast<int64_t>( blockIdx.x ) * hidden_size;
	for ( int i = threadIdx.x; i < hidden_size; i += blockDim.x ) {
		const float w = next_w != nullptr ? __half2float( next_w[i] ) + constant_bias : 1.0f;
		row_n[i] = __float2half_rn( row_r[i] * w * next_inv );
	}
}

__global__ void scale_to_f32_kernel( const half* __restrict__ x, float* __restrict__ out, size_t n, float scale ) {
	const size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;
	if ( i < n ) out[i] = __half2float( x[i] ) * scale;
}

// out[l][r] = ( rms_norm( proj[r][l] ) * w + tok[r][l] * tok_scale ) * out_scale, a block per (row, layer) slice of dim values
__global__ void ple_mix_kernel( const half* __restrict__ proj, const half* __restrict__ tok, const half* __restrict__ weight, half* __restrict__ out,
	int rows, int layers, int dim, float eps, float tok_scale, float out_scale ) {
	const int r = blockIdx.x, l = blockIdx.y;
	const size_t in = ( static_cast<size_t>( r ) * layers + l ) * dim;
	const half* p = proj + in;
	const half* t = tok + in;
	half* o = out + ( static_cast<size_t>( l ) * rows + r ) * dim;
	float local_sq = 0.0f;
	for ( int i = threadIdx.x; i < dim; i += blockDim.x ) {
		const float v = __half2float( p[i] );
		local_sq = fmaf( v, v, local_sq );
	}
	const float inv_rms = rsqrtf( engine::math::block_sum<8>( local_sq ) / static_cast<float>( dim ) + eps );
	for ( int i = threadIdx.x; i < dim; i += blockDim.x )
		o[i] = __float2half_rn( ( __half2float( p[i] ) * inv_rms * __half2float( weight[i] ) + __half2float( t[i] ) * tok_scale ) * out_scale );
}

} // namespace

void Elementwise::ple_mix( const pod::TensorView& proj, const pod::TensorView& tok, const pod::TensorView& weight, pod::TensorView& out, int layers, int dim,
	float eps, float tok_scale, float out_scale, cudaStream_t stream ) {
	const int rows = proj.shape[0];
	ENGINE_ASSERT( proj.shape[1] == layers * dim && tok.shape[1] == layers * dim && weight.numel() == static_cast<size_t>( dim ), "Elementwise::ple_mix: shapes" );
	if ( rows == 0 ) return;
	ple_mix_kernel<<<dim3( rows, layers ), dim3( 256 ), 0, stream>>>( proj.ptr<const half>(), tok.ptr<const half>(), weight.ptr<const half>(), out.ptr<half>(), rows,
		layers, dim, eps, tok_scale, out_scale );
}

void Elementwise::add_normed( pod::TensorView& resid, const pod::TensorView& y, const pod::TensorView& weight, float eps, float constant_bias,
	float scale, cudaStream_t stream, pod::TensorView* next, const pod::TensorView* next_weight ) {
	ENGINE_ASSERT( resid.dtype == pod::DType::FP32 && y.dtype == pod::DType::FP16, "Elementwise::add_normed: FP32 residual, FP16 input" );
	const int hidden_size = y.shape[y.ndim - 1];
	const int rows = static_cast<int>( y.numel() / hidden_size );
	const int next_mode = next == nullptr ? 0 : ( next_weight == nullptr ? 1 : 2 );
	add_normed_kernel<<<dim3( rows ), dim3( 256 ), 0, stream>>>( resid.ptr<float>(), y.ptr<const half>(), weight.ptr<const half>(), hidden_size, eps, constant_bias, scale,
		next != nullptr ? next->ptr<half>() : nullptr, next_weight != nullptr ? next_weight->ptr<const half>() : nullptr, next_mode );
}

void Elementwise::scale_to_f32( const pod::TensorView& x, pod::TensorView& out, float scale, cudaStream_t stream ) {
	ENGINE_ASSERT( x.dtype == pod::DType::FP16 && out.dtype == pod::DType::FP32, "Elementwise::scale_to_f32: FP16 in, FP32 out" );
	const size_t n = x.numel();
	if ( n == 0 ) return;
	scale_to_f32_kernel<<<static_cast<unsigned>( ( n + 255 ) / 256 ), 256, 0, stream>>>( x.ptr<const half>(), out.ptr<float>(), n, scale );
}

void Elementwise::softcap( pod::TensorView& x, float cap, cudaStream_t stream ) {
	const size_t n = x.numel();
	if ( n == 0 ) return;
	softcap_kernel<<<static_cast<unsigned>( ( n + 255 ) / 256 ), 256, 0, stream>>>( x.ptr<half>(), n, cap, 1.0f / cap );
}

void Elementwise::add_residual(
	pod::TensorView& hidden,
	const pod::TensorView& residual,
	cudaStream_t stream
) {
	int hidden_size = hidden.shape[hidden.ndim - 1];
	int rows = 1;
	for ( int i = 0; i < hidden.ndim - 1; ++i ) {
		rows *= hidden.shape[i];
	}
	int total_elements = rows * hidden_size;
	int threads = 256;
	int blocks = ( total_elements + threads - 1 ) / threads;
	add_residual_kernel<<<dim3( blocks ), dim3( threads ), 0, stream>>>(
		hidden.ptr<half>(),
		residual.ptr<const half>(),
		total_elements
	);
}

void Elementwise::argmax(
	const pod::TensorView& logits,
	int* d_out_idx,
	int numel,
	cudaStream_t stream
) {
	argmax_kernel<<<dim3( 1 ), dim3( 256 ), 0, stream>>>(
		logits.ptr<const half>(),
		d_out_idx,
		numel
	);
}

void Elementwise::batched_argmax(
	const pod::TensorView& logits,
	int* d_out_idx,
	int numel,
	int batch_size,
	cudaStream_t stream
) {
	launch_batched_argmax( logits.ptr<const half>(), d_out_idx, nullptr, numel, batch_size, 0, logits.shape[1], stream );
}

void Elementwise::batched_argmax_range(
	const pod::TensorView& logits,
	int* d_out_idx,
	float* d_out_val,
	int columns,
	int batch_size,
	int index_offset,
	cudaStream_t stream
) {
	// A vocabulary shard carries pad columns past `columns`; they decode to 0.0 and would win against
	// real negative logits, so the scan stops at the real width and the index is offset to the shard's
	// slice of the global vocabulary.
	ENGINE_ASSERT( columns > 0 && columns <= logits.shape[1], "batched_argmax_range: columns outside the row" );
	launch_batched_argmax( logits.ptr<const half>(), d_out_idx, d_out_val, columns, batch_size, index_offset, logits.shape[1], stream );
}

} // namespace engine::modules
