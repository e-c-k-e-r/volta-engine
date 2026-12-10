#include "engine/modules/gemm.h"
#include "engine/modules/trellis.h"
#include "exl3_gemm.cuh"
#include "exl3_gemv.cuh"
#include "trellis_context.h"
#include "reconstruct.cuh"
#include "hadamard.cuh"
#include "exl3_vl.cuh"
#include <algorithm>
#include <cstdlib>
#include "engine/runtime/options.h"

namespace engine::modules {

namespace {

// Rows above which dequantizing the weight once and running a tensor-core HGEMM beats the fused GEMM kernel, whose
// cost is linear in M (~4.3 us per row on the Qwen MLP shapes, ~10 TFLOP/s: the trellis is re-decoded per 16-row tile).
int recon_threshold() {
	return 36;
}

// The dequantized weight of that HGEMM, a slice of columns at a time (the block is taken at this size once, so it does not grow call by call)
constexpr size_t kReconBytes = static_cast<size_t>( 64 ) << 20;

} // namespace

void LinearTrellis::forward_recon(
	const pod::TensorView& x,
	const pod::TensorView& trellis,
	const pod::TensorView& suh,
	const pod::TensorView& svh,
	pod::TensorView& out,
	int bits,
	bool mcg,
	bool mul1,
	cudaStream_t stream,
	bool volta_tiles,
	const uint16_t* tstart,
	const uint8_t* tgain
) {
	const int m = x.shape[0];
	const int k = trellis.shape[0] * 16;
	const int n = trellis.shape[1] * 16;
	ENGINE_ASSERT( out.dtype == pod::DType::FP16, "LinearTrellis::forward_recon: FP16 output only" );
	ENGINE_ASSERT( k % 128 == 0 && n % 128 == 0, "LinearTrellis::forward_recon: dims must be multiples of 128" );
	int device = 0;
	(void) cudaGetDevice( &device );

	// xh = H(x * suh); W = dequantized weight in the rotated basis; y = H((xh @ W) * svh). The standalone
	// Hadamard's scale is the final one, so 1/sqrt(128) as in the fused kernels.
	constexpr float kRScale = 0.088388347648f;
	half* xh = trellis_get_workspace( device, static_cast<size_t>( m ) * k * sizeof( half ) );
	const int nc = std::min( n, std::max( 128, static_cast<int>( kReconBytes / ( static_cast<size_t>( k ) * sizeof( half ) ) ) / 128 * 128 ) );
	half* w = trellis_get_recon_ws( device, std::max( static_cast<size_t>( k ) * nc * sizeof( half ), kReconBytes ) );
	had_r_128( x.ptr<const half>(), xh, suh.ptr<const half>(), nullptr, kRScale, m, k, stream );
	for ( int n0 = 0; n0 < n; n0 += nc ) {
		const int c = std::min( nc, n - n0 );
		if ( tstart != nullptr || tgain != nullptr )
			EXL3_TILES_CALL( volta_tiles, reconstruct_cols_ext, w, trellis.ptr<const uint16_t>(), tstart, tgain, bits, mcg, mul1, k / 16, c, n0, n, stream );
		else EXL3_TILES_CALL( volta_tiles, reconstruct_cols, w, trellis.ptr<const uint16_t>(), bits, mcg, mul1, k / 16, c, n0, n, stream );
		Gemm::nn( xh, k, w, c, out.ptr<half>() + n0, n, false, m, c, k, 0.0f, stream );
	}
	had_r_128( out.ptr<const half>(), out.ptr<half>(), nullptr, svh.ptr<const half>(), kRScale, m, n, stream );
}

void LinearTrellis::forward(
	const pod::TensorView& x,
	const pod::TensorView& trellis,
	const pod::TensorView& suh,
	const pod::TensorView& svh,
	pod::TensorView& out,
	int bits,
	bool mcg,
	bool mul1,
	cudaStream_t stream,
	bool volta_tiles
) {
	const int m = x.shape[0];
	const int k = trellis.shape[0] * 16;
	const int n = trellis.shape[1] * 16;
#if !defined(USE_ROCM)
	// exact_rows: 9 to 16 rows as two calls of up to 8 (the GEMV's 16-row mode pairs rows in its fragments), so every row computes as it does alone
	static const bool exact_rows = runtime::exact_rows_level() >= 1;
	if ( exact_rows && m > 8 && m <= 16 && bits <= 8 ) {
		const size_t esz = out.dtype == pod::DType::FP32 ? sizeof( float ) : sizeof( half );
		for ( int r0 = 0; r0 < m; r0 += 8 ) {
			const int rn = MIN( 8, m - r0 );
			const pod::TensorView xr = pod::make_tensor_2d( const_cast<half*>( x.ptr<const half>() ) + static_cast<size_t>( r0 ) * k, pod::DType::FP16, rn, k );
			pod::TensorView yr = pod::make_tensor_2d( static_cast<char*>( out.data ) + static_cast<size_t>( r0 ) * n * esz, out.dtype, rn, n );
			forward( xr, trellis, suh, svh, yr, bits, mcg, mul1, stream, volta_tiles );
		}
		return;
	}
#endif

	int device = 0;
	(void) cudaGetDevice( &device );
	half* A_had = trellis_get_workspace( device, static_cast<size_t>( m ) * k * sizeof( half ) );

	bool c_fp32 = ( out.dtype == pod::DType::FP32 );
	const half* x_ptr = x.ptr<const half>();
	const uint16_t* trellis_ptr = trellis.ptr<const uint16_t>();
	void* out_ptr = out.data;
	const half* suh_ptr = suh.ptr<const half>();
	const half* svh_ptr = svh.ptr<const half>();

#if defined(USE_ROCM)
	// ROCm: the fused GEMM runs on emulated mma, 15-125x slower than reconstruct + hipBLAS at M = 16..64 (test_prefill_linear on a
	// 7900 XTX). Up to EXL3_GEMV_ROCM_MAX_M rows the v_dot2 GEMV (src/kernels/rocm/trellis/exl3_gemv.cu), above that reconstruct
	const int wmma_max = std::min( EXL3_GEMM_ROCM_MAX_M, runtime::options().exl3_wmma_max_m );
	const int gemv_max = std::max( 0, std::min( EXL3_GEMV_ROCM_MAX_M, runtime::options().exl3_gemv_max_m ) );
	const bool wmma = m > gemv_max && m <= wmma_max && !c_fp32 && ( k % 128 == 0 ) && ( n % 128 == 0 ) && bits <= 8;
	// the half-integer rates (width codes above 8) have no GEMV or GEMM instances: dequantize and run hipBLAS at any row count
	const bool recon = ( m > gemv_max && !wmma ) || bits > 8;
#else
	// The half-integer rates (width codes above 8) have no GEMM / GEMV instances: dequantize and run cuBLAS at any row count
	const bool recon = ( recon_threshold() > 0 && m > recon_threshold() ) || bits > 8;
#endif
	ENGINE_ASSERT( bits <= 8 || ( !c_fp32 && k % 128 == 0 && n % 128 == 0 ), "LinearTrellis::forward: a half-integer rate needs FP16 output and dimensions that are multiples of 128" );
	if ( recon && !c_fp32 && ( k % 128 == 0 ) && ( n % 128 == 0 ) ) {
		forward_recon( x, trellis, suh, svh, out, bits, mcg, mul1, stream, volta_tiles );
	}
#if defined(USE_ROCM)
	else if ( wmma ) {
		exl3_gemm_rocm( x_ptr, trellis_ptr, out_ptr, suh_ptr, A_had, svh_ptr, m, k, n, bits, mcg, mul1, c_fp32, stream );
	}
#endif
#if defined(USE_ROCM)
	else if ( m <= gemv_max && ( k % 128 == 0 ) && ( n % 128 == 0 ) ) {
#else
	// The GEMV takes 1 to 16 rows (row-guarded loads) and decodes each weight tile once for all of them. Up to 8 rows it beats the GEMM tile
	// everywhere; at 9 to 16 rows in the Volta tile order too (bench_kernels, same session: 0.39 to 0.97 of the GEMM time; GLM's 5-bit KDA
	// input at 9 to 12 rows 1.05 to 1.09), in the stock order only for inputs up to 2560 wide and outputs up to 8192 (0.69 to 0.83; wider
	// inputs pay for the fragment shuffles of the extra row half, and the LM head shards lose 1.06 to 1.29)
	else if ( ( m <= 8 || ( m <= runtime::options().gemv_max_rows && ( volta_tiles || ( k <= 2560 && n <= 8192 ) ) ) ) && ( k % 128 == 0 ) && ( n % 128 == 0 ) ) {
#endif
		EXL3_TILES_CALL( volta_tiles, exl3_gemv, x_ptr, trellis_ptr, out_ptr, suh_ptr, A_had, svh_ptr, m, k, n, bits, mcg, mul1, c_fp32, stream );
	}
	else {
		EXL3_TILES_CALL( volta_tiles, exl3_gemm, x_ptr, trellis_ptr, out_ptr, suh_ptr, A_had, svh_ptr, m, k, n, bits, mcg, mul1, c_fp32, stream, 0 );
	}
}

bool trellis_forward_multi( const pod::TensorView* x, int count, const pod::TensorView* trellis, const pod::TensorView* suh, const pod::TensorView* svh,
	pod::TensorView* const* out, int bits, bool mcg, bool mul1, cudaStream_t stream, bool volta_tiles ) {
	if ( count < 2 || count > 4 || bits > 8 ) return false;
	const int m = x[0].shape[0], k = trellis[0].shape[0] * 16;
	// up to 16 rows: the int8 GEMV where exl3_gemv takes it, else the tensor-core GEMV over the projections together, 9 to 16 rows as two calls
	// of up to 8 (under exact_rows the launch a single row takes, so every row computes as it does alone)
	if ( m > 16 || k % 128 ) return false;
	if ( m > 8 ) {
		const bool fp32 = out[0]->dtype == pod::DType::FP32;
		pod::TensorView xa[4], xb[4], oa[4], ob[4];
		pod::TensorView* pa[4];
		pod::TensorView* pb[4];
		for ( int t = 0; t < count; ++t ) {
			const int n = trellis[t].shape[1] * 16;
			const size_t esz = fp32 ? sizeof( float ) : sizeof( half );
			xa[t] = pod::make_tensor_2d( x[t].data, pod::DType::FP16, 8, k );
			xb[t] = pod::make_tensor_2d( const_cast<half*>( x[t].ptr<const half>() ) + static_cast<size_t>( 8 ) * k, pod::DType::FP16, m - 8, k );
			oa[t] = pod::make_tensor_2d( out[t]->data, out[t]->dtype, 8, n );
			ob[t] = pod::make_tensor_2d( static_cast<char*>( out[t]->data ) + static_cast<size_t>( 8 ) * n * esz, out[t]->dtype, m - 8, n );
			pa[t] = &oa[t];
			pb[t] = &ob[t];
		}
		// both halves qualify alike (the same shapes but the row count)
		if ( !trellis_forward_multi( xa, count, trellis, suh, svh, pa, bits, mcg, mul1, stream, volta_tiles ) ) return false;
		const bool ok = trellis_forward_multi( xb, count, trellis, suh, svh, pb, bits, mcg, mul1, stream, volta_tiles );
		ENGINE_ASSERT( ok, "trellis_forward_multi: the second half of a 9-16-row call declined after the first launched" );
		return true;
	}
	const bool c_fp32 = out[0]->dtype == pod::DType::FP32;
	const half* A[4];
	const uint16_t* B[4];
	void* C[4];
	const half* su[4];
	const half* sv[4];
	int n[4];
	for ( int t = 0; t < count; ++t ) {
		if ( trellis[t].shape[0] * 16 != k || x[t].shape[0] != m || x[t].shape[1] != k || ( out[t]->dtype == pod::DType::FP32 ) != c_fp32 ) return false;
		A[t] = x[t].ptr<const half>();
		B[t] = trellis[t].ptr<const uint16_t>();
		C[t] = out[t]->data;
		su[t] = suh[t].ptr<const half>();
		sv[t] = svh[t].ptr<const half>();
		n[t] = trellis[t].shape[1] * 16;
	}
	return EXL3_TILES_CALL( volta_tiles, exl3_gemv_multi, A, count, B, C, su, sv, n, m, k, bits, mcg, mul1, c_fp32, stream );
}

bool trellis_volta_tiles_supported() {
#if ENGINE_EXL3_VL
	// The Volta copies decode the order on SM_70 only (their SM_80+ code paths read the stock order)
	int devices = 0;
	if ( cudaGetDeviceCount( &devices ) != cudaSuccess || devices < 1 ) return false;
	for ( int d = 0; d < devices; ++d ) {
		int major = 0;
		cudaDeviceGetAttribute( &major, cudaDevAttrComputeCapabilityMajor, d );
		if ( major != 7 ) return false;
	}
	return true;
#else
	return false;
#endif
}

} // namespace engine::modules
