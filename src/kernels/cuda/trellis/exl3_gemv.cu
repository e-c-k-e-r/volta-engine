#include <cuda_fp16.h>
#include "exl3_gemv.cuh"
#include "exl3_gemm.cuh"
#include "exl3_gemv_int8.cuh"
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
#include "util.cuh"
#include "exl3_gemv_kernel.cuh"
#include "trellis_context.h"
#include "engine/runtime/options.h"
#include <map>
#include <cstdlib>

static std::map<void*, int> occ_cache[ENGINE_NUM_GPUS];

void exl3_gemv_reset_caches() {
	for ( auto& m : occ_cache ) m.clear();
}

// The rows the dp4a int8 GEMV takes ahead of the tensor-core GEMV. Stock tile order: one and two (it beats the tensor-core GEMV there). Volta
// tile order: the widths above 6 bits, which the tensor-core GEMV does not take, and under exact_rows=off a single row of up to 4 bits (6% faster
// on DeepSeek-V4.1's 4-bit projections); at 5 and 6 bits and at two rows the tensor-core GEMV is the faster one, and on it a row computes as it
// does in a verify block
static bool exl3_int8_rows( int size_m, int K ) {
	if ( !EXL3_VOLTA_LAYOUT || K > 6 ) return size_m <= 2;
	static const bool fastest = engine::runtime::exact_rows_level() == 0;
	return fastest && size_m == 1 && K <= 4;
}

// -1: not eligible, 0: narrow config, 1: wide config. narrow_coresident = narrow-config blocks that fit on the device at once
static int exl3_gemv_cfg( int cc, int size_m, int size_k, int size_n, int K, int cb, int mode, int narrow_coresident ) {
	if ( mode == 0 ) return -1;
	if ( K < 2 || K > 6 ) return -1;
	if ( K != 4 && K != 6 && cb == 0 ) return -1;
	if ( size_m > EXL3_GEMV_MAX_M ) return -1;
	if ( size_k % 128 || size_n % 128 ) return -1;
	if ( cc == CC_OLD ) {
		if ( mode == 1 && size_n >= 4096 ) return -1;
		// 4 bits on the wide config at every width: DeepSeek-V4.1's 512- to 8192-column projections 6-20% faster than on the narrow one at 1-8 rows
		if ( K == 4 || K == 5 ) return 1;
		if ( K == 2 || K == 3 || K == 6 ) return ( size_n <= 8192 ) ? 0 : 1;
		return -1;
	}
	// Above Volta: upstream exllamav3's exl3_gemv_cfg. Its kernels cover K = 2..4 (the K = 5 / 6 variants here were measured on V100
	// only; upstream runs those rates through the GEMM). The narrow config wins whenever its grid fits in one co-resident wave
	if ( K > 4 ) return -1;
	if ( mode == 2 ) return size_n <= 8192 ? 0 : 1;
	if ( mode == 3 ) return 0;
	if ( mode == 4 ) return 1;
	if ( K == 2 ) return size_n <= 8192 ? 0 : 1;
	if ( K == 3 && cc == CC_ADA ) return size_n <= 8192 ? 0 : 1;
	if ( size_n / 32 <= narrow_coresident ) return 0;
	if ( size_k <= 2048 && size_n <= 8192 ) return 0;
	if ( K == 3 ) return -1;
	if ( size_n >= 8192 && size_k <= 4096 ) return 1;
	if ( size_n >= 8192 && size_n <= 10240 && size_k <= 5120 && cc == CC_AMPERE ) return 1;
	return -1;
}

static void* exl3_gemv_select_kernel( int bits, int cb, bool c_fp32, int mmode, int cfg, bool smem ) {
	#define SEL(bits_, cb_, fp32_, mm_, cfg_, sm_) \
		if ( bits == bits_ && cb == cb_ && c_fp32 == fp32_ && mmode == mm_ && cfg == cfg_ && smem == sm_ ) \
			return (void*) exl3_gemv_kernel<bits_, fp32_, cb_, mm_, cfg_, sm_>;
	#define SEL_GRID(bits_, cb_, sm_) \
		SEL(bits_, cb_, false, 0, 0, sm_) SEL(bits_, cb_, false, 0, 1, sm_) \
		SEL(bits_, cb_, false, 1, 0, sm_) SEL(bits_, cb_, false, 1, 1, sm_) \
		SEL(bits_, cb_, false, 2, 0, sm_) SEL(bits_, cb_, false, 2, 1, sm_) \
		SEL(bits_, cb_, true,  0, 0, sm_) SEL(bits_, cb_, true,  0, 1, sm_) \
		SEL(bits_, cb_, true,  1, 0, sm_) SEL(bits_, cb_, true,  1, 1, sm_) \
		SEL(bits_, cb_, true,  2, 0, sm_) SEL(bits_, cb_, true,  2, 1, sm_)
	#define SEL_CFG1(bits_, cb_, sm_) \
		SEL(bits_, cb_, false, 0, 1, sm_) \
		SEL(bits_, cb_, false, 1, 1, sm_) \
		SEL(bits_, cb_, false, 2, 1, sm_) \
		SEL(bits_, cb_, true,  0, 1, sm_) \
		SEL(bits_, cb_, true,  1, 1, sm_) \
		SEL(bits_, cb_, true,  2, 1, sm_)

	SEL_GRID( 4, 0, false ) SEL_GRID( 4, 1, false ) SEL_GRID( 4, 2, false )
	SEL_GRID( 2, 1, false ) SEL_GRID( 2, 2, false ) SEL_GRID( 2, 1, true ) SEL_GRID( 2, 2, true )
	SEL_GRID( 3, 1, false ) SEL_GRID( 3, 2, false ) SEL_GRID( 3, 1, true ) SEL_GRID( 3, 2, true )
	SEL_CFG1( 5, 1, true )  SEL_CFG1( 5, 2, true )
	SEL_GRID( 6, 1, true )  SEL_GRID( 6, 2, true )

	#undef SEL_CFG1
	#undef SEL_GRID
	#undef SEL
	return nullptr;
}

bool exl3_gemv_try_launch(
	void** kernel_args,
	int size_m,
	int size_k,
	int size_n,
	int K,
	int cb,
	bool c_fp32,
	bool has_su_sv,
	int device,
	cudaStream_t stream,
	void** launched_kernel,
	bool force,
	const void* multi
) {
	if ( !has_su_sv ) return false;
	if ( K < 2 || K > 6 ) return false;
	if ( K != 4 && K != 6 && cb == 0 ) return false;
	if ( size_m > EXL3_GEMV_MAX_M ) return false;
	if ( size_k % 128 || size_n % 128 ) return false;

	int mode = force ? 2 : 1;
	int cc = engine::modules::trellis_get_cc( device );
	// One row in the Volta tile order on the 2-to-8-row kernel: as fast or faster than the one-row kernel (5120 x 4352 at 4 bits 44 -> 29.5 us),
	// and a row then computes as it does in a block of up to 8 (the one-row kernel's 3-bit rows differ in the last bits)
	int mmode = ( size_m == 1 && !EXL3_VOLTA_LAYOUT ) ? 0 : size_m <= 8 ? 1 : 2;
	int num_sms = engine::modules::trellis_get_num_sms( device );

	auto& cache = occ_cache[device < ENGINE_NUM_GPUS ? device : 0];
	auto occupancy = [&]( void* kern, int bdim ) -> int {
		auto it = cache.find( kern );
		if ( it != cache.end() ) return it->second;
		int blocks_per_sm = 1;
		(void) cudaOccupancyMaxActiveBlocksPerMultiprocessor( &blocks_per_sm, kern, bdim, 0 );
		cache[kern] = blocks_per_sm;
		return blocks_per_sm;
	};

	bool smem = K == 5 || K == 6;
	void* kernel = nullptr;
	int cfg = -1;

	if ( K == 5 ) {
		cfg = exl3_gemv_cfg( cc, size_m, size_k, size_n, K, cb, mode, 0 );
		if ( cfg != 1 ) return false;
		kernel = exl3_gemv_select_kernel( K, cb, c_fp32, mmode, 1, smem );
		if ( !kernel ) return false;
	}
	else {
		void* narrow_kernel = exl3_gemv_select_kernel( K, cb, c_fp32, mmode, 0, smem );
		if ( !narrow_kernel ) return false;
		int narrow_coresident = occupancy( narrow_kernel, 512 ) * num_sms;
		cfg = exl3_gemv_cfg( cc, size_m, size_k, size_n, K, cb, mode, narrow_coresident );
		if ( cfg < 0 ) return false;
		kernel = ( cfg == 0 ) ? narrow_kernel : exl3_gemv_select_kernel( K, cb, c_fp32, mmode, cfg, smem );
		if ( !kernel ) return false;
	}

	int block_dim = ( cfg == 0 ) ? 512 : 256;
	int cols = ( cfg == 0 ) ? 32 : 64;

#if defined(USE_ROCM)
	// ROCm: one block per CU. The grid.sync's need every block resident at once, and a grid at HIP's occupancy figure (what the
	// full-width projections reach: N / cols exceeds it) hung a 7900 XTX in the first decode forward. The kernel loops over its
	// column tiles, so a smaller grid only changes how many each block takes
	int max_blocks = num_sms;
#else
	int max_blocks = occupancy( kernel, block_dim ) * num_sms;
#endif
	// The k split by the 2-8-row kernel's residency at every row count: the 9-16-row kernel holds half the blocks an SM (its registers), and
	// split by its own residency it summed each row's k slices in fewer, longer runs than a launch of up to 8 rows. Its column grid shrinks
	// instead (a block takes several column tiles), so a block of 9 to 16 rows computes each row as a single row does
	int split_blocks = max_blocks;
	if ( mmode == 2 ) {
		void* k8 = exl3_gemv_select_kernel( K, cb, c_fp32, 1, cfg, smem );
		if ( k8 ) split_blocks = MAX( split_blocks, occupancy( k8, block_dim ) * num_sms );
	}
	int gx = MIN( size_n / cols, split_blocks );
	int gy = 1;

	if ( cc == CC_OLD && gx < num_sms && size_k >= 1024 ) {
		gy = MIN( EXL3_GEMV_SPLITK_MAX, split_blocks / gx );
		gy = MIN( gy, MAX( 1, size_k / 512 ) );
		// Deterministic split-K reduces through a fixed device workspace (it holds 16 rows of every split width: gx < num_sms caps size_n)
		if ( gy > 1 && static_cast<size_t>( gy ) * size_m * size_n > EXL3_GEMV_SPLITK_WS ) gy = 1;
	}
	gx = MIN( gx, max_blocks / gy );
	int total_grid = gx * gy;
	if ( total_grid < 1 || total_grid > max_blocks ) return false;

	uintptr_t flags = 0;
	int* flags_ptr = (int*) flags;
	GemvMulti mt{};
	if ( multi != nullptr ) mt = *static_cast<const GemvMulti*>( multi );
	void* args[11];
	for ( int i = 0; i < 10; ++i ) args[i] = kernel_args[i];
	args[6] = (void*) &flags_ptr;
	args[10] = (void*) &mt;

	cudaError_t err = cudaLaunchCooperativeKernel(
		kernel,
		dim3( gx, gy, 1 ),
		dim3( block_dim ),
		args,
		0,
		stream
	);

	if ( err != cudaSuccess ) return false;

	if ( launched_kernel ) *launched_kernel = kernel;
	return true;
}

void exl3_gemv(
	const half* A,
	const uint16_t* B,
	void* C,
	const half* suh,
	half* A_had,
	const half* svh,
	int size_m,
	int size_k,
	int size_n,
	int K,
	bool mcg,
	bool mul1,
	bool c_fp32,
	cudaStream_t stream
) {
	int cb = 0;
	if ( mcg ) cb = 1;
	if ( mul1 ) cb = 2;

	int device = 0;
	(void) cudaGetDevice( &device );

#if defined(USE_ROCM)
	if ( exl3_gemv_rocm( A, B, C, suh, A_had, svh, size_m, size_k, size_n, K, mcg, mul1, c_fp32, stream ) ) return;
#endif

	// dp4a int8 path first in the stock tile order: at M=1 it beats both the fp16 GEMV and the Shape 4 GEMM on every per-rank Qwen shape,
	// and it is a plain launch with a fixed workspace, so it captures cleanly. In the Volta tile order the tensor-core GEMV needs no fragment
	// shuffles and takes one row on its 2-8-row kernel: faster than the int8 GEMV at 5 and 6 bits (decode one row: GLM and Qwen4-35B-A3B EXL3
	// -2-3%; a 6-bit LM head shard 664 -> 388 us), ~6% behind it at 4 bits (exl3_int8_rows), and a row then computes as it does in a verify block.
	// The int8 GEMV keeps the widths the tensor-core GEMV does not take (7 and 8 bits)
	if ( exl3_int8_rows( size_m, K ) && exl3_gemv_int8( A, B, C, suh, A_had, svh, size_m, size_k, size_n, K, mcg, mul1, c_fp32, device, stream ) )
		return;

	int* locks = engine::modules::trellis_get_locks( device );

	void* kernel_args[] = {
		(void*) &A,
		(void*) &B,
		(void*) &C,
		(void*) &size_m,
		(void*) &size_k,
		(void*) &size_n,
		(void*) &locks,
		(void*) &suh,
		(void*) &A_had,
		(void*) &svh
	};

	bool ok = exl3_gemv_try_launch(
		kernel_args,
		size_m,
		size_k,
		size_n,
		K,
		cb,
		c_fp32,
		( suh != nullptr && A_had != nullptr && svh != nullptr ),
		device,
		stream,
		nullptr,
		true
	);
	if ( !ok ) {
		exl3_gemm( A, B, C, suh, A_had, svh, size_m, size_k, size_n, K, mcg, mul1, c_fp32, stream );
	}
}

// count projections in one int8 launch (tensor t of input A[t]), where exl3_gemv would take the int8 path for each (false: run them one by one)
bool exl3_gemv_multi(
	const half* const* A,
	int count,
	const uint16_t* const* B,
	void* const* C,
	const half* const* suh,
	const half* const* svh,
	const int* size_n,
	int size_m,
	int size_k,
	int K,
	bool mcg,
	bool mul1,
	bool c_fp32,
	cudaStream_t stream
) {
#if defined(USE_ROCM)
	(void) A; (void) count; (void) B; (void) C; (void) suh; (void) svh; (void) size_n; (void) size_m; (void) size_k; (void) K; (void) mcg; (void) mul1;
	(void) c_fp32; (void) stream;
	return false;
#else
	int device = 0;
	(void) cudaGetDevice( &device );
	// The int8 GEMV for the rows exl3_gemv gives it
	if ( exl3_gemv_int8_enabled() && exl3_int8_rows( size_m, K ) )
		return exl3_gemv_int8_multi( A, count, B, C, suh, svh, size_n, size_m, size_k, K, mcg, mul1, c_fp32, device, stream );
	// Else the tensor-core GEMV over the projections' columns together (one launch: its syncs, and a grid the narrow projections fill together)
	if ( count < 2 || count > EXL3_GEMV_MULTI_MAX || size_m < 1 || size_m > EXL3_GEMV_MAX_M || size_k % 128 ) return false;
	GemvMulti mt{};
	mt.T = count;
	for ( int t = 0; t < count; ++t ) {
		if ( size_n[t] % 128 || suh[t] == nullptr || svh[t] == nullptr ) return false;
		mt.n0[t + 1] = mt.n0[t] + size_n[t];
		mt.A[t] = A[t];
		mt.B[t] = B[t];
		mt.C[t] = C[t];
		mt.suh[t] = suh[t];
		mt.svh[t] = svh[t];
	}
	const int cb = mcg ? 1 : mul1 ? 2 : 0;
	half* A_had = engine::modules::trellis_get_workspace( device, static_cast<size_t>( count ) * size_m * size_k * sizeof( half ) );
	int* locks = engine::modules::trellis_get_locks( device );
	const half* A0 = A[0];
	const uint16_t* B0 = B[0];
	void* C0 = C[0];
	const half* su0 = suh[0];
	const half* sv0 = svh[0];
	int n_total = mt.n0[count];
	void* kernel_args[] = { (void*) &A0, (void*) &B0, (void*) &C0, (void*) &size_m, (void*) &size_k, (void*) &n_total, (void*) &locks, (void*) &su0,
		(void*) &A_had, (void*) &sv0 };
	// the column groups of every tensor whole (the wide configuration's 64 columns)
	for ( int t = 0; t < count; ++t ) if ( size_n[t] % 64 ) return false;
	return exl3_gemv_try_launch( kernel_args, size_m, size_k, n_total, K, cb, c_fp32, true, device, stream, nullptr, true, &mt );
#endif
}
