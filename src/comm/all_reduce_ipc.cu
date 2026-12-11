#include "engine/core/comm.h"
#include "engine/core/batch.h"
#include "engine/runtime/options.h"
#include "engine/backend/cuda/reduce.cuh"
#include "engine/backend/cuda/activation.cuh"
#include "engine/backend/cuda/mhc.cuh"
#include "../kernels/cuda/trellis/ptx.cuh"
#include <cuda_fp16.h>
#include <cstdio>

namespace engine::comm {

// One staging slot per (stage, rank). Sized for a 512-row prefill chunk at hidden 5120 (5 MiB); 16 slots per device.
#define IPC_SLOT_BYTES ( kAllReduceBytes )

// Flag page layout (per rank, uint32 words): [stage(4)][row(AR_MAX_ROWS)][rank(4)] publish flags,
// then a device-resident sequence counter and a block-retire counter. Sequence numbers live
// on the device so launches carry no host-incremented arguments and replay inside CUDA graphs.
#define AR_MAX_ROWS 2048
#define AR_SEQ_WORD ( 4 * AR_MAX_ROWS * 4 )
#define AR_RETIRE_WORD ( AR_SEQ_WORD + 1 )
// A rank's flag words: 4 stages x AR_MAX_ROWS rows x 4 senders, then the sequence and retire words
static constexpr size_t kFlagBytes = ( AR_SEQ_WORD + 64 ) * sizeof( uint32_t );

__device__ __forceinline__ uint32_t* ar_flag( uint32_t* base, uint32_t stage, int row, int p ) {
	return base + ( stage * AR_MAX_ROWS + row ) * 4 + p;
}

__device__ __forceinline__ uint32_t ar_next_seq( const uint32_t* local_flags ) {
	return *reinterpret_cast<const volatile uint32_t*>( local_flags + AR_SEQ_WORD ) + 1;
}

// Last block to finish publishes seq as consumed; the next launch (stream-ordered) reads seq + 1
__device__ __forceinline__ void ar_retire( uint32_t* local_flags, uint32_t seq ) {
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		if ( atomicAdd( local_flags + AR_RETIRE_WORD, 1u ) == gridDim.x - 1 ) {
			local_flags[AR_RETIRE_WORD] = 0;
			local_flags[AR_SEQ_WORD] = seq;
			__threadfence();
		}
	}
}

// Last block to finish publishes seq as consumed (a grid of `blocks` blocks)
__device__ __forceinline__ void ar_retire_n( uint32_t* local_flags, uint32_t seq, unsigned blocks ) {
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		if ( atomicAdd( local_flags + AR_RETIRE_WORD, 1u ) == blocks - 1 ) {
			local_flags[AR_RETIRE_WORD] = 0;
			local_flags[AR_SEQ_WORD] = seq;
			__threadfence();
		}
	}
}

// Publishes this rank's slot of the row (its stores fenced and the block synchronized before) and waits for every peer's: lane 0 releases
// the flag while lane p polls peer p's, so the remote polls overlap; the barrier after hands the peers' slots to the whole block
template <int NR>
__device__ __forceinline__ void ar_publish_wait( uint32_t* const* flags, int rank, uint32_t stage, int row, uint32_t seq ) {
	if ( threadIdx.x == 0 ) stg_release_sys_u32( ar_flag( flags[rank], stage, row, rank ), seq );
	if ( threadIdx.x < NR && static_cast<int>( threadIdx.x ) != rank ) {
		const uint32_t* f = ar_flag( flags[threadIdx.x], stage, row, threadIdx.x );
		while ( ldg_acquire_sys_u32( f ) < seq ) __nanosleep( 32 );
	}
	__syncthreads();
}

#if defined(USE_ROCM)
// __ldcv (fetch again, never a cached copy): the peers' staged rows read at system scope
__device__ __forceinline__ uint4 __ldcv( const uint4* p ) {
	const uint32_t* s = reinterpret_cast<const uint32_t*>( p );
	return make_uint4( __hip_atomic_load( s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM ), __hip_atomic_load( s + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM ),
		__hip_atomic_load( s + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM ), __hip_atomic_load( s + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM ) );
}
#endif

#if !defined(USE_ROCM)
// LL exchange for decode rows (rows x hidden x 4 bytes within a slot): a sender writes its row straight into slot (stage, sender) of every
// peer, every 8 data bytes as 16 bytes {d0, seq, d1, seq} (NCCL's LL lines: the all-reduce's sequence number beside every 4 data bytes),
// and a reader spins on its own memory until both flags of a line carry seq. A line whose flag is seen has its data, so the exchange needs
// no fence, no separate flag and no read across the link. Slot (stage, q) of rank p is only ever written this way for q != p (the
// pull kernels stage in slot (stage, p) of their own rank), and seq never repeats, so a stale line never passes.
#define AR_LL 1
__device__ __forceinline__ void ll_store( uint4* p, uint32_t d0, uint32_t d1, uint32_t flag ) {
	asm volatile( "st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"( p ), "r"( d0 ), "r"( flag ), "r"( d1 ), "r"( flag ) : "memory" );
}
// Data units [u0, u1) (8 halves each) of the row to every peer's slot (stage, rank): two LL lines a unit
template <int NR>
__device__ __forceinline__ void ll_send( const uint4* src, const void* const* peer_slots, int rank, uint32_t stage, int row, size_t n4, size_t u0, size_t u1,
	uint32_t seq ) {
	uint4* dst[NR];
	#pragma unroll
	for ( int p = 0; p < NR; ++p ) dst[p] = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES ) + 2 * row * n4;
	for ( size_t i = u0 + threadIdx.x; i < u1; i += blockDim.x ) {
		const uint4 v = src[i];
		#pragma unroll
		for ( int p = 0; p < NR; ++p ) {
			if ( p == rank ) continue;
			ll_store( dst[p] + 2 * i, v.x, v.y, seq );
			ll_store( dst[p] + 2 * i + 1, v.z, v.w, seq );
		}
	}
}
__device__ __forceinline__ uint4 ll_read( const uint4* p ) {
	uint4 v;
	asm volatile( "ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"( v.x ), "=r"( v.y ), "=r"( v.z ), "=r"( v.w ) : "l"( p ) : "memory" );
	return v;
}
// Unit i of the rows the peers sent: hp[offset] the unit of rank ( rank + offset ) % NR, own the caller's own unit (offset 0). The peers'
// lines are read at once and only the ones whose flags do not carry seq yet are read again, so a thread waits about one round trip
template <int NR>
__device__ __forceinline__ void ll_gather( __half ( *hp )[8], const uint4 own, const uint4* const* lines, size_t i, uint32_t seq ) {
	*reinterpret_cast<uint4*>( hp[0] ) = own;
	uint4 v[NR][2];
	#pragma unroll
	for ( int offset = 1; offset < NR; ++offset ) {
		v[offset][0] = ll_read( lines[offset] + 2 * i );
		v[offset][1] = ll_read( lines[offset] + 2 * i + 1 );
	}
	for ( ;; ) {
		bool ready = true;
		#pragma unroll
		for ( int offset = 1; offset < NR; ++offset ) {
			#pragma unroll
			for ( int h = 0; h < 2; ++h ) {
				if ( v[offset][h].y != seq || v[offset][h].w != seq ) {
					ready = false;
					v[offset][h] = ll_read( lines[offset] + 2 * i + h );
				}
			}
		}
		if ( ready ) break;
	}
	#pragma unroll
	for ( int offset = 1; offset < NR; ++offset ) *reinterpret_cast<uint4*>( hp[offset] ) = make_uint4( v[offset][0].x, v[offset][0].z, v[offset][1].x, v[offset][1].z );
}
// This rank's slots (stage, ( rank + offset ) % NR), row `row`, in LL lines
template <int NR>
__device__ __forceinline__ void ll_lines( const uint4** lines, const void* const* peer_slots, int rank, uint32_t stage, int row, size_t n4 ) {
	#pragma unroll
	for ( int offset = 0; offset < NR; ++offset ) {
		const int p = ( rank + offset ) % NR;
		lines[offset] = reinterpret_cast<const uint4*>( static_cast<const uint8_t*>( peer_slots[rank] ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES ) + 2 * row * n4;
	}
}
#endif

template <int NR, bool LL>
__global__ __launch_bounds__( 512 )
void all_reduce_rms_norm_ring_kernel(
	int rank,
	const void* __restrict__ p0,
	const void* __restrict__ p1,
	const void* __restrict__ p2,
	const void* __restrict__ p3,
	uint32_t* __restrict__ f0,
	uint32_t* __restrict__ f1,
	uint32_t* __restrict__ f2,
	uint32_t* __restrict__ f3,
	half* __restrict__ x,
	half* __restrict__ residual,
	const half* __restrict__ weight,
	int hidden_size,
	float eps,
	float constant_bias = 1.0f,
	half* __restrict__ out = nullptr
) {
	int row = blockIdx.x;
	size_t row_elems = static_cast<size_t>( hidden_size );
	size_t n4 = row_elems / 8; // 8 half elements per 128-bit uint4

	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };

	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	uint8_t* my_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[rank] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES;
	uint4* my_slot = reinterpret_cast<uint4*>( my_staging ) + row * n4;
	const uint4* src_x = ( (const uint4*) ( x + row * row_elems ) );

	const uint4* r_ptrs[NR];
#if AR_LL
	if constexpr ( LL ) {
		// grid (rows, AR_LL_GROUPS): every block of the row sends its share; the first then reduces the whole row, the others are done
		const size_t per = ( n4 + gridDim.y - 1 ) / gridDim.y, u0 = blockIdx.y * per;
		ll_send<NR>( src_x, peer_slots, rank, stage, row, n4, u0, min( n4, u0 + per ), seq );
		if ( blockIdx.y != 0 ) {
			ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
			return;
		}
		ll_lines<NR>( r_ptrs, peer_slots, rank, stage, row, n4 );
	}
	else
#endif
	{
		// Step 1: publish local X slice to my staging slot
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
			my_slot[i] = src_x[i];
		}

		__threadfence_system();
		__syncthreads();

		// Step 2: per-row synchronization across the NR ranks using system-scope flags
		if ( threadIdx.x == 0 ) {
			stg_release_sys_u32( ar_flag( flags[rank], stage, row, rank ), seq );
		}
		__syncwarp();

		if ( threadIdx.x < NR ) {
			int p = threadIdx.x;
			if ( p != rank ) {
				uint32_t* flag_ptr = ar_flag( flags[p], stage, row, p );
				int spins = 0;
				while ( ldg_acquire_sys_u32( flag_ptr ) < seq ) {
					if ( ++spins > 64 ) {
						__nanosleep( 32 );
					}
				}
			}
		}
		__syncthreads();

		// Step 3: contention-free ring accumulation across NR peers
		#pragma unroll
		for ( int offset = 0; offset < NR; ++offset ) {
			int p = ( rank + offset ) % NR;
			uint8_t* p_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES;
			r_ptrs[offset] = reinterpret_cast<const uint4*>( p_staging ) + row * n4;
		}
	}

	float local_sum_sq = 0.0f;
	half* row_res = residual + row * row_elems;
	half* row_x = x + row * row_elems;

	for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
		__half hp[NR][8];
#if AR_LL
		if constexpr ( LL ) ll_gather<NR>( hp, src_x[i], r_ptrs, i, seq );
		else
#endif
		{
			#pragma unroll
			for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];
		}

		uint4 vr = *( (const uint4*) ( row_res + i * 8 ) );
		__half hr[8];
		*reinterpret_cast<uint4*>( hr ) = vr;

		__half h_new_res[8];
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float sum = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) sum += __half2float( hp[r][k] );
			float res_val = sum + __half2float( hr[k] );
			h_new_res[k] = __float2half_rn( res_val );
			local_sum_sq = fmaf( res_val, res_val, local_sum_sq );
		}

		*( (uint4*) ( row_res + i * 8 ) ) = *reinterpret_cast<uint4*>( h_new_res );
	}

	// Step 4: block-level reduction of sum_sq
	local_sum_sq = engine::math::warp_sum( local_sum_sq );

	__shared__ float s_block_sum_sq;
	__shared__ float s_warp_sums[8];
	int warp_id = threadIdx.x >> 5;
	int lane_id = threadIdx.x & 31;

	if ( lane_id == 0 ) {
		s_warp_sums[warp_id] = local_sum_sq;
	}
	__syncthreads();

	if ( warp_id == 0 ) {
		float warp_sum = ( lane_id < 8 ) ? s_warp_sums[lane_id] : 0.0f;
		warp_sum = engine::math::warp_sum<4>( warp_sum );
		if ( lane_id == 0 ) {
			s_block_sum_sq = rsqrtf( warp_sum / static_cast<float>( hidden_size ) + eps );
		}
	}
	__syncthreads();

	float inv_rms = s_block_sum_sq;

	// Step 5: normalize residual with weight and write to out (or x if out is null)
	half* dst_row = ( out != nullptr ) ? ( out + row * row_elems ) : row_x;
	for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
		uint4 vr = *( (const uint4*) ( row_res + i * 8 ) );
		uint4 vw = *( (const uint4*) ( weight + i * 8 ) );
		__half hr[8], hw[8], hx[8];
		*reinterpret_cast<uint4*>( hr ) = vr;
		*reinterpret_cast<uint4*>( hw ) = vw;

		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float r_val = __half2float( hr[k] );
			float w_val = ( weight != nullptr ) ? ( __half2float( hw[k] ) + constant_bias ) : 1.0f;
			hx[k] = __float2half_rn( r_val * w_val * inv_rms );
		}

		*( (uint4*) ( dst_row + i * 8 ) ) = *reinterpret_cast<uint4*>( hx );
	}

	ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
}

template <int NR>
__global__ __launch_bounds__( 256 )
void all_reduce_ring_kernel(
	int rank,
	const void* __restrict__ p0,
	const void* __restrict__ p1,
	const void* __restrict__ p2,
	const void* __restrict__ p3,
	uint32_t* __restrict__ f0,
	uint32_t* __restrict__ f1,
	uint32_t* __restrict__ f2,
	uint32_t* __restrict__ f3,
	half* __restrict__ x,
	int hidden_size
) {
	int row = blockIdx.x;
	size_t row_elems = static_cast<size_t>( hidden_size );
	size_t n4 = row_elems / 8;

	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };

	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	uint8_t* my_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[rank] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES;
	uint4* my_slot = reinterpret_cast<uint4*>( my_staging ) + row * n4;
	const uint4* src_x = ( (const uint4*) ( x + row * row_elems ) );

	for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
		my_slot[i] = src_x[i];
	}

	__threadfence_system();
	__syncthreads();

	ar_publish_wait<NR>( flags, rank, stage, row, seq );

	const uint4* r_ptrs[NR];
	#pragma unroll
	for ( int offset = 0; offset < NR; ++offset ) {
		int p = ( rank + offset ) % NR;
		uint8_t* p_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES;
		r_ptrs[offset] = reinterpret_cast<const uint4*>( p_staging ) + row * n4;
	}

	half* row_x = x + row * row_elems;
	for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
		__half hp[NR][8], h_sum[8];
		#pragma unroll
		for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];

		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float s = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) s += __half2float( hp[r][k] );
			h_sum[k] = __float2half_rn( s );
		}

		*( (uint4*) ( row_x + i * 8 ) ) = *reinterpret_cast<uint4*>( h_sum );
	}

	ar_retire( flags[rank], seq );
}

// Row ownership in prefill (a rank owns rows [rank * per, rank * per + per) of a chunk or window), push style: a sender writes its rows straight into the
// receiver's slot (stage, sender) and raises the receiver's flag (stage, row, sender) after a system fence, so a receiver polls its own memory and
// reads its own slots; no read crosses the link. Slot (stage, q) of rank p is otherwise written only by the LL kernels of rank q, and a flag word
// (stage, row, q) of rank p only by rank q here (the pull kernels raise their own rank's word in their own array). A rank waits in a call for
// every peer that sends it rows; one without rows of its own in a span waits for none in that reduce-scatter call while every peer waits for
// it, so no rank runs the four calls ahead that would rewrite a stage still being read (as for the ring kernels).
// reduce_scatter_rows: a rank's own rows of x become the sums over the ranks, its own row first, then the peers in rank order from it (the ring
// kernel's order); all_gather_rows: every rank receives the owners' rows of buf (row_bytes each)
// A call covers span s of the rows: sub rows of every owner's range (owner q's rows [q * per + s * sub, ... + sub)), so every rank sends and
// receives the same amount in each call; slot rows and flags go by position b in the span (owner b / sub). A block takes a few positions
// (bench_all_reduce BENCH_AR=rs / ag at 512 rows: 2 for the reduce-scatter, 4 for the all-gather): it pushes the rows other ranks own first,
// then one thread fences and raises their flags (a release after the block's barrier covers every thread's stores), then it finishes its
// incoming rows
#define AR_RB_RS 2
#define AR_RB_AG 4
// Row of span position b (owner *q), or -1 past the owner's rows
__device__ __forceinline__ int ar_span_row( int b, int s, int sub, int per, int rows, int* q ) {
	*q = b / sub;
	const int i = s * sub + b % sub;
	return i < min( per, rows - *q * per ) ? *q * per + i : -1;
}

template <int NR>
__global__ __launch_bounds__( 256 )
void reduce_scatter_rows_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, half* __restrict__ x, int rows, int hidden_size,
	int per, int s, int sub ) {
	const int b0 = blockIdx.x * AR_RB_RS, b1 = min( NR * sub, b0 + AR_RB_RS );
	const size_t n4 = static_cast<size_t>( hidden_size ) / 8;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] ), stage = seq & 3;
	bool any_own = false, any_push = false;
	for ( int b = b0; b < b1; ++b ) {
		int owner;
		const int row = ar_span_row( b, s, sub, per, rows, &owner );
		if ( row < 0 ) continue;
		if ( owner == rank ) { any_own = true; continue; }
		any_push = true;
		// this rank's partial of the row into the owner's slot (stage, rank)
		uint4* dst = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[owner] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES ) + b * n4;
		const uint4* src = reinterpret_cast<const uint4*>( x + static_cast<size_t>( row ) * hidden_size );
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) dst[i] = src[i];
	}
	if ( any_push ) {
		__syncthreads();
		if ( threadIdx.x == 0 ) {
			__threadfence_system();
			for ( int b = b0; b < b1; ++b ) {
				int owner;
				if ( ar_span_row( b, s, sub, per, rows, &owner ) >= 0 && owner != rank ) stg_release_sys_u32( ar_flag( flags[owner], stage, b, rank ), seq );
			}
		}
	}
	if ( any_own ) {
		for ( int b = b0; b < b1; ++b ) {
			int owner;
			if ( ar_span_row( b, s, sub, per, rows, &owner ) < 0 || owner != rank ) continue;
			if ( threadIdx.x < NR && static_cast<int>( threadIdx.x ) != rank ) {
				const uint32_t* f = ar_flag( flags[rank], stage, b, threadIdx.x );
				while ( ldg_acquire_sys_u32( f ) < seq ) __nanosleep( 64 );
			}
		}
		__syncthreads();
		for ( int b = b0; b < b1; ++b ) {
			int owner;
			const int row = ar_span_row( b, s, sub, per, rows, &owner );
			if ( row < 0 || owner != rank ) continue;
			uint4* row_x = reinterpret_cast<uint4*>( x + static_cast<size_t>( row ) * hidden_size );
			const uint4* r_ptrs[NR];
			r_ptrs[0] = row_x;
			#pragma unroll
			for ( int offset = 1; offset < NR; ++offset ) {
				const int p = ( rank + offset ) % NR;
				r_ptrs[offset] = reinterpret_cast<const uint4*>( static_cast<const uint8_t*>( peer_slots[rank] ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES ) + b * n4;
			}
			for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
				__half hp[NR][8], h_sum[8];
				#pragma unroll
				for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r == 0 ? r_ptrs[0][i] : __ldcv( r_ptrs[r] + i );
				#pragma unroll
				for ( int k = 0; k < 8; ++k ) {
					float sum = __half2float( hp[0][k] );
					#pragma unroll
					for ( int r = 1; r < NR; ++r ) sum += __half2float( hp[r][k] );
					h_sum[k] = __float2half_rn( sum );
				}
				row_x[i] = *reinterpret_cast<uint4*>( h_sum );
			}
		}
	}
	ar_retire( flags[rank], seq );
}

template <int NR>
__global__ __launch_bounds__( 256 )
void all_gather_rows_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, uint8_t* __restrict__ buf, size_t row_bytes, int rows,
	int per, int s, int sub ) {
	const int b0 = blockIdx.x * AR_RB_AG, b1 = min( NR * sub, b0 + AR_RB_AG );
	const size_t n4 = row_bytes / 16;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] ), stage = seq & 3;
	bool any_own = false, any_wait = false;
	for ( int b = b0; b < b1; ++b ) {
		int owner;
		const int row = ar_span_row( b, s, sub, per, rows, &owner );
		if ( row < 0 ) continue;
		if ( owner != rank ) { any_wait = true; continue; }
		any_own = true;
		// the row into every peer's slot (stage, rank)
		const uint4* src = reinterpret_cast<const uint4*>( buf + static_cast<size_t>( row ) * row_bytes );
		uint4* dst[NR];
		#pragma unroll
		for ( int p = 0; p < NR; ++p )
			dst[p] = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES + b * row_bytes );
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) {
			const uint4 v = src[i];
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) if ( p != rank ) dst[p][i] = v;
		}
	}
	if ( any_own ) {
		__syncthreads();
		if ( threadIdx.x == 0 ) __threadfence_system();
		__syncthreads();
		if ( threadIdx.x < NR && static_cast<int>( threadIdx.x ) != rank ) {
			for ( int b = b0; b < b1; ++b ) {
				int owner;
				if ( ar_span_row( b, s, sub, per, rows, &owner ) >= 0 && owner == rank ) stg_release_sys_u32( ar_flag( flags[threadIdx.x], stage, b, rank ), seq );
			}
		}
	}
	if ( any_wait ) {
		if ( threadIdx.x == 0 ) {
			for ( int b = b0; b < b1; ++b ) {
				int owner;
				if ( ar_span_row( b, s, sub, per, rows, &owner ) < 0 || owner == rank ) continue;
				const uint32_t* f = ar_flag( flags[rank], stage, b, owner );
				while ( ldg_acquire_sys_u32( f ) < seq ) __nanosleep( 64 );
			}
		}
		__syncthreads();
		for ( int b = b0; b < b1; ++b ) {
			int owner;
			const int row = ar_span_row( b, s, sub, per, rows, &owner );
			if ( row < 0 || owner == rank ) continue;
			const uint4* src = reinterpret_cast<const uint4*>( static_cast<const uint8_t*>( peer_slots[rank] ) + ( (size_t) stage * 4 + owner ) * IPC_SLOT_BYTES + b * row_bytes );
			uint4* dst = reinterpret_cast<uint4*>( buf + static_cast<size_t>( row ) * row_bytes );
			for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) dst[i] = __ldcv( src + i );
		}
	}
	ar_retire( flags[rank], seq );
}


// Streaming reduce-scatter, for a window whose share per owner fits one staging slot: a push kernel streams every outgoing row to all peers at
// once (stores to one peer at a time fill one link pair; to the three in turn, all of them), each block fencing once and raising its flag (stage,
// block, sender) on every peer at its end; a finishing kernel waits for every peer's push blocks and sums the rank's own rows (its own row first,
// then the peers in rank order from it, as the span kernel). The push kernel takes the call's sequence number and leaves it unretired, the
// finishing kernel (next in the stream) takes the same one and retires it.
#define AR_STREAM_BLOCKS 160

__device__ __forceinline__ int ar_owner_rows( int q, int per, int rows ) {
	return max( 0, min( per, rows - q * per ) );
}

template <int NR>
__device__ __forceinline__ void ar_stream_wait( uint32_t* const* flags, int rank, uint32_t stage, uint32_t seq, int push_blocks ) {
	for ( int k = threadIdx.x; k < push_blocks * NR; k += blockDim.x ) {
		const int p = k % NR;
		if ( p == rank ) continue;
		const uint32_t* f = ar_flag( flags[rank], stage, k / NR, p );
		while ( ldg_acquire_sys_u32( f ) < seq ) __nanosleep( 64 );
	}
	__syncthreads();
}

template <int NR>
__device__ __forceinline__ void ar_stream_publish( uint32_t* const* flags, int rank, uint32_t stage, uint32_t seq ) {
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		__threadfence_system();
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) stg_release_sys_u32( ar_flag( flags[( rank + o ) % NR], stage, blockIdx.x, rank ), seq );
	}
}

template <int NR>
__global__ __launch_bounds__( 256 )
void rs_push_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, const half* __restrict__ x, int rows, int hidden_size,
	int per ) {
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] ), stage = seq & 3;
	const size_t n4 = static_cast<size_t>( hidden_size ) / 8, total = static_cast<size_t>( per ) * n4, stride = static_cast<size_t>( gridDim.x ) * blockDim.x;
	uint4* dst[NR];
	const uint4* src[NR];
	size_t lim[NR];
	#pragma unroll
	for ( int o = 1; o < NR; ++o ) {
		const int q = ( rank + o ) % NR;
		dst[o] = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[q] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES );
		src[o] = reinterpret_cast<const uint4*>( x + static_cast<size_t>( q ) * per * hidden_size );
		lim[o] = static_cast<size_t>( ar_owner_rows( q, per, rows ) ) * n4;
	}
	for ( size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x; i < total; i += stride ) {
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) if ( i < lim[o] ) dst[o][i] = src[o][i];
	}
	ar_stream_publish<NR>( flags, rank, stage, seq );
}

template <int NR>
__global__ __launch_bounds__( 256 )
void rs_finish_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, half* __restrict__ x, int rows, int hidden_size,
	int per, int push_blocks ) {
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] ), stage = seq & 3;
	ar_stream_wait<NR>( flags, rank, stage, seq, push_blocks );
	const size_t n4 = static_cast<size_t>( hidden_size ) / 8, total = static_cast<size_t>( ar_owner_rows( rank, per, rows ) ) * n4;
	uint4* row_x = reinterpret_cast<uint4*>( x + static_cast<size_t>( rank ) * per * hidden_size );
	const uint4* r_ptrs[NR];
	r_ptrs[0] = row_x;
	#pragma unroll
	for ( int offset = 1; offset < NR; ++offset ) {
		const int p = ( rank + offset ) % NR;
		r_ptrs[offset] = reinterpret_cast<const uint4*>( static_cast<const uint8_t*>( peer_slots[rank] ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES );
	}
	for ( size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>( gridDim.x ) * blockDim.x ) {
		__half hp[NR][8], h_sum[8];
		#pragma unroll
		for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r == 0 ? r_ptrs[0][i] : __ldcv( r_ptrs[r] + i );
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float sum = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) sum += __half2float( hp[r][k] );
			h_sum[k] = __float2half_rn( sum );
		}
		row_x[i] = *reinterpret_cast<uint4*>( h_sum );
	}
	ar_retire( flags[rank], seq );
}


// ---- Fused gated-residual site for decode and verify rows (qwen4_exp at tp 4) ----
// One kernel for the site after a sublayer: the all-reduce of the sublayer's partial y (rank 0's gated shared-expert addend folded in), the gated
// add into the fp32 streams x [rows, 4, hidden], the per-stream RMS norm, this rank's quarter of the down projection (rank / 4 columns of t; every
// rank also the 4 post outputs), the exchange of t, this rank's quarter of the hidden columns of the up-mix, and the exchange of the mixed rows.
// Grid hidden / 32 blocks (64 at hidden 2048, 80 at 2560, every one resident): a block takes a 128-wide slice of the flat streams for the add, the
// norm and the down projection's partial sums over that slice, and 8 hidden columns of the up-mix; its weights are loaded while it waits for
// peers. The exchanges are LL lines (8 data bytes and the call's sequence number in one 16-byte store, polled until the number matches: no fences,
// no flags); one in-kernel barrier hands the partial squares and the partial sums between blocks (the down projection runs on x (1 + norm_w), its
// sums over the blocks take each stream's 1 / rms). Every sum runs in a fixed order that does not depend on the row count (the warp reductions
// keep warp_sum's operand order), the ranks' in rank order, so a row's result is the same in any batch and the replicas of x, post and mixed stay
// bit-identical. Slot (stage, sender) regions: y lines at 0, t lines at kHcxT, mixed lines at kHcxM. The code is kept small: a site runs it
// once a launch, and after the expert kernels it is fetched cold (their code evicts it from the multiprocessors' instruction caches), so
// the down outputs and the up-mix's t run as rolled loops, indices that would divide by a runtime count multiply and shift, and the phase
// stamps (hcx_prof) live in their own instantiation (8 rows: 5072 -> 3424 instructions, forward -4%).
#define HCX_MAX_ROWS 32
#define HCX_BAR ( AR_SEQ_WORD + 10 )
static constexpr size_t kHcxT = size_t( 320 ) << 10, kHcxM = size_t( 384 ) << 10;
static constexpr int kHcxMaxRank = 320, kHcxPad = 16;   // t and up rows in shared memory: rank_total + kHcxPad wide (no bank conflicts in the up-mix)

#if AR_LL   // LL lines and PTX loads: the fused site is CUDA only (hc_site_fits is false elsewhere)

// Sense barrier over the grid (every block resident): the last block to arrive resets the count and bumps the generation word
__device__ __forceinline__ void hcx_grid_barrier( uint32_t* local_flags, int word ) {
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		volatile uint32_t* gen = local_flags + word + 1;
		const uint32_t g = *gen;
		__threadfence();
		if ( atomicAdd( local_flags + word, 1u ) == gridDim.x - 1 ) {
			local_flags[word] = 0;
			__threadfence();
			atomicAdd( local_flags + word + 1, 1u );
		}
		else {
			while ( *gen == g ) __nanosleep( 32 );
		}
		__threadfence();
	}
	__syncthreads();
}

// An LL line in this GPU's memory, read at GPU scope through the L2 the peers' stores land in. No memory clobber: a line carries its own flags,
// so nothing has to be ordered around the read, and a clobber would make the compiler reload every pointer kept in memory before each read.
__device__ __forceinline__ uint4 hcx_ll_read( const uint4* p ) {
	uint4 v;
	asm volatile( "ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"( v.x ), "=r"( v.y ), "=r"( v.z ), "=r"( v.w ) : "l"( p ) );
	return v;
}

// The data of lines p[i] (null: none) once their flags carry seq: all read at once, then only the missing ones again
template <int N>
__device__ __forceinline__ void hcx_ll_wait_n( const uint4* const ( &p )[N], uint32_t seq, uint2 ( &out )[N] ) {
	uint4 v[N];
	#pragma unroll
	for ( int i = 0; i < N; ++i ) v[i] = p[i] != nullptr ? hcx_ll_read( p[i] ) : make_uint4( 0, seq, 0, seq );
	for ( ;; ) {
		bool ready = true;
		#pragma unroll
		for ( int i = 0; i < N; ++i ) ready &= v[i].y == seq && v[i].w == seq;
		if ( ready ) break;
		__nanosleep( 200 );
		#pragma unroll
		for ( int i = 0; i < N; ++i ) if ( v[i].y != seq || v[i].w != seq ) v[i] = hcx_ll_read( p[i] );
	}
	#pragma unroll
	for ( int i = 0; i < N; ++i ) out[i] = make_uint2( v[i].x, v[i].z );
}

// One thread waits for a single line before its block reads the rest: thousands of threads polling every line would flood the L2 the blocks
// still computing need (the batched reads after it still check every line)
__device__ __forceinline__ void hcx_probe( const uint4* p, uint32_t seq ) {
	for ( ;; ) {
		const uint4 v = hcx_ll_read( p );
		if ( v.y == seq && v.w == seq ) return;
		__nanosleep( 200 );
	}
}

// Sums V values a lane over the lanes at xor offsets O, O / 2, .., 1. Each step a lane keeps the half of its values its offset bit selects and adds
// the partner's copy of that half; once one value is left the steps are plain butterfly adds. Every value gets exactly the adds of a butterfly
// (warp_sum's order), so its bits do not depend on V. Afterwards a lane holds the values from hcx_halved_base on (V / 2^steps of them, at least one),
// the same in the lanes that differ only in hcx_rest_mask's bits.
template <int V, int O>
__device__ __forceinline__ void hcx_halve( float* v, int lane ) {
	if constexpr ( O > 0 ) {
		if constexpr ( V > 1 ) {
			const bool hi = lane & O;
			#pragma unroll
			for ( int i = 0; i < V / 2; ++i ) {
				const float send = hi ? v[i] : v[i + V / 2];
				const float keep = hi ? v[i + V / 2] : v[i];
				v[i] = keep + __shfl_xor_sync( 0xffffffffu, send, O );
			}
			hcx_halve<V / 2, O / 2>( v, lane );
		}
		else {
			v[0] += __shfl_xor_sync( 0xffffffffu, v[0], O );
			hcx_halve<1, O / 2>( v, lane );
		}
	}
}
template <int V, int O>
__device__ __forceinline__ int hcx_halved_base( int lane ) {
	int base = 0, n = V;
	#pragma unroll
	for ( int o = O; o > 0; o >>= 1 ) {
		if ( n > 1 ) {
			if ( lane & o ) base += n / 2;
			n /= 2;
		}
	}
	return base;
}
template <int V, int O>
__device__ __forceinline__ constexpr int hcx_rest_mask() {
	int mask = 0, n = V;
	for ( int o = O; o > 0; o >>= 1 ) {
		if ( n > 1 ) n /= 2;
		else mask |= o;
	}
	return mask;
}

template <int NR, int R, bool PROF>
__global__ __launch_bounds__( 256, 1 )
void hcx_site_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, const half* __restrict__ y,
	const half* __restrict__ addend, const float* __restrict__ addend_gate, float* __restrict__ x, float* __restrict__ post, const half* __restrict__ norm_w,
	const half* __restrict__ down, const half* __restrict__ inject, const half* __restrict__ up, half* __restrict__ mixed, float* __restrict__ scratch, int rows,
	int hidden, int rank_total, float eps, unsigned long long* prof ) {
	constexpr int HC = 4, KS = 128, DPB = 8;
	constexpr int KR = ( kHcxMaxRank / NR + HC + 15 ) / 16;            // down / inject outputs a half-warp at most
	constexpr int UA = HC * DPB / 8, UE = ( kHcxMaxRank / 8 + 31 ) / 32;   // up rows a warp, 16-byte pieces of a row a lane
	auto mark = [&]( int k ) { if ( PROF && threadIdx.x == 0 && ( blockIdx.x == 0 || blockIdx.x == gridDim.x - 1 ) ) { unsigned long long t; asm volatile( "mov.u64 %0, %%globaltimer;" : "=l"( t ) ); prof[( blockIdx.x == 0 ? 0 : 16 ) + k] = t; } };
	mark( 0 );
	// floor( i / nchunk ) for i < 96 as ( i * mag ) >> 16, mag = ceil( 65536 / nchunk ): exact while nchunk < 683 (the excess stays below 96 / 65536)
	const int nchunk = hidden / KS;
	const unsigned mag = ( 65535u + nchunk ) / nchunk;
	auto chunk_of = [&]( int i ) { return static_cast<int>( ( static_cast<unsigned>( i ) * mag ) >> 16 ); };
	const int b = blockIdx.x, G = gridDim.x, s = chunk_of( b ), c = b - s * nchunk, d0 = c * KS;
	const int flat = HC * hidden, own = rank_total / NR, own_d = hidden / NR, O = own + HC, pairs = own / 2, upr = rank_total + kHcxPad, h4 = hidden / 4;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* const my_flags = rank == 0 ? f0 : rank == 1 ? f1 : rank == 2 ? f2 : f3;
	const uint32_t seq = ar_next_seq( my_flags ), stage = seq & 3;
	// peer p's slot (stage, q): sends only, p a constant of an unrolled loop (a runtime index puts the pointer array in local memory)
	auto lines = [&]( int p, int q, size_t off ) { return reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES + off ); };
	// this rank's slot (stage, q): the reads
	const uint8_t* own_slots = static_cast<const uint8_t*>( rank == 0 ? p0 : rank == 1 ? p1 : rank == 2 ? p2 : p3 );
	auto own_line = [&]( int q, size_t off ) { return reinterpret_cast<const uint4*>( own_slots + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES + off ); };
	float* part_ss = scratch;                                         // [rows][G]: partial squares
	float* part_t = part_ss + static_cast<size_t>( G ) * rows;        // [O][rows][G]: partial down / inject sums
	extern __shared__ float4 s_dyn4[];
	float* s_t = reinterpret_cast<float*>( s_dyn4 );                  // [R][upr]: every rank's t
	half* s_up = reinterpret_cast<half*>( s_t + R * upr );            // [HC][DPB][upr]: this block's up rows
	// over s_t, dead before it is written: x (1 + norm_w) over this block's slice (P1 / P2), the partial squares staged for the per-stream sums
	float ( *s_n )[KS] = reinterpret_cast<float ( * )[KS]>( s_t );   // [R][KS]
	float* s_ss = s_t + R * KS;                                       // [rows][G]
	__shared__ float s_rstd[R][HC];
	__shared__ float s_nm[R][HC][DPB];   // the normed streams at this block's up-mix columns
	__shared__ float s_g[R][HC][DPB];    // gate * normed
	__shared__ __align__( 16 ) half s_mix[R][DPB];

	// four halves of this rank's y as they are sent: y plus rank 0's gated shared-expert addend, rounded to fp16
	auto own_y4 = [&]( int r, int d ) {
		half h[4];
		#pragma unroll
		for ( int k = 0; k < 4; ++k ) {
			float v = __half2float( y[static_cast<size_t>( r ) * hidden + d + k] );
			if ( addend != nullptr ) v += addend_gate[r] * __half2float( addend[static_cast<size_t>( r ) * hidden + d + k] );
			h[k] = __float2half_rn( v );
		}
		return *reinterpret_cast<const uint2*>( h );
	};
	// P0 / P1 rows: a warp a row (r = warp + 8 k), lane j the 4 columns d0 + 4 j
	constexpr int P1N = ( R + 7 ) / 8;
	const int dl = lane * 4, d = d0 + dl;
	uint2 mine[P1N];
	// P0: the blocks of stream 0 send this rank's chunk of y to every peer, an LL line per 4 halves
	#pragma unroll
	for ( int k = 0; k < P1N; ++k ) {
		const int r = warp + 8 * k;
		if ( r < rows ) {
			mine[k] = own_y4( r, d );
			if ( s == 0 ) {
				#pragma unroll
				for ( int p = 0; p < NR; ++p ) if ( p != rank ) ll_store( lines( p, rank, 0 ) + static_cast<size_t>( r ) * h4 + d / 4, mine[k].x, mine[k].y, seq );
			}
		}
	}
	mark( 1 );
	// P1 reads first (the peers' lines, x, post, the norm weights), then the down weights: reads issued after the weights would wait for them
	float4 xv[P1N];
	float pv[P1N];
	uint4 lv[P1N][NR];
	#pragma unroll
	for ( int k = 0; k < P1N; ++k ) {
		const int r = warp + 8 * k;
		#pragma unroll
		for ( int p = 0; p < NR; ++p ) lv[k][p] = make_uint4( 0, seq, 0, seq );
		if ( r < rows ) {
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) if ( p != rank ) lv[k][p] = hcx_ll_read( own_line( p, 0 ) + static_cast<size_t>( r ) * h4 + d / 4 );
			xv[k] = *reinterpret_cast<const float4*>( x + ( static_cast<size_t>( r ) * HC + s ) * hidden + d );
			pv[k] = post[r * HC + s];
		}
	}
	const uint2 nw2 = __ldg( reinterpret_cast<const uint2*>( norm_w + static_cast<size_t>( s ) * hidden + d ) );
	// The down / inject rows of this half-warp's outputs (hw + 16 k) at the lane's 8 columns of the slice, loaded while the peers' y is on its way
	const int hw = tid >> 4, l16 = tid & 15;
	uint4 w3[KR];
	{
		const size_t col = static_cast<size_t>( s ) * hidden + d0 + l16 * 8, step = static_cast<size_t>( 16 ) * flat;
		const half* dp = down + static_cast<size_t>( rank * own + hw ) * flat + col;
		#pragma unroll
		for ( int k = 0; k < KR; ++k ) {
			const int o = hw + 16 * k;
			const half* src = o < own ? dp + k * step : inject + static_cast<size_t>( o - own ) * flat + col;
			w3[k] = o < O ? __ldg( reinterpret_cast<const uint4*>( src ) ) : make_uint4( 0, 0, 0, 0 );
		}
	}
	// P1: the peers' lines not there yet (an early rank): one thread a peer waits for one line, then the block reads the missing ones again
	{
		bool ready = true;
		#pragma unroll
		for ( int k = 0; k < P1N; ++k ) {
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) ready = ready && lv[k][p].y == seq && lv[k][p].w == seq;
		}
		if ( !__syncthreads_and( ready ) ) {
			if ( tid < NR && tid != rank ) hcx_probe( own_line( tid, 0 ) + static_cast<size_t>( rows - 1 ) * h4 + ( d0 + KS - 4 ) / 4, seq );
			__syncthreads();
			#pragma unroll
			for ( int k = 0; k < P1N; ++k ) {
				const int r = warp + 8 * k;
				if ( r >= rows ) continue;
				for ( ;; ) {
					bool all = true;
					#pragma unroll
					for ( int p = 0; p < NR; ++p ) {
						if ( lv[k][p].y != seq || lv[k][p].w != seq ) {
							lv[k][p] = hcx_ll_read( own_line( p, 0 ) + static_cast<size_t>( r ) * h4 + d / 4 );
							all = all && lv[k][p].y == seq && lv[k][p].w == seq;
						}
					}
					if ( all ) break;
					__nanosleep( 200 );
				}
			}
		}
	}
	// the sum over the ranks in rank order, rounded to fp16, the gated add into this block's stream slice, the partial squares of the new x and
	// x (1 + norm_w) for the down projection (the norm's 1 / rms is applied to the sums over the blocks)
	{
		const half2* nwh = reinterpret_cast<const half2*>( &nw2 );
		const float2 nwa = __half22float2( nwh[0] ), nwb = __half22float2( nwh[1] );
		const float g1[4] = { 1.0f + nwa.x, 1.0f + nwa.y, 1.0f + nwb.x, 1.0f + nwb.y };
		#pragma unroll
		for ( int k = 0; k < P1N; ++k ) {
			const int r = warp + 8 * k;
			if ( r >= rows ) continue;
			float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) {
				const uint2 v = p == rank ? mine[k] : make_uint2( lv[k][p].x, lv[k][p].z );
				const half* h = reinterpret_cast<const half*>( &v );
				#pragma unroll
				for ( int q = 0; q < 4; ++q ) sum[q] += __half2float( h[q] );
			}
			float o[4] = { xv[k].x, xv[k].y, xv[k].z, xv[k].w }, sq = 0.0f;
			#pragma unroll
			for ( int q = 0; q < 4; ++q ) {
				o[q] += pv[k] * __half2float( __float2half_rn( sum[q] ) );
				sq = fmaf( o[q], o[q], sq );
			}
			*reinterpret_cast<float4*>( x + ( static_cast<size_t>( r ) * HC + s ) * hidden + d ) = make_float4( o[0], o[1], o[2], o[3] );
			*reinterpret_cast<float4*>( &s_n[r][dl] ) = make_float4( o[0] * g1[0], o[1] * g1[1], o[2] * g1[2], o[3] * g1[3] );
			sq = engine::math::warp_sum( sq );
			if ( lane == 0 ) part_ss[static_cast<size_t>( r ) * G + b] = sq;
		}
	}
	__syncthreads();
	mark( 2 );
	// P2: the partial sums over this block's slice of the down / inject outputs (of x (1 + norm_w)): a half-warp an output, the lane's 8 columns for
	// up to 8 rows a pass (held in registers), the rows' sums spread over the half-warp's lanes
	{
		constexpr int RP = R < 8 ? R : 8;
		const int rbase = hcx_halved_base<RP, 8>( l16 );
		const bool writer = ( l16 & hcx_rest_mask<RP, 8>() ) == 0;
		#pragma unroll
		for ( int rp = 0; rp < R; rp += RP ) {
			if ( rp >= rows ) break;
			float nv[RP][8];
			#pragma unroll
			for ( int r = 0; r < RP; ++r ) {
				const float4 a = rp + r < rows ? *reinterpret_cast<const float4*>( &s_n[rp + r][l16 * 8] ) : make_float4( 0.0f, 0.0f, 0.0f, 0.0f );
				const float4 c = rp + r < rows ? *reinterpret_cast<const float4*>( &s_n[rp + r][l16 * 8 + 4] ) : make_float4( 0.0f, 0.0f, 0.0f, 0.0f );
				nv[r][0] = a.x, nv[r][1] = a.y, nv[r][2] = a.z, nv[r][3] = a.w, nv[r][4] = c.x, nv[r][5] = c.y, nv[r][6] = c.z, nv[r][7] = c.w;
			}
			// the outputs rolled (instruction fetch: the site runs once a launch): output k uses w3[0], then w3 turns one place (KR turns restore it)
			#pragma unroll 1
			for ( int k = 0; k < KR; ++k ) {
				if ( 2 * warp + 16 * k < O ) {   // warp-uniform: the warp's second half-warp may be past the outputs (zero weights, no write)
					const int o = hw + 16 * k;
					float wf[8];
					const half2* w2 = reinterpret_cast<const half2*>( &w3[0] );
					#pragma unroll
					for ( int q = 0; q < 4; ++q ) { const float2 f = __half22float2( w2[q] ); wf[2 * q] = f.x; wf[2 * q + 1] = f.y; }
					float acc[RP];
					#pragma unroll
					for ( int r = 0; r < RP; ++r ) {
						float a = nv[r][0] * wf[0];
						#pragma unroll
						for ( int q = 1; q < 8; ++q ) a = fmaf( nv[r][q], wf[q], a );
						acc[r] = a;
					}
					hcx_halve<RP, 8>( acc, lane );
					const int r = rp + rbase;
					if ( writer && o < O && r < rows ) part_t[( static_cast<size_t>( o ) * rows + r ) * G + b] = acc[0];
				}
				const uint4 w0 = w3[0];
				#pragma unroll
				for ( int q = 0; q + 1 < KR; ++q ) w3[q] = w3[q + 1];
				w3[KR - 1] = w0;
			}
		}
	}
	mark( 3 );
	hcx_grid_barrier( my_flags, HCX_BAR );
	mark( 4 );
	// 1 / rms of every row and stream, from the partial squares (one coalesced read, staged, summed in block order by one thread each). The P3
	// warps' partial sums are read in the same round trip.
	constexpr int TG = R < 4 ? R : 4, NG = R / TG, SSL = ( R * 80 + 255 ) / 256;
	const int gw = b * 8 + warp, item = gw / NG, g = gw % NG;
	const bool sums = item < pairs + HC && g * TG < rows, tp = item < pairs;
	const int o0 = tp ? 2 * item : own + ( item - pairs );
	float pt[2][TG][3];
	if ( sums ) {
		#pragma unroll
		for ( int j = 0; j < 2; ++j ) {
			#pragma unroll
			for ( int k = 0; k < TG; ++k ) {
				const int r = g * TG + k;
				pt[j][k][0] = pt[j][k][1] = pt[j][k][2] = 0.0f;
				if ( r < rows && ( j == 0 || tp ) ) {
					const float* pp = part_t + ( static_cast<size_t>( o0 + j ) * rows + r ) * G;
					pt[j][k][0] = __ldcg( pp + lane );
					if ( lane + 32 < G ) pt[j][k][1] = __ldcg( pp + lane + 32 );
					if ( lane + 64 < G ) pt[j][k][2] = __ldcg( pp + lane + 64 );
				}
			}
		}
	}
	{
		float ssv[SSL];
		#pragma unroll
		for ( int k = 0; k < SSL; ++k ) {
			const int i = tid + 256 * k;
			ssv[k] = i < rows * G ? __ldcg( part_ss + i ) : 0.0f;
		}
		#pragma unroll
		for ( int k = 0; k < SSL; ++k ) {
			const int i = tid + 256 * k;
			if ( i < rows * G ) s_ss[i] = ssv[k];
		}
	}
	__syncthreads();
	if ( tid < rows * HC ) {
		const int r = tid / HC, st = tid % HC;
		float ss = 0.0f;
		for ( int q = 0; q < nchunk; ++q ) ss += s_ss[r * G + st * nchunk + q];
		s_rstd[r][st] = rsqrtf( ss / hidden + eps );
	}
	__syncthreads();
	// P3: the sums over the blocks (lane = block, each partial times its stream's 1 / rms, then the warp's reduction): a warp a pair of t outputs
	// for a group of up to 4 rows, sent to every rank as one LL line a row, or one post output, kept here
	if ( sums ) {
		const int s0 = chunk_of( lane ), s1 = chunk_of( lane + 32 ), s2 = chunk_of( lane + 64 );
		float v[2 * TG];   // [output of the pair][row of the group]
		#pragma unroll
		for ( int j = 0; j < 2; ++j ) {
			#pragma unroll
			for ( int k = 0; k < TG; ++k ) {
				const int r = MIN( g * TG + k, rows - 1 );
				float a = pt[j][k][0] * s_rstd[r][s0 & 3];
				if ( lane + 32 < G ) a = fmaf( pt[j][k][1], s_rstd[r][s1 & 3], a );
				if ( lane + 64 < G ) a = fmaf( pt[j][k][2], s_rstd[r][s2 & 3], a );
				v[j * TG + k] = a;
			}
		}
		hcx_halve<2 * TG, 16>( v, lane );
		const int idx = hcx_halved_base<2 * TG, 16>( lane ), r = g * TG + idx % TG;
		const bool writer = idx < TG && ( lane & hcx_rest_mask<2 * TG, 16>() ) == 0 && r < rows;
		const float z = v[0] * ( 1.0f / HC );
		if ( tp ) {
			const float t = z / ( 1.0f + __expf( -z ) );
			const float t1 = __shfl_xor_sync( 0xffffffffu, t, 16 );   // the pair's second output, same row
			if ( writer ) {
				#pragma unroll
				for ( int q = 0; q < NR; ++q ) ll_store( lines( q, rank, kHcxT ) + static_cast<size_t>( r ) * pairs + item, __float_as_uint( t ), __float_as_uint( t1 ), seq );
			}
		}
		else if ( writer ) {
			post[r * HC + ( o0 - own )] = 2.0f / ( 1.0f + __expf( -z ) );
		}
	}
	mark( 5 );
	// the normed streams at this block's up-mix columns from x (written before the barrier by their blocks), 1 / rms and the norm weights: x read
	// ahead of the up rows, which would hold it up
	constexpr int NML = ( R * HC * DPB + 255 ) / 256;
	float nm[NML], nwc[NML];
	#pragma unroll
	for ( int k = 0; k < NML; ++k ) {
		const int i = tid + 256 * k, r = i / ( HC * DPB ), sh = ( i / DPB ) % HC, cc = i % DPB, dd = rank * own_d + b * DPB + cc;
		nm[k] = r < rows ? __ldcg( x + ( static_cast<size_t>( r ) * HC + sh ) * hidden + dd ) : 0.0f;
		nwc[k] = r < rows ? 1.0f + __half2float( norm_w[static_cast<size_t>( sh ) * hidden + dd] ) : 0.0f;
	}
	// The up rows of this block's columns (row rr = warp + 8 a: stream rr / DPB, column rank * own_d + b * DPB + rr % DPB; 16-byte pieces
	// q = lane + 32 e), loaded while t is on its way and stored after it
	const int per_row4 = rank_total / 8;
	uint4 wu[UA][UE];
	#pragma unroll
	for ( int a = 0; a < UA; ++a ) {
		const int rr = warp + 8 * a;
		const uint4* row = reinterpret_cast<const uint4*>( up + static_cast<size_t>( ( rr / DPB ) * hidden + rank * own_d + b * DPB + rr % DPB ) * rank_total );
		#pragma unroll
		for ( int e = 0; e < UE; ++e ) wu[a][e] = lane + 32 * e < per_row4 ? __ldg( row + lane + 32 * e ) : make_uint4( 0, 0, 0, 0 );
	}
	mark( 6 );
	// P4: every rank's t: a thread two of a sender's lines (r, pair) for all four senders at once
	{
		// floor( j / pairs ) as ( j * pmag ) >> 16 (pmag = ceil( 65536 / pairs )): exact for j < rows * pairs (pairs <= 40, rows <= 32)
		const int total = rows * pairs;
		const unsigned pmag = ( 65535u + pairs ) / pairs;
		if ( tid < NR ) hcx_probe( own_line( tid, kHcxT ) + static_cast<size_t>( total - 1 ), seq );
		__syncthreads();
		for ( int j0 = tid; j0 < total; j0 += 512 ) {
			const uint4* lp[2 * NR];
			#pragma unroll
			for ( int h = 0; h < 2; ++h ) {
				#pragma unroll
				for ( int q = 0; q < NR; ++q ) lp[h * NR + q] = j0 + 256 * h < total ? own_line( q, kHcxT ) + j0 + 256 * h : nullptr;
			}
			uint2 tv[2 * NR];
			hcx_ll_wait_n<2 * NR>( lp, seq, tv );
			#pragma unroll
			for ( int h = 0; h < 2; ++h ) {
				const int j = j0 + 256 * h, r = static_cast<int>( ( static_cast<unsigned>( j ) * pmag ) >> 16 ), pp = j - r * pairs;
				if ( j < total ) {
					#pragma unroll
					for ( int q = 0; q < NR; ++q ) *reinterpret_cast<uint2*>( s_t + static_cast<size_t>( r ) * upr + q * own + 2 * pp ) = tv[h * NR + q];
				}
			}
		}
	}
	#pragma unroll
	for ( int k = 0; k < NML; ++k ) {
		const int i = tid + 256 * k, r = i / ( HC * DPB ), sh = ( i / DPB ) % HC;
		if ( i < rows * HC * DPB ) s_nm[r][sh][i % DPB] = nm[k] * s_rstd[r][sh] * nwc[k];
	}
	#pragma unroll
	for ( int a = 0; a < UA; ++a ) {
		#pragma unroll
		for ( int e = 0; e < UE; ++e ) {
			if ( lane + 32 * e < per_row4 ) *reinterpret_cast<uint4*>( s_up + static_cast<size_t>( warp + 8 * a ) * upr + ( lane + 32 * e ) * 8 ) = wu[a][e];
		}
	}
	__syncthreads();
	mark( 7 );
	// P5: the up-mix of this block's 8 columns: a thread a tile of TR rows x the 4 streams of one column over an eighth of t (pairs 8 apart), the
	// eighths summed over the lanes
	{
		constexpr int TR = R < 4 ? R : 4, RG = R / TR, V = TR * HC;
		const int ks = tid & 7, cc = ( tid >> 3 ) & 7;
		for ( int rg = tid >> 6; rg < RG; rg += 4 ) {
			float acc[V];
			#pragma unroll
			for ( int i = 0; i < V; ++i ) acc[i] = 0.0f;
			const half* ur = s_up + static_cast<size_t>( cc ) * upr;
			const float* tr = s_t + static_cast<size_t>( rg * TR ) * upr;
			#pragma unroll 1
			for ( int j = ks * 2; j < rank_total; j += 16 ) {
				float2 tv[TR];
				#pragma unroll
				for ( int r = 0; r < TR; ++r ) tv[r] = *reinterpret_cast<const float2*>( tr + static_cast<size_t>( r ) * upr + j );
				#pragma unroll
				for ( int sh = 0; sh < HC; ++sh ) {
					const float2 w = __half22float2( *reinterpret_cast<const half2*>( ur + static_cast<size_t>( sh * DPB ) * upr + j ) );
					#pragma unroll
					for ( int r = 0; r < TR; ++r ) acc[r * HC + sh] = fmaf( tv[r].y, w.y, fmaf( tv[r].x, w.x, acc[r * HC + sh] ) );
				}
			}
			hcx_halve<V, 4>( acc, lane );
			constexpr int CNT = V / 8 > 0 ? V / 8 : 1;
			const int base = hcx_halved_base<V, 4>( lane );
			if ( ( lane & hcx_rest_mask<V, 4>() ) == 0 ) {
				#pragma unroll
				for ( int k = 0; k < CNT; ++k ) {
					const int r = rg * TR + ( base + k ) / HC, sh = ( base + k ) % HC;
					if ( r < rows ) s_g[r][sh][cc] = ( 1.0f / ( 1.0f + __expf( -acc[k] ) ) ) * s_nm[r][sh][cc];
				}
			}
		}
	}
	__syncthreads();
	for ( int i = tid; i < rows * DPB; i += 256 ) {
		const int r = i / DPB, cc = i % DPB;
		s_mix[r][cc] = __float2half_rn( ( ( s_g[r][0][cc] + s_g[r][1][cc] ) + ( s_g[r][2][cc] + s_g[r][3][cc] ) ) * ( 1.0f / HC ) );
	}
	__syncthreads();
	// rows x 8 halves = two lines a row to every rank
	for ( int j = tid; j < rows * 2; j += 256 ) {
		const int r = j / 2, hl = j % 2;
		const uint2 v = *reinterpret_cast<const uint2*>( &s_mix[r][hl * 4] );
		#pragma unroll
		for ( int q = 0; q < NR; ++q ) ll_store( lines( q, rank, kHcxM ) + static_cast<size_t>( r ) * ( own_d / 4 ) + ( b * DPB ) / 4 + hl, v.x, v.y, seq );
	}
	mark( 8 );
	// P6: this block's columns of every rank's mixed slice into the local rows
	if ( tid < NR ) hcx_probe( own_line( tid, kHcxM ) + static_cast<size_t>( rows - 1 ) * ( own_d / 4 ) + ( b * DPB ) / 4 + 1, seq );
	__syncthreads();
	for ( int j = tid; j < rows * 2; j += 256 ) {
		const int r = j / 2, hl = j % 2;
		const uint4* lp[NR];
		#pragma unroll
		for ( int q = 0; q < NR; ++q ) lp[q] = own_line( q, kHcxM ) + static_cast<size_t>( r ) * ( own_d / 4 ) + ( b * DPB ) / 4 + hl;
		uint2 v[NR];
		hcx_ll_wait_n<NR>( lp, seq, v );
		#pragma unroll
		for ( int q = 0; q < NR; ++q ) *reinterpret_cast<uint2*>( mixed + static_cast<size_t>( r ) * hidden + q * own_d + b * DPB + hl * 4 ) = v[q];
	}
	mark( 9 );
	ar_retire( my_flags, seq );
	mark( 10 );
}
#endif

#if AR_LL
constexpr int AR_LL_GROUPS = 4;   // all_reduce_rms_norm_ring_kernel's blocks a row over LL lines
// all_reduce_ring_kernel for decode rows over LL lines (the fused HC site's exchange): grid hidden / 128 blocks, warp w the rows w and w + 8,
// lane j the 4 columns d0 + 4 j of the block's 128. The rank's values go to every peer as LL lines, the peers' lines are read at once (one
// thread a peer polls one line first when they are not all there) and summed as the ring kernel sums: own row first, then the peers in rank
// order from this one
template <int NR>
__global__ __launch_bounds__( 256 )
void all_reduce_ll_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	half* __restrict__ x,
	int hidden_size,
	int rows
) {
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, d0 = blockIdx.x * 128, d = d0 + lane * 4, h4 = hidden_size / 4;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* const my_flags = rank == 0 ? f0 : rank == 1 ? f1 : rank == 2 ? f2 : f3;
	const uint32_t seq = ar_next_seq( my_flags ), stage = seq & 3;
	const uint8_t* own_slots = static_cast<const uint8_t*>( rank == 0 ? p0 : rank == 1 ? p1 : rank == 2 ? p2 : p3 );
	auto own_line = [&]( int q ) { return reinterpret_cast<const uint4*>( own_slots + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES ); };
	constexpr int K = ( pod::MAX_BATCH + 7 ) / 8;
	uint2 mine[K];
	uint4 lv[K][NR];   // [k][offset]: the line of rank ( rank + offset ) % NR
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		#pragma unroll
		for ( int o = 0; o < NR; ++o ) lv[k][o] = make_uint4( 0, seq, 0, seq );
		if ( r < rows ) {
			mine[k] = *reinterpret_cast<const uint2*>( x + static_cast<size_t>( r ) * hidden_size + d );
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) {
				if ( p == rank ) continue;
				uint4* dst = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES );
				ll_store( dst + static_cast<size_t>( r ) * h4 + d / 4, mine[k].x, mine[k].y, seq );
			}
		}
	}
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( r >= rows ) continue;
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
	}
	bool ready = true;
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) ready = ready && lv[k][o].y == seq && lv[k][o].w == seq;
	}
	if ( !__syncthreads_and( ready ) ) {
		if ( tid < NR && tid != rank ) hcx_probe( own_line( tid ) + static_cast<size_t>( rows - 1 ) * h4 + ( d0 + 124 ) / 4, seq );
		__syncthreads();
		#pragma unroll
		for ( int k = 0; k < K; ++k ) {
			const int r = warp + 8 * k;
			if ( r >= rows ) continue;
			for ( ;; ) {
				bool all = true;
				#pragma unroll
				for ( int o = 1; o < NR; ++o ) {
					if ( lv[k][o].y != seq || lv[k][o].w != seq ) {
						lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
						all = all && lv[k][o].y == seq && lv[k][o].w == seq;
					}
				}
				if ( all ) break;
				__nanosleep( 200 );
			}
		}
	}
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( r >= rows ) continue;
		const half* own = reinterpret_cast<const half*>( &mine[k] );
		half h[4];
		#pragma unroll
		for ( int q = 0; q < 4; ++q ) {
			float s = __half2float( own[q] );
			#pragma unroll
			for ( int o = 1; o < NR; ++o ) {
				const uint2 v = make_uint2( lv[k][o].x, lv[k][o].z );
				s += __half2float( reinterpret_cast<const half*>( &v )[q] );
			}
			h[q] = __float2half_rn( s );
		}
		*reinterpret_cast<uint2*>( x + static_cast<size_t>( r ) * hidden_size + d ) = *reinterpret_cast<const uint2*>( h );
	}
	ar_retire_n( my_flags, seq, gridDim.x );
}
#endif

// all_reduce_ring_kernel followed by Gemma 4's sandwich-norm residual add and the next sublayer's norm, one block per row: y = FP16( sum of the
// partials ) (the same sum and rounding as the plain all-reduce), resid = ( resid + RMSNorm( y ) * ( w_post + bias ) ) * scale over the fp32 residual,
// then out = RMSNorm( resid ) * ( w_next + bias ) when w_next is given. y is not written back. The sums of squares differ in order from the module calls.
constexpr int AR_NA_CHUNKS = 3;   // 8-value chunks per thread: hidden <= 3 * 256 * 8 = 6144
template <int NR, bool LL>
__global__ __launch_bounds__( 256 )
void all_reduce_normed_add_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	const half* __restrict__ y,
	float* __restrict__ resid,
	const half* __restrict__ w_post,
	const half* __restrict__ w_next,
	half* __restrict__ out,
	int hidden_size,
	float eps,
	float bias,
	float scale
) {
	const int row = blockIdx.x;
	const size_t n4 = static_cast<size_t>( hidden_size ) / 8;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	const uint4* src_y = reinterpret_cast<const uint4*>( y + static_cast<size_t>( row ) * hidden_size );
	const uint4* r_ptrs[NR];
#if AR_LL
	if constexpr ( LL ) {
		// grid (rows, AR_LL_GROUPS): every block of the row sends its share; the first then reduces the whole row, the others are done
		const size_t per = ( n4 + gridDim.y - 1 ) / gridDim.y, u0 = blockIdx.y * per;
		ll_send<NR>( src_y, peer_slots, rank, stage, row, n4, u0, min( n4, u0 + per ), seq );
		if ( blockIdx.y != 0 ) {
			ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
			return;
		}
		ll_lines<NR>( r_ptrs, peer_slots, rank, stage, row, n4 );
	}
	else
#endif
	{
		uint8_t* my_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[rank] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES;
		uint4* my_slot = reinterpret_cast<uint4*>( my_staging ) + row * n4;
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) my_slot[i] = src_y[i];
		__threadfence_system();
		__syncthreads();
		ar_publish_wait<NR>( flags, rank, stage, row, seq );
		#pragma unroll
		for ( int offset = 0; offset < NR; ++offset ) {
			const int p = ( rank + offset ) % NR;
			uint8_t* p_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES;
			r_ptrs[offset] = reinterpret_cast<const uint4*>( p_staging ) + row * n4;
		}
	}
	// the reduced row, rounded to FP16 as the plain all-reduce stores it
	float ys[AR_NA_CHUNKS][8];
	float sq = 0.0f;
	#pragma unroll
	for ( int c = 0; c < AR_NA_CHUNKS; ++c ) {
		const size_t i = threadIdx.x + c * blockDim.x;
		if ( i >= n4 ) continue;
		__half hp[NR][8];
#if AR_LL
		if constexpr ( LL ) ll_gather<NR>( hp, src_y[i], r_ptrs, i, seq );
		else
#endif
		{
			#pragma unroll
			for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];
		}
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float v = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) v += __half2float( hp[r][k] );
			v = __half2float( __float2half_rn( v ) );
			ys[c][k] = v;
			sq = fmaf( v, v, sq );
		}
	}
	const float inv1 = rsqrtf( engine::math::block_sum<8>( sq ) / static_cast<float>( hidden_size ) + eps );
	float* row_r = resid + static_cast<size_t>( row ) * hidden_size;
	float sq2 = 0.0f;
	#pragma unroll
	for ( int c = 0; c < AR_NA_CHUNKS; ++c ) {
		const size_t i = threadIdx.x + c * blockDim.x;
		if ( i >= n4 ) continue;
		__half hw[8];
		*reinterpret_cast<uint4*>( hw ) = reinterpret_cast<const uint4*>( w_post )[i];
		float4* rp = reinterpret_cast<float4*>( row_r + i * 8 );
		float4 a = rp[0], b = rp[1];
		float rv[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			rv[k] = ( rv[k] + ys[c][k] * inv1 * ( __half2float( hw[k] ) + bias ) ) * scale;
			ys[c][k] = rv[k];
			sq2 = fmaf( rv[k], rv[k], sq2 );
		}
		rp[0] = make_float4( rv[0], rv[1], rv[2], rv[3] );
		rp[1] = make_float4( rv[4], rv[5], rv[6], rv[7] );
	}
	if ( w_next != nullptr ) {
		__syncthreads();   // block_sum's warp totals are reused
		const float inv2 = rsqrtf( engine::math::block_sum<8>( sq2 ) / static_cast<float>( hidden_size ) + eps );
		half* row_o = out + static_cast<size_t>( row ) * hidden_size;
		#pragma unroll
		for ( int c = 0; c < AR_NA_CHUNKS; ++c ) {
			const size_t i = threadIdx.x + c * blockDim.x;
			if ( i >= n4 ) continue;
			__half hw[8], ho[8];
			*reinterpret_cast<uint4*>( hw ) = reinterpret_cast<const uint4*>( w_next )[i];
			#pragma unroll
			for ( int k = 0; k < 8; ++k ) ho[k] = __float2half_rn( ys[c][k] * inv2 * ( __half2float( hw[k] ) + bias ) );
			reinterpret_cast<uint4*>( row_o )[i] = *reinterpret_cast<uint4*>( ho );
		}
	}
	ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
}

// all_reduce_ring_kernel followed by the Flash-Next gated add and the per-stream norm for the next site. Grid (rows, hc): the block (row, s) reduces the
// whole row of y (every block of a row publishes the same bytes to the staging slot, so the flags are idempotent) and then owns stream s alone: it adds
// post[row, s] * y to the fp32 stream, reduces its sum of squares and writes the normed stream. y itself is not written back (it is dead after the add).
// The summation of the squares differs in order from GatedResidual::norm; the streams are updated identically.
constexpr int AR_GN_CHUNKS = 2;   // 8-value chunks per thread: hidden <= 2 * 256 * 8 = 4096
template <int NR, bool LL>
__global__ __launch_bounds__( 256 )
void all_reduce_gated_norm_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	const half* __restrict__ y,
	float* __restrict__ x,
	const float* __restrict__ post,
	const half* __restrict__ w,
	float* __restrict__ normed,
	int hidden_size,
	int hc,
	float eps,
	const half* __restrict__ addend,
	const float* __restrict__ addend_gate
) {
	const int row = blockIdx.x, s = blockIdx.y;
	const size_t row_elems = static_cast<size_t>( hidden_size );
	const size_t n4 = row_elems / 8;

	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	const uint4* src_y = ( (const uint4*) ( y + row * row_elems ) );
	const uint4* src_a = addend != nullptr ? reinterpret_cast<const uint4*>( addend + row * row_elems ) : nullptr;
	const float g = addend != nullptr ? addend_gate[row] : 0.0f;
	// this rank's unit i of the row it contributes: y, plus the gated addend when given
	auto own = [&]( size_t i ) {
		uint4 yv = src_y[i];
		if ( src_a != nullptr ) {
			const uint4 av = src_a[i];
			__half* yh = reinterpret_cast<__half*>( &yv );
			const __half* ah = reinterpret_cast<const __half*>( &av );
			#pragma unroll
			for ( int k = 0; k < 8; ++k ) yh[k] = __float2half_rn( __half2float( yh[k] ) + g * __half2float( ah[k] ) );
		}
		return yv;
	};
	const uint4* r_ptrs[NR];
#if AR_LL
	if constexpr ( LL ) {
		// block (row, s) sends a share of the row; every block of the row reads all of the peers' lines
		{
			uint4* dst[NR];
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) dst[p] = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES ) + 2 * row * n4;
			const size_t per = ( n4 + gridDim.y - 1 ) / gridDim.y, u0 = blockIdx.y * per, u1 = min( n4, u0 + per );
			for ( size_t i = u0 + threadIdx.x; i < u1; i += blockDim.x ) {
				const uint4 v = own( i );
				#pragma unroll
				for ( int p = 0; p < NR; ++p ) {
					if ( p == rank ) continue;
					ll_store( dst[p] + 2 * i, v.x, v.y, seq );
					ll_store( dst[p] + 2 * i + 1, v.z, v.w, seq );
				}
			}
		}
		ll_lines<NR>( r_ptrs, peer_slots, rank, stage, row, n4 );
	}
	else
#endif
	{
		uint8_t* my_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[rank] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES;
		uint4* my_slot = reinterpret_cast<uint4*>( my_staging ) + row * n4;
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) my_slot[i] = own( i );
		__threadfence_system();
		__syncthreads();
		ar_publish_wait<NR>( flags, rank, stage, row, seq );
		#pragma unroll
		for ( int offset = 0; offset < NR; ++offset ) {
			const int p = ( rank + offset ) % NR;
			uint8_t* p_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES;
			r_ptrs[offset] = reinterpret_cast<const uint4*>( p_staging ) + row * n4;
		}
	}

	const float pv = post[static_cast<size_t>( row ) * hc + s];
	float xv[AR_GN_CHUNKS][8];
	float sq = 0.0f;
	float* xs_row = x + ( static_cast<size_t>( row ) * hc + s ) * row_elems;
	#pragma unroll
	for ( int c = 0; c < AR_GN_CHUNKS; ++c ) {
		const size_t i = threadIdx.x + static_cast<size_t>( c ) * blockDim.x;
		if ( i >= n4 ) continue;
		__half hp[NR][8];
#if AR_LL
		if constexpr ( LL ) ll_gather<NR>( hp, own( i ), r_ptrs, i, seq );
		else
#endif
		{
			#pragma unroll
			for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];
		}
		float* xs = xs_row + i * 8;
		const float4 a0 = *reinterpret_cast<const float4*>( xs ), a1 = *reinterpret_cast<const float4*>( xs + 4 );
		float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float sum = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) sum += __half2float( hp[r][k] );
			const float yk = __half2float( __float2half_rn( sum ) );   // y is stored as fp16 between the reduction and the add
			v[k] += pv * yk;
			xv[c][k] = v[k];
			sq += v[k] * v[k];
		}
		*reinterpret_cast<float4*>( xs ) = make_float4( v[0], v[1], v[2], v[3] );
		*reinterpret_cast<float4*>( xs + 4 ) = make_float4( v[4], v[5], v[6], v[7] );
	}
	sq = engine::math::warp_sum( sq );
	__shared__ float s_part[8];
	__shared__ float s_inv;
	const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
	if ( lane == 0 ) s_part[warp] = sq;
	__syncthreads();
	if ( threadIdx.x == 0 ) {
		float total = 0.0f;
		#pragma unroll
		for ( int wi = 0; wi < 8; ++wi ) total += s_part[wi];
		s_inv = rsqrtf( total / hidden_size + eps );
	}
	__syncthreads();
	float* ns_row = normed + ( static_cast<size_t>( row ) * hc + s ) * row_elems;
	#pragma unroll
	for ( int c = 0; c < AR_GN_CHUNKS; ++c ) {
		const size_t i = threadIdx.x + static_cast<size_t>( c ) * blockDim.x;
		if ( i >= n4 ) continue;
		__half hw[8];
		*reinterpret_cast<uint4*>( hw ) = *reinterpret_cast<const uint4*>( w + static_cast<size_t>( s ) * row_elems + i * 8 );
		float o[8];
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) o[k] = xv[c][k] * s_inv * ( 1.0f + __half2float( hw[k] ) );
		*reinterpret_cast<float4*>( ns_row + i * 8 ) = make_float4( o[0], o[1], o[2], o[3] );
		*reinterpret_cast<float4*>( ns_row + i * 8 + 4 ) = make_float4( o[4], o[5], o[6], o[7] );
	}
	ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
}

// all_reduce_ring_kernel followed by the mHC post-step (HyperConnection::update with a comb matrix): x[r, h, :] = post[r, h] * y[r, :] + sum_g comb[r, g, h] *
// x[r, g, :] over the fp32 streams x [rows, 4, hidden], in the same fma order as hc_apply_kernel. Grid (rows, column groups): every block publishes the whole row
// (idempotent, as in all_reduce_gated_norm_kernel), then updates its own columns of all four streams, so the in-place update never crosses a block. y is not
// written back. Decode rows over LL lines take all_reduce_hc_apply_ll_kernel.
constexpr int AR_HC_GROUPS = 4;
template <int NR>
__global__ __launch_bounds__( 256 )
void all_reduce_hc_apply_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	const half* __restrict__ y,
	float* __restrict__ x,
	const float* __restrict__ post,
	const float* __restrict__ comb,
	int hidden_size
) {
	const int row = blockIdx.x;
	const size_t row_elems = static_cast<size_t>( hidden_size );
	const size_t n4 = row_elems / 8;

	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	const uint4* src_y = ( (const uint4*) ( y + row * row_elems ) );
	const uint4* r_ptrs[NR];
	const size_t per = ( n4 + gridDim.y - 1 ) / gridDim.y;
	const size_t u_end = min( n4, ( blockIdx.y + 1 ) * per );
	{
		uint8_t* my_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[rank] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES;
		uint4* my_slot = reinterpret_cast<uint4*>( my_staging ) + row * n4;
		for ( size_t i = threadIdx.x; i < n4; i += blockDim.x ) my_slot[i] = src_y[i];
		__threadfence_system();
		__syncthreads();
		ar_publish_wait<NR>( flags, rank, stage, row, seq );
		#pragma unroll
		for ( int offset = 0; offset < NR; ++offset ) {
			const int p = ( rank + offset ) % NR;
			uint8_t* p_staging = static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + p ) * IPC_SLOT_BYTES;
			r_ptrs[offset] = reinterpret_cast<const uint4*>( p_staging ) + row * n4;
		}
	}

	float post_r[4], comb_r[4][4];
	#pragma unroll
	for ( int h = 0; h < 4; ++h ) {
		post_r[h] = post[static_cast<size_t>( row ) * 4 + h];
		#pragma unroll
		for ( int g = 0; g < 4; ++g ) comb_r[h][g] = comb[( static_cast<size_t>( row ) * 4 + h ) * 4 + g];
	}
	float* x_row = x + static_cast<size_t>( row ) * 4 * row_elems;
	for ( size_t i = blockIdx.y * per + threadIdx.x; i < u_end; i += blockDim.x ) {
		__half hp[NR][8];
		#pragma unroll
		for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];
		float yk[8];
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float sum = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) sum += __half2float( hp[r][k] );
			yk[k] = __half2float( __float2half_rn( sum ) );   // y is stored as fp16 between the reduction and the update
		}
		float xv[4][8];
		#pragma unroll
		for ( int g = 0; g < 4; ++g ) {
			const float4 a0 = *reinterpret_cast<const float4*>( x_row + g * row_elems + i * 8 );
			const float4 a1 = *reinterpret_cast<const float4*>( x_row + g * row_elems + i * 8 + 4 );
			xv[g][0] = a0.x; xv[g][1] = a0.y; xv[g][2] = a0.z; xv[g][3] = a0.w;
			xv[g][4] = a1.x; xv[g][5] = a1.y; xv[g][6] = a1.z; xv[g][7] = a1.w;
		}
		#pragma unroll
		for ( int h = 0; h < 4; ++h ) {
			float o[8];
			#pragma unroll
			for ( int k = 0; k < 8; ++k ) {
				o[k] = post_r[h] * yk[k];
				#pragma unroll
				for ( int g = 0; g < 4; ++g ) o[k] = fmaf( comb_r[g][h], xv[g][k], o[k] );
			}
			*reinterpret_cast<float4*>( x_row + h * row_elems + i * 8 ) = make_float4( o[0], o[1], o[2], o[3] );
			*reinterpret_cast<float4*>( x_row + h * row_elems + i * 8 + 4 ) = make_float4( o[4], o[5], o[6], o[7] );
		}
	}
	ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
}

#if AR_LL
// all_reduce_hc_apply_kernel for decode rows over LL lines, as all_reduce_ll_kernel exchanges them (grid hidden / 128 blocks, warp w the rows w and w + 8,
// lane j the 4 columns d0 + 4 j, every peer line read at once, one thread a peer polling first): the same sums (own row first, then the peers in rank
// order from this one), rounded to fp16, and the same post-step fma order
template <int NR>
__global__ __launch_bounds__( 256 )
void all_reduce_hc_apply_ll_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	const half* __restrict__ y,
	float* __restrict__ x,
	const float* __restrict__ post,
	const float* __restrict__ comb,
	int hidden_size,
	int rows
) {
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, d0 = blockIdx.x * 128, d = d0 + lane * 4, h4 = hidden_size / 4;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* const my_flags = rank == 0 ? f0 : rank == 1 ? f1 : rank == 2 ? f2 : f3;
	const uint32_t seq = ar_next_seq( my_flags ), stage = seq & 3;
	const uint8_t* own_slots = static_cast<const uint8_t*>( rank == 0 ? p0 : rank == 1 ? p1 : rank == 2 ? p2 : p3 );
	auto own_line = [&]( int q ) { return reinterpret_cast<const uint4*>( own_slots + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES ); };
	constexpr int K = ( pod::MAX_BATCH + 7 ) / 8;
	uint2 mine[K];
	uint4 lv[K][NR];   // [k][offset]: the line of rank ( rank + offset ) % NR
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		#pragma unroll
		for ( int o = 0; o < NR; ++o ) lv[k][o] = make_uint4( 0, seq, 0, seq );
		if ( r < rows ) {
			mine[k] = *reinterpret_cast<const uint2*>( y + static_cast<size_t>( r ) * hidden_size + d );
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) {
				if ( p == rank ) continue;
				uint4* dst = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES );
				ll_store( dst + static_cast<size_t>( r ) * h4 + d / 4, mine[k].x, mine[k].y, seq );
			}
		}
	}
	// the streams, post and comb while the peers' lines are on their way
	float4 xv[K][4];
	float post_r[K][4], comb_r[K][4][4];
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( r >= rows ) continue;
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
		#pragma unroll
		for ( int g = 0; g < 4; ++g ) xv[k][g] = *reinterpret_cast<const float4*>( x + ( static_cast<size_t>( r ) * 4 + g ) * hidden_size + d );
		#pragma unroll
		for ( int h = 0; h < 4; ++h ) {
			post_r[k][h] = post[static_cast<size_t>( r ) * 4 + h];
			#pragma unroll
			for ( int g = 0; g < 4; ++g ) comb_r[k][h][g] = comb[( static_cast<size_t>( r ) * 4 + h ) * 4 + g];
		}
	}
	bool ready = true;
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) ready = ready && lv[k][o].y == seq && lv[k][o].w == seq;
	}
	if ( !__syncthreads_and( ready ) ) {
		if ( tid < NR && tid != rank ) hcx_probe( own_line( tid ) + static_cast<size_t>( rows - 1 ) * h4 + ( d0 + 124 ) / 4, seq );
		__syncthreads();
		#pragma unroll
		for ( int k = 0; k < K; ++k ) {
			const int r = warp + 8 * k;
			if ( r >= rows ) continue;
			for ( ;; ) {
				bool all = true;
				#pragma unroll
				for ( int o = 1; o < NR; ++o ) {
					if ( lv[k][o].y != seq || lv[k][o].w != seq ) {
						lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
						all = all && lv[k][o].y == seq && lv[k][o].w == seq;
					}
				}
				if ( all ) break;
				__nanosleep( 200 );
			}
		}
	}
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( r >= rows ) continue;
		const half* own = reinterpret_cast<const half*>( &mine[k] );
		float yk[4];
		#pragma unroll
		for ( int q = 0; q < 4; ++q ) {
			float sum = __half2float( own[q] );
			#pragma unroll
			for ( int o = 1; o < NR; ++o ) {
				const uint2 v = make_uint2( lv[k][o].x, lv[k][o].z );
				sum += __half2float( reinterpret_cast<const half*>( &v )[q] );
			}
			yk[q] = __half2float( __float2half_rn( sum ) );   // y is stored as fp16 between the reduction and the update
		}
		const float xg[4][4] = { { xv[k][0].x, xv[k][0].y, xv[k][0].z, xv[k][0].w }, { xv[k][1].x, xv[k][1].y, xv[k][1].z, xv[k][1].w },
			{ xv[k][2].x, xv[k][2].y, xv[k][2].z, xv[k][2].w }, { xv[k][3].x, xv[k][3].y, xv[k][3].z, xv[k][3].w } };
		#pragma unroll
		for ( int h = 0; h < 4; ++h ) {
			float o[4];
			#pragma unroll
			for ( int q = 0; q < 4; ++q ) {
				o[q] = post_r[k][h] * yk[q];
				#pragma unroll
				for ( int g = 0; g < 4; ++g ) o[q] = fmaf( comb_r[k][g][h], xg[g][q], o[q] );
			}
			*reinterpret_cast<float4*>( x + ( static_cast<size_t>( r ) * 4 + h ) * hidden_size + d ) = make_float4( o[0], o[1], o[2], o[3] );
		}
	}
	ar_retire_n( my_flags, seq, gridDim.x );
}

// ---- Fused mHC site for GLM decode and verify rows (tp 4, hidden 4096) ----
// The site between two GLM sublayers in one kernel: the all-reduce of the sublayer's partial y and the post-step into the fp32 streams x
// [rows, 4, hidden] (as all_reduce_hc_apply_ll_kernel), then the next sublayer's pre-step and input norm (as HyperConnection::collapse_norm): the
// mix partials over the new streams, the mixes, the collapsed row and its RMSNorm, and the next site's post and comb. Grid hidden / 128 blocks
// (every one resident); warps 0-7 the rows in the exchange, the collapse and the norm (warp w the rows w and w + 8, lane j the 4 columns
// d0 + 4 j of every stream). A block's slice of a stream is one warp's half of a 256-wide chunk of hc_collapse_norm_kernel's partials, summed
// here in that warp's shuffle order, so the chunk partials and everything after them keep its bits; for the partials the new streams go to
// shared memory and warp w takes three of the 24 mixes of every row, so its fn vectors are read once. The block's slice of the mixing matrix
// fn is loaded while the peers' lines are on their way. Two grid barriers: after the partials (every block then takes its rows' pre mixes
// again), and after the collapsed rows (the norm's sums of squares run in rms_norm order over the whole row, which every block stages again).
// Warp 8 of block r takes row r's 25 mixes and the outputs only the next site reads (post, comb through the Sinkhorn, inv_rms, the mix logits,
// pre), beside the rows' warps. The site runs once a launch and is fetched cold, so its code is kept small (one copy of the mix sums,
// 2680 instructions with both passes over 16 rows: the first form, a warp a row throughout, took 4528 and gained half as much).
static constexpr int kHcmHidden = 4096, kHcmMix = 24, kHcmThreads = 288;
__device__ float g_hcm_part[pod::MAX_BATCH * ( kHcmMix + 1 ) * 128];   // [row][mix][chunk (64, DeepSeek 40)][half (2)]
__device__ __align__( 16 ) half g_hcm_col[pod::MAX_BATCH * kHcmHidden];   // the collapsed rows, fp16 as the norm reads them

// hcx_grid_barrier over the block's first 256 threads (named barrier 1), warp 8 running on
__device__ __forceinline__ void hcm_grid_barrier_rows( uint32_t* local_flags, int word ) {
	asm volatile( "bar.sync 1, 256;" ::: "memory" );
	if ( threadIdx.x == 0 ) {
		volatile uint32_t* gen = local_flags + word + 1;
		const uint32_t g = *gen;
		__threadfence();
		if ( atomicAdd( local_flags + word, 1u ) == gridDim.x - 1 ) {
			local_flags[word] = 0;
			__threadfence();
			atomicAdd( local_flags + word + 1, 1u );
		}
		else {
			while ( *gen == g ) __nanosleep( 32 );
		}
		__threadfence();
	}
	asm volatile( "bar.sync 1, 256;" ::: "memory" );
}

// Mix m of row r from the half-chunk partials ([row][mix][chunk (NCH)][half (2)]), in hc_mix_finalize_body's order: a chunk is ( 0 + half 0 ) + half 1,
// warp w of the finalize sums the chunks w, w + 8, .., and the mix is the warps' sums in order
template <int NCH>
__device__ __forceinline__ float hcm_mix( int r, int m ) {
	const float4* p = reinterpret_cast<const float4*>( g_hcm_part + ( static_cast<size_t>( r ) * ( kHcmMix + 1 ) + m ) * 2 * NCH );
	float4 v[NCH / 2];
	#pragma unroll
	for ( int j = 0; j < NCH / 2; ++j ) v[j] = __ldcg( p + j );
	float mix = 0.0f;
	#pragma unroll
	for ( int w = 0; w < 8; ++w ) {
		float s = 0.0f;
		#pragma unroll
		for ( int j = 0; w + 8 * j < NCH; ++j ) {
			const float4 q = v[( w + 8 * j ) >> 1];
			s += ( w & 1 ) ? ( 0.0f + q.z ) + q.w : ( 0.0f + q.x ) + q.y;
		}
		mix += s;
	}
	return mix;
}

template <int NR>
__global__ __launch_bounds__( kHcmThreads, 1 )
void hcm_site_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, const half* __restrict__ y,
	float* __restrict__ x, float* post, float* comb, const float* __restrict__ fn, const float* __restrict__ base, const float* __restrict__ scale,
	const half* __restrict__ norm_w, half* __restrict__ norm_out, float* __restrict__ inv_rms_buf, float* __restrict__ mix_logits_buf,
	float* __restrict__ pre_buf, int rows, int sinkhorn_iters, float rms_eps, float hc_eps, float norm_eps, float norm_bias ) {
	constexpr int D = kHcmHidden, HC = 4, M = kHcmMix, K = ( pod::MAX_BATCH + 7 ) / 8, row_len = HC * D, h4 = D / 4;
	constexpr int NFN = M * HC * 32, PFN = ( NFN + kHcmThreads - 1 ) / kHcmThreads;   // the block's fn slice in 16-byte vectors, a thread's share
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x, d0 = b * 128, d = d0 + lane * 4;
	const bool row_warp = warp < 8;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* const my_flags = rank == 0 ? f0 : rank == 1 ? f1 : rank == 2 ? f2 : f3;
	const uint32_t seq = ar_next_seq( my_flags ), stage = seq & 3;
	const uint8_t* own_slots = static_cast<const uint8_t*>( rank == 0 ? p0 : rank == 1 ? p1 : rank == 2 ? p2 : p3 );
	auto own_line = [&]( int q ) { return reinterpret_cast<const uint4*>( own_slots + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES ); };
	extern __shared__ float4 s_dyn4[];   // the block's fn slice [M][HC][32] (48 KB) and new streams [row][HC][32]; later a staged collapsed row a warp (8 x 8 KB)
	__shared__ float s_mix[32];

	// the fn slice first (from memory: a sublayer's matrix is read once a call), then this rank's y to every peer, the peers' lines, the streams, post and comb
	float4 tfn[PFN];
	#pragma unroll
	for ( int j = 0; j < PFN; ++j ) {
		const int i = tid + j * kHcmThreads;
		if ( i < NFN ) tfn[j] = __ldg( reinterpret_cast<const float4*>( fn + static_cast<size_t>( i >> 7 ) * row_len + ( ( i >> 5 ) & 3 ) * D + d0 ) + ( i & 31 ) );
	}
	uint2 mine[K];
	uint4 lv[K][NR];   // [k][offset]: the line of rank ( rank + offset ) % NR
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		#pragma unroll
		for ( int o = 0; o < NR; ++o ) lv[k][o] = make_uint4( 0, seq, 0, seq );
		if ( row_warp && r < rows ) {
			mine[k] = *reinterpret_cast<const uint2*>( y + static_cast<size_t>( r ) * D + d );
			#pragma unroll
			for ( int p = 0; p < NR; ++p ) {
				if ( p == rank ) continue;
				uint4* dst = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES );
				ll_store( dst + static_cast<size_t>( r ) * h4 + d / 4, mine[k].x, mine[k].y, seq );
			}
		}
	}
	float4 xv[K][HC];
	float post_r[K][HC], comb_r[K][HC][HC];
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( !row_warp || r >= rows ) continue;
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
		#pragma unroll
		for ( int g = 0; g < HC; ++g ) xv[k][g] = *reinterpret_cast<const float4*>( x + ( static_cast<size_t>( r ) * HC + g ) * D + d );
		#pragma unroll
		for ( int h = 0; h < HC; ++h ) {
			post_r[k][h] = post[static_cast<size_t>( r ) * HC + h];
			#pragma unroll
			for ( int g = 0; g < HC; ++g ) comb_r[k][h][g] = comb[( static_cast<size_t>( r ) * HC + h ) * HC + g];
		}
	}
	const uint2 nw = row_warp ? *reinterpret_cast<const uint2*>( norm_w + d ) : make_uint2( 0, 0 );
	bool ready = true;
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) ready = ready && lv[k][o].y == seq && lv[k][o].w == seq;
	}
	if ( !__syncthreads_and( ready ) ) {
		if ( tid < NR && tid != rank ) hcx_probe( own_line( tid ) + static_cast<size_t>( rows - 1 ) * h4 + ( d0 + 124 ) / 4, seq );
		__syncthreads();
		#pragma unroll
		for ( int k = 0; k < K; ++k ) {
			const int r = warp + 8 * k;
			if ( !row_warp || r >= rows ) continue;
			for ( ;; ) {
				bool all = true;
				#pragma unroll
				for ( int o = 1; o < NR; ++o ) {
					if ( lv[k][o].y != seq || lv[k][o].w != seq ) {
						lv[k][o] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + d / 4 );
						all = all && lv[k][o].y == seq && lv[k][o].w == seq;
					}
				}
				if ( all ) break;
				__nanosleep( 200 );
			}
		}
	}
	// the sums (own row first, then the peers in rank order from this one) rounded to fp16, and the post-step (all_reduce_hc_apply_ll_kernel's)
	float4* s_x = s_dyn4 + NFN;   // the new streams of this block's columns [row][HC][32]
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( !row_warp || r >= rows ) continue;
		const half* own = reinterpret_cast<const half*>( &mine[k] );
		float yk[4];
		#pragma unroll
		for ( int q = 0; q < 4; ++q ) {
			float sum = __half2float( own[q] );
			#pragma unroll
			for ( int o = 1; o < NR; ++o ) {
				const uint2 v = make_uint2( lv[k][o].x, lv[k][o].z );
				sum += __half2float( reinterpret_cast<const half*>( &v )[q] );
			}
			yk[q] = __half2float( __float2half_rn( sum ) );
		}
		const float xg[4][4] = { { xv[k][0].x, xv[k][0].y, xv[k][0].z, xv[k][0].w }, { xv[k][1].x, xv[k][1].y, xv[k][1].z, xv[k][1].w },
			{ xv[k][2].x, xv[k][2].y, xv[k][2].z, xv[k][2].w }, { xv[k][3].x, xv[k][3].y, xv[k][3].z, xv[k][3].w } };
		#pragma unroll
		for ( int h = 0; h < HC; ++h ) {
			float o[4];
			#pragma unroll
			for ( int q = 0; q < 4; ++q ) {
				o[q] = post_r[k][h] * yk[q];
				#pragma unroll
				for ( int g = 0; g < HC; ++g ) o[q] = fmaf( comb_r[k][g][h], xg[g][q], o[q] );
			}
			const float4 xn = make_float4( o[0], o[1], o[2], o[3] );
			*reinterpret_cast<float4*>( x + ( static_cast<size_t>( r ) * HC + h ) * D + d ) = xn;
			s_x[( r * HC + h ) * 32 + lane] = xn;
		}
	}
	#pragma unroll
	for ( int j = 0; j < PFN; ++j ) {
		const int i = tid + j * kHcmThreads;
		if ( i < NFN ) s_dyn4[i] = tfn[j];
	}
	ar_retire_n( my_flags, seq, gridDim.x );   // (its barrier also hands the fn slice and the streams to the block)

	// the partials: for each row and stream the 25 sums over this block's 128 columns (24 mixes, then the sum of squares), lane j's value as
	// hc_mix_partials_split_body's thread computes it for its column, summed over the 32 lanes in that warp's shuffle tree. Warp w takes the
	// mixes 3 w .. 3 w + 2 of every row (warp 0 also the sum of squares), so a lane reads its fn vectors once
	if ( row_warp ) {
		float4 wf[3][HC];
		#pragma unroll
		for ( int i = 0; i < 3; ++i ) {
			#pragma unroll
			for ( int g = 0; g < HC; ++g ) wf[i][g] = s_dyn4[( ( 3 * warp + i ) * HC + g ) * 32 + lane];
		}
		const int wr = hcx_halved_base<16, 16>( lane ), wg = wr >> 2, wi = wr & 3;   // the value lane j ends with: stream wg, mix slot wi
		const int wm = wi < 3 ? 3 * warp + wi : ( warp == 0 ? M : -1 );
		#pragma unroll 1
		for ( int r = 0; r < rows; ++r ) {
			float v[16];
			#pragma unroll
			for ( int g = 0; g < HC; ++g ) {
				const float4 s = s_x[( r * HC + g ) * 32 + lane];
				#pragma unroll
				for ( int i = 0; i < 3; ++i ) v[g * 4 + i] = 0.0f + fmaf( s.x, wf[i][g].x, fmaf( s.y, wf[i][g].y, fmaf( s.z, wf[i][g].z, s.w * wf[i][g].w ) ) );
				v[g * 4 + 3] = warp == 0 ? fmaf( s.w, s.w, fmaf( s.z, s.z, fmaf( s.y, s.y, fmaf( s.x, s.x, 0.0f ) ) ) ) : 0.0f;
			}
			hcx_halve<16, 16>( v, lane );
			if ( ( lane & 1 ) == 0 && wm >= 0 ) g_hcm_part[( ( static_cast<size_t>( r ) * ( M + 1 ) + wm ) * 64 + wg * 16 + ( b >> 1 ) ) * 2 + ( b & 1 )] = v[0];
		}
	}
	hcx_grid_barrier( my_flags, HCX_BAR );

	// the mixes (one code path): warps 0-7 their rows' pre mixes (lanes 0-3, lane 4 the sum of squares), then the pre and the collapse of this
	// block's columns, rounded to fp16 as the norm reads them; warp 8 of block r all of row r's and the next site's post, comb, inv_rms, mix logits
	// and pre (hc_mix_finalize_body's)
	uint2 ck0 = make_uint2( 0, 0 ), ck1 = ck0;
	const int ntask = row_warp ? K : ( b < rows ? 1 : 0 );
	#pragma unroll 1
	for ( int k = 0; k < ntask; ++k ) {
		const int r = row_warp ? warp + 8 * k : b;
		if ( r >= rows ) break;
		const float mix = lane <= ( row_warp ? HC : M ) ? hcm_mix<64>( r, row_warp && lane == HC ? M : lane ) : 0.0f;
		const float rmr = rsqrtf( __shfl_sync( 0xffffffffu, mix, row_warp ? HC : M ) / static_cast<float>( row_len ) + rms_eps );
		const float pl = lane < HC ? engine::math::sigmoid( fmaf( mix * rmr, scale[0], base[lane] ) ) + hc_eps : 0.0f;
		if ( !row_warp ) {
			s_mix[lane] = mix;
			__syncwarp();
			if ( lane == 0 && inv_rms_buf != nullptr ) inv_rms_buf[r] = rmr;
			if ( lane < M && mix_logits_buf != nullptr ) mix_logits_buf[r * M + lane] = mix;
			if ( lane < HC ) {
				if ( pre_buf != nullptr ) pre_buf[r * HC + lane] = pl;
				post[r * HC + lane] = 2.0f * engine::math::sigmoid( fmaf( s_mix[HC + lane] * rmr, scale[1], base[HC + lane] ) );
			}
			if ( lane == 0 ) engine::mhc::sinkhorn_row<HC>( s_mix + 2 * HC, rmr, scale[2], base + 2 * HC, hc_eps, sinkhorn_iters, comb + static_cast<size_t>( r ) * HC * HC );
			break;
		}
		float4 o = make_float4( 0.0f, 0.0f, 0.0f, 0.0f );
		#pragma unroll
		for ( int h = 0; h < HC; ++h ) {
			const float p = __shfl_sync( 0xffffffffu, pl, h );
			const float4 xn = s_x[( r * HC + h ) * 32 + lane];
			o.x = fmaf( p, xn.x, o.x );
			o.y = fmaf( p, xn.y, o.y );
			o.z = fmaf( p, xn.z, o.z );
			o.w = fmaf( p, xn.w, o.w );
		}
		half2 c[2] = { engine::mhc::sat_half2( o.x, o.y ), engine::mhc::sat_half2( o.z, o.w ) };
		const uint2 cv = *reinterpret_cast<const uint2*>( c );
		if ( k == 0 ) ck0 = cv;
		else ck1 = cv;
		*reinterpret_cast<uint2*>( g_hcm_col + static_cast<size_t>( r ) * D + d ) = cv;
	}
	if ( !row_warp ) return;
	hcm_grid_barrier_rows( my_flags, HCX_BAR );

	// the norm: each row staged in the warp's shared memory, the sums of squares of rms_norm's threads (thread t the elements t + 256 i in order,
	// warp_sum over a warp's 32 threads, then over the 8 warps), and this block's columns normalized
	half* s_row = reinterpret_cast<half*>( s_dyn4 ) + warp * D;
	#pragma unroll 1
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( r >= rows ) break;
		const uint4* src = reinterpret_cast<const uint4*>( g_hcm_col + static_cast<size_t>( r ) * D );
		uint4 t[D / 8 / 32];
		#pragma unroll
		for ( int i = 0; i < D / 8 / 32; ++i ) t[i] = __ldcg( src + lane + 32 * i );
		#pragma unroll
		for ( int i = 0; i < D / 8 / 32; ++i ) reinterpret_cast<uint4*>( s_row )[lane + 32 * i] = t[i];
		__syncwarp();
		float cs[8];
		#pragma unroll
		for ( int w = 0; w < 8; ++w ) cs[w] = 0.0f;
		#pragma unroll 4
		for ( int i = 0; i < D / 256; ++i ) {
			#pragma unroll
			for ( int w = 0; w < 8; ++w ) {
				const float v = __half2float( s_row[w * 32 + lane + 256 * i] );
				cs[w] = fmaf( v, v, cs[w] );
			}
		}
		hcx_halve<8, 16>( cs, lane );   // lane 16 a + 8 b + 4 c holds warp 4 a + 2 b + c's warp_sum
		const int src_lane = ( ( lane >> 2 ) & 1 ) * 16 + ( ( lane >> 1 ) & 1 ) * 8 + ( lane & 1 ) * 4;
		const float ws = __shfl_sync( 0xffffffffu, cs[0], src_lane );
		const float inv = rsqrtf( engine::math::warp_sum( lane < 8 ? ws : 0.0f ) / static_cast<float>( D ) + norm_eps );
		const uint2 cv = k == 0 ? ck0 : ck1;
		const half* xh = reinterpret_cast<const half*>( &cv );
		const half* wh = reinterpret_cast<const half*>( &nw );
		half oh[4];
		#pragma unroll
		for ( int e = 0; e < 4; ++e ) oh[e] = __float2half_rn( __half2float( xh[e] ) * ( __half2float( wh[e] ) + norm_bias ) * inv );
		*reinterpret_cast<uint2*>( norm_out + static_cast<size_t>( r ) * D + d ) = *reinterpret_cast<const uint2*>( oh );
		__syncwarp();
	}
}

// ---- Fused mHC site for DeepSeek-V4.1 decode and verify rows (tp 4, hidden 5120) ----
// The lagged form of the site above: the all-reduce and the post-step, then the next sublayer's mixes (its post, comb, inv_rms, mix logits and
// new pre) and its input, the RMSNorm of the new streams collapsed with the previous sublayer's pre (pre_in), as HyperConnection::
// collapse_lagged_norm computes them, bit for bit. hc_lagged_norm_kernel's chunks are 512 wide and its thread t sums the columns 4 t and
// 256 + 4 t of a chunk, so a block takes the 128-wide slices 128 h and 256 + 128 h of chunk c (lane j the columns 4 j of both): column set
// cs = b % 20 (c = cs / 2, h = cs % 2), and the two blocks of a set split the partials by streams (b / 20: streams 0-1 or 2-3). Both reduce
// the rows; the first sends them, writes the collapsed rows and, after the grid barrier (the other block reads the old streams), the new
// streams. The collapse needs no mix of this site: the rows' warps write the collapsed rows (fp32) with the new streams, and one grid barrier
// hands the partials and the rows over. Then block r takes row r: warps 0-7 its norm (the rms_norm thread order: thread t the elements
// t + 256 k in order, the block's sum), warp 8 its mixes and the next site's outputs. The mixing matrix (48 KB of a block) is prefetched into
// L2 once this rank's rows are sent and read into registers after the exchange.
static constexpr int kHclHidden = 5120, kHclChunks = 40, kHclSets = kHclHidden / 256;
__device__ __align__( 16 ) float g_hcl_col[pod::MAX_BATCH * kHclHidden];   // the rows collapsed with pre_in

template <int NR>
__global__ __launch_bounds__( kHcmThreads, 1 )
void hcl_site_kernel( int rank, const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3, const half* __restrict__ y,
	float* __restrict__ x, float* post, float* comb, const float* __restrict__ fn, const float* __restrict__ base, const float* __restrict__ scale,
	const float* __restrict__ pre_in, const half* __restrict__ norm_w, half* __restrict__ norm_out, float* __restrict__ inv_rms_buf,
	float* __restrict__ mix_logits_buf, float* __restrict__ pre_buf, int rows, int sinkhorn_iters, float rms_eps, float hc_eps, float norm_eps,
	float post_scale ) {
	constexpr int D = kHclHidden, HC = 4, M = kHcmMix, K = ( pod::MAX_BATCH + 7 ) / 8, row_len = HC * D, h4 = D / 4, NCH = kHclChunks;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, b = blockIdx.x, cs = b % kHclSets, gh = b / kHclSets, c = cs >> 1, ch = cs & 1;
	const int da = 512 * c + 128 * ch + lane * 4;   // the lane's columns: da .. da + 3 and da + 256 ..
	const bool row_warp = warp < 8, lead = gh == 0;
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* const my_flags = rank == 0 ? f0 : rank == 1 ? f1 : rank == 2 ? f2 : f3;
	const uint32_t seq = ar_next_seq( my_flags ), stage = seq & 3;
	const uint8_t* own_slots = static_cast<const uint8_t*>( rank == 0 ? p0 : rank == 1 ? p1 : rank == 2 ? p2 : p3 );
	auto own_line = [&]( int q ) { return reinterpret_cast<const uint4*>( own_slots + ( (size_t) stage * 4 + q ) * IPC_SLOT_BYTES ); };
	extern __shared__ float4 s_dyn4[];   // the new streams of this block's columns [row][HC][slice (2)][32]
	__shared__ float s_mix[32];
	__shared__ float s_ss[8];

	// this rank's y to every peer first (the lead blocks), then the block's fn slices into L2 (24 mixes x 2 streams x 2 slices of 512 bytes,
	// 4 lines each), the peers' lines, the streams, post, comb and pre_in
	uint2 mine[K][2];
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( row_warp && r < rows ) {
			#pragma unroll
			for ( int sl = 0; sl < 2; ++sl ) {
				const int d = da + 256 * sl;
				mine[k][sl] = *reinterpret_cast<const uint2*>( y + static_cast<size_t>( r ) * D + d );
				if ( !lead ) continue;
				#pragma unroll
				for ( int p = 0; p < NR; ++p ) {
					if ( p == rank ) continue;
					uint4* dst = reinterpret_cast<uint4*>( static_cast<uint8_t*>( const_cast<void*>( peer_slots[p] ) ) + ( (size_t) stage * 4 + rank ) * IPC_SLOT_BYTES );
					ll_store( dst + static_cast<size_t>( r ) * h4 + d / 4, mine[k][sl].x, mine[k][sl].y, seq );
				}
			}
		}
	}
	for ( int i = tid; i < M * 2 * 2 * 4; i += kHcmThreads ) {
		const int m = i >> 4, g = 2 * gh + ( ( i >> 3 ) & 1 ), sl = ( i >> 2 ) & 1, q = i & 3;
		asm volatile( "prefetch.global.L2 [%0];" :: "l"( fn + static_cast<size_t>( m ) * row_len + g * D + 512 * c + 128 * ch + 256 * sl + 32 * q ) );
	}
	uint4 lv[K][NR][2];   // [k][offset][slice]: the lines of rank ( rank + offset ) % NR
	float4 xv[K][HC][2];
	float post_r[K][HC], comb_r[K][HC][HC], pin[K][HC];
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		#pragma unroll
		for ( int o = 0; o < NR; ++o ) lv[k][o][0] = lv[k][o][1] = make_uint4( 0, seq, 0, seq );
		if ( !row_warp || r >= rows ) continue;
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) {
			#pragma unroll
			for ( int sl = 0; sl < 2; ++sl ) lv[k][o][sl] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + ( da + 256 * sl ) / 4 );
		}
		#pragma unroll
		for ( int g = 0; g < HC; ++g ) {
			#pragma unroll
			for ( int sl = 0; sl < 2; ++sl ) xv[k][g][sl] = *reinterpret_cast<const float4*>( x + ( static_cast<size_t>( r ) * HC + g ) * D + da + 256 * sl );
		}
		#pragma unroll
		for ( int h = 0; h < HC; ++h ) {
			post_r[k][h] = post[static_cast<size_t>( r ) * HC + h];
			pin[k][h] = pre_in[static_cast<size_t>( r ) * HC + h];
			#pragma unroll
			for ( int g = 0; g < HC; ++g ) comb_r[k][h][g] = comb[( static_cast<size_t>( r ) * HC + h ) * HC + g];
		}
	}
	bool ready = true;
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		#pragma unroll
		for ( int o = 1; o < NR; ++o ) ready = ready && lv[k][o][0].y == seq && lv[k][o][0].w == seq && lv[k][o][1].y == seq && lv[k][o][1].w == seq;
	}
	if ( !__syncthreads_and( ready ) ) {
		if ( tid < NR && tid != rank ) hcx_probe( own_line( tid ) + static_cast<size_t>( rows - 1 ) * h4 + ( da - lane * 4 + 256 + 124 ) / 4, seq );
		__syncthreads();
		#pragma unroll
		for ( int k = 0; k < K; ++k ) {
			const int r = warp + 8 * k;
			if ( !row_warp || r >= rows ) continue;
			for ( ;; ) {
				bool all = true;
				#pragma unroll
				for ( int o = 1; o < NR; ++o ) {
					#pragma unroll
					for ( int sl = 0; sl < 2; ++sl ) {
						if ( lv[k][o][sl].y != seq || lv[k][o][sl].w != seq ) {
							lv[k][o][sl] = hcx_ll_read( own_line( ( rank + o ) % NR ) + static_cast<size_t>( r ) * h4 + ( da + 256 * sl ) / 4 );
							all = all && lv[k][o][sl].y == seq && lv[k][o][sl].w == seq;
						}
					}
				}
				if ( all ) break;
				__nanosleep( 200 );
			}
		}
	}
	// the sums (own row first, then the peers in rank order from this one) rounded to fp16, the post-step (all_reduce_hc_apply_ll_kernel's), and the
	// rows collapsed with pre_in as hc_lagged_norm_kernel's norm block computes them (the lead blocks write the collapsed rows; the new streams go
	// to global memory only after the grid barrier, as the other block of the set reads the old ones)
	float4* s_x = s_dyn4;
	#pragma unroll
	for ( int k = 0; k < K; ++k ) {
		const int r = warp + 8 * k;
		if ( !row_warp || r >= rows ) continue;
		float4 xn[HC][2];
		#pragma unroll
		for ( int sl = 0; sl < 2; ++sl ) {
			const half* own = reinterpret_cast<const half*>( &mine[k][sl] );
			float yk[4];
			#pragma unroll
			for ( int q = 0; q < 4; ++q ) {
				float sum = __half2float( own[q] );
				#pragma unroll
				for ( int o = 1; o < NR; ++o ) {
					const uint2 v = make_uint2( lv[k][o][sl].x, lv[k][o][sl].z );
					sum += __half2float( reinterpret_cast<const half*>( &v )[q] );
				}
				yk[q] = __half2float( __float2half_rn( sum ) );
			}
			const float xg[4][4] = { { xv[k][0][sl].x, xv[k][0][sl].y, xv[k][0][sl].z, xv[k][0][sl].w }, { xv[k][1][sl].x, xv[k][1][sl].y, xv[k][1][sl].z, xv[k][1][sl].w },
				{ xv[k][2][sl].x, xv[k][2][sl].y, xv[k][2][sl].z, xv[k][2][sl].w }, { xv[k][3][sl].x, xv[k][3][sl].y, xv[k][3][sl].z, xv[k][3][sl].w } };
			#pragma unroll
			for ( int h = 0; h < HC; ++h ) {
				float o[4];
				#pragma unroll
				for ( int q = 0; q < 4; ++q ) {
					o[q] = post_r[k][h] * yk[q];
					#pragma unroll
					for ( int g = 0; g < HC; ++g ) o[q] = fmaf( comb_r[k][g][h], xg[g][q], o[q] );
				}
				xn[h][sl] = make_float4( o[0], o[1], o[2], o[3] );
				s_x[( ( r * HC + h ) * 2 + sl ) * 32 + lane] = xn[h][sl];
			}
			if ( !lead ) continue;
			const float p0 = pin[k][0], p1 = pin[k][1], p2 = pin[k][2], p3 = pin[k][3];
			float4 cv;
			cv.x = p0 * xn[0][sl].x + p1 * xn[1][sl].x + p2 * xn[2][sl].x + p3 * xn[3][sl].x;
			cv.y = p0 * xn[0][sl].y + p1 * xn[1][sl].y + p2 * xn[2][sl].y + p3 * xn[3][sl].y;
			cv.z = p0 * xn[0][sl].z + p1 * xn[1][sl].z + p2 * xn[2][sl].z + p3 * xn[3][sl].z;
			cv.w = p0 * xn[0][sl].w + p1 * xn[1][sl].w + p2 * xn[2][sl].w + p3 * xn[3][sl].w;
			*reinterpret_cast<float4*>( g_hcl_col + static_cast<size_t>( r ) * D + da + 256 * sl ) = cv;
		}
	}
	ar_retire_n( my_flags, seq, gridDim.x );   // (its barrier also hands the streams to the block)

	// the partials of the block's two streams: lane j's value of a mix as hc_mix_partials_split_body's thread computes it over its two columns,
	// summed over the 32 lanes in that warp's shuffle tree; warp w the mixes 3 w .. 3 w + 2 of every row (warp 0 also the sum of squares)
	if ( row_warp ) {
		float4 wf[3][2][2];
		#pragma unroll
		for ( int i = 0; i < 3; ++i ) {
			#pragma unroll
			for ( int gl = 0; gl < 2; ++gl ) {
				#pragma unroll
				for ( int sl = 0; sl < 2; ++sl ) wf[i][gl][sl] = __ldg( reinterpret_cast<const float4*>( fn + static_cast<size_t>( 3 * warp + i ) * row_len + ( 2 * gh + gl ) * D + da + 256 * sl ) );
			}
		}
		const int wr = hcx_halved_base<8, 16>( lane ), wg = 2 * gh + ( wr >> 2 ), wi = wr & 3;
		const int wm = wi < 3 ? 3 * warp + wi : ( warp == 0 ? M : -1 );
		#pragma unroll 1
		for ( int r = 0; r < rows; ++r ) {
			float v[8];
			#pragma unroll
			for ( int gl = 0; gl < 2; ++gl ) {
				const float4 sa = s_x[( ( r * HC + 2 * gh + gl ) * 2 + 0 ) * 32 + lane], sb = s_x[( ( r * HC + 2 * gh + gl ) * 2 + 1 ) * 32 + lane];
				#pragma unroll
				for ( int i = 0; i < 3; ++i ) {
					const float4 wa = wf[i][gl][0], wb = wf[i][gl][1];
					v[gl * 4 + i] = ( 0.0f + fmaf( sa.x, wa.x, fmaf( sa.y, wa.y, fmaf( sa.z, wa.z, sa.w * wa.w ) ) ) ) + fmaf( sb.x, wb.x, fmaf( sb.y, wb.y, fmaf( sb.z, wb.z, sb.w * wb.w ) ) );
				}
				float q = 0.0f;
				if ( warp == 0 ) {
					q = fmaf( sa.x, sa.x, q ); q = fmaf( sa.y, sa.y, q ); q = fmaf( sa.z, sa.z, q ); q = fmaf( sa.w, sa.w, q );
					q = fmaf( sb.x, sb.x, q ); q = fmaf( sb.y, sb.y, q ); q = fmaf( sb.z, sb.z, q ); q = fmaf( sb.w, sb.w, q );
				}
				v[gl * 4 + 3] = q;
			}
			hcx_halve<8, 16>( v, lane );
			if ( ( lane & 3 ) == 0 && wm >= 0 ) g_hcm_part[( ( static_cast<size_t>( r ) * ( M + 1 ) + wm ) * NCH + wg * ( NCH / HC ) + c ) * 2 + ch] = v[0];
		}
	}
	hcx_grid_barrier( my_flags, HCX_BAR );
	if ( lead && row_warp ) {   // the new streams
		for ( int i = tid; i < rows * HC * 2 * 32; i += 256 ) {
			const int l = i & 31, sl = ( i >> 5 ) & 1, rh = i >> 6;
			*reinterpret_cast<float4*>( x + static_cast<size_t>( rh ) * D + 512 * c + 128 * ch + 4 * l + 256 * sl ) = s_x[i];
		}
	}
	if ( b >= rows ) return;
	const int r = b;

	if ( !row_warp ) {
		// warp 8: row r's mixes and the next site's post, comb, inv_rms, mix logits and pre (hc_mix_finalize_body's, post then scaled by post_scale)
		const float mix = lane <= M ? hcm_mix<NCH>( r, lane ) : 0.0f;
		s_mix[lane] = mix;
		__syncwarp();
		const float rmr = rsqrtf( s_mix[M] / static_cast<float>( row_len ) + rms_eps );
		if ( lane == 0 ) inv_rms_buf[r] = rmr;
		if ( lane < M ) mix_logits_buf[r * M + lane] = mix;
		if ( lane < HC ) {
			if ( pre_buf != nullptr ) pre_buf[r * HC + lane] = engine::math::sigmoid( fmaf( mix * rmr, scale[0], base[lane] ) ) + hc_eps;
			post[r * HC + lane] = 2.0f * engine::math::sigmoid( fmaf( s_mix[HC + lane] * rmr, scale[1], base[HC + lane] ) ) * post_scale;
		}
		if ( lane == 0 ) engine::mhc::sinkhorn_row<HC>( s_mix + 2 * HC, rmr, scale[2], base + 2 * HC, hc_eps, sinkhorn_iters, comb + static_cast<size_t>( r ) * HC * HC );
		return;
	}
	// warps 0-7: row r's norm, thread t the elements t + 256 k
	constexpr int PER = D / 256;
	float cv[PER], wv[PER];
	#pragma unroll
	for ( int k = 0; k < PER; ++k ) {
		cv[k] = __ldcg( g_hcl_col + static_cast<size_t>( r ) * D + tid + 256 * k );
		wv[k] = __half2float( norm_w[tid + 256 * k] );
	}
	float ss = 0.0f;
	#pragma unroll
	for ( int k = 0; k < PER; ++k ) ss += cv[k] * cv[k];
	ss = engine::math::warp_sum( ss );
	if ( lane == 0 ) s_ss[warp] = ss;
	asm volatile( "bar.sync 1, 256;" ::: "memory" );
	ss = engine::math::warp_sum( lane < 8 ? s_ss[lane] : 0.0f );
	const float inv = rsqrtf( ss / D + norm_eps );
	#pragma unroll
	for ( int k = 0; k < PER; ++k ) norm_out[static_cast<size_t>( r ) * D + tid + 256 * k] = __float2half_rn( cv[k] * inv * wv[k] );
}

// Decode-sized rows take the LL exchange (its lines need twice the data's bytes of a slot)
static bool ll_rows( int rows, int hidden_size ) {
	static const bool on = runtime::options().ar_ll;
	return on && rows <= pod::MAX_BATCH && static_cast<size_t>( rows ) * hidden_size * 2 * sizeof( half ) <= IPC_SLOT_BYTES;
}
#endif

void CollectiveRing::init(
	int local_rank,
	int ranks,
	void* const peer_staging[ENGINE_NUM_GPUS],
	void* const peer_flags[ENGINE_NUM_GPUS]
) {
	ENGINE_ASSERT( ranks == 2 || ranks == 4, "CollectiveRing::init: 2 or 4 ranks" );
	rank = local_rank;
	nranks = ranks;
	for ( int p = 0; p < ENGINE_NUM_GPUS; ++p ) {
		peer_ptrs[p] = ( p < ranks ) ? peer_staging[p] : nullptr;
		sync_flags[p] = ( p < ranks ) ? peer_flags[p] : nullptr;
	}
}

void CollectiveRing::all_reduce_rms_norm(
	pod::TensorView& x,
	pod::TensorView& residual,
	const pod::TensorView& weight,
	float eps,
	cudaStream_t stream,
	float constant_bias,
	pod::TensorView* out
) {
	int rows = x.shape[0];
	int hidden_size = x.shape[1];

	ENGINE_ASSERT( rows >= 1 && rows <= AR_MAX_ROWS && static_cast<size_t>( rows ) * hidden_size * sizeof( half ) <= IPC_SLOT_BYTES, "all_reduce_rms_norm: rows out of range for the staging slot" );
	ENGINE_ASSERT( hidden_size % 128 == 0, "all_reduce_rms_norm: hidden_size must be multiple of 128" );

	half* x_ptr = x.ptr<half>();
	half* res_ptr = residual.ptr<half>();
	const half* w_ptr = weight.ptr<const half>();
	half* out_ptr = ( out != nullptr ) ? out->ptr<half>() : nullptr;

	auto kernel = ( nranks == 2 ) ? all_reduce_rms_norm_ring_kernel<2, false> : all_reduce_rms_norm_ring_kernel<4, false>;
#if AR_LL
	int groups = 1;
	if ( ll_rows( rows, hidden_size ) ) {
		kernel = ( nranks == 2 ) ? all_reduce_rms_norm_ring_kernel<2, true> : all_reduce_rms_norm_ring_kernel<4, true>;
		groups = AR_LL_GROUPS;
	}
#else
	const int groups = 1;
#endif
	kernel<<<dim3( rows, groups ), dim3( 256 ), 0, stream>>>(
		rank,
		peer_ptrs[0],
		peer_ptrs[1],
		peer_ptrs[2],
		peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ),
		static_cast<uint32_t*>( sync_flags[1] ),
		static_cast<uint32_t*>( sync_flags[2] ),
		static_cast<uint32_t*>( sync_flags[3] ),
		x_ptr,
		res_ptr,
		w_ptr,
		hidden_size,
		eps,
		constant_bias,
		out_ptr
	);
}

void CollectiveRing::all_reduce(
	pod::TensorView& x,
	cudaStream_t stream
) {
	int rows = x.shape[0];
	int hidden_size = x.shape[1];

	ENGINE_ASSERT( rows >= 1 && rows <= AR_MAX_ROWS && static_cast<size_t>( rows ) * hidden_size * sizeof( half ) <= IPC_SLOT_BYTES, "all_reduce: rows out of range for the staging slot" );
	ENGINE_ASSERT( hidden_size % 128 == 0, "all_reduce: hidden_size must be multiple of 128" );

	half* x_ptr = x.ptr<half>();

#if AR_LL
	if ( ll_rows( rows, hidden_size ) ) {
		auto ll = ( nranks == 2 ) ? all_reduce_ll_kernel<2> : all_reduce_ll_kernel<4>;
		ll<<<dim3( hidden_size / 128 ), dim3( 256 ), 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
			static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
			x_ptr, hidden_size, rows );
		return;
	}
#endif
	auto kernel = ( nranks == 2 ) ? all_reduce_ring_kernel<2> : all_reduce_ring_kernel<4>;
	kernel<<<dim3( rows ), dim3( 256 ), 0, stream>>>(
		rank,
		peer_ptrs[0],
		peer_ptrs[1],
		peer_ptrs[2],
		peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ),
		static_cast<uint32_t*>( sync_flags[1] ),
		static_cast<uint32_t*>( sync_flags[2] ),
		static_cast<uint32_t*>( sync_flags[3] ),
		x_ptr,
		hidden_size
	);
}

void CollectiveRing::all_reduce_gated_norm(
	pod::TensorView& y,
	float* streams,
	const float* post,
	const backend::half_t* norm_w,
	float* normed,
	int hc,
	float eps,
	cudaStream_t stream,
	const backend::half_t* addend,
	const float* addend_gate
) {
	const int rows = y.shape[0];
	const int hidden_size = y.shape[1];
	ENGINE_ASSERT( hc == 4 && rows >= 1 && rows <= AR_MAX_ROWS && static_cast<size_t>( rows ) * hidden_size * sizeof( half ) <= IPC_SLOT_BYTES, "all_reduce_gated_norm: rows out of range" );
	ENGINE_ASSERT( hidden_size % 128 == 0 && hidden_size / 8 <= AR_GN_CHUNKS * 256, "all_reduce_gated_norm: hidden_size" );
	auto kernel = ( nranks == 2 ) ? all_reduce_gated_norm_kernel<2, false> : all_reduce_gated_norm_kernel<4, false>;
#if AR_LL
	if ( ll_rows( rows, hidden_size ) ) kernel = ( nranks == 2 ) ? all_reduce_gated_norm_kernel<2, true> : all_reduce_gated_norm_kernel<4, true>;
#endif
	kernel<<<dim3( rows, hc ), dim3( 256 ), 0, stream>>>(
		rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), streams, post, reinterpret_cast<const half*>( norm_w ), normed, hidden_size, hc, eps,
		reinterpret_cast<const half*>( addend ), addend_gate );
}

size_t CollectiveRing::hc_site_scratch_floats( int rows, int hidden, int rank_total ) {
	const int G = hidden / 32, O = rank_total / 4 + 4;
	return static_cast<size_t>( G ) * rows + static_cast<size_t>( O ) * rows * G;
}

bool CollectiveRing::hc_site_fits( int rows, int hidden, int rank_total ) const {
#if !AR_LL
	( void )rows;
	( void )hidden;
	( void )rank_total;
	return false;
#else
	// a 128-wide slice of the flat streams a block (every block resident), 8 hidden columns of the up-mix a block, the slot regions
	return nranks == 4 && rows >= 1 && rows <= HCX_MAX_ROWS && hidden % 128 == 0 && hidden / 32 <= 80 && rank_total % 64 == 0 && rank_total <= kHcxMaxRank &&
		static_cast<size_t>( rows ) * hidden * 4 <= kHcxT && static_cast<size_t>( rows ) * ( rank_total / 8 ) * 16 <= kHcxM - kHcxT &&
		static_cast<size_t>( rows ) * ( hidden / 16 ) * 16 <= IPC_SLOT_BYTES - kHcxM;
#endif
}

#if AR_LL

template <int R>
static void hcx_launch( int rank, void* const* peer_ptrs, void* const* sync_flags, const half* y, const half* addend, const float* addend_gate, float* streams,
	float* post, const half* norm_w, const half* down, const half* inject, const half* up, half* mixed, float* scratch, int rows, int hidden, int rank_total,
	float eps, cudaStream_t stream, unsigned long long* prof ) {
	// the phase stamps (hcx_prof) in their own instantiation: the site's code is fetched cold at every launch
	auto kernel = prof != nullptr ? hcx_site_kernel<4, R, true> : hcx_site_kernel<4, R, false>;
	// t rows and up rows; the slice and the partial squares (R x (128 + 80) floats) live there first
	const size_t smem = MAX( static_cast<size_t>( rank_total + kHcxPad ) * ( R * sizeof( float ) + 4 * 8 * sizeof( half ) ), static_cast<size_t>( R ) * ( 128 + 80 ) * sizeof( float ) );
	static bool attr[16] = {};
	int dev = 0;
	cudaGetDevice( &dev );
	if ( !attr[dev & 15] ) {
		cudaFuncSetAttribute( hcx_site_kernel<4, R, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 80 << 10 );
		cudaFuncSetAttribute( hcx_site_kernel<4, R, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 80 << 10 );
		attr[dev & 15] = true;
	}
	kernel<<<hidden / 32, 256, smem, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], static_cast<uint32_t*>( sync_flags[0] ),
		static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ), y, addend, addend_gate, streams,
		post, norm_w, down, inject, up, mixed, scratch, rows, hidden, rank_total, eps, prof );
}

void CollectiveRing::hc_site( const backend::half_t* y, const backend::half_t* addend, const float* addend_gate, float* streams, float* post,
	const backend::half_t* norm_w, const backend::half_t* down, const backend::half_t* inject, const backend::half_t* up, backend::half_t* mixed, float* scratch,
	int rows, int hidden, int rank_total, float eps, cudaStream_t stream, unsigned long long* prof ) {
	ENGINE_ASSERT( hc_site_fits( rows, hidden, rank_total ), "CollectiveRing::hc_site: shape" );
	// the kernel's row capacity: the next power of two (a row's result does not depend on it)
	auto launch = rows <= 1 ? hcx_launch<1> : rows <= 2 ? hcx_launch<2> : rows <= 4 ? hcx_launch<4> : rows <= 8 ? hcx_launch<8> : rows <= 16 ? hcx_launch<16> :
		hcx_launch<32>;
	launch( rank, peer_ptrs, sync_flags, reinterpret_cast<const half*>( y ), reinterpret_cast<const half*>( addend ), addend_gate, streams, post,
		reinterpret_cast<const half*>( norm_w ), reinterpret_cast<const half*>( down ), reinterpret_cast<const half*>( inject ), reinterpret_cast<const half*>( up ),
		reinterpret_cast<half*>( mixed ), scratch, rows, hidden, rank_total, eps, stream, prof );
}
#else
void CollectiveRing::hc_site( const backend::half_t*, const backend::half_t*, const float*, float*, float*, const backend::half_t*, const backend::half_t*,
	const backend::half_t*, const backend::half_t*, backend::half_t*, float*, int, int, int, float, cudaStream_t, unsigned long long* ) {
	ENGINE_ASSERT( false, "CollectiveRing::hc_site: CUDA only" );
}
#endif

void CollectiveRing::reduce_scatter_rows( pod::TensorView& x, int per, cudaStream_t stream ) {
	const int rows = x.shape[0], hidden_size = x.shape[1];
	const size_t row_bytes = static_cast<size_t>( hidden_size ) * sizeof( half );
	ENGINE_ASSERT( rows >= 1 && row_bytes * nranks <= IPC_SLOT_BYTES && hidden_size % 8 == 0 && per >= 1, "reduce_scatter_rows: shape" );
	// a window (an owner's share fits one slot): one streaming push and one finish (bench_all_reduce BENCH_AR=rs: 4096 rows 355 -> 175 us, 2048 rows
	// 182 -> 117; a 512-row chunk keeps the span kernel, 45 against 58)
	if ( rows >= 1024 && static_cast<size_t>( per ) * row_bytes <= IPC_SLOT_BYTES ) {
		auto push = nranks == 2 ? rs_push_kernel<2> : rs_push_kernel<4>;
		auto finish = nranks == 2 ? rs_finish_kernel<2> : rs_finish_kernel<4>;
		uint32_t* const f[4] = { static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ),
			static_cast<uint32_t*>( sync_flags[3] ) };
		push<<<AR_STREAM_BLOCKS, 256, 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], f[0], f[1], f[2], f[3], x.ptr<const half>(), rows, hidden_size,
			per );
		finish<<<AR_STREAM_BLOCKS, 256, 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], f[0], f[1], f[2], f[3], x.ptr<half>(), rows, hidden_size,
			per, AR_STREAM_BLOCKS );
		return;
	}
	// spans of sub rows of every owner's range, up to 512 rows a call (bench_all_reduce BENCH_AR=rs: larger spans outgrow a resident wave of blocks)
	const int sub = static_cast<int>( MIN( static_cast<size_t>( 512 ), IPC_SLOT_BYTES / row_bytes ) ) / nranks;
	auto kernel = nranks == 2 ? reduce_scatter_rows_kernel<2> : reduce_scatter_rows_kernel<4>;
	for ( int sp = 0; sp * sub < per; ++sp ) {
		kernel<<<( nranks * sub + AR_RB_RS - 1 ) / AR_RB_RS, 256, 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], static_cast<uint32_t*>( sync_flags[0] ),
			static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ), x.ptr<half>(), rows, hidden_size, per, sp, sub );
	}
}

void CollectiveRing::all_gather_rows( void* buf, size_t row_bytes, int rows, int per, cudaStream_t stream ) {
	ENGINE_ASSERT( rows >= 1 && row_bytes % 16 == 0 && row_bytes * nranks <= IPC_SLOT_BYTES && per >= 1, "all_gather_rows: shape" );
	// spans of sub rows of every owner's range, as many as one staging slot holds
	const int sub = static_cast<int>( MIN( static_cast<size_t>( AR_MAX_ROWS ), IPC_SLOT_BYTES / row_bytes ) ) / nranks;
	auto kernel = nranks == 2 ? all_gather_rows_kernel<2> : all_gather_rows_kernel<4>;
	for ( int sp = 0; sp * sub < per; ++sp ) {
		kernel<<<( nranks * sub + AR_RB_AG - 1 ) / AR_RB_AG, 256, 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3], static_cast<uint32_t*>( sync_flags[0] ),
			static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ), static_cast<uint8_t*>( buf ), row_bytes, rows,
			per, sp, sub );
	}
}

void CollectiveRing::all_reduce_hc_apply(
	pod::TensorView& y,
	float* streams,
	const float* post,
	const float* comb,
	cudaStream_t stream
) {
	const int rows = y.shape[0];
	const int hidden_size = y.shape[1];
	ENGINE_ASSERT( rows >= 1 && rows <= AR_MAX_ROWS && static_cast<size_t>( rows ) * hidden_size * sizeof( half ) <= IPC_SLOT_BYTES, "all_reduce_hc_apply: rows out of range" );
	ENGINE_ASSERT( hidden_size % 128 == 0, "all_reduce_hc_apply: hidden_size" );
#if AR_LL
	if ( ll_rows( rows, hidden_size ) ) {
		auto ll = ( nranks == 2 ) ? all_reduce_hc_apply_ll_kernel<2> : all_reduce_hc_apply_ll_kernel<4>;
		ll<<<dim3( hidden_size / 128 ), dim3( 256 ), 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
			static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
			y.ptr<const half>(), streams, post, comb, hidden_size, rows );
		return;
	}
#endif
	auto kernel = ( nranks == 2 ) ? all_reduce_hc_apply_kernel<2> : all_reduce_hc_apply_kernel<4>;
	kernel<<<dim3( rows, AR_HC_GROUPS ), dim3( 256 ), 0, stream>>>(
		rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), streams, post, comb, hidden_size );
}

bool CollectiveRing::all_reduce_hc_collapse_norm( pod::TensorView& y, float* streams, float* post, float* comb, const float* fn, const float* base,
	const float* scale, const backend::half_t* norm_w, backend::half_t* norm_out, float* inv_rms, float* mix_logits, float* pre, int sinkhorn_iters,
	float hc_eps, float norm_eps, float norm_bias, cudaStream_t stream ) {
#if AR_LL
	static const bool on = runtime::options().hc_site;
	const int rows = y.shape[0], hidden_size = y.shape[1];
	if ( !on || nranks != 4 || hidden_size != kHcmHidden || rows < 1 || rows > pod::MAX_BATCH || !ll_rows( rows, hidden_size ) ) return false;
	// the fn slice and the new streams (pod::MAX_BATCH rows), later a staged collapsed row a warp
	const size_t smem = MAX( static_cast<size_t>( kHcmMix + pod::MAX_BATCH ) * 4 * 32 * sizeof( float4 ), static_cast<size_t>( 8 ) * kHcmHidden * sizeof( half ) );
	static bool attr[16] = {};
	int dev = 0;
	cudaGetDevice( &dev );
	if ( !attr[dev & 15] ) {
		cudaFuncSetAttribute( hcm_site_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>( smem ) );
		attr[dev & 15] = true;
	}
	hcm_site_kernel<4><<<kHcmHidden / 128, kHcmThreads, smem, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), streams, post, comb, fn, base, scale, reinterpret_cast<const half*>( norm_w ), reinterpret_cast<half*>( norm_out ), inv_rms, mix_logits,
		pre, rows, sinkhorn_iters, 1e-5f, hc_eps, norm_eps, norm_bias );
	return true;
#else
	return false;
#endif
}

bool CollectiveRing::all_reduce_hc_lagged_norm( pod::TensorView& y, float* streams, float* post, float* comb, const float* fn, const float* base,
	const float* scale, const float* pre_in, const backend::half_t* norm_w, backend::half_t* norm_out, float* inv_rms, float* mix_logits, float* pre,
	int sinkhorn_iters, float hc_eps, float norm_eps, float post_scale, cudaStream_t stream ) {
#if AR_LL
	static const bool on = runtime::options().hc_site;
	const int rows = y.shape[0], hidden_size = y.shape[1];
	if ( !on || nranks != 4 || hidden_size != kHclHidden || rows < 1 || rows > pod::MAX_BATCH || !ll_rows( rows, hidden_size ) ) return false;
	const size_t smem = static_cast<size_t>( pod::MAX_BATCH ) * 4 * 2 * 32 * sizeof( float4 );   // the new streams of a block's columns
	static bool attr[16] = {};
	int dev = 0;
	cudaGetDevice( &dev );
	if ( !attr[dev & 15] ) {
		cudaFuncSetAttribute( hcl_site_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>( smem ) );
		attr[dev & 15] = true;
	}
	hcl_site_kernel<4><<<2 * kHclSets, kHcmThreads, smem, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), streams, post, comb, fn, base, scale, pre_in, reinterpret_cast<const half*>( norm_w ), reinterpret_cast<half*>( norm_out ), inv_rms,
		mix_logits, pre, rows, sinkhorn_iters, 1e-5f, hc_eps, norm_eps, post_scale );
	return true;
#else
	return false;
#endif
}

void CollectiveRing::all_reduce_normed_add(
	pod::TensorView& y,
	pod::TensorView& resid,
	const pod::TensorView& w_post,
	float scale,
	const pod::TensorView* w_next,
	pod::TensorView* out,
	float eps,
	float constant_bias,
	cudaStream_t stream
) {
	const int rows = y.shape[0];
	const int hidden_size = y.shape[1];
	ENGINE_ASSERT( rows >= 1 && rows <= AR_MAX_ROWS && static_cast<size_t>( rows ) * hidden_size * sizeof( half ) <= IPC_SLOT_BYTES, "all_reduce_normed_add: rows out of range" );
	ENGINE_ASSERT( hidden_size % 8 == 0 && hidden_size <= AR_NA_CHUNKS * 256 * 8 && resid.dtype == pod::DType::FP32, "all_reduce_normed_add: hidden_size or residual" );
	ENGINE_ASSERT( ( w_next == nullptr ) == ( out == nullptr ), "all_reduce_normed_add: the next norm needs its output" );
	auto kernel = ( nranks == 2 ) ? all_reduce_normed_add_kernel<2, false> : all_reduce_normed_add_kernel<4, false>;
#if AR_LL
	int groups = 1;
	if ( ll_rows( rows, hidden_size ) ) {
		kernel = ( nranks == 2 ) ? all_reduce_normed_add_kernel<2, true> : all_reduce_normed_add_kernel<4, true>;
		groups = AR_LL_GROUPS;
	}
#else
	const int groups = 1;
#endif
	kernel<<<dim3( rows, groups ), dim3( 256 ), 0, stream>>>(
		rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), resid.ptr<float>(), w_post.ptr<const half>(), w_next != nullptr ? w_next->ptr<const half>() : nullptr,
		out != nullptr ? out->ptr<half>() : nullptr, hidden_size, eps, constant_bias, scale );
}

void init_4gpu_mesh(
	CollectiveRing rings[ENGINE_NUM_GPUS],
	void* staging_ptrs[ENGINE_NUM_GPUS],
	void* flag_ptrs[ENGINE_NUM_GPUS],
	size_t staging_bytes,
	int ranks
) {
	for ( int d = 0; d < ranks; ++d ) {
		CUDA_CHECK( cudaSetDevice( d ) );
		for ( int peer = 0; peer < ranks; ++peer ) {
			if ( peer != d ) {
				(void) cudaDeviceEnablePeerAccess( peer, 0 );
				(void) cudaGetLastError();
			}
		}
		ENGINE_ASSERT( staging_bytes >= kMeshStagingBytes, "init_4gpu_mesh: staging too small for 16 slots" );
		CUDA_CHECK( cudaMalloc( &staging_ptrs[d], staging_bytes ) );
		CUDA_CHECK( cudaMemset( staging_ptrs[d], 0, staging_bytes ) );

		CUDA_CHECK( cudaMalloc( &flag_ptrs[d], kFlagBytes ) );
		CUDA_CHECK( cudaMemset( flag_ptrs[d], 0, kFlagBytes ) );
	}

	for ( int r = 0; r < ranks; ++r ) {
		rings[r].init( r, ranks, staging_ptrs, flag_ptrs );
	}
}

void destroy_4gpu_mesh(
	void* staging_ptrs[ENGINE_NUM_GPUS],
	void* flag_ptrs[ENGINE_NUM_GPUS]
) {
	for ( int d = 0; d < ENGINE_NUM_GPUS; ++d ) {
		if ( staging_ptrs[d] != nullptr ) {
			CUDA_CHECK( cudaSetDevice( d ) );
			CUDA_CHECK( cudaFree( staging_ptrs[d] ) );
			staging_ptrs[d] = nullptr;
		}
		if ( flag_ptrs[d] != nullptr ) {
			CUDA_CHECK( cudaSetDevice( d ) );
			CUDA_CHECK( cudaFree( flag_ptrs[d] ) );
			flag_ptrs[d] = nullptr;
		}
	}
}

} // namespace engine::comm
