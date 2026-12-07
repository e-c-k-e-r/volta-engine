#include "engine/core/comm.h"
#include "engine/core/batch.h"
#include "engine/runtime/options.h"
#include "engine/backend/cuda/reduce.cuh"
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

#if AR_LL
// all_reduce_ring_kernel for decode rows over LL lines. Grid (rows, AR_LL_GROUPS): block (row, g) exchanges and sums its share of the row's
// columns; the sums are the ring kernel's (own row first, then the peers in rank order from this one)
constexpr int AR_LL_GROUPS = 4;
template <int NR>
__global__ __launch_bounds__( 256 )
void all_reduce_ll_kernel(
	int rank,
	const void* __restrict__ p0, const void* __restrict__ p1, const void* __restrict__ p2, const void* __restrict__ p3,
	uint32_t* __restrict__ f0, uint32_t* __restrict__ f1, uint32_t* __restrict__ f2, uint32_t* __restrict__ f3,
	half* __restrict__ x,
	int hidden_size
) {
	const int row = blockIdx.x;
	const size_t n4 = static_cast<size_t>( hidden_size ) / 8, per = ( n4 + gridDim.y - 1 ) / gridDim.y, u0 = blockIdx.y * per, u1 = min( n4, u0 + per );
	const void* peer_slots[4] = { p0, p1, p2, p3 };
	uint32_t* flags[4] = { f0, f1, f2, f3 };
	const uint32_t seq = ar_next_seq( flags[rank] );
	const uint32_t stage = seq & 3;
	uint4* xr = reinterpret_cast<uint4*>( x + static_cast<size_t>( row ) * hidden_size );
	ll_send<NR>( xr, peer_slots, rank, stage, row, n4, u0, u1, seq );
	const uint4* lines[NR];
	ll_lines<NR>( lines, peer_slots, rank, stage, row, n4 );
	for ( size_t i = u0 + threadIdx.x; i < u1; i += blockDim.x ) {
		__half hp[NR][8], h_sum[8];
		ll_gather<NR>( hp, xr[i], lines, i, seq );
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) {
			float s = __half2float( hp[0][k] );
			#pragma unroll
			for ( int r = 1; r < NR; ++r ) s += __half2float( hp[r][k] );
			h_sum[k] = __float2half_rn( s );
		}
		xr[i] = *reinterpret_cast<uint4*>( h_sum );
	}
	ar_retire_n( flags[rank], seq, gridDim.x * gridDim.y );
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
// written back.
constexpr int AR_HC_GROUPS = 4;
template <int NR, bool LL>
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
#if AR_LL
	if constexpr ( LL ) {
		ll_send<NR>( src_y, peer_slots, rank, stage, row, n4, blockIdx.y * per, u_end, seq );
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
#if AR_LL
		if constexpr ( LL ) ll_gather<NR>( hp, src_y[i], r_ptrs, i, seq );
		else
#endif
		{
			#pragma unroll
			for ( int r = 0; r < NR; ++r ) *reinterpret_cast<uint4*>( hp[r] ) = r_ptrs[r][i];
		}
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
		ll<<<dim3( rows, AR_LL_GROUPS ), dim3( 256 ), 0, stream>>>( rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
			static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
			x_ptr, hidden_size );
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
	auto kernel = ( nranks == 2 ) ? all_reduce_hc_apply_kernel<2, false> : all_reduce_hc_apply_kernel<4, false>;
#if AR_LL
	if ( ll_rows( rows, hidden_size ) ) kernel = ( nranks == 2 ) ? all_reduce_hc_apply_kernel<2, true> : all_reduce_hc_apply_kernel<4, true>;
#endif
	kernel<<<dim3( rows, AR_HC_GROUPS ), dim3( 256 ), 0, stream>>>(
		rank, peer_ptrs[0], peer_ptrs[1], peer_ptrs[2], peer_ptrs[3],
		static_cast<uint32_t*>( sync_flags[0] ), static_cast<uint32_t*>( sync_flags[1] ), static_cast<uint32_t*>( sync_flags[2] ), static_cast<uint32_t*>( sync_flags[3] ),
		y.ptr<const half>(), streams, post, comb, hidden_size );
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
