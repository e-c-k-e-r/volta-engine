#include "engine/modules/dsv4.h"
#include "engine/runtime/options.h"
#include "engine/core/scratch.h"
#include "engine/modules/gemm.h"
#include "engine/modules/linear.h"
#include "engine/backend/cuda/reduce.cuh"
#include "../../../kernels/cuda/mma_sm80.cuh"
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <cmath>
#include <cfloat>

namespace wmma = nvcuda::wmma;

namespace engine::modules {

namespace {

constexpr int HD = DSV4::HD;
constexpr int ROPE = DSV4::ROPE;
constexpr int ROPE0 = HD - ROPE;   // first rotary dim of a head

// ---- quantization grids (round to nearest, ties to even, as the reference's casts) ----------------------------------------------------

// E4M3 (fn): 3 mantissa bits, normals from 2^-6, subnormal step 2^-9, max 448. |x| <= 448 already
__device__ __forceinline__ float round_e4m3( float x ) {
	const float a = fabsf( x );
	float step;
	if ( a < 0.015625f ) step = 0.001953125f;
	else {
		int e;
		frexpf( a, &e );           // a = m * 2^e, m in [0.5, 1)
		step = ldexpf( 1.0f, e - 4 );
	}
	return copysignf( rintf( a / step ) * step, x );
}

// E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6. |x| <= 6 already
__device__ __forceinline__ float round_e2m1( float x ) {
	const float a = fabsf( x );
	float r;
	if ( a <= 0.25f ) r = 0.0f;
	else if ( a < 0.75f ) r = 0.5f;
	else if ( a <= 1.25f ) r = 1.0f;
	else if ( a < 1.75f ) r = 1.5f;
	else if ( a <= 2.5f ) r = 2.0f;
	else if ( a < 3.5f ) r = 3.0f;
	else if ( a <= 5.0f ) r = 4.0f;
	else r = 6.0f;
	return copysignf( r, x );
}

// 2^ceil(log2(v)), v > 0 normal
__device__ __forceinline__ float pow2_ceil( float v ) {
	int e;
	const float m = frexpf( v, &e );
	return ldexpf( 1.0f, m == 0.5f ? e - 1 : e );
}

__device__ __forceinline__ float e4m3_scale_pow2( float amax ) { return pow2_ceil( fmaxf( amax, 1e-4f ) / 448.0f ); }
__device__ __forceinline__ float q_e4m3( float x, float s ) { return round_e4m3( fminf( fmaxf( x / s, -448.0f ), 448.0f ) ) * s; }
__device__ __forceinline__ float q_e2m1( float x, float s ) { return round_e2m1( fminf( fmaxf( x / s, -6.0f ), 6.0f ) ) * s; }
// E2M1 scales: E8M0 (power of two) for the indexer, E4M3 for the compressed KV
__device__ __forceinline__ float e2m1_scale_pow2( float amax ) { return pow2_ceil( fmaxf( amax, 6.0f * 1.1754944e-38f ) / 6.0f ); }
__device__ __forceinline__ float e2m1_scale_e4m3( float amax ) { return round_e4m3( fmaxf( amax, 6.0f * 0.001953125f ) / 6.0f ); }

// max over lanes l ^ 1, 2, ..., width / 2 (a group of `width` consecutive lanes)
template <int WIDTH>
__device__ __forceinline__ float group_max( float v ) {
	#pragma unroll
	for ( int o = 1; o < WIDTH; o <<= 1 ) v = fmaxf( v, __shfl_xor_sync( 0xffffffffu, v, o ) );
	return v;
}

// ---- cache codes (DSV4's row layouts): grid value <-> code through the bits of a half, exact both ways -------------------------------------

// an E4M3 grid value (|g| <= 448) -> its byte: g / 256 as a half has the code's exponent and mantissa in its bits 7..14
__device__ __forceinline__ uint32_t e4m3_code( float g ) {
	const uint32_t h = __half_as_ushort( __float2half_rn( g * ( 1.0f / 256.0f ) ) );
	return ( ( h >> 8 ) & 0x80u ) | ( ( h >> 7 ) & 0x7fu );
}
__device__ __forceinline__ float e4m3_value( uint32_t b ) {
	return __half2float( __ushort_as_half( static_cast<unsigned short>( ( ( b & 0x80u ) << 8 ) | ( ( b & 0x7fu ) << 7 ) ) ) ) * 256.0f;
}
// an E2M1 grid value (|g| <= 6) -> its nibble, the same way at g / 2^14
__device__ __forceinline__ uint32_t e2m1_code( float g ) {
	const uint32_t h = __half_as_ushort( __float2half_rn( g * ( 1.0f / 16384.0f ) ) );
	return ( ( h >> 12 ) & 8u ) | ( ( h >> 9 ) & 7u );
}
// the two nibbles of a byte (low nibble first) as halves
__device__ __forceinline__ half2 e2m1_pair( uint32_t b ) {
	const uint32_t lo = ( ( b & 8u ) << 12 ) | ( ( b & 7u ) << 9 ), hi = ( ( b & 0x80u ) << 8 ) | ( ( b & 0x70u ) << 5 );
	const uint32_t bits = lo | ( hi << 16 );
	return __hmul2( *reinterpret_cast<const half2*>( &bits ), __float2half2_rn( 16384.0f ) );
}
// a power of two <-> its E8M0 byte
__device__ __forceinline__ uint32_t e8m0_code( float s ) { return ( __float_as_uint( s ) >> 23 ) & 0xffu; }
__device__ __forceinline__ float e8m0_value( uint32_t b ) { return __uint_as_float( b << 23 ); }

// 2^k as a half (k from -24, the smallest subnormal, to 15)
__device__ __forceinline__ half2 pow2_half2( int k ) {
	const unsigned short b = static_cast<unsigned short>( k >= -14 ? ( k + 15 ) << 10 : 1 << ( k + 24 ) );
	return __half2half2( __ushort_as_half( b ) );
}

// 8 dims of a window row from their E4M3 bytes and the block's E8M0 exponent: the codes times the power of two, rounded to halves as the
// store's dequantization. The bytes become halves of value / 256 by placing their bits; one multiply by 256 * 2^(e - 127) then rounds the
// exact product as the store's FP32 product and cast did (FP32 when that power of two is no half)
__device__ __forceinline__ uint4 win_dec( uint2 b, uint32_t e ) {
	const int k = static_cast<int>( e ) - 127 + 8;
	uint4 out;
	uint32_t* o = reinterpret_cast<uint32_t*>( &out );
	if ( k >= -24 && k <= 15 ) {
		const half2 s2 = pow2_half2( k );
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			const uint32_t w = ( i < 2 ? b.x : b.y ) >> ( 16 * ( i & 1 ) );
			const uint32_t bits = ( ( w & 0x80u ) << 8 ) | ( ( w & 0x7fu ) << 7 ) | ( ( w & 0x8000u ) << 16 ) | ( ( w & 0x7f00u ) << 15 );
			const half2 h = __hmul2( *reinterpret_cast<const half2*>( &bits ), s2 );
			o[i] = *reinterpret_cast<const uint32_t*>( &h );
		}
		return out;
	}
	const float s = e8m0_value( e );
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		const uint32_t w = ( i < 2 ? b.x : b.y ) >> ( 16 * ( i & 1 ) );
		const half2 h = __floats2half2_rn( e4m3_value( w & 0xffu ) * s, e4m3_value( ( w >> 8 ) & 0xffu ) * s );
		o[i] = *reinterpret_cast<const uint32_t*>( &h );
	}
	return out;
}
// 8 dims of a compressed entry from their E2M1 pairs and the 16-block's E4M3 scale (the products are halves exactly)
__device__ __forceinline__ uint4 comp_dec( uint32_t b, uint32_t sc ) {
	const half2 s = __float2half2_rn( e4m3_value( sc ) );
	uint4 out;
	uint32_t* o = reinterpret_cast<uint32_t*>( &out );
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		const half2 h = __hmul2( e2m1_pair( ( b >> ( 8 * i ) ) & 0xffu ), s );
		o[i] = *reinterpret_cast<const uint32_t*>( &h );
	}
	return out;
}
// dims 8 c .. 8 c + 7 of a window row / a compressed entry
__device__ __forceinline__ uint4 win_dims8( const uint8_t* row, int c ) { return win_dec( *reinterpret_cast<const uint2*>( row + 8 * c ), row[HD + c / 4] ); }
__device__ __forceinline__ uint4 comp_dims8( const uint8_t* ent, int c ) { return comp_dec( *reinterpret_cast<const uint32_t*>( ent + 4 * c ), ent[HD / 2 + c / 2] ); }
// dims 8 c .. 8 c + 7 of an index key: E2M1 pairs times the 32-block's power of two (as win_dec: the nibbles' halves are value / 2^14)
// from its packed bytes b (8 nibbles) and the block's scale byte e
__device__ __forceinline__ uint4 idx_dec8( uint32_t b, uint32_t e ) {
	const int k = static_cast<int>( e ) - 127 + 14;
	uint4 out;
	uint32_t* o = reinterpret_cast<uint32_t*>( &out );
	if ( k >= -24 && k <= 15 ) {
		const half2 s2 = pow2_half2( k );
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			const uint32_t y = ( b >> ( 8 * i ) ) & 0xffu;
			const uint32_t bits = ( ( y & 8u ) << 12 ) | ( ( y & 7u ) << 9 ) | ( ( ( y & 0x80u ) << 8 ) | ( ( y & 0x70u ) << 5 ) ) << 16;
			const half2 h = __hmul2( *reinterpret_cast<const half2*>( &bits ), s2 );
			o[i] = *reinterpret_cast<const uint32_t*>( &h );
		}
		return out;
	}
	const float s = e8m0_value( e );
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) {
		const float2 v = __half22float2( e2m1_pair( ( b >> ( 8 * i ) ) & 0xffu ) );
		const half2 h = __floats2half2_rn( v.x * s, v.y * s );
		o[i] = *reinterpret_cast<const uint32_t*>( &h );
	}
	return out;
}
__device__ __forceinline__ uint4 idx_dims8( const uint8_t* key, int c ) {
	return idx_dec8( *reinterpret_cast<const uint32_t*>( key + 4 * c ), key[DSV4::IDX_DIM / 2 + c / 4] );
}

// interleaved pair rotation: (a, b) -> (a c - b s, a s + b c); inverse with -s
// The rotary "table" is ROPE / 2 frequencies (x of each float2), not a (cos, sin) pair for every position of max_seq: the pair of position * frequency is
// computed where it is read, as the table was (the float product, then cos / sin in double rounded to float). f points at the pair index of the first
// element wanted; an element k is f[k]
struct RopeRow {
	const float2* f;
	int pos;
	__device__ __forceinline__ float2 operator[]( int k ) const {
		const float a = static_cast<float>( pos ) * f[k].x;
		double s, c;
		sincos( static_cast<double>( a ), &s, &c );
		return make_float2( static_cast<float>( c ), static_cast<float>( s ) );
	}
};

__device__ __forceinline__ void rot( float& a, float& b, float2 cs, bool inverse ) {
	const float s = inverse ? -cs.y : cs.y;
	const float x = a * cs.x - b * s, y = a * s + b * cs.x;
	a = x;
	b = y;
}

template <int THREADS>
__device__ __forceinline__ float block_sum( float v ) {
	__syncthreads();
	return engine::math::block_sum<THREADS / 32>( v );
}

// ---- window store: 128 threads, 4 dims each (a 32-block is 8 threads) -------------------------------------------------------------------

__global__ __launch_bounds__( 128 )
void window_store_kernel( const half* __restrict__ kv, uint8_t* __restrict__ ring, const float2* __restrict__ rope, int layer, const pod::BatchRows* __restrict__ rows,
	size_t ring_slot_stride ) {
	const int r = blockIdx.x, t = threadIdx.x, d0 = t * 4;
	const int pos = rows->pos[r];
	float v[4];
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) v[i] = __half2float( kv[static_cast<size_t>( r ) * HD + d0 + i] );
	if ( d0 >= ROPE0 ) {
		const RopeRow cs{ rope + ( d0 - ROPE0 ) / 2, pos };
		rot( v[0], v[1], cs[0], false );
		rot( v[2], v[3], cs[1], false );
	}
	float amax = fmaxf( fmaxf( fabsf( v[0] ), fabsf( v[1] ) ), fmaxf( fabsf( v[2] ), fabsf( v[3] ) ) );
	amax = group_max<8>( amax );
	const float s = e4m3_scale_pow2( amax );
	uint8_t* row = ring + static_cast<size_t>( rows->slot[r] ) * ring_slot_stride + ( static_cast<size_t>( layer ) * DSV4::RING + pos % DSV4::RING ) * DSV4::WIN_ROW;
	uint32_t codes = 0;
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) codes |= e4m3_code( q_e4m3( v[i], s ) / s ) << ( 8 * i );
	*reinterpret_cast<uint32_t*>( row + d0 ) = codes;
	if ( ( t & 7 ) == 0 ) row[HD + t / 8] = static_cast<uint8_t>( e8m0_code( s ) );
}

// ---- compressor ---------------------------------------------------------------------------------------------------------------------------

__global__ __launch_bounds__( 128 )
void compress_stage_kernel( const half* __restrict__ ckv, const half* __restrict__ csc, float* __restrict__ cring_kv, float* __restrict__ cring_sc,
	const pod::BatchRows* __restrict__ rows, size_t cring_slot_stride ) {
	const int r = blockIdx.x;
	const int pos = rows->pos[r];
	const size_t base = static_cast<size_t>( rows->slot[r] ) * cring_slot_stride + static_cast<size_t>( pos % DSV4::RING ) * HD;
	for ( int d = threadIdx.x; d < HD; d += 128 ) {
		cring_kv[base + d] = __half2float( ckv[static_cast<size_t>( r ) * HD + d] );
		cring_sc[base + d] = __half2float( csc[static_cast<size_t>( r ) * HD + d] );
	}
}

// 128 threads, 4 dims each; the E2M1 scale covers 16 dims = 4 threads
__global__ __launch_bounds__( 128 )
void compress_pool_kernel( const half* __restrict__ ckv, const float* __restrict__ cring_kv, const float* __restrict__ cring_sc, const half* __restrict__ norm_w,
	half* __restrict__ latent_out, uint8_t* __restrict__ comp_kv, const float2* __restrict__ rope, int ratio, const pod::BatchRows* __restrict__ rows,
	size_t cring_slot_stride, DSPool comp_pool, float eps ) {
	const int r = blockIdx.x, t = threadIdx.x, d0 = t * 4;
	const int pos = rows->pos[r];
	if ( ( pos + 1 ) % ratio != 0 ) return;
	float v[4];
	if ( ratio == 1 ) {
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) v[i] = __half2float( ckv[static_cast<size_t>( r ) * HD + d0 + i] );
	}
	else {
		const size_t sbase = static_cast<size_t>( rows->slot[r] ) * cring_slot_stride;
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) {
			float m = -FLT_MAX;
			for ( int j = 0; j < ratio; ++j ) m = fmaxf( m, cring_sc[sbase + static_cast<size_t>( ( pos - j ) % DSV4::RING ) * HD + d0 + i] );
			float num = 0.0f, den = 0.0f;
			for ( int j = ratio - 1; j >= 0; --j ) {   // oldest first, as the reference sums
				const size_t o = sbase + static_cast<size_t>( ( pos - j ) % DSV4::RING ) * HD + d0 + i;
				const float e = expf( cring_sc[o] - m );
				den += e;
				num += e * cring_kv[o];
			}
			v[i] = __half2float( __float2half_rn( num / den ) );   // the reference casts the pooled latent to the activation dtype before the norm
		}
	}
	const float ss = block_sum<128>( v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3] );
	const float inv = rsqrtf( ss / HD + eps );
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) v[i] = __half2float( __float2half_rn( v[i] * inv * __half2float( norm_w[d0 + i] ) ) );
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) latent_out[static_cast<size_t>( r ) * HD + d0 + i] = __float2half_rn( v[i] );
	const int gpos = pos + 1 - ratio;   // the group's first position
	if ( d0 >= ROPE0 ) {
		const RopeRow cs{ rope + ( d0 - ROPE0 ) / 2, gpos };
		rot( v[0], v[1], cs[0], false );
		rot( v[2], v[3], cs[1], false );
	}
	float amax = fmaxf( fmaxf( fabsf( v[0] ), fabsf( v[1] ) ), fmaxf( fabsf( v[2] ), fabsf( v[3] ) ) );
	amax = group_max<4>( amax );
	const float s = e2m1_scale_e4m3( amax );
	uint8_t* ent = comp_kv + comp_pool.row( rows->slot[r], pos / ratio ) * DSV4::COMP_ROW;
	uint32_t codes = 0;
	#pragma unroll
	for ( int i = 0; i < 4; ++i ) codes |= e2m1_code( q_e2m1( v[i], s ) / s ) << ( 4 * i );
	*reinterpret_cast<uint16_t*>( ent + d0 / 2 ) = static_cast<uint16_t>( codes );
	if ( ( t & 3 ) == 0 ) ent[HD / 2 + t / 4] = static_cast<uint8_t>( e4m3_code( s ) );
}

// 128 threads, one dim each; a warp is one 32-block
__global__ __launch_bounds__( 128 )
void index_key_kernel( const half* __restrict__ kraw, const half* __restrict__ knorm_w, uint8_t* __restrict__ idx_k, const float2* __restrict__ rope, int ratio,
	const pod::BatchRows* __restrict__ rows, DSPool idx_pool, float eps ) {
	constexpr int D = DSV4::IDX_DIM;
	const int r = blockIdx.x, d = threadIdx.x;
	const int pos = rows->pos[r];
	if ( ( pos + 1 ) % ratio != 0 ) return;
	__shared__ float xs[D];
	float x = __half2float( kraw[static_cast<size_t>( r ) * D + d] );
	const float ss = block_sum<128>( x * x );
	x = __half2float( __float2half_rn( x * rsqrtf( ss / D + eps ) * __half2float( knorm_w[d] ) ) );
	xs[d] = x;
	__syncthreads();
	if ( d >= D - ROPE ) {
		const float2 cs = RopeRow{ rope, pos + 1 - ratio }[( d - ( D - ROPE ) ) / 2];
		float a = xs[d & ~1], b = xs[d | 1];
		rot( a, b, cs, false );
		x = ( d & 1 ) ? b : a;
	}
	const float s = e2m1_scale_pow2( group_max<32>( fabsf( x ) ) );
	const uint32_t code = e2m1_code( q_e2m1( x, s ) / s );
	const uint32_t next = __shfl_down_sync( 0xffffffffu, code, 1 );
	uint8_t* key = idx_k + idx_pool.row( rows->slot[r], pos / ratio ) * DSV4::IDX_ROW;
	if ( ( d & 1 ) == 0 ) key[d / 2] = static_cast<uint8_t>( code | ( next << 4 ) );
	if ( ( d & 31 ) == 0 ) key[D / 2 + d / 32] = static_cast<uint8_t>( e8m0_code( s ) );
}

// ---- indexer ----------------------------------------------------------------------------------------------------------------------------

constexpr int IDX_TILE = 64;   // keys per block

// grid (rows, tiles), 256 threads. q is roped and put on the E2M1 grid per block (cheap: 4096 values), transposed in shared memory so
// lane h reads q[d][h] without bank conflicts; each warp scores 8 keys, lane = head
__global__ __launch_bounds__( 256 )
void index_score_kernel( const half* __restrict__ q, const half* __restrict__ w, const uint8_t* __restrict__ idx_k, float* __restrict__ scores, const uint8_t* __restrict__ cand,
	int cand_block, const float2* __restrict__ rope, int ratio, int cap, int row0, const pod::BatchRows* __restrict__ rows, DSPool idx_pool ) {
	constexpr int NH = DSV4::IDX_HEADS, D = DSV4::IDX_DIM;
	const int r = row0 + blockIdx.x, t0 = blockIdx.y * IDX_TILE;
	const int pos = rows->pos[r];
	const int n = ( pos + 1 ) / ratio;
	if ( n <= DSV4::TOPK || t0 >= n ) return;   // every entry is kept, or the tile is past the visible ones
	if ( cand != nullptr ) {   // after the candidate source: a tile whose blocks were all dropped is never read
		const uint8_t* cm = cand + static_cast<size_t>( r ) * ( cap / cand_block );
		bool any = false;
		for ( int b = t0 / cand_block; b < ( t0 + IDX_TILE ) / cand_block && b * cand_block < n; ++b ) any = any || cm[b];
		if ( !any ) return;
	}
	__shared__ float qt[D][NH];
	__shared__ __align__( 16 ) half kt[IDX_TILE][D];
	__shared__ float ws[NH];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	// q: 4096 values, 16 per thread; a 32-block (one head's 32 dims) is two threads' halves... use one warp per head pass
	for ( int h = warp; h < NH; h += 8 ) {
		float x[4];
		const half* src = q + static_cast<size_t>( r ) * NH * D + h * D + lane * 4;
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) x[i] = __half2float( src[i] );
		const int d0 = lane * 4;
		if ( d0 >= D - ROPE ) {
			const RopeRow cs{ rope + ( d0 - ( D - ROPE ) ) / 2, pos };
			rot( x[0], x[1], cs[0], false );
			rot( x[2], x[3], cs[1], false );
		}
		float amax = fmaxf( fmaxf( fabsf( x[0] ), fabsf( x[1] ) ), fmaxf( fabsf( x[2] ), fabsf( x[3] ) ) );
		amax = group_max<8>( amax );   // 32 dims = 8 lanes
		const float s = e2m1_scale_pow2( amax );
		#pragma unroll
		for ( int i = 0; i < 4; ++i ) qt[d0 + i][h] = __half2float( __float2half_rn( q_e2m1( x[i], s ) ) );
	}
	if ( tid < NH ) ws[tid] = __half2float( w[static_cast<size_t>( r ) * NH + tid] ) * rsqrtf( static_cast<float>( D ) * NH );
	const int kslot = rows->slot[r];
	for ( int i = tid; i < IDX_TILE * D / 8; i += 256 ) {
		const int k = i / ( D / 8 ), c = i % ( D / 8 );
		const int t = t0 + k;
		reinterpret_cast<uint4*>( &kt[k][0] )[c] = t < n ? idx_dims8( idx_k + idx_pool.row( kslot, t ) * DSV4::IDX_ROW, c ) : make_uint4( 0, 0, 0, 0 );
	}
	__syncthreads();
	for ( int k = warp; k < IDX_TILE; k += 8 ) {
		const int t = t0 + k;
		if ( t >= n ) break;
		float dot = 0.0f;
		#pragma unroll 8
		for ( int d = 0; d < D; ++d ) dot = fmaf( qt[d][lane], __half2float( kt[k][d] ), dot );
		float v = fmaxf( dot, 0.0f ) * ws[lane];
		v = engine::math::warp_sum( v );
		if ( lane == 0 ) scores[static_cast<size_t>( blockIdx.x ) * cap + t] = v;
	}
}

// ---- indexer scores on tensor cores --------------------------------------------------------------------------------------------------
// Block = 2 consecutive rows of one slot x a span of keys (IDX_TC_SPAN; IDX_TC_SPAN_ROWS at decode and verify sizes, for more blocks), 8 warps.
// The rows' queries (rope, E2M1 grid) are prepared once, then the span is walked in tiles of 32 keys. Warp = (row, 16-key half, 16-head half):
// a 16 x 16 x 128 product on wmma m16n16k16 (fp16 operands, fp32 accumulate: the products are exact as in the scalar kernel, only the sum order
// differs). The two head halves of a (row, key) meet in shared memory for the ReLU, the head weight and the head sum. The key tile is read once
// for both rows.
constexpr int IDX_TC_KEYS = 32;     // keys per tile
constexpr int IDX_TC_SPAN = 1024;   // keys per block
constexpr int IDX_TC_SPAN_ROWS = 512;   // keys per block at up to 8 rows
constexpr int IDX_TC_LD = DSV4::IDX_DIM + 8;   // shared-memory row stride in halves: 272 bytes, so the fragment loads of 16 rows hit different banks

__global__ __launch_bounds__( 256 )
void index_score_tc_kernel( const half* __restrict__ q, const half* __restrict__ w, const uint8_t* __restrict__ idx_k, float* __restrict__ scores, const uint8_t* __restrict__ cand,
	int cand_block, const float2* __restrict__ rope, int ratio, int cap, int row0, int nr, const pod::BatchRows* __restrict__ rows, DSPool idx_pool, int span ) {
	constexpr int NH = DSV4::IDX_HEADS, D = DSV4::IDX_DIM;
	const int lr0 = blockIdx.x * 2, span0 = blockIdx.y * span;
	int pos[2] = { 0, 0 }, n[2] = { 0, 0 };
	bool live[2];
	int nmax = 0;
	#pragma unroll
	for ( int i = 0; i < 2; ++i ) {
		const bool valid = lr0 + i < nr;
		if ( valid ) { pos[i] = rows->pos[row0 + lr0 + i]; n[i] = ( pos[i] + 1 ) / ratio; }
		live[i] = valid && n[i] > DSV4::TOPK && span0 < n[i];   // not a dense row, and the span starts within the visible entries
		if ( live[i] ) nmax = max( nmax, n[i] );
	}
	if ( !live[0] && !live[1] ) return;
	__shared__ __align__( 32 ) half sq[2][NH * IDX_TC_LD];
	__shared__ __align__( 32 ) half kt[IDX_TC_KEYS * IDX_TC_LD];
	__shared__ __align__( 32 ) float sl[8][16 * 16];
	__shared__ float ws[2][NH];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	// q of both rows: rope on the last ROPE dims, then the E2M1 grid (a power-of-two scale per 32 dims), as halves
	#pragma unroll
	for ( int i = 0; i < 2; ++i ) {
		for ( int h = warp; h < NH; h += 8 ) {
			float x[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
			const int d0 = lane * 4;
			if ( live[i] ) {
				const half* src = q + ( static_cast<size_t>( row0 + lr0 + i ) * NH + h ) * D + d0;
				#pragma unroll
				for ( int k = 0; k < 4; ++k ) x[k] = __half2float( src[k] );
				if ( d0 >= D - ROPE ) {
					const RopeRow cs{ rope + ( d0 - ( D - ROPE ) ) / 2, pos[i] };
					rot( x[0], x[1], cs[0], false );
					rot( x[2], x[3], cs[1], false );
				}
			}
			float amax = fmaxf( fmaxf( fabsf( x[0] ), fabsf( x[1] ) ), fmaxf( fabsf( x[2] ), fabsf( x[3] ) ) );
			amax = group_max<8>( amax );   // 32 dims = 8 lanes
			const float s = e2m1_scale_pow2( amax );
			#pragma unroll
			for ( int k = 0; k < 4; ++k ) sq[i][h * IDX_TC_LD + d0 + k] = __float2half_rn( q_e2m1( x[k], s ) );
		}
	}
	if ( tid < 2 * NH ) {
		const int i = tid / NH, h = tid % NH;
		ws[i][h] = live[i] ? __half2float( w[static_cast<size_t>( row0 + lr0 + i ) * NH + h] ) * rsqrtf( static_cast<float>( D ) * NH ) : 0.0f;
	}
	const int ri = warp >> 2, nt = ( warp >> 1 ) & 1, slab = warp & 1;
	// a decode block can pair rows of two slots: then each row walks its own slot's keys in turn (one group a row), the other row dead
	const bool split = live[0] && live[1] && rows->slot[row0 + lr0] != rows->slot[row0 + lr0 + 1];
	const bool live_all[2] = { live[0], live[1] };
	for ( int g = 0; g < ( split ? 2 : 1 ); ++g ) {
	if ( split ) {
		live[0] = g == 0 && live_all[0];
		live[1] = g == 1 && live_all[1];
	}
	const int kslot = rows->slot[row0 + lr0 + ( split ? g : ( live[0] ? 0 : 1 ) )];
	const int gmax = split ? n[g] : nmax;
	const int gend = min( span0 + span, gmax );
	// after the candidate source a tile whose blocks were all dropped is never read
	auto next_tile = [&]( int t0 ) {
		for ( ; t0 < gend && cand != nullptr; t0 += IDX_TC_KEYS ) {
			bool any = false;
			#pragma unroll
			for ( int i = 0; i < 2; ++i ) {
				if ( !live[i] ) continue;
				const uint8_t* cm = cand + static_cast<size_t>( row0 + lr0 + i ) * ( cap / cand_block );
				for ( int b = t0 / cand_block; b < ( t0 + IDX_TC_KEYS ) / cand_block && b * cand_block < n[i]; ++b ) any = any || cm[b];
			}
			if ( any ) break;
		}
		return t0;
	};
	// a thread's two 8-dim pieces of a tile's keys, loaded a tile ahead (the loads run during the tile before)
	static_assert( IDX_TC_KEYS * D / 8 == 2 * 256, "two key pieces a thread" );
	uint32_t kb[2] = { 0u, 0u }, ke[2] = { 0u, 0u };
	bool kin[2] = { false, false };
	auto fetch = [&]( int t0 ) {
		#pragma unroll
		for ( int j = 0; j < 2; ++j ) {
			const int i = tid + 256 * j, k = i / ( D / 8 ), c = i % ( D / 8 ), t = t0 + k;
			kin[j] = t < gmax;
			if ( kin[j] ) {
				const uint8_t* key = idx_k + idx_pool.row( kslot, t ) * DSV4::IDX_ROW;
				kb[j] = *reinterpret_cast<const uint32_t*>( key + 4 * c );
				ke[j] = key[D / 2 + c / 4];
			}
		}
	};
	int t0 = next_tile( span0 );
	if ( t0 < gend ) fetch( t0 );
	while ( t0 < gend ) {
		const int tn = next_tile( t0 + IDX_TC_KEYS );
		__syncthreads();   // the previous tile's shared memory is free (and the first iteration waits for the query)
		#pragma unroll
		for ( int j = 0; j < 2; ++j ) {
			const int i = tid + 256 * j, k = i / ( D / 8 ), c = i % ( D / 8 );
			*reinterpret_cast<uint4*>( kt + k * IDX_TC_LD + 8 * c ) = kin[j] ? idx_dec8( kb[j], ke[j] ) : make_uint4( 0, 0, 0, 0 );
		}
		if ( tn < gend ) fetch( tn );
		__syncthreads();
		if ( live[ri] ) {   // a dead row's warps idle
			wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
			wmma::fill_fragment( acc, 0.0f );
			#pragma unroll
			for ( int k = 0; k < D; k += 16 ) {
				wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
				wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
				wmma::load_matrix_sync( fb, kt + nt * 16 * IDX_TC_LD + k, IDX_TC_LD );
				wmma::load_matrix_sync( fa, sq[ri] + slab * 16 * IDX_TC_LD + k, IDX_TC_LD );
				wmma::mma_sync( acc, fa, fb, acc );
			}
			wmma::store_matrix_sync( sl[warp], acc, 16, wmma::mem_row_major );
		}
		__syncthreads();
		if ( tid < 64 && live[tid >> 5] ) {
			const int i = tid >> 5, tt = ( tid >> 4 ) & 1, kk = tid & 15;
			const int wa = i * 4 + tt * 2;   // the two head halves of this (row, key half)
			float v = 0.0f;
			#pragma unroll
			for ( int h = 0; h < 16; ++h ) {
				v = fmaf( fmaxf( sl[wa][h * 16 + kk], 0.0f ), ws[i][h], v );
				v = fmaf( fmaxf( sl[wa + 1][h * 16 + kk], 0.0f ), ws[i][16 + h], v );
			}
			const int t = t0 + tt * 16 + kk;
			if ( live[i] && t < n[i] ) scores[static_cast<size_t>( lr0 + i ) * cap + t] = v;
		}
		t0 = tn;
	}
	}
}

__device__ __forceinline__ uint32_t f2key( float f ) {
	const uint32_t u = __float_as_uint( f );
	return ( u & 0x80000000u ) ? ~u : ( u | 0x80000000u );
}

// ---- top-k selection over many blocks -----------------------------------------------------------------------------------------------
// A row's TOPK best entries (and at the candidate source its best candidate blocks) by an 8-bit MSB-first radix select whose passes each span the
// grid: the row's entries split into chunks of a block, each block adds its chunk's histogram to the row's, and the next launch finds the pass's
// bin from that (every block alike; the first block keeps the result for the launch after). The count launch takes each chunk's better and tied
// entries at the found key, and the write launch places a chunk's picks after those of the chunks before it. The result is that of one block
// walking the row: the TOPK largest keys, ties at the cut to the lowest entries, in ascending entry order (the same list every run, so the
// attention sums over it in the same order). Problem 0 (blockIdx.z) is the entries; problem 1, at the candidate source, the candidate blocks
// by their best score, the newest block always kept, written as cand[row] marks
constexpr int SEL_THREADS = 256;
constexpr int SEL_MIN_CHUNK = 1024;   // entries a block takes at least
constexpr int SEL_STATE = 8;          // ints of a problem's state: the prefix and the count still needed after each of the 4 passes

struct SelArgs {
	const float* scores;
	uint8_t* cand;
	int* sel;
	int* nsel;
	int* hist;     // [row][problem][pass][256]
	int* state;    // [row][problem][SEL_STATE]: after the last pass the key at the cut and the count above it
	int* counts;   // [row][problem][block][2]: the chunk's better and tied entries
	const pod::BatchRows* rows;
	int ratio, cap, cand_mode, cand_blocks, cand_block, row0, blocks;
};

struct SelView {
	const float* sc;
	const uint8_t* cm;
	int r, n, nb, N, k, c0, c1, prob;
};

__device__ __forceinline__ SelView sel_view( const SelArgs& a ) {
	SelView v;
	v.r = a.row0 + blockIdx.y;
	v.prob = blockIdx.y * gridDim.z + blockIdx.z;
	v.n = ( a.rows->pos[v.r] + 1 ) / a.ratio;
	v.nb = ( v.n + a.cand_block - 1 ) / a.cand_block;
	v.N = blockIdx.z ? v.nb : v.n;
	v.k = blockIdx.z ? a.cand_blocks : DSV4::TOPK;
	int C = ( v.N + a.blocks - 1 ) / a.blocks;
	C = max( SEL_MIN_CHUNK, ( C + SEL_THREADS - 1 ) / SEL_THREADS * SEL_THREADS );
	v.c0 = min( v.N, static_cast<int>( blockIdx.x ) * C );
	v.c1 = min( v.N, v.c0 + C );
	v.sc = a.scores + static_cast<size_t>( blockIdx.y ) * a.cap;
	v.cm = a.cand ? a.cand + static_cast<size_t>( v.r ) * ( a.cap / a.cand_block ) : nullptr;
	return v;
}

__device__ __forceinline__ uint32_t sel_key( const SelArgs& a, const SelView& v, int i ) {
	if ( blockIdx.z == 0 ) {
		if ( a.cand_mode == 2 && !v.cm[i / a.cand_block] ) return 0u;   // outside the candidate blocks: never competes
		return f2key( v.sc[i] );
	}
	if ( i == v.nb - 1 ) return 0xffffffffu;   // the newest block is pinned
	float m = -FLT_MAX;
	const int e = min( v.n, ( i + 1 ) * a.cand_block );
	for ( int t = i * a.cand_block; t < e; ++t ) m = fmaxf( m, v.sc[t] );
	return f2key( m );
}

// Warp 0: the bin of the pass at `shift` from the row's histogram g: the largest bin b whose count, with those of the bins above it, reaches
// need. Leaves the prefix with b and the count still needed within it in *prefix and *need (every lane)
__device__ __forceinline__ void sel_pick( const int* g, int shift, uint32_t* prefix, int* need ) {
	const int lane = threadIdx.x & 31;
	const int want = *need;
	int c[8], sum = 0;
	#pragma unroll
	for ( int j = 0; j < 8; ++j ) { c[j] = g[255 - lane * 8 - j]; sum += c[j]; }
	int incl = sum;
	#pragma unroll
	for ( int o = 1; o < 32; o <<= 1 ) {
		const int y = __shfl_up_sync( 0xffffffffu, incl, o );
		if ( lane >= o ) incl += y;
	}
	int cum = incl - sum, hit = -1, hit_cum = 0;
	#pragma unroll
	for ( int j = 0; j < 8; ++j ) {
		if ( hit < 0 && cum + c[j] >= want ) { hit = 255 - lane * 8 - j; hit_cum = cum; }
		cum += c[j];
	}
	const int src = __ffs( __ballot_sync( 0xffffffffu, hit >= 0 ) ) - 1;
	hit = __shfl_sync( 0xffffffffu, hit, src );
	hit_cum = __shfl_sync( 0xffffffffu, hit_cum, src );
	*prefix |= static_cast<uint32_t>( hit ) << shift;
	*need = want - hit_cum;
}

// The prefix and need after `pass` passes (0: none yet), in shared memory: the state the previous launch's first block kept, then the last
// pass's pick from its histogram. The launch's first block keeps the result
__device__ __forceinline__ void sel_state( const SelArgs& a, const SelView& v, int pass, uint32_t* s_prefix, int* s_need ) {
	int* st = a.state + static_cast<size_t>( v.prob ) * SEL_STATE;
	if ( threadIdx.x < 32 && pass > 0 ) {
		uint32_t prefix = pass > 1 ? static_cast<uint32_t>( st[( pass - 2 ) * 2] ) : 0u;
		int need = pass > 1 ? st[( pass - 2 ) * 2 + 1] : v.k;
		sel_pick( a.hist + ( static_cast<size_t>( v.prob ) * 4 + pass - 1 ) * 256, 24 - 8 * ( pass - 1 ), &prefix, &need );
		if ( threadIdx.x == 0 ) { *s_prefix = prefix; *s_need = need; }
	}
	else if ( threadIdx.x == 0 ) { *s_prefix = 0u; *s_need = v.k; }
	__syncthreads();
	if ( pass > 0 && blockIdx.x == 0 && threadIdx.x == 0 ) {
		st[( pass - 1 ) * 2] = static_cast<int>( *s_prefix );
		st[( pass - 1 ) * 2 + 1] = *s_need;
	}
}

// The histograms of a block of rows (4 x 256 a problem, a block a problem)
__global__ __launch_bounds__( SEL_THREADS )
void sel_zero_kernel( int* __restrict__ hist ) {
	int4* h = reinterpret_cast<int4*>( hist + static_cast<size_t>( blockIdx.x ) * 4 * 256 );
	h[threadIdx.x] = make_int4( 0, 0, 0, 0 );
}

// Pass `pass` (byte 3 - pass, MSB first): the chunk's keys under the prefix of the passes before, into the row's histogram
__global__ __launch_bounds__( SEL_THREADS )
void sel_hist_kernel( SelArgs a, int pass ) {
	const SelView v = sel_view( a );
	if ( v.N <= v.k || v.c0 >= v.c1 ) return;
	__shared__ int hist[256];
	__shared__ uint32_t s_prefix;
	__shared__ int s_need;
	hist[threadIdx.x] = 0;
	sel_state( a, v, pass, &s_prefix, &s_need );   // syncs
	const uint32_t prefix = s_prefix, mask = pass > 0 ? 0xffffffffu << ( 32 - 8 * pass ) : 0u;
	const int shift = 24 - 8 * pass, lane = threadIdx.x & 31;
	for ( int i0 = v.c0; i0 < v.c1; i0 += SEL_THREADS ) {
		const int i = i0 + threadIdx.x;
		const uint32_t kv = i < v.c1 ? sel_key( a, v, i ) : 0u;
		const bool in = i < v.c1 && ( kv & mask ) == prefix;
		const unsigned m_in = __ballot_sync( 0xffffffffu, in );
		if ( in ) {
			const unsigned b = ( kv >> shift ) & 0xffu;
			const unsigned peers = __match_any_sync( m_in, b );
			if ( lane == __ffs( peers ) - 1 ) atomicAdd( &hist[b], __popc( peers ) );
		}
	}
	__syncthreads();
	const int c = hist[threadIdx.x];
	if ( c ) atomicAdd( a.hist + ( static_cast<size_t>( v.prob ) * 4 + pass ) * 256 + threadIdx.x, c );
}

__device__ __forceinline__ int block_sum_int( int x, int* s_red ) {
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	#pragma unroll
	for ( int o = 16; o > 0; o >>= 1 ) x += __shfl_xor_sync( 0xffffffffu, x, o );
	__syncthreads();   // s_red is free
	if ( lane == 0 ) s_red[warp] = x;
	__syncthreads();
	int t = 0;
	for ( int w = 0; w < SEL_THREADS / 32; ++w ) t += s_red[w];
	return t;
}

// The key at the cut and the count above it (from the last pass), and the chunk's better and tied entries
__global__ __launch_bounds__( SEL_THREADS )
void sel_count_kernel( SelArgs a ) {
	const SelView v = sel_view( a );
	if ( v.N <= v.k ) return;
	int* cnt = a.counts + ( static_cast<size_t>( v.prob ) * a.blocks + blockIdx.x ) * 2;
	if ( v.c0 >= v.c1 ) {
		if ( threadIdx.x == 0 ) { cnt[0] = 0; cnt[1] = 0; }
		return;
	}
	__shared__ uint32_t s_prefix;
	__shared__ int s_need;
	__shared__ int s_red[SEL_THREADS / 32];
	sel_state( a, v, 4, &s_prefix, &s_need );
	const uint32_t th = s_prefix;
	int gt = 0, tie = 0;
	for ( int i = v.c0 + threadIdx.x; i < v.c1; i += SEL_THREADS ) {
		const uint32_t kv = sel_key( a, v, i );
		gt += kv != 0u && kv > th;
		tie += kv != 0u && kv == th;
	}
	gt = block_sum_int( gt, s_red );
	tie = block_sum_int( tie, s_red );
	if ( threadIdx.x == 0 ) { cnt[0] = gt; cnt[1] = tie; }
}

// Exclusive prefix sum of v over the block's threads in thread order (blockDim.x a multiple of 32, at most 1024); *total gets the block's sum.
// Every thread of the block calls it
__device__ int block_excl_scan( int v, int* total ) {
	__shared__ int warp_sum[32];
	const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
	int x = v;
	for ( int o = 1; o < 32; o <<= 1 ) {
		const int y = __shfl_up_sync( 0xffffffff, x, o );
		if ( lane >= o ) x += y;
	}
	if ( lane == 31 ) warp_sum[warp] = x;
	__syncthreads();
	if ( warp == 0 ) {
		int w = lane < nw ? warp_sum[lane] : 0;
		for ( int o = 1; o < 32; o <<= 1 ) {
			const int y = __shfl_up_sync( 0xffffffff, w, o );
			if ( lane >= o ) w += y;
		}
		if ( lane < nw ) warp_sum[lane] = w;
	}
	__syncthreads();
	const int base = warp > 0 ? warp_sum[warp - 1] : 0;
	*total = warp_sum[nw - 1];
	__syncthreads();   // warp_sum is reused by the next call
	return base + x - v;
}

// The picks of the chunk: entry lists in ascending order (an entry's place is the better entries before it plus its ties before it up to the
// ties' quota; one scan a step of the packed counts better | tie << 16), candidate marks for every block
__global__ __launch_bounds__( SEL_THREADS )
void sel_write_kernel( SelArgs a ) {
	const SelView v = sel_view( a );
	int* out = a.sel + static_cast<size_t>( v.r ) * DSV4::TOPK;
	uint8_t* cm = blockIdx.z ? a.cand + static_cast<size_t>( v.r ) * ( a.cap / a.cand_block ) : nullptr;
	if ( v.N <= v.k ) {   // every one kept
		for ( int i = v.c0 + threadIdx.x; i < v.c1; i += SEL_THREADS ) {
			if ( blockIdx.z ) cm[i] = 1;
			else out[i] = i;
		}
		if ( blockIdx.z == 0 && blockIdx.x == 0 && threadIdx.x == 0 ) a.nsel[v.r] = v.n;
		return;
	}
	if ( v.c0 >= v.c1 ) return;
	__shared__ int s_red[SEL_THREADS / 32];
	const int* st = a.state + static_cast<size_t>( v.prob ) * SEL_STATE;
	const uint32_t th = static_cast<uint32_t>( st[6] );
	const int above = v.k - st[7], quota = v.k - above;
	// the better and tied entries of the chunks before this one, and the ties of all
	const int* cnt = a.counts + static_cast<size_t>( v.prob ) * a.blocks * 2;
	int gb = 0, tb = 0, tt = 0;
	for ( int j = threadIdx.x; j < a.blocks; j += SEL_THREADS ) {
		if ( j < static_cast<int>( blockIdx.x ) ) { gb += cnt[j * 2]; tb += cnt[j * 2 + 1]; }
		tt += cnt[j * 2 + 1];
	}
	gb = block_sum_int( gb, s_red );
	tb = block_sum_int( tb, s_red );
	tt = block_sum_int( tt, s_red );
	if ( blockIdx.z == 0 && blockIdx.x == 0 && threadIdx.x == 0 ) a.nsel[v.r] = above + min( tt, quota );
	if ( blockIdx.z == 0 && gb >= above && tb >= quota ) return;   // the chunks before fill every place
	int gt_seen = gb, ties_seen = tb;
	for ( int i0 = v.c0; i0 < v.c1; i0 += SEL_THREADS ) {
		const int i = i0 + threadIdx.x;
		const uint32_t kv = i < v.c1 ? sel_key( a, v, i ) : 0u;
		const int gt = kv != 0u && kv > th, tie = kv != 0u && kv == th;
		int total;
		const int before = block_excl_scan( gt | ( tie << 16 ), &total );
		const int gt_before = gt_seen + ( before & 0xffff ), tie_before = ties_seen + ( before >> 16 );
		const bool take = gt || ( tie && tie_before < quota );
		if ( blockIdx.z ) { if ( i < v.c1 ) cm[i] = take ? 1 : 0; }
		else if ( take ) out[gt_before + min( tie_before, quota )] = i;
		gt_seen += total & 0xffff;
		ties_seen += total >> 16;
		if ( blockIdx.z == 0 && gt_seen >= above && ties_seen >= quota ) break;   // every place filled (the same in every thread)
	}
}

// ---- attention ----------------------------------------------------------------------------------------------------------------------------

constexpr int ATT_TILE = 16;   // keys per shared-memory tile
constexpr int ATT_THREADS = 256;

// One block per row, 8 warps; a warp owns nh / 8 heads. Lane l holds dims {2 l + 64 i, 2 l + 1 + 64 i : i < 8} (half2 index l + 32 i), so the
// rotary pairs (half2 indices 224..255) sit in i = 7 and a 32-dim scale block is 16 lanes of one i
template <int HPW>
__global__ __launch_bounds__( ATT_THREADS )
void attend_kernel( const half* __restrict__ q, const uint8_t* __restrict__ ring, const uint8_t* __restrict__ comp_kv, const int* __restrict__ sel, const int* __restrict__ nsel,
	const float* __restrict__ sink, const float2* __restrict__ rope, half* __restrict__ o, int nh, int layer, int rows_n, const pod::BatchRows* __restrict__ rows,
	size_t ring_slot_stride, DSPool comp_pool, float* __restrict__ ws, int win_floor ) {
	extern __shared__ half2 att_smem[];
	half2* qs = att_smem;                       // [nh][HD / 2]
	half2* ks = att_smem + nh * ( HD / 2 );     // [ATT_TILE][HD / 2]
	const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int pos = rows->pos[r];
	const RopeRow cs_row{ rope, pos };
	// q, roped
	for ( int i = tid; i < nh * ( HD / 2 ); i += ATT_THREADS ) {
		const int h = i / ( HD / 2 ), c = i % ( HD / 2 );
		float2 v = __half22float2( reinterpret_cast<const half2*>( q + ( static_cast<size_t>( r ) * nh + h ) * HD )[c] );
		if ( c * 2 >= ROPE0 ) rot( v.x, v.y, cs_row[c - ROPE0 / 2], false );
		qs[i] = __floats2half2_rn( v.x, v.y );
	}
	const uint8_t* wring = ring + static_cast<size_t>( rows->slot[r] ) * ring_slot_stride + static_cast<size_t>( layer ) * DSV4::RING * DSV4::WIN_ROW;
	const uint8_t* cbase = comp_kv;
	const int cslot = rows->slot[r];
	const int w0 = max( max( 0, win_floor ), pos - DSV4::WINDOW + 1 );
	const int n_win = pos - w0 + 1;
	const int n_cmp = comp_kv ? nsel[r] : 0;
	const int* srow = comp_kv ? sel + static_cast<size_t>( r ) * DSV4::TOPK : nullptr;
	const int total = n_win + n_cmp;
	const float scale = rsqrtf( static_cast<float>( HD ) );
	// split-KV (ws != null, decode): this block takes keys [kb, ke) and leaves a partial; att_combine_kernel merges the splits
	const int nsplit = gridDim.y;
	int kb = 0, ke = total;
	if ( ws != nullptr ) {
		const int chunk = ( ( total + nsplit - 1 ) / nsplit + ATT_TILE - 1 ) / ATT_TILE * ATT_TILE;
		kb = min( total, static_cast<int>( blockIdx.y ) * chunk);
		ke = min( total, kb + chunk );
	}

	float m[HPW], l[HPW];
	float2 acc[HPW][8];
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		m[j] = -1e30f;
		l[j] = 0.0f;
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) acc[j][i] = make_float2( 0.0f, 0.0f );
	}
	half2 hq[HPW][8];
	bool q_loaded = false;
	for ( int k0 = kb; k0 < ke; k0 += ATT_TILE ) {
		__syncthreads();
		const int nk = min( ATT_TILE, ke - k0 );
		for ( int i = tid; i < nk * ( HD / 8 ); i += ATT_THREADS ) {   // 8 dims a thread
			const int k = i / ( HD / 8 ), c = i % ( HD / 8 );
			const int e = k0 + k;
			reinterpret_cast<uint4*>( ks + k * ( HD / 2 ) )[c] = e < n_win ? win_dims8( wring + static_cast<size_t>( ( w0 + e ) % DSV4::RING ) * DSV4::WIN_ROW, c )
				: comp_dims8( cbase + comp_pool.row( cslot, srow[e - n_win] ) * DSV4::COMP_ROW, c );
		}
		__syncthreads();
		if ( !q_loaded ) {   // the warp's heads' query dims in registers once q is in shared memory
			#pragma unroll
			for ( int j = 0; j < HPW; ++j )
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) hq[j][i] = qs[( warp * HPW + j ) * ( HD / 2 ) + lane + 32 * i];
			q_loaded = true;
		}
		// keys in pairs: both dot products and their warp sums in flight together, then the online-softmax steps of the two in key order
		for ( int k = 0; k < nk; k += 2 ) {
			const bool two = k + 1 < nk;
			float2 kv0[8], kv1[8];
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) {
				kv0[i] = __half22float2( ks[k * ( HD / 2 ) + lane + 32 * i] );
				kv1[i] = two ? __half22float2( ks[( k + 1 ) * ( HD / 2 ) + lane + 32 * i] ) : make_float2( 0.0f, 0.0f );
			}
			#pragma unroll
			for ( int j = 0; j < HPW; ++j ) {
				float d0 = 0.0f, d1 = 0.0f;
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					const float2 qv = __half22float2( hq[j][i] );
					d0 = fmaf( qv.x, kv0[i].x, fmaf( qv.y, kv0[i].y, d0 ) );
					d1 = fmaf( qv.x, kv1[i].x, fmaf( qv.y, kv1[i].y, d1 ) );
				}
				d0 = engine::math::warp_sum( d0 ) * scale;
				d1 = engine::math::warp_sum( d1 ) * scale;
				{
					const float mn = fmaxf( m[j], d0 );
					const float corr = expf( m[j] - mn ), p = expf( d0 - mn );
					l[j] = l[j] * corr + p;
					#pragma unroll
					for ( int i = 0; i < 8; ++i ) {
						acc[j][i].x = acc[j][i].x * corr + p * kv0[i].x;
						acc[j][i].y = acc[j][i].y * corr + p * kv0[i].y;
					}
					m[j] = mn;
				}
				if ( two ) {
					const float mn = fmaxf( m[j], d1 );
					const float corr = expf( m[j] - mn ), p = expf( d1 - mn );
					l[j] = l[j] * corr + p;
					#pragma unroll
					for ( int i = 0; i < 8; ++i ) {
						acc[j][i].x = acc[j][i].x * corr + p * kv1[i].x;
						acc[j][i].y = acc[j][i].y * corr + p * kv1[i].y;
					}
					m[j] = mn;
				}
			}
		}
	}
	if ( ws != nullptr ) {
		#pragma unroll
		for ( int j = 0; j < HPW; ++j ) {
			const int h = warp * HPW + j;
			float* p = ws + ( ( static_cast<size_t>( r ) * nsplit + blockIdx.y ) * nh + h ) * ( HD + 2 );
			float2* pa = reinterpret_cast<float2*>( p + 2 );
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) pa[lane + 32 * i] = acc[j][i];
			if ( lane == 0 ) { p[0] = m[j]; p[1] = l[j]; }
		}
		return;
	}
	const int G = DSV4::GROUP_HEADS;
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		const int h = warp * HPW + j;
		const float mn = fmaxf( m[j], sink[h] );
		const float corr = expf( m[j] - mn );
		const float den = l[j] * corr + expf( sink[h] - mn );
		const float f = corr / den;
		float2 v[8];
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) v[i] = make_float2( acc[j][i].x * f, acc[j][i].y * f );
		// the output in the activation dtype, then the inverse rotation, then the E4M3 grid
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) v[i] = __half22float2( __floats2half2_rn( v[i].x, v[i].y ) );
		rot( v[7].x, v[7].y, cs_row[lane], true );
		half* dst = o + ( static_cast<size_t>( h / G ) * rows_n + r ) * ( G * HD ) + static_cast<size_t>( h % G ) * HD;
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) {
			const float amax = group_max<16>( fmaxf( fabsf( v[i].x ), fabsf( v[i].y ) ) );
			const float s = e4m3_scale_pow2( amax );
			reinterpret_cast<half2*>( dst )[lane + 32 * i] = __floats2half2_rn( q_e4m3( v[i].x, s ), q_e4m3( v[i].y, s ) );
		}
	}
}

// Merges the split-KV partials of one head of a row (grid rows x heads, 8 warps) and writes its output: every warp takes the row's maximum and
// denominator over the splits (lane = split), the warps sum the weighted partials of every eighth split (lane layout as attend_kernel), and
// warp i adds the eight sums of dims i in warp order and applies the rotary and FP8 epilogue to them
__global__ __launch_bounds__( ATT_THREADS )
void att_combine_kernel( const float* __restrict__ ws, int nsplit, const float* __restrict__ sink, const float2* __restrict__ rope, half* __restrict__ o, int nh,
	int rows_n, const pod::BatchRows* __restrict__ rows, int row0 ) {
	// row r of the batch, its partials at the group's row blockIdx.x (row0: the group's first row)
	const int r = row0 + blockIdx.x, h = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
	__shared__ float2 part[ATT_THREADS / 32][HD / 2];
	const size_t sstride = static_cast<size_t>( nh ) * ( HD + 2 );   // one split to the next
	const float* base = ws + ( static_cast<size_t>( blockIdx.x ) * nsplit * nh + h ) * ( HD + 2 );
	// every global read the epilogue needs up front: the splits' (m, l) and warp 7's rotary pairs
	const float2 ml = lane < nsplit ? *reinterpret_cast<const float2*>( base + lane * sstride ) : make_float2( -INFINITY, 0.0f );
	const float2 cs = warp == 7 ? RopeRow{ rope, rows->pos[r] }[lane] : make_float2( 0.0f, 0.0f );
	const float m_l = ml.x;
	float m = m_l;
	#pragma unroll
	for ( int off = 16; off > 0; off >>= 1 ) m = fmaxf( m, __shfl_xor_sync( 0xffffffff, m, off ) );
	const float M = fmaxf( m, sink[h] );
	const float w_l = lane < nsplit ? expf( m_l - M ) : 0.0f;
	float2 v[8];
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) v[i] = make_float2( 0.0f, 0.0f );
	for ( int sp = warp; sp < nsplit; sp += ATT_THREADS / 32 ) {
		const float w = __shfl_sync( 0xffffffff, w_l, sp );
		const float2* pa = reinterpret_cast<const float2*>( base + sp * sstride + 2 );
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) {
			const float2 a = pa[lane + 32 * i];
			v[i].x += a.x * w;
			v[i].y += a.y * w;
		}
	}
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) part[warp][lane + 32 * i] = v[i];
	__syncthreads();
	// the epilogue, warp i the dims of i (the eight sums in warp order, the rotary pairs in i = 7, the E4M3 grid per 32 dims): every warp
	// takes the same denominator
	float den = lane < nsplit ? ml.y * w_l : 0.0f;
	#pragma unroll
	for ( int off = 16; off > 0; off >>= 1 ) den += __shfl_xor_sync( 0xffffffff, den, off );
	den += expf( sink[h] - M );
	const float f = 1.0f / den;
	const int i = warp;
	float2 t = part[0][lane + 32 * i];
	#pragma unroll
	for ( int w = 1; w < ATT_THREADS / 32; ++w ) { t.x += part[w][lane + 32 * i].x; t.y += part[w][lane + 32 * i].y; }
	float2 vi = __half22float2( __floats2half2_rn( t.x * f, t.y * f ) );
	if ( i == 7 ) rot( vi.x, vi.y, cs, true );
	const int G = DSV4::GROUP_HEADS;
	half* dst = o + ( static_cast<size_t>( h / G ) * rows_n + r ) * ( G * HD ) + static_cast<size_t>( h % G ) * HD;
	const float amax = group_max<16>( fmaxf( fabsf( vi.x ), fabsf( vi.y ) ) );
	const float sc = e4m3_scale_pow2( amax );
	reinterpret_cast<half2*>( dst )[lane + 32 * i] = __floats2half2_rn( q_e4m3( vi.x, sc ), q_e4m3( vi.y, sc ) );
}

// Split-KV attention on the tensor cores (mma.m8n8k4), the partials of attend_kernel for att_combine_kernel: a block takes one row, 16 of its
// heads as the queries and its split's share of the row's keys in tiles of 32 (the window, then the selected compressed entries, or for a
// drafter block its own keys). The tile layout follows latent_sparse_tc_kernel (mla_latent.cu): a tile's keys sit in registers, stored as
// K for the scores (each warp 16 x 16 over 128 of the dims), then as V^T for the output (each warp 64 dims); the softmax takes 16 lanes a
// head. The split's entry indices are staged in shared memory first and the next tile is fetched while this one is scored, so a tile waits
// on no global load
constexpr int TC_BK = 32, TC_KS = HD + 4, TC_VS = TC_BK + 4, TC_SS = TC_BK + 4;
constexpr int TC_OFF_Q = HD * TC_VS * 2;   // V^T is the larger use of the K / V buffer
constexpr int TC_OFF_S = TC_OFF_Q + 16 * TC_KS * 2;
constexpr int TC_OFF_P = TC_OFF_S + 4 * 16 * TC_SS * 4;
constexpr int TC_OFF_A = TC_OFF_P + 16 * TC_VS * 2;
constexpr int TC_OFF_I = TC_OFF_A + 16 * 12;
constexpr int TC_SMEM = TC_OFF_I + ( DSV4::WINDOW + DSV4::TOPK ) * 4;
static_assert( TC_BK * TC_KS * 2 <= TC_OFF_Q && 16 * TC_KS * 4 <= TC_OFF_Q, "K tile and output fit the K / V buffer" );

template <bool DSPARK>
__global__ __launch_bounds__( 256 )
void attend_tc_kernel( const half* __restrict__ q, const uint8_t* __restrict__ ring, const uint8_t* __restrict__ comp_kv, const int* __restrict__ sel,
	const int* __restrict__ nsel, const float2* __restrict__ rope, int nh, int layer, const pod::BatchRows* __restrict__ rows, size_t ring_slot_stride,
	DSPool comp_pool, float* __restrict__ ws, int win_floor, int dslot, int dw0, int dt, int rows_n, int row0 ) {
	extern __shared__ __align__( 16 ) unsigned char tc_smem[];
	half* sB = reinterpret_cast<half*>( tc_smem );
	half* sQ = reinterpret_cast<half*>( tc_smem + TC_OFF_Q );
	float* sS = reinterpret_cast<float*>( tc_smem + TC_OFF_S );
	half* sP = reinterpret_cast<half*>( tc_smem + TC_OFF_P );
	float* sA = reinterpret_cast<float*>( tc_smem + TC_OFF_A );
	float* sM = sA + 16;
	float* sL = sM + 16;
	int* sI = reinterpret_cast<int*>( tc_smem + TC_OFF_I );
	float* sO = reinterpret_cast<float*>( tc_smem );

	// row r of the batch (a group of a prefill chunk's rows from row0), its partials at the group's row blockIdx.x
	const int r = row0 + blockIdx.x, h0 = blockIdx.z * 16, nsplit = gridDim.y;
	const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
	const int t = lane & 3, hi = lane >> 4, e = t + 4 * hi, qp = ( lane >> 2 ) & 3;
	const int pos = rows->pos[r];
	const RopeRow cs_row{ rope, pos };

	// the row's keys: the window [w0, pos] (a drafter block: [dw0, dt] of slot dslot), then the selected entries (the block's own keys)
	const uint8_t* wring = ring + static_cast<size_t>( DSPARK ? dslot : rows->slot[r] ) * ring_slot_stride + static_cast<size_t>( layer ) * DSV4::RING * DSV4::WIN_ROW;
	const int w0 = DSPARK ? dw0 : max( max( 0, win_floor ), pos - DSV4::WINDOW + 1 );
	const int n_win = ( DSPARK ? dt : pos ) - w0 + 1;
	// the block's own keys (DSPARK) are window rows too
	const uint8_t* cbase = comp_kv;
	const int cslot = rows->slot[r];
	const int total = n_win + ( DSPARK ? rows_n : comp_kv ? nsel[r] : 0 );
	const int ntiles = ( total + TC_BK - 1 ) / TC_BK;
	const int kb0 = ( blockIdx.y * ntiles / nsplit ) * TC_BK;
	const int kb1 = min( total, ( ( blockIdx.y + 1 ) * ntiles / nsplit ) * TC_BK );
	for ( int j = max( kb0, n_win ) + tid; j < kb1; j += 256 ) {
		const int c = j - n_win;
		sI[j - kb0] = DSPARK ? rows->pos[c] % DSV4::RING : sel[static_cast<size_t>( r ) * DSV4::TOPK + c];
	}

	// q, roped (as attend_kernel: the rotary pairs through FP32, back to half)
	for ( int u = tid; u < 16 * ( HD / 8 ); u += 256 ) {
		const int qq = u >> 6, c = u & 63;
		uint4 raw = *reinterpret_cast<const uint4*>( q + ( static_cast<size_t>( r ) * nh + h0 + qq ) * HD + c * 8 );
		if ( c * 8 >= ROPE0 ) {
			half2* h2 = reinterpret_cast<half2*>( &raw );
			#pragma unroll
			for ( int i = 0; i < 4; ++i ) {
				float2 v = __half22float2( h2[i] );
				rot( v.x, v.y, cs_row[c * 4 + i - ROPE0 / 2], false );
				h2[i] = __floats2half2_rn( v.x, v.y );
			}
		}
		uint2* dst = reinterpret_cast<uint2*>( sQ + qq * TC_KS + c * 8 );
		dst[0] = make_uint2( raw.x, raw.y );
		dst[1] = make_uint2( raw.z, raw.w );
	}

	const int s_kg = warp & 1, dq = warp >> 1;
	const half* s_arow = sQ + ( 8 * ( qp >> 1 ) + e ) * TC_KS + dq * 128;
	const half* s_brow = sB + ( s_kg * 16 + 8 * ( qp & 1 ) + e ) * TC_KS + dq * 128;
	const half* v_row0 = sB + ( 64 * warp + qp + 4 * e ) * TC_VS;
	const half* p_row = sP + e * TC_VS;
	const float scale = rsqrtf( static_cast<float>( HD ) );

	// softmax role: 16 lanes a head, 2 keys each
	const int hrow = tid >> 4, sub = tid & 15;
	float m_run = -1e30f, l_run = 0.0f;
	float acc[2][2][8];
	#pragma unroll
	for ( int jj = 0; jj < 2; ++jj ) {
		#pragma unroll
		for ( int i = 0; i < 2; ++i ) {
			#pragma unroll
			for ( int c = 0; c < 8; ++c ) acc[jj][i][c] = 0.0f;
		}
	}

	// a tile's codes are fetched a tile ahead (raw: window rows .x .y the E4M3 bytes, .z the exponent, .w 1; compressed entries .x the E2M1 pairs,
	// .y the scale, .w 2; past the split's keys .w 0) and decoded when the tile is stored
	const int st_p = lane & 15, st_cl = lane >> 4;
	auto fetch = [&]( int kb, uint4 ( &pk )[4][2] ) {
		const uint8_t* kp[2];
		bool win[2];
		#pragma unroll
		for ( int kk = 0; kk < 2; ++kk ) {
			const int j = kb + 2 * st_p + kk;
			win[kk] = DSPARK || j < n_win;
			kp[kk] = j >= kb1 ? nullptr : j < n_win ? wring + static_cast<size_t>( ( w0 + j ) % DSV4::RING ) * DSV4::WIN_ROW
				: ( DSPARK ? cbase + static_cast<size_t>( sI[j - kb0] ) * DSV4::WIN_ROW : cbase + comp_pool.row( cslot, sI[j - kb0] ) * DSV4::COMP_ROW );
		}
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			const int c = 2 * warp + st_cl + 16 * j;
			#pragma unroll
			for ( int kk = 0; kk < 2; ++kk ) {
				if ( kp[kk] == nullptr ) pk[j][kk] = make_uint4( 0, 0, 0, 0 );
				else if ( win[kk] ) {
					const uint2 b = __ldg( reinterpret_cast<const uint2*>( kp[kk] + 8 * c ) );
					pk[j][kk] = make_uint4( b.x, b.y, __ldg( kp[kk] + HD + c / 4 ), 1 );
				}
				else pk[j][kk] = make_uint4( __ldg( reinterpret_cast<const uint32_t*>( kp[kk] + 4 * c ) ), __ldg( kp[kk] + HD / 2 + c / 2 ), 0, 2 );
			}
		}
	};
	// one tile from pk, the next fetched into pn
	auto tile = [&]( int kb, const uint4 ( &pk )[4][2], uint4 ( &pn )[4][2] ) {
		uint4 dk[4][2];
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			const int c = 2 * warp + st_cl + 16 * j;
			#pragma unroll
			for ( int kk = 0; kk < 2; ++kk ) {
				const uint4 raw = pk[j][kk];
				dk[j][kk] = raw.w == 1 ? win_dec( make_uint2( raw.x, raw.y ), raw.z ) : raw.w == 2 ? comp_dec( raw.x, raw.y ) : make_uint4( 0, 0, 0, 0 );
				uint2* kd = reinterpret_cast<uint2*>( sB + ( 2 * st_p + kk ) * TC_KS + c * 8 );
				kd[0] = make_uint2( dk[j][kk].x, dk[j][kk].y );
				kd[1] = make_uint2( dk[j][kk].z, dk[j][kk].w );
			}
		}
		__syncthreads();
		if ( kb + TC_BK < kb1 ) fetch( kb + TC_BK, pn );
		{
			// two accumulation chains over the dims
			float c0[8], c1[8];
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) c0[i] = c1[i] = 0.0f;
			#pragma unroll 8
			for ( int ks = 0; ks < 32; ks += 2 ) {
				const uint2 a0 = *reinterpret_cast<const uint2*>( s_arow + 4 * ks ), a1 = *reinterpret_cast<const uint2*>( s_arow + 4 * ks + 4 );
				const uint2 b0 = *reinterpret_cast<const uint2*>( s_brow + 4 * ks ), b1 = *reinterpret_cast<const uint2*>( s_brow + 4 * ks + 4 );
				mma884( c0, a0.x, a0.y, b0.x, b0.y );
				mma884( c1, a1.x, a1.y, b1.x, b1.y );
			}
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) {
				const int m = ( t & 1 ) + 2 * ( ( i >> 1 ) & 1 ) + 4 * hi;
				const int n = ( i & 1 ) + 2 * ( t >> 1 ) + 4 * ( i >> 2 );
				sS[dq * 16 * TC_SS + ( 8 * ( qp >> 1 ) + m ) * TC_SS + s_kg * 16 + 8 * ( qp & 1 ) + n] = c0[i] + c1[i];
			}
		}
		__syncthreads();
		// V^T over the scored K, beside the softmax
		#pragma unroll
		for ( int j = 0; j < 4; ++j ) {
			const int c = 2 * warp + st_cl + 16 * j;
			const half* v0 = reinterpret_cast<const half*>( &dk[j][0] );
			const half* v1 = reinterpret_cast<const half*>( &dk[j][1] );
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) *reinterpret_cast<half2*>( sB + ( c * 8 + i ) * TC_VS + 2 * st_p ) = __halves2half2( v0[i], v1[i] );
		}
		{
			float sv[2];
			float mx = -1e30f;
			#pragma unroll
			for ( int j = 0; j < 2; ++j ) {
				const int k = sub * 2 + j;
				float sum4 = 0.0f;
				#pragma unroll
				for ( int d4 = 0; d4 < 4; ++d4 ) sum4 += sS[d4 * 16 * TC_SS + hrow * TC_SS + k];
				sv[j] = ( kb + k < kb1 ) ? sum4 * scale : -1e30f;
				mx = fmaxf( mx, sv[j] );
			}
			#pragma unroll
			for ( int mask = 1; mask < 16; mask <<= 1 ) mx = fmaxf( mx, __shfl_xor_sync( 0xffffffff, mx, mask ) );
			const float m_new = fmaxf( m_run, mx );
			const float alpha = __expf( m_run - m_new );
			const float p0 = sv[0] > -1e29f ? __expf( sv[0] - m_new ) : 0.0f;
			const float p1 = sv[1] > -1e29f ? __expf( sv[1] - m_new ) : 0.0f;
			float sum = p0 + p1;
			#pragma unroll
			for ( int mask = 1; mask < 16; mask <<= 1 ) sum += __shfl_xor_sync( 0xffffffff, sum, mask );
			l_run = l_run * alpha + sum;
			m_run = m_new;
			*reinterpret_cast<half2*>( sP + hrow * TC_VS + sub * 2 ) = __floats2half2_rn( p0, p1 );
			if ( sub == 0 ) sA[hrow] = alpha;
		}
		__syncthreads();
		#pragma unroll
		for ( int jj = 0; jj < 2; ++jj ) {
			#pragma unroll
			for ( int i = 0; i < 2; ++i ) {
				#pragma unroll
				for ( int c = 0; c < 8; ++c ) acc[jj][i][c] *= sA[8 * i + ( t & 1 ) + 2 * ( ( c >> 1 ) & 1 ) + 4 * hi];
			}
		}
		#pragma unroll
		for ( int kk = 0; kk < TC_BK / 4; ++kk ) {
			uint2 b[2];
			#pragma unroll
			for ( int jj = 0; jj < 2; ++jj ) b[jj] = *reinterpret_cast<const uint2*>( v_row0 + 32 * jj * TC_VS + 4 * kk );
			#pragma unroll
			for ( int i = 0; i < 2; ++i ) {
				const uint2 a = *reinterpret_cast<const uint2*>( p_row + 8 * i * TC_VS + 4 * kk );
				#pragma unroll
				for ( int jj = 0; jj < 2; ++jj ) mma884( acc[jj][i], a.x, a.y, b[jj].x, b[jj].y );
			}
		}
		__syncthreads();
	};
	uint4 pa[4][2], pb[4][2];
	__syncthreads();   // the entry indices
	if ( kb0 < kb1 ) fetch( kb0, pa );
	for ( int kb = kb0; kb < kb1; kb += 2 * TC_BK ) {
		tile( kb, pa, pb );
		if ( kb + TC_BK < kb1 ) tile( kb + TC_BK, pb, pa );
	}

	// the partial: m, l and the unnormalized output in natural dim order (attend_kernel's layout)
	if ( sub == 0 ) {
		sM[hrow] = m_run;
		sL[hrow] = l_run;
	}
	#pragma unroll
	for ( int jj = 0; jj < 2; ++jj ) {
		#pragma unroll
		for ( int i = 0; i < 2; ++i ) {
			#pragma unroll
			for ( int c = 0; c < 8; ++c ) {
				const int m = ( t & 1 ) + 2 * ( ( c >> 1 ) & 1 ) + 4 * hi;
				const int n = ( c & 1 ) + 2 * ( t >> 1 ) + 4 * ( c >> 2 );
				sO[( 8 * i + m ) * TC_KS + 64 * warp + 32 * jj + qp + 4 * n] = acc[jj][i][c];
			}
		}
	}
	__syncthreads();
	for ( int u = tid; u < 16 * ( HD / 2 ); u += 256 ) {
		const int qq = u >> 8, d2 = u & 255;
		float* p = ws + ( ( static_cast<size_t>( blockIdx.x ) * nsplit + blockIdx.y ) * nh + h0 + qq ) * ( HD + 2 );
		if ( d2 == 0 ) {
			p[0] = sM[qq];
			p[1] = sL[qq];
		}
		reinterpret_cast<float2*>( p + 2 )[d2] = *reinterpret_cast<const float2*>( sO + qq * TC_KS + 2 * d2 );
	}
}


// ---- DSpark drafter -----------------------------------------------------------------------------------------------------------------

// ring[slot][pos % WINDOW][tap][hidden] = scale * mean of the row's four streams
__global__ __launch_bounds__( 256 )
void tap_store_kernel( const float* __restrict__ streams, half* __restrict__ ring, int tap, int taps, int hidden, float scale, int floor_pos,
	const pod::BatchRows* __restrict__ rows, size_t ring_slot_stride ) {
	const int r = blockIdx.x;
	const int pos = rows->pos[r];
	if ( pos < floor_pos ) return;
	half* dst = ring + static_cast<size_t>( rows->slot[r] ) * ring_slot_stride + ( static_cast<size_t>( pos % DSV4::WINDOW ) * taps + tap ) * hidden;
	const float* s = streams + static_cast<size_t>( r ) * 4 * hidden;
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) dst[d] = __float2half_rn( 0.25f * scale * ( s[d] + s[hidden + d] + s[2 * hidden + d] + s[3 * hidden + d] ) );
}

// ring[slot][pos % WINDOW] = src[row] (row_bytes a row, a multiple of 4) for rows at positions >= floor_pos
__global__ __launch_bounds__( 256 )
void row_ring_store_kernel( const uint8_t* __restrict__ src, uint8_t* __restrict__ ring, int row_bytes, int floor_pos, const pod::BatchRows* __restrict__ rows, size_t ring_slot_stride ) {
	const int r = blockIdx.x;
	const int pos = rows->pos[r];
	if ( pos < floor_pos ) return;
	const uint32_t* s = reinterpret_cast<const uint32_t*>( src + static_cast<size_t>( r ) * row_bytes );
	uint32_t* d = reinterpret_cast<uint32_t*>( ring + static_cast<size_t>( rows->slot[r] ) * ring_slot_stride + static_cast<size_t>( pos % DSV4::WINDOW ) * row_bytes );
	for ( int i = threadIdx.x; i < row_bytes / 4; i += blockDim.x ) d[i] = s[i];
}

__global__ __launch_bounds__( 256 )
void tap_gather_kernel( const half* __restrict__ ring, half* __restrict__ out, int slot, int first, int taps_hidden, size_t ring_slot_stride ) {
	const half* src = ring + static_cast<size_t>( slot ) * ring_slot_stride + static_cast<size_t>( ( first + blockIdx.x ) % DSV4::WINDOW ) * taps_hidden;
	half* dst = out + static_cast<size_t>( blockIdx.x ) * taps_hidden;
	for ( int d = threadIdx.x; d < taps_hidden; d += blockDim.x ) dst[d] = src[d];
}

// attend_kernel for a drafter block (see DSV4::dspark_attend): the keys are the ring window [w0, t] followed by the block's own rows_n keys
template <int HPW>
__global__ __launch_bounds__( ATT_THREADS )
void dspark_attend_kernel( const half* __restrict__ q, const uint8_t* __restrict__ ring, const uint8_t* __restrict__ blk, const float* __restrict__ sink, const float2* __restrict__ rope,
	half* __restrict__ o, int nh, int layer, int rows_n, const pod::BatchRows* __restrict__ rows, int slot, int w0, int t, size_t ring_slot_stride ) {
	extern __shared__ half2 att_smem[];
	half2* qs = att_smem;                       // [nh][HD / 2]
	half2* ks = att_smem + nh * ( HD / 2 );     // [ATT_TILE][HD / 2]
	const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const RopeRow cs_row{ rope, rows->pos[r] };
	for ( int i = tid; i < nh * ( HD / 2 ); i += ATT_THREADS ) {
		const int h = i / ( HD / 2 ), c = i % ( HD / 2 );
		float2 v = __half22float2( reinterpret_cast<const half2*>( q + ( static_cast<size_t>( r ) * nh + h ) * HD )[c] );
		if ( c * 2 >= ROPE0 ) rot( v.x, v.y, cs_row[c - ROPE0 / 2], false );
		qs[i] = __floats2half2_rn( v.x, v.y );
	}
	const uint8_t* wring = ring + static_cast<size_t>( slot ) * ring_slot_stride + static_cast<size_t>( layer ) * DSV4::RING * DSV4::WIN_ROW;
	const int n_win = t - w0 + 1;
	const int total = n_win + rows_n;
	const float scale = rsqrtf( static_cast<float>( HD ) );
	float m[HPW], l[HPW];
	float2 acc[HPW][8];
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		m[j] = -1e30f;
		l[j] = 0.0f;
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) acc[j][i] = make_float2( 0.0f, 0.0f );
	}
	for ( int k0 = 0; k0 < total; k0 += ATT_TILE ) {
		__syncthreads();
		const int nk = min( ATT_TILE, total - k0 );
		for ( int i = tid; i < nk * ( HD / 8 ); i += ATT_THREADS ) {
			const int k = i / ( HD / 8 ), c = i % ( HD / 8 );
			const int e = k0 + k;
			const uint8_t* src = e < n_win ? wring + static_cast<size_t>( ( w0 + e ) % DSV4::RING ) * DSV4::WIN_ROW : blk + static_cast<size_t>( rows->pos[e - n_win] % DSV4::RING ) * DSV4::WIN_ROW;
			reinterpret_cast<uint4*>( ks + k * ( HD / 2 ) )[c] = win_dims8( src, c );
		}
		__syncthreads();
		for ( int k = 0; k < nk; ++k ) {
			float2 kv[8];
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) kv[i] = __half22float2( ks[k * ( HD / 2 ) + lane + 32 * i] );
			#pragma unroll
			for ( int j = 0; j < HPW; ++j ) {
				const int h = warp * HPW + j;
				float dot = 0.0f;
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					const float2 qv = __half22float2( qs[h * ( HD / 2 ) + lane + 32 * i] );
					dot = fmaf( qv.x, kv[i].x, fmaf( qv.y, kv[i].y, dot ) );
				}
				dot = engine::math::warp_sum( dot ) * scale;
				const float mn = fmaxf( m[j], dot );
				const float corr = expf( m[j] - mn ), p = expf( dot - mn );
				l[j] = l[j] * corr + p;
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					acc[j][i].x = acc[j][i].x * corr + p * kv[i].x;
					acc[j][i].y = acc[j][i].y * corr + p * kv[i].y;
				}
				m[j] = mn;
			}
		}
	}
	const int G = DSV4::GROUP_HEADS;
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		const int h = warp * HPW + j;
		const float mn = fmaxf( m[j], sink[h] );
		const float corr = expf( m[j] - mn );
		const float den = l[j] * corr + expf( sink[h] - mn );
		const float f = corr / den;
		float2 v[8];
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) v[i] = __half22float2( __floats2half2_rn( acc[j][i].x * f, acc[j][i].y * f ) );
		rot( v[7].x, v[7].y, cs_row[lane], true );
		half* dst = o + ( static_cast<size_t>( h / G ) * rows_n + r ) * ( G * HD ) + static_cast<size_t>( h % G ) * HD;
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) {
			const float amax = group_max<16>( fmaxf( fabsf( v[i].x ), fabsf( v[i].y ) ) );
			const float s = e4m3_scale_pow2( amax );
			reinterpret_cast<half2*>( dst )[lane + 32 * i] = __floats2half2_rn( q_e4m3( v[i].x, s ), q_e4m3( v[i].y, s ) );
		}
	}
}

// DFly2 drafter attention (see DSV4::dfly_attend): the keys are the ring window [w0, t] of a layer of `slot`, the entries of one shared selection of
// the compressed cache, then the block's own keys of rows 0 .. nblk(r) - 1 (nblk = r + 1 when causal, else all rows) with a per-head bias of the
// distance; the output is the latent of the softmax with the per-head sink as a null key, unrotated, [row][head][HD]
template <int HPW>
__global__ __launch_bounds__( ATT_THREADS )
void dfly_attend_kernel( const half* __restrict__ q, const uint8_t* __restrict__ ring, const uint8_t* __restrict__ comp_kv, const int* __restrict__ sel, const int* __restrict__ nsel,
	const uint8_t* __restrict__ blk, const float* __restrict__ bias, const float* __restrict__ sink, const float2* __restrict__ rope, half* __restrict__ o, int nh, int layer,
	int rows_n, const pod::BatchRows* __restrict__ rows, int slot, int w0, int t, size_t ring_slot_stride, DSPool comp_pool, int blk_pos0, int blk_n, float* __restrict__ ws ) {
	extern __shared__ half2 att_smem[];
	half2* qs = att_smem;
	half2* ks = att_smem + nh * ( HD / 2 );
	const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const RopeRow cs_row{ rope, rows->pos[r] };
	for ( int i = tid; i < nh * ( HD / 2 ); i += ATT_THREADS ) {
		const int h = i / ( HD / 2 ), c = i % ( HD / 2 );
		float2 v = __half22float2( reinterpret_cast<const half2*>( q + ( static_cast<size_t>( r ) * nh + h ) * HD )[c] );
		if ( c * 2 >= ROPE0 ) rot( v.x, v.y, cs_row[c - ROPE0 / 2], false );
		qs[i] = __floats2half2_rn( v.x, v.y );
	}
	const uint8_t* wring = ring ? ring + static_cast<size_t>( slot ) * ring_slot_stride + static_cast<size_t>( layer ) * DSV4::RING * DSV4::WIN_ROW : nullptr;
	const uint8_t* cbase = comp_kv;
	const int n_win = wring ? max( 0, t - w0 + 1 ) : 0;
	const int n_cmp = cbase ? nsel[0] : 0;
	const int n_blk = blk ? ( blk_n >= 0 ? blk_n : rows->pos[r] - blk_pos0 + 1 ) : 0;
	const int total = n_win + n_cmp + n_blk;
	const float scale = rsqrtf( static_cast<float>( HD ) );
	// split-KV (ws != null): this block takes keys [kb, ke) of the row and leaves a partial for dfly_combine_kernel
	const int nsplit = gridDim.y;
	int kb = 0, ke = total;
	if ( ws != nullptr ) {
		const int chunk = ( ( total + nsplit - 1 ) / nsplit + ATT_TILE - 1 ) / ATT_TILE * ATT_TILE;
		kb = min( total, static_cast<int>( blockIdx.y ) * chunk );
		ke = min( total, kb + chunk );
	}
	float m[HPW], l[HPW];
	float2 acc[HPW][8];
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		m[j] = -1e30f;
		l[j] = 0.0f;
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) acc[j][i] = make_float2( 0.0f, 0.0f );
	}
	for ( int k0 = kb; k0 < ke; k0 += ATT_TILE ) {
		__syncthreads();
		const int nk = min( ATT_TILE, ke - k0 );
		for ( int i = tid; i < nk * ( HD / 8 ); i += ATT_THREADS ) {
			const int k = i / ( HD / 8 ), c = i % ( HD / 8 );
			const int e = k0 + k;
			uint4 v;
			if ( e < n_win ) v = win_dims8( wring + static_cast<size_t>( ( w0 + e ) % DSV4::RING ) * DSV4::WIN_ROW, c );
			else if ( e < n_win + n_cmp ) v = comp_dims8( cbase + comp_pool.row( slot, sel[e - n_win] ) * DSV4::COMP_ROW, c );
			else v = win_dims8( blk + static_cast<size_t>( ( blk_pos0 + e - n_win - n_cmp ) % DSV4::RING ) * DSV4::WIN_ROW, c );
			reinterpret_cast<uint4*>( ks + k * ( HD / 2 ) )[c] = v;
		}
		__syncthreads();
		for ( int k = 0; k < nk; ++k ) {
			const int e = k0 + k;
			float2 kv[8];
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) kv[i] = __half22float2( ks[k * ( HD / 2 ) + lane + 32 * i] );
			#pragma unroll
			for ( int j = 0; j < HPW; ++j ) {
				const int h = warp * HPW + j;
				float dot = 0.0f;
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					const float2 qv = __half22float2( qs[h * ( HD / 2 ) + lane + 32 * i] );
					dot = fmaf( qv.x, kv[i].x, fmaf( qv.y, kv[i].y, dot ) );
				}
				dot = engine::math::warp_sum( dot ) * scale;
				if ( bias != nullptr && e >= n_win + n_cmp ) dot += bias[h * 16 + ( rows->pos[r] - blk_pos0 - ( e - n_win - n_cmp ) )];
				const float mn = fmaxf( m[j], dot );
				const float corr = expf( m[j] - mn ), p = expf( dot - mn );
				l[j] = l[j] * corr + p;
				#pragma unroll
				for ( int i = 0; i < 8; ++i ) {
					acc[j][i].x = acc[j][i].x * corr + p * kv[i].x;
					acc[j][i].y = acc[j][i].y * corr + p * kv[i].y;
				}
				m[j] = mn;
			}
		}
	}
	if ( ws != nullptr ) {
		#pragma unroll
		for ( int j = 0; j < HPW; ++j ) {
			const int h = warp * HPW + j;
			float* p = ws + ( ( static_cast<size_t>( r ) * nsplit + blockIdx.y ) * nh + h ) * ( HD + 2 );
			float2* pa = reinterpret_cast<float2*>( p + 2 );
			#pragma unroll
			for ( int i = 0; i < 8; ++i ) pa[lane + 32 * i] = acc[j][i];
			if ( lane == 0 ) { p[0] = m[j]; p[1] = l[j]; }
		}
		return;
	}
	#pragma unroll
	for ( int j = 0; j < HPW; ++j ) {
		const int h = warp * HPW + j;
		const float mn = fmaxf( m[j], sink[h] );
		const float corr = expf( m[j] - mn );
		const float f = corr / ( l[j] * corr + expf( sink[h] - mn ) );
		half2* dst = reinterpret_cast<half2*>( o + ( static_cast<size_t>( r ) * nh + h ) * HD );
		#pragma unroll
		for ( int i = 0; i < 8; ++i ) dst[lane + 32 * i] = __floats2half2_rn( acc[j][i].x * f, acc[j][i].y * f );
	}
}

// Merges the split-KV partials of dfly_attend_kernel: one block a (row, head), thread = half2 index of the latent
__global__ __launch_bounds__( 256 )
void dfly_combine_kernel( const float* __restrict__ ws, int nsplit, const float* __restrict__ sink, half* __restrict__ o, int nh ) {
	const int r = blockIdx.x, h = blockIdx.y, d2 = threadIdx.x;
	float M = sink[h];
	for ( int sp = 0; sp < nsplit; ++sp ) M = fmaxf( M, ws[( ( static_cast<size_t>( r ) * nsplit + sp ) * nh + h ) * ( HD + 2 )] );
	float den = expf( sink[h] - M );
	float2 a = make_float2( 0.0f, 0.0f );
	for ( int sp = 0; sp < nsplit; ++sp ) {
		const float* p = ws + ( ( static_cast<size_t>( r ) * nsplit + sp ) * nh + h ) * ( HD + 2 );
		const float w = expf( p[0] - M );
		den += p[1] * w;
		const float2 v = reinterpret_cast<const float2*>( p + 2 )[d2];
		a.x += w * v.x;
		a.y += w * v.y;
	}
	reinterpret_cast<half2*>( o + ( static_cast<size_t>( r ) * nh + h ) * HD )[d2] = __floats2half2_rn( a.x / den, a.y / den );
}

// out = ctx + tanh(gate[row][h] + gate_bias[h][slot0 + row]) * blk (blk null: ctx), inverse rotation at the row's position, the E4M3 grid, group-major
// as attend_kernel writes it. One warp a (row, head)
__global__ __launch_bounds__( 256 )
void dfly_finish_kernel( const half* __restrict__ ctx, const half* __restrict__ blk, const half* __restrict__ gate, const float* __restrict__ gate_bias, const float2* __restrict__ rope,
	half* __restrict__ o, int nh, int rows_n, const pod::BatchRows* __restrict__ rows, int slot0 ) {
	const int w = blockIdx.x * 8 + ( threadIdx.x >> 5 ), lane = threadIdx.x & 31;
	if ( w >= rows_n * nh ) return;
	const int r = w / nh, h = w % nh;
	float g = 0.0f;
	if ( blk != nullptr ) g = tanhf( __half2float( gate[static_cast<size_t>( r ) * nh + h] ) + gate_bias[h * 16 + slot0 + r] );
	const half2* c = reinterpret_cast<const half2*>( ctx + static_cast<size_t>( w ) * HD );
	const half2* b = blk ? reinterpret_cast<const half2*>( blk + static_cast<size_t>( w ) * HD ) : nullptr;
	float2 v[8];
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) {
		float2 x = __half22float2( c[lane + 32 * i] );
		if ( b != nullptr ) {
			const float2 y = __half22float2( b[lane + 32 * i] );
			x.x += g * y.x;
			x.y += g * y.y;
		}
		v[i] = __half22float2( __floats2half2_rn( x.x, x.y ) );
	}
	rot( v[7].x, v[7].y, RopeRow{ rope, rows->pos[r] }[lane], true );
	const int G = DSV4::GROUP_HEADS;
	half* dst = o + ( static_cast<size_t>( h / G ) * rows_n + r ) * ( G * HD ) + static_cast<size_t>( h % G ) * HD;
	#pragma unroll
	for ( int i = 0; i < 8; ++i ) {
		const float amax = group_max<16>( fmaxf( fabsf( v[i].x ), fabsf( v[i].y ) ) );
		const float s = e4m3_scale_pow2( amax );
		reinterpret_cast<half2*>( dst )[lane + 32 * i] = __floats2half2_rn( q_e4m3( v[i].x, s ), q_e4m3( v[i].y, s ) );
	}
}

__global__ void gate_add_kernel( half* __restrict__ out, const half* __restrict__ base, const half* __restrict__ gate, const half* __restrict__ delta, int n ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i < n ) out[i] = __float2half_rn( __half2float( base[i] ) + __half2float( gate[i] ) * __half2float( delta[i] ) );
}

// ---- DFly2 (GLM): selection lists with the block's own positions, the correction's block attention over FP16 latent keys ------------------------------

// out row j: the snapshot's selection (nk >= 0) followed by the block positions pos .. pos + j; a dense snapshot (nk < 0) stays dense (the row's own
// position bounds its range)
__global__ __launch_bounds__( 256 )
void glm_sel_build_kernel( const int* __restrict__ snap_sel, const int* __restrict__ snap_nk, int* __restrict__ out_sel, int* __restrict__ out_nk, int pos, int kpad ) {
	const int j = blockIdx.x;
	const int nk = *snap_nk;
	int* o = out_sel + static_cast<size_t>( j ) * kpad;
	if ( nk < 0 ) {
		if ( threadIdx.x == 0 ) out_nk[j] = -1;
		return;
	}
	for ( int i = threadIdx.x; i < nk; i += blockDim.x ) o[i] = snap_sel[i];
	if ( threadIdx.x <= j ) o[nk + threadIdx.x] = pos + threadIdx.x;
	if ( threadIdx.x == 0 ) out_nk[j] = nk + j + 1;
}

// One block a head: softmax over the n block keys (logit = q . k / 16 + bias[head][dist]) with a per-head sink as a null key, the weighted latent
// into out[head]. q [heads][512], keys [n][512], row s is the query slot (dist = s - key)
__global__ __launch_bounds__( 256 )
void glm_block_attend_kernel( const half* __restrict__ q, const half* __restrict__ keys, int n, int s, const float* __restrict__ bias, const float* __restrict__ sink,
	float scale, half* __restrict__ out ) {
	const int h = blockIdx.x, tid = threadIdx.x;
	__shared__ float red[8];
	__shared__ float logit[16];
	for ( int k = 0; k < n; ++k ) {
		float d = 0.0f;
		for ( int i = tid; i < 512; i += 256 ) d += __half2float( q[h * 512 + i] ) * __half2float( keys[k * 512 + i] );
		d = engine::math::warp_sum( d );
		if ( ( tid & 31 ) == 0 ) red[tid >> 5] = d;
		__syncthreads();
		if ( tid == 0 ) {
			float t = 0.0f;
			for ( int w = 0; w < 8; ++w ) t += red[w];
			logit[k] = t * scale + bias[h * 16 + ( s - k )];
		}
		__syncthreads();
	}
	float mx = sink[h];
	for ( int k = 0; k < n; ++k ) mx = fmaxf( mx, logit[k] );
	float den = expf( sink[h] - mx );
	for ( int k = 0; k < n; ++k ) den += expf( logit[k] - mx );
	for ( int i = tid; i < 512; i += 256 ) {
		float a = 0.0f;
		for ( int k = 0; k < n; ++k ) a += expf( logit[k] - mx ) * __half2float( keys[k * 512 + i] );
		out[h * 512 + i] = __float2half_rn( a / den );
	}
}

// out = ctx + tanh(gate[h] + gate_bias[h][s]) * blk, [heads][512]
__global__ __launch_bounds__( 256 )
void glm_combine_kernel( const half* __restrict__ ctx, const half* __restrict__ blk, const half* __restrict__ gate, const float* __restrict__ gate_bias, int s, half* __restrict__ out ) {
	const int h = blockIdx.x;
	const float g = tanhf( __half2float( gate[h] ) + gate_bias[h * 16 + s] );
	for ( int i = threadIdx.x; i < 512; i += 256 ) out[h * 512 + i] = __float2half_rn( __half2float( ctx[h * 512 + i] ) + g * __half2float( blk[h * 512 + i] ) );
}

__global__ void concat_groups_kernel( const half* __restrict__ in, half* __restrict__ out, int groups, int n, int rows ) {
	const size_t total = static_cast<size_t>( rows ) * groups * n;
	for ( size_t i = blockIdx.x * static_cast<size_t>( blockDim.x ) + threadIdx.x; i < total; i += static_cast<size_t>( gridDim.x ) * blockDim.x ) {
		const int c = static_cast<int>( i % n );
		const size_t rg = i / n;
		const int g = static_cast<int>( rg % groups ), r = static_cast<int>( rg / groups );
		out[i] = in[( static_cast<size_t>( g ) * rows + r ) * n + c];
	}
}

// ---- routing: partial logits over hidden slices (lane = expert, so the [hidden, E] weight reads coalesce), then one block per row selects -----

constexpr int ROUTE_SPLITS = DSV4::ROUTE_SPLITS;   // 16: 192 blocks of short slices for one row (4 left a long dependent loop on 48)

// grid (rows, ROUTE_SPLITS, octet groups), 8 x kRouteOctets threads: thread (w, o) sums the eight experts of octet o (one 16-byte load of a w_t
// row) over the w-th eighth of the block's hidden slice, each expert in the order of one thread per expert, and the eighths are summed in order
constexpr int kRouteOctets = 4;
__global__ __launch_bounds__( 8 * kRouteOctets )
void route_partial_kernel( const half* __restrict__ x, const half* __restrict__ w_t, float* __restrict__ part, int hidden, int experts ) {
	const int r = blockIdx.x, z = blockIdx.y, ol = threadIdx.x % kRouteOctets, w = threadIdx.x / kRouteOctets, o = blockIdx.z * kRouteOctets + ol;
	const int slice = hidden / ROUTE_SPLITS, per_warp = slice / 8;
	const int d0 = z * slice + w * per_warp;
	const half* xr = x + static_cast<size_t>( r ) * hidden;
	float acc[8] = {};
	if ( o < experts / 8 ) {
		#pragma unroll 
		for ( int d = d0; d < d0 + per_warp; ++d ) {
			const float xv = __half2float( xr[d] );
			const uint4 wv = *reinterpret_cast<const uint4*>( w_t + static_cast<size_t>( d ) * experts + 8 * o );
			const half* wh = reinterpret_cast<const half*>( &wv );
			#pragma unroll
			for ( int j = 0; j < 8; ++j ) acc[j] = fmaf( xv, __half2float( wh[j] ), acc[j] );
		}
	}
	__shared__ float red[8][8 * kRouteOctets];   // [eighth][expert j of octet ol at j * kRouteOctets + ol]
	#pragma unroll
	for ( int j = 0; j < 8; ++j ) red[w][j * kRouteOctets + ol] = acc[j];
	__syncthreads();
	const int el = threadIdx.x, e = blockIdx.z * 8 * kRouteOctets + el;
	if ( e < experts ) {
		float v = 0.0f;
		#pragma unroll
		for ( int k = 0; k < 8; ++k ) v += red[k][( el % 8 ) * kRouteOctets + el / 8];
		part[( static_cast<size_t>( r ) * ROUTE_SPLITS + z ) * experts + e] = v;
	}
}

// One block per row, a thread per expert (whole warps): the scores, then the top_k by rank without sequential rounds (moe.cu's
// router_select_kernel): every warp ranks its 32 biased scores against each other (larger, or equal with the lower index, ranks first) and
// its top_k go to a packed candidate list (lanes past the experts as -inf), and the candidates are ranked against each other; the weights
// are the chosen experts' unbiased scores over their sum (summed in rank order). Option keep: an expert outside the row's slot's set ranks
// below every allowed one (its biased score -inf; the weights use the chosen experts' scores, so they are as without the set), and a prompt
// row (its slot not yet selected) counts its choices; both by engine id
__global__ __launch_bounds__( 512 )
void route_select_kernel( const float* __restrict__ part, const float* __restrict__ bias, const float* __restrict__ bias_vl, const uint8_t* __restrict__ img_flags, const int* __restrict__ perm, int* __restrict__ idx_out, half* __restrict__ w_out,
	int experts, int top_k, float scale, int splits, const uint32_t* __restrict__ keep_mask, const pod::BatchRows* __restrict__ rows_desc, int keep_stride,
	uint32_t* __restrict__ keep_counts, const int* __restrict__ keep_active, int counts_stride ) {
	__shared__ float s_raw[512];
	__shared__ float c_val[16 * 16];
	__shared__ int c_idx[16 * 16];
	__shared__ int chosen[16];
	const int r = blockIdx.x, e = threadIdx.x, lane = e & 31, warp = e >> 5;
	const int kslot = keep_mask != nullptr || keep_counts != nullptr ? rows_desc->slot[r] : 0;
	float s = 0.0f, b = -FLT_MAX;
	if ( e < experts ) {
		float acc = 0.0f;
		for ( int k = 0; k < splits; ++k ) acc += part[( static_cast<size_t>( r ) * splits + k ) * experts + e];
		const float sp = acc > 20.0f ? acc : log1pf( expf( acc ) );
		s = sqrtf( sp );
		b = s + ( ( img_flags != nullptr && bias_vl != nullptr && img_flags[r] ) ? bias_vl[e] : bias[e] );
		b = b != b ? -FLT_MAX : b;
		if ( keep_mask != nullptr ) {
			const int id = perm ? perm[e] : e;
			if ( !( ( keep_mask[static_cast<size_t>( kslot ) * keep_stride + ( id >> 5 )] >> ( id & 31 ) ) & 1u ) ) b = -INFINITY;
		}
	}
	s_raw[e] = s;
	{
		int rank = 0;
		#pragma unroll
		for ( int jj = 0; jj < 32; ++jj ) {
			const float u = __shfl_sync( 0xffffffff, b, jj );
			rank += ( u > b ) || ( u == b && jj < lane );
		}
		if ( rank < top_k ) {
			c_val[warp * top_k + rank] = e < experts ? b : -INFINITY;
			c_idx[warp * top_k + rank] = e < experts ? e : 0x7fffffff;
		}
	}
	__syncthreads();
	// candidate e / P against a P-th of the list on each of P consecutive lanes (P = 4, or 2 above top 8, so that P x candidates fit the block),
	// the counts summed over shuffles
	const int cands = static_cast<int>( blockDim.x / 32 ) * top_k, P = top_k > 8 ? 2 : 4, ci = e / P, pq = e % P, span = ( cands + P - 1 ) / P;
	if ( e < ( cands + 31 ) / 32 * 32 * P ) {   // whole warps, so the shuffles see every lane of a group
		const bool own = ci < cands;
		const float v = own ? c_val[ci] : -INFINITY;
		const int vi = own ? c_idx[ci] : 0x7fffffff;
		int rank = 0;
		const int c0 = pq * span, c1 = min( cands, c0 + span );
		#pragma unroll 6
		for ( int c = c0; c < c1; ++c ) rank += ( c_val[c] > v ) || ( c_val[c] == v && c_idx[c] < vi );
		rank += __shfl_xor_sync( 0xffffffff, rank, 1 );
		if ( P == 4 ) rank += __shfl_xor_sync( 0xffffffff, rank, 2 );
		if ( own && pq == 0 && rank < top_k && vi != 0x7fffffff ) chosen[rank] = vi;
	}
	__syncthreads();
	if ( warp != 0 ) return;
	const int ck = lane < top_k ? chosen[lane] : 0;
	const float sk = lane < top_k ? s_raw[ck] : 0.0f;
	float sum = 0.0f;
	for ( int k = 0; k < top_k; ++k ) sum += __shfl_sync( 0xffffffff, sk, k );
	if ( lane < top_k ) {
		const int id = perm ? perm[ck] : ck;
		idx_out[r * top_k + lane] = id;
		w_out[r * top_k + lane] = __float2half_rn( sk / ( sum + 1e-20f ) * scale );
		if ( keep_counts != nullptr && keep_active[kslot] == 0 ) atomicAdd( keep_counts + static_cast<size_t>( kslot ) * counts_stride + id, 1u );
	}
}

// ---- hyper-connections ------------------------------------------------------------------------------------------------------------------

// Element d is thread d % 256's, accumulated in ascending order; up to kHcnPer elements a thread all its loads are issued before any is used
// (the collapsed values stay in registers), wider rows go through shared memory: the same bits either way
constexpr int kHcnPer = 24;
__global__ __launch_bounds__( 256 )
void hc_collapse_norm_kernel( const float* __restrict__ streams, const float* __restrict__ pre, const half* __restrict__ norm_w, half* __restrict__ out,
	float* __restrict__ post, float post_scale, int hidden, float eps ) {
	extern __shared__ float hcn_smem[];
	const int r = blockIdx.x;
	const float p0 = pre[r * 4 + 0], p1 = pre[r * 4 + 1], p2 = pre[r * 4 + 2], p3 = pre[r * 4 + 3];
	const float* s = streams + static_cast<size_t>( r ) * 4 * hidden;
	float ss = 0.0f;
	if ( ( hidden + 255 ) / 256 <= kHcnPer ) {
		float c[kHcnPer], wv[kHcnPer];
		#pragma unroll
		for ( int k = 0; k < kHcnPer; ++k ) {
			const int d = threadIdx.x + 256 * k;
			c[k] = d < hidden ? p0 * s[d] + p1 * s[hidden + d] + p2 * s[2 * hidden + d] + p3 * s[3 * hidden + d] : 0.0f;
			wv[k] = d < hidden ? __half2float( norm_w[d] ) : 0.0f;
		}
		#pragma unroll
		for ( int k = 0; k < kHcnPer; ++k ) if ( threadIdx.x + 256 * k < hidden ) ss += c[k] * c[k];
		ss = block_sum<256>( ss );
		const float inv = rsqrtf( ss / hidden + eps );
		#pragma unroll
		for ( int k = 0; k < kHcnPer; ++k ) {
			const int d = threadIdx.x + 256 * k;
			if ( d < hidden ) out[static_cast<size_t>( r ) * hidden + d] = __float2half_rn( c[k] * inv * wv[k] );
		}
	}
	else {
		for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
			const float c = p0 * s[d] + p1 * s[hidden + d] + p2 * s[2 * hidden + d] + p3 * s[3 * hidden + d];
			hcn_smem[d] = c;
			ss += c * c;
		}
		ss = block_sum<256>( ss );
		const float inv = rsqrtf( ss / hidden + eps );
		for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
			out[static_cast<size_t>( r ) * hidden + d] = __float2half_rn( hcn_smem[d] * inv * __half2float( norm_w[d] ) );
		}
	}
	if ( post && threadIdx.x < 4 ) post[r * 4 + threadIdx.x] *= post_scale;
}

__global__ void hc_identity_pre_kernel( float* pre, int rows ) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if ( i < rows * 4 ) pre[i] = ( i % 4 ) == 0 ? 1.0f : 0.0f;
}

// grid (rows, 4 streams), 256 threads
__global__ __launch_bounds__( 256 )
void engram_gate_kernel( float* __restrict__ streams, const half* __restrict__ kv, const float* __restrict__ w, const uint8_t* __restrict__ skip, int hidden, float eps ) {
	const int r = blockIdx.x, h = blockIdx.y;
	if ( skip && skip[r] ) return;   // a row inside an image span: the reference shuts its gate
	float* s = streams + ( static_cast<size_t>( r ) * 4 + h ) * hidden;
	const half* key = kv + static_cast<size_t>( r ) * 5 * hidden + static_cast<size_t>( h ) * hidden;
	const half* val = kv + static_cast<size_t>( r ) * 5 * hidden + static_cast<size_t>( 4 ) * hidden;
	const float* wh = w + static_cast<size_t>( h ) * hidden;
	float s2 = 0.0f, k2 = 0.0f, dot = 0.0f;
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
		const float x = s[d], k = __half2float( key[d] );
		s2 += x * x;
		k2 += k * k;
		dot += x * wh[d] * k;
	}
	s2 = block_sum<256>( s2 );
	k2 = block_sum<256>( k2 );
	dot = block_sum<256>( dot );
	const float g_in = dot * rsqrtf( s2 / hidden + eps ) * rsqrtf( k2 / hidden + eps ) * rsqrtf( static_cast<float>( hidden ) );
	const float gate = 1.0f / ( 1.0f + expf( -copysignf( sqrtf( fmaxf( fabsf( g_in ), 1e-6f ) ), g_in ) ) );
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) s[d] += gate * __half2float( val[d] );
}

} // namespace

void DSV4::window_store( const half* kv, uint8_t* ring, const float* rope_f, int layer, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, cudaStream_t stream ) {
	window_store_kernel<<<rows, 128, 0, stream>>>( kv, ring, reinterpret_cast<const float2*>( rope_f ), layer, d_rows, ring_slot_stride );
}

void DSV4::compress( const half* ckv, const half* cscore, const half* norm_w, float* cring_kv, float* cring_sc, half* latent_out, uint8_t* comp_kv, const float* rope_f,
	int ratio, int rows, const pod::BatchRows* d_rows, size_t cring_slot_stride, DSPool comp_pool, float eps, cudaStream_t stream ) {
	if ( ratio > 1 ) compress_stage_kernel<<<rows, 128, 0, stream>>>( ckv, cscore, cring_kv, cring_sc, d_rows, cring_slot_stride );
	compress_pool_kernel<<<rows, 128, 0, stream>>>( ckv, cring_kv, cring_sc, norm_w, latent_out, comp_kv, reinterpret_cast<const float2*>( rope_f ), ratio, d_rows, cring_slot_stride, comp_pool, eps );
}

void DSV4::index_key_store( const half* kraw, const half* knorm_w, uint8_t* idx_k, const float* rope_f, int ratio, int rows, const pod::BatchRows* d_rows,
	DSPool idx_pool, float eps, cudaStream_t stream ) {
	index_key_kernel<<<rows, DSV4::IDX_DIM, 0, stream>>>( kraw, knorm_w, idx_k, reinterpret_cast<const float2*>( rope_f ), ratio, d_rows, idx_pool, eps );
}

void DSV4::indexer( const half* q, const half* w, const uint8_t* idx_k, float* scores, uint8_t* cand, int* sel, int* nsel, const float* rope_f, int ratio, int cap,
	int cand_mode, int cand_blocks, int cand_block, int rows, const pod::BatchRows* d_rows, DSPool idx_pool, bool tensor_cores, cudaStream_t stream ) {
	// the tensor-core scorer pairs consecutive rows (two rows of different slots take turns in their block): every row count, so decode, verify
	// and prefill rows sum their scores in one order
	const bool tc = tensor_cores;
	// the selection's histograms, per-pass state and chunk counts (sized for a full block of rows, so the block is taken once)
	const int probs = cand_mode == 1 ? 2 : 1;
	constexpr int SEL_MAX_BLOCKS = 640;   // the grid a selection aims for: its rows' chunks share it
	const size_t hist_ints = static_cast<size_t>( SCORE_ROWS ) * 2 * 4 * 256, state_ints = static_cast<size_t>( SCORE_ROWS ) * 2 * SEL_STATE;
	int* sel_mem = static_cast<int*>( engine::core::scratch( "dsv4.select", ( hist_ints + state_ints + 2 * ( SEL_MAX_BLOCKS + 2 * SCORE_ROWS ) ) * sizeof( int ),
		reinterpret_cast<uintptr_t>( stream ) ) );
	// blocks of SCORE_ROWS rows share the score buffer
	for ( int row0 = 0; row0 < rows; row0 += SCORE_ROWS ) {
		const int nr = rows - row0 < SCORE_ROWS ? rows - row0 : SCORE_ROWS;
		if ( tc ) {
			const int span = nr <= 8 ? IDX_TC_SPAN_ROWS : IDX_TC_SPAN;   // decode and verify rows: more blocks over the keys
			const dim3 grid( ( nr + 1 ) / 2, ( cap + span - 1 ) / span );
			index_score_tc_kernel<<<grid, 256, 0, stream>>>( q, w, idx_k, scores, cand_mode == 2 ? cand : nullptr, cand_block, reinterpret_cast<const float2*>( rope_f ), ratio, cap, row0, nr,
				d_rows, idx_pool, span );
		}
		else {
			const dim3 grid( nr, ( cap + IDX_TILE - 1 ) / IDX_TILE );
			index_score_kernel<<<grid, 256, 0, stream>>>( q, w, idx_k, scores, cand_mode == 2 ? cand : nullptr, cand_block, reinterpret_cast<const float2*>( rope_f ), ratio, cap, row0,
				d_rows, idx_pool );
		}
		// chunks of at least SEL_MIN_CHUNK entries, at most SEL_MAX_BLOCKS blocks over the rows' problems (a row at least one)
		const int blocks = std::max( 1, std::min( ( cap + SEL_MIN_CHUNK - 1 ) / SEL_MIN_CHUNK, SEL_MAX_BLOCKS / ( nr * probs ) ) );
		SelArgs a{ scores, cand, sel, nsel, sel_mem, sel_mem + hist_ints, sel_mem + hist_ints + state_ints, d_rows, ratio, cap, cand_mode, cand_blocks, cand_block, row0, blocks };
		sel_zero_kernel<<<nr * 2, SEL_THREADS, 0, stream>>>( a.hist );   // a kernel: a memset node crashed nsys's graph node trace
		const dim3 grid( blocks, nr, probs );
		for ( int pass = 0; pass < 4; ++pass ) sel_hist_kernel<<<grid, SEL_THREADS, 0, stream>>>( a, pass );
		sel_count_kernel<<<grid, SEL_THREADS, 0, stream>>>( a );
		sel_write_kernel<<<grid, SEL_THREADS, 0, stream>>>( a );
	}
}

namespace {

// attend_tc_kernel: its mma.m8n8k4 form is SM_70's (the SM_80+ expansion is ~80 FFMA an instruction), 16 heads a block
struct AttDevice {
	int major = 0, sms = 0;
};

const AttDevice& att_device() {
	static AttDevice d[ENGINE_NUM_GPUS];
	int dev = 0;
	cudaGetDevice( &dev );
	if ( d[dev].major == 0 ) {
		cudaDeviceGetAttribute( &d[dev].sms, cudaDevAttrMultiProcessorCount, dev );
		cudaFuncSetAttribute( attend_tc_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM );
		cudaFuncSetAttribute( attend_tc_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, TC_SMEM );
		cudaDeviceGetAttribute( &d[dev].major, cudaDevAttrComputeCapabilityMajor, dev );
	}
	return d[dev];
}

bool att_tc_ok( int nh ) { return nh % 16 == 0 && att_device().major == 7; }

// A tile is a block's serial unit (its shared memory bound), so the splits spread a row's tiles evenly over at most a block an SM
int att_splits( int tiles, int rows ) {
	const int cap = std::max( 1, std::min( att_device().sms, DSV4::ATTEND_PARTIALS ) / rows );
	const int per = ( tiles + cap - 1 ) / cap;
	return std::min( 32, ( tiles + per - 1 ) / per );
}

} // namespace

void DSV4::attend( const half* q, const uint8_t* ring, const uint8_t* comp_kv, const int* sel, const int* nsel, const float* sink, const float* rope_f, half* o, int nh,
	int layer, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, DSPool comp_pool, float* ws, cudaStream_t stream, int win_floor ) {
	const float2* rope = reinterpret_cast<const float2*>( rope_f );
	const size_t smem = static_cast<size_t>( nh + ATT_TILE ) * ( HD / 2 ) * sizeof( half2 );
	ENGINE_ASSERT( nh == 8 || nh == 16 || nh == 32, "DSV4::attend: heads per rank must be 8, 16 or 32" );
	if ( ws != nullptr && att_tc_ok( nh ) ) {
		// the rows in groups the partials hold (a prefill chunk's in several, a split each)
		const int tiles = ( DSV4::WINDOW + ( comp_kv ? DSV4::TOPK : 0 ) + TC_BK - 1 ) / TC_BK;
		// exact_rows: decode and verify rows keep a single row's split of the keys, in groups the partials hold, so a row sums its keys in the same
		// order in any block; otherwise (and for larger chunks) the partials are spread over the rows. auto up to 8 rows (8-row blocks +1.4% on the
		// V100s), all up to 16 (joint rounds; 12-16-row blocks +6-7%: every row writes and combines a single row's 20 partials)
		static const int exact_level = engine::runtime::exact_rows_level();
		const bool row_split = exact_level >= 1 && rows <= ( exact_level >= 2 ? 16 : 8 );
		for ( int r0 = 0; r0 < rows; ) {
			const int nsplit_row = att_splits( tiles, 1 );
			const int n = row_split ? std::min( rows - r0, std::max( 1, DSV4::ATTEND_PARTIALS / nsplit_row ) ) : std::min( rows - r0, DSV4::ATTEND_PARTIALS );
			const int nsplit = row_split ? nsplit_row : att_splits( tiles, n );
			ENGINE_ASSERT( n * nsplit <= DSV4::ATTEND_PARTIALS, "DSV4::attend: the partials hold ATTEND_PARTIALS rows x splits" );
			attend_tc_kernel<false><<<dim3( n, nsplit, nh / 16 ), 256, TC_SMEM, stream>>>( q, ring, comp_kv, sel, nsel, rope, nh, layer, d_rows, ring_slot_stride,
				comp_pool, ws, win_floor, 0, 0, 0, rows, r0 );
			att_combine_kernel<<<dim3( n, nh ), ATT_THREADS, 0, stream>>>( ws, nsplit, sink, rope, o, nh, rows, d_rows, r0 );
			r0 += n;
		}
		return;
	}
	// decode batches split the keys over blocks (a single block per row leaves almost every SM idle, and its dependent loads miss the cache
	// once the compressed cache outgrows it); a window-only layer's 128 keys take a tile a block; prefill chunks stay on one block per row
	int nsplit = 1;
	if ( ws != nullptr && comp_kv != nullptr ) nsplit = rows == 1 ? 32 : rows == 2 ? 16 : rows <= 4 ? 8 : rows <= 16 ? 4 : 1;
	else if ( ws != nullptr ) nsplit = rows <= 4 ? DSV4::WINDOW / ATT_TILE : rows <= 16 ? 2 : 1;
	float* wsp = nsplit > 1 ? ws : nullptr;
	const dim3 grid( rows, nsplit );
	if ( nh == 32 ) {
		static bool attr[ENGINE_NUM_GPUS] = {};
		int dev = 0;
		cudaGetDevice( &dev );
		if ( !attr[dev] ) { cudaFuncSetAttribute( attend_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024 ); attr[dev] = true; }
	}
	switch ( nh / 8 ) {
		case 1: attend_kernel<1><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, sink, rope, o, nh, layer, rows, d_rows, ring_slot_stride, comp_pool, wsp, win_floor ); break;
		case 2: attend_kernel<2><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, sink, rope, o, nh, layer, rows, d_rows, ring_slot_stride, comp_pool, wsp, win_floor ); break;
		default: attend_kernel<4><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, sink, rope, o, nh, layer, rows, d_rows, ring_slot_stride, comp_pool, wsp, win_floor ); break;
	}
	ENGINE_ASSERT( nsplit <= 32, "DSV4::attend: the combine reads one split per lane" );
	if ( nsplit > 1 ) att_combine_kernel<<<dim3( rows, nh ), ATT_THREADS, 0, stream>>>( wsp, nsplit, sink, rope, o, nh, rows, d_rows, 0 );
}

void DSV4::tap_store( const float* streams, half* ring, int tap, int taps, int hidden, float scale, int floor_pos, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride,
	cudaStream_t stream ) {
	tap_store_kernel<<<rows, 256, 0, stream>>>( streams, ring, tap, taps, hidden, scale, floor_pos, d_rows, ring_slot_stride );
}

void DSV4::row_ring_store( const void* src, void* ring, int row_bytes, int floor_pos, int rows, const pod::BatchRows* d_rows, size_t ring_slot_stride, cudaStream_t stream ) {
	row_ring_store_kernel<<<rows, 256, 0, stream>>>( static_cast<const uint8_t*>( src ), static_cast<uint8_t*>( ring ), row_bytes, floor_pos, d_rows, ring_slot_stride );
}

void DSV4::tap_gather( const half* ring, half* out, int slot, int first, int n, int taps, int hidden, size_t ring_slot_stride, cudaStream_t stream ) {
	tap_gather_kernel<<<n, 256, 0, stream>>>( ring, out, slot, first, taps * hidden, ring_slot_stride );
}

void DSV4::dspark_attend( const half* q, const uint8_t* ring, const uint8_t* blk, const float* sink, const float* rope_f, half* o, int nh, int layer, int rows, const pod::BatchRows* d_rows,
	int slot, int w0, int t, size_t ring_slot_stride, float* ws, cudaStream_t stream ) {
	const float2* rope = reinterpret_cast<const float2*>( rope_f );
	const size_t smem = static_cast<size_t>( nh + ATT_TILE ) * ( HD / 2 ) * sizeof( half2 );
	ENGINE_ASSERT( nh == 8 || nh == 16 || nh == 32, "DSV4::dspark_attend: heads per rank must be 8, 16 or 32" );
	if ( ws != nullptr && rows <= pod::MAX_BATCH && att_tc_ok( nh ) ) {
		const int nsplit = att_splits( ( t - w0 + 1 + rows + TC_BK - 1 ) / TC_BK, rows );
		attend_tc_kernel<true><<<dim3( rows, nsplit, nh / 16 ), 256, TC_SMEM, stream>>>( q, ring, blk, nullptr, nullptr, rope, nh, layer, d_rows, ring_slot_stride, DSPool{}, ws, 0,
			slot, w0, t, rows, 0 );
		att_combine_kernel<<<dim3( rows, nh ), ATT_THREADS, 0, stream>>>( ws, nsplit, sink, rope, o, nh, rows, d_rows, 0 );
		return;
	}
	if ( nh == 32 ) {
		static bool attr[ENGINE_NUM_GPUS] = {};
		int dev = 0;
		cudaGetDevice( &dev );
		if ( !attr[dev] ) { cudaFuncSetAttribute( dspark_attend_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024 ); attr[dev] = true; }
	}
	switch ( nh / 8 ) {
		case 1: dspark_attend_kernel<1><<<rows, ATT_THREADS, smem, stream>>>( q, ring, blk, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride ); break;
		case 2: dspark_attend_kernel<2><<<rows, ATT_THREADS, smem, stream>>>( q, ring, blk, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride ); break;
		default: dspark_attend_kernel<4><<<rows, ATT_THREADS, smem, stream>>>( q, ring, blk, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride ); break;
	}
}

void DSV4::dfly_attend( const half* q, const uint8_t* ring, const uint8_t* comp_kv, const int* sel, const int* nsel, const uint8_t* blk, const float* bias, const float* sink,
	const float* rope_f, half* o, int nh, int layer, int rows, const pod::BatchRows* d_rows, int slot, int w0, int t, size_t ring_slot_stride, DSPool comp_pool, int blk_pos0, int blk_n,
	float* ws, int nsplit, cudaStream_t stream ) {
	const float2* rope = reinterpret_cast<const float2*>( rope_f );
	const size_t smem = static_cast<size_t>( nh + ATT_TILE ) * ( HD / 2 ) * sizeof( half2 );
	ENGINE_ASSERT( nh == 8 || nh == 16 || nh == 32, "DSV4::dfly_attend: heads per rank must be 8, 16 or 32" );
	if ( nh == 32 ) {
		static bool attr[ENGINE_NUM_GPUS] = {};
		int dev = 0;
		cudaGetDevice( &dev );
		if ( !attr[dev] ) { cudaFuncSetAttribute( dfly_attend_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024 ); attr[dev] = true; }
	}
	const dim3 grid( rows, ws != nullptr ? nsplit : 1 );
	switch ( nh / 8 ) {
		case 1: dfly_attend_kernel<1><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, blk, bias, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride, comp_pool, blk_pos0, blk_n, ws ); break;
		case 2: dfly_attend_kernel<2><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, blk, bias, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride, comp_pool, blk_pos0, blk_n, ws ); break;
		default: dfly_attend_kernel<4><<<grid, ATT_THREADS, smem, stream>>>( q, ring, comp_kv, sel, nsel, blk, bias, sink, rope, o, nh, layer, rows, d_rows, slot, w0, t, ring_slot_stride, comp_pool, blk_pos0, blk_n, ws ); break;
	}
	if ( ws != nullptr ) dfly_combine_kernel<<<dim3( rows, nh ), 256, 0, stream>>>( ws, nsplit, sink, o, nh );
}

void DSV4::dfly_finish( const half* ctx, const half* blk, const half* gate, const float* gate_bias, const float* rope_f, half* o, int nh, int rows, const pod::BatchRows* d_rows, int slot0,
	cudaStream_t stream ) {
	dfly_finish_kernel<<<( rows * nh + 7 ) / 8, 256, 0, stream>>>( ctx, blk, gate, gate_bias, reinterpret_cast<const float2*>( rope_f ), o, nh, rows, d_rows, slot0 );
}

void DFly2::glm_sel_build( const int* snap_sel, const int* snap_nk, int* out_sel, int* out_nk, int pos, int rows, int kpad, cudaStream_t stream ) {
	glm_sel_build_kernel<<<rows, 256, 0, stream>>>( snap_sel, snap_nk, out_sel, out_nk, pos, kpad );
}

void DFly2::glm_block_attend( const half* q, const half* keys, int n, int s, const float* bias, const float* sink, int heads, float scale, half* out, cudaStream_t stream ) {
	glm_block_attend_kernel<<<heads, 256, 0, stream>>>( q, keys, n, s, bias, sink, scale, out );
}

void DFly2::glm_combine( const half* ctx, const half* blk, const half* gate, const float* gate_bias, int s, int heads, half* out, cudaStream_t stream ) {
	glm_combine_kernel<<<heads, 256, 0, stream>>>( ctx, blk, gate, gate_bias, s, out );
}

void DSV4::gate_add( backend::half_t* out, const backend::half_t* base, const backend::half_t* gate, const backend::half_t* delta, int n, cudaStream_t stream ) {
	gate_add_kernel<<<( n + 255 ) / 256, 256, 0, stream>>>( out, base, gate, delta, n );
}

void DSV4::concat_groups( const half* in, half* out, int groups, int n, int rows, cudaStream_t stream ) {
	const size_t total = static_cast<size_t>( rows ) * groups * n;
	concat_groups_kernel<<<static_cast<int>( ( total + 255 ) / 256 > 4096 ? 4096 : ( total + 255 ) / 256 ), 256, 0, stream>>>( in, out, groups, n, rows );
}

void DSV4::route( const half* x, const half* w_t, const float* bias, const float* bias_vl, const uint8_t* img_flags, const int* perm, int* idx_out, half* w_out, float* scratch, int hidden, int experts, int top_k,
	float scale, int rows, cudaStream_t stream, const uint32_t* keep_mask, const pod::BatchRows* d_rows, int keep_stride, uint32_t* keep_counts, const int* keep_active,
	int counts_stride ) {
	ENGINE_ASSERT( experts <= 512 && experts % 8 == 0 && top_k <= 16 && hidden % ( ROUTE_SPLITS * 8 ) == 0,
		"DSV4::route: at most 512 experts (a multiple of 8), top 16, hidden a multiple of 128" );
	ENGINE_ASSERT( ( keep_mask == nullptr && keep_counts == nullptr ) || ( d_rows != nullptr && ( keep_mask == nullptr || keep_stride * 32 >= experts ) &&
		( keep_counts == nullptr || keep_active != nullptr ) ), "DSV4::route: keep_mask / keep_counts need the rows' slots" );
	// Prefill chunks: the logits as one tensor-core GEMM (the weight read once a chunk, not once a row). Its sums run in another order than the
	// decode kernel's, so a prompt row's routing can differ from a decode row's at a near-tie, as on the other models' prefill routers
	int splits = ROUTE_SPLITS;
	if ( rows > pod::MAX_BATCH ) {
		Gemm::nn( x, hidden, w_t, experts, scratch, experts, true, rows, experts, hidden, 0.0f, stream );
		splits = 1;
	}
	else route_partial_kernel<<<dim3( rows, ROUTE_SPLITS, ( experts / 8 + kRouteOctets - 1 ) / kRouteOctets ), 8 * kRouteOctets, 0, stream>>>( x, w_t, scratch, hidden, experts );
	route_select_kernel<<<rows, ( experts + 31 ) / 32 * 32, 0, stream>>>( scratch, bias, bias_vl, img_flags, perm, idx_out, w_out, experts, top_k, scale, splits, keep_mask,
		d_rows, keep_stride, keep_counts, keep_active, counts_stride );
}

void DSV4::hc_collapse_norm( const float* streams, const float* pre, const half* norm_w, half* out, float* post, float post_scale, int hidden, float eps, int rows,
	cudaStream_t stream ) {
	const size_t smem = ( hidden + 255 ) / 256 <= kHcnPer ? 0 : static_cast<size_t>( hidden ) * sizeof( float );
	hc_collapse_norm_kernel<<<rows, 256, smem, stream>>>( streams, pre, norm_w, out, post, post_scale, hidden, eps );
}

void DSV4::hc_identity_pre( float* pre, int rows, cudaStream_t stream ) {
	hc_identity_pre_kernel<<<( rows * 4 + 255 ) / 256, 256, 0, stream>>>( pre, rows );
}

void DSV4::engram_gate( float* streams, const half* kv, const float* w, const uint8_t* skip, int hidden, float eps, int rows, cudaStream_t stream ) {
	engram_gate_kernel<<<dim3( rows, 4 ), 256, 0, stream>>>( streams, kv, w, skip, hidden, eps );
}

// ---------------------------------------------------------------------------------------------------------------------
// FP8 E4M3 weights with E8M0 block scales (the original DeepSeek-V4.1 tensors, kept as they are in device memory)

namespace {

// Two E4M3 bytes of x (picked by the __byte_perm selector 0x4140 / 0x4342) as a half2 holding value * 2^-8: the sign, the 4 exponent bits and the
// 3 mantissa bits of an E4M3 byte placed at a half's sign / low exponent / top mantissa bits read as the same number with the exponent bias 15
// instead of 7 (subnormals included); fp8_block_scale puts the 2^8 back
__device__ __forceinline__ half2 fp8x2_to_half2( uint32_t x, uint32_t sel ) {
	const uint32_t t = __byte_perm( x, 0u, sel );
	const uint32_t h = ( ( t & 0x007f007fu ) << 7 ) | ( ( t & 0x00800080u ) << 8 );
	return *reinterpret_cast<const half2*>( &h );
}

// 2^(e - 127) * 2^8, undoing the half read's 2^-8
__device__ __forceinline__ float fp8_block_scale( uint32_t e ) {
	const uint32_t biased = min( max( e + 8u, 1u ), 254u );
	return __uint_as_float( biased << 23 );
}

template <int MAXM>
__global__ __launch_bounds__( 256 )
void fp8_gemv_kernel( const half* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, half* __restrict__ out, int m0, int m, int n, int k ) {
	const int row = blockIdx.x * 8 + threadIdx.x / 32;
	if ( row >= n ) return;
	const int lane = threadIdx.x % 32;
	const uint8_t* wr = w + static_cast<size_t>( row ) * k;
	const uint8_t* sr = sc + static_cast<size_t>( row / 32 ) * ( k / 32 );
	float acc[MAXM];
	#pragma unroll
	for ( int r = 0; r < MAXM; ++r ) acc[r] = 0.0f;
	for ( int kk = lane * 16; kk < k; kk += 512 ) {
		const uint4 wb = *reinterpret_cast<const uint4*>( wr + kk );
		const float s = fp8_block_scale( sr[kk / 32] );
		float2 wf[8];
		const uint32_t words[4] = { wb.x, wb.y, wb.z, wb.w };
		#pragma unroll
		for ( int q = 0; q < 4; ++q ) {
			wf[2 * q] = __half22float2( fp8x2_to_half2( words[q], 0x4140u ) );
			wf[2 * q + 1] = __half22float2( fp8x2_to_half2( words[q], 0x4342u ) );
		}
		#pragma unroll
		for ( int r = 0; r < MAXM; ++r ) {
			if ( m0 + r >= m ) break;
			const uint4 xa = *reinterpret_cast<const uint4*>( x + static_cast<size_t>( m0 + r ) * k + kk );
			const uint4 xb = *reinterpret_cast<const uint4*>( x + static_cast<size_t>( m0 + r ) * k + kk + 8 );
			const uint32_t xs[8] = { xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w };
			float sum = 0.0f;
			#pragma unroll
			for ( int q = 0; q < 8; ++q ) {
				const float2 xf = __half22float2( *reinterpret_cast<const half2*>( &xs[q] ) );
				sum = fmaf( wf[q].x, xf.x, sum );
				sum = fmaf( wf[q].y, xf.y, sum );
			}
			acc[r] += s * sum;
		}
	}
	#pragma unroll
	for ( int r = 0; r < MAXM; ++r ) {
		float v = acc[r];
		#pragma unroll
		for ( int o = 16; o > 0; o >>= 1 ) v += __shfl_xor_sync( 0xffffffffu, v, o );
		if ( lane == 0 && m0 + r < m ) out[static_cast<size_t>( m0 + r ) * n + row] = __float2half_rn( v );
	}
}

__global__ __launch_bounds__( 256 )
void fp8_dequant_kernel( const uint8_t* __restrict__ w, const uint8_t* __restrict__ sc, half* __restrict__ out, int n, int k ) {
	const size_t i = static_cast<size_t>( blockIdx.x ) * blockDim.x + threadIdx.x;   // 16 elements each
	if ( i * 16 >= static_cast<size_t>( n ) * k ) return;
	const size_t at = i * 16;
	const int row = static_cast<int>( at / k ), col = static_cast<int>( at % k );
	const uint4 wb = *reinterpret_cast<const uint4*>( w + at );
	const float s = fp8_block_scale( sc[static_cast<size_t>( row / 32 ) * ( k / 32 ) + col / 32] );
	const uint32_t words[4] = { wb.x, wb.y, wb.z, wb.w };
	uint32_t o[8];
	#pragma unroll
	for ( int q = 0; q < 4; ++q ) {
		const float2 a = __half22float2( fp8x2_to_half2( words[q], 0x4140u ) );
		const float2 b = __half22float2( fp8x2_to_half2( words[q], 0x4342u ) );
		const half2 ha = __floats2half2_rn( a.x * s, a.y * s ), hb = __floats2half2_rn( b.x * s, b.y * s );
		o[2 * q] = *reinterpret_cast<const uint32_t*>( &ha );
		o[2 * q + 1] = *reinterpret_cast<const uint32_t*>( &hb );
	}
	*reinterpret_cast<uint4*>( out + at ) = make_uint4( o[0], o[1], o[2], o[3] );
	*reinterpret_cast<uint4*>( out + at + 8 ) = make_uint4( o[4], o[5], o[6], o[7] );
}

} // namespace

void DSV4::linear_fp8( const half* x, const uint8_t* w, const uint8_t* scales, half* out, int m, int n, int k, half* scratch, cudaStream_t stream ) {
	ENGINE_ASSERT( k % 32 == 0 && n % 32 == 0, "DSV4::linear_fp8: block-aligned shapes" );
	if ( m <= 16 ) {
		for ( int m0 = 0; m0 < m; m0 += 8 ) fp8_gemv_kernel<8><<<( n + 7 ) / 8, 256, 0, stream>>>( x, w, scales, out, m0, m, n, k );
		return;
	}
	ENGINE_ASSERT( scratch != nullptr, "DSV4::linear_fp8: a scratch for the dequantized weight" );
	const size_t groups = static_cast<size_t>( n ) * k / 16;
	fp8_dequant_kernel<<<( groups + 255 ) / 256, 256, 0, stream>>>( w, scales, scratch, n, k );
	LinearPlainGEMV::forward( scratch, x, out, m, n, k, stream );
}

} // namespace engine::modules
