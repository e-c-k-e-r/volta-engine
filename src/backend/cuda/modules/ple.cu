#include "engine/modules/ple.h"
#include "engine/backend/cuda/activation.cuh"
#include "engine/backend/cuda/reduce.cuh"
#include <cuda_fp16.h>
#include <cmath>

namespace engine::modules {

namespace {

// Sum over the block of up to 3 values at once (blockDim.x <= 1024)
__device__ __forceinline__ void block_sum3( float& a, float& b, float& c ) {
	__shared__ float sh[3][32];
	a = engine::math::warp_sum( a ); b = engine::math::warp_sum( b ); c = engine::math::warp_sum( c );
	const int w = threadIdx.x >> 5;
	__syncthreads();
	if ( ( threadIdx.x & 31 ) == 0 ) { sh[0][w] = a; sh[1][w] = b; sh[2][w] = c; }
	__syncthreads();
	float ta = 0.0f, tb = 0.0f, tc = 0.0f;
	for ( int i = 0; i < ( blockDim.x >> 5 ); ++i ) { ta += sh[0][i]; tb += sh[1][i]; tc += sh[2][i]; }
	a = ta; b = tb; c = tc;
}

// One block per (row, stream)
__global__ void ple_gate_kernel(
	const half* __restrict__ key, const half* __restrict__ value, const float* __restrict__ streams,
	const half* __restrict__ wk, const half* __restrict__ wq, const half* __restrict__ wc,
	float* __restrict__ gated, half* __restrict__ normed, int hidden, int hc, float eps, float gate_scale
) {
	const int r = blockIdx.x, s = blockIdx.y;
	const size_t base = ( static_cast<size_t>( r ) * hc + s ) * hidden;
	const half* k = key + base;
	const float* x = streams + base;
	const half* v = value + static_cast<size_t>( r ) * hidden;
	const half* wks = wk + static_cast<size_t>( s ) * hidden;
	const half* wqs = wq + static_cast<size_t>( s ) * hidden;
	const half* wcs = wc + static_cast<size_t>( s ) * hidden;

	float sk = 0.0f, sq = 0.0f, sv = 0.0f;
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
		const float kv = __half2float( k[d] ), xv = x[d], vv = __half2float( v[d] );
		sk += kv * kv; sq += xv * xv; sv += vv * vv;
	}
	block_sum3( sk, sq, sv );
	const float ik = rsqrtf( sk / hidden + eps ), iq = rsqrtf( sq / hidden + eps );
	float dot = 0.0f, z0 = 0.0f, z1 = 0.0f;
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
		const float kn = __half2float( k[d] ) * ik * ( 1.0f + __half2float( wks[d] ) );
		const float qn = x[d] * iq * ( 1.0f + __half2float( wqs[d] ) );
		dot += kn * qn;
	}
	block_sum3( dot, z0, z1 );
	const float g = dot * gate_scale;
	const float sign = ( g > 0.0f ) ? 1.0f : ( g < 0.0f ? -1.0f : 0.0f );
	const float ss = sign * sqrtf( fmaxf( fabsf( g ), 1e-6f ) );
	const float sg = engine::math::sigmoid( ss );
	// rms of gated = |sg| * rms(value)
	const float ig = rsqrtf( sg * sg * sv / hidden + eps );
	for ( int d = threadIdx.x; d < hidden; d += blockDim.x ) {
		const float gv = sg * __half2float( v[d] );
		gated[base + d] = gv;
		normed[base + d] = __float2half_rn( gv * ig * ( 1.0f + __half2float( wcs[d] ) ) );
	}
}

__global__ void ple_conv_kernel(
	const half* __restrict__ normed, const half* __restrict__ conv_w, const half* __restrict__ ring, const pod::BatchRows* __restrict__ rows,
	const float* __restrict__ gated, float* __restrict__ streams, int channels, int dilation
) {
	const int r = blockIdx.y;
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if ( c >= channels ) return;
	const int slot = rows->slot[r], pos = rows->pos[r];
	float acc = 0.0f;
	#pragma unroll
	for ( int j = 0; j < 4; ++j ) {
		const int k = ( 3 - j ) * dilation;
		const int sp = pos - k;
		float xv = 0.0f;
		if ( sp >= 0 ) {
			const int rr = r - k;
			if ( k == 0 || ( rr >= 0 && rows->slot[rr] == slot && rows->pos[rr] == sp ) ) {
				xv = __half2float( normed[static_cast<size_t>( k == 0 ? r : rr ) * channels + c] );
			}
			else {
				xv = __half2float( ring[( static_cast<size_t>( slot ) * PLE::RING + ( sp % PLE::RING ) ) * channels + c] );
			}
		}
		acc = fmaf( __half2float( conv_w[static_cast<size_t>( c ) * 4 + j] ), xv, acc );
	}
	const float act = engine::math::silu( acc );
	const size_t o = static_cast<size_t>( r ) * channels + c;
	streams[o] += gated[o] + act;
}

// A row whose ring entry a later row of the same slot also takes writes nothing, so the entry holds its last position whatever order the
// blocks run in
__global__ void ple_ring_kernel( const half* __restrict__ normed, half* __restrict__ ring, const pod::BatchRows* __restrict__ rows, int n_rows, int channels ) {
	const int r = blockIdx.y;
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	const int slot = rows->slot[r], e = rows->pos[r] % PLE::RING;
	int later = 0;
	for ( int q = r + 1 + threadIdx.x; q < n_rows; q += blockDim.x ) later |= rows->slot[q] == slot && rows->pos[q] % PLE::RING == e;
	if ( __syncthreads_or( later ) || c >= channels ) return;
	ring[( static_cast<size_t>( rows->slot[r] ) * PLE::RING + ( rows->pos[r] % PLE::RING ) ) * channels + c] = normed[static_cast<size_t>( r ) * channels + c];
}

__global__ void ple_history_kernel( const int* __restrict__ tok, const pod::BatchRows* __restrict__ rows, int n, int* __restrict__ hist, size_t stride ) {
	const int r = blockIdx.x * blockDim.x + threadIdx.x;
	if ( r < n ) hist[static_cast<size_t>( rows->slot[r] ) * stride + rows->pos[r]] = tok[r];
}

__global__ void ple_history_span_kernel( const int* __restrict__ tok, int slot, int pos0, int n, int* __restrict__ hist, size_t stride ) {
	const int r = blockIdx.x * blockDim.x + threadIdx.x;
	if ( r < n ) hist[static_cast<size_t>( slot ) * stride + pos0 + r] = tok[r];
}

// A warp a (row, head): the head's n-gram hashed to its row id (loader::NgramTable::row_ids), then the row's FP8 bytes read from the pinned table, a
// word a lane (one 128-byte line a warp), decoded as NgramTable::decode_row (the byte's value times the table's scale, rounded to fp16). With the
// rows' tokens (tok), a token of the same block comes from tok (the slot's rows are consecutive positions in row order) and the row's own token is
// written to the history; without, every token comes from the history
__global__ void ple_gather_kernel( PLE::GatherTable t, const pod::BatchRows* __restrict__ rows, const int* __restrict__ tok, int* hist, size_t stride, half* __restrict__ out ) {
	const int r = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
	const int slot = rows->slot[r], pos = rows->pos[r];
	int* H = hist + static_cast<size_t>( slot ) * stride;
	auto token = [&]( int s ) {   // the token at pos - s (s <= pos)
		const int j = r - s;
		if ( tok != nullptr && j >= 0 && rows->slot[j] == slot && rows->pos[j] == pos - s ) return tok[j];
		return H[pos - s];
	};
	if ( tok != nullptr && threadIdx.x == 0 ) H[pos] = tok[r];   // for later forwards: this one's rows read their block's tokens from tok
	if ( h >= t.heads ) return;
	// the n-gram of this head: the token at pos and the n - 1 before it, each the eos id from the first eos back (or before position 0) on
	const int n = 2 + h / t.heads_per_ngram;
	long long mixed = static_cast<long long>( token( 0 ) ) * t.mult[0];
	bool cut = false;
	for ( int s = 1; s < n; ++s ) {
		const int tk = !cut && pos - s >= 0 ? token( s ) : t.eos;
		cut = cut || tk == t.eos;
		mixed ^= static_cast<long long>( tk ) * t.mult[s];
	}
	long long rr = mixed % t.sizes[h];
	if ( rr < 0 ) rr += t.sizes[h];
	const long long uid = rr + t.offsets[h];
	const long long shard = uid / t.rows_per_shard, local = uid - shard * t.rows_per_shard;
	const uint32_t* row = reinterpret_cast<const uint32_t*>( t.shards[shard] + local * t.row_dim );
	half2* o = reinterpret_cast<half2*>( out + ( static_cast<size_t>( r ) * t.heads + h ) * t.row_dim );
	for ( int w = lane; w < t.row_dim / 4; w += 32 ) {
		const uint32_t v = row[w];
		o[2 * w] = __halves2half2( __float2half_rn( t.lut[v & 255u] * t.scale ), __float2half_rn( t.lut[( v >> 8 ) & 255u] * t.scale ) );
		o[2 * w + 1] = __halves2half2( __float2half_rn( t.lut[( v >> 16 ) & 255u] * t.scale ), __float2half_rn( t.lut[v >> 24] * t.scale ) );
	}
}

} // namespace

void PLE::history( const int* tokens, const pod::BatchRows* d_rows, int rows, int* hist, size_t stride, backend::stream_t stream ) {
	ple_history_kernel<<<( rows + 255 ) / 256, 256, 0, stream>>>( tokens, d_rows, rows, hist, stride );
}

void PLE::history_span( const int* tokens, int slot, int pos0, int rows, int* hist, size_t stride, backend::stream_t stream ) {
	ple_history_span_kernel<<<( rows + 255 ) / 256, 256, 0, stream>>>( tokens, slot, pos0, rows, hist, stride );
}

void PLE::gather( const GatherTable& t, const pod::BatchRows* d_rows, int rows, const int* tokens, int* hist, size_t stride, backend::half_t* out, backend::stream_t stream ) {
	ple_gather_kernel<<<rows, t.heads * 32, 0, stream>>>( t, d_rows, tokens, hist, stride, reinterpret_cast<half*>( out ) );
}

void PLE::gate_and_norm( const backend::half_t* key, const backend::half_t* value, const float* streams,
	const backend::half_t* nk, const backend::half_t* nq, const backend::half_t* nc, float* gated, backend::half_t* normed,
	int rows, int hidden, int hc, float eps, float gate_scale, backend::stream_t stream ) {
	ple_gate_kernel<<<dim3( rows, hc ), 256, 0, stream>>>( reinterpret_cast<const half*>( key ), reinterpret_cast<const half*>( value ), streams,
		reinterpret_cast<const half*>( nk ), reinterpret_cast<const half*>( nq ), reinterpret_cast<const half*>( nc ), gated, reinterpret_cast<half*>( normed ),
		hidden, hc, eps, gate_scale );
}

void PLE::conv_apply( const backend::half_t* normed, const backend::half_t* conv_w, const backend::half_t* ring, const pod::BatchRows* d_rows,
	const float* gated, float* streams, int rows, int channels, int dilation, backend::stream_t stream ) {
	ple_conv_kernel<<<dim3( ( channels + 255 ) / 256, rows ), 256, 0, stream>>>( reinterpret_cast<const half*>( normed ), reinterpret_cast<const half*>( conv_w ),
		reinterpret_cast<const half*>( ring ), d_rows, gated, streams, channels, dilation );
}

void PLE::ring_update( const backend::half_t* normed, backend::half_t* ring, const pod::BatchRows* d_rows, int rows, int channels, backend::stream_t stream ) {
	ple_ring_kernel<<<dim3( ( channels + 255 ) / 256, rows ), 256, 0, stream>>>( reinterpret_cast<const half*>( normed ), reinterpret_cast<half*>( ring ), d_rows, rows, channels );
}

} // namespace engine::modules
