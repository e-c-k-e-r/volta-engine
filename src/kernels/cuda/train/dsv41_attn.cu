// Training forms of DeepSeek-V4.1-Flash's attention core (engine/train/dsv41_attn.h). The sparse attention runs a block per query row over all of
// its heads, 16 at a time (the gathered keys are read once per row for 16 heads): the scores a warp per key (the 16 head dots reduced by a
// reduce-scatter across the warp), the softmax a warp per head, the output a thread per two dims with 16 head accumulators. The backward walks
// the keys in tiles of 64: a warp per key forms its 16 heads' scores and dO . key (32 dots, one per lane after the reduce-scatter), the
// probabilities from the forward's lse, dS, and the key's gradient sum_h ( scale dS_h q_h + P_h dO_h ) added by atomics; dq accumulates a
// thread per two dims over the tile's dS.
#include "engine/train/dsv41_attn.h"
#include "engine/config.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace engine::train::dsv41 {

namespace {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHG = 16;          // heads a pass
constexpr int kTile = 64;        // keys a backward tile
constexpr size_t kMaxSmem = 98304;

cudaStream_t cu( backend::stream_t s ) { return static_cast<cudaStream_t>( s ); }

unsigned blocks_for( size_t n ) { return static_cast<unsigned>( std::min<size_t>( ( n + 255 ) / 256, 65535u * 8u ) ); }

#define DS_LOOP( i, n ) for ( size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < ( n ); i += (size_t) gridDim.x * blockDim.x )

// N values a lane to one full warp sum a lane: after it lane l holds the sum of value l / ( 32 / N ) (lanes sharing it agree once N < 32 is
// finished by the caller's xor steps). Halves the vector each step: the lane with the step's bit set keeps the upper half.
template <int N>
__device__ __forceinline__ void reduce_scatter( float ( &v )[N], int lane ) {
	int o = 16;
#pragma unroll
	for ( int n = N; n > 1; n >>= 1, o >>= 1 ) {
		const bool up = lane & o;
#pragma unroll
		for ( int i = 0; i < n / 2; ++i ) {
			const float send = up ? v[i] : v[i + n / 2];
			const float keep = up ? v[i + n / 2] : v[i];
			v[i] = keep + __shfl_xor_sync( 0xffffffffu, send, o );
		}
	}
	for ( ; o > 0; o >>= 1 ) v[0] += __shfl_xor_sync( 0xffffffffu, v[0], o );
}

__device__ __forceinline__ float warp_sum( float v ) {
	for ( int o = 16; o > 0; o >>= 1 ) v += __shfl_xor_sync( 0xffffffffu, v, o );
	return v;
}

__device__ __forceinline__ float warp_max( float v ) {
	for ( int o = 16; o > 0; o >>= 1 ) v = fmaxf( v, __shfl_xor_sync( 0xffffffffu, v, o ) );
	return v;
}

// The row's key pointers into smem (null: unused slot)
__device__ __forceinline__ void load_ptrs( const float** ptr, const AttnArgs& a, int r ) {
	const int K = a.n_win + a.n_comp;
	for ( int k = threadIdx.x; k < K; k += kThreads ) {
		const bool w = k < a.n_win;
		const int j = w ? a.idx_win[(size_t) r * a.n_win + k] : a.idx_comp[(size_t) r * a.n_comp + k - a.n_win];
		ptr[k] = j < 0 ? nullptr : ( w ? a.kv : a.comp ) + (size_t) j * a.D;
	}
}

// A chunk's 16 head vectors of row r into smem (heads past hc zero)
__device__ __forceinline__ void load_heads( float* s, const float* src, int r, int heads, int h0, int hc, int D ) {
	for ( int i = threadIdx.x; i < kHG * D; i += kThreads ) {
		const int h = i / D;
		s[i] = h < hc ? src[( (size_t) r * heads + h0 + h ) * D + i % D] : 0.0f;
	}
}

__host__ __device__ __forceinline__ size_t ptr_bytes( int K ) { return static_cast<size_t>( ( K + 1 ) & ~1 ) * sizeof( const float* ); }   // keeps the floats after it 16-aligned

// ---- forward ----

template <int ND>   // D = 64 ND
__global__ void __launch_bounds__( kThreads ) k_attn_fwd( AttnArgs a, float* o, float* lse ) {
	constexpr int D = 64 * ND;
	extern __shared__ float4 smem4[];
	const int K = a.n_win + a.n_comp;
	const float** ptr = reinterpret_cast<const float**>( smem4 );
	float* sq = reinterpret_cast<float*>( reinterpret_cast<char*>( smem4 ) + ptr_bytes( K ) );
	float* ss = sq + kHG * D;   // [K][kHG]: scores, then probabilities
	const int r = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
	load_ptrs( ptr, a, r );
	for ( int h0 = 0; h0 < a.heads; h0 += kHG ) {
		const int hc = min( kHG, a.heads - h0 );
		__syncthreads();
		load_heads( sq, a.q, r, a.heads, h0, hc, D );
		__syncthreads();
		for ( int k = w; k < K; k += kWarps ) {
			const float* kp = ptr[k];
			if ( kp == nullptr ) {
				if ( l < kHG ) ss[k * kHG + l] = -INFINITY;
				continue;
			}
			float2 kd[ND];
#pragma unroll
			for ( int i = 0; i < ND; ++i ) kd[i] = *reinterpret_cast<const float2*>( kp + 64 * i + 2 * l );
			float v[kHG];
#pragma unroll
			for ( int h = 0; h < kHG; ++h ) {
				float s = 0.0f;
#pragma unroll
				for ( int i = 0; i < ND; ++i ) {
					const float2 qq = *reinterpret_cast<const float2*>( sq + h * D + 64 * i + 2 * l );
					s = fmaf( qq.x, kd[i].x, fmaf( qq.y, kd[i].y, s ) );
				}
				v[h] = s;
			}
			reduce_scatter<kHG>( v, l );
			if ( !( l & 1 ) ) ss[k * kHG + ( l >> 1 )] = v[0] * a.scale;
		}
		__syncthreads();
		for ( int h = w; h < hc; h += kWarps ) {
			float m = -INFINITY;
			for ( int k = l; k < K; k += 32 ) m = fmaxf( m, ss[k * kHG + h] );
			const float sk = a.sink[h0 + h];
			m = fmaxf( fmaxf( warp_max( m ), -1e30f ), sk );
			float s = 0.0f;
			for ( int k = l; k < K; k += 32 ) {
				const float e = expf( ss[k * kHG + h] - m );
				ss[k * kHG + h] = e;
				s += e;
			}
			s = warp_sum( s ) + expf( sk - m );
			const float inv = 1.0f / s;
			for ( int k = l; k < K; k += 32 ) ss[k * kHG + h] *= inv;
			if ( l == 0 ) lse[(size_t) r * a.heads + h0 + h] = m + logf( s );
		}
		__syncthreads();
		if ( 2 * t < D ) {
			float2 acc[kHG];
#pragma unroll
			for ( int h = 0; h < kHG; ++h ) acc[h] = make_float2( 0.0f, 0.0f );
			for ( int k = 0; k < K; ++k ) {
				const float* kp = ptr[k];
				if ( kp == nullptr ) continue;
				const float2 kd = *reinterpret_cast<const float2*>( kp + 2 * t );
				const float4* p4 = reinterpret_cast<const float4*>( ss + k * kHG );
#pragma unroll
				for ( int g = 0; g < kHG / 4; ++g ) {
					const float4 p = p4[g];
					acc[4 * g].x = fmaf( p.x, kd.x, acc[4 * g].x );
					acc[4 * g].y = fmaf( p.x, kd.y, acc[4 * g].y );
					acc[4 * g + 1].x = fmaf( p.y, kd.x, acc[4 * g + 1].x );
					acc[4 * g + 1].y = fmaf( p.y, kd.y, acc[4 * g + 1].y );
					acc[4 * g + 2].x = fmaf( p.z, kd.x, acc[4 * g + 2].x );
					acc[4 * g + 2].y = fmaf( p.z, kd.y, acc[4 * g + 2].y );
					acc[4 * g + 3].x = fmaf( p.w, kd.x, acc[4 * g + 3].x );
					acc[4 * g + 3].y = fmaf( p.w, kd.y, acc[4 * g + 3].y );
				}
			}
#pragma unroll
			for ( int h = 0; h < kHG; ++h ) {
				if ( h < hc ) *reinterpret_cast<float2*>( o + ( (size_t) r * a.heads + h0 + h ) * D + 2 * t ) = acc[h];
			}
		}
	}
}

// ---- backward ----

template <int ND>
__global__ void __launch_bounds__( kThreads ) k_attn_bwd( AttnArgs a, const float* o, const float* lse, const float* dout, float* dq, float* dkv,
	float* dcomp, float* dsink ) {
	constexpr int D = 64 * ND;
	extern __shared__ float4 smem4[];
	const int K = a.n_win + a.n_comp;
	const float** ptr = reinterpret_cast<const float**>( smem4 );
	float* sq = reinterpret_cast<float*>( reinterpret_cast<char*>( smem4 ) + ptr_bytes( K ) );
	float* sdo = sq + kHG * D;
	float* sds = sdo + kHG * D;    // [kTile][kHG]
	float* sdi = sds + kTile * kHG;
	float* slse = sdi + kHG;
	const int r = blockIdx.x, t = threadIdx.x, w = t >> 5, l = t & 31;
	load_ptrs( ptr, a, r );
	for ( int h0 = 0; h0 < a.heads; h0 += kHG ) {
		const int hc = min( kHG, a.heads - h0 );
		__syncthreads();
		load_heads( sq, a.q, r, a.heads, h0, hc, D );
		load_heads( sdo, dout, r, a.heads, h0, hc, D );
		__syncthreads();
		// Di = dO_h . o_h; padded heads get lse +inf (P = 0)
		for ( int h = w; h < kHG; h += kWarps ) {
			float s = 0.0f;
			if ( h < hc ) {
				const float* oh = o + ( (size_t) r * a.heads + h0 + h ) * D;
				for ( int d = l; d < D; d += 32 ) s = fmaf( sdo[h * D + d], oh[d], s );
			}
			s = warp_sum( s );
			if ( l == 0 ) {
				const float ls = h < hc ? lse[(size_t) r * a.heads + h0 + h] : INFINITY;
				sdi[h] = s;
				slse[h] = ls;
				if ( dsink != nullptr && h < hc ) atomicAdd( dsink + h0 + h, -expf( a.sink[h0 + h] - ls ) * s );
			}
		}
		__syncthreads();
		float2 acc[kHG];
#pragma unroll
		for ( int h = 0; h < kHG; ++h ) acc[h] = make_float2( 0.0f, 0.0f );
		for ( int k0 = 0; k0 < K; k0 += kTile ) {
			const int kn = min( kTile, K - k0 );
			for ( int kk = w; kk < kn; kk += kWarps ) {
				const int k = k0 + kk;
				const float* kp = ptr[k];
				if ( kp == nullptr ) {
					if ( l < kHG ) sds[kk * kHG + l] = 0.0f;
					continue;
				}
				float2 kd[ND];
#pragma unroll
				for ( int i = 0; i < ND; ++i ) kd[i] = *reinterpret_cast<const float2*>( kp + 64 * i + 2 * l );
				float v[2 * kHG];   // q_h . key, then dO_h . key
#pragma unroll
				for ( int h = 0; h < kHG; ++h ) {
					float s = 0.0f, u = 0.0f;
#pragma unroll
					for ( int i = 0; i < ND; ++i ) {
						const float2 qq = *reinterpret_cast<const float2*>( sq + h * D + 64 * i + 2 * l );
						const float2 dd = *reinterpret_cast<const float2*>( sdo + h * D + 64 * i + 2 * l );
						s = fmaf( qq.x, kd[i].x, fmaf( qq.y, kd[i].y, s ) );
						u = fmaf( dd.x, kd[i].x, fmaf( dd.y, kd[i].y, u ) );
					}
					v[h] = s;
					v[kHG + h] = u;
				}
				reduce_scatter<2 * kHG>( v, l );   // lane h < 16: q_h . key; lane 16 + h: dO_h . key
				const float dp = __shfl_xor_sync( 0xffffffffu, v[0], 16 );
				const int hl = l & ( kHG - 1 );
				float p = 0.0f, ds = 0.0f;
				if ( l < kHG ) {
					p = expf( v[0] * a.scale - slse[hl] );
					ds = p * ( dp - sdi[hl] );
					sds[kk * kHG + l] = ds;
				}
				float2 g[ND];
#pragma unroll
				for ( int i = 0; i < ND; ++i ) g[i] = make_float2( 0.0f, 0.0f );
#pragma unroll
				for ( int h = 0; h < kHG; ++h ) {
					const float ph = __shfl_sync( 0xffffffffu, p, h ), dh = __shfl_sync( 0xffffffffu, ds, h ) * a.scale;
#pragma unroll
					for ( int i = 0; i < ND; ++i ) {
						const float2 qq = *reinterpret_cast<const float2*>( sq + h * D + 64 * i + 2 * l );
						const float2 dd = *reinterpret_cast<const float2*>( sdo + h * D + 64 * i + 2 * l );
						g[i].x = fmaf( dh, qq.x, fmaf( ph, dd.x, g[i].x ) );
						g[i].y = fmaf( dh, qq.y, fmaf( ph, dd.y, g[i].y ) );
					}
				}
				const bool win = k < a.n_win;
				float* gb = win ? dkv : dcomp;
				if ( gb != nullptr ) {
					float* gp = gb + ( kp - ( win ? a.kv : a.comp ) );
#pragma unroll
					for ( int i = 0; i < ND; ++i ) {
						atomicAdd( gp + 64 * i + 2 * l, g[i].x );
						atomicAdd( gp + 64 * i + 2 * l + 1, g[i].y );
					}
				}
			}
			__syncthreads();
			if ( 2 * t < D ) {
				for ( int kk = 0; kk < kn; ++kk ) {
					const float* kp = ptr[k0 + kk];
					if ( kp == nullptr ) continue;
					const float2 kd = *reinterpret_cast<const float2*>( kp + 2 * t );
					const float4* d4 = reinterpret_cast<const float4*>( sds + kk * kHG );
#pragma unroll
					for ( int gi = 0; gi < kHG / 4; ++gi ) {
						const float4 p = d4[gi];
						acc[4 * gi].x = fmaf( p.x, kd.x, acc[4 * gi].x );
						acc[4 * gi].y = fmaf( p.x, kd.y, acc[4 * gi].y );
						acc[4 * gi + 1].x = fmaf( p.y, kd.x, acc[4 * gi + 1].x );
						acc[4 * gi + 1].y = fmaf( p.y, kd.y, acc[4 * gi + 1].y );
						acc[4 * gi + 2].x = fmaf( p.z, kd.x, acc[4 * gi + 2].x );
						acc[4 * gi + 2].y = fmaf( p.z, kd.y, acc[4 * gi + 2].y );
						acc[4 * gi + 3].x = fmaf( p.w, kd.x, acc[4 * gi + 3].x );
						acc[4 * gi + 3].y = fmaf( p.w, kd.y, acc[4 * gi + 3].y );
					}
				}
			}
			__syncthreads();   // sds reused by the next tile
		}
		if ( 2 * t < D ) {
#pragma unroll
			for ( int h = 0; h < kHG; ++h ) {
				if ( h < hc ) {
					*reinterpret_cast<float2*>( dq + ( (size_t) r * a.heads + h0 + h ) * D + 2 * t ) =
						make_float2( acc[h].x * a.scale, acc[h].y * a.scale );
				}
			}
		}
	}
}

// ---- RoPE, maps, pooling ----

__global__ void k_rope( const float* x, float* y, int n, int heads, int D, int R, const int* pos, int pos_mul, const float* table, float sgn ) {
	const int half = D / 2, nope = ( D - R ) / 2;
	DS_LOOP( i, (size_t) n * heads * half ) {
		const int pi = static_cast<int>( i % half );
		const float2 v = reinterpret_cast<const float2*>( x )[i];
		float2 out = v;
		if ( pi >= nope ) {
			const int row = static_cast<int>( i / ( (size_t) heads * half ) );
			const float2 cs = reinterpret_cast<const float2*>( table )[(size_t) pos[row] * pos_mul * ( R / 2 ) + pi - nope];
			const float s = sgn * cs.y;
			out = make_float2( v.x * cs.x - v.y * s, v.x * s + v.y * cs.x );
		}
		reinterpret_cast<float2*>( y )[i] = out;
	}
}

__global__ void k_window_index( const int* pos, int rows, int window, int* idx ) {
	DS_LOOP( i, (size_t) rows * window ) {
		const int r = static_cast<int>( i / window ), w = static_cast<int>( i % window ), p = pos[r];
		const int j = max( p - window + 1, 0 ) + w;
		idx[i] = j > p ? -1 : r - p + j;
	}
}

__global__ void k_globalize( int* idx, int rows, int n, const int* base ) {
	DS_LOOP( i, (size_t) rows * n ) {
		if ( idx[i] >= 0 ) idx[i] += base[i / n];
	}
}

__global__ void k_pool_fwd( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, float* c ) {
	DS_LOOP( i, (size_t) n_comp * D ) {
		const int j = static_cast<int>( i / D ), d = static_cast<int>( i % D );
		const size_t b = (size_t) comp_row[j] * D + d;
		float m = -INFINITY;
		for ( int u = 0; u < ratio; ++u ) m = fmaxf( m, gate[b + (size_t) u * D] );
		float s = 0.0f, acc = 0.0f;
		for ( int u = 0; u < ratio; ++u ) {
			const float e = expf( gate[b + (size_t) u * D] - m );
			s += e;
			acc = fmaf( e, kv[b + (size_t) u * D], acc );
		}
		c[i] = acc / s;
	}
}

// dkv_t += w_t dc, dgate_t += w_t dc ( kv_t - c ) (a row belongs to one group: plain adds)
__global__ void k_pool_bwd( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, const float* dc, float* dkv,
	float* dgate ) {
	DS_LOOP( i, (size_t) n_comp * D ) {
		const int j = static_cast<int>( i / D ), d = static_cast<int>( i % D );
		const size_t b = (size_t) comp_row[j] * D + d;
		float m = -INFINITY;
		for ( int u = 0; u < ratio; ++u ) m = fmaxf( m, gate[b + (size_t) u * D] );
		float s = 0.0f, acc = 0.0f;
		for ( int u = 0; u < ratio; ++u ) {
			const float e = expf( gate[b + (size_t) u * D] - m );
			s += e;
			acc = fmaf( e, kv[b + (size_t) u * D], acc );
		}
		const float inv = 1.0f / s, c = acc * inv, g = dc[i];
		for ( int u = 0; u < ratio; ++u ) {
			const size_t e = b + (size_t) u * D;
			const float wt = expf( gate[e] - m ) * inv;
			if ( dkv != nullptr ) dkv[e] += wt * g;
			if ( dgate != nullptr ) dgate[e] += wt * g * ( kv[e] - c );
		}
	}
}

template <typename F>
void launch_nd( int D, F&& f ) {
	switch ( D / 64 ) {
		case 1: { f( std::integral_constant<int, 1>{} ); } break;
		case 2: { f( std::integral_constant<int, 2>{} ); } break;
		case 3: { f( std::integral_constant<int, 3>{} ); } break;
		case 4: { f( std::integral_constant<int, 4>{} ); } break;
		case 5: { f( std::integral_constant<int, 5>{} ); } break;
		case 6: { f( std::integral_constant<int, 6>{} ); } break;
		case 7: { f( std::integral_constant<int, 7>{} ); } break;
		case 8: { f( std::integral_constant<int, 8>{} ); } break;
		default: break;
	}
}

void check_args( const AttnArgs& a, const char* who ) {
	ENGINE_ASSERT( a.D % 64 == 0 && a.D >= 64 && a.D <= 512, who );
	ENGINE_ASSERT( a.heads > 0 && a.n_win >= 0 && a.n_comp >= 0 && a.n_win + a.n_comp > 0, who );
	ENGINE_ASSERT( a.q && a.kv && a.sink && ( a.n_win == 0 || a.idx_win ) && ( a.n_comp == 0 || ( a.comp && a.idx_comp ) ), who );
}

} // namespace

SeqMap seq_map( const std::vector<int>& lens, int ratio ) {
	SeqMap m;
	int row = 0, entries = 0;
	for ( int len : lens ) {
		const int nc = ratio > 0 ? len / ratio : 0;
		for ( int p = 0; p < len; ++p ) {
			m.pos.push_back( p );
			m.comp_base.push_back( entries );
		}
		for ( int j = 0; j < nc; ++j ) {
			m.comp_row.push_back( row + j * ratio );
			m.comp_pos.push_back( j );
		}
		row += len;
		entries += nc;
	}
	return m;
}

void window_index( const int* pos, int rows, int window, int* idx, backend::stream_t stream ) {
	if ( rows <= 0 || window <= 0 ) return;
	k_window_index<<<blocks_for( (size_t) rows * window ), 256, 0, cu( stream )>>>( pos, rows, window, idx );
}

void comp_index_globalize( int* idx, int rows, int n, const int* base, backend::stream_t stream ) {
	if ( rows <= 0 || n <= 0 ) return;
	k_globalize<<<blocks_for( (size_t) rows * n ), 256, 0, cu( stream )>>>( idx, rows, n, base );
}

std::vector<float> rope_table( int R, int max_pos, float base, int original_len, float factor, float beta_fast, float beta_slow ) {
	const int half = R / 2;
	std::vector<float> freqs( half );
	for ( int i = 0; i < half; ++i ) freqs[i] = 1.0f / std::pow( base, static_cast<float>( 2 * i ) / static_cast<float>( R ) );
	if ( original_len > 0 ) {
		// model.py precompute_freqs_cis: low / high in double (Python math), the ramp and the blend in FP32 (torch)
		auto corr = [&]( double rot ) { return R * std::log( original_len / ( rot * 2.0 * M_PI ) ) / ( 2.0 * std::log( static_cast<double>( base ) ) ); };
		const double low = std::max( std::floor( corr( beta_fast ) ), 0.0 );
		const double high = std::min( std::ceil( corr( beta_slow ) ), static_cast<double>( R - 1 ) );
		const float den = static_cast<float>( std::max( high - low, 1e-3 ) );
		for ( int i = 0; i < half; ++i ) {
			const float ramp = std::min( std::max( ( static_cast<float>( i ) - static_cast<float>( low ) ) / den, 0.0f ), 1.0f );
			const float smooth = 1.0f - ramp;
			freqs[i] = freqs[i] / factor * ( 1.0f - smooth ) + freqs[i] * smooth;
		}
	}
	std::vector<float> t( static_cast<size_t>( max_pos ) * half * 2 );
	for ( int p = 0; p < max_pos; ++p ) {
		for ( int i = 0; i < half; ++i ) {
			const double ang = static_cast<double>( static_cast<float>( p ) * freqs[i] );
			t[( static_cast<size_t>( p ) * half + i ) * 2] = static_cast<float>( std::cos( ang ) );
			t[( static_cast<size_t>( p ) * half + i ) * 2 + 1] = static_cast<float>( std::sin( ang ) );
		}
	}
	return t;
}

void rope_forward( const float* x, float* y, int n, int heads, int D, int R, const int* pos, int pos_mul, const float* table, bool inverse,
	backend::stream_t stream ) {
	ENGINE_ASSERT( D % 2 == 0 && R % 2 == 0 && R <= D, "rope_forward: D and R even, R <= D" );
	if ( n <= 0 ) return;
	k_rope<<<blocks_for( (size_t) n * heads * D / 2 ), 256, 0, cu( stream )>>>( x, y, n, heads, D, R, pos, pos_mul, table, inverse ? -1.0f : 1.0f );
}

void rope_backward( const float* dy, float* dx, int n, int heads, int D, int R, const int* pos, int pos_mul, const float* table, bool inverse,
	backend::stream_t stream ) {
	rope_forward( dy, dx, n, heads, D, R, pos, pos_mul, table, !inverse, stream );
}

void attn_forward( const AttnArgs& a, float* o, float* lse, backend::stream_t stream ) {
	check_args( a, "attn_forward: bad arguments" );
	if ( a.rows <= 0 ) return;
	const int K = a.n_win + a.n_comp;
	const size_t smem = ptr_bytes( K ) + ( static_cast<size_t>( kHG ) * a.D + static_cast<size_t>( K ) * kHG ) * sizeof( float );
	ENGINE_ASSERT( smem <= kMaxSmem, "attn_forward: too many keys for shared memory" );
	launch_nd( a.D, [&]( auto nd ) {
		constexpr int ND = decltype( nd )::value;
		CUDA_CHECK( cudaFuncSetAttribute( k_attn_fwd<ND>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>( kMaxSmem ) ) );
		k_attn_fwd<ND><<<a.rows, kThreads, smem, cu( stream )>>>( a, o, lse );
	} );
}

void attn_backward( const AttnArgs& a, const float* o, const float* lse, const float* dout, float* dq, float* dkv, float* dcomp, float* dsink,
	backend::stream_t stream ) {
	check_args( a, "attn_backward: bad arguments" );
	if ( a.rows <= 0 ) return;
	const int K = a.n_win + a.n_comp;
	const size_t smem = ptr_bytes( K ) + ( 2 * static_cast<size_t>( kHG ) * a.D + kTile * kHG + 2 * kHG ) * sizeof( float );
	ENGINE_ASSERT( smem <= kMaxSmem, "attn_backward: too many keys for shared memory" );
	launch_nd( a.D, [&]( auto nd ) {
		constexpr int ND = decltype( nd )::value;
		CUDA_CHECK( cudaFuncSetAttribute( k_attn_bwd<ND>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>( kMaxSmem ) ) );
		k_attn_bwd<ND><<<a.rows, kThreads, smem, cu( stream )>>>( a, o, lse, dout, dq, dkv, dcomp, dsink );
	} );
}

void pool_forward( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, float* c, backend::stream_t stream ) {
	if ( n_comp <= 0 ) return;
	k_pool_fwd<<<blocks_for( (size_t) n_comp * D ), 256, 0, cu( stream )>>>( kv, gate, comp_row, n_comp, D, ratio, c );
}

void pool_backward( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, const float* dc, float* dkv, float* dgate,
	backend::stream_t stream ) {
	if ( n_comp <= 0 ) return;
	k_pool_bwd<<<blocks_for( (size_t) n_comp * D ), 256, 0, cu( stream )>>>( kv, gate, comp_row, n_comp, D, ratio, dc, dkv, dgate );
}

} // namespace engine::train::dsv41
