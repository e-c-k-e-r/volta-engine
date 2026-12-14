// CPU backend: routed MoE reference. Router (split-K logits + the Slang router_select), route dispatch, per-expert
// gate/up (trellis) -> SwiGLU -> down (trellis) through the module API, weighted sum in route order. Slow but correct: no
// persistent kernel, tickets or run tables; the observable results of the module entry points match the CUDA path.
// cpu_kernels.h first: the Slang prelude defines int4, which the backend shim only declares when the prelude is absent
#include "cpu_kernels.h"
#include "engine/modules/moe.h"
#include "engine/backend/tiers.h"
#include "engine/modules/swiglu.h"
#include "engine/backend/numeric.h"
#include "engine/runtime/options.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>

namespace engine::modules {

namespace {

constexpr int kRouterStride = 288; // partials stride per k slice, fixed by router_select

} // namespace

void MoERouter::route_topk( const pod::TensorView& x, const pod::TensorView& router_weights, const pod::TensorView& e_score_bias, int* d_topk_indices, backend::half_t* d_topk_weights, int hidden_size, int num_experts, int top_k, float routed_scaling_factor, backend::stream_t, int rows, const float* slot_bias, const pod::BatchRows*, int, const float* expert_bias,
	const uint32_t* keep_mask, int, uint32_t* keep_counts, const int*, int ) {
	ENGINE_ASSERT( slot_bias == nullptr && expert_bias == nullptr, "MoERouter::route_topk: router biases are CUDA only" );
	ENGINE_ASSERT( keep_mask == nullptr && keep_counts == nullptr, "MoERouter::route_topk: option keep is CUDA only" );
	ENGINE_ASSERT( rows >= 1, "MoERouter::route_topk: rows out of range" );
	ENGINE_ASSERT( top_k <= 16 && num_experts <= kRouterStride && hidden_size % 128 == 0, "MoERouter::route_topk: top_k / num_experts / hidden_size out of range" );
	const int slices = hidden_size / 128;
	std::vector<float> partials( static_cast<size_t>( rows ) * slices * kRouterStride, 0.0f );
	const backend::half_t* xp = x.ptr<const backend::half_t>();
	const backend::half_t* wp = router_weights.ptr<const backend::half_t>();
	// Logits per k slice of 128 dims, FP32 accumulation; router_select sums the slices in ascending order
	for ( int r = 0; r < rows; ++r ) {
		for ( int ks = 0; ks < slices; ++ks ) {
			float* dst = partials.data() + ( static_cast<size_t>( r ) * slices + ks ) * kRouterStride;
			for ( int j = 0; j < 128; ++j ) {
				const int d = ks * 128 + j;
				const float xv = backend::to_float( xp[static_cast<size_t>( r ) * hidden_size + d] );
				const backend::half_t* wr = wp + static_cast<size_t>( d ) * num_experts;
				for ( int e = 0; e < num_experts; ++e ) dst[e] += xv * backend::to_float( wr[e] );
			}
		}
	}
	const bool has_bias = e_score_bias.data != nullptr;
	RouterParams p{ partials.data(), const_cast<float*>( e_score_bias.ptr<const float>() ), d_topk_indices, reinterpret_cast<half*>( d_topk_weights ), num_experts, top_k, slices, slices, routed_scaling_factor, has_bias ? 1 : 0 };
	impl::cpu_dispatch( ::router_select, &p, static_cast<uint32_t>( rows ) );
}

// Softmax routing: top_k largest raw logits (ties to the lowest expert), weights = softmax over those logits. Logits are the fp32 dot of the row
// with each expert's column (router_weights [hidden, num_experts])
void MoERouter::route_softmax_topk( const pod::TensorView& x, const pod::TensorView& router_weights, int* d_topk_indices, backend::half_t* d_topk_weights, int hidden_size, int num_experts, int top_k, backend::stream_t, int rows, Dispatch*, bool shared,
	const uint32_t* keep_mask, const pod::BatchRows* d_rows, int keep_stride, uint32_t* keep_counts, const int* keep_active, int counts_stride ) {
	ENGINE_ASSERT( !shared, "MoERouter::route_softmax_topk: the shared expert's slot is CUDA only" );
	ENGINE_ASSERT( rows >= 1 && top_k <= 16 && top_k <= num_experts, "MoERouter::route_softmax_topk: rows / top_k out of range" );
	const backend::half_t* xp = x.ptr<const backend::half_t>();
	const backend::half_t* wp = router_weights.ptr<const backend::half_t>();
	static const bool round_fp16 = engine::runtime::options().router_fp16;
	impl::cpu_parallel_for( rows, 1, [&]( int64_t r0, int64_t r1 ) {
		std::vector<float> logit( num_experts );
		for ( int64_t r = r0; r < r1; ++r ) {
			std::fill( logit.begin(), logit.end(), 0.0f );
			for ( int d = 0; d < hidden_size; ++d ) {
				const float xv = backend::to_float( xp[static_cast<size_t>( r ) * hidden_size + d] );
				const backend::half_t* wr = wp + static_cast<size_t>( d ) * num_experts;
				for ( int e = 0; e < num_experts; ++e ) logit[e] += xv * backend::to_float( wr[e] );
			}
			if ( round_fp16 ) for ( int e = 0; e < num_experts; ++e ) logit[e] = backend::to_float( backend::from_float_half( logit[e] ) );
			int sel[16];
			float val[16];
			std::vector<char> taken( num_experts, 0 );
			if ( keep_mask != nullptr ) {   // option keep: the experts outside the row's slot's set are never chosen
				const uint32_t* km = keep_mask + static_cast<size_t>( d_rows->slot[r] ) * keep_stride;
				for ( int e = 0; e < num_experts; ++e ) taken[e] = ( ( km[e >> 5] >> ( e & 31 ) ) & 1u ) ? 0 : 1;
			}
			for ( int i = 0; i < top_k; ++i ) {
				int best = -1;
				for ( int e = 0; e < num_experts; ++e ) if ( !taken[e] && ( best < 0 || logit[e] > logit[best] ) ) best = e;
				taken[best] = 1;
				sel[i] = best;
				val[i] = logit[best];
			}
			float sum = 0.0f;
			for ( int i = 0; i < top_k; ++i ) sum += std::exp( val[i] - val[0] );
			if ( keep_counts != nullptr && keep_active[d_rows->slot[r]] == 0 )
				for ( int i = 0; i < top_k; ++i ) __atomic_fetch_add( keep_counts + static_cast<size_t>( d_rows->slot[r] ) * counts_stride + sel[i], 1u, __ATOMIC_RELAXED );
			for ( int i = 0; i < top_k; ++i ) {
				d_topk_indices[r * top_k + i] = sel[i];
				d_topk_weights[r * top_k + i] = backend::from_float_half( std::exp( val[i] - val[0] ) / sum );
			}
		}
	} );
}

void MoERouter::combine( const backend::half_t* expert_parts, const backend::half_t* topk_weights, const backend::half_t* shared_out, backend::half_t* output, int hidden_size, int top_k, backend::stream_t ) {
	for ( int d = 0; d < hidden_size; ++d ) {
		float sum = shared_out ? backend::to_float( shared_out[d] ) : 0.0f;
		for ( int k = 0; k < top_k; ++k ) {
			sum = backend::to_float( expert_parts[static_cast<size_t>( k ) * hidden_size + d] ) * backend::to_float( topk_weights[k] ) + sum;
		}
		output[d] = backend::from_float_half( sum );
	}
}

void MoERouter::accumulate( backend::half_t* accum_out, const backend::half_t* expert_out, backend::half_t weight, int hidden_size, backend::stream_t ) {
	const float w = backend::to_float( weight );
	for ( int d = 0; d < hidden_size; ++d ) {
		accum_out[d] = backend::from_float_half( backend::to_float( expert_out[d] ) * w + backend::to_float( accum_out[d] ) );
	}
}

void MoERouter::accumulate( pod::TensorView& accum_out, const pod::TensorView& expert_out, backend::half_t weight, int hidden_size, backend::stream_t stream ) {
	accumulate( accum_out.ptr<backend::half_t>(), expert_out.ptr<const backend::half_t>(), weight, hidden_size, stream );
}

// Histogram and stable scatter of the routes by expert: expert_count/cursors [num_experts + 1] (last bin = overflow), token_sorted /
// weight_sorted in route order per expert, active_experts = header + one item per (expert, chunk of <= chunk_rows)
void MoERouter::exl3_moe_dispatch( const int* selected_experts, const backend::half_t* routing_weights, int64_t* expert_count, int64_t* token_sorted, backend::half_t* weight_sorted, int* cursors, int num_experts, int routing_first, int routing_last, int4* active_experts, backend::stream_t, int rows, int chunk_rows, uint32_t* heat, int top_k, int* route_pos ) {
	const int n = top_k * rows;
	std::vector<int> hist( static_cast<size_t>( num_experts ) + 1, 0 );
	for ( int i = 0; i < n; ++i ) {
		const int e = selected_experts[i];
		const int el = ( e >= routing_first && e < routing_last ) ? ( e - routing_first ) : num_experts;
		++hist[el];
	}
	int run = 0;
	for ( int e = 0; e <= num_experts; ++e ) {
		cursors[e] = run;
		expert_count[e] = hist[e];
		run += hist[e];
		if ( heat && e < num_experts ) heat[e] += static_cast<uint32_t>( hist[e] );
	}
	if ( active_experts ) {
		int items = 0;
		for ( int e = 0; e < num_experts; ++e ) {
			const int nchunks = ( hist[e] + chunk_rows - 1 ) / chunk_rows;
			for ( int c = 0; c < nchunks; ++c ) {
				active_experts[1 + items++] = int4{ e, cursors[e] + c * chunk_rows, std::min( chunk_rows, hist[e] - c * chunk_rows ), 0 };
			}
		}
		active_experts[0] = int4{ items, 0, 0, 0 };
	}
	if ( route_pos ) for ( int i = 0; i < n; ++i ) route_pos[i] = -1;
	std::vector<int> seen( static_cast<size_t>( num_experts ) + 1, 0 );
	for ( int i = 0; i < n; ++i ) {
		const int e = selected_experts[i];
		if ( e >= routing_first && e < routing_last ) {
			const int el = e - routing_first;
			const int pos = cursors[el] + seen[el]++;
			token_sorted[pos] = i / top_k;
			weight_sorted[pos] = routing_weights[i];
			if ( route_pos ) route_pos[i] = pos;
		}
	}
}

// linear_trellis.cpp: the trellis linear of a whole weight, an extended trellis' tile starts and gains included
void trellis_weight_forward( const pod::TensorView& x, const pod::LinearWeight& w, pod::TensorView& out, backend::stream_t stream );

// Pointer tables are a CUDA-side convenience (device array of per-expert pointers); the CPU path reads LinearWeight directly
void MoE::init_device_ptrs( pod::MoELayerWeights& weights, pod::MemoryArena&, backend::stream_t ) {
	weights.device_ptrs = nullptr;
}

bool MoE::fused_decode( const pod::MoELayerWeights&, const pod::MoEScratch&, int ) { return false; }
bool MoERouter::shared_route_ok( int, int, int, int ) { return false; }
void MoE::init_shared_ptrs( pod::MoELayerWeights&, const pod::LinearWeight&, const pod::LinearWeight&, const pod::LinearWeight&, pod::MemoryArena&, backend::stream_t ) {
	ENGINE_UNSUPPORTED( "MoE::init_shared_ptrs" );
}

pod::MoEScratch MoE::alloc_scratch( pod::MemoryArena&, int, int, int, int, int, bool ) {
	return pod::MoEScratch{};
}

// out[r] = sum over routes ( r, j ) with expert in [start_expert, end_expert) of w * down( swiglu( gate( x[r] ), up( x[r] ) ) )
// Routes are batched per expert (one dequantization per weight and expert, not per route); the weighted sum runs in FP32 in route
// order and is rounded to FP16 once.
void MoE::forward( const pod::TensorView& x, const pod::MoELayerWeights& weights, const int* d_topk_indices, const backend::half_t* d_topk_weights, pod::TensorView& out, int start_expert, int end_expert, const pod::MoEScratch&, float act_limit, backend::stream_t stream, bool, const backend::half_t* shared_gate_w ) {
	ENGINE_ASSERT( shared_gate_w == nullptr, "MoE::forward: the shared route is CUDA only" );
	ENGINE_ASSERT( weights.type == pod::QuantType::TRELLIS || weights.type == pod::QuantType::FP16 || weights.type == pod::QuantType::GGUF ||
		weights.type == pod::QuantType::NVFP4, "MoE::forward (CPU): TRELLIS, FP16, GGUF or NVFP4 experts only" );
	const int rows = ( out.ndim >= 2 && out.shape[0] > 0 ) ? out.shape[0] : 1;
	const int hidden = out.shape[out.ndim - 1];
	const int E = weights.num_local_experts;
	const int topk = weights.top_k;
	const pod::LinearWeight& ref = weights.up[0];
	// NVFP4: up's packed codes are [inter, hidden / 2] bytes
	const int inter = ref.type == pod::QuantType::TRELLIS ? ref.w2.shape[0] : ref.type == pod::QuantType::GGUF ? ref.gguf_n
		: ref.type == pod::QuantType::NVFP4 ? ref.w0.shape[0] : ref.w0.shape[1];
	const backend::half_t* xp = x.ptr<const backend::half_t>();
	std::vector<backend::half_t> route_out( static_cast<size_t>( rows ) * topk * hidden );
	for ( int le = 0; le < E; ++le ) {
		std::vector<int> hits; // route ids r * topk + j routed to this expert, in route order
		for ( int i = 0; i < rows * topk; ++i ) {
			if ( d_topk_indices[i] >= start_expert && d_topk_indices[i] < end_expert && d_topk_indices[i] - start_expert == le ) hits.push_back( i );
		}
		const int cnt = static_cast<int>( hits.size() );
		if ( cnt == 0 ) continue;
		std::vector<backend::half_t> xs( static_cast<size_t>( cnt ) * hidden ), g( static_cast<size_t>( cnt ) * inter ), u( g.size() ), a( g.size() ), d( static_cast<size_t>( cnt ) * hidden );
		for ( int h = 0; h < cnt; ++h ) std::memcpy( xs.data() + static_cast<size_t>( h ) * hidden, xp + static_cast<size_t>( hits[h] / topk ) * hidden, hidden * sizeof( backend::half_t ) );
		pod::TensorView tx = pod::make_tensor_2d( xs.data(), pod::DType::FP16, cnt, hidden );
		pod::TensorView tg = pod::make_tensor_2d( g.data(), pod::DType::FP16, cnt, inter );
		pod::TensorView tu = pod::make_tensor_2d( u.data(), pod::DType::FP16, cnt, inter );
		pod::TensorView ta = pod::make_tensor_2d( a.data(), pod::DType::FP16, cnt, inter );
		pod::TensorView td = pod::make_tensor_2d( d.data(), pod::DType::FP16, cnt, hidden );
		// an extended trellis (tile starts / gains) through the trellis linear of linear_trellis.cpp
		auto lin = [&]( const pod::TensorView& in, const pod::LinearWeight& w, pod::TensorView& o ) {
			if ( w.extended() ) trellis_weight_forward( in, w, o, stream );
			else Linear::forward( in, w, o, stream );
		};
		lin( tx, weights.gate[le], tg );
		lin( tx, weights.up[le], tu );
		SwiGLU::forward( tg, tu, ta, stream, act_limit );
		lin( ta, weights.down[le], td );
		for ( int h = 0; h < cnt; ++h ) std::memcpy( route_out.data() + static_cast<size_t>( hits[h] ) * hidden, d.data() + static_cast<size_t>( h ) * hidden, hidden * sizeof( backend::half_t ) );
	}
	std::vector<float> acc( static_cast<size_t>( hidden ) );
	for ( int r = 0; r < rows; ++r ) {
		std::fill( acc.begin(), acc.end(), 0.0f );
		for ( int j = 0; j < topk; ++j ) {
			const int e = d_topk_indices[r * topk + j];
			if ( e < start_expert || e >= end_expert ) continue;
			ENGINE_ASSERT( e - start_expert < E, "MoE::forward (CPU): expert index beyond num_local_experts" );
			const float w = backend::to_float( d_topk_weights[r * topk + j] );
			const backend::half_t* d = route_out.data() + static_cast<size_t>( r * topk + j ) * hidden;
			for ( int c = 0; c < hidden; ++c ) acc[c] += w * backend::to_float( d[c] );
		}
		backend::half_t* orow = out.ptr<backend::half_t>() + static_cast<size_t>( r ) * hidden;
		for ( int c = 0; c < hidden; ++c ) orow[c] = backend::from_float_half( acc[c] );
	}
}

} // namespace engine::modules
