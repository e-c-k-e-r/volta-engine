#include "engine/spec/dflash.h"
#include "engine/runtime/options.h"
#include "engine/modules/norm.h"
#include "engine/modules/swiglu.h"
#include "engine/modules/embedding.h"
#include "engine/modules/linear.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <chrono>
#include <cstring>
#include <vector>
#include <memory>

namespace engine::spec {

namespace {
bool f16( const pod::LinearWeight& w ) { return w.type == pod::QuantType::FP16; }
// a projection for dflash_f16_rows: FP16 weights tagged [k, n], stored [n, k]
DFlashRowsProj rows_proj( const pod::LinearWeight& w, void* out ) { return { w.w0.ptr<const half>(), static_cast<half*>( out ), w.w0.shape[1] }; }
}

// The context stage: the tapped target states of n_ctx positions from ctx_pos0 go through fc and hidden_norm and every layer's k / v
// projection into the drafter's KV rings
void DFlashSpeculator::ingest_context( const half* tapped_states, int n_ctx, int ctx_pos0, int taps_ring_cap, cudaStream_t stream ) {
	const int H = config_.hidden_size;
	const int L = config_.num_hidden_layers;
	const int hd = config_.head_dim;
	const int kvh_local = config_.kv_heads_local( tp_size_ );
	const int rope_pairs = hd / 2;
	const int tn = config_.num_target_layer_ids;   // tapped target layers per position
	const int row = fc_rows_ ? tap_slice_.cols : tn * H;   // columns of a tap row here: this rank's share of a sharded ring
	// fc is column-parallel on the output. At tp > 1 each rank computes its H/tp columns, writes them into
	// a zeroed full-width buffer and a sum across ranks gathers them (x + 0 is exact), so the norm and
	// every later stage see the full-width row on every rank. Over a sharded tap ring fc is row-parallel instead: each rank projects its
	// own columns of the taps to a partial [rows, H] and the all-reduce sums them.
	ENGINE_ASSERT( tp_size_ == 1 || ring_ != nullptr, "DFlashSpeculator::ingest_context: TP > 1 needs set_ring" );
	if ( n_ctx > 0 && fc_.is_valid() ) {
		for ( int base = 0, cnt = 0; base < n_ctx; base += cnt ) {
			// taps_ring_cap > 0 means `tapped_states` is a position-indexed ring rather than a packed [n_ctx, 5*H] block, so the chunk's first
			// row sits at (ctx_pos0 + base) % cap, and a chunk ends at the ring's end: its rows are read as one block, and the rows past the
			// end are the next slot's ring
			const int ring_row = taps_ring_cap > 0 ? ( ctx_pos0 + base ) % taps_ring_cap : 0;
			cnt = MIN( ctx_chunk_, n_ctx - base );
			if ( taps_ring_cap > 0 ) cnt = MIN( cnt, taps_ring_cap - ring_row );
			const size_t tap_off = static_cast<size_t>( taps_ring_cap > 0 ? ring_row : base ) * row;
			const pod::TensorView taps_in = pod::make_tensor_2d(
				const_cast<half*>( tapped_states ) + tap_off,
				pod::DType::FP16, cnt, row );
			pod::TensorView fc_out = pod::make_tensor_2d( bb_ctx_fc_.ptr<half>(), pod::DType::FP16, cnt, H );
			hess_.accumulate( L, 0, taps_in.data, tn * H, cnt, stream );
			if ( fc_rows_ ) {
				engine::modules::Linear::forward( taps_in, fc_, fc_out, stream );
				// The ring all-reduce handles at most 16 rows per launch (one block per row).
				for ( int r0 = 0; r0 < cnt; r0 += 16 ) {
					pod::TensorView part = pod::make_tensor_2d( fc_out.ptr<half>() + static_cast<size_t>( r0 ) * H, pod::DType::FP16, MIN( 16, cnt - r0 ), H );
					ring_->all_reduce( part, stream );
				}
			}
			else if ( !fc_sharded_ ) {
				engine::modules::Linear::forward( taps_in, fc_, fc_out, stream );
			}
			else {
				const int Hs = H / tp_size_;
				// bb_ctx_resid_ is FP32 [chunk, H]: ample room for the FP16 [cnt, H / tp] local slice, and it is
				// only written again by the norm below, after the gather has consumed the slice.
				pod::TensorView fc_local = pod::make_tensor_2d( bb_ctx_resid_.ptr<half>(), pod::DType::FP16, cnt, Hs );
				engine::modules::Linear::forward( taps_in, fc_, fc_local, stream );
				CUDA_CHECK( cudaMemsetAsync( fc_out.data, 0, static_cast<size_t>( cnt ) * H * sizeof( half ), stream ) );
				dflash_place_cols( fc_out.ptr<half>(), fc_local.ptr<const half>(), cnt, H, Hs, rank_ * Hs, stream );
				// The ring all-reduce handles at most 16 rows per launch (one block per row).
				for ( int r0 = 0; r0 < cnt; r0 += 16 ) {
					pod::TensorView part = pod::make_tensor_2d( fc_out.ptr<half>() + static_cast<size_t>( r0 ) * H,
						pod::DType::FP16, MIN( 16, cnt - r0 ), H );
					ring_->all_reduce( part, stream );
				}
			}
			pod::TensorView ctx_n = pod::make_tensor_2d( bb_ctx_normed_.ptr<half>(), pod::DType::FP16, cnt, H );
			pod::TensorView ctx_r = pod::make_tensor_2d( bb_ctx_resid_.ptr<float>(), pod::DType::FP32, cnt, H );
			dflash_rmsnorm_residual( fc_out, pod::TensorView{}, fc_norm_, ctx_n, ctx_r, cnt,
				config_.rms_norm_eps, 0.0f, stream );

			// up to 8 rows (a draft round's accepted positions): every layer's k and v projection in one launch, staged side by side
			bool kv_all = cnt <= 8 && 2 * L <= kDFlashRowsMax && !hess_.on();
			for ( int l = 0; l < L && kv_all; ++l ) kv_all = f16( layers_[l].k_proj ) && f16( layers_[l].v_proj );
			if ( kv_all ) {
				const size_t blk = static_cast<size_t>( 8 ) * kvh_local * hd;
				DFlashRowsProj pr[kDFlashRowsMax];
				for ( int l = 0; l < L; ++l ) {
					pr[2 * l] = rows_proj( layers_[l].k_proj, bb_kv_stage_.ptr<half>() + ( 2 * l ) * blk );
					pr[2 * l + 1] = rows_proj( layers_[l].v_proj, bb_kv_stage_.ptr<half>() + ( 2 * l + 1 ) * blk );
				}
				dflash_f16_rows( pr, 2 * L, ctx_n.ptr<const half>(), cnt, H, false, stream );
				for ( int l = 0; l < L; ++l ) {
					DFlashLayer& ly = layers_[l];
					const LayerKV kv = layer_kv( l );
					const int slot0 = ( kv_len_ + base ) % kv.ring;
					// k's norm and rotation and both cache stores (ring-wrapped) in one launch
					const half* ks = bb_kv_stage_.ptr<const half>() + ( 2 * l ) * blk;
					dflash_qkv_rope_store( nullptr, nullptr, 0, ks, ( ly.k_norm.data != nullptr ) ? ly.k_norm.ptr<const half>() : nullptr, ks + blk, kvh_local, hd, rope_pairs,
						cnt, config_.rope_theta, ctx_pos0 + base, nullptr, config_.rms_norm_eps, 0.0f, kv.k, kv.v, slot0, kv.layer, kv.stride_slot, kv.stride_layer, kv.ring,
						stream );
				}
			}
			for ( int l = 0; l < L && !kv_all; ++l ) {
				DFlashLayer& ly = layers_[l];
				const LayerKV kv = layer_kv( l );
				pod::TensorView kv_stage = pod::make_tensor_2d(
					bb_kv_stage_.ptr<half>(), pod::DType::FP16, cnt, kvh_local * hd );
				// ingested row i lives in ring slot i % ring
				const int slot0 = ( kv_len_ + base ) % kv.ring;
				hess_.accumulate( l, 1, ctx_n.data, H, cnt, stream );
				engine::modules::Linear::forward( ctx_n, ly.k_proj, kv_stage, stream );
				dflash_qk_norm_rope( kv_stage.ptr<half>(),
					( ly.k_norm.data != nullptr ) ? ly.k_norm.ptr<const half>() : nullptr,
					config_.rope_theta, cnt, kvh_local, hd, rope_pairs, ctx_pos0 + base,
					config_.rms_norm_eps, 0.0f, stream );
				dflash_cache_store( kv.k, kv_stage.ptr<const half>(), cnt, kvh_local, hd,
					slot0, kv.ring, kv.layer, kv.stride_slot, kv.stride_layer, stream );
				engine::modules::Linear::forward( ctx_n, ly.v_proj, kv_stage, stream );
				dflash_cache_store( kv.v, kv_stage.ptr<const half>(), cnt, kvh_local, hd,
					slot0, kv.ring, kv.layer, kv.stride_slot, kv.stride_layer, stream );
			}
		}
		kv_len_ += n_ctx;
	}

}

// Prefill: positions up to `upto` (excluded) that the tap ring holds go into the drafter's context now, so a full-attention drafter layer
// keeps a prompt longer than the ring (draft rounds then only ingest what the target wrote since)
void DFlashSpeculator::prefill_context( const half* tapped_states, int upto, int taps_cap, cudaStream_t stream ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	if ( !weights_loaded_ || upto <= ctx_ingested_ ) return;
	int n = upto - ctx_ingested_;
	if ( taps_cap > 0 && n > taps_cap ) {
		ctx_ingested_ = upto - taps_cap;
		n = taps_cap;
	}
	ingest_context( tapped_states, n, ctx_ingested_, taps_cap, stream );
	ctx_ingested_ += n;
}

void DFlashSpeculator::forward_backbone(
	const pod::TensorView& embed_table,
	const int* d_input_ids,
	int rows,
	const half* tapped_states,
	int n_ctx,
	int ctx_pos0,
	int block_pos0,
	pod::TensorView& hidden_out,
	cudaStream_t stream,
	int taps_ring_cap
) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	ENGINE_ASSERT( weights_loaded_, "DFlashSpeculator::forward_backbone: weights not loaded" );
	ENGINE_ASSERT( rows >= 1 && rows <= config_.block_size, "DFlashSpeculator::forward_backbone: rows" );

	const int H = config_.hidden_size;
	const int L = config_.num_hidden_layers;
	const int taps = config_.conv_kernel_size;
	const int groups = config_.conv_groups();
	const int proj_out = config_.conv_proj_out();
	const int hd = config_.head_dim;
	const int qh_local = config_.num_q_heads / tp_size_;
	const int kvh_local = config_.kv_heads_local( tp_size_ );
	const int rope_pairs = hd / 2;

	// ---- Stage 1: project the target context into the drafter's own KV cache ----
	ingest_context( tapped_states, n_ctx, ctx_pos0, taps_ring_cap, stream );

	// ---- Stage 2: the block of `rows` query positions ----
	// Its only per-round arguments are the block position and each layer's visible context (length, first ring slot). With dflash_graph they
	// go to the device first and the stage replays the selected context's graph (the context's KV ring is part of the capture).
	const bool graph = engine::runtime::options().dflash_graph && !hess_.on() && rows == config_.block_size && d_round_ != nullptr;
	if ( graph ) {
		std::vector<int> args( 1 + 2 * L );
		args[0] = block_pos0;
		for ( int l = 0; l < L; ++l ) {
			const LayerKV kv = layer_kv( l );
			const int ring_n = MIN( kv_len_, config_.layer_full[l] ? kv.ring : MIN( config_.sliding_window, kv.ring ) );
			args[1 + 2 * l] = ring_n;
			args[2 + 2 * l] = ( kv_len_ - ring_n ) % kv.ring;
		}
		CUDA_CHECK( cudaMemcpyAsync( d_round_, args.data(), args.size() * sizeof( int ), cudaMemcpyHostToDevice, stream ) );
		if ( static_cast<int>( block_graphs_.size() ) <= ctx_cur_ ) block_graphs_.resize( ctx_cur_ + 1 );
		if ( !block_graphs_[ctx_cur_] ) block_graphs_[ctx_cur_] = std::make_unique<engine::core::GraphCache>();
		block_graphs_[ctx_cur_]->run( rows, stream, [&]( cudaStream_t s ) { block_stage( embed_table, d_input_ids, rows, block_pos0, hidden_out, s, true ); } );
		return;
	}
	block_stage( embed_table, d_input_ids, rows, block_pos0, hidden_out, stream, false );
}

// The block of `rows` query positions through the layers. dev: the block position and each layer's context window come from d_round_
// ([block_pos0, then ring_n and first slot per layer]) instead of the host, so a graph of this stage stays valid across rounds.
void DFlashSpeculator::block_stage( const pod::TensorView& embed_table, const int* d_input_ids, int rows, int block_pos0, pod::TensorView& hidden_out,
	cudaStream_t stream, bool dev ) {
	const int H = config_.hidden_size;
	const int L = config_.num_hidden_layers;
	const int taps = config_.conv_kernel_size;
	const int groups = config_.conv_groups();
	const int proj_out = config_.conv_proj_out();
	const int hd = config_.head_dim;
	const int qh_local = config_.num_q_heads / tp_size_;
	const int kvh_local = config_.kv_heads_local( tp_size_ );
	const int rope_pairs = hd / 2;
	const int* pos_dev = dev ? d_round_ : nullptr;
	engine::modules::Embedding::forward( embed_table, d_input_ids, rows, bb_normed_, stream );

	// The first layer's input_layernorm takes no incoming residual: the reference sets
	// residual = hidden and normalizes the embedding alone (qwen3_dflash2.py:295-297). After that the
	// FP32 residual carries across every layer.
	const pod::TensorView empty{};
	for ( int l = 0; l < L; ++l ) {
		DFlashLayer& ly = layers_[l];

		// (a) input_layernorm + residual split -> normed, residual
		{
// Layer 0 normalizes the embedding. Every later layer normalizes the previous layer's
			// FP32 conv output, which is what the range-preserving transport hands forward.
			pod::TensorView x = ( l == 0 )
				? pod::make_tensor_2d( bb_normed_.ptr<half>(), pod::DType::FP16, rows, H )
				: pod::make_tensor_2d( bb_stage_.ptr<float>(), pod::DType::FP32, rows, H );
			pod::TensorView n = pod::make_tensor_2d( bb_normed_.ptr<half>(), pod::DType::FP16, rows, H );
			pod::TensorView r = pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H );
			pod::TensorView rin = ( l == 0 ) ? empty
				: pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash_rmsnorm_residual( x, rin, ly.input_norm, n, r, rows, config_.rms_norm_eps, 0.0f, stream );
			// The residual stream starts from the scaled embedding (the norm itself does not see the scale)
			if ( l == 0 && config_.embed_scale != 1.0f ) dflash_scale_f32( bb_residual_.ptr<float>(), rows * H, config_.embed_scale, stream );
		}
		const pod::TensorView normed = pod::make_tensor_2d( bb_normed_.ptr<half>(), pod::DType::FP16, rows, H );
		const bool conv = ly.attn_conv_base.data != nullptr;   // DFlash v1 layers have no convs
		const LayerKV kv = layer_kv( l );
		// Visible context: the newest entries, at most sliding_window of them (a full-attention layer: its whole ring)
		const int ring_n = MIN( kv_len_, config_.layer_full[l] ? kv.ring : MIN( config_.sliding_window, kv.ring ) );
		const int ctx_slot0 = ( kv_len_ - ring_n ) % kv.ring;

		// (b) grouped dynamic conv, pre-attention side. kernel_projection emits both sides of the
		//     sandwich as one [rows, 2*taps*groups] output, side 0 first.
		// the conv reads its coefficients straight from the kernel projection (side 0 here, side 1 after the attention)
		const bool conv_proj = conv && ly.attn_conv_proj.data != nullptr;
		if ( ly.attn_conv_proj.data != nullptr ) {
			const DFlashRowsProj pr = { ly.attn_conv_proj.ptr<const half>(), bb_dyn_a_.ptr<half>(), proj_out };
			dflash_f16_rows( &pr, 1, normed.ptr<const half>(), rows, H, false, stream );
			if ( !conv_proj ) {
				dflash_conv_side_split( bb_coef_a0_.ptr<float>(), bb_dyn_a_.ptr<const half>(), rows, taps, groups, 0, stream );
				dflash_conv_side_split( bb_coef_a1_.ptr<float>(), bb_dyn_a_.ptr<const half>(), rows, taps, groups, 1, stream );
			}
		}
		if ( conv_proj ) {
			dflash2_dynconv_proj( normed.data, false, bb_dyn_a_.ptr<const half>(), 0, ly.attn_conv_base.ptr<const half>(), bb_stage_h_.data, false, rows, H,
				config_.conv_group_size, taps, stream );
		}
		else if ( conv ) {
			const pod::TensorView c0 = pod::make_tensor_3d(
				bb_coef_a0_.ptr<float>(), pod::DType::FP32, rows, taps, groups );
			const pod::TensorView base = pod::make_tensor_2d(
				const_cast<half*>( ly.attn_conv_base.ptr<const half>() ) + hd * 0,
				pod::DType::FP16, taps, H );
			dflash2_dynconv( normed, c0, base, bb_stage_h_, config_.conv_group_size, false, stream );
		}
		const pod::TensorView stage = conv ? pod::make_tensor_2d( bb_stage_h_.ptr<half>(), pod::DType::FP16, rows, H ) : normed;

		// (c) attention: projections, per-head norm + RoPE, then attention over
		//     [context window | this block's own rows]
		{
			pod::TensorView q_out = pod::make_tensor_2d(
				bb_q_.ptr<half>(), pod::DType::FP16, rows, qh_local * hd );
			hess_.accumulate( l, 0, stage.data, H, rows, stream );
			hess_.accumulate( l, 1, stage.data, H, rows, stream );
			// k and v staged side by side (the staging holds ctx_chunk_ rows), then the q / k norms and rotations and both cache stores in one launch;
			// the block's own rows sit in the tail past the ring (slot ring + row)
			pod::TensorView k_stage = pod::make_tensor_2d( bb_kv_stage_.ptr<half>(), pod::DType::FP16, rows, kvh_local * hd );
			pod::TensorView v_stage = pod::make_tensor_2d( bb_kv_stage_.ptr<half>() + static_cast<size_t>( config_.block_size ) * bb_kv_stage_.shape[1],
				pod::DType::FP16, rows, kvh_local * hd );
			ENGINE_ASSERT( bb_kv_stage_.shape[0] >= 2 * config_.block_size, "DFlashSpeculator::block_stage: the k / v staging holds two blocks" );
			if ( f16( ly.q_proj ) && f16( ly.k_proj ) && f16( ly.v_proj ) && rows <= 8 ) {
				const DFlashRowsProj pr[3] = { rows_proj( ly.q_proj, q_out.data ), rows_proj( ly.k_proj, k_stage.data ), rows_proj( ly.v_proj, v_stage.data ) };
				dflash_f16_rows( pr, 3, stage.ptr<const half>(), rows, H, false, stream );
			}
			else {
				engine::modules::Linear::forward( stage, ly.q_proj, q_out, stream );
				engine::modules::Linear::forward( stage, ly.k_proj, k_stage, stream );
				engine::modules::Linear::forward( stage, ly.v_proj, v_stage, stream );
			}
			dflash_qkv_rope_store( bb_q_.ptr<half>(), ( ly.q_norm.data != nullptr ) ? ly.q_norm.ptr<const half>() : nullptr, qh_local, k_stage.ptr<const half>(),
				( ly.k_norm.data != nullptr ) ? ly.k_norm.ptr<const half>() : nullptr, v_stage.ptr<const half>(), kvh_local, hd, rope_pairs, rows, config_.rope_theta,
				block_pos0, pos_dev, config_.rms_norm_eps, 0.0f, kv.k, kv.v, kv.ring, kv.layer, kv.stride_slot, kv.stride_layer, 0, stream );
		}
		{
			const pod::TensorView attn_out = pod::make_tensor_3d(
				bb_attn_out_.ptr<half>(), pod::DType::FP16, rows, qh_local, hd );
			dflash_attn( bb_q_.ptr<const half>(), kv.k, kv.v,
				bb_attn_out_.ptr<half>(), rows, qh_local, kvh_local, hd,
				ring_n, ctx_slot0, kv.ring, kv.layer, kv.stride_slot, kv.stride_layer, hd, kv.ring,
				own_first_row_, stream, config_.sliding_causal && !config_.layer_full[l] ? 1 : 0, dev ? d_round_ + 1 + 2 * l : nullptr );
			// o_proj is row-parallel; at TP 1 it is the whole projection and needs no reduce.
			// Linear::forward reads x.shape[1] as K, so this must be the flat [rows, q_heads*head_dim]
			// view. The 3D head view reports shape[1] == q_heads, which the Trellis path ignored.
			const pod::TensorView attn_flat = pod::make_tensor_2d(
				bb_attn_out_.ptr<half>(), pod::DType::FP16, rows, qh_local * hd );
			hess_.accumulate( l, 2, attn_flat.data, qh_local * hd, rows, stream );
			if ( f16( ly.o_proj ) && rows <= 8 ) {
				const DFlashRowsProj pr = rows_proj( ly.o_proj, bb_o_proj_.data );
				dflash_f16_rows( &pr, 1, attn_flat.ptr<const half>(), rows, qh_local * hd, false, stream );
			}
			else engine::modules::Linear::forward( attn_flat, ly.o_proj, bb_o_proj_, stream );
			if ( tp_size_ > 1 ) {
				pod::TensorView o_full = pod::make_tensor_2d( bb_o_proj_.ptr<half>(), pod::DType::FP16, rows, H );
				ring_->all_reduce( o_full, stream );
			}
		}

		// (d) grouped dynamic conv, post-attention side (side 1 of the same projection); without convs o_proj goes on widened
		if ( !conv ) dflash_h2f( bb_o_proj_.ptr<const half>(), bb_stage_.ptr<float>(), rows * H, stream );
		else if ( conv_proj ) {
			// o_proj (it peaks past 15000) widened to FP32 inside the conv, the sums and the output FP32
			dflash2_dynconv_proj( bb_o_proj_.data, false, bb_dyn_a_.ptr<const half>(), 1, ly.attn_conv_base.ptr<const half>() + taps * H, bb_stage_.data, true, rows, H,
				config_.conv_group_size, taps, stream );
		}
		else {
			// The reference consumes self_attn's output here, which is o_proj's result, not the
			// concatenated head outputs (bb_attn_out_). At tp_size 1 both are [rows, H], so the shape alone
			// does not tell them apart.
			const pod::TensorView c1 = pod::make_tensor_3d(
				bb_coef_a1_.ptr<float>(), pod::DType::FP32, rows, taps, groups );
			const pod::TensorView base = pod::make_tensor_2d(
				const_cast<half*>( ly.attn_conv_base.ptr<const half>() ) + taps * H,
				pod::DType::FP16, taps, H );
			// Widen o_proj before the conv: it peaks past 15000, and the conv over it overflowed
			// FP16 to inf, which the next dot product then spread into NaN across a whole row.
			pod::TensorView o_in = pod::make_tensor_2d(
				bb_stage_f32_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash_h2f( bb_o_proj_.ptr<const half>(), o_in.ptr<float>(), rows * H, stream );
			pod::TensorView conv_out = pod::make_tensor_2d(
				bb_stage_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash2_dynconv( o_in, c1, base, conv_out, config_.conv_group_size, false, stream );
		}

		// (e) post_attention_layernorm + residual split
		{
			pod::TensorView x = pod::make_tensor_2d( bb_stage_.ptr<float>(), pod::DType::FP32, rows, H );
			pod::TensorView n = pod::make_tensor_2d( bb_hidden_.ptr<half>(), pod::DType::FP16, rows, H );
			pod::TensorView r = pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H );
			pod::TensorView rin = pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash_rmsnorm_residual( x, rin, ly.post_attn_norm, n, r, rows, config_.rms_norm_eps, 0.0f, stream );
		}
		pod::TensorView normed_m = pod::make_tensor_2d( bb_hidden_.ptr<half>(), pod::DType::FP16, rows, H );

		// (f) grouped dynamic conv, pre-MLP side
		const bool mconv_proj = conv && ly.mlp_conv_proj.data != nullptr;
		if ( ly.mlp_conv_proj.data != nullptr ) {
			const DFlashRowsProj pr = { ly.mlp_conv_proj.ptr<const half>(), bb_dyn_m_.ptr<half>(), proj_out };
			dflash_f16_rows( &pr, 1, normed_m.ptr<const half>(), rows, H, false, stream );
			if ( !mconv_proj ) {
				dflash_conv_side_split( bb_coef_m0_.ptr<float>(), bb_dyn_m_.ptr<const half>(), rows, taps, groups, 0, stream );
				dflash_conv_side_split( bb_coef_m1_.ptr<float>(), bb_dyn_m_.ptr<const half>(), rows, taps, groups, 1, stream );
			}
		}
		if ( mconv_proj ) {
			dflash2_dynconv_proj( normed_m.data, false, bb_dyn_m_.ptr<const half>(), 0, ly.mlp_conv_base.ptr<const half>(), bb_stage_h_.data, false, rows, H,
				config_.conv_group_size, taps, stream );
		}
		else if ( conv ) {
			const pod::TensorView c0 = pod::make_tensor_3d(
				bb_coef_m0_.ptr<float>(), pod::DType::FP32, rows, taps, groups );
			const pod::TensorView base = pod::make_tensor_2d(
				const_cast<half*>( ly.mlp_conv_base.ptr<const half>() ),
				pod::DType::FP16, taps, H );
			dflash2_dynconv( normed_m, c0, base, bb_stage_h_, config_.conv_group_size, false, stream );
		}

		// (g) SwiGLU MLP: gate/up are column-parallel, down is row-parallel.
		{
			pod::TensorView s = conv ? pod::make_tensor_2d( bb_stage_h_.ptr<half>(), pod::DType::FP16, rows, H ) : normed_m;
			hess_.accumulate( l, 3, s.data, H, rows, stream );
			// gate and up in one launch, SwiGLU in its tail (gate and up rounded to FP16 first, as SwiGLU::forward reads them)
			if ( f16( ly.gate_proj ) && f16( ly.up_proj ) && rows <= 8 ) {
				const DFlashRowsProj pr[2] = { rows_proj( ly.gate_proj, bb_ffn_mlp_.data ), rows_proj( ly.up_proj, nullptr ) };
				dflash_f16_rows( pr, 2, s.ptr<const half>(), rows, H, true, stream );
			}
			else {
				engine::modules::Linear::forward( s, ly.gate_proj, bb_ffn_gate_, stream );
				engine::modules::Linear::forward( s, ly.up_proj, bb_ffn_up_, stream );
				engine::modules::SwiGLU::forward( bb_ffn_gate_, bb_ffn_up_, bb_ffn_mlp_, stream );
			}
			hess_.accumulate( l, 4, bb_ffn_mlp_.data, config_.intermediate_size / tp_size_, rows, stream );
			if ( f16( ly.down_proj ) && rows <= 8 ) {
				const DFlashRowsProj pr = rows_proj( ly.down_proj, bb_hidden_.data );
				dflash_f16_rows( &pr, 1, bb_ffn_mlp_.ptr<const half>(), rows, config_.intermediate_size / tp_size_, false, stream );
			}
			else engine::modules::Linear::forward( bb_ffn_mlp_, ly.down_proj, bb_hidden_, stream );
			if ( tp_size_ > 1 ) {
				pod::TensorView down_full = pod::make_tensor_2d( bb_hidden_.ptr<half>(), pod::DType::FP16, rows, H );
				ring_->all_reduce( down_full, stream );
			}
		}

		// (h) grouped dynamic conv, post-MLP side; without convs down_proj goes on widened
		if ( !conv ) dflash_h2f( bb_hidden_.ptr<const half>(), bb_stage_.ptr<float>(), rows * H, stream );
		else if ( mconv_proj ) {
			dflash2_dynconv_proj( bb_hidden_.data, false, bb_dyn_m_.ptr<const half>(), 1, ly.mlp_conv_base.ptr<const half>() + taps * H, bb_stage_.data, true, rows, H,
				config_.conv_group_size, taps, stream );
		}
		else {
			pod::TensorView m_in = pod::make_tensor_2d(
				bb_stage_f32_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash_h2f( bb_hidden_.ptr<const half>(), m_in.ptr<float>(), rows * H, stream );
			pod::TensorView c1 = pod::make_tensor_3d(
				bb_coef_m1_.ptr<float>(), pod::DType::FP32, rows, taps, groups );
			pod::TensorView base = pod::make_tensor_2d(
				const_cast<half*>( ly.mlp_conv_base.ptr<const half>() ) + taps * H,
				pod::DType::FP16, taps, H );
			pod::TensorView conv_out = pod::make_tensor_2d(
				bb_stage_.ptr<float>(), pod::DType::FP32, rows, H );
			dflash2_dynconv( m_in, c1, base, conv_out, config_.conv_group_size, false, stream );
		}
	}

	// Final norm on the block output.
	{
		// The residual IS part of the input here. The reference finishes the stack with
		// `hidden_states, _ = self.norm(hidden_states, residual)`, and with residual non-None its norm
		// computes bf16(x * 256 + residual) before normalising. Passing an empty residual here norms
		// only the last sublayer's output and throws the whole accumulated stream away -- which is why
		// the drafter's hidden was uncorrelated with the target's while every intermediate stage looked
		// healthy. Ours carries the stream at scale 1 throughout (the reference's 256s cancel against
		// the /256 on each sublayer output, which this engine does not apply), so the residual goes in
		// unscaled.
		pod::TensorView x = ( config_.num_hidden_layers > 0 )
			? pod::make_tensor_2d( bb_stage_.ptr<float>(), pod::DType::FP32, rows, H )
			: pod::make_tensor_2d( bb_normed_.ptr<half>(), pod::DType::FP16, rows, H );
		pod::TensorView o = pod::make_tensor_2d( hidden_out.ptr<half>(), pod::DType::FP16, rows, H );
		pod::TensorView r = pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H );
		const pod::TensorView rin = ( config_.num_hidden_layers > 0 )
			? pod::make_tensor_2d( bb_residual_.ptr<float>(), pod::DType::FP32, rows, H )
			: pod::TensorView{};
		dflash_rmsnorm_residual( x, rin, final_norm_, o, r, rows, config_.rms_norm_eps, 0.0f, stream );
	}
}

void DFlashSpeculator::draft_backbone(
	const pod::TensorView& embed_table,
	int anchor_token,
	const half* tapped_states,
	int block_pos0,
	int taps_cap,
	cudaStream_t stream
) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	const int M = config_.block_size;

	ENGINE_ASSERT( embed_table.data != nullptr, "draft_backbone: no embedding table" );
	ENGINE_ASSERT( weights_loaded_, "draft_backbone: weights not loaded" );

	// The query block is forward-looking, not a window of history. Slot 0 is the anchor -- the last
	// confirmed token -- and slot i>0 holds the token the drafter already proposed for position
	// anchor+i, or mask_token_id where it has nothing yet ("Masked query slots are fed to the draft as
	// mask_token_id"). The reference pairs lattice step l with row l and anchor_token_ids at row 0, so
	// row l predicts position anchor+l+1 and the walk reads row l conditioned on step l-1's choice.
	//
	// Building the block from the last M real tokens instead made rows 1..M-1 predict tokens the
	// sequence already contains, so only step 0 could ever be accepted and everything past it was
	// structurally incapable of helping.
	int ids[M];
	ids[0] = anchor_token;
	// Every remaining slot is a mask token, every round. Upstream states the layout directly:
	// "Block input = [anchor, mask x (block_size-1)]; each remaining row predicts its own position".
	// Those slots mean "position not yet known" to a model trained that way, so feeding real tokens
	// there -- previously accepted drafts -- is off-distribution even though the information is true.
	for ( int i = 0; i < M - 1; ++i ) ids[1 + i] = config_.mask_token_id;

	CUDA_CHECK( cudaMemcpyAsync( d_draft_tokens_, &anchor_token, sizeof( int ), cudaMemcpyHostToDevice, stream ) );
	CUDA_CHECK( cudaMemcpyAsync( d_input_ids_, ids, M * sizeof( int ), cudaMemcpyHostToDevice, stream ) );

	// Context stage. The drafter's queries attend to K/V projected from the target's tapped states,
	// not just to their own block: with the context suppressed its hidden state is essentially
	// uncorrelated with the target's (cos ~ 0.05) and its top-16 candidates never contain the token
	// the target actually picks. Ingest only the positions this round adds, since the ring already
	// holds everything before ctx_ingested_.
	// The block_pos0 argument is the anchor token's absolute position (the caller passes the same pos it
	// gave the target's forward for that token), and the target produced tapped hidden states for
	// positions 0..=pos inclusive. Reading M-1 positions past that ingests 7 rows the target never wrote
	// -- zeros on a fresh ring, stale rows after a wrap -- as if they were context. anchor_pos was
	// therefore block_pos0 + M - 1, and every draft round attended over 7 garbage keys.
	const int anchor_pos = block_pos0;

	// Who owns the anchor position's K/V: the block, not the taps. Context covers 0..pos-1 and the
	// block contributes rows 0..M-1, so row 0 supplies the anchor's K/V from the drafter's own
	// embedding of it, matching update_kv_from_target, which fills 0..pos-1 and leaves the next
	// anchor's position to the block. Measured on the four coherence prompts: the drafter's top-1 is
	// the token the target picks 14/15 times this way, against 5/17 with the anchor taken from the taps.
	own_first_row_ = 0;
	int n_ctx = anchor_pos - ctx_ingested_;
	if ( n_ctx < 0 ) n_ctx = 0;
	if ( taps_cap > 0 && n_ctx > taps_cap ) {
		// More positions pending than the tap ring holds (a prompt longer than the ring): only the newest
		// taps_cap positions still exist (older slots were overwritten by the wrap) and the drafter's
		// window is no wider, so skip ahead and ingest [anchor_pos - taps_cap, anchor_pos). Clamping n_ctx
		// alone would read ring slots that now hold later positions and label them with the old ones.
		ctx_ingested_ = anchor_pos - taps_cap;
		n_ctx = taps_cap;
	}
	if ( n_ctx > 0 ) ctx_ingested_ += n_ctx;
	else n_ctx = 0;

	forward_backbone(
		embed_table, d_input_ids_, M,
		tapped_states, n_ctx, ctx_ingested_ - n_ctx, block_pos0,
		draft_hidden_, stream, taps_cap
	);
}

void DFlashSpeculator::project_gate( int rows, cudaStream_t stream ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	const int H = config_.hidden_size;
	const int sel_rank = config_.selector_rank;

	// gate = hidden_projection(hidden): a plain [selector_rank, hidden] FP16 matrix, so one row of the
	// drafter output gives one row of gate. This is the bilinear factor the walk needs; leaving it at
	// whatever the arena held was the last unwritten input on this path.
	if ( hidden_proj_w_.data == nullptr ) return;
	ENGINE_ASSERT( hidden_proj_w_.shape[0] == sel_rank && hidden_proj_w_.shape[1] == H,
		"project_gate: hidden_projection shape does not match selector_rank / hidden_size" );

	// The walk reads gate rows 1..block_size - 1 (step i scores candidate row i + 1 against gate row i + 1), so the
	// projection has to cover every block row; stopping at block_size - 1 left the last step on a stale row.
	rows = MIN( rows, config_.block_size );
	pod::TensorView h = pod::make_tensor_2d(
		draft_hidden_.ptr<half>(), pod::DType::FP16, rows, H );
	pod::TensorView g = pod::make_tensor_2d(
		const_cast<half*>( d_gate_ ), pod::DType::FP16, rows, sel_rank );
	dflash_f16_gemv_nt(
		hidden_proj_w_.ptr<const half>(), h.ptr<const half>(),
		g.ptr<half>(), rows, sel_rank, H, stream );
}

void DFlashSpeculator::draft_select(
	const float* vals,
	const int* ix,
	int rows,
	cudaStream_t stream
) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	rows = MIN( rows, config_.block_size - 1 );
	if ( vals == nullptr || ix == nullptr ) return;
	ENGINE_ASSERT( config_.version < 2 || ( pred_codebook_.data != nullptr && succ_codebook_.data != nullptr ),
		"draft_select: selector codebooks not loaded" );

	// Candidates come from block rows 1..M, not 0..M-1. Row 0 is the anchor and is never scored:
	// exllamav3's sample_from_state calls walk_block with state[:, 1:] and logits[:, 1:] ("The
	// generator passes state[:, 1:], a strided view for more than one row"), so walk_block's `hidden`
	// is already sliced and `gate[:, i]` is block row i+1. Step i therefore reads candidate row i+1
	// *and* gate row i+1, and both need the same one-row shift. Walking rows 0..M-1 puts every step
	// one position early.
	const int kk = config_.selector_top_k;
	if ( config_.version < 2 ) {
		// DFlash v1: no selector, every row's draft is the head's argmax
		dflash_argmax_draft( ix, kk, d_anchor_, d_draft_tokens_, rows, stream );
		return;
	}
	if ( books_sharded_ ) {
		// the rows every rank staged (book_stage), found through the ranks' local candidate ids in the merge staging
		WalkStage st;
		st.part_ix = merged_cand_indices_ptr( 0 );
		st.ranks = cand_ranks_;
		st.part_rows = config_.block_size;
		st.stage_rows = stage_rows_;
		st.row0 = 1;
		st.anchor_rank = anchor_rank_;
		dflash2_selector_walk( vals + kk, ix + kk, d_gate_ + config_.selector_rank, book_stage( 0 ), book_stage( 0 ), d_anchor_, d_draft_tokens_, d_conf_,
			1, rows, kk, config_.selector_rank, stream, &st );
		return;
	}
	dflash2_selector_walk(
		vals + kk, ix + kk, d_gate_ + config_.selector_rank,
		pred_codebook_.ptr<const half>(), succ_codebook_.ptr<const half>(),
		d_anchor_, d_draft_tokens_, d_conf_,
		1, rows, kk, config_.selector_rank, stream
	);
}

void DFlashSpeculator::stage_book_rows( const int* cand_idx, int anchor, cudaStream_t stream ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	ENGINE_ASSERT( books_sharded_ && pred_codebook_.data != nullptr, "stage_book_rows: the codebooks are not sharded" );
	dflash2_stage_book_rows( pred_codebook_.ptr<const half>(), succ_codebook_.ptr<const half>(), book_off_, book_cols_, cand_idx, stage_rows_ - 1, anchor,
		book_stage( 0 ), config_.selector_rank, stream );
}

void DFlashSpeculator::set_walk_anchor( int anchor, cudaStream_t stream ) {
	CUDA_CHECK( cudaSetDevice( device_ ) );
	CUDA_CHECK( cudaMemcpyAsync( d_anchor_, &anchor, sizeof( int ), cudaMemcpyHostToDevice, stream ) );
}

} // namespace engine::spec
