#pragma once

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/backend/types.h"
#include <cstdint>
#include <cstddef>

namespace engine::comm {

// The most one all_reduce call takes (rows x width x 2 bytes; a larger tensor goes in row ranges), one staging slot.
static constexpr size_t kAllReduceBytes = 6 * 1024 * 1024;
// Staging bytes per device the mesh needs: 16 slots (4 stages x 4 ranks).
static constexpr size_t kMeshStagingBytes = 16 * kAllReduceBytes;

struct CollectiveRing {
	int   rank;
	int   nranks = ENGINE_NUM_GPUS;   // 2 or 4
	void* peer_ptrs[ENGINE_NUM_GPUS];
	void* sync_flags[ENGINE_NUM_GPUS]; // flag pages; sequence counter is device-resident (graph-safe)

	void init( int local_rank, int ranks, void* const peer_staging[ENGINE_NUM_GPUS], void* const peer_flags[ENGINE_NUM_GPUS] );

	void all_reduce_rms_norm(
		pod::TensorView& x,
		pod::TensorView& residual,
		const pod::TensorView& weight,
		float eps,
		backend::stream_t stream = nullptr,
		float constant_bias = 1.0f,
		pod::TensorView* out = nullptr
	);

	void all_reduce(
		pod::TensorView& x,
		backend::stream_t stream = nullptr
	);

	// Row ownership (prefill): rank q owns rows [q * per, q * per + per) (the last rank the rest). reduce_scatter_rows: a rank's own rows of x [rows, hidden]
	// become the sums over the ranks (the other rows are left as they were); all_gather_rows: every rank receives the owners' rows of buf (row_bytes each)
	void reduce_scatter_rows( pod::TensorView& x, int per, backend::stream_t stream = nullptr );
	void all_gather_rows( void* buf, size_t row_bytes, int rows, int per, backend::stream_t stream = nullptr );

	// Flash-Next decode: y = all_reduce(y), then the gated add x[r, s, :] += post[r, s] * y[r, :] over the fp32 streams x [rows, hc, hidden]
	// and the next site's per-stream norm normed[r, s, :] = x * rsqrt(mean(x^2) + eps) * (1 + norm_w[s, :]) (what GatedResidual::apply and
	// ::norm do one after the other), in the one kernel that reduces y. hc is 4; y is not written back.
	// With `addend` (this rank's shared expert output [rows, hidden]) and `addend_gate` [rows], the rank contributes y + gate * addend.
	// GLM decode (hyper-connections): y = all_reduce(y), then the post-step x[r, h, :] = post[r, h] * y[r, :] + sum_g comb[r, g, h] * x[r, g, :] over the fp32 streams
	// x [rows, 4, hidden] (what HyperConnection::update does after the reduction, bit for bit), in the one kernel that reduces y. y is not written back.
	void all_reduce_hc_apply(
		pod::TensorView& y,
		float* streams,
		const float* post,
		const float* comb,
		backend::stream_t stream = nullptr
	);
	// GLM decode at tp 4 (hidden 4096, up to pod::MAX_BATCH rows): all_reduce_hc_apply, then the next sublayer's HyperConnection::collapse_norm over
	// the new streams (its fn, base, scale and norm weight; post and comb become the next site's), in one kernel and bit-identical to the pair.
	// Returns false (nothing launched) when the shape or the configuration does not fit.
	bool all_reduce_hc_collapse_norm( pod::TensorView& y, float* streams, float* post, float* comb, const float* fn, const float* base, const float* scale,
		const backend::half_t* norm_w, backend::half_t* norm_out, float* inv_rms, float* mix_logits, float* pre, int sinkhorn_iters, float hc_eps, float norm_eps,
		float norm_bias, backend::stream_t stream = nullptr );
	// DeepSeek-V4.1 decode at tp 4 (hidden 5120, up to pod::MAX_BATCH rows): all_reduce_hc_apply, then the next sublayer's
	// HyperConnection::collapse_lagged_norm over the new streams (its fn, base, scale and norm weight, the input collapsed with pre_in, the new pre
	// into pre; post and comb become the next site's, post scaled by post_scale), in one kernel and bit-identical to the pair. Returns false
	// (nothing launched) when the shape or the configuration does not fit.
	bool all_reduce_hc_lagged_norm( pod::TensorView& y, float* streams, float* post, float* comb, const float* fn, const float* base, const float* scale,
		const float* pre_in, const backend::half_t* norm_w, backend::half_t* norm_out, float* inv_rms, float* mix_logits, float* pre, int sinkhorn_iters,
		float hc_eps, float norm_eps, float post_scale, backend::stream_t stream = nullptr );

	void all_reduce_gated_norm(
		pod::TensorView& y,
		float* streams,
		const float* post,
		const backend::half_t* norm_w,
		float* normed,
		int hc,
		float eps,
		backend::stream_t stream = nullptr,
		const backend::half_t* addend = nullptr,
		const float* addend_gate = nullptr
	);

	// qwen4_exp's decode / verify site in one kernel at tp 4 (rows <= 32): y = all_reduce( y + addend_gate * addend on rank 0 ), x[:, s, :] +=
	// post[:, s] * y, normed = RMSNorm( x[:, s, :] ) * ( 1 + norm_w[s] ), then GatedResidual::mix's t, post (overwritten) and mixed, each rank
	// computing a quarter of the down projection's columns and of the up-mix's hidden columns and exchanging them (scratch: hc_site_scratch_floats;
	// prof: phase timestamps of blocks 0 and last, 32 words)
	bool hc_site_fits( int rows, int hidden, int rank_total ) const;
	static size_t hc_site_scratch_floats( int rows, int hidden, int rank_total );
	void hc_site( const backend::half_t* y, const backend::half_t* addend, const float* addend_gate, float* streams, float* post, const backend::half_t* norm_w,
		const backend::half_t* down, const backend::half_t* inject, const backend::half_t* up, backend::half_t* mixed, float* scratch, int rows, int hidden,
		int rank_total, float eps, backend::stream_t stream = nullptr, unsigned long long* prof = nullptr );

	// Gemma 4 (sandwich norms, fp32 residual): y = all_reduce(y), then resid = ( resid + RMSNorm( y ) * ( w_post + bias ) ) * scale (what
	// Elementwise::add_normed does after the reduction) and, with w_next, out = RMSNorm( resid ) * ( w_next + bias ) for the next sublayer, in the
	// one kernel that reduces y. y is not written back.
	void all_reduce_normed_add(
		pod::TensorView& y,
		pod::TensorView& resid,
		const pod::TensorView& w_post,
		float scale,
		const pod::TensorView* w_next,
		pod::TensorView* out,
		float eps,
		float constant_bias = 0.0f,
		backend::stream_t stream = nullptr
	);
};

void init_4gpu_mesh(
	CollectiveRing rings[ENGINE_NUM_GPUS],
	void* staging_ptrs[ENGINE_NUM_GPUS],
	void* flag_ptrs[ENGINE_NUM_GPUS],
	size_t staging_bytes = kMeshStagingBytes,
	int ranks = ENGINE_NUM_GPUS
);

void destroy_4gpu_mesh(
	void* staging_ptrs[ENGINE_NUM_GPUS],
	void* flag_ptrs[ENGINE_NUM_GPUS]
);

} // namespace engine::comm
