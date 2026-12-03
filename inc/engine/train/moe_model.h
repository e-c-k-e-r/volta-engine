#pragma once

// What the GLM-5.3-Flash and DeepSeek-V4.1-Flash training models (engine/train/glm5_next.h, engine/train/dsv41.h) share: the options, the
// reports, the optimizer and the kept values of a range of layers on one device (tensor parallel: a rank's share of them), every EXL3 tensor's
// input and output scales trainable as log deltas on the checkpoint's own and the norm weights as log deltas too; and the token embeddings of
// a checkpoint. The models' layers, heads and loading are their own (MoeModel holds no layer code).
#include "engine/train/qwen4_exp.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::train {

using qwen4_exp::Dense;
using qwen4_exp::Teacher;
using qwen4_exp::Tuned;

struct MoeCore;

class MoeModel {
public:
	MoeModel( const MoeModel& ) = delete;
	MoeModel& operator=( const MoeModel& ) = delete;

	int first() const { return first_; }
	int last() const { return last_; }
	int device() const { return device_; }
	int rank() const { return rank_; }
	int ranks() const { return ranks_; }
	backend::stream_t stream() const;

	// The head's objective: ( 1 - w ) KL + w TV (0, the default: the KL alone; 1: the total variation, which the acceptance rate measures)
	void set_tv_weight( float w );

	// Routing held fixed at the selection of each layer's last call (for gradient checks across a perturbation; the weights still follow
	// the logits); off: every call selects
	void freeze_routing( bool on );
	// Layer L's routed experts of its last call: rows x top_k ids (host)
	const std::vector<int>& selection( int L ) const;

	// The trainable tensors' products on the tensor cores (the default: FP16 cores, activations and gradients rounded to FP16 per row at a
	// power-of-two scale, FP32 accumulation; everything else FP32), or off: FP32 products
	void set_fp16( bool on );
	// The routed experts' codes in pinned host memory (before load; on by default), each MoE layer's codes of this rank's experts copied to
	// one of two device stages ahead of their use, the next layer's while the current one runs; off: on the device. With device_gib > 0,
	// whole MoE layers' codes of this rank stay on the device up to that size (spread evenly over the layers, so that the staged layers'
	// copies overlap with the resident ones' work)
	void set_expert_host( bool on, double device_gib = 0.0 );

	// Phase timing (synchronizes the stream at every phase boundary): on, the seconds per phase accumulate until reported and reset
	void set_timing( bool on );
	std::string timing_report( bool reset = true );
	// The device memory by component
	std::string memory_report() const;

	// The trainable dense tensors (the norm weights; every rank holds them all)
	std::vector<Dense*> dense_tensors();
	// The norm weights trained along with the scales (on by default); off: their gradients are computed but not applied
	void set_train_norms( bool on );
	// Room for every layer's kept sublayer outputs (before load; on by default): off, a kept forward keeps nothing and the backward
	// recomputes the sublayers
	void set_keep_outputs( bool on );
	// Where Adam's state lives (before load): on the device (the default) or with host, in pinned host memory (qwen4_exp::Model::set_optimizer)
	void set_optimizer( bool host, int moment_bits );
	void zero_grads();
	// Adam on every tensor's log deltas and the norm weights' log deltas from the accumulated gradients (times grad_scale; the shared tensors'
	// and the norms' summed over the ranks first), then the current values. The norm weights are plain (no 1 + w), of very different sizes:
	// log deltas give each the same relative change
	void adam( const AdamOptions& o, int step, float grad_scale );
	// The current values kept as the best, and the kept ones at the end as FP16: per norm weight name its values (the scales: the models'
	// best_scales)
	void keep_best();
	void best_dense( std::vector<std::pair<std::string, std::vector<uint16_t>>>& out );

protected:
	MoeModel() = default;
	~MoeModel() = default;
	MoeCore* core_ = nullptr;   // the model's implementation
	int first_ = 0, last_ = 0, device_ = 0, rank_ = 0, ranks_ = 1;
};

// The token embeddings of a checkpoint (its BF16 table in host memory, one copy per process): rows as FP32
class Embedding {
public:
	Embedding();
	~Embedding();
	// The table tensor of the checkpoint in model_dir
	bool open( const std::string& model_dir, const std::string& tensor );
	int hidden() const;
	// out [n, hidden] host FP32 rows of the tokens ids
	void rows( const int* ids, int n, float* out ) const;

private:
	struct Impl;
	std::unique_ptr<Impl> p_;
};

} // namespace engine::train
