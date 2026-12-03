#pragma once

// The DeepSeek-V4.1-Flash (deepseek_v41) training model over its EXL3 checkpoint, for the end-to-end tuning of the quantized tensors' scales
// (as engine/train/glm5_next.h's Model for GLM-5.3-Flash; .agents/DSV41_STAGEC_PLAN.md): a contiguous range of decoder layers on one device
// (and the head when the range ends the model), each layer's forward and its backward from the layer's input streams and lagged pre, the
// forward recomputed. Every EXL3 tensor's input and output scales are trainable as log deltas on the checkpoint's own (su = s0u e^au,
// sv = s0v e^av; the Engram projections excepted) and the RMSNorm weights (attn_norm, ffn_norm, q_norm, kv_norm, norm) as log deltas too;
// everything else is frozen. Streams are [rows, 4, hidden] FP32, the pre that collapses them [rows, 4], sequences from position 0.
//
// The layer (model.py Block.forward): the Engram gate on the streams first at its layers (engine/train/dsv41_misc.h; keys and values of the
// row's n-gram table rows through the frozen engram.wkv, from the tokens set_tokens gives), then the attention site (engine/train/dsv41_mhc.h:
// pre, post, comb from the streams), the attention's input the collapse of the streams with the PREVIOUS site's pre (pre_in: the layer
// before's ffn pre, the identity at layer 0) and attn_norm; the sparse attention with sink over the window and the compressed entries the
// teacher's indexer picked (engine/train/dsv41_attn.h, the picks from set_selection), the post step; the FFN site, the FFN's input the collapse
// with the attention site's pre and ffn_norm, the MoE (sqrt-softplus routing on the frozen router and gate.bias, the routed experts and the
// shared expert, both clamping before the SiLU), the post step; pre_out = the FFN site's pre. The head collapses with the last layer's pre,
// the final norm, head and the KL / TV to the teacher.
//
// Compressed KV: a kv source layer (2, 8, 14, 20) computes its entries from its own attention input (ratio 2: the softmax pool of the
// compressor's wkv over pairs, ratio 1: its wkv; then the compressor's norm and RoPE at j * ratio) and keeps them; the other layers with a
// ratio read them detached (no gradient into the source through them). The entries a row attends are the teacher's index source's picks
// (index_dump), held fixed: a layer reuses the picks of the nearest index source at or before it.
//
// Tensor parallel (ranks > 1, one Model per device and host thread, an NCCL communicator between them, the ranks calling in step): every
// rank holds its block of rows of the streams (rows / ranks of them, in rank order) and runs the per-position work on them (the Engram gate,
// the mHC sites and collapses, the shared expert, the head's norm); the sublayers see all rows through all-gathers and give partial sums back
// through reduce-scatters: the attention by heads (heads / ranks a rank, its o_groups / ranks wo_a groups, wo_b's rows of them), the routed
// experts by expert (a contiguous block per rank), the head by vocabulary. The scales of the tensors every rank holds stay identical (their
// gradients are summed before Adam); a rank's experts and wo_a groups are its own.
//
// The routed experts' codes (the bulk of the checkpoint) can stay in pinned host memory (set_expert_host): each layer's codes of this rank's
// experts are then copied to one of two device stages ahead of their use, the next layer's while the current one runs. The options,
// reports and optimizer are engine/train/moe_model.h's MoeModel, shared with GLM-5.3-Flash.
#include "engine/train/dsv41_attn.h"
#include "engine/train/dsv41_mhc.h"
#include "engine/train/dsv41_misc.h"
#include "engine/train/moe_model.h"
#include "engine/train/qwen4_exp.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::train::dsv41 {

using qwen4_exp::Dense;
using qwen4_exp::Teacher;
using qwen4_exp::Tuned;

struct Config {
	int hidden = 5120, hc = kHc, layers = 40;
	int heads = 64, head_dim = 512, rope_dim = 64, q_rank = 1280, o_rank = 1024, o_groups = 8, window = 128, index_topk = 512;
	int experts = 384, top_k = 6, inter = 2304, shared_inter = 2304;
	float route_scale = 1.5f, swiglu_limit = 10.0f;
	int vocab = 129280;
	float eps = 1e-20f, hc_eps = 1e-6f;
	int sinkhorn = 20;
	// RoPE: plain at rope_theta for the layers without compressed entries, YaRN at comp_theta for the others
	float rope_theta = 10000.0f, comp_theta = 160000.0f, rope_factor = 16.0f, beta_fast = 32.0f, beta_slow = 1.0f;
	int rope_original = 65536;
	std::vector<int> ratios;                            // compress_ratios of the decoder layers
	std::vector<int> kv_sources, index_sources, engram_layers;
	int engram_heads = 8, engram_dim = 256, engram_ngram = 4;
	bool read( const std::string& model_dir );          // config.json (text_config)
	int ratio( int layer ) const { return layer >= 0 && layer < static_cast<int>( ratios.size() ) ? ratios[layer] : 0; }
	// The kv / index source a layer with a ratio reads (the nearest at or before it), -1 for none
	int kv_source( int layer ) const;
	int index_source( int layer ) const;
	// The position of the layer's index source in index_sources (the selections' order), -1 for none
	int index_slot( int layer ) const;
	// The layer's position in engram_layers, -1 when it has no Engram
	int engram( int layer ) const;
};

class Model : public MoeModel {
public:
	Model();
	~Model();

	// Layers [first, last) of the checkpoint in dir on device, with workspace for up to max_rows rows; the head when last is the layer count.
	// A layer with compressed entries needs its kv source in the range. ranks > 1: rank of a tensor-parallel group (comm: its ncclComm_t)
	bool load( const std::string& dir, int first, int last, int device, int max_rows, int rank = 0, int ranks = 1, void* comm = nullptr );
	const Config& config() const { return cfg_; }
	bool has_head() const { return last_ == cfg_.layers; }

	// The token ids of the rows of the next layer calls (host, all rows: the sequences end to end, each from position 0), for the Engram
	// lookups (each rank its own rows' n-grams); kept until the next call
	void set_tokens( const int* ids, int rows );
	// The teacher's compressed-entry picks for the rows of the next layer calls (host [index sources][rows][index_topk], local entry ids
	// within the row's sequence, -1 unused: Selections::read), copied to the device
	void set_selection( const int* sel, int rows );

	// Layer L forward: ( x_out, pre_out ) = layer( x_in, pre_in ) over rows of seqs sequences of rows / seqs, each from position 0 (x_in,
	// x_out [rows / ranks, 4, hidden] and pre_in, pre_out [rows / ranks, 4]: the rank's rows; pre_in null: the identity, layer 0's). keep: the
	// sublayer outputs are kept for the layer's next backward, which then skips their recompute
	void forward( int L, const float* x_in, const float* pre_in, float* x_out, float* pre_out, int rows, bool keep = false, int seqs = 1 );
	// Its backward: dx_in (overwritten) and dpre_in (overwritten; null: not wanted) from dx_out and dpre_out (null: zero), the forward
	// recomputed from ( x_in, pre_in ); scale and norm gradients accumulate
	void backward( int L, const float* x_in, const float* pre_in, const float* dx_out, const float* dpre_out, float* dx_in, float* dpre_in, int rows,
		int seqs = 1 );
	// The head on the final streams x and the last layer's pre (the rank's rows): KL( teacher || model ) summed over all rows (returned; the
	// teacher's rows: all), and into tv_sum the total variation summed; with dx, the objective's gradient into dx and dpre (overwritten) and
	// the head's and the final norm's gradients
	double head( const float* x, const float* pre, int rows, const Teacher& t, float* dx, float* dpre, double* tv_sum = nullptr );

	// The tensors this rank holds (with ranks > 1: the shared ones, its own experts and wo_a groups; not the frozen Engram projections)
	std::vector<Tuned*> tensors();
	// The kept values (keep_best) as FP16: per tensor name its (input, output) scales
	void best_scales( std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out );

private:
	struct Impl;
	std::unique_ptr<Impl> p_;
	Config cfg_;
};

// The token embeddings of a DeepSeek-V4.1-Flash checkpoint (its BF16 table embed.weight, one copy per process)
class Embedding : public train::Embedding {
public:
	bool open( const std::string& model_dir ) { return train::Embedding::open( model_dir, "embed.weight" ); }
};

// The teacher pass's compressed-entry picks (the engine's index_dump of test_ppl --ids --seq S --chunk C over the training rows, several rows
// side by side one a slot): records int32 { layer, rows, slot, first position, topk } then rows x topk entry ids (-1 past the picks), one per
// index source per prefill chunk. A record of the first index source at slot 0, position 0 opens the next group of rows; a group's slot k is
// its k-th row. The file stays on disk: open() indexes it, read() takes a pass's rows.
class Selections {
public:
	// seq: the rows' length (the teacher's --seq)
	bool open( const std::string& path, const Config& c, int seq );
	int rows() const { return rows_; }
	// The picks of the sequences sqs end to end: out [index sources][sqs.size() * seq][topk], local entry ids; picks a row's position may not
	// see (entry j of a source with ratio r, position p: j < ( p + 1 ) / r) and positions no record covered are -1. Returns the count of
	// picks dropped as not visible
	long read( const std::vector<int>& sqs, std::vector<int>& out ) const;

private:
	struct Rec {
		int pos = 0, rows = 0;
		long long off = 0;   // file offset of the record's ids
	};
	std::string path_;
	int rows_ = 0, seq_ = 0, topk_ = 0;
	std::vector<int> sources_, ratios_;            // the index sources and their ratios
	std::vector<std::vector<Rec>> recs_;           // [row * sources + source slot]
};

} // namespace engine::train::dsv41
