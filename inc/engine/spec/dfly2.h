#pragma once
// DFly2 block drafters (AngelSlim's GLM-5.3-Flash-DFly2-B6 and DS-V4.1-Flash-DFly2-B6): the checkpoint's settings and the tensors the layout
// expects of it. Host only. The two variants keep the same pieces (slot-0 fusion, draft layers over paired target layers, a per-slot hidden
// correction with a gated attention over the block) and differ in the attention flavor and the config schema, so one description serves both.
#include <cstdint>
#include <string>
#include <vector>

namespace engine::loader { class SafeTensorsRepo; }

namespace engine::spec {

struct DFly2Config {
	enum class Kind { GLM, DSV41 };
	Kind kind = Kind::GLM;

	// the dflash_config (GLM, in config.json's top level) / dfly_config (DS, top level) block
	int block_size = 0;                 // rows of a block: the anchor and block_size - 1 draft slots
	int mask_token_id = 0;
	bool causal_block = true;           // block rows see only earlier rows (GLM); DS reads the whole block
	std::vector<int> kv_layers;         // target layer whose KV cache each draft layer reads
	std::vector<int> index_layers;      // target layer whose indexer selection each draft layer reuses
	int index_topk = 0;                 // entries of that selection
	int local_window = 0;               // extra most-recent positions beside the selection (GLM: 0; DS: the sliding window)
	int corr_intermediate = 0;          // width of the hidden correction's SwiGLU
	int attentive_source = 0;           // draft layer whose paired target layer the correction's context read uses (resolved, 0-based)
	int max_block_slots = 16;           // rows of the gated block attention's bias tables

	// the drafter's own text geometry
	int layers = 0, hidden = 0, heads = 0, q_lora = 0, vocab = 0;
	int experts = 0, top_k = 0, moe_inter = 0, shared_experts = 1, hc_mult = 0, hc_iters = 0;
	float rms_eps = 0, hc_eps = 0, routed_scale = 1, swiglu_limit = 0;
	// GLM: NoPE MLA (latent kv_lora, per-head nope / value widths)
	int kv_lora = 0, nope = 0, v_dim = 0;
	// DSV4.1: latent MQA of head_dim, o_groups of o_lora, RoPE on the last rope_dim entries (YaRN)
	int head_dim = 0, o_groups = 0, o_lora = 0, rope_dim = 0, window = 0;
	double rope_theta = 0, rope_factor = 0, rope_beta_fast = 0, rope_beta_slow = 0;
	int rope_orig_len = 0;

	int mix() const { return ( 2 + hc_mult ) * hc_mult; }
	// rows the drafter's attention reads of one paired layer: the selection plus the window (DS), the selection and its pool tail (GLM)
	int context_rows() const { return index_topk + local_window; }
};

// Reads <dir>/config.json (either schema); false with *err set when it is not a DFly2 drafter or a value is out of range
bool read_dfly2_config( const std::string& dir, DFly2Config& out, std::string* err );

struct DFly2Tensor {
	std::string name;
	std::vector<int64_t> shape;
	bool optional = false;              // present in the checkpoints but unused by the layout (DS ffn.gate.bias_vl)
};

// Every tensor the drafter needs, in checkpoint names, with shapes as the checkpoint holds them. Experts: DS stores MXFP4 codes ([n, k / 2] I8)
// and E8M0 scales ([n, k / 32]); `experts` is the drafter's expert count per layer (DS: not in the config, read from the router's rows)
std::vector<DFly2Tensor> dfly2_tensors( const DFly2Config& c, int experts );

// Checks a checkpoint's tensors against dfly2_tensors: missing ones and shape mismatches are appended to *problems; also fills c.experts from
// the router for DS. Returns true when there are none.
bool dfly2_check_checkpoint( const std::string& dir, DFly2Config& c, std::vector<std::string>* problems );

} // namespace engine::spec
