#pragma once

// What volta_quantize does with a template checkpoint: its quantized tensors (a <base>.trellis with its width and codebook) and the Hessian
// that serves each, from an engine capture directory (test_ppl --calibrate with hessian_dir: L<layer>_s<site>_r<rank>.f32). The sites per
// model are those of the model pipelines (qwen4_exp, glm5_next, qwen3_5, deepseek_v41); a routed expert's down projection takes the Hessian of its own
// activation, computed from the route dump (expert_hessian.h).
#include <cstdint>
#include <string>
#include <vector>

namespace engine::tools::quant {

struct Model {
	std::string type;          // config.json model_type: qwen4_exp, glm5_next, qwen3_5, ...; nemochonk from a params.json
	int layers = 0;            // decoder layers (NemoChonk: sublayers)
	std::string pattern;       // NemoChonk's hybrid_layer_pattern
	int hidden = 0;            // the routed experts' input width (NemoChonk: the latent)
	int experts = 0;
	float swiglu_limit = 0.0f; // 0: none
	bool gated = true;         // routed experts with a gate (SwiGLU); false: up alone, then relu( c tanh( u / c ) )^2 with c = relu2_clamp (NemoChonk)
	float relu2_clamp = 0.0f;
	int o_groups = 0;          // DeepSeek-V4.1: output groups of wo_a (its slices)
	bool read( const std::string& template_dir );
};

struct PlanTensor {
	std::string base;          // template name without the .trellis suffix
	int code = 0;              // width code
	int cb = 0;                // 0 3INST, 1 mcg, 2 mul1
	int k = 0, n = 0;          // input and output size
	std::vector<std::string> hess;   // capture files (one, or one per rank of a row-parallel input: block diagonal); empty: none
	int down_layer = -1;       // routed expert down projection: the route-dump layer and expert whose activation gives the Hessian
	int down_expert = -1;
	std::string src_layer_prefix;    // for a down projection: the "<...>.mlp.experts" prefix of the expert's gate / up projections
	std::string src_gate, src_up;    // for a down projection: its expert's gate and up projections (empty: <src_layer_prefix>.<e>.gate_proj / up_proj)
	int gate_up_expert = -1;   // routed expert gate / up projection: its expert (affinity-weighted Hessians)
	int layer = -1;            // decoder layer (ordering), -1 none
};

// The capture files of a tensor of a model (empty when the capture has none); a routed expert down projection fills down_layer / expert
void hessian_sources( const Model& m, const std::string& hess_dir, int ranks, PlanTensor& t );

} // namespace engine::tools::quant
