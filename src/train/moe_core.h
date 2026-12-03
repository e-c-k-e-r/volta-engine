#pragma once

// The implementation the GLM-5.3-Flash and DeepSeek-V4.1-Flash training models share (engine/train/moe_model.h; each model's Impl derives
// from MoeCore and adds its layers): the device memory and the trainable values' pools, the loads of dense, trainable and EXL3 tensors with
// the exact reservations before them, the collectives of a tensor-parallel group, the scaled linears over views of a tensor, the routed
// experts (their codes staged from host memory, routed in groups of similar route counts) with the shared expert, the head's loss over this
// rank's vocabulary chunks, phase timing and the memory report.
#include "engine/train/moe_model.h"
#include "pools.h"
#include "engine/config.h"
#include "engine/core/arena.h"
#include "engine/loader/safetensors.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace engine::train {

// Rows r0 .. r0 + k and columns c0 .. c0 + n of a tensor (k, n < 0: to the end)
struct View {
	int r0 = 0, k = -1, c0 = 0, n = -1;
};

// The pool a tuned tensor's scales go to: shared (every rank holds the tensor; gradients summed over the ranks), own (this rank's alone:
// its experts, DeepSeek's wo_a groups), frozen (DeepSeek's Engram projections: never stepped)
enum class Kind { Shared, Own, Frozen };

// The routing score and where the routed experts clamp: GLM sigmoid with the clamp after the SiLU (glm5_moe.h), DeepSeek sqrt-softplus with
// the clamp before it (dsv41_misc.h); both select on score + bias and weigh by route_scale over the selected scores' sum
enum class Routing { Sigmoid, SqrtSoftplus };

// A MoE layer's FFN: the router [experts, hidden] and its selection bias, this rank's routed experts (indexed by expert, the others empty),
// the shared expert
struct Experts {
	const float *router = nullptr, *bias = nullptr;
	std::vector<Tuned> eg, eu, ed;
	float** etab = nullptr;            // device: per expert, (kind * 4 + q) * experts + e for kind gate / up / down and q su / sv / gu / gv
	Tuned sg, su, sd;
	size_t code_lo = 0, code_hi = 0;   // with host codes: the experts' codes' range of the host arena
};

struct MoeCore {
	MoeCore();
	~MoeCore();
	MoeCore( const MoeCore& ) = delete;
	MoeCore& operator=( const MoeCore& ) = delete;

	std::string who;                 // the model's name in failed checks ("glm5_next training model")
	// The shapes the shared parts read (set by the model's load)
	int hidden = 0, experts = 0, top_k = 0, inter = 0, shared_inter = 0, vocab = 0;
	float route_scale = 1.0f, swiglu_limit = 0.0f;
	Routing routing = Routing::Sigmoid;
	// A layer's FFN prefix ("model.language_model.layers.3.mlp") and the MoE tensors' names below it: the experts' gate / up / down
	// projections, the selection bias
	std::function<std::string( int )> ffn_prefix;
	const char* expert_kinds[3] = { nullptr, nullptr, nullptr };
	const char* bias_name = nullptr;

	int device = 0;
	cudaStream_t st = nullptr;
	std::unique_ptr<Blas> blas;
	engine::loader::SafeTensorsRepo repo;
	pod::MemoryArena arena{};        // codes, FP16 scales, the dense loads' room (with expert_host: the routed experts' codes elsewhere)
	pod::MemoryArena host_codes{};   // with expert_host: the routed experts' codes, pinned host memory
	bool expert_host = true;
	double expert_device_gib = 0.0;  // with expert_host: whole layers' codes kept on the device up to this size
	std::vector<bool> host_layer;    // per layer of the range: its experts' codes in host memory
	// Two device stages of one MoE layer's expert codes each (expert_host), copied on their own stream; ready: the copy landed, done: the last
	// layer call reading it finished
	struct Stage {
		char* base = nullptr;
		int layer = -1;
		cudaEvent_t ready = nullptr, done = nullptr;
	};
	Stage stage[2];
	cudaStream_t cst = nullptr;
	size_t stage_bytes = 0;
	int stage_last = 0;
	// A layer call's small tables (the routes, the decode jobs, the models' own) go to the device through mapped pinned memory and a kernel
	// (upload_words): a copy would wait on the copy engine behind the stage copy of the next layer's codes. The offset restarts at each layer
	// call (begin_call: the previous call's uploads were read, its routed experts synchronized after its last upload)
	char* up_host = nullptr;
	size_t up_cap = 0, up_off = 0;
	void upload( const void* src, size_t bytes, void* dst );
	Pool state;                      // the FP32 dense copies, the expert tables, the kept sublayer outputs, the models' own buffers
	size_t dense_bytes = 0, kept_bytes = 0;
	Workspace ws;
	ParamPool shared_p;              // the scales of the tensors every rank holds
	ParamPool own_p;                 // the scales of this rank's own tensors (its experts, DeepSeek's wo_a groups)
	ParamPool frozen_p;              // the scales never stepped (DeepSeek's Engram projections; unused by GLM)
	ParamPool norm_p;                // the norm weights (s0: the checkpoint's, a: log deltas, s: current)
	const char* own_label = "own";   // the own pool's name in the memory report
	std::vector<Dense> dense_t;
	bool train_norms = true;
	bool keep_outputs = true;
	bool opt_host = false;
	int opt_bits = 32;
	int first = 0;
	int rank = 0, ranks = 1;
	void* comm = nullptr;
	int e0 = 0, e1 = 0;              // this rank's experts
	std::vector<Experts> moe_l;      // per layer of the range: its MoE FFN (empty for a dense one)
	float *fnorm = nullptr, *g_fnorm = nullptr;
	Tuned lm;
	bool head = false;
	int max_rows = 0;
	int seqs = 1;                    // the current layer call's sequences
	bool frozen = false;
	bool fp16 = true;
	bool timing = false;
	float tv_weight = 0.0f;          // the head's objective ( 1 - w ) KL + w TV
	std::map<std::string, double> times;
	std::chrono::steady_clock::time_point t_mark;
	std::vector<std::vector<int>> last_ids;
	static constexpr int kLmChunk = 8192;
	static constexpr int kGroupExperts = 8;   // routed experts per group (their decoded cores: 8 x 3 x hidden x inter)
	static constexpr int kGroupRows = 4096;

	// ---- timing ----
	void phase( const char* name );
	void mark_start();

	// ---- collectives (ranks > 1), the time of each counted as comm rather than the phase around it ----
	template <class F>
	void collective( F&& f ) {
		if ( !timing ) {
			f();
			return;
		}
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		const auto t0 = std::chrono::steady_clock::now();
		f();
		CUDA_CHECK( cudaStreamSynchronize( st ) );
		const auto t1 = std::chrono::steady_clock::now();
		times["comm (and waits for the other ranks)"] += std::chrono::duration<double>( t1 - t0 ).count();
		t_mark += t1 - t0;
	}
	// All ranks' blocks of per_rank values (a row-sharded [rows / ranks, cols]) as one [ranks * per_rank] in rank order
	const float* gather( const float* mine, size_t per_rank );
	// The rank's block of the sum over the ranks of a [ranks * per_rank] partial
	float* reduce_rows( float* part, size_t per_rank );
	void sum_ranks( float* buf, size_t n );
	void bcast_ints( int* buf, size_t n );

	// ---- loading ----
	// ranks > 1 needs an NCCL build (logged when not)
	static bool tp_supported( int ranks );
	// The common start of a load (after the model's checks): the device, the stream, the cuBLAS handle, the checkpoint, the range and this
	// rank's experts
	bool open( const std::string& dir, int first_layer, int last_layer, int n_layers, int dev, int rows, int rank_, int ranks_, void* comm_ );
	// With expert_host, the MoE layers whose codes stay on the device: up to expert_device_gib of them, spread evenly (MoE layer i of M of them
	// is resident when floor( ( i + 1 ) R / M ) passes an integer); moe_layers: the range's MoE layers, what: their name in the log line
	void plan_host_layers( int last_layer, const std::vector<int>& moe_layers, const char* what );
	// Exact reservations from the checkpoint's tensors. The arena: the range's EXL3 tensors (codes, FP16 scales, tile starts and gains; of the
	// experts this rank's share, their codes in the host arena with expert_host) and room for the largest dense tensor's FP32 load (rewound
	// after its copy). The state pool: the dense copies, the kept sublayer outputs, the expert tables and the models' extra. The scale pools:
	// every tuned tensor's two vectors, the norm weights
	struct Reserve {
		MoeCore& m;
		size_t codes = 0, host = 0, dense = 0, dense_max = 0, extra = 0;
		size_t n_shared = 0, n_own = 0, n_frozen = 0, n_norm = 0;
		static size_t al( size_t b ) { return ( b + 255 ) / 256 * 256; }
		static size_t r4( size_t n ) { return ( n + 3 ) / 4 * 4; }
		size_t numel( const std::string& name ) const;
		void linear( const std::string& base, Kind kind, bool on_host = false );
		void dense_w( const std::string& name, size_t kept );
		void dense_w( const std::string& name ) { dense_w( name, numel( name ) ); }
		void norm( const std::string& name );
		// Layer L's MoE FFN (on_host: its experts' codes in host memory)
		void moe( int L, bool on_host );
	};
	// The arena, the host codes' arena, the state pool and the scale pools from the reservations (frozen: with the frozen pool)
	bool allocate( const Reserve& r, bool with_frozen );
	// A dense tensor as FP32 in the state pool: blocks of its rows (first row, rows; a 1-D tensor's rows are its values) end to end, or
	// with none the whole tensor (its load into the arena only the copy's source: the arena is rewound after)
	const float* dense( const std::string& name, const std::vector<std::pair<size_t, size_t>>& blocks = {} );
	int rows_of( const std::string& name ) const;
	// A trainable dense tensor in pool P: its current values (returned; the checkpoint's become the pool's reference after the
	// load), its gradient into *grad
	float* pooled( ParamPool& P, const std::string& name, float** grad );
	float* norm_weights( const std::string& name, float** grad ) { return pooled( norm_p, name, grad ); }
	ParamPool& pool_of( Kind kind ) { return kind == Kind::Own ? own_p : kind == Kind::Frozen ? frozen_p : shared_p; }
	// An EXL3 tensor with its scales in kind's pool; host: a routed expert's codes go to the host arena
	Tuned tuned( const std::string& name, Kind kind, bool host = false );
	// Layer L's MoE FFN (its experts' codes in host memory per host_layer)
	Experts load_moe( int L );
	// The end of a load: the head's tensors (fnorm, lm named), the stages, the pools' reference values, the workspace
	void finish_load( const std::string& fnorm_name, const std::string& lm_name, int rows, int flat );

	// ---- scaled linears ----
	View whole( const Tuned& t, View v ) const {
		if ( v.k < 0 ) v.k = t.k - v.r0;
		if ( v.n < 0 ) v.n = t.n - v.c0;
		return v;
	}
	// The core of t (unit scales) over the view into T [k, n], FP16 with fp16 (the buffer sized for floats either way), else FP32
	void decode( const Tuned& t, float* T, const View& v );
	ScaledLinear sl( Tuned& t, const float* T, const View& v );
	// Y = X W_t over the view (X [rows, k], Y [rows, n]), Z kept for the backward; T [k, n] decoded here
	void lin_fwd( Tuned& t, float* T, const float* X, int rows, float* Z, float* Y, View v = {} );
	void lin_bwd( Tuned& t, const float* T, const float* X, const float* Z, const float* dY, int rows, float* dX, bool add, View v = {} );
	// Y = down( act( X gate ) ( X up ) ) on rows of this rank (Y overwritten), with dY its backward into dX (+=): GLM's dense MLP and the
	// shared expert (the clamp before the SiLU)
	void mlp( Tuned& g, Tuned& u, Tuned& d, const float* X, int rows, float* Y, const float* dY, float* dX, int inter );

	// ---- the expert stages ----
	// The stage holding layer li's codes; when none does, the copy into one started (the stage other than avoid's, else the one used less
	// recently)
	int stage_load( int li, int avoid );
	// At a layer call's start: the stage of layer li's codes (-1: on the device or not a MoE layer) and the copy of the MoE layer expected
	// next (next, -1: none) started
	int stage_start( int li, int next );
	// Before the routed experts: the stream waits for the stage's copy
	void stage_wait( int b );
	// The next MoE layer of the range with its codes in host memory from li in direction dir (-1: none)
	int next_moe( int li, int dir ) const;
	// A routed expert projection's codes as the decode reads them: in the stage sb (host codes), else where they were loaded
	const void* codes( const Experts& x, const Tuned& t, int sb ) const;

	// ---- a layer call ----
	// Its start: the checks, the sequences, a fresh workspace and upload room; then the stage of layer li's codes: the forward goes on to the
	// next MoE layer (after the range's last, the backward of the same layer when kept, else the next pass's first), the backward back to the
	// one before (returned: the stage, -1 for none)
	void begin_call( int T, int n_seqs );
	int stage_call( int li, bool bwd, bool keep );
	// The router and this rank's routed experts of layer li on a [T, hidden] (all rows) -> y [T, hidden], with ranks > 1 the rank's partial
	// sum (y: overwritten, null: not wanted); with dy (all rows), the backward into da (+=, partial) after the forward (sb: the stage of their
	// codes, -1: none)
	void moe( int li, int sb, const float* a, int T, float* y, const float* dy, float* da );
	// The MoE FFN's output on the rank's rows: the routed experts on aF (all rows) reduced over the ranks plus the shared expert on aF_l (the
	// rank's rows)
	float* ffn_forward( int li, int sb, const float* aF, const float* aF_l, int T );
	// Its backward from dyF_l (the rank's rows; dyF: all rows): returns the rank's rows of the gradient into aF; *yF null on entry (no kept
	// output): the forward's output into it
	float* ffn_backward( int li, int sb, const float* aF, const float* aF_l, int T, const float* dyF, const float* dyF_l, float** yF );

	// ---- the head ----
	// Its start: the checks, a fresh workspace
	void head_begin( int rows );
	// The loss over this rank's vocabulary columns (in chunks) of lm on the final normed rows hn (all rows): KL( teacher || model ) summed over
	// all rows (returned), the total variation summed into tv_sum; with dhn, the objective's gradient's rank rows into *dhn (summed over the
	// ranks) and lm's scale gradients
	double vocab_loss( const float* hn, int rows, const Teacher& t, double* tv_sum, float** dhn );

	// ---- the optimizer, the kept values, the reports ----
	void zero_grads();
	void adam( const AdamOptions& o, int step, float grad_scale );
	void keep_best();
	void best_scales( const std::vector<Tuned*>& tensors, std::vector<std::pair<std::string, std::pair<std::vector<uint16_t>, std::vector<uint16_t>>>>& out );
	void best_dense( std::vector<std::pair<std::string, std::vector<uint16_t>>>& out );
	std::string timing_report( bool reset );
	std::string memory_report() const;
	// The tuned tensors of layer li's MoE FFN as the models' tensors() list them: the shared expert's, the routed experts' by kind
	void shared_tensors( int li, std::vector<Tuned*>& v );
	void routed_tensors( int li, std::vector<Tuned*>& v );
};

} // namespace engine::train
