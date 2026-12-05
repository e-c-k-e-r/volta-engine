#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

// Looped-core adapters (docs: .agents/LOOPED_ADAPTERS.md). A model is cut into prelude [0, core_start), core [core_start, core_end) and coda [core_end, ...).
// The core runs `passes` times; pass 0 is the stock model, every extra pass p = 1 .. passes-1 enters the core through the workspace entry and runs the
// core's weights with the per-pass LoRAs. The coda runs once with its own LoRAs.
//
// Both published formats load into one canonical host form: per extra pass, everything folded (gate sums, tanh, LoRA scale and rank gates), weights as
// x @ W with W [in, out]. Host fp32 only: this is the loader and the reference math the device paths are tested against.
//   Flash-Next / Qwen4-35B-A3B: ckpt_final.safetensors + .json (alesha v3 schema, "gated_workspace"), folded for the requested pass count like export_mlx_serve_loop.py
//   DeepSeek-V4.1-Flash: a loop directory (loop.json, entry.safetensors, core/adapter.safetensors, coda/adapter.safetensors)
namespace engine::loop {

// How the entry mixes: Flat = one low-rank map over the hc streams concatenated (Flash-Next: 2*hc*H -> rank -> hc*H);
// PerStream = the same low-rank pair applied to each stream on its own (DeepSeek: 2*H -> rank -> H)
enum class EntryKind { Flat, PerStream };
// How LoopCD matches the RMS back: one RMS over all hc*H values of a row (Global) or one per stream (PerStream)
enum class CdMode { Global, PerStream };

using Floats = std::vector<float>;
using SharedFloats = std::shared_ptr<const Floats>;

struct Lora {
	int in = 0, out = 0, rank = 0;
	Floats a;                    // [in, rank]
	std::vector<Floats> b;       // [rank, out] with alpha / rank (and the pass's rank gate) folded in: one entry per extra pass 1 .. passes-1, or a single entry for every pass
	const Floats& b_for( int pass ) const { return b.size() == 1 ? b[0] : b[static_cast<size_t>( pass - 1 )]; }
};

struct EntryPass {
	SharedFloats a, b;           // Flat: a [2*hc*H, rank], b [rank, hc*H]; PerStream: a [2*H, rank], b [rank, H]
	Floats gs_tanh, gm;          // [hc*H]: tanh(state gate) and the mix gate of this pass (delta_rms_match: tanh of it)
};

struct Entry {
	EntryKind kind = EntryKind::Flat;
	int rank = 0;
	Floats norm_s, norm_a;       // [hc*H] zero-centered weights (norm = x * rsqrt(mean(x^2) + eps) * (1 + w)); empty: unweighted
	bool s_hat_mul_ref_rms = false;   // s_hat = ns * rms(anchor) (s_hat_mode mul_ref_rms, the v3 default); false: ns * (rms(anchor) / rms(ns)) (rms_match, DeepSeek)
	std::vector<EntryPass> pass;      // index p - 1
};

// Flash-Next's cross-pass mixer before core layer `layer`: delta = (norm(m) @ a) @ b, out = (1 + dkappa) * x + gamma * delta
// (delta_rms_match: gamma and dkappa hold their tanh, and delta is RMS matched to x per stream first)
struct Mixer {
	Floats norm;                 // [hc*H] zero-centered
	SharedFloats a, b;           // [hc*H, rank], [rank, hc*H]
	std::vector<Floats> gamma, one_plus_dkappa;   // per extra pass, [hc*H]
};

struct Adapter {
	std::string model;           // "qwen4_exp" / "deepseek_v41"
	int core_start = 0, core_end = 0;
	int passes = 2;
	int hc = 4, hidden = 0;
	float eps = 1e-6f;
	Entry entry;
	std::map<int, Mixer> mixers;                  // by core layer
	std::map<std::string, Lora> core;             // "layers.<id>.<site>", the extra passes only
	std::map<std::string, Lora> coda;             // "layers.<id>.<site>"
	bool coda_needs_loop = false;                 // the coda LoRAs act only when passes > 1 (DeepSeek); false: always (Flash-Next)
	bool delta_rms_match = false;                 // the entry's and the mixers' low-rank deltas are RMS matched per stream to the anchor / x before their gates
	float cd_omega = 0.0f;                        // LoopCD strength (0: off) and its reference: the first pass's exit or the previous pass's
	bool cd_ref_first = false;
	CdMode cd_mode = CdMode::Global;
	std::map<std::string, std::pair<std::vector<int>, Floats>> bridges;   // Flash-Next dflash_bridges.*: shape and values
	int stream_dim() const { return hc * hidden; }
};

// ckpt: the .safetensors; config: its .json (next to it, same stem). passes >= 1; the pass slots clamp like the reference (passes beyond the trained ones reuse the last)
bool load_qwen4_exp( const std::string& ckpt, const std::string& config, int passes, Adapter& out, std::string* err );
// dir: ckpt_final.safetensors + .json, or else the single version 3 .json (with its .safetensors) in it; *stem: the pair loaded (path without extension)
bool load_qwen4_exp_dir( const std::string& dir, int passes, Adapter& out, std::string* err, std::string* stem = nullptr );
// dir: loop.json, entry.safetensors, core/ and coda/ (adapter.safetensors)
bool load_deepseek_v41( const std::string& dir, int passes, Adapter& out, std::string* err );

// Debug: the extra passes become the identity (entry returns the anchor, mixers and core LoRAs do nothing; the coda's LoRAs stay unless they act only on looped runs): pass p >= 1 then recomputes pass 0
// and a looped run must give the passes == 1 result
void zero_extra_passes( Adapter& ad );

// ---- reference math over rows of fp32 streams [rows, hc*H] (host) ----

// out = anchor + tanh(gs) * (s_hat - anchor) + gm * delta, for extra pass p >= 1 (delta_rms_match: delta RMS matched to the anchor per stream)
void entry_apply( const Adapter& ad, int pass, const float* anchor, const float* s_prev, int rows, float* out );
// out = (1 + dkappa) x + gamma * ((norm(m) a) b) before core layer `layer` on extra pass p; layers without a mixer copy x
void mixer_apply( const Adapter& ad, int layer, int pass, const float* x, const float* m_source, int rows, float* out );
// y = (x a) b for the site at `pass` (core, pass >= 1) or the coda (pass ignored); returns false when the adapter has no such site; the caller adds y to the base output
bool lora_delta( const Lora& l, int pass, const float* x, int rows, float* y );
// LoopCD-Hidden before the coda: pushed = final + omega (final - ref), RMS matched back to `final`
void loop_cd( const Adapter& ad, const float* final_s, const float* ref_s, int rows, float* out );

// the pass slot of an extra pass p in a run of `passes` (Flash-Next's pass_indices): {p_eff, rem_eff}, clamped to the trained slots
struct PassSlots { int p_eff, rem_eff; };
PassSlots pass_slots( int pass, int passes, int max_passes, int max_trained_passes );

} // namespace engine::loop
