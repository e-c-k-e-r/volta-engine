#pragma once

// Training forms of DeepSeek-V4.1-Flash's attention core (see .agents/DSV41_STAGEC_PLAN.md), FP32 on the caller's stream, following DeepSeek's
// own model code (tests/tools/dsv41/model.py: precompute_freqs_cis, apply_rotary_emb, get_window_topk_idxs, Compressor; kernel.py: sparse_attn).
//
// Rows are positions of sequences laid end to end: row r of a sequence starting at row s0 has position pos[r] = r - s0 in its sequence. The
// helpers below build the per-row and per-entry maps from the sequence lengths. Compressed entries of every sequence are laid end to end too
// (sequence by sequence, floor( len / ratio ) each: a trailing partial group makes no entry), entry j of its sequence at RoPE position j ratio.
//
// Vectors are D wide (D = 512 in the model, any multiple of 64 up to 512 here) with the rotary part on the last R dims (R = 64), adjacent pairs
// ( x_{2i}, x_{2i+1} ) of that part rotated as complex numbers by pos * freq_i. Queries / outputs are [rows, heads, D] (heads = the caller's
// local heads), window keys kv [rows, D] (K = V: one shared head), compressed entries comp [n_comp, D].
#include "engine/backend/types.h"
#include <cstddef>
#include <vector>

namespace engine::train::dsv41 {

// ---- maps ----

// Per-row and per-entry maps of sequences of lengths lens laid end to end (ratio 0: no compressed entries)
struct SeqMap {
	std::vector<int> pos;          // [rows]: position of the row in its sequence
	std::vector<int> comp_base;    // [rows]: global id of its sequence's compressed entry 0 (local entry id + this = global id)
	std::vector<int> comp_row;     // [n_comp]: the entry's first row (its group is rows comp_row .. comp_row + ratio - 1)
	std::vector<int> comp_pos;     // [n_comp]: the entry's index j in its sequence (RoPE position j * ratio)
};
SeqMap seq_map( const std::vector<int>& lens, int ratio );

// Compressed entry j (in its sequence) is visible to the query at position p when j < ( p + 1 ) / ratio (model.py _compress_kv: compress_len)
inline bool comp_visible( int j, int p, int ratio ) { return j < ( p + 1 ) / ratio; }

// The window lists [rows, window] (int32, -1 unused): slot w of row r = the global row of position max( p - window + 1, 0 ) + w of r's sequence,
// -1 past p (get_window_topk_idxs at start_pos 0, padded to window slots); pos [rows] on the device
void window_index( const int* pos, int rows, int window, int* idx, backend::stream_t stream );
// Local compressed picks [rows, n] (ids within the row's sequence, -1 unused) to global entry ids in place: idx += base[row] where idx >= 0
void comp_index_globalize( int* idx, int rows, int n, const int* base, backend::stream_t stream );

// ---- RoPE ----

// The table of precompute_freqs_cis( R, max_pos, original_len, base, factor, beta_fast, beta_slow ) as [max_pos, R / 2, 2] FP32 ( cos, sin ),
// freqs and pos * freq in FP32 as the reference (cos / sin of the FP32 angle rounded from double). original_len 0: plain (no YaRN). The model:
// plain base 10000 (ratio 0 layers), YaRN base 160000, factor 16, original_len 65536, beta_fast 32, beta_slow 1 (ratio > 0 layers)
std::vector<float> rope_table( int R, int max_pos, float base, int original_len = 0, float factor = 1.0f, float beta_fast = 0.0f, float beta_slow = 0.0f );

// y = x with the last R dims of each of the n * heads D-wide vectors rotated by position pos[i] * pos_mul (pos [n] on the device, i the vector's
// row): ( y0, y1 ) = ( x0 c - x1 s, x0 s + x1 c ), inverse: the conjugate rotation (apply_rotary_emb inverse=True, used on the attention output).
// x [n, heads, D]; y may alias x (the other dims are copied when it does not). table: rope_table's layout, pos * pos_mul < its max_pos
void rope_forward( const float* x, float* y, int n, int heads, int D, int R, const int* pos, int pos_mul, const float* table, bool inverse,
	backend::stream_t stream );
// Its backward: dx = the transposed rotation of dy (= rope_forward with !inverse), OVERWRITTEN; dx may alias dy
void rope_backward( const float* dy, float* dx, int n, int heads, int D, int R, const int* pos, int pos_mul, const float* table, bool inverse,
	backend::stream_t stream );

// ---- sparse attention with sink (kernel.py sparse_attn) ----

// Keys come from two sources through two index lists per row (int32, -1 unused, any order, duplicates allowed and counted twice as sparse_attn
// does): idx_win [rows, n_win] global rows of kv (the window: window_index), idx_comp [rows, n_comp] global entries of comp (the picked
// compressed entries; n_comp 0 for layers without them, comp / idx_comp then unused). For query row r, head h:
//   s_k = scale q_h . key_k over the listed keys, m = max( max( max_k s_k, -1e30 ), sink[h] ), den = sum_k exp( s_k - m ) + exp( sink[h] - m ),
//   o_h = sum_k exp( s_k - m ) / den key_k, lse[r, h] = m + log( den ) (a row with no key: o = 0, lse = sink)
// q / o [rows, heads, D], sink [heads], lse [rows, heads] (kept for the backward), scale = D^-0.5 in the model. heads any count (16 at a time),
// n_win + n_comp up to ~1000 keys at D 512 (shared memory: the scores of 16 heads).
struct AttnArgs {
	const float* q = nullptr;
	const float* kv = nullptr;
	const float* comp = nullptr;
	const int* idx_win = nullptr;
	const int* idx_comp = nullptr;
	const float* sink = nullptr;
	int rows = 0, heads = 0, D = 512, n_win = 0, n_comp = 0;
	float scale = 0.0f;
};
void attn_forward( const AttnArgs& a, float* o, float* lse, backend::stream_t stream );
// Its backward from dout [rows, heads, D] at the forward's o and lse: dq [rows, heads, D] OVERWRITTEN; dkv [rows of kv, D], dcomp [n_comp
// entries, D] and dsink [heads] += (each optional: null skips it). dkv / dcomp / dsink take float atomics, so their summation order (last bits)
// varies run to run.
void attn_backward( const AttnArgs& a, const float* o, const float* lse, const float* dout, float* dq, float* dkv, float* dcomp, float* dsink,
	backend::stream_t stream );

// ---- compressor pooling (model.py Compressor.forward, start_pos 0, ratio > 1) ----

// c[j][d] = sum_t softmax_t( gate[row_j + t][d] ) kv[row_j + t][d], t < ratio (softmax over the group, per channel); kv / gate [rows, D],
// comp_row [n_comp] (SeqMap::comp_row) on the device, c [n_comp, D] overwritten
void pool_forward( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, float* c, backend::stream_t stream );
// Its backward from dc [n_comp, D]: dkv, dgate [rows, D] += (rows in no group get nothing)
void pool_backward( const float* kv, const float* gate, const int* comp_row, int n_comp, int D, int ratio, const float* dc, float* dkv, float* dgate,
	backend::stream_t stream );

} // namespace engine::train::dsv41
