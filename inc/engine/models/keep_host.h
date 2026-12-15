#pragma once

#include "engine/core/arena.h"
#include "engine/core/batch.h"
#include "engine/backend/types.h"
#include <cstdint>
#include <vector>

namespace engine::models {

// Per-request expert pruning (option keep; KEEP, arXiv 2611.36547) on one rank. A prompt's rows route on every expert while each MoE layer counts
// the experts they chose (per slot); select() then ranks the experts by the counts times the layer's predictor (an E x E matrix fitted offline by
// tests/tools/keep_fit.py) and keeps the best (1 - keep_sparsity) share: the slot's later rows (decode and verify) route only among those until
// clear() (the next prompt) or reset(). Every rank routes the same rows the same way, so their counts and sets agree without a broadcast. A model
// owns one, calls init() while it allocates (nothing is allocated, and on() is false, while the option is off) and passes mask(), counts() and
// active() to its router, which selects in the set and counts a prompt row's routes in the same launch.
class KeepHost {
public:
	bool on() const { return counts_ != nullptr; }
	// groups > 1: the experts split into that many equal contiguous groups (the ranks' experts) and every group keeps its share of the set, at
	// any residency: each rank's resident slots hold its part, and a run with every expert resident routes as one with only the set resident
	void init( pod::MemoryArena& arena, int num_layers, int num_experts, int top_k, int slots, int rank, int groups = 1 );
	// The router's set words of `layer` for slot 0 (slots mask_stride() words apart), nullptr while off or outside the stack's layers
	const uint32_t* mask( int layer ) const { return on() && layer >= 0 && layer < layers_ ? mask_ + static_cast<size_t>( layer ) * words_ : nullptr; }
	int mask_stride() const { return layers_ * words_; }
	// The route counts of `layer` for slot 0 (slots counts_stride() apart)
	uint32_t* counts( int layer ) const { return on() && layer >= 0 && layer < layers_ ? counts_ + static_cast<size_t>( layer ) * experts_ : nullptr; }
	int counts_stride() const { return layers_ * experts_; }
	const int* active() const { return active_; }
	// The slot's rows from now on route among the set its counted rows predict (stream-ordered after the forwards queued before it)
	void select( int slot, backend::stream_t stream );
	// The slot's rows route on every expert again and are counted (a new prompt on the same sequence); zero_counts: the counts start over
	void clear( int slot, backend::stream_t stream, bool zero_counts = false );
	// Counts zeroed, every expert allowed (a new sequence in the slot)
	void reset( int slot, backend::stream_t stream );
	// The experts [first, first + count) of `layer` that some selected slot keeps (want[e - first] = 1), for the expert tier's residency
	void wanted( int layer, int first, int count, std::vector<uint8_t>& want ) const;
	// Prefix-cache snapshots: the slot's counts (counts_bytes() of them; 0 while off) to and from host memory, stream-ordered
	size_t counts_bytes() const { return on() ? static_cast<size_t>( layers_ ) * experts_ * sizeof( uint32_t ) : 0; }
	void save_counts( int slot, void* host_dst, backend::stream_t stream ) const;
	void load_counts( int slot, const void* host_src, backend::stream_t stream );
	// A checksum of the slot's last selected set (logs: a prefix-cache hit and a fresh prefill of one prompt must pick the same set)
	uint64_t set_hash( int slot ) const;

private:
	int layers_ = 0, experts_ = 0, top_k_ = 0, words_ = 0, slots_ = 0, keep_ = 0, rank_ = 0, groups_ = 1;
	std::vector<float> pred_;          // [layers][E][E]: predicted importance = (counts / their sum) x pred_
	uint32_t* counts_ = nullptr;       // device [slots][layers][E]
	uint32_t* mask_ = nullptr;         // device [slots][layers][E / 32]
	int* active_ = nullptr;            // device [slots]: 1 = the slot routes in its set (its rows not counted)
	std::vector<uint32_t> h_counts_;   // [layers][E]
	std::vector<uint32_t> h_mask_;     // [slots][layers][E / 32]: the source of each slot's last copy (kept until the next)
	std::vector<int> h_active_;        // [slots]
};

// Debug route_rows (the predictor's fitting data): appends a record of a routed block to the file, rank 0's business: int32 {layer, rows, K, -2},
// the rows' slots (int16) and positions (int32) from d_rows, then the chosen experts (int16, rows x K) and their weights (FP16), read from d_idx /
// d_w with `stride` entries a row. test_ppl puts markers {-1, slot, session, 0} between forwards (keep_fit.py reads both)
void dump_route_rows( const char* path, int layer, int rows, int top_k, int stride, const pod::BatchRows* d_rows, const int* d_idx, const backend::half_t* d_w,
	backend::stream_t stream );

// The Model overrides of a pipeline that owns a KeepHost named `host`; the pipeline defines keep_select itself (KeepHost::select, plus the
// experts it moves for the selected sets)
#define ENGINE_KEEP_HOOKS( host ) \
	bool keep_enabled() const override { return host.on(); } \
	void keep_clear( int slot_id, bool zero_counts, backend::stream_t stream = nullptr ) override { host.clear( slot_id, stream, zero_counts ); }

} // namespace engine::models
