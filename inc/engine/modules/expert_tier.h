#pragma once

#include "engine/config.h"
#include "engine/core/arena.h"
#include "engine/modules/moe.h"
#include "engine/backend/types.h"
#include <cstdint>
#include <functional>
#include <string>
#include <algorithm>
#include <array>
#include <vector>
#include <thread>

namespace engine::modules {

// Two-tier storage of the routed experts' trellis codes (the bulk of a MoE checkpoint). A fraction of each layer's local experts
// is resident in device slots; the rest lives in pinned, mapped host memory and is read by the expert kernels over PCIe in place
// (zero-copy: no host synchronisation, so decode graphs are unchanged; a miss costs 12 GB/s instead of HBM speed). Scale vectors
// and Hadamard signs always stay on the device. The kernels reach the codes through the layer's device pointer table, so moving an
// expert is: copy its bytes, then rewrite three table entries.
//
// The residency adapts to the routing seen so far (Strata's online scoring): per-expert route counters (MoELayerWeights::heat)
// are folded into a decayed score, and `rebalance` swaps the hottest cold expert with the coldest resident one while the cold
// one scores clearly higher. A swap is an exchange: the slot's bytes go to a staging buffer, the cold expert's bytes into the
// slot, and the staging buffer and the cold expert's old buffer trade roles, so no host copy is needed.
struct ExpertTier {
	struct Layer {
		pod::MoELayerWeights* mw = nullptr;
		size_t part_bytes[3] = {};           // this layer's expert: gate, up and down code bytes (layers differ in a GGUF conversion's block types)
		size_t slot_bytes = 0;
		uint8_t* slots = nullptr;            // resident * slot_bytes, device
		uint8_t* staging = nullptr;          // one pinned expert-sized buffer of this layer that rotates through its swaps
		std::vector<int> slot_of;            // expert -> slot, -1 when cold
		std::vector<int> owner;              // slot -> expert
		std::vector<uint8_t*> host;          // expert -> its pinned buffer when cold
		std::vector<uint8_t> streamed;       // expert_stream: expert -> 1 when it is cold and read into the ring before the layer runs (else kept in RAM)
		std::vector<uint64_t> score;         // decayed route counts
		std::vector<uint64_t> total;         // route counts since the first run (saved to / seeded from expert_heat_file)
		struct Src { int fd = -1; size_t off = 0, bytes = 0; };
		std::vector<Src> src;                // expert * 3 + part: where a cold expert's codes are in the checkpoint (expert_stream)
		void* staged_dev = nullptr;          // prefill: the 9 x experts pointer table with the cold experts' codes pointing into the stage buffer
		int version = 0, built = -1;         // residency changes (swaps) against the version staged_dev was built for
		bool queued = false;                 // the stage copy of this layer is issued and not yet consumed
		std::vector<uint8_t> cpu_owned;      // expert -> 1 when it is cold and has a CPU copy; empty without cpu_experts
		uint8_t* cpu_owner_dev = nullptr;    // the same flags on the device (the CPU post kernel)
	};

	int experts = 0;
	int resident = 0;                        // the base count per layer; add_layer takes the size of the set it is given
	size_t part_bytes[3] = {};               // the largest layer's (the shared buffers' size); Layer has each layer's own
	size_t slot_bytes = 0;
	std::vector<std::array<size_t, 3>> layer_bytes;   // per layer, when start() was given them (empty: every layer is part_bytes)
	std::vector<Layer> layers;
	// expert_stream: two pinned buffers the layers' streamed cold experts are read into (layer i's in ring[i % 2]): while a layer runs, the next
	// one's are read in the background (prefetch, of layer `prefetched`)
	uint8_t* ring[2] = {};
	std::thread prefetch;
	int prefetched = -1;
	int host_keep = 0;                       // expert_stream: cold experts per layer kept in pinned host memory instead (expert_stream_host_gib)
	uint64_t swaps = 0, window_routes = 0, window_hits = 0;
	int max_swaps = -1;                      // per layer per rebalance; <0 = derived from the byte budget expert_swap_mib
	std::string heat_path;                   // expert_heat_file of this rank (empty: no persistence)
	std::vector<uint64_t> seed;              // [layer][expert] counts read from heat_path
	int rebalances = 0;
	bool heat_dirty = false;
	// Prefill staging: a prefill chunk's MoE kernel reads every cold expert's codes once per row tile, over the shared PCIe link. With staging a
	// layer's cold experts are copied once into one of two device buffers (on a copy stream, a layer ahead of the compute) and the kernel reads
	// them from there. stage_init after all layers are added and their pointer tables built; it turns itself off when the arena has no room
	std::vector<void*> ev_ready, ev_free;
	void* copy_stream = nullptr;
	uint8_t* stage_buf[2] = {};
	int cold_max = 0;
	bool staging_on = false;
	~ExpertTier();
	void stage_init( pod::MemoryArena& device );
	bool stage_auto_off = false;   // the owner's default for expert_stage = -1 (auto): staging off
	bool prefill_staging() const { return staging_on; }
	void stage_prefetch( int layer, backend::stream_t stream );   // issue the copy of the layer's cold experts (idempotent until stage_end)
	bool stage_begin( int layer, backend::stream_t stream );      // the layer's MoE then reads the staged copy; false: nothing cold, run as usual
	void stage_end( int layer, backend::stream_t stream );        // after the layer's MoE kernel

	// expert_cache: fraction of each layer's experts kept resident (1 or unset: tiering off)
	static double resident_fraction();

	bool active() const { return resident < experts; }
	size_t cold_bytes_per_layer() const { return static_cast<size_t>( std::max( 0, experts - resident - host_keep ) ) * slot_bytes; }

	// Sizes the tier for `experts` local experts per layer and the byte sizes of one expert's gate / up / down codes
	void configure( int experts_per_layer, double fraction, const size_t bytes[3], const std::string& heat_file = std::string() );
	// configure() for rank `rank` of `tp` (the heat file gets a .r<rank> suffix with more than one rank), plus the pinned host buffer for
	// `layers` MoE layers' cold experts (one layer's worth when `streamed`) and their staging buffers; host is created here. per_layer: each
	// layer's byte sizes, when they differ (bytes is then ignored)
	void start( int experts_per_layer, double fraction, const size_t bytes[3], int rank, int tp, int layers, bool streamed, pod::MemoryArena& host,
		const std::vector<std::array<size_t, 3>>* per_layer = nullptr );
	// The experts a layer starts with: the hottest ones of the saved counts when there are any, experts 0..resident - 1 otherwise
	// (`count` of them; the tier's `resident` when 0 - a layer may hold more than the base count, never fewer)
	std::vector<int> initial_set( int layer, int count = 0 ) const;
	void save_heat();
	// cpu_experts: flags every cold expert of every layer as CPU-capable (cpu_owned, mirrored on the device for the post kernel) and returns how many;
	// a swap keeps the flags current and calls on_cold for the expert that left its slot, so the owner can give it a CPU copy
	int assign_cpu( pod::MemoryArena& device );
	std::function<void( int layer, int expert )> on_cold;
	int swap_cap() const;
	// Backing for one layer: its device slots (from `device`) and the pinned buffers of its cold experts (from `host`); the
	// returned views are where expert `e`'s three code tensors are to be loaded
	void add_layer( pod::MoELayerWeights* mw, pod::MemoryArena& device, pod::MemoryArena& host, std::vector<int> resident_set );
	void code_arena( int layer, int expert, int part, pod::MemoryArena& out ) const;
	// expert_stream: the cold experts are not kept in host memory: before each layer's MoE `stream_fill` reads them from the
	// checkpoint (parallel pread, so NVMe speed) into one pinned buffer shared by all layers, where the kernels read them in place
	static bool stream_mode();
	void set_source( int layer, int expert, int part, int fd, size_t off, size_t bytes );
	void stream_fill( int layer, backend::stream_t stream );
	void stream_read( int layer );   // the layer's streamed cold experts from the checkpoint into its ring (parallel pread)
	void stream_wait() { if ( prefetch.joinable() ) prefetch.join(); }   // before the host memory the rings live in is released
	// Reads and clears the layer counters, updates the scores and performs up to max_swaps exchanges; returns swaps done
	int rebalance( int layer, backend::stream_t stream );
	// Option keep: makes the experts flagged in want (this rank's local experts, one flag each) resident, each in place of a resident expert not
	// wanted (the lowest scored first); wanted experts past the layer's slots stay cold. Returns the exchanges done
	int make_resident( int layer, const std::vector<uint8_t>& want, backend::stream_t stream );
	// The exchange both use: cold expert `in` into the slot of resident expert `out`, which goes to host memory (stream-synchronous)
	void exchange( int layer, int in, int out, backend::stream_t stream );
	double hit_rate() const { return window_routes ? static_cast<double>( window_hits ) / static_cast<double>( window_routes ) : 1.0; }
	void reset_window() { window_routes = window_hits = 0; }
};

} // namespace engine::modules
