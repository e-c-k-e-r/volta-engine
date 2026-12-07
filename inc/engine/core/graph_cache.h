#pragma once

#include "engine/config.h"
#include "engine/core/log.h"
#include "engine/runtime/options.h"
#include "engine/core/batch.h"
#include "engine/backend/runtime.h"
#include <cstdio>
#include <cstdlib>

namespace engine::core {

// Per-row-count CUDA graph cache for a model's decode body (optionally up to four variants per count, for bodies whose
// launch sequence depends on host-known row properties such as all rows sharing one slot).
// The captured body must take every step-varying value (slots, positions, token ids,
// all-reduce sequence numbers) from device memory so a replay is valid for any step.
//   call 1 for m : eager (lazy one-time setup such as smem attributes happens outside capture)
//   call 2 for m : capture (thread-local mode, the ranks capture concurrently) + instantiate
//   call 3+      : cudaGraphLaunch
// no_graphs=1 (Options::no_graphs) forces eager execution. A backend that cannot hold some command of the body in a graph runs that capture
// instead and returns no graph (Vulkan: a flush or a host transfer); the row count then stays eager.
class GraphCache {
public:
	GraphCache() {
		enabled_ = !runtime::options().no_graphs;
	}
	GraphCache( const GraphCache& ) = delete;
	GraphCache& operator=( const GraphCache& ) = delete;
	~GraphCache() { reset(); }

	// per_row: rows past MAX_BATCH that are not one sequence (a joint verify, BatchRows::per_row) replay graphs up to MAX_VERIFY rows; a sequence
	// of that size is a prefill chunk and runs eagerly
	template <typename Body>
	void run( int m, backend::stream_t stream, Body&& body, int variant = 0, bool per_row = false ) {
		ENGINE_ASSERT( variant >= 0 && variant < kVariants, "GraphCache::run: variant out of range" );
		ENGINE_ASSERT( m >= 1 && m <= pod::MAX_ROWS, "GraphCache::run: row count out of range" );
#if !ENGINE_BACKEND_HAS_GRAPHS
		// No capture on this backend: the body is the execution
		body( stream );
		return;
#else
		// Prefill chunks (above the decode sizes) run eagerly: a graph per chunk size would never be replayed.
		if ( !enabled_ || stream == nullptr || m > ( per_row ? pod::MAX_VERIFY : pod::MAX_BATCH ) || eager_[m][variant] ) {
			body( stream );
			return;
		}
		backend::graph_exec_t& exec = exec_[m][variant];
		if ( !exec ) {
			if ( !warm_[m][variant] ) {
				warm_[m][variant] = true;
				body( stream );
				return;
			}
			backend::graph_capture_begin( stream );
			body( stream );
			backend::graph_t graph = backend::graph_capture_end( stream );
			if ( graph == nullptr ) {
				eager_[m][variant] = true;
				if ( backend::get_device() == 0 ) LOG_DEBUG( "[graph] m=%d decode body not capturable here: eager\n", m );
				return;
			}
			const size_t nodes = backend::graph_node_count( graph );
			exec = backend::graph_instantiate( graph );
			backend::graph_destroy( graph );
			if ( backend::get_device() == 0 ) {
				LOG_DEBUG( "[graph] captured m=%d decode body: %zu nodes\n", m, nodes );
			}
		}
		backend::graph_launch( exec, stream );
		++replays_;
#endif
	}

	// Caller must have the owning device current
	void reset() {
		for ( int m = 0; m <= pod::MAX_VERIFY; ++m ) {
			for ( int v = 0; v < kVariants; ++v ) {
				if ( exec_[m][v] ) {
					backend::graph_exec_destroy( exec_[m][v] );
					exec_[m][v] = nullptr;
				}
				warm_[m][v] = false;
				eager_[m][v] = false;
			}
		}
	}

	bool enabled() const { return enabled_; }
	unsigned long long replays() const { return replays_; }

private:
	static constexpr int kVariants = 4;
	backend::graph_exec_t exec_[pod::MAX_VERIFY + 1][kVariants] = {};
	bool warm_[pod::MAX_VERIFY + 1][kVariants] = {};
	bool eager_[pod::MAX_VERIFY + 1][kVariants] = {};   // the backend could not capture the body for this row count
	bool enabled_ = true;
	unsigned long long replays_ = 0;
};

} // namespace engine::core
