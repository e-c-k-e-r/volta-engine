#pragma once

#include "engine/runtime/cluster.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace engine::runtime {

// Host-RAM store of sequence snapshots keyed by the exact token prefix they cover, organized as a tree: a node holds the
// KV rows of its own segment [parent.tokens, tokens) plus the recurrent state at its end, so a chain of checkpoints along
// one prompt stores every KV row once. A request resumes from the deepest node whose tokens are a proper prefix of its
// prompt (at least one token must remain to produce logits). Making room is least-recently-used over two kinds of victims: a leaf
// is dropped, and a node with children (or the parent of the node being stored) drops its state (ModelCluster::rows_snapshot), keeping the KV rows its descendants restore through, so
// a long agent session (one node per turn, each with a full recurrent state and tap ring) does not fill the budget with states of
// turns nobody resumes from. A stripped node is no resume point until a prefill passing it stores its state again (refill). Pinned
// nodes (the shared system-prompt root) are neither dropped nor stripped. Not thread safe: scheduler thread only.
//
// Disk tier (optional, a directory): an evicted node is written to a file instead of being dropped (by a writer thread, which frees its host
// buffers afterwards), every node is written when the cache is destroyed, and the files found at start are indexed, so a prefix survives a
// restart. A lookup that matches deeper on disk than in RAM reads that node and its missing ancestors back into RAM. Files live under a
// subdirectory named by a fingerprint of everything the snapshot layout depends on (model, KV format, ranks, sizes), so another
// configuration never reads them. The tier keeps its own byte budget, dropping the least recently used files.
class PrefixCache {
public:
	struct Entry {
		std::vector<int> tokens;        // the whole prefix
		Entry* parent = nullptr;
		int children = 0;
		ModelCluster::SeqSnapshot snap; // KV rows [parent->tokens.size() or 0, tokens.size()) + state at the end (none once stripped)
		uint64_t last_used = 0;
		bool pinned = false;
		bool on_disk = false;           // a file holds the same node (an eviction just frees it)
		bool keep_state = false;        // stripping failed (the model cannot drop its state): only eviction makes room
	};

	struct Stats {
		uint64_t lookups = 0;
		uint64_t hits = 0;
		uint64_t hit_tokens = 0;     // prompt tokens not prefilled thanks to hits
		uint64_t inserts = 0;
		uint64_t evictions = 0;
		uint64_t strips = 0;         // nodes that dropped their state to make room
		size_t entries = 0;
		size_t bytes = 0;            // pinned host bytes held by entries, all ranks
		uint64_t disk_hits = 0;      // lookups served (in part) from files
		size_t disk_entries = 0;
		size_t disk_bytes = 0;
	};

	// budget_bytes: total pinned host bytes across ranks the entries may hold
	PrefixCache( ModelCluster& cluster, size_t budget_bytes ) : cluster_( cluster ), budget_( budget_bytes ) {}
	~PrefixCache();
	// Enables the disk tier: files under dir/<fingerprint>/, at most disk_budget bytes; indexes the files already there. False when the
	// directory cannot be created.
	bool enable_disk( const std::string& dir, const std::string& fingerprint, size_t disk_budget );

	// Deepest entry with a state whose tokens are a proper prefix of prompt (a resume point); nullptr if none. Counts a lookup, marks
	// the chain used.
	Entry* find( const std::vector<int>& prompt );
	// The tokens find() would resume from in host memory (the disk tier not consulted), without counting a lookup or marking anything used
	size_t cached_prefix( const std::vector<int>& prompt ) const;
	// Deepest entry, stripped or not, whose tokens are a proper prefix of tokens: the parent a new node of that prefix chains to
	Entry* deepest( const std::vector<int>& tokens );
	Entry* exact( const std::vector<int>& tokens );
	// Gives a stripped entry a full snapshot of the same prefix again (from = its parent's tokens), so it is a resume point once more.
	// Takes ownership of snap (freed on failure). False if it did not fit.
	bool refill( Entry* entry, ModelCluster::SeqSnapshot snap );
	// Writes the entry's chain into the slot (ancestors' KV first, then the entry's KV, state and taps). False on failure.
	bool restore( int slot, Entry* entry );
	// Adds a node under `parent` (nullptr: a root). Takes ownership of snap (freed on failure). The parent and its ancestors
	// are never evicted to make room. Returns the new node, or nullptr if it did not fit.
	Entry* insert( Entry* parent, std::vector<int> tokens, ModelCluster::SeqSnapshot snap, bool pinned );
	void clear();
	Stats stats() const;

	// Contexts (libvolta): a node's chain, root first, as bytes the host keeps: the ranks, the node count, the whole prefix's tokens, then per
	// node its from, tokens, flags (tap rows, stripped), the bytes per rank of its content and each rank's content
	void export_chain( const Entry* e, std::vector<uint8_t>* out ) const;
	// export_chain's bytes back: the nodes the cache holds already are kept (a stripped one takes the state back), the others inserted, the
	// last pinned when asked (a present one too). The deepest node, or nullptr with *err set (malformed bytes, another layout, no room;
	// the nodes inserted before stay, as cached prefixes)
	Entry* import_chain( const uint8_t* data, size_t size, bool pinned, std::string* err );
	void set_pinned( Entry* e, bool pinned ) { e->pinned = pinned; }
	// Frees e now; false (nothing freed) when other nodes hang from it
	bool drop( Entry* e );
	size_t budget() const { return budget_; }

private:
	static size_t cost( const ModelCluster::SeqSnapshot& s, int tp ) { return s.bytes * static_cast<size_t>( tp ); }
	void remove( size_t index );
	bool evict_for( size_t incoming, const Entry* protect );
	void touch_chain( Entry* e );

	// disk tier
	struct DiskEntry {
		std::vector<int> tokens;
		int from = 0;
		bool with_taps = false;
		bool rows_only = false;  // a stripped node: an ancestor to read back, not a resume point
		size_t bytes = 0;        // per rank
		std::string path;
		uint64_t last_used = 0;
		bool ready = false;      // the file is complete
	};
	struct WriteJob {
		std::vector<int> tokens;
		ModelCluster::SeqSnapshot snap;
		std::string path;
		bool free_after = false;
	};
	bool disk_on() const { return !disk_dir_.empty(); }
	std::string disk_path( const std::vector<int>& tokens ) const;
	void spill( Entry* e, bool own_buffers );      // queue the node's file (own_buffers: the writer frees them)
	bool write_file( const WriteJob& job );
	void writer_loop();
	void drain_writes();
	void disk_evict_for( size_t incoming );
	Entry* promote( const std::vector<int>& prompt, Entry* ram_best );   // a deeper disk match read back into RAM, or ram_best
	Entry* load_disk( size_t index, Entry* parent );

	ModelCluster& cluster_;
	size_t budget_;
	std::vector<std::unique_ptr<Entry>> entries_;
	uint64_t clock_ = 0;
	Stats stats_;
	std::string disk_dir_;
	size_t disk_budget_ = 0;
	std::vector<DiskEntry> disk_;   // guarded by disk_mtx_ (the writer marks entries ready)
	mutable std::mutex disk_mtx_;
	std::condition_variable disk_cv_;
	std::deque<WriteJob> writes_;
	bool writer_stop_ = false;
	int writes_busy_ = 0;
	std::thread writer_;
};

} // namespace engine::runtime
