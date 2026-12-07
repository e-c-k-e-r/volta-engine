#pragma once

#include "engine/config.h"
#include "engine/backend/runtime.h"
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#if defined( __x86_64__ ) || defined( __i386__ )
#include <immintrin.h>
#endif

namespace engine::runtime {

// Persistent per-GPU worker threads (one per rank, pinned to NUMA node 0 core == rank).
// run( fn ) executes fn( rank ) on every rank concurrently and returns once all ranks finish.
// On CUDA both sides spin before they sleep: a worker for kWorkerSpin after its task (the next task of a decode step usually comes within it),
// the caller for kCallerSpin on the completion (a decode forward ends within it). A thread asleep on a futex for a forward's length lets its
// core drop into a deep idle state, and waking it costs up to about 0.1 ms, several times a step.
class RankPool {
public:
	RankPool() = default;
	RankPool( const RankPool& ) = delete;
	RankPool& operator=( const RankPool& ) = delete;
	~RankPool() { stop(); }

	void start( int num_ranks = ENGINE_NUM_GPUS ) {
		ENGINE_ASSERT( !running_, "RankPool::start: already running" );
		num_ranks_ = num_ranks;
		running_ = true;
		for ( int r = 0; r < num_ranks_; ++r ) {
			threads_[r] = std::thread( &RankPool::worker, this, r );
		}
	}

	void run( const std::function<void( int )>& fn ) {
		ENGINE_ASSERT( running_, "RankPool::run: pool not started" );
		task_ = &fn;
		pending_.store( num_ranks_, std::memory_order_relaxed );
		release();
		// completion: spin, then sleep until the last worker's notify
		const auto t0 = std::chrono::steady_clock::now();
		for ( unsigned i = 0; pending_.load( std::memory_order_acquire ) != 0; ++i ) {
			pause();
			if ( ( i & 255 ) == 255 && std::chrono::steady_clock::now() - t0 > kCallerSpin ) {
				std::unique_lock<std::mutex> lock( done_mtx_ );
				done_cv_.wait( lock, [&] { return pending_.load( std::memory_order_acquire ) == 0; } );
				break;
			}
		}
		task_ = nullptr;
	}

	void stop() {
		if ( !running_ ) return;
		task_ = nullptr;
		stopping_ = true;
		release();
		for ( int r = 0; r < num_ranks_; ++r ) {
			threads_[r].join();
		}
		running_ = false;
		stopping_ = false;
	}

	int num_ranks() const { return num_ranks_; }

private:
#if ENGINE_BACKEND_CUDA
	static constexpr std::chrono::microseconds kWorkerSpin{ 2000 };
	static constexpr std::chrono::microseconds kCallerSpin{ 50000 };
#else
	// the host backends' kernels need the cores the spinning would take
	static constexpr std::chrono::microseconds kWorkerSpin{ 0 };
	static constexpr std::chrono::microseconds kCallerSpin{ 0 };
#endif

	static void pause() {
#if defined( __x86_64__ ) || defined( __i386__ )
		_mm_pause();
#else
		std::this_thread::yield();
#endif
	}

	// a new generation releases the workers; the increment under the lock pairs with a sleeper's predicate check (no lost wake-up)
	void release() {
		{
			std::lock_guard<std::mutex> lock( go_mtx_ );
			gen_.fetch_add( 1, std::memory_order_release );
		}
		go_cv_.notify_all();
	}

	void worker( int rank ) {
#if ENGINE_BACKEND_CUDA
		// One core per GPU-driving thread. Other backends keep the process mask: their kernels run on the host and spawn
		// worker threads that inherit it, so pinning here would confine a whole rank's math to one core
		cpu_set_t cpuset;
		CPU_ZERO( &cpuset );
		CPU_SET( rank, &cpuset );
		pthread_setaffinity_np( pthread_self(), sizeof( cpu_set_t ), &cpuset );
#endif
		backend::set_device( rank );
		unsigned long long seen = 0;
		while ( true ) {
			const auto t0 = std::chrono::steady_clock::now();
			for ( unsigned i = 0; gen_.load( std::memory_order_acquire ) == seen; ++i ) {
				pause();
				if ( ( i & 255 ) == 255 && std::chrono::steady_clock::now() - t0 > kWorkerSpin ) {
					std::unique_lock<std::mutex> lock( go_mtx_ );
					go_cv_.wait( lock, [&] { return gen_.load( std::memory_order_acquire ) != seen; } );
					break;
				}
			}
			seen = gen_.load( std::memory_order_acquire );
			if ( stopping_ ) break;
			( *task_ )( rank );
			if ( pending_.fetch_sub( 1, std::memory_order_acq_rel ) == 1 ) {
				std::lock_guard<std::mutex> lock( done_mtx_ );   // pairs with the caller's predicate check
				done_cv_.notify_one();
			}
		}
	}

	std::thread threads_[ENGINE_NUM_GPUS];
	std::atomic<unsigned long long> gen_{ 0 };
	std::atomic<int> pending_{ 0 };
	std::mutex go_mtx_, done_mtx_;
	std::condition_variable go_cv_, done_cv_;
	const std::function<void( int )>* task_ = nullptr;
	std::atomic<bool> stopping_{ false };
	bool running_ = false;
	int num_ranks_ = 0;
};

} // namespace engine::runtime
