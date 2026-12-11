// The operating system calls the host code makes beyond the C++ library: file descriptors, file mappings, positional reads, access
// hints, the page size and thread affinity. On Linux these are the system's own headers. On Windows (MinGW-w64, whose CRT has the
// descriptors, stat and winpthreads) the rest are declared here and implemented over the Win32 API (src/core/platform_win32.cpp),
// for the uses the engine makes of them:
// - mmap / munmap: read-only views of files (PROT_READ, MAP_SHARED or MAP_PRIVATE, an offset of a multiple of 64 KiB)
// - madvise: MADV_WILLNEED prefetches the range; MADV_NORMAL / RANDOM / SEQUENTIAL are taken and have no effect; other advice fails
// - posix_fadvise: taken, no effect
// - pread: one positional read (up to 1 GiB a call; a short count as on POSIX)
// - sysconf: _SC_PAGESIZE and _SC_PHYS_PAGES
// - cpu_set_t, CPU_*, pthread_setaffinity_np, pthread_getaffinity_np, sched_getaffinity: the CPUs of one processor group (64)
// - memmem, the GNU C library's search for a byte string
// O_BINARY is 0 where files have no text mode. alloc_aligned / free_aligned: host memory aligned to a power of two.
// Builds for Windows define _FILE_OFFSET_BITS=64 (CMakeLists.txt), so off_t, fstat's st_size and lseek are 64-bit there too.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#if defined( _WIN32 )

#include <io.h>
#include <malloc.h>

static_assert( sizeof( off_t ) == 8, "Windows builds define _FILE_OFFSET_BITS=64" );

#define PROT_READ 0x1
#define PROT_WRITE 0x2
#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FAILED ( ( void* ) -1 )
#define MADV_NORMAL 0
#define MADV_RANDOM 1
#define MADV_SEQUENTIAL 2
#define MADV_WILLNEED 3
#define POSIX_FADV_NORMAL 0
#define POSIX_FADV_RANDOM 1
#define POSIX_FADV_SEQUENTIAL 2
#define POSIX_FADV_WILLNEED 3
#define POSIX_FADV_DONTNEED 4
#define POSIX_FADV_NOREUSE 5
#define _SC_PAGESIZE 30
#define _SC_PHYS_PAGES 85

void* mmap( void* addr, size_t length, int prot, int flags, int fd, off_t offset );
int munmap( void* addr, size_t length );
int madvise( void* addr, size_t length, int advice );
int posix_fadvise( int fd, off_t offset, off_t length, int advice );
ssize_t pread( int fd, void* buf, size_t count, off_t offset );
long sysconf( int name );

#define CPU_SETSIZE 64
typedef struct { uint64_t bits; } cpu_set_t;
#define CPU_ZERO( set ) ( ( set )->bits = 0 )
#define CPU_SET( cpu, set ) ( ( set )->bits |= ( cpu ) >= 0 && ( cpu ) < CPU_SETSIZE ? uint64_t( 1 ) << ( cpu ) : 0 )
#define CPU_CLR( cpu, set ) ( ( set )->bits &= ( cpu ) >= 0 && ( cpu ) < CPU_SETSIZE ? ~( uint64_t( 1 ) << ( cpu ) ) : ~uint64_t( 0 ) )
#define CPU_ISSET( cpu, set ) ( ( cpu ) >= 0 && ( cpu ) < CPU_SETSIZE && ( ( ( set )->bits >> ( cpu ) ) & 1 ) )
#define CPU_COUNT( set ) __builtin_popcountll( ( set )->bits )

int pthread_setaffinity_np( pthread_t thread, size_t size, const cpu_set_t* set );
int pthread_getaffinity_np( pthread_t thread, size_t size, cpu_set_t* set );
int sched_getaffinity( pid_t pid, size_t size, cpu_set_t* set );

void* memmem( const void* haystack, size_t haystack_len, const void* needle, size_t needle_len );

#else

#include <sched.h>
#include <sys/mman.h>

#ifndef O_BINARY
#define O_BINARY 0
#endif

#endif

namespace engine::core {

// Host memory of `bytes` (a multiple of `alignment`, a power of two) aligned to `alignment`; free_aligned releases it
inline void* alloc_aligned( size_t alignment, size_t bytes ) {
#if defined( _WIN32 )
	return _aligned_malloc( bytes, alignment );
#else
	return std::aligned_alloc( alignment, bytes );
#endif
}

inline void free_aligned( void* p ) {
#if defined( _WIN32 )
	_aligned_free( p );
#else
	std::free( p );
#endif
}

} // namespace engine::core
