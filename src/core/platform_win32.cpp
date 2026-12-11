// The POSIX calls of engine/core/platform.h over the Win32 API (Windows builds only)

// PrefetchVirtualMemory is Windows 8's: the target version before any header reads it (MSYS2's MINGW64 headers default below it)
#if !defined( _WIN32_WINNT ) || _WIN32_WINNT < 0x0602
#undef _WIN32_WINNT
#define _WIN32_WINNT 0x0602
#endif
#include "engine/core/platform.h"

#include <cstring>
#include <errno.h>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

void* mmap( void* addr, size_t length, int prot, int flags, int fd, off_t offset ) {
	( void ) addr;
	const HANDLE file = reinterpret_cast<HANDLE>( _get_osfhandle( fd ) );
	if ( file == INVALID_HANDLE_VALUE || prot != PROT_READ || ( flags != MAP_SHARED && flags != MAP_PRIVATE ) || length == 0 ) {
		errno = EINVAL;
		return MAP_FAILED;
	}
	const HANDLE mapping = CreateFileMappingW( file, nullptr, PAGE_READONLY, 0, 0, nullptr );
	if ( mapping == nullptr ) {
		errno = EACCES;
		return MAP_FAILED;
	}
	const uint64_t at = static_cast<uint64_t>( offset );
	void* view = MapViewOfFile( mapping, FILE_MAP_READ, static_cast<DWORD>( at >> 32 ), static_cast<DWORD>( at ), length );
	CloseHandle( mapping );   // the view holds the mapping until it is unmapped
	if ( view == nullptr ) {
		errno = ENOMEM;
		return MAP_FAILED;
	}
	return view;
}

int munmap( void* addr, size_t length ) {
	( void ) length;
	if ( UnmapViewOfFile( addr ) ) return 0;
	errno = EINVAL;
	return -1;
}

int madvise( void* addr, size_t length, int advice ) {
	if ( advice == MADV_WILLNEED ) {
		WIN32_MEMORY_RANGE_ENTRY range{ addr, length };
		PrefetchVirtualMemory( GetCurrentProcess(), 1, &range, 0 );
		return 0;
	}
	if ( advice == MADV_NORMAL || advice == MADV_RANDOM || advice == MADV_SEQUENTIAL ) return 0;
	errno = EINVAL;
	return -1;
}

int posix_fadvise( int fd, off_t offset, off_t length, int advice ) {
	( void ) fd;
	( void ) offset;
	( void ) length;
	( void ) advice;
	return 0;
}

ssize_t pread( int fd, void* buf, size_t count, off_t offset ) {
	const HANDLE file = reinterpret_cast<HANDLE>( _get_osfhandle( fd ) );
	if ( file == INVALID_HANDLE_VALUE ) {
		errno = EBADF;
		return -1;
	}
	const uint64_t at = static_cast<uint64_t>( offset );
	OVERLAPPED o{};
	o.Offset = static_cast<DWORD>( at );
	o.OffsetHigh = static_cast<DWORD>( at >> 32 );
	DWORD got = 0;
	const DWORD ask = static_cast<DWORD>( count < ( size_t( 1 ) << 30 ) ? count : ( size_t( 1 ) << 30 ) );
	if ( !ReadFile( file, buf, ask, &got, &o ) ) {
		if ( GetLastError() == ERROR_HANDLE_EOF ) return 0;
		errno = EIO;
		return -1;
	}
	return static_cast<ssize_t>( got );
}

long sysconf( int name ) {
	SYSTEM_INFO si;
	GetSystemInfo( &si );
	if ( name == _SC_PAGESIZE ) return static_cast<long>( si.dwPageSize );
	if ( name == _SC_PHYS_PAGES ) {
		MEMORYSTATUSEX ms{};
		ms.dwLength = sizeof( ms );
		if ( !GlobalMemoryStatusEx( &ms ) ) return -1;
		return static_cast<long>( ms.ullTotalPhys / si.dwPageSize );
	}
	errno = EINVAL;
	return -1;
}

namespace {

HANDLE thread_handle( pthread_t thread ) {
	return pthread_equal( thread, pthread_self() ) ? GetCurrentThread() : static_cast<HANDLE>( pthread_gethandle( thread ) );
}

} // namespace

int pthread_setaffinity_np( pthread_t thread, size_t size, const cpu_set_t* set ) {
	( void ) size;
	const HANDLE h = thread_handle( thread );
	return h != nullptr && SetThreadAffinityMask( h, static_cast<DWORD_PTR>( set->bits ) ) != 0 ? 0 : EINVAL;
}

int pthread_getaffinity_np( pthread_t thread, size_t size, cpu_set_t* set ) {
	( void ) size;
	const HANDLE h = thread_handle( thread );
	GROUP_AFFINITY g{};
	if ( h == nullptr || !GetThreadGroupAffinity( h, &g ) ) return EINVAL;
	set->bits = static_cast<uint64_t>( g.Mask );
	return 0;
}

int sched_getaffinity( pid_t pid, size_t size, cpu_set_t* set ) {
	( void ) pid;
	( void ) size;
	DWORD_PTR process = 0, system = 0;
	if ( !GetProcessAffinityMask( GetCurrentProcess(), &process, &system ) ) {
		errno = EINVAL;
		return -1;
	}
	set->bits = static_cast<uint64_t>( process );
	return 0;
}

void* memmem( const void* haystack, size_t haystack_len, const void* needle, size_t needle_len ) {
	const auto* h = static_cast<const unsigned char*>( haystack );
	const auto* n = static_cast<const unsigned char*>( needle );
	if ( needle_len == 0 ) return const_cast<unsigned char*>( h );
	if ( haystack_len < needle_len ) return nullptr;
	const unsigned char* last = h + ( haystack_len - needle_len );
	for ( const unsigned char* p = h; p <= last; ++p ) {
		p = static_cast<const unsigned char*>( std::memchr( p, n[0], static_cast<size_t>( last - p ) + 1 ) );
		if ( p == nullptr ) return nullptr;
		if ( std::memcmp( p, n, needle_len ) == 0 ) return const_cast<unsigned char*>( p );
	}
	return nullptr;
}
