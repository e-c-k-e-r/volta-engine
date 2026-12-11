// The socket calls the server and the dashboard make, over BSD sockets (POSIX) or Winsock (Windows): the headers, non-blocking mode,
// closing, the error of the last call and its kinds, and the flags a send takes (no SIGPIPE on POSIX; Windows raises none)
#pragma once

#include "engine/server/http.h"

#if defined( _WIN32 )
	#ifndef WIN32_LEAN_AND_MEAN
		#define WIN32_LEAN_AND_MEAN
	#endif
	#ifndef NOMINMAX
		#define NOMINMAX
	#endif
	#include <winsock2.h>
	#include <ws2tcpip.h>
#else
	#include <arpa/inet.h>
	#include <cerrno>
	#include <fcntl.h>
	#include <netdb.h>
	#include <netinet/in.h>
	#include <netinet/tcp.h>
	#include <poll.h>
	#include <sys/socket.h>
	#include <unistd.h>
#endif
#include <string>

namespace engine::server::net {

#if defined( _WIN32 )
static_assert( sizeof( SOCKET ) == sizeof( socket_t ), "socket_t holds a SOCKET" );
constexpr int kSendFlags = 0;           // a send on a non-blocking socket
constexpr int kSendBlockingFlags = 0;   // a send that may wait (a blocking socket)
constexpr int kShutWrite = SD_SEND;
// Winsock is started once a process (WSAStartup); false when it cannot be
bool startup();
inline int last_error() { return WSAGetLastError(); }
inline bool would_block( int e ) { return e == WSAEWOULDBLOCK; }
inline bool interrupted( int e ) { return e == WSAEINTR; }
inline bool in_progress( int e ) { return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
inline void close_socket( socket_t s ) { closesocket( static_cast<SOCKET>( s ) ); }
inline bool set_nonblocking( socket_t s, bool on ) {
	u_long mode = on ? 1 : 0;
	return ioctlsocket( static_cast<SOCKET>( s ), FIONBIO, &mode ) == 0;
}
inline int poll_sockets( WSAPOLLFD* fds, size_t n, int timeout_ms ) { return WSAPoll( fds, static_cast<ULONG>( n ), timeout_ms ); }
using pollfd_t = WSAPOLLFD;
#else
constexpr int kSendFlags = MSG_NOSIGNAL | MSG_DONTWAIT;
constexpr int kSendBlockingFlags = MSG_NOSIGNAL;
constexpr int kShutWrite = SHUT_WR;
inline bool startup() { return true; }
inline int last_error() { return errno; }
inline bool would_block( int e ) { return e == EAGAIN || e == EWOULDBLOCK; }
inline bool interrupted( int e ) { return e == EINTR; }
inline bool in_progress( int e ) { return e == EINPROGRESS; }
inline void close_socket( socket_t s ) { ::close( s ); }
inline bool set_nonblocking( socket_t s, bool on ) {
	const int flags = fcntl( s, F_GETFL, 0 );
	return fcntl( s, F_SETFL, on ? ( flags | O_NONBLOCK ) : ( flags & ~O_NONBLOCK ) ) == 0;
}
inline int poll_sockets( pollfd* fds, size_t n, int timeout_ms ) { return ::poll( fds, static_cast<nfds_t>( n ), timeout_ms ); }
using pollfd_t = pollfd;
#endif

// The last error as text (strerror / FormatMessage)
std::string error_text( int e );

} // namespace engine::server::net
