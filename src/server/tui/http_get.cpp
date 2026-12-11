#include "engine/server/tui/http_get.h"
#include "../net.h"

#include <cerrno>
#include <cstring>

namespace engine::server::tui {

namespace {

using engine::server::socket_t;
using engine::server::kNoSocket;
namespace net = engine::server::net;

socket_t connect_to( const std::string& host, int port, int timeout_ms, std::string* error ) {
	if ( !net::startup() ) {
		*error = "WSAStartup failed";
		return kNoSocket;
	}
	addrinfo hints = {};
	hints.ai_family = AF_UNSPEC;
	hints.ai_socktype = SOCK_STREAM;
	addrinfo* res = nullptr;
	const int rc = getaddrinfo( host.c_str(), std::to_string( port ).c_str(), &hints, &res );
	if ( rc != 0 ) {
		*error = "cannot resolve " + host + ": " + gai_strerror( rc );
		return kNoSocket;
	}
	socket_t fd = kNoSocket;
	std::string last = "no address";
	for ( addrinfo* a = res; a; a = a->ai_next ) {
		fd = socket( a->ai_family, a->ai_socktype, a->ai_protocol );
		if ( fd == kNoSocket ) continue;
		net::set_nonblocking( fd, true );
		int c = connect( fd, a->ai_addr, static_cast<int>( a->ai_addrlen ) );
		int err = c != 0 ? net::last_error() : 0;
		if ( c != 0 && net::in_progress( err ) ) {
			net::pollfd_t p = {};
			p.fd = fd;
			p.events = POLLOUT;
			if ( net::poll_sockets( &p, 1, timeout_ms ) == 1 ) {
				int so = 0;
				socklen_t len = sizeof( so );
				getsockopt( fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>( &so ), &len );
				c = so == 0 ? 0 : -1;
				err = so;
			}
			else {
				c = -1;
				err = -1;
			}
		}
		if ( c == 0 ) break;
		last = err == -1 ? std::string( "timed out" ) : net::error_text( err );
		net::close_socket( fd );
		fd = kNoSocket;
	}
	freeaddrinfo( res );
	if ( fd == kNoSocket ) {
		*error = "cannot connect to " + host + ":" + std::to_string( port ) + ": " + last;
		return kNoSocket;
	}
	net::set_nonblocking( fd, false );
#if defined( _WIN32 )
	const DWORD tv = static_cast<DWORD>( timeout_ms );   // Winsock's timeouts are milliseconds
#else
	const timeval tv = { timeout_ms / 1000, ( timeout_ms % 1000 ) * 1000 };
#endif
	setsockopt( fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>( &tv ), sizeof( tv ) );
	setsockopt( fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>( &tv ), sizeof( tv ) );
	return fd;
}

} // namespace

bool http_get( const std::string& host, int port, const std::string& path, int timeout_ms, std::string* body, std::string* error ) {
	const socket_t fd = connect_to( host, port, timeout_ms, error );
	if ( fd == kNoSocket ) return false;
	const std::string req = "GET " + path + " HTTP/1.0\r\nHost: " + host + "\r\nConnection: close\r\n\r\n";
	for ( size_t sent = 0; sent < req.size(); ) {
		const auto n = send( fd, req.data() + sent, static_cast<int>( req.size() - sent ), net::kSendBlockingFlags );
		if ( n <= 0 ) {
			*error = "send failed: " + net::error_text( net::last_error() );
			net::close_socket( fd );
			return false;
		}
		sent += static_cast<size_t>( n );
	}
	std::string resp;
	char buf[8192];
	for ( ;; ) {
		const auto n = recv( fd, buf, sizeof( buf ), 0 );
		if ( n > 0 ) { resp.append( buf, static_cast<size_t>( n ) ); continue; }
		const int e = n < 0 ? net::last_error() : 0;
		if ( n < 0 && net::interrupted( e ) ) continue;
		if ( n < 0 ) {
#if defined( _WIN32 )
			const bool timed_out = e == WSAETIMEDOUT;
#else
			const bool timed_out = net::would_block( e );
#endif
			*error = timed_out ? std::string( "timed out waiting for the response" ) : "receive failed: " + net::error_text( e );
			net::close_socket( fd );
			return false;
		}
		break;
	}
	net::close_socket( fd );
	if ( resp.compare( 0, 5, "HTTP/" ) != 0 ) {
		*error = "not an HTTP response";
		return false;
	}
	const size_t sp = resp.find( ' ' );
	const int status = sp == std::string::npos ? 0 : std::atoi( resp.c_str() + sp + 1 );
	const size_t split = resp.find( "\r\n\r\n" );
	if ( status != 200 || split == std::string::npos ) {
		*error = "HTTP status " + std::to_string( status ) + " from " + path;
		return false;
	}
	*body = resp.substr( split + 4 );
	return true;
}

} // namespace engine::server::tui
