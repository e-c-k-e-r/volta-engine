#include "net.h"

#include <cstring>
#include <mutex>

namespace engine::server::net {

#if defined( _WIN32 )
bool startup() {
	static std::once_flag once;
	static bool ok = false;
	std::call_once( once, [] {
		WSADATA data;
		ok = WSAStartup( MAKEWORD( 2, 2 ), &data ) == 0;
	} );
	return ok;
}

std::string error_text( int e ) {
	char buf[256] = {};
	const DWORD n = FormatMessageA( FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, static_cast<DWORD>( e ), 0, buf, sizeof( buf ), nullptr );
	std::string s( buf, n );
	while ( !s.empty() && ( s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.' ) ) s.pop_back();
	return s.empty() ? "error " + std::to_string( e ) : s;
}
#else
std::string error_text( int e ) { return std::strerror( e ); }
#endif

} // namespace engine::server::net
