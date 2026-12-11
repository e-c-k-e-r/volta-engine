#include "engine/server/tui/term.h"

#include <cerrno>
#if defined( _WIN32 )
	#ifndef WIN32_LEAN_AND_MEAN
		#define WIN32_LEAN_AND_MEAN
	#endif
	#ifndef NOMINMAX
		#define NOMINMAX
	#endif
	#include <windows.h>
	#include <conio.h>
	#include <io.h>
	#include <cstdio>
	#include <chrono>
	#include <thread>
#else
	#include <poll.h>
	#include <sys/ioctl.h>
	#include <unistd.h>
#endif

namespace engine::server::tui {

#if defined( _WIN32 )

bool Terminal::open() {
	if ( out_fd_ >= 0 ) return true;
	if ( !_isatty( _fileno( stdin ) ) || !_isatty( _fileno( stdout ) ) ) return false;
	HANDLE in = GetStdHandle( STD_INPUT_HANDLE ), out = GetStdHandle( STD_OUTPUT_HANDLE );
	DWORD in_mode = 0, out_mode = 0;
	if ( !GetConsoleMode( in, &in_mode ) || !GetConsoleMode( out, &out_mode ) ) return false;
	// escape sequences on the output; no line editing or echo on the input (Ctrl-C stays a signal: ENABLE_PROCESSED_INPUT)
	if ( !SetConsoleMode( out, out_mode | ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING ) ) return false;
	SetConsoleMode( in, ( in_mode & ~static_cast<DWORD>( ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT ) ) | ENABLE_PROCESSED_INPUT );
	saved_in_mode_ = in_mode;
	saved_out_mode_ = out_mode;
	out_fd_ = _dup( _fileno( stdout ) );
	if ( out_fd_ < 0 ) {
		SetConsoleMode( out, out_mode );
		SetConsoleMode( in, in_mode );
		return false;
	}
	out_handle_ = reinterpret_cast<void*>( _get_osfhandle( out_fd_ ) );
	write( "\x1b[?1049h\x1b[?25l\x1b[2J" );   // alternate screen, hidden cursor
	return true;
}

void Terminal::close() {
	if ( out_fd_ < 0 ) return;
	write( "\x1b[0m\x1b[?25h\x1b[?1049l" );
	SetConsoleMode( static_cast<HANDLE>( out_handle_ ), saved_out_mode_ );
	SetConsoleMode( GetStdHandle( STD_INPUT_HANDLE ), saved_in_mode_ );
	_close( out_fd_ );
	out_fd_ = -1;
	out_handle_ = nullptr;
}

void Terminal::size( int* rows, int* cols ) const {
	CONSOLE_SCREEN_BUFFER_INFO info = {};
	HANDLE h = out_handle_ ? static_cast<HANDLE>( out_handle_ ) : GetStdHandle( STD_OUTPUT_HANDLE );
	if ( GetConsoleScreenBufferInfo( h, &info ) && info.srWindow.Bottom > info.srWindow.Top && info.srWindow.Right > info.srWindow.Left ) {
		*rows = info.srWindow.Bottom - info.srWindow.Top + 1;
		*cols = info.srWindow.Right - info.srWindow.Left + 1;
		return;
	}
	*rows = 24;
	*cols = 80;
}

int Terminal::read_key( int timeout_ms ) {
	// conio's keys: a special key is a 0 or 0xE0 prefix and its scan code
	const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds( timeout_ms );
	while ( !_kbhit() ) {
		if ( std::chrono::steady_clock::now() >= until ) return KEY_NONE;
		std::this_thread::sleep_for( std::chrono::milliseconds( 10 ) );
	}
	const int c = _getch();
	if ( c == 0 || c == 0xE0 ) {
		switch ( _getch() ) {
			case 72: return KEY_UP;
			case 80: return KEY_DOWN;
			case 75: return KEY_LEFT;
			case 77: return KEY_RIGHT;
			case 71: return KEY_HOME;
			case 79: return KEY_END;
			case 73: return KEY_PGUP;
			case 81: return KEY_PGDN;
			case 15: return KEY_BTAB;
			default: return KEY_NONE;
		}
	}
	if ( c == '\t' ) return KEY_TAB;
	if ( c == 0x1b ) return KEY_ESC;
	return c;
}

void Terminal::write( const std::string& s ) {
	if ( out_fd_ < 0 ) return;
	size_t done = 0;
	while ( done < s.size() ) {
		const int n = _write( out_fd_, s.data() + done, static_cast<unsigned>( s.size() - done ) );
		if ( n <= 0 ) return;
		done += static_cast<size_t>( n );
	}
}

#else

bool Terminal::open() {
	if ( out_fd_ >= 0 ) return true;
	if ( !isatty( STDIN_FILENO ) || !isatty( STDOUT_FILENO ) ) return false;
	if ( tcgetattr( STDIN_FILENO, &saved_ ) != 0 ) return false;
	termios raw = saved_;
	raw.c_lflag &= ~static_cast<tcflag_t>( ICANON | ECHO );   // ISIG stays on: Ctrl-C reaches the server's own handler
	raw.c_iflag &= ~static_cast<tcflag_t>( IXON | ICRNL );
	raw.c_cc[VMIN] = 0;
	raw.c_cc[VTIME] = 0;
	if ( tcsetattr( STDIN_FILENO, TCSANOW, &raw ) != 0 ) return false;
	out_fd_ = dup( STDOUT_FILENO );
	if ( out_fd_ < 0 ) {
		tcsetattr( STDIN_FILENO, TCSANOW, &saved_ );
		return false;
	}
	write( "\x1b[?1049h\x1b[?25l\x1b[2J" );   // alternate screen, hidden cursor
	return true;
}

void Terminal::close() {
	if ( out_fd_ < 0 ) return;
	write( "\x1b[0m\x1b[?25h\x1b[?1049l" );
	tcsetattr( STDIN_FILENO, TCSANOW, &saved_ );
	::close( out_fd_ );
	out_fd_ = -1;
}

void Terminal::size( int* rows, int* cols ) const {
	winsize ws = {};
	if ( ioctl( out_fd_ >= 0 ? out_fd_ : STDOUT_FILENO, TIOCGWINSZ, &ws ) == 0 && ws.ws_row > 0 && ws.ws_col > 0 ) {
		*rows = ws.ws_row;
		*cols = ws.ws_col;
	}
	else {
		*rows = 24;
		*cols = 80;
	}
}

namespace {

bool next_byte( int timeout_ms, unsigned char* c ) {
	pollfd p = { STDIN_FILENO, POLLIN, 0 };
	if ( poll( &p, 1, timeout_ms ) <= 0 ) return false;
	return read( STDIN_FILENO, c, 1 ) == 1;
}

} // namespace

int Terminal::read_key( int timeout_ms ) {
	unsigned char c = 0;
	if ( !next_byte( timeout_ms, &c ) ) return KEY_NONE;
	if ( c == '\t' ) return KEY_TAB;
	if ( c != 0x1b ) return c;
	unsigned char b = 0;
	if ( !next_byte( 25, &b ) ) return KEY_ESC;
	if ( b != '[' && b != 'O' ) return KEY_ESC;
	unsigned char d = 0;
	if ( !next_byte( 25, &d ) ) return KEY_ESC;
	switch ( d ) {
		case 'A': return KEY_UP;
		case 'B': return KEY_DOWN;
		case 'C': return KEY_RIGHT;
		case 'D': return KEY_LEFT;
		case 'H': return KEY_HOME;
		case 'F': return KEY_END;
		case 'Z': return KEY_BTAB;
		default: break;
	}
	if ( d >= '0' && d <= '9' ) {   // CSI n ~
		unsigned char t = 0;
		while ( next_byte( 25, &t ) && t != '~' && ( t < 0x40 || t > 0x7e ) ) {}
		switch ( d ) {
			case '1': case '7': return KEY_HOME;
			case '4': case '8': return KEY_END;
			case '5': return KEY_PGUP;
			case '6': return KEY_PGDN;
			default: break;
		}
	}
	return KEY_NONE;
}

void Terminal::write( const std::string& s ) {
	if ( out_fd_ < 0 ) return;
	size_t done = 0;
	while ( done < s.size() ) {
		const ssize_t n = ::write( out_fd_, s.data() + done, s.size() - done );
		if ( n < 0 ) {
			if ( errno == EINTR ) continue;
			if ( errno == EAGAIN ) {
				pollfd p = { out_fd_, POLLOUT, 0 };
				poll( &p, 1, 50 );
				continue;
			}
			return;
		}
		done += static_cast<size_t>( n );
	}
}

#endif

} // namespace engine::server::tui
