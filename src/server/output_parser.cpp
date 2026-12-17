#include "engine/server/output_parser.h"

#define JSON_NOEXCEPTION 1
#include <nlohmann/json.hpp>

#include <algorithm>

namespace engine::server {

namespace {

const char* const kThinkOpen = "<think>";
const char* const kThinkClose = "</think>";
const char* const kCallOpen = "<tool_call>";
const char* const kCallClose = "</tool_call>";

bool is_ws( char c ) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Length of the longest suffix of s that is a proper prefix of marker (text that may still become the marker)
size_t partial_suffix( const std::string& s, const std::string& marker ) {
	const size_t max = std::min( s.size(), marker.size() - 1 );
	for ( size_t n = max; n > 0; --n ) {
		if ( s.compare( s.size() - n, n, marker, 0, n ) == 0 ) return n;
	}
	return 0;
}

// A value the model wrote as JSON, as written: the text without the whitespace outside strings. Re-serializing the parsed value would
// round integers past 64 bits and rewrite 1.50 as 1.5. False when the text is not JSON (NaN, Infinity) or holds a number outside the
// double range (1e999 would re-serialize as null): the caller keeps those as strings.
bool json_as_written( const std::string& text, std::string* out ) {
	const auto j = nlohmann::json::parse( text, nullptr, false );
	if ( text.empty() || j.is_discarded() ) return false;   // includes numbers outside the double range, which the API layers could not re-parse
	std::string o;
	o.reserve( text.size() );
	bool in_str = false, esc = false;
	for ( char c : text ) {
		if ( in_str ) {
			o += c;
			if ( esc ) esc = false;
			else if ( c == '\\' ) esc = true;
			else if ( c == '"' ) in_str = false;
			continue;
		}
		if ( is_ws( c ) ) continue;
		if ( c == '"' ) in_str = true;
		o += c;
	}
	*out = std::move( o );
	return true;
}

// Gemma 4's argument syntax as JSON text: <|"|>string<|"|>, {key:value,...} (keys bare or quoted), [values], numbers, true / false /
// null; a bare word that is none of those becomes a string. Advances `p`; false on a malformed value.
const char* const kGemmaQuote = "<|\"|>";

bool gemma_value( const std::string& s, size_t& p, std::string* out );

void gemma_ws( const std::string& s, size_t& p ) {
	while ( p < s.size() && is_ws( s[p] ) ) ++p;
}

bool gemma_string( const std::string& s, size_t& p, std::string* raw ) {
	const size_t q = std::char_traits<char>::length( kGemmaQuote );
	if ( s.compare( p, q, kGemmaQuote ) != 0 ) return false;
	const size_t e = s.find( kGemmaQuote, p + q );
	if ( e == std::string::npos ) return false;
	*raw = s.substr( p + q, e - p - q );
	p = e + q;
	return true;
}

bool gemma_object( const std::string& s, size_t& p, std::string* out ) {
	// at '{'
	++p;
	std::string obj = "{";
	bool first = true;
	for ( ;; ) {
		gemma_ws( s, p );
		if ( p >= s.size() ) return false;
		if ( s[p] == '}' ) { ++p; break; }
		if ( !first ) {
			if ( s[p] != ',' ) return false;
			++p;
			gemma_ws( s, p );
		}
		std::string key;
		if ( !gemma_string( s, p, &key ) ) {
			const size_t k0 = p;
			while ( p < s.size() && s[p] != ':' && s[p] != '}' && s[p] != ',' ) ++p;
			key = s.substr( k0, p - k0 );
			while ( !key.empty() && is_ws( key.back() ) ) key.pop_back();
		}
		gemma_ws( s, p );
		if ( p >= s.size() || s[p] != ':' ) return false;
		++p;
		std::string v;
		if ( !gemma_value( s, p, &v ) ) return false;
		obj += ( first ? "" : "," ) + nlohmann::json( key ).dump() + ":" + v;
		first = false;
	}
	*out = obj + "}";
	return true;
}

bool gemma_value( const std::string& s, size_t& p, std::string* out ) {
	gemma_ws( s, p );
	if ( p >= s.size() ) return false;
	std::string raw;
	if ( gemma_string( s, p, &raw ) ) {
		*out = nlohmann::json( raw ).dump();
		return true;
	}
	if ( s[p] == '{' ) return gemma_object( s, p, out );
	if ( s[p] == '[' ) {
		++p;
		std::string arr = "[";
		bool first = true;
		for ( ;; ) {
			gemma_ws( s, p );
			if ( p >= s.size() ) return false;
			if ( s[p] == ']' ) { ++p; break; }
			if ( !first ) {
				if ( s[p] != ',' ) return false;
				++p;
			}
			std::string v;
			if ( !gemma_value( s, p, &v ) ) return false;
			arr += ( first ? "" : "," ) + v;
			first = false;
		}
		*out = arr + "]";
		return true;
	}
	// a scalar runs to the next separator
	const size_t b = p;
	while ( p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' ) ++p;
	std::string word = s.substr( b, p - b );
	while ( !word.empty() && is_ws( word.back() ) ) word.pop_back();
	std::string as_written;
	*out = ( json_as_written( word, &as_written ) && as_written.front() != '"' ) ? as_written : nlohmann::json( word ).dump();
	return true;
}

} // namespace

ToolSchemas tool_schemas_from_json( const std::string& tools_json ) {
	ToolSchemas out;
	if ( tools_json.empty() ) return out;
	auto j = nlohmann::json::parse( tools_json, nullptr, false );
	if ( j.is_discarded() || !j.is_array() ) return out;
	for ( const auto& t : j ) {
		const nlohmann::json& f = ( t.is_object() && t.contains( "function" ) ) ? t["function"] : t;
		if ( !f.is_object() || !f.contains( "name" ) || !f["name"].is_string() ) continue;
		auto& params = out[f["name"].get<std::string>()];
		const nlohmann::json* schema = nullptr;
		if ( f.contains( "parameters" ) ) schema = &f["parameters"];
		else if ( f.contains( "input_schema" ) ) schema = &f["input_schema"];
		if ( !schema || !schema->is_object() || !schema->contains( "properties" ) || !( *schema )["properties"].is_object() ) continue;
		for ( auto it = ( *schema )["properties"].begin(); it != ( *schema )["properties"].end(); ++it ) {
			std::string type;
			if ( it.value().is_object() && it.value().contains( "type" ) && it.value()["type"].is_string() ) type = it.value()["type"].get<std::string>();
			params[it.key()] = type;
		}
	}
	return out;
}

OutputParser::OutputParser( engine::loader::ModelFamily family, bool starts_in_reasoning, ToolSchemas schemas )
	: family_( family ), schemas_( std::move( schemas ) ), state_( starts_in_reasoning ? State::Reasoning : State::Content ) {
	think_open_ = kThinkOpen;
	think_close_ = kThinkClose;
	if ( family_ == engine::loader::ModelFamily::DEEPSEEK ) {
		call_open_ = "<｜DSML｜ invoke";
		call_close_ = "</｜DSML｜ invoke>";
		wrappers_ = { "<｜DSML｜ calls>", "</｜DSML｜ calls>" };
	}
	else if ( family_ == engine::loader::ModelFamily::GEMMA ) {
		call_open_ = "<|tool_call>";
		call_close_ = "<tool_call|>";
		think_open_ = "<|channel>thought";
		think_close_ = "<channel|>";
	}
	else if ( family_ == engine::loader::ModelFamily::MISTRAL ) {
		// [TOOL_CALLS]name[ARGS]{...}: no closing marker; a call runs to the next [TOOL_CALLS] or the end of the reply
		call_open_ = "[TOOL_CALLS]";
		call_close_ = "[TOOL_CALLS]";
		think_open_ = "[THINK]";
		think_close_ = "[/THINK]";
	}
	else {
		call_open_ = kCallOpen;
		call_close_ = kCallClose;
	}
}

void OutputParser::feed( const std::string& text, std::vector<OutputEvent>& events ) {
	buf_ += text;
	process( events, false );
}

void OutputParser::finish( std::vector<OutputEvent>& events ) {
	process( events, true );
}

void OutputParser::end_section() {
	lead_trim_ = true;
	pending_ws_.clear();
}

void OutputParser::emit_text( OutputEvent::Type type, const std::string& s, std::vector<OutputEvent>& events ) {
	std::string t = s;
	if ( lead_trim_ ) {
		size_t k = 0;
		while ( k < t.size() && is_ws( t[k] ) ) ++k;
		t.erase( 0, k );
		if ( t.empty() ) return;
		lead_trim_ = false;
	}
	t = pending_ws_ + t;
	size_t e = t.size();
	while ( e > 0 && is_ws( t[e - 1] ) ) --e;
	pending_ws_ = t.substr( e );
	t.resize( e );
	if ( t.empty() ) return;
	OutputEvent ev;
	ev.type = type;
	ev.text = std::move( t );
	events.push_back( std::move( ev ) );
	if ( type == OutputEvent::Type::Content ) emitted_any_ = true;
}

void OutputParser::process( std::vector<OutputEvent>& events, bool final ) {
	for ( ;; ) {
		if ( state_ == State::Reasoning ) {
			const size_t p = buf_.find( think_close_ );
			if ( p != std::string::npos ) {
				emit_text( OutputEvent::Type::Reasoning, buf_.substr( 0, p ), events );
				buf_.erase( 0, p + think_close_.size() );
				end_section();
				state_ = State::Content;
				continue;
			}
			const size_t safe = final ? buf_.size() : buf_.size() - partial_suffix( buf_, think_close_ );
			emit_text( OutputEvent::Type::Reasoning, buf_.substr( 0, safe ), events );
			buf_.erase( 0, safe );
			return;
		}
		if ( state_ == State::Content ) {
			const size_t pc = buf_.find( call_open_ );
			const size_t pt = emitted_any_ || saw_tool_call_ ? std::string::npos : buf_.find( think_open_ );
			// a calls-block wrapper: the text before it is content, the marker itself is dropped
			size_t pw = std::string::npos, wlen = 0;
			for ( const std::string& w : wrappers_ ) {
				const size_t p = buf_.find( w );
				if ( p < pw ) { pw = p; wlen = w.size(); }
			}
			if ( pw != std::string::npos && pw < pc && pw < pt ) {
				emit_text( OutputEvent::Type::Content, buf_.substr( 0, pw ), events );
				buf_.erase( 0, pw + wlen );
				continue;
			}
			if ( pt != std::string::npos && ( pc == std::string::npos || pt < pc ) ) {
				emit_text( OutputEvent::Type::Content, buf_.substr( 0, pt ), events );
				buf_.erase( 0, pt + think_open_.size() );
				end_section();
				state_ = State::Reasoning;
				continue;
			}
			if ( pc != std::string::npos ) {
				emit_text( OutputEvent::Type::Content, buf_.substr( 0, pc ), events );
				buf_.erase( 0, pc + call_open_.size() );
				end_section();
				state_ = State::ToolCall;
				continue;
			}
			size_t hold = partial_suffix( buf_, call_open_ );
			for ( const std::string& w : wrappers_ ) hold = std::max( hold, partial_suffix( buf_, w ) );
			if ( !emitted_any_ && !saw_tool_call_ ) hold = std::max( hold, partial_suffix( buf_, think_open_ ) );
			const size_t safe = final ? buf_.size() : buf_.size() - hold;
			emit_text( OutputEvent::Type::Content, buf_.substr( 0, safe ), events );
			buf_.erase( 0, safe );
			return;
		}
		// State::ToolCall
		const size_t p = buf_.find( call_close_ );
		if ( p == std::string::npos ) {
			if ( final ) {
				// generation stopped inside the call: a call whose last part is complete is still a call (the closing marker was all that
				// was left); anything shorter goes back as content rather than being dropped
				ToolCallOut call;
				if ( call_complete( buf_ ) && parse_tool_call( buf_, &call ) ) {
					OutputEvent ev;
					ev.type = OutputEvent::Type::ToolCall;
					ev.call = std::move( call );
					events.push_back( std::move( ev ) );
					saw_tool_call_ = true;
				}
				else emit_text( OutputEvent::Type::Content, call_open_ + buf_, events );
				buf_.clear();
			}
			return;
		}
		ToolCallOut call;
		const std::string body = buf_.substr( 0, p );
		// Mistral: the next call's opening marker ends this one and stays for the content state to open that call
		buf_.erase( 0, p + ( family_ == engine::loader::ModelFamily::MISTRAL ? 0 : call_close_.size() ) );
		if ( parse_tool_call( body, &call ) ) {
			OutputEvent ev;
			ev.type = OutputEvent::Type::ToolCall;
			ev.call = std::move( call );
			events.push_back( std::move( ev ) );
			saw_tool_call_ = true;
		}
		else {
			emit_text( OutputEvent::Type::Content, call_open_ + body + ( family_ == engine::loader::ModelFamily::MISTRAL ? "" : call_close_ ), events );
		}
		end_section();
		state_ = State::Content;
	}
}

bool OutputParser::call_complete( const std::string& body ) const {
	std::string b = body;
	while ( !b.empty() && is_ws( b.back() ) ) b.pop_back();
	auto ends_with = [&]( const std::string& m ) { return b.size() >= m.size() && b.compare( b.size() - m.size(), m.size(), m ) == 0; };
	switch ( family_ ) {
		case engine::loader::ModelFamily::DEEPSEEK: return ends_with( "</｜DSML｜ parameter>" );
		case engine::loader::ModelFamily::GLM: return ends_with( "</arg_value>" );
		case engine::loader::ModelFamily::GEMMA: return ends_with( "}" );   // parse_tool_call checks that the object closes there
		case engine::loader::ModelFamily::MISTRAL: return b.find( "[ARGS]" ) != std::string::npos;   // parse_tool_call checks the arguments are whole JSON
		default: return ends_with( "</function>" );
	}
}

std::string OutputParser::decode_value( const std::string& tool, const std::string& key, const std::string& raw ) const {
	// returns the JSON text of the argument value
	std::string type;
	auto t = schemas_.find( tool );
	if ( t != schemas_.end() ) {
		auto k = t->second.find( key );
		if ( k != t->second.end() ) type = k->second;
	}
	if ( type != "string" ) {
		std::string trimmed = raw;
		size_t b = 0, e = trimmed.size();
		while ( b < e && is_ws( trimmed[b] ) ) ++b;
		while ( e > b && is_ws( trimmed[e - 1] ) ) --e;
		trimmed = trimmed.substr( b, e - b );
		std::string as_written;
		if ( json_as_written( trimmed, &as_written ) ) return as_written;
	}
	return nlohmann::json( raw ).dump();
}

bool OutputParser::parse_tool_call( const std::string& body, ToolCallOut* out ) const {
	std::string name;
	std::vector<std::pair<std::string, std::string>> raw_args;
	if ( family_ == engine::loader::ModelFamily::DEEPSEEK ) {
		// body: ` name="n">\n<｜DSML｜ parameter name="k" string="true|false">v</｜DSML｜ parameter>\n...`; string="false" values are JSON
		const std::string popen = "<｜DSML｜ parameter name=\"", pclose = "</｜DSML｜ parameter>";
		const size_t ns = body.find( "name=\"" );
		const size_t ne = ns == std::string::npos ? ns : body.find( '"', ns + 6 );
		if ( ns == std::string::npos || ne == std::string::npos ) return false;
		name = body.substr( ns + 6, ne - ns - 6 );
		std::string args = "{";
		size_t pos = ne;
		for ( int k = 0;; ++k ) {
			const size_t ps = body.find( popen, pos );
			if ( ps == std::string::npos ) break;
			const size_t ke = body.find( '"', ps + popen.size() );
			if ( ke == std::string::npos ) return false;
			const std::string key = body.substr( ps + popen.size(), ke - ps - popen.size() );
			const size_t ss = body.find( "string=\"", ke );
			const size_t gt = body.find( '>', ke );
			if ( gt == std::string::npos ) return false;
			const bool is_str = ss != std::string::npos && ss < gt && body.compare( ss + 8, 4, "true" ) == 0;
			size_t ve = body.find( pclose, gt );
			const bool last_open = ve == std::string::npos;   // a missing close on the last parameter: the value runs to the end
			if ( last_open ) ve = body.size();
			const std::string raw = body.substr( gt + 1, ve - gt - 1 );
			std::string value = nlohmann::json( raw ).dump();
			if ( !is_str ) json_as_written( raw, &value );
			args += ( k ? "," : "" ) + nlohmann::json( key ).dump() + ":" + value;
			if ( last_open ) break;
			pos = ve + pclose.size();
		}
		out->name = name;
		out->arguments = args + "}";
		return !name.empty();
	}
	if ( family_ == engine::loader::ModelFamily::MISTRAL ) {
		// body: name[ARGS]{...} (the arguments as JSON)
		const size_t a = body.find( "[ARGS]" );
		if ( a == std::string::npos ) return false;
		name = body.substr( 0, a );
		while ( !name.empty() && is_ws( name.back() ) ) name.pop_back();
		while ( !name.empty() && is_ws( name.front() ) ) name.erase( 0, 1 );
		std::string args = body.substr( a + 6 ), as_written;
		while ( !args.empty() && is_ws( args.back() ) ) args.pop_back();
		if ( name.empty() || !json_as_written( args, &as_written ) || as_written.empty() || as_written.front() != '{' ) return false;
		out->name = name;
		out->arguments = as_written;
		return true;
	}
	if ( family_ == engine::loader::ModelFamily::GEMMA ) {
		// body: call:name{key:value,...}
		size_t p = body.find( "call:" );
		if ( p == std::string::npos ) return false;
		p += 5;
		const size_t brace = body.find( '{', p );
		if ( brace == std::string::npos ) return false;
		name = body.substr( p, brace - p );
		while ( !name.empty() && is_ws( name.back() ) ) name.pop_back();
		size_t q = brace;
		std::string args;
		if ( name.empty() || !gemma_object( body, q, &args ) ) return false;
		out->name = name;
		out->arguments = args;
		return true;
	}
	if ( family_ == engine::loader::ModelFamily::GLM ) {
		const size_t k = body.find( "<arg_key>" );
		name = body.substr( 0, k );
		size_t pos = k;
		while ( pos != std::string::npos && pos < body.size() ) {
			const size_t ks = body.find( "<arg_key>", pos );
			if ( ks == std::string::npos ) break;
			const size_t ke = body.find( "</arg_key>", ks );
			const size_t vs = body.find( "<arg_value>", ke == std::string::npos ? ks : ke );
			size_t ve = vs == std::string::npos ? std::string::npos : body.find( "</arg_value>", vs );
			if ( ke == std::string::npos || vs == std::string::npos ) return false;
			// a missing </arg_value> on the last argument is tolerated: the value runs to the end of the call
			const bool last_open = ve == std::string::npos;
			if ( last_open ) ve = body.size();
			raw_args.emplace_back( body.substr( ks + 9, ke - ks - 9 ), body.substr( vs + 11, ve - vs - 11 ) );
			pos = last_open ? body.size() : ve + 12;
		}
	}
	else {
		const size_t fs = body.find( "<function=" );
		if ( fs == std::string::npos ) return false;
		const size_t fe = body.find( '>', fs );
		if ( fe == std::string::npos ) return false;
		name = body.substr( fs + 10, fe - fs - 10 );
		size_t pos = fe + 1;
		for ( ;; ) {
			const size_t ps = body.find( "<parameter=", pos );
			if ( ps == std::string::npos ) break;
			const size_t pe = body.find( '>', ps );
			if ( pe == std::string::npos ) return false;
			size_t ve = body.find( "</parameter>", pe );
			// a missing </parameter> on the last parameter is tolerated: the value runs to </function> or the end
			bool last_open = false;
			if ( ve == std::string::npos ) {
				last_open = true;
				ve = body.find( "</function>", pe );
				if ( ve == std::string::npos ) ve = body.size();
			}
			std::string v = body.substr( pe + 1, ve - pe - 1 );
			// the template wraps each value in one newline on either side
			if ( !v.empty() && v.front() == '\n' ) v.erase( 0, 1 );
			if ( !v.empty() && v.back() == '\n' ) v.pop_back();
			raw_args.emplace_back( body.substr( ps + 11, pe - ps - 11 ), std::move( v ) );
			if ( last_open ) break;
			pos = ve + 12;
		}
	}
	while ( !name.empty() && is_ws( name.back() ) ) name.pop_back();
	while ( !name.empty() && is_ws( name.front() ) ) name.erase( 0, 1 );
	if ( name.empty() ) return false;
	std::string args = "{";
	for ( size_t k = 0; k < raw_args.size(); ++k ) {
		if ( k ) args += ",";
		args += nlohmann::json( raw_args[k].first ).dump() + ":" + decode_value( name, raw_args[k].first, raw_args[k].second );
	}
	args += "}";
	out->name = name;
	out->arguments = args;
	return true;
}

} // namespace engine::server
