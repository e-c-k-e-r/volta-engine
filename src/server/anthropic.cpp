#include "engine/server/chat.h"
#include "engine/loader/image.h"
#include "engine/loader/jinja.h"

#define JSON_NOEXCEPTION 1
#include "engine/server/json_safe.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>

namespace engine::server {

namespace {

using json = nlohmann::ordered_json;

bool fail( ApiError* err, const std::string& message, const char* type = "invalid_request_error" ) {
	err->status = 400;
	err->type = type;
	err->message = message;
	return false;
}

// Tool search: a tool with defer_loading stays out of the template's tool list (the prompt's prefix), and a tool_reference block in a tool
// result expands there to the tool's definition, as the template's tool list shows one (Python json.dumps of the {"type": "function",
// "function": ...} entry), so a tool a session discovers joins the conversation without changing the prompt before it (Anthropic's API
// documents the same: deferred tools are not in the system-prompt prefix, a tool_reference expands inline)
struct ToolDefs {
	std::map<std::string, std::string> text;   // every tool's definition by name
	std::set<std::string> deferred;
};

bool tool_defs( const json& tools, ToolDefs* out, ApiError* err ) {
	if ( !tools.is_array() ) return true;
	for ( const auto& t : tools ) {
		bool ok = false;
		const std::string one = normalize_tools( json::array( { t } ).dump(), &ok );
		if ( !ok ) continue;   // the tools check below reports malformed tools
		const json entry = json::parse( one, nullptr, false );
		const std::string name = entry[0]["function"]["name"].get<std::string>();
		out->text[name] = engine::loader::jinja::to_json( engine::loader::jinja::from_json( entry[0].dump() ) );
		if ( t.value( "defer_loading", false ) ) out->deferred.insert( name );
	}
	if ( !out->text.empty() && out->deferred.size() == out->text.size() ) return fail( err, "at least one tool must have defer_loading false" );
	return true;
}

// tool_result content with its tool_reference blocks replaced by the definitions they name (one text block for a run of references)
bool expand_tool_references( const json& v, const ToolDefs& defs, json* out, ApiError* err ) {
	*out = v;
	if ( !v.is_array() ) return true;
	*out = json::array();
	std::string run;
	bool in_run = false;
	for ( const auto& b : v ) {
		if ( b.is_object() && b.value( "type", std::string() ) == "tool_reference" ) {
			const std::string name = b.value( "tool_name", std::string() );
			const auto it = defs.text.find( name );
			const auto framing = ""; //  "Loaded tool definitions, callable from now on:\n" // off-spec, but adding in explicit framing helps odd behavior with QFN (greedy decoding, no thinking)
			if ( it == defs.text.end() ) return fail( err, "tool_reference to '" + name + "', which is not in tools" );
			run += ( in_run ? "\n" : framing ) + it->second;
			in_run = true;
			continue;
		}
		if ( in_run ) out->push_back( { { "type", "text" }, { "text", run } } );
		run.clear();
		in_run = false;
		out->push_back( b );
	}
	if ( in_run ) out->push_back( { { "type", "text" }, { "text", run } } );
	return true;
}

// A document block as text: a plain-text source is inlined, a PDF (or other encoded source) becomes a note the agent can act on
std::string document_text( const json& b ) {
	const json src = b.contains( "source" ) && b["source"].is_object() ? b["source"] : json::object();
	if ( src.value( "type", std::string() ) == "text" && src.contains( "data" ) && src["data"].is_string() ) return src["data"].get<std::string>();
	return "[document omitted: this model cannot read " + src.value( "media_type", std::string( "this document type" ) ) + " files; extract its text with a tool instead]";
}

// Concatenated text of a string-or-blocks value (system, tool_result content)
bool text_of( const json& v, std::string* out, ApiError* err ) {
	if ( v.is_null() ) return true;
	if ( v.is_string() ) {
		*out += v.get<std::string>();
		return true;
	}
	if ( !v.is_array() ) return fail( err, "expected a string or an array of text blocks" );
	for ( const auto& b : v ) {
		if ( b.is_string() ) *out += b.get<std::string>();
		else if ( b.is_object() && b.value( "type", std::string() ) == "text" && b.contains( "text" ) && b["text"].is_string() ) *out += b["text"].get<std::string>();
		else if ( b.is_object() && b.value( "type", std::string() ) == "document" ) *out += document_text( b );
		else if ( b.is_object() && b.contains( "type" ) && b["type"].is_string() ) return fail( err, "unsupported content block type '" + b["type"].get<std::string>() + "' (only text is supported)" );
		else return fail( err, "malformed content block" );
	}
	return true;
}

// An Anthropic image block ({type: image, source: {type: base64, media_type, data}}) -> template part; the bytes go to `images`
bool image_part( const json& b, json* part, std::vector<std::string>* images, ApiError* err ) {
	const json src = b.contains( "source" ) && b["source"].is_object() ? b["source"] : json::object();
	std::string bytes;
	if ( src.value( "type", std::string() ) != "base64" || !src.contains( "data" ) || !src["data"].is_string() ) {
		return fail( err, "image source must be {type: base64, media_type, data} (remote URLs are not fetched)" );
	}
	if ( !engine::loader::base64_decode( src["data"].get<std::string>(), &bytes ) || bytes.empty() ) return fail( err, "image source holds invalid base64" );
	images->push_back( std::move( bytes ) );
	*part = { { "type", "image" } };
	return true;
}

// tool_result content: a string, or text and image blocks (a string when there are no images)
bool tool_content( const json& v, json* out, std::vector<std::string>* images, ApiError* err ) {
	bool has_image = false;
	if ( v.is_array() ) {
		for ( const auto& b : v ) has_image = has_image || ( b.is_object() && b.value( "type", std::string() ) == "image" );
	}
	if ( !has_image ) {
		std::string text;
		if ( !text_of( v, &text, err ) ) return false;
		*out = text;
		return true;
	}
	json parts = json::array();
	for ( const auto& b : v ) {
		const std::string type = b.is_object() ? b.value( "type", std::string() ) : std::string( b.is_string() ? "text" : "" );
		if ( type == "text" ) parts.push_back( { { "type", "text" }, { "text", b.is_string() ? b.get<std::string>() : b.value( "text", std::string() ) } } );
		else if ( type == "document" ) parts.push_back( { { "type", "text" }, { "text", document_text( b ) } } );
		else if ( type == "image" ) {
			json part;
			if ( !image_part( b, &part, images, err ) ) return false;
			parts.push_back( part );
		}
		else return fail( err, "unsupported content block type '" + type + "' in a tool result" );
	}
	*out = parts;
	return true;
}

bool normalize_messages( const json& j, const ToolDefs& defs, json* out, std::vector<std::string>* images, ApiError* err ) {
	*out = json::array();
	if ( j.contains( "system" ) && !j["system"].is_null() ) {
		std::string sys;
		if ( !text_of( j["system"], &sys, err ) ) return false;
		if ( !sys.empty() ) out->push_back( { { "role", "system" }, { "content", sys } } );
	}
	if ( !j.contains( "messages" ) || !j["messages"].is_array() || j["messages"].empty() ) return fail( err, "messages must be a non-empty array" );
	for ( const auto& m : j["messages"] ) {
		if ( !m.is_object() || !m.contains( "role" ) || !m["role"].is_string() ) return fail( err, "every message needs a role" );
		const std::string role = m["role"].get<std::string>();
		if ( role != "user" && role != "assistant" && role != "system" ) return fail( err, "message role must be 'user' or 'assistant'" );
		const json content = m.contains( "content" ) ? m["content"] : json( "" );
		if ( role == "system" ) {
			// Claude Code sends system content inside messages as well; start_chat folds it into the leading system prompt
			std::string text;
			if ( !text_of( content, &text, err ) ) return false;
			out->push_back( { { "role", "system" }, { "content", text } } );
			continue;
		}
		if ( content.is_string() ) {
			out->push_back( { { "role", role }, { "content", content } } );
			continue;
		}
		if ( !content.is_array() ) return fail( err, "message content must be a string or an array of content blocks" );
		if ( role == "user" ) {
			std::string pending;
			bool has_pending = false;
			json parts = json::array();
			bool has_image = false;
			auto flush_text = [&]() {
				if ( has_pending ) parts.push_back( { { "type", "text" }, { "text", pending } } );
				pending.clear();
				has_pending = false;
			};
			// Text-only messages keep the plain string form; a message with images carries its parts in order
			auto flush = [&]() {
				flush_text();
				if ( !parts.empty() ) {
					if ( has_image ) out->push_back( { { "role", "user" }, { "content", parts } } );
					else out->push_back( { { "role", "user" }, { "content", parts[0]["text"] } } );
				}
				parts = json::array();
				has_image = false;
			};
			for ( const auto& b : content ) {
				const std::string type = b.is_object() ? b.value( "type", std::string() ) : std::string( b.is_string() ? "text" : "" );
				if ( type == "text" ) {
					pending += b.is_string() ? b.get<std::string>() : b.value( "text", std::string() );
					has_pending = true;
				}
				else if ( type == "document" ) {
					pending += document_text( b );
					has_pending = true;
				}
				else if ( type == "image" ) {
					flush_text();
					json part;
					if ( !image_part( b, &part, images, err ) ) return false;
					parts.push_back( part );
					has_image = true;
				}
				else if ( type == "tool_result" ) {
					flush();
					json tc, expanded;
					// is_error adds nothing to the text (OpenRouter passes an error result on as it is; Claude Code's text says what failed)
					if ( !expand_tool_references( b.contains( "content" ) ? b["content"] : json(), defs, &expanded, err ) ||
						!tool_content( expanded, &tc, images, err ) ) return false;
					out->push_back( { { "role", "tool" }, { "tool_call_id", b.value( "tool_use_id", std::string() ) }, { "content", tc } } );
				}
				else {
					return fail( err, "unsupported content block type '" + type + "' (text, image and tool_result are supported)" );
				}
			}
			flush();
		}
		else {
			std::string text, thinking;
			bool has_thinking = false;
			json calls = json::array();
			for ( const auto& b : content ) {
				const std::string type = b.is_object() ? b.value( "type", std::string() ) : std::string( b.is_string() ? "text" : "" );
				if ( type == "text" ) {
					text += b.is_string() ? b.get<std::string>() : b.value( "text", std::string() );
				}
				else if ( type == "thinking" ) {
					thinking += b.value( "thinking", std::string() );
					has_thinking = true;
				}
				else if ( type == "redacted_thinking" ) {
					// opaque to us: nothing to render
				}
				else if ( type == "tool_use" ) {
					json input = b.contains( "input" ) && b["input"].is_object() ? b["input"] : json::object();
					json call = json::object();
					call["id"] = b.value( "id", std::string() );
					call["type"] = "function";
					call["function"] = { { "name", b.value( "name", std::string() ) }, { "arguments", input } };
					calls.push_back( call );
				}
				else {
					return fail( err, "unsupported content block type '" + type + "' in an assistant message" );
				}
			}
			json nm = { { "role", "assistant" }, { "content", text } };
			if ( has_thinking ) nm["reasoning_content"] = thinking;
			if ( !calls.empty() ) nm["tool_calls"] = calls;
			out->push_back( nm );
		}
	}
	return true;
}

class AnthropicResponder : public Responder {
public:
	AnthropicResponder( const ChatRequest& req, ConnPtr conn, uint64_t id )
		: conn_( std::move( conn ) ), stream_( req.stream ), model_( req.model ), id_( id ) {
		message_id_ = "msg_" + std::to_string( id );
	}

	void on_prompt( int n ) override { prompt_tokens_ = n; }
	void on_admit( int cached ) override {
		cached_tokens_ = cached;
		if ( stream_ ) ensure_started();   // message_start with the prompt split (a write error shows in the next on_wait)
	}

	bool on_event( const OutputEvent& ev ) override {
		const Kind kind = ev.type == OutputEvent::Type::Reasoning ? Kind::Thinking : ev.type == OutputEvent::Type::Content ? Kind::Text : Kind::Tool;
		if ( kind == Kind::Tool ) {
			const std::string tid = "toolu_" + std::to_string( id_ ) + "_" + std::to_string( tool_index_++ );
			if ( !stream_ ) {
				blocks_.push_back( { { "type", "tool_use" }, { "id", tid }, { "name", ev.call.name }, { "input", json::parse( ev.call.arguments, nullptr, false ) } } );
				return true;
			}
			if ( !close_block() ) return false;
			if ( !open_block( { { "type", "tool_use" }, { "id", tid }, { "name", ev.call.name }, { "input", json::object() } } ) ) return false;
			if ( !delta( { { "type", "input_json_delta" }, { "partial_json", ev.call.arguments } } ) ) return false;
			return close_block();
		}
		if ( !stream_ ) {
			if ( blocks_.empty() || cur_ != kind ) {
				blocks_.push_back( kind == Kind::Thinking ? json( { { "type", "thinking" }, { "thinking", "" }, { "signature", "" } } ) : json( { { "type", "text" }, { "text", "" } } ) );
				cur_ = kind;
			}
			std::string& field = blocks_.back()[kind == Kind::Thinking ? "thinking" : "text"].get_ref<std::string&>();
			field += ev.text;
			return true;
		}
		if ( cur_ != kind || !block_open_ ) {
			if ( !close_block() ) return false;
			if ( !open_block( kind == Kind::Thinking ? json( { { "type", "thinking" }, { "thinking", "" } } ) : json( { { "type", "text" }, { "text", "" } } ) ) ) return false;
			cur_ = kind;
		}
		return delta( kind == Kind::Thinking ? json( { { "type", "thinking_delta" }, { "thinking", ev.text } } ) : json( { { "type", "text_delta" }, { "text", ev.text } } ) );
	}

	bool on_wait() override {
		if ( !stream_ ) return true;
		const auto now = std::chrono::steady_clock::now();
		if ( !started_ ) {
			// the response headers go out at once; message_start waits for the slot (on_admit) so its usage splits the prompt like
			// message_delta's, unless the request is still queued after kQueuedStart
			if ( !sse_started_ ) {
				sse_started_ = true;
				queued_since_ = now;
				if ( !start_sse( conn_ ) ) return false;
			}
			if ( now - queued_since_ < kQueuedStart ) return true;
			if ( !ensure_started() ) return false;
		}
		if ( now - last_ping_ < std::chrono::seconds( 10 ) ) return true;
		last_ping_ = now;
		return event( "ping", { { "type", "ping" } } );
	}

	void on_finish( engine::runtime::FinishReason reason, const std::string& matched, bool had_tool_calls, const Usage& usage ) override {
		using engine::runtime::FinishReason;
		if ( reason == FinishReason::Cancelled || conn_->closed() ) {
			conn_->close_now();
			return;
		}
		const char* stop = had_tool_calls ? "tool_use" : reason == FinishReason::Length ? "max_tokens" : reason == FinishReason::StopString ? "stop_sequence" : "end_turn";
		json stop_seq = reason == FinishReason::StopString ? json( matched ) : json( nullptr );
		if ( stream_ ) {
			if ( !ensure_started() || !close_block() ) return;
			if ( !event( "message_delta", { { "type", "message_delta" }, { "delta", { { "stop_reason", stop }, { "stop_sequence", stop_seq } } },
				{ "usage", usage_json( usage ) } } ) ) return;
			event( "message_stop", { { "type", "message_stop" } } );
			conn_->finish();
			return;
		}
		json msg = { { "id", message_id_ }, { "type", "message" }, { "role", "assistant" }, { "model", model_ }, { "content", blocks_.empty() ? json::array() : blocks_ },
			{ "stop_reason", stop }, { "stop_sequence", stop_seq },
			{ "usage", usage_json( usage ) } };
		send_json( conn_, 200, dump_safe( msg ) );
	}

private:
	static json usage_json( const Usage& u ) {
		json j = { { "input_tokens", u.prompt_tokens - u.cached_tokens }, { "cache_read_input_tokens", u.cached_tokens }, { "output_tokens", u.completion_tokens } };
		if ( !u.probes.empty() ) j["probes"] = probes_json( u.probes );
		return j;
	}

	enum class Kind { None, Thinking, Text, Tool };

	bool event( const char* name, const json& data ) {
		return conn_->write_all( std::string( "event: " ) + name + "\ndata: " + dump_safe( data ) + "\n\n" );
	}

	bool ensure_started() {
		if ( started_ ) return true;
		started_ = true;
		if ( !sse_started_ ) {
			sse_started_ = true;
			if ( !start_sse( conn_ ) ) return false;
		}
		// The prompt split like message_delta's usage once the slot told how much came from the prefix cache; a stream started while the
		// request was still queued carries the whole prompt as input_tokens
		json usage = { { "input_tokens", prompt_tokens_ - std::max( 0, cached_tokens_ ) }, { "output_tokens", 1 } };
		if ( cached_tokens_ >= 0 ) usage["cache_read_input_tokens"] = cached_tokens_;
		return event( "message_start", { { "type", "message_start" }, { "message", { { "id", message_id_ }, { "type", "message" }, { "role", "assistant" }, { "model", model_ },
			{ "content", json::array() }, { "stop_reason", nullptr }, { "stop_sequence", nullptr }, { "usage", usage } } } } );
	}

	bool open_block( const json& block ) {
		if ( !ensure_started() ) return false;
		block_open_ = true;
		return event( "content_block_start", { { "type", "content_block_start" }, { "index", block_index_ }, { "content_block", block } } );
	}

	bool delta( const json& d ) {
		return event( "content_block_delta", { { "type", "content_block_delta" }, { "index", block_index_ }, { "delta", d } } );
	}

	bool close_block() {
		if ( !block_open_ ) return true;
		block_open_ = false;
		if ( cur_ == Kind::Thinking ) {
			if ( !delta( { { "type", "signature_delta" }, { "signature", "" } } ) ) return false;
		}
		const bool ok = event( "content_block_stop", { { "type", "content_block_stop" }, { "index", block_index_ } } );
		++block_index_;
		cur_ = Kind::None;
		return ok;
	}

	ConnPtr conn_;
	bool stream_;
	std::string model_, message_id_;
	uint64_t id_;
	int prompt_tokens_ = 0;
	int cached_tokens_ = -1;   // -1 until the request takes its slot
	static constexpr std::chrono::seconds kQueuedStart{ 30 };
	bool sse_started_ = false, started_ = false, block_open_ = false;   // response headers sent; message_start sent
	std::chrono::steady_clock::time_point queued_since_;
	int block_index_ = 0;
	int tool_index_ = 0;
	Kind cur_ = Kind::None;
	json blocks_ = json::array();
	std::chrono::steady_clock::time_point last_ping_ = std::chrono::steady_clock::now();
};

class AnthropicProtocol : public ChatProtocol {
public:
	bool parse( const std::string& body, ChatRequest* out, ApiError* err ) override {
		json j = json::parse( body, nullptr, false );
		if ( j.is_discarded() || !j.is_object() ) return fail( err, "the request body is not valid JSON" );
		ChatRequest r;
		r.model = j.value( "model", std::string() );
		r.strict_context = true;   // the messages API refuses what does not fit, with errors its clients parse
		ToolDefs defs;
		if ( !tool_defs( j.contains( "tools" ) ? j["tools"] : json(), &defs, err ) ) return false;
		json messages;
		if ( !normalize_messages( j, defs, &messages, &r.images, err ) ) return false;
		r.messages_json = messages.dump();
		r.deferred_tools.assign( defs.deferred.begin(), defs.deferred.end() );

		bool tools_off = j.contains( "tool_choice" ) && j["tool_choice"].is_object() && j["tool_choice"].value( "type", std::string() ) == "none";
		if ( j.contains( "tools" ) && j["tools"].is_array() && !j["tools"].empty() && !tools_off ) {
			// Server tools run on Anthropic's side inside the API call; nothing here can execute them, so they are refused by name rather than
			// offered to the model as empty functions (client tools, custom or typed, are executed by the caller and pass)
			for ( const auto& t : j["tools"] ) {
				const std::string type = t.is_object() ? t.value( "type", std::string() ) : std::string();
				for ( const char* server : { "web_search_", "web_fetch_", "code_execution_", "tool_search_tool_", "mcp_toolset" } ) {
					if ( type.compare( 0, std::strlen( server ), server ) == 0 )
						return fail( err, "server tool '" + t.value( "name", type ) + "' (" + type + ") is not supported: this server cannot run Anthropic's server tools" );
				}
			}
			bool ok = false;
			std::string tools = normalize_tools( j["tools"].dump(), &ok );
			if ( !ok ) return fail( err, "malformed tools" );
			r.tools_json = tools;
		}
		if ( j.contains( "tool_choice" ) && j["tool_choice"].is_object() ) {
			const std::string t = j["tool_choice"].value( "type", std::string() );
			if ( t == "any" ) r.require_tool = true;
			else if ( t == "tool" ) r.force_tool = j["tool_choice"].value( "name", std::string() );
		}
		r.stream = j.value( "stream", false );
		if ( j.contains( "max_tokens" ) && j["max_tokens"].is_number_integer() ) {
			r.max_tokens = j["max_tokens"].get<int>();
			if ( r.max_tokens <= 0 ) return fail( err, "max_tokens must be positive" );
		}
		if ( j.contains( "temperature" ) && j["temperature"].is_number() ) {
			r.temperature = j["temperature"].get<float>();
			if ( r.temperature < 0.0f || r.temperature > 1.0f ) return fail( err, "temperature must be between 0 and 1" );
		}
		if ( j.contains( "top_p" ) && j["top_p"].is_number() ) r.top_p = j["top_p"].get<float>();
		if ( j.contains( "top_k" ) && j["top_k"].is_number_integer() ) r.top_k = j["top_k"].get<int>();
		// extensions (not in the Anthropic API): the same penalties as the OpenAI front end
		for ( const char* key : { "presence_penalty", "frequency_penalty" } ) {
			if ( j.contains( key ) && j[key].is_number() ) {
				const float v = j[key].get<float>();
				if ( v < -2.0f || v > 2.0f ) return fail( err, std::string( key ) + " must be between -2 and 2" );
				( key[0] == 'p' ? r.presence_penalty : r.frequency_penalty ) = v;
			}
		}
		if ( j.contains( "repetition_penalty" ) && j["repetition_penalty"].is_number() ) {
			r.repetition_penalty = j["repetition_penalty"].get<float>();
			if ( r.repetition_penalty <= 0.0f ) return fail( err, "repetition_penalty must be positive" );
		}
		if ( j.contains( "stop_on_loop" ) && j["stop_on_loop"].is_boolean() ) r.stop_on_loop = j["stop_on_loop"].get<bool>() ? 1 : 0;
		if ( j.contains( "stop_sequences" ) && j["stop_sequences"].is_array() ) {
			for ( const auto& s : j["stop_sequences"] ) {
				if ( s.is_string() ) r.stop.push_back( s.get<std::string>() );
			}
		}
		if ( j.contains( "thinking" ) && j["thinking"].is_object() ) {
			const std::string t = j["thinking"].value( "type", std::string() );
			if ( t == "enabled" && j["thinking"].contains( "budget_tokens" ) && j["thinking"]["budget_tokens"].is_number_integer() ) r.thinking_budget = j["thinking"]["budget_tokens"].get<int>();
			if ( t == "enabled" || t == "adaptive" ) r.enable_thinking = 1;
			else if ( t == "disabled" ) r.enable_thinking = 0;
		}
		// The effort the client asks for (Claude Code sends output_config.effort, high by default), mapped onto the model's own levels like the
		// OpenAI endpoint's reasoning_effort; without one the chat template's default applies
		if ( j.contains( "output_config" ) && j["output_config"].is_object() && j["output_config"].contains( "effort" ) && j["output_config"]["effort"].is_string() )
			r.reasoning_effort = j["output_config"]["effort"].get<std::string>();
		// runtime steering (server option steer): a control-vector file by name, its strength and scope, and the reflection-marker logit penalty
		if ( j.contains( "steer_vector" ) && j["steer_vector"].is_string() ) r.steer_vector = j["steer_vector"].get<std::string>();
		if ( j.contains( "steer_scale" ) && j["steer_scale"].is_number() ) r.steer_scale = j["steer_scale"].get<float>();
		if ( j.contains( "steer_scope" ) && j["steer_scope"].is_string() ) r.steer_scope = j["steer_scope"].get<std::string>();
		if ( j.contains( "priority" ) && j["priority"].is_number_integer() ) r.priority = j["priority"].get<int>();
		if ( j.contains( "probes" ) ) {
			if ( j["probes"].is_string() ) {
				const std::string v = j["probes"].get<std::string>();
				for ( size_t p = 0; p < v.size(); ) {
					const size_t q = std::min( v.find( ',', p ), v.size() );
					if ( q > p ) r.probes.push_back( v.substr( p, q - p ) );
					p = q + 1;
				}
			}
			else if ( j["probes"].is_array() ) {
				for ( const auto& x : j["probes"] ) {
					if ( !x.is_string() ) return fail( err, "probes must be a string or an array of strings" );
					r.probes.push_back( x.get<std::string>() );
				}
			}
			else return fail( err, "probes must be a string or an array of strings" );
		}
		if ( j.contains( "steer_gate_threshold" ) && j["steer_gate_threshold"].is_number() ) r.probe_threshold = j["steer_gate_threshold"].get<float>();
		if ( j.contains( "steer_edit_strength" ) && j["steer_edit_strength"].is_number() ) r.probe_edit_strength = j["steer_edit_strength"].get<float>();
		if ( j.contains( "steer_hedge_strength" ) && j["steer_hedge_strength"].is_number() ) r.probe_hedge_strength = j["steer_hedge_strength"].get<float>();
		if ( j.contains( "steer_push" ) && j["steer_push"].is_number() ) r.probe_push = j["steer_push"].get<float>();
		if ( j.contains( "steer_directions" ) && j["steer_directions"].is_number() ) r.probe_directions = j["steer_directions"].get<float>();
		if ( j.contains( "steer_keep_norm" ) && ( j["steer_keep_norm"].is_number() || j["steer_keep_norm"].is_boolean() ) ) r.probe_keep_norm = j["steer_keep_norm"].is_boolean() ? ( j["steer_keep_norm"].get<bool>() ? 1.0f : 0.0f ) : j["steer_keep_norm"].get<float>();
		if ( j.contains( "steer_edit_layers" ) && j["steer_edit_layers"].is_string() ) r.probe_edit_layers = j["steer_edit_layers"].get<std::string>();
		if ( j.contains( "steer_probe" ) && j["steer_probe"].is_boolean() ) {
			r.steer_probe = j["steer_probe"].get<bool>();
			r.steer_probe_set = true;
		}
		if ( j.contains( "think_penalty" ) && j["think_penalty"].is_number() ) r.think_penalty = j["think_penalty"].get<float>();
		*out = std::move( r );
		return true;
	}

	std::shared_ptr<Responder> make_responder( const ChatRequest& req, const ConnPtr& conn, uint64_t request_id ) override {
		return std::make_shared<AnthropicResponder>( req, conn, request_id );
	}

	bool anthropic_errors() const override { return true; }
};

} // namespace

std::unique_ptr<ChatProtocol> make_anthropic_protocol() { return std::make_unique<AnthropicProtocol>(); }

} // namespace engine::server
