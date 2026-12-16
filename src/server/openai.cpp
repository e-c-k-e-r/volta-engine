#include "engine/server/chat.h"
#include "engine/loader/image.h"

#define JSON_NOEXCEPTION 1
#include "engine/server/json_safe.h"
#include <chrono>
#include <cstdlib>
#include <ctime>

namespace engine::server {

namespace {

using json = nlohmann::ordered_json;

bool fail( ApiError* err, const std::string& message, const char* type = "invalid_request_error" ) {
	err->status = 400;
	err->type = type;
	err->message = message;
	return false;
}

// The bytes of a base64 data: URL
bool data_url( const std::string& url, std::string* bytes, const char* what, ApiError* err ) {
	const size_t comma = url.find( ',' );
	if ( url.compare( 0, 5, "data:" ) != 0 || comma == std::string::npos || url.find( ";base64" ) > comma ) {
		return fail( err, std::string( what ) + " must be a base64 data: URL (remote URLs are not fetched)" );
	}
	if ( !engine::loader::base64_decode( url.substr( comma + 1 ), bytes ) || bytes->empty() ) return fail( err, std::string( what ) + " holds invalid base64" );
	return true;
}

// A video part: video_url (a video file's data: URL), or video with a file's data: URL, the frames' data: URLs (times from "timestamps", in
// seconds, or "fps", default 2), or nothing (libvolta: the host's next video)
bool video_part( const json& p, ChatRequest::Video* v, ApiError* err ) {
	if ( p.value( "type", std::string() ) == "video_url" ) {
		const json& vu = p.contains( "video_url" ) ? p["video_url"] : json();
		const std::string url = vu.is_string() ? vu.get<std::string>() : ( vu.is_object() ? vu.value( "url", std::string() ) : std::string() );
		return data_url( url, &v->file, "video_url", err );
	}
	if ( !p.contains( "video" ) ) return true;
	const json& src = p["video"];
	if ( src.is_string() ) return data_url( src.get<std::string>(), &v->file, "video", err );
	if ( !src.is_array() || src.empty() ) return fail( err, "video must be a data: URL or a non-empty array of frame data: URLs" );
	for ( const auto& f : src ) {
		const std::string url = f.is_string() ? f.get<std::string>() : ( f.is_object() ? f.value( "url", std::string() ) : std::string() );
		std::string bytes;
		if ( !data_url( url, &bytes, "a video frame", err ) ) return false;
		v->frames.push_back( std::move( bytes ) );
	}
	if ( p.contains( "timestamps" ) ) {
		const json& ts = p["timestamps"];
		if ( !ts.is_array() || ts.size() != src.size() ) return fail( err, "video timestamps need one number per frame" );
		for ( const auto& t : ts ) {
			if ( !t.is_number() ) return fail( err, "video timestamps need one number per frame" );
			v->times.push_back( t.get<double>() );
		}
	}
	else {
		const double fps = p.contains( "fps" ) && p["fps"].is_number() ? p["fps"].get<double>() : 2.0;
		if ( !( fps > 0.0 ) ) return fail( err, "video fps must be positive" );
		for ( size_t i = 0; i < src.size(); ++i ) v->times.push_back( i / fps );
	}
	return true;
}

// An audio part: input_audio ({data: base64 file, format}), audio_url (a file's data: URL), or input_audio without data (libvolta: the host's next
// clip)
bool audio_part( const json& p, ChatRequest::Audio* a, ApiError* err ) {
	if ( p.value( "type", std::string() ) == "audio_url" ) {
		const json& au = p.contains( "audio_url" ) ? p["audio_url"] : json();
		const std::string url = au.is_string() ? au.get<std::string>() : ( au.is_object() ? au.value( "url", std::string() ) : std::string() );
		return data_url( url, &a->file, "audio_url", err );
	}
	const json& ia = p.contains( "input_audio" ) ? p["input_audio"] : json();
	if ( ia.is_null() ) return true;
	const std::string data = ia.is_object() ? ia.value( "data", std::string() ) : std::string();
	if ( data.empty() ) return fail( err, "input_audio needs data (a base64 audio file)" );
	if ( data.compare( 0, 5, "data:" ) == 0 ) return data_url( data, &a->file, "input_audio", err );
	if ( !engine::loader::base64_decode( data, &a->file ) || a->file.empty() ) return fail( err, "input_audio holds invalid base64" );
	return true;
}

// OpenAI content (string | null | [parts]) -> template content (string | [text parts])
bool normalize_content( const json& c, json* out, std::vector<std::string>* images, std::vector<ChatRequest::Video>* videos, std::vector<ChatRequest::Audio>* audios,
	ApiError* err ) {
	if ( c.is_null() ) {
		*out = "";
		return true;
	}
	if ( c.is_string() ) {
		*out = c;
		return true;
	}
	if ( !c.is_array() ) return fail( err, "message content must be a string or an array of content parts" );
	json parts = json::array();
	for ( const auto& p : c ) {
		if ( p.is_string() ) {
			parts.push_back( { { "type", "text" }, { "text", p } } );
		}
		else if ( p.is_object() && p.contains( "type" ) && p["type"] == "text" && p.contains( "text" ) && p["text"].is_string() ) {
			parts.push_back( { { "type", "text" }, { "text", p["text"] } } );
		}
		else if ( p.is_object() && p.value( "type", std::string() ) == "image_url" ) {
			const json& iu = p.contains( "image_url" ) ? p["image_url"] : json();
			const std::string url = iu.is_string() ? iu.get<std::string>() : ( iu.is_object() ? iu.value( "url", std::string() ) : std::string() );
			std::string bytes;
			if ( !data_url( url, &bytes, "image_url", err ) ) return false;
			images->push_back( std::move( bytes ) );
			parts.push_back( { { "type", "image" } } );
		}
		else if ( p.is_object() && ( p.value( "type", std::string() ) == "video_url" || p.value( "type", std::string() ) == "video" ) ) {
			ChatRequest::Video v;
			if ( !video_part( p, &v, err ) ) return false;
			videos->push_back( std::move( v ) );
			parts.push_back( { { "type", "video" } } );
		}
		else if ( p.is_object() && ( p.value( "type", std::string() ) == "input_audio" || p.value( "type", std::string() ) == "audio_url" ) ) {
			ChatRequest::Audio a;
			if ( !audio_part( p, &a, err ) ) return false;
			audios->push_back( std::move( a ) );
			parts.push_back( { { "type", "audio" } } );
		}
		else if ( p.is_object() && p.contains( "type" ) && p["type"].is_string() ) {
			return fail( err, "unsupported content part type '" + p["type"].get<std::string>() + "' (text, image_url, video_url, video, input_audio and audio_url are supported)" );
		}
		else {
			return fail( err, "malformed content part" );
		}
	}
	*out = parts;
	return true;
}

bool normalize_messages( const json& messages, json* out, std::vector<std::string>* images, std::vector<ChatRequest::Video>* videos, std::vector<ChatRequest::Audio>* audios,
	ApiError* err ) {
	if ( !messages.is_array() || messages.empty() ) return fail( err, "messages must be a non-empty array" );
	*out = json::array();
	for ( const auto& m : messages ) {
		if ( !m.is_object() || !m.contains( "role" ) || !m["role"].is_string() ) return fail( err, "every message needs a role" );
		std::string role = m["role"].get<std::string>();
		if ( role == "developer" ) role = "system";
		if ( role != "system" && role != "user" && role != "assistant" && role != "tool" ) return fail( err, "unsupported message role '" + role + "'" );
		json nm = json::object();
		nm["role"] = role;
		json content;
		if ( !normalize_content( m.contains( "content" ) ? m["content"] : json(), &content, images, videos, audios, err ) ) return false;
		nm["content"] = content;
		if ( role == "assistant" ) {
			for ( const char* key : { "reasoning_content", "reasoning" } ) {
				if ( m.contains( key ) && m[key].is_string() ) {
					nm["reasoning_content"] = m[key];
					break;
				}
			}
			if ( m.contains( "tool_calls" ) && m["tool_calls"].is_array() && !m["tool_calls"].empty() ) {
				json calls = json::array();
				for ( const auto& tc : m["tool_calls"] ) {
					if ( !tc.is_object() || !tc.contains( "function" ) || !tc["function"].is_object() || !tc["function"].contains( "name" ) ) {
						return fail( err, "malformed tool_calls entry" );
					}
					const json& f = tc["function"];
					json args = json::object();
					if ( f.contains( "arguments" ) ) {
						if ( f["arguments"].is_string() ) {
							const std::string text = f["arguments"].get<std::string>();
							if ( !text.empty() ) {
								args = json::parse( text, nullptr, false );
								if ( args.is_discarded() || !args.is_object() ) return fail( err, "tool call arguments must be a JSON object" );
							}
						}
						else if ( f["arguments"].is_object() ) {
							args = f["arguments"];
						}
						else {
							return fail( err, "tool call arguments must be a JSON object" );
						}
					}
					json call = json::object();
					if ( tc.contains( "id" ) ) call["id"] = tc["id"];
					call["type"] = "function";
					call["function"] = { { "name", f["name"] }, { "arguments", args } };
					calls.push_back( call );
				}
				nm["tool_calls"] = calls;
			}
		}
		else if ( role == "tool" && m.contains( "tool_call_id" ) ) {
			nm["tool_call_id"] = m["tool_call_id"];
		}
		out->push_back( nm );
	}
	return true;
}

// The sampling and generation fields both OpenAI endpoints take (chat and text completion), extensions included
bool generation_options( const json& j, ChatRequest* r, ApiError* err ) {
	if ( j.contains( "temperature" ) && j["temperature"].is_number() ) {
		r->temperature = j["temperature"].get<float>();
		if ( r->temperature < 0.0f || r->temperature > 2.0f ) return fail( err, "temperature must be between 0 and 2" );
	}
	if ( j.contains( "top_p" ) && j["top_p"].is_number() ) r->top_p = j["top_p"].get<float>();
	if ( j.contains( "top_k" ) && j["top_k"].is_number_integer() ) r->top_k = j["top_k"].get<int>();
	if ( j.contains( "seed" ) && j["seed"].is_number_integer() ) r->seed = j["seed"].get<uint64_t>();
	for ( const char* key : { "presence_penalty", "frequency_penalty" } ) {
		if ( j.contains( key ) && j[key].is_number() ) {
			const float v = j[key].get<float>();
			if ( v < -2.0f || v > 2.0f ) return fail( err, std::string( key ) + " must be between -2 and 2" );
			( key[0] == 'p' ? r->presence_penalty : r->frequency_penalty ) = v;
		}
	}
	if ( j.contains( "logit_bias" ) && !j["logit_bias"].is_null() ) {
		if ( !j["logit_bias"].is_object() ) return fail( err, "logit_bias must be an object of token ids to numbers" );
		for ( auto it = j["logit_bias"].begin(); it != j["logit_bias"].end(); ++it ) {
			char* end = nullptr;
			const long id = std::strtol( it.key().c_str(), &end, 10 );
			if ( it.key().empty() || *end != '\0' || id < 0 || id > INT_MAX ) return fail( err, "logit_bias keys must be token ids" );
			if ( !it.value().is_number() ) return fail( err, "logit_bias values must be numbers" );
			const float v = it.value().get<float>();
			if ( v < -100.0f || v > 100.0f ) return fail( err, "logit_bias values must be between -100 and 100" );
			r->logit_bias.emplace_back( static_cast<int>( id ), v );
		}
	}
	if ( j.contains( "repetition_penalty" ) && j["repetition_penalty"].is_number() ) {
		r->repetition_penalty = j["repetition_penalty"].get<float>();
		if ( r->repetition_penalty <= 0.0f ) return fail( err, "repetition_penalty must be positive" );
	}
	if ( j.contains( "stop" ) ) {
		if ( j["stop"].is_string() ) r->stop.push_back( j["stop"].get<std::string>() );
		else if ( j["stop"].is_array() ) {
			for ( const auto& s : j["stop"] ) {
				if ( !s.is_string() ) return fail( err, "stop must be a string or an array of strings" );
				r->stop.push_back( s.get<std::string>() );
			}
		}
		else if ( !j["stop"].is_null() ) return fail( err, "stop must be a string or an array of strings" );
	}
	if ( j.contains( "stop_on_loop" ) && j["stop_on_loop"].is_boolean() ) r->stop_on_loop = j["stop_on_loop"].get<bool>() ? 1 : 0;
	r->stream = j.value( "stream", false );
	if ( j.contains( "stream_options" ) && j["stream_options"].is_object() ) r->include_usage = j["stream_options"].value( "include_usage", false );
	// runtime steering (server option steer): a control-vector file by name, its strength and scope, and the reflection-marker logit penalty
	if ( j.contains( "steer_vector" ) && j["steer_vector"].is_string() ) r->steer_vector = j["steer_vector"].get<std::string>();
	if ( j.contains( "steer_scale" ) && j["steer_scale"].is_number() ) r->steer_scale = j["steer_scale"].get<float>();
	if ( j.contains( "steer_scope" ) && j["steer_scope"].is_string() ) r->steer_scope = j["steer_scope"].get<std::string>();
	if ( j.contains( "priority" ) && j["priority"].is_number_integer() ) r->priority = j["priority"].get<int>();
	if ( j.contains( "probes" ) ) {
		if ( j["probes"].is_string() ) {
			const std::string v = j["probes"].get<std::string>();
			for ( size_t p = 0; p < v.size(); ) {
				const size_t q = std::min( v.find( ',', p ), v.size() );
				if ( q > p ) r->probes.push_back( v.substr( p, q - p ) );
				p = q + 1;
			}
		}
		else if ( j["probes"].is_array() ) {
			for ( const auto& x : j["probes"] ) {
				if ( !x.is_string() ) return fail( err, "probes must be a string or an array of strings" );
				r->probes.push_back( x.get<std::string>() );
			}
		}
		else return fail( err, "probes must be a string or an array of strings" );
	}
	if ( j.contains( "steer_gate_threshold" ) && j["steer_gate_threshold"].is_number() ) r->probe_threshold = j["steer_gate_threshold"].get<float>();
	if ( j.contains( "steer_edit_strength" ) && j["steer_edit_strength"].is_number() ) r->probe_edit_strength = j["steer_edit_strength"].get<float>();
	if ( j.contains( "steer_hedge_strength" ) && j["steer_hedge_strength"].is_number() ) r->probe_hedge_strength = j["steer_hedge_strength"].get<float>();
	if ( j.contains( "steer_push" ) && j["steer_push"].is_number() ) r->probe_push = j["steer_push"].get<float>();
	if ( j.contains( "steer_directions" ) && j["steer_directions"].is_number() ) r->probe_directions = j["steer_directions"].get<float>();
	if ( j.contains( "steer_keep_norm" ) && ( j["steer_keep_norm"].is_number() || j["steer_keep_norm"].is_boolean() ) ) r->probe_keep_norm = j["steer_keep_norm"].is_boolean() ? ( j["steer_keep_norm"].get<bool>() ? 1.0f : 0.0f ) : j["steer_keep_norm"].get<float>();
	if ( j.contains( "steer_edit_layers" ) && j["steer_edit_layers"].is_string() ) r->probe_edit_layers = j["steer_edit_layers"].get<std::string>();
	if ( j.contains( "steer_probe" ) && j["steer_probe"].is_boolean() ) {
		r->steer_probe = j["steer_probe"].get<bool>();
		r->steer_probe_set = true;
	}
	if ( j.contains( "think_penalty" ) && j["think_penalty"].is_number() ) r->think_penalty = j["think_penalty"].get<float>();
	return true;
}

json usage_json( const Usage& u ) {
	json j = { { "prompt_tokens", u.prompt_tokens }, { "completion_tokens", u.completion_tokens }, { "total_tokens", u.prompt_tokens + u.completion_tokens }, { "prompt_tokens_details", { { "cached_tokens", u.cached_tokens } } },
		{ "ttft_ms", u.ttft_ms }, { "decode_tok_s", u.decode_tok_s } };
	if ( u.gate_score >= 0.0f || u.gate_fired ) j["steer_gate"] = { { "score", u.gate_score }, { "fired", u.gate_fired } };
	if ( !u.probes.empty() ) j["probes"] = probes_json( u.probes );
	return j;
}

class OpenAIResponder : public Responder {
public:
	OpenAIResponder( const ChatRequest& req, ConnPtr conn, uint64_t id )
		: conn_( std::move( conn ) ), stream_( req.stream ), include_usage_( req.include_usage ), logprobs_( req.logprobs >= 0 ), model_( req.model ), id_( id ),
		  created_( static_cast<int64_t>( std::time( nullptr ) ) ) {
		completion_id_ = "chatcmpl-" + std::to_string( id );
	}

	bool on_event( const OutputEvent& ev ) override {
		if ( ev.type == OutputEvent::Type::ToolCall ) {
			const size_t index = calls_.size();
			calls_.push_back( ev.call );
			if ( !stream_ ) return true;
			json tc = { { "index", index }, { "id", "call_" + std::to_string( id_ ) + "_" + std::to_string( index ) }, { "type", "function" },
				{ "function", { { "name", ev.call.name }, { "arguments", ev.call.arguments } } } };
			return send_delta( { { "tool_calls", json::array( { tc } ) } } );
		}
		const bool reasoning = ev.type == OutputEvent::Type::Reasoning;
		if ( !stream_ ) {
			( reasoning ? reasoning_ : content_ ) += ev.text;
			return true;
		}
		return send_delta( { { reasoning ? "reasoning_content" : "content", ev.text } } );
	}

	bool on_wait() override {
		if ( !stream_ ) return true;
		if ( !ensure_started() ) return false;
		const auto now = std::chrono::steady_clock::now();
		if ( now - last_ping_ < std::chrono::seconds( 10 ) ) return true;
		last_ping_ = now;
		return conn_->write_all( ": keepalive\n\n" );   // an SSE comment: clients ignore it, proxies and timeouts see traffic
	}

	void on_logprobs( const std::vector<LogprobOut>& entries ) override {
		for ( const LogprobOut& e : entries ) {
			json top = json::array();
			for ( const auto& t : e.top ) top.push_back( { { "token", t.first }, { "logprob", t.second }, { "bytes", bytes_of( t.first ) } } );
			json item = { { "token", e.token }, { "logprob", e.logprob }, { "bytes", bytes_of( e.token ) }, { "top_logprobs", top } };
			( stream_ ? pending_lp_ : all_lp_ ).push_back( std::move( item ) );
		}
	}

	void on_finish( engine::runtime::FinishReason reason, const std::string&, bool had_tool_calls, const Usage& usage ) override {
		using engine::runtime::FinishReason;
		const char* finish = had_tool_calls ? "tool_calls" : ( reason == FinishReason::Length ? "length" : "stop" );
		if ( reason == FinishReason::Cancelled || conn_->closed() ) {
			conn_->close_now();
			return;
		}
		if ( stream_ ) {
			if ( !ensure_started() ) return;
			json last = chunk();
			last["choices"] = json::array( { { { "index", 0 }, { "delta", json::object() }, { "finish_reason", finish } } } );
			if ( !pending_lp_.empty() ) {
				last["choices"][0]["logprobs"] = { { "content", pending_lp_ } };
				pending_lp_ = json::array();
			}
			if ( !sse( last ) ) return;
			if ( include_usage_ ) {
				json u = chunk();
				u["choices"] = json::array();
				u["usage"] = usage_json( usage );
				if ( !sse( u ) ) return;
			}
			conn_->write_all( "data: [DONE]\n\n" );
			conn_->finish();
			return;
		}
		json msg = { { "role", "assistant" }, { "content", content_.empty() && !calls_.empty() ? json( nullptr ) : json( content_ ) } };
		if ( !reasoning_.empty() ) msg["reasoning_content"] = reasoning_;
		if ( !calls_.empty() ) {
			json tcs = json::array();
			for ( size_t k = 0; k < calls_.size(); ++k ) {
				tcs.push_back( { { "id", "call_" + std::to_string( id_ ) + "_" + std::to_string( k ) }, { "type", "function" },
					{ "function", { { "name", calls_[k].name }, { "arguments", calls_[k].arguments } } } } );
			}
			msg["tool_calls"] = tcs;
		}
		json resp = { { "id", completion_id_ }, { "object", "chat.completion" }, { "created", created_ }, { "model", model_ },
			{ "choices", json::array( { { { "index", 0 }, { "message", msg }, { "finish_reason", finish } } } ) }, { "usage", usage_json( usage ) } };
		if ( logprobs_ ) resp["choices"][0]["logprobs"] = { { "content", all_lp_ } };
		send_json( conn_, 200, dump_safe( resp ) );
	}

private:
	json chunk() const {
		return { { "id", completion_id_ }, { "object", "chat.completion.chunk" }, { "created", created_ }, { "model", model_ } };
	}

	bool sse( const json& j ) { return conn_->write_all( "data: " + dump_safe( j ) + "\n\n" ); }

	bool ensure_started() {
		if ( started_ ) return true;
		started_ = true;
		if ( !start_sse( conn_ ) ) return false;
		json first = chunk();
		first["choices"] = json::array( { { { "index", 0 }, { "delta", { { "role", "assistant" } } }, { "finish_reason", nullptr } } } );
		return sse( first );
	}

	bool send_delta( const json& delta ) {
		if ( !ensure_started() ) return false;
		json c = chunk();
		c["choices"] = json::array( { { { "index", 0 }, { "delta", delta }, { "finish_reason", nullptr } } } );
		if ( !pending_lp_.empty() ) {
			c["choices"][0]["logprobs"] = { { "content", pending_lp_ } };
			pending_lp_ = json::array();
		}
		return sse( c );
	}

	static json bytes_of( const std::string& s ) {
		json b = json::array();
		for ( unsigned char ch : s ) b.push_back( static_cast<int>( ch ) );
		return b;
	}

	ConnPtr conn_;
	bool stream_, include_usage_, logprobs_;
	std::string model_, completion_id_;
	uint64_t id_;
	int64_t created_;
	bool started_ = false;
	std::string content_, reasoning_;
	std::vector<ToolCallOut> calls_;
	json pending_lp_ = json::array(), all_lp_ = json::array();
	std::chrono::steady_clock::time_point last_ping_ = std::chrono::steady_clock::now();
};

class OpenAIProtocol : public ChatProtocol {
public:
	bool parse( const std::string& body, ChatRequest* out, ApiError* err ) override {
		json j = json::parse( body, nullptr, false );
		if ( j.is_discarded() || !j.is_object() ) return fail( err, "the request body is not valid JSON" );
		ChatRequest r;
		r.model = j.value( "model", std::string() );
		if ( !j.contains( "messages" ) ) return fail( err, "messages is required" );
		json messages;
		if ( !normalize_messages( j["messages"], &messages, &r.images, &r.videos, &r.audios, err ) ) return false;
		r.messages_json = messages.dump();

		bool tools_off = j.contains( "tool_choice" ) && j["tool_choice"].is_string() && j["tool_choice"] == "none";
		if ( j.contains( "tools" ) && !j["tools"].is_null() && !tools_off ) {
			bool ok = false;
			std::string tools = normalize_tools( j["tools"].dump(), &ok );
			if ( !ok ) return fail( err, "malformed tools" );
			if ( j["tools"].is_array() && !j["tools"].empty() ) r.tools_json = tools;
		}

		if ( j.contains( "tool_choice" ) ) {
			const json& tc = j["tool_choice"];
			if ( tc.is_string() && tc == "required" ) r.require_tool = true;
			else if ( tc.is_object() && tc.contains( "function" ) && tc["function"].is_object() ) r.force_tool = tc["function"].value( "name", std::string() );
		}
		for ( const char* key : { "max_completion_tokens", "max_tokens" } ) {
			if ( j.contains( key ) && j[key].is_number_integer() ) {
				r.max_tokens = j[key].get<int>();
				if ( r.max_tokens <= 0 ) return fail( err, std::string( key ) + " must be positive" );
				break;
			}
		}
		if ( !generation_options( j, &r, err ) ) return false;
		if ( j.value( "logprobs", false ) ) {
			r.logprobs = 0;
			if ( j.contains( "top_logprobs" ) && j["top_logprobs"].is_number_integer() ) {
				r.logprobs = j["top_logprobs"].get<int>();
				if ( r.logprobs < 0 || r.logprobs > 20 ) return fail( err, "top_logprobs must be between 0 and 20" );
			}
		}
		if ( j.contains( "reasoning_effort" ) && j["reasoning_effort"].is_string() ) r.reasoning_effort = j["reasoning_effort"].get<std::string>();
		for ( const char* key : { "thinking_budget_tokens", "max_reasoning_tokens" } ) {
			if ( j.contains( key ) && j[key].is_number_integer() ) r.thinking_budget = j[key].get<int>();
		}
		if ( j.contains( "enable_thinking" ) && j["enable_thinking"].is_boolean() ) r.enable_thinking = j["enable_thinking"].get<bool>() ? 1 : 0;
		// DeepSeek's API form (SillyTavern and others send it on chat completions too): thinking { type: enabled | adaptive | disabled,
		// budget_tokens }, as on the Anthropic endpoint
		if ( j.contains( "thinking" ) && j["thinking"].is_object() ) {
			const json& t = j["thinking"];
			const std::string type = t.value( "type", std::string() );
			if ( type == "enabled" || type == "adaptive" ) r.enable_thinking = 1;
			else if ( type == "disabled" ) r.enable_thinking = 0;
			if ( type == "enabled" && t.contains( "budget_tokens" ) && t["budget_tokens"].is_number_integer() ) r.thinking_budget = t["budget_tokens"].get<int>();
		}
		if ( j.contains( "chat_template_kwargs" ) && j["chat_template_kwargs"].is_object() ) {
			const json& k = j["chat_template_kwargs"];
			if ( k.contains( "enable_thinking" ) && k["enable_thinking"].is_boolean() ) r.enable_thinking = k["enable_thinking"].get<bool>() ? 1 : 0;
		}
		*out = std::move( r );
		return true;
	}

	std::shared_ptr<Responder> make_responder( const ChatRequest& req, const ConnPtr& conn, uint64_t request_id ) override {
		return std::make_shared<OpenAIResponder>( req, conn, request_id );
	}
};

// Code points in UTF-8 text (the legacy logprobs' text_offset counts characters)
size_t utf8_chars( const std::string& s ) {
	size_t n = 0;
	for ( unsigned char c : s ) n += ( c & 0xC0 ) != 0x80;
	return n;
}

// OpenAI's legacy text completion (/v1/completions): choices[].text, the legacy logprobs object (tokens, token_logprobs, top_logprobs,
// text_offset), streamed as text_completion chunks
class CompletionResponder : public Responder {
public:
	CompletionResponder( const ChatRequest& req, ConnPtr conn, uint64_t id )
		: conn_( std::move( conn ) ), stream_( req.stream ), include_usage_( req.include_usage ), logprobs_( req.logprobs >= 0 ), echo_( req.echo ), model_( req.model ),
		  created_( static_cast<int64_t>( std::time( nullptr ) ) ) {
		completion_id_ = "cmpl-" + std::to_string( id );
	}

	void on_raw_prompt( const std::string& text ) override {
		if ( !echo_ ) return;
		prefix_ = text;
		offset_ = utf8_chars( text );
	}

	bool on_event( const OutputEvent& ev ) override {
		if ( ev.type != OutputEvent::Type::Content ) return true;
		if ( !stream_ ) {
			text_ += ev.text;
			return true;
		}
		return send_text( ev.text, nullptr );
	}

	bool on_wait() override {
		if ( !stream_ ) return true;
		if ( !ensure_started() ) return false;
		const auto now = std::chrono::steady_clock::now();
		if ( now - last_ping_ < std::chrono::seconds( 10 ) ) return true;
		last_ping_ = now;
		return conn_->write_all( ": keepalive\n\n" );
	}

	void on_logprobs( const std::vector<LogprobOut>& entries ) override {
		for ( const LogprobOut& e : entries ) {
			json top = json::object();
			for ( const auto& t : e.top ) top[t.first] = t.second;
			lp_.tokens.push_back( e.token );
			lp_.values.push_back( e.logprob );
			lp_.top.push_back( std::move( top ) );
			lp_.offsets.push_back( offset_ );
			offset_ += utf8_chars( e.token );
		}
	}

	void on_finish( engine::runtime::FinishReason reason, const std::string&, bool, const Usage& usage ) override {
		using engine::runtime::FinishReason;
		const char* finish = reason == FinishReason::Length ? "length" : "stop";
		if ( reason == FinishReason::Cancelled || conn_->closed() ) {
			conn_->close_now();
			return;
		}
		if ( stream_ ) {
			if ( !ensure_started() || !send_text( "", finish ) ) return;
			if ( include_usage_ ) {
				json u = chunk();
				u["choices"] = json::array();
				u["usage"] = usage_json( usage );
				if ( !sse( u ) ) return;
			}
			conn_->write_all( "data: [DONE]\n\n" );
			conn_->finish();
			return;
		}
		json choice = { { "text", prefix_ + text_ }, { "index", 0 }, { "logprobs", logprobs_ ? take_logprobs() : json( nullptr ) }, { "finish_reason", finish } };
		json resp = { { "id", completion_id_ }, { "object", "text_completion" }, { "created", created_ }, { "model", model_ },
			{ "choices", json::array( { choice } ) }, { "usage", usage_json( usage ) } };
		send_json( conn_, 200, dump_safe( resp ) );
	}

private:
	struct Logprobs {
		json tokens = json::array(), values = json::array(), top = json::array(), offsets = json::array();
	};

	json chunk() const { return { { "id", completion_id_ }, { "object", "text_completion" }, { "created", created_ }, { "model", model_ } }; }

	// the entries gathered since the last call, as the legacy logprobs object
	json take_logprobs() {
		json j = { { "tokens", lp_.tokens }, { "token_logprobs", lp_.values }, { "top_logprobs", lp_.top }, { "text_offset", lp_.offsets } };
		lp_ = Logprobs();
		return j;
	}

	bool sse( const json& j ) { return conn_->write_all( "data: " + dump_safe( j ) + "\n\n" ); }

	bool ensure_started() {
		if ( started_ ) return true;
		started_ = true;
		if ( !start_sse( conn_ ) ) return false;
		return prefix_.empty() || send_text( prefix_, nullptr );   // echo: the prompt leads the stream
	}

	bool send_text( const std::string& text, const char* finish ) {
		if ( !ensure_started() ) return false;
		json c = chunk();
		const bool lp = logprobs_ && ( !lp_.tokens.empty() || finish );
		c["choices"] = json::array( { { { "text", text }, { "index", 0 }, { "logprobs", lp ? take_logprobs() : json( nullptr ) },
			{ "finish_reason", finish ? json( finish ) : json( nullptr ) } } } );
		return sse( c );
	}

	ConnPtr conn_;
	bool stream_, include_usage_, logprobs_, echo_;
	std::string model_, completion_id_;
	int64_t created_;
	bool started_ = false;
	std::string prefix_, text_;
	size_t offset_ = 0;   // characters before the next token (the echoed prompt counts)
	Logprobs lp_;
	std::chrono::steady_clock::time_point last_ping_ = std::chrono::steady_clock::now();
};

// POST /v1/completions: a prompt (a string, token ids, or a one-element array of either) completed as plain text, with the defaults OpenAI
// documents for the endpoint (max_tokens 16; temperature and top_p as the server's defaults, which follow the API's when the checkpoint sets none)
class OpenAICompletionProtocol : public ChatProtocol {
public:
	bool parse( const std::string& body, ChatRequest* out, ApiError* err ) override {
		json j = json::parse( body, nullptr, false );
		if ( j.is_discarded() || !j.is_object() ) return fail( err, "the request body is not valid JSON" );
		ChatRequest r;
		r.raw = true;
		r.model = j.value( "model", std::string() );
		if ( !j.contains( "prompt" ) ) return fail( err, "prompt is required" );
		json p = j["prompt"];
		if ( p.is_array() && p.size() == 1 && ( p[0].is_string() || p[0].is_array() ) ) p = json( p[0] );
		if ( p.is_string() ) r.raw_prompt = p.get<std::string>();
		else if ( p.is_array() && !p.empty() && p[0].is_number_integer() ) {
			for ( const auto& t : p ) {
				if ( !t.is_number_integer() ) return fail( err, "prompt token ids must be integers" );
				r.raw_tokens.push_back( t.get<int>() );
			}
		}
		else if ( p.is_array() && p.size() > 1 ) return fail( err, "one prompt per request: a batch of prompts is not supported" );
		else return fail( err, "prompt must be a string, an array of token ids, or a one-element array of either" );
		for ( const char* key : { "n", "best_of" } ) {
			if ( j.contains( key ) && !j[key].is_null() && !( j[key].is_number_integer() && j[key].get<int>() == 1 ) ) return fail( err, std::string( key ) + " other than 1 is not supported" );
		}
		if ( j.contains( "suffix" ) && !j["suffix"].is_null() && !( j["suffix"].is_string() && j["suffix"].get<std::string>().empty() ) ) return fail( err, "suffix is not supported" );
		if ( j.contains( "echo" ) && j["echo"].is_boolean() ) r.echo = j["echo"].get<bool>();
		r.max_tokens = 16;   // the endpoint's documented default
		if ( j.contains( "max_tokens" ) && !j["max_tokens"].is_null() ) {
			if ( !j["max_tokens"].is_number_integer() || j["max_tokens"].get<int>() <= 0 ) return fail( err, "max_tokens must be a positive integer" );
			r.max_tokens = j["max_tokens"].get<int>();
		}
		if ( !generation_options( j, &r, err ) ) return false;
		if ( j.contains( "logprobs" ) && !j["logprobs"].is_null() ) {
			if ( !j["logprobs"].is_number_integer() || j["logprobs"].get<int>() < 0 || j["logprobs"].get<int>() > 5 ) return fail( err, "logprobs must be an integer between 0 and 5" );
			r.logprobs = j["logprobs"].get<int>();
			if ( r.echo ) return fail( err, "echo with logprobs is not supported: the prompt's log-probabilities are not computed" );
		}
		*out = std::move( r );
		return true;
	}

	std::shared_ptr<Responder> make_responder( const ChatRequest& req, const ConnPtr& conn, uint64_t request_id ) override {
		return std::make_shared<CompletionResponder>( req, conn, request_id );
	}
};

} // namespace

std::unique_ptr<ChatProtocol> make_openai_protocol() { return std::make_unique<OpenAIProtocol>(); }
std::unique_ptr<ChatProtocol> make_openai_completion_protocol() { return std::make_unique<OpenAICompletionProtocol>(); }

} // namespace engine::server
