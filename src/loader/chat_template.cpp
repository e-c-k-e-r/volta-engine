#include "engine/loader/chat_template.h"
#include "engine/core/log.h"
#include "engine/loader/deepseek_encoding.h"

#define JSON_NOEXCEPTION 1
#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <map>

namespace engine::loader {

#include "mistral_v15_template.inc"

ChatTemplate::ChatTemplate() {
}

ChatTemplate::~ChatTemplate() {
}

bool ChatTemplate::load( const char* template_path_or_model_dir ) {
	if ( !template_path_or_model_dir ) {
		return false;
	}

	std::string path( template_path_or_model_dir );
	std::string jinja_path;
	std::string cfg_path;

	if ( path.find( ".jinja" ) != std::string::npos ) {
		jinja_path = path;
	} else {
		std::string dir = path;
		if ( !dir.empty() && dir.back() != '/' ) dir.push_back( '/' );
		// Qwen4 ships its Jinja template (for the ecosystems without its Python encoder) in tokenizer-compat/
		std::error_code ec;
		if ( !std::filesystem::exists( dir + "chat_template.jinja", ec ) && std::filesystem::exists( dir + "tokenizer-compat/chat_template.jinja", ec ) ) {
			jinja_path = dir + "tokenizer-compat/chat_template.jinja";
			cfg_path = dir + "tokenizer-compat/tokenizer_config.json";
		}
		else {
			jinja_path = dir + "chat_template.jinja";
			cfg_path = dir + "tokenizer_config.json";
		}
	}

	// DeepSeek-V4.1 ships its prompt format as code (encoding/encoding.py) instead of a template: the built-in port renders it, also when a
	// conversion adds a chat_template.jinja of its own (an explicit .jinja path still wins)
	if ( !cfg_path.empty() ) {
		std::ifstream mc( cfg_path.substr( 0, cfg_path.size() - std::string( "tokenizer_config.json" ).size() ) + "config.json" );
		if ( mc.is_open() ) {
			const nlohmann::json mcfg = nlohmann::json::parse( mc, nullptr, false );
			if ( !mcfg.is_discarded() && mcfg.value( "model_type", std::string() ) == "deepseek_v41" ) {
				model_family_ = ModelFamily::DEEPSEEK;
				return true;
			}
		}
	}

	// Mistral's own checkpoint layout (params.json, tekken.json) ships no template: the one mistral_common generates for its v15 tokenizer
	if ( !cfg_path.empty() ) {
		const std::string dir = cfg_path.substr( 0, cfg_path.size() - std::string( "tokenizer_config.json" ).size() );
		std::error_code ec;
		if ( !std::filesystem::exists( jinja_path, ec ) && std::filesystem::exists( dir + "tekken.json", ec ) && std::filesystem::exists( dir + "params.json", ec ) ) {
			std::ifstream tk( dir + "tekken.json" );
			const nlohmann::json tj = nlohmann::json::parse( tk, nullptr, false );
			const std::string version = !tj.is_discarded() && tj.contains( "config" ) ? tj["config"].value( "version", std::string() ) : std::string();
			if ( version != "v15" ) {
				LOG_ERROR( "%stekken.json: tokenizer version %s has no built-in chat template (v15 only)\n", dir.c_str(), version.c_str() );
				return false;
			}
			template_raw_ = kMistralV15Template;
		}
	}

	std::ifstream jf( jinja_path );
	if ( template_raw_.empty() && jf.is_open() ) {
		std::stringstream buffer;
		buffer << jf.rdbuf();
		template_raw_ = buffer.str();
	} else if ( template_raw_.empty() && !cfg_path.empty() ) {
		std::ifstream cf( cfg_path );
		if ( cf.is_open() ) {
			nlohmann::json cfg = nlohmann::json::parse( cf, nullptr, false );
			if ( !cfg.is_discarded() && cfg.contains( "chat_template" ) ) {
				if ( cfg["chat_template"].is_string() ) {
					template_raw_ = cfg["chat_template"].get<std::string>();
				}
			}
		}
	}

	// Detect model family
	if ( template_raw_.find( "[gMASK]" ) != std::string::npos || template_raw_.find( "<sop>" ) != std::string::npos || template_raw_.find( "<|observation|>" ) != std::string::npos ) {
		model_family_ = ModelFamily::GLM;
	} else if ( template_raw_.find( "<|im_start|>" ) != std::string::npos || template_raw_.find( "<|im_end|>" ) != std::string::npos ) {
		model_family_ = ModelFamily::QWEN;
	} else if ( template_raw_.find( "<|turn>" ) != std::string::npos ) {
		model_family_ = ModelFamily::GEMMA;
	} else if ( template_raw_.find( "[SYSTEM_PROMPT]" ) != std::string::npos && template_raw_.find( "[INST]" ) != std::string::npos ) {
		model_family_ = ModelFamily::MISTRAL;
	} else {
		if ( path.find( "glm" ) != std::string::npos || path.find( "GLM" ) != std::string::npos ) {
			model_family_ = ModelFamily::GLM;
		} else if ( path.find( "qwen" ) != std::string::npos || path.find( "Qwen" ) != std::string::npos ) {
			model_family_ = ModelFamily::QWEN;
		} else {
			model_family_ = ModelFamily::UNKNOWN;
		}
	}

	if ( model_family_ == ModelFamily::UNKNOWN || template_raw_.empty() ) return false;
	std::string err;
	if ( !template_.compile( template_raw_, &err ) ) {
		LOG_ERROR( "chat template does not compile: %s\n", err.c_str() );
		return false;
	}
	return true;
}

bool ChatTemplate::render_json( const std::string& vars_json, std::string* out, std::string* error ) const {
	if ( model_family_ == ModelFamily::DEEPSEEK ) {
		const nlohmann::ordered_json v = nlohmann::ordered_json::parse( vars_json, nullptr, false );
		if ( v.is_discarded() || !v.is_object() || !v.contains( "messages" ) ) {
			if ( error ) *error = "chat template variables are not a JSON object with messages";
			return false;
		}
		DeepseekEncodeOptions o;
		o.thinking = v.value( "enable_thinking", false );
		o.reasoning_effort = v.contains( "reasoning_effort" ) && v["reasoning_effort"].is_string() ? v["reasoning_effort"].get<std::string>() : std::string();
		return deepseek_v41_encode( v["messages"].dump(), v.contains( "tools" ) ? v["tools"].dump() : std::string(), o, out, error );
	}
	const jinja::Value vars = jinja::from_json( vars_json );
	if ( vars.kind != jinja::Value::Kind::Map ) {
		if ( error ) *error = "chat template variables are not a JSON object";
		return false;
	}
	return template_.render( vars, out, error );
}

std::string ChatTemplate::render( const std::vector<ChatMessage>& messages, const ChatTemplateOptions& options ) const {
	nlohmann::ordered_json vars;
	vars["messages"] = nlohmann::ordered_json::array();
	for ( const auto& m : messages ) vars["messages"].push_back( { { "role", m.role }, { "content", m.content } } );
	vars["add_generation_prompt"] = options.add_generation_prompt;
	vars["enable_thinking"] = options.enable_thinking;
	vars["reasoning_effort"] = options.reasoning_effort;
	std::string out, err;
	if ( !render_json( vars.dump(), &out, &err ) ) return std::string();
	return out;
}

} // namespace engine::loader
