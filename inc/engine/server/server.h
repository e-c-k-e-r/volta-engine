#pragma once

#include "engine/config.h"
#include "engine/runtime/generator.h"
#include "engine/server/chat.h"
#include "engine/server/config.h"
#include "engine/server/http.h"
#include "engine/server/system_stats.h"
#ifdef ENGINE_BACKEND_CUDA
#include "engine/server/video.h"
#endif
#ifdef ENGINE_TTS
#include "engine/server/tts.h"
#endif

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <string>

namespace engine::server {

constexpr size_t MAX_HEADER_BYTES = 64 * 1024;
constexpr size_t MAX_BODY_BYTES = 64u << 20;

class VoltaServer {
public:
	VoltaServer();
	~VoltaServer();

	bool init( const ServerConfig& config );
	void run();
	// The /api/stats document (empty without a language-model runtime); safe to call from any thread
	std::string stats_json();
	// The /api/experts document (the MoE routing counters; empty without a language-model runtime)
	std::string experts_json();
	// Called first thing when the server stops, before the shutdown messages (a dashboard restores the terminal here)
	void set_stop_hook( std::function<void()> hook ) { stop_hook_ = std::move( hook ); }
	void request_stop();
	void stop();

private:
	bool init_video();
	bool init_tts();
	bool setup_socket();
	void handle_new_connection();
	void handle_readable( socket_t fd );
	void sweep_closed();
	// Returns true when a complete request was parsed out of conn->in; false when more input is needed or the request was rejected.
	bool parse_request( const ConnPtr& conn, HttpRequest* req );
	void register_routes();
	void dispatch( const ConnPtr& conn, const HttpRequest& req );
	void handle_health( const ConnPtr& conn );
	void handle_metrics( const ConnPtr& conn );
	void handle_models( const ConnPtr& conn );
	void handle_metrics_prometheus( const ConnPtr& conn );
	void handle_monitor( const ConnPtr& conn );
	void handle_api_stats( const ConnPtr& conn );
	void handle_api_experts( const ConnPtr& conn );
	void handle_chat( const ConnPtr& conn, const HttpRequest& req, ChatProtocol& protocol );
	void handle_count_tokens( const ConnPtr& conn, const HttpRequest& req, ChatProtocol& protocol );
	// dump_requests: the request body as req_<next id>.json
	void dump_body( const HttpRequest& req );

	ServerConfig config_;
	socket_t listen_fd_ = kNoSocket;
	int epoll_fd_ = -1;
	std::atomic<bool> running_{ false };

	std::unique_ptr<engine::runtime::Generator> generator_;
#ifdef ENGINE_BACKEND_CUDA
	std::unique_ptr<VideoService> video_; // minimax_h3 checkpoints: the generation service instead of the language-model runtime
#endif
#ifdef ENGINE_TTS
	std::unique_ptr<TtsService> tts_; // the "tts" section: speech beside the language model, or alone (model_type vall_e)
#endif
	std::map<socket_t, ConnPtr> conns_; // epoll thread only
	Router router_;
	std::unique_ptr<ChatProtocol> openai_;
	std::unique_ptr<ChatProtocol> completions_;   // /v1/completions
	std::unique_ptr<ChatProtocol> anthropic_;
	std::atomic<uint64_t> next_req_id_{ 1 };
	std::string model_name_;
	SystemStats sys_;
	std::function<void()> stop_hook_;
};

} // namespace engine::server
