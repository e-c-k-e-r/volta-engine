#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace engine::loader {

struct DecodedImage {
	int width = 0;
	int height = 0;
	std::vector<uint8_t> rgb; // [height, width, 3]
};

// JPEG, PNG, BMP, GIF (first frame) from memory. Alpha is composited onto white.
bool decode_image( const uint8_t* data, size_t size, DecodedImage* out, std::string* error );

// The image processor of the checkpoint (preprocessor_config.json + vision_config).
struct VisionParams {
	int patch_size = 16;
	int merge_size = 2;
	int temporal_patch_size = 2;
	int min_pixels = 65536;
	int max_pixels = 1048576;
	// GLM-5: aspect-preserving resize onto a zero-padded canvas aligned to patch * merge (instead of the Qwen2 warp)
	bool canvas = false;
	float mean[3] = { 0.5f, 0.5f, 0.5f };
	float stddev[3] = { 0.5f, 0.5f, 0.5f };
	// DeepSeek-V4.1: raster patches of one frame; the aligner merges downsample x downsample patches into a token and the model sees
	// [start] ([image] * llm_w + [newline]) * llm_h [end]; at most max_tokens of those; the resize pads onto a grey canvas
	bool deepseek = false;
	int downsample = 3;
	int max_tokens = 1024;
	// Gemma 4: aspect-preserving resize to whole merge_size x merge_size cells of patches, at most max_tokens soft tokens; raster patches
	// ([y][x][channel] within a patch, values 2 * v / 255 - 1); a soft token pools merge_size x merge_size patches
	bool gemma = false;
	// Mistral (Pixtral, NemoChonk): mistral_common's ImageEncoder. The image shrinks so its longer side is at most max_image_size, the token
	// grid is ceil( side / ( patch * merge ) ) each way, and OpenCV's INTER_AREA resize meets it exactly; at most max_tokens merged tokens (the
	// image shrinks further to fit). Patches in merge-block order (temporal_patch_size 1); the prompt carries ( [IMG] * w + [IMG_BREAK] ) * h with
	// the last [IMG_BREAK] an [IMG_END]
	bool mistral = false;
	int max_image_size = 1540;
	// Video (the checkpoint's video processor: Qwen3-VL's video_preprocessor_config.json, GLM-5's processor_config.json video_processor):
	// frames sampled at video_fps within [video_min_frames, video_max_frames], two frames a temporal patch. Qwen3-VL: frames x height x width
	// within [video_min_pixels, video_max_pixels], at most video_frame_tokens tokens a frame; GLM-5 (canvas): the canvas within
	// [video_min_tokens, video_max_tokens] language-model tokens
	bool video = false;
	double video_fps = 2.0;
	int video_min_frames = 4;
	int video_max_frames = 768;
	int64_t video_min_pixels = 4096;
	int64_t video_max_pixels = 25165824;
	int video_frame_tokens = 768;
	int video_min_tokens = 16;
	int video_max_tokens = 240000;
};

// The video processor of a Qwen3-VL or GLM-5 checkpoint into p (sets p->video when model_dir has one)
void read_video_params( const std::string& model_dir, VisionParams* p );

// An image resized to the patch grid and cut into patches, ready for the vision tower.
struct PreparedImage {
	int grid_h = 0; // patches per column / row (multiples of merge_size)
	int grid_w = 0;
	uint64_t hash = 0; // of the decoded pixels and the grid
	std::vector<float> patches; // [grid_h * grid_w, 3 * temporal * patch * patch], merge-block order (DeepSeek: raster order, 3 * patch * patch)
	int llm_h = 0; // DeepSeek: the aligner's token grid
	int llm_w = 0;
	int span_tokens() const { return llm_h > 0 ? llm_h * ( llm_w + 1 ) + 2 : 0; } // tokens the prompt carries for the image (DeepSeek)

	int num_patches() const { return grid_h * grid_w; }
	int tokens( int merge_size ) const { return num_patches() / ( merge_size * merge_size ); }
};

// Qwen2-VL smart resize: dimensions rounded to multiples of patch * merge inside [min_pixels, max_pixels].
void smart_resize( int height, int width, int factor, int min_pixels, int max_pixels, int* out_h, int* out_w );

// GLM-5 token-budget canvas (height, width) for a single image; budgets are single-frame pixels.
void glm_canvas( int height, int width, int factor, int min_pixels, int max_pixels, int* out_h, int* out_w );

bool prepare_image( const DecodedImage& img, const VisionParams& p, PreparedImage* out, std::string* error );

// OpenCV's cv::resize( INTER_AREA ) of a float image ( 0 .. 255, 3 channels ): area weights when both sides shrink, else OpenCV's area-flavoured
// bilinear taps (mistral_common's transform_image)
std::vector<float> resize_area( const uint8_t* rgb, int in_h, int in_w, int out_h, int out_w );
// The token grid (columns, rows) mistral_common gives an image of width x height, before the max_tokens cap
void mistral_token_grid( int width, int height, int patch, int merge, int max_image_size, int* w_tokens, int* h_tokens );

// Antialiased bicubic resize (PIL / torchvision antialias=True semantics), float output in [0, 255].
// round_mid: PIL keeps the horizontal pass as 8-bit values (rounded, clamped) before the vertical one; false keeps it in float
std::vector<float> resize_bicubic( const uint8_t* rgb, int in_h, int in_w, int out_h, int out_w, bool round_mid = false );

// Standard-alphabet base64 (padding and ASCII whitespace tolerated). False on any other character.
bool base64_decode( const std::string& in, std::string* out );
// Standard-alphabet base64 with padding
std::string base64_encode( const std::string& in );

uint64_t hash_bytes( const void* data, size_t size, uint64_t seed = 0xcbf29ce484222325ULL );

} // namespace engine::loader
