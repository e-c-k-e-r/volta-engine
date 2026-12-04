#pragma once

#include <cstring>

#include "engine/config.h"
#include "engine/core/tensor.h"
#include "engine/core/arena.h"
#include "engine/modules/linear.h"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "engine/backend/types.h"

namespace pod {

struct SafeTensorMeta {
	char        name[256];
	pod::DType  dtype;
	int         ndim;
	int         shape[4];
	size_t      data_offset_bytes;
	size_t      size_bytes;
	// GGUF files (engine/loader/gguf.h): the block type when dtype is GGUF, layout flags, and a host copy the loader made when it had to
	// transform the file's data (nullptr: the data is read from the mapped file at data_offset_bytes)
	uint32_t    gguf_type = 0;
	uint32_t    gguf_flags = 0;
	const void* host = nullptr;
};

struct SafeTensorsFile {
	int             fd = -1;
	size_t          file_size = 0;
	void*           mmap_addr = nullptr;
	uint64_t        header_len = 0;
	SafeTensorMeta* tensors = nullptr;
	int             tensor_count = 0;
	int             tensor_capacity = 0;
	void*           gguf = nullptr;   // a GGUF file's loader state (engine/loader/gguf.h); nullptr for safetensors
	// the header's __metadata__ entries (string values, JSON-unescaped), e.g. a config JSON an exporter stored there
	std::map<std::string, std::string> metadata;
};

} // namespace pod

namespace engine::loader {

bool safetensors_open( pod::SafeTensorsFile& st, const char* filepath );
void safetensors_close( pod::SafeTensorsFile& st );
const pod::SafeTensorMeta* safetensors_find( const pod::SafeTensorsFile& st, const char* name );
const void* safetensors_get_data_cpu( const pod::SafeTensorsFile& st, const pod::SafeTensorMeta* meta );
// A __metadata__ value, nullptr if the file has no such key
const std::string* safetensors_metadata( const pod::SafeTensorsFile& st, const char* key );
bool safetensors_load_to_device( const pod::SafeTensorsFile& st, const pod::SafeTensorMeta* meta, void* dst_device_ptr, backend::stream_t stream = nullptr );
pod::TensorView safetensors_alloc_tensor( const pod::SafeTensorsFile& st, const char* name, pod::MemoryArena& arena, backend::stream_t stream = nullptr );

class SafeTensorsRepo {
public:
	SafeTensorsRepo();
	~SafeTensorsRepo();

	SafeTensorsRepo( const SafeTensorsRepo& ) = delete;
	SafeTensorsRepo& operator=( const SafeTensorsRepo& ) = delete;

	// mmproj: the directory's vision projector GGUF (a file named *mmproj*.gguf) instead of the model. A model's GGUF scan skips the
	// projector and the speculative heads beside it (mtp-*.gguf, opened with open_gguf)
	bool open( const char* dir_path, bool mmproj = false );
	// One GGUF file (a speculative head beside the model)
	bool open_gguf( const char* path );
	void close();

	const pod::SafeTensorMeta* find( const char* name, int* out_shard_idx = nullptr ) const;
	// An extended trellis (tile starts / gains beside the codes) loads whole (load_linear) or as a rank's slice (load_linear_slice); the other
	// slicing readers stop on one
	void refuse_companions( const char* base_name, const char* reader ) const;

	pod::TensorView load(
		const char* name,
		pod::MemoryArena& arena,
		backend::stream_t stream = nullptr,
		pod::DType target_dtype = pod::DType::AUTO
	);

	pod::TensorView load_slice(
		const char* name,
		pod::MemoryArena& arena,
		int slice_dim,
		int rank,
		int tp_size,
		backend::stream_t stream = nullptr,
		pod::DType target_dtype = pod::DType::AUTO
	);

	// code_arena: where the trellis codes (the bulk of the weight) go when they should not share the scale vectors' arena
	// (a slot of the resident-expert pool, or the pinned cold tier); suh / svh always go to `arena`
	pod::LinearWeight load_linear(
		const char* base_name,
		pod::MemoryArena& arena,
		int bits,
		backend::stream_t stream = nullptr,
		pod::MemoryArena* code_arena = nullptr
	);
	// Checkpoint bytes of the tensors whose names start with `prefix` and contain none of the `skip` substrings
	size_t bytes_of( const std::string& prefix, std::initializer_list<const char*> skip = {} ) const;
	// A [rows, cols] tensor as BF16 in pinned, mapped, portable host memory, one copy per process shared by every rank and every repo that
	// asks for the same name (an embedding table read a few rows per forward over the link); converted from BF16, FP16, FP32 or GGUF
	// blocks. Empty when the tensor is missing or the backend has no device-readable pinned host memory (the caller loads its own copy)
	pod::TensorView shared_host_bf16( const char* name, backend::stream_t stream = nullptr );
	// A [rows, cols] tensor converted to BF16 into dst (rows * cols values; BF16, FP16, FP32 or GGUF blocks); false when it is missing
	bool copy_host_bf16( const char* name, uint16_t* dst, size_t elems, backend::stream_t stream = nullptr );
	// Bytes of the codes of `base_name`: its trellis, the blocks of a GGUF weight, or the code bytes of an FP8 block-scaled or MXFP4 weight (0 when it
	// is none)
	size_t trellis_bytes( const char* base_name ) const;
	// An FP8 E4M3 weight with 128 x 128 block scales (DeepSeek-V3-style checkpoints, GLM-5.3-Flash): `<base_name>.weight` [n, k] E4M3 beside
	// `<base_name>.weight_scale_inv` [n / 128, k / 128] (F32 or BF16, the multiplier of the decoded value). The readers that convert (load,
	// load_slice, load_grouped_slice and the dense fallbacks) dequantize it; load_fp8_slice keeps it as it is stored
	bool fp8_block_weight( const char* base_name ) const;
	// Such a weight as QuantType::FP8 (codes tagged (k, n) as the FP16 form, F32 scales [n / 128, k / 128]): split_n takes this rank's output
	// rows, otherwise its inputs (whole 128-wide blocks either way). The codes go to code_arena when given (an expert tier slot; a streamed cold
	// one is allocated and left unwritten), the scales to `arena`
	pod::LinearWeight load_fp8_slice(
		const char* base_name,
		pod::MemoryArena& arena,
		bool split_n,
		int rank,
		int parts,
		backend::stream_t stream = nullptr,
		pod::MemoryArena* code_arena = nullptr
	);
	// A stacked 3-D tensor [E, d1, d2] (the fused expert tensors of a Hugging Face MoE: gate_up_proj [E, 2 I, H], down_proj [E, H, I]) as FP16, experts
	// [first, first + count) only, contiguous: [count, d1, d2]. Converted from BF16, FP16 or FP32; an empty view when it is missing or not 3-D
	pod::TensorView load_expert_stack_fp16( const char* name, pod::MemoryArena& arena, int first, int count, backend::stream_t stream = nullptr );
	// An MXFP4 weight (DeepSeek-V4.1's routed experts): `<base_name>.weight` [n, k / 2] (I8: two e2m1 codes a byte, the even value in the low
	// nibble) beside `<base_name>.scale` [n, k / 32] (E8M0: the power of two of each run of 32 values along k)
	bool mxfp4_weight( const char* base_name ) const;
	// Such a weight as QuantType::MXFP4, kept as it is stored: slice_dim 1 takes output rows [begin, begin + count), 0 input columns [begin,
	// begin + count) (whole 32-value blocks), count < 0 the whole weight. The codes go to code_arena when given (a cold expert's host memory, an
	// expert tier slot; a streamed cold one is allocated and left unwritten), the scales to `arena`, as load_fp8_slice
	pod::LinearWeight load_mxfp4( const char* base_name, pod::MemoryArena& arena, int slice_dim, int begin, int count, backend::stream_t stream = nullptr,
		pod::MemoryArena* code_arena = nullptr );
	// Where a tensor's bytes are in its shard file (an open descriptor, absolute offset), for reads that bypass the mmap
	bool file_ref( const char* tensor_name, int* fd, size_t* offset, size_t* bytes ) const;
	// expert_synth=2 (timing only): an expert linear that is not in the checkpoint, generated with the shape and bit width the
	// directory's quantization_config.json lists for it (suh / svh of +-1, pseudo-random codes). Both return 0 / an empty weight when that file has no entry
	size_t synth_trellis_bytes( const char* base_name ) const;
	pod::LinearWeight synth_linear( const char* base_name, pod::MemoryArena& arena, backend::stream_t stream, pod::MemoryArena* code_arena = nullptr ) const;

	// A range of a trellis linear [K / 16, N / 16, 16 * bits]: slice_dim 0 = input rows [begin16, begin16 + count16) (in 16-blocks, whole 128-wide
	// Hadamard spans: its suh), slice_dim 1 = output columns (its svh); the other scale vector is loaded whole. The codes go to code_arena when given.
	// A GGUF weight takes the same range of its output rows or input columns (whole blocks of its type)
	pod::LinearWeight load_linear_range(
		const char* base_name,
		pod::MemoryArena& arena,
		int slice_dim,
		int begin16,
		int count16,
		backend::stream_t stream = nullptr,
		pod::MemoryArena* code_arena = nullptr
	);

	pod::LinearWeight load_linear_slice(
		const char* base_name,
		pod::MemoryArena& arena,
		int bits,
		int slice_dim,
		int rank,
		int tp_size,
		backend::stream_t stream = nullptr,
		pod::MemoryArena* code_arena = nullptr   // GGUF: the slice's blocks go here (an expert stack's slot) instead of the arena
	);

	// Vocabulary-parallel shard: this rank's columns of a [K, N] weight, padded up by pad_cols so the
	// shard width is a multiple of 256 and the dp4a int8 GEMV engages. Pad columns decode to exactly
	// 0.0 (zero trellis, zero svh), so the caller must keep them out of the argmax range and offset
	// the returned indices by rank * (N / tp_size).
	// Column range [col_block_begin, col_block_begin + col_blocks) in 16-column blocks (a whole number of 128-column
	// Hadamard spans), zero-padded by pad_cols; the general form of load_linear_slice_padded.
	pod::LinearWeight load_linear_cols_padded(
		const char* base_name,
		pod::MemoryArena& arena,
		int bits,
		int col_block_begin,
		int col_blocks,
		int pad_cols,
		backend::stream_t stream = nullptr
	);

	pod::LinearWeight load_linear_slice_padded(
		const char* base_name,
		pod::MemoryArena& arena,
		int bits,
		int rank,
		int tp_size,
		int pad_cols,
		backend::stream_t stream = nullptr
	);

	pod::LinearWeight load_linear_slice_fused(
		const char* base_name_a,
		const char* base_name_b,
		pod::MemoryArena& arena,
		int bits,
		int slice_dim,
		int rank,
		int tp_size,
		backend::stream_t stream = nullptr
	);

	// Host pointer to a tensor's mmap'd bytes, nullptr if absent.
	const void* cpu_data( const char* name ) const;

	// NVFP4 (compressed-tensors nvfp4-pack-quantized): weight_packed [N, K/2] u8 (low nibble = even k), weight_scale
	// [N, K/16] e4m3, weight_global_scale f32 (weight = e2m1 * scale / global). Loads the output rows
	// [n_begin[i], n_begin[i] + n_count[i]) of each range, concatenated, and K elements [k0, k0 + kcount),
	// prepacked into the skinny kernel's fragment order with N zero-padded to a multiple of 32.
	pod::LinearWeight load_nvfp4(
		const char* base_name,
		pod::MemoryArena& arena,
		const int* n_begin,
		const int* n_count,
		int ranges,
		int k0,
		int kcount,
		backend::stream_t stream = nullptr,
		int pad_n = 0,
		pod::MemoryArena* codes_arena = nullptr   // the packed codes are placed here (the expert tier's slots), the scales stay in `arena`
	);

	// NVFP4 from a BF16 / FP16 dense `<base_name>.weight` [N, K] (round-to-nearest with a +-2 code E4M3 scale search per 16 values; the global
	// scale comes from the whole tensor). Same row / K ranges and layout as load_nvfp4; N is zero-padded to pad_n when larger than the rows.
	pod::LinearWeight quantize_nvfp4(
		const char* base_name,
		pod::MemoryArena& arena,
		const int* n_begin,
		const int* n_count,
		int ranges,
		int k0,
		int kcount,
		int pad_n = 0,
		backend::stream_t stream = nullptr
	);

	// Prepared (modelopt-named) tensors stacked along the output rows, which must share K and the global scale
	pod::LinearWeight load_nvfp4_concat(
		const char* const* base_names,
		const int* n_begin,
		const int* n_count,
		int parts,
		int k0,
		int kcount,
		int pad_n,
		pod::MemoryArena& arena,
		backend::stream_t stream = nullptr
	);

	// The same for several tensors of one input width stacked along the output rows (a fused q / k / v), one global scale over all of them
	pod::LinearWeight quantize_nvfp4_concat(
		const char* const* base_names,
		const int* n_begin,
		const int* n_count,
		int parts,
		int k0,
		int kcount,
		int pad_n,
		pod::MemoryArena& arena,
		backend::stream_t stream = nullptr
	);

	pod::LinearWeight quantize_nvfp4_slice(
		const char* base_name,
		pod::MemoryArena& arena,
		bool split_n,
		int rank,
		int tp_size,
		int pad_n = 0,
		backend::stream_t stream = nullptr
	);

	// Tensor-parallel slice: split_n splits the output rows (column parallel), otherwise K (row parallel).
	pod::LinearWeight load_nvfp4_slice(
		const char* base_name,
		pod::MemoryArena& arena,
		bool split_n,
		int rank,
		int tp_size,
		backend::stream_t stream = nullptr,
		int pad_n = 0,
		pod::MemoryArena* codes_arena = nullptr
	);

	// The same weights dequantized to dense FP16 [N_local, K] (a .weight tensor), for the few small projections
	// that stay unquantized in the engine.
	pod::TensorView load_nvfp4_dense(
		const char* base_name,
		pod::MemoryArena& arena,
		bool split_n,
		int rank,
		int tp_size,
		backend::stream_t stream = nullptr
	);

	// Dense [rows, K] weight (BF16/FP16 checkpoint tensor, or GGUF blocks dequantized) rows [row_begin, row_begin + row_count) as FP16, followed by
	// pad_rows zero rows; the shape is tagged for LinearWeight::make_fp16 (an [n, k] matrix, shape [k, n]).
	pod::LinearWeight load_dense_rows_padded(
		const char* weight_name,
		pod::MemoryArena& arena,
		int row_begin,
		int row_count,
		int pad_rows,
		backend::stream_t stream = nullptr
	);

	pod::LinearWeight load_grouped_trellis_slice(
		const char* base_name,
		pod::MemoryArena& arena,
		const int* group_channel_blocks,
		const int* rank_channel_blocks,
		int num_groups,
		int rank,
		backend::stream_t stream = nullptr
	);

	pod::TensorView load_grouped_slice(
		const char* name,
		pod::MemoryArena& arena,
		const int* group_sizes,
		const int* rank_sizes,
		int num_groups,
		int rank,
		int slice_dim = 0,
		backend::stream_t stream = nullptr,
		pod::DType target_dtype = pod::DType::FP16
	);

	const pod::SafeTensorsFile* get_shard( int idx ) const {
		if ( idx >= 0 && idx < num_shards_ ) {
			return &shards_[idx];
		}
		return nullptr;
	}

	// Total bytes of the tensors whose name starts with `prefix`
	size_t bytes_with_prefix( const char* prefix ) const;
	int shard_count() const {
		return num_shards_;
	}

	const char* dir_path() const {
		return dir_path_;
	}
	// The EXL3 tiles of this checkpoint are in the Volta order (quantization_config.json "tile_layout": "volta"); every trellis weight it loads carries it
	bool volta_tiles() const { return volta_tiles_; }
	// The tile order of one weight: the checkpoint's, except for the weights its quantization_config.json lists in "tile_layout_stock" (substrings of their
	// names: what the quantizer skipped keeps the template's stock order, e.g. the vision tower)
	bool volta_tiles_for( const char* base_name ) const {
		if ( !volta_tiles_ ) return false;
		for ( const std::string& s : stock_names_ ) if ( std::strstr( base_name, s.c_str() ) != nullptr ) return false;
		return true;
	}

private:
	// A GGUF block tensor as a LinearWeight: the given row ranges, and of each row the given column ranges (whole blocks), the column order
	// following the tensor's GGUF_COLS_V_TILED
	// (pad_rows zero rows: an LM head padded to its shard width); the blocks go to code_arena when given (an expert tier slot)
	pod::LinearWeight gguf_linear( int shard, const pod::SafeTensorMeta* meta, pod::MemoryArena& arena, const std::vector<std::pair<int, int>>& rows,
		const std::vector<std::pair<int, int>>& cols, int pad_rows, backend::stream_t stream, pod::MemoryArena* code_arena = nullptr );

	// The FP8 block-scaled tensor `name` (a `.weight` of fp8_block_weight) dequantized to FP32 in `hold`, whose meta the converting readers take
	// instead of the file's for the length of the call; any other tensor's meta is returned as it is
	struct FloatView {
		pod::SafeTensorMeta meta{};
		std::vector<float> values;
	};
	const pod::SafeTensorMeta* fp8_float_view( const char* name, const pod::SafeTensorMeta* meta, FloatView& hold ) const;

	static constexpr int MAX_SHARDS = 128;
	pod::SafeTensorsFile shards_[MAX_SHARDS];
	char shard_names_[MAX_SHARDS][256];
	int num_shards_ = 0;
	char dir_path_[1024];
	bool volta_tiles_ = false;
	std::vector<std::string> stock_names_;   // tile_layout_stock

	pod::LinearWeight tiles( pod::LinearWeight lw, const char* base_name ) const {
		lw.volta_tiles = volta_tiles_for( base_name );
		return lw;
	}

	std::unordered_map<std::string, std::pair<int, const pod::SafeTensorMeta*>> tensor_map_;
};

} // namespace engine::loader
