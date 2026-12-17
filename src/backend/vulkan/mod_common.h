#pragma once

// Vulkan module layer: SPIR-V kernel cache and the push-constant blocks of the Slang kernels (src/kernels/slang/*.slang).
// A `uniform Params` is one push-constant block in natural C layout (8-byte device pointers, 4-byte scalars, int64 aligned to 8),
// so the structs below mirror the Slang structs field by field with every pointer as a uint64_t device address.
#include "engine/backend/vulkan/device.h"
#include "engine/config.h"
#include "engine/core/batch.h"
#include <cstddef>
#include <cstdint>

namespace engine::backend::impl {

inline uint64_t dp( const void* p ) { return reinterpret_cast<uint64_t>( p ); }

// BatchRows lives in device memory on this backend: address of its slot[] / pos[] arrays
inline uint64_t rows_slot( const pod::BatchRows* r ) { return dp( r ) + offsetof( pod::BatchRows, slot ); }
inline uint64_t rows_pos( const pod::BatchRows* r ) { return dp( r ) + offsetof( pod::BatchRows, pos ); }
inline uint64_t rows_key_end( const pod::BatchRows* r ) { return dp( r ) + offsetof( pod::BatchRows, key_end ); }
inline uint64_t rows_bidir( const pod::BatchRows* r ) { return dp( r ) + offsetof( pod::BatchRows, bidir ); }

// Pipeline of <spv dir>/<name>.spv (env ENGINE_SPV_DIR overrides the build directory), created once. Aborts when missing
vk::Pipeline* kernel( const char* name, uint32_t push_bytes );

// exact_rows as engine::runtime::exact_rows_level (0 off, 1 auto, 2 all); 1 in the module-only smoke binaries (no option table)
int exact_level();

// Rows of a linear: m = 9 to 16 under exact_rows=all run as calls of up to 8 rows (the 8-row kernels, whose rows compute as one row does), each
// call fn( row0, rows ); true when it split (the caller is done). Only under all on Vulkan: 16-row verify blocks paid 6-8% on the V100s
template <class Fn>
bool split_rows( int m, Fn&& fn ) {
	if ( m <= 8 || m > 16 || exact_level() < 2 ) return false;
	fn( 0, 8 );
	fn( 8, m - 8 );
	return true;
}

// Device scratch of at least `bytes` for slot `slot`, in the arena (engine::core::scratch); a slot that grows takes a new block, the old one stays valid
void* scratch( int slot, size_t bytes, stream_t stream );

// out [m, n] = x [m, k] times the FP16 weights w [n, k] on llama.cpp's FP16 mat-vec (up to 8 rows, a row's sum whatever the row count) or
// matmul (k a multiple of 32), mod_gguf.cpp; false where neither applies (no bound pipelines, operands not 16-byte aligned, k not a multiple of 8)
bool ggml_f16_linear( const void* w, const void* x, void* out, int m, int n, int k, stream_t stream );
// The matmul alone, its output FP16 or (f32_out) FP32: false where it does not apply (k not a multiple of 32, operands not 16-byte aligned).
// k_split > 0 (a multiple of 32): the K range in slabs of k_split, slab s's partial product into out + s * m * n (ceil( k / k_split ) of them).
// ldc > 0: out's row stride (a slice of a wider output; not with k_split)
bool ggml_f16_matmul( const void* w, const void* x, void* out, int m, int n, int k, bool f32_out, stream_t stream, int k_split = 0, int ldc = 0 );
// out [m, n] FP16 = x [m, k] times the GGUF weight w (n rows of k, block type `type` as ggml numbers it) on cooperative matrices, the weight dequantized in
// shared memory as the tiles load (llama.cpp's mul_mm with MULMAT_QUANT). False where it does not apply (not the Coopmat path, k not a multiple of 128,
// operands not 16-byte aligned, no pipeline for the type)
bool coopmat_quant_matmul( const void* w, int type, const void* x, void* out, int m, int n, int k, stream_t stream );
// The FP16-out matmul, split over K (FP32 partials summed in order, scratch slot 3) when few output tiles would run over a long K
bool ggml_f16_matmul_split( const void* w, const void* x, void* out, int m, int n, int k, stream_t stream );
// The tensor-core path of the current device: CudaLaunch where VK_NV_cuda_kernel_launch is enabled (NVIDIA; Volta's only one, it has no
// cooperative matrices), else Coopmat where VK_KHR_cooperative_matrix gives a 16 x 16 x 16 FP16 shape (RDNA3), else None (the shader-core kernels)
enum class TensorPath { None, CudaLaunch, Coopmat };
TensorPath tensor_path();
// out [m, n] = x [m, k] times the FP16 weights w [n, k] on the CUDA backend's tensor-core GEMM (mod_cuda.cpp), FP16 or (f32_out) FP32 out.
// k_split > 0: the K range in slabs of k_split, slab s's FP32 partial into out + s * m * n; else split as the GEMM's model decides, the partials
// summed into out. ldc: out's row stride (0: n; a slice of a wider output). False where it does not run (no CUDA launches, k not a multiple
// of 8, w or x not 16-byte aligned)
bool cuda_gemm_tn( const void* w, const void* x, void* out, int m, int n, int k, bool f32_out, int k_split, stream_t stream, int ldc = 0 );
// The NVFP4 W4A16 linear out[m, n] = x[m, k] W^T on the CUDA backend's kernels (the prepacked codes and scales, the global scale as stored),
// false where the tensor path is not CudaLaunch or the rows are a chunk for the dequantization and the FP16 GEMM
// The vision towers' bidirectional attention (head_dim 64 or 72) on the CUDA backend's Volta kernel; false where it does not apply
bool cuda_vision_attention( const void* q, const void* k, const void* v, void* out, int m, int heads, int head_dim, float scale, stream_t stream );
bool cuda_nvfp4_linear( const void* codes, const void* scales, const void* x, void* out, int m, int n, int k, float gscale, stream_t stream );
// The tensor-core attention (src/kernels/cuda/attention/attn_prefill_vk.cu) over rows of one slot or a row each, any cache format, head_dim 256 or 512: the
// key tiles over `splits` blocks, whose partials go to part in fa.slang's layout for fa_reduce (splits 1: the output, gated, straight to out).
// False where the tensor path is not CudaLaunch
struct AttnPrefillArgs {
	const void* q; const void* k; const void* v; const void* ks; const void* vs; const void* gate; void* out;
	long long slot_stride; int layer_idx;
	uint64_t rows_slot, rows_pos, rows_key_end, rows_bidir;
	int count, num_q_heads, num_kv_heads, max_seq; float scale; float* part; int splits, window, ring;
	int head_dim; int kq, vq;   // pod::KVQ: (F16, F16), (E5M2, E5M2), (I8, Q4) or (FP4, FP4)
	bool per_row;               // rows of distinct slots: a block per row
};
bool cuda_attn_prefill( const AttnPrefillArgs& a, stream_t stream );
// FP32: d [n rows of stride_d][m] = a [m, k] times b [n, k]^T (d[j * stride_d + i] = a row i . b row j), on llama.cpp's matmul; false where it
// does not apply (no bound pipelines, operands not 16-byte aligned)
bool ggml_f32_matmul( const void* a, const void* b, void* d, int m, int n, int k, int stride_d, stream_t stream );

template<typename P>
inline void launch( const char* name, const P& p, stream_t s, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1 ) {
	static_assert( sizeof( P ) <= 256, "push-constant block exceeds the 256-byte limit" );
	if ( gx == 0 || gy == 0 || gz == 0 ) return;
	vk::dispatch( s, kernel( name, sizeof( P ) ), &p, gx, gy, gz );
}

struct NormParams { uint64_t src, dst, weight; int hidden_size, has_weight; float eps, bias; };
struct HeadNormParams { uint64_t qk, weight; int num_heads, head_dim, has_weight; float eps, bias; };
struct AddParams { uint64_t hidden, residual; int n; };
struct SwigluParams { uint64_t gate, up, out_; int n; float limit; int gelu; };
struct SwigluFusedParams { uint64_t gate_up, out_; int inter_dim, total; float limit; };
struct EmbedParams { uint64_t table, token_ids, out_; int hidden_size, rows; };
struct RopeParams { uint64_t q, k, pos; int num_q_heads, num_kv_heads, head_dim, rot_dim, interleaved; float freq_base; int rot_pairs; };
struct NormF32Params { uint64_t src, dst, weight; int hidden_size, has_weight; float eps, bias; };
struct AddNormedParams { uint64_t resid, y, weight; int hidden_size, has_weight; float eps, bias, scale; uint64_t next, next_weight; int next_mode, has_next_weight; };
struct PleMixParams { uint64_t proj, tok, weight, out_; int rows, layers, dim; float eps, tok_scale, out_scale; };
struct ScaleF32Params { uint64_t x, out_; int n; float scale; };
struct SoftcapParams { uint64_t x; int n; float cap; };
struct ArgmaxParams { uint64_t logits, out_idx, out_val; int numel, batch_size, index_offset, row_stride, has_val; };

struct L2Params { uint64_t qkv; int num_k_heads, head_dim, scale_q; int64_t row_stride; };
struct GatesParams { uint64_t norm_hidden, in_proj_a, in_proj_b, A_log, dt_bias, gate_out, beta_out; int num_v_heads, hidden_size, has_a_log, has_dt_bias; };
struct ConvRowsParams { uint64_t qkv, history, weights, slots, snap, snap_on; int channels, rows, snap_rows, has_weights; int64_t slot_stride, snap_stride; };
struct ConvTiledParams { uint64_t src, dst, history, weights, slots; int channels, rows, tile_rows, has_weights; int64_t slot_stride; };
struct RecurrentParams { uint64_t state, qkv, gate, beta, output, slots, snap, snap_on; int h_k, h_v, rows, snap_rows; float scale; int64_t slot_stride, snap_stride; };
struct ChunkGdnParams { uint64_t qkv, gate, beta, state, slots, output, wu, pm, gam, s0, dd, pad; int h_k, h_v, rows; float scale; int64_t slot_stride; };
struct GatedNormParams { uint64_t attn_out, z, norm_weight; int num_v_heads, head_dim, use_sigmoid, has_z, has_weight; };
struct KvStoreParams { uint64_t data, src, slots, positions; int64_t slot_stride; int layer_idx, count, total_elems, max_seq, ring; };
struct NormRopeStoreParams {
	uint64_t q, k, v, q_norm, k_norm, k_cache, v_cache, slots, pos;
	int64_t slot_stride;
	int num_q_heads, num_kv_heads, head_dim, rot_dim, rot_pairs, layer_idx, max_seq, ring;
	float eps, freq_base, bias;
};
struct KvStoreQParams { uint64_t data, scales, src, slots, positions; int64_t slot_stride; int layer_idx, count, total_elems, max_seq, q, ring; };
struct InitStreamsParams { uint64_t in_, streams; int hidden_size; };
struct HeadMeanParams { uint64_t streams, final_hidden; int hidden_size; };
struct PrepParams { uint64_t proj, ln_w, ln_b, plane, w_out, slots, positions; int layer; int64_t plane_slot_stride; };
struct PoolParams { uint64_t plane, pool_plane, ape, slots, positions; int layer, max_seq; int64_t plane_slot_stride, pool_slot_stride; };
struct TapStoreParams { uint64_t taps, hidden, slots, positions, owner; int m, tap, H, cap; };
struct ReduceStreamsParams { uint64_t streams, out_; int H, mode; };
struct RefGemmParams { uint64_t x, w, out_; int m, k, n; };

} // namespace engine::backend::impl

namespace engine::backend::impl {
struct RefReconParams { uint64_t codes, out_; int k_dim, n_dim, bits, cb, volta; };
struct RefHadParams { uint64_t src, dst, pre, post; int cols; float r_scale; };
struct RefAttnParams { uint64_t q, k, v, gate, out_, slots, pos; int64_t slot_stride; int layer_idx, num_q_heads, num_kv_heads, head_dim, max_seq, has_gate; float scale; uint64_t ks, vs; int kq, vq, window, ring; uint64_t key_end, bidir; };
struct FaParams { uint64_t q, k, v, gate, out_, slots, pos; int64_t slot_stride; int layer_idx, num_q_heads, num_kv_heads, head_dim, max_seq, has_gate; float scale; uint64_t ks, vs; int kq, vq, window, ring; uint64_t key_end, bidir;
	int rows, group_rows, splits, bc, direct; uint64_t part; int parts; int fixed_blocks; };
struct FaReduceParams { uint64_t part, gate, out_; int rows, num_q_heads, head_dim, splits, has_gate, vq; };
struct RefUnpackParams { uint64_t qg, q, gate; int total, head_dim; };
} // namespace engine::backend::impl

// mHC mix / apply kernels (src/kernels/slang/mhc.slang)
namespace engine::backend::impl {
struct HcPartialsParams { uint64_t streams, fn, partials; int row_len, chunk_cols, num_chunks; };
struct HcFinalizeParams { uint64_t streams, partials, base, scale, post, comb, collapsed, inv_rms_buf, mix_logits_buf, pre_buf; int hidden_size, num_chunks, chunk_cols_c, sinkhorn_iters; float rms_eps, hc_eps; };
struct HcApplyParams { uint64_t x_in, x_out, y, post, comb; int hidden_size, has_comb; };
} // namespace engine::backend::impl

// Vision tower (src/kernels/slang/vision.slang)
namespace engine::backend::impl {
struct F32ToF16Params { uint64_t in_, out_; int64_t n; };
struct PosInterpParams { uint64_t table, out_; int gh, gw, merge, side, dim; };
struct PatchEmbedParams { uint64_t patches, w, bias, add, out_; int m, n, k, has_add; };
struct VNormParams { uint64_t x32, x16, w, b, out_; int n, group, kind; float eps; };
struct QkvRopeParams { uint64_t q, k, v, bq, bk, bv, qn, kn, cs, sn; int heads, head_dim; float eps; int norm; };
struct QkvRope2dParams { uint64_t q, k, v, qn, kn, pos_xy; int heads, head_dim; float theta, eps; };
struct PoolStdParams { uint64_t x, bias, scale, out_; int gw, k, n; float mul; int has_std; };
struct MergeGatherParams { uint64_t h, out_; int n, group; };
struct VAttnParams { uint64_t q, k, v, out_; int m, heads, head_dim; float scale; };
struct BiasActParams { uint64_t x, bias; int64_t total; int n, act, has_bias; };
struct BiasResidualParams { uint64_t hidden, y, bias; int64_t total; int n; };
struct ClampParams { uint64_t x; int64_t n; float lo, hi; };
struct GluDwconvParams { uint64_t x, w, out_; int64_t total; int D, K; };
struct ConvLnReluParams { uint64_t in_, w, g, out_; int T, F, C, O; float eps; };
struct LocalRelAttnParams { uint64_t q, k, v, q_scale, rel, out_; int T, heads, hd, window; float k_scale, cap; };
} // namespace engine::backend::impl

// NVFP4 linear (src/kernels/slang/nvfp4.slang)
namespace engine::backend::impl {
struct Nvfp4Params { uint64_t codes, scales, x, out_; int m, k, n; float gm; };
struct Nvfp4MoeParams { uint64_t tbl, gs, x, route_idx, out_, order; int topk, num_local, min_expert, hidden, inter; float act_limit; };
} // namespace engine::backend::impl

// GLM kernels (src/kernels/slang/glm.slang)
namespace engine::backend::impl {
struct AbsorbParams { uint64_t q, kv_b, q_lat; int heads; };
struct ExpandParams { uint64_t o_lat, kv_b, out_; int heads; };
struct LatentStoreParams { uint64_t c, cache, slots, pos; int64_t slot_stride; int layer, max_seq; };
struct LatentAttnParams { uint64_t q_lat, cache, out_, slots, pos, sel_idx, sel_n; int64_t slot_stride; int layer, heads, max_seq, idx_stride, has_sel; float scale; uint64_t cache_scales; int kq; };
struct DiagParams { uint64_t q_row, cache, scores; int n, heads; float scale; };
struct DsaScoreParams { uint64_t q, w, pool_plane, scores, slots, pos; int score_stride, layer, max_seq; int64_t pool_slot_stride; float norm; };
struct KdaSmallParams { uint64_t x, b_proj, f_a_proj, g_a_proj, beta, f_a_buf, g_a_buf; int hidden, has_b, has_fa, has_ga; };
struct KdaBigParams { uint64_t f_a_buf, g_a_buf, f_b_proj, g_b_proj, A_log, dt_bias, g_decay, z_out; int channels, has_fb, has_gb, has_a, has_dt; };
struct RouterPartialsParams { uint64_t x, w, partials; int hidden, num_experts, slices, max_slices; };
struct CombinePartsParams { uint64_t parts, w, shared_out, out_; int hidden, top_k, has_shared; };
struct SelectRouterParams { uint64_t partials, bias, topk_idx, topk_w; int num_experts, top_k, k_slices, max_slices; float scale; int has_bias; };
struct AccumParams { uint64_t accum, expert_out; float weight; int n; };
struct KdaStepParams { uint64_t state, qkv, g_decay, beta, z, o_norm, out_, slots, snap, snap_on; int64_t slot_stride, snap_stride; int num_heads, has_norm, has_z, has_o_norm, decay_first, snap_rows, rows; float eps; };
struct KdaChunkParams { uint64_t qkv, g_decay, beta, z, o_norm, state, slots, output, pm, qt, kb, s0, wy, uu, dd, dl; int heads, rows, has_z, has_norm; float eps; int pad0; int64_t slot_stride; };
} // namespace engine::backend::impl

// Qwen4Exp kernels (src/kernels/slang/flash.slang)
namespace engine::backend::impl {
struct GrInitParams { uint64_t in_, x; int hidden, hc; };
struct GrNormParams { uint64_t x, w, normed, prev_post, prev_y, hi, lo; int hidden, hc; float eps; int has_prev, has_hi, has_lo; };
struct GrGateParams { uint64_t normed, down, inject, t_out, post; int flat, rank, hc, has_inject; };
struct GrGateSkParams { uint64_t normed, down, inject, partials; int flat, rank, outputs, rows; };
struct GrGateReduceParams { uint64_t partials, t_out, post; int rank, hc, outputs, rows, slices; };
struct GrUpMixParams { uint64_t normed, up, t_in, mixed; int hidden, hc, rank, rows; };
struct GrApplyParams { uint64_t x, post, y; int hidden, hc; };
struct GrSigGatedParams { uint64_t y, sh, x, w; int hidden; };
struct GrStackNormParams { uint64_t x, w, out_; int width, groups; float eps; };
struct GrBroadcastParams { uint64_t h, e, streams; int hidden, hc; };
struct GrGemmParams { uint64_t a, w, out_; int m, n, k, accumulate; };
struct GrSplitSumParams { uint64_t out_, parts; int64_t n; int splits, accumulate; };
struct GrGateActParams { uint64_t z, t_hi, t_lo, post; int ld, rank, hc, has_inject, has_lo; };
struct GrUpEpilogueParams { uint64_t u, normed, mixed; int hidden, hc; };
struct PleGateParams { uint64_t key, value, streams, wk, wq, wc, gated, normed; int hidden, hc; float eps, gate_scale; };
struct PleConvParams { uint64_t normed, conv_w, ring, slots, pos, gated, streams; int channels, dilation; };
struct PleRingParams { uint64_t normed, ring, slots, pos; int channels, rows; };
struct QsaPrepParams { uint64_t qk, qw, q_out, ring, slots, pos; int layer; int64_t ring_slot_stride; int rot_dim; float theta, eps; };
struct QsaPoolParams { uint64_t ring, pool_plane, kw, slots, pos; int layer; int64_t ring_slot_stride, pool_slot_stride; int max_pools, rot_dim; float theta, eps; };
struct QsaScoreParams { uint64_t q, pool_plane, scores, slots, pos; int score_stride, layer, max_pools; int64_t pool_slot_stride; float scale; };
struct QsaScoreRowsParams { uint64_t q, pool_plane, scores, slots, pos; int score_stride, layer, max_pools, rows, pad0; int64_t pool_slot_stride; float scale; };
struct SelectParams { uint64_t scores, idx, nkeys, pos; int score_stride, kpad; };
struct WideSelectParams { uint64_t scores, scratch, idx, nkeys, pos; int score_stride, kpad, blocks, row_ints; };
struct SparseAttnParams { uint64_t q, k, v, gate, out_, slots, pos, idx, nkeys; int64_t slot_stride; int layer_idx, num_q_heads, num_kv_heads, head_dim, max_seq, idx_stride, has_gate; float scale; uint64_t ks, vs; int kq, vq; };
struct RouterSmParams { uint64_t x, w, partials, topk_idx, topk_w; int hidden, experts, top_k, round_fp16, slices; };
struct MoeCombineParams { uint64_t route_out, topk_w, topk_idx, out_; int hidden, top_k, start_expert, end_expert; };
} // namespace engine::backend::impl
