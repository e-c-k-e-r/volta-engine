#include "engine/core/arena.h"
#include "engine/modules/gdn.h"
#include "engine/modules/linear.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "test_util.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>

int main() {
	std::printf( "========================================================\n" );
	std::printf( "   volta-engine Tier 2 Parity: GDN Linear Attention     \n" );
	std::printf( "========================================================\n" );

	CUDA_CHECK( cudaSetDevice( 0 ) );
	cudaStream_t stream;
	CUDA_CHECK( cudaStreamCreate( &stream ) );

	pod::MemoryArena arena;
	bool ok = engine::core::arena_create( arena, 0, 256ULL * 1024 * 1024 );
	ENGINE_ASSERT( ok, "Failed to create arena" );

	// Test Qwen TP=4 shape: 4 K heads, 12 V heads, head_dim 128
	const int h_k = 4;
	const int h_v = 12;
	const int d = 128;
	const int qkv_channels = ( 2 * h_k + h_v ) * d; // (8 + 12) * 128 = 2560
	const int out_channels = h_v * d; // 1536

	int qkv_shape[2] = { 1, qkv_channels };
	int gate_shape[1] = { h_v };
	int beta_shape[1] = { h_v };
	int out_shape[2] = { 1, out_channels };
	int z_shape[2] = { 1, out_channels };
	int norm_shape[1] = { d };

	pod::TensorView d_qkv = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, qkv_shape, 2 );
	pod::TensorView d_gate = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, gate_shape, 1 );
	pod::TensorView d_beta = engine::core::arena_alloc_tensor( arena, pod::DType::FP32, beta_shape, 1 );
	pod::TensorView d_out = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, out_shape, 2 );
	pod::TensorView d_z = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, z_shape, 2 );
	pod::TensorView d_norm_w = engine::core::arena_alloc_tensor( arena, pod::DType::FP16, norm_shape, 1 );

	size_t gdn_state_elems = static_cast<size_t>( h_v ) * d * d;
	float* d_gdn_state = static_cast<float*>( engine::core::arena_alloc( arena, gdn_state_elems * sizeof( float ) ) );
	CUDA_CHECK( cudaMemset( d_gdn_state, 0, gdn_state_elems * sizeof( float ) ) );

	std::vector<float> cpu_state( gdn_state_elems, 0.0f );
	std::vector<half> h_norm_w( d );
	for ( int i = 0; i < d; ++i ) {
		h_norm_w[i] = float_to_half( 0.8f + 0.4f * std::sin( static_cast<float>( i ) * 0.1f ) );
	}
	CUDA_CHECK( cudaMemcpy( d_norm_w.data, h_norm_w.data(), d * sizeof( half ), cudaMemcpyHostToDevice ) );

	// Simulate 20 sequential recurrent steps
	std::printf( "[*] Simulating 20 sequential GDN recurrent steps...\n" );
	for ( int step = 0; step < 20; ++step ) {
		std::vector<half> h_qkv( qkv_channels );
		std::vector<float> h_gate( h_v );
		std::vector<float> h_beta( h_v );
		std::vector<half> h_z( out_channels );

		for ( int i = 0; i < qkv_channels; ++i ) {
			h_qkv[i] = float_to_half( std::sin( static_cast<float>( step * 500 + i ) * 0.03f ) );
		}
		for ( int h = 0; h < h_v; ++h ) {
			h_gate[h] = -0.5f - 0.2f * std::cos( static_cast<float>( h ) * 0.5f );
			h_beta[h] = 0.5f + 0.3f * std::sin( static_cast<float>( h ) * 0.7f );
		}
		for ( int i = 0; i < out_channels; ++i ) {
			h_z[i] = float_to_half( 0.5f * std::cos( static_cast<float>( i ) * 0.04f ) );
		}

		CUDA_CHECK( cudaMemcpyAsync( d_qkv.data, h_qkv.data(), qkv_channels * sizeof( half ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaMemcpyAsync( d_gate.data, h_gate.data(), h_v * sizeof( float ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaMemcpyAsync( d_beta.data, h_beta.data(), h_v * sizeof( float ), cudaMemcpyHostToDevice, stream ) );
		CUDA_CHECK( cudaMemcpyAsync( d_z.data, h_z.data(), out_channels * sizeof( half ), cudaMemcpyHostToDevice, stream ) );

		// 1. L2 norm on Q and K heads
		engine::modules::GDN::l2_norm_heads( d_qkv, h_k, d, stream, false );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );

		std::vector<half> h_qkv_after_l2( qkv_channels );
		CUDA_CHECK( cudaMemcpy( h_qkv_after_l2.data(), d_qkv.data, qkv_channels * sizeof( half ), cudaMemcpyDeviceToHost ) );

		// 2. Recurrent step
		engine::modules::GDN::recurrent_step( d_gdn_state, d_qkv, d_gate, d_beta, d_out, h_k, h_v, d, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );

		std::vector<half> h_out_after_rec( out_channels );
		CUDA_CHECK( cudaMemcpy( h_out_after_rec.data(), d_out.data, out_channels * sizeof( half ), cudaMemcpyDeviceToHost ) );

		// 3. Gated RMSNorm
		engine::modules::GDN::gated_rmsnorm( d_out, d_z, d_norm_w, h_v, d, stream );
		CUDA_CHECK( cudaStreamSynchronize( stream ) );

		// Compute CPU reference
		std::vector<float> cpu_qkv( qkv_channels );
		for ( int i = 0; i < qkv_channels; ++i ) {
			cpu_qkv[i] = half_to_float( h_qkv[i] );
		}

		// CPU L2 norm on Q heads (0..h_k-1) and K heads (h_k..2*h_k-1)
		for ( int head = 0; head < 2 * h_k; ++head ) {
			double sum_sq = 0.0;
			for ( int j = 0; j < d; ++j ) {
				float val = cpu_qkv[head * d + j];
				sum_sq += val * val;
			}
			float inv_l2 = 1.0f / std::sqrt( static_cast<float>( sum_sq ) + 1e-6f );
			for ( int j = 0; j < d; ++j ) {
				cpu_qkv[head * d + j] *= inv_l2;
			}
		}

		// CPU Recurrent step
		std::vector<float> cpu_rec_out( out_channels, 0.0f );
		std::vector<float> cpu_out( out_channels, 0.0f );
		float scale = 1.0f / std::sqrt( static_cast<float>( d ) );
		int h_k_ratio = h_v / h_k;

		for ( int vh = 0; vh < h_v; ++vh ) {
			int qh = vh / h_k_ratio;
			const float* q_ptr = cpu_qkv.data() + qh * d;
			const float* k_ptr = cpu_qkv.data() + h_k * d + qh * d;
			const float* v_ptr = cpu_qkv.data() + 2 * h_k * d + vh * d;

			float g_val = std::exp( h_gate[vh] );
			float beta_val = h_beta[vh];

			for ( int col = 0; col < d; ++col ) {
				double kv_col = 0.0;
				for ( int row = 0; row < d; ++row ) {
					kv_col += cpu_state[( static_cast<size_t>( vh ) * d + row ) * d + col] * k_ptr[row];
				}
				float delta_col = ( v_ptr[col] - g_val * static_cast<float>( kv_col ) ) * beta_val;

				double attn_col = 0.0;
				for ( int row = 0; row < d; ++row ) {
					float new_s = g_val * cpu_state[( static_cast<size_t>( vh ) * d + row ) * d + col] + k_ptr[row] * delta_col;
					cpu_state[( static_cast<size_t>( vh ) * d + row ) * d + col] = new_s;
					attn_col += new_s * q_ptr[row];
				}
				cpu_rec_out[vh * d + col] = static_cast<float>( attn_col ) * scale;
				cpu_out[vh * d + col] = static_cast<float>( attn_col ) * scale;
			}

			// Gated RMSNorm on head
			double head_sum_sq = 0.0;
			for ( int j = 0; j < d; ++j ) {
				float val = cpu_out[vh * d + j];
				head_sum_sq += val * val;
			}
			float inv_rms = 1.0f / std::sqrt( static_cast<float>( head_sum_sq / d ) + 1e-6f );
			for ( int j = 0; j < d; ++j ) {
				float val = cpu_out[vh * d + j];
				float gamma = half_to_float( h_norm_w[j] );
				float z_val = half_to_float( h_z[vh * d + j] );
				float silu_z = z_val / ( 1.0f + std::exp( -z_val ) );
				cpu_out[vh * d + j] = val * inv_rms * gamma * silu_z;
			}
		}

		// Read back GPU output
		std::vector<half> h_gpu_out( out_channels );
		CUDA_CHECK( cudaMemcpy( h_gpu_out.data(), d_out.data, out_channels * sizeof( half ), cudaMemcpyDeviceToHost ) );

		double dot = 0.0, norm_ref = 0.0, norm_gpu = 0.0;
		for ( size_t i = 0; i < cpu_out.size(); ++i ) {
			float r = cpu_out[i];
			float g = half_to_float( h_gpu_out[i] );
			dot += r * g;
			norm_ref += r * r;
			norm_gpu += g * g;
		}
		double cos_sim = dot / ( std::sqrt( norm_ref ) * std::sqrt( norm_gpu ) + 1e-9 );
		std::printf( "    [Step %d] cos_sim: %.7f\n", step, cos_sim );
		std::fflush( stdout );
		ENGINE_ASSERT( cos_sim >= 0.9999, "GDN recurrent step failed cosine similarity" );
	}

	std::printf( "    -> GDN 20/20 steps PASS (cos_sim >= 0.9999).\n" );

	// GDN::rows_fused against the five kernels it replaces, bit for bit: Qwen4-35B-A3B's and Flash-Next's TP=4 shapes, three slots, snapshots
	// on, the states carried from one row pattern to the next
	struct FusedShape { int hid, fk, fv; };
	for ( const FusedShape& fs : { FusedShape{ 2048, 4, 8 }, FusedShape{ 2560, 4, 12 } } ) {
		using engine::modules::GDN;
		if ( !GDN::rows_fused_supported( fs.hid, d ) ) continue;
		std::printf( "    rows_fused: hidden %d, %d k heads, %d v heads\n", fs.hid, fs.fk, fs.fv );
		const int fk = fs.fk, fv = fs.fv, hid = fs.hid, ch = ( 2 * fk + fv ) * d, S = 3, R = GDN::kRowsFusedMax;
		const size_t st_floats = static_cast<size_t>( fv ) * d * d, hist_floats = static_cast<size_t>( ch ) * 3;
		uint32_t seed = 12345u;
		auto rnd = [&]() {
			seed = seed * 1664525u + 1013904223u;
			return static_cast<float>( seed >> 8 ) / 8388608.0f - 1.0f;
		};
		auto halves = [&]( size_t n, float amp ) {
			std::vector<half> v( n );
			for ( auto& e : v ) e = float_to_half( amp * rnd() );
			return v;
		};
		auto floats = [&]( size_t n, float amp ) {
			std::vector<float> v( n );
			for ( auto& e : v ) e = amp * rnd();
			return v;
		};
		auto dev = [&]( size_t bytes ) {
			void* p = engine::core::arena_alloc( arena, bytes );
			CUDA_CHECK( cudaMemset( p, 0, bytes ) );
			return p;
		};
		auto up = [&]( void* dst, const void* src, size_t bytes ) { CUDA_CHECK( cudaMemcpy( dst, src, bytes, cudaMemcpyHostToDevice ) ); };
		auto down = [&]( const void* src, size_t bytes ) {
			std::vector<unsigned char> v( bytes );
			CUDA_CHECK( cudaMemcpy( v.data(), src, bytes, cudaMemcpyDeviceToHost ) );
			return v;
		};

		half* x = static_cast<half*>( dev( static_cast<size_t>( R ) * hid * 2 ) );
		half* wa = static_cast<half*>( dev( static_cast<size_t>( fv ) * hid * 2 ) );
		half* wb = static_cast<half*>( dev( static_cast<size_t>( fv ) * hid * 2 ) );
		half* a_log = static_cast<half*>( dev( fv * 2 ) );
		half* dt = static_cast<half*>( dev( fv * 2 ) );
		half* qkv_raw = static_cast<half*>( dev( static_cast<size_t>( R ) * ch * 2 ) );
		half* qkv_work = static_cast<half*>( dev( static_cast<size_t>( R ) * ch * 2 ) );
		half* conv_w = static_cast<half*>( dev( static_cast<size_t>( ch ) * 4 * 2 ) );
		half* zb = static_cast<half*>( dev( static_cast<size_t>( R ) * fv * d * 2 ) );
		half* out[3];
		float *state[3], *hist[3], *snap[3], *csnap[3];
		for ( int k = 0; k < 3; ++k ) {
			out[k] = static_cast<half*>( dev( static_cast<size_t>( R ) * fv * d * 2 ) );
			state[k] = static_cast<float*>( dev( S * st_floats * 4 ) );
			hist[k] = static_cast<float*>( dev( S * hist_floats * 4 ) );
			snap[k] = static_cast<float*>( dev( R * st_floats * 4 ) );
			csnap[k] = static_cast<float*>( dev( R * hist_floats * 4 ) );
		}
		float* gate = static_cast<float*>( dev( static_cast<size_t>( R ) * fv * 4 ) );
		float* beta = static_cast<float*>( dev( static_cast<size_t>( R ) * fv * 4 ) );
		// NVFP4 qkv and z projections for in_proj_nvfp4: packed nibbles [n, hid / 2], block scales [n, hid / 16] (E4M3 bytes 0.0625 to 1.75)
		const int nz = fv * d;
		unsigned char* qkv_codes = static_cast<unsigned char*>( dev( static_cast<size_t>( ch ) * hid / 2 ) );
		unsigned char* qkv_scales = static_cast<unsigned char*>( dev( static_cast<size_t>( ch ) * hid / 16 ) );
		unsigned char* z_codes = static_cast<unsigned char*>( dev( static_cast<size_t>( nz ) * hid / 2 ) );
		unsigned char* z_scales = static_cast<unsigned char*>( dev( static_cast<size_t>( nz ) * hid / 16 ) );
		half* proj_out[4];
		for ( int k = 0; k < 4; ++k ) proj_out[k] = static_cast<half*>( dev( static_cast<size_t>( R ) * ch * 2 ) );
		float* gate2 = static_cast<float*>( dev( static_cast<size_t>( R ) * fv * 4 ) );
		float* beta2 = static_cast<float*>( dev( static_cast<size_t>( R ) * fv * 4 ) );
		{
			auto bytes = [&]( size_t n, int lo, int span ) {
				std::vector<unsigned char> v( n );
				for ( auto& e : v ) e = static_cast<unsigned char>( lo + static_cast<int>( ( rnd() + 1.0f ) * 0.5f * span ) % span );
				return v;
			};
			auto v = bytes( static_cast<size_t>( ch ) * hid / 2, 0, 256 );
			up( qkv_codes, v.data(), v.size() );
			v = bytes( static_cast<size_t>( ch ) * hid / 16, 0x20, 0x20 );
			up( qkv_scales, v.data(), v.size() );
			v = bytes( static_cast<size_t>( nz ) * hid / 2, 0, 256 );
			up( z_codes, v.data(), v.size() );
			v = bytes( static_cast<size_t>( nz ) * hid / 16, 0x20, 0x20 );
			up( z_scales, v.data(), v.size() );
		}
		const pod::LinearWeight wqkv = pod::LinearWeight::make_nvfp4( pod::make_tensor_2d( qkv_codes, pod::DType::UINT8, ch, hid / 2 ),
			pod::make_tensor_2d( qkv_scales, pod::DType::UINT8, ch, hid / 16 ), 0.03f );
		const pod::LinearWeight wz = pod::LinearWeight::make_nvfp4( pod::make_tensor_2d( z_codes, pod::DType::UINT8, nz, hid / 2 ),
			pod::make_tensor_2d( z_scales, pod::DType::UINT8, nz, hid / 16 ), 0.02f );
		int* snap_on = static_cast<int*>( dev( 4 ) );
		int* counters = static_cast<int*>( dev( ( fv + fk ) * 4 ) );
		const size_t jrow = GDN::rows_journal_row_bytes( fk, fv, d );
		unsigned char* journal = static_cast<unsigned char*>( dev( R * jrow ) );
		float* replayed = static_cast<float*>( dev( S * st_floats * 4 ) );
		pod::BatchRows* d_rows = static_cast<pod::BatchRows*>( dev( sizeof( pod::BatchRows ) ) );
		const int one = 1;
		up( snap_on, &one, 4 );
		{
			auto v = halves( static_cast<size_t>( fv ) * hid, 0.05f );
			up( wa, v.data(), v.size() * 2 );
			v = halves( static_cast<size_t>( fv ) * hid, 0.05f );
			up( wb, v.data(), v.size() * 2 );
			v = halves( fv, 1.0f );
			up( a_log, v.data(), fv * 2 );
			v = halves( fv, 2.0f );
			up( dt, v.data(), fv * 2 );
			v = halves( static_cast<size_t>( ch ) * 4, 0.6f );
			up( conv_w, v.data(), v.size() * 2 );
			auto f = floats( S * st_floats, 0.05f );
			up( state[0], f.data(), f.size() * 4 );
			up( state[1], f.data(), f.size() * 4 );
			up( state[2], f.data(), f.size() * 4 );
			f = floats( S * hist_floats, 1.0f );
			for ( auto& e : f ) e = half_to_float( float_to_half( e ) );
			up( hist[0], f.data(), f.size() * 4 );
			up( hist[1], f.data(), f.size() * 4 );
			up( hist[2], f.data(), f.size() * 4 );
		}

		struct Case { int rows; int slots[16]; };
		const Case cases[] = {
			{ 1, { 1 } },
			{ 8, { 0, 0, 0, 0, 0, 0, 0, 0 } },
			{ 5, { 2, 2, 2, 2, 2 } },
			{ 3, { 0, 1, 2 } },
			{ 16, { 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0 } },
			{ 12, { 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0 } },
			{ 2, { 0, 0 } },
		};
		int nc = 0;
		for ( const Case& cs : cases ) {
			const int rows = cs.rows, snap_rows = MIN( rows, R );
			pod::BatchRows br;
			br.count = rows;
			for ( int m = 0; m < rows; ++m ) br.slot[m] = cs.slots[m];
			up( d_rows, &br, sizeof( br ) );
			auto v = halves( static_cast<size_t>( rows ) * hid, 1.0f );
			up( x, v.data(), v.size() * 2 );
			v = halves( static_cast<size_t>( rows ) * ch, 1.5f );
			up( qkv_raw, v.data(), v.size() * 2 );
			up( qkv_work, v.data(), v.size() * 2 );
			v = halves( static_cast<size_t>( rows ) * fv * d, 2.0f );
			up( zb, v.data(), v.size() * 2 );

			pod::TensorView tx = pod::make_tensor_2d( x, pod::DType::FP16, rows, hid );
			pod::TensorView twa = pod::make_tensor_2d( wa, pod::DType::FP16, fv, hid );
			pod::TensorView twb = pod::make_tensor_2d( wb, pod::DType::FP16, fv, hid );
			pod::TensorView tal = pod::make_tensor_1d( a_log, pod::DType::FP16, fv );
			pod::TensorView tdt = pod::make_tensor_1d( dt, pod::DType::FP16, fv );
			pod::TensorView tqkv_raw = pod::make_tensor_2d( qkv_raw, pod::DType::FP16, rows, ch );
			pod::TensorView tqkv = pod::make_tensor_2d( qkv_work, pod::DType::FP16, rows, ch );
			pod::TensorView tcw = pod::make_tensor_2d( conv_w, pod::DType::FP16, ch, 4 );
			pod::TensorView tz = pod::make_tensor_2d( zb, pod::DType::FP16, rows, fv * d );
			pod::TensorView tg = pod::make_tensor_2d( gate, pod::DType::FP32, rows, fv );
			pod::TensorView tb = pod::make_tensor_2d( beta, pod::DType::FP32, rows, fv );
			pod::TensorView to0 = pod::make_tensor_2d( out[0], pod::DType::FP16, rows, fv * d );
			pod::TensorView to1 = pod::make_tensor_2d( out[1], pod::DType::FP16, rows, fv * d );
			pod::TensorView to2 = pod::make_tensor_2d( out[2], pod::DType::FP16, rows, fv * d );
			const auto state_before = down( state[2], S * st_floats * 4 );

			GDN::project_gates( tx, twa, twb, tal, tdt, tg, tb, fv, hid, stream, rows );
			GDN::causal_conv1d_silu_rows( tqkv, hist[0], tcw, ch, rows, d_rows, hist_floats, csnap[0], hist_floats, snap_rows, snap_on, stream );
			GDN::l2_norm_heads( tqkv, fk, d, stream, false, rows, ch );
			GDN::recurrent_step_rows( state[0], tqkv, tg, tb, to0, fk, fv, d, rows, d_rows, st_floats, snap[0], st_floats, snap_rows, snap_on, stream );
			GDN::gated_rmsnorm( to0, tz, d_norm_w, fv, d, stream, true, rows );

			GDN::rows_fused( tx, twa, twb, tal, tdt, tqkv_raw, hist[1], tcw, state[1], tz, d_norm_w, to1, fk, fv, d, hid, rows, d_rows, hist_floats, st_floats,
				csnap[1], hist_floats, snap[1], st_floats, snap_rows, snap_on, counters, nullptr, 0, nullptr, nullptr, stream );
			GDN::rows_fused( tx, twa, twb, tal, tdt, tqkv_raw, hist[2], tcw, state[2], tz, d_norm_w, to2, fk, fv, d, hid, rows, d_rows, hist_floats, st_floats,
				csnap[2], hist_floats, snap[2], st_floats, snap_rows, snap_on, counters, journal, jrow, &tg, &tb, stream );
			CUDA_CHECK( cudaStreamSynchronize( stream ) );

			struct Cmp { const char* name; const void* a; const void* b; size_t bytes; };
			const Cmp cmps[] = {
				{ "output", out[0], out[1], static_cast<size_t>( rows ) * fv * d * 2 },
				{ "state", state[0], state[1], S * st_floats * 4 },
				{ "conv history", hist[0], hist[1], S * hist_floats * 4 },
				{ "state snapshots", snap[0], snap[1], snap_rows * st_floats * 4 },
				{ "conv snapshots", csnap[0], csnap[1], snap_rows * hist_floats * 4 },
			};
			for ( const Cmp& c : cmps ) {
				const auto ha = down( c.a, c.bytes ), hb = down( c.b, c.bytes );
				size_t diff = 0;
				for ( size_t i = 0; i < c.bytes; ++i ) diff += ha[i] != hb[i];
				std::printf( "    [rows_fused %d rows] %-16s %s (%zu of %zu bytes differ)\n", rows, c.name, diff == 0 ? "identical" : "DIFFERS", diff, c.bytes );
				ENGINE_ASSERT( diff == 0, "GDN::rows_fused differs from the five kernels" );
			}
			// Journal mode: the same outputs, conv history and conv snapshots, the states untouched, and each slot's run replayed from the journal
			// equal to the five kernels' snapshot after its last row
			{
				const Cmp jc[] = {
					{ "journal output", out[0], out[2], static_cast<size_t>( rows ) * fv * d * 2 },
					{ "journal conv hist", hist[0], hist[2], S * hist_floats * 4 },
					{ "journal conv snap", csnap[0], csnap[2], snap_rows * hist_floats * 4 },
				};
				for ( const Cmp& c : jc ) {
					const auto ha = down( c.a, c.bytes ), hb = down( c.b, c.bytes );
					size_t diff = 0;
					for ( size_t i = 0; i < c.bytes; ++i ) diff += ha[i] != hb[i];
					std::printf( "    [rows_fused %d rows] %-16s %s (%zu of %zu bytes differ)\n", rows, c.name, diff == 0 ? "identical" : "DIFFERS", diff, c.bytes );
					ENGINE_ASSERT( diff == 0, "GDN::rows_fused journal mode differs from the five kernels" );
				}
				ENGINE_ASSERT( down( state[2], S * st_floats * 4 ) == state_before, "GDN::rows_fused journal mode wrote the state" );
				size_t diff = 0;
				int st = 0;
				for ( int e = 0; e < rows; ++e ) {
					if ( e > 0 && cs.slots[e] != cs.slots[e - 1] ) st = e;
					CUDA_CHECK( cudaMemcpy( replayed, state[2], S * st_floats * 4, cudaMemcpyDeviceToDevice ) );
					GDN::rows_replay( replayed, st_floats, 0, 1, cs.slots[e], journal, 0, jrow, st, e - st + 1, fk, fv, stream );
					CUDA_CHECK( cudaStreamSynchronize( stream ) );
					const auto ha = down( snap[0] + e * st_floats, st_floats * 4 ), hb = down( replayed + cs.slots[e] * st_floats, st_floats * 4 );
					for ( size_t i = 0; i < ha.size(); ++i ) diff += ha[i] != hb[i];
				}
				std::printf( "    [rows_fused %d rows] %-16s %s (%zu bytes differ over %d replays)\n", rows, "journal replay", diff == 0 ? "identical" : "DIFFERS", diff, rows );
				ENGINE_ASSERT( diff == 0, "GDN::rows_replay differs from the snapshots" );
				CUDA_CHECK( cudaMemcpy( state[2], state[0], S * st_floats * 4, cudaMemcpyDeviceToDevice ) );
			}
			// in_proj_nvfp4: the qkv and z projections and the gates of one launch equal to two LinearNVFP4 launches and project_gates
			{
				pod::TensorView pq[2] = { pod::make_tensor_2d( proj_out[0], pod::DType::FP16, rows, ch ), pod::make_tensor_2d( proj_out[1], pod::DType::FP16, rows, ch ) };
				pod::TensorView pz[2] = { pod::make_tensor_2d( proj_out[2], pod::DType::FP16, rows, nz ), pod::make_tensor_2d( proj_out[3], pod::DType::FP16, rows, nz ) };
				pod::TensorView tg2 = pod::make_tensor_2d( gate2, pod::DType::FP32, rows, fv );
				pod::TensorView tb2 = pod::make_tensor_2d( beta2, pod::DType::FP32, rows, fv );
				engine::modules::Linear::forward( tx, wqkv, pq[0], stream );
				engine::modules::Linear::forward( tx, wz, pz[0], stream );
				const bool fused = GDN::in_proj_nvfp4( tx, wqkv, pq[1], wz, pz[1], twa, twb, tal, tdt, tg2, tb2, fv, hid, rows, stream );
#if defined(USE_ROCM)
				// ROCm keeps the separate launches (the skinny NVFP4 kernels are CUDA only)
				if ( !fused ) std::printf( "    [in_proj %d rows] in_proj_nvfp4 declined (ROCm: the separate launches)\n", rows );
#else
				ENGINE_ASSERT( fused, "GDN::in_proj_nvfp4 declined" );
#endif
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				const Cmp pc[] = {
					{ "in_proj qkv", proj_out[0], proj_out[1], static_cast<size_t>( rows ) * ch * 2 },
					{ "in_proj z", proj_out[2], proj_out[3], static_cast<size_t>( rows ) * nz * 2 },
					{ "in_proj gate", gate, gate2, static_cast<size_t>( rows ) * fv * 4 },
					{ "in_proj beta", beta, beta2, static_cast<size_t>( rows ) * fv * 4 },
				};
				for ( const Cmp& c : pc ) {
					if ( !fused ) break;
					const auto ha = down( c.a, c.bytes ), hb = down( c.b, c.bytes );
					size_t diff = 0, nonzero = 0;
					for ( size_t i = 0; i < c.bytes; ++i ) {
						diff += ha[i] != hb[i];
						nonzero += ha[i] != 0;
					}
					std::printf( "    [in_proj %d rows] %-16s %s (%zu of %zu bytes differ)\n", rows, c.name, diff == 0 ? "identical" : "DIFFERS", diff, c.bytes );
					ENGINE_ASSERT( diff == 0 && nonzero > c.bytes / 4, "GDN::in_proj_nvfp4 differs from the separate launches" );
				}
			}
			const auto hc = down( counters, ( fv + fk ) * 4 );
			for ( size_t i = 0; i < hc.size(); ++i ) ENGINE_ASSERT( hc[i] == 0, "GDN::rows_fused left a counter set" );
			++nc;
		}
		std::printf( "    -> GDN rows_fused %d/%d row patterns bit-identical.\n", nc, nc );
	}

	// GDN::kda_rows_fused (GLM's KDA layer at TP=4: 16 heads) against the separate kernels (conv, l2 norms, recurrence): the conv history and
	// snapshots bit for bit, the outputs and states within FP32 rounding (the key sums run in another order); then bit for bit against itself:
	// row by row launches, journal mode and its replay against the snapshots
	if ( engine::modules::GDN::kda_rows_fused_supported( d ) ) {
		using engine::modules::GDN;
		const int H = 16, ch = H * d, C3 = 3 * ch, S = 3, R = GDN::kRowsFusedMax;
		const size_t st_floats = static_cast<size_t>( H ) * d * d, hist_floats = static_cast<size_t>( C3 ) * 3;
		uint32_t seed = 777u;
		auto rnd = [&]() {
			seed = seed * 1664525u + 1013904223u;
			return static_cast<float>( seed >> 8 ) / 8388608.0f - 1.0f;
		};
		auto dev = [&]( size_t bytes ) {
			void* q = engine::core::arena_alloc( arena, bytes );
			CUDA_CHECK( cudaMemset( q, 0, bytes ) );
			return q;
		};
		auto up = [&]( void* dst, const void* src, size_t bytes ) { CUDA_CHECK( cudaMemcpy( dst, src, bytes, cudaMemcpyHostToDevice ) ); };
		auto cp = [&]( void* dst, const void* src, size_t bytes ) { CUDA_CHECK( cudaMemcpy( dst, src, bytes, cudaMemcpyDeviceToDevice ) ); };
		auto down = [&]( const void* src, size_t bytes ) {
			std::vector<unsigned char> v( bytes );
			CUDA_CHECK( cudaMemcpy( v.data(), src, bytes, cudaMemcpyDeviceToHost ) );
			return v;
		};
		auto halves = [&]( size_t n, float amp ) {
			std::vector<half> v( n );
			for ( auto& e : v ) e = float_to_half( amp * rnd() );
			return v;
		};
		half* qkv_raw = static_cast<half*>( dev( static_cast<size_t>( R ) * C3 * 2 ) );
		half* qkv_work = static_cast<half*>( dev( static_cast<size_t>( R ) * C3 * 2 ) );
		half* conv_w = static_cast<half*>( dev( static_cast<size_t>( C3 ) * 4 * 2 ) );
		float* gd = static_cast<float*>( dev( static_cast<size_t>( R ) * ch * 4 ) );
		float* bt = static_cast<float*>( dev( static_cast<size_t>( R ) * H * 4 ) );
		half* zb = static_cast<half*>( dev( static_cast<size_t>( R ) * ch * 2 ) );
		half* onw = static_cast<half*>( dev( d * 2 ) );
		half* out[4];
		float *state[4], *hist[4], *snap[4], *csnap[4];
		for ( int k = 0; k < 4; ++k ) {
			out[k] = static_cast<half*>( dev( static_cast<size_t>( R ) * ch * 2 ) );
			state[k] = static_cast<float*>( dev( S * st_floats * 4 ) );
			hist[k] = static_cast<float*>( dev( S * hist_floats * 4 ) );
			snap[k] = static_cast<float*>( dev( R * st_floats * 4 ) );
			csnap[k] = static_cast<float*>( dev( R * hist_floats * 4 ) );
		}
		float* replayed = static_cast<float*>( dev( S * st_floats * 4 ) );
		const size_t jrow = GDN::kda_journal_row_bytes( H );
		unsigned char* journal = static_cast<unsigned char*>( dev( R * jrow ) );
		int* snap_on = static_cast<int*>( dev( 4 ) );
		pod::BatchRows* d_rows = static_cast<pod::BatchRows*>( dev( sizeof( pod::BatchRows ) ) );
		pod::BatchRows* d_row1 = static_cast<pod::BatchRows*>( dev( sizeof( pod::BatchRows ) ) );
		const int one = 1;
		up( snap_on, &one, 4 );
		{
			auto v = halves( static_cast<size_t>( C3 ) * 4, 0.6f );
			up( conv_w, v.data(), v.size() * 2 );
			v = halves( d, 0.1f );
			for ( auto& e : v ) e = float_to_half( 1.0f + half_to_float( e ) );
			up( onw, v.data(), v.size() * 2 );
			std::vector<float> f( S * st_floats );
			for ( auto& e : f ) e = 0.1f * rnd();
			up( state[1], f.data(), f.size() * 4 );
			f.assign( S * hist_floats, 0.0f );
			for ( auto& e : f ) e = half_to_float( float_to_half( rnd() ) );
			up( hist[1], f.data(), f.size() * 4 );
		}
		struct Case { int rows; int slots[16]; };
		const Case cases[] = {
			{ 1, { 1 } },
			{ 8, { 0, 0, 0, 0, 0, 0, 0, 0 } },
			{ 5, { 2, 2, 2, 2, 2 } },
			{ 3, { 0, 1, 2 } },
			{ 16, { 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0 } },
			{ 2, { 0, 0 } },
		};
		auto same = [&]( const char* what, int rows, const void* a, const void* b, size_t bytes ) {
			const auto ha = down( a, bytes ), hb = down( b, bytes );
			size_t diff = 0;
			for ( size_t i = 0; i < bytes; ++i ) diff += ha[i] != hb[i];
			std::printf( "    [kda_rows_fused %2d rows] %-22s %s (%zu of %zu bytes differ)\n", rows, what, diff == 0 ? "identical" : "DIFFERS", diff, bytes );
			ENGINE_ASSERT( diff == 0, "GDN::kda_rows_fused: bits differ" );
		};
		auto close = [&]( const char* what, int rows, const void* a, const void* b, size_t n, bool f32 ) {
			const auto ha = down( a, n * ( f32 ? 4 : 2 ) ), hb = down( b, n * ( f32 ? 4 : 2 ) );
			double dot = 0, na = 0, nb = 0, maxd = 0;
			for ( size_t i = 0; i < n; ++i ) {
				const double x = f32 ? reinterpret_cast<const float*>( ha.data() )[i] : half_to_float( reinterpret_cast<const half*>( ha.data() )[i] );
				const double y = f32 ? reinterpret_cast<const float*>( hb.data() )[i] : half_to_float( reinterpret_cast<const half*>( hb.data() )[i] );
				dot += x * y; na += x * x; nb += y * y; maxd = std::max( maxd, std::fabs( x - y ) );
			}
			const double cs = dot / std::sqrt( na * nb + 1e-30 );
			std::printf( "    [kda_rows_fused %2d rows] %-22s cos %.9f, max |diff| %.3g\n", rows, what, cs, maxd );
			ENGINE_ASSERT( cs > 0.999999 && maxd < ( f32 ? 1e-4 : 4e-3 ), "GDN::kda_rows_fused: too far from the separate kernels" );
		};
		int nc = 0;
		for ( const Case& cs : cases ) {
			const int rows = cs.rows, snap_rows = MIN( rows, R );
			pod::BatchRows br;
			br.count = rows;
			for ( int m = 0; m < rows; ++m ) br.slot[m] = cs.slots[m];
			up( d_rows, &br, sizeof( br ) );
			auto v = halves( static_cast<size_t>( rows ) * C3, 1.5f );
			up( qkv_raw, v.data(), v.size() * 2 );
			up( qkv_work, v.data(), v.size() * 2 );
			v = halves( static_cast<size_t>( rows ) * ch, 2.0f );
			up( zb, v.data(), v.size() * 2 );
			{
				std::vector<float> g( static_cast<size_t>( rows ) * ch ), b( static_cast<size_t>( rows ) * H );
				for ( auto& e : g ) e = -5.0f / ( 1.0f + std::exp( -2.0f * rnd() ) );
				for ( auto& e : b ) e = 0.5f + 0.45f * rnd();
				up( gd, g.data(), g.size() * 4 );
				up( bt, b.data(), b.size() * 4 );
			}
			for ( int k : { 0, 2, 3 } ) {
				cp( state[k], state[1], S * st_floats * 4 );
				cp( hist[k], hist[1], S * hist_floats * 4 );
			}
			const auto state_before = down( state[1], S * st_floats * 4 );
			cp( replayed, state[1], S * st_floats * 4 );
			pod::TensorView tqr = pod::make_tensor_2d( qkv_raw, pod::DType::FP16, rows, C3 );
			pod::TensorView tqw = pod::make_tensor_2d( qkv_work, pod::DType::FP16, rows, C3 );
			pod::TensorView tcw = pod::make_tensor_2d( conv_w, pod::DType::FP16, C3, 4 );
			pod::TensorView tg = pod::make_tensor_2d( gd, pod::DType::FP32, rows, ch );
			pod::TensorView tb = pod::make_tensor_2d( bt, pod::DType::FP32, rows, H );
			pod::TensorView tz = pod::make_tensor_2d( zb, pod::DType::FP16, rows, ch );
			pod::TensorView ton = pod::make_tensor_1d( onw, pod::DType::FP16, d );
			pod::TensorView to[4];
			for ( int k = 0; k < 4; ++k ) to[k] = pod::make_tensor_2d( out[k], pod::DType::FP16, rows, ch );

			// the separate kernels; the fused launch (snapshots); the fused launch (journal)
			GDN::causal_conv1d_silu_rows( tqw, hist[0], tcw, C3, rows, d_rows, hist_floats, csnap[0], hist_floats, snap_rows, snap_on, stream );
			GDN::l2_norm_heads( tqw, H, d, stream, true, rows, C3 );
			GDN::recurrent_step_kda_rows( state[0], tqw, tg, tb, tz, ton, to[0], H, d, 1e-5f, rows, d_rows, st_floats, snap[0], st_floats, snap_rows, snap_on, stream );
			GDN::kda_rows_fused( tqr, hist[1], tcw, hist_floats, csnap[1], hist_floats, state[1], st_floats, snap[1], st_floats, snap_rows, snap_on, tg, tb, tz, ton, to[1],
				H, d, 1e-5f, rows, d_rows, nullptr, 0, stream );
			GDN::kda_rows_fused( tqr, hist[2], tcw, hist_floats, csnap[2], hist_floats, state[2], st_floats, nullptr, st_floats, snap_rows, snap_on, tg, tb, tz, ton, to[2],
				H, d, 1e-5f, rows, d_rows, journal, jrow, stream );
			// row by row (each row a launch of its own, as plain decode steps)
			for ( int m = 0; m < rows; ++m ) {
				pod::BatchRows b1;
				b1.count = 1;
				b1.slot[0] = cs.slots[m];
				up( d_row1, &b1, sizeof( b1 ) );
				pod::TensorView q1 = pod::make_tensor_2d( qkv_raw + static_cast<size_t>( m ) * C3, pod::DType::FP16, 1, C3 );
				pod::TensorView g1 = pod::make_tensor_2d( gd + static_cast<size_t>( m ) * ch, pod::DType::FP32, 1, ch );
				pod::TensorView b1v = pod::make_tensor_2d( bt + static_cast<size_t>( m ) * H, pod::DType::FP32, 1, H );
				pod::TensorView z1 = pod::make_tensor_2d( zb + static_cast<size_t>( m ) * ch, pod::DType::FP16, 1, ch );
				pod::TensorView o1 = pod::make_tensor_2d( out[3] + static_cast<size_t>( m ) * ch, pod::DType::FP16, 1, ch );
				GDN::kda_rows_fused( q1, hist[3], tcw, hist_floats, nullptr, hist_floats, state[3], st_floats, nullptr, st_floats, 0, snap_on, g1, b1v, z1, ton, o1,
					H, d, 1e-5f, 1, d_row1, nullptr, 0, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
			}
			CUDA_CHECK( cudaStreamSynchronize( stream ) );

			same( "conv history", rows, hist[0], hist[1], S * hist_floats * 4 );
			same( "conv snapshots", rows, csnap[0], csnap[1], snap_rows * hist_floats * 4 );
			close( "output", rows, out[0], out[1], static_cast<size_t>( rows ) * ch, false );
			close( "state", rows, state[0], state[1], S * st_floats, true );
			close( "state snapshots", rows, snap[0], snap[1], snap_rows * st_floats, true );
			same( "row by row: output", rows, out[3], out[1], static_cast<size_t>( rows ) * ch * 2 );
			same( "row by row: state", rows, state[3], state[1], S * st_floats * 4 );
			same( "row by row: conv hist", rows, hist[3], hist[1], S * hist_floats * 4 );
			same( "journal: output", rows, out[2], out[1], static_cast<size_t>( rows ) * ch * 2 );
			same( "journal: conv history", rows, hist[2], hist[1], S * hist_floats * 4 );
			same( "journal: conv snaps", rows, csnap[2], csnap[1], snap_rows * hist_floats * 4 );
			ENGINE_ASSERT( down( state[2], S * st_floats * 4 ) == state_before, "GDN::kda_rows_fused journal mode wrote the state" );
			size_t diff = 0;
			int st = 0;
			for ( int e = 0; e < rows; ++e ) {
				if ( e > 0 && cs.slots[e] != cs.slots[e - 1] ) st = e;
				CUDA_CHECK( cudaMemcpy( replayed, state[2], S * st_floats * 4, cudaMemcpyDeviceToDevice ) );
				GDN::kda_rows_replay( replayed, st_floats, 0, 1, cs.slots[e], journal, 0, jrow, st, e - st + 1, H, stream );
				CUDA_CHECK( cudaStreamSynchronize( stream ) );
				const auto ha = down( snap[1] + e * st_floats, st_floats * 4 ), hb = down( replayed + cs.slots[e] * st_floats, st_floats * 4 );
				for ( size_t i = 0; i < ha.size(); ++i ) diff += ha[i] != hb[i];
			}
			std::printf( "    [kda_rows_fused %2d rows] %-22s %s (%zu bytes differ over %d replays)\n", rows, "journal replay", diff == 0 ? "identical" : "DIFFERS", diff, rows );
			ENGINE_ASSERT( diff == 0, "GDN::kda_rows_replay differs from the snapshots" );
			++nc;
		}
		std::printf( "    -> KDA rows_fused %d/%d row patterns pass.\n", nc, nc );
	}

	CUDA_CHECK( cudaStreamDestroy( stream ) );
	engine::core::arena_destroy( arena );
	CUDA_CHECK( cudaDeviceReset() );

	std::printf( "[+] ALL GDN PARITY TESTS PASSED.\n" );
	return 0;
}
