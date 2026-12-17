// Qwen4Exp (Flash-Next) kernels for the Vulkan backend (GPU targets only; the CPU backend has plain C++ in src/backend/cpu): gated residual over
// fp32 streams, the n-gram embedding layer (PLE), the QSA indexer, DSA selection, the sparse-list attention, the softmax top-k router and the
// MoE gather / combine. Same arithmetic as src/backend/cuda/modules/{gated_residual,ple,qsa,dsa,attention,moe}.cu; slow but simple: one
// thread per output where the reduction is short, one group per row / stream where it is long (shared-memory trees, no wave ops).

#include "kv_codec.slang"

static const int QSA_DIM = 128;
static const int QSA_HEADS = 4;
static const int QSA_POOL = 4;
static const int QSA_RING = 1024;
static const int PLE_RING = 16;
static const int SEL_POOLS = 512;

groupshared float s_red[256];

// Sum over the first n (power of two) threads of the group; every thread gets the total
float gsum(int t, int n, float v) {
	s_red[t] = v;
	GroupMemoryBarrierWithGroupSync();
	for (int s = n >> 1; s > 0; s >>= 1) {
		if (t < s) s_red[t] += s_red[t + s];
		GroupMemoryBarrierWithGroupSync();
	}
	let r = s_red[0];
	GroupMemoryBarrierWithGroupSync();
	return r;
}

float sigm(float v) { return 1.0f / (1.0f + exp(-v)); }

// ---------------------------------------------------------------- gated residual

struct GrInitParams { half* in_; float* x; int hidden; int hc; };

[shader("compute")]
[numthreads(256, 1, 1)]
void gr_init(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrInitParams p) {
	let d = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	if (d >= p.hidden) return;
	let v = float(p.in_[int64_t(r) * p.hidden + d]);
	for (int s = 0; s < p.hc; ++s) p.x[(int64_t(r) * p.hc + s) * p.hidden + d] = v;
}

struct GrNormParams { float* x; half* w; float* normed; float* prev_post; half* prev_y; half* hi; half* lo; int hidden; int hc; float eps; int has_prev; int has_hi; int has_lo; };

// One group per (row, stream): optional folded deferred apply, then x * rsqrt(mean(x^2) + eps) * (1 + w)
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_norm(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrNormParams p) {
	let t = int(tid.x);
	let r = int(gid.x);
	let s = int(gid.y);
	let base = (int64_t(r) * p.hc + s) * p.hidden;
	let post = p.has_prev != 0 ? p.prev_post[int64_t(r) * p.hc + s] : 0.0f;
	float sq = 0.0f;
	for (int d = t; d < p.hidden; d += 256) {
		float v = p.x[base + d];
		if (p.has_prev != 0) {
			v += post * float(p.prev_y[int64_t(r) * p.hidden + d]);
			p.x[base + d] = v;
		}
		sq += v * v;
	}
	let inv = rsqrt(gsum(t, 256, sq) / p.hidden + p.eps);
	for (int d = t; d < p.hidden; d += 256) {
		let nv = p.x[base + d] * inv * (1.0f + float(p.w[int64_t(s) * p.hidden + d]));
		p.normed[base + d] = nv;
		if (p.has_hi != 0) {
			let hv = half(nv);
			p.hi[base + d] = hv;
			if (p.has_lo != 0) p.lo[base + d] = half(nv - float(hv));   // the rounding error as a second half only when the caller asks for it (gr_hilo)
		}
	}
}

struct GrGateParams { float* normed; half* down; half* inject; float* t_out; float* post; int flat; int rank; int hc; int has_inject; };

// Group (j, row): t[r][j] = silu(normed . down[j] / hc) for j < rank, post[r][j - rank] = 2 sigmoid(normed . inject / hc)
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_gate(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrGateParams p) {
	let t = int(tid.x);
	let j = int(gid.x);
	let r = int(gid.y);
	half* w = j < p.rank ? p.down + int64_t(j) * p.flat : p.inject + int64_t(j - p.rank) * p.flat;
	float* nr = p.normed + int64_t(r) * p.flat;
	float acc = 0.0f;
	for (int k = t; k < p.flat; k += 256) acc = fma(nr[k], float(w[k]), acc);
	let z = gsum(t, 256, acc) / p.hc;
	if (t == 0) {
		if (j < p.rank) p.t_out[int64_t(r) * p.rank + j] = z / (1.0f + exp(-z));
		else p.post[int64_t(r) * p.hc + (j - p.rank)] = 2.0f * sigm(z);
	}
}

struct GrGateSkParams { float* normed; half* down; half* inject; float* partials; int flat; int rank; int outputs; int rows; };

// 3 to 16 rows (verify blocks): the gate's weight rows read once for every row of the call, split along K as CUDA's gr_gate_splitk_kernel.
// Group b owns the K slice [128 b, 128 b + 128) of every output: the rows' activations of the slice in shared memory, 16 threads to an output
// (8 consecutive k each, one 16-byte load), 16 outputs a pass, the 16 threads' per-row sums added in shared memory; partials[b][row][output]
// holds the slice's sum, which gr_gate_reduce adds over the slices in order
groupshared float s_gx[16][128];
groupshared float s_gp[16][16][17];   // [output of the pass][row][thread of the output]
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_gate_sk(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrGateSkParams p) {
	let t = int(tid.x);
	let b = int(gid.x);
	let k0 = b * 128;
	for (int i = t; i < p.rows * 128; i += 256) s_gx[i >> 7][i & 127] = p.normed[int64_t(i >> 7) * p.flat + k0 + (i & 127)];
	GroupMemoryBarrierWithGroupSync();
	let g = t >> 4;
	let l = t & 15;
	// this thread's 8 k positions of every row, in registers for all the outputs
	float xv[16][8];
	[ForceUnroll]
	for (int r = 0; r < 16; ++r) {
		[ForceUnroll]
		for (int i = 0; i < 8; ++i) xv[r][i] = r < p.rows ? s_gx[r][8 * l + i] : 0.0f;
	}
	for (int jb = 0; jb < p.outputs; jb += 16) {
		let j = jb + g;
		float acc[16];
		[ForceUnroll]
		for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
		if (j < p.outputs) {
			half* w = j < p.rank ? p.down + int64_t(j) * p.flat : p.inject + int64_t(j - p.rank) * p.flat;
			let q = loadAligned<16>((uint4*)(w + k0 + 8 * l));
			float wf[8];
			[ForceUnroll]
			for (int i = 0; i < 4; ++i) {
				let h2 = bit_cast<half2>(q[i]);
				wf[2 * i] = float(h2.x);
				wf[2 * i + 1] = float(h2.y);
			}
			[ForceUnroll]
			for (int r = 0; r < 16; ++r) {
				float a = 0.0f;
				[ForceUnroll]
				for (int i = 0; i < 8; ++i) a = fma(xv[r][i], wf[i], a);
				acc[r] = a;
			}
		}
		[ForceUnroll]
		for (int r = 0; r < 16; ++r) s_gp[g][r][l] = acc[r];
		GroupMemoryBarrierWithGroupSync();
		if (l < p.rows && j < p.outputs) {
			float sum = 0.0f;
			[ForceUnroll]
			for (int q = 0; q < 16; ++q) sum += s_gp[g][l][q];
			p.partials[(int64_t(b) * 16 + l) * p.outputs + j] = sum;
		}
		GroupMemoryBarrierWithGroupSync();
	}
}

struct GrGateReduceParams { float* partials; float* t_out; float* post; int rank; int hc; int outputs; int rows; int slices; };

// t / post from gr_gate_sk's partials: a thread per (row, output), the slices added in order
[shader("compute")]
[numthreads(128, 1, 1)]
void gr_gate_reduce(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrGateReduceParams p) {
	let idx = int(gid.x) * 128 + int(tid.x);
	if (idx >= p.rows * p.outputs) return;
	let r = idx / p.outputs;
	let j = idx % p.outputs;
	float sum = 0.0f;
	for (int b = 0; b < p.slices; ++b) sum += p.partials[(int64_t(b) * 16 + r) * p.outputs + j];
	let z = sum / p.hc;
	if (j < p.rank) p.t_out[int64_t(r) * p.rank + j] = z / (1.0f + exp(-z));
	else p.post[int64_t(r) * p.hc + (j - p.rank)] = 2.0f * sigm(z);
}

struct GrUpMixParams { float* normed; half* up; float* t_in; half* mixed; int hidden; int hc; int rank; int rows; };

// A warp per d: mixed[r][d] = mean_s( sigmoid( up[s * hidden + d] . t[r] ) * normed[r][s][d] ) for every row. The warp holds d's hc rows of up
// (rank values each, as 16-byte runs: rank a multiple of 8, at most 512; hc at most 4) and runs the rows by, each dot product summed across it
[shader("compute")]
[numthreads(128, 1, 1)]
void gr_up_mix(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrUpMixParams p) {
	let lane = int(tid.x) & 31;
	let d = int(gid.x) * 4 + (int(tid.x) >> 5);
	if (d >= p.hidden) return;   // the whole warp leaves together
	let nvec = p.rank / 8;
	uint4 w[4][2];
	[ForceUnroll]
	for (int s = 0; s < 4; ++s) {
		[ForceUnroll]
		for (int j = 0; j < 2; ++j) {
			let v = lane + 32 * j;
			w[s][j] = (s < p.hc && v < nvec) ? loadAligned<16>((uint4*)(p.up + (int64_t(s) * p.hidden + d) * p.rank + v * 8)) : uint4(0u, 0u, 0u, 0u);
		}
	}
	for (int r = 0; r < p.rows; ++r) {
		float* tr = p.t_in + int64_t(r) * p.rank;
		float tv[2][8];
		[ForceUnroll]
		for (int j = 0; j < 2; ++j) {
			let v = lane + 32 * j;
			[ForceUnroll]
			for (int i = 0; i < 8; ++i) tv[j][i] = v < nvec ? tr[v * 8 + i] : 0.0f;
		}
		float outv = 0.0f;
		[ForceUnroll]
		for (int s = 0; s < 4; ++s) {
			if (s < p.hc) {
				float acc = 0.0f;
				[ForceUnroll]
				for (int j = 0; j < 2; ++j) {
					let q = uint4(w[s][j].x, w[s][j].y, w[s][j].z, w[s][j].w);
					[ForceUnroll]
					for (int i = 0; i < 4; ++i) {
						let h2 = bit_cast<half2>(q[i]);
						acc = fma(tv[j][2 * i], float(h2.x), acc);
						acc = fma(tv[j][2 * i + 1], float(h2.y), acc);
					}
				}
				outv += sigm(WaveActiveSum(acc)) * p.normed[(int64_t(r) * p.hc + s) * p.hidden + d];
			}
		}
		if (lane == 0) p.mixed[int64_t(r) * p.hidden + d] = half(outv / p.hc);
	}
}

struct GrApplyParams { float* x; float* post; half* y; int hidden; int hc; };

[shader("compute")]
[numthreads(256, 1, 1)]
void gr_apply(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrApplyParams p) {
	let d = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	let s = int(gid.z);
	if (d >= p.hidden) return;
	p.x[(int64_t(r) * p.hc + s) * p.hidden + d] += p.post[int64_t(r) * p.hc + s] * float(p.y[int64_t(r) * p.hidden + d]);
}

struct GrSigGatedParams { half* y; half* sh; half* x; half* w; int hidden; };

// Group per row: g = sigmoid(x . w), y += g * s
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_sigmoid_gated(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrSigGatedParams p) {
	let t = int(tid.x);
	let r = int(gid.x);
	float acc = 0.0f;
	for (int i = t; i < p.hidden; i += 256) acc = fma(float(p.x[int64_t(r) * p.hidden + i]), float(p.w[i]), acc);
	let g = sigm(gsum(t, 256, acc));
	for (int i = t; i < p.hidden; i += 256) {
		let o = int64_t(r) * p.hidden + i;
		p.y[o] = half(float(p.y[o]) + g * float(p.sh[o]));
	}
}

struct GrStackNormParams { float* x; half* w; half* out_; int width; int groups; float eps; };

// Group per (row, group): one RMS norm over `width` values, a row's whole hc x hidden stack (one group) or one of its streams (hc groups)
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_stack_norm(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrStackNormParams p) {
	let t = int(tid.x);
	let g = int(gid.y);
	let base = (int64_t(gid.x) * p.groups + g) * p.width;
	let wb = int64_t(g) * p.width;
	float sq = 0.0f;
	for (int d = t; d < p.width; d += 256) sq += p.x[base + d] * p.x[base + d];
	let inv = rsqrt(gsum(t, 256, sq) / p.width + p.eps);
	for (int d = t; d < p.width; d += 256) p.out_[base + d] = half(p.x[base + d] * inv * (1.0f + float(p.w[wb + d])));
}

struct GrBroadcastParams { half* h; half* e; float* streams; int hidden; int hc; };

[shader("compute")]
[numthreads(256, 1, 1)]
void gr_add_broadcast(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrBroadcastParams p) {
	let d = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	let s = int(gid.z);
	if (d >= p.hidden) return;
	let o = (int64_t(r) * p.hc + s) * p.hidden + d;
	p.streams[o] = float(p.h[o]) + float(p.e[int64_t(r) * p.hidden + d]);
}

struct GrGemmParams { half* a; half* w; float* out_; int m; int n; int k; int accumulate; };

// out[m][n] (+)= a[m][k] . w[n][k], fp32 accumulation. Thread (n, m)
[shader("compute")]
[numthreads(64, 1, 1)]
void gr_gemm_f32(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrGemmParams p) {
	let c = int(gid.x) * 64 + int(tid.x);
	let r = int(gid.y);
	if (c >= p.n) return;
	half* ar = p.a + int64_t(r) * p.k;
	half* wr = p.w + int64_t(c) * p.k;
	float acc = 0.0f;
	for (int i = 0; i < p.k; ++i) acc = fma(float(ar[i]), float(wr[i]), acc);
	let o = int64_t(r) * p.n + c;
	p.out_[o] = p.accumulate != 0 ? p.out_[o] + acc : acc;
}

struct GrSplitSumParams { float* out_; float* parts; int64_t n; int splits; int accumulate; };

// out (+)= the sum of splits slabs of n values in order (FP32): gemm_f32's split-K partials, its accumulate over a product written apart
[shader("compute")]
[numthreads(256, 1, 1)]
void gr_split_sum(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrSplitSumParams p) {
	let i = (int64_t(gid.y) * 65535 + int64_t(gid.x)) * 256 + int64_t(tid.x);
	if (i >= p.n) return;
	float acc = p.accumulate != 0 ? p.out_[i] : 0.0f;
	for (int s = 0; s < p.splits; ++s) acc += p.parts[int64_t(s) * p.n + i];
	p.out_[i] = acc;
}

struct GrGateActParams { float* z; half* t_hi; half* t_lo; float* post; int ld; int rank; int hc; int has_inject; int has_lo; };

[shader("compute")]
[numthreads(128, 1, 1)]
void gr_gate_act(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrGateActParams p) {
	let r = int(gid.x);
	for (int j = int(tid.x); j < p.rank + (p.has_inject != 0 ? p.hc : 0); j += 128) {
		let v = p.z[int64_t(r) * p.ld + j] / p.hc;
		if (j < p.rank) {
			let tv = v / (1.0f + exp(-v));
			let hv = half(tv);
			p.t_hi[int64_t(r) * p.rank + j] = hv;
			if (p.has_lo != 0) p.t_lo[int64_t(r) * p.rank + j] = half(tv - float(hv));
		}
		else p.post[int64_t(r) * p.hc + (j - p.rank)] = 2.0f * sigm(v);
	}
}

struct GrUpEpilogueParams { float* u; float* normed; half* mixed; int hidden; int hc; };

[shader("compute")]
[numthreads(256, 1, 1)]
void gr_up_epilogue(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform GrUpEpilogueParams p) {
	let d = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	if (d >= p.hidden) return;
	float outv = 0.0f;
	for (int s = 0; s < p.hc; ++s)
		outv += sigm(p.u[int64_t(r) * p.hc * p.hidden + int64_t(s) * p.hidden + d]) * p.normed[(int64_t(r) * p.hc + s) * p.hidden + d];
	p.mixed[int64_t(r) * p.hidden + d] = half(outv / p.hc);
}

// ---------------------------------------------------------------- PLE

struct PleGateParams { half* key; half* value; float* streams; half* wk; half* wq; half* wc; float* gated; half* normed; int hidden; int hc; float eps; float gate_scale; };

// Group per (row, stream)
[shader("compute")]
[numthreads(256, 1, 1)]
void ple_gate(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform PleGateParams p) {
	let t = int(tid.x);
	let r = int(gid.x);
	let s = int(gid.y);
	let base = (int64_t(r) * p.hc + s) * p.hidden;
	half* k = p.key + base;
	float* x = p.streams + base;
	half* v = p.value + int64_t(r) * p.hidden;
	half* wks = p.wk + int64_t(s) * p.hidden;
	half* wqs = p.wq + int64_t(s) * p.hidden;
	half* wcs = p.wc + int64_t(s) * p.hidden;
	float sk = 0.0f;
	float sq = 0.0f;
	float sv = 0.0f;
	for (int d = t; d < p.hidden; d += 256) {
		let kv = float(k[d]);
		let vv = float(v[d]);
		sk += kv * kv;
		sq += x[d] * x[d];
		sv += vv * vv;
	}
	sk = gsum(t, 256, sk);
	sq = gsum(t, 256, sq);
	sv = gsum(t, 256, sv);
	let ik = rsqrt(sk / p.hidden + p.eps);
	let iq = rsqrt(sq / p.hidden + p.eps);
	float dot = 0.0f;
	for (int d = t; d < p.hidden; d += 256) dot += (float(k[d]) * ik * (1.0f + float(wks[d]))) * (x[d] * iq * (1.0f + float(wqs[d])));
	dot = gsum(t, 256, dot);
	let g = dot * p.gate_scale;
	let sign = g > 0.0f ? 1.0f : (g < 0.0f ? -1.0f : 0.0f);
	let sg = sigm(sign * sqrt(max(abs(g), 1e-6f)));
	let ig = rsqrt(sg * sg * sv / p.hidden + p.eps);
	for (int d = t; d < p.hidden; d += 256) {
		let gv = sg * float(v[d]);
		p.gated[base + d] = gv;
		p.normed[base + d] = half(gv * ig * (1.0f + float(wcs[d])));
	}
}

struct PleConvParams { half* normed; half* conv_w; half* ring; int* slots; int* pos; float* gated; float* streams; int channels; int dilation; };

[shader("compute")]
[numthreads(256, 1, 1)]
void ple_conv(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform PleConvParams p) {
	let c = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	if (c >= p.channels) return;
	let slot = p.slots[r];
	let pos = p.pos[r];
	float acc = 0.0f;
	for (int j = 0; j < 4; ++j) {
		let k = (3 - j) * p.dilation;
		let sp = pos - k;
		float xv = 0.0f;
		if (sp >= 0) {
			let rr = r - k;
			if (k == 0 || (rr >= 0 && p.slots[rr] == slot && p.pos[rr] == sp))
				xv = float(p.normed[int64_t(k == 0 ? r : rr) * p.channels + c]);
			else
				xv = float(p.ring[(int64_t(slot) * PLE_RING + (sp % PLE_RING)) * p.channels + c]);
		}
		acc = fma(float(p.conv_w[int64_t(c) * 4 + j]), xv, acc);
	}
	let o = int64_t(r) * p.channels + c;
	p.streams[o] += p.gated[o] + acc / (1.0f + exp(-acc));
}

struct PleRingParams { half* normed; half* ring; int* slots; int* pos; int channels; int rows; };

groupshared int s_ple_later;

// Group per (channel tile, row); a row whose ring entry a later row of the same slot also takes writes nothing, so the entry holds its last
// position whatever order the groups run in
[shader("compute")]
[numthreads(256, 1, 1)]
void ple_ring(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform PleRingParams p) {
	let t = int(tid.x);
	let c = int(gid.x) * 256 + t;
	let r = int(gid.y);
	let slot = p.slots[r];
	let e = p.pos[r] % PLE_RING;
	if (t == 0) s_ple_later = 0;
	GroupMemoryBarrierWithGroupSync();
	for (int q = r + 1 + t; q < p.rows; q += 256) {
		if (p.slots[q] == slot && p.pos[q] % PLE_RING == e) s_ple_later = 1;
	}
	GroupMemoryBarrierWithGroupSync();
	if (s_ple_later != 0 || c >= p.channels) return;
	p.ring[(int64_t(p.slots[r]) * PLE_RING + (p.pos[r] % PLE_RING)) * p.channels + c] = p.normed[int64_t(r) * p.channels + c];
}

// ---------------------------------------------------------------- QSA

groupshared float s_x[QSA_DIM];

// Rotate-half rope of element d of the group's 128-vector held in s_x (the first rot_dim dims)
float rope_elem(int d, int pos, int rot_dim, float theta) {
	let x = s_x[d];
	if (d >= rot_dim) return x;
	let half_rot = rot_dim / 2;
	let i = d % half_rot;
	let ang = float(pos) * pow(theta, -(2.0f * float(i) / float(rot_dim)));
	let c = cos(ang);
	let sn = sin(ang);
	return d < half_rot ? x * c - s_x[d + half_rot] * sn : x * c + s_x[d - half_rot] * sn;
}

struct QsaPrepParams { half* qk; half* qw; half* q_out; half* ring; int* slots; int* pos; int layer; int64_t ring_slot_stride; int rot_dim; float theta; float eps; };

// Group per (row, head); head QSA_HEADS is the raw key, stored as is
[shader("compute")]
[numthreads(128, 1, 1)]
void qsa_prep(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform QsaPrepParams p) {
	let d = int(tid.x);
	let r = int(gid.x);
	let h = int(gid.y);
	half* src = p.qk + int64_t(r) * ((QSA_HEADS + 1) * QSA_DIM) + h * QSA_DIM;
	let pos = p.pos[r];
	if (h == QSA_HEADS) {
		p.ring[int64_t(p.slots[r]) * p.ring_slot_stride + (int64_t(p.layer) * QSA_RING + (pos % QSA_RING)) * QSA_DIM + d] = src[d];
		return;
	}
	let x = float(src[d]);
	let ms = gsum(d, 128, x * x) / QSA_DIM;
	// rounded to the key dtype before the rope
	s_x[d] = float(half(x * rsqrt(ms + p.eps) * (1.0f + float(p.qw[d]))));
	GroupMemoryBarrierWithGroupSync();
	p.q_out[(int64_t(r) * QSA_HEADS + h) * QSA_DIM + d] = half(rope_elem(d, pos, p.rot_dim, p.theta));
}

struct QsaPoolParams { half* ring; half* pool_plane; half* kw; int* slots; int* pos; int layer; int64_t ring_slot_stride; int64_t pool_slot_stride; int max_pools; int rot_dim; float theta; float eps; };

[shader("compute")]
[numthreads(128, 1, 1)]
void qsa_pool_update(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform QsaPoolParams p) {
	let d = int(tid.x);
	let r = int(gid.x);
	let pos = p.pos[r];
	if ((pos % QSA_POOL) != QSA_POOL - 1) return;   // uniform per group: the barriers below are not reached by any thread of it
	let slot = p.slots[r];
	let pool = pos / QSA_POOL;
	half* rk = p.ring + int64_t(slot) * p.ring_slot_stride + int64_t(p.layer) * QSA_RING * QSA_DIM;
	float acc = 0.0f;
	for (int j = 0; j < QSA_POOL; ++j) acc += float(rk[int64_t((pool * QSA_POOL + j) % QSA_RING) * QSA_DIM + d]);
	// mean in fp32, rounded to the key dtype before the norm
	let mean = float(half(acc / QSA_POOL));
	let ms = gsum(d, 128, mean * mean) / QSA_DIM;
	s_x[d] = float(half(mean * rsqrt(ms + p.eps) * (1.0f + float(p.kw[d]))));
	GroupMemoryBarrierWithGroupSync();
	p.pool_plane[int64_t(slot) * p.pool_slot_stride + (int64_t(p.layer) * p.max_pools + pool) * QSA_DIM + d] = half(rope_elem(d, pool * QSA_POOL, p.rot_dim, p.theta));
}

struct QsaScoreParams { half* q; half* pool_plane; half* scores; int* slots; int* pos; int score_stride; int layer; int max_pools; int64_t pool_slot_stride; float scale; };

groupshared float s_q4[QSA_HEADS * QSA_DIM];

// Group (64 pools, row): a thread scores one pool against the row's HEADS queries
[shader("compute")]
[numthreads(64, 1, 1)]
void qsa_score(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform QsaScoreParams p) {
	let t = int(tid.x);
	let r = int(gid.y);
	let bound = (p.pos[r] + 1) / QSA_POOL;
	if (bound <= SEL_POOLS) return;
	for (int i = t; i < QSA_HEADS * QSA_DIM; i += 64) s_q4[i] = float(p.q[int64_t(r) * QSA_HEADS * QSA_DIM + i]);
	GroupMemoryBarrierWithGroupSync();
	let pl = int(gid.x) * 64 + t;
	if (pl >= bound) return;
	half* key = p.pool_plane + int64_t(p.slots[r]) * p.pool_slot_stride + (int64_t(p.layer) * p.max_pools + pl) * QSA_DIM;
	float total = 0.0f;
	for (int h = 0; h < QSA_HEADS; ++h) {
		float s = 0.0f;
		for (int d = 0; d < QSA_DIM; ++d) s = fma(s_q4[h * QSA_DIM + d], float(key[d]), s);
		total += max(s, 0.0f);
	}
	p.scores[int64_t(r) * p.score_stride + pl] = half(total * p.scale);
}

struct QsaScoreRowsParams { half* q; half* pool_plane; half* scores; int* slots; int* pos; int score_stride; int layer; int max_pools; int rows; int pad0; int64_t pool_slot_stride; float scale; };

// Several rows (verify blocks, prefill chunks): group (64 pools, 4 rows), a thread scores one pool for the group's rows, reading the pool's key
// once for the rows of each slot among them (CUDA's multi-row scorer reads each key tile once per slot too). Every row's (head, dim) sums run
// in qsa_score's order, so the scores are the same bits
groupshared float s_q16[4][QSA_HEADS * QSA_DIM];
[shader("compute")]
[numthreads(64, 1, 1)]
void qsa_score_rows(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform QsaScoreRowsParams p) {
	let t = int(tid.x);
	let r0 = int(gid.y) * 4;
	let nr = min(4, p.rows - r0);
	for (int i = t; i < nr * QSA_HEADS * QSA_DIM; i += 64) {
		let rr = i / (QSA_HEADS * QSA_DIM);
		let e = i % (QSA_HEADS * QSA_DIM);
		s_q16[rr][e] = float(p.q[int64_t(r0 + rr) * QSA_HEADS * QSA_DIM + e]);
	}
	GroupMemoryBarrierWithGroupSync();
	let pl = int(gid.x) * 64 + t;
	int done = 0;
	for (int pass = 0; pass < nr; ++pass) {
		int lead = -1;
		for (int i = 0; i < nr; ++i) if (lead < 0 && ((done >> i) & 1) == 0) lead = i;
		if (lead < 0) break;
		let slot = p.slots[r0 + lead];
		int mask = 0;
		bool any = false;
		for (int i = 0; i < nr; ++i) {
			if (((done >> i) & 1) == 0 && p.slots[r0 + i] == slot) {
				mask |= 1 << i;
				let bound = (p.pos[r0 + i] + 1) / QSA_POOL;
				any = any || (bound > SEL_POOLS && pl < bound);
			}
		}
		done |= mask;
		if (!any) continue;
		half* key = p.pool_plane + int64_t(slot) * p.pool_slot_stride + (int64_t(p.layer) * p.max_pools + pl) * QSA_DIM;
		float sc[4][QSA_HEADS];
		[ForceUnroll]
		for (int i = 0; i < 4; ++i) {
			[ForceUnroll]
			for (int h = 0; h < QSA_HEADS; ++h) sc[i][h] = 0.0f;
		}
		for (int d = 0; d < QSA_DIM; ++d) {
			let kv = float(key[d]);
			[ForceUnroll]
			for (int i = 0; i < 4; ++i) {
				if (((mask >> i) & 1) != 0) {
					[ForceUnroll]
					for (int h = 0; h < QSA_HEADS; ++h) sc[i][h] = fma(s_q16[i][h * QSA_DIM + d], kv, sc[i][h]);
				}
			}
		}
		[ForceUnroll]
		for (int i = 0; i < 4; ++i) {
			if (((mask >> i) & 1) == 0) continue;
			let bound = (p.pos[r0 + i] + 1) / QSA_POOL;
			if (bound <= SEL_POOLS || pl >= bound) continue;
			float total = 0.0f;
			[ForceUnroll]
			for (int h = 0; h < QSA_HEADS; ++h) total += max(sc[i][h], 0.0f);
			p.scores[int64_t(r0 + i) * p.score_stride + pl] = half(total * p.scale);
		}
	}
}

// ---------------------------------------------------------------- DSA selection

struct SelectParams { uint16_t* scores; int* idx; int* nkeys; int* pos; int score_stride; int kpad; };

groupshared int s_hist[256];
groupshared int s_sel[SEL_POOLS];
groupshared int s_misc[4];   // b1, above1, thr, need_eq
groupshared int s_wcnt[2][8];   // the compaction: per subgroup of a 256-pool pass, its strictly-better count | its tie count << 16

int score_key(uint16_t b) {
    let v = int(b);
    return (v & 0x8000) != 0 ? ((~v) & 0xFFFF) : (v | 0x8000);
}

// Group per row: the SEL_POOLS best pools by fp16 score (two 8-bit radix passes), ties at the threshold taken in pool order, expanded to
// token indices followed by the raw tail. Rows with at most SEL_POOLS pools are dense (nkeys = -1)
[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_select(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform SelectParams p) {
	let t = int(tid.x);
	let r = int(gid.x);
	let vis = p.pos[r] + 1;
	let bound = vis / QSA_POOL;
	if (bound <= SEL_POOLS) {
		if (t == 0) p.nkeys[r] = -1;
		return;
	}
	uint16_t* sc = p.scores + int64_t(r) * p.score_stride;
	s_hist[t] = 0;
	GroupMemoryBarrierWithGroupSync();
	for (int i = t; i < bound; i += 256) {
		int old;
		InterlockedAdd(s_hist[score_key(sc[i]) >> 8], 1, old);
	}
	GroupMemoryBarrierWithGroupSync();
	if (t == 0) {
		int cum = 0;
		int b = 255;
		for (; b > 0; --b) {
			if (cum + s_hist[b] >= SEL_POOLS) break;
			cum += s_hist[b];
		}
		s_misc[0] = b;
		s_misc[1] = cum;
	}
	GroupMemoryBarrierWithGroupSync();
	let b1 = s_misc[0];
	s_hist[t] = 0;
	GroupMemoryBarrierWithGroupSync();
	for (int i = t; i < bound; i += 256) {
		let key = score_key(sc[i]);
		if ((key >> 8) == b1) {
			int old;
			InterlockedAdd(s_hist[key & 255], 1, old);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	if (t == 0) {
		let rem = SEL_POOLS - s_misc[1];
		int cum = 0;
		int b = 255;
		for (; b > 0; --b) {
			if (cum + s_hist[b] >= rem) break;
			cum += s_hist[b];
		}
		s_misc[2] = (b1 << 8) | b;
		s_misc[3] = rem - cum;
	}
	GroupMemoryBarrierWithGroupSync();
	// compaction in pool order: strictly better pools into [0, total_gt), ties at the threshold into [total_gt, SEL_POOLS); every thread a pool of
	// each 256-pool pass, its place from its subgroup's prefix count and the earlier subgroups' counts (the running counts kept per thread)
	let thr = s_misc[2];
	let need_eq = s_misc[3];
	let total_gt = SEL_POOLS - need_eq;
	let lanes = int(WaveGetLaneCount());
	let wave = t / lanes;
	let nwaves = 256 / lanes;
	int carry_gt = 0;
	int carry_eq = 0;
	int pass = 0;
	for (int base = 0; base < bound; base += 256) {
		let i = base + t;
		let key = i < bound ? score_key(sc[i]) : 0;
		let gt = i < bound && key > thr;
		let eq = i < bound && key == thr;
		let pg = int(WavePrefixCountBits(gt));
		let pe = int(WavePrefixCountBits(eq));
		let cg = int(WaveActiveCountBits(gt));
		let ce = int(WaveActiveCountBits(eq));
		if (WaveIsFirstLane()) s_wcnt[pass][wave] = cg | (ce << 16);
		GroupMemoryBarrierWithGroupSync();
		int before = 0;
		int all = 0;
		for (int w = 0; w < nwaves; ++w) {
			let x = s_wcnt[pass][w];
			if (w < wave) before += x;
			all += x;
		}
		let pos_gt = carry_gt + (before & 0xFFFF) + pg;
		let pos_eq = carry_eq + (before >> 16) + pe;
		if (gt && pos_gt < total_gt) s_sel[pos_gt] = i;
		if (eq && pos_eq < need_eq) s_sel[total_gt + pos_eq] = i;
		carry_gt += all & 0xFFFF;
		carry_eq += all >> 16;
		pass ^= 1;
		if (carry_gt >= total_gt && carry_eq >= need_eq) break;   // every place filled (the same in every thread)
	}
	GroupMemoryBarrierWithGroupSync();
	int* o = p.idx + int64_t(r) * p.kpad;
	for (int i = t; i < SEL_POOLS * QSA_POOL; i += 256) o[i] = s_sel[i / QSA_POOL] * QSA_POOL + (i % QSA_POOL);
	let tail = vis % QSA_POOL;
	if (t < tail) o[SEL_POOLS * QSA_POOL + t] = vis - tail + t;
	if (t == 0) p.nkeys[r] = SEL_POOLS * QSA_POOL + tail;
}

// ---------------------------------------------------------------- DSA selection over many groups a row (select_wide)
// dsa_select's selection with a row's pools split into spans of WIDE_SPAN, a group a span: each group writes its span's histogram, the next pass
// sums them (so no atomics and nothing to clear: a pass reads only the groups that hold pools), then every group's strictly-better and tied
// counts, and a compaction that places a group's pools after those of the groups before it. Scratch per row (row_ints):
// [hist1 blocks x 256 | hist2 blocks x 256 | counts blocks x 2 | sel SEL_POOLS]

static const int WIDE_SPAN = 4096;

struct WideSelectParams { uint16_t* scores; int* scratch; int* idx; int* nkeys; int* pos; int score_stride; int kpad; int blocks; int row_ints; };

groupshared int s_hist2[256];

// the summed histogram of the row's groups at `off` (blocks x 256) into s_hist (thread t a bin)
void wide_sum(int* g, int off, int nb, int t) {
	int c = 0;
	for (int b = 0; b < nb; ++b) c += g[off + b * 256 + t];
	s_hist[t] = c;
	GroupMemoryBarrierWithGroupSync();
}

// thread 0: the bin where the running count from the top reaches need, and the count above it
void wide_scan(int need, out int bin, out int above) {
	int cum = 0;
	int b = 255;
	for (; b > 0; --b) {
		if (cum + s_hist[b] >= need) break;
		cum += s_hist[b];
	}
	bin = b;
	above = cum;
}

// the threshold key and the tie quota (s_misc[2], s_misc[3]) from both summed histograms; every group derives the same
void wide_threshold(int* g, int blocks, int nb, int t) {
	wide_sum(g, 0, nb, t);
	if (t == 0) {
		int b1, above1;
		wide_scan(SEL_POOLS, b1, above1);
		s_misc[0] = b1;
		s_misc[1] = above1;
	}
	GroupMemoryBarrierWithGroupSync();
	wide_sum(g, blocks * 256, nb, t);
	if (t == 0) {
		let rem = SEL_POOLS - s_misc[1];
		int b2, above2;
		wide_scan(rem, b2, above2);
		s_misc[2] = (s_misc[0] << 8) | b2;
		s_misc[3] = rem - above2;
	}
	GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_wide_hist1(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform WideSelectParams p) {
	let t = int(tid.x);
	let r = int(gid.y);
	let n = (p.pos[r] + 1) / QSA_POOL;
	let p0 = int(gid.x) * WIDE_SPAN;
	if (n <= SEL_POOLS || p0 >= n) return;
	uint16_t* sc = p.scores + int64_t(r) * p.score_stride;
	s_hist[t] = 0;
	GroupMemoryBarrierWithGroupSync();
	let p1 = min(n, p0 + WIDE_SPAN);
	for (int i = p0 + t; i < p1; i += 256) {
		int old;
		InterlockedAdd(s_hist[score_key(sc[i]) >> 8], 1, old);
	}
	GroupMemoryBarrierWithGroupSync();
	p.scratch[int64_t(r) * p.row_ints + int(gid.x) * 256 + t] = s_hist[t];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_wide_hist2(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform WideSelectParams p) {
	let t = int(tid.x);
	let r = int(gid.y);
	let n = (p.pos[r] + 1) / QSA_POOL;
	let p0 = int(gid.x) * WIDE_SPAN;
	if (n <= SEL_POOLS || p0 >= n) return;
	int* g = p.scratch + int64_t(r) * p.row_ints;
	let nb = (n + WIDE_SPAN - 1) / WIDE_SPAN;
	s_hist2[t] = 0;
	wide_sum(g, 0, nb, t);
	if (t == 0) {
		int b1, above1;
		wide_scan(SEL_POOLS, b1, above1);
		s_misc[0] = b1;
	}
	GroupMemoryBarrierWithGroupSync();
	let b1 = s_misc[0];
	uint16_t* sc = p.scores + int64_t(r) * p.score_stride;
	let p1 = min(n, p0 + WIDE_SPAN);
	for (int i = p0 + t; i < p1; i += 256) {
		let key = score_key(sc[i]);
		if ((key >> 8) == b1) {
			int old;
			InterlockedAdd(s_hist2[key & 255], 1, old);
		}
	}
	GroupMemoryBarrierWithGroupSync();
	g[p.blocks * 256 + int(gid.x) * 256 + t] = s_hist2[t];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_wide_count(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform WideSelectParams p) {
	let t = int(tid.x);
	let r = int(gid.y);
	let n = (p.pos[r] + 1) / QSA_POOL;
	let p0 = int(gid.x) * WIDE_SPAN;
	if (n <= SEL_POOLS || p0 >= n) return;
	int* g = p.scratch + int64_t(r) * p.row_ints;
	let nb = (n + WIDE_SPAN - 1) / WIDE_SPAN;
	wide_threshold(g, p.blocks, nb, t);
	let thr = s_misc[2];
	uint16_t* sc = p.scores + int64_t(r) * p.score_stride;
	let p1 = min(n, p0 + WIDE_SPAN);
	int gt = 0;
	int eq = 0;
	for (int i = p0 + t; i < p1; i += 256) {
		let key = score_key(sc[i]);
		gt += key > thr ? 1 : 0;
		eq += key == thr ? 1 : 0;
	}
	let lanes = int(WaveGetLaneCount());
	let both = WaveActiveSum(gt | (eq << 16));   // a span's counts fit 16 bits
	if (WaveIsFirstLane()) s_wcnt[0][t / lanes] = both;
	GroupMemoryBarrierWithGroupSync();
	if (t == 0) {
		int all = 0;
		for (int w = 0; w < 256 / lanes; ++w) all += s_wcnt[0][w];
		g[2 * p.blocks * 256 + 2 * int(gid.x)] = all & 0xFFFF;
		g[2 * p.blocks * 256 + 2 * int(gid.x) + 1] = all >> 16;
	}
}

[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_wide_compact(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform WideSelectParams p) {
	let t = int(tid.x);
	let r = int(gid.y);
	let n = (p.pos[r] + 1) / QSA_POOL;
	let p0 = int(gid.x) * WIDE_SPAN;
	if (n <= SEL_POOLS || p0 >= n) return;
	int* g = p.scratch + int64_t(r) * p.row_ints;
	let nb = (n + WIDE_SPAN - 1) / WIDE_SPAN;
	wide_threshold(g, p.blocks, nb, t);
	let thr = s_misc[2];
	let need_eq = s_misc[3];
	let total_gt = SEL_POOLS - need_eq;
	// the strictly-better and tied pools of the groups before this one
	int off_gt = 0;
	int off_eq = 0;
	for (int b = 0; b < int(gid.x); ++b) {
		off_gt += g[2 * p.blocks * 256 + 2 * b];
		off_eq += g[2 * p.blocks * 256 + 2 * b + 1];
	}
	if (off_gt >= total_gt && off_eq >= need_eq) return;   // the groups before fill every place
	int* sel = g + 2 * p.blocks * 256 + 2 * p.blocks;
	uint16_t* sc = p.scores + int64_t(r) * p.score_stride;
	let p1 = min(n, p0 + WIDE_SPAN);
	let lanes = int(WaveGetLaneCount());
	let wave = t / lanes;
	let nwaves = 256 / lanes;
	int carry_gt = off_gt;
	int carry_eq = off_eq;
	int pass = 0;
	for (int base = p0; base < p1; base += 256) {
		let i = base + t;
		int key = 0;
		if (i < p1) key = score_key(sc[i]);
		let gt = i < p1 && key > thr;
		let eq = i < p1 && key == thr;
		let pg = int(WavePrefixCountBits(gt));
		let pe = int(WavePrefixCountBits(eq));
		let cg = int(WaveActiveCountBits(gt));
		let ce = int(WaveActiveCountBits(eq));
		if (WaveIsFirstLane()) s_wcnt[pass][wave] = cg | (ce << 16);
		GroupMemoryBarrierWithGroupSync();
		int before = 0;
		int all = 0;
		for (int w = 0; w < nwaves; ++w) {
			let x = s_wcnt[pass][w];
			if (w < wave) before += x;
			all += x;
		}
		let pos_gt = carry_gt + (before & 0xFFFF) + pg;
		let pos_eq = carry_eq + (before >> 16) + pe;
		if (gt) sel[pos_gt] = i;
		if (eq && pos_eq < need_eq) sel[total_gt + pos_eq] = i;
		carry_gt += all & 0xFFFF;
		carry_eq += all >> 16;
		pass ^= 1;
		if (carry_gt >= total_gt && carry_eq >= need_eq) break;   // every place filled (the same in every thread)
	}
}

// a group a row: the selected pools expanded to token indices followed by the raw tail, as dsa_select
[shader("compute")]
[numthreads(256, 1, 1)]
void dsa_wide_expand(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform WideSelectParams p) {
	let t = int(tid.x);
	let r = int(gid.x);
	let vis = p.pos[r] + 1;
	if (vis / QSA_POOL <= SEL_POOLS) {
		if (t == 0) p.nkeys[r] = -1;
		return;
	}
	int* sel = p.scratch + int64_t(r) * p.row_ints + 2 * p.blocks * 256 + 2 * p.blocks;
	int* o = p.idx + int64_t(r) * p.kpad;
	for (int i = t; i < SEL_POOLS * QSA_POOL; i += 256) o[i] = sel[i / QSA_POOL] * QSA_POOL + (i % QSA_POOL);
	let tail = vis % QSA_POOL;
	if (t < tail) o[SEL_POOLS * QSA_POOL + t] = vis - tail + t;
	if (t == 0) p.nkeys[r] = SEL_POOLS * QSA_POOL + tail;
}

// ---------------------------------------------------------------- sparse-list attention

struct SparseAttnParams {
	half* q; half* k; half* v; half* gate; half* out_;
	int* slots; int* pos; int* idx; int* nkeys;
	int64_t slot_stride;
	int layer_idx; int num_q_heads; int num_kv_heads; int head_dim; int max_seq; int idx_stride; int has_gate;
	float scale;
	uint8_t* ks; uint8_t* vs; int kq; int vq;   // quantized K / V (kv_codec.slang; 0 = FP16, Q4 values are not supported)
};

groupshared float s_aq[256];
groupshared float s_as[256];

// Group (head, row): row r attends to the nkeys[r] listed positions of its slot, or densely to 0..pos when nkeys[r] < 0. Online softmax over tiles of 256 keys
[shader("compute")]
[numthreads(256, 1, 1)]
void sparse_attn(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform SparseAttnParams p) {
	let t = int(tid.x);
	let head = int(gid.x);
	let m = int(gid.y);
	let per_kv = max(p.num_q_heads / p.num_kv_heads, 1);
	let kv_head = head / per_kv;
	let nk = p.nkeys[m];
	let total = nk >= 0 ? nk : min(p.pos[m] + 1, p.max_seq);
	let row_elems = p.num_kv_heads * p.head_dim;
	let base = int64_t(p.slots[m]) * p.slot_stride + int64_t(p.layer_idx) * p.max_seq * row_elems + kv_head * p.head_dim;
	let qo = (int64_t(m) * p.num_q_heads + head) * p.head_dim;
	let active = t < p.head_dim;
	s_aq[t] = active ? float(p.q[qo + t]) : 0.0f;
	GroupMemoryBarrierWithGroupSync();
	float m_run = -1e30f;
	float l_run = 0.0f;
	float o = 0.0f;
	for (int t0 = 0; t0 < total; t0 += 256) {
		let n = min(256, total - t0);
		float score = -1e30f;
		if (t < n) {
			let tok = nk >= 0 ? p.idx[int64_t(m) * p.idx_stride + t0 + t] : t0 + t;
			let kp = base + int64_t(tok) * row_elems;
			float dot = 0.0f;
			for (int d = 0; d < p.head_dim; ++d) dot = fma(s_aq[d], p.kq == 0 ? float(p.k[kp + d]) : kv_load((uint8_t*)p.k, p.ks, p.kq, kp + d), dot);
			score = dot * p.scale;
		}
		s_red[t] = score;
		GroupMemoryBarrierWithGroupSync();
		for (int s = 128; s > 0; s >>= 1) {
			if (t < s) s_red[t] = max(s_red[t], s_red[t + s]);
			GroupMemoryBarrierWithGroupSync();
		}
		let m_new = max(m_run, s_red[0]);
		GroupMemoryBarrierWithGroupSync();
		let pk = t < n ? exp(score - m_new) : 0.0f;
		s_as[t] = pk;
		s_red[t] = pk;
		GroupMemoryBarrierWithGroupSync();
		for (int s = 128; s > 0; s >>= 1) {
			if (t < s) s_red[t] += s_red[t + s];
			GroupMemoryBarrierWithGroupSync();
		}
		let alpha = exp(m_run - m_new);
		l_run = l_run * alpha + s_red[0];
		m_run = m_new;
		o *= alpha;
		if (active) {
			for (int kk = 0; kk < n; ++kk) {
				let tok = nk >= 0 ? p.idx[int64_t(m) * p.idx_stride + t0 + kk] : t0 + kk;
				o = fma(s_as[kk], p.vq == 0 ? float(p.v[base + int64_t(tok) * row_elems + t]) : kv_load((uint8_t*)p.v, p.vs, p.vq, base + int64_t(tok) * row_elems + t), o);
			}
		}
		GroupMemoryBarrierWithGroupSync();
	}
	if (active) {
		let val = l_run > 0.0f ? o / l_run : 0.0f;
		let g = p.has_gate != 0 ? sigm(float(p.gate[qo + t])) : 1.0f;
		p.out_[qo + t] = half(val * g);
	}
}

// ---------------------------------------------------------------- softmax top-k router, MoE gather / combine

// The Qwen family's routing (MoERouter::route_softmax_topk): router_sm_partials writes each 128-dim slice's logits (a thread per (expert,
// slice, row)), router_sm_select sums a row's slices in ascending order (a thread per expert), then picks the top_k a round at a time (the
// largest left, ties to the lowest index: a subgroup's, then the workgroup's) and takes the softmax over just those
struct RouterSmParams { half* x; half* w; float* partials; int* topk_idx; half* topk_w; int hidden; int experts; int top_k; int round_fp16; int slices; };

[shader("compute")]
[numthreads(64, 1, 1)]
void router_sm_partials(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform RouterSmParams p) {
	let e = int(gid.x) * 64 + int(tid.x);
	let ks = int(gid.y);
	let r = int(gid.z);
	if (e >= p.experts) return;
	half* xr = p.x + int64_t(r) * p.hidden + ks * 128;
	float acc = 0.0f;
	for (int j = 0; j < 128; ++j) acc = fma(float(xr[j]), float(p.w[int64_t(ks * 128 + j) * p.experts + e]), acc);
	p.partials[(int64_t(r) * p.slices + ks) * p.experts + e] = acc;
}

groupshared float s_rv[32];
groupshared int s_ri[32];
groupshared int s_pick[16];
groupshared float s_pval[16];

[shader("compute")]
[numthreads(512, 1, 1)]
void router_sm_select(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform RouterSmParams p) {
	let e = int(tid.x);
	let r = int(gid.x);
	float v = -3.0e38f;
	if (e < p.experts) {
		float acc = 0.0f;
		for (int ks = 0; ks < p.slices; ++ks) acc += p.partials[(int64_t(r) * p.slices + ks) * p.experts + e];
		v = p.round_fp16 != 0 ? float(half(acc)) : acc;
	}
	let warps = (p.experts + 31) / 32;
	for (int k = 0; k < p.top_k; ++k) {
		let wm = WaveActiveMax(v);
		let wi = WaveActiveMin(v == wm ? e : 0x7fffffff);
		if ((e & 31) == 0) {
			s_rv[e >> 5] = wm;
			s_ri[e >> 5] = wi;
		}
		GroupMemoryBarrierWithGroupSync();
		if (e == 0) {
			float best = s_rv[0];
			int bi = s_ri[0];
			for (int w = 1; w < warps; ++w) {
				if (s_rv[w] > best || (s_rv[w] == best && s_ri[w] < bi)) {
					best = s_rv[w];
					bi = s_ri[w];
				}
			}
			s_pick[k] = bi;
			s_pval[k] = best;
		}
		GroupMemoryBarrierWithGroupSync();
		if (e == s_pick[k]) v = -3.0e38f;
	}
	if (e == 0) {
		float sum = 0.0f;
		for (int i = 0; i < p.top_k; ++i) sum += exp(s_pval[i] - s_pval[0]);
		for (int i = 0; i < p.top_k; ++i) {
			p.topk_idx[int64_t(r) * p.top_k + i] = s_pick[i];
			p.topk_w[int64_t(r) * p.top_k + i] = half(exp(s_pval[i] - s_pval[0]) / sum);
		}
	}
}

// The expert tier's route counters (MoELayerWeights::heat): one workgroup counts a layer's routes in [min_expert, min_expert + num_local) in shared memory, then adds
// them to the counters (one workgroup per call: no atomics on the counters, the dispatches are ordered)
struct MoeHeatParams { int* routes; uint* heat; int n; int min_expert; int num_local; };
groupshared uint s_heat[512];

[shader("compute")]
[numthreads(256, 1, 1)]
void moe_heat(uint3 tid : SV_GroupThreadID, uniform MoeHeatParams p) {
	let t = int(tid.x);
	for (int e = t; e < 512; e += 256) s_heat[e] = 0u;
	GroupMemoryBarrierWithGroupSync();
	for (int i = t; i < p.n; i += 256) {
		let e = p.routes[i] - p.min_expert;
		if (e >= 0 && e < p.num_local) InterlockedAdd(s_heat[e], 1u);
	}
	GroupMemoryBarrierWithGroupSync();
	for (int e = t; e < p.num_local; e += 256) p.heat[e] += s_heat[e];
}

struct MoeCombineParams { half* route_out; half* topk_w; int* topk_idx; half* out_; int hidden; int top_k; int start_expert; int end_expert; };

// Thread (c, row): out = sum over the routes into [start, end) in route order, fp32, rounded to fp16 once
[shader("compute")]
[numthreads(256, 1, 1)]
void moe_combine_routes(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID, uniform MoeCombineParams p) {
	let c = int(gid.x) * 256 + int(tid.x);
	let r = int(gid.y);
	if (c >= p.hidden) return;
	float acc = 0.0f;
	for (int j = 0; j < p.top_k; ++j) {
		let e = p.topk_idx[int64_t(r) * p.top_k + j];
		if (e < p.start_expert || e >= p.end_expert) continue;
		acc += float(p.topk_w[int64_t(r) * p.top_k + j]) * float(p.route_out[(int64_t(r) * p.top_k + j) * p.hidden + c]);
	}
	p.out_[int64_t(r) * p.hidden + c] = half(acc);
}
