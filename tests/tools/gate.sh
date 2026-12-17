#!/bin/zsh
# Regression gate for refactors. Modes (GPU modes serialize: one job at a time, run under taskset -c 0-9):
#   quick           CUDA build + kernel resource fingerprint (cuobjdump -res-usage: seconds) + coherence. For moves/renames/config work.
#   fingerprint     save the resource fingerprint of the current build (tests/baselines/fingerprint.txt)
#   sass            order-independent SASS fingerprint (per-function hashes) + HMMA count of bench_decode and volta_server (~40 s per binary), vs tests/baselines/sass.txt (saved if absent)
#   static          no GPU: header hygiene greps (backend abstraction) and a full build
#   fast            tier 2 tests that need no checkpoint (synthetic inputs, goldens, host logic; most need a GPU)
#   models          tier 2 tests that load a checkpoint from $ENGINE_MODEL_ROOT (parity, coherence, prefix restore, sampling)
#   parity          fast + models
#   bench           GPU: bench_decode / bench_accept / bench_prefill for both models
#   kernels         GPU 0: bench_kernels projection sweep (every format, 1 to 512 rows); kernel_cliffs.py lists the cliffs and fails on cells > 5%
#                   slower than tests/baselines/kernels.csv (saved if absent; delete it to re-baseline after an intended change)
#   needle          GPU: 8K needle retrieval, greedy and speculative, all three models (Flash-Next also at 12K, past its QSA budget)
#   baseline <tag>  GPU: parity + bench + needle, bench numbers saved to results/baseline_<tag>.txt
#   compare <tag>   GPU: bench again and diff against results/baseline_<tag>.txt (flags > 1% regressions)
# Logs go to results/gate_<mode>_<timestamp>/ (gitignored).
set -u
ROOT=${0:A:h:h:h}
source $ROOT/tests/tools/models_env.sh $ROOT/tests   # checkpoints by role (tests/models.env, tests/local.env) and GATE_BUILD
cd $ROOT/$GATE_BUILD || exit 2
mode=${1:-static}
tag=${2:-}
stamp=$(date +%Y%m%d_%H%M%S)
out=$ROOT/results/gate_${mode}_$stamp
mkdir -p $out $ROOT/results
fails=0
run() { # name, command...
	local name=$1; shift
	if "$@" > $out/$name.log 2>&1; then echo "[ok]   $name"; else echo "[FAIL] $name (see $out/$name.log)"; fails=$((fails+1)); fi
}
gpu() { taskset -c 0-9 "$@"; }

static_checks() {
	local bad=0
	# Headers that the host-only translation units include must not name CUDA types once the backend layer exists
	for pat in cudaStream_t cuda_runtime.h; do
		local n=$(grep -rn "$pat" $ROOT/inc/engine/core $ROOT/inc/engine/runtime $ROOT/inc/engine/models 2>/dev/null | wc -l)
		echo "headers naming $pat (core, runtime, models): $n"
	done
	echo "direct <cuda_*> includes in host-only files: $(grep -rln '#include <cuda_\|#include <cublas' $ROOT/inc/engine/core $ROOT/inc/engine/runtime $ROOT/inc/engine/models $ROOT/inc/engine/loader $ROOT/inc/engine/server $ROOT/src/models/*.cpp $ROOT/src/runtime $ROOT/src/loader $ROOT/src/server $ROOT/src/core 2>/dev/null | wc -l)"
	echo "module/spec headers with <cuda_*> includes: $(grep -rln '#include <cuda_' $ROOT/inc/engine/modules $ROOT/inc/engine/spec 2>/dev/null | wc -l)"
	echo "kernel launches in models: $(grep -c '<<<' $ROOT/src/models/*.cpp 2>/dev/null | tr '\n' ' ')"
	ninja > $out/build.log 2>&1 || { echo "build FAILED"; bad=1; }
	# docs/CAPABILITIES.md is generated from tier_table.inc
	./test_backend_tiers $ROOT --markdown | diff -q - $ROOT/docs/CAPABILITIES.md > /dev/null || { echo "docs/CAPABILITIES.md is stale (build/test_backend_tiers . --markdown > docs/CAPABILITIES.md)"; bad=1; }
	# docs/CONFIG.md is generated from the option table
	./volta_server --print-config-docs | diff -q - $ROOT/docs/CONFIG.md > /dev/null || { echo "docs/CONFIG.md is stale (volta_server --print-config-docs > docs/CONFIG.md)"; bad=1; }
	# CPU configuration: configures without CUDA, builds, smoke test passes
	cmake -S $ROOT -B $ROOT/build_cpu -G Ninja -DENGINE_BACKEND=CPU > $out/cpu_cmake.log 2>&1 && ninja -C $ROOT/build_cpu test_cpu_smoke > $out/cpu_build.log 2>&1 && $ROOT/build_cpu/test_cpu_smoke > $out/cpu_smoke.log 2>&1 || { echo "CPU configuration FAILED (see $out/cpu_*.log)"; bad=1; }
	# CPU and Vulkan configurations: build the op-level tests and smoke tests used by `parity`
	ninja -C $ROOT/build_cpu slang_kernels > $out/cpu_slang.log 2>&1 && ninja -C $ROOT/build_cpu test_cpu_smoke test_ops_linear test_ops_moe test_ops_attention test_ops_flash test_ops_vision > $out/cpu_ops_build.log 2>&1 || { echo "CPU op tests build FAILED"; bad=1; }
	cmake -S $ROOT -B $ROOT/build_vk -G Ninja -DENGINE_BACKEND=VULKAN > $out/vk_cmake.log 2>&1 && ninja -C $ROOT/build_vk slang_kernels > $out/vk_slang.log 2>&1 && ninja -C $ROOT/build_vk test_vulkan_smoke test_vulkan_ref test_vulkan_comm test_vulkan_attention test_ops_linear test_ops_attention test_ops_moe test_ops_flash test_ops_vision test_vulkan_forward > $out/vk_build.log 2>&1 || { echo "Vulkan configuration FAILED (see $out/vk_*.log)"; bad=1; }
	# Slang-generated SPIR-V must validate
	for f in slang/*.spv(N); do spirv-val $f > $out/$f:t.log 2>&1 || { echo "spirv-val FAILED: $f"; bad=1; }; done
	for f in $ROOT/build_vk/slang/*.spv(N); do spirv-val $f > $out/vk_$f:t.log 2>&1 || { echo "spirv-val FAILED: $f"; bad=1; }; done
	return $bad
}

# The decode routers' picks at 1-8 rows against tests/baselines/router_hashes.txt (saved if absent): bench_router's hash of every row's experts and
# weight bits with router_fused on and off, random and tie-heavy inputs, the softmax router at Flash-Next's and Qwen4-35B-A3B's shapes and GLM's
# sigmoid router (the one-launch routers sum the logits in another order than the two-kernel paths, so the two may differ at a near-exact tie)
router_hashes() {
	local m t f b=$ROOT/tests/baselines/router_hashes.txt
	for m in FN=1 Q4=1 GLM=1; do for t in RND=1 TIES=1; do for f in 1 0; do
		env $m $t CHECK=8 ENGINE_DEBUG_ROUTER_FUSED=$f taskset -c 0-9 ./bench_router 1 2 3 4 5 6 7 8 > $out/router_one.txt || return 1
		sed "s/^/$m $t fused=$f /" $out/router_one.txt
	done; done; done > $out/router_hashes.txt
	[ -f $b ] || { command cp -f $out/router_hashes.txt $b; echo "saved $b"; return 0; }
	diff $b $out/router_hashes.txt
}

# Tests that need no checkpoint (synthetic inputs, goldens, host-only logic); some need a GPU
tier2_fast() {
	for t in test_trellis test_trellis_order test_trellis_decode test_gemv_int8 test_gemm test_mhc test_attention test_attention_prefill test_dsa test_dsv4_indexer test_dsv4_fp8 test_fp8_moe test_fp4_moe test_dsv4_engram test_loop_detect test_kv_pages test_kv_shard test_gdn \
		test_norm test_steer test_steer_probe test_router_steer test_router_keep test_rope test_kv_quant test_all_reduce test_hcx test_prefill_linear test_sampling test_sparse_attn test_slang_cpu test_slang_kernels \
		test_dflash2_blocks; do
		run $t gpu ./$t
	done
	run router_hashes router_hashes
	run gemv_exact_rows sh -c "ENGINE_EXACT_ROWS=all taskset -c 0-9 ./test_gemv_int8"
	run all_reduce_2ranks sh -c "AR_RANKS=2 taskset -c 0-9 ./test_all_reduce"
	run jinja_chat_templates ./test_jinja
	run image_preprocess ./test_image
	run video_preprocess ./test_video
	run output_parser ./test_output_parser
	run tui_view ./test_tui_view
	run backend_tiers ./test_backend_tiers $ROOT
	run mma_frag ./test_mma_frag
	run ref_linear_host ./test_ref_linear
	run ref_linear_gpu gpu ./test_ref_linear --gpu
	run ref_attention_host ./test_ref_attention
	run ref_attention_gpu gpu ./test_ref_attention --gpu
	run vulkan_kernels gpu ./test_vulkan_kernels
	run vulkan_smoke gpu $ROOT/build_vk/test_vulkan_smoke
	run vulkan_ref gpu $ROOT/build_vk/test_vulkan_ref
	run vulkan_comm gpu $ROOT/build_vk/test_vulkan_comm
	run vulkan_attention gpu $ROOT/build_vk/test_vulkan_attention
	# Cross-backend op-level goldens: dump with the CUDA kernels, check in the CUDA build and in the CPU build
	for t in test_ops_linear test_ops_moe test_ops_attention test_ops_flash test_ops_vision; do
		run ${t}_dump gpu ./$t --dump $out/golden
		run ${t}_check_cuda gpu ./$t --check $out/golden
		run ${t}_check_cpu $ROOT/build_cpu/$t --check $out/golden
	done
	# The softmax router form of the MoE (Flash-Next), same golden directory (names carry _sm)
	run test_ops_moe_sm_dump gpu ./test_ops_moe --dump $out/golden --softmax
	run test_ops_moe_sm_check_cpu $ROOT/build_cpu/test_ops_moe --check $out/golden --softmax
	# Vulkan: Linear (trellis, plain), attention, MLA latent, mHC, DSA and the GDN / KDA forms through the module API
	run test_ops_linear_check_vulkan gpu $ROOT/build_vk/test_ops_linear --check $out/golden
	run test_ops_attention_check_vulkan gpu $ROOT/build_vk/test_ops_attention --check $out/golden
	# Vulkan: the Flash-Next modules (gated residual, PLE, QSA, selection, sparse attention, router) and the softmax-routed MoE
	run test_ops_flash_check_vulkan gpu $ROOT/build_vk/test_ops_flash --check $out/golden
	run test_ops_vision_check_vulkan gpu $ROOT/build_vk/test_ops_vision --check $out/golden
	run test_ops_moe_sm_check_vulkan gpu $ROOT/build_vk/test_ops_moe --check $out/golden --softmax
}

# Tests that load a checkpoint from $ENGINE_MODEL_ROOT (tokenizer files, weights): the model-backed set
tier2_models() {
	local DSV41=$(model_dir ENGINE_TEST_DSV41_DIR)
	for t in test_rows test_glm_rows test_prefill_equiv test_moe test_nvfp4_linear test_mla_latent test_spec_state; do
		run $t gpu ./$t
	done
	run test_dflash sh -c "taskset -c 0-9 ./test_dflash"
	run tokenizer ./test_tokenizer
	run tokenizer_cases_qwen ./test_tokenizer_file $(model_dir ENGINE_TEST_QWEN_DIR) --cases $ROOT/tests/data/tokenizer_cases_qwen3_5.json
	run tokenizer_cases_glm ./test_tokenizer_file $(model_dir ENGINE_TEST_GLM_DIR) --cases $ROOT/tests/data/tokenizer_cases_glm5_next.json
	run tokenizer_cases_flash ./test_tokenizer_file $(model_dir ENGINE_TEST_FLASH_DIR) --cases $ROOT/tests/data/tokenizer_cases_qwen4_exp.json
	run tokenizer_cases_deepseek ./test_tokenizer_file $DSV41 --cases $ROOT/tests/data/tokenizer_cases_deepseek_v41.json
	# Gemma 4 31B out of the config check and the tokenizer cases until a Gemma 4 checkpoint is kept again
	run config_check ./test_config_check $(model_dir ENGINE_TEST_QWEN_DIR) $(model_dir ENGINE_TEST_GLM_DIR) $(model_dir ENGINE_TEST_FLASH_DIR) $(model_dir ENGINE_TEST_QWEN4_DIR) $DSV41 \
		$(model_dir ENGINE_TEST_NEMOCHONK_DIR)
	# run tokenizer_cases_gemma ./test_tokenizer_file $(model_dir ENGINE_TEST_GEMMA_DIR) --cases $ROOT/tests/data/tokenizer_cases_gemma4.json
	run dsv41_encoding ./test_dsv41_encoding $DSV41
	# NemoChonk: the Tekken tokenizer against mistral_common, and the greedy continuation of a chat prompt against the FP32 reference's
	# (tests/tools/nemochonk/ref_nano.py)
	local NEMO=$(model_dir ENGINE_TEST_NEMOCHONK_DIR)
	run tokenizer_cases_nemochonk ./test_tokenizer_file $NEMO --cases $ROOT/tests/data/tokenizer_cases_nemochonk.json
	run nemochonk_greedy gpu ./test_nemochonk $NEMO $ROOT/tests/data/nemochonk_prompt_ids.txt 8 expect=34,1073,2731,14852,1376,3236,1058,4989
	# the image path against mistral_common's preprocessing and an FP32 numpy reference of the tower (NEMO_PYTHON: a python with mistral_common
	# and opencv), the goldens made once
	if [[ -n ${NEMO_PYTHON:-} ]]; then
		local ng=$ROOT/results/nemochonk_vision
		[[ -f $ng/shapes/emb32.f32 ]] || run nemochonk_vision_golden $NEMO_PYTHON $ROOT/tests/tools/nemochonk/ref_vision.py $NEMO $ROOT/tests/data/image_shapes_624x480.png $ng/shapes
		for im in image_big image_wide image_small; do
			[[ -f $ng/$im/patches.f32 ]] || run nemochonk_vision_prep_$im $NEMO_PYTHON $ROOT/tests/tools/nemochonk/ref_vision.py $NEMO $ROOT/tests/data/$im.png $ng/$im --prep-only
		done
		run nemochonk_vision gpu ./test_nemochonk_vision $NEMO $ng/shapes $ng/image_big $ng/image_wide $ng/image_small
	fi
	# Gemma 4 E4B's image and audio towers against llama.cpp's encoders (the GGUF directory with its mmproj file)
	local E4B=$(model_dir ENGINE_TEST_GEMMA_E4B_DIR)
	run gemma4_audio gpu ./test_gemma4_audio $E4B $ROOT/tests/data/speech_en_16k.wav $ROOT/tests/data/gemma4_e4b_audio.json
	run gemma4_vision_e4b gpu ./test_gemma4_vision $E4B --llama $ROOT/tests/data/gemma4_e4b_image.json $ROOT/tests/data/image_shapes_624x480.png
	# DeepSeek-V4.1: a prefix-cache snapshot round trip continues identically (the volta-cal checkpoint, every expert resident; vram_reserve_mib as served)
	run prefix_restore_dsv41 gpu ./test_dsv41 $DSV41 $ROOT/tests/data/dsv41_prompt_ids.txt 24 snap=1000 max_image_tokens=0 max_seq=32768 vram_reserve_mib=224
	# out of the gate: the vision tower against the checkpoint reference (FP32), whose goldens come from the reference's torch code on the original
	# checkpoint (needs the exllamav3 venv), made once
	# local vg=$ROOT/results/dsv41_vision_golden
	# [[ -f $vg/emb32.f32 ]] || run dsv41_vision_golden ${DSV41_PYTHON:-$HOME/Programs/exllamav3/.venv/bin/python} $ROOT/tests/tools/dsv41/vision_golden.py $DSV41 $vg
	# run dsv41_vision gpu ./test_dsv41_vision $DSV41 $vg
	# one model per process, as the engine runs (a second cluster in one process is not a supported configuration)
	run coherence gpu ./test_coherence --model qwen3_5
	run coherence_glm gpu ./test_coherence --model glm5_next
	run coherence_tp2 sh -c "ENGINE_TP=2 taskset -c 0-9 ./test_coherence --model qwen3_5 --speculative"
	run prefix_restore gpu ./test_prefix_restore
	run prefix_restore_spec gpu ./test_prefix_restore --spec
	run mtp_greedy gpu ./test_mtp
	run mtp_greedy_flash gpu ./test_mtp --model qwen4_exp
	run dflash_greedy_flash gpu ./test_mtp --model qwen4_exp --dflash
	run mtp_greedy_qwen4 gpu ./test_mtp --model $(model_dir ENGINE_TEST_QWEN4_DIR)
	run dflash_greedy_qwen4 gpu ./test_mtp --model $(model_dir ENGINE_TEST_QWEN4_DIR) --dflash --draft $(model_dir ENGINE_TEST_QWEN4_DRAFT_DIR)
	# DeepSeek-V4.1 with its DFly2 drafter: every expert resident beside it needs the serving reserve
	run dfly2_greedy_dsv41 sh -c "ENGINE_VRAM_RESERVE_MIB=224 ENGINE_MAX_SEQ=32768 ENGINE_MAX_IMAGE_TOKENS=0 taskset -c 0-9 ./test_mtp --model deepseek_v41 --dfly2"
	# GLM's rounds token for token (exact_rows auto; GLM's BF16 test drafter beside the experts the arena holds)
	run dflash_greedy_glm sh -c "ENGINE_EXPERT_CACHE=auto ENGINE_MAX_IMAGE_TOKENS=0 taskset -c 0-9 ./test_mtp --model glm5_next --dflash"
	# joint rounds (up to 16 rows) token for token: exact_rows auto with NVFP4 dense groups, all with Flash-Next's FP16 dense trunk
	run mtp_joint_qwen4 sh -c "ENGINE_NVFP4_DENSE=all taskset -c 0-9 ./test_mtp --model $(model_dir ENGINE_TEST_QWEN4_DIR) --joint"
	run mtp_joint_exact_flash sh -c "ENGINE_EXACT_ROWS=all taskset -c 0-9 ./test_mtp --model qwen4_exp --joint"
	# the GLM decode options (side_streams, hc_fuse) must not change the output of test_glm_rows in the NVFP4 dense configuration; out of the
	# gate: that configuration needs the modelopt NVFP4 GLM checkpoint, which is not kept (the Volta-layout EXL3 serves at comparable speed)
	# run glm_option_identity $ROOT/tests/tools/glm_option_identity.sh
	run vision_tower gpu ./test_vision
	run vision_tower_glm gpu ./test_vision --model glm5_next $ROOT/tests/data/image_wide.png
	run prefix_restore_fp8 sh -c "ENGINE_KV_FORMAT=fp8 taskset -c 0-9 ./test_prefix_restore"
	run prefix_restore_glm gpu ./test_prefix_restore --model glm5_next
	run prefix_restore_glm_fp8 sh -c "ENGINE_KV_FORMAT=fp8 taskset -c 0-9 ./test_prefix_restore --model glm5_next"
	run prefix_restore_flash gpu ./test_prefix_restore --model qwen4_exp
	run sampling_qwen gpu ./test_sampling_gpu
	# expert_cache auto, as served: the checkpoint and the BF16 test drafter do not fit with every expert resident
	run sampling_glm sh -c "ENGINE_EXPERT_CACHE=auto taskset -c 0-9 ./test_sampling_gpu --model glm5_next"
}

tier2() { tier2_fast; tier2_models; }

benches() {
	local f=$out/bench_numbers.txt; : > $f
	for m in qwen3_5 glm5_next; do
		run bench_decode_$m gpu ./bench_decode --model $m
		grep -E "M=1 |Mode A|Mode B" $out/bench_decode_$m.log | sed "s/^/decode_$m: /" >> $f
	done
	run bench_accept gpu ./bench_accept
	grep -E "regime|tok/s" $out/bench_accept.log | tail -3 | sed 's/^/accept: /' >> $f
	run bench_prefill_qwen gpu ./bench_prefill 2048 512
	grep chunk $out/bench_prefill_qwen.log | sed 's/^/prefill qwen: /' >> $f
	BENCH_GLM=1 run bench_prefill_glm gpu ./bench_prefill 2048 512
	grep chunk $out/bench_prefill_glm.log | sed 's/^/prefill glm: /' >> $f
	echo "SASS HMMA count (>= 30000): $(cuobjdump -sass ./volta_server 2>/dev/null | grep -c HMMA)" >> $f
}

needles() {
	run needle_qwen gpu ./test_longctx --tokens 8000 --depth 50
	run needle_qwen_spec gpu ./test_longctx --spec --tokens 8000 --depth 70
	run needle_glm gpu ./test_longctx --model glm5_next --tokens 8000 --depth 50
	# all experts resident beside the BF16 drafter no longer fit a 32 GB card with the volta-cal checkpoint: the expert cache sizes itself
	run needle_glm_spec sh -c "ENGINE_EXPERT_CACHE=auto taskset -c 0-9 ./test_longctx --model glm5_next --spec --tokens 8000 --depth 30"
	ENGINE_PREFILL_WINDOW=4 ENGINE_MAX_SEQ=16384 run needle_glm_window gpu ./test_longctx --model glm5_next --tokens 14000 --depth 10   # GLM defaults to a 12288 window
	run needle_flash gpu ./test_longctx --model qwen4_exp --tokens 8000 --depth 50
	run needle_flash_qsa gpu ./test_longctx --model qwen4_exp --tokens 12000 --depth 40
}

fingerprint() { # one line per binary: md5 of per-kernel registers/stack/smem
	for b in bench_decode volta_server; do echo "$b $(cuobjdump -res-usage $b 2>/dev/null | md5sum | cut -c1-32)"; done
}

sass_fingerprint() {
	for b in bench_decode volta_server; do
		echo "$b $(cuobjdump -sass $b 2>/dev/null | python3 -I $ROOT/tests/tools/sass_fingerprint.py)"
	done
}

compare_fp() { # name, current-file, saved-file
	if [[ ! -f $3 ]]; then cp $2 $3; echo "saved $3"; return 0; fi
	diff $3 $2 > $out/$1.diff && echo "[ok]   $1 identical" || { echo "[FAIL] $1 differs (see $out/$1.diff)"; return 1; }
}

case $mode in
	quick)
		ninja > $out/build.log 2>&1 || { echo "[FAIL] build"; fails=$((fails+1)); }
		fingerprint > $out/fingerprint.txt
		compare_fp fingerprint $out/fingerprint.txt $ROOT/tests/baselines/fingerprint.txt || fails=$((fails+1))
		run coherence gpu ./test_coherence --model qwen3_5
		run coherence_glm gpu ./test_coherence --model glm5_next ;;
	fingerprint) fingerprint > $ROOT/tests/baselines/fingerprint.txt; cat $ROOT/tests/baselines/fingerprint.txt ;;
	sass)
		ninja > $out/build.log 2>&1 || { echo "[FAIL] build"; fails=$((fails+1)); }
		sass_fingerprint > $out/sass.txt; cat $out/sass.txt
		compare_fp sass $out/sass.txt $ROOT/tests/baselines/sass.txt || fails=$((fails+1)) ;;
	static) static_checks || fails=$((fails+1)) ;;
	fast) tier2_fast ;;
	models) tier2_models ;;
	parity) tier2 ;;
	bench) benches; cat $out/bench_numbers.txt ;;
	needle) needles ;;
	kernels)
		run bench_kernels gpu ./bench_kernels
		grep -v '^\[' $out/bench_kernels.log > $out/kernels.csv
		if [[ ! -f $ROOT/tests/baselines/kernels.csv ]]; then cp $out/kernels.csv $ROOT/tests/baselines/kernels.csv; echo "saved tests/baselines/kernels.csv"; fi
		python3 -I $ROOT/tests/tools/kernel_cliffs.py $out/kernels.csv --baseline $ROOT/tests/baselines/kernels.csv > $out/cliffs.txt
		krc=$?
		# a slow cell has to reproduce: the shapes with one are measured twice more and every cell keeps its fastest run
		if [[ $krc -ne 0 ]]; then
			echo "shape,format,rows,us" > $out/kernels_again.csv
			for sh in ${(f)"$(grep REGRESSION $out/cliffs.txt | sed 's| / .*||' | sort -u)"}; do
				for i in 1 2; do gpu ./bench_kernels --only "$sh" 2>/dev/null | grep -v '^\[' | tail -n +2 >> $out/kernels_again.csv; done
			done
			python3 -I $ROOT/tests/tools/kernel_cliffs.py $out/kernels.csv $out/kernels_again.csv --baseline $ROOT/tests/baselines/kernels.csv > $out/cliffs.txt
			krc=$?
		fi
		if [[ $krc -eq 0 ]]; then echo "[ok]   kernels: no cell slower than the baseline ($(grep -vc REGRESSION $out/cliffs.txt) cliffs listed in $out/cliffs.txt)"
		else echo "[FAIL] kernels: $(grep -c REGRESSION $out/cliffs.txt) cells slower than the baseline (see $out/cliffs.txt)"; fails=$((fails+1)); fi ;;
	baseline)
		[[ -n $tag ]] || { echo "usage: gate.sh baseline <tag>"; exit 2; }
		tier2; needles; benches
		cp $out/bench_numbers.txt $ROOT/results/baseline_$tag.txt; echo "saved results/baseline_$tag.txt" ;;
	compare)
		[[ -f $ROOT/results/baseline_$tag.txt ]] || { echo "no baseline $tag"; exit 2; }
		benches
		python3 -I - $ROOT/results/baseline_$tag.txt $out/bench_numbers.txt <<'PY'
import re, sys
def load(p):
	d = {}
	for line in open(p):
		m = re.match(r"(.*?):\s*(.*?)\s*:\s*([0-9.]+) ms", line)
		# (baselines saved before --model named their decode lines "decode" and "decode--glm")
		if m: d[({"decode": "decode_qwen3_5", "decode--glm": "decode_glm5_next"}.get(m.group(1), m.group(1)), m.group(2))] = float(m.group(3))
	return d
a, b = load(sys.argv[1]), load(sys.argv[2])
bad = 0
for k in sorted(a):
	if k in b:
		r = b[k] / a[k] - 1
		flag = "REGRESSION" if r > 0.01 else "ok"
		bad += flag == "REGRESSION"
		print(f"{k[0]} {k[1]}: {a[k]:.2f} -> {b[k]:.2f} ms ({r*100:+.1f}%) {flag}")
sys.exit(1 if bad else 0)
PY
		[[ $? -eq 0 ]] || fails=$((fails+1)) ;;
	*) echo "unknown mode $mode"; exit 2 ;;
esac
echo "gate $mode: $fails failure(s); logs in $out"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr '\n' ' '; echo
exit $((fails > 0))
