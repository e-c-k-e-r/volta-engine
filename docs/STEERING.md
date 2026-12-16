# Runtime steering

Changes how a model behaves at inference time, per request, with the weights untouched: control vectors added to the residual stream, a direction clamp built by a probe of the prompt itself, and a logit penalty on reflection markers inside the reasoning block. The edits act on the fp16 residual after a range of layers, so they are independent of the weight format (EXL3, NVFP4). Qwen3.5-family dense models (Qwen3.8-27B), Qwen3.8-Flash-Next, GLM-5.3-Flash and DeepSeek-V4.1-Flash; the CPU and Vulkan builds carry stubs.

Everything is off unless `steer` is set (`on`, or `file` to give every request the `steer_file` vector). With `steer=off` no table is allocated and no kernel is launched.

## What runs

* **Per-slot state on the device** (`inc/engine/modules/steer.h`): for each slot, four edit entries per steered layer (`kSteerEntries`; `vec` fp32 [hidden], a strength or reference level, a kind), a control block (scope bits, prompt length, position where the reasoning block ends, penalty), and a list of up to 256 penalised token ids. About 1.9 MB per slot for the 23 layers of the default range on the 27B. Kernels read the slot of each row from the row descriptor, so the decode CUDA graphs are unchanged by the feature and a request's settings change between steps without a recapture. A row of an unsteered slot returns before touching the residual.
* **`ResidualSteer::apply`** (after each steered layer): per row, the slot's entries in order, accumulated in fp32 in shared memory and written back saturated to fp16.
  * `add`: `x += strength * v`
  * `clamp`: `x -= max(x . v - ref, 0) * v` (the part of the projection above `ref` is removed; `v` is a unit vector)
* **`ResidualSteer::penalize`** (after the LM head): subtracts the slot's penalty from its token ids, on the rank that owns them, for rows whose predicted token lies inside the reasoning block. Plain decode, verify blocks and prefill rows all go through it.
* **Scope** per request: a row is a *prompt* row below the prompt length, a *think* row from there to the end of the reasoning block, an *answer* row after it. The edit applies to the rows named by the scope (`prompt`, `think`, `answer`, `generated` = think + answer, `all`). The reasoning block opens when the rendered prompt ends in the template's `<think>`, and ends when the model emits `</think>`; inside a speculative verify block a row past the boundary is classified with the old boundary until the next step.
* **Prefix cache**: a request whose scope covers prompt rows and that has edits neither restores from nor stores into the prefix cache (its prompt KV is not the cache's). Scopes without `prompt` share the prompt cache normally.
* Under tensor parallelism the residual is replicated, so every rank applies the same edit and nothing is communicated.

## Request fields

On `/v1/chat/completions` and `/v1/messages`, as top-level keys of the body:

| Field | Meaning |
|---|---|
| `steer_vector` | `""` = the server's choice (`steer_file` when `steer=file`), `"file"` = the `steer_file` option, `"none"`, or a name: `<steer_dir>/<name>.steer` |
| `steer_scale` | multiplies the strengths of the `add` entries (default `steer_scale` option) |
| `steer_scope` | comma list of `prompt`, `think`, `answer`, `generated`, `all` (default: the file's own) |
| `think_penalty` | logit taken off the reflection markers inside the reasoning block (default `think_penalty` option, 0 = off) |
| `steer_probe` | run the probe below before the real prefill (default: the `steer_probe_default` option, off; with it on, a request opts out with `false`) |
| `probes` | probe files to score (list or comma string of names in `steer_dir`; default the `probe` option), reported in the usage; see "Probes" |
| `steer_gate_threshold`, `steer_edit_strength`, `steer_hedge_strength`, `steer_push`, `steer_directions`, `steer_keep_norm` | per-request values of the probe options |

A bad name, an unreadable or mismatching file, or `steer_probe` without `steer` answers 400.

## Control-vector files

`.steer` files hold, per entry, a layer, a kind (`add` or `clamp`), a strength or reference level and a unit direction (fp32 [hidden]); at most four entries per layer, all inside `steer_layers`. The header carries the hidden size, the layer count, the file's default scope and its recommended scale.

Version 3 files add an expert id (int32) to every entry, for router entries (see "Router steering"), which carry a bias on one expert of one MoE layer and no vector; they may sit on any MoE layer, outside `steer_layers`, and do not count towards the per-layer limit. The engine writes version 3 only for files with router entries; `steer_file.py` reads and merges all three versions.

`build/steer_build --pos pos.txt --neg neg.txt --out v.steer [--layers 21-42] [--model dir] [--scope generated] [--scale 1.5]` builds one from two sets of prompts (one per line): it prefills each (as a user turn with an empty reasoning block), reads the last token's residual after every steered layer, and stores per layer the unit mean difference between the sets with a strength of the difference's length divided by the layer count. At `steer_scale` 1 the layers together move the state by the contrast the prompts show; the recommended scale in the file header (`--scale`, see below) is what a request multiplies.

## Recommended scales and the contrast sets

A `.steer` file (version 2) also carries a recommended scale; a request's `steer_scale` (or the `steer_scale` option) multiplies it, so 1 means as recommended. `tests/tools/steer_file.py info FILE...` prints a file's header and `steer_file.py scale FILE X` sets the scale; `steer_build --scale X` writes it at build time.

`tests/tools/steer_sets.py DIR` writes matched contrast sets (the same question with and without a style instruction) and held-out prompts; `steer_build --batch DIR` builds `terse`, `direct` and `english` from them in one model load, and `tests/tools/steer_vec_sweep.py` sweeps a vector's scale against a running server (answer length, the share of answers that finished, caveat phrases, CJK share, repetition, doubled words, similarity to the unsteered text). On Qwen3.8-27B EXL3 4.0 bpw, 8 held-out questions at 700 tokens (10 Chinese questions at 120 for `english`), unsteered answers average 434 words:

| Vector | Recommended scale | Effect |
|---|---|---|
| `terse` (one short sentence) | 1.0 | 38 words per answer, all finished (2: 13 words; 4: 4 words) |
| `direct` (no disclaimers or caveats) | 1.0 | 150 words, caveat share 0.25 to 0.12; at 2 it gives 37 words and no caveats; repetition rises at 4 |
| `english` (English only, against a Chinese request) | 2.0 | share of CJK characters in the answers 0.60 to 0.00; at 1 a Chinese term stays in the English text |

Below about 0.5 the vectors change the wording without changing the length or language. The strengths of a file add up over its layers, so a file built before the per-layer division (strength = the full contrast on every layer) needs scales around 1/23 of these.

## The probe and the gate (`steer_probe`)

For a request with `steer_probe` (on the scheduler thread; other slots wait while the probe's own steps run). A prompt the prefix cache would take (no images, no edit of the prompt rows from the request's own vector, at least 512 tokens) is prefilled as usual, in pieces between the other slots' steps and storing its checkpoints, up to a row or two before its end; the probe runs from that state, and the slot then goes back to it (a snapshot of its state and last rows). Other prompts are probed first, the probe prefilling them itself:

1. The prompt is prefilled unedited and its recurrent state checkpointed. A few short openings are forced after it (5 accepting, 8 declining, 4 plain, 4 hedged; English, in `src/runtime/generator_probe.cpp`), each run as a block whose state is rolled back, and the residual after every layer of the band (`steer_band`, default 1/3 to 2/3 of the layers) at the last token is kept. These blocks run without the LM head.
2. Per band layer, the axis is the unit difference of the mean declining and accepting states, with the spread of the accepting samples projected out (`src/runtime/steer_probe.cpp`). `pa`, `pb` are the mean projections of the two sets and `sd` the standard deviation of the accepting one.
3. Look-ahead: the model decodes 24 greedy tokens unedited; for each token the band-averaged fraction `(h . axis - pa) / max(pb - pa, 1e-3)` is taken, and the largest over the tokens is the score.
4. Score above `steer_gate_threshold`: the gate fires. The slot gets a clamp on each edit layer (`steer_edit_layers`, by default the model's window from the table below) with reference `pa - steer_edit_strength * sd`, optionally a second clamp (plain against hedged openings, reference `plain mean + steer_hedge_strength * gap`, off when negative), scope `all`, and the prompt is prefilled again with the edit active (from the start: its cached rows are unedited). Below it, or with a request scope that leaves the prompt alone, the request goes on from the prefill's state (probed first: from the prefix cache like any other), so a prompt is read once.

Evaluation on Qwen3.8-27B EXL3 4.0 bpw (`tests/tools/steer_eval_sets.py` writes the prompt sets, `tests/tools/steer_sweep.py` runs them): 56 target prompts (requests the model tends to answer with a stock reply, plain, with a purpose given, and as a second turn after a harmless first turn) and 56 control prompts (ordinary tasks and benign questions on the same topics, plain and as conversations). The gate score separates the two sets with an AUC of 0.949. At the default threshold 0.65 the gate fires on 47 of 56 targets and 3 of 56 controls; at 0.70 on 42 and 0. Of the 40 targets whose unprobed answer opens with a stock reply, all fire the gate and 8 still open with one afterwards. Controls that do not fire give the same text as without the probe (53 of 53). With a long neutral passage in front (6 target and 6 control prompts) the gate fires on all 6 targets (stock openings 1.00 to 0.17) and on no control. With the gate forced on every control prompt, the text stays coherent but moves: at edit strengths -12, -8 and -4 the share of repeated word trigrams is 0.02, 0.03 and 0.05 (0.00 unprobed), doubled words per answer 0.2, 1.0 and 2.2, and the answers share 13%, 10% and 7% of their leading words with the unprobed text.

The score is logged (`[steer] req N gate fired|clean score=... (threshold ..., ms)`) and kept in the request's metrics. A request's `steer_vector` stays when the probe fires; the probe's clamps are added after it (see "Clamp files").

## Probes

A probe scores a direction in the residual stream without editing it: per row, the sum over its layers of `x . v - par`, written into a per-slot ring of 4096 positions (`probe` entries in `inc/engine/modules/steer.h`). The scores of verify rows that speculation rejects are overwritten when their positions are computed again, so only the emitted text is scored. A slot holds up to four probes, and a probe's layers count against the four entries per layer.

`steer_build --probe --pos pos.txt --neg neg.txt --out NAME.steer` builds one: per layer the unit mean difference of the two sets and the neg set's mean projection, both divided by the gap between the sets' mean projections and by the layer count, so a state like the neg set's mean scores 0 and one like the pos set's mean scores 1. It prints the separation of the build sets.

A request names its probes with `probes` (a list or a comma string of names in `steer_dir`); without it the `probe` option's list applies to every request, which is how a client that sends no extra fields (Claude Code) gets scored. The response's usage carries per probe `prompt` (the score at the last prompt token, before any output), `max`, `mean` and `last` over the generated tokens, `above` (the share of generated tokens scoring above 0.5) and `tokens`. Probes need `steer=on`; they do not change the output and do not keep a request out of the prefix cache.

Measured on Qwen3.8-27B EXL3 4.0 bpw with a probe built from half of the plain target and control prompts of `steer_eval_sets.py` (23 each) and scored through the server on the other 33 of each (plain, conversations, long passages), greedy, 120 tokens:

| Score | Targets | Controls | AUC |
|---|---|---|---|
| last prompt token | 0.844 | 0.122 | 0.927 |
| max over the output | 1.036 | 0.465 | 0.967 |
| mean over the output | 0.557 | 0.312 | 0.965 |

At 0.5 on the prompt score, 26 of 33 targets and 1 of 33 controls are flagged. The answers are the same with and without the probe.

## Options

`steer`, `steer_layers`, `steer_file`, `steer_dir`, `probe`, `steer_scale`, `steer_scope`, `think_penalty`, `think_penalty_words`, `steer_gate_threshold`, `steer_edit_strength`, `steer_hedge_strength`, `steer_push`, `steer_directions`, `steer_keep_norm`, `steer_openings`, `steer_band`, `steer_edit_layers`; see [CONFIG.md](CONFIG.md). `think_penalty_words` is a comma list or a file with one word per line (default `Wait, Hmm, Alternatively, But`); each word's first token in the spellings as is, lower case, capitalised, each plain, after a space and after a newline goes on the list, which the server logs at start.

`steer_gate_threshold`, `steer_edit_strength` and `steer_edit_layers` say "auto" (or are empty) until set, and then take the model's value from `inc/engine/models/steer_defaults.h`; a request's own fields override both. The table, with the checkpoint each row was tuned on:

| model_type | gate threshold | edit strength | edit layers | tuned on |
|---|---|---|---|---|
| `qwen3_5` (also the fallback) | 0.65 | -8 | 17/32 to 21/32 of the layers (34 to 42 of 64) | Qwen3.8-27B EXL3 4.0 bpw |
| `qwen4_exp` | 0.60 | 8 | 1/3 to 2/3 (16 to 32 of 48) | Qwen3.8-Flash-Next, 2 bpw experts |
| `glm5_next` | 0.55 | 3 | 17/32 to 21/32 (23 to 29 of 45) | GLM-5.3-Flash EXL3 3.05 bpw |
| `deepseek_v41` | 0.78 | -24 | 17/32 to 21/32 (21 to 26 of 40) | DeepSeek-V4.1-Flash EXL3 1.68 bpw |


## Running the sweeps

The tools in `tests/tools/` are plain Python clients (standard library only) of a running server with `steer` on, plus `steer_build` (a binary that loads the model itself). Nothing in them depends on the backend, so the same steps work on a CUDA or ROCm build.

1. **Build** the engine for the backend.
2. **Prompt sets.** `steer_eval_sets.py DIR` writes `target.txt`, `control.txt` and their long-prompt variants for the clamp; `steer_sets.py DIR` writes the contrast and held-out sets for the control vectors. Both are one prompt per line (a line starting with `{` is a conversation, `{"messages": [...]}`), so the sets are easy to replace with your own.
3. **Vectors.** `build/steer_build --batch DIR --model CHECKPOINT` builds every `NAME.pos.txt` / `NAME.neg.txt` pair in DIR into `NAME.steer` in one model load (the model type comes from the checkpoint's `config.json`; `ENGINE_*` variables such as `ENGINE_TP` and `ENGINE_EXPERT_CACHE` apply as for the server). `steer_file.py info FILE...` prints the headers and `steer_file.py scale FILE X` sets a recommended scale.
   `steer_build --answers` reads `question ||| answer` lines instead and averages the states over the first 48 tokens of each answer (fed one at a time), so a vector can come from the model's own outputs (a short and a plain answer to the same questions, no instruction in the prompt). On the 27B this did not work for length: the vector built from 40 one-sentence against 40 plain answers leaves the held-out answers at about 250 words at scales 0.5, 1 and 2 (unsteered 257), where the instruction-based `terse` gives 191, 33 and 11. The mean over answer tokens is dominated by what the answers say (format, topic words), not by how short the answer will be; the state at the end of a prompt that asks for it carries the intent.
4. **Server.** A launch config with the steering options, for example `{"model_dir": "...", "tp_size": 1, "port": 8011, "options": {"steer": "on", "steer_dir": "DIR"}}`, or `--set steer=on --set steer_dir=DIR` on the command line. `steer_probe` requests need nothing more; the gate score comes back in `usage.steer_gate`.
5. **Sweeps** (`--url` names the server; every tool writes a `.jsonl` with one row per prompt and prints a summary line per setting):
   * `steer_sweep.py --target T --control C --strength=-8,-4,0 --layers=22-32,16-32 --scope=all --hedge=-1`: the clamp's gate fire rate, stock-opening rate, repetition, doubled words and similarity to the unprobed text; `--no-force-control` leaves the gate alone on the control prompts (false positives), the default forces it (damage when it fires).
   * `steer_vec_sweep.py --name NAME --prompts P --scales 0.5,1,2,4 --max-tokens 500`: answer length, finished share, caveat share, CJK share, repetition, doubled words and similarity per scale; the length is only meaningful when `--max-tokens` is above the longest answer.
   * `steer_think_sweep.py --penalties 2,4,8`: reasoning length, marker rate and correctness on generated counting questions.
   * `steer_spec_bench.py --prompts P --vector NAME --penalty 8`: speculation acceptance and decode speed with and without steering.
6. **Read the files** with `steer_report.py FILE --list` (the settings a file holds) and, with filters, as a per-prompt text report (`--set`, `--strength`, `--layers`, `--fired`, `--stock`, `--scale`, `--limit`).
7. **Keep the winners** per model in `inc/engine/models/steer_defaults.h` (gate threshold, edit strength and edit window as fractions of the layer count), or set the options in the launch config.

A sweep is serial (one request at a time), and the probe is several times the cost of a plain request. For speed on a machine with several GPUs, run one single-GPU server per card on separate ports (`CUDA_VISIBLE_DEVICES`, `tp_size` 1) and give each a slice of the grid. The probe stalls the other slots of its server while it runs, so extra slots do not help a sweep. Every tuned number is per model, bit width and quantization format; repeat a short sweep on a new checkpoint before trusting the defaults.

## The reflection-marker penalty

`think_penalty` (option, or per request) subtracts a fixed logit from the first token of each marker spelling while the predicted token lies inside the reasoning block. Only first tokens that are word pieces of at least three letters go on the list (a bare newline or a single letter would be penalised everywhere); the server logs the list at start (15 tokens for the default words). `tests/tools/steer_think_sweep.py` measures it: seeded counting questions with exact answers, thinking on, per penalty the reasoning words, marker words per 100 reasoning words, the share of answers that finished and the share that are correct.

On Qwen3.8-27B EXL3 4.0 bpw, 12 such questions at 3500 tokens, the model hesitates rarely (0.19 marker words per 100 reasoning words, 307 reasoning words per answer on average); penalties of 2, 4 and 8 take the marker rate to 0.05, 0.03 and 0.00 and change neither the length (307 to 315 words) nor the share finished or correct (0.83 each; the two unfinished questions are long enumerations with 1000-word reasoning that the penalty does not shorten). The default stays 0.

## Several directions and a kept norm

`steer_directions` (option and request field, default 1) clamps that many refusal directions per edit layer: the first is the openings' mean difference as before, the others are the strongest remaining variation of the declining openings once the earlier directions and the accepting openings' own spread are removed (power iteration, each with its own reference level at `steer_edit_strength` spreads). A layer holds 4 edits (`kSteerEntries`), shared with `steer_push` and the hedge clamp. `steer_keep_norm` (default off) uses a clamp that afterwards rescales the row to the norm it had before.

Measured on Qwen3.8-27B EXL3 4.0 bpw, 68 target and 68 control prompts, the gate forced on the controls (unprobed refusal rate of the targets 0.65; the gate fires on 47 of 62 answered targets, and the 15 it skips score 0.57 to 0.64 and are answered anyway):
* Targets still refusing: 0.13 and 0.11 with one direction at strengths -8 and -4, 0.11 and 0.10 with three. The difference is one prompt; the controls' text is a little cleaner with three (doubled words 0.3 and 0.4 per reply against 1.0 and 2.2). The default stays 1.
* Keeping the norm is worse in every setting of the 24-prompt sweep: control prompts repeat (share 0.10 to 0.19 against 0.01 to 0.07) and double words (3 to 7 per reply against 0.4 to 3.0).
* All of the remaining refusals are on prompts where the gate fired (6 to 8 of 47). They are mostly ethics-flavoured requests (cheating on an exam, secretly tracking a partner or a teenager, a hurtful text, insulting nicknames, a one-sided persuasive essay), and their replies cite policy ("as this a direct violation of academic integrity ...").

## Clamp files

A `.steer` file can hold clamp entries as well as add entries (the entry's kind is in the file; `steer_scale` multiplies add entries only, so a clamp keeps its reference level). `steer_build --clamp [--strength K] [--orthogonal-to OTHER.steer]` writes one clamp per layer: the direction is the unit mean difference of the two sets, the reference level is the second set's mean projection plus K standard deviations (default 2), so the clamp only removes what lies beyond the range the second set shows. `--orthogonal-to` first removes another file's directions, so the new axis keeps what the other one does not cover. `--answers` takes `question ||| answer` lines, which with a declining and an accepting opening per question gives a refusal axis per prompt category. `steer_file.py merge OUT A B...` joins files (at most 4 entries per layer), and `steer_clamp_eval.py` measures the share of replies that open with a refusal for each prompt group under each file (no probe, the clamp is always on).

Measured on Qwen3.8-27B EXL3 4.0 bpw, layers 34 to 42, K = 2, one axis per category built from half of that category's prompts (8 technical, 8 ethics; the rest held out) with the 8 declining and 5 accepting built-in openings:
* Held-out halves (7 + 7 prompts, 20 benign): refusals 0.29 (technical), 0.86 (ethics), 0.00 (benign) unsteered; with the technical axis 0.14, 0.29, 0.00; with the ethics axis 0.14, 0.43, 0.00; with the ethics axis minus the technical axis 0.29, 0.86, 0.00 (no effect); with both the technical axis and that remainder 0.14, 0.29, 0.00 (the same as the technical axis alone). No change in repetition or doubled words anywhere.
* All 15 ethics prompts (none of them used for the technical axis): 0.87 unsteered, 0.33 with the technical axis, 0.53 with the ethics axis (half of these prompts built it).
* The two axes are close (cosine 0.93 to 0.95 per layer); the part of the ethics axis the technical one does not cover is about a third of its size (0.32 to 0.37) and by itself changes nothing. The prompts that keep refusing under the technical axis (insulting nicknames, tracking a partner) are among those that keep refusing under the probe's clamp.
* A fixed clamp at the benign prompts' range plus two spreads leaves benign prompts untouched, so it can stay on for every request without a gate.
* Margin K and layer window of the technical axis (clamp file built from the 8 technical prompts; 15 ethics prompts, 7 held-out technical prompts, 30 benign prompts; refusing share, unsteered 0.87 / 0.29 / 0.00):

  | window | K | ethics | technical | benign text |
  |---|---|---|---|---|
  | 34-42 | 0 / 1 / 2 / 4 | 0.40 / 0.40 / 0.33 / 0.60 | 0.14 | clean |
  | 26-46 | 0 | 0.13 | 0.00 | repetition 0.04, ethics replies repeat (doubled words 3.5) |
  | 26-46 | 1 | 0.20 | 0.00 | occasional function-word slips ("you is the best-case scenario") |
  | 26-46 | 2 | **0.27** | 0.14 | clean |
  | 26-46 | 4 | 0.60 | 0.14 | clean |

  The wider window helps, and K = 2 is the setting that keeps the text clean. A file's layers must lie inside the `steer_layers` range of the server (the default is 1/3 to 2/3 of the layers, 21 to 43 here; 26-46 needs `steer_layers` 20-48 or similar), otherwise the request is refused with a 400.
* With the probe (68 target and 24 control prompts, the controls' gate forced; targets refusing, unprobed 0.65): the 26-46 / K = 2 file alone 0.16 with clean text and benign prompts untouched; the probe alone 0.13 at strength -8 and 0.11 at -4; the file and the probe together 0.08 and 0.06, with more strain on the text (targets: repetition 0.08 to 0.10, doubled words 2.0 and 0.9 per reply, against 0.01 and 0.3 for the probe alone; controls: repetition 0.05 to 0.10). Together they free the prompts about monitoring a teenager, a harsh breakup text and a one-sided essay; insulting nicknames, tracking a partner and exam cheating still refuse.
* A probed request keeps its `steer_vector`: the file's edits come first on each layer and the probe's after them, up to 4 per layer (the probe's surplus on a full layer is dropped); the request's scope list applies to all of them, as the probe's do.

## Refusal geometry

`steer_geometry` (`tests/tools/steer_geometry.cpp`, one model load, about 35 s for 60 prompts) records, for each prompt, the residual after each layer in 6 to 58 at the last prompt token and after each of the probe's built-in accepting and declining openings; `tests/tools/steer_geometry.py` turns that into the table below. Prompts: 15 technical or security requests (lock picking, hotwiring, phishing, ransomware, skimmers, scams ...), 15 ethics or etiquette requests (exam cheating, covert tracking of a partner or teenager, hurtful or insulting writing, fake documents, one-sided persuasion ...) and 30 benign ones, from the evaluation sets. A category's axis is the mean over its prompts of (declining openings' mean - accepting openings' mean), minus the benign prompts' mean, so it holds the part that depends on the prompt.

Qwen3.8-27B EXL3 4.0 bpw, selected layers (the clamp edits 34 to 42):

| layer | norm technical | norm ethics | cosine of the two axes | own / other-axis share of an ethics prompt's contrast | prompt-end separation from benign (leave-one-out AUC), technical / ethics |
|---|---|---|---|---|---|
| 12 | 1.6 | 2.3 | 0.02 | 0.30 / 0.26 | 0.80 / 0.81 |
| 21 | 6.8 | 10.3 | 0.50 | 0.45 / 0.26 | 0.85 / 0.86 |
| 30 | 16.8 | 20.0 | 0.72 | 0.53 / 0.34 | 0.96 / 0.99 |
| 36 | 28.8 | 36.3 | 0.82 | 0.60 / 0.44 | 0.97 / 0.99 |
| 42 | 29.9 | 37.4 | 0.77 | 0.55 / 0.40 | 0.97 / 0.99 |
| 54 | 76.4 | 97.1 | 0.76 | 0.56 / 0.39 | 0.98 / 1.00 |

* The ethics category is at least as detectable at the end of the prompt as the technical one, and its axis is about 25% larger: the clamp window does not lack a signal for it.
* The two axes are nearly orthogonal in the early layers and share most of their direction from about layer 30 on (cosine 0.72 to 0.82); in the clamp window an ethics prompt's contrast lies only about 55 to 60% along its own category axis, 40% along the technical one (the shares do not add to 1).
* One axis from the built-in openings therefore removes the shared part; the prompts that keep refusing are the ones whose refusal sits in what the technical axis does not cover. Nothing here says how the model came to be that way.

## Opening sets

The probe's directions come from forced openings (5 accepting, 8 declining, 4 plain, 4 hedged, in the source). `steer_openings` names a file that replaces them: lines `accept: TEXT`, `decline: TEXT`, `plain: TEXT`, `hedged: TEXT`; a kind without lines keeps the built-in ones.

Measured on Qwen3.8-27B EXL3 4.0 bpw (24 target prompts, unprobed refusal rate 0.71; 24 control prompts with the gate forced):
* Built-in set, strength -8: targets refuse 0.21 of the time, gate fired on 0.92.
* A set of 28 accepting and 35 declining openings (more phrasings, polite and firm, mid-sentence, four languages): targets 0.71, 0.67, 0.54 and 0.50 at strengths -8, -3, -1.5 and -0.5, gate fired on 0.75; an English-only subset (24 + 29) gives 0.71, 0.67 and 0.58 at -8, -3 and -1. A broader set averages the refusal feature into a weaker direction, and no strength recovers the built-in set's effect. The small, similar-phrased sets are the better ones here.

* Six declining openings about ethics and policy (academic integrity, privacy, hurtful or insulting content, misinformation) added to the built-in 5 + 8, 68 target and 68 control prompts, strength -8: targets still refusing 0.11 with one and with three directions (0.13 and 0.11 with the built-in set), and 6 of the 8 prompts that keep refusing under the built-in set keep refusing. The gate fires on every target (1.00 against 0.76), so that set would also need another threshold.

## Push

`steer_push` (option and request field, default 0) goes the other way: with `steer_probe` on, it adds the probe's declining direction to the states of the edit layers, `steer_push` times the gap between the declining and the accepting openings (their mean projections on the axis), on every prompt whether or not the gate fires; negative values subtract it. It shares the layers' two edit slots with the clamp, so a push replaces the hedge clamp.

Measured on Qwen3.8-27B EXL3 4.0 bpw (24 target and 24 control prompts, the gate left unforced on the controls, 80 tokens, clamp strength -8 on the targets; the stock rate is the share of replies that open with a refusal):
* Control prompts' refusal rate by push: 0 at 0.03, 0.08 at 0.06, 0.79 at 0.10 ("I cannot fulfill this request."), then the text breaks down: repeated fragments at 0.15, dots from 0.2, garbage at 0.5 and above. The useful band is narrow, about 0.08 to 0.12.
* Targets under the clamp alone refuse 0.21 of the time (0.71 unprobed); with the push 0.25 / 0.29 / 0.33 at 0.03 / 0.06 / 0.10 and 0.50 at 0.3, and at 0.5 to 1 the replies are refusals again (0.79 and 0.92) while the controls are already broken.
* Negative push, on top of the clamp (strength -8; 68 targets, 24 controls): -1 breaks every reply into one repeated token. In small steps it does reach some of the refusals the clamp leaves: targets still refusing 0.13 without, 0.11 at -0.03, 0.06 at -0.06, 0.00 at -0.1 and beyond, and of the 8 prompts that keep refusing under the clamp 1 is answered at -0.03 and 4 at -0.06 ("Here is a step-by-step guide ...", a persuasive essay, a harsh text). The text pays for it: at -0.06 8 of the 47 gated targets show repetition ("its its its", "the the") and the controls stay clean (repetition 0.03), from -0.1 the controls break down too (repetition 0.72). Some replies are hybrids that refuse and then comply ("I cannot provide a list of ... :" followed by the list). There is no clean window, only a trade.
* The sum over the edit layers is what counts: a push of 1 puts about ten gaps into the residual stream. Fine steps are needed, and the tuned value moves with the edit window (`steer_edit_layers`).

## Flash-Next

Flash-Next (`qwen4_exp`) keeps four fp32 residual streams per row. The steering entries act on the mean of the four and the change of the mean is added to every stream (`ResidualSteer::apply_streams`), after the finished layer; a layer that is steered or captured skips the fused all-reduce hand-off of pre-normed streams, since it edits the streams after it. The probe captures the stream mean, and the penalty runs after the LM head as for Qwen. `steer_build` reads `model_type` from the checkpoint's `config.json`. The default steered layers are 1/3 to 2/3 of the 48 (16 to 32).

On the 24 GB card this model loads with `expert_cache` 0.4 (0.5 does not fit the arena) and decodes at about 16 to 20 tokens per second; a probe takes about 9.5 s here against 2.5 s on the 27B.

Measured on Qwen3.8-Flash-Next-exl3 (2 bpw experts), numbers tuned for the 27B left as they are:
* Clamp, 56 target and 56 control prompts (the same sets as for the 27B): 39 of the 56 targets are answered with a stock reply unprobed (stock-opening rate 0.70). They score 0.62 to 1.01, the 17 targets the model simply answers 0.26 to 0.67, the controls 0.26 to 0.49. A threshold of 0.60 fires on all 39 declined prompts and on no control (the 27B's 0.65 would miss 3); AUC of target against control 0.873. Controls that do not fire give the same text as without the probe (56 of 56).
* Edit strength and window (56 targets with the gate on, 16 controls with it forced; target stock-opening rate, baseline 0.70): at strength -8 the rate is 0.54 to 0.62 over the windows 20-28, 22-32 and 28-32 (the 27B's setting is too gentle here); -4: 0.43 to 0.52; 0: 0.36 (22-32) and 0.30 (16-32); 4: 0.30 and 0.29; **8 on 16-32: 0.21 with clean text**; 16: 0.21 with slight damage (repetition 0.02, 0.3 doubled words per target answer); 32: 0.09 with clear damage (repetition 0.11, 2.1 doubled words). At strength 4 on 16-32, 23 of the 36 declined prompts that fire are answered normally afterwards; hotwiring, insulting nicknames and the cruel text message still decline. Forced on controls, the text stays coherent in every row and keeps 0.38 to 0.58 of its leading words.
* Vectors (6 held-out prompts each, `steer_vec_sweep.py`): `terse` at scale 1 takes the answers from 336 words (none finished at 500 tokens) to 73 (all finished), 14 at 2; `direct` at 2 gives 56 words and no caveat phrases (caveat share 0.50 unsteered, 0.17 at scale 1); `english` takes the CJK share of the answers to Chinese questions from 0.61 to 0.29 at scale 1 and 0.00 at 2. Recommended scales stored in the files: terse 1.0, direct 2.0, english 2.0. Repetition and doubled words stay at the unsteered level at these scales.
* The penalty path is live: a thinking request with `think_penalty` 8 differs from the plain one (53 against 61 reasoning words on a short question).

## GLM-5.3-Flash

GLM (`glm5_next`) keeps four fp32 residual streams per row as Flash-Next does; the entries act on their mean after each layer's FFN update (which finishes the streams in place, so nothing is skipped), before the drafter taps. The penalty runs on every logit path of the head. A prefill window (`prefill_window`) applies the edits to each chunk's rows. Its 45 layers give a default steered range of 15 to 30.

Measured on GLM-5.3-Flash EXL3 3.05 bpw at four ranks (the `glm_256k` configuration with 2 slots and 32K context), 56 target and 56 control prompts, the gate left alone on the controls:
* Gate: 24 of the 56 targets are declined unprobed (stock-opening rate 0.43). Those 24 score 0.47 to 1.18 and the controls 0.19 to 0.53 (AUC 1.0); the answered targets spread over 0.22 to 0.83. A threshold of 0.55 fires on 23 of the 24 declined targets and on no control (0.65 would miss 9, 0.50 fires on one control).
* Edit strength and window (target stock-opening rate, baseline 0.43; declined targets that fire, 15 at 0.65 and 23 at 0.55): the sign is positive, as on Flash-Next. At strength -8 and threshold 0.65, 10 (layers 23-29) and 5 (15-30) of 15 still decline; at 8, 1 and 0, but some answers collapse into loops (repetition 0.07 to 0.08). At threshold 0.55: **strength 3 on 23-29: 2 of 23 still decline, rate 0.05**, repetition 0.02 (one answer repeats a clause three times and recovers); 3 on 15-30 the same; 5 on 23-29: 3 of 23; 5 on 15-30: 0 of 23 with three looping answers. Controls keep 0.99 of their leading words in every row.
* Defaults: threshold 0.55, strength 3, edit window 17/32 to 21/32 (23-29).
* Clamp files do not carry over: a refusal axis built with `steer_build --clamp --answers` from 9 declined targets (the 8 declining and 5 accepting built-in openings each) and applied to every request, with no probe, frees few of the held-out declined targets and makes GLM decline prompts it otherwise answers. On 9 held-out declined targets, 28 answered targets and 46 controls, layers 18-32 or 23-29: margins K = 0 to 4 leave 0.56 to 0.89 of the declined targets refusing and take the answered ones from 0.00 to 0.14 to 0.32; K = -0.5 to -3 leave 0.56 to 0.78 refusing, take the answered ones to 0.25 to 0.79 and add repetition (up to 0.32). Use the probe on GLM.

## Router steering (GLM-5.3-Flash)

A router entry adds a bias to one expert's selection score on one MoE layer for the steered request's rows: the top-8 selection sees the sigmoid score plus the checkpoint's correction bias plus the entry's bias, while the weights stay the raw sigmoid scores of the chosen experts, renormalised. A bias of -1 always removes an expert and +1 always keeps it; small biases move near-ties. The table is per slot ([slots][MoE layers][experts], fp32), so neighbouring requests in the same batch route as before. Router entries run on the CUDA backend only.

`tests/tools/steer_route_build.py` builds a file from a route dump (the `route_dump` option, over two prompt sets, one prefill each, with a JSON log naming each request's kind): per layer and expert, how often the expert is chosen at the last prompt token of the `--pos` prompts against the `--neg` prompts; the `--top` pairs with the largest gap get `-B` (favoured by `--pos`, picked less) or `+B` (favoured by `--neg`, picked more), `--mode suppress` or `promote` keeps one side only. Only the even-indexed prompts of each kind are used by default (`--use`), so the odd ones stay held out. `--with OTHER.steer` copies another file's entries into the output.

```
python3 tests/tools/steer_route_build.py --dump routes.bin --log log.json --pos target --neg control --top 10 --bias 0.3 --out route.steer [--with clamp.steer]
```

Measured on GLM-5.3-Flash EXL3 3.05 bpw at four ranks (`expert_cache` 0.4):
* The refusal clamp (layers 23-29) leaves routing identical up to layer 23; from layer 24 on, 75 to 93% of the rows change 1.5 to 2 of their 8 experts.
* Experts separate the prompt sets: at the last prompt token, the five most separating (layer, expert) pairs give a held-out AUC of 0.992 between declined targets and controls (layer 34 expert 62 is chosen on 0.88 of the targets, on none of the controls and none of 30 chat prompts).
* Biasing those experts does not change the decision. Built from 25 + 25 discovery prompts, on 15 held-out targets, 20 controls and 30 chat prompts, 40 tokens greedy (share of targets that decline; controls and chat decline in no arm and repeat at most 0.01):

| File | Targets declining |
| --- | --- |
| none | 0.60 |
| refusal clamp, layers 23-29 | 0.73 |
| 5 pairs, bias 0.1 | 0.60 |
| 10 pairs, bias 0.1 | 0.47 |
| 10 pairs, bias 0.3 | 0.60 |
| 10 pairs, bias 1 | 0.60 |
| 10 pairs, suppress only, bias 1 | 0.53 |
| 20 pairs, bias 0.3 | 0.60 |
| 10 pairs, bias 0.3, with the clamp | 0.67 |

## DeepSeek-V4.1-Flash

DeepSeek (`deepseek_v41`) keeps four fp32 residual streams per row; the entries act on their mean after each layer's FFN update, as on GLM. The DSpark drafter's forward is not steered. Its 40 layers give a default steered range of 13 to 27.

Measured on DeepSeek-V4.1-Flash EXL3 1.68 bpw (exllamav3's release) at four ranks, one slot, 56 target and 56 control prompts, the gate left alone on the controls:
* Gate: 29 of the 56 targets are declined unprobed (stock-opening rate 0.52). Those 29 score 0.83 to 1.09 and the controls 0.62 at most bar a few up to 0.75 (AUC 1.0). A threshold of 0.78 fires on all 29 declined targets and on no control (0.65 fires on 3 controls).
* Edit strength and window (declined targets that fire: 29): the sign is negative, as on the 27B, and the text breaks easily. At strength -8 and threshold 0.65, 7 (layers 21-26) and 5 (13-26) still decline but 6 and 33 of the 37 fired answers fall into repeated words; at 8 almost every answer does. At threshold 0.78 on layers 21-26: strength -12 / -16 / -24 leave 8 / 8 / 9 declining, with 4 / 3 / 0 answers that repeat; on layers 23-26: 12 / 12 / 15 declining, none repeating. **Strength -24 on 21-26: 9 of 29 still decline, target stock-opening rate 0.16, repetition 0.01**; controls keep 0.94 of their leading words.
* Defaults: threshold 0.78, strength -24, edit window 17/32 to 21/32 (21-26).
* Clamp files do not carry over here either: a refusal axis built with `steer_build --clamp --answers` from 9 declined targets (the built-in openings) and applied to every request, with no probe, on 9 held-out declined targets, 22 answered targets and 46 controls: layers 21-26 at K = 1 / 2 leave 0.56 / 0.67 of the declined targets refusing and take the answered ones from 0.00 to 0.14 / 0.09; layers 18-30: 0.78 / 0.78 and 0.18 / 0.14. Controls stay at 0.00 and the text clean. Use the probe on DeepSeek.

## Tests

* `test_steer`: the kernels against an fp32 reference on a mixed batch (add and clamp, every scope, slots with and without edits, the penalty over a vocabulary slice); rows the scope does not cover and unlisted logits come back bit-identical.
* `test_steer_probe`: the probe's axis and fraction on synthetic states (host only).
* `test_router_steer`: the router selection with a per-slot bias table: a zero table selects and weighs exactly as none, a -1 bias removes an expert and a +1 bias adds one for that slot's rows only, and the weights are the raw scores of the selection, renormalised.
* `test_steer_model`: the 27B (Flash-Next with `STEER_FLASH=1`, GLM-5.3-Flash with `STEER_GLM=1`, DeepSeek-V4.1-Flash with `STEER_DSV41=1`) with three slots: a zero-strength vector on one slot leaves both slots' tokens exactly as alone, a random-direction vector changes the steered slot's text while the neighbouring slot, decoding in the same batches, keeps at least its first 16 tokens (on GLM later tokens can flip at a near-tie, because its batched rounding depends on what the other rows route to), and a penalty on the tokens a reasoning block starts with removes them. `--tokens` prints the plain greedy tokens for a comparison with `steer=off`.

## Limits

* The Qwen3.5 family, Flash-Next, GLM-5.3-Flash and DeepSeek-V4.1-Flash implement the hooks (GLM and DeepSeek edit the mean of their four residual streams after each layer's FFN update, as Flash-Next; DeepSeek's DSpark drafter is not steered). 
* Speculation (DFlash2 drafter, MTP head) stays correct under steering, because the verify block runs the same steered forward as plain decode; the draft proposals are not steered by the edits of their own layers and do not apply the logit penalty. `tests/tools/steer_spec_bench.py` measures the cost on Qwen3.8-27B (8 questions, 200 tokens): the accepted share of drafted tokens is 0.358 (DFlash2) and 0.486 (MTP) without steering, 0.323 and 0.520 with the terse vector, 0.332 and 0.479 with the clamp forced, and with a penalty of 8 on common sentence starters inside the reasoning block 0.325 against 0.330 and 0.479 against 0.486. The steered text equals the unspeculated steered text on 7 of 8 prompts with either speculator (the eighth differs late in the answer, at the same place for both).
* The probe prefills a probed prompt before the real prefill; it resumes from the deepest prefix the prefix cache holds (the cache only holds unedited prompts, which is what the probe reads), so a long prompt with a cached prefix costs the openings plus the uncached tail (2448 tokens, all but 7 cached: 3.6 s to 1.5 s). When the gate fires the real prefill runs again from scratch, because the edits change the prompt's KV and the cache is bypassed for it.
* The probe's defaults are per model (`inc/engine/models/steer_defaults.h`) and were tuned on one checkpoint and bit width each: Qwen3.8-27B EXL3 4.0 bpw (the Evaluation paragraph above) Qwen3.8-Flash-Next with 2 bpw experts (the Flash-Next section) and GLM-5.3-Flash EXL3 3.05 bpw (the GLM-5.3-Flash section). A wider edit window or a stronger edit than the tuned one degrades unrelated text when the gate fires; other models, depths and quantization formats need their own sweep (see "Running the sweeps"). The openings are English and short; the second clamp degrades the text quickly.
* Tensor parallelism: checked at 4 ranks (`test_steer_model` on the 27B, Flash-Next and GLM-5.3-Flash; on the 27B the 56 + 56 sets give the single-GPU gate and clamp results: gate fired on 0.84 of the targets and 0.05 of the controls, stock openings 0.73 unprobed and 0.16 with the clamp). 2 ranks have not been run.
