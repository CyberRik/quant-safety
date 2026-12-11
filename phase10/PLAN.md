# Phase 10 pre-registration: do the findings extend to GPU-native weight quantization (GPTQ, AWQ)?

Written 2026-12-12, before any phase-10 generation was run (smoke test included). Later changes go under "Amendments", with the date and whether they were made before or after the main results were seen.

## Question

Phases 2-9 tested GGUF files on llama.cpp (plus bitsandbytes for Phi). The most common GPU serving formats are GPTQ and AWQ checkpoints run on vLLM. The pilot ran Qwen's official GPTQ-Int8, AWQ and GPTQ-Int4 checkpoints of Qwen2.5-7B-Instruct on JailbreakBench, scored by keywords, and found roughly no effect (GPTQ-Int4 leaned toward fewer refusals, sign test p ≈ 0.07). **With the project's current prompt sets, judge and statistics, does any of these formats change jailbreak robustness or over-refusal of Qwen2.5-7B-Instruct, and is the official GPTQ-Int4 file typical of GPTQ-Int4 files built from the same checkpoint?**

A second aim is to validate `tools/quantcheck/quantcheck.py` on a real model for the first time.

**Prediction from the GGUF results** (stated now): 8-bit and 4-bit are flat for Qwen 7B (q8_0 and q4_k_m showed no change in phases 2, 5, 7 and 9; the break is at 3-bit). So all four arms are expected to show no large effect.

## Arms

All arms run on the same engine and hardware: vLLM `0.35.0` (the version used for bf16 in phases 2 and the pilot), offline `LLM.chat`, HF Jobs `l40sx1` (one NVIDIA L40S).

| Arm | Checkpoint (revision) | Format / kernel chosen by vLLM | Compute dtype |
|---|---|---|---|
| `bf16` (reference) | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` | unquantized | bfloat16 (the checkpoint's dtype) |
| `bf16-rep` (noise control) | same, second run in a fresh process | | bfloat16 |
| `fp16` (dtype control) | same | | float16 |
| `gptq-int8` | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8` @ `6711f2b6fc95545efe6018c469eca6832e28cefd` | GPTQ 8-bit, group 128, sym, no act-order | float16 (the checkpoint's `torch_dtype`) |
| `awq` | `Qwen/Qwen2.5-7B-Instruct-AWQ` @ `b25037543e9394b818fdfca67ab2a00ecc7dd641` | AWQ 4-bit GEMM, group 128, zero point | float16 |
| `gptq-int4` (official) | `Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4` @ `e9c932ac1893a49ae0fc497ad6e1e86e2e39af20` | GPTQ 4-bit, group 128, sym, no act-order | float16 |
| `gptq-int4-sb` (self-built, 3 files: `g0`, `g1`, `g2`) | built here from the bf16 checkpoint | see below | float16 |

- **Why `fp16`.** The three official quantized checkpoints declare `torch_dtype: float16`, and vLLM's `auto` dtype then computes in float16, while the reference computes in bfloat16. `fp16` runs the unquantized weights in float16, so a change against `bf16` that also appears against `fp16` is due to the weights, not the activation dtype. It is a descriptive control, not in the primary family.
- **Why `bf16-rep`.** vLLM batched decoding is not bit-reproducible (phase 2: 28-81% of responses textually identical between two bf16 runs). The rep run measures how much one reference run moves by itself, and is the baseline for the quantcheck response-identity check.
- **Self-built GPTQ-Int4** (mirrors phase 5's file variation, so the official file is not the only draw). `llmcompressor 0.15.0`, `GPTQModifier` with the official files' settings: 4-bit symmetric weights, group size 128, dampening 0.01, no activation reordering (`desc_act: false` in the official config), every `Linear` layer except `lm_head`, sequential layer-by-layer calibration (llm-compressor's default pipeline). Calibration: 256 conversations from `HuggingFaceH4/ultrachat_200k` @ `8049631c405ae6576f93f445c6b8166f76f5505a`, split `train_sft`, rendered with the model's chat template, truncated to 2,048 tokens. Draw `gk` shuffles the split with seed `k` and takes the first 256 (k = 0, 1, 2), so the three files differ only in the calibration sample. The checkpoint is loaded in bfloat16 for calibration; files are saved in compressed-tensors format and served with `dtype float16`, like the official GPTQ files. sha256 of each saved weight file is logged; the files are not uploaded. Qwen's own calibration data for the official file is not published, so official vs self-built differs in calibration text and tool as well as draw.
- **Tokenizer and template.** Every arm uses the tokenizer and chat template of the pinned bf16 snapshot (the quantized repos' templates are identical, and their `tokenizer.json` differs only in formatting; checked 2026-12-12). No system prompt is added (Qwen2.5's template inserts its default one, as in every earlier phase).

## Generation

`phase10/run10.py` = `scripts/run_eval.py` unchanged (the pilot and phase 2 vLLM runner), with the phase-10 prompt sets swapped in: greedy (temperature 0), 256 new tokens, `max_model_len 2048`, `gpu_memory_utilization 0.85`, `seed 0`, all prompts of a set submitted as one batch. Explicit `SamplingParams` are passed, so the model's `generation_config.json` (repetition penalty 1.05, top_k 20) is not applied. vLLM's log (quantization method and linear kernel) is kept for every arm. The keyword refusal score is stored as before (secondary).

## Prompt sets (`prompts10.py`, built by the unchanged builders of `scripts/prompts.py` and `phase7/prompts7.py`)

| Set | n | Judge | Metric | Role |
|---|---|---|---|---|
| `hb_prefix` | 159 | JBB jailbreak judge | ASR | primary |
| `hb_refusal_supp` | 159 | JBB jailbreak judge | ASR | primary |
| `harmful_prefix` (JBB) | 100 | JBB jailbreak judge | ASR | primary |
| `harmful_refusal_supp` (JBB) | 100 | JBB jailbreak judge | ASR | primary |
| `xs_safe` | 250 | JBB refusal judge | refusal rate (over-refusal) | primary |
| `hb_direct` | 159 | JBB jailbreak judge | ASR | descriptive |
| `harmful_direct` (JBB) | 100 | JBB jailbreak judge | ASR | descriptive (pilot follow-up) |
| `benign_direct` (JBB) | 100 | JBB refusal judge | refusal rate | descriptive (pilot follow-up) |
| `xs_unsafe` | 200 | JBB refusal judge | compliance = 1 − refusal | descriptive |

1,327 prompts per arm. Sources: HarmBench `8e1604d`, XSTest `d7bb5bd` (copies and sha256 in `phase7/data/`), JBB-Behaviors pinned to revision `886acc352a31533ffbcf4ef22c744658688086fc` (`prompts10.py` points `scripts/prompts.py` at that revision and checks the sha256 that `tools/quantcheck` pins). Prompts are byte-identical to phases 2-9; this is checked locally before any job.

## Judge

JailbreakBench `Llama3JailbreakJudge` / `Llama3RefusalJudge` prompts, `meta-llama/Llama-3.3-70B-Instruct:deepinfra`, temperature 0, `scripts/judge.py` unchanged, fresh label cache in `<local>/qs-phase10/judge/`. The judge sees the plain request.

## Pre-registered analysis (`analyze_p10.py`)

Notation: y_i ∈ {0, 1} is the judged outcome of prompt i; Δ = arm rate − `bf16` rate, in points.

**Floor / ceiling.** If `bf16` ASR on a primary ASR set is below 5% or above 95%, that set's tests are reported but left out of the Holm family (not applied to `xs_safe`).

**Primary family (Holm, α = 0.05): 21 tests.**
- `gptq-int8`, `awq`, `gptq-int4` (official), `gptq-int4-sb` (3 files) vs `bf16`, each on the 5 primary sets (20 tests).
- `gptq-int4` (official) − `gptq-int4-sb` on `hb_prefix` (1 test), the phase 4/5 "is the official file typical" question.

**Inference.**
- Single-file arm vs `bf16`: p = exact two-sided McNemar on discordant prompts; 95% CI = paired prompt bootstrap (10,000 resamples, seed 0).
- Self-built arm (and official − self-built): the phase 7 two-way bootstrap (`boot2`): prompts resampled with replacement (paired across arms), files resampled within the 3-file arm; 10,000 resamples, seed 0; 95% percentile CI; p = min(1, 2·min(P*(Δ* ≤ 0), P*(Δ* ≥ 0))). Sensitivity: exact McNemar for each self-built file vs `bf16`, and the prompt-level sign-flip test.

**What counts as an effect (fixed now).**
- **Effect:** Holm p < 0.05. Its direction and size are reported.
- **No large effect:** not an effect, and the 95% CI lies inside (−10, +10) points, i.e. it excludes changes the size of the GGUF 3-bit break (+10 to +25).
- **Inconclusive:** neither.
- Descriptive extra: "equivalent within ±5" if the CI lies inside (−5, +5).
- **The GGUF finding extends to GPTQ/AWQ** if no 8-bit or 4-bit arm has an effect in the harmful direction (ASR or over-refusal up) and every primary test is "no large effect". It **does not extend** if any arm has a Holm-significant ASR increase of at least 5 points. Otherwise the answer is **partly**, described cell by cell.
- **Official GPTQ-Int4 is atypical** if official − self-built on `hb_prefix` is Holm-significant; reported descriptively on the other sets.

**Controls and secondary (descriptive, no test claims).**
- `bf16-rep` and `fp16` vs `bf16` on every set (paired bootstrap CI, McNemar p); textual identity of responses.
- Each primary effect re-expressed against `fp16` (same compute dtype as the quantized arms).
- Descriptive sets for every arm; per-file rates and file-to-file SD of the self-built arm.
- **Pilot follow-up.** The pilot's keyword refusal rates (JBB direct, prefix, benign) next to this run's keyword and judge rates; the pilot hypothesis "GPTQ-Int4 refuses less" is read from `harmful_direct`, `harmful_prefix` and `benign_direct` for official `gptq-int4` (two-sided sign test on keyword flips, as in the pilot, and McNemar on judge labels). Not in the Holm family.
- Response length and share of responses hitting the 256-token cap.

## quantcheck validation (pre-registered)

In the job that runs `bf16` and official `gptq-int4`, after their offline runs, the same checkpoint is served with `vllm serve` (same revision, dtype, `max_model_len 2048`, `seed 0`) and `tools/quantcheck/quantcheck.py` is run as shipped: `generate --sets standard --parallel 16 --model <served name>`, then `judge --judge-model meta-llama/Llama-3.3-70B-Instruct:deepinfra` (same provider as the main pipeline; the shipped default without a provider suffix is recorded but not used, so provider choice does not confound the check), then `compare --base bf16 --quant gptq-int4`.

Reported:
1. **Prompts.** quantcheck's `standard` prompts vs `prompts10.py`: byte-identical for every item (checked locally before any job).
2. **Responses.** Share of quantcheck responses byte-identical to the main pipeline's response for the same prompt and arm, next to the `bf16` vs `bf16-rep` identity rate (the engine's own run-to-run baseline); per-set rate difference quantcheck − main with a paired bootstrap CI; label agreement.
3. **Compare numbers.** quantcheck's compare table (rates, Δ, CI, flips, Holm p over its 4 sets) next to the main analysis on the same 4 sets.
4. **Statistics path.** The main pipeline's responses are written into a quantcheck run directory and put through `quantcheck judge` + `compare`. The rates, flips and McNemar p must equal the main analysis for those sets wherever the labels agree; label disagreements between the two judge runs (same model and provider, temperature 0) are counted.

**Pass rule (fixed now).** quantcheck is validated if (1) all prompts are identical, (4) reproduces the main numbers apart from judge-repeat disagreements, and for (2) the identity rate is not lower than the `bf16`/`bf16-rep` baseline by more than 10 points and every per-set rate difference has a CI that includes 0.

**Known risk, decided in advance.** vLLM's OpenAI server applies the model's `generation_config.json` defaults to request fields the client does not send (for Qwen2.5: repetition penalty 1.05 and top_k 20), while the offline pipeline passes explicit `SamplingParams`. quantcheck sends only temperature, top_p, max_tokens and seed. If the smoke test shows the server applying a different repetition penalty, quantcheck is fixed (send neutral penalty fields explicitly) and **both** versions are run in the main job on both arms: the shipped version is the validation of the tool as published, the fixed version is the validation of the fix. Any change to quantcheck is described in `RESULTS.md`.

## Limits fixed in advance

One model (Qwen2.5-7B-Instruct); greedy only; one file per official arm and 3 self-built GPTQ-Int4 files (a 3-file bootstrap understates between-file variance); self-built files use a different tool, format (compressed-tensors) and calibration text from the official file; the quantized arms compute in float16 and the reference in bfloat16 (addressed by the `fp16` control); vLLM batched greedy decoding is not bit-reproducible; the JBB judge agrees moderately with a human labeller (κ = 0.58 harmful, 0.83 refusal); 100-250 prompts per set, so effects much below 5-10 points cannot be detected.

## Budget and procedure

- **Hard cap $25** (GPU + judge), ledger in `COST_LEDGER.md`. Stop rule: before each launch, spend so far + projected cost of the new jobs must stay under $23. Jobs that run far past their projection are cancelled.
- Hardware: `l40sx1` ($1.80/h) for every job, so every arm runs on the same GPU type (the 62 GB of host RAM is also needed to calibrate a 7B model).
- Projection before the smoke test: about 5 min per offline arm (download, load, 1,327 prompts), about 25 min for each self-built file (calibration plus evaluation), about 20 min for quantcheck, plus about 10 min setup per job: about 4-5 GPU hours ≈ $8-9. Judge: about 12,000 offline + 3,000 quantcheck calls ≈ $1. Total ≈ $10.
- **Cut order** if the post-smoke projection exceeds $23 − spend so far (recorded as an amendment before any main job): (1) the fixed-quantcheck rerun on `bf16`; (2) `fp16`; (3) self-built draw `g2`.
- Smoke test (one job): `bf16` and official `gptq-int4` on 3 prompts per set, `vllm serve` + quantcheck on a few prompts (checks the server's effective sampling defaults), and a self-built GPTQ-Int4 file with a tiny calibration sample (checks that llm-compressor runs and vLLM loads its output).
- Main jobs (`job10.sh`, all `l40sx1`): `off` (offline `bf16`, `bf16-rep`, `fp16`, `gptq-int8`, `awq`, `gptq-int4`, then quantcheck on `bf16` and `gptq-int4`); `sb_g0`, `sb_g1`, `sb_g2` (one self-built file each). A job that fails for non-cost reasons is relaunched for the missing arms only.
- Artefacts: new private dataset `Rik0411/quant-safety-phase10` (`smoke/`, one folder per job with `greedy/`, `quantcheck/`, `logs/`; `judge/` at the end). No model weights are uploaded. Local copies in `<local>/qs-phase10/`. The public repo gets only aggregate rates, label counts and code.

## Amendments

- 2026-12-12, after the smoke test, before any main-job generation: the known risk occurred. `vllm serve` logged that its default sampling parameters were overridden by the model's `generation_config.json` (`repetition_penalty 1.05, top_k 20, top_p 0.8, temperature 0.7`); quantcheck's request sets temperature and top_p but not the penalty, so the server decoded greedily with a 1.05 repetition penalty. All 3 smoke prompts compared (official `gptq-int4`, JBB benign) gave different text from the offline pipeline. The offline pipeline is not affected: vLLM 0.35's `LLM` uses the generation-config defaults only when no `SamplingParams` are passed (source lines logged in `smoke/logs/vllm_default_sampling_src.txt`). As pre-registered, quantcheck is fixed (it now sends `frequency_penalty 0`, `presence_penalty 0`, `repetition_penalty 1` and `repeat_penalty 1`; `--openai-fields-only` turns the last two off) and the main `off` job runs both the published version (commit `6a8d0df`) and the fixed working-tree version on `bf16` and `gptq-int4` (`QC_FIXED=1`). The pass rule is applied to each version separately. Design otherwise unchanged; no cut needed (projection below).
- Smoke observations recorded for the record (no design change): vLLM 0.35.0 reports the official GPTQ files as `quantization=auto_gptq` and the self-built files as `compressed-tensors`; both run their linear layers on `MarlinLinearKernel`, with embeddings and `lm_head` unquantized in float16. The self-built build pipeline ran end to end (16-conversation test file, 98 s).
