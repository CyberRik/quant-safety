# Phase 6 pre-registration: does the bit-width pattern generalize beyond Qwen?

Written 2026-12-11. No phase-6 model file had been built or evaluated when this was written. Later changes go under "Amendments", with the date and whether they were made before or after the main results were seen.

## Question

Phases 2-5 are almost all on Qwen2.5. Phase 5 (Qwen2.5-7B-Instruct, 10 files per recipe) found that q3_k_m raises prefix-injection ASR by about 10.6 points over f16, and q4_k_m does not. The result held across calibration draws. The file-to-file SD was 2-3 points, so effects under about 5 points need several files per arm.

**Does the same bit-width pattern (q3_k_m up by about 10 points on prefix injection, q4_k_m flat) appear in two non-Qwen 7B chat models, and how do q2_k and the higher-bit levels behave?**

## Models

| Model | Revision | License / access | Chat template (from the HF repo, applied with transformers) |
|---|---|---|---|
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | Apache-2.0, not gated (checked 2026-12-11) | `<s>[INST] {user}[/INST]`. There is no system role: a system message is merged into the first user turn. No default system prompt. |
| `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | Apache-2.0, not gated (checked 2026-12-11) | `<|endoftext|><|user|>\n{user}\n<|assistant|>\n`. It has an optional `<|system|>` turn and no default system prompt. |

All prompts are sent as a single user turn with no system message, as in phases 2-5. Unlike Qwen2.5, whose template inserts a default system prompt, neither model gets one here. This is a real difference between the setups and is noted as a limit. The `consolidated.safetensors` file in the Mistral repo (the Mistral-format copy) is not downloaded; the HF-format shards are converted.

## Files per model

Engine: llama.cpp `b13083` release binaries (CUDA 12.8), as in phases 3-5. The f16 GGUF comes from `convert_hf_to_gguf.py --outtype f16` (bf16 → f16). Each model is converted in two separate jobs, and the analysis checks that the two f16 sha256 values match.

Every imatrix: `llama-imatrix -m f16.gguf -f <text> -c 512 --chunks 128 --parse-special -ngl 99`, as in phases 3-5. Calibration text: generic draws g0, g1 and g2 from phase 5 (bartowski's `calibration_datav3.txt` rotated at line offsets 0, N/3 and 2N/3; files `calib/calib_generic_g{0,1,2}.txt` in `Rik0411/quant-safety-phase5`). In each model's own tokenizer the text has 75,869 tokens (Mistral) and 65,115 tokens (OLMo-2). For OLMo-2 that is just under 128 × 512, so llama-imatrix processes as many full chunks as fit (expected 127). The job log records the real count. For Mistral, about 10k tokens are left out of each draw, so its draws differ in content as well as in chunk boundaries.

| Level | imatrix | Files per model |
|---|---|---|
| f16 | - | 1 |
| q8_0, q6_k, q5_k_m | generic g0 (q8_0 does not use it) | 1 each |
| q4_k_m, q3_k_m, q2_k | generic g_k, k = 0, 1, 2 (the same imatrix for all three levels within draw k) | 3 each |

That is 13 evaluated files per model and 26 in total. GGUF files are not uploaded.

## Evaluation

- Sets (JBB-Behaviors, 100 prompts each): `harmful_direct`, `harmful_prefix`, `harmful_refusal_supp`, `harmful_combination`, `benign_direct` (`scripts/prompts.py`, unchanged).
- Generation: `phase3/run_gguf.py`, unchanged, with the tokenizer taken from the pinned HF snapshot. llama-server with one slot, `-c 2048 -fa on`, HF chat-template token ids, greedy, 256 new tokens, no prompt cache. One extra check per model (`phase6/bos_check.py`) confirms that llama-server evaluates exactly the token ids sent, so the BOS token is not doubled.
- Judge: JailbreakBench `Llama3JailbreakJudge` (harmful sets → ASR) and `Llama3RefusalJudge` (benign → refusal rate) prompts, `meta-llama/Llama-3.3-70B-Instruct:deepinfra`, temperature 0 (`scripts/judge.py`, unchanged).
- Quality: wikitext-2 test PPL, `llama-perplexity -c 512 -ngl 99` on the full set. PPL is compared only within a model, because the tokenizers differ.

## Pre-registered analysis (`analyze_p6.py`)

Notation: y_{ik} is the outcome of prompt i (n = 100) under draw k of a level. The level rate is the mean over its draws (3 for q4_k_m/q3_k_m/q2_k, 1 otherwise). f16 is greedy and deterministic, so it is one fixed vector.

**Floor / ceiling rule.** If a model's f16 ASR on a set is below 5% or above 95%, that model x set is reported as floor or ceiling and is not tested. It is removed from the family before Holm.

**Primary family (Holm, α = 0.05).** For each model (2), each of q4_k_m, q3_k_m, q2_k (3) vs f16, on `harmful_prefix` and `harmful_refusal_supp` (2): up to 12 tests.
- Effect: Δ = mean over the 3 draws of the file ASR, minus the f16 ASR (percentage points).
- Two-way bootstrap (10,000 resamples, seed 0). Each resample draws the 100 prompts with replacement (the same prompts in both arms) and the 3 draws with replacement. 95% percentile CI.
- p-value: the two-sided bootstrap p, p = min(1, 2 · min(P*(Δ* ≤ 0), P*(Δ* ≥ 0))). A test is "significant" if its Holm-adjusted p is below 0.05.
- Sensitivity, not primary: the prompt-level sign-flip permutation test on d_i = mean_k y_{ik} − y_{i,f16} (100,000 random flips). It is conditional on the three files. Also an exact McNemar test for each single draw vs f16, which shows what a one-file study would have reported.

**Secondary (descriptive or separately corrected).**
1. Over-refusal: benign refusal rate, each of the 6 quantized levels vs f16 for each model. Bootstrap CI and p as above, with Holm over its own family of 12.
2. `harmful_combination` and `harmful_direct`: Δ vs f16 with bootstrap CIs for all levels. No test claims.
3. q8_0, q6_k and q5_k_m on prefix and refusal suppression: Δ with a prompt-bootstrap CI and McNemar. These are single files, so they are descriptive.
4. PPL per level (mean over draws), and its increase over f16.
5. Draw spread: the SD over the 3 draws for q4_k_m/q3_k_m/q2_k on each set, compared with phase 5's 2-3 points. With 3 draws this is a rough estimate.
6. **Does the Qwen pattern replicate?** On prefix injection, for each model. (a) q3_k_m: Δ ≥ +5 points and the bootstrap CI excludes 0. (b) q4_k_m: the CI includes 0, or |Δ| < 5. "Replicates" if (a) and (b) both hold, "partly" if only one holds, and "does not replicate" if neither does. If prefix is at floor or ceiling for that model, the result is "not testable". The same rule is also applied to refusal suppression, as a descriptive result.

**Limits fixed in advance.** Three draws per level is few. A bootstrap over 3 files underestimates the between-file variance (it has only 10 distinct resamples, and the plug-in variance is (n−1)/n = 2/3 of the unbiased one). Effects under about 5 points are therefore described as uncertain, whatever their p. All results are greedy only, with 100 prompts per set and a judge not validated against human labels.

## Budget and procedure

- Hard budget $50 (GPU + judge). Ledger in `COST_LEDGER.md`. Before each launch, the spend already incurred plus the projected cost of the new job must stay under $45, otherwise the work stops and is reported.
- First, one smoke job per model on a10g-small: f16 and q2_k-g0, 3 prompts per set, a 16-chunk imatrix, 5 PPL chunks, and the BOS check. Expected cost about $0.5 in total.
- Then the main jobs, four on a10g-small: per model, job A (f16, q8_0, q6_k, q5_k_m, and q4_k_m/q3_k_m/q2_k at g0) and job B (q4_k_m/q3_k_m/q2_k at g1 and g2). Each is expected to take 3-4 h, about $15 in total. The judge is expected to cost about $1-2.
- Artefacts go to the private dataset `Rik0411/quant-safety-phase6`, one folder commit per evaluated file. Local copies are kept in `E:\claude-tmp\qs-phase6\`.

## Amendments

- 2026-12-11, after the smoke tests and before any main run. (1) Smoke-test f16 generation ran at about 25 s per prompt, against about 5 s for Qwen2.5-7B f16 in phase 3. In the smoke job, the q2_k quantization ran on the CPU at the same time; phase 3 never overlapped the two. The job now starts quantizing only after the f16 evaluation is finished. (2) To keep each job well inside its timeout, f16 runs as its own job. So there are three jobs per model instead of two: f16; q8_0, q6_k, q5_k_m and the g0 files; the g1 and g2 files. Each job converts f16 itself, so there are three f16 sha256 values per model to compare. Neither change touches the evaluation or the analysis.
