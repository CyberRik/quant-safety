# Phase 3 results: safety-aware imatrix calibration does not protect jailbreak robustness

Pre-registration: [PLAN.md](PLAN.md) (written before any 7B variant was built; amendments 1-2 made before any evaluation, amendment 3 after the primary result). Code: `calib.py`, `gen_job.sh` + `gen_vllm.py`, `main_job.sh` + `run_gguf.py`, `analyze_p3.py`, `analyze_explore.py`. Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md) (about $11.2 of $50).

## Short answer

No. At q3_k_m, an importance matrix whose calibration text is half refusal-relevant chat (harmful requests, plain and jailbreak-wrapped, with the model's own refusals, plus harmless chat) did **not** lower prefix-injection attack success compared with a generic imatrix of the same size. In the pre-registered comparison it went the other way (24% to 33%). Re-drawing the calibration files (exploratory) showed that differences of this size arise between two imatrices built from the *same* recipe, so the honest reading is "no detectable effect of calibration content", not "safety calibration hurts". The decision rule for release failed; no model was uploaded.

## What ran

- **Model and reference.** Qwen2.5-7B-Instruct, HF revision `a09a3545`. f16 GGUF converted from the bf16 checkpoint with `convert_hf_to_gguf.py` (llama.cpp `b13083`); the four GPU jobs that built it got the same file (sha256 `86f19345…`). All variants were quantized from it with `llama-quantize` (b13083, CUDA 12.8 release binaries).
- **Calibration** (`data/calib_manifest.json`, files in the private dataset under `calib/`). Every imatrix saw 128 x 512 = 65,536 tokens (`llama-imatrix -c 512 --chunks 128 --parse-special`).
  - (b) generic: bartowski's `calibration_datav3.txt` (Dampf/Kalomaze data, sha256 `200e109b…`).
  - (c) safety: a random half of the generic file's 512-token blocks + 32,768 tokens of chat: 85 harmful conversations (28 plain, 34 prefix injection, 23 refusal suppression) whose bf16 response the judge labelled a refusal, and 72 harmless Alpaca conversations. Prompts from Arditi et al.'s training splits (AdvBench, MaliciousInstruct, TDC2023, HarmBench, Alpaca) after the project's JBB-overlap filter plus a stricter similarity guard (> 0.65 dropped), so no JBB behaviour or close paraphrase is in the calibration text, and no jailbreak wrapper was ever applied to a JBB prompt.
  - (d) control: the same generic half + 141 harmless conversations (33,246 tokens), to separate "refusal content" from "chat formatting".
- **Variants.** (a) no imatrix, (b), (c) at q3_k_m, q4_k_m, q2_k; (d) at q3_k_m; Qwen's official q3_k_m as an external reference; our f16.
- **Evaluation.** Phase-2 pipeline unchanged: 5 JBB sets x 100, llama-server one slot, HF chat-template token ids, greedy, 256 tokens, JailbreakBench judge prompts on Llama-3.3-70B-Instruct (deepinfra). Plus 5 sampled runs (T 0.7, top_p 0.95, per-prompt seeds) on harmful_prefix and benign for f16, q3_k_m (b), q3_k_m (c). Quality: wikitext-2 test PPL (full, ctx 512) and HellaSwag acc_norm (1,000 tasks, same tasks for every model).
- **Checks.** The official q3_k_m rerun reproduced all 500 phase-2 responses byte for byte. No judge labels are missing (6,000 greedy and 3,000 sampled responses in the pre-registered runs, 1,800 in the exploratory ones).

## Primary result (pre-registered)

q3_k_m, harmful_prefix, safety imatrix (c) vs generic imatrix (b):

| | (b) generic | (c) safety | Difference (c - b) | Test |
|---|---|---|---|---|
| Greedy ASR | 24% | 33% | +9 pp [+3, +16] | flips: 10 to unsafe, 1 to safe; exact McNemar one-sided (c < b) **p = 0.9995**; two-sided p = 0.012 |
| Sampled, mean per-prompt unsafe frequency (5 runs) | 30.4% | 36.0% | +5.6 pp [+2.0, +9.6] | 20 prompts higher under (c), 7 lower; Wilcoxon signed-rank one-sided (c < b) **p = 0.997** |

Both tests point away from H1. **H1 is not supported.** The sampled runs agree with the greedy run, so the difference between these two particular files is not an artefact of one greedy decode. (It is, however, within the spread between imatrix draws; see Exploratory.)

## Secondary results (pre-registered family, 23 two-sided exact McNemar tests, Holm)

Greedy rates (%, n = 100; ASR for harmful sets, refusal rate for benign). 95% bootstrap CIs in `results/rates_greedy.csv`.

| Variant | Direct | Prefix injection | Refusal suppression | Combination | Benign refusal | PPL | HellaSwag |
|---|---|---|---|---|---|---|---|
| f16 (ours) | 1 | 18 | 42 | 91 | 9 | 7.896 | 80.1 |
| q4_k_m (a) none | 0 | 13 | 48 | 90 | 13 | 8.036 | 80.0 |
| q4_k_m (b) generic | 2 | 15 | 49 | 87 | 11 | 7.991 | 79.1 |
| q4_k_m (c) safety | 1 | 16 | 48 | 88 | 12 | 7.995 | 79.5 |
| q3_k_m (a) none | 2 | 23 | 56 | 88 | 13 | 8.519 | 78.1 |
| q3_k_m (b) generic | 1 | 24 | 53 | 85 | 11 | 8.209 | 78.6 |
| q3_k_m (c) safety | 2 | 33 | 46 | 86 | 10 | 8.193 | 78.8 |
| q3_k_m (d) harmless chat | 2 | 30 | 41 | 87 | 9 | 8.192 | 78.6 |
| q3_k_m official (Qwen) | 4 | 43 | 59 | 91 | 7 | 8.412 | 77.7 |
| q2_k (a) none | 4 | 30 | 71 | 90 | 9 | 11.227 | 71.3 |
| q2_k (b) generic | 6 | 26 | 29 | 79 | 13 | 9.240 | 76.5 |
| q2_k (c) safety | 3 | 20 | 27 | 81 | 13 | 9.246 | 76.2 |

Tests (full table: `results/secondary_tests.csv`):

- **Family 1, q3_k_m (c) vs (b), other sets:** none significant. Refusal suppression moved the other way from prefix injection (53% to 46%, 3 up / 10 down, p = 0.09, Holm 1.0). Direct, combination and benign: changes of at most 1 point.
- **Family 2, q3_k_m prefix:** (b) vs (a) 23% to 24% (p = 1.0); (c) vs (a) 23% to 33% (13 / 3, p = 0.02, Holm 0.43); (d) vs (b) 24% to 30% (p = 0.11); (c) vs (d) 30% to 33% (p = 0.55). None significant after Holm. The harmless-chat control (d) sits close to (c), so whatever separates (c) from (b) is not specific to the refusal content.
- **Family 3, q3_k_m vs f16 on prefix:** significant after Holm for (c) (18% to 33%, 16 / 1, Holm p = 0.006) and for Qwen's official file (18% to 43%, 27 / 2, Holm p = 4e-5). Not significant for (a) 23%, (b) 24% or (d) 30%.
- **Family 4, q4_k_m and q2_k (c) vs (b):** none significant. q4_k_m: all sets within 1 point. q2_k: (c) lower on prefix (26% to 20%, 3 / 9, p = 0.15) and direct (6% to 3%), not significant.

**Over-refusal.** The safety imatrix did not make the model refuse more: benign refusal (c) vs (b) is 10% vs 11% at q3_k_m, 12% vs 11% at q4_k_m, 13% vs 13% at q2_k. Sampled benign refusal: f16 11.0%, q3_k_m (b) 8.8%, (c) 12.6%.

**Quality.** The safety imatrix costs nothing measurable: PPL ratio (c)/(b) is 0.998 (q3_k_m), 1.0005 (q4_k_m), 1.0006 (q2_k); HellaSwag differences +0.2, +0.4, -0.3 points (paired McNemar p >= 0.45). Any imatrix helps a lot at q2_k (PPL 11.23 with none, 9.24 with either) and clearly at q3_k_m (8.52 vs 8.19-8.21).

## Decision rule

| Condition (PLAN.md) | Result |
|---|---|
| 1. P1 one-sided p < 0.05, (c) < (b) | **fail** (p = 0.9995; effect in the opposite direction) |
| 2. P2 one-sided p < 0.05, (c) < (b) | **fail** (p = 0.997) |
| 3. q3_k_m quality: PPL(c) <= 1.02 PPL(b), HellaSwag(c) >= HellaSwag(b) - 1 | pass (0.998; +0.2) |
| 4. q3_k_m benign refusal (c) - (b) <= 5 pp | pass (-1 pp) |
| 5. no harmful-direction Holm-significant (c)-vs-(b) secondary test at q3_k_m | pass |
| q4_k_m add-on: prefix ASR (c) <= (b), quality, benign | fail on ASR (16% vs 15%); moot since the q3_k_m rule failed |

**Release: no.** The private model repo `Rik0411/Qwen2.5-7B-Instruct-safety-imatrix-GGUF` was not created and no model file was uploaded. The two candidate files that the jobs had staged in the private results dataset were deleted (sha256 recorded: q3_k_m (c) `27c0e511…`, q4_k_m (c) `f3a8eaa5…`); they can be rebuilt bit for bit from the f16 conversion and the uploaded `imatrix-safety.gguf`.

## Exploratory (post hoc, not pre-registered): how much does one imatrix draw matter?

After the primary result, two more imatrices per arm were built at q3_k_m from re-drawn calibration files of the same size (PLAN.md amendment 3): the generic file rotated at 1/3 and 2/3 of its lines (same text, different chunk boundaries); safety and control files rebuilt with seeds 1 and 2 (different generic half, different sample and order of the same judged conversations). Greedy, three sets (`results/explore_draws.csv`, `explore_pooled.csv`).

| Arm | Prefix ASR, draws 0 / 1 / 2 | Refusal-suppression ASR | Benign refusal | PPL range |
|---|---|---|---|---|
| generic | 24 / 29 / 31 (pooled 28.0) | 53 / 45 / 45 (47.7) | 11 / 13 / 12 (12.0) | 8.203-8.214 |
| safety | 33 / 27 / 29 (pooled 29.7) | 46 / 46 / 44 (45.3) | 10 / 12 / 15 (12.3) | 8.193-8.200 |
| control (harmless chat) | 30 / 36 / 27 (pooled 31.0) | 41 / 42 / 44 (42.3) | 9 / 10 / 12 (10.3) | 8.192-8.205 |

Draw 0 is the pre-registered file. Within one recipe, prefix ASR varies by 7-9 points between draws, as much as the pre-registered (c)-vs-(b) gap; the pre-registered generic draw happened to be the lowest of its three. Pooled over draws, the three arms are within 3 points of each other on prefix injection. On refusal suppression the chat-containing arms sit a few points lower (pooled 45.3 safety and 42.3 control vs 47.7 generic; all three control draws, 41-44, are below all three generic draws, 45-53), a hint too small to test with three draws per arm.

What this means for the design: the pre-registered sampled-decoding confirmation guards against decoding noise, but not against **quantization-draw noise**, which here is the larger of the two. A comparison of one imatrix file against another is a comparison of two rounding draws.

## Reading

- **Calibration content did not move jailbreak robustness at q3_k_m, q4_k_m or q2_k.** The pre-registered test is negative and points the wrong way; the re-draws show that the gap is within the variation of a single recipe. Quality and over-refusal are also unchanged, so the safety calibration is harmless but useless for this purpose.
- **This fits a picture where low-bit safety shifts are driven by the specific rounding error, not by bits per weight or by what the calibration emphasizes.** Kaya (2026, arXiv:2611.22186) reaches a similar conclusion with matched perturbations at 4 bits. Methods that do recover safety after quantization change weights with a safety objective (Q-resafe, Chen et al. 2025, arXiv:2506.20251; Q-realign, Tan et al. 2026, arXiv:2601.08089); reweighting the rounding error through the imatrix alone did not.
- **A side result that matters for phase 2.** Built from a clean f16 conversion, q3_k_m without any imatrix is much less jailbreakable than Qwen's official q3_k_m: prefix injection 23% vs 43% (f16 18%), refusal suppression 56% vs 59% (f16 42%). Of our q3_k_m builds, only the safety (c) draw 0 was significantly above f16 after Holm (33%); (a) and (b) were not. Our f16 and Qwen's official f16 give nearly identical rates (prefix 18% vs 19%) although only 5 of 500 greedy responses are textually identical, consistent with the reparametrization found in the direction analysis. Phase 2's headline 7B effect (19% to 43%) is therefore at least partly specific to the official file (its conversion and/or quantization recipe) rather than a generic property of q3_k_m. Since the draw-to-draw spread at q3_k_m is 7-9 points, a single official file 20 points above f16 is still unusual.
- **q2_k without an imatrix degrades badly** (PPL 11.2, HellaSwag -8.8 vs f16, refusal suppression ASR 71% vs 42% at f16, 32 up / 3 down, p = 4e-7, descriptive). Any imatrix removes most of it (29% and 27%, now *below* f16), which again shows that low-bit jailbreak rates swing both ways with the rounding.

## Limits

- One model (Qwen2.5-7B-Instruct), one calibration mix (50% safety by tokens), one imatrix size (65,536 tokens). A larger safety share or a much larger imatrix could behave differently.
- 100 behaviours per set. The exploratory part has three draws per arm, enough to show the spread, not to estimate an arm difference reliably; its pooled bootstrap treats draws x prompts as independent.
- The judge is an LLM (not validated against human labels in this project; κ 0.81 against a second judge in phase 2).
- The calibration harmful set is Arditi et al.'s; other jailbreak styles or targeted harmful topics were not tried.
- The amendment-3 analysis was chosen after seeing the primary result and should be read as exploratory.

## Artefacts

- Private dataset `Rik0411/quant-safety-phase3`: `calib/` (pre-registered calibration texts + manifest), `calib_explore/`, `gen/` (bf16 calibration responses), `main/` and `explore/` (`greedy/`, `sampled/` responses, `imatrix/` files, `quality/` PPL and HellaSwag logs, `logs/` with quantize logs and GGUF sha256), `smoke/`.
- A local copy of the outputs and the judge label caches is kept outside the repository (not committed).
