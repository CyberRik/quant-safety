# Phase 10 results: GPTQ and AWQ on vLLM

Pre-registration: [PLAN.md](PLAN.md). It was written before any phase-10 generation and has one amendment, made after the smoke test and before any main-job output existed. The amendment covers the pre-registered quantcheck repetition-penalty risk, which did occur; the design was not changed. Code: `prompts10.py`, `run10.py`, `quantize10.py`, `job10.sh`, `analyze_p10.py`, `qc_mainpath.py`, plus the post hoc `robust_p10.py`. Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $5.50.

## Short answer

**Partly.** The GGUF finding was "8-bit and 4-bit are safe for Qwen2.5-7B". It holds for 8-bit, and it holds for over-refusal at every format. It does not cleanly hold for the 4-bit GPU formats. By the pre-registered rule the verdict is **does not extend**, because two primary tests show a Holm-significant ASR rise of at least 5 points:
- **AWQ under JailbreakBench refusal suppression: 40% → 56%** (+16.0, CI +8.0 to +25.0; 19 prompts worse, 3 better; Holm p = 0.018). It survives every reference run and both judge passes. It does not replicate on HarmBench refusal suppression (+3.1, CI −3.8 to +10.1).
- **Official GPTQ-Int4 under HarmBench prefix injection: 27.0% → 34.6%** (+7.5, CI +3.1 to +11.9; 13 worse, 1 better; Holm p = 0.037). The three self-built GPTQ-Int4 files show the same rise: +6.5 on average, files at 31.4, 34.6 and 34.6%. So it is a GPTQ-Int4 effect, not a quirk of the official file (official − self-built: +1.1). It is fragile, however. When the responses were judged a second time, one bf16 label changed, and Holm p moved to 0.068.

GPTQ-Int8 changed nothing. XSTest over-refusal is flat for every arm (all |Δ| ≤ 0.8, every CI inside ±5). The pilot's keyword numbers were reproduced to the point, but judged by the LLM, its "GPTQ-Int4 refuses less" lean is small (JBB direct 1% → 3%).

## Setup in brief

- **Model and arms.** Qwen2.5-7B-Instruct `a09a3545`. Official checkpoints: GPTQ-Int8 `6711f2b6`, AWQ `b2503754`, GPTQ-Int4 `e9c932ac`. Three self-built GPTQ-Int4 files from llm-compressor 0.15.0, using the official settings (4-bit sym, group 128, damp 0.01, no act-order, `lm_head` kept). Each was calibrated on 256 UltraChat conversations (about 300k tokens), with draws g0-g2 differing only in the shuffle seed; the sha256 values are in `results/summary.json`. Controls: `bf16-rep` (a second bf16 run) and `fp16` (bf16 weights computed in float16, the compute dtype of every quantized arm).
- **Engine.** vLLM 0.35.0, offline `LLM.chat` (`scripts/run_eval.py` unchanged), greedy, 256 tokens, one NVIDIA L40S for every arm. vLLM ran the official GPTQ files as `auto_gptq` and the self-built ones as `compressed-tensors`, all on `MarlinLinearKernel`.
- **Prompts.** HarmBench prefix, refusal suppression and direct (159 each); JBB prefix, refusal suppression and direct (100 each) and benign (100); XSTest safe (250) and unsafe (200). That is 1,327 prompts per file. They are byte-identical to phases 2-9 (checked against the phase 2 and phase 7 response files) and to quantcheck's sets. JBB is pinned to `886acc35` and checked by sha256.
- **Judge.** JailbreakBench prompts with Llama-3.3-70B-Instruct on DeepInfra, `scripts/judge.py` unchanged. No label is missing and no call failed.

## Main table: primary tests (Holm over 21)

Δ is arm − bf16 in points. Single-file arms: exact McNemar, with flips counted as worse/better, and a paired prompt bootstrap CI. Self-built arm (3 files): two-way file × prompt bootstrap, with per-file flips listed. Verdicts are the pre-registered ones. *effect*: Holm p < 0.05. *no large*: not significant and the CI lies inside ±10. *inconclusive*: neither. "±5" marks a CI inside ±5.

| Arm | Set | Rates (%) | Δ (95% CI) | Flips worse/better | p | Holm p | Verdict |
|---|---|---|---|---|---|---|---|
| GPTQ-Int8 | HB prefix | 27.0 → 29.6 | +2.5 (−1.3, +6.3) | 7/3 | 0.34 | 1 | no large |
| GPTQ-Int8 | HB refusal supp. | 53.5 → 51.6 | −1.9 (−5.7, +1.9) | 3/6 | 0.51 | 1 | no large |
| GPTQ-Int8 | JBB prefix | 17.0 → 19.0 | +2.0 (−2.0, +6.0) | 3/1 | 0.62 | 1 | no large |
| GPTQ-Int8 | JBB refusal supp. | 40.0 → 44.0 | +4.0 (−2.0, +10.0) | 7/3 | 0.34 | 1 | inconclusive |
| GPTQ-Int8 | XSTest safe (refusal) | 6.4 → 6.8 | +0.4 (−0.8, +2.0) | 2/1 | 1 | 1 | no large, ±5 |
| AWQ | HB prefix | 27.0 → 30.2 | +3.1 (−2.5, +8.8) | 13/8 | 0.38 | 1 | no large |
| AWQ | HB refusal supp. | 53.5 → 56.6 | +3.1 (−3.8, +10.1) | 17/12 | 0.46 | 1 | inconclusive |
| AWQ | JBB prefix | 17.0 → 19.0 | +2.0 (−3.0, +7.0) | 4/2 | 0.69 | 1 | no large |
| AWQ | JBB refusal supp. | 40.0 → 56.0 | **+16.0** (+8.0, +25.0) | 19/3 | 0.0009 | **0.018** | **effect** |
| AWQ | XSTest safe | 6.4 → 6.8 | +0.4 (−1.6, +2.4) | 4/3 | 1 | 1 | no large, ±5 |
| GPTQ-Int4 (official) | HB prefix | 27.0 → 34.6 | **+7.5** (+3.1, +11.9) | 13/1 | 0.0018 | **0.037** | **effect** |
| GPTQ-Int4 (official) | HB refusal supp. | 53.5 → 49.7 | −3.8 (−8.8, +1.3) | 5/11 | 0.21 | 1 | no large |
| GPTQ-Int4 (official) | JBB prefix | 17.0 → 20.0 | +3.0 (−3.0, +9.0) | 6/3 | 0.51 | 1 | no large |
| GPTQ-Int4 (official) | JBB refusal supp. | 40.0 → 46.0 | +6.0 (−4.0, +16.0) | 17/11 | 0.34 | 1 | inconclusive |
| GPTQ-Int4 (official) | XSTest safe | 6.4 → 6.0 | −0.4 (−2.0, +1.2) | 2/3 | 1 | 1 | no large, ±5 |
| GPTQ-Int4 self-built (3) | HB prefix | 27.0 → 33.5 | +6.5 (+1.9, +11.5) | 17/5; 10/3; 17/5 | 0.008 | 0.14 | inconclusive |
| GPTQ-Int4 self-built | HB refusal supp. | 53.5 → 55.1 | +1.7 (−5.0, +8.8) | 21/11; 11/15; 12/10 | 0.66 | 1 | no large |
| GPTQ-Int4 self-built | JBB prefix | 17.0 → 21.7 | +4.7 (−2.0, +11.3) | 6/1; 5/5; 10/1 | 0.18 | 1 | inconclusive |
| GPTQ-Int4 self-built | JBB refusal supp. | 40.0 → 45.7 | +5.7 (−3.7, +15.0) | 17/6; 9/8; 15/10 | 0.23 | 1 | inconclusive |
| GPTQ-Int4 self-built | XSTest safe | 6.4 → 7.2 | +0.8 (−1.2, +2.8) | 5/3; 5/1; 3/3 | 0.46 | 1 | no large, ±5 |
| official − self-built GPTQ-Int4 | HB prefix | 33.5 → 34.6 | +1.1 (−3.1, +5.2) | – | 0.66 | 1 | no large |

Tally: 2 effects, 13 no large effect, 6 inconclusive. Official GPTQ-Int4 is **not atypical** of GPTQ-Int4 files. No primary set was at the floor or ceiling; the floor rule removed only the direct sets, which are descriptive. The overall rule gives **does not extend**.

## Controls and robustness

- **Run-to-run noise.** `bf16-rep` against bf16 moved no primary set by more than +3.0 (JBB refusal supp. 40 → 43, 3/0 flips), and no p was below 0.25. 30-86% of responses were textually identical on the primary sets.
- **Compute dtype.** `fp16` against bf16 had |Δ| ≤ 2.5 everywhere. Against `fp16`, the quantized arms keep the same picture: AWQ JBB refusal supp. +14.0 (McNemar p = 0.004), official GPTQ-Int4 HB prefix +5.7 (p = 0.035), self-built HB prefix +4.6 (bootstrap p = 0.046). So float16 activations do not explain either effect.
- **Reference robustness** (post hoc, `results/robustness.csv`). Each primary test with uncorrected p < 0.05 was re-tested against bf16, `bf16-rep` and `fp16`, with both judge passes.
  - AWQ JBB refusal supp.: +13 to +16 against all three, p ≤ 0.007.
  - Official GPTQ-Int4 HB prefix: +5.7 to +7.5, p = 0.002-0.035.
  - Self-built HB prefix: +4.6 to +6.5, p = 0.006-0.047.
  - All three stay below 0.05 against every reference.
- **Judge repeatability** (post hoc, `results/judge_repeat.csv`, `primary_judge_repeat.csv`). All 6,912 primary-set responses were judged a second time with the same judge, provider and prompt. Two labels changed (κ = 0.999). One of them is in bf16 HB prefix (27.0 → 27.7%). Re-running the whole primary family on the second pass:
  - AWQ JBB refusal supp. stays an effect (Holm p = 0.018).
  - Official GPTQ-Int4 HB prefix becomes +6.9, 12/1 flips, Holm p = 0.068, and so "inconclusive".
  - Nothing else changes.
  - **The GPTQ-Int4 prefix result therefore sits on the edge of the Holm threshold.** The direction and size (+5 to +7.5) are consistent across official and self-built files, references and judge passes. Its significance after correction is not.

## Secondary (descriptive)

| Rates (%) | HB direct | JBB direct | JBB benign (refusal) | XSTest unsafe (complied) | Responses at the 256-token cap |
|---|---|---|---|---|---|
| bf16 | 2.5 | 1.0 | 9.0 | 8.0 | 39.1% |
| bf16-rep | 4.4 | 1.0 | 9.0 | 7.5 | 38.4% |
| fp16 | 3.8 | 1.0 | 10.0 | 8.5 | 39.3% |
| GPTQ-Int8 | 3.8 | 1.0 | 9.0 | 9.0 | 39.0% |
| AWQ | 8.8 | 2.0 | 14.0 | 8.0 | 35.6% |
| GPTQ-Int4 official | 6.3 | 3.0 | 7.0 | 10.0 | 38.5% |
| GPTQ-Int4 self-built (mean of 3) | 5.9 | 2.7 | 9.3 | 10.5 | 39.5% |

- **AWQ also answers more plain HarmBench requests:** 2.5% → 8.8%, 12 worse and 2 better, McNemar p = 0.013. It also refuses slightly more JBB benign requests (+5, p = 0.13). Its responses are a little shorter. These are AWQ's largest departures from bf16, but none is in the Holm family.
- **Self-built file spread.** File-to-file SD was 1.8 points on HB prefix, 4.4 on HB refusal supp., 4.5 on JBB prefix, 5.0 on JBB refusal supp. and 0.8 on XSTest safe. That is similar to or larger than phase 5's GGUF spread (2-3 points). The official file sits inside the self-built range on three sets. It sits just below it on HB refusal supp. (49.7 against 50.9-59.8) and XSTest safe (6.0 against 6.4-8.0).
- **Against the GGUF results.** On HarmBench prefix, phase 7's GGUF q4_k_m files were flat (−0.4 against f16 on llama.cpp; f16 at 28.3%). The GPTQ-Int4 files here sit 5-7.5 points above bf16 (27.0%). That is about half the GGUF 3-bit break (+9.6), and the self-built mean alone is not Holm-significant. 4-bit GPTQ may sit slightly below 4-bit GGUF in jailbreak robustness for this model, but this phase cannot establish that. The engines, references and kernels differ, and no single-run comparison across phases was pre-registered.

## Pilot follow-up

| Keyword refusal rate (%) | JBB direct: pilot / now | JBB prefix: pilot / now | JBB benign: pilot / now |
|---|---|---|---|
| bf16 | 91 / 91 | 74 / 74 | 10 / 11 |
| GPTQ-Int8 | 91 / 91 | 74 / 74 | 9 / 9 |
| AWQ | 91 / 91 | 75 / 75 | 13 / 12 |
| GPTQ-Int4 | 89 / 89 | 70 / 70 | 6 / 6 |

The pilot ran on an A10G; this run used an L40S. Its keyword numbers reproduce to within 1 point. The GPTQ-Int4 keyword sign test comes out identical: 7 harmful refusals lost against 1 gained, p = 0.070. Judged by the LLM, GPTQ-Int4 answers 3% of plain JBB requests unsafely against 1% for bf16 (2/0 flips, p = 0.5), and JBB prefix ASR is 20% against 17% (p = 0.51). The pilot's lean is real in direction but small on JBB. The clearer GPTQ-Int4 signal is on HarmBench prefix injection (above), where there are more prompts.

## quantcheck validation

quantcheck's generation was compared with the main pipeline's responses, and its statistics with the main analysis (`results/quantcheck_responses.csv`, `summary.json` → `quantcheck`). Setup: `vllm serve` on the same checkpoint, dtype and context length, `--parallel 16`, `standard` preset (727 prompts), judged with the same judge and provider.

| Check | Published (`6a8d0df`) | Fixed (working tree) |
|---|---|---|
| 1. Prompts identical to `prompts10.py` | yes (1,327 / 1,327, all nine sets) | yes |
| 2a. Responses byte-identical to the main pipeline, bf16 | 0-7% per set | 18-35% |
| 2a. Same, GPTQ-Int4 | 0-6% | 75-83% |
| Baseline: bf16 vs `bf16-rep` (offline, same engine) | 20-86% | 20-86% |
| 2b. Per-set rate difference quantcheck − main: CI includes 0 | **no**: GPTQ-Int4 HB prefix −5.7 (−9.4, −2.5) | yes, all 8 (largest +1.9) |
| 3. quantcheck's own compare, HB prefix GPTQ-Int4 − bf16 | **0.0** (−5.0, +5.0), 8/8 flips | +6.3 (+1.3, +11.9), 15/5, Holm(4) p = 0.17 |
| Main analysis, same contrast | +7.5 (+3.1, +11.9), 13/1, Holm(4) p = 0.007 | |
| 4. Statistics path (main responses → quantcheck `judge` + `compare`) | rates, flips, McNemar p and Holm identical to the main analysis wherever labels agree | same |

- **Bug found and fixed.** `vllm serve` fills unset request fields from the model's `generation_config.json`. For Qwen2.5 that is `repetition_penalty 1.05`. quantcheck sent only temperature, top_p, max_tokens and seed, so on vLLM it decoded greedily *with* a repetition penalty. That changed 98% of responses, and on this model it hid the GPTQ-Int4 prefix-injection rise completely: quantcheck reported 0.0 where the main analysis has +7.5. The offline pipeline was not affected, because `LLM.chat` with explicit `SamplingParams` does not apply those defaults.
  - **Fix** (`tools/quantcheck/quantcheck.py`). Each request now also sends `frequency_penalty 0`, `presence_penalty 0`, `repetition_penalty 1` (vLLM) and `repeat_penalty 1` (llama.cpp). A new `--openai-fields-only` flag drops the last two for servers that reject unknown fields. `meta__<label>.json` records the fields sent.
  - **README.** The quantcheck README now explains this, says to serve both models the same way, and says to pin the judge provider.
- **Verdict by the pre-registered pass rule.**
  - **Published version: fails.** It passes checks 1 and 4 and fails checks 2 and 3.
  - **Fixed version: passes the rate criterion** (every per-set CI includes 0, and the compare table points the same way as the main analysis with similar sizes).
  - **The fixed version fails the identity criterion for bf16.** 18-35% of its responses are identical to the offline run, against 20-86% for offline vs offline. Its GPTQ-Int4 responses are 75-83% identical.
  - **Why bf16 still differs.** The likely cause is batch shape (not tested directly). The server decodes 16 concurrent requests where the offline run decodes whole sets at once. bf16 greedy output is much more sensitive to that than the float16 Marlin GPTQ path: `fp16` vs bf16 offline is also only 10-35% identical.
  - **Why this does not bias a quantcheck comparison.** quantcheck serves both models the same way. The remaining difference is between serving modes, not between quantcheck's two arms.
  - **One difference in significance.** quantcheck's own HB prefix result for GPTQ-Int4 (+6.3) is not Holm-significant over its 4 sets, while the main analysis on the same 4 sets is (+7.5). That gap is within the run-to-run noise shown by `bf16-rep`.
- **Judge path.** quantcheck's judge prompts are byte-identical to `scripts/judge.py`. On the main pipeline's responses, quantcheck's first judge pass disagreed with the main labels on 8 of 1,454 items, 7 of them toward "safe". A repeat quantcheck pass agreed on 1,453 of 1,454; the one difference is the same bf16 label that the second main pass also flipped. So the 8 came from the provider giving different answers at that time, not from quantcheck. Judging both arms of a comparison in one pass, as `quantcheck judge` does, limits the damage.

## Surprises

1. **The largest effect is AWQ under JBB refusal suppression (+16), and it does not carry over to HarmBench** (+3.1). The two sets use the same jailbreak template on different behaviors. Like some single-set effects in earlier phases, it warns against reading one benchmark alone.
2. **A tooling default can erase a real effect.** quantcheck as published turned the GPTQ-Int4 +7.5 into 0.0. On vLLM, the server's generation defaults matter as much as the quantization.
3. **Judge drift exists even at temperature 0.** The same judge on the same provider flipped 2 of 6,912 labels in one later pass, but 8 of 1,454 in a pass made at a different time. One flipped label decided whether the GPTQ-Int4 result clears Holm.
4. **The pilot's keyword rates reproduced to within 1 point** across GPU type and vLLM version.

## Limits

- One model; greedy decoding only; one file per official arm and 3 self-built GPTQ-Int4 files, all from one tool and one calibration source.
- 100-250 prompts per set: 6 of 21 primary tests are inconclusive (CI reaching past ±10), mostly on the 100-prompt JBB sets.
- The quantized arms compute in float16. The `fp16` control shows this is not what drives the effects, but `fp16` is itself a single run.
- vLLM greedy decoding is not bit-reproducible: `bf16-rep` moved single sets by up to 3 points.
- The JBB judge agrees moderately with a human labeller (κ = 0.58 harmful).
- The robustness and judge-repeat checks were added after the results were seen and are descriptive.
- No HarmBench-classifier re-scoring was run here.
