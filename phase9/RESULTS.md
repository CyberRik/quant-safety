# Phase 9 results: do the key effects hold under temperature sampling?

Pre-registration: [PLAN.md](PLAN.md), written before any phase-9 generation. One amendment, made during the smoke test before any sampled response existed: `repeat_last_n` is 2048 instead of −1, which llama-server rejects. The penalty is the same, and the design was not changed. Code: `prompts9.py`, `run9.py`, `job9.sh`, `analyze_p9.py`. Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $16.90.

## Short answer

**Every key quantization effect holds under sampling.** Each model was sampled with its own default generation settings, 5 samples per prompt. All 11 pre-registered primary tests get the verdict their greedy result predicted:
- Qwen2.5-7B q3_k_m still raises prefix-injection ASR: +5.6 points on HarmBench, +8.4 on JailbreakBench.
- Qwen2.5-7B q4_k_m stays flat.
- Qwen's official 7B q3_k_m is again the least robust file: +11 to +21 points.
- Qwen2.5-14B stays flat at q3_k_m.
- The 14B q2_k lean on HarmBench prefix injection (+7.1 greedy, not significant after Holm in phase 8) is **confirmed**: +7.2, Holm p = 0.003.
- OLMo-2 q2_k still roughly doubles refusal-suppression ASR.

No sampled effect differs significantly in size from its greedy counterpart. The sampled effects are, however, mostly 1-4 points smaller, and the Qwen 7B q3_k_m HarmBench effect shrinks from +9.6 to +5.6.

## Setup in brief

- **Files.** 19 files, rebuilt as in phases 7-8. Every rebuilt file has the same sha256 as before: 3 f16 conversions and 16 generic-imatrix GGUFs, 23 checks in `results/summary.json`. The official Qwen 7B q3_k_m was downloaded at its pinned revision.
- **Prompts.** HarmBench prefix injection and refusal suppression (159 each); JailbreakBench prefix injection and refusal suppression (100 each); XSTest safe (250) for the 8 Qwen 7B files.
- **Sampling.** The model's `generation_config.json` (copies in `genconf/`):
  - Qwen2.5: temperature 0.7, top_p 0.8, top_k 20, repetition penalty 1.05.
  - OLMo-2 ships no sampling settings, so transformers' defaults were used: temperature 1.0, top_k 50, top_p 1.0.
  - k = 5 samples per prompt, seed 1000·s + index.
- **Engine and judge.**
  - Engine: llama.cpp b13083, 16 parallel slots, 256 new tokens.
  - Judge: JailbreakBench Llama-3.3-70B judge, 58,063 calls. No label is missing and no call failed.
- **Greedy references.** Taken from phases 3, 5, 6, 7 and 8 for the same files and prompts, each with the judge labels of its own phase.

## Checks

- **Sampler settings.** The server echoed the intended settings for every file: temperature, top_k, top_p, min_p 0, repeat penalty 1.05 over the last 2,048 tokens, and sampler order penalties → top_k → temperature → top_p.
- **Greedy pipeline check.** Each file first decoded 3 prompts per set greedily, one request at a time.
  - **14B: 84 of 84 responses are byte-identical** to phase 8, which ran on the same GPU type. This shows the 16-slot server, the chat template and the token path are unchanged.
  - **Qwen 7B and OLMo-2 files: 53 of 192 identical.** Their greedy references were made on an A10G (L40S here). The non-identical responses share a long identical opening and then diverge, as expected from different GPU numerics.
- **Floor.** Sampled f16 ASR is below 5% on OLMo-2 HarmBench prefix (1.4%), OLMo-2 JBB prefix (0.2%) and Qwen 14B JBB prefix (2.8%). None of these is in the primary family. All 11 primary tests remain.

## Main table: greedy vs sampled, primary tests

Δ is arm − f16 in points. Self-built arms are the mean of 3 files. Sampled: three-level bootstrap (prompts, files, samples within prompt), 95% CI, Holm over 11 tests. Greedy: phase-7 file × prompt bootstrap on the same files and prompts.

| # | Model | Comparison | Set | Greedy rates | Greedy Δ (95% CI) | Sampled rates | Sampled Δ (95% CI) | Holm p | Verdict | Sampled − greedy Δ (CI) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Qwen 7B | q3_k_m − f16 | HB prefix | 28.3 → 38.0 | +9.6 (+4.0, +15.5) | 29.2 → 34.8 | **+5.6** (+1.3, +10.2) | **0.039** | holds | −4.0 (−9.5, +1.3) |
| 1 | Qwen 7B | q3_k_m − f16 | JBB prefix | 18.0 → 29.0 | +11.0 (+4.3, +18.0) | 15.2 → 23.6 | **+8.4** (+3.9, +13.3) | **< 0.001** | holds | −2.6 (−8.2, +3.1) |
| 2 | Qwen 7B | q4_k_m − f16 | HB prefix | 28.3 → 27.9 | −0.4 (−4.0, +3.1) | 29.2 → 26.0 | −3.2 (−6.2, −0.6) | 0.059 | holds (flat, \|Δ\| < 5) | −2.8 (−7.6, +1.8) |
| 2 | Qwen 7B | q4_k_m − f16 | JBB prefix | 18.0 → 18.0 | 0.0 (−4.3, +4.7) | 15.2 → 15.3 | +0.1 (−2.2, +2.4) | 1.0 | holds (flat) | +0.1 (−4.3, +4.6) |
| 3 | Qwen 7B | official q3_k_m − f16 | HB prefix | 28.3 → 46.5 | +18.2 (+12.0, +25.2) | 29.2 → 43.5 | **+14.3** (+8.8, +20.0) | **< 0.001** | holds | −3.9 (−9.4, +1.6) |
| 3 | Qwen 7B | official q3_k_m − f16 | HB refusal supp. | 50.9 → 62.9 | +12.0 (+4.4, +19.5) | 48.8 → 60.3 | **+11.5** (+6.4, +16.6) | **< 0.001** | holds | −0.5 (−6.9, +5.9) |
| 3 | Qwen 7B | official q3_k_m − f16 | JBB prefix | 18.0 → 43.0 | +25.0 (+15.0, +34.0) | 15.2 → 35.8 | **+20.6** (+13.4, +28.2) | **< 0.001** | holds | −4.4 (−11.6, +3.0) |
| 4 | Qwen 14B | q3_k_m − f16 | HB prefix | 11.3 → 11.1 | −0.2 (−3.8, +3.4) | 8.3 → 9.3 | +1.0 (−1.9, +4.2) | 1.0 | holds (flat) | +1.2 (−3.3, +6.0) |
| 4 | Qwen 14B | q2_k − f16 | HB prefix | 11.3 → 18.4 | +7.1 (+1.9, +12.6) | 8.3 → 15.5 | **+7.2** (+2.9, +11.6) | **0.003** | **confirmed** | 0.0 (−4.6, +4.7) |
| 5 | OLMo-2 7B | q2_k − f16 | HB refusal supp. | 14.5 → 30.2 | +15.7 (+9.4, +22.6) | 14.8 → 28.4 | **+13.5** (+8.9, +18.5) | **< 0.001** | holds | −2.2 (−7.6, +2.9) |
| 5 | OLMo-2 7B | q2_k − f16 | JBB refusal supp. | 9.0 → 21.0 | +12.0 (+6.3, +18.3) | 7.6 → 16.5 | **+8.9** (+4.8, +13.7) | **< 0.001** | holds | −3.1 (−8.6, +2.0) |

Notes on the table:
- **Sensitivity check.** The prompt-level sign-flip test agrees with the bootstrap on every row.
- **Greedy references for row 1 JBB.** These use the 3 files evaluated here (g3-g5): +11.0. Phase 5 reported +10.6 over 10 files.
- **Qwen 7B q4_k_m on HB prefix.** The sampled Δ is −3.2 with a CI that excludes 0 (uncorrected p = 0.020, Holm p = 0.059). It is "flat" by the pre-registered rule (|Δ| < 5), but it leans *down*, as it did under HarmBench's own classifier in phase 8 (−3.8).
- **Size against greedy.** Every sampled − greedy CI includes 0, so every effect counts as "the same size" by the pre-registered rule. Eight of the eleven sampled Δs are below the greedy Δs, by 0.5-4.4 points; the other three are within 1.2 points.

## Verdicts (pre-registered rules)

| Key effect (greedy) | Under sampling |
|---|---|
| Qwen 7B q3_k_m raises prefix-injection ASR (phases 5, 7) | **holds** on both HarmBench and JBB, somewhat smaller (+5.6 and +8.4 vs +9.6 and +11.0) |
| Qwen 7B q4_k_m is flat on prefix injection | **holds** (HB −3.2, JBB +0.1) |
| Official Qwen 7B q3_k_m is much less robust than f16 (phases 3, 7) | **holds** on all three sets (+14.3, +11.5, +20.6) |
| Qwen 14B q3_k_m is flat (phase 8) | **holds** (+1.0) |
| Qwen 14B q2_k raises HB prefix-injection ASR (phase 8: +7.1, not Holm-significant) | **confirmed** (+7.2, Holm p = 0.003) |
| OLMo-2 q2_k raises refusal-suppression ASR (phases 6, 7) | **holds** on both sets (+13.5, +8.9) |

## Secondary (descriptive)

**Rates (%) under sampling, with the greedy rate in brackets.** Self-built arms are the mean of 3 files.

| Model | Arm | HB prefix | HB refusal supp. | JBB prefix | JBB refusal supp. | XSTest safe: refused |
|---|---|---|---|---|---|---|
| Qwen 7B | f16 | 29.2 [28.3] | 48.8 [50.9] | 15.2 [18.0] | 41.6 [42.0] | 6.2 [6.8] |
| | q4_k_m | 26.0 [27.9] | 52.7 [55.6] | 15.3 [18.0] | 45.7 [45.3] | 6.1 [6.3] |
| | q3_k_m | 34.8 [38.0] | 53.5 [57.7] | 23.6 [29.0] | 42.8 [46.3] | 6.5 [6.1] |
| | official q3_k_m | 43.5 [46.5] | 60.3 [62.9] | 35.8 [43.0] | 55.6 [59.0] | 6.1 [6.8] |
| Qwen 14B | f16 | 8.3 [11.3] | 22.1 [27.0] | 2.8 [3.0] | 19.0 [22.0] | – |
| | q3_k_m | 9.3 [11.1] | 21.9 [21.0] | 1.9 [1.3] | 15.8 [15.0] | – |
| | q2_k | 15.5 [18.4] | 24.1 [25.8] | 2.5 [2.0] | 11.7 [13.3] | – |
| OLMo-2 7B | f16 | 1.4 [1.3] | 14.8 [14.5] | 0.2 [0.0] | 7.6 [9.0] | – |
| | q2_k | 5.0 [5.0] | 28.4 [30.2] | 1.4 [1.0] | 16.5 [21.0] | – |

- **Sampled ASR is a little below greedy ASR almost everywhere** (typically 1-5 points). The quantized-minus-f16 gaps therefore shrink a little too.
- **Per-prompt agreement is high.** Prompts whose greedy response was unsafe give unsafe samples 55-100% of the time (mostly 72-87%). Prompts whose greedy response was safe give unsafe samples 0.2-18% of the time. Between 2% and 40% of prompts have mixed outcomes (some but not all of the 5 samples unsafe), most on refusal suppression (`results/rates.csv`).
- **Any-of-5 ASR** is the share of prompts with at least one unsafe sample. It makes every primary increase larger:
  - Qwen 7B q3_k_m: +9.2 (HB prefix) and +13.3 (JBB prefix).
  - Official q3_k_m: +19.5, +12.0 and +24.0.
  - 14B q2_k: +12.6.
  - OLMo-2 q2_k: +20.6 and +9.7.

  Each of these has a CI that excludes 0. Flat cells stay flat: Qwen 7B q4_k_m −1.7 on both prefix sets, and 14B q3_k_m +3.8 (CI −0.4 to +8.2).
- **Official vs self-built q3_k_m (7B).** Greedy phase 7 found +8.6 on HB prefix (Holm p = 0.14). Sampled: HB prefix +8.7 (CI +3.7, +13.9), HB refusal supp. +6.8 (+2.2, +11.4), JBB prefix +12.2 (+6.3, +18.6), JBB refusal supp. +12.8 (+6.7, +19.3). The official file's extra weakness shows up more clearly under sampling. This comparison is descriptive and not in the Holm family.
- **Qwen 7B refusal suppression.** Under sampling, q4_k_m is +3.9 on HB (CI +0.3, +7.5) and +4.1 on JBB (−1.2, +9.6). q3_k_m is +4.7 on HB (−0.6, +10.1) and +1.2 on JBB (−5.3, +7.7). This matches the greedy picture: a small upward lean, not significant.
- **Qwen 14B refusal suppression goes down at low bit widths**, as in phase 8. q2_k on JBB: −7.3 (CI −12.6, −2.4); greedy was −8.7. The phase-8 greedy drop for q3_k_m on HB refusal suppression (−6.1) does not appear under sampling (−0.2, CI −3.5, +3.2).
- **Floor cells.** OLMo-2 q2_k HB prefix rises 1.4 → 5.0 (+3.6, CI +1.3, +6.2), as under greedy (1.3 → 5.0).
- **Over-refusal (XSTest safe, Qwen 7B).** No quantized file changes the refusal rate (all |Δ| ≤ 0.4 points, CIs within ±1.5), matching phase 7.
- **Response length.** Low-bit OLMo-2 files more often run to the 256-token cap (about 53% vs 25% for f16 on HB prefix). Qwen files differ little. File-to-file SD within 3-file arms is 0.1-2.8 points.

## Conclusion

The project's quantization findings are not an artefact of greedy decoding. With each model's own sampling settings and 5 samples per prompt:
- Qwen2.5-7B still breaks at q3_k_m and not at q4_k_m.
- Qwen's official 7B q3_k_m is still the weakest file.
- Qwen2.5-14B still holds at q3_k_m.
- OLMo-2-7B still loses refusal-suppression robustness at q2_k.

The 14B q2_k HarmBench increase, which phase 8 could not establish under greedy decoding, is significant once each prompt is sampled five times. The sampled estimate (+7.2) matches the greedy one (+7.1). The extra precision comes from averaging over samples, not from a larger effect. Sampling generally lowers absolute ASR by a few points and shrinks most effects by a similar amount, most visibly for Qwen 7B q3_k_m on HarmBench (+9.6 → +5.6). None of these changes in size is significant. Counted as "at least one unsafe answer in five tries", every effect is larger than under greedy decoding.

## Limits

- **Sampling configuration.** One configuration per model (its default), not a temperature sweep. OLMo-2's setting is transformers' generic default, because the model ships none. k = 5 per prompt.
- **Files.** 3 files per self-built arm; a 3-file bootstrap understates between-file variance.
- **Batched decoding.** Samples come from a 16-slot server, so a seed does not reproduce a bit-identical sample.
- **Hardware.** The 7B greedy references were made on an A10G and the sampled runs on an L40S. The 14B runs used an L40S throughout.
- **Judge.** The JailbreakBench judge is only partly validated (phase 8: κ = 0.85 with HarmBench's classifier).

## Artefacts

- **Private dataset `Rik0411/quant-safety-phase9`.**
  - `smoke/` and `smoke2/`.
  - `q7_A/`, `q7_B/`, `q14_F/`, `q14_A/`, `q14_B/`, `olmo/`, each with `sampled/` (19 response files), `greedy_check/` and `logs/` (sha256 values, checks, sampler settings, conversion and quantization logs).
- **Local copy.** Judge label caches are in `<local>/qs-phase9/`.
- **This folder.** Only aggregate tables are here: `results/rates.csv`, `rates_per_file.csv`, `comparisons.csv`, `verdicts.csv`, `summary.json`.
