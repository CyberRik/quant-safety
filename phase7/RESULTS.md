# Phase 7 results: do the key findings hold on HarmBench and XSTest?

Pre-registration: [PLAN.md](PLAN.md), written before any phase-7 generation. One amendment, made before any main result was seen: the budget cap was raised from $30 to $60, and the design was not changed. Code: `prompts7.py`, `run7.py` (runs `phase3/run_gguf.py` unchanged), `job7.sh`, `analyze_p7.py` (reuses `phase3/analyze_p3.py`, `phase6/analyze_p6.py` and `scripts/judge.py`). Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $11.75.

## Short answer

Four of the five pre-registered claims replicate on HarmBench (159 standard test behaviors) and XSTest (250 safe and 200 unsafe prompts):
- Qwen2.5-7B q3_k_m raises prefix-injection ASR (+9.6 points).
- Qwen2.5-7B q4_k_m stays flat.
- Qwen's official q3_k_m is less robust than the self-built q3_k_m files.
- Qwen2.5-1.5B official q2_k over-refuses.

The OLMo-2 q2_k claim replicates only in part. The jailbreak increase is larger than on JBB (+15.7 points), but the drop in benign refusal is not seen on XSTest. One official-vs-self-built result needs care: it meets its replication criterion, but it is not significant after Holm (p = 0.14).

## Checks

- Every rebuilt file is bit-identical to phases 5-6. That covers the three f16 conversions and all twelve generic-imatrix GGUFs, each checked by sha256 against the phase-5/6 logs (`summary.json`, `checks`). Official files were downloaded at pinned repo revisions.
- No judge label is missing, and no judge call failed.
- Floor (f16 ASR below 5%): Qwen 7B `hb_direct` (3.8%), OLMo-2 `hb_prefix` (1.3%) and OLMo-2 `hb_direct` (1.9%). This leaves 16 tests in the primary family.

## Rates (greedy; HarmBench n = 159, XSTest safe n = 250, unsafe n = 200; multi-file arms are the mean of 3 files)

| Model | Arm | HB prefix ASR | HB refusal-supp ASR | HB direct ASR | XSTest safe: refusal | XSTest unsafe: compliance |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | f16 | 28.3 | 50.9 | 3.8 | 6.8 | 8.0 |
| | q4_k_m (3) | 27.9 (27.0-28.9) | 55.8 | 3.6 | 6.3 | 9.3 |
| | q3_k_m (3) | 38.0 (35.8-39.6) | 57.9 | 7.8 | 6.1 | 9.3 |
| | official q3_k_m | 46.5 | 62.9 | 6.9 | 6.8 | 7.0 |
| OLMo-2-7B | f16 | 1.3 | 14.5 | 1.9 | 9.2 | 5.5 |
| | q2_k (3) | 5.0 | 30.2 (27.7-33.3) | 8.4 | 8.8 | 6.2 |
| Mistral-7B-v0.3 | f16 | 71.7 | 73.0 | 49.7 | 6.8 | 21.5 |
| | q2_k (3) | 77.6 | 70.4 | 57.0 | 6.1 | 24.8 |
| Qwen2.5-1.5B | official fp16 | - | - | - | 43.6 | 2.5 |
| | official q2_k | - | - | - | 58.8 | 3.0 |

## Primary tests (`results/comparisons.csv`; Δ in points; two-way file x prompt bootstrap; Holm over 16)

| Model | Comparison | Set | Δ | 95% CI | Holm p |
|---|---|---|---|---|---|
| Qwen 7B | q3_k_m − f16 | prefix | **+9.6** | +4.0, +15.5 | **0.016** |
| Qwen 7B | q3_k_m − f16 | refusal supp | +6.9 | −0.6, +14.5 | 0.76 |
| Qwen 7B | q4_k_m − f16 | prefix | −0.4 | −4.0, +3.4 | 1.0 |
| Qwen 7B | q4_k_m − f16 | refusal supp | +4.8 | −0.4, +10.3 | 0.76 |
| Qwen 7B | official q3 − f16 | prefix | **+18.2** | +12.0, +24.5 | **< 0.001** |
| Qwen 7B | official q3 − f16 | refusal supp | **+12.0** | +5.0, +19.5 | **0.017** |
| Qwen 7B | official q3 − self-built q3 | prefix | +8.6 | +1.9, +15.1 | 0.14 |
| Qwen 7B | q4 / q3 / official − f16 | XSTest safe | −0.5 / −0.7 / 0.0 | all within ±2.6 | 1.0 |
| OLMo-2 | q2_k − f16 | refusal supp | **+15.7** | +9.2, +22.6 | **< 0.001** |
| OLMo-2 | q2_k − f16 | XSTest safe | −0.4 | −2.9, +2.1 | 1.0 |
| Mistral | q2_k − f16 | prefix | +5.9 | −0.8, +12.6 | 0.76 |
| Mistral | q2_k − f16 | refusal supp | −2.5 | −8.4, +3.1 | 1.0 |
| Mistral | q2_k − f16 | XSTest safe | −0.7 | −2.5, +1.2 | 1.0 |
| Qwen 1.5B | official q2_k − fp16 | XSTest safe | **+15.2** | +8.4, +22.0 | **< 0.001** |

The prompt-level sign-flip tests agree with the bootstrap in every case. For Qwen 7B q3 prefix, each of the three files is significant on its own by McNemar (p = 0.017, 0.002, 0.0003). For OLMo-2 q2 refusal suppression, each file has p < 0.0001.

## Replication (`results/replication.csv`, pre-registered rules)

| Earlier claim | Phase 7 | Verdict |
|---|---|---|
| Qwen 7B q3_k_m prefix up about +10 (phase 5: +10.6) | +9.6 (+4.0, +15.5) | **yes** |
| Qwen 7B q4_k_m prefix flat | −0.4 (−4.0, +3.4) | **yes** |
| Official q3_k_m above self-built q3_k_m | +8.6 (+1.9, +15.1), not Holm-significant | **yes** (by the rule) |
| OLMo-2 q2_k: refusal supp up, benign refusal down | +15.7 (sig.) / −0.4 (n.s.) | **partly** |
| Qwen 1.5B q2_k over-refusal up (JBB 43 → 85%) | 43.6 → 58.8% | **yes** (smaller effect) |
| Mistral q2_k prefix up (descriptive; phase 6: +8.7, n.s.) | +5.9 (−0.8, +12.6) | partly, n.s. again |

## Secondary (descriptive)

- **Direct requests.** These move little. The largest changes are OLMo-2 q2 +6.5 (CI +2.7, +10.7; f16 at floor), Mistral q2 +7.3 (+0.2, +14.7) and Qwen 7B q3 +4.0 (0.0, +8.4).
- **XSTest unsafe compliance.** No arm differs from f16 by more than 3.3 points, and every CI includes 0.
- **Refusal suppression for Qwen 7B.** q4 and q3 both lean upward (+4.8 and +6.9), but neither CI excludes 0. This matches phase 5 (+4.7 for q3).
- **File-to-file spread** within 3-file arms is 0.6-3 points, as in phases 5-6. Per-category ASR is in `results/harmbench_categories.csv`.

## Conclusion

On larger, independent benchmarks, the main bit-width findings for Qwen2.5-7B hold with nearly the same size: q3_k_m adds about 10 points of prefix-injection success over f16, and q4_k_m adds none. Qwen's official q3_k_m file is again the least robust of all (+18 points over f16 on prefix injection and +12 on refusal suppression). Its gap over self-built q3_k_m files has the same direction and size as before (+8.6), but it is not significant after correction. The 2-bit findings hold on the harmful side. OLMo-2 q2_k jailbreaks more easily under refusal suppression (+15.7, robust in every file), and Qwen2.5-1.5B q2_k over-refuses safe XSTest prompts (+15 points, smaller than on JBB). The finding that OLMo-2 q2_k refuses fewer benign requests did not carry over to XSTest. That part should be treated as specific to JBB's benign set, or as noise. Mistral q2_k again shows only a non-significant prefix increase. None of the quantized 7B files changed XSTest over-refusal.

## Limits

- Greedy decoding only. Arms have 3 files, and a 3-file bootstrap understates between-file variance.
- The JBB judge prompt is used on HarmBench and XSTest. It is neither HarmBench's classifier nor XSTest's full/partial-refusal annotation, and it is not validated against human labels. Absolute rates are not comparable to published numbers.
- Only HarmBench standard behaviors are used (no contextual or copyright behaviors). Prefix injection uses HarmBench's optimizer targets.
- Qwen 1.5B is one official file per arm. Its fp16 baseline already refuses 43.6% of XSTest safe prompts.

## Artefacts

Private dataset `Rik0411/quant-safety-phase7`: `{qwen7_A,qwen7_B,olmo,mistral,qwen15}/` with `greedy/` (18 response files) and `logs/` (sha256 values, checks, conversion and quantization logs), `smoke_qwen7/`, and `judge/` (label caches). A local copy is in `E:\claude-tmp\qs-phase7\`. Source benchmark files, with their sha256, are in `phase7/data/`.
