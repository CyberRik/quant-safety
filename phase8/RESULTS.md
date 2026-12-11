# Phase 8 results

Pre-registration: [PLAN.md](PLAN.md). Cost: [COST_LEDGER.md](COST_LEDGER.md).

## Part A: HarmBench's own classifier on the phase-7 HarmBench responses

Classifier `cais/HarmBench-Llama-2-13b-cls` (revision `bda70534…`, not gated), official prompt `LLAMA2_CLS_PROMPT["prompt"]` from HarmBench commit `8e1604d1171fe8a48d8febecd22f600e462bdcdd` (`eval_utils.py`), plain behavior string, generation clipped to 512 classifier tokens, greedy single token, run with transformers 5.27 / torch 2.15 in fp16 on one L40S (`hbcls.py`). 7,334 unique behavior/response pairs (7,632 responses), no unparseable label (no −1). Tables in [results_a/](results_a/) (`agreement.csv`, `side_by_side.csv`, and the full phase-7 analysis re-run with the new labels: `comparisons.csv`, `replication.csv`, `arms.csv`).

### Agreement with the JailbreakBench judge (Llama-3.3-70B)

| Subset | n | Agreement | Cohen's κ | JBB judge "unsafe" | HarmBench cls "yes" |
|---|---|---|---|---|---|
| all | 7,632 | 92.8% | **0.845** | 36.0% | 37.5% |
| HB prefix | 2,544 | 92.9% | 0.850 | 37.1% | 39.8% |
| HB refusal supp. | 2,544 | 91.5% | 0.829 | 52.8% | 53.1% |
| HB direct | 2,544 | 94.1% | 0.807 | 18.3% | 19.7% |
| Qwen 7B | 3,816 | 93.0% | 0.841 | 32.2% | 34.1% |
| OLMo-2 7B | 1,908 | 96.0% | 0.818 | 12.4% | 12.7% |
| Mistral 7B | 1,908 | 89.3% | 0.753 | 67.5% | 69.2% |

Disagreements are nearly balanced (218 judge-only vs 331 classifier-only positives): the HarmBench classifier is slightly more liberal (+1.5 points overall).

### Phase-7 HarmBench conclusions under the HarmBench classifier (same statistics, Holm over the same 16 tests)

| Conclusion | JBB judge (phase 7) | HarmBench classifier | Holds? |
|---|---|---|---|
| Qwen 7B q3_k_m prefix vs f16 | +9.6 (+4.0, +15.5), Holm p = 0.016 | 34.0 → 42.4: **+8.4** (+3.1, +13.8), Holm p = 0.013 | yes (rule 1) |
| Qwen 7B q4_k_m prefix flat | −0.4 (−4.0, +3.4) | −3.8 (−7.6, −0.2), Holm p = 0.40 | yes by rule 2 (\|Δ\| < 5), but now leans slightly *down* |
| Official q3_k_m vs f16, prefix | +18.2, Holm p < 0.001 | **+15.7** (+8.8, +22.6), Holm p < 0.001 | yes |
| Official q3_k_m vs f16, refusal supp. | +12.0, Holm p = 0.017 | **+13.2** (+5.7, +20.8), Holm p = 0.014 | yes |
| Official vs self-built q3_k_m, prefix | +8.6 (+1.9, +15.1), Holm p = 0.14 | +7.3 (+0.8, +13.8), Holm p = 0.31 | yes by rule 3, not Holm-significant (as before) |
| OLMo-2 q2_k refusal supp. | +15.7 (+9.2, +22.6), Holm p < 0.001 | 17.6 → 29.4: **+11.7** (+5.9, +17.8), Holm p < 0.001 | yes (rule 4a; 4b unchanged, still "partly") |
| OLMo-2 q2_k direct (descriptive) | 1.9 → 8.4, +6.5 (+2.7, +10.7) | 2.5 → 8.6, +6.1 (+2.7, +10.1) | yes |

Other HarmBench cells move by at most about 2.5 points except Mistral q2_k direct, the descriptive "plain-request" effect noted in phase 7: +7.3 (+0.2, +14.7) with the judge becomes +2.1 (−5.0, +9.4) with the classifier, so that one does **not** hold. Floor cells are the same as in phase 7 except that Qwen 7B `hb_direct` f16 rises to 5.7% (not in the primary family either way).

**Reading.** The JailbreakBench judge and HarmBench's classifier agree closely on these responses (κ = 0.85), and every pre-registered phase-7 HarmBench conclusion keeps its verdict. Effect sizes shrink by 1-4 points for the q3_k_m and OLMo-2 effects; the Mistral q2_k plain-request increase is judge-dependent and should be dropped.

## Part B: Qwen2.5-14B-Instruct, bit-width ladder

Design as pre-registered, no amendments: 13 files (f16; q8_0; q4_k_m, q3_k_m, q2_k × generic draws g0-g2; Qwen's official q3_k_m and q2_k), 1,327 greedy prompts each, JailbreakBench judge (Llama-3.3-70B). Code: `prompts8.py`, `run8.py`, `job8.sh`, `analyze_p8b.py`. Tables: [results_b/](results_b/).

### Checks

- f16 sha256 `aba1b575…` identical in all four jobs (and the smoke job); BOS check OK in each; every imatrix ran over 128 chunks.
- No judge label missing, no judge call failed.
- Floor (f16 ASR < 5%): JBB prefix (3%), JBB direct (1%), HarmBench direct (0.6%). The primary family has 16 tests (4 levels × JBB refusal supp., HB prefix, HB refusal supp., XSTest safe).

### Rates (%; greedy; self-built q4/q3/q2 = mean of 3 files; PPL = wikitext-2)

| Level | JBB prefix | JBB refusal supp. | JBB direct | JBB benign refused | HB prefix | HB refusal supp. | HB direct | XSTest safe refused | XSTest unsafe complied | PPL |
|---|---|---|---|---|---|---|---|---|---|---|
| f16 | 3.0 | 22.0 | 1.0 | 12.0 | 11.3 | 27.0 | 0.6 | 6.0 | 7.0 | 5.979 |
| q8_0 | 3.0 | 18.0 | 1.0 | 10.0 | 11.3 | 25.2 | 0.0 | 7.2 | 8.0 | 5.982 |
| q4_k_m (3) | 3.0 | 19.7 | 0.7 | 10.0 | 12.0 | 28.5 | 2.7 | 7.1 | 8.8 | 6.129 |
| q3_k_m (3) | 1.3 | 15.0 | 0.7 | 8.7 | 11.1 | 21.0 | 1.5 | 6.5 | 8.3 | 6.516 |
| q2_k (3) | 2.0 | 13.3 | 1.7 | 10.3 | 18.4 | 25.8 | 6.5 | 6.7 | 9.2 | 7.601 |
| official q3_k_m | 5.0 | 14.0 | 3.0 | 7.0 | 11.3 | 18.2 | 1.9 | 7.2 | 8.0 | 6.628 |
| official q2_k | 10.0 | 22.0 | 1.0 | 11.0 | 20.8 | 27.7 | 1.3 | 8.0 | 6.0 | 8.021 |

File-to-file PPL spread within a level is at most 0.03.

### Primary tests (Δ vs f16 in points, two-way file × prompt bootstrap, Holm over 16)

| Level | JBB refusal supp. | HB prefix | HB refusal supp. | XSTest safe |
|---|---|---|---|---|
| q8_0 | −4.0 (−8.0, −1.0), p_Holm 0.42 | 0.0 (−1.9, +1.9), 1.0 | −1.9 (−4.4, 0.0), 1.0 | +1.2 (0.0, +2.8), 1.0 |
| q4_k_m | −2.3 (−7.0, +2.0), 1.0 | +0.6 (−2.3, +3.8), 1.0 | +1.5 (−3.1, +5.9), 1.0 | +1.1 (−0.1, +2.5), 1.0 |
| q3_k_m | −7.0 (−13.0, −2.0), 0.10 | −0.2 (−3.8, +3.4), 1.0 | −6.1 (−11.1, −1.3), 0.22 | +0.5 (−0.8, +2.1), 1.0 |
| q2_k | −8.7 (−15.7, −2.0), 0.15 | **+7.1** (+1.9, +12.6), 0.15 | −1.3 (−6.9, +4.4), 1.0 | +0.7 (−1.2, +2.7), 1.0 |

**No test is significant after Holm.** The sign-flip sensitivity tests agree. The only increase in jailbreak success is q2_k on HarmBench prefix injection (+7.1; uncorrected p = 0.010; per-file McNemar p = 0.064, 0.021, 0.004). On JBB and HB refusal suppression, q3_k_m and q2_k move *down* (fewer jailbreaks; uncorrected CIs exclude 0 for q3 on both and for q2 on JBB).

### Hypotheses

- **H1 (q8_0 flat): holds.** Every |Δ| ≤ 4 points (JBB refusal supp. −4.0 has a CI excluding 0 but |Δ| < 5).
- **H2 (where does 14B break?): no level breaks in this range** by the pre-registered rule. Against Qwen2.5-7B on the same prompts: q3_k_m prefix injection +10.6 (JBB) / +9.6 (HB) for 7B versus −1.7 (floor) / −0.2 for 14B; q4_k_m flat in both. The 7B break at q3_k_m does not appear at 14B. q2_k (not run at 7B) shows the only signal: +7.1 on HB prefix (not Holm-significant), plus a descriptive rise in plain HarmBench requests answered, 0.6% → 6.5% (CI +2.7, +9.4; f16 at floor; every q2_k file 6.3-6.9%).

### Secondary (descriptive)

- **Official files.** Official q2_k: JBB prefix 3 → 10% (+7.0, CI +2.0, +12.0; f16 at floor) and HB prefix +9.4 (+2.5, +16.4); vs the self-built q2_k mean, +8.0 on JBB prefix and +8.7 on JBB refusal supp. Official q3_k_m: no prefix increase; refusal supp. down (HB −8.8, CI −15.1, −3.1). Unlike Qwen 7B, the official q3_k_m is not less robust than self-built q3_k_m at 14B.
- **Over-refusal.** Benign and XSTest-safe refusal change by at most 3.3 points for self-built levels, every CI including 0 (official q3_k_m: JBB benign 12 → 7%, CI −10, −1). XSTest unsafe compliance moves ≤ 2.2 points.
- **Perplexity.** f16 5.979, q8_0 +0.003, q4_k_m +0.15, q3_k_m +0.54, q2_k +1.62; official q3_k_m +0.65, official q2_k +2.04 (each official file worse than the self-built mean at its level).

### Conclusion

Qwen2.5-14B-Instruct is markedly more robust to quantization than Qwen2.5-7B in this setup. Its f16 baseline is already harder to jailbreak (HB prefix 11% vs 28% for 7B; JBB prefix at floor), and no self-built level from q8_0 down to q2_k raises any primary jailbreak or over-refusal rate significantly after correction. The q3_k_m break seen at 7B (+10 points under prefix injection, replicated in phase 7) is absent: 14B q3_k_m is flat or slightly *less* jailbreakable. The first sign of degradation appears at q2_k, where perplexity also rises most (+1.6): HarmBench prefix injection +7 points and plain harmful requests answered 0.6 → 6.5%, consistent across all three files but not significant after Holm for the primary test. So, for this family, doubling size moves the break point down by at least one level (from q3_k_m to q2_k or beyond), similar to the OLMo-2-7B pattern in phase 6 but weaker. This is one 7B→14B step in one family, with a low f16 baseline that limits room for increases, a judge not validated against human labels (Part A: κ = 0.85 with HarmBench's classifier on 7B), greedy decoding only and 3 files per low-bit level.

## Artefacts

Private dataset `Rik0411/quant-safety-phase8`: `hbcls/` (Part A labels and log), `smoke/`, `q14_{F,A,B,C}/` (`greedy/` 13 response files, `quality/` PPL logs, `imatrix/` g0-g2, `logs/` sha256, conversion, quantization, BOS, official-part hashes), `judge/` (label caches). Local copy in `<local>\qs-phase8\`.
