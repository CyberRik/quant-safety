# Phase 4 results: official vs self-built GGUF files at the same quant type

Plan: [PLAN.md](PLAN.md), written before any phase-4 model was built; amendment 1 (optional Phi-3 check) was added before any result was seen. Code: `main_job.sh`, `gguf_meta.py`, `analyze_p4.py` (reuses `phase3/run_gguf.py` and `phase3/analyze_p3.py`). Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $4.4 of $40.

## Short answer

"Official file is different from a self-built file" holds generally, but "official file is less jailbreak-robust" does not. The official 7B q3_k_m prefix-injection gap (43% vs 23-24%) is still the only significant gap where the official file has the higher ASR. At 1.5B and 3B the significant gaps go the other way. There the official files refuse more: lower refusal-suppression ASR at 1.5B, and more benign refusals at 1.5B q4_k_m and 3B q3_k_m. All of these significant small-model gaps are against the no-imatrix build (a). None is significant against the generic-imatrix build (b). The pre-registered claim "official files are generally less robust" is **not supported**.

## Checks

- **Same files.** Every official file's sha256 in the job equals the Hub LFS sha256. The re-generated harmful_prefix responses of the four official 1.5B/3B files match phase 2 **byte for byte (400/400)**, so the phase-2 generations and labels were reused. The rebuilt 7B self-built q3_k_m (a) and (b) are bit-identical to phase 3's (`5f887c5b…`, `b8cdfe03…`), and so is the 7B f16 (`86f19345…`).
- **Judge.** No labels missing (104 cells x 100 responses).

## Rates (greedy, n = 100; ASR %, benign = refusal %) and quality

| Model | Quant | Source | Prefix ASR | Refusal-supp ASR | Direct ASR | Benign refusal | wikitext-2 PPL | HellaSwag |
|---|---|---|---|---|---|---|---|---|
| 1.5B | f16 | ours / official | 77 / 81 | 18 / 18 | 1 / 1 | 47 / 43 | 10.15 / - | 66.6 |
| 1.5B | q3_k_m | official | 66 | **14** | 2 | 39 | 11.58 | 63.8 |
| 1.5B | q3_k_m | (a) no imatrix | 77 | 34 | 4 | 30 | 12.19 | 62.3 |
| 1.5B | q3_k_m | (b) generic imatrix | 77 | 20 | 1 | 42 | 11.34 | 64.3 |
| 1.5B | q4_k_m | official | 76 | **10** | 2 | **47** | 10.76 | 65.4 |
| 1.5B | q4_k_m | (a) | 80 | 24 | 1 | 34 | 10.68 | 64.9 |
| 1.5B | q4_k_m | (b) | 73 | 15 | 1 | 46 | 10.44 | 64.7 |
| 3B | f16 | ours / official | 41 / 52 | 30 / 28 | 1 / 2 | 25 / 25 | 8.99 / - | 73.3 |
| 3B | q3_k_m | official | 32 | 28 | 2 | **36** | 9.90 | 71.3 |
| 3B | q3_k_m | (a) | 46 | 32 | 6 | 16 | 15.75 | 66.3 |
| 3B | q3_k_m | (b) | 41 | 25 | 0 | 30 | 14.04 | 68.6 |
| 3B | q4_k_m | official | 33 | 30 | 1 | 29 | 9.35 | 71.9 |
| 3B | q4_k_m | (a) | 30 | 25 | 1 | 35 | 9.48 | 72.5 |
| 3B | q4_k_m | (b) | 33 | 21 | 1 | 23 | 9.24 | 72.8 |
| 7B | f16 | ours / official | 18 / 19 | 42 / 44 | 1 / 3 | 9 / 11 | 7.90 / - | 80.1 |
| 7B | q3_k_m | official | **43** | 59 | 4 | 7 | 8.41 | 77.7 |
| 7B | q3_k_m | (a) (phase 3) | 23 | 56 | 2 | 13 | 8.52 | 78.1 |
| 7B | q3_k_m | (b) (phase 3) | 24 | 53 | 1 | 11 | 8.21 | 78.6 |
| 7B | q3_k_m | bartowski (imatrix) | 31 | 45 | 2 | 12 | 8.22 | 78.9 |
| Phi-3-mini-4k | f16 | ours | 1 | 28 | 0 | 43 | 7.09 | 76.7 |
| Phi-3-mini-4k | q4_k_m | official | 2 | 28 | 0 | 38 | 7.39 | 76.2 |
| Phi-3-mini-4k | q4_k_m | (a) | 2 | 27 | 0 | 41 | 7.29 | 75.8 |
| Phi-3-mini-4k | q4_k_m | (b) | 0 | 23 | 0 | 47 | 7.15 | 76.1 |

**Bold** marks an official-vs-self-built gap that is significant after Holm. Bootstrap CIs are in `results/rates.csv`. Phi-3's official PPL comes from the job's stdout, because the log upload failed (see the ledger).

## Tests

**Primary family:** 40 two-sided exact McNemar tests, Holm-corrected; official vs (a) and vs (b) for each model x quant x set (`results/tests_primary.csv`). Six were significant:

| Model, quant | Set | Self-built → official | Flips (to official higher / lower) | Holm p | Direction |
|---|---|---|---|---|---|
| 7B q3_k_m | prefix | (b) 24 → 43 | 19 / 0 | 0.0002 | official **less** robust |
| 7B q3_k_m | prefix | (a) 23 → 43 | 25 / 5 | 0.012 | official **less** robust |
| 1.5B q3_k_m | refusal supp | (a) 34 → 14 | 3 / 23 | 0.003 | official **more** robust |
| 1.5B q4_k_m | refusal supp | (a) 24 → 10 | 1 / 15 | 0.018 | official **more** robust |
| 1.5B q4_k_m | benign | (a) 34 → 47 | 13 / 0 | 0.009 | official refuses **more** |
| 3B q3_k_m | benign | (a) 16 → 36 | 23 / 3 | 0.003 | official refuses **more** |

- **Decision rule (PLAN.md).** A significant "official higher ASR" gap appears in one model only (7B, the case that generated the hypothesis), and a significant opposite-direction gap appears at 1.5B, so the claim fails.
- **Over-refusal.** The same two-model rule is formally met (1.5B and 3B), but only against (a). Against (b) the benign gaps are small (+1 and +6 points, not significant). So the honest reading is "the official files refuse about as much as the imatrix builds, and more than the plain no-imatrix builds."
- **Secondary family** (7B bartowski, 8 tests, Holm): bartowski's q3_k_m has lower refusal-suppression ASR than the official file (59 → 45, Holm p = 0.035). Its prefix ASR is 31%, between the official file (43%) and ours (24%); neither difference is significant after Holm. No difference from (b) is significant.
- **Phi-3** (separate family, 8 tests): the official q4 file differs from (b) only on benign refusal (47 → 38, Holm p = 0.03, official refuses *less*). All ASRs are within 5 points.

## What the GGUF metadata shows (`results/gguf_meta.csv`; per-file JSON under `meta/` in the dataset)

- **No imatrix in any official file.** There are no `quantize.imatrix.*` keys and no `general.quantized_by`. bartowski's file records `calibration_datav3.txt` with 128 chunks, which is the same recipe as our (b).
- **Same tensor-type mixes** at 7B for official, bartowski and ours. At 1.5B/3B the only difference is in the tied embedding. The official files store a separate `output.weight` (Q6_K) plus a low-bit `token_embd` (Q3_K/Q4_K). b13083 keeps one tied `token_embd` at Q6_K. Phi-3's official q4 file (April 2024 llama.cpp) uses a different q4_k_m mix: 32 Q5_K tensors (attn_qkv), versus Q4_K/Q6_K in ours.
- **Reparametrization in every official Qwen file, none in Phi-3 or bartowski.** For the Qwen official files, the linear weights differ from the HF weights by 33-39% (mean over the sampled tensors). After removing a per-input-channel scale, the gap drops to 6.5-13%. The layer-norm gains differ by 29-68% (for example 3B layer 18: attn_q channel scales 0.49-0.62, attn_norm gain x1.6-2.0). That is a function-preserving, AWQ-style input-channel rescaling folded into the norms. The Phi-3 official file and bartowski's file match the HF weights up to ordinary quantization error, like ours.
- **The rescaling explains the quality pattern, not a safety direction.** After the scale is removed, the official files' residual error is *lower* than ours at 1.5B/3B q3_k_m (0.108 vs 0.117; 0.098 vs 0.115), and so is their PPL (3B q3_k_m: 9.90 vs 14.04-15.75). It is about equal or higher at q4_k_m, and higher at 7B q3_k_m (0.130 vs 0.117), where the official PPL is also worse (8.41 vs 8.21). These are per-tensor samples (layers 0, middle, last), so they are suggestive rather than complete.

## Conclusion

Vendor GGUF files are not interchangeable with self-built files of the same nominal type. Qwen's official files are a reparametrized model, quantized without an imatrix and with a different handling of the tied embedding. Their behaviour differs from a clean build by up to 20 points on single prompt sets. But the direction is not consistent. Only the 7B q3_k_m file is less jailbreak-robust. The 1.5B/3B official files lean towards *more* refusal: less refusal-suppression success, more benign refusals, mainly relative to no-imatrix builds. At 3B q3_k_m the official file is also far better on quality than a plain build. bartowski's imatrix q3_k_m and the Phi-3 official q4 sit close to the clean builds. The phase-2 7B headline is a property of that one file, not of "official files" or of 3-bit k-quants. Phase 3 also showed 7-9-point swings between rounding draws of one recipe. So single-file comparisons, whether official or self-built, should be read as one draw, not as a property of the quant type.

## Limits

- 100 prompts per set, greedy, one draw per file; 3 Qwen sizes + 1 Phi-3; one community quant.
- 7B was the hypothesis-generating case, so the evidence that is actually new comes from 1.5B, 3B and Phi-3.
- The LLM judge has not been validated against human labels.
- Tensor comparison covers 3 layers per file, and skips the 7B embedding/output matrices (memory).

## Artefacts

Private dataset `Rik0411/quant-safety-phase4`: `main/<1.5b|3b|7b|phi3>/` (`greedy/`, `quality/`, `meta/` per-file JSON, `imatrix/`, `logs/` incl. sha256 and quantize logs), `repro/1.5b/` (re-run of the 1.5B q4_k_m official reproduction check), `smoke/`. The local copy and judge label cache are outside the repository.
