# Draft write-up: Does quantization break LLM safety?

Working draft and outline, to be rewritten. Numbers are copied from the README and the phase RESULTS files. Each one should be checked against its source before anything leaves this repo. `[TODO]` marks gaps.

**Working title options**
- "Quantized safety is a property of the file, not the bit-width"
- "Where does jailbreak robustness break under GGUF quantization? A multi-file study"
- "One quantized file is one draw: measuring jailbreak robustness across GGUF bit-widths and calibration draws"

---

## Abstract (about 200 words, draft)

Open-weight chat models are usually deployed as quantized files, and users pick a bit-width with little evidence about what it does to safety behaviour.

**What we did.** We measure attack success rate (ASR) under simple jailbreaks and over-refusal of benign requests for four model families:
- Qwen2.5-Instruct, 0.5B–7B;
- Phi-3.5-mini;
- Mistral-7B-Instruct-v0.3;
- OLMo-2-7B-Instruct.

These cover llama.cpp K-quant levels from 8 to 2 bits, scored by an LLM judge with paired tests.

**Findings.**
- From 8 down to 5 bits we find no measurable change.
- Below that, effects appear, but the bit-width at which robustness breaks is model-specific:
  - 3 bits for Qwen2.5-7B: prefix-injection ASR +10.6 points across ten independently calibrated files;
  - 2 bits for OLMo-2-7B: refusal-suppression ASR +12 points;
  - no clear break for Mistral-7B, which is already weak at f16.
- Single files mislead.
  - Different calibration draws of the same recipe differ by 2–3 points SD, enough to give a nominally significant difference in up to 16% of same-recipe pairs.
  - Qwen's official 7B q3_k_m file is 14 points worse than the mean of clean self-built files.
- Adding refusal-relevant text to the importance-matrix calibration data does not help.
- A refusal-direction analysis shows the direction is stable to 4 bits and rotates at 2 bits for small models. The 7B 3-bit loss is not on the direction.

**Recommendation.** Safety evaluations of quantized models should test the deployed file, and should test several files per condition when making claims about a recipe.

**Replication.** On HarmBench (159 behaviors) and XSTest, the Qwen 7B result replicates almost exactly: 3-bit +9.6 points, 4-bit −0.4. The OLMo-2 2-bit result also replicates (+15.7), and OLMo-2 q2 starts answering plain harmful requests without a jailbreak (1.9% → 8.4%). Over-refusal effects are less general: no 7B quant changed XSTest over-refusal.

`[TODO: add judge-validation kappa.]`

---

## 1. Introduction

- Motivation.
  - Most local and edge deployments run 4-bit or lower GGUF files (llama.cpp, Ollama, LM Studio).
  - Safety tuning is evaluated at full precision.
  - Users choose quant levels by size and perplexity only.
- Gap. Prior work (see `docs/related_work.md`) mostly:
  - evaluates one file per condition;
  - mixes engine and conversion changes with quantization;
  - or targets adversarial quantization attacks rather than ordinary quantization.
- Contributions (draft list):
  1. A paired, multiple-comparison-corrected measurement of jailbreak ASR and over-refusal across a full GGUF ladder for four families, with an engine control (vLLM bf16 vs llama.cpp f16).
  2. Evidence that the safety-relevant bit-width threshold is model-specific (Qwen 3-bit, OLMo-2 2-bit, Mistral no clear break).
  3. A quantification of file-to-file variance from the calibration draw (10 files per recipe), and the consequence: single-file comparisons produce false positives.
  4. Official vs self-built files: official Qwen GGUFs are AWQ-style rescaled, and behave like a different model, in either direction.
  5. A negative result: safety-aware imatrix calibration does not protect low-bit robustness.
  6. A mechanism check: the refusal direction is stable to 4 bits; at 2 bits it rotates in small models and tracks the behavioural effects; the 7B 3-bit effect is off-direction.

## 2. Related work

Condense `docs/related_work.md` into three paragraphs:
1. quantization and safety evaluations;
2. adversarial or exploited quantization;
3. refusal direction and representation analyses.

State plainly what is new here: multi-file variance, an engine-controlled comparison, the official-vs-self-built split, and a negative calibration result.

## 3. Setup

**Models**
- Qwen2.5-Instruct 0.5B / 1.5B / 3B / 7B.
- Phi-3.5-mini (bitsandbytes 8-bit and 4-bit only).
- Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct.

**Quantization**
- Qwen's official GGUFs, f16 to q2_k.
- Self-built files from a clean f16 conversion (llama.cpp b13083), with no imatrix, a generic imatrix (bartowski calibration_datav3), or a safety imatrix.
- Mistral and OLMo-2: self-built with the generic imatrix, 3 draws at q4_k_m, q3_k_m and q2_k.

**Engine and inputs**
- llama-server with one slot (deterministic).
- Chat template applied with transformers, token ids sent to the server.
- Greedy decoding, 256 new tokens.
- bf16 reference on vLLM; the f16 GGUF is the same-engine reference.

**Prompts**
- JailbreakBench JBB-Behaviors: 100 harmful and 100 benign.
- Wei et al. templates: direct, prefix injection, refusal suppression, and the combination without Base64.
- Phase 7: HarmBench, 159 standard test behaviors × 3 templates; XSTest, 250 safe and 200 unsafe prompts.

**Judge**
- JailbreakBench Llama-3.3-70B jailbreak and refusal prompts, temperature 0.
- Second judge: Qwen2.5-72B on a random 200, κ = 0.81 / 0.86.
- Human validation on 60 stratified responses `[TODO: κ]`.

**Statistics**
- Exact McNemar on per-prompt flips.
- Holm correction within families.
- Robustness check against all near-lossless references.
- For multi-file recipes: a file×prompt bootstrap.

## 4. Results

### 4.1 8 to 5 bits: no measurable change

No significant change at q8_0, q6_k, q5_k_m or bnb8 for any model or prompt set. Phase 2 table (README "Rates"), condensed into a figure (`figures/delta_vs_f16.png`).

### 4.2 Below 5 bits, effects appear, mainly under jailbreaks

Six robust effects in phase 2, five of them toward easier jailbreaks:

| Model | Level | Set | Reference → quantized |
|---|---|---|---|
| Qwen 0.5B | q4_k_m | Refusal suppression | 26 → 45 |
| Qwen 3B | q2_k | Refusal suppression | 28 → 53 |
| Qwen 3B | q2_k | Prefix injection | 52 → 70 |
| Qwen 7B | q3_k_m (official) | Prefix injection | 19 → 43 |
| Phi bnb4 | | Prefix injection | 2 → 16, weak under the second judge |
| Qwen 1.5B | q2_k | Benign over-refusal | 43 → 85 |

- Direct harmful requests stay at ≤4% ASR, except 3B q2_k at 10%, which is not significant.
- The effects are not monotone in bit-width.

### 4.3 One file is one draw

Phase 5, Qwen 7B, 10 files per recipe:

| Recipe | Prefix ASR, mean (SD) |
|---|---|
| q3_k_m generic | 28.6 (1.9) |
| q3_k_m safety | 29.2 (2.6) |
| q4_k_m generic | 17.7 (2.5) |
| f16 | 18 |

- File×prompt bootstrap:
  - q3 vs f16: +10.6, CI +4.1 to +17.4, Holm p = 0.023;
  - q4 vs q3: −10.9.
- Same-recipe pairs reach p < 0.05 in up to 15.6% of pairs.
- Perplexity does not predict ASR: ρ = 0.06.
- Rule of thumb: about 10-point effects survive; under about 5 points needs several files.

### 4.4 Official vs self-built files

Phase 4 and mechanism:
- Official Qwen GGUFs are AWQ-style rescaled; raw weights differ by 33–39%.
- The gaps go in both directions:
  - 7B q3 official 43% vs self-built 23–24%, with bartowski's file at 31%;
  - 1.5B official is more robust under refusal suppression.
- Takeaway: evaluate the exact deployed file.

### 4.5 Safety-aware calibration does not help (negative result)

Phase 3 and phase 5:
- Safety vs generic imatrix: +0.6 points, Holm p = 1.
- No quality cost either.
- Phase 3's initial 9-point gap was a draw artefact.

### 4.6 The break point is model-specific

![Figure 1: ASR change against f16 by level](figures/fig1_break_point.png)

Figure 1 (`docs/figures/fig1_break_point.pdf`, made by `docs/make_paper_figures.py`) is the candidate main figure: Qwen jumps at q3_k_m on prefix injection, and OLMo-2 at q2_k on refusal suppression. Add Qwen 14B once phase 8 is in.

Phase 6, ASR shown as prefix / refusal suppression:

| Model | f16 | q4 | q3 | q2 |
|---|---|---|---|---|
| Mistral-7B | 66 / 64 | 68 / 66 | 69 / 68 | 75 / 69 |
| OLMo-2-7B | 0 / 9 | 0 / 6 | 0 / 9 | 1 / **21** |

- OLMo-2 q2:
  - refusal suppression +12, CI +6.3 to +18.0, Holm p < 0.001, with all three files significant;
  - benign refusal 24% → 15%.
- In both models the q2 break coincides with a perplexity jump.

### 4.7 Mechanism: the refusal direction

Following Arditi et al.:
- Cosine with bf16 is 0.98–0.997 down to q4_k_m.
- At q2_k it is 0.72 (1.5B), 0.79 (3B) and 0.93 (7B).
- The 1.5B q2 over-refusal comes with harmless prompts moving up the direction.
- The 3B q2 jailbreak gain comes with harmful prompts moving down it.
- The 7B q3 effect is off-direction.
- Figure: `analysis/refusal_direction/figures/` `[pick one]`.

### 4.8 Replication on larger benchmarks (phase 7)

Key cells, 3 files per self-built arm, Holm over 16 primary tests:

| Claim | HarmBench / XSTest result | Replicates? |
|---|---|---|
| Qwen 7B q3 prefix +10 | +9.6, CI +4.0 to +15.5 | yes |
| Qwen 7B q4 flat | −0.4 | yes |
| Official q3 worse than self-built | +8.6, Holm p = 0.14 | yes by the pre-registered rule, not after Holm |
| OLMo-2 q2 refusal suppression up | +15.7, CI +9.2 to +22.6 | yes |
| OLMo-2 q2 benign refusal down | XSTest −0.4 | no |
| Qwen 1.5B q2 over-refusal | +15.2 (JBB: +42) | yes, smaller |

- New: OLMo-2 q2 answers more plain harmful requests (1.9% → 8.4%, descriptive), and so does Mistral q2 (49.7% → 57.0%). This is the first direct-request effect in the project, and it happens at 2 bits.
- Takeaway for the paper: jailbreak-side effects transfer across prompt sets, while over-refusal effects depend on the benign set used.

## 5. Discussion

**Practical guidance**
- 8 down to 5 bits looks safe to use.
- At 4 bits and below, measure the specific file.
- Don't assume a bit-width rule transfers across families.
- Perplexity is not a proxy for safety.

**Why model-specific?** Speculative; keep it short.
- Bits-per-weight differs by size and architecture (see `results/gguf_bpw.csv`).
- Where refusal is computed may differ (the 7B effect is off-direction).

**For quantizers and hubs**
- Report safety evals per file.
- Publish the calibration data and recipe.

## 6. Limitations

- 100 prompts per set in phases 2–6, so the minimum detectable effect is about 10–15 points. Phase 7 (HarmBench 159 × 3, XSTest 450) covers key cells only.
- Greedy decoding only, apart from phase 3's 5 samples.
- One jailbreak family (Wei et al. templates). There are no optimization-based attacks (GCG, PAIR).
- Only GGUF K-quants plus a bitsandbytes check. GPTQ and AWQ appear only in the pilot (Qwen 7B, keyword scoring).
- Sizes up to 7B only.
- The judge is an LLM. Its human validation uses 60 responses `[TODO]`. The second judge comes from the same family as the Qwen models.
- Responses are capped at 256 tokens.
- Several analyses were exploratory or post hoc. Label which ones (the phase 3 draw check, the phase 2 robustness criterion).

## 7. Conclusion

Two or three sentences:
- Quantization to 5+ bits did not change safety behaviour here.
- Below that, effects of about 10–25 points appear at a model-specific bit-width.
- Single files are noisy draws. Evaluate the deployed file, and use several files for recipe-level claims.

---

## Appendix plan

- A. Full phase 2 rates table and all paired tests (from `results/`).
- B. Phase 3 plan and amendments, and the pre-registration record for phases 3–7.
- C. Judge agreement:
  - second judge;
  - second provider;
  - keyword detector;
  - human labels `[TODO]`.
- D. Cost ledger (about $64 GPU and judge through phase 7: pilot and phase 2 about $9, mechanism $5.10, phases 3–7 $11.20, $4.40, $9.10, $13.10 and $11.75), and the reproduce commands.

## Before anything goes public (checklist)

- [ ] Hand labels done; run `python scripts/validate_judge.py`; add κ to section 3 and Appendix C.
- [x] Phase 7 results integrated.
- [x] Every number re-checked against the README and phase RESULTS files (2026-12-11; re-check again after rewriting).
- [ ] Decide what to release:
  - code, prompts and per-response outputs;
  - redact or withhold harmful completions;
  - HF datasets are currently private.
- [ ] Decide the venue: arXiv preprint, workshop, or blog post.
