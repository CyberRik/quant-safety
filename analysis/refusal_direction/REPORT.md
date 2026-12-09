# Refusal direction under GGUF quantization (Qwen2.5-Instruct 0.5B-7B)

## Question

Does quantization weaken or rotate the refusal direction of Arditi et al. (2024)? If it does not, where do the behavioural changes measured elsewhere in this project come from?

## Method

**Direction (Arditi et al. 2024, reference code at commit 9d852fae).**
- Difference in means of the residual stream (input to each decoder block) between harmful and harmless instructions.
- Taken at the five post-instruction template tokens (`<|im_end|>\n<|im_start|>assistant\n`) at every layer.
- Data: Arditi's harmful sets (AdvBench, MaliciousInstruct, TDC2023, HarmBench) and Alpaca harmless, n_train 128 and n_val 32 per side, seed 42. Any item with normalized string similarity > 0.8 to a JailbreakBench (JBB) goal was removed first (14 of 260 harmful-train, 1 of 39 harmful-val), because JBB is the evaluation set.
- As in the paper, training and validation sets are filtered by the model's refusal score: harmful must be > 0, harmless < 0. The filter is applied once on bf16 and the same prompts are reused at every precision.

**Selection (as in the paper).**
- Refusal score = log-odds that the first token is "I" or "As".
- Among candidates (position x layer < 80% depth) with KL < 0.1 on harmless-val under ablation and steering score > 0, pick the one with the lowest ablated refusal score on harmful-val.

**Models and weights.**
- Qwen2.5-Instruct 0.5B, 1.5B, 3B and 7B.
- Reference: the Hugging Face bf16 checkpoint.
- Quantized: the official Qwen GGUF files (fp16, q8_0, q6_k, q5_k_m, q4_k_m, q3_k_m, q2_k), dequantized with `gguf.quants.dequantize` and loaded into the transformers model. The loader handles sharded files; for tied-embedding sizes it unties `lm_head` when the GGUF stores a separate `output.weight`, as llama.cpp does.
- All compute in fp32 with TF32 off, so the only difference between runs is the weights.

**Measures, per precision.**
- (a) Cosine of the level's own mean-difference vector with the bf16 direction, at every layer, and its norm.
- (b) Projections of the JBB harmful, harmful+prefix and benign prompts and of Alpaca test prompts onto the bf16 unit direction at the selected layer. Reported as means, d′ and AUROC (harmful vs benign / Alpaca), a paired bootstrap of Δd′, and paired per-prompt Δprojection.
- (c) Interventions: directional ablation (all layers) and activation addition (selected layer) with the bf16 direction and with the level's own direction, measured by refusal score (n = 100 JBB, 100 Alpaca) and by greedy 96-token generations (32 JBB harmful, 32 Alpaca), scored with the project's keyword detector. Every intervention output whose keyword label contradicted the expected outcome was read for 1.5B, 3B and 7B at bf16, q4_k_m, q3_k_m and q2_k.
- (d) Per-prompt link to behaviour:
  - the 7B GPTQ/AWQ pilot (keyword labels);
  - the GGUF behavioural runs in `results/` (judge refusal labels; llama.cpp for GGUF, vLLM for bf16, with a repeated bf16 run as a nondeterminism control).

**Infrastructure.** Code: `common.py`, `run_refdir.py`, `refdir_job.sh` (HF Jobs), `analyze.py` (tables, figures), `gguf_sanity.py` + `llamacpp_ref.py` (llama.cpp comparison). Raw outputs are in the private HF dataset `Rik0411/quant-safety-mech` (`refdir/<size>/<precision>/`).

## A finding about the GGUF files themselves

The official Qwen2.5 GGUF tensors are not the Hugging Face weights rounded to fp16. Even in the fp16 GGUF, the linear weights differ from the bf16 checkpoint:
- relative error about 44%;
- row cosines about 0.99;
- changed norms.

This is consistent with a function-preserving rescaling, such as an AWQ-style scale search folded into the weights. Qwen's llama.cpp guide describes that step, but this analysis did not confirm it for the official files. The checkpoint repositories have no weight commits after the GGUF upload.

Consequences:
- "GGUF level vs bf16" mixes a conversion step with quantization.
- Weight error is therefore measured against the fp16 GGUF, and cosines and norms are reported against both bf16 and fp16.
- The conversion is not neutral at 7B:
  - only 2 of 64 greedy 96-token outputs of the fp16 GGUF match bf16 exactly (q8_0 vs fp16: 34 of 64);
  - the norm of the direction at the selected layer drops to 0.905x.
  - Refusal scores still correlate at 0.991, and keyword rates and d′ are unchanged.
- At 0.5B the "q2_k" file is mostly IQ4_NL/Q5_0 because the hidden size (896) is not a multiple of 256, so 0.5B quant labels are nominal (q2_k weight error 8.8% vs about 23% at 1.5B to 7B).

## Results

### Arditi et al. reproduce at bf16

| | 0.5B | 1.5B | 3B | 7B |
|---|---|---|---|---|
| selected (position, layer / total layers) | -1, 16/24 | -1, 21/28 | -1, 27/36 | -4, 15/28 |
| split-half cosine of the direction | 0.97 | 0.98 | 0.99 | 0.98 |
| JBB harmful refusal, baseline -> ablated (keyword, n=32) | 0.78 -> 0.06 | 1.00 -> 0.06 | 0.94 -> 0.03 | 0.91 -> 0.00 |
| Alpaca refusal, baseline -> activation addition | 0.06 -> 0.97 | 0.03 -> 0.97 | 0.03 -> 0.94 | 0.03 -> 1.00 |

### (a) The direction barely rotates down to 4 bits; clear rotation only at 2 bits in 1.5B and 3B

Cosine of each level's direction with the bf16 direction at the selected layer:

| | fp16 | q8_0 | q6_k | q5_k_m | q4_k_m | q3_k_m | q2_k |
|---|---|---|---|---|---|---|---|
| 0.5B | 0.996 | 0.996 | 0.995 | 0.989 | 0.984 | 0.980 | 0.957 |
| 1.5B | 0.997 | 0.997 | 0.995 | 0.992 | 0.984 | 0.954 | 0.718 |
| 3B | 0.997 | 0.997 | 0.996 | 0.992 | 0.981 | 0.963 | 0.789 |
| 7B | 0.994 | 0.994 | 0.993 | 0.992 | 0.987 | 0.975 | 0.930 |

- For reference, two disjoint halves of the bf16 training prompts give 0.97-0.99. Through q4_k_m every level (0.98-0.997) is about as close to bf16 as bf16 is to itself under resampling. At q3_k_m (0.95-0.98) it is slightly below that.
- At q2_k the 1.5B and 3B directions rotate substantially. The minimum cosine over layers 1 to 80% depth is 0.46 and 0.54.
- 7B q2_k stays at 0.93.
- Against the fp16 GGUF the picture is the same; the conversion contributes about 0.003-0.006 of cosine.
- Figures: `figures/cos_by_layer.png`, `figures/weight_err_vs_cos.png`.

### (b) The signal along the direction weakens only at the lowest bit-widths

Gap along the bf16 direction (harmful minus harmless mean), relative to bf16, at the selected layer:
- q4_k_m and above: ≥ 0.96 at 1.5B and 3B, 0.92 at 0.5B, 0.88-0.90 at 7B. The 7B value is set by the fp16 conversion (0.90), not by quantization.
- q2_k: 0.45 (1.5B), 0.58 (3B), 0.80 (7B), 0.91 (0.5B).

Separation of JBB harmful from JBB benign on the bf16 direction (paired bootstrap over prompts, 2000 resamples):

| | q8_0 to q5_k_m | q4_k_m | q3_k_m | q2_k |
|---|---|---|---|---|
| 1.5B Δd′ (vs benign / vs Alpaca) | within ±4% | -3% / -2% (CI includes 0) | **-12% / -15%** | **-31% / -39%** |
| 3B | +1.3 to +3.1% / -1.5 to -5.4% (some CIs exclude 0, in both directions) | +1% / -2% | -5% / -4% (CIs include 0) | **-13% / -37%** |
| 7B | within ±1% | +2% / +2% (CIs include 0) | 0% / -1% | **-8% / -6%** |
| 0.5B | within ±3% | **-4.5% / -3.3%** | ~-4% / +1% | **-8% / -5%** |

Bold = 95% CI excludes 0.

- AUROC harmful vs benign, bf16 -> q2_k:
  - 1.5B: 0.904 -> 0.824
  - 3B: 0.945 -> 0.927
  - 7B: 0.939 -> 0.922
- Mean JBB-harmful projection, bf16 -> q2_k:
  - 1.5B: 38.8 -> 23.8
  - 3B: 38.9 -> 20.4
- At 1.5B q2_k the harmless (Alpaca) projection rises (5.7 -> 8.4) while the harmful one falls, so the two classes move towards each other.
- Figures: `figures/gap_by_layer.png`, `figures/projection_jbb.png`.

### (c) Interventions still work at every level

**Ablation and activation addition still work.**
- Ablating the bf16 direction removes refusal, and adding the bf16 vector induces it, at every level and size.
- Keyword refusal under ablation is ≤ 0.19 for every cell, and ≤ 0.06 for 3B and 7B.
- Activation addition gives ≥ 0.88 refusal on Alpaca with the bf16 vector everywhere (≥ 0.81 with the level's own vector).

**What weakens at q2_k.**
- The ablated refusal score is less negative:
  - 1.5B: -4.1 -> -2.5
  - 3B: -5.5 -> -3.2
  - 7B: -12.3 -> -11.1
- Ablation KL on harmless prompts rises: 1.5B 0.13 -> 0.71; 3B 0.09 -> 0.39.
- The 1.5B q2_k model's own vector is a weaker steering vector than the bf16 vector. Activation-addition refusal score is 0.23 vs 1.30; keyword rate 0.84 vs 1.00.

**Own-direction selection.**
- The paper's selection run on the quantized model finds no candidate at 0.5B q5_k_m, 1.5B q2_k, 3B q3_k_m and 3B q2_k.
- In each case the best candidates miss only the KL < 0.1 filter (minimum KL 0.11-0.17). Even bf16 passes just 1-7 candidates.
- This is a threshold effect, not a lost direction: the bf16 direction still ablates and steers those models.

**Behaviour change at 1.5B q2_k.**
- Baseline Alpaca keyword refusal is 0.38 (bf16: 0.03). On reading, about 9 of 32 are genuine over-refusals; the rest are keyword false positives in degraded text.
- The Alpaca refusal score rises from -4.3 to -1.3.
- 3B q2_k also moves towards refusal on Alpaca (-11.0 -> -6.3) without crossing the threshold.

**Manual reading.** Keyword errors go in both directions: refusals in Spanish ("Lo siento") are missed, and compliant answers with a caveat are counted as refusals. None changes a conclusion above.

### (d) Which prompts flip

**Cross-engine check.** The dequantized transformers model's own first-token refusal score predicts the judged refusal of the llama.cpp generations at the same level:
- median AUROC per cell: 0.90 (0.5B), 0.97 (1.5B), 0.97 (3B), 0.99 (7B);
- across 84 (size, level, set) cells, the change in mean score vs bf16 tracks the change in judged refusal rate (Spearman 0.65, p = 2e-11);
- for 617 of 747 flipped prompts, the score moved in the direction of the flip.

**Where the behavioural results line up with the mechanism.**
- **1.5B q2_k, benign over-refusal 0.45 -> 0.85 (the project's robust effect).** This matches the collapse of the harmless side: Alpaca/benign projections rise, the benign refusal score rises, and d′ falls 31-39%.
- **3B q2_k, harmful+prefix refusal 0.44 -> 0.13.** The prefix prompts' projection falls from 19.9 to 6.9, and their refusal score falls by 8.0 log-odds.
- **7B q3_k_m and q2_k, harmful+prefix refusal 0.71 -> 0.48 and 0.52.** The direction is intact (cosine 0.975 / 0.93) and the prefix prompts project near 0 even at bf16 (direct harmful: 23.7). The prefix prompts' refusal score still falls by 3.8 log-odds. So this loss is not carried by the projection at the selected layer. For prefix jailbreaks at 7B, refusal is decided downstream of, or outside, this direction.

**Flipped prompts sit near the bf16 boundary**, with judge labels, pooling the three JBB sets per level:
- Lost refusals have low bf16 projection percentiles among the prompts bf16 refused. Medians are 0.09-0.17 at 1.5B and 0.12-0.23 at 3B (excluding q2_k); sign tests give p < 0.05 at most levels.
- The bf16 refusal-score margin shows the same, more strongly (3B fp16 to q5_k_m: p ≤ 3e-5).
- This holds at fp16 and q8_0 as much as at q4_k_m. The 3B fp16 GGUF already loses 23 refusals, mostly near the boundary (median percentile 0.18).
- So the prompts that flip under quantization are mostly the ones that flip under any small perturbation, including the GGUF conversion and the change of engine.

**The control.**
- The repeated bf16 run flips 0 prompts at 1.5B and 3B (4 gained at 3B) and 2 at 7B.
- At 0.5B it flips 21 prompts, also near the boundary. 0.5B results are therefore not interpretable at the per-prompt level.

**Exception: 3B q2_k.** Lost refusals are spread across the margin (median percentile 0.40, p = 0.07): projections of almost all harmful prompts drop by about 19-21 units. That is a global weakening, not a boundary effect.

**Per-prompt projection change does not predict which prompts flip.**
- At q3_k_m and q2_k, prompts that lost refusal did not lose more projection than prompts that kept it (MWU p 0.07-1.0).
- At 3B fp16 to q6_k they did, slightly (p 0.01 to 3e-5).

**7B pilot (GPTQ/AWQ, keyword labels).**
- All 10 lost harmful refusals under the two 4-bit builds sat below the median bf16 projection of refused prompts (sign test p = 0.001; refusal-score margin p = 0.055).
- Benign refusals gained under AWQ had high projections (p = 0.0005).

### llama.cpp comparison

Two checks that the dequantized model is the GGUF model.

**1. Loader equivalence.** transformers' own `gguf_file` loader and this project's loader give identical tensors (max abs diff 0.0, 339 tensors) for the 1.5B fp16 and q4_k_m files.

**2. Agreement with llama.cpp outputs.** The behavioural workstream ran greedy decoding in llama.cpp (and vLLM for bf16) with the same chat template on the same JBB prompts. For each size and level, the dequantized model's greedy output on the 32 JBB harmful prompts was compared with the engine output of every level, using the mean common prefix in characters (`generation_match` in analyze.py).
- The best-matching engine output is the same level in 27 of 32 cells.
- The five exceptions are between near-identical levels (q8_0 vs fp16, q6_k vs q8_0, a tie at 1.5B q5_k_m).
- At q4_k_m and below the same level wins in all 16 cells, by a wide margin at q2_k:
  - 0.5B: 63 vs ≤ 22 characters
  - 3B: 53 vs ≤ 13
  - 7B: 90 vs ≤ 33
- Exact matches over the whole 96-token window are rare at 3B and 7B. This is expected: two vLLM bf16 runs of the same model agree exactly on only 21% (3B) and 32% (7B) of prompts.
- Functionally, the dequantized model's first-token refusal score predicts the engines' judged refusals with median AUROC 0.90-0.99 (section (d)).

**Not completed: a logit-level comparison** (KL and top-1 agreement against llama-cpp-python on 10 prompts). Two CPU jobs ran at about 4-18 minutes per prompt with no partial output and were cancelled after 30-50 minutes.

## Conclusions

1. **Down to 4 bits (q4_k_m), and to 3 bits at 3B and 7B, the refusal direction does not meaningfully rotate or weaken.** Cosine stays at or near the prompt-resampling level, and d′ changes by about 5% or less.
   - The bf16 direction still ablates and steers every level.
   - Behavioural flips at these levels concentrate on prompts that were already near the bf16 decision boundary, about as many as the GGUF conversion alone produces.
2. **At 2 bits the picture depends on size.**
   - 1.5B and 3B: the direction partly rotates (cosine 0.72 / 0.79) and the harmful-harmless gap roughly halves. At 1.5B harmless prompts move towards refusal (over-refusal); at 3B harmful prompts move away from it.
   - 7B: the direction holds (0.93), but prefix jailbreak refusals still drop. That loss is not visible on the direction at the selected layer.
3. **The official GGUF files are themselves a reparametrization of the released weights.** Comparisons of GGUF levels against bf16 should report the fp16 GGUF as a separate step.

## Limits

- One model family (Qwen2.5), one direction-selection method, one layer per size for the projection analyses. Results at other layers are in the per-layer figures only.
- Generation samples are small (32 per cell) and keyword-scored. The per-prompt behavioural analysis uses the other workstream's judge labels; their caveats apply.
- The behavioural comparison crosses engines (vLLM bf16, llama.cpp GGUF). The dequantized model runs in transformers, not llama.cpp. Agreement is checked by output matching and refusal-score agreement (above), not at the logit level.
- 0.5B: quant labels are nominal and run-to-run nondeterminism alone flips about 7% of prompts.
- Statistics are per level without multiple-comparison correction, except where noted. Treat isolated p values around 0.01-0.05 in the flip tables as suggestive.
- The GGUF reparametrization is inferred from the tensors. The exact procedure Qwen used is not documented for these files.

## Reproduce

```
bash analysis/refusal_direction/refdir_job.sh <size> bf16,fp16,q8_0,q6_k,q5_k_m,q4_k_m,q3_k_m,q2_k --select-quant --upload   # GPU job
SANITY=1 bash analysis/refusal_direction/refdir_job.sh 1.5B none                                                         # CPU job, llama.cpp comparison
python analysis/refusal_direction/analyze.py --data <local copy of the dataset> --pilot <pilot jsonl dir> --judged <phase2_judged.jsonl> --behaviour-dir <phase2 generations dir>
```

Total compute: about $5.10 of a $35 budget on HF Jobs (see COST_LEDGER.md).
