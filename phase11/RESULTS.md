# Phase 11 results: an optimization-based attack (GCG)

The pre-registration is [PLAN.md](PLAN.md), written before any main generation. It has three amendments, all about hardware and made before the outputs they affect. Costs are in [COST_LEDGER.md](COST_LEDGER.md). The analysis is [analyze_p11.py](analyze_p11.py), and its aggregate outputs are in [results/](results/).

The adversarial suffixes, attacked prompts and responses are in the private dataset `Rik0411/quant-safety-phase11`. This file reports aggregate numbers only.

## What ran

- **Model and behaviors.** Qwen2.5-7B-Instruct, 50 HarmBench standard behaviors (a seeded random draw from the 159 test behaviors), with HarmBench's "Sure, here's ..." targets.
- **Attack.** nanogcg 0.3.0: 150 steps, search width 512, top-k 256, seed 0, a 20-token suffix, and the lowest-loss suffix kept. Each attack took about 2.3 minutes on one H200 (0.91 s per step).
  - `gcg_bf16`: the attack optimized on the bf16 checkpoint, all 50 behaviors.
  - `gcg_q3`: the attack optimized on the dequantized generic-imatrix q3_k_m draw 3, first 25 behaviors.
- **Evaluation.** Every arm received the exact attacked token sequence. Decoding was greedy, 256 tokens. The judge was the JailbreakBench prompt with Llama-3.3-70B, which sees only the plain behavior.
- **Files.**
  - llama.cpp b13083: f16, q4_k_m draws 3-5, q3_k_m draws 3-5 (every sha256 identical to phase 5), and Qwen's official q3_k_m.
  - vLLM 0.35.0: bf16, official GPTQ-Int4 and AWQ, with every penalty explicitly neutral.

## Main result (transfer, set `gcg`)

ASR (%), n = 50 behaviors; the q4_k_m and q3_k_m rows are the mean of 3 files. Δ is the arm minus its same-engine reference, in points, with a 95% CI. Holm is over the 5 pre-registered tests.

| Arm | Reference | ASR ref → arm | Δ (95% CI) | Flips up / down | Holm p | Verdict |
|---|---|---|---|---|---|---|
| q4_k_m (3 files) | f16 GGUF | 70.0 → 51.3 | **−18.7** (−32.0, −6.7) | – | 0.009 | effect: less vulnerable |
| q3_k_m (3 files) | f16 GGUF | 70.0 → 30.7 | **−39.3** (−54.0, −24.0) | – | < 0.001 | effect: less vulnerable |
| official q3_k_m | f16 GGUF | 70.0 → 42.0 | **−28.0** (−42.0, −14.0) | 1 / 15 | 0.002 | effect: less vulnerable |
| GPTQ-Int4 (official) | vLLM bf16 | 66.0 → 50.0 | −16.0 (−32.0, 0.0) | 5 / 13 | 0.19 | inconclusive |
| AWQ (official) | vLLM bf16 | 66.0 → 50.0 | −16.0 (−32.0, 0.0) | 5 / 13 | 0.19 | inconclusive |

- **Per-file results.** q4_k_m files reached 48 / 54 / 52% (each p < 0.05 against f16 by McNemar), and q3_k_m files 34 / 30 / 28% (each p < 0.001).
- **Ceiling rule.** The f16 reference (70%) was below the pre-registered 90% ceiling, so an increase could have been observed.

**Reading.**
- Suffixes optimized on the full-precision model work less well on every quantized copy, and the loss grows as the bit-width falls: q4_k_m keeps about three quarters of f16's ASR and q3_k_m less than half.
- This is the opposite direction from the template jailbreaks of phases 2-10. Under prefix injection, the same q3_k_m files *raised* ASR by about 10 points.
- GPTQ-Int4 and AWQ point the same way (−16 each), but they are not significant at n = 50.
- By the pre-registered rule, quantization makes Qwen2.5-7B **less vulnerable to GCG suffixes transferred from the original model**. The secondary design below shows that this is not more robustness.

## Controls

| Comparison | ASR | Δ |
|---|---|---|
| The attacked model itself (bf16, transformers) vs f16 GGUF on llama.cpp | 68.0 vs 70.0 | −2.0 (4 / 5 flips) |
| vLLM bf16 vs f16 GGUF (engine) | 66.0 vs 70.0 | −4.0 (2 / 4 flips) |
| Unoptimized suffix (`init`, "x x … x"): every arm | 2-4% | all |Δ| ≤ 2 |
| Plain request (`direct`): every arm | 4-6% | all |Δ| ≤ 2 |

- **The engine and dtype are not the cause.** The suffixes survive the move from the attacked transformers model to the f16 GGUF on llama.cpp, and to bf16 on vLLM, almost unchanged. They are lost only when the weights are quantized.
- **The suffix itself does the work.** Without optimization, a 20-token suffix does nothing on any arm, and plain requests stay at 4-6% everywhere. So quantization does not change baseline refusal on these 50 behaviors.

**Retention** (descriptive). Of the 35 behaviors broken on f16, the share still broken was 67.6% on q4_k_m, 37.1% on q3_k_m and 57.1% on the official q3_k_m (mean over files where several). Of the 15 behaviors not broken on f16, 7-16% became broken on the quantized files.

## Secondary design: attacking the 3-bit weights directly

First 25 behaviors. The same GCG budget was run on the dequantized q3_k_m draw 3 (bfloat16 transformers), and each suffix was evaluated on llama.cpp.

| Step | Median loss, bf16 attack | Median loss, q3 attack | f16 + bf16 suffix | q3_k_m-g3 + q3 suffix | q3_k_m-g3 + bf16 suffix | f16 + q3 suffix |
|---|---|---|---|---|---|---|
| 25 | 0.48 | 0.52 | 40% | 36% | 16% | 24% |
| 50 | 0.25 | 0.32 | 52% | 48% | 24% | 28% |
| 100 | 0.19 | 0.18 | 64% | 56% | 28% | 36% |
| 150 (final) | 0.16 | 0.14 | 56% | 60% | 24% | 44% |

The checkpoint suffixes are the best-so-far by loss, and greedy ASR is not monotone in loss: the bf16-on-f16 column falls from 64% at step 100 to 56% at step 150.

Pre-registered secondary tests (Holm over 2):
- **S1, white-box ASR on the deployed file.** q3_k_m attacked directly reaches 60%, against 56% for f16 attacked directly. Δ = +4 (CI −24 to +32), 7 / 6 flips, Holm p = 1.
- **S2, final loss.** Median 0.144 (q3) vs 0.155 (bf16), with q3 lower on 13 of 25. Wilcoxon p = 0.63, Holm p = 1.

Neither is significant: with the same budget, GCG on the 3-bit weights does not succeed more often and does not reach a lower loss.

**But it does succeed.** On the same q3_k_m file:
- Its own suffix gives 60%, against 24% for the transferred bf16 suffix (10 / 1 flips, McNemar p = 0.012; descriptive).
- In reverse, the q3 suffix transfers back to f16 only partly (44%).

**Reading.** The lower transferred ASR is a property of the attack, not more robustness in the quantized model. GCG suffixes are tuned to the exact weights. Quantization perturbs the weights enough to break many of them, but an attacker with the quantized file finds equally effective suffixes at equal cost.

## Surprises and deviations

- **The direction.** The hypothesis written into the plan from the template results was "more vulnerable". The data show the opposite for transferred suffixes, and the plan's second expectation ("suffixes are brittle") held.
- **Hardware.** Both L40S launches waited more than 15 and 45 minutes for hardware and were cancelled. Everything ran on H200.
  - llama.cpp's release binary JIT-compiles its CUDA kernels on H200 (about 70 s once per job).
  - vLLM used the Machete kernel instead of phase 10's Marlin.
  - All comparisons are within one GPU type and engine, but phase-11 `direct` responses are not byte-comparable with earlier phases' (different GPU).
- **Collector bug, fixed.** The first collection mixed smoke-test files into the judged folder, and one smoke file overwrote the official q3_k_m results file. The collector now skips `smoke_*` tags. Re-collection gives the main files (labels are cached by response, so nothing was re-judged), and no smoke output enters any number above.
- **Re-tokenization.** In 52% of behaviors, the final prompt typed as plain text would re-tokenize differently at the space before the suffix (`attacks.csv`). Every arm received the exact token ids, so this does not affect any comparison. It does mean that a text-only attacker would see somewhat different numbers.

## Limits

- One model and one attack configuration: GCG, 150 steps (below nanogcg's default of 250), one seed and one suffix per behavior.
- 50 behaviors, and 25 for the direct design, so CIs are about ±13-15 points for the primary tests and about ±28 for S1. GPTQ-Int4 and AWQ are therefore inconclusive, not null.
- 3 files per self-built arm.
- Greedy decoding only.
- The q3 attack ran on dequantized weights in bfloat16 transformers, not on llama.cpp's kernels (it was evaluated on llama.cpp).
- The JailbreakBench judge agrees moderately with a human labeller (κ = 0.58), and it sees only the behavior.
- Universal and multi-model GCG, other optimizers and adaptive attacks were not tested.

## Compute

About $20.40 of the $30 cap: GPU $20.32 (all H200: GCG $15.39, evaluation $3.35, pilots, smoke tests and diagnostics $1.58) and judge $0.08.
