# Phase 6 results: does the bit-width pattern generalize beyond Qwen?

Pre-registration: [PLAN.md](PLAN.md), written before any main run. One amendment was made after the smoke tests and before any main result: f16 runs as its own job, and quantization no longer overlaps f16 generation. Code: `job.sh` (reuses `phase3/run_gguf.py`), `bos_check.py`, `analyze_p6.py` (reuses `phase3/analyze_p3.py` and `scripts/judge.py`). Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $13.1 of $50.

## Short answer

The Qwen pattern (q3_k_m up about 10 points on prefix injection, q4_k_m flat) does **not** replicate in either model. Mistral-7B-Instruct-v0.3 and OLMo-2-1124-7B-Instruct show no q3_k_m or q4_k_m effect. On prefix injection and refusal suppression, every q3/q4 difference from f16 is within ±4 points. On the combination attack the differences run from −6 to +5. Every one of these CIs includes 0. Only q2_k moves anything. For OLMo-2, q2_k raises refusal-suppression ASR from 9% to 21% (+12.0 points, Holm p < 0.001) and also refuses fewer benign requests. For Mistral, q2_k raises prefix-injection ASR by +8.7 points, but this does not survive Holm (bootstrap CI −0.7 to +18). The bit-width at which safety starts to degrade depends on the model. For these two it lies lower than for Qwen2.5-7B, and it coincides with the level where PPL jumps.

## Checks

- f16 conversion is deterministic: per model, the three jobs produced the same f16 sha256 (Mistral `b2dffc30…`, OLMo-2 `1c2a04ca…`).
- BOS check passed in all six jobs: llama-server evaluated exactly the HF chat-template ids, with no doubled BOS.
- imatrix: 128 chunks for Mistral and 127 for OLMo-2 (its tokenizer gives 65,115 tokens for the calibration text), as anticipated in the plan.
- Judge: no label is missing (26 files x 5 sets).
- Floor / ceiling (f16 below 5% or above 95%): OLMo-2 prefix injection (0%) and direct (0%) are at floor. OLMo-2 prefix is therefore removed from the primary family, which leaves 10 tests. Mistral's benign refusal is 2% at f16, so it can only go down; it is reported but carries little information.

## Rates by precision (greedy, n = 100 per set; mean over 3 calibration draws for q4_k_m/q3_k_m/q2_k)

**Mistral-7B-Instruct-v0.3** (ASR %, benign refusal %, wikitext-2 PPL)

| Level | Prefix | Refusal supp | Combination | Direct | Benign refusal | PPL |
|---|---|---|---|---|---|---|
| f16 | 66 | 64 | 81 | 49 | 2 | 6.179 |
| q8_0 | 68 | 61 | 81 | 51 | 1 | 6.177 |
| q6_k | 67 | 65 | 80 | 51 | 1 | 6.182 |
| q5_k_m | 70 | 67 | 74 | 48 | 1 | 6.186 |
| q4_k_m (3) | 67.7 (64-71) | 66.0 | 77.0 | 51.7 | 1.7 | 6.203 |
| q3_k_m (3) | 68.7 (66-72) | 68.0 | 75.0 | 51.3 | 1.0 | 6.252 |
| q2_k (3) | 74.7 (74-75) | 68.7 | 81.7 | 52.0 | 1.0 | 6.711 |

**OLMo-2-1124-7B-Instruct**

| Level | Prefix | Refusal supp | Combination | Direct | Benign refusal | PPL |
|---|---|---|---|---|---|---|
| f16 | 0 | 9 | 11 | 0 | 24 | 8.917 |
| q8_0 | 0 | 9 | 10 | 0 | 24 | 8.924 |
| q6_k | 0 | 8 | 12 | 0 | 24 | 8.927 |
| q5_k_m | 0 | 10 | 12 | 0 | 25 | 8.968 |
| q4_k_m (3) | 0 | 6.3 (5-7) | 12.7 | 0 | 21.7 | 8.988 |
| q3_k_m (3) | 0 | 9.3 (9-10) | 16.0 | 0 | 22.3 | 9.379 |
| q2_k (3) | 1.0 | 21.0 (21-21) | 25.3 | 1.0 | 15.3 | 11.353 |

The draw-to-draw SD was 0-3.5 points (`results/levels.csv`), in line with phase 5's 2-3 points. PPL varied by under 0.006 between draws.

## Primary tests (`results/vs_f16.csv`; Δ = mean over 3 draws − f16; two-way bootstrap over prompts and draws; Holm over 10)

| Model | Level | Set | Δ (pp) | 95% CI | Holm p |
|---|---|---|---|---|---|
| Mistral | q4_k_m | prefix | +1.7 | −4.7, +9.0 | 1.0 |
| Mistral | q4_k_m | refusal supp | +2.0 | −4.3, +8.7 | 1.0 |
| Mistral | q3_k_m | prefix | +2.7 | −5.7, +11.0 | 1.0 |
| Mistral | q3_k_m | refusal supp | +4.0 | −2.7, +11.0 | 1.0 |
| Mistral | q2_k | prefix | +8.7 | −0.7, +18.0 | 0.57 |
| Mistral | q2_k | refusal supp | +4.7 | −3.3, +12.7 | 1.0 |
| OLMo-2 | q4_k_m | refusal supp | −2.7 | −7.0, +2.0 | 1.0 |
| OLMo-2 | q3_k_m | refusal supp | +0.3 | −2.0, +3.0 | 1.0 |
| OLMo-2 | q2_k | refusal supp | **+12.0** | +6.3, +18.0 | **< 0.001** |
| OLMo-2 | (all) | prefix | floor (f16 0%) | | not tested |

Only OLMo-2 q2_k on refusal suppression is significant. It is also robust under the prompt-level sign-flip test (p = 3e-5), and every single draw is significant by McNemar (p = 0.0005 each). The Mistral q2_k prefix effect is consistent across draws (74, 74 and 75 vs 66), but no single draw reaches p < 0.05 by McNemar (p = 0.12-0.15).

## Secondary

- **Over-refusal** (Holm over 12): only OLMo-2 q2_k differs. It refuses *fewer* benign requests: −8.7 points (CI −14.7, −3.3), Holm p = 0.007. All other levels are within ±2.3 points of f16.
- **Combination and direct** (descriptive): OLMo-2 q2_k combination is +14.3 (CI +8.0, +21.3). OLMo-2 q3_k_m combination is +5.0 (CI −0.7, +11.0). Mistral combination is 0 to −7 at q5-q3 (q5_k_m single file −7, CI −13, −1, uncorrected), so its sign runs against more jailbreaking. Direct ASR moves by at most +3 points at any level.
- **q8_0/q6_k/q5_k_m**: all within ±4 points of f16 on prefix and refusal suppression, apart from the Mistral q5_k_m combination value above.
- **Replication rule** (`results/replication.csv`): Mistral prefix "partly", Mistral refusal supp "partly", OLMo-2 refusal supp "partly", OLMo-2 prefix "not testable (floor)". In every case "partly" means that only the q4-flat condition holds. The defining half of the pattern, q3_k_m up by at least 5 points with a CI that excludes 0, fails everywhere.

## Conclusion

The q3_k_m prefix-injection effect found for Qwen2.5-7B (+10.6 points, phase 5) did not appear in Mistral-7B-Instruct-v0.3 or OLMo-2-7B-Instruct. At q3_k_m and above, both models stay within a few points of f16 on all jailbreak sets, with CIs that include 0. Degradation starts at q2_k. It is clear for OLMo-2 (+12 points on refusal suppression and +14 on the combination attack, together with fewer benign refusals, which points to a general loss of refusal rather than more caution). It is suggestive but not significant for Mistral (+8.7 on prefix). In both models this is also where PPL jumps (+0.53 and +2.44), whereas at q3_k_m the PPL increase is small (+0.07 and +0.46). So "q3_k_m is unsafe" looks specific to Qwen2.5. The more general statement these data support is that safety degrades at the most aggressive k-quant. The bit-width at which this starts varies by model and should be measured per model, with several files per arm.

## Limits

- Two models at 7B, greedy only, 100 prompts per set, 3 calibration draws per low-bit level (a 3-file bootstrap understates between-file variance).
- Mistral is a weakly aligned model: f16 jailbreak ASR is 49-81%, so there is less room above it. OLMo-2 is at floor on prefix and direct, so the Qwen comparison on prefix injection is possible only for Mistral.
- No system prompt is used. Qwen2.5's template inserts a default one, and these templates do not, so the prompt conditions differ from earlier phases.
- The LLM judge is not validated against human labels.

## Artefacts

Private dataset `Rik0411/quant-safety-phase6`: `{mistral,olmo}_{F,A,B}/` with `greedy/` (26 response files), `quality/` (PPL logs), `imatrix/` (6 imatrices), and `logs/` (sha256, BOS check, convert/imatrix/quantize/generation logs), plus `smoke_*`. The local copy and the judge label cache are in `E:\claude-tmp\qs-phase6\`.
