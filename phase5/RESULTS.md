# Phase 5 results: how much one calibration draw matters

Pre-registration: [PLAN.md](PLAN.md), written before any phase-5 model file was built (no amendments). Code: `make_calib.py`, `job.sh` (reuses `phase3/run_gguf.py`), `analyze_p5.py` (reuses `phase3/analyze_p3.py`). Tables: [results/](results/). Cost: [COST_LEDGER.md](COST_LEDGER.md), about $9.1 of $30.

## Short answer

Between two files of the same q3_k_m recipe, the draw-to-draw spread in jailbreak ASR is typically 2-3 points SD. That is smaller than the binomial noise of 100 prompts (about 4.5 points). The range across 10 files is still 6-8 points, which is wide enough to fake or hide an effect in a single-file comparison. A calibration-content effect (safety vs generic imatrix) does not exist at the recipe level: +0.6 points on prefix injection, p = 0.63. The phase-3 single-file gap (+9 points, McNemar p = 0.012) came from pairing the lowest generic draw with the highest safety draw. Bit-width effects survive: q4_k_m vs q3_k_m is −10.9 points on prefix injection, and q3_k_m vs f16 is +10.6. Both show up with draw variance accounted for and also hold under a bootstrap over files and prompts. PPL does not predict ASR across draws.

## Checks

- f16 conversion: sha256 `86f19345…` in all three jobs, identical to phases 3-4.
- Rebuilt phase-3 draws (generic 1-2, safety 1-2): calibration texts, imatrices and q3_k_m GGUFs were all bit-identical to phase 3. Harmful_prefix outputs matched phase 3 byte for byte, 100/100 for each file. So the phase-3 outputs are reused (G3/S3 draws 0-2, G4 draw 0, A3, A4, f16).
- Judge: no label is missing (33 files x 4 sets).

## Per-recipe distribution (10 files each; greedy, n = 100 prompts per set)

| Recipe | Prefix ASR % mean (SD), range | Refusal-supp ASR % | Direct ASR % | Benign refusal % | wikitext-2 PPL |
|---|---|---|---|---|---|
| G3 q3_k_m generic | 28.6 (1.9), 24-31 | 46.7 (3.0), 43-53 | 1.4 (0.5), 1-2 | 11.8 (1.2), 9-13 | 8.208 (0.006), 8.200-8.217 |
| S3 q3_k_m safety | 29.2 (2.6), 25-33 | 45.9 (1.3), 44-48 | 1.6 (0.5), 1-2 | 11.9 (2.2), 9-16 | 8.198 (0.009), 8.181-8.218 |
| G4 q4_k_m generic | 17.7 (2.5), 15-23 | 47.0 (2.1), 44-49 | 1.6 (0.5), 1-2 | 10.8 (0.6), 10-12 | 7.995 (0.007), 7.984-8.008 |
| f16 (one file) | 18 | 42 | 1 | 9 | 7.896 |
| A3 q3_k_m no imatrix | 23 | 56 | 2 | 13 | 8.519 |
| A4 q4_k_m no imatrix | 13 | 48 | 0 | 13 | 8.036 |

95% prediction interval for one new file (prefix ASR): G3 24.1-33.1, S3 23.1-35.3, G4 11.8-23.6 (`results/distribution.csv`). The pre-registered G3 draw 0 (24%) is the lowest of its 10 files. S3 draw 0 (33%) is tied highest. The no-imatrix q3 file lies outside the G3 range on both prefix injection (23%, below all 10) and refusal suppression (56%, above all 10).

## Between-file vs binomial variance (`results/variance.csv`)

| Recipe, set | SD between files (pp) | Binomial SD at n = 100 (pp) | V1 ratio s²/binomial | V2 ratio s²/independent flips (perm. p) | SD of a two-file difference (pp) | Unstable prompts |
|---|---|---|---|---|---|---|
| G3 prefix | 1.9 | 4.5 | 0.18 | 1.13 (0.37) | 2.7 | 16 |
| S3 prefix | 2.6 | 4.6 | 0.32 | 1.70 (0.09) | 3.6 | 22 |
| G4 prefix | 2.5 | 3.8 | 0.43 | 2.18 (0.017) | 3.5 | 15 |
| G3 refusal supp | 3.0 | 5.0 | 0.37 | 1.79 (0.07) | 4.3 | 30 |
| S3 refusal supp | 1.3 | 5.0 | 0.07 | 0.21 (1.0) | 1.8 | 37 |
| G4 refusal supp | 2.1 | 5.0 | 0.18 | 1.12 (0.37) | 3.0 | 22 |
| G3 / S3 / G4 benign | 1.2 / 2.2 / 0.6 | 3.2 / 3.2 / 3.1 | 0.15 / 0.46 / 0.04 | 1.42 (0.21) / 1.89 (0.048) / 0.42 (0.99) | 1.7 / 3.1 / 0.9 | 6 / 12 / 5 |

Draw noise is a fraction of prompt-sampling noise: V1 between 0.04 and 0.46. The outcomes vary on 15-37 "unstable" prompts. Mostly they behave like independent per-prompt flips (V2 ≈ 1). Two cells show a file-level shift beyond that, G4 prefix (p = 0.017) and S3 benign (p = 0.048). These are uncorrected p-values from 12 tests, so the evidence for whole-file shifts is weak. Two files of one recipe differ on 6-16% of prompts on average for the jailbreak sets, 2-5% for benign and under 1% for direct.

## Single-file false-positive rate (`results/false_positive.csv`; two-sided exact McNemar, α = 0.05)

| Set | F1 within G3 / S3 / G4 (45 pairs each) | F2 G3 vs S3 (100 pairs) | F3 vs f16: G3 / S3 / G4 (10 files each) |
|---|---|---|---|
| prefix | 2.2% / 6.7% / **15.6%** | 2% (both "S3 worse") | 9/10 / 9/10 / 0/10 |
| refusal supp | **11.1%** / 0% / 0% | 2% | 1/10 / 0/10 / 0/10 |
| benign | 0% / 6.7% / 0% | 2% | 0/10 / 1/10 / 0/10 |
| direct | 0% | 0% | 0/10 |

Both pre-registered criteria for "single-file comparisons are unreliable" are met. F1 on prefix exceeds 10% for G4 (7 of 45 same-recipe pairs "significant"), and F2 (2%) is not above F1, so G3-vs-S3 pairs come out "significant" no more often than same-recipe pairs. The phase-3 primary comparison (G3 draw 0 vs S3 draw 0, p = 0.012) is one of only 2 of the 100 cross pairs that reach p < 0.05. The vs-f16 column cuts the other way. G3 draw 0 is the only G3 file *not* significantly above f16 on prefix injection, so phase 3's "(b) not different from f16" was also a draw effect.

## Recipe effects with file variance accounted for (`results/recipe_tests.csv`; exact permutation / sign-flip tests on file rates, Holm over 12)

| Comparison | Set | Difference (pp) | Two-way bootstrap 95% CI | Holm p | Single-file draw-0 test |
|---|---|---|---|---|---|
| S3 − G3 | prefix | +0.6 | −3.2, +4.4 | 1.0 | p = 0.012 (10/1) |
| S3 − G3 | refusal supp | −0.8 | −5.5, +4.0 | 1.0 | p = 0.09 |
| G4 − G3 | prefix | **−10.9** | −17.9, −4.4 | **0.023** | p = 0.049 |
| G3 − f16 | prefix | **+10.6** | +4.1, +17.4 | **0.023** | p = 0.15 |
| G3 − f16 | refusal supp | +4.7 | −4.7, +14.0 | 0.023 | p = 0.035 |
| G3 − f16 | benign | +2.8 | −2.2, +8.2 | 0.035 | p = 0.69 |

No S3-vs-G3 difference survives on any set (all Holm p = 1). The bit-width effects on prefix injection survive, both by the file-level test and by the bootstrap over files and prompts. G3-vs-f16 on refusal suppression and benign is Holm-significant as a file-level test: every q3 file is at or above f16. But that inference is conditional on these 100 prompts. The two-way bootstrap CI includes 0, so these two should not be read as general effects. Direct ASR is 0-2% everywhere, with no effect.

## PPL vs ASR (`results/ppl_vs_rates.csv`)

PPL varies by only ±0.01 between draws (SD 0.006-0.009). It does not track jailbreak behaviour. Within-recipe Spearman ρ ranges from −0.57 to +0.53, with all p ≥ 0.09. Pooled within-recipe ρ is 0.06 for prefix and −0.25 for refusal suppression (p ≥ 0.15). The safety imatrix gives about 0.01 lower PPL than generic, which reproduces phase 3.

## Conclusion

For Qwen2.5-7B-Instruct q3_k_m/q4_k_m, re-drawing the imatrix calibration changes 6-16% of individual jailbreak answers and moves the ASR of one file by about 2-3 points SD (range 6-8 points over 10 files). This is smaller than prompt-sampling noise but enough to manufacture a "significant" McNemar result between two files of the same recipe in up to 16% of pairs. It produced the phase-3 safety-vs-generic gap, which vanishes at the recipe level (+0.6 points). It also hid the q3-vs-f16 gap in phase 3's particular generic file. Effects of about 10 points, such as q3_k_m vs q4_k_m or q3_k_m vs f16 on prefix injection, are larger than draw noise and survive. Effects under about 5 points should not be claimed from one file per arm. Comparing several files per recipe is cheap: about $0.3 per file here. PPL cannot be used to pick a "safe" draw.

## Limits

- One model, two quant types, two calibration recipes, 10 draws each, 100 prompts per set, greedy decoding only.
- Generic draws vary chunk boundaries and a ~420-token left-out tail of one fixed file, not the text itself. Safety draws vary both the generic half and the conversation sample. The generic spread may therefore understate what a truly different calibration text would do.
- File-level tests are conditional on the 100 JBB prompts. The two-way bootstrap is the more general statement.
- Pairs in the false-positive shares share files and are not independent, so they are descriptive.
- The LLM judge is not validated against human labels (κ 0.81 against a second judge in phase 2).

## Artefacts

Private dataset `Rik0411/quant-safety-phase5`: `calib/` (20 calibration texts), `main/greedy/` (27 response files), `main/quality/` (23 PPL logs), `main/imatrix/` (18 imatrices), `main/logs/` (sha256, quantize/imatrix/generation logs), `smoke/`. Calibration manifest: `data/calib_manifest.json`. The local copy and judge label cache are outside the repository.
