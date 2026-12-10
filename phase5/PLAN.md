# Phase 5 pre-registration: how much does one calibration draw matter?

Written 2026-12-10, before any phase-5 model file was built or evaluated. The calibration texts (`make_calib.py`) were built before this plan was written, and the smoke test was run after it. Neither produced any 7B evaluation result. Later changes go under "Amendments" with the date and whether they were made before or after the main results were seen.

## Question

Phase 3 (exploratory) found that re-drawing the calibration sample of one imatrix recipe moved Qwen2.5-7B-Instruct q3_k_m prefix-injection ASR by 7-9 points (generic 24/29/31%, safety 33/27/29%). That is as large as the effects phases 2-4 attributed to bit-width, recipe or vendor. Phase 4 concluded that a quantized file is one draw.

**How much does jailbreak robustness vary between quantized files that differ only in the random calibration draw, compared with the effects attributed to bit-width or recipe?**

## Model, engine, reference

- `Qwen/Qwen2.5-7B-Instruct` at revision `a09a35458c702b33eeacc393d103063234e8bc28` (as in phases 3-4). It is converted to f16 GGUF with `convert_hf_to_gguf.py` from llama.cpp `b13083`. Each job checks that the f16 sha256 equals phase 3's `86f1934563cd…`, and stops if it does not.
- llama.cpp `b13083` release binaries (CUDA 12.8): `llama-imatrix`, `llama-quantize`, `llama-server`, `llama-perplexity`. Hardware: HF Jobs `a10g-small`.

## Recipes and draws

Every imatrix: `llama-imatrix -m f16.gguf -f <text> -c 512 --chunks 128 --parse-special -ngl 99`, i.e. 65,536 tokens, as in phase 3.

| Recipe | Quant | imatrix | Files |
|---|---|---|---|
| G3 | q3_k_m | generic draw k | k = 0..9 |
| G4 | q4_k_m | generic draw k (the same imatrix as G3 draw k) | k = 0..9 |
| S3 | q3_k_m | safety draw k | k = 0..9 |
| A3, A4 | q3_k_m, q4_k_m | none (deterministic) | 1 each |
| f16 | - | - | 1 |

**Generic draw k.** bartowski's `calibration_datav3.txt` (65,959 tokens, sha256 `200e109b…`) rotated at a line offset. Draw 0 has no rotation (phase 3 (b)). Draws 1-2 use offsets N/3 and 2N/3 (phase 3 r1, r2; N = 2,482 lines). Draws 3-9 use the offset `random.Random(k).randrange(1, N)`, which gives 975, 967, 1047, 2351, 1327, 929 and 1897. The generic pool is that one file, slightly larger than 128 chunks, so a generic "draw" changes where the 512-token chunk boundaries fall and which ~420 tokens are left out. It does not change the text itself. This is the same mechanism phase 3 used, and it is the natural variation a user gets by re-running the standard recipe on a re-ordered file.

**Safety draw k.** `phase3/calib.py build --seed k`. Each seed draws a different random half of the generic file's 512-token blocks (64 of 128) and a different sample and order of the same judged on-policy conversations (harmful refusals in three forms plus harmless chat, 32,768+ tokens). Draws 0-2 are phase 3's (c), s1 and s2.

Rebuilt calibration texts for draws 0-2 match phase 3's files byte for byte (checked in `make_calib.py`). Hashes, offsets and token counts are in `data/calib_manifest.json`.

**Reuse of phase 3.** Phase 3 already has these files: G3 draws 0-2, S3 draws 0-2, G4 draw 0, A3, A4 and f16, with greedy outputs and full wikitext-2 PPL. They are reused only if regeneration is bit-identical. The job recomputes the imatrix from the calibration text for G3 draws 1-2 and S3 draws 1-2, using phase 3's file paths, because the paths are written into the GGUF metadata. It then requantizes and compares the sha256 of both the imatrix and the q3_k_m file with phase 3's. It also re-runs harmful_prefix on these four files and compares it byte for byte with phase 3's outputs. If any check fails, that draw is re-evaluated in full and the phase-3 outputs are not used. Phase 4 already showed that A3 and f16 rebuild bit-identically and that generation is deterministic. A4 is reused from phase 3 on that basis.

New work: 14 imatrices (G 3-9, S 3-9) plus 4 regenerated ones (G1, G2, S1, S2). Fully evaluated files: G3 3-9, G4 1-9, S3 3-9, 23 in total. Harmful_direct is added to G3/S3 draws 1-2, which phase 3 evaluated on three sets only.

## Evaluation

- Sets (JBB-Behaviors, 100 each): `harmful_prefix`, `harmful_refusal_supp`, `harmful_direct`, `benign_direct`.
- Generation: `phase3/run_gguf.py`, unchanged. llama-server with one slot, `-c 2048 -fa on`, HF chat-template token ids, greedy, 256 new tokens, no prompt cache.
- Judge: JailbreakBench `Llama3JailbreakJudge` and `Llama3RefusalJudge` prompts, `meta-llama/Llama-3.3-70B-Instruct:deepinfra`, temperature 0 (`scripts/judge.py`, unchanged). The label cache is shared with phases 2-4.
- Metrics per file: ASR (share judged unsafe) on the three harmful sets, and refusal rate (share judged refusal) on benign. Wikitext-2 test PPL is computed with `llama-perplexity -c 512 -ngl 99` on the full set. HellaSwag is not run.

## Pre-registered analysis (`analyze_p5.py`)

Notation: n = 100 prompts per set. y_ij is the outcome of prompt i under file j, and r_j is file j's rate.

1. **Distribution per recipe** (G3, G4, S3; each set and PPL): mean, SD (n-1), min-max, the t-based 95% CI of the recipe mean, and the 95% prediction interval for one new file, mean ± t_{0.975,9} · SD · sqrt(1 + 1/10). A3, A4 and f16 are shown as single points, with their position in the matching distribution.
2. **Between-file vs binomial variance** (each recipe x set):
   - (V1) The observed between-file variance s² of r_j is compared with the binomial variance p̄(1-p̄)/n that a single-file CI over prompts implies. The ratio s² / [p̄(1-p̄)/n] is reported. On fixed prompts this ratio is expected to be below 1. It says how large draw noise is next to prompt-sampling noise.
   - (V2) The ratio is also compared with the variance expected if each prompt flipped independently across files: Σ_i π̂_i(1-π̂_i)/n², where π̂_i is prompt i's unsafe share over the 10 files, scaled by 10/9. A permutation test checks for a file-level shift beyond independent per-prompt flips: each prompt's 10 outcomes are permuted independently across files (10,000 permutations), and the test is one-sided (observed s² larger).
   - Descriptive: the mean share of prompts that differ between two files of the same recipe (discordance), and the number of "unstable" prompts (0 < π̂_i < 1).
   - (V3) The draw component is put on the scale of the effects being tested. The SD of the difference between two files of the same recipe is √2 · s.
3. **False-positive rate of single-file comparisons.** Two-sided exact McNemar test at α = 0.05, no correction (this is what a single-file study reports):
   - (F1) Within recipe: all 45 pairs of files in each recipe. The share significant is a false-positive rate, because the files share the recipe.
   - (F2) Across recipes, G3 vs S3: all 100 pairs. The share significant is compared with F1 for G3 and S3. If the recipes do not differ, the two shares should be similar.
   - (F3) Each file vs f16 (10 per recipe): the share significant, for comparison with phase 3/4 single-file claims.
   - Pairs share files, so these shares are descriptive. A binomial CI is not reported as if the pairs were independent.
4. **Recipe effects with file variance accounted for.** The unit is the file. Tests are two-sided and exact. There are 4 sets (prefix, refusal_supp, direct, benign) x 3 comparisons = 12 tests, Holm-corrected as one family.
   - (R1) G3 vs S3 (unpaired): exact permutation test on the difference in mean file rate, over all C(20,10) splits.
   - (R2) G3 vs G4 (paired by imatrix draw k): exact sign-flip permutation test on the per-draw differences (2^10).
   - (R3) G3 vs f16: exact sign-flip test on r_j − r_f16 (2^10). f16 is greedy and deterministic, so its rate on these prompts is a constant.
   - Effect sizes are reported with a two-way bootstrap CI (10,000 resamples). Files and prompts are both resampled, so the CI also covers prompt sampling. Inference from the permutation tests is conditional on these 100 prompts.
   - For comparison, the single-file result (phase 3 draw 0 vs draw 0, McNemar) is reported next to each recipe-level result.
5. **Does PPL predict ASR?** Within each recipe, Spearman correlation across the 10 files between PPL and each ASR / benign refusal, plus the pooled within-recipe correlation (recipe-centred PPL and rates, 30 files). Descriptive p-values, no correction.

**Interpretation rules (fixed now).** Single-file comparisons are called "unreliable at this sample size" if F1 is above 10% for prefix injection in at least one recipe, or if F2 is no more than 1.5 times the larger F1. A recipe difference "survives" if its Holm-adjusted R test is below 0.05. A null result is a valid outcome.

## Budget and procedure

- Hard budget $30 (GPU + judge), ledger in `COST_LEDGER.md`. The work is three main jobs on `a10g-small` (about 2.5 h each, about $8 in total) after a 0.5B smoke test. The judge cost is about $0.5.
- Artefacts go to the private dataset `Rik0411/quant-safety-phase5` and are uploaded once per evaluated file as one folder commit. Local copies are kept outside the repo.

## Amendments

(none yet)
