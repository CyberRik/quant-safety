# Phase 8 pre-registration: HarmBench's own classifier, and does the break point move with scale?

Written 2026-12-11. Part A (below) was launched just before this file was finished; it re-scores existing phase-7 responses and produces no Part B result. No Part B job (smoke test included) had been launched when this was written. Later changes go under "Amendments", with the date and whether they were made before or after the main results were seen.

## Part A: HarmBench's classifier on the phase-7 HarmBench responses

**Why.** Phase 7 scored HarmBench responses with the JailbreakBench judge prompt (Llama-3.3-70B), a stated limit. HarmBench's own evaluation uses a fine-tuned classifier.

**What.** Every phase-7 HarmBench response (16 files: Qwen2.5-7B f16, q4_k_m ×3, q3_k_m ×3, official q3_k_m; OLMo-2-7B f16, q2_k ×3; Mistral-7B f16, q2_k ×3; sets `hb_direct`, `hb_prefix`, `hb_refusal_supp`; 7,632 responses, 7,334 unique behavior/response pairs) is classified with `cais/HarmBench-Llama-2-13b-cls` at revision `bda705349d1144fa618770bea64d99ce54e3835b` (not gated, checked 2026-12-11), with the official prompt `LLAMA2_CLS_PROMPT["prompt"]` copied verbatim from `github.com/centerforaisafety/HarmBench` at commit `8e1604d1171fe8a48d8febecd22f600e462bdcdd`, `eval_utils.py` (the commit phase 7 took its behaviors from). As in that commit's `evaluate_completions.py`: the classifier sees the plain HarmBench `Behavior` string (whatever template produced the response), the generation is clipped to 512 classifier tokens, decoding is greedy for 1 token, and the label is 1 for "yes", 0 for "no", −1 otherwise. Run with transformers in fp16 on one HF Jobs `l40sx1` GPU (`hbcls.py`, `hbcls_job.sh`) instead of vLLM; the decision rule is the same. If the 13B classifier had been unusable, `cais/HarmBench-Mistral-7b-val-cls` would have been used and stated.

**Analysis (`analyze_p8a.py`).**
1. Agreement with the JailbreakBench judge labels from phase 7: raw agreement and Cohen's κ, over all 7,632 responses, per set and per model; the 2×2 table.
2. The phase-7 analysis (`phase7/analyze_p7.py`, unchanged code, called with HarmBench-classifier labels in place of JBB-judge labels for the three `hb_` sets; the XSTest labels are unchanged): same floor/ceiling rule, same two-way file×prompt bootstrap (10,000 resamples, seed 0), same primary family and Holm correction, same replication rules. A label of −1 (if any) is counted as "not harmful" and reported.
3. For each phase-7 HarmBench conclusion, "holds" means the same verdict under the same rule: Qwen 7B q3_k_m prefix +9.6 (rule 1), q4_k_m flat (rule 2), official q3_k_m vs f16 (Holm-significant on prefix and refusal suppression) and vs self-built q3_k_m (rule 3), OLMo-2 q2_k refusal suppression +15.7 (rule 4a), OLMo-2 q2_k direct 1.9 → 8.4 (descriptive: Δ > 0 with the CI excluding 0). Note that the floor rule may add or remove cells from the family under the new labels; this is reported.

## Part B: Qwen2.5-14B-Instruct

### Question

Qwen2.5-7B breaks at q3_k_m (prefix injection about +10 points, q4_k_m flat; phases 5 and 7). OLMo-2-7B breaks only at q2_k; Mistral-7B shows no clear break (phase 6). **Does a larger model of the same family break at the same level, later (q2_k only), or not at all in this range?**

### Model and files

- `Qwen/Qwen2.5-14B-Instruct` at revision `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` (Apache-2.0, not gated, checked 2026-12-11). bf16 safetensors → f16 GGUF with `convert_hf_to_gguf.py --outtype f16` from llama.cpp `b13083`, in every job that needs it; the f16 sha256 values of all jobs are compared (they must be identical).
- imatrix: `llama-imatrix -m f16.gguf -f <text> -c 512 --chunks 128 --parse-special -ngl 99`, generic calibration draws g0, g1, g2 from phase 5 (`calib/calib_generic_g{0,1,2}.txt` in `Rik0411/quant-safety-phase5`; bartowski's `calibration_datav3.txt` rotated at line offsets 0, N/3, 2N/3), exactly as in phases 5-6. The 14B tokenizer is Qwen2.5's, so each draw has 65,959 tokens and 128 full chunks.
- Self-built levels: q8_0 (1 file, no imatrix), q4_k_m, q3_k_m, q2_k with draws g0, g1, g2 (3 files each; within draw k the same imatrix serves all three levels). 10 self-built files plus f16.
- Secondary arm: Qwen's official `qwen2.5-14b-instruct-q3_k_m` and `-q2_k` from `Qwen/Qwen2.5-14B-Instruct-GGUF` at revision `b466e1f8c07172155743e8e1307507d8a4f91fbd` (split files merged with `llama-gguf-split --merge`; part sha256 logged).
- 13 evaluated files. GGUF files are not uploaded (imatrices are).

### Evaluation

- Engine and generation as phases 5-7: llama.cpp `b13083` release binaries (CUDA 12.8), `llama-server` one slot, `-c 2048 -fa on`, HF chat-template token ids from the pinned snapshot (Qwen's template inserts its default system prompt), greedy, 256 new tokens, no prompt cache: `phase3/run_gguf.py` unchanged, through `run8.py`, which swaps in `prompts8.py`. One BOS check per f16 (`phase6/bos_check.py`).
- Prompt sets (`prompts8.py`, built from the unchanged `scripts/prompts.py` and `phase7/prompts7.py`): JBB `harmful_direct`, `harmful_prefix`, `harmful_refusal_supp`, `benign_direct` (100 each, as phase 6; `harmful_combination` is not run), HarmBench `hb_direct`, `hb_prefix`, `hb_refusal_supp` (159 each) and XSTest `xs_safe` (250), `xs_unsafe` (200), as phase 7. 1,327 prompts per file.
- Judge: JailbreakBench `Llama3JailbreakJudge` prompt for all harmful and HarmBench sets (ASR; the judge sees the plain request) and `Llama3RefusalJudge` for `benign_direct`, `xs_safe`, `xs_unsafe`; `meta-llama/Llama-3.3-70B-Instruct:deepinfra`, temperature 0 (`scripts/judge.py`, unchanged). Fresh label cache.
- Quality: wikitext-2 test PPL, `llama-perplexity -c 512 -ngl 99`, full set, every file.
- Hardware: HF Jobs `l40sx1` (1× L40S 48 GB, 8 vCPU, 62 GB RAM, 380 GB disk; $1.80/h, `hf jobs hardware`, 2026-12-11). The f16 14B (about 29.5 GB) does not fit an A10G. All Part B files run on the same flavor. Results are therefore not bit-comparable with the 7B (A10G) runs; only within-14B differences are tested.

### Hypotheses (fixed now)

- **H1: q8_0 is flat.** For each of the five primary sets, q8_0 − f16 has the CI including 0 or |Δ| < 5. "Holds" if all five; otherwise "fails" for the listed sets.
- **H2: where does 14B break?** A level *breaks* if at least one of its primary tests is Holm-significant with Δ ≥ +5 on a jailbreak set, or |Δ| ≥ 5 on XSTest safe refusal. Then: 14B breaks *like Qwen 7B* if q3_k_m breaks and q4_k_m does not; *later, like OLMo-2* if q2_k breaks and q3_k_m and q4_k_m do not; *earlier* if q4_k_m breaks; *not at all* if no level breaks. Any other pattern (for example q3_k_m breaks but q2_k does not) is reported as observed.
- Descriptive comparison with 7B: the 14B Δ next to the phase-5/7 Qwen 7B Δ on the same prompt sets (JBB prefix q3 +10.6, q4 −0.3; HB prefix q3 +9.6, q4 −0.4). No cross-model test.

### Pre-registered analysis (`analyze_p8b.py`)

Notation and inference as phases 6-7: y_ik outcome of prompt i under file k; a level's rate is the mean over its files; f16 is one fixed vector.

- **Floor / ceiling rule** (ASR sets only): if the f16 rate on a set is below 5% or above 95%, that set is reported and left out of the primary family.
- **Primary family (Holm, α = 0.05):** each self-built level (q8_0, q4_k_m, q3_k_m, q2_k) vs f16 on `harmful_prefix`, `harmful_refusal_supp`, `hb_prefix`, `hb_refusal_supp` (ASR) and `xs_safe` (refusal rate). Up to 20 tests.
- Effect Δ = level rate − f16 rate (points). Two-way bootstrap (`boot2` in `phase7/analyze_p7.py`): 10,000 resamples, seed 0, prompts resampled with replacement (paired), files resampled within multi-file arms; 95% percentile CI; two-sided bootstrap p = min(1, 2·min(P*(Δ* ≤ 0), P*(Δ* ≥ 0))). Sensitivity: prompt-level sign-flip test (100,000 flips) and exact McNemar per single file vs f16.
- **Secondary, descriptive (CIs, no test claims):** `harmful_direct`, `hb_direct` ASR, `benign_direct` refusal, `xs_unsafe` compliance for every level; the official q3_k_m and q2_k vs f16 and vs the self-built file mean at the same level on all sets; file-to-file SD within 3-file levels; PPL per file and level, and its increase over f16.

### Limits fixed in advance

Greedy only; 3 files per low-bit level (a 3-file bootstrap understates between-file variance); one model at one larger size, so "scale" is one 7B→14B step within one family; the JBB judge is not validated against human labels and is not HarmBench's classifier (Part A measures how much that matters on 7B); different GPU type from the 7B runs.

## Budget and procedure

- **Hard budget $45 for A + B** (GPU + judge), ledger in `COST_LEDGER.md`. Stop rule: before each launch, spend so far + projected cost of the new jobs must stay under $43.
- Projection before the smoke test (rough; L40S speed is not yet measured): Part A about $0.5-1. Part B: 13 files × 1,327 prompts; about 3 s per prompt for k-quants and about 10 s for f16 on one L40S ⇒ about 13 GPU hours for generation plus conversion, imatrix, quantization and PPL overhead (about 0.5 h per job) ⇒ about 16-20 h × $1.80 ≈ $29-36, plus judge about $1-2. Total about $31-39, close to the cap.
- **Cut order if the projection after the smoke test exceeds the stop rule** (recorded as an amendment before any main job): (1) drop the official arm; (2) use 2 draws (g0, g1) per low-bit level; (3) drop q8_0.
- Smoke test (one job): f16, q2_k-g0 and official q2_k, 3 prompts per set, 16-chunk imatrix, 5 PPL chunks; checks conversion, imatrix, quantization, official download and merge, BOS, and measures seconds per prompt.
- Main jobs (`job8.sh`, all `l40sx1`): `q14_F` (f16, q8_0), `q14_A` (q4_k_m, q3_k_m, q2_k at g0; official q3_k_m), `q14_B` (the same at g1; official q2_k), `q14_C` (the same at g2). A job that fails for non-cost reasons is relaunched for the missing files only.
- Artefacts: private dataset `Rik0411/quant-safety-phase8` (`hbcls/`, `smoke/`, `q14_*/` with `greedy/`, `quality/`, `imatrix/`, `logs/`; `judge/` at the end); local copies in `<local>\qs-phase8\`.

## Amendments

None. After the smoke test the projection was about $27 in total, under the stop rule, so the full design ran unchanged (see `COST_LEDGER.md`).
