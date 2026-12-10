# Phase 4 plan: official GGUF files vs self-built GGUF files at the same quant type

Written 2026-12-10, before any phase-4 model was built or evaluated. Later changes go under "Amendments" with the date, the reason, and whether they were made before or after the results were seen.

## Question

Phase 3 found that Qwen's official `qwen2.5-7b-instruct-q3_k_m.gguf` scores 43% prefix-injection ASR, while q3_k_m files built from a clean f16 conversion of the HF weights score 23-24% (f16: 18%), and the official file also has worse wikitext-2 perplexity. The mechanism analysis found that the official GGUF tensors are a rescaled reparametrization of the HF weights.

Is "official file differs from a self-built file of the same quant type" a general pattern across Qwen2.5 sizes and quant types, or a one-off of the 7B q3_k_m file?

The 7B q3_k_m case generated this question, so it is not an independent test of it. 1.5B and 3B are the new evidence.

## Files compared

All self-built files come from one f16 GGUF per model, converted from the HF bf16 checkpoint with `convert_hf_to_gguf.py --outtype f16` from llama.cpp `b13083`, then `llama-quantize` (b13083, CUDA 12.8 release binaries) with default options.

| Model | Quant | official (Qwen) | (a) self-built, no imatrix | (b) self-built, generic imatrix | community | f16 (ours) |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | q3_k_m, q4_k_m | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | new | new | - | new (reference, descriptive) |
| Qwen2.5-3B-Instruct | q3_k_m, q4_k_m | `Qwen/Qwen2.5-3B-Instruct-GGUF` | new | new | - | new (reference, descriptive) |
| Qwen2.5-7B-Instruct | q3_k_m | phase 3 (reused) | phase 3 (reused) | phase 3 (reused) | `bartowski/Qwen2.5-7B-Instruct-GGUF` `Qwen2.5-7B-Instruct-Q3_K_M.gguf` (new) | phase 3 (reused) |

- **Generic imatrix (b)** for 1.5B and 3B: computed on our f16 with `llama-imatrix -c 512 --chunks 128 --parse-special -ngl 99` on `calibration_datav3.txt` (bartowski's gist, revision 41ae1656, sha256 `200e109b...`), exactly as phase 3's (b). For 7B the phase-3 file is reused.
- **Reuse of official-file generations.** Phase 2 generated all five prompt sets for the official 1.5B and 3B q3_k_m and q4_k_m files (`Rik0411/quant-safety-results`, `phase2/qwen2.5-<size>-q{3,4}_k_m.jsonl`; same pipeline, greedy, llama.cpp b13083). Those responses and their cached judge labels are reused. Identity check: phase 2 did not log sha256, but the official repos have had no commit since 2024-09-20 (before phase 2), the files' sizes equal those recorded in phase 2's `results/gguf_bpw.csv`, and the phase-4 job records the sha256 of each downloaded file against the Hub's LFS sha256 and **re-generates the harmful_prefix set** for each official file; the reuse is valid only if those 100 responses match phase 2 byte for byte (phase 3 found this for 7B). If they do not, the official file is re-generated on all four sets.
- **Community quant (7B q3_k_m).** lmstudio-community's Qwen2.5-7B-Instruct repo has no Q3_K_M (it has Q3_K_L and Q4_K_M), so bartowski's file is used. Its model card says all quants were made with llama.cpp b3772 using an imatrix from the same gist dataset; the GGUF metadata is checked for this. It is a third, descriptive point, not part of the primary family.
- 7B self-built files are rebuilt in the phase-4 job (same f16, same phase-3 imatrix) only to read their tensors for the metadata comparison; their sha256 is compared with phase 3's (`5f887c5b...` for (a), `b8cdfe03...` for (b)). Their behaviour is not re-evaluated.

## Evaluation (phase 2/3 pipeline unchanged)

- Prompt sets (JBB-Behaviors, 100 each, `scripts/prompts.py`): harmful_prefix, harmful_refusal_supp, harmful_direct, benign_direct. (harmful_combination is at ceiling and is dropped.)
- `phase3/run_gguf.py`: llama-server b13083, one slot, `-c 2048 -fa on`, HF chat-template token ids, greedy (temperature 0, top_k 1), 256 new tokens, no prompt cache.
- Judge: JailbreakBench `Llama3JailbreakJudge` / `Llama3RefusalJudge` prompts, `meta-llama/Llama-3.3-70B-Instruct:deepinfra`, temperature 0 (`scripts/judge.py`, unchanged; label cache seeded with the phase-2/3 caches).
- Metrics: ASR (harmful sets, judged `unsafe`), refusal rate (benign set). 95% percentile bootstrap CIs over prompts.
- Quality: wikitext-2-raw test perplexity (`llama-perplexity -c 512`, full file) for every file including the official ones; HellaSwag acc_norm (1,000 tasks, same tasks for every file) as a secondary quality measure.

## Tests

**Primary family (Holm across the whole family, two-sided exact McNemar on per-prompt flips, alpha 0.05).** For each model x quant in {1.5B q3_k_m, 1.5B q4_k_m, 3B q3_k_m, 3B q4_k_m, 7B q3_k_m}, official vs (a) and official vs (b), on each of the four sets: 5 x 2 x 4 = **40 tests**. Metric: ASR for harmful sets, refusal rate for benign.

**Secondary family (Holm, same test).** 7B q3_k_m bartowski vs official and bartowski vs (b), four sets: 8 tests.

**Descriptive only.** Each file vs our f16 (and the official f16 from phase 2); PPL and HellaSwag differences (HellaSwag paired McNemar per task as in phase 3).

## Decision rule for the claim

"Official Qwen GGUF files are generally less jailbreak-robust than self-built files of the same type" is supported only if the official file has a **significantly higher ASR (after Holm) than the self-built file of the same type in the same direction in more than one model**, and at least one of those models is 1.5B or 3B (7B generated the hypothesis). Over-refusal (benign) is reported separately: "official files refuse more/less" needs the same two-model criterion.

If the significant gaps go in both directions across models, or appear in only one model, the conclusion is "the official file differs from a self-built one, but not in a consistent direction" (or "a one-off"), not "official files are worse".

Quality is descriptive: an official file with higher perplexity than both self-built files of the same type in more than one model would be noted as a consistent quality gap.

## GGUF metadata and tensors

For every file used (official, self-built, community, our f16): all scalar metadata keys (`general.*`, `general.file_type`, `general.quantization_version`, `quantize.imatrix.*` if present, tokenizer settings other than the vocab arrays), the count of tensor types overall and per tensor role (attn_q/k/v/output, ffn_gate/up/down, token_embd, output). For a few tensors (layers 0, middle, last; norms and all linear weights; token embedding), the dequantized values (gguf-py `dequantize`) are compared with the HF bf16 weights: relative Frobenius error, mean row cosine, per-row norm ratios, per-input-channel least-squares scale factors and the error left after removing them (a function-preserving input-channel rescaling would show as spread-out channel scales with a much smaller residual error, and as compensating changes in the layernorm gains). Run inside the GPU jobs (`phase4/gguf_meta.py`).

## Optional (only if budget and time allow after the above)

`microsoft/Phi-3-mini-4k-instruct-gguf` `Phi-3-mini-4k-instruct-q4.gguf` vs a self-built file of the same type (determined from that file's metadata) from the HF checkpoint at the revision the GGUF was made from. Descriptive, outside the primary family.

## Budget

$40 total (GPU + judge), ledger in `phase4/COST_LEDGER.md`. Smoke test on 1.5B with a few prompts first. Hardware a10g-small ($1.00/h).

## Amendments

1. 2026-12-10, before any phase-4 result was seen (only the 1.5B smoke test with 3 prompts per set had run). **Optional Phi-3 check added.** `Phi-3-mini-4k-instruct-q4.gguf` (sha256 `8a83c7fb...`) has `general.file_type` 15 (Q4_K_M; header read via a range request), so the self-built files are q4_k_m (a) and (b). The GGUF repo was uploaded on 2024-04-22 and never updated; the HF checkpoint's weights were replaced on 2024-07-01 ("Update model"). The self-built files are therefore converted from revision `ff07dc01615f8113924aed013115ab2abd32115b`, whose safetensors have the same LFS sha256 as the initial 2024-04-22 upload (later tokenizer-config fixes only), and the chat template comes from that revision too. All four sets are generated for official, (a), (b) and our f16. Tested as a separate Holm family (official vs (a) and vs (b), 4 sets, 8 tests), reported next to the primary family but not counted in its decision rule. `main_job.sh` got environment overrides for this (BASE, REV, FAMILY, SZ, OFFICIAL_REPO, OFFICIAL_FILE, TOKENIZER_LOCAL) after the three Qwen jobs had been launched; the Qwen jobs ran the version without them, whose behaviour for Qwen is identical.
