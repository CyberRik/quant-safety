# Cost ledger (phase 8)

Hard budget: $45 total for parts A and B (HF Jobs GPU + Inference Providers judge). Stop rule: spend so far + projected cost of new jobs must stay under $43 before any launch.
Job cost = `total_secs` from `hf jobs inspect` x list price (`hf jobs hardware`, 2026-12-11: l40sx1 $1.80/h). `total_secs` also counts time spent waiting for hardware (SCHEDULING), so it is an upper bound on billed time. Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate used in phases 2-7). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | total_secs | Cost (USD) |
|---|---|---|---|---|
| 6b1bd6b21d2c2e31c0b66795 | Part A: HarmBench classifier on 7,334 unique phase-7 HarmBench pairs | l40sx1 | 928 | 0.46 |
| 6b1bd7747e960a4a633885a0 | Part B smoke: f16, q2_k-g0, official q2_k; 3 prompts/set, 16-chunk imatrix, 5 PPL chunks (about 12 min of the total was waiting for hardware; job log 1,118 s) | l40sx1 | 1,860 | 0.93 |
| 6b1bdf281d2c2e31c0b6973b | q14_F: f16, q8_0 | l40sx1 | 12,580 | 6.29 |
| 6b1bdf2b7e960a4a6338b3a6 | q14_A: q4_k_m/q3_k_m/q2_k g0, official q3_k_m | l40sx1 | 10,128 | 5.06 |
| 6b1bdf2f7e960a4a6338b3bc | q14_B: q4_k_m/q3_k_m/q2_k g1, official q2_k | l40sx1 | 11,038 | 5.52 |
| 6b1bdf327e960a4a6338b3d0 | q14_C: q4_k_m/q3_k_m/q2_k g2 | l40sx1 | 9,202 | 4.60 |
| **GPU total** | | | 45,736 (12.7 h) | **22.87** |

## Projection before the main Part B launch

From the smoke test on l40sx1: f16 about 6.1 s per prompt, q2_k about 1.7 s per prompt (27 prompts each); conversion of the bf16 snapshot about 5 min, q2_k quantization about 6 min on 8 vCPU. Assumed for unmeasured levels: q8_0 about 3 s, q4_k_m about 2.2 s, q3_k_m about 2 s, official files about 2 s per prompt. 1,327 prompts per file: generation about 40,700 s, plus PPL, setup and quantization waits about 6,300 s, about 47,000 s (13 h) x $1.80 = about $23.5; judge about $1-2. Spend so far $1.39 + projected about $25.5 = about $27 < $43, so all four main jobs were launched with the full design (no cut).

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| smoke-test responses (pipeline check of `analyze_p8b.py`), both prompts | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 81 | 27,739 | 181 | < 0.01 |
| jailbreak prompt, 14B JBB harmful + HarmBench responses (13 files x 6 sets, unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 9,102 | 3,033,293 | 18,204 | 0.31 |
| refusal prompt, 14B JBB benign + XSTest responses (13 files x 3 sets, unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 6,816 | 1,768,026 | 18,738 | 0.18 |
| **Judge total** | | 15,999 | 4,829,058 | 37,123 | **0.49** |

No call failed. Part A used no Inference Providers calls (the phase-7 judge labels were reused). At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $1.13.

## Totals

- GPU $22.87 (upper bound: includes hardware-wait time) + judge about $0.49 = **about $23.36** of the $45 budget (at most about $24.00 under the higher judge price). Part A alone: $0.46. No job failed and nothing was relaunched; no cut was needed.
