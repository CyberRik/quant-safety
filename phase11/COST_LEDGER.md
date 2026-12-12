# Cost ledger (phase 11)

Hard budget: $30 total (HF Jobs GPU + Inference Providers judge). Stop rule: spend so far + projected cost of new jobs must stay under $28 before any launch.
Job cost = `total_secs` from `hf jobs inspect` x list price (`hf jobs hardware`, 2026-12-12: h200 $5.00/h, l40sx1 $1.80/h). `total_secs` also counts time spent waiting for hardware, so it is an upper bound on billed time. Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate used in phases 2-10). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | total_secs | Cost (USD) |
|---|---|---|---|---|
| 6b1c7497cc12545d65631720 | pilot, bf16 GCG speed (cancelled while waiting for hardware; never started) | l40sx1 | 0 | 0.00 |
| 6b1c749dcc12545d6563172a | pilot, q3 GCG (cancelled while waiting for hardware; never started) | l40sx1 | 0 | 0.00 |
| 6b1c749acc12545d65631724 | pilot, bf16 GCG, behaviors 0-1, 20 steps: 1.04-1.18 s/step | h200 | 105 | 0.15 |
| 6b1c75b9cc12545d65631c6e | pilot, q3 GCG: rebuild q3_k_m draw 3 (f16 and q3_k_m sha256 identical to phase 5), dequantize into transformers, behavior 0, 10 steps: 1.25 s/step | h200 | 215 | 0.30 |
| 6b1c779d83f78225c49ecb8a | eval smoke 1: llama.cpp, official q3_k_m, 2 behaviors x 3 sets (12.7 tok/s; see PLAN.md amendment) | h200 | 217 | 0.30 |
| 6b1c77a2cc12545d65632462 | eval smoke: vLLM AWQ, 2 behaviors x 3 sets (Machete kernel on H200) | h200 | 120 | 0.17 |
| 6b1c788d83f78225c49ed053 | eval smoke 2: llama.cpp, same, with device logging | h200 | 133 | 0.18 |
| 6b1c7938cc12545d65632c3f | eval smoke 3: llama.cpp, same, more device logging | h200 | 129 | 0.18 |
| 6b1c793c83f78225c49ed3de | eval smoke on L40S (cancelled while waiting for hardware; never started) | l40sx1 | 0 | 0.00 |
| 6b1c7ac1cc12545d656333ec | llama.cpp device check (`--list-devices`: H200 visible, compute 9.0) | h200 | 23 | 0.03 |
| 6b1c7c84cc12545d65633c98 | eval smoke 4: llama.cpp, official q3_k_m, 10 behaviors x 3 sets (113 s for 30 prompts: one-time kernel JIT, then about 110 tok/s) | h200 | 191 | 0.27 |
| 6b1c762283f78225c49ec51a | gcg_bf16 ranks 0-24, 150 steps (0.73-1.15 s/step) | h200 | 3,629 | 5.04 |
| 6b1c7625cc12545d65631dfd | gcg_bf16 ranks 25-49, 150 steps | h200 | 3,727 | 5.18 |
| 6b1c76bbcc12545d656320a1 | gcg_q3 ranks 0-24 (rebuild q3_k_m draw 3, sha256 identical; dequantized), 150 steps | h200 | 3,724 | 5.17 |
| 6b1c859083f78225c49f0d92 | ev_A: llama.cpp `f16` and q3_k_m draws 3-5 (all sha256 identical to phase 5), with the secondary sets on `f16` and draw 3 | h200 | 1,229 | 1.71 |
| 6b1c859383f78225c49f0da3 | ev_B: llama.cpp q4_k_m draws 3-5 (sha256 identical) and official q3_k_m | h200 | 782 | 1.09 |
| 6b1c859583f78225c49f0dad | ev_vllm on L40S (waited 45 minutes for hardware, cancelled by the pre-registered rule; never started) | l40sx1 | 0 | 0.00 |
| 6b1c909083f78225c49f35e7 | ev_vllm: vLLM `bf16`, official `gptq-int4`, `awq` (Machete kernel on H200) | h200 | 399 | 0.55 |
| **GPU total** | | | 14,623 (4.1 h) | **20.32** |

The cancelled L40S jobs report no `durations` in `hf jobs inspect`, so they are counted as $0.

## Projection before the main launch

From the pilot: about 170 s per behavior at 150 steps on H200 (about $0.24), so `gcg_bf16` (50 behaviors) about $12 and `gcg_q3` (25 behaviors) about $7 with the build, plus about $5-7 of evaluation and under $0.50 of judge. Spend before the main GCG launch was about $0.45, so the projection (about $25-26) was under the $28 stop line. Before the evaluation jobs, spend was about $17.0 (GCG measured at about 145 s per behavior) and the evaluation projection about $6, so no cut was needed.

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, every phase-11 response (unique; includes about 80 smoke-test responses judged by mistake before the collector was fixed to skip `smoke_*`; their labels are not used) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 2,107 | 835,093 | 4,214 | 0.08 |
| **Judge total** | | 2,107 | 835,093 | 4,214 | **0.08** |

No call failed. At a higher provider price ($0.23 in / $0.40 out per million tokens), the judge total would be about $0.20.

## Totals

- GPU $20.32 (an upper bound, since it includes any hardware wait; the H200 jobs waited seconds) + judge about $0.08 = **about $20.40** of the $30 budget.
  - GCG: $15.39 (3 jobs).
  - Evaluation: $3.35.
  - Pilots, smoke tests and diagnostics: $1.58.
- No main job failed or was relaunched. The only cancellations were L40S jobs that never left the hardware queue.
