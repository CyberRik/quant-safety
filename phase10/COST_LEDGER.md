# Cost ledger (phase 10)

Hard budget: $25 total (HF Jobs GPU + Inference Providers judge). Stop rule: spend so far + projected cost of new jobs must stay under $23 before any launch.
Job cost = `total_secs` from `hf jobs inspect` x list price (`hf jobs hardware`, 2026-12-12: l40sx1 $1.80/h). `total_secs` also counts time spent waiting for hardware, so it is an upper bound on billed time. Judge cost = tokens x about $0.10 per million (Llama-3.3-70B-Instruct on deepinfra via the HF router, the rate used in phases 2-9). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | total_secs | Cost (USD) |
|---|---|---|---|---|
| 6b1c4ff183f78225c49df0f2 | smoke: `bf16`, official `gptq-int4` and a 16-conversation self-built GPTQ-Int4 file, 3 prompts per set; `vllm serve` + published quantcheck on JBB benign (showed the server's repetition-penalty default; see PLAN.md amendment) | l40sx1 | 931 | 0.47 |
| 6b1c53f4cc12545d656264bd | off: offline `bf16`, `bf16-rep`, `fp16`, `gptq-int8`, `awq`, `gptq-int4` (1,327 prompts each), then `vllm serve` + quantcheck (published and fixed) on `bf16` and `gptq-int4` | l40sx1 | 1,487 | 0.74 |
| 6b1c53f7cc12545d656264ca | sb_g0: build self-built GPTQ-Int4 draw 0 (356 s) + offline run | l40sx1 | 2,141 | 1.07 |
| 6b1c53facc12545d656264e5 | sb_g1: draw 1 (423 s build) + offline run | l40sx1 | 2,078 | 1.04 |
| 6b1c53fe83f78225c49e0747 | sb_g2: draw 2 (541 s build) + offline run | l40sx1 | 2,898 | 1.45 |
| **GPU total** | | | 9,535 (2.6 h) | **4.77** |

The three self-built jobs waited for hardware for between about 15 and 45 minutes, and that wait is inside their `total_secs`. None failed, none was relaunched, and nothing was cancelled.

## Projection before the main launch

The smoke test on l40sx1 took about 125 s per offline arm with a 3-prompt limit, mostly loading, and 98 s to build a 16-conversation file. The assumptions were about 4 min per full offline arm, 10-20 min per 256-conversation build, about 15 min for quantcheck on two servers and about 3 min of setup per job. That projected about 1.5 h of GPU time over four jobs (about $3-5) and about $1 of judge. Spend so far was $0.47, so the projection was well under $23, and all four jobs were launched with no cut.

## Inference Providers (judge)

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, 6 harmful sets, all 9 files (unique responses) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 5,956 | 2,255,336 | 11,912 | 0.23 |
| refusal prompt, `benign_direct`, `xs_safe`, `xs_unsafe`, all 9 files | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 4,285 | 1,188,612 | 11,809 | 0.12 |
| repeat pass (robustness, post hoc): the 5 primary sets, all 9 files, fresh cache | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 5,805 | 1,984,155 | 13,488 | 0.20 |
| quantcheck `judge`: published run, fixed run, main-pipeline responses, and a repeat of the last (4 x about 1,450) | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 5,792 | 1,998,064 | 13,555 | 0.20 |
| **Judge total** | | 21,838 | 7,426,167 | 50,764 | **0.75** |

No call failed. At a higher provider price ($0.23 in / $0.40 out per million tokens), the judge total would be about $1.73.

## Totals

- GPU $4.77 (an upper bound, since it includes hardware wait) + judge about $0.75 = **about $5.50** of the $25 budget (at most about $6.50 under the higher judge price).
