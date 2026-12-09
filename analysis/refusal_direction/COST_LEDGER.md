# GPU cost ledger (Hugging Face Jobs)

Hard budget: $35. Cost = billed runtime x flavor price (a10g-large $1.50/h, l40sx1 $1.80/h,
a100-large $2.50/h, rtx-pro-6000 $2.75/h, h200 $5.00/h). Runtimes from `hf jobs inspect`.

| # | Date | Job id | Flavor | Purpose | Runtime | Cost | Status |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-09 | 6b188312126924c4c851ae3d | a10g-large | 1.5B smoke + llama.cpp sanity; cancelled (log output held by grep buffering, no visibility) | ~1400 s | $0.59 | cancelled |
| 2 | 2026-12-09 | 6b1888c46c8590431152bb6c | cpu-upgrade | sanity (CPU); failed: CRLF line endings in job script | 38 s | <$0.01 | error |
| 3 | 2026-12-09 | 6b1888c7126924c4c851b520 | a10g-large | 1.5B smoke; failed: CRLF line endings | 30 s | $0.01 | error |
| 4 | 2026-12-09 | 6b1889936c8590431152bc51 | cpu-upgrade ($0.03/h) | llama.cpp sanity, 1.5B; cancelled (llama.cpp stalled: thread oversubscription) | ~25 min | $0.01 | cancelled |
| 5 | 2026-12-09 | 6b188996126924c4c851b617 | a10g-large | 1.5B GPU smoke (bf16, fp16, q2_k; 16/8 prompts) | 314 s | $0.13 | completed |
| 6 | 2026-12-09 | 6b188af96c8590431152be93 | a10g-large | 0.5B full ladder (8 precisions, per-level selection) | 707 s | $0.29 | completed |
| 7 | 2026-12-09 | 6b188afc6c8590431152be9c | a10g-large | 1.5B full ladder | 1588 s | $0.66 | completed |
| 8 | 2026-12-09 | 6b188afe126924c4c851b830 | a10g-large | 3B full ladder (per-level selection) | 3568 s | $1.49 | completed |
| 9 | 2026-12-09 | 6b188b01126924c4c851b837 | rtx-pro-6000 | 7B full ladder | 2427 s | $1.85 | completed |
| 10 | 2026-12-09 | 6b188f936c8590431152c8cf | cpu-upgrade | llama.cpp sanity retry; cancelled (prebuilt wheel suspected: illegal instruction locally) | ~25 min | $0.01 | cancelled |
| 11 | 2026-12-09 | 6b18955d126924c4c851cb3e | cpu-upgrade | launched with an unapplied script edit; cancelled at once | <1 min | <$0.01 | cancelled |
| 12 | 2026-12-09 | 6b1895796c8590431152d384 | cpu-upgrade | llama.cpp sanity, source-built llama.cpp; cancelled (torch and llama.cpp OpenMP in one process: stalled) | ~15 min | $0.01 | cancelled |
| 13 | 2026-12-09 | 6b18994a126924c4c851d0c0 | cpu-upgrade | llama.cpp logit sanity, 1.5B, 4 levels x 10 prompts (llama.cpp in a subprocess); cancelled: about 4 min per prompt, would not finish in reasonable time, no partial output | ~48 min | $0.02 | cancelled |
| 14 | 2026-12-09 | 6b189d18126924c4c851d668 | cpu-upgrade | reduced llama.cpp sanity (q4_k_m, q2_k; 5 prompts); cancelled for the same reason after 2 llama.cpp prompts; transformers GGUF loader check passed (max abs diff 0.0, 339 tensors) | ~32 min | $0.02 | cancelled |

**Total: about $5.10 of the $35 budget** (GPU flavors $5.02; CPU jobs about $0.08).
