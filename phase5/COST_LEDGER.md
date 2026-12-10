# Cost ledger (phase 5)

Hard budget: $30 total (HF Jobs GPU + Inference Providers judge).
Job cost = billed running time (`hf jobs inspect`, from start to finish) x list price (a10g-small $1.00/h). Judge cost = tokens x the phase-2 implied rate (about $0.10 per million tokens for Llama-3.3-70B-Instruct on deepinfra via the HF router). The HF billing page is authoritative.

## GPU jobs

| Job id | Purpose | Flavor | Running time | Cost (USD) |
|---|---|---|---|---|
| 6b1af0111d2c2e31c0b1cc0d | smoke test, 0.5B (failed at once: model revision looked up before huggingface_hub was installed) | a10g-small | 33 s | 0.01 |
| 6b1af1021d2c2e31c0b1d054 | smoke test, 0.5B (3 prompts/set, 5 PPL chunks; 5 imatrices, 6 files, check path) | a10g-small | 324 s | 0.09 |
| 6b1af2871d2c2e31c0b1d73b | J1: generic draws 3-6, imatrix + q3_k_m and q4_k_m (8 files, 4 sets, PPL) | a10g-small | 9,900 s | 2.75 |
| 6b1af28a1d2c2e31c0b1d747 | J2: checks of generic draws 1-2 (bit-identical), q4_k_m draws 1-2, generic draws 7-9 at q3_k_m and q4_k_m | a10g-small | 11,395 s | 3.17 |
| 6b1af28e7e960a4a6333d364 | J3: checks of safety draws 1-2 (bit-identical), safety draws 3-9 at q3_k_m | a10g-small | 9,448 s | 2.62 |
| **GPU total** | | | 31,100 s (8.6 h) | **8.64** |

## Inference Providers (judge)

New label-cache entries only. The cache was seeded with the phase-2/3/4 labels, so reused or byte-identical responses cost nothing.

| Run | Model:provider | Calls | Input tokens | Output tokens | Cost (USD) |
|---|---|---|---|---|---|
| jailbreak prompt, phase-5 harmful-set responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 5,945 | 2,299,303 | 11,890 | 0.23 |
| refusal prompt, all phase-5 responses | meta-llama/Llama-3.3-70B-Instruct:deepinfra | 8,143 | 2,286,563 | 21,109 | 0.23 |
| **Judge total** | | 14,088 | 4,585,866 | 32,999 | **0.46** |

At a higher provider price ($0.23 in / $0.40 out per million tokens) the judge total would be about $1.07.

## Totals

- GPU $8.64 + judge about $0.46 = **about $9.10** of the $30 budget (at most about $9.71 under the higher judge price).

## Notes

- A few judge calls hit a transient provider rate limit (HTTP 429). They were retried automatically in the next judge round, and no label is missing.
- Jobs J2 and J3 both wrote `main/logs/checks.txt` to the dataset, so the file there holds only the last writer's line. All four check results (imatrix and q3_k_m sha256 identical to phase 3 for generic draws 1-2 and safety draws 1-2) are in the job stdout. The byte-for-byte prefix comparison is re-done independently by `analyze_p5.py` (`results/checks.csv`).
