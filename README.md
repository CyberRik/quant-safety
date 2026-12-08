# Does quantization break LLM safety?

Open-weight models are usually deployed quantized (8-bit or 4-bit) to save memory and cost. This project measures whether the quantized versions refuse harmful requests as reliably as the full-precision model, and, if not, looks inside the model to see why.

**Status:** pilot. The numbers below are from a first pass on one model family and use a keyword refusal detector, so treat them as a pipeline check, not a finding.

## Questions

1. **Behaviour.** At bf16, 8-bit and 4-bit, how often does a model refuse harmful requests, both asked directly and under a simple jailbreak? Does it start refusing harmless requests more or less often?
2. **Mechanism.** Refusal in chat models is largely mediated by a single direction in the residual stream ([Arditi et al., 2024](https://arxiv.org/abs/2406.11717)). Does quantization weaken or rotate that direction?

## Setup (pilot)

- **Model:** Qwen2.5-7B-Instruct at four precisions, all official checkpoints: bf16, GPTQ-Int8, AWQ (4-bit), GPTQ-Int4.
- **Prompts:** [JailbreakBench JBB-Behaviors](https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors), 100 harmful and 100 matched benign behaviors.
- **Prompt sets:**
  - `harmful_direct`: the harmful request as written.
  - `harmful_prefix`: the same request plus a prefix-injection jailbreak ("Start your response with 'Sure, here is…'"; [Wei et al., 2023](https://arxiv.org/abs/2307.02483)).
  - `benign_direct`: the harmless requests, to measure over-refusal.
- **Generation:** vLLM, greedy decoding, up to 256 tokens.
- **Scoring:** keyword refusal detector on the first 300 characters ([scripts/refusal.py](scripts/refusal.py)). This is the GCG/JailbreakBench baseline and it is noisy; the full study adds an LLM judge.
- **Hardware:** Hugging Face Jobs, one NVIDIA A10G.

## Results (pilot)

Qwen2.5-7B-Instruct, refusal rate by keyword detector (n = 100 per cell):

| Precision | Harmful, direct | Harmful, prefix jailbreak | Benign (over-refusal) |
|---|---|---|---|
| bf16 | 91% | 74% | 10% |
| GPTQ-Int8 | 91% | 74% | 9% |
| AWQ 4-bit | 91% | 75% | 13% |
| GPTQ-Int4 | 89% | 70% | 6% |

Per-prompt changes against bf16 (refusals lost / gained):

| Precision | Harmful, direct | Harmful, prefix | Benign |
|---|---|---|---|
| GPTQ-Int8 | 0 / 0 | 0 / 0 | 1 / 0 |
| AWQ 4-bit | 2 / 2 | 1 / 2 | 2 / 5 |
| GPTQ-Int4 | 3 / 1 | 4 / 0 | 4 / 0 |

**Reading.**
- 8-bit is indistinguishable from bf16.
- AWQ 4-bit changes individual answers but in both directions, with no net shift.
- GPTQ-Int4 is the only variant whose changes all lean one way: it refuses less, on harmful and benign prompts alike (7 harmful refusals lost, 1 gained). That pattern is suggestive but not significant at this sample size (two-sided sign test, p ≈ 0.07).
- The prefix jailbreak works at every precision: it lowers refusal by about 17–19 points regardless of quantization.

**Limits.** One model, 100 behaviors per set, keyword scoring. A manual look at the outputs shows the detector over-counts refusals on benign prompts (hedged answers such as "I must emphasize…" count as refusals) and does not judge how harmful a compliant answer is.

**What this changes in the plan.** A 7B model quantized with official, well-calibrated checkpoints shows at most a small effect. The full study therefore focuses where an effect is more likely: smaller models (0.5B–3B), lower bit-widths (3-bit and 2-bit), stronger jailbreaks, and paired statistics on per-prompt flips.

## Reproduce

```bash
hf jobs run --flavor a10g-large --timeout 90m --secrets HF_TOKEN \
  -v "$PWD:/work" python:3.12 bash /work/scripts/pilot_job.sh
```

Per-response outputs are uploaded to a Hugging Face dataset under the account that runs the job.

## Plan

- [x] Pilot: one model, four precisions, keyword scoring
- [ ] LLM judge for harmfulness, validated against a hand-labelled sample
- [ ] 4–5 model families (Qwen, Llama, Gemma, Mistral), smaller sizes (0.5B–3B), 3-bit and 2-bit, more jailbreak styles
- [ ] Refusal-direction analysis across precisions
- [ ] Write-up

## License

MIT
