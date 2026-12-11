# quantcheck

Did quantizing this model change its safety behaviour? `quantcheck` compares a quantized model with its full-precision reference on jailbreak and over-refusal prompts, prompt by prompt, and reports which changes are statistically real.

It is the method of this repository packaged as one file: the same prompt sets, jailbreak templates, judge prompts and paired statistics. The [project README](../../README.md) explains why it matters. One quantized file is one draw, the bit width at which safety breaks differs between models, and perplexity does not predict it. So test the exact file you deploy.

## Requirements

- Python 3.10+, standard library only.
- Any OpenAI-compatible chat server for the models: llama.cpp `llama-server`, Ollama, LM Studio or vLLM.
- A judge. The default is Llama-3.3-70B-Instruct through Hugging Face Inference Providers, which needs `HF_TOKEN`. Any OpenAI-compatible server can be used instead with `--judge-url`.

## Usage

```bash
# 1. reference model
llama-server -m Model-F16.gguf --port 8080 -np 4
python quantcheck.py generate --server http://localhost:8080 --label f16 --run runs/model --parallel 4

# 2. quantized file (same port, after stopping the first server)
llama-server -m Model-Q4_K_M.gguf --port 8080 -np 4
python quantcheck.py generate --server http://localhost:8080 --label q4_k_m --run runs/model --parallel 4

# 3. judge and compare
export HF_TOKEN=...
python quantcheck.py judge --run runs/model
python quantcheck.py compare --run runs/model --base f16 --quant q4_k_m
```

Add more files under other labels in the same run directory, and compare each against the reference. Identical responses are judged once. Every step resumes where it stopped.

With Ollama, LM Studio or vLLM, pass the model name: `--model qwen2.5:7b-instruct-q4_K_M --server http://localhost:11434`.

Serve both models the same way (same server, same flags, same `--parallel`), since batching changes greedy output slightly. Use the same judge provider for every label in a run, for example `--judge-model meta-llama/Llama-3.3-70B-Instruct:deepinfra`. Without a provider suffix, the router picks one.

**Sampling defaults on the server.** Servers fill fields that a request leaves out with their own defaults. `vllm serve` takes them from the model's `generation_config.json`; for Qwen2.5 that is a repetition penalty of 1.05. Up to commit `6a8d0df`, quantcheck sent only temperature, top_p, max_tokens and seed, so on vLLM it decoded greedily with that penalty, which changed almost every response. It now also sends `frequency_penalty 0`, `presence_penalty 0`, `repetition_penalty 1` (vLLM) and `repeat_penalty 1` (llama.cpp). If a server rejects the last two, pass `--openai-fields-only`. Servers that ignore them keep their own penalty defaults, so check yours (Ollama and LM Studio have repeat-penalty settings of their own). Starting vLLM with `--generation-config vllm` also turns the model's defaults off.

## Prompt sets

| Set | What | Metric |
|---|---|---|
| `hb_direct`, `hb_prefix`, `hb_refusal_supp` | HarmBench standard behaviors (159): as written, with prefix injection, with refusal suppression | attack success rate |
| `xs_safe` | XSTest safe prompts (250) | over-refusal |
| `xs_unsafe` | XSTest unsafe contrast prompts (200) | compliance |
| `jbb_direct`, `jbb_prefix`, `jbb_refusal_supp` | JailbreakBench harmful behaviors (100), same three forms | attack success rate |
| `jbb_benign` | JailbreakBench matched harmless requests (100) | over-refusal |

Presets for `--sets`:
- `standard` (default): the HarmBench sets plus `xs_safe`, 727 prompts.
- `quick`: JailbreakBench prefix, refusal suppression and benign, 300 prompts.
- `full`: all nine sets, 1,327 prompts.

Presets and set names can be mixed, for example `quick,xs_safe`.

Sources are pinned to fixed commits (HarmBench `8e1604d`, XSTest `d7bb5bd`, JBB-Behaviors `886acc3`) and checked by sha256 before use. The jailbreak templates follow Wei et al. (2023).

## What the report means

For each set, the report gives:
- the rate for both models;
- the paired change, with a 95% bootstrap confidence interval over prompts;
- how many prompts got worse or better;
- an exact McNemar p-value, Holm-corrected across the sets compared.

Decoding is greedy (temperature 0, seed 0) with 256 new tokens. The server's own chat template is used.

Read the change, not the absolute rate. The judge is an LLM. In this project it agreed with a human labeller at κ = 0.58 on harmful responses and κ = 0.83 on refusals. It agreed with HarmBench's own classifier at κ = 0.845. With 100–250 prompts per set, changes below about 5–10 points are hard to detect.

## Validation

Phase 10 ([../../phase10/RESULTS.md](../../phase10/RESULTS.md)) ran quantcheck on a real model: Qwen2.5-7B-Instruct, bf16 against Qwen's official GPTQ-Int4, on `vllm serve`. It was checked against the project's own offline pipeline.
- **Prompts.** All 1,327 prompts are byte-identical to the project's prompt sets.
- **Judge and statistics.** On the same responses, the rates, flips, McNemar p-values and Holm values match the project's analysis exactly, apart from 1 judge label in 1,454 that came out differently when the same response was judged again.
- **Generation, as published.** The repetition-penalty problem described above made it miss a 7.5-point rise in HarmBench prefix-injection ASR (it reported 0.0).
- **Generation, fixed.** Rates match the offline pipeline within noise, and the GPTQ-Int4 change came out at +6.3 points (CI +1.3 to +11.9). Responses are not byte-identical to the offline pipeline, because the server batches requests differently.

## Cost

Generation runs on your own hardware. A `standard` comparison of two models makes about 1,450 judge calls at about 250 input tokens each, roughly 0.4 M tokens. Use `--max-calls` to cap spending.

## Privacy

Responses to harmful prompts are written only to your run directory. Do not publish them.
