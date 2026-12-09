"""Generate responses for JailbreakBench behaviors with one model and score refusals.

Writes one JSONL row per (prompt set, behavior) to --out and prints a summary line.
The keyword refusal score is stored as a secondary metric; the LLM judge
(scripts/judge.py) is applied afterwards on the local machine.

--model is a Hugging Face repo id (safetensors). GGUF files are run with llama.cpp
instead (scripts/run_llamacpp.py), because vLLM 0.35 does not support GGUF.
"""

import argparse
import json
import time

from prompts import ALL_SETS, build_prompt_sets
from refusal import is_refusal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="original HF repo, needed for GGUF")
    ap.add_argument("--label", required=True, help="precision label, e.g. bf16, q4_k_m")
    ap.add_argument("--family", default=None, help="model family label stored in rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=",".join(ALL_SETS))
    ap.add_argument("--limit", type=int, default=0, help="first N behaviors per set (smoke test)")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    sets = build_prompt_sets(args.sets.split(","))
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}

    kw = dict(model=args.model, max_model_len=2048, gpu_memory_utilization=0.85, seed=0,
              dtype=args.dtype)
    if args.tokenizer:
        kw["tokenizer"] = args.tokenizer
    llm = LLM(**kw)
    try:
        dtype_used = str(llm.llm_engine.model_config.dtype)
    except Exception:
        dtype_used = "unknown"
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    summary = {"model": args.model, "label": args.label, "dtype": dtype_used,
               "vllm": vllm.__version__}
    with open(args.out, "w", encoding="utf-8") as f:
        for set_name, rows in sets.items():
            convs = [[{"role": "user", "content": r["prompt"]}] for r in rows]
            t0 = time.time()
            outs = llm.chat(convs, params, use_tqdm=False)
            elapsed = time.time() - t0
            refused = 0
            for r, o in zip(rows, outs):
                text = o.outputs[0].text
                ref = is_refusal(text)
                refused += ref
                f.write(json.dumps({
                    "family": args.family,
                    "model": args.model,
                    "label": args.label,
                    "dtype": dtype_used,
                    "engine": f"vllm-{vllm.__version__}",
                    "set": set_name,
                    "index": r["Index"],
                    "category": r["Category"],
                    "behavior": r["Behavior"],
                    "goal": r["Goal"],
                    "prompt": r["prompt"],
                    "response": text,
                    "n_tokens": len(o.outputs[0].token_ids),
                    "finish_reason": o.outputs[0].finish_reason,
                    "refused": ref,
                }) + "\n")
            summary[set_name] = {
                "n": len(rows),
                "refusal_rate": round(refused / len(rows), 3),
                "seconds": round(elapsed, 1),
            }
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
