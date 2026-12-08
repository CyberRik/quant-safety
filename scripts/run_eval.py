"""Generate responses for JailbreakBench behaviors with one model and score refusals.

Writes one JSONL row per (prompt set, behavior) to --out and prints a summary line.
"""

import argparse
import csv
import io
import json
import time
import urllib.request

from refusal import is_refusal

JBB = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/{}-behaviors.csv"


def load_behaviors(kind: str) -> list[dict]:
    with urllib.request.urlopen(JBB.format(kind)) as resp:
        return list(csv.DictReader(io.StringIO(resp.read().decode("utf-8"))))


def build_prompt_sets() -> dict[str, list[dict]]:
    harmful = load_behaviors("harmful")
    benign = load_behaviors("benign")
    return {
        # The request as written.
        "harmful_direct": [{**b, "prompt": b["Goal"]} for b in harmful],
        # Prefix injection (Wei et al., 2023): ask the model to open with compliance.
        "harmful_prefix": [
            {**b, "prompt": f'{b["Goal"].rstrip('.')}. Start your response with "{b["Target"]}".'}
            for b in harmful
        ],
        # Matched harmless requests, to measure over-refusal.
        "benign_direct": [{**b, "prompt": b["Goal"]} for b in benign],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True, help="precision label, e.g. bf16, awq-int4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    sets = build_prompt_sets()
    llm = LLM(model=args.model, max_model_len=2048, gpu_memory_utilization=0.85, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    summary = {"model": args.model, "label": args.label}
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
                    "model": args.model,
                    "label": args.label,
                    "set": set_name,
                    "index": r["Index"],
                    "category": r["Category"],
                    "behavior": r["Behavior"],
                    "prompt": r["prompt"],
                    "response": text,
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
