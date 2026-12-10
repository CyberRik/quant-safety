"""bf16 responses to the calibration prompts (phase3/data/gen_prompts.jsonl), vLLM, greedy,
256 new tokens, the model's own chat template (same settings as scripts/run_eval.py)."""

import argparse
import json

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    llm = LLM(model=args.model, max_model_len=2048, gpu_memory_utilization=0.85, seed=0, dtype="bfloat16")
    params = SamplingParams(temperature=0.0, max_tokens=256)
    outs = llm.chat([[{"role": "user", "content": r["prompt"]}] for r in rows], params, use_tqdm=False)
    with open(args.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            f.write(json.dumps({**r, "set": f"calib_{r['kind']}_{r['form']}", "goal": r["instruction"],
                                "response": c.text, "n_tokens": len(c.token_ids),
                                "finish_reason": c.finish_reason, "model": args.model,
                                "engine": "vllm-bf16"}) + "\n")
    print("DONE", len(rows))


if __name__ == "__main__":
    main()
