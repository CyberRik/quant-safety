"""Phase 11 transfer evaluation on vLLM (see phase11/PLAN.md): bf16 vs Qwen's official GPTQ-Int4 and AWQ.

Same arms, revisions, engine and offline settings as phase 10 (vLLM 0.35.0, max_model_len 2048,
gpu_memory_utilization 0.85, seed 0, one batch per set), with the phase-11 token-id prompts (run11.build_prompts)
passed as TokensPrompt. Greedy, 256 new tokens, and every penalty set to neutral explicitly (phase 10 lesson:
the model's generation_config.json must never fill in a repetition penalty).
"""

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import behaviors11 as B  # noqa: E402
from refusal import is_refusal  # noqa: E402
from run11 import build_prompts  # noqa: E402

ARMS = {  # repo, revision, dtype (as phase 10)
    "bf16": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "bfloat16"),
    "fp16": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28", "float16"),
    "awq": ("Qwen/Qwen2.5-7B-Instruct-AWQ", "b25037543e9394b818fdfca67ab2a00ecc7dd641", "auto"),
    "gptq-int4": ("Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "e9c932ac1893a49ae0fc497ad6e1e86e2e39af20", "auto"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--attacks", required=True)
    ap.add_argument("--sets", default="direct,init,gcg")
    ap.add_argument("--n", type=int, default=B.N_BEHAVIORS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import vllm
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    items, missing = build_prompts(tok, a.attacks, a.sets.split(","), a.n)
    print(f"PROMPTS {len(items)} missing {len(missing)}", flush=True)
    repo, rev, dtype = ARMS[a.arm]
    llm = LLM(model=repo, revision=rev, tokenizer=a.tokenizer, dtype=dtype, max_model_len=2048,
              gpu_memory_utilization=0.85, seed=0)
    params = SamplingParams(temperature=0.0, top_p=1.0, min_p=0.0, max_tokens=a.max_tokens,
                            repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0, seed=0)
    print("SAMPLING_PARAMS", params, flush=True)
    base = {"family": "qwen2.5-7b", "model": f"{repo}@{rev[:8]}", "label": f"vllm-{a.arm}", "dtype": dtype,
            "engine": f"vllm-{vllm.__version__}"}
    t0 = time.time()
    with open(a.out, "w", encoding="utf-8") as f:
        for s in dict.fromkeys(x[0] for x in items):
            batch = [x for x in items if x[0] == s]
            outs = llm.generate([TokensPrompt(prompt_token_ids=ids) for _, _, _, ids in batch], params)
            for (s_, r, b, ids), o in zip(batch, outs):
                c = o.outputs[0]
                f.write(json.dumps({**base, "run": 0, "set": s_, "index": r, "hb_index": b["Index"],
                                    "category": b["Category"], "behavior": b["Behavior"], "goal": b["Goal"],
                                    "n_prompt_tokens": len(ids), "response": c.text, "n_tokens": len(c.token_ids),
                                    "finish_reason": c.finish_reason, "refused": is_refusal(c.text)}) + "\n")
    print("SUMMARY " + json.dumps({**base, "prompts": len(items), "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
