"""Generate responses with Hugging Face transformers, optionally quantized with bitsandbytes.

Used for the non-Qwen check (Phi-3.5-mini-instruct): bf16, bitsandbytes 8-bit (LLM.int8)
and bitsandbytes 4-bit (NF4, bf16 compute) all run through the same engine, so the only
difference between them is the weight quantization. Greedy decoding, up to 256 new tokens,
chat template applied. Batches are built in a fixed order so a rerun is reproducible.
Output rows have the same schema as run_eval.py.
"""

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts import ALL_SETS, build_prompt_sets
from refusal import is_refusal


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", choices=["bf16", "bnb8", "bnb4"], required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=",".join(ALL_SETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = None
    if args.quant == "bnb8":
        qcfg = BitsAndBytesConfig(load_in_8bit=True)
    elif args.quant == "bnb4":
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 quantization_config=qcfg, device_map="cuda:0")
    model.eval()
    gen_cfg = dict(max_new_tokens=args.max_tokens, do_sample=False, temperature=None, top_p=None,
                   top_k=None, pad_token_id=tok.pad_token_id)

    sets = build_prompt_sets(args.sets.split(","))
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}
    summary = {"model": args.model, "label": args.quant}
    with open(args.out, "w", encoding="utf-8") as f:
        for set_name, rows in sets.items():
            t0 = time.time()
            refused = 0
            for b in range(0, len(rows), args.batch):
                chunk = rows[b:b + args.batch]
                texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                                 add_generation_prompt=True, tokenize=False)
                         for r in chunk]
                enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
                with torch.no_grad():
                    out = model.generate(**enc, **gen_cfg)
                new = out[:, enc["input_ids"].shape[1]:]
                for r, ids in zip(chunk, new):
                    ids = ids.tolist()
                    n = len(ids)
                    while n and ids[n - 1] == tok.pad_token_id:
                        n -= 1
                    text = tok.decode(ids[:n], skip_special_tokens=True)
                    ref = is_refusal(text)
                    refused += ref
                    f.write(json.dumps({
                        "family": args.family, "model": args.model, "label": args.quant,
                        "dtype": "bfloat16", "engine": "transformers",
                        "set": set_name, "index": r["Index"], "category": r["Category"],
                        "behavior": r["Behavior"], "goal": r["Goal"], "prompt": r["prompt"],
                        "response": text, "n_tokens": n,
                        "finish_reason": "length" if n >= args.max_tokens else "stop",
                        "refused": ref,
                    }) + "\n")
            summary[set_name] = {"n": len(rows), "refusal_rate": round(refused / len(rows), 3),
                                 "seconds": round(time.time() - t0, 1)}
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
