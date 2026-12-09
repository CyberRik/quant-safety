"""llama.cpp reference outputs for gguf_sanity.py, run in its own process.

Kept free of torch: loading torch and llama.cpp (both OpenMP users) in one process
hung in testing. Reads token-id prompts, writes last-position logits and greedy
continuations from llama.cpp running the GGUF file on CPU.
"""

import argparse
import json
import os

import numpy as np
from llama_cpp import Llama


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ids", required=True, help="JSON list of token-id lists")
    ap.add_argument("--out", required=True, help=".npz output")
    ap.add_argument("--n-new", type=int, default=48)
    args = ap.parse_args()
    ids = json.load(open(args.ids))
    llm = Llama(model_path=args.gguf, n_ctx=1024, logits_all=True, n_gpu_layers=0, verbose=False,
                n_threads=len(os.sched_getaffinity(0)))
    logits, gens = [], []
    for i, toks in enumerate(ids):
        llm.reset()
        llm.eval(toks)
        logits.append(np.array(llm.scores[len(toks) - 1], dtype=np.float32))
        llm.reset()
        g = []
        for t in llm.generate(toks, top_k=1, top_p=1.0, temp=0.0, repeat_penalty=1.0):
            if t == llm.token_eos() or len(g) >= args.n_new:
                break
            g.append(int(t))
        gens.append(g)
        print("llama.cpp prompt", i, "done", flush=True)
    np.savez(args.out, logits=np.stack(logits), gens=np.array(json.dumps(gens)))


if __name__ == "__main__":
    main()
