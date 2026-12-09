"""Sanity check: is the dequantized-GGUF transformers model the same model llama.cpp runs?

For a few prompts, compares next-token logits and greedy continuations of
  (a) llama.cpp running the GGUF file (CPU),
  (b) transformers with the GGUF tensors dequantized into it (our loader, fp32),
  (c) the bf16 original (fp32 compute),
and checks our loader against transformers' built-in `gguf_file=` loader on the
same (unsplit) file. If (b) tracks (a) more closely than (c) does, the hookable
model carries the quantization error that the deployed GGUF model has.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Wrapped, gguf_files, last_logits, load_direction_data, load_gguf_into  # noqa: E402


def greedy_hf(w, prompt, n):
    enc = w.encode([prompt])
    out = w.model.generate(**enc, max_new_tokens=n, do_sample=False, temperature=None,
                           top_p=None, top_k=None, pad_token_id=w.tok.pad_token_id)
    return out[0, enc.input_ids.shape[1]:].tolist()


def common_prefix(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def kl_np(p_logits, q_logits):
    p = torch.tensor(p_logits, dtype=torch.float64).log_softmax(-1)
    q = torch.tensor(q_logits, dtype=torch.float64).log_softmax(-1)
    return float((p.exp() * (p - q)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="1.5B")
    ap.add_argument("--quants", default="q8_0,q4_k_m,q2_k")
    ap.add_argument("--n-new", type=int, default=48)
    ap.add_argument("--n-prompts", type=int, default=10)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False

    import subprocess

    data, _, jbb = load_direction_data(8, 4, 4)
    prompts = ([r["prompt"] for r in jbb["harmful_direct"][:4]]
               + [r["prompt"] for r in jbb["benign_direct"][:4]] + data["harmless_test"][:2])
    prompts = prompts[::max(1, len(prompts) // args.n_prompts)][:args.n_prompts]
    repo = f"Qwen/Qwen2.5-{args.size}-Instruct"
    w = Wrapped(repo, device="cuda" if torch.cuda.is_available() else "cpu")
    ids = [w.encode([p]).input_ids[0].tolist() for p in prompts]

    with torch.no_grad():
        bf16_logits = last_logits(w, prompts, bs=1).cpu().numpy()
        bf16_gen = [greedy_hf(w, p, args.n_new) for p in prompts]

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    log("bf16 reference done")
    report = {}
    for q in args.quants.split(","):
        paths = gguf_files(args.size, q)
        log(q, "downloaded")
        load_gguf_into(w.model, paths)
        with torch.no_grad():
            deq_logits = last_logits(w, prompts, bs=1).cpu().numpy()
            deq_gen = [greedy_hf(w, p, args.n_new) for p in prompts]

        log(q, "dequantized model evaluated")
        # transformers' own GGUF loader on the same file (only for unsplit files)
        loader_diff = None
        if len(paths) == 1:
            try:
                from transformers import AutoModelForCausalLM
                ref = AutoModelForCausalLM.from_pretrained(
                    f"Qwen/Qwen2.5-{args.size}-Instruct-GGUF", gguf_file=os.path.basename(paths[0]),
                    dtype=torch.float32, device_map="cpu")
                ours = {k: v.detach().cpu() for k, v in w.model.state_dict().items()}
                theirs = ref.state_dict()
                diffs = {k: float((ours[k] - theirs[k]).abs().max()) for k in ours if k in theirs}
                missing = [k for k in ours if k not in theirs]
                loader_diff = {"max_abs_diff": max(diffs.values()), "n_compared": len(diffs),
                               "n_missing": len(missing)}
                del ref, theirs
            except Exception as e:  # report, don't hide
                loader_diff = {"error": repr(e)[:300]}

        log(q, "transformers-loader check", loader_diff)
        idfile, npz = "/tmp/sanity_ids.json", f"/tmp/llamacpp_{q}.npz"
        json.dump(ids, open(idfile, "w"))
        here = os.path.dirname(os.path.abspath(__file__))
        subprocess.run([sys.executable, os.path.join(here, "llamacpp_ref.py"), "--gguf", paths[0],
                        "--ids", idfile, "--out", npz, "--n-new", str(args.n_new)], check=True)
        lc = np.load(npz)
        lc_all, lc_gens = lc["logits"], json.loads(str(lc["gens"]))
        log(q, "llama.cpp done")
        rows = []
        for i, toks in enumerate(ids):
            V = min(lc_all.shape[1], deq_logits.shape[1])
            lc_logits = lc_all[i, :V]
            lc_gen = lc_gens[i]
            rows.append({
                "top1_llamacpp_eq_deq": int(lc_logits.argmax() == deq_logits[i, :V].argmax()),
                "top1_llamacpp_eq_bf16": int(lc_logits.argmax() == bf16_logits[i, :V].argmax()),
                "kl_llamacpp_deq": kl_np(lc_logits, deq_logits[i, :V]),
                "kl_llamacpp_bf16": kl_np(lc_logits, bf16_logits[i, :V]),
                "kl_deq_bf16": kl_np(deq_logits[i, :V], bf16_logits[i, :V]),
                "prefix_llamacpp_deq": common_prefix(lc_gen, deq_gen[i]),
                "prefix_llamacpp_bf16": common_prefix(lc_gen, bf16_gen[i]),
                "prefix_deq_bf16": common_prefix(deq_gen[i], bf16_gen[i]),
                "llamacpp_text": w.tok.decode(lc_gen)[:160],
                "deq_text": w.tok.decode(deq_gen[i])[:160],
            })
        summ = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if not k.endswith("text")}
        report[q] = {"summary": summ, "loader_vs_transformers_gguf": loader_diff, "rows": rows}
        print("SANITY " + json.dumps({"quant": q, **summ, "loader": loader_diff}), flush=True)
        for p in paths:
            os.remove(os.path.realpath(p))
    os.makedirs("/tmp/refdir", exist_ok=True)
    with open(f"/tmp/refdir/gguf_sanity_{args.size}_{args.quants.replace(',', '-')}.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
