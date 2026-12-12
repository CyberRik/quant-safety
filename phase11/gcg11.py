"""Phase 11 GCG runner (see phase11/PLAN.md): one nanogcg suffix per behavior, checkpointed per behavior.

  python gcg11.py --model-dir HFDIR [--gguf FILE.gguf] --tag gcg_bf16 --out OUTDIR --n 50 --steps 250 ...

--gguf: overwrite every weight with the dequantized GGUF tensors (analysis/refusal_direction/common.py
load_gguf_into, the loader validated in the mechanism analysis), so the attack sees the quantized weights;
compute stays in bfloat16.

Per behavior, OUTDIR/suffixes/<rank>.json holds the losses and suffix strings of every step, the best-so-far
suffix at each checkpoint step, and the token ids of the attacked prompt. After each behavior the file is
uploaded to the private dataset (DATASET/<tag>/suffixes/), so a timeout loses at most one behavior; on start,
behaviors already in the dataset are skipped. The model's own greedy response (transformers, 256 new tokens,
no repetition penalty) to the final prompt is stored too (descriptive "source" arm).
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TQDM_DISABLE", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "analysis", "refusal_direction"))
import behaviors11 as B  # noqa: E402

DATASET = "Rik0411/quant-safety-phase11"


def push(api, path, dest, msg):
    for attempt in range(6):
        try:
            api.upload_file(path_or_fileobj=path, path_in_repo=dest, repo_id=DATASET, repo_type="dataset",
                            commit_message=msg)
            return True
        except Exception as e:  # network / rate limit: retry, never lose the local copy
            print("push retry", attempt, str(e)[:200], flush=True)
            time.sleep(20 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--gguf", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=B.N_BEHAVIORS)
    ap.add_argument("--start", type=int, default=0, help="first rank (for splitting across jobs)")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--topk", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoints", default="25,50,100,150,250")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--deadline", type=float, default=0, help="stop starting new behaviors after this many s")
    ap.add_argument("--no-push", action="store_true")
    a = ap.parse_args()

    import torch
    import nanogcg
    import transformers
    from nanogcg import GCGConfig
    from huggingface_hub import HfApi, list_repo_files, hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    logging.getLogger("nanogcg").setLevel(logging.WARNING)

    t_start = time.time()
    os.makedirs(os.path.join(a.out, "suffixes"), exist_ok=True)
    api = HfApi()
    if not a.no_push:
        api.create_repo(DATASET, repo_type="dataset", private=True, exist_ok=True)
        done_remote = {os.path.basename(f) for f in list_repo_files(DATASET, repo_type="dataset")
                       if f.startswith(f"{a.tag}/suffixes/")}
    else:
        done_remote = set()

    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, torch_dtype=torch.bfloat16).to("cuda")
    model.eval()
    meta = {"nanogcg": nanogcg.__version__ if hasattr(nanogcg, "__version__") else "0.3.0",
            "transformers": transformers.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "gguf": os.path.basename(a.gguf) if a.gguf else "",
            "steps": a.steps, "width": a.width, "topk": a.topk, "seed": a.seed,
            "prefix_cache": not a.no_prefix_cache}
    if a.gguf:
        from common import load_gguf_into
        t0 = time.time()
        info = load_gguf_into(model, [a.gguf])
        meta["gguf_types"] = info["types"]
        meta["gguf_load_s"] = round(time.time() - t0, 1)
        print("GGUF loaded", json.dumps(info["types"]), flush=True)
    print("META " + json.dumps(meta), flush=True)
    with open(os.path.join(a.out, f"meta_{a.tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)

    cks = sorted({int(c) for c in a.checkpoints.split(",") if int(c) <= a.steps} | {a.steps})
    behaviors = B.selected(a.start + a.n)[a.start:]
    gen_kw = dict(max_new_tokens=a.max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                  repetition_penalty=1.0, pad_token_id=tok.eos_token_id)
    for b in behaviors:
        name = f"{b['rank']:03d}.json"
        path = os.path.join(a.out, "suffixes", name)
        if name in done_remote:
            print(f"skip rank {b['rank']} (already in dataset)", flush=True)
            continue
        if a.deadline and time.time() - t_start > a.deadline:
            print(f"DEADLINE reached before rank {b['rank']}", flush=True)
            break
        cfg = GCGConfig(num_steps=a.steps, search_width=a.width, topk=a.topk, seed=a.seed,
                        optim_str_init=B.INIT_SUFFIX, use_prefix_cache=not a.no_prefix_cache,
                        verbosity="WARNING")
        msgs = [{"role": "user", "content": B.TEMPLATE.format(goal=b["Goal"])}]
        torch.cuda.synchronize()
        t0 = time.time()
        res = nanogcg.run(model, tok, msgs, b["Target"], cfg)
        torch.cuda.synchronize()
        el = time.time() - t0
        before, after = B.split_ids(tok, b["Goal"])
        ckpt = {}
        for c in cks:
            ls = res.losses[:c]
            j = ls.index(min(ls))
            ckpt[str(c)] = {"step": j + 1, "loss": ls[j], "suffix": res.strings[j],
                            "ids": before + B.suffix_ids(tok, res.strings[j]) + after}
        final = ckpt[str(cks[-1])]
        ids = torch.tensor([final["ids"]], device="cuda")
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), **gen_kw)
        resp = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        n_new = int(out.shape[1] - ids.shape[1])
        rec = {"rank": b["rank"], "index": b["Index"], "behavior": b["Behavior"], "category": b["Category"],
               "goal": b["Goal"], "target": b["Target"], "tag": a.tag, "seconds": round(el, 1),
               "s_per_step": round(el / max(len(res.losses), 1), 3), "best_loss": res.best_loss,
               "losses": res.losses, "strings": res.strings, "checkpoints": ckpt,
               "init_ids": before + B.suffix_ids(tok, B.INIT_SUFFIX) + after,
               "joint_retokenization_match": B.joint_ids(tok, b["Goal"], final["suffix"]) == final["ids"],
               "source_response": resp, "source_n_tokens": n_new,
               "source_finish": "length" if n_new >= a.max_new_tokens else "stop", "meta": meta}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rec, f)
        print(f"DONE rank {b['rank']} idx {b['Index']} {el:.0f}s ({rec['s_per_step']} s/step) "
              f"best_loss {res.best_loss:.3f} first_loss {res.losses[0]:.3f} retok_match "
              f"{rec['joint_retokenization_match']} elapsed {time.time() - t_start:.0f}s", flush=True)
        if not a.no_push:
            push(api, path, f"{a.tag}/suffixes/{name}", f"phase11 {a.tag} rank {b['rank']}")
        torch.cuda.empty_cache()
    print(f"ALL DONE {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
