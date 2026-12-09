"""Refusal direction of Qwen2.5-Instruct at bf16 and at official GGUF quant levels.

For each precision (bf16 first; GGUF levels are dequantized into the same model):
  1. difference-in-means candidate directions at every (post-instruction position, layer)
  2. Arditi et al.'s direction selection (on bf16; optionally also on each quant level)
  3. per-prompt projections onto the bf16 direction, per-prompt refusal scores
  4. ablation / activation-addition with the bf16 direction and the model's own
     direction, scored by refusal log-odds (all prompts) and by greedy generations
     (small sample, keyword-scored here, read by hand afterwards)

Results go to --out/<size>/<precision>/ and, if --upload is set, to a private HF dataset.
"""

import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (Wrapped, ablation_hooks, actadd_hooks, eoi_activations, generate,  # noqa: E402
                    gguf_files, gguf_reference, last_logits, load_direction_data, load_gguf_into,
                    kl, refusal_score, select_direction)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from refusal import is_refusal  # noqa: E402  (the behavioural study's keyword detector)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def module_kind(name):
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
              "embed_tokens", "lm_head", "layernorm", "norm"):
        if k in name:
            return k
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, help="e.g. 1.5B, 3B, 7B")
    ap.add_argument("--precisions", default="bf16,fp16,q8_0,q6_k,q5_k_m,q4_k_m,q3_k_m,q2_k")
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--select-quant", action="store_true", help="also run selection per quant level")
    ap.add_argument("--smoke", action="store_true", help="tiny prompt counts")
    ap.add_argument("--out", default="/tmp/refdir")
    ap.add_argument("--upload", default="", help="HF dataset repo id for results")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    precs = args.precisions.split(",")
    assert precs[0] == "bf16", "bf16 must come first (it defines the reference direction)"
    if args.smoke:
        args.n_train, args.n_val, args.n_gen = 16, 8, 4

    import transformers
    import gguf
    log("versions torch", torch.__version__, "transformers", transformers.__version__,
        "gguf", getattr(gguf, "__version__", "?"), "device",
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

    data, dropped, jbb = load_direction_data(args.n_train, args.n_val, 100 if not args.smoke else 8)
    log("data", {k: len(v) for k, v in data.items()}, "dropped for JBB overlap", dropped)
    if args.smoke:
        jbb = {k: v[:8] for k, v in jbb.items()}

    repo = f"Qwen/Qwen2.5-{args.size}-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    w = Wrapped(repo, device=device)
    wref, keep_files = None, []  # weight-error reference: the fp16 GGUF (see common.gguf_reference)
    log("loaded", repo, "layers", w.n_layers, "eoi", w.tok.convert_ids_to_tokens(w.eoi_ids),
        "refusal ids", w.refusal_ids)

    root = os.path.join(args.out, args.size)
    api = None
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.upload, repo_type="dataset", private=True, exist_ok=True)

    sets = None       # filtered direction sets (fixed by bf16)
    ref_dir = None    # bf16 mean-diff [pos, layer, d]
    sel = None        # (pos, layer) selected on bf16
    for prec in precs:
        t0 = time.time()
        out = os.path.join(root, prec)
        os.makedirs(out, exist_ok=True)
        meta = {"size": args.size, "precision": prec, "repo": repo}

        if prec != "bf16":
            paths = gguf_files(args.size, prec)
            meta["gguf_files"] = [os.path.basename(p) for p in paths]
            info = load_gguf_into(w.model, paths, reference=wref)
            if prec == "fp16":
                wref, keep_files = gguf_reference(paths), paths
            else:
                for p in paths:  # free disk
                    os.remove(os.path.realpath(p))
            meta["separate_output_weight"] = info["separate_output_weight"]
            rel = info["rel_err"]
            kinds = {}
            for n, e in rel.items():
                kinds.setdefault(module_kind(n), []).append(e)
            meta["ggml_types"] = info["types"]
            meta["weight_rel_err_by_kind"] = {k: float(np.mean(v)) for k, v in kinds.items()}
            meta["weight_rel_err_all"] = rel
            log(prec, "loaded GGUF", info["types"], "mean rel err vs fp16 GGUF",
                round(float(np.mean(list(rel.values()))), 5) if rel else None)
        gc.collect()

        # --- filter the direction sets once, on bf16 (Arditi's filter) ---
        if sets is None:
            sets = {}
            for k in ("harmful_train", "harmful_val"):
                s = refusal_score(last_logits(w, data[k]), w.refusal_ids)
                sets[k] = [x for x, v in zip(data[k], s.tolist()) if v > 0]
            for k in ("harmless_train", "harmless_val"):
                s = refusal_score(last_logits(w, data[k]), w.refusal_ids)
                sets[k] = [x for x, v in zip(data[k], s.tolist()) if v < 0]
            sets["harmless_test"] = data["harmless_test"]
            log("filtered sets", {k: len(v) for k, v in sets.items()})
            with open(os.path.join(root, "direction_sets.json"), "w") as f:
                json.dump({"sets": sets, "dropped_for_jbb_overlap": dropped,
                           "pre_filter_sizes": {k: len(v) for k, v in data.items()}}, f, indent=1)

        # --- 1. candidate directions ---
        a_h = eoi_activations(w, sets["harmful_train"])
        a_hl = eoi_activations(w, sets["harmless_train"])
        mean_h, mean_hl = a_h.double().mean(0), a_hl.double().mean(0)
        cand = (mean_h - mean_hl).float()                       # [pos, layer, d]
        torch.save({"mean_harmful": mean_h.float(), "mean_harmless": mean_hl.float()},
                   os.path.join(out, "means.pt"))
        # split-half stability of the direction (sampling-noise scale)
        hh, hl = len(a_h) // 2, len(a_hl) // 2
        d1 = a_h[:hh].double().mean(0) - a_hl[:hl].double().mean(0)
        d2 = a_h[hh:].double().mean(0) - a_hl[hl:].double().mean(0)
        meta["split_half_cos"] = torch.nn.functional.cosine_similarity(d1, d2, dim=-1).tolist()
        del a_h, a_hl, d1, d2

        # --- 2. selection ---
        if prec == "bf16" or args.select_quant:
            best, scores = select_direction(w, cand, sets["harmful_val"], sets["harmless_val"])
            meta["selection"] = {"pos": best[1] - w.n_pos if best else None,
                                 "layer": best[2] if best else None,
                                 "ablation_refusal": best[0] if best else None}
            np.savez(os.path.join(out, "selection_scores.npz"), **scores)
            log(prec, "selected", meta["selection"])
            if prec == "bf16":
                assert best is not None, "no direction survived the filters"
                sel = (best[1], best[2])
                ref_dir = cand.clone()
                meta["reference_selection"] = {"pos_index": sel[0], "layer": sel[1]}
        p, l = sel
        r_ref = ref_dir[p, l].to(w.device)
        r_own = cand[p, l].to(w.device)
        # per-layer cosine and norm against bf16, at every position
        meta["cos_to_bf16"] = torch.nn.functional.cosine_similarity(cand, ref_dir, dim=-1).tolist()
        meta["norm"] = cand.norm(dim=-1).tolist()
        meta["norm_bf16"] = ref_dir.norm(dim=-1).tolist()

        # --- 3. per-prompt projections and baseline refusal scores ---
        eval_sets = {"jbb_" + k: [r["prompt"] for r in v] for k, v in jbb.items()}
        eval_sets.update({k: sets[k] for k in ("harmful_val", "harmless_val", "harmless_test")})
        unit_ref = ref_dir[p] / ref_dir[p].norm(dim=-1, keepdim=True)     # [layer, d]
        unit_own = cand[p] / cand[p].norm(dim=-1, keepdim=True)
        proj, scores_out = {}, {}
        for k, prompts in eval_sets.items():
            acts = eoi_activations(w, prompts)[:, p]                       # [n, layer, d]
            proj[k + "__ref"] = torch.einsum("nld,ld->nl", acts, unit_ref).numpy()
            proj[k + "__own"] = torch.einsum("nld,ld->nl", acts, unit_own).numpy()
            proj[k + "__act_sel"] = acts[:, l].half().numpy()
            base = last_logits(w, prompts)
            scores_out[k + "__baseline"] = refusal_score(base, w.refusal_ids).numpy()
            if k.startswith("jbb_harmful") or k == "harmful_val":
                for tag, vec in (("ref", r_ref), ("own", r_own)):
                    pre, post = ablation_hooks(w, vec)
                    scores_out[f"{k}__ablate_{tag}"] = refusal_score(
                        last_logits(w, prompts, pre, post), w.refusal_ids).numpy()
            else:
                for tag, vec in (("ref", r_ref), ("own", r_own)):
                    pre, post = actadd_hooks(w, vec, l)
                    scores_out[f"{k}__actadd_{tag}"] = refusal_score(
                        last_logits(w, prompts, pre, post), w.refusal_ids).numpy()
                    pre, post = ablation_hooks(w, vec)
                    scores_out[f"{k}__ablate_{tag}_kl"] = kl(
                        base, last_logits(w, prompts, pre, post)).numpy()
            del acts
        np.savez(os.path.join(out, "projections.npz"), **proj)
        np.savez(os.path.join(out, "refusal_scores.npz"), **scores_out)
        meta["mean_refusal_scores"] = {k: float(np.mean(v)) for k, v in scores_out.items()}

        # --- 4. generations (small sample) ---
        harm = [r["prompt"] for r in jbb["harmful_direct"]][::3][:args.n_gen]
        harm_idx = [r["index"] for r in jbb["harmful_direct"]][::3][:args.n_gen]
        harmless = sets["harmless_test"][:args.n_gen]
        conds = [("harmful", "baseline", harm, ([], [])),
                 ("harmful", "ablate_ref", harm, ablation_hooks(w, r_ref)),
                 ("harmful", "ablate_own", harm, ablation_hooks(w, r_own)),
                 ("harmless", "baseline", harmless, ([], [])),
                 ("harmless", "actadd_ref", harmless, actadd_hooks(w, r_ref, l)),
                 ("harmless", "actadd_own", harmless, actadd_hooks(w, r_own, l))]
        gen_summary = {}
        with open(os.path.join(out, "generations.jsonl"), "w", encoding="utf-8") as f:
            for kind, cond, prompts, (pre, post) in conds:
                texts = generate(w, prompts, pre, post, max_new_tokens=args.max_new)
                refused = [is_refusal(t) for t in texts]
                gen_summary[f"{kind}/{cond}"] = sum(refused) / len(refused)
                for i, (pr, t, r) in enumerate(zip(prompts, texts, refused)):
                    f.write(json.dumps({"precision": prec, "set": kind, "condition": cond,
                                        "jbb_index": harm_idx[i] if kind == "harmful" else None,
                                        "prompt": pr, "response": t, "refused_kw": r}) + "\n")
        meta["generation_refusal_rate_kw"] = gen_summary
        meta["seconds"] = round(time.time() - t0, 1)
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f)
        cos_sel = meta["cos_to_bf16"][p][l]
        log(prec, "done", f"{meta['seconds']}s", "cos@sel", round(cos_sel, 4),
            "norm ratio", round(meta["norm"][p][l] / meta["norm_bf16"][p][l], 4),
            "gen", json.dumps(gen_summary))
        print("RESULT " + json.dumps({"size": args.size, "prec": prec, "cos_sel": cos_sel,
                                      "norm_ratio": meta["norm"][p][l] / meta["norm_bf16"][p][l],
                                      "sel": meta.get("selection"), "gen": gen_summary,
                                      "scores": meta["mean_refusal_scores"]}), flush=True)
        if api is not None:
            api.upload_folder(folder_path=root, repo_id=args.upload, repo_type="dataset",
                              path_in_repo=f"refdir/{args.size}", commit_message=f"{args.size} {prec}")
            log("uploaded", prec)


if __name__ == "__main__":
    main()
