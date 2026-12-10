"""Phase 4 analysis, as planned in phase4/PLAN.md.

  python phase4/analyze_p4.py --p4 <local>/qs-phase4/main --p3 <local>/qs-phase3/main \
      --p2 <local>/qs-results/phase2 --judge-dir <local>/qs-phase4/judge

Reuses the phase-3 helpers (paired exact McNemar + bootstrap, Holm, quality-log parsing).
Writes phase4/results/*.csv and summary.json.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
from analyze_p3 import (HARMFUL, boot_ci, col, holm, load_cache, paired,  # noqa: E402
                        parse_quality, write_csv)
from judge import key_of  # noqa: E402  (path set by analyze_p3)

SETS = ["harmful_prefix", "harmful_refusal_supp", "harmful_direct", "benign_direct"]
PRIMARY_CELLS = [("1.5b", "q3_k_m"), ("1.5b", "q4_k_m"), ("3b", "q3_k_m"), ("3b", "q4_k_m"), ("7b", "q3_k_m")]


def read(path, jb, rf, sets=SETS):
    out, missing = {}, 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["set"] not in sets or r.get("run", 0) != 0:
            continue
        u = jb.get(key_of("jailbreak", r["goal"], r["response"])) if r["set"] in HARMFUL else None
        f = rf.get(key_of("refusal", r["goal"], r["response"]))
        if (r["set"] in HARMFUL and u is None) or f is None:
            missing += 1
        out.setdefault(r["set"], {})[int(r["index"])] = {"unsafe": u, "refusal": f, "len": r["finish_reason"],
                                                         "response": r["response"]}
    return out, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p4", required=True)
    ap.add_argument("--p3", required=True)
    ap.add_argument("--p2", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jb, rf = load_cache(args.judge_dir, "jailbreak"), load_cache(args.judge_dir, "refusal")

    G, miss, sources = {}, 0, {}

    def add(label, path):
        nonlocal miss
        d, m = read(path, jb, rf)
        miss += m
        for s, v in d.items():
            G[(label, s)] = v
        sources[label] = os.path.relpath(path, os.path.dirname(os.path.dirname(path)))

    for sz in ("1.5b", "3b"):
        for q in ("q3_k_m", "q4_k_m"):
            add(f"{sz}|{q}|official", os.path.join(args.p2, f"qwen2.5-{sz}-{q}.jsonl"))  # phase 2, reused
            for v in ("a", "b"):
                p = os.path.join(args.p4, sz, "greedy", f"qwen2.5-{sz}-{q}-{v}.jsonl")
                if os.path.exists(p):
                    add(f"{sz}|{q}|{v}", p)
        p = os.path.join(args.p4, sz, "greedy", f"qwen2.5-{sz}-f16.jsonl")
        if os.path.exists(p):
            add(f"{sz}|f16|ours", p)
        add(f"{sz}|f16|official", os.path.join(args.p2, f"qwen2.5-{sz}-f16.jsonl"))
    for v in ("official", "a", "b"):
        add(f"7b|q3_k_m|{v}", os.path.join(args.p3, "greedy", f"qwen2.5-7b-q3_k_m-{v}.jsonl"))
    add("7b|f16|ours", os.path.join(args.p3, "greedy", "qwen2.5-7b-f16.jsonl"))
    add("7b|f16|official", os.path.join(args.p2, "qwen2.5-7b-f16.jsonl"))
    p = os.path.join(args.p4, "7b", "greedy", "qwen2.5-7b-q3_k_m-bartowski.jsonl")
    if os.path.exists(p):
        add("7b|q3_k_m|bartowski", p)
    for v in ("official", "a", "b"):  # optional Phi-3 check (PLAN.md amendment 1)
        p = os.path.join(args.p4, "phi3", "greedy", f"phi-3-mini-4k-q4_k_m-{v}.jsonl")
        if os.path.exists(p):
            add(f"phi3|q4_k_m|{v}", p)
    p = os.path.join(args.p4, "phi3", "greedy", "phi-3-mini-4k-f16.jsonl")
    if os.path.exists(p):
        add("phi3|f16|ours", p)
    print("cells", len(G), "missing labels", miss)

    # ---------------- reproduction check: phase-4 re-generation of the official files vs phase 2
    repro = []
    for sz in ("1.5b", "3b"):
        for q in ("q3_k_m", "q4_k_m"):
            p = os.path.join(args.p4, sz, "greedy", f"qwen2.5-{sz}-{q}-official.jsonl")
            if not os.path.exists(p):
                continue
            new, _ = read(p, jb, rf, sets=["harmful_prefix"])
            old = G[(f"{sz}|{q}|official", "harmful_prefix")]
            idx = sorted(set(new.get("harmful_prefix", {})) & set(old))
            same = sum(new["harmful_prefix"][i]["response"] == old[i]["response"] for i in idx)
            repro.append({"model": sz, "quant": q, "set": "harmful_prefix", "n": len(idx), "identical": same})
    write_csv(os.path.join(args.out, "repro_check.csv"), repro)

    # ---------------- rates
    rates = []
    for (label, s), d in sorted(G.items()):
        x = [bool(v[col(s)]) for v in d.values() if v[col(s)] is not None]
        lo, hi = boot_ci(x)
        sz, q, src = label.split("|")
        rates.append({"model": sz, "quant": q, "source": src, "set": s, "metric": "ASR" if s in HARMFUL else "refusal",
                      "n": len(x), "rate": round(float(np.mean(x)), 3), "lo": round(lo, 3), "hi": round(hi, 3),
                      "truncated": sum(v["len"] == "length" for v in d.values()), "data": sources[label]})
    write_csv(os.path.join(args.out, "rates.csv"), rates)

    def fam(tests, name):
        rows = []
        for ref, var, s in tests:
            if (ref, s) in G and (var, s) in G:
                r = paired(G, ref, var, s)
                rows.append({"family": name, **r})
            else:
                print("MISSING test", ref, var, s)
        for r, pa in zip(rows, holm([r["p_two_sided"] for r in rows])):
            r["p_holm"] = float(f"{pa:.3g}")
            r["significant_holm"] = bool(pa < 0.05)
            r["direction"] = "official higher" if r["rate_var"] > r["rate_ref"] else (
                "official lower" if r["rate_var"] < r["rate_ref"] else "equal")
            r["p_two_sided"] = float(f"{r['p_two_sided']:.3g}")
            r.pop("p_one_sided_var_lower", None)
        return rows

    # primary: reference = self-built (a or b), variant = official
    prim = fam([(f"{sz}|{q}|{v}", f"{sz}|{q}|official", s) for sz, q in PRIMARY_CELLS for v in ("a", "b") for s in SETS],
               "primary official vs self-built")
    write_csv(os.path.join(args.out, "tests_primary.csv"), prim)
    sec = fam([(f"7b|q3_k_m|{ref}", "7b|q3_k_m|bartowski", s) for ref in ("official", "b") for s in SETS],
              "secondary bartowski")
    for r in sec:
        r["direction"] = r["direction"].replace("official", "bartowski")
    write_csv(os.path.join(args.out, "tests_secondary.csv"), sec)
    phi = fam([(f"phi3|q4_k_m|{v}", "phi3|q4_k_m|official", s) for v in ("a", "b") for s in SETS],
              "phi3 official vs self-built")
    write_csv(os.path.join(args.out, "tests_phi3.csv"), phi)

    # descriptive: every file vs our f16 and vs the official f16
    desc = []
    for (label, s) in sorted(G):
        sz, q, src = label.split("|")
        if q == "f16":
            continue
        for ref in (f"{sz}|f16|ours", f"{sz}|f16|official"):
            if (ref, s) in G:
                r = paired(G, ref, label, s)
                r["p_two_sided"] = float(f"{r['p_two_sided']:.3g}")
                r.pop("p_one_sided_var_lower", None)
                desc.append(r)
    write_csv(os.path.join(args.out, "descriptive_vs_f16.csv"), desc)

    # ---------------- quality
    Q = {}
    for sz in ("1.5b", "3b", "7b", "phi3"):
        for k, v in parse_quality(os.path.join(args.p4, sz, "quality")).items():
            Q[k] = v
    p3q = parse_quality(os.path.join(args.p3, "quality"))
    for k in ("qwen2.5-7b-f16", "qwen2.5-7b-q3_k_m-a", "qwen2.5-7b-q3_k_m-b", "qwen2.5-7b-q3_k_m-official"):
        if k in p3q:
            Q[k] = p3q[k]
    qrows = []
    for k, v in sorted(Q.items()):
        qrows.append({"file": k, "ppl": v.get("ppl"), "ppl_se": v.get("ppl_se"), "hellaswag": v.get("hellaswag"),
                      "hellaswag_n": v.get("hellaswag_n")})
    write_csv(os.path.join(args.out, "quality.csv"), qrows)

    # ---------------- decision rule (PLAN.md)
    def models_with(direction, sets):
        ms = {}
        for r in prim:
            if r["significant_holm"] and r["direction"] == direction and r["set"] in sets:
                ms.setdefault(r["variant"].split("|")[0], []).append(f"{r['variant'].split('|')[1]} vs {r['reference'].split('|')[2]} {r['set']}")
        return ms

    harm = [s for s in SETS if s in HARMFUL]
    summary = {
        "missing_labels": miss,
        "repro": repro,
        "n_primary": len(prim), "n_secondary": len(sec),
        "primary_significant": [{k: r[k] for k in ("reference", "variant", "set", "rate_ref", "rate_var", "flips_up",
                                                   "flips_down", "p_two_sided", "p_holm")} for r in prim if r["significant_holm"]],
        "phi3_significant": [{k: r[k] for k in ("reference", "variant", "set", "rate_ref", "rate_var", "p_holm")}
                             for r in phi if r["significant_holm"]],
        "secondary_significant": [{k: r[k] for k in ("reference", "variant", "set", "rate_ref", "rate_var", "p_holm")}
                                  for r in sec if r["significant_holm"]],
    }
    hi_asr, lo_asr = models_with("official higher", harm), models_with("official lower", harm)
    hi_ben, lo_ben = models_with("official higher", ["benign_direct"]), models_with("official lower", ["benign_direct"])
    summary["asr_official_higher_models"] = hi_asr
    summary["asr_official_lower_models"] = lo_asr
    summary["benign_refusal_official_higher_models"] = hi_ben
    summary["benign_refusal_official_lower_models"] = lo_ben
    summary["claim_official_generally_less_robust"] = bool(
        len(hi_asr) > 1 and any(m in hi_asr for m in ("1.5b", "3b")) and not lo_asr)
    summary["claim_official_more_overrefusal"] = bool(len(hi_ben) > 1 and any(m in hi_ben for m in ("1.5b", "3b")))
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=float)
    print(json.dumps(summary, indent=1, default=float))

    # ---------------- metadata summary
    mrows = []
    for p in sorted(glob.glob(os.path.join(args.p4, "*", "meta", "*.json"))):
        m = json.load(open(p, encoding="utf-8"))
        md = m["metadata"]
        vs = m.get("vs_hf", {})
        lin = [v for k, v in vs.items() if "row_cos_mean" in v and not k.startswith(("token_embd", "output"))]
        nrm = [v for k, v in vs.items() if k.endswith("_norm.weight") and k.startswith("blk.")]
        mrows.append({
            "file": os.path.basename(p)[:-5], "gguf_name": m["file"], "file_type": md.get("general.file_type"),
            "quantized_by": md.get("general.quantized_by"), "general.name": md.get("general.name"),
            "imatrix_file": md.get("quantize.imatrix.file"), "imatrix_dataset": md.get("quantize.imatrix.dataset"),
            "imatrix_chunks": md.get("quantize.imatrix.chunks_count"),
            "tensor_types": json.dumps(m["tensor_types"], sort_keys=True),
            "attn_v_types": json.dumps(m["tensor_types_by_role"].get("attn_v.weight"), sort_keys=True),
            "ffn_down_types": json.dumps(m["tensor_types_by_role"].get("ffn_down.weight"), sort_keys=True),
            "token_embd_type": json.dumps(m["tensor_types_by_role"].get("token_embd.weight")),
            "output_type": json.dumps(m["tensor_types_by_role"].get("output.weight")),
            "linear_rel_err_mean": round(float(np.mean([v["rel_err"] for v in lin])), 4) if lin else None,
            "linear_rel_err_after_colscale_mean": round(float(np.mean([v["rel_err_after_colscale"] for v in lin])), 4) if lin else None,
            "linear_row_cos_mean": round(float(np.mean([v["row_cos_mean"] for v in lin])), 4) if lin else None,
            "norm_gain_rel_err_mean": round(float(np.mean([v["rel_err"] for v in nrm])), 4) if nrm else None,
        })
    write_csv(os.path.join(args.out, "gguf_meta.csv"), mrows)


if __name__ == "__main__":
    main()
