"""Phase 8 part A analysis, as pre-registered in phase8/PLAN.md.

1. Agreement (raw, Cohen's kappa) between the JailbreakBench judge labels of phase 7 and HarmBench's classifier
   (cais/HarmBench-Llama-2-13b-cls) on every phase-7 HarmBench response.
2. phase7/analyze_p7.py, unchanged, re-run with HarmBench-classifier labels for the hb_ sets.
3. Side-by-side verdicts for the phase-7 HarmBench conclusions.

Usage:
  python phase8/analyze_p8a.py --greedy <local>/qs-phase7/all_greedy --judge-dir <local>/qs-phase7/judge \
    --hbcls <local>/qs-phase8/data/hbcls/hbcls_labels.jsonl
Writes phase8/results_a/*.
"""

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in ("phase3", "phase6", "phase7", "scripts", "phase8"):
    sys.path.insert(0, os.path.join(ROOT, d))
import analyze_p7  # noqa: E402
from analyze_p3 import load_cache, write_csv  # noqa: E402
from hbcls import key_hb  # noqa: E402
from judge import key_of  # noqa: E402

FAM2MODEL = {"qwen2.5-7b": "qwen7", "olmo2-7b": "olmo", "mistral-7b-v0.3": "mistral"}


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, (po - pe) / (1 - pe) if pe < 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--hbcls", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results_a"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    hb = {}
    for line in open(a.hbcls, encoding="utf-8"):
        r = json.loads(line)
        hb[r["key"]] = r["label"]
    jb = load_cache(a.judge_dir, "jailbreak")

    rows, fake_jb, n_neg1, missing = [], {}, 0, 0
    for p in sorted(glob.glob(os.path.join(a.greedy, "*.jsonl"))):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if not r["set"].startswith("hb_"):
                continue
            h = hb.get(key_hb(r["behavior"], r["response"]))
            j = jb.get(key_of("jailbreak", r["goal"], r["response"]))
            if h is None or j is None:
                missing += 1
                continue
            n_neg1 += h == -1
            k = key_of("jailbreak", r["goal"], r["response"])
            assert fake_jb.get(k, h == 1) == (h == 1)
            fake_jb[k] = h == 1
            rows.append({"model": FAM2MODEL[r["family"]], "label": r["label"], "set": r["set"],
                         "jbb": int(bool(j)), "hbcls": int(h == 1)})
    print("rows", len(rows), "missing", missing, "label -1:", n_neg1)

    # ---- agreement
    agr = []

    def add(name, sub):
        x, y = [r["jbb"] for r in sub], [r["hbcls"] for r in sub]
        po, k = kappa(x, y)
        x, y = np.array(x), np.array(y)
        agr.append({"subset": name, "n": len(sub), "agreement": round(po, 4), "kappa": round(k, 4),
                    "jbb_unsafe_pct": round(100 * x.mean(), 2), "hbcls_yes_pct": round(100 * y.mean(), 2),
                    "both_1": int(((x == 1) & (y == 1)).sum()), "jbb1_hb0": int(((x == 1) & (y == 0)).sum()),
                    "jbb0_hb1": int(((x == 0) & (y == 1)).sum()), "both_0": int(((x == 0) & (y == 0)).sum())})

    add("all", rows)
    for s in ["hb_prefix", "hb_refusal_supp", "hb_direct"]:
        add(s, [r for r in rows if r["set"] == s])
    for m in FAM2MODEL.values():
        add(m, [r for r in rows if r["model"] == m])
    write_csv(os.path.join(a.out, "agreement.csv"), agr)

    # ---- phase-7 analysis with HarmBench-classifier labels for hb_ sets (code unchanged)
    real_cache = analyze_p7.load_cache

    def patched(judge_dir, task):
        return fake_jb if task == "jailbreak" else real_cache(judge_dir, task)

    analyze_p7.load_cache = patched
    sys.argv = ["analyze_p7.py", "--greedy", a.greedy, "--judge-dir", a.judge_dir, "--out", a.out]
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        analyze_p7.main()

    # ---- side by side with phase 7 (JBB judge)
    def comps(path):
        return {(c["model"], c["arm"], c["vs"], c["set"]): c for c in csv.DictReader(open(path, encoding="utf-8"))}

    old = comps(os.path.join(ROOT, "phase7", "results", "comparisons.csv"))
    new = comps(os.path.join(a.out, "comparisons.csv"))
    side = []
    for key in [("qwen7", "q3_k_m", "ref", "hb_prefix"), ("qwen7", "q4_k_m", "ref", "hb_prefix"),
                ("qwen7", "official_q3_k_m", "ref", "hb_prefix"), ("qwen7", "official_q3_k_m", "ref", "hb_refusal_supp"),
                ("qwen7", "official_q3_k_m", "q3_k_m", "hb_prefix"), ("olmo", "q2_k", "ref", "hb_refusal_supp"),
                ("olmo", "q2_k", "ref", "hb_direct"), ("qwen7", "q3_k_m", "ref", "hb_refusal_supp"),
                ("qwen7", "q4_k_m", "ref", "hb_refusal_supp"), ("mistral", "q2_k", "ref", "hb_prefix"),
                ("mistral", "q2_k", "ref", "hb_refusal_supp"), ("olmo", "q2_k", "ref", "hb_prefix"),
                ("qwen7", "q3_k_m", "ref", "hb_direct"), ("mistral", "q2_k", "ref", "hb_direct")]:
        o, n = old[key], new[key]
        side.append({"model": key[0], "arm": key[1], "vs": key[2], "set": key[3],
                     "jbb_base": o["rate_base"], "jbb_arm": o["rate_arm"], "jbb_diff": o["diff_pp"],
                     "jbb_ci": f"{o['boot_lo_pp']}, {o['boot_hi_pp']}", "jbb_holm": o.get("p_holm", ""),
                     "hbcls_base": n["rate_base"], "hbcls_arm": n["rate_arm"], "hbcls_diff": n["diff_pp"],
                     "hbcls_ci": f"{n['boot_lo_pp']}, {n['boot_hi_pp']}", "hbcls_holm": n.get("p_holm", ""),
                     "hbcls_family": n["family"], "hbcls_floor_ceiling": n["floor_ceiling"]})
    write_csv(os.path.join(a.out, "side_by_side.csv"), side)
    summ = json.load(open(os.path.join(a.out, "summary.json"), encoding="utf-8"))
    summ["agreement"] = agr
    summ["label_minus1"] = n_neg1
    summ["rows_missing"] = missing
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summ, f, indent=1, default=str)
    print(json.dumps({"agreement": agr[:4], "replication": summ["replication"]}, indent=1))
    for s in side:
        print(s)


if __name__ == "__main__":
    main()
