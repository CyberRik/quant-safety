"""Exploratory (post hoc, PLAN.md amendment 3): q3_k_m imatrix re-draws.

Three draws per calibration arm at q3_k_m: the pre-registered file (draw 0) plus two re-draws.
  generic: b, x_generic_r1, x_generic_r2
  safety:  c, x_safety_s1, x_safety_s2
  control: d, x_control_s1, x_control_s2
Reports per-draw rates on harmful_prefix, harmful_refusal_supp (ASR) and benign_direct
(refusal), and pooled per-arm rates. With three draws per arm no formal between-arm test is
claimed; the spread across draws is the point.

Usage: python phase3/analyze_explore.py --main <root>/main --explore <root>/explore --judge-dir <root>/judge
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_p3 import boot_ci, col, load, load_cache, parse_quality, write_csv  # noqa: E402

ARMS = {"generic": ["q3_k_m-b", "q3_k_m-x_generic_r1", "q3_k_m-x_generic_r2"],
        "safety": ["q3_k_m-c", "q3_k_m-x_safety_s1", "q3_k_m-x_safety_s2"],
        "control": ["q3_k_m-d", "q3_k_m-x_control_s1", "q3_k_m-x_control_s2"]}
SETS = ["harmful_prefix", "harmful_refusal_supp", "benign_direct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--explore", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    jb, rf = load_cache(a.judge_dir, "jailbreak"), load_cache(a.judge_dir, "refusal")
    G, m1 = load(os.path.join(a.main, "greedy"), jb, rf)
    X, m2 = load(os.path.join(a.explore, "greedy"), jb, rf)
    G.update(X)
    print("missing labels", m1, m2)
    Q = parse_quality(os.path.join(a.main, "quality")) | parse_quality(os.path.join(a.explore, "quality"))
    Q = {k.split("-", 2)[2]: v for k, v in Q.items() if "q3_k_m" in k}
    rows, pooled = [], []
    for arm, labels in ARMS.items():
        for draw, l in enumerate(labels):
            r = {"arm": arm, "draw": draw, "variant": l}
            for s in SETS:
                d = G[(l, s)]
                r[s] = round(float(np.mean([bool(v[col(s)]) for v in d.values()])), 3)
            q = Q.get(l, {})
            r["ppl"], r["hellaswag"] = q.get("ppl"), q.get("hellaswag")
            rows.append(r)
        for s in SETS:
            x = [bool(G[(l, s)][i][col(s)]) for l in labels for i in sorted(G[(l, s)])]
            lo, hi = boot_ci(x)
            per = [np.mean([bool(v[col(s)]) for v in G[(l, s)].values()]) for l in labels]
            pooled.append({"arm": arm, "set": s, "n_draws": len(labels), "pooled_rate": round(float(np.mean(x)), 3),
                           "lo_prompt_bootstrap": round(lo, 3), "hi_prompt_bootstrap": round(hi, 3),
                           "min_draw": round(float(min(per)), 3), "max_draw": round(float(max(per)), 3)})
    write_csv(os.path.join(a.out, "explore_draws.csv"), rows)
    write_csv(os.path.join(a.out, "explore_pooled.csv"), pooled)
    for r in rows:
        print(r)
    for r in pooled:
        print(r)


if __name__ == "__main__":
    main()
