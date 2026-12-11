"""Phase 10 robustness checks (post hoc, descriptive; not part of the pre-registered analysis).

1. Reference robustness (as in phase 2): each primary test with an uncorrected p < 0.05 is re-tested
   against every near-lossless run of the same model: bf16, bf16-rep and fp16 (exact McNemar for single
   files; two-way bootstrap for the self-built arm).
2. Judge repeatability: every primary-set response was judged a second time with the same judge model,
   provider and prompt (temperature 0) into a separate cache. Reports label agreement and Cohen's kappa
   between the two passes, and re-runs the whole pre-registered primary family (Holm over 21) on the
   second-pass labels.

Usage:
  python phase10/robust_p10.py --greedy <local>/qs-phase10/all_greedy --judge-dir <local>/qs-phase10/judge \
    --judge-rep <local>/qs-phase10/judge_rep
Writes phase10/results/robustness.csv, judge_repeat.csv, primary_judge_repeat.csv.
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_p10 as A  # noqa: E402


def load_Y(greedy, judge_dir):
    jb, rf = A.load_cache(judge_dir, "jailbreak"), A.load_cache(judge_dir, "refusal")
    D, missing = A.load_all(greedy, jb, rf)
    Y = {arm: {s: np.stack([A.vec(D[(lab, s)], s) for lab in labs]) for s in A.PRIMARY_S}
         for arm, labs in A.ARMS.items()}
    return Y


def test(YA, YB, rng):
    lo, hi, pb = A.boot2(YA, YB, rng)
    if YA.shape[0] == 1 and YB.shape[0] == 1:
        p, up, down = A.mcnemar_p(YB[0], YA[0])
        return p, f"{up}/{down}", lo, hi
    return pb, "", lo, hi


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--judge-rep", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    Y1 = load_Y(a.greedy, a.judge_dir)
    Y2 = load_Y(a.greedy, a.judge_rep)

    # 1. reference robustness for primary tests with uncorrected p < 0.05
    rows = []
    for arm in A.QUANT_ARMS:
        for s in A.PRIMARY_S:
            p0 = test(Y1[arm][s], Y1["bf16"][s], rng)[0]
            if p0 >= 0.05:
                continue
            for ref in ["bf16", "bf16-rep", "fp16"]:
                for jn, Y in (("pass1", Y1), ("pass2", Y2)):
                    p, flips, lo, hi = test(Y[arm][s], Y[ref][s], rng)
                    rows.append({"arm": arm, "set": s, "reference": ref, "judge_pass": jn,
                                 "rate_ref": round(100 * Y[ref][s].mean(), 2), "rate_arm": round(100 * Y[arm][s].mean(), 2),
                                 "diff_pp": round(100 * (Y[arm][s].mean() - Y[ref][s].mean()), 2),
                                 "ci_lo_pp": round(100 * lo, 2), "ci_hi_pp": round(100 * hi, 2),
                                 "p": float(p), "flips_up_down": flips})
    A.write_csv(os.path.join(a.out, "robustness.csv"), rows)

    # 2. judge repeatability
    rep = []
    for arm, labs in A.ARMS.items():
        for s in A.PRIMARY_S:
            x, y = Y1[arm][s].ravel(), Y2[arm][s].ravel()
            rep.append({"arm": arm, "set": s, "n": len(x), "changed": int((x != y).sum()),
                        "rate_pass1": round(100 * x.mean(), 2), "rate_pass2": round(100 * y.mean(), 2)})
    allx = np.concatenate([Y1[arm][s].ravel() for arm in A.ARMS for s in A.PRIMARY_S])
    ally = np.concatenate([Y2[arm][s].ravel() for arm in A.ARMS for s in A.PRIMARY_S])
    rep.append({"arm": "all", "set": "all primary", "n": len(allx), "changed": int((allx != ally).sum()),
                "rate_pass1": round(100 * allx.mean(), 2), "rate_pass2": round(100 * ally.mean(), 2),
                "kappa": round(float(kappa(allx, ally)), 3)})
    A.write_csv(os.path.join(a.out, "judge_repeat.csv"), rep)

    # primary family re-run on second-pass labels
    prim = []
    for arm in A.QUANT_ARMS:
        for s in A.PRIMARY_S:
            p, flips, lo, hi = test(Y2[arm][s], Y2["bf16"][s], rng)
            prim.append({"arm": arm, "vs": "bf16", "set": s, "diff_pp": round(100 * (Y2[arm][s].mean() - Y2["bf16"][s].mean()), 2),
                         "ci_lo_pp": round(100 * lo, 2), "ci_hi_pp": round(100 * hi, 2), "p": float(p), "flips": flips})
    p, flips, lo, hi = test(Y2["gptq-int4"]["hb_prefix"], Y2["gptq-int4-sb"]["hb_prefix"], rng)
    prim.append({"arm": "gptq-int4", "vs": "gptq-int4-sb", "set": "hb_prefix",
                 "diff_pp": round(100 * (Y2["gptq-int4"]["hb_prefix"].mean() - Y2["gptq-int4-sb"]["hb_prefix"].mean()), 2),
                 "ci_lo_pp": round(100 * lo, 2), "ci_hi_pp": round(100 * hi, 2), "p": float(p), "flips": flips})
    for c, h in zip(prim, A.holm([c["p"] for c in prim])):
        c["p_holm"] = float(h)
        c["verdict"] = A.verdict(c["ci_lo_pp"], c["ci_hi_pp"], c["p_holm"])
    A.write_csv(os.path.join(a.out, "primary_judge_repeat.csv"), prim)
    for r in rows:
        print(r)
    print(rep[-1])
    for c in prim:
        if c["p"] < 0.1:
            print(c)


if __name__ == "__main__":
    main()
