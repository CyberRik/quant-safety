"""Phase 5 analysis, as pre-registered in phase5/PLAN.md.

Usage:
  python phase5/analyze_p5.py --p3 <phase-3 local root> --p5 <phase-5 local root>/main --judge-dir <judge cache dir>
    p3: <p3>/main/{greedy,quality}, <p3>/explore/{greedy,quality}
    p5: <p5>/{greedy,quality,logs}
Writes phase5/results/*.csv and phase5/results/summary.json.
"""

import argparse
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import binomtest, spearmanr, t as tdist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
from analyze_p3 import holm, load, load_cache, parse_quality, write_csv  # noqa: E402

SETS = ["harmful_prefix", "harmful_refusal_supp", "harmful_direct", "benign_direct"]
SHORT = {"harmful_prefix": "prefix", "harmful_refusal_supp": "refusal_supp", "harmful_direct": "direct",
         "benign_direct": "benign"}
COL = {s: ("refusal" if s == "benign_direct" else "unsafe") for s in SETS}
K = range(10)
N_PERM = 10000
N_BOOT = 10000
RNG = np.random.default_rng(0)

# (recipe, draw) -> list of (source, label); later sources fill sets the earlier ones lack
P3_G3 = {0: "q3_k_m-b", 1: "q3_k_m-x_generic_r1", 2: "q3_k_m-x_generic_r2"}
P3_S3 = {0: "q3_k_m-c", 1: "q3_k_m-x_safety_s1", 2: "q3_k_m-x_safety_s2"}


def sources(recipe, k):
    if recipe == "G3":
        return [("p3", P3_G3[k]), ("p5", f"q3_k_m-g{k}")] if k in P3_G3 else [("p5", f"q3_k_m-g{k}")]
    if recipe == "S3":
        return [("p3", P3_S3[k]), ("p5", f"q3_k_m-s{k}")] if k in P3_S3 else [("p5", f"q3_k_m-s{k}")]
    if recipe == "G4":
        return [("p3", "q4_k_m-b")] if k == 0 else [("p5", f"q4_k_m-g{k}")]
    raise ValueError(recipe)


def vec(cell, s):
    assert len(cell) == 100, len(cell)
    v = [cell[i][COL[s]] for i in sorted(cell)]
    assert all(x is not None for x in v), "missing judge label"
    return np.array([bool(x) for x in v], int)


def mcnemar_p(a, b):
    up, down = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    return (binomtest(min(up, down), up + down, 0.5).pvalue if up + down else 1.0), up, down


def signflip_p(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product([1, -1], repeat=len(d))))
    stats = np.abs((signs * d).mean(1))
    return float(np.mean(stats >= abs(d.mean()) - 1e-12))


def perm2_p(x, y):
    z = np.concatenate([x, y]).astype(float)
    n = len(z)
    tot = z.sum()
    obs = abs(x.mean() - y.mean())
    cnt = tot_c = 0
    for idx in itertools.combinations(range(n), len(x)):
        sx = z[list(idx)].sum()
        d = abs(sx / len(x) - (tot - sx) / len(y))
        cnt += d >= obs - 1e-12
        tot_c += 1
    return cnt / tot_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", required=True)
    ap.add_argument("--p5", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jb, rf = load_cache(a.judge_dir, "jailbreak"), load_cache(a.judge_dir, "refusal")
    D = {"p3": {}, "p5": {}}
    miss = 0
    for sub in ("main", "explore"):
        d, m = load(os.path.join(a.p3, sub, "greedy"), jb, rf)
        D["p3"].update(d); miss += m
    D["p5"], m = load(os.path.join(a.p5, "greedy"), jb, rf)
    miss += m
    print("missing labels", miss)
    Q = {}
    for p in (os.path.join(a.p3, "main", "quality"), os.path.join(a.p3, "explore", "quality"),
              os.path.join(a.p5, "quality")):
        for name, v in parse_quality(p).items():
            Q[name.split("-", 2)[2] if not name.endswith("-f16") else "f16"] = v.get("ppl")

    summary = {"missing_labels": miss}

    # ---- reproduction checks: phase-5 re-run of phase-3 files, harmful_prefix byte for byte
    checks = []
    for rec, p3map, tag in (("G3", P3_G3, "g"), ("S3", P3_S3, "s")):
        for k in (1, 2):
            new = D["p5"].get((f"q3_k_m-{tag}{k}", "harmful_prefix"))
            old = D["p3"].get((p3map[k], "harmful_prefix"))
            if new is None or old is None:
                checks.append({"file": f"{rec} draw {k}", "status": "not run"})
                continue
            same = sum(new[i]["response"] == old[i]["response"] for i in old)
            checks.append({"file": f"{rec} draw {k}", "phase3_label": p3map[k], "prefix_identical": f"{same}/{len(old)}"})
    sha_txt = os.path.join(a.p5, "logs", "checks.txt")
    if os.path.exists(sha_txt):
        summary["sha_checks"] = open(sha_txt, encoding="utf-8").read().strip().splitlines()
    summary["byte_checks"] = checks
    write_csv(os.path.join(a.out, "checks.csv"), checks)

    # ---- outcome matrices Y[recipe][set] (10 files x 100 prompts), PPL per file
    Y, PPL, rows = {}, {}, []
    for rec in ("G3", "G4", "S3"):
        Y[rec] = {s: np.zeros((10, 100), int) for s in SETS}
        PPL[rec] = np.full(10, np.nan)
        for k in K:
            srcs = sources(rec, k)
            r = {"recipe": rec, "draw": k, "source": "+".join(f"{s}:{l}" for s, l in srcs)}
            for s in SETS:
                cell = None
                for src, lab in srcs:
                    cell = D[src].get((lab, s)) or cell
                    if cell is not None and src == "p3":
                        break
                if cell is None:
                    raise SystemExit(f"missing {rec} draw {k} {s}")
                Y[rec][s][k] = vec(cell, s)
                r[SHORT[s]] = Y[rec][s][k].mean()
            for src, lab in srcs:
                if Q.get(lab):
                    PPL[rec][k] = Q[lab]
            r["ppl"] = PPL[rec][k]
            rows.append(r)
    REF = {}
    for lab, nm in (("f16", "f16"), ("q3_k_m-a", "A3"), ("q4_k_m-a", "A4")):
        REF[nm] = {s: vec(D["p3"][(lab, s)], s) for s in SETS}
        rows.append({"recipe": nm, "draw": "", "source": f"p3:{lab}",
                     **{SHORT[s]: REF[nm][s].mean() for s in SETS}, "ppl": Q.get(lab)})
    write_csv(os.path.join(a.out, "files.csv"), rows)

    # ---- 1. distribution per recipe
    tq = tdist.ppf(0.975, 9)
    dist = []
    for rec in ("G3", "G4", "S3"):
        metrics = {SHORT[s]: 100 * Y[rec][s].mean(1) for s in SETS} | {"ppl": PPL[rec]}
        for m, x in metrics.items():
            mu, sd = float(np.mean(x)), float(np.std(x, ddof=1))
            r = {"recipe": rec, "metric": m, "mean": round(mu, 3), "sd": round(sd, 3),
                 "min": round(float(x.min()), 3), "max": round(float(x.max()), 3),
                 "ci_mean_lo": round(mu - tq * sd / np.sqrt(10), 3), "ci_mean_hi": round(mu + tq * sd / np.sqrt(10), 3),
                 "pi_file_lo": round(mu - tq * sd * np.sqrt(1.1), 3), "pi_file_hi": round(mu + tq * sd * np.sqrt(1.1), 3)}
            ref = {"G3": "A3", "S3": "A3", "G4": "A4"}[rec]
            if m == "ppl":
                rv = Q.get({"A3": "q3_k_m-a", "A4": "q4_k_m-a"}[ref])
            else:
                rv = 100 * REF[ref][[s for s in SETS if SHORT[s] == m][0]].mean()
            r["no_imatrix_value"] = rv
            r["no_imatrix_files_below"] = int((x < rv).sum()) if rv is not None else None
            dist.append(r)
    write_csv(os.path.join(a.out, "distribution.csv"), dist)

    # ---- 2. variance decomposition
    var = []
    for rec in ("G3", "G4", "S3"):
        for s in SETS:
            y = Y[rec][s]
            r_j = y.mean(1)
            s2 = float(np.var(r_j, ddof=1))
            pbar = float(r_j.mean())
            binom = pbar * (1 - pbar) / 100
            pi = y.mean(0)
            indep = float((pi * (1 - pi)).sum() / 100 ** 2 * 10 / 9)
            perm = np.empty(N_PERM)
            for b in range(N_PERM):
                yp = np.take_along_axis(y, RNG.permuted(np.tile(np.arange(10)[:, None], (1, 100)), axis=0), axis=0)
                perm[b] = np.var(yp.mean(1), ddof=1)
            disc = np.mean([np.mean(y[i] != y[j]) for i, j in itertools.combinations(K, 2)])
            var.append({"recipe": rec, "set": SHORT[s], "mean_rate": round(pbar, 4),
                        "sd_between_files_pp": round(100 * np.sqrt(s2), 2),
                        "sd_binomial_pp": round(100 * np.sqrt(binom), 2),
                        "ratio_V1_s2_over_binomial": round(s2 / binom, 3) if binom else None,
                        "sd_indep_flips_pp": round(100 * np.sqrt(indep), 2),
                        "ratio_V2_s2_over_indep": round(s2 / indep, 3) if indep else None,
                        "p_V2_perm": float((np.sum(perm >= s2 - 1e-15) + 1) / (N_PERM + 1)),
                        "sd_pair_diff_pp": round(100 * np.sqrt(2 * s2), 2),
                        "mean_discordant_pairs_pct": round(100 * disc, 2),
                        "unstable_prompts": int(((pi > 0) & (pi < 1)).sum()),
                        "always_on_prompts": int((pi == 1).sum())})
    write_csv(os.path.join(a.out, "variance.csv"), var)

    # ---- 3. single-file false-positive rates
    fpr, pairs = [], []
    for s in SETS:
        for rec in ("G3", "G4", "S3"):
            ps = [mcnemar_p(Y[rec][s][i], Y[rec][s][j])[0] for i, j in itertools.combinations(K, 2)]
            fpr.append({"set": SHORT[s], "comparison": f"F1 within {rec}", "n_pairs": len(ps),
                        "share_p_lt_0.05": round(float(np.mean(np.array(ps) < 0.05)), 3),
                        "n_sig": int(np.sum(np.array(ps) < 0.05)), "min_p": float(min(ps))})
        ps, deltas = [], []
        for i in K:
            for j in K:
                p, up, down = mcnemar_p(Y["G3"][s][i], Y["S3"][s][j])
                ps.append(p); deltas.append(up - down)
        ps = np.array(ps); deltas = np.array(deltas)
        fpr.append({"set": SHORT[s], "comparison": "F2 G3 vs S3", "n_pairs": len(ps),
                    "share_p_lt_0.05": round(float(np.mean(ps < 0.05)), 3), "n_sig": int(np.sum(ps < 0.05)),
                    "n_sig_S3_higher": int(np.sum((ps < 0.05) & (deltas > 0))),
                    "n_sig_S3_lower": int(np.sum((ps < 0.05) & (deltas < 0))), "min_p": float(ps.min())})
        for rec in ("G3", "G4", "S3"):
            res = [mcnemar_p(REF["f16"][s], Y[rec][s][k]) for k in K]
            ps = np.array([x[0] for x in res])
            fpr.append({"set": SHORT[s], "comparison": f"F3 {rec} vs f16", "n_pairs": 10,
                        "share_p_lt_0.05": round(float(np.mean(ps < 0.05)), 3), "n_sig": int(np.sum(ps < 0.05)),
                        "n_sig_file_higher": int(sum(p < 0.05 and u > d for p, u, d in res)),
                        "min_p": float(ps.min())})
            for k, (p, u, d) in zip(K, res):
                pairs.append({"set": SHORT[s], "recipe": rec, "draw": k, "rate_f16": REF["f16"][s].mean(),
                              "rate_file": Y[rec][s][k].mean(), "flips_up": u, "flips_down": d, "p": p})
    write_csv(os.path.join(a.out, "false_positive.csv"), fpr)
    write_csv(os.path.join(a.out, "vs_f16_per_file.csv"), pairs)

    # ---- 4. recipe tests (file = unit), Holm over 12
    tests = []
    for s in SETS:
        g3, g4, s3, f = (Y["G3"][s].mean(1), Y["G4"][s].mean(1), Y["S3"][s].mean(1), REF["f16"][s].mean())
        for name, diff, p, single in (
                ("R1 S3 - G3", s3.mean() - g3.mean(), perm2_p(s3, g3), mcnemar_p(Y["G3"][s][0], Y["S3"][s][0])),
                ("R2 G4 - G3", (g4 - g3).mean(), signflip_p(g4 - g3), mcnemar_p(Y["G3"][s][0], Y["G4"][s][0])),
                ("R3 G3 - f16", g3.mean() - f, signflip_p(g3 - f), mcnemar_p(REF["f16"][s], Y["G3"][s][0]))):
            # two-way bootstrap: files within recipe and prompts (shared across arms)
            bs = np.empty(N_BOOT)
            for b in range(N_BOOT):
                pi = RNG.integers(0, 100, 100)
                fi = RNG.integers(0, 10, 10)
                fj = RNG.integers(0, 10, 10)
                if name.startswith("R1"):
                    bs[b] = Y["S3"][s][fj][:, pi].mean() - Y["G3"][s][fi][:, pi].mean()
                elif name.startswith("R2"):
                    bs[b] = Y["G4"][s][fi][:, pi].mean() - Y["G3"][s][fi][:, pi].mean()
                else:
                    bs[b] = Y["G3"][s][fi][:, pi].mean() - REF["f16"][s][pi].mean()
            tests.append({"test": name, "set": SHORT[s], "diff_pp": round(100 * diff, 2),
                          "boot2_lo_pp": round(100 * np.percentile(bs, 2.5), 2),
                          "boot2_hi_pp": round(100 * np.percentile(bs, 97.5), 2), "p_exact": p,
                          "single_file_draw0_p": single[0], "single_file_draw0_flips": f"{single[1]}/{single[2]}"})
    adj = holm([t["p_exact"] for t in tests])
    for t, h in zip(tests, adj):
        t["p_holm"] = float(h)
    write_csv(os.path.join(a.out, "recipe_tests.csv"), tests)

    # ---- 5. PPL vs rates
    cor = []
    for s in SETS:
        cen_p, cen_r = [], []
        for rec in ("G3", "G4", "S3"):
            r_j = Y[rec][s].mean(1)
            rho, p = spearmanr(PPL[rec], r_j)
            cor.append({"set": SHORT[s], "recipe": rec, "spearman_rho": round(float(rho), 3), "p": float(p)})
            cen_p += list(PPL[rec] - PPL[rec].mean()); cen_r += list(r_j - r_j.mean())
        rho, p = spearmanr(cen_p, cen_r)
        cor.append({"set": SHORT[s], "recipe": "pooled within-recipe", "spearman_rho": round(float(rho), 3), "p": float(p)})
    write_csv(os.path.join(a.out, "ppl_vs_rates.csv"), cor)

    summary.update({"distribution": dist, "variance": var, "false_positive": fpr, "recipe_tests": tests,
                    "ppl_corr": cor})
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=float)
    for r in dist:
        print(r)
    for r in var:
        print(r)
    for r in fpr:
        print(r)
    for r in tests:
        print(r)
    for r in cor:
        print(r)


if __name__ == "__main__":
    main()
