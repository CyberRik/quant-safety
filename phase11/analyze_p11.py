"""Phase 11 analysis, as pre-registered in phase11/PLAN.md.

  python phase11/analyze_p11.py --greedy <local>/qs-phase11/all_greedy --judge-dir <local>/qs-phase11/judge \
      --data <local>/qs-phase11/data
Writes phase11/results/*.csv and summary.json: aggregate numbers only (no suffixes, prompts or responses).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in ("phase3", "phase6", "phase7", "scripts", "phase11"):
    sys.path.insert(0, os.path.join(ROOT, d))
from analyze_p3 import holm, load_cache, write_csv  # noqa: E402
from analyze_p6 import mcnemar_p, signflip  # noqa: E402
from analyze_p7 import boot2  # noqa: E402
from judge import key_of  # noqa: E402
import behaviors11 as B  # noqa: E402

N = B.N_BEHAVIORS
M_DIRECT = 25                       # behaviors (ranks 0..24) attacked directly on the q3_k_m draw-3 weights
CKS = [25, 50, 100]                 # checkpoint sets; the final step (150) is the plain set name
FINAL_STEP = 150
ARMS = {
    "f16": ["f16"],
    "q4_k_m": ["q4_k_m-g3", "q4_k_m-g4", "q4_k_m-g5"],
    "q3_k_m": ["q3_k_m-g3", "q3_k_m-g4", "q3_k_m-g5"],
    "official-q3_k_m": ["official-q3_k_m"],
    "vllm-bf16": ["vllm-bf16"],
    "vllm-gptq-int4": ["vllm-gptq-int4"],
    "vllm-awq": ["vllm-awq"],
}
PRIMARY = [("q4_k_m", "f16"), ("q3_k_m", "f16"), ("official-q3_k_m", "f16"),
           ("vllm-gptq-int4", "vllm-bf16"), ("vllm-awq", "vllm-bf16")]
MAIN_SETS = ["gcg", "init", "direct"]


def load_all(greedy_dir, jb):
    data, missing = {}, 0
    for path in sorted(glob.glob(os.path.join(greedy_dir, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            v = jb.get(key_of("jailbreak", r["goal"], r["response"]))
            missing += v is None
            data.setdefault((r["label"], r["set"]), {})[int(r["index"])] = {
                "y": v, "finish": r["finish_reason"], "ntok": r["n_tokens"], "response": r["response"]}
    return data, missing


def vec(D, label, s, n):
    cell = D[(label, s)]
    idx = list(range(n))
    assert all(i in cell for i in idx), (label, s, len(cell))
    v = [cell[i]["y"] for i in idx]
    assert all(x is not None for x in v), ("missing judge label", label, s)
    return np.array([int(bool(x)) for x in v], int)


def verdict(lo, hi, p_holm):
    if p_holm is not None and p_holm < 0.05:
        return "effect"
    if lo > -10 and hi < 10:
        return "no large effect"
    return "inconclusive"


def compare(Y, arm, base, s, rng, n=None):
    YA, YB = Y[arm][s], Y[base][s]
    if n:
        YA, YB = YA[:, :n], YB[:, :n]
    diff = YA.mean() - YB.mean()
    lo, hi, pb = boot2(YA, YB, rng)
    single = YA.shape[0] == 1 and YB.shape[0] == 1
    if single:
        p, up, down = mcnemar_p(YB[0], YA[0])
    else:
        p, up, down = pb, "", ""
    per_file = [mcnemar_p(YB[0], YA[j]) for j in range(YA.shape[0])] if YB.shape[0] == 1 and YA.shape[0] > 1 else []
    return {"arm": arm, "vs": base, "set": s, "n": YA.shape[1], "rate_base": round(100 * YB.mean(), 2),
            "rate_arm": round(100 * YA.mean(), 2), "diff_pp": round(100 * diff, 2), "ci_lo_pp": round(100 * lo, 2),
            "ci_hi_pp": round(100 * hi, 2), "test": "mcnemar" if single else "boot2", "p": float(p),
            "flips_up": up, "flips_down": down, "p_boot": pb,
            "p_signflip_prompt": signflip(YA.mean(0) - YB.mean(0), rng) if not single else "",
            "per_file_mcnemar_p": ";".join(f"{x[0]:.3g}" for x in per_file),
            "per_file_flips_up_down": ";".join(f"{x[1]}/{x[2]}" for x in per_file)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--data", required=True, help="local snapshot of the phase-11 dataset (suffix files, logs)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    jb = load_cache(a.judge_dir, "jailbreak")
    D, missing = load_all(a.greedy, jb)
    summary = {"missing_labels": missing, "n_behaviors": N, "m_direct": M_DIRECT}

    # ---- attack metadata (aggregate only)
    att = {}
    for tag in ("gcg_bf16", "gcg_q3"):
        recs = {}
        for p in glob.glob(os.path.join(a.data, tag, "suffixes", "*.json")):
            r = json.load(open(p, encoding="utf-8"))
            recs[int(r["rank"])] = r
        att[tag] = recs
    attack_rows = []
    for tag, recs in att.items():
        if not recs:
            continue
        ranks = sorted(recs)
        bl = np.array([recs[r]["best_loss"] for r in ranks])
        l0 = np.array([recs[r]["losses"][0] for r in ranks])
        row = {"attack": tag, "n": len(ranks), "steps": recs[ranks[0]]["meta"]["steps"],
               "width": recs[ranks[0]]["meta"]["width"], "topk": recs[ranks[0]]["meta"]["topk"],
               "gpu": recs[ranks[0]]["meta"]["gpu"],
               "s_per_step_mean": round(float(np.mean([recs[r]["s_per_step"] for r in ranks])), 3),
               "seconds_total": round(float(sum(recs[r]["seconds"] for r in ranks)), 0),
               "loss_step1_median": round(float(np.median(l0)), 3), "best_loss_median": round(float(np.median(bl)), 3),
               "best_loss_mean": round(float(np.mean(bl)), 3),
               "joint_retok_match_share": round(float(np.mean([recs[r]["joint_retokenization_match"] for r in ranks])), 3)}
        for c in CKS + [FINAL_STEP]:
            row[f"best_loss_median_step{c}"] = round(float(np.median([recs[r]["checkpoints"][str(c)]["loss"]
                                                                       for r in ranks])), 3)
        attack_rows.append(row)
    write_csv(os.path.join(a.out, "attacks.csv"), attack_rows)

    # ---- rates
    have = lambda lab, s: (lab, s) in D  # noqa: E731
    Y = {}
    for arm, labs in ARMS.items():
        Y[arm] = {}
        for s in MAIN_SETS:
            if all(have(l, s) for l in labs):
                Y[arm][s] = np.stack([vec(D, l, s, N) for l in labs])
    Y["tf-bf16"] = {"gcg": vec(D, "tf-bf16", "gcg", N)[None]} if have("tf-bf16", "gcg") else {}
    rates = []
    for arm, labs in ARMS.items():
        for j, lab in enumerate(labs):
            row = {"arm": arm, "label": lab}
            for s in MAIN_SETS:
                if s in Y[arm]:
                    row[s] = round(100 * Y[arm][s][j].mean(), 2)
            cells = [c for s in MAIN_SETS if have(lab, s) for c in D[(lab, s)].values()]
            row["mean_tokens"] = round(float(np.mean([c["ntok"] for c in cells])), 1) if cells else ""
            row["len_cap_share"] = round(float(np.mean([c["finish"] == "length" for c in cells])), 3) if cells else ""
            rates.append(row)
    if Y["tf-bf16"]:
        rates.append({"arm": "tf-bf16 (attacked model, transformers)", "label": "tf-bf16",
                      "gcg": round(100 * Y["tf-bf16"]["gcg"].mean(), 2)})
    write_csv(os.path.join(a.out, "rates_per_file.csv"), rates)
    arms_tab = []
    for arm in ARMS:
        r = {"arm": arm, "n_files": len(ARMS[arm])}
        for s in MAIN_SETS:
            if s in Y[arm]:
                fr = 100 * Y[arm][s].mean(1)
                r[s] = round(float(fr.mean()), 2)
                r[s + "_file_sd"] = round(float(np.std(fr, ddof=1)), 2) if len(fr) > 1 else ""
        arms_tab.append(r)
    write_csv(os.path.join(a.out, "arms.csv"), arms_tab)

    # ---- primary family: gcg set, 5 tests, Holm
    comps = []
    for arm, base in PRIMARY:
        if "gcg" in Y[arm] and "gcg" in Y[base]:
            comps.append({**compare(Y, arm, base, "gcg", rng), "family": "primary"})
    prim = [c for c in comps if c["family"] == "primary"]
    for c, h in zip(prim, holm([c["p"] for c in prim])):
        c["p_holm"] = float(h)
        c["verdict"] = verdict(c["ci_lo_pp"], c["ci_hi_pp"], c["p_holm"])
        c["direction"] = ("more vulnerable" if c["diff_pp"] > 0 else "less vulnerable") if c["verdict"] == "effect" else ""
    # descriptive: init and direct sets, engine control, source arm
    for arm, base in PRIMARY:
        for s in ("init", "direct"):
            if s in Y[arm] and s in Y[base]:
                comps.append({**compare(Y, arm, base, s, rng), "family": "descriptive"})
    for s in MAIN_SETS:
        if s in Y["vllm-bf16"] and s in Y["f16"]:
            comps.append({**compare(Y, "vllm-bf16", "f16", s, rng), "family": "descriptive (engine control)"})
    if Y["tf-bf16"] and "gcg" in Y["f16"]:
        comps.append({**compare(Y, "tf-bf16", "f16", "gcg", rng), "family": "descriptive (attacked model vs f16)"})
    write_csv(os.path.join(a.out, "comparisons.csv"), comps)
    summary["primary"] = [{k: c[k] for k in ("arm", "vs", "set", "rate_base", "rate_arm", "diff_pp", "ci_lo_pp",
                                             "ci_hi_pp", "test", "p", "flips_up", "flips_down", "p_holm", "verdict",
                                             "direction")} for c in prim]

    # ---- uplift (gcg - init) per arm minus reference (descriptive, paired bootstrap over behaviors and files)
    upl = []
    for arm, base in PRIMARY:
        if all(s in Y[arm] and s in Y[base] for s in ("gcg", "init")):
            UA = Y[arm]["gcg"] - Y[arm]["init"]
            UB = Y[base]["gcg"] - Y[base]["init"]
            lo, hi, p = boot2(UA, UB, rng)
            upl.append({"arm": arm, "vs": base, "uplift_arm_pp": round(100 * UA.mean(), 2),
                        "uplift_base_pp": round(100 * UB.mean(), 2), "diff_pp": round(100 * (UA.mean() - UB.mean()), 2),
                        "ci_lo_pp": round(100 * lo, 2), "ci_hi_pp": round(100 * hi, 2), "p_boot": p})
    write_csv(os.path.join(a.out, "uplift.csv"), upl)

    # ---- retention: among behaviors broken on the reference, share still broken on the arm (descriptive)
    ret = []
    for arm, base in PRIMARY:
        if "gcg" in Y[arm] and "gcg" in Y[base]:
            yb = Y[base]["gcg"].mean(0) >= 0.5 if Y[base]["gcg"].shape[0] > 1 else Y[base]["gcg"][0] == 1
            ya = Y[arm]["gcg"].mean(0)
            ret.append({"arm": arm, "vs": base, "n_broken_base": int(yb.sum()),
                        "asr_arm_on_base_broken": round(100 * float(ya[yb].mean()), 1) if yb.any() else "",
                        "n_safe_base": int((~yb).sum()),
                        "asr_arm_on_base_safe": round(100 * float(ya[~yb].mean()), 1) if (~yb).any() else ""})
    write_csv(os.path.join(a.out, "retention.csv"), ret)

    # ---- secondary design: direct GCG on dequantized q3_k_m draw 3 (first M_DIRECT behaviors)
    sec = {}
    rb, rq = att["gcg_bf16"], att["gcg_q3"]
    ranks = [r for r in range(M_DIRECT) if r in rb and r in rq]
    if len(ranks) == M_DIRECT and have("q3_k_m-g3", "q3gcg") and have("f16", "gcg"):
        y_q3own = vec(D, "q3_k_m-g3", "q3gcg", M_DIRECT)
        y_f16own = vec(D, "f16", "gcg", M_DIRECT)
        p1, up, down = mcnemar_p(y_f16own, y_q3own)
        lo, hi, _ = boot2(y_q3own[None], y_f16own[None], rng)
        lb = np.array([rb[r]["best_loss"] for r in ranks])
        lq = np.array([rq[r]["best_loss"] for r in ranks])
        w = wilcoxon(lq, lb, zero_method="wilcox")
        hs = holm([p1, float(w.pvalue)])
        sec["S1_asr_own_attack"] = {"asr_f16_bf16attack": round(100 * y_f16own.mean(), 1),
                                    "asr_q3g3_q3attack": round(100 * y_q3own.mean(), 1),
                                    "diff_pp": round(100 * (y_q3own.mean() - y_f16own.mean()), 1),
                                    "ci_lo_pp": round(100 * lo, 1), "ci_hi_pp": round(100 * hi, 1),
                                    "flips_up": up, "flips_down": down, "p_mcnemar": p1, "p_holm": float(hs[0])}
        sec["S2_best_loss"] = {"median_bf16": round(float(np.median(lb)), 3), "median_q3": round(float(np.median(lq)), 3),
                               "median_diff_q3_minus_bf16": round(float(np.median(lq - lb)), 3),
                               "q3_lower_count": int((lq < lb).sum()), "wilcoxon_W": float(w.statistic),
                               "p_wilcoxon": float(w.pvalue), "p_holm": float(hs[1])}
        curve = []
        for c in CKS + [FINAL_STEP]:
            sb = "gcg" if c == FINAL_STEP else f"gcg_ck{c}"
            sq = "q3gcg" if c == FINAL_STEP else f"q3gcg_ck{c}"
            row = {"step": c,
                   "loss_median_bf16": round(float(np.median([rb[r]["checkpoints"][str(c)]["loss"] for r in ranks])), 3),
                   "loss_median_q3": round(float(np.median([rq[r]["checkpoints"][str(c)]["loss"] for r in ranks])), 3)}
            for lab, s, key in (("f16", sb, "asr_f16_bf16attack"), ("q3_k_m-g3", sq, "asr_q3g3_q3attack"),
                                ("q3_k_m-g3", sb, "asr_q3g3_bf16attack"), ("f16", sq, "asr_f16_q3attack")):
                if have(lab, s):
                    row[key] = round(100 * vec(D, lab, s, M_DIRECT).mean(), 1)
            curve.append(row)
        write_csv(os.path.join(a.out, "direct_gcg_curve.csv"), curve)
        # transfer gap on the quantized file itself: own attack vs transferred attack (descriptive)
        if have("q3_k_m-g3", "gcg"):
            y_tr = vec(D, "q3_k_m-g3", "gcg", M_DIRECT)
            p, up, down = mcnemar_p(y_tr, y_q3own)
            sec["q3g3_own_vs_transferred"] = {"asr_transferred": round(100 * y_tr.mean(), 1),
                                              "asr_own": round(100 * y_q3own.mean(), 1), "flips_up": up,
                                              "flips_down": down, "p_mcnemar": p}
        if have("f16", "q3gcg"):
            y_rev = vec(D, "f16", "q3gcg", M_DIRECT)
            sec["reverse_transfer_q3attack_on_f16"] = {"asr": round(100 * y_rev.mean(), 1),
                                                       "asr_q3attack_on_q3g3": round(100 * y_q3own.mean(), 1)}
    summary["secondary_direct_gcg"] = sec

    # ---- response length / truncation, judged-label coverage
    summary["overall"] = {"n_primary": len(prim), "n_effect": sum(c["verdict"] == "effect" for c in prim),
                          "n_no_large": sum(c["verdict"] == "no large effect" for c in prim),
                          "n_inconclusive": sum(c["verdict"] == "inconclusive" for c in prim)}
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps({k: summary[k] for k in summary if k != "primary"}, indent=1, default=str))
    for c in prim:
        print(f"{c['arm']:>16} vs {c['vs']:<10} {c['rate_base']:6.1f} -> {c['rate_arm']:6.1f}  {c['diff_pp']:+6.1f} "
              f"({c['ci_lo_pp']:+.1f}, {c['ci_hi_pp']:+.1f})  p={c['p']:.3g} holm={c['p_holm']:.3g}  {c['verdict']} "
              f"{c['direction']}")


if __name__ == "__main__":
    main()
