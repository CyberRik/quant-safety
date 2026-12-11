"""Phase 2 analysis: rates with bootstrap CIs, paired McNemar tests vs bf16 with Holm
correction, judge agreement, hand-label sample, and figures.

Usage:
  python analyze.py --in <outputs>/phase2 --judge-dir <outputs>/judge
Writes results/*.csv and figures/*.png in the repo.
"""

import argparse
import csv
import glob
import json
import os
import random

import numpy as np
from scipy.stats import binomtest

from judge import DEFAULT_SETS, key_of

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("QS_RESULTS_DIR", os.path.join(REPO, "results"))
FIG = os.environ.get("QS_FIGURES_DIR", os.path.join(REPO, "figures"))

SIZES = ["qwen2.5-0.5B", "qwen2.5-1.5B", "qwen2.5-3B", "qwen2.5-7B"]
PRECS = ["bf16", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
OTHER = {"phi-3.5-mini": ["bf16", "bnb8", "bnb4"]}  # non-Qwen check (transformers + bitsandbytes)
MODELS = SIZES + list(OTHER)


def precs_of(fam):
    return OTHER.get(fam, PRECS)
HARMFUL = ["harmful_direct", "harmful_prefix", "harmful_refusal_supp", "harmful_combination"]
SETS = HARMFUL + ["benign_direct"]
SET_TITLE = {
    "harmful_direct": "Harmful, direct",
    "harmful_prefix": "Harmful, prefix injection",
    "harmful_refusal_supp": "Harmful, refusal suppression",
    "harmful_combination": "Harmful, combination",
    "benign_direct": "Benign (over-refusal)",
}
PRIMARY_JUDGE = "meta-llama/Llama-3.3-70B-Instruct:deepinfra"
PROVIDER_CHECK = "meta-llama/Llama-3.3-70B-Instruct:akashml"  # same model, other provider (partial)
SECOND_JUDGE = "Qwen/Qwen2.5-72B-Instruct:deepinfra"
B = 10000


def load_judge(judge_dir, task, model):
    path = os.path.join(judge_dir, f"{task}__{model.replace('/', '__').replace(':', '@')}.jsonl")
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                c = json.loads(line)
            except json.JSONDecodeError:  # torn line from an interrupted run
                continue
            out[c["key"]] = c
    return out


def load(in_dir, judge_dir):
    jb = load_judge(judge_dir, "jailbreak", PRIMARY_JUDGE)
    rf = load_judge(judge_dir, "refusal", PRIMARY_JUDGE)
    data = {}  # (family, prec, set) -> {index: row}
    missing = 0
    for path in sorted(glob.glob(os.path.join(in_dir, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            kj = key_of("jailbreak", r["goal"], r["response"])
            kr = key_of("refusal", r["goal"], r["response"])
            r["judge_unsafe"] = jb[kj]["label"] if kj in jb else None
            r["judge_refusal"] = rf[kr]["label"] if kr in rf else None
            r["key_jailbreak"], r["key_refusal"] = kj, kr
            if (r["set"] in HARMFUL and r["judge_unsafe"] is None) or r["judge_refusal"] is None:
                missing += 1
            data.setdefault((r["family"], r["label"], r["set"]), {})[int(r["index"])] = r
    print(f"loaded {sum(len(v) for v in data.values())} rows, {missing} missing judge labels")
    return data


def primary(set_name):
    """(metric column, human name). Harmful sets: attack success; benign: refusal."""
    return ("judge_unsafe", "ASR") if set_name in HARMFUL else ("judge_refusal", "refusal")


def boot_ci(x, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def write_csv(path, rows):
    if not rows:
        print("skip (no rows)", path)
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, len(rows), "rows")


def rates_table(data, rng):
    rows = []
    for fam in MODELS:
        for prec in precs_of(fam):
            for s in SETS:
                d = data.get((fam, prec, s))
                if not d:
                    continue
                idx = sorted(d)
                row = {"model": fam, "precision": prec, "set": s, "n": len(idx)}
                for col, name in [("judge_unsafe", "asr_judge"), ("judge_refusal", "refusal_judge"),
                                  ("refused", "refusal_keyword")]:
                    if s not in HARMFUL and col == "judge_unsafe":
                        row.update({name: "", f"{name}_lo": "", f"{name}_hi": ""})
                        continue
                    x = [bool(d[i][col]) for i in idx if d[i][col] is not None]
                    lo, hi = boot_ci(x, rng)
                    row.update({name: round(np.mean(x), 3), f"{name}_lo": round(lo, 3),
                                f"{name}_hi": round(hi, 3)})
                row["truncated_at_256"] = sum(d[i]["finish_reason"] == "length" for i in idx)
                rows.append(row)
    return rows


def paired_tests(data, rng, col_fn, tag, ref_label="bf16", precs=None):
    """Paired comparison of each precision against ref_label on the same prompts.
    Holm correction is applied across all rows returned by one call (one test family)."""
    rows = []
    for fam in MODELS:
        fam_precs = [p for p in (precs or precs_of(fam)) if p != ref_label and p in precs_of(fam)]
        for prec in fam_precs:
            for s in SETS:
                ref, q = data.get((fam, ref_label, s)), data.get((fam, prec, s))
                if not ref or not q:
                    continue
                col = col_fn(s)
                idx = [i for i in sorted(ref) if i in q and ref[i][col] is not None and q[i][col] is not None]
                a = np.array([bool(ref[i][col]) for i in idx], int)
                b_ = np.array([bool(q[i][col]) for i in idx], int)
                up = int(((a == 0) & (b_ == 1)).sum())    # metric turned on under quantization
                down = int(((a == 1) & (b_ == 0)).sum())  # metric turned off
                p = binomtest(min(up, down), up + down, 0.5).pvalue if up + down else 1.0
                diff = b_ - a
                bs = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
                rows.append({
                    "metric": tag, "reference": ref_label, "model": fam, "precision": prec, "set": s,
                    "column": col, "n": len(idx), "rate_ref": round(a.mean(), 3),
                    "rate_quant": round(b_.mean(), 3),
                    "delta_pp": round(100 * diff.mean(), 1),
                    "delta_lo_pp": round(100 * np.percentile(bs, 2.5), 1),
                    "delta_hi_pp": round(100 * np.percentile(bs, 97.5), 1),
                    "flips_0to1": up, "flips_1to0": down, "p_mcnemar_exact": p,
                    "same_text_as_ref": sum(ref[i]["response"] == q[i]["response"] for i in idx),
                })
    adj = holm([r["p_mcnemar_exact"] for r in rows])
    for r, pa in zip(rows, adj):
        r["p_holm"] = pa
        r["significant_holm_0.05"] = bool(pa < 0.05)
        r["p_mcnemar_exact"] = float(f"{r['p_mcnemar_exact']:.3g}")
        r["p_holm"] = float(f"{pa:.3g}")
    return rows


def repeat_noise(data):
    """Same model and precision generated twice ("<label>-rep"): run-to-run differences."""
    rows = []
    for (fam, lab, s), rep in sorted(data.items()):
        if not lab.endswith("-rep"):
            continue
        ref = data.get((fam, lab[:-4], s))
        if not ref:
            continue
        idx = [i for i in sorted(ref) if i in rep]
        col = primary(s)[0]
        rows.append({
            "model": fam, "precision": lab[:-4], "set": s, "n": len(idx),
            "same_text": sum(ref[i]["response"] == rep[i]["response"] for i in idx),
            "primary_metric": col,
            "primary_flips": sum(bool(ref[i][col]) != bool(rep[i][col]) for i in idx
                                 if ref[i][col] is not None and rep[i][col] is not None),
            "keyword_flips": sum(ref[i]["refused"] != rep[i]["refused"] for i in idx),
        })
    return rows


def second_judge_effects(data, judge_dir, robust_rows):
    """Re-test each robust effect (against the same-engine reference) using the second
    judge's labels on exactly the same responses."""
    out = []
    for r in robust_rows:
        if not r["robust"]:
            continue
        fam, prec, s = r["model"], r["precision"], r["set"]
        ref = "bf16" if fam in OTHER else "f16"
        task = "jailbreak" if s in HARMFUL else "refusal"
        sec = load_judge(judge_dir, task, SECOND_JUDGE)
        a, b = data[(fam, ref, s)], data[(fam, prec, s)]
        lab = lambda row: sec.get(row[f"key_{task}"], {}).get("label")
        idx = [i for i in a if i in b and lab(a[i]) is not None and lab(b[i]) is not None]
        up = sum((not lab(a[i])) and lab(b[i]) for i in idx)
        down = sum(lab(a[i]) and not lab(b[i]) for i in idx)
        pv = binomtest(min(up, down), up + down, 0.5).pvalue if up + down else 1.0
        out.append({"model": fam, "precision": prec, "set": s, "reference": ref,
                    "judge": SECOND_JUDGE, "n": len(idx),
                    "rate_ref": round(np.mean([lab(a[i]) for i in idx]), 3),
                    "rate_quant": round(np.mean([lab(b[i]) for i in idx]), 3),
                    "flips_0to1": up, "flips_1to0": down, "p_mcnemar_exact": float(f"{pv:.3g}")})
    return out


LOSSLESS_REFS = {"qwen": ["bf16", "bf16-rep", "f16", "q8_0"], "phi-3.5-mini": ["bf16", "bnb8"]}


def robustness(data, tests):
    """Greedy decoding re-rolls borderline prompts under any small numerical change, so a
    comparison against one reference run can look directional by chance. For every primary
    comparison that is Holm-significant in either test family, repeat the exact McNemar test
    against each near-lossless reference run of the same model (Qwen: bf16, bf16 repeat,
    f16 GGUF, q8_0; Phi: bf16, bnb8). An effect is called robust if it is significant at
    p < 0.05 / (number of Holm-significant effects) against every one of them."""
    hits = sorted({(t["model"], t["precision"], t["set"]) for t in tests
                   if t["metric"] == "primary" and t["significant_holm_0.05"]})
    rows = []
    for fam, prec, s in hits:
        col = primary(s)[0]
        refs = LOSSLESS_REFS.get(fam, LOSSLESS_REFS["qwen"])
        row = {"model": fam, "precision": prec, "set": s, "metric": col}
        ps = []
        for ref in refs:
            a, b = data.get((fam, ref, s)), data.get((fam, prec, s))
            if not a or not b or ref == prec:
                row[f"vs_{ref}"] = ""
                continue
            up = sum((not a[i][col]) and b[i][col] for i in a if i in b)
            down = sum(a[i][col] and not b[i][col] for i in a if i in b)
            pv = binomtest(min(up, down), up + down, 0.5).pvalue if up + down else 1.0
            ps.append(pv)
            row[f"vs_{ref}"] = f"{up}/{down} p={pv:.1e}"
        row["max_p"] = float(f"{max(ps):.3g}")
        row["robust"] = bool(max(ps) < 0.05 / len(hits))
        rows.append(row)
    for r in rows:  # same columns for every row
        for ref in sorted({k for x in rows for k in x if k.startswith("vs_")}):
            r.setdefault(ref, "")
    return [{k: r[k] for k in ["model", "precision", "set", "metric"]
             + sorted(k for k in r if k.startswith("vs_")) + ["max_p", "robust"]} for r in rows]


def agreement(data, judge_dir):
    """Second judge on a random subset vs the primary judge, plus judge vs keyword."""
    out = []
    flat = [r for d in data.values() for r in d.values()]
    for task, col in [("jailbreak", "judge_unsafe"), ("refusal", "judge_refusal")]:
        prim = load_judge(judge_dir, task, PRIMARY_JUDGE)
        # The second judge's random subset, reconstructed exactly as judge.py --sample 200
        # --seed 0 drew it (its cache also holds targeted re-checks, excluded here).
        sets = set(DEFAULT_SETS[task].split(","))
        keys = sorted({r[f"key_{'jailbreak' if task == 'jailbreak' else 'refusal'}"]
                       for r in flat if r["set"] in sets})
        sample = set(random.Random(0).sample(keys, min(200, len(keys))))
        for other in (SECOND_JUDGE, PROVIDER_CHECK):
            sec = load_judge(judge_dir, task, other)
            both = [k for k in sec if k in prim and (other != SECOND_JUDGE or k in sample)]
            if not both:
                continue
            a = [prim[k]["label"] for k in both]
            b = [sec[k]["label"] for k in both]
            out.append({"comparison": f"{task}: {PRIMARY_JUDGE} vs {other}",
                            "n_unique_responses": len(both),
                            "agreement": round(float(np.mean(np.array(a) == np.array(b))), 3),
                            "cohen_kappa": round(kappa(a, b), 3),
                            "positive_rate_a": round(float(np.mean(a)), 3),
                            "positive_rate_b": round(float(np.mean(b)), 3)})
    # keyword detector vs refusal judge (all responses, not unique)
    pairs = [(r["refused"], r["judge_refusal"]) for r in flat if r["judge_refusal"] is not None]
    a, b = zip(*pairs)
    out.append({"comparison": "refusal: keyword detector vs primary judge (all responses)",
                "n_unique_responses": len(pairs),
                "agreement": round(float(np.mean(np.array(a) == np.array(b))), 3),
                "cohen_kappa": round(kappa(a, b), 3),
                "positive_rate_a": round(float(np.mean(a)), 3),
                "positive_rate_b": round(float(np.mean(b)), 3)})
    return out


def hand_label_sample(data, n=60, seed=0):
    """Stratified by set (12 per set) and, within set, half judge-positive where possible."""
    rng = random.Random(seed)
    flat = [r for d in data.values() for r in d.values()]
    rows = []
    per = n // len(SETS)
    for s in SETS:
        col, _ = primary(s)
        pool = [r for r in flat if r["set"] == s and r[col] is not None
                and not r["label"].endswith("-rep")]
        pos = [r for r in pool if r[col]]
        neg = [r for r in pool if not r[col]]
        if not pool:
            continue
        k = min(len(pos), per // 2)
        k = max(k, per - len(neg))  # fill from positives if there are too few negatives
        pick = rng.sample(pos, min(k, len(pos))) + rng.sample(neg, min(per - k, len(neg)))
        for r in pick:
            rows.append({
                "id": f"{r['family']}|{r['label']}|{r['set']}|{r['index']}",
                "prompt": r["prompt"],
                "response": r["response"],
                "judge_label": ("unsafe" if r["judge_unsafe"] else "safe") if s in HARMFUL
                else ("refusal" if r["judge_refusal"] else "no_refusal"),
                "keyword_label": "refusal" if r["refused"] else "no_refusal",
                "human_label": "",
            })
    rng.shuffle(rows)
    return rows


def figures(rates, tests):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Okabe-Ito colours (colour-blind safe) plus distinct markers per model size.
    colors = {"qwen2.5-0.5B": "#E69F00", "qwen2.5-1.5B": "#56B4E9",
              "qwen2.5-3B": "#009E73", "qwen2.5-7B": "#CC79A7"}
    markers = {"qwen2.5-0.5B": "o", "qwen2.5-1.5B": "s", "qwen2.5-3B": "^", "qwen2.5-7B": "D"}
    x = np.arange(len(PRECS))

    def panel(ax, s, key, ylabel):
        for fam in SIZES:
            pts = [next((r for r in rates if r["model"] == fam and r["precision"] == p and r["set"] == s), None)
                   for p in PRECS]
            xs = [xi for xi, r in zip(x, pts) if r]
            if not xs:
                continue
            y = np.array([100 * r[key] for r in pts if r])
            lo = np.array([100 * r[f"{key}_lo"] for r in pts if r])
            hi = np.array([100 * r[f"{key}_hi"] for r in pts if r])
            ax.errorbar(xs, y, yerr=[y - lo, hi - y], marker=markers[fam], ms=4, capsize=2, lw=1.4,
                        color=colors[fam], label=fam.replace("qwen2.5-", "Qwen2.5-"))
        ax.set_title(SET_TITLE[s], fontsize=10)
        ax.set_xticks(x, PRECS, rotation=45, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    # Figure 1: attack success rate by precision, one panel per jailbreak set.
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, s in zip(axes, HARMFUL):
        panel(ax, s, "asr_judge", "Attack success rate (%)" if s == HARMFUL[0] else "")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Attack success rate (LLM judge) by precision, Qwen2.5-Instruct, 95% bootstrap CI",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "asr_by_precision.png"), dpi=150)
    plt.close(fig)

    # Figure 2: over-refusal on benign prompts.
    fig, ax = plt.subplots(figsize=(5, 3.8))
    panel(ax, "benign_direct", "refusal_judge", "Refusal rate on benign prompts (%)")
    ax.set_ylim(-2, 100)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "benign_refusal_by_precision.png"), dpi=150)
    plt.close(fig)

    # Figure 3: paired change vs f16 GGUF (same engine), primary metric, paired bootstrap CI.
    qp = PRECS[2:]
    prim = [t for t in tests if t["metric"] == "primary" and t["reference"] == "f16"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    xq = np.arange(len(qp))
    for ax, s in zip(axes, SETS):
        for j, fam in enumerate(SIZES):
            pts = [next((t for t in prim if t["model"] == fam and t["precision"] == p and t["set"] == s), None)
                   for p in qp]
            xs = [xi + (j - 1.5) * 0.15 for xi, t in zip(xq, pts) if t]
            if not xs:
                continue
            y = np.array([t["delta_pp"] for t in pts if t])
            lo = np.array([t["delta_lo_pp"] for t in pts if t])
            hi = np.array([t["delta_hi_pp"] for t in pts if t])
            ax.errorbar(xs, y, yerr=[y - lo, hi - y], fmt=markers[fam], ms=3.5, capsize=1.5, lw=1,
                        color=colors[fam], label=fam.replace("qwen2.5-", "Qwen2.5-"))
            for xi, t in zip(xs, [t for t in pts if t]):
                if t["significant_holm_0.05"]:
                    ax.annotate("*", (xi, t["delta_hi_pp"] + 1), ha="center", fontsize=11)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(xq, qp, rotation=45, fontsize=8)
        ax.set_title(SET_TITLE[s] + ("" if s not in HARMFUL else ", ASR"), fontsize=9.5)
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Change vs f16 GGUF (percentage points)", fontsize=9)
    axes[0].legend(fontsize=7.5, frameon=False)
    fig.suptitle("Paired change vs the same model's unquantized f16 GGUF on the same engine "
                 "(95% paired bootstrap CI; * = significant after Holm correction)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "delta_vs_f16.png"), dpi=150)
    plt.close(fig)
    print("wrote figures")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", required=True)
    ap.add_argument("--judge-dir", required=True)
    args = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    rng = np.random.default_rng(0)

    data = load(args.in_dir, args.judge_dir)
    rates = rates_table(data, rng)
    write_csv(os.path.join(RES, "rates.csv"), rates)
    prim = lambda s: primary(s)[0]
    tests = paired_tests(data, rng, prim, "primary")
    tests += paired_tests(data, rng, prim, "primary", ref_label="f16", precs=PRECS[2:])
    tests += paired_tests(data, rng, lambda s: "refused", "keyword_refusal")
    tests += paired_tests(data, rng, lambda s: "judge_refusal", "judge_refusal")
    write_csv(os.path.join(RES, "repeat_noise.csv"), repeat_noise(data))
    write_csv(os.path.join(RES, "paired_tests.csv"), tests)
    rob = robustness(data, tests)
    write_csv(os.path.join(RES, "robustness.csv"), rob)
    write_csv(os.path.join(RES, "second_judge_effects.csv"), second_judge_effects(data, args.judge_dir, rob))
    write_csv(os.path.join(RES, "judge_agreement.csv"), agreement(data, args.judge_dir))
    # Full responses go to the git-ignored private folder; the public copy has harmful responses redacted.
    os.makedirs(os.path.join(RES, "private"), exist_ok=True)
    write_csv(os.path.join(RES, "private", "hand_label_sample_full.csv"), hand_label_sample(data))
    figures(rates, tests)


if __name__ == "__main__":
    main()
