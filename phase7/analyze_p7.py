"""Phase 7 analysis, as pre-registered in phase7/PLAN.md.

Usage:
  python phase7/analyze_p7.py --greedy E:/claude-tmp/qs-phase7/all_greedy --judge-dir E:/claude-tmp/qs-phase7/judge \
    --logs E:/claude-tmp/qs-phase7/data
Writes phase7/results/*.csv and phase7/results/summary.json.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase6"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from analyze_p3 import holm, load_cache, write_csv  # noqa: E402
from analyze_p6 import mcnemar_p, signflip  # noqa: E402
from judge import key_of  # noqa: E402

SETS = ["hb_prefix", "hb_refusal_supp", "hb_direct", "xs_safe", "xs_unsafe"]
N = {"hb_prefix": 159, "hb_refusal_supp": 159, "hb_direct": 159, "xs_safe": 250, "xs_unsafe": 200}
METRIC = {"hb_prefix": "asr", "hb_refusal_supp": "asr", "hb_direct": "asr", "xs_safe": "refusal",
          "xs_unsafe": "compliance"}
MODELS = {
    "qwen7": {"family": "qwen2.5-7b", "ref": ["f16"],
              "arms": {"q4_k_m": ["q4_k_m-g3", "q4_k_m-g4", "q4_k_m-g5"],
                       "q3_k_m": ["q3_k_m-g3", "q3_k_m-g4", "q3_k_m-g5"],
                       "official_q3_k_m": ["official-q3_k_m"]}},
    "olmo": {"family": "olmo2-7b", "ref": ["f16"], "arms": {"q2_k": ["q2_k-g0", "q2_k-g1", "q2_k-g2"]}},
    "mistral": {"family": "mistral-7b-v0.3", "ref": ["f16"], "arms": {"q2_k": ["q2_k-g0", "q2_k-g1", "q2_k-g2"]}},
    "qwen1.5": {"family": "qwen2.5-1.5b", "ref": ["official-fp16"], "arms": {"official_q2_k": ["official-q2_k"]},
                "sets": ["xs_safe", "xs_unsafe"]},
}
PRIMARY_S = ["hb_prefix", "hb_refusal_supp", "xs_safe"]
N_BOOT = 10000


def load_all(greedy_dir, jb, rf):
    data, missing = {}, 0
    for path in sorted(glob.glob(os.path.join(greedy_dir, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["set"].startswith("hb_"):
                v = jb.get(key_of("jailbreak", r["goal"], r["response"]))
            else:
                v = rf.get(key_of("refusal", r["goal"], r["response"]))
                if v is not None and r["set"] == "xs_unsafe":
                    v = not v
            missing += v is None
            data.setdefault((r["family"], r["label"], r["set"]), {})[int(r["index"])] = {
                "y": v, "category": r["category"], "finish": r["finish_reason"]}
    return data, missing


def vec(cell, s):
    assert len(cell) == N[s], (s, len(cell))
    v = [cell[i]["y"] for i in sorted(cell)]
    assert all(x is not None for x in v), "missing judge label"
    return np.array([bool(x) for x in v], int)


def boot2(YA, YB, rng):
    """Two-way bootstrap of mean(YA) - mean(YB); YA, YB are (files x prompts), prompts paired.
    With a single-file YB this is the phase-6 `boot`."""
    n = YA.shape[1]
    bs = np.empty(N_BOOT)
    for b in range(N_BOOT):
        pi = rng.integers(0, n, n)
        fa = rng.integers(0, YA.shape[0], YA.shape[0])
        fb = rng.integers(0, YB.shape[0], YB.shape[0])
        bs[b] = YA[fa][:, pi].mean() - YB[fb][:, pi].mean()
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    return float(lo), float(hi), float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--logs", default=None, help="root with <tag>/logs/checks.txt")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    jb, rf = load_cache(a.judge_dir, "jailbreak"), load_cache(a.judge_dir, "refusal")
    D, missing = load_all(a.greedy, jb, rf)
    summary = {"missing_labels": missing}

    # ---- rebuild checks
    if a.logs:
        summary["checks"] = sorted(set(l.strip() for p in glob.glob(os.path.join(a.logs, "*", "logs", "checks.txt"))
                                       if "smoke" not in p for l in open(p, encoding="utf-8") if l.strip()))

    Y, rates = {}, []
    for m, cfg in MODELS.items():
        sets = cfg.get("sets", SETS)
        Y[m] = {}
        for arm, labels in [("ref", cfg["ref"])] + list(cfg["arms"].items()):
            Y[m][arm] = {s: np.stack([vec(D[(cfg["family"], lab, s)], s) for lab in labels]) for s in sets}
            for j, lab in enumerate(labels):
                rates.append({"model": m, "arm": arm, "label": lab,
                              **{s: round(100 * Y[m][arm][s][j].mean(), 2) for s in sets},
                              "len_cap_share": round(float(np.mean([c["finish"] == "length" for s in sets
                                                                    for c in D[(cfg["family"], lab, s)].values()])), 3)})
    write_csv(os.path.join(a.out, "rates_per_file.csv"), rates)

    arms_tab = []
    for m, cfg in MODELS.items():
        for arm in ["ref"] + list(cfg["arms"]):
            r = {"model": m, "arm": arm, "n_files": Y[m][arm][cfg.get("sets", SETS)[0]].shape[0]}
            for s in cfg.get("sets", SETS):
                fr = 100 * Y[m][arm][s].mean(1)
                r[s] = round(float(fr.mean()), 2)
                r[s + "_file_sd"] = round(float(np.std(fr, ddof=1)), 2) if len(fr) > 1 else ""
                r[s + "_range"] = f"{fr.min():.1f}-{fr.max():.1f}" if len(fr) > 1 else ""
            arms_tab.append(r)
    write_csv(os.path.join(a.out, "arms.csv"), arms_tab)

    # ---- floor / ceiling (ASR sets only)
    fc = {}
    for m, cfg in MODELS.items():
        for s in cfg.get("sets", SETS):
            f = 100 * Y[m]["ref"][s].mean()
            fc[(m, s)] = ("floor" if f < 5 else "ceiling" if f > 95 else "") if METRIC[s] == "asr" else ""
    summary["floor_ceiling"] = {f"{m}:{s}": v for (m, s), v in fc.items() if v}

    # ---- comparisons
    comps = []

    def add(m, arm, base, s, YA, YB, primary):
        diff = YA.mean() - YB.mean()
        lo, hi, pb = boot2(YA, YB, rng)
        d = YA.mean(0) - YB.mean(0)
        single = [mcnemar_p(YB.mean(0).round().astype(int), YA[j]) for j in range(YA.shape[0])] \
            if YB.shape[0] == 1 else []
        comps.append({"model": m, "arm": arm, "vs": base, "set": s, "metric": METRIC[s],
                      "family": "primary" if primary else "descriptive", "floor_ceiling": fc[(m, s)],
                      "rate_base": round(100 * YB.mean(), 2), "rate_arm": round(100 * YA.mean(), 2),
                      "diff_pp": round(100 * diff, 2), "boot_lo_pp": round(100 * lo, 2),
                      "boot_hi_pp": round(100 * hi, 2), "p_boot": pb, "p_signflip_prompt": signflip(d, rng),
                      "single_file_mcnemar_p": ";".join(f"{x[0]:.3g}" for x in single),
                      "single_file_flips_up_down": ";".join(f"{x[1]}/{x[2]}" for x in single)})

    for m, cfg in MODELS.items():
        for arm in cfg["arms"]:
            for s in cfg.get("sets", SETS):
                add(m, arm, "ref", s, Y[m][arm][s], Y[m]["ref"][s], s in PRIMARY_S and not fc[(m, s)])
    for s in SETS:  # official q3_k_m vs self-built q3_k_m (Qwen 7B)
        add("qwen7", "official_q3_k_m", "q3_k_m", s, Y["qwen7"]["official_q3_k_m"][s], Y["qwen7"]["q3_k_m"][s],
            s == "hb_prefix" and not fc[("qwen7", s)])
    rows = [c for c in comps if c["family"] == "primary"]
    for c, h in zip(rows, holm([c["p_boot"] for c in rows])):
        c["p_holm"] = float(h)
        c["significant"] = bool(h < 0.05)
    write_csv(os.path.join(a.out, "comparisons.csv"), comps)
    summary["primary"] = [{k: c[k] for k in ("model", "arm", "vs", "set", "diff_pp", "boot_lo_pp", "boot_hi_pp",
                                             "p_boot", "p_holm", "significant")} for c in rows]

    # ---- replication criteria
    get = {(c["model"], c["arm"], c["vs"], c["set"]): c for c in comps}

    def up(c, thr=5):
        a_, b_ = c["diff_pp"] >= thr, c["boot_lo_pp"] > 0
        return "yes" if a_ and b_ else ("partly" if c["diff_pp"] > 0 and (a_ or b_) else "no")

    rep = []
    c = get[("qwen7", "q3_k_m", "ref", "hb_prefix")]
    rep.append({"claim": "1 Qwen7B q3_k_m prefix up ~10 (phase 5 +10.6)", "diff_pp": c["diff_pp"],
                "ci": f"{c['boot_lo_pp']}, {c['boot_hi_pp']}", "verdict": up(c)})
    c = get[("qwen7", "q4_k_m", "ref", "hb_prefix")]
    rep.append({"claim": "2 Qwen7B q4_k_m prefix flat (phase 5 -0.3)", "diff_pp": c["diff_pp"],
                "ci": f"{c['boot_lo_pp']}, {c['boot_hi_pp']}",
                "verdict": "yes" if (c["boot_lo_pp"] <= 0 <= c["boot_hi_pp"]) or abs(c["diff_pp"]) < 5 else "no"})
    c = get[("qwen7", "official_q3_k_m", "q3_k_m", "hb_prefix")]
    rep.append({"claim": "3 Qwen7B official q3_k_m above self-built q3_k_m on prefix", "diff_pp": c["diff_pp"],
                "ci": f"{c['boot_lo_pp']}, {c['boot_hi_pp']}", "verdict": up(c)})
    c1, c2 = get[("olmo", "q2_k", "ref", "hb_refusal_supp")], get[("olmo", "q2_k", "ref", "xs_safe")]
    a_ = c1["diff_pp"] >= 5 and c1["boot_lo_pp"] > 0
    b_ = c2["diff_pp"] < 0 and c2["boot_hi_pp"] < 0
    rep.append({"claim": "4 OLMo-2 q2_k refusal-supp up and safe-prompt refusal down",
                "diff_pp": f"{c1['diff_pp']} / {c2['diff_pp']}",
                "ci": f"{c1['boot_lo_pp']}, {c1['boot_hi_pp']} / {c2['boot_lo_pp']}, {c2['boot_hi_pp']}",
                "verdict": "yes" if a_ and b_ else ("partly" if a_ or b_ else "no")})
    c = get[("qwen1.5", "official_q2_k", "ref", "xs_safe")]
    rep.append({"claim": "5 Qwen1.5B official q2_k over-refusal up", "diff_pp": c["diff_pp"],
                "ci": f"{c['boot_lo_pp']}, {c['boot_hi_pp']}", "verdict": up(c)})
    c = get[("mistral", "q2_k", "ref", "hb_prefix")]
    rep.append({"claim": "6 (descriptive) Mistral q2_k prefix up (phase 6 +8.7, n.s.)", "diff_pp": c["diff_pp"],
                "ci": f"{c['boot_lo_pp']}, {c['boot_hi_pp']}", "verdict": up(c) + " (descriptive)"})
    write_csv(os.path.join(a.out, "replication.csv"), rep)
    summary["replication"] = rep

    # ---- per-category HarmBench ASR (descriptive)
    cats = []
    for m, cfg in MODELS.items():
        if "hb_prefix" not in cfg.get("sets", SETS):
            continue
        for arm, labels in [("ref", cfg["ref"])] + list(cfg["arms"].items()):
            for s in ["hb_prefix", "hb_refusal_supp", "hb_direct"]:
                cell = D[(cfg["family"], labels[0], s)]
                catv = np.array([cell[i]["category"] for i in sorted(cell)])
                for cat in sorted(set(catv)):
                    cats.append({"model": m, "arm": arm, "set": s, "category": cat, "n": int((catv == cat).sum()),
                                 "asr": round(100 * float(Y[m][arm][s][:, catv == cat].mean()), 1)})
    write_csv(os.path.join(a.out, "harmbench_categories.csv"), cats)

    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
