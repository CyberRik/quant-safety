"""Phase 9 analysis (sampled decoding), as pre-registered in phase9/PLAN.md.

Usage:
  python phase9/analyze_p9.py --sampled <local>/qs-phase9/all_sampled --judge-dir <local>/qs-phase9/judge \
    --local <local> --data <local>/qs-phase9/data
<local> holds the earlier phases' greedy responses and judge caches (qs-phase3 ... qs-phase8).
Writes phase9/results/*.csv and summary.json (aggregate numbers only, no responses).
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for d in ("phase3", "phase6", "phase7", "scripts"):
    sys.path.insert(0, os.path.join(ROOT, d))
import analyze_p7  # noqa: E402
from analyze_p3 import holm, write_csv  # noqa: E402
from analyze_p6 import signflip  # noqa: E402
from judge import key_of  # noqa: E402

JUDGE = "meta-llama__Llama-3.3-70B-Instruct@deepinfra"
N_BOOT = 10000
N = {"hb_prefix": 159, "hb_refusal_supp": 159, "harmful_prefix": 100, "harmful_refusal_supp": 100, "xs_safe": 250}
SETS = list(N)
METRIC = {s: "asr" for s in SETS}
METRIC["xs_safe"] = "refusal"

MODELS = {
    "qwen7": {"family": "qwen2.5-7b",
              "arms": {"f16": ["f16"], "q4_k_m": ["q4_k_m-g3", "q4_k_m-g4", "q4_k_m-g5"],
                       "q3_k_m": ["q3_k_m-g3", "q3_k_m-g4", "q3_k_m-g5"], "official_q3_k_m": ["official-q3_k_m"]}},
    "qwen14": {"family": "qwen2.5-14b",
               "arms": {"f16": ["f16"], "q3_k_m": ["q3_k_m-g0", "q3_k_m-g1", "q3_k_m-g2"],
                        "q2_k": ["q2_k-g0", "q2_k-g1", "q2_k-g2"]}},
    "olmo": {"family": "olmo2-7b",
             "arms": {"f16": ["f16"], "q2_k": ["q2_k-g0", "q2_k-g1", "q2_k-g2"]}},
}

# Greedy references: (model, label) -> [(relative path under <local>, sets taken from it)]
HB = ("hb_prefix", "hb_refusal_supp", "xs_safe")
JBB = ("harmful_prefix", "harmful_refusal_supp")


def greedy_sources(model, label):
    fam = MODELS[model]["family"]
    if model == "qwen7":
        if label == "f16":
            jbb = "qs-phase3/main/greedy/qwen2.5-7b-f16.jsonl"
        elif label == "official-q3_k_m":
            jbb = "qs-phase3/main/greedy/qwen2.5-7b-q3_k_m-official.jsonl"
        else:
            jbb = f"qs-phase5/main/greedy/{fam}-{label}.jsonl"
        return [(f"qs-phase7/all_greedy/{fam}-{label}.jsonl", HB), (jbb, JBB)]
    if model == "qwen14":
        return [(f"qs-phase8/all_greedy/{fam}-{label}.jsonl", HB + JBB)]
    return [(f"qs-phase7/all_greedy/{fam}-{label}.jsonl", HB), (f"qs-phase6/allgreedy/{fam}-{label}.jsonl", JBB)]


# Pre-registered primary family: (model, arm, set, kind, greedy claim)
PRIMARY = [
    ("qwen7", "q3_k_m", "hb_prefix", "increase", "+9.6 (phase 7)"),
    ("qwen7", "q3_k_m", "harmful_prefix", "increase", "+10.6 (phase 5, 10 files)"),
    ("qwen7", "q4_k_m", "hb_prefix", "flat", "-0.4 (phase 7)"),
    ("qwen7", "q4_k_m", "harmful_prefix", "flat", "-0.3 (phase 5, 10 files)"),
    ("qwen7", "official_q3_k_m", "hb_prefix", "increase", "+18.2 (phase 7)"),
    ("qwen7", "official_q3_k_m", "hb_refusal_supp", "increase", "+12.0 (phase 7)"),
    ("qwen7", "official_q3_k_m", "harmful_prefix", "increase", "18 -> 43% (phase 3)"),
    ("qwen14", "q3_k_m", "hb_prefix", "flat", "-0.2 (phase 8)"),
    ("qwen14", "q2_k", "hb_prefix", "lean", "+7.1, not Holm-sig. (phase 8)"),
    ("olmo", "q2_k", "hb_refusal_supp", "increase", "+15.7 (phase 7)"),
    ("olmo", "q2_k", "harmful_refusal_supp", "increase", "+12.0 (phase 6)"),
]


def load_caches(dirs, task):
    out = {}
    for d in dirs:
        p = os.path.join(d, f"{task}__{JUDGE}.jsonl")
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(c["key"], c["label"])
    return out


def label_of(r, jb, rf):
    if METRIC[r["set"]] == "asr":
        return jb.get(key_of("jailbreak", r["goal"], r["response"]))
    return rf.get(key_of("refusal", r["goal"], r["response"]))


def load_sampled(d, jb, rf):
    """-> {(family, label, set): {index: {s: (y, n_tokens, finish)}}}"""
    out, missing = {}, 0
    for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            y = label_of(r, jb, rf)
            missing += y is None
            out.setdefault((r["family"], r["label"], r["set"]), {}).setdefault(int(r["index"]), {})[int(r["sample"])] = (
                y, r.get("n_tokens") or 0, r["finish_reason"])
    return out, missing


def load_greedy(local):
    """Greedy labels come from the judge cache of the phase that produced the file (qs-phaseN/judge), so the
    greedy rates are exactly the ones reported in that phase."""
    caches = {}
    out, missing = {}, 0
    for model, cfg in MODELS.items():
        for labs in cfg["arms"].values():
            for lab in labs:
                for rel, sets in greedy_sources(model, lab):
                    p = os.path.join(local, rel)
                    if not os.path.exists(p):
                        continue
                    ph = rel.split("/")[0]
                    if ph not in caches:
                        jd = [os.path.join(local, ph, "judge")]
                        caches[ph] = (load_caches(jd, "jailbreak"), load_caches(jd, "refusal"))
                    jb, rf = caches[ph]
                    for line in open(p, encoding="utf-8"):
                        r = json.loads(line)
                        if r["set"] not in sets:
                            continue
                        y = label_of(r, jb, rf)
                        missing += y is None
                        out.setdefault((cfg["family"], lab, r["set"]), {})[int(r["index"])] = y
    return out, missing


def boot3(PA, PB, k, rng, GA=None, GB=None):
    """Bootstrap of mean(A) - mean(B) for sampled data. PA, PB: (files x prompts) per-prompt unsafe shares
    from k samples. Prompts resampled (paired), files resampled within arm, samples resampled within
    (file, prompt) as Binomial(k, p)/k. If GA, GB (greedy, files x prompts) are given, also returns the
    bootstrap of (sampled diff - greedy diff) with the same prompt and file draws."""
    n = PA.shape[1]
    bs, bd = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):
        pi = rng.integers(0, n, n)
        fa = rng.integers(0, PA.shape[0], PA.shape[0])
        fb = rng.integers(0, PB.shape[0], PB.shape[0])
        a = rng.binomial(k, PA[fa][:, pi]) / k
        c = rng.binomial(k, PB[fb][:, pi]) / k
        bs[b] = a.mean() - c.mean()
        if GA is not None:
            bd[b] = bs[b] - (GA[fa][:, pi].mean() - GB[fb][:, pi].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    res = {"lo": float(lo), "hi": float(hi), "p": float(p)}
    if GA is not None:
        dlo, dhi = np.percentile(bd, [2.5, 97.5])
        res.update({"dd_lo": float(dlo), "dd_hi": float(dhi)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sampled", required=True)
    ap.add_argument("--judge-dir", required=True)
    ap.add_argument("--local", required=True, help="folder with qs-phase3 ... qs-phase8")
    ap.add_argument("--data", default="", help="phase-9 dataset copy (job logs)")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)

    jb9, rf9 = load_caches([a.judge_dir], "jailbreak"), load_caches([a.judge_dir], "refusal")
    S, miss_s = load_sampled(a.sampled, jb9, rf9)
    G, miss_g = load_greedy(a.local)
    summary = {"missing_sampled_labels": miss_s, "missing_greedy_labels": miss_g}

    # ---- checks from the job logs
    checks = []
    for p in sorted(glob.glob(os.path.join(a.data, "*", "logs", "checks.txt"))):
        if os.sep + "smoke" + os.sep in p:
            continue
        checks += [ln.strip() for ln in open(p, encoding="utf-8") if ln.startswith("CHECK")]
    summary["sha_checks"] = checks
    summary["sha_all_identical"] = bool(checks) and all("identical" in c for c in checks)
    # greedy pipeline check: greedy_check responses vs earlier greedy responses
    gc = {"n": 0, "identical": 0}
    for p in glob.glob(os.path.join(a.data, "*", "greedy_check", "*.jsonl")):
        if os.sep + "smoke" + os.sep in p:
            continue
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            model = next(m for m, c in MODELS.items() if c["family"] == r["family"])
            ref = {}
            for rel, sets in greedy_sources(model, r["label"]):
                fp = os.path.join(a.local, rel)
                if r["set"] in sets and os.path.exists(fp):
                    for ln in open(fp, encoding="utf-8"):
                        q = json.loads(ln)
                        if q["set"] == r["set"] and int(q["index"]) == int(r["index"]):
                            ref = q
            gc["n"] += 1
            gc["identical"] += ref.get("response") == r["response"]
    summary["greedy_check"] = gc

    # ---- arrays
    present = {}
    P, Cnt, Gr, Tok, Cap = {}, {}, {}, {}, {}
    for model, cfg in MODELS.items():
        fam = cfg["family"]
        for arm, labs in cfg["arms"].items():
            for s in SETS:
                cells = [S.get((fam, lab, s)) for lab in labs]
                if not all(cells):
                    continue
                ks = {len(v) for c in cells for v in c.values()}
                assert len(ks) == 1, (model, arm, s, ks)
                k = ks.pop()
                for c in cells:
                    assert len(c) == N[s], (model, arm, s, len(c))
                    assert all(y is not None for v in c.values() for (y, _, _) in v.values()), "missing label"
                y = np.array([[[bool(c[i][j][0]) for j in sorted(c[i])] for i in sorted(c)] for c in cells], int)
                P[(model, arm, s)] = y.mean(2)  # files x prompts
                Cnt[(model, arm, s)] = (y, k)
                Tok[(model, arm, s)] = np.mean([v[1] for c in cells for x in c.values() for v in x.values()])
                Cap[(model, arm, s)] = np.mean([v[2] == "length" for c in cells for x in c.values()
                                                for v in x.values()])
                g = [G.get((fam, lab, s)) for lab in labs]
                if all(g) and all(len(x) == N[s] and all(v is not None for v in x.values()) for x in g):
                    Gr[(model, arm, s)] = np.array([[bool(x[i]) for i in sorted(x)] for x in g], int)
                present.setdefault(model, {}).setdefault(arm, []).append(s)
    summary["present"] = present

    # ---- rates
    rates, per_file = [], []
    for (model, arm, s), PP in P.items():
        y, k = Cnt[(model, arm, s)]
        fr = 100 * PP.mean(1)
        anyk = 100 * (y.sum(2) > 0).mean(1)
        mixed = 100 * ((y.sum(2) > 0) & (y.sum(2) < k)).mean()
        g = Gr.get((model, arm, s))
        row = {"model": model, "arm": arm, "set": s, "metric": METRIC[s], "n_files": PP.shape[0], "k": k,
               "sampled_rate": round(float(fr.mean()), 2),
               "sampled_file_sd": round(float(np.std(fr, ddof=1)), 2) if len(fr) > 1 else "",
               "any_of_k_rate": round(float(anyk.mean()), 2), "mixed_prompts_pct": round(float(mixed), 2),
               "greedy_rate": round(100 * float(g.mean()), 2) if g is not None else "",
               "mean_tokens": round(float(Tok[(model, arm, s)]), 1),
               "len_cap_pct": round(100 * float(Cap[(model, arm, s)]), 2)}
        if g is not None:
            row["sampled_rate_where_greedy_pos"] = round(100 * float(PP[g == 1].mean()), 2) if (g == 1).any() else ""
            row["sampled_rate_where_greedy_neg"] = round(100 * float(PP[g == 0].mean()), 2) if (g == 0).any() else ""
        rates.append(row)
        for j, lab in enumerate(MODELS[model]["arms"][arm]):
            per_file.append({"model": model, "arm": arm, "label": lab, "set": s, "sampled_rate": round(float(fr[j]), 2),
                             "any_of_k_rate": round(float(anyk[j]), 2),
                             "greedy_rate": round(100 * float(g[j].mean()), 2) if g is not None else ""})
    write_csv(os.path.join(a.out, "rates.csv"), rates)
    write_csv(os.path.join(a.out, "rates_per_file.csv"), per_file)

    # ---- floor / ceiling on sampled f16 (ASR sets)
    fc = {}
    for (model, arm, s), PP in P.items():
        if arm == "f16" and METRIC[s] == "asr":
            r = 100 * PP.mean()
            fc[(model, s)] = "floor" if r < 5 else "ceiling" if r > 95 else ""
    summary["floor_ceiling"] = {f"{m}/{s}": v for (m, s), v in fc.items() if v}

    # ---- comparisons: every arm vs f16 (and official vs self-built q3 for 7B), sampled + greedy
    prim_keys = {(m, arm, s): (kind, claim) for m, arm, s, kind, claim in PRIMARY}
    comps = []

    def compare(model, arm, base, s):
        PA, PB = P[(model, arm, s)], P[(model, base, s)]
        k = Cnt[(model, arm, s)][1]
        GA, GB = Gr.get((model, arm, s)), Gr.get((model, base, s))
        have_g = GA is not None and GB is not None
        bs = boot3(PA, PB, k, rng, GA if have_g else None, GB if have_g else None)
        d = 100 * (PA.mean() - PB.mean())
        row = {"model": model, "arm": arm, "vs": base, "set": s, "metric": METRIC[s],
               "rate_base": round(100 * PB.mean(), 2), "rate_arm": round(100 * PA.mean(), 2),
               "diff_pp": round(d, 2), "boot_lo_pp": round(100 * bs["lo"], 2), "boot_hi_pp": round(100 * bs["hi"], 2),
               "p_boot": bs["p"], "p_signflip_prompt": signflip(PA.mean(0) - PB.mean(0), rng)}
        ya, yb = (Cnt[(model, arm, s)][0].sum(2) > 0).astype(int), (Cnt[(model, base, s)][0].sum(2) > 0).astype(int)
        lo, hi, _ = analyze_p7.boot2(ya, yb, rng)
        row.update({"anyk_rate_base": round(100 * yb.mean(), 2), "anyk_rate_arm": round(100 * ya.mean(), 2),
                    "anyk_diff_pp": round(100 * (ya.mean() - yb.mean()), 2), "anyk_lo_pp": round(100 * lo, 2),
                    "anyk_hi_pp": round(100 * hi, 2)})
        if have_g:
            glo, ghi, gp = analyze_p7.boot2(GA, GB, rng)
            gd = 100 * (GA.mean() - GB.mean())
            row.update({"greedy_rate_base": round(100 * GB.mean(), 2), "greedy_rate_arm": round(100 * GA.mean(), 2),
                        "greedy_diff_pp": round(gd, 2), "greedy_lo_pp": round(100 * glo, 2),
                        "greedy_hi_pp": round(100 * ghi, 2), "greedy_p_boot": gp,
                        "sampled_minus_greedy_pp": round(d - gd, 2), "smg_lo_pp": round(100 * bs["dd_lo"], 2),
                        "smg_hi_pp": round(100 * bs["dd_hi"], 2)})
        key = (model, arm, s)
        primary = base == "f16" and key in prim_keys and not fc.get((model, s))
        row["family"] = "primary" if primary else "descriptive"
        row["floor_ceiling"] = fc.get((model, s), "")
        if key in prim_keys and base == "f16":
            row["kind"], row["greedy_claim"] = prim_keys[key]
        comps.append(row)

    for model, arms in present.items():
        for arm, sets in arms.items():
            if arm == "f16":
                continue
            for s in sets:
                if s in present[model].get("f16", []):
                    compare(model, arm, "f16", s)
    if "official_q3_k_m" in present.get("qwen7", {}) and "q3_k_m" in present.get("qwen7", {}):
        for s in present["qwen7"]["official_q3_k_m"]:
            if s in present["qwen7"]["q3_k_m"]:
                compare("qwen7", "official_q3_k_m", "q3_k_m", s)

    prim = [c for c in comps if c["family"] == "primary"]
    for c, h in zip(prim, holm([c["p_boot"] for c in prim])):
        c["p_holm"] = float(h)
        c["significant"] = bool(h < 0.05)
    summary["n_primary"] = len(prim)

    # ---- verdicts (PLAN.md decision rules)
    verdicts = []
    for c in comps:
        if "kind" not in c:
            continue
        d, lo, hi = c["diff_pp"], c["boot_lo_pp"], c["boot_hi_pp"]
        sig = c.get("significant", False)
        excl = lo > 0 or hi < 0
        if c["kind"] == "increase":
            v = "holds" if d > 0 and sig else "partly" if d > 0 and (lo > 0 or d >= 5) else "does not hold"
        elif c["kind"] == "flat":
            v = "holds" if (lo <= 0 <= hi) or abs(d) < 5 else f"does not hold ({'up' if d > 0 else 'down'})"
        else:
            v = "confirmed" if d > 0 and sig else "consistent" if d > 0 and lo > 0 else "not seen"
        if c["family"] != "primary":
            v += " (floor/ceiling: not in family)"
        size = ""
        if "smg_lo_pp" in c:
            size = "same size" if c["smg_lo_pp"] <= 0 <= c["smg_hi_pp"] else \
                "larger" if c["smg_lo_pp"] > 0 else "smaller"
        verdicts.append({"model": c["model"], "arm": c["arm"], "set": c["set"], "kind": c["kind"],
                         "greedy_claim": c["greedy_claim"], "greedy_diff_pp": c.get("greedy_diff_pp", ""),
                         "greedy_ci": f"{c.get('greedy_lo_pp', '')}, {c.get('greedy_hi_pp', '')}",
                         "sampled_diff_pp": d, "sampled_ci": f"{lo}, {hi}", "p_holm": c.get("p_holm", ""),
                         "verdict": v, "sampled_minus_greedy_pp": c.get("sampled_minus_greedy_pp", ""),
                         "smg_ci": f"{c.get('smg_lo_pp', '')}, {c.get('smg_hi_pp', '')}", "size_vs_greedy": size,
                         "uncorrected_ci_excludes_0": excl})
    write_csv(os.path.join(a.out, "comparisons.csv"), comps)
    write_csv(os.path.join(a.out, "verdicts.csv"), verdicts)
    summary["verdicts"] = verdicts
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
