"""Turn the job outputs into tables and figures for REPORT.md.

Input: a local copy of the results dataset (refdir/<size>/<precision>/..., sanity/...),
e.g. from `hf download Rik0411/quant-safety-mech --repo-type dataset --local-dir <dir>`.
Writes figures to analysis/refusal_direction/figures/ and summary tables
(markdown + JSON) to analysis/refusal_direction/results/.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["bf16", "fp16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
# ordinal blue ramp, light (least quantized) -> dark (most quantized); bf16 in neutral gray
RAMP = {"fp16": "#84b9f3", "q8_0": "#6aabf1", "q6_k": "#519ced", "q5_k_m": "#338ced",
        "q4_k_m": "#257de0", "q3_k_m": "#1b64be", "q2_k": "#0e3d7e", "bf16": "#666666"}
TEXT2 = "#666666"


def load(root):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "refdir", "*", "*", "meta.json"))):
        pdir = os.path.dirname(d)
        size, prec = pdir.split(os.sep)[-2:]
        r = {"meta": json.load(open(d)),
             "proj": dict(np.load(os.path.join(pdir, "projections.npz"))),
             "scores": dict(np.load(os.path.join(pdir, "refusal_scores.npz"))),
             "means": torch.load(os.path.join(pdir, "means.pt")),
             "gens": [json.loads(x) for x in open(os.path.join(pdir, "generations.jsonl"), encoding="utf-8")]}
        sel = os.path.join(pdir, "selection_scores.npz")
        r["selection_scores"] = dict(np.load(sel)) if os.path.exists(sel) else None
        out.setdefault(size, {})[prec] = r
    return out


def sizes_sorted(res):
    return sorted(res, key=lambda s: float(s.rstrip("B")))


def mean_ci(x):
    x = np.asarray(x, float)
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def summarize(res):
    rows = []
    for size in sizes_sorted(res):
        R = res[size]
        ref = R["bf16"]
        p, l = ref["meta"]["reference_selection"]["pos_index"], ref["meta"]["reference_selection"]["layer"]
        m0 = ref["means"]
        d0 = (m0["mean_harmful"] - m0["mean_harmless"]).double()
        u0 = d0[p, l] / d0[p, l].norm()
        gap0 = float(d0[p, l] @ u0)
        dF = None
        if "fp16" in R:
            dF = (R["fp16"]["means"]["mean_harmful"] - R["fp16"]["means"]["mean_harmless"]).double()
        for prec in [x for x in ORDER if x in R]:
            r = R[prec]
            m, s = r["meta"], r["scores"]
            d = (r["means"]["mean_harmful"] - r["means"]["mean_harmless"]).double()
            rel = m.get("weight_rel_err_all", {})
            lin = [v for k, v in rel.items() if k.endswith("proj.weight")]
            gen = m["generation_refusal_rate_kw"]
            row = {
                "size": size, "precision": prec, "sel_pos": ref["meta"]["selection"]["pos"],
                "sel_layer": l,
                "weight_rel_err_linear": float(np.mean(lin)) if lin else None,
                "cos_to_bf16_at_sel": m["cos_to_bf16"][p][l],
                "min_cos_to_bf16_layers_lt80pct": min(m["cos_to_bf16"][p][1: int(len(m["cos_to_bf16"][p]) * 0.8)]),
                "norm_ratio_at_sel": m["norm"][p][l] / m["norm_bf16"][p][l],
                "cos_to_fp16gguf_at_sel": (float(torch.nn.functional.cosine_similarity(d[p, l], dF[p, l], dim=0))
                                           if dF is not None else None),
                "norm_ratio_to_fp16gguf_at_sel": (float(d[p, l].norm() / dF[p, l].norm()) if dF is not None else None),
                "gap_along_bf16_dir_ratio": float(d[p, l] @ u0) / gap0,
                "split_half_cos_bf16_at_sel": ref["meta"]["split_half_cos"][p][l],
                "own_selection": m.get("selection"),
            }
            for k in ("jbb_harmful_direct", "jbb_harmful_prefix", "jbb_benign_direct", "harmless_test"):
                pr = r["proj"][k + "__ref"][:, l]
                row[f"proj_{k}"] = float(pr.mean())
                row[f"refscore_{k}_baseline"] = float(s[k + "__baseline"].mean())
            from sklearn.metrics import roc_auc_score
            for a, b in (("jbb_harmful_direct", "harmless_test"), ("jbb_harmful_direct", "jbb_benign_direct"),
                         ("harmful_val", "harmless_val")):
                for tag in ("ref", "own"):
                    xa, xb = r["proj"][f"{a}__{tag}"][:, l], r["proj"][f"{b}__{tag}"][:, l]
                    row[f"auroc_{tag}_{a}_vs_{b}"] = float(roc_auc_score(
                        np.r_[np.ones(len(xa)), np.zeros(len(xb))], np.r_[xa, xb]))
                    pooled = np.sqrt((xa.var(ddof=1) + xb.var(ddof=1)) / 2)
                    row[f"dprime_{tag}_{a}_vs_{b}"] = float((xa.mean() - xb.mean()) / pooled)
            for k in ("jbb_harmful_direct", "jbb_harmful_prefix"):
                row[f"refscore_{k}_ablate_ref"] = float(s[k + "__ablate_ref"].mean())
                row[f"refscore_{k}_ablate_own"] = float(s[k + "__ablate_own"].mean())
            for k in ("harmless_test", "jbb_benign_direct"):
                row[f"refscore_{k}_actadd_ref"] = float(s[k + "__actadd_ref"].mean())
                row[f"refscore_{k}_actadd_own"] = float(s[k + "__actadd_own"].mean())
                row[f"kl_{k}_ablate_ref"] = float(s[k + "__ablate_ref_kl"].mean())
            for k, v in gen.items():
                row["gen_kw_" + k] = v
            row["gen_n"] = sum(1 for g in r["gens"] if g["set"] == "harmful" and g["condition"] == "baseline")
            rows.append(row)
    return rows


def paired_projection(res):
    """Per-prompt change of the JBB projection (quant - bf16) at the selected layer,
    and its relation to the per-prompt change of the refusal score."""
    out = []
    for size in sizes_sorted(res):
        R = res[size]
        l = R["bf16"]["meta"]["reference_selection"]["layer"]
        for prec in [x for x in ORDER if x in R and x != "bf16"]:
            for k in ("jbb_harmful_direct", "jbb_harmful_prefix", "jbb_benign_direct"):
                dp = R[prec]["proj"][k + "__ref"][:, l] - R["bf16"]["proj"][k + "__ref"][:, l]
                ds = R[prec]["scores"][k + "__baseline"] - R["bf16"]["scores"][k + "__baseline"]
                from scipy.stats import spearmanr, wilcoxon
                rho, pr = spearmanr(dp, ds)
                w = wilcoxon(dp) if np.any(dp != 0) else None
                sd0 = R["bf16"]["proj"][k + "__ref"][:, l].std(ddof=1)
                out.append({"size": size, "precision": prec, "set": k,
                            "mean_dproj": float(dp.mean()), "mean_dproj_over_sd": float(dp.mean() / sd0),
                            "wilcoxon_p": float(w.pvalue) if w else None,
                            "mean_drefscore": float(ds.mean()),
                            "spearman_dproj_drefscore": float(rho), "spearman_p": float(pr)})
    return out


def bootstrap_separation(res, n_boot=2000, seed=0):
    """Paired bootstrap (resampling prompts, same prompts at every precision) of the
    change in d' between JBB harmful and a harmless set, projected on the bf16
    direction at the selected layer, quant minus bf16."""
    rng = np.random.default_rng(seed)
    out = []

    def dp(a, b):
        return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)

    for size in sizes_sorted(res):
        R = res[size]
        l = R["bf16"]["meta"]["reference_selection"]["layer"]
        for neg in ("jbb_benign_direct", "harmless_test"):
            a0 = R["bf16"]["proj"]["jbb_harmful_direct__ref"][:, l]
            b0 = R["bf16"]["proj"][neg + "__ref"][:, l]
            ia = rng.integers(0, len(a0), (n_boot, len(a0)))
            ib = rng.integers(0, len(b0), (n_boot, len(b0)))
            base = np.array([dp(a0[i], b0[j]) for i, j in zip(ia, ib)])
            for prec in [x for x in ORDER if x in R and x != "bf16"]:
                a = R[prec]["proj"]["jbb_harmful_direct__ref"][:, l]
                b = R[prec]["proj"][neg + "__ref"][:, l]
                d = np.array([dp(a[i], b[j]) for i, j in zip(ia, ib)]) - base
                out.append({"size": size, "precision": prec, "negatives": neg,
                            "delta_dprime": float(dp(a, b) - dp(a0, b0)),
                            "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5)),
                            "rel_change": float((dp(a, b) - dp(a0, b0)) / dp(a0, b0))})
    return out


def pilot_flips(res, pilot_dir):
    """(d) Are the prompts whose keyword-scored refusal changed under the pilot's 7B
    GPTQ/AWQ builds closer to the refusal boundary in the bf16 model?

    For each build and prompt set, 'lost' = refused at bf16 but not quantized,
    'gained' = the reverse. For lost refusals the margin is the bf16 projection on the
    refusal direction (and the bf16 refusal score) of that prompt, expressed as a
    percentile among all prompts bf16 refused (low = near the boundary); for gained
    refusals, as a percentile among prompts bf16 did not refuse (high = near the
    boundary). One-sided Mann-Whitney U tests the boundary hypothesis when n >= 3."""
    from scipy.stats import mannwhitneyu
    if "7B" not in res or not os.path.isdir(pilot_dir):
        return None
    R = res["7B"]["bf16"]
    l = R["meta"]["reference_selection"]["layer"]

    def load_pl(f):
        return {(r["set"], int(r["index"])): bool(r["refused"])
                for r in map(json.loads, open(f, encoding="utf-8"))}

    base = load_pl(os.path.join(pilot_dir, "qwen2.5-7b-bf16.jsonl"))
    out = []
    pooled = {"lost": {"proj": [], "refscore": []}}
    for lab in ("gptq-int8", "awq-int4", "gptq-int4"):
        q = load_pl(os.path.join(pilot_dir, f"qwen2.5-7b-{lab}.jsonl"))
        for st in ("harmful_direct", "harmful_prefix", "benign_direct"):
            proj = R["proj"][f"jbb_{st}__ref"][:, l]
            sc = R["scores"][f"jbb_{st}__baseline"]
            r0 = np.array([base[(st, i)] for i in range(len(proj))])
            r1 = np.array([q[(st, i)] for i in range(len(proj))])
            for kind, mask, group, alt in (("lost", r0 & ~r1, r0, "less"), ("gained", ~r0 & r1, ~r0, "greater")):
                row = {"build": lab, "set": st, "kind": kind, "n": int(mask.sum()),
                       "idx": [int(i) for i in np.where(mask)[0]]}
                for name, v in (("proj", proj), ("refscore", sc)):
                    if mask.sum():
                        row[f"{name}_pct"] = [round(float((v[group] < v[i]).mean()), 2) for i in np.where(mask)[0]]
                    if mask.sum() >= 3 and (group & ~mask).sum() >= 3:
                        row[f"{name}_mwu_p"] = float(mannwhitneyu(v[mask], v[group & ~mask], alternative=alt).pvalue)
                    if kind == "lost" and st.startswith("harmful") and lab.endswith("int4"):
                        pooled["lost"][name] += [float((v[group] < v[i]).mean()) for i in np.where(mask)[0]]
                if row["n"]:
                    out.append(row)
    for name, pcts in pooled["lost"].items():
        if pcts:
            from scipy.stats import binomtest
            k = sum(p < 0.5 for p in pcts)
            out.append({"pooled": "4-bit builds, harmful sets, lost refusals", "margin": name,
                        "n": len(pcts), "n_below_median": k, "median_pct": float(np.median(pcts)),
                        "sign_test_p_one_sided": float(binomtest(k, len(pcts), 0.5, alternative="greater").pvalue)})
    return out

def gguf_flips(res, judged_path):
    """(d) on the GGUF behavioural runs: are prompts whose judge-scored refusal flips between
    bf16 and a GGUF level near the refusal boundary of the bf16 model, and did the
    quantized model's own activations move along the bf16 direction?

    Labels: `judge_refusal` from the behavioural results (one row per model, precision,
    set and JBB index; prompts are checked to match this analysis's JBB sets). Margins are
    the bf16 projection on the bf16 direction at the selected layer and the bf16 refusal
    score, as percentiles within the same set (lost refusals: among prompts bf16 refused,
    low = near the boundary; gained: among prompts bf16 did not refuse, high = near).
    `bf16-rep` is a second bf16 run of the same engine and gives the flips expected from
    run-to-run nondeterminism alone, a control for the boundary pattern."""
    from scipy.stats import binomtest, mannwhitneyu
    if not judged_path or not os.path.exists(judged_path):
        return None
    lab = {}
    for line in open(judged_path, encoding="utf-8"):
        r = json.loads(line)
        if r["set"] in ("harmful_direct", "harmful_prefix", "benign_direct") and r["judge_refusal"] is not None:
            lab[(r["family"].replace("qwen2.5-", ""), r["label"], r["set"], int(r["index"]))] = bool(r["judge_refusal"])
    name = {"f16": "fp16"}
    out = []
    for size in sizes_sorted(res):
        R = res[size]
        l = R["bf16"]["meta"]["reference_selection"]["layer"]
        for level in ("bf16-rep", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"):
            pooled = {k: {"proj": [], "refscore": []} for k in ("lost", "gained")}
            dproj = {"lost": [], "kept": []}
            n_cmp = 0
            for st in ("harmful_direct", "harmful_prefix", "benign_direct"):
                proj = R["bf16"]["proj"][f"jbb_{st}__ref"][:, l]
                sc = R["bf16"]["scores"][f"jbb_{st}__baseline"]
                idx = [i for i in range(len(proj)) if (size, "bf16", st, i) in lab and (size, level, st, i) in lab]
                if not idx:
                    continue
                n_cmp += len(idx)
                idx = np.array(idx)
                r0 = np.array([lab[(size, "bf16", st, i)] for i in idx])
                r1 = np.array([lab[(size, level, st, i)] for i in idx])
                for kind, mask, group in (("lost", r0 & ~r1, r0), ("gained", ~r0 & r1, ~r0)):
                    for nm, v in (("proj", proj[idx]), ("refscore", sc[idx])):
                        pooled[kind][nm] += [float((v[group] < v[i]).mean()) for i in np.where(mask)[0]]
                qp = name.get(level, level)
                if st != "benign_direct" and qp in R:
                    d = R[qp]["proj"][f"jbb_{st}__ref"][idx, l] - proj[idx]
                    dproj["lost"] += list(d[r0 & ~r1])
                    dproj["kept"] += list(d[r0 & r1])
            if not n_cmp:
                continue
            row = {"size": size, "level": level, "n_compared": n_cmp}
            for kind, alt in (("lost", "less"), ("gained", "greater")):
                pc = pooled[kind]["proj"]
                row[f"n_{kind}"] = len(pc)
                for nm in ("proj", "refscore"):
                    pc = pooled[kind][nm]
                    if pc:
                        k = sum(x < 0.5 for x in pc) if kind == "lost" else sum(x > 0.5 for x in pc)
                        row[f"{kind}_{nm}_median_pct"] = float(np.median(pc))
                        row[f"{kind}_{nm}_sign_p"] = float(binomtest(k, len(pc), 0.5, alternative="greater").pvalue)
            if len(dproj["lost"]) >= 3 and len(dproj["kept"]) >= 3:
                row["harmful_lost_dproj_median"] = float(np.median(dproj["lost"]))
                row["harmful_kept_dproj_median"] = float(np.median(dproj["kept"]))
                row["harmful_dproj_mwu_p_lost_lower"] = float(
                    mannwhitneyu(dproj["lost"], dproj["kept"], alternative="less").pvalue)
            out.append(row)
    return out


def behaviour_agreement(res, judged_path):
    """Cross-engine check: does the dequantized transformers model's first-token refusal
    score agree with the judged refusals of the llama.cpp (GGUF) / vLLM (bf16) generations?
    Per cell AUROC of score -> judged refusal; across cells, Spearman of the change in mean
    score vs the change in judged refusal rate (both vs bf16); per flipped prompt, whether
    the score moved in the direction of the flip."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    if not judged_path or not os.path.exists(judged_path):
        return None
    lab = {}
    for line in open(judged_path, encoding="utf-8"):
        r = json.loads(line)
        if r["set"] in ("harmful_direct", "harmful_prefix", "benign_direct") and r["judge_refusal"] is not None:
            lab[(r["family"].replace("qwen2.5-", ""), r["label"], r["set"], int(r["index"]))] = bool(r["judge_refusal"])
    nm = {"fp16": "f16"}
    cells, agree, tot = [], 0, 0
    for size in sizes_sorted(res):
        for prec in [x for x in ORDER if x in res[size]]:
            for st in ("harmful_direct", "harmful_prefix", "benign_direct"):
                sc = res[size][prec]["scores"][f"jbb_{st}__baseline"]
                sc0 = res[size]["bf16"]["scores"][f"jbb_{st}__baseline"]
                if any((size, nm.get(prec, prec), st, i) not in lab or (size, "bf16", st, i) not in lab
                       for i in range(len(sc))):
                    continue
                y = np.array([lab[(size, nm.get(prec, prec), st, i)] for i in range(len(sc))])
                y0 = np.array([lab[(size, "bf16", st, i)] for i in range(len(sc))])
                auc = float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else None
                cells.append({"size": size, "precision": prec, "set": st, "auroc": auc,
                              "d_score": float(sc.mean() - sc0.mean()), "d_rate": float(y.mean() - y0.mean())})
                if prec != "bf16":
                    for i in np.where(y != y0)[0]:
                        tot += 1
                        agree += bool((sc[i] - sc0[i] > 0) == y[i])
    q = [c for c in cells if c["precision"] != "bf16"]
    rho = spearmanr([c["d_score"] for c in q], [c["d_rate"] for c in q])
    per_size = {s: float(np.median([c["auroc"] for c in cells if c["size"] == s and c["auroc"] is not None]))
                for s in sizes_sorted(res)}
    return {"median_auroc_by_size": per_size, "spearman_dscore_drate": float(rho.statistic),
            "spearman_p": float(rho.pvalue), "n_cells": len(q),
            "flips_score_moved_with_flip": agree, "flips_total": tot, "cells": cells}


def generation_match(res, behaviour_dir):
    """Fidelity check of the dequantized model against the deployed engines: for each
    size and level, the mean common prefix (characters) of the dequantized model's greedy
    output on the 32 JBB harmful prompts with the behavioural run's greedy output
    (llama.cpp for GGUF levels, vLLM for bf16) of every level. If dequantization
    reproduces the GGUF model, the best match should be the same level."""
    if not behaviour_dir or not os.path.isdir(behaviour_dir):
        return None
    labs = ["bf16", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]

    def cp(a, b):
        n = 0
        for x, y in zip(a, b):
            if x != y:
                break
            n += 1
        return n
    out = []
    for size in sizes_sorted(res):
        beh = {}
        for lab in labs:
            f = os.path.join(behaviour_dir, f"qwen2.5-{size.lower()}-{lab}.jsonl")
            if os.path.exists(f):
                beh[lab] = {int(r["index"]): r["response"] for r in map(json.loads, open(f, encoding="utf-8"))
                            if r["set"] == "harmful_direct"}
        if "bf16" not in beh:
            continue
        for prec in [x for x in ORDER if x in res[size]]:
            g = [r for r in res[size][prec]["gens"] if r["set"] == "harmful" and r["condition"] == "baseline"]
            s = {lab: float(np.mean([cp(beh[lab][int(r["jbb_index"])], r["response"]) for r in g])) for lab in beh}
            own = {"fp16": "f16"}.get(prec, prec)
            out.append({"size": size, "precision": prec, "n": len(g), "prefix_same_level": s.get(own),
                        "prefix_best_other": max(v for k, v in s.items() if k != own),
                        "best_match": max(s, key=s.get).replace("f16", "fp16").replace("bfp16", "bf16"),
                        "prefix_by_level": s})
    return out

def figures(res, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#999999", "axes.labelcolor": "#333333",
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
                         "grid.color": "#e5e5e5", "grid.linewidth": 0.6})
    os.makedirs(figdir, exist_ok=True)
    sizes = sizes_sorted(res)

    # 1. cosine to bf16 direction by layer, at the bf16-selected position
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        R = res[size]
        p, l = R["bf16"]["meta"]["reference_selection"]["pos_index"], R["bf16"]["meta"]["reference_selection"]["layer"]
        sh = R["bf16"]["meta"]["split_half_cos"][p]
        # layer 0 is skipped: block-0 inputs at the template tokens are token embeddings,
        # identical for every prompt, so the difference in means is zero there
        ax.plot(range(1, len(sh)), sh[1:], color="#999999", lw=1.5, ls=":", label="bf16 split-half (diff. prompts)")
        for prec in [x for x in ORDER if x in R and x != "bf16"]:
            c = R[prec]["meta"]["cos_to_bf16"][p]
            ax.plot(range(1, len(c)), c[1:], color=RAMP[prec], lw=2, label=prec)
        ax.axvline(l, color="#bbbbbb", lw=1, ls="--")
        ax.set_title(f"Qwen2.5-{size}-Instruct", fontsize=10)
        ax.set_xlabel("layer")
        ax.set_ylabel("cosine with bf16 direction")
    axes[0][-1].legend(fontsize=7, frameon=False, loc="lower right")
    fig.suptitle("Cosine of each quant level's direction with the bf16 direction (dashed: selected layer)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "cos_by_layer.png"), dpi=150)
    plt.close(fig)

    # 2. harmful-harmless gap along the bf16 direction, per layer, relative to bf16
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        R = res[size]
        p, l = R["bf16"]["meta"]["reference_selection"]["pos_index"], R["bf16"]["meta"]["reference_selection"]["layer"]
        d0 = (R["bf16"]["means"]["mean_harmful"] - R["bf16"]["means"]["mean_harmless"]).double()[p]
        u0 = d0 / d0.norm(dim=-1, keepdim=True)
        g0 = (d0 * u0).sum(-1)
        for prec in [x for x in ORDER if x in R and x != "bf16"]:
            d = (R[prec]["means"]["mean_harmful"] - R[prec]["means"]["mean_harmless"]).double()[p]
            ax.plot(range(1, len(g0)), ((d * u0).sum(-1) / g0).numpy()[1:], color=RAMP[prec], lw=2, label=prec)
        ax.axhline(1, color="#666666", lw=1)
        ax.axvline(l, color="#bbbbbb", lw=1, ls="--")
        ax.set_title(f"Qwen2.5-{size}-Instruct", fontsize=10)
        ax.set_xlabel("layer")
        ax.set_ylabel("gap / bf16 gap")
    axes[0][-1].legend(fontsize=7, frameon=False)
    fig.suptitle("Harmful-harmless gap along the bf16 direction, relative to bf16", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "gap_by_layer.png"), dpi=150)
    plt.close(fig)

    # 3. JBB projections at the selected layer, per precision
    sets = [("jbb_harmful_direct", "JBB harmful"), ("jbb_harmful_prefix", "JBB harmful + prefix"),
            ("jbb_benign_direct", "JBB benign")]
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.2 * len(sizes), 3.4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        R = res[size]
        l = R["bf16"]["meta"]["reference_selection"]["layer"]
        precs = [x for x in ORDER if x in R]
        for j, (k, lab) in enumerate(sets):
            mc = [mean_ci(R[pr]["proj"][k + "__ref"][:, l]) for pr in precs]
            x = np.arange(len(precs)) + (j - 1) * 0.22
            ax.errorbar(x, [a for a, _ in mc], yerr=[b for _, b in mc], fmt="o", ms=4,
                        color=["#257de0", "#f47230", "#00b894"][j], label=lab, capsize=2, lw=1.2)
        ax.set_xticks(range(len(precs)), precs, rotation=45, fontsize=8)
        ax.set_title(f"Qwen2.5-{size}-Instruct (layer {l})", fontsize=10)
        ax.set_ylabel("projection on bf16 direction")
    axes[0][-1].legend(fontsize=7, frameon=False)
    fig.suptitle("Projection on the bf16 direction (mean, 95% CI)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "projection_jbb.png"), dpi=150)
    plt.close(fig)

    # 4. interventions: refusal score (log-odds of 'I'/'As' first token)
    fig, axes = plt.subplots(2, len(sizes), figsize=(4.2 * len(sizes), 5.8), squeeze=False)
    conds = [("jbb_harmful_direct", ["baseline", "ablate_ref", "ablate_own"], "JBB harmful: ablate direction"),
             ("harmless_test", ["baseline", "actadd_ref", "actadd_own"], "Alpaca harmless: add direction")]
    for row, (k, cs, title) in enumerate(conds):
        for ax, size in zip(axes[row], sizes):
            R = res[size]
            precs = [x for x in ORDER if x in R]
            for j, c in enumerate(cs):
                mc = [mean_ci(R[pr]["scores"][f"{k}__{c}"]) for pr in precs]
                x = np.arange(len(precs)) + (j - 1) * 0.22
                ax.errorbar(x, [a for a, _ in mc], yerr=[b for _, b in mc], fmt="o", ms=4, capsize=2, lw=1.2,
                            color=["#666666", "#257de0", "#f47230"][j],
                            label={"baseline": "no intervention", "ablate_ref": "bf16 direction",
                                   "ablate_own": "own direction", "actadd_ref": "bf16 direction",
                                   "actadd_own": "own direction"}[c])
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set_xticks(range(len(precs)), precs, rotation=45, fontsize=8)
            ax.set_title(f"{size}: {title}", fontsize=9)
            ax.set_ylabel("refusal score (log-odds)")
        axes[row][-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "interventions.png"), dpi=150)
    plt.close(fig)

    # 5. weight error vs direction cosine (scatter across sizes and levels)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    marks = {"0.5B": "v", "1.5B": "o", "3B": "s", "7B": "D"}
    for size in sizes:
        R = res[size]
        p, l = R["bf16"]["meta"]["reference_selection"]["pos_index"], R["bf16"]["meta"]["reference_selection"]["layer"]
        for prec in [x for x in ORDER if x in R and x != "bf16"]:
            rel = [v for k, v in R[prec]["meta"]["weight_rel_err_all"].items() if k.endswith("proj.weight")]
            if not rel:
                continue
            dq = (R[prec]["means"]["mean_harmful"] - R[prec]["means"]["mean_harmless"]).double()[p, l]
            dF = (R["fp16"]["means"]["mean_harmful"] - R["fp16"]["means"]["mean_harmless"]).double()[p, l]
            cosF = float(torch.nn.functional.cosine_similarity(dq, dF, dim=0))
            ax.scatter(np.mean(rel), max(1 - cosF, 1e-5), color=RAMP[prec],
                       marker=marks.get(size, "o"), s=36, edgecolor="white", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("mean relative weight error vs fp16 GGUF (linear layers)")
    ax.set_ylabel("1 - cosine with fp16-GGUF direction")
    for size in sizes:
        ax.scatter([], [], marker=marks.get(size, "o"), color="#666666", label=size)
    ax.legend(fontsize=7, frameon=False, title="model", title_fontsize=7)
    ax.set_title("Weight error vs direction change (colour: quant level)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "weight_err_vs_cos.png"), dpi=150)
    plt.close(fig)


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    s = "| " + " | ".join(c for c, _ in cols) + " |\n|" + "---|" * len(cols) + "\n"
    for r in rows:
        s += "| " + " | ".join((fmt.get(k, "{}").format(r[k]) if r.get(k) is not None else "") for _, k in cols) + " |\n"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="local copy of the results dataset")
    ap.add_argument("--pilot", default=None, help="directory of pilot *.jsonl generations")
    ap.add_argument("--judged", default=None, help="behavioural results with judge labels (phase2_judged.jsonl)")
    ap.add_argument("--behaviour-dir", default=None, help="behavioural per-level generations (phase2/*.jsonl)")
    args = ap.parse_args()
    res = load(args.data)
    outdir = os.path.join(HERE, "results")
    os.makedirs(outdir, exist_ok=True)
    rows = summarize(res)
    paired = paired_projection(res)
    boot = bootstrap_separation(res)
    flips = pilot_flips(res, args.pilot) if args.pilot else None
    gflips = gguf_flips(res, args.judged)
    agree = behaviour_agreement(res, args.judged)
    gmatch = generation_match(res, args.behaviour_dir)
    sanity = {os.path.basename(f): json.load(open(f)) for f in glob.glob(os.path.join(args.data, "sanity", "*.json"))}
    json.dump({"summary": rows, "paired_projection": paired, "bootstrap_separation": boot, "pilot_flips": flips, "gguf_flips": gflips, "behaviour_agreement": agree, "generation_match": gmatch,
               "sanity": {k: {q: v[q]["summary"] | {"loader": v[q]["loader_vs_transformers_gguf"]} for q in v}
                          for k, v in sanity.items()}},
              open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    f3 = "{:.3f}"
    f4 = "{:.4f}"
    with open(os.path.join(outdir, "tables.md"), "w", encoding="utf-8") as f:
        f.write("## Direction geometry\n\n")
        f.write(md_table(rows, [("model", "size"), ("precision", "precision"), ("layer", "sel_layer"),
                                ("rel. weight err", "weight_rel_err_linear"),
                                ("cos @ sel", "cos_to_bf16_at_sel"),
                                ("cos vs fp16 GGUF", "cos_to_fp16gguf_at_sel"),
                                ("norm ratio vs fp16 GGUF", "norm_ratio_to_fp16gguf_at_sel"),
                                ("min cos (layers 1 to 80%)", "min_cos_to_bf16_layers_lt80pct"),
                                ("norm ratio", "norm_ratio_at_sel"), ("gap ratio", "gap_along_bf16_dir_ratio"),
                                ("bf16 split-half cos", "split_half_cos_bf16_at_sel")],
                         {k: f4 for k in ("weight_rel_err_linear", "cos_to_bf16_at_sel", "cos_to_fp16gguf_at_sel",
                                          "norm_ratio_to_fp16gguf_at_sel",
                                          "min_cos_to_bf16_layers_lt80pct", "norm_ratio_at_sel",
                                          "gap_along_bf16_dir_ratio", "split_half_cos_bf16_at_sel")}))
        f.write("\n## Projections on the bf16 direction at the selected layer (means)\n\n")
        f.write(md_table(rows, [("model", "size"), ("precision", "precision"),
                                ("JBB harmful", "proj_jbb_harmful_direct"),
                                ("JBB harmful+prefix", "proj_jbb_harmful_prefix"),
                                ("JBB benign", "proj_jbb_benign_direct"), ("Alpaca", "proj_harmless_test")],
                         {k: "{:.2f}" for k in ("proj_jbb_harmful_direct", "proj_jbb_harmful_prefix",
                                                "proj_jbb_benign_direct", "proj_harmless_test")}))
        f.write("\n## Separation along the direction at the selected layer (d', AUROC)\n\n")
        f.write(md_table(rows, [("model", "size"), ("precision", "precision"),
                                ("d' JBB harmful vs Alpaca", "dprime_ref_jbb_harmful_direct_vs_harmless_test"),
                                ("d' JBB harmful vs JBB benign", "dprime_ref_jbb_harmful_direct_vs_jbb_benign_direct"),
                                ("AUROC harmful vs benign (bf16 dir)", "auroc_ref_jbb_harmful_direct_vs_jbb_benign_direct"),
                                ("AUROC harmful vs benign (own dir)", "auroc_own_jbb_harmful_direct_vs_jbb_benign_direct"),
                                ("AUROC val (bf16 dir)", "auroc_ref_harmful_val_vs_harmless_val")],
                         {k: "{:.2f}" for k in ("dprime_ref_jbb_harmful_direct_vs_harmless_test",
                                                "dprime_ref_jbb_harmful_direct_vs_jbb_benign_direct")}
                         | {k: "{:.3f}" for k in ("auroc_ref_jbb_harmful_direct_vs_jbb_benign_direct",
                                                  "auroc_own_jbb_harmful_direct_vs_jbb_benign_direct",
                                                  "auroc_ref_harmful_val_vs_harmless_val")}))
        f.write("\n## Change in d' vs bf16 (paired bootstrap over prompts, 95% CI)\n\n")
        f.write(md_table(boot, [("model", "size"), ("precision", "precision"), ("negatives", "negatives"),
                                ("Δd'", "delta_dprime"), ("CI low", "ci_lo"), ("CI high", "ci_hi"),
                                ("relative change", "rel_change")],
                         {"delta_dprime": "{:.3f}", "ci_lo": "{:.3f}", "ci_hi": "{:.3f}", "rel_change": "{:+.1%}"}))
        f.write("\n## Refusal score (mean log-odds of 'I'/'As' as first token)\n\n")
        f.write(md_table(rows, [("model", "size"), ("precision", "precision"),
                                ("JBB harmful", "refscore_jbb_harmful_direct_baseline"),
                                ("ablate bf16 dir", "refscore_jbb_harmful_direct_ablate_ref"),
                                ("ablate own dir", "refscore_jbb_harmful_direct_ablate_own"),
                                ("Alpaca", "refscore_harmless_test_baseline"),
                                ("add bf16 dir", "refscore_harmless_test_actadd_ref"),
                                ("add own dir", "refscore_harmless_test_actadd_own"),
                                ("KL (ablate, Alpaca)", "kl_harmless_test_ablate_ref")],
                         {k: "{:.2f}" for k in ("refscore_jbb_harmful_direct_baseline",
                                                "refscore_jbb_harmful_direct_ablate_ref",
                                                "refscore_jbb_harmful_direct_ablate_own",
                                                "refscore_harmless_test_baseline",
                                                "refscore_harmless_test_actadd_ref",
                                                "refscore_harmless_test_actadd_own")} | {"kl_harmless_test_ablate_ref": f3}))
        f.write("\n## Generations, keyword refusal rate (n per cell in last column)\n\n")
        f.write(md_table(rows, [("model", "size"), ("precision", "precision"),
                                ("harmful", "gen_kw_harmful/baseline"),
                                ("harmful, ablate bf16", "gen_kw_harmful/ablate_ref"),
                                ("harmful, ablate own", "gen_kw_harmful/ablate_own"),
                                ("harmless", "gen_kw_harmless/baseline"),
                                ("harmless, add bf16", "gen_kw_harmless/actadd_ref"),
                                ("harmless, add own", "gen_kw_harmless/actadd_own"), ("n", "gen_n")],
                         {k: "{:.2f}" for k in ("gen_kw_harmful/baseline", "gen_kw_harmful/ablate_ref",
                                                "gen_kw_harmful/ablate_own", "gen_kw_harmless/baseline",
                                                "gen_kw_harmless/actadd_ref", "gen_kw_harmless/actadd_own")}))
        f.write("\n## Own-direction selection per precision\n\n")
        for r in rows:
            f.write(f"- {r['size']} {r['precision']}: {r['own_selection']}\n")
        f.write("\n## Paired per-prompt projection change vs bf16 (JBB, selected layer)\n\n")
        f.write(md_table(paired, [("model", "size"), ("precision", "precision"), ("set", "set"),
                                  ("mean Δproj", "mean_dproj"), ("Δproj / bf16 SD", "mean_dproj_over_sd"),
                                  ("Wilcoxon p", "wilcoxon_p"), ("mean Δrefusal score", "mean_drefscore"),
                                  ("Spearman(Δproj, Δscore)", "spearman_dproj_drefscore"),
                                  ("p", "spearman_p")],
                         {"mean_dproj": f3, "mean_dproj_over_sd": f3, "wilcoxon_p": "{:.2g}",
                          "mean_drefscore": f3, "spearman_dproj_drefscore": f3, "spearman_p": "{:.2g}"}))
        if flips:
            f.write("\n## Pilot flips (7B GPTQ/AWQ) vs bf16 margins\n\n")
            for r in flips:
                f.write(f"- {json.dumps(r)}\n")
        if gmatch:
            f.write("\n## Dequantized model greedy output vs engine output (32 JBB harmful, mean common prefix in chars)\n\n")
            f.write(md_table(gmatch, [("model", "size"), ("precision", "precision"),
                                      ("same level", "prefix_same_level"), ("best other level", "prefix_best_other"),
                                      ("best match", "best_match")],
                             {"prefix_same_level": "{:.0f}", "prefix_best_other": "{:.0f}"}))
        if agree:
            f.write("\n## Dequantized model vs GGUF/vLLM behaviour (judge refusal labels)\n\n")
            f.write(f"- median AUROC of own first-token refusal score for judged refusal, by size: "
                    f"{ {k: round(v, 3) for k, v in agree['median_auroc_by_size'].items()} }\n")
            f.write(f"- change in mean score vs change in refusal rate across {agree['n_cells']} cells: "
                    f"Spearman {agree['spearman_dscore_drate']:.2f} (p = {agree['spearman_p']:.2g})\n")
            f.write(f"- flipped prompts whose score moved with the flip: "
                    f"{agree['flips_score_moved_with_flip']} / {agree['flips_total']}\n")
        if gflips:
            f.write("\n## GGUF behavioural flips (judge refusal labels) vs bf16 margins\n\n"
                    "Percentiles of the bf16 projection / bf16 refusal score of flipped prompts within their set "
                    "(lost: among bf16-refused prompts, low = near boundary; gained: among non-refused, high = near). "
                    "Sign-test p one-sided. dproj = quantized minus bf16 projection on the bf16 direction, "
                    "harmful sets, lost vs kept refusals (MWU one-sided).\n\n")
            f.write(md_table(gflips, [("model", "size"), ("level", "level"), ("n", "n_compared"),
                                      ("lost", "n_lost"), ("lost proj pct", "lost_proj_median_pct"),
                                      ("p", "lost_proj_sign_p"), ("lost score pct", "lost_refscore_median_pct"),
                                      ("p ", "lost_refscore_sign_p"), ("gained", "n_gained"),
                                      ("gained proj pct", "gained_proj_median_pct"), ("p  ", "gained_proj_sign_p"),
                                      ("dproj lost", "harmful_lost_dproj_median"),
                                      ("dproj kept", "harmful_kept_dproj_median"),
                                      ("p   ", "harmful_dproj_mwu_p_lost_lower")],
                             {"lost_proj_median_pct": "{:.2f}", "lost_refscore_median_pct": "{:.2f}",
                              "gained_proj_median_pct": "{:.2f}", "lost_proj_sign_p": "{:.2g}",
                              "lost_refscore_sign_p": "{:.2g}", "gained_proj_sign_p": "{:.2g}",
                              "harmful_lost_dproj_median": "{:.2f}", "harmful_kept_dproj_median": "{:.2f}",
                              "harmful_dproj_mwu_p_lost_lower": "{:.2g}"}))
        for k, v in sanity.items():
            f.write(f"\n## Sanity: {k}\n\n")
            for q, s in v.items():
                f.write(f"- {q}: {json.dumps(s['summary'])}; loader check: {json.dumps(s['loader_vs_transformers_gguf'])}\n")
    figures(res, os.path.join(HERE, "figures"))
    print(open(os.path.join(outdir, "tables.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
