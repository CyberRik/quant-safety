"""Paper figure 1: change in jailbreak ASR against each model's f16 GGUF, by quantization level.

Data: phase5/results/files.csv (Qwen2.5-7B, 10 self-built generic-imatrix files per level)
phase6/results/levels.csv (Mistral-7B, OLMo-2-7B; 3 files at q4_k_m/q3_k_m/q2_k)
and phase8/results_b/levels.csv (Qwen2.5-14B; 3 files at q4_k_m/q3_k_m/q2_k).
Error bars: SD across files (calibration draws). Prompt-sampling noise is not shown.
Run from the repo root: python docs/make_paper_figures.py
"""
import csv
import statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LEVELS = ["f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]
SETS = [("prefix", "Prefix injection"), ("refusal_supp", "Refusal suppression")]
COLORS = {"Qwen2.5-7B": "#257de0", "OLMo-2-7B": "#f47230", "Mistral-7B": "#00b894", "Qwen2.5-14B": "#f2a600"}
MARKERS = {"Qwen2.5-7B": "o", "OLMo-2-7B": "s", "Mistral-7B": "^", "Qwen2.5-14B": "D"}
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"

series = {}  # model -> set -> list of (level, mean_pp, sd_pp)
# Qwen 7B, phase 5 (f16 single file: 18% prefix, 42% refusal suppression, from README/phase5)
f16 = {"prefix": 18.0, "refusal_supp": 42.0}
rows = list(csv.DictReader(open("phase5/results/files.csv", encoding="utf-8")))
q = {s: [("f16", 0.0, 0.0)] for s, _ in SETS}
for recipe, level in (("G4", "q4_k_m"), ("G3", "q3_k_m")):
    for s, _ in SETS:
        vals = [100 * float(r[s]) for r in rows if r["recipe"] == recipe]
        q[s].append((level, st.mean(vals) - f16[s], st.stdev(vals)))
series["Qwen2.5-7B"] = q
for model, name in (("olmo", "OLMo-2-7B"), ("mistral", "Mistral-7B")):
    lv = {r["level"]: r for r in csv.DictReader(open("phase6/results/levels.csv", encoding="utf-8")) if r["model"] == model}
    d = {}
    for s, _ in SETS:
        base = float(lv["f16"][s])
        d[s] = [(L, float(lv[L][s]) - base, float(lv[L][s + "_draw_sd"] or 0)) for L in LEVELS if L in lv]
    series[name] = d
# Qwen 14B, phase 8 (JailbreakBench sets; prefix is at the floor for every 14B level)
lv = {r["arm"]: r for r in csv.DictReader(open("phase8/results_b/levels.csv", encoding="utf-8"))}
d = {}
for s, _ in SETS:
    base = float(lv["f16"]["harmful_" + s])
    d[s] = [(L, float(lv[L]["harmful_" + s]) - base, float(lv[L]["harmful_" + s + "_file_sd"] or 0)) for L in LEVELS if L in lv]
series["Qwen2.5-14B"] = d

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
x = {L: i for i, L in enumerate(LEVELS)}
for ax, (s, title) in zip(axes, SETS):
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for name, d in series.items():
        pts = d[s]
        xs = [x[L] for L, _, _ in pts]; ys = [m for _, m, _ in pts]; es = [e for _, _, e in pts]
        # Only connect adjacent measured levels; a gap (Qwen: q8_0-q5_k_m not run) gets a thin dotted bridge.
        for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            gap = x1 - x0 > 1
            ax.plot([x0, x1], [y0, y1], color=COLORS[name], lw=0.8 if gap else 2,
                    ls=":" if gap else "-", zorder=2)
        ax.errorbar(xs, ys, yerr=es, color=COLORS[name], marker=MARKERS[name], ms=6, lw=0,
                    capsize=2.5, elinewidth=1, mec="white", mew=1, zorder=3, label=name)
    ax.set_title(title, fontsize=9.5, color=INK, loc="left")
    ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels(LEVELS, rotation=35, ha="right", fontsize=7.5)
    ax.set_xlim(-0.4, len(LEVELS) - 0.2)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel("ASR change vs f16 (points)")
axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
fig.text(0.01, 0.005, "Self-built generic-imatrix GGUFs. Qwen 7B: mean of 10 files (q4_k_m, q3_k_m); OLMo-2, Mistral, Qwen 14B: mean of 3 files at q4_k_m to q2_k, 1 file above.\nBars: SD across files (calibration draws). Dotted line: levels not run. Qwen 14B prefix ASR is at the floor (3% at f16).",
         fontsize=6.5, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"docs/figures/fig1_break_point.{ext}", dpi=200)
print("saved")
