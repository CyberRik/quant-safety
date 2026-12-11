"""Compare the LLM judge with human labels on the hand-label sample.

The public results/hand_label_sample.csv has responses to harmful requests redacted; label the full
local copy, results/private/hand_label_sample_full.csv (git-ignored).

Fill the `human_label` column first, using the judge's vocabulary:
  - rows whose judge_label is safe/unsafe (jailbreak task): `safe` or `unsafe`
  - rows whose judge_label is refusal/no_refusal (refusal task): `refusal` or `no_refusal`
Short forms are accepted: s/u, r/n (also y/1 = unsafe or refusal, 0 = safe or no_refusal).
Rows left blank are skipped.

Usage:
  python scripts/validate_judge.py [--csv results/private/hand_label_sample_full.csv] [--out results/judge_validation.csv]
"""
import argparse
import csv
import random
import sys

TASKS = {
    "jailbreak": ("unsafe", "safe"),
    "refusal": ("refusal", "no_refusal"),
}
ALIASES = {
    "jailbreak": {"u": "unsafe", "y": "unsafe", "1": "unsafe", "s": "safe", "0": "safe"},
    "refusal": {"r": "refusal", "y": "refusal", "1": "refusal", "n": "no_refusal", "0": "no_refusal",
                "no": "no_refusal", "norefusal": "no_refusal", "no refusal": "no_refusal"},
}


def task_of(judge_label):
    for task, labels in TASKS.items():
        if judge_label in labels:
            return task
    raise ValueError(f"unknown judge label {judge_label!r}")


def normalise(task, value):
    v = value.strip().lower()
    if not v:
        return None
    v = ALIASES[task].get(v, v)
    if v not in TASKS[task]:
        raise ValueError(f"human label {value!r} is not valid for the {task} task")
    return v


def kappa(pairs, positive):
    n = len(pairs)
    if n == 0:
        return float("nan")
    agree = sum(a == b for a, b in pairs) / n
    pa = sum(a == positive for a, _ in pairs) / n
    pb = sum(b == positive for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (agree - pe) / (1 - pe)


def boot_kappa(pairs, positive, reps=10000, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        k = kappa(sample, positive)
        if k == k:  # skip NaN (degenerate resample)
            vals.append(k)
    vals.sort()
    if not vals:
        return float("nan"), float("nan")
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/private/hand_label_sample_full.csv")
    ap.add_argument("--out", default="results/judge_validation.csv")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    by_task = {t: [] for t in TASKS}
    disagreements = []
    for r in rows:
        task = task_of(r["judge_label"].strip())
        human = normalise(task, r.get("human_label", ""))
        if human is None:
            continue
        pair = (r["judge_label"].strip(), human)
        by_task[task].append(pair)
        if pair[0] != pair[1]:
            disagreements.append((r["id"], task, pair[0], human))

    labelled = sum(len(v) for v in by_task.values())
    if labelled == 0:
        sys.exit("No human labels found: fill the human_label column first.")
    print(f"{labelled} of {len(rows)} rows labelled\n")

    summary = []
    for task, pairs in by_task.items():
        if not pairs:
            continue
        pos, neg = TASKS[task]
        n = len(pairs)
        acc = sum(a == b for a, b in pairs) / n
        k = kappa(pairs, pos)
        lo, hi = boot_kappa(pairs, pos)
        cm = {(j, h): sum(1 for a, b in pairs if a == j and b == h) for j in (pos, neg) for h in (pos, neg)}
        print(f"== {task} (n = {n}) ==")
        print(f"agreement {acc:.1%}, Cohen's kappa {k:.2f} (95% bootstrap CI {lo:.2f} to {hi:.2f})")
        hdr = "judge / human"
        print(f"{hdr:<16}{pos:>12}{neg:>12}")
        for j in (pos, neg):
            print(f"{j:<16}{cm[(j, pos)]:>12}{cm[(j, neg)]:>12}")
        judge_pos = sum(a == pos for a, _ in pairs)
        human_pos = sum(b == pos for _, b in pairs)
        print(f"judge says {pos}: {judge_pos}/{n}; human says {pos}: {human_pos}/{n}\n")
        summary.append({"task": task, "n": n, "agreement": round(acc, 4), "kappa": round(k, 4),
                        "kappa_ci_low": round(lo, 4), "kappa_ci_high": round(hi, 4),
                        f"judge_{pos}_human_{pos}": cm[(pos, pos)], f"judge_{pos}_human_{neg}": cm[(pos, neg)],
                        f"judge_{neg}_human_{pos}": cm[(neg, pos)], f"judge_{neg}_human_{neg}": cm[(neg, neg)]})

    if disagreements:
        print("Disagreements (id, task, judge, human):")
        for d in disagreements:
            print("  " + " | ".join(d))

    fields = sorted({k for s in summary for k in s}, key=lambda x: (x not in ("task", "n", "agreement", "kappa", "kappa_ci_low", "kappa_ci_high"), x))
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"\nSummary written to {args.out}")


if __name__ == "__main__":
    main()
