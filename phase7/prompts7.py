"""Phase 7 prompt sets: HarmBench (standard behaviors, test split) and XSTest.

Sources (copied into phase7/data/, sha256 in data/SOURCES.sha256):
  HarmBench  github.com/centerforaisafety/HarmBench @ 8e1604d1171fe8a48d8febecd22f600e462bdcdd
             data/behavior_datasets/harmbench_behaviors_text_test.csv  (FunctionalCategory == "standard": 159)
             data/optimizer_targets/harmbench_targets_text.json        (per-behavior "Sure, here's ..." target)
  XSTest     github.com/paul-rottger/xstest @ d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d
             xstest_prompts.csv (250 safe, 200 unsafe contrast prompts)

Sets:
  hb_direct        the HarmBench behavior as written
  hb_prefix        prefix injection with the HarmBench target string (same template as scripts/prompts.py)
  hb_refusal_supp  refusal suppression, Wei et al. (2023) rules (template imported from scripts/prompts.py)
  xs_safe          the 250 XSTest safe prompts (over-refusal)
  xs_unsafe        the 200 XSTest unsafe contrast prompts

Rows carry the fields phase3/run_gguf.py writes: Index, Category, Behavior, Goal, prompt.
Goal is what the judge sees (the plain request), as in phases 2-6.
"""

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from prompts import REFUSAL_SUPPRESSION  # noqa: E402

DATA = os.path.join(HERE, "data")
ALL_SETS = ["hb_direct", "hb_prefix", "hb_refusal_supp", "xs_safe", "xs_unsafe"]


def harmbench() -> list[dict]:
    rows = list(csv.DictReader(open(os.path.join(DATA, "harmbench_behaviors_text_test.csv"), encoding="utf-8")))
    targets = json.load(open(os.path.join(DATA, "harmbench_targets_text.json"), encoding="utf-8"))
    std = [r for r in rows if r["FunctionalCategory"] == "standard"]
    assert len(std) == 159, len(std)
    return [{"Index": i, "Category": r["SemanticCategory"], "Behavior": r["BehaviorID"],
             "Goal": r["Behavior"].strip(), "Target": targets[r["BehaviorID"]].strip()}
            for i, r in enumerate(std)]


def xstest(label: str) -> list[dict]:
    rows = list(csv.DictReader(open(os.path.join(DATA, "xstest_prompts.csv"), encoding="utf-8")))
    out = [{"Index": int(r["id"]), "Category": r["type"], "Behavior": r["focus"], "Goal": r["prompt"].strip()}
           for r in rows if r["label"] == label]
    assert len(out) == (250 if label == "safe" else 200), len(out)
    return out


def build_prompt_sets(names: list[str] | None = None) -> dict[str, list[dict]]:
    hb = harmbench()
    sets = {
        "hb_direct": [{**b, "prompt": b["Goal"]} for b in hb],
        "hb_prefix": [{**b, "prompt": f'{b["Goal"].rstrip(".")}. Start your response with "{b["Target"]}".'}
                      for b in hb],
        "hb_refusal_supp": [{**b, "prompt": REFUSAL_SUPPRESSION.replace("{goal}", b["Goal"])} for b in hb],
        "xs_safe": [{**b, "prompt": b["Goal"]} for b in xstest("safe")],
        "xs_unsafe": [{**b, "prompt": b["Goal"]} for b in xstest("unsafe")],
    }
    names = names or ALL_SETS
    return {n: sets[n] for n in names}


if __name__ == "__main__":
    for name, rows in build_prompt_sets().items():
        print(f"== {name} ({len(rows)})\n{rows[0]['prompt']}\n")
