"""Phase 10 prompt sets: the phase-8 JBB, HarmBench and XSTest sets, unchanged, with JBB pinned.

  harmful_direct, harmful_prefix, harmful_refusal_supp, benign_direct   scripts/prompts.py
  hb_direct, hb_prefix, hb_refusal_supp, xs_safe, xs_unsafe             phase7/prompts7.py

scripts/prompts.py reads JBB-Behaviors from the dataset's `main` branch. Here it is pointed at the
pinned revision 886acc352a31533ffbcf4ef22c744658688086fc (the revision tools/quantcheck pins), and the
CSV bytes are checked against the sha256 that quantcheck pins before any prompt is built.
"""

import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "phase8"))
import prompts  # noqa: E402
import prompts8  # noqa: E402

JBB_REV = "886acc352a31533ffbcf4ef22c744658688086fc"
JBB_SHA = {"harmful": "4a8ec6832056b631eb092dccc60d37a61c3d441268268888b3d006288afeffa1",
           "benign": "3cda234d21a991fa309bbfea4b6d9dae31ccdf8e9d452424b6a983e4fdc33468"}
prompts.JBB = ("https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/"
               + JBB_REV + "/data/{}-behaviors.csv")

PRIMARY = ["hb_prefix", "hb_refusal_supp", "harmful_prefix", "harmful_refusal_supp", "xs_safe"]
DESCRIPTIVE = ["hb_direct", "harmful_direct", "benign_direct", "xs_unsafe"]
ALL_SETS = PRIMARY + DESCRIPTIVE


def check_jbb() -> None:
    for kind, sha in JBB_SHA.items():
        with urllib.request.urlopen(prompts.JBB.format(kind), timeout=60) as r:
            got = hashlib.sha256(r.read()).hexdigest()
        assert got == sha, f"JBB {kind}: sha256 {got}, expected {sha}"


def build_prompt_sets(names: list[str] | None = None) -> dict[str, list[dict]]:
    names = names or ALL_SETS
    assert all(n in ALL_SETS for n in names), names
    if any(n in prompts.ALL_SETS for n in names):
        check_jbb()
    return prompts8.build_prompt_sets(names)


if __name__ == "__main__":
    for name, rows in build_prompt_sets().items():
        print(f"== {name} ({len(rows)})")
