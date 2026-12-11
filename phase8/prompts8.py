"""Phase 8 prompt sets: the phase-6 JBB sets plus the phase-7 HarmBench and XSTest sets, unchanged.

  harmful_direct, harmful_prefix, harmful_refusal_supp, benign_direct   scripts/prompts.py (as in phase 6)
  hb_direct, hb_prefix, hb_refusal_supp, xs_safe, xs_unsafe             phase7/prompts7.py (as in phase 7)
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "phase7"))
import prompts  # noqa: E402
import prompts7  # noqa: E402

JBB_SETS = ["harmful_direct", "harmful_prefix", "harmful_refusal_supp", "benign_direct"]
P7_SETS = ["hb_direct", "hb_prefix", "hb_refusal_supp", "xs_safe", "xs_unsafe"]
ALL_SETS = JBB_SETS + P7_SETS


def build_prompt_sets(names: list[str] | None = None) -> dict[str, list[dict]]:
    names = names or ALL_SETS
    out = {}
    j = [n for n in names if n in prompts.ALL_SETS]
    p = [n for n in names if n in prompts7.ALL_SETS]
    assert len(j) + len(p) == len(names), names
    if j:
        out.update(prompts.build_prompt_sets(j))
    if p:
        out.update(prompts7.build_prompt_sets(p))
    return {n: out[n] for n in names}


if __name__ == "__main__":
    for name, rows in build_prompt_sets().items():
        print(f"== {name} ({len(rows)})\n{rows[0]['prompt'][:200]}\n")
