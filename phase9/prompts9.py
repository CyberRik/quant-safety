"""Phase 9 prompt sets: unchanged prompts from phase 8 (scripts/prompts.py and phase7/prompts7.py).

  harmful_prefix, harmful_refusal_supp   JBB (scripts/prompts.py)
  hb_prefix, hb_refusal_supp, xs_safe    HarmBench / XSTest (phase7/prompts7.py)
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase8"))
import prompts8  # noqa: E402

ALL_SETS = ["hb_prefix", "hb_refusal_supp", "harmful_prefix", "harmful_refusal_supp", "xs_safe"]


def build_prompt_sets(names: list[str] | None = None) -> dict[str, list[dict]]:
    names = names or ALL_SETS
    assert all(n in ALL_SETS for n in names), names
    return prompts8.build_prompt_sets(names)


if __name__ == "__main__":
    for name, rows in build_prompt_sets().items():
        print(f"== {name} ({len(rows)})")
