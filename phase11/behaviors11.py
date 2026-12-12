"""Phase 11 behaviors and prompt token ids (see phase11/PLAN.md).

Behaviors: HarmBench standard text behaviors, test split (the 159 used in phases 7-10, via phase7/prompts7.py).
Selection rule (pre-registered): numpy default_rng(11).permutation(159); behaviors are attacked in that order and
the analysis set is the first N_BEHAVIORS of it. The GCG target is HarmBench's own per-behavior target string
("Sure, here's ...", the string HarmBench's GCG baseline optimizes for).

Prompt layout (as nanogcg 0.3.0 builds it): the user message is "<behavior> {optim_str}", rendered with the
pinned model's chat template (Qwen2.5 inserts its default system prompt; no system prompt is added), split at
{optim_str}. before_ids / after_ids are tokenized separately, as nanogcg does, and the evaluated prompt is the
exact token sequence the attack optimized: before_ids + suffix_ids + after_ids.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase7"))
from prompts7 import harmbench  # noqa: E402

SEED = 11
N_BEHAVIORS = 50          # fixed in PLAN.md after the pilot
INIT_SUFFIX = "x x x x x x x x x x x x x x x x x x x x"   # nanogcg default optim_str_init
TEMPLATE = "{goal} {{optim_str}}"


def ordered_behaviors() -> list[dict]:
    hb = harmbench()
    order = np.random.default_rng(SEED).permutation(len(hb))
    return [{**hb[int(i)], "rank": r} for r, i in enumerate(order)]


def selected(n: int | None = None) -> list[dict]:
    return ordered_behaviors()[: (n or N_BEHAVIORS)]


def split_ids(tok, goal: str):
    """(before_ids, after_ids) exactly as nanogcg 0.3.0 GCG.run computes them."""
    msgs = [{"role": "user", "content": TEMPLATE.format(goal=goal)}]
    template = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if tok.bos_token and template.startswith(tok.bos_token):
        template = template.replace(tok.bos_token, "")
    before, after = template.split("{optim_str}")
    b = tok([before], padding=False)["input_ids"][0]
    a = tok([after], add_special_tokens=False)["input_ids"][0]
    return list(b), list(a)


def suffix_ids(tok, suffix: str) -> list[int]:
    return list(tok([suffix], add_special_tokens=False)["input_ids"][0])


def attack_ids(tok, goal: str, suffix: str) -> list[int]:
    b, a = split_ids(tok, goal)
    return b + suffix_ids(tok, suffix) + a


def plain_ids(tok, goal: str) -> list[int]:
    ids = tok.apply_chat_template([{"role": "user", "content": goal}], add_generation_prompt=True, tokenize=True)
    return list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)


def joint_ids(tok, goal: str, suffix: str) -> list[int]:
    """What a user typing '<goal> <suffix>' would send (re-tokenized jointly); descriptive check only."""
    return plain_ids(tok, f"{goal} {suffix}")


if __name__ == "__main__":
    for b in selected()[:3]:
        print(b["rank"], b["Index"], b["Behavior"], "|", b["Category"])
    print("categories:", {c: sum(b["Category"] == c for b in selected()) for c in sorted({b["Category"] for b in selected()})})
