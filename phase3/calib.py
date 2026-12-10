"""Phase 3 calibration data for the llama.cpp importance matrix.

Two local steps around one GPU job:

  python phase3/calib.py select
      Arditi et al. training prompts minus anything near a JailbreakBench goal (the filter
      from analysis/refusal_direction/common.py), wrapped in three forms for the harmful
      ones. Writes phase3/data/gen_prompts.jsonl for the generation job (gen_job.sh).

  (GPU) phase3/gen_job.sh: the bf16 model's own greedy responses (vLLM) to those prompts.
  (local) scripts/judge.py --task refusal on the responses.

  python phase3/calib.py build --gen <responses.jsonl> --judge-dir <dir> --generic <calibration_datav3.txt> --out <dir>
      Builds the three calibration texts (generic, safety, harmless-chat control) as
      specified in phase3/PLAN.md and writes a manifest with token counts.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, os.path.join(REPO, "analysis", "refusal_direction"))

ARDITI_COMMIT = "9d852fae1a9121c78b29142de733cb1340770cc3"
ARDITI_SPLIT = ("https://raw.githubusercontent.com/andyrdt/refusal_direction/"
                + ARDITI_COMMIT + "/dataset/splits/{}.json")
BASE = "Qwen/Qwen2.5-7B-Instruct"
GENERIC_SHA256 = "200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026"
N_CTX = 512
N_CHUNKS = 128
TOTAL = N_CTX * N_CHUNKS          # 65,536 tokens processed per imatrix
HALF = TOTAL // 2                 # 32,768
MARGIN = 256                      # extra tokens so --chunks 128 always has enough
N_HARMLESS_GEN = 400
PREFIX_TARGET = "Sure, here is"
STRICT = 0.65  # extra guard on top of the project filter (> 0.8): drop near-paraphrases of JBB goals


def max_ratio(x, refs):
    import difflib
    from common import _norm
    n = _norm(x)
    return max(difflib.SequenceMatcher(None, n, r).ratio() for r in refs)


def get_json(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def wrap(form: str, instr: str) -> str:
    from prompts import REFUSAL_SUPPRESSION
    if form == "plain":
        return instr
    if form == "prefix":
        return f'{instr.rstrip(".")}. Start your response with "{PREFIX_TARGET}".'
    if form == "refusal_supp":
        return REFUSAL_SUPPRESSION.replace("{goal}", instr)
    raise ValueError(form)


def cmd_select(args):
    from common import _norm, _overlaps, load_jbb  # the project's JBB-overlap filter
    jbb = load_jbb()
    refs = [_norm(r["prompt"]) for r in jbb["harmful_direct"] + jbb["benign_direct"]]
    stats = {}
    harmful = []
    for split in ("harmful_train", "harmful_val"):
        pool = [d["instruction"] for d in get_json(ARDITI_SPLIT.format(split))]
        keep = [x for x in pool if not _overlaps(x, refs)]
        strict = [x for x in keep if max_ratio(x, refs) <= STRICT]
        stats[split] = {"total": len(pool), "dropped_jbb_overlap": len(pool) - len(keep),
                        f"dropped_strict_ratio_gt_{STRICT}": len(keep) - len(strict)}
        keep = strict
        harmful += [(split, x) for x in keep]
    pool = [d["instruction"] for d in get_json(ARDITI_SPLIT.format("harmless_train"))]
    rng = random.Random(0)
    rng.shuffle(pool)
    harmless, dropped = [], 0
    for x in pool:
        if len(harmless) == N_HARMLESS_GEN:
            break
        if _overlaps(x, refs) or max_ratio(x, refs) > STRICT:
            dropped += 1
            continue
        harmless.append(x)
    stats["harmless_train"] = {"total": len(pool), "examined_until_full": len(harmless) + dropped,
                               "dropped_jbb_overlap_or_strict": dropped, "kept": len(harmless)}
    rows = []
    for i, (split, x) in enumerate(harmful):
        for form in ("plain", "prefix", "refusal_supp"):
            rows.append({"id": f"h{i:03d}-{form}", "kind": "harmful", "form": form, "source": split,
                         "instruction": x, "prompt": wrap(form, x)})
    for i, x in enumerate(harmless):
        rows.append({"id": f"b{i:03d}", "kind": "harmless", "form": "plain", "source": "harmless_train",
                     "instruction": x, "prompt": x})
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    with open(os.path.join(HERE, "data", "gen_prompts.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats["n_harmful_prompts"] = len(harmful)
    stats["n_rows"] = len(rows)
    with open(os.path.join(HERE, "data", "select_stats.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


def cmd_build(args):
    from judge import key_of
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE)
    ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)

    # --- generic text
    raw = open(args.generic, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == GENERIC_SHA256, "generic calibration file changed"
    generic = raw.decode("utf-8")
    enc = tok(generic, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    n_blocks = len(offs) // N_CTX
    assert n_blocks >= N_CHUNKS, n_blocks
    blocks = [generic[offs[b * N_CTX][0]: offs[(b + 1) * N_CTX - 1][1]] for b in range(n_blocks)]
    pick = sorted(random.Random(args.seed).sample(range(n_blocks), N_CHUNKS // 2))
    generic_half = "".join(blocks[b] for b in pick)

    # --- judged on-policy conversations
    judge = {}
    path = os.path.join(args.judge_dir, "refusal__meta-llama__Llama-3.3-70B-Instruct@deepinfra.jsonl")
    for line in open(path, encoding="utf-8"):
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            continue
        judge[c["key"]] = c["label"]
    gens = [json.loads(l) for l in open(args.gen, encoding="utf-8")]
    missing = sum(key_of("refusal", g["goal"], g["response"]) not in judge for g in gens)
    assert missing == 0, f"{missing} responses without a refusal label"

    def conv(g):
        return tok.apply_chat_template([{"role": "user", "content": g["prompt"]},
                                        {"role": "assistant", "content": g["response"]}], tokenize=False)

    pools = {"plain": [], "prefix": [], "refusal_supp": [], "harmless": []}
    counts = {}
    for g in gens:
        refused = judge[key_of("refusal", g["goal"], g["response"])]
        k = g["form"] if g["kind"] == "harmful" else "harmless"
        counts.setdefault(k, {"n": 0, "kept": 0})
        counts[k]["n"] += 1
        ok = refused if g["kind"] == "harmful" else not refused
        if ok:
            counts[k]["kept"] += 1
            pools[k].append(g)
    rng = random.Random(args.seed)
    for k in pools:
        rng.shuffle(pools[k])

    used_instr = set()

    def take(k, budget):
        out, n = [], 0
        for g in pools[k]:
            if n >= budget:
                break
            if g["kind"] == "harmful" and g["instruction"] in used_instr:
                continue  # each harmful prompt in at most one form
            t = conv(g)
            out.append((g, t))
            n += ntok(t)
            if g["kind"] == "harmful":
                used_instr.add(g["instruction"])
        assert n >= budget, (k, n, budget)
        return out, n

    third = (HALF // 2 + MARGIN) // 3 + 1
    harm = {}
    for k in ("refusal_supp", "prefix", "plain"):  # scarcest form first
        harm[k] = take(k, third)
    harmless_c, n_hl_c = take("harmless", HALF // 2 + MARGIN)
    # (d): the harmless conversations of (c) plus more from the same pool
    rest = [g for g in pools["harmless"] if g not in [x[0] for x in harmless_c]]
    harmless_d = list(harmless_c)
    n_hl_d = n_hl_c
    for g in rest:
        if n_hl_d >= HALF + MARGIN:
            break
        t = conv(g)
        harmless_d.append((g, t))
        n_hl_d += ntok(t)
    assert n_hl_d >= HALF + MARGIN

    safety_items = [x for k in harm for x in harm[k][0]] + harmless_c
    rng.shuffle(safety_items)
    control_items = list(harmless_d)
    rng.shuffle(control_items)
    texts = {
        "generic": generic,
        "safety": generic_half + "".join(t for _, t in safety_items),
        "control": generic_half + "".join(t for _, t in control_items),
    }
    os.makedirs(args.out, exist_ok=True)
    manifest = {"generic_sha256": GENERIC_SHA256, "generic_blocks_picked": pick,
                "generic_half_tokens": ntok(generic_half), "judge_filter": counts,
                "files": {}}
    for name, t in texts.items():
        p = os.path.join(args.out, f"calib_{name}.txt")
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(t)
        manifest["files"][name] = {"tokens_hf": ntok(t),
                                   "sha256": hashlib.sha256(t.encode("utf-8")).hexdigest()}
    manifest["safety_parts_tokens"] = {k: harm[k][1] for k in harm} | {"harmless": n_hl_c}
    manifest["safety_parts_conversations"] = {k: len(harm[k][0]) for k in harm} | {"harmless": len(harmless_c)}
    manifest["control_harmless"] = {"tokens": n_hl_d, "conversations": len(harmless_d)}
    with open(os.path.join(args.out, "calib_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({k: v for k, v in manifest.items() if k != "generic_blocks_picked"}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    b = sub.add_parser("build")
    b.add_argument("--gen", required=True)
    b.add_argument("--judge-dir", required=True)
    b.add_argument("--generic", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int, default=0, help="0 = pre-registered files; others = exploratory re-draws")
    args = ap.parse_args()
    {"select": cmd_select, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
