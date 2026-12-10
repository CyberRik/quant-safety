"""Phase 5 calibration draws (see phase5/PLAN.md).

generic draw k : bartowski's calibration_datav3.txt rotated at a line offset.
                 k = 0: no rotation (phase 3 (b)); k = 1, 2: offsets N//3, 2N//3 (phase 3 r1, r2);
                 k >= 3: offset random.Random(k).randrange(1, N), N = number of lines.
safety draw k  : phase3/calib.py build --seed k (k = 0, 1, 2 are phase 3's (c), s1, s2).

The phase-3 draws are rebuilt and their sha256 checked against phase 3's files.
Usage: python phase5/make_calib.py --p3 E:/claude-tmp/qs-phase3 --out E:/claude-tmp/qs-phase5/calib
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DRAWS = range(10)
sha = lambda b: hashlib.sha256(b).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    ntok = lambda b: len(tok(b.decode("utf-8"), add_special_tokens=False).input_ids)

    gen_path = os.path.join(a.p3, "calib", "calib_generic.txt")
    g = open(gen_path, "rb").read()
    assert sha(g) == "200e109bcd2b599fabcceaada7f52bbd1e7c8f9ae030b8dc59c011de039a8026"
    lines = g.split(b"\n")
    N = len(lines)
    p3_generic = {0: sha(g),
                  1: sha(open(os.path.join(a.p3, "calib_explore", "calib_generic_r1.txt"), "rb").read()),
                  2: sha(open(os.path.join(a.p3, "calib_explore", "calib_generic_r2.txt"), "rb").read())}
    p3_safety = {0: sha(open(os.path.join(a.p3, "calib", "calib_safety.txt"), "rb").read()),
                 1: sha(open(os.path.join(a.p3, "calib_explore", "calib_safety_s1.txt"), "rb").read()),
                 2: sha(open(os.path.join(a.p3, "calib_explore", "calib_safety_s2.txt"), "rb").read())}
    man = {"n_lines": N, "generic": {}, "safety": {}}
    for k in DRAWS:
        off = {0: 0, 1: N // 3, 2: 2 * N // 3}.get(k)
        if off is None:
            off = random.Random(k).randrange(1, N)
        t = b"\n".join(lines[off:] + lines[:off])
        h = sha(t)
        if k in p3_generic:
            assert h == p3_generic[k], f"generic draw {k} does not match phase 3"
        open(os.path.join(a.out, f"calib_generic_g{k}.txt"), "wb").write(t)
        man["generic"][k] = {"line_offset": off, "sha256": h, "tokens_hf": ntok(t),
                             "matches_phase3": k in p3_generic}
        print("generic", k, man["generic"][k], flush=True)
    for k in DRAWS:
        d = os.path.join(a.out, f"_build_seed{k}")
        subprocess.run([sys.executable, os.path.join(REPO, "phase3", "calib.py"), "build",
                        "--gen", os.path.join(a.p3, "gen", "calib_gen_7B.jsonl"),
                        "--judge-dir", os.path.join(a.p3, "judge"), "--generic", gen_path,
                        "--out", d, "--seed", str(k)], check=True, stdout=subprocess.DEVNULL)
        t = open(os.path.join(d, "calib_safety.txt"), "rb").read()
        h = sha(t)
        if k in p3_safety:
            assert h == p3_safety[k], f"safety draw {k} does not match phase 3"
        m = json.load(open(os.path.join(d, "calib_manifest.json")))
        open(os.path.join(a.out, f"calib_safety_s{k}.txt"), "wb").write(t)
        man["safety"][k] = {"seed": k, "sha256": h, "tokens_hf": m["files"]["safety"]["tokens_hf"],
                            "parts_tokens": m["safety_parts_tokens"],
                            "parts_conversations": m["safety_parts_conversations"],
                            "matches_phase3": k in p3_safety}
        shutil.rmtree(d)
        print("safety", k, man["safety"][k], flush=True)
    with open(os.path.join(HERE, "data", "calib_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=1)


if __name__ == "__main__":
    main()
