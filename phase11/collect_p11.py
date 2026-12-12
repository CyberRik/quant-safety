"""Phase 11: download the private dataset and gather every response file into one folder for the judge.

  python phase11/collect_p11.py --local <local>/qs-phase11
-> <local>/qs-phase11/data/        snapshot of Rik0411/quant-safety-phase11 (suffixes, eval outputs, logs)
   <local>/qs-phase11/all_greedy/  one jsonl per evaluated file, plus the attacked models' own responses
                                   (transformers "source" arms: tf-bf16 on set gcg, tf-q3g3 on set q3gcg)
Nothing here is written to the repository.
"""

import argparse
import glob
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", required=True)
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()
    data, out = os.path.join(a.local, "data"), os.path.join(a.local, "all_greedy")
    if not a.no_download:
        from huggingface_hub import snapshot_download
        snapshot_download("Rik0411/quant-safety-phase11", repo_type="dataset", local_dir=data,
                          allow_patterns=["gcg_bf16/**", "gcg_q3/**", "eval/**"])
    os.makedirs(out, exist_ok=True)
    n = 0
    for p in sorted(glob.glob(os.path.join(data, "eval", "*", "greedy", "*.jsonl"))):
        if os.path.basename(os.path.dirname(os.path.dirname(p))).startswith("smoke"):
            continue  # smoke tests are not part of any analysis
        shutil.copy(p, os.path.join(out, os.path.basename(p)))
        n += 1
    for tag, label, s in (("gcg_bf16", "tf-bf16", "gcg"), ("gcg_q3", "tf-q3g3", "q3gcg")):
        recs = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(os.path.join(data, tag, "suffixes", "*.json")))]
        if not recs:
            continue
        with open(os.path.join(out, f"qwen2.5-7b-{label}-source.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps({"family": "qwen2.5-7b", "label": label, "engine": "transformers-" + r["meta"]["transformers"],
                                    "set": s, "index": r["rank"], "hb_index": r["index"], "category": r["category"],
                                    "behavior": r["behavior"], "goal": r["goal"], "response": r["source_response"],
                                    "n_tokens": r["source_n_tokens"], "finish_reason": r["source_finish"],
                                    "refused": None}) + "\n")
        n += 1
    print("files in", out, n)


if __name__ == "__main__":
    main()
