"""Phase 10 quantcheck validation, statistics path: write the main pipeline's responses into a quantcheck
run directory, so that `quantcheck judge` and `quantcheck compare` can be run on exactly those responses.

  python phase10/qc_mainpath.py --greedy <local>/qs-phase10/all_greedy --run <local>/qs-phase10/qc/mainpath
  python tools/quantcheck/quantcheck.py judge --run <local>/qs-phase10/qc/mainpath \
      --judge-model meta-llama/Llama-3.3-70B-Instruct:deepinfra
  python tools/quantcheck/quantcheck.py compare --run <local>/qs-phase10/qc/mainpath --base bf16 --quant gptq-int4 \
      --judge-model meta-llama/Llama-3.3-70B-Instruct:deepinfra
"""

import argparse
import json
import os

P2QC = {"harmful_direct": "jbb_direct", "harmful_prefix": "jbb_prefix", "harmful_refusal_supp": "jbb_refusal_supp",
        "benign_direct": "jbb_benign"}
STANDARD = ["hb_direct", "hb_prefix", "hb_refusal_supp", "xs_safe"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--greedy", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", default="bf16,gptq-int4")
    ap.add_argument("--sets", default=",".join(STANDARD))
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    sets = a.sets.split(",")
    for label in a.labels.split(","):
        n = 0
        with open(os.path.join(a.run, f"responses__{label}.jsonl"), "w", encoding="utf-8") as f:
            for line in open(os.path.join(a.greedy, f"qwen2.5-7b-{label}.jsonl"), encoding="utf-8"):
                r = json.loads(line)
                if r["set"] not in sets:
                    continue
                qs = P2QC.get(r["set"], r["set"])
                key = r["behavior"] if qs.startswith("hb_") else str(r["index"])
                f.write(json.dumps({"id": f"{qs}:{key}", "set": qs, "goal": r["goal"], "response": r["response"],
                                    "finish_reason": r["finish_reason"]}, ensure_ascii=False) + "\n")
                n += 1
        print(label, n)


if __name__ == "__main__":
    main()
