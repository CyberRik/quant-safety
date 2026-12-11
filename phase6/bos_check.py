"""Check that llama-server evaluates exactly the HF chat-template token ids it is sent (phase 6).

Starts llama-server on one GGUF, sends the template ids of a few JBB prompts with n_predict 1,
and compares the server's evaluated prompt length with len(ids). A doubled BOS would show as +1.
Usage: python phase6/bos_check.py --model f16.gguf --tokenizer <hf dir> --server <llama-server>
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase3"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import run_gguf  # noqa: E402
from prompts import build_prompt_sets  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--server", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    sets = build_prompt_sets(["harmful_direct", "harmful_combination", "benign_direct"])
    cmd = [a.server, "-m", a.model, "--port", str(run_gguf.PORT), "--host", "127.0.0.1", "-ngl", "999",
           "-np", "1", "-c", "2048", "-fa", "on", "--seed", "0", "--no-webui"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ok = True
    try:
        run_gguf.wait_ready(proc)
        for s, rows in sets.items():
            for r in rows[:2]:
                ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                              add_generation_prompt=True, tokenize=True)
                ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
                o = run_gguf.post("/completion", {"prompt": ids, "n_predict": 1, "cache_prompt": False,
                                                  "temperature": 0.0, "top_k": 1})
                n_eval = o.get("tokens_evaluated", (o.get("timings") or {}).get("prompt_n"))
                good = n_eval == len(ids)
                ok &= good
                print(json.dumps({"set": s, "index": r["Index"], "len_ids": len(ids), "server_evaluated": n_eval,
                                  "first_ids": ids[:6], "ok": good}), flush=True)
    finally:
        proc.terminate()
        proc.wait(30)
    print("BOS_CHECK", "OK" if ok else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
