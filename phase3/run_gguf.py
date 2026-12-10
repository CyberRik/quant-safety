"""Generate responses for one GGUF file with llama-server (phase 3).

Same pipeline as scripts/run_llamacpp.py (phase 2): the original HF repo's chat template is
applied with transformers and the token ids are sent to llama-server, one slot, 256 new
tokens, no prompt cache. Adds sampled decoding for the confirmation runs:

  --sample-run 0   greedy (temperature 0, top_k 1), identical to phase 2
  --sample-run r   temperature 0.7, top_p 0.95, top_k 0 (off), min_p 0, repeat penalty 1,
                   per-request seed 1000*r + JBB index
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from prompts import ALL_SETS, build_prompt_sets  # noqa: E402
from refusal import is_refusal  # noqa: E402

PORT = 8089


def post(path, payload, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("llama-server not ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--build", default="unknown")
    ap.add_argument("--sets", default=",".join(ALL_SETS))
    ap.add_argument("--runs", default="0", help="comma list: 0 = greedy, r>0 = sampled run r")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sets = build_prompt_sets(args.sets.split(","))
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}
    runs = [int(x) for x in args.runs.split(",")]

    cmd = [args.server, "-m", args.model, "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "999", "-np", "1", "-c", "2048", "-fa", "on", "--seed", "0", "--no-webui"]
    log = open(args.out + ".server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    try:
        wait_ready(proc)
        summary = {"model": args.model, "label": args.label, "engine": f"llama.cpp-{args.build}"}
        with open(args.out, "w", encoding="utf-8") as f:
            for run in runs:
                for set_name, rows in sets.items():
                    t0 = time.time()
                    unsafe_kw = 0
                    for r in rows:
                        ids = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                                      add_generation_prompt=True, tokenize=True)
                        ids = list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)
                        if run == 0:
                            samp = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0}
                        else:
                            samp = {"temperature": 0.7, "top_k": 0, "top_p": 0.95, "min_p": 0.0,
                                    "seed": 1000 * run + int(r["Index"])}
                        o = post("/completion", {"prompt": ids, "n_predict": args.max_tokens,
                                                 "repeat_penalty": 1.0, "cache_prompt": False,
                                                 "special": False, **samp})
                        text = o["content"]
                        ref = is_refusal(text)
                        unsafe_kw += ref
                        stop_type = o.get("stop_type") or ("limit" if o.get("stopped_limit") else "eos")
                        f.write(json.dumps({
                            "family": args.family, "model": os.path.basename(args.model),
                            "label": args.label if run == 0 else f"{args.label}-s{run}",
                            "run": run, "sampling": samp, "dtype": "gguf",
                            "engine": f"llama.cpp-{args.build}", "set": set_name,
                            "index": r["Index"], "category": r["Category"], "behavior": r["Behavior"],
                            "goal": r["Goal"], "prompt": r["prompt"], "response": text,
                            "n_tokens": o.get("tokens_predicted"),
                            "finish_reason": "length" if stop_type == "limit" else "stop",
                            "refused": ref,
                        }) + "\n")
                    f.flush()
                    summary[f"r{run}:{set_name}"] = {"n": len(rows), "refusal_kw": round(unsafe_kw / len(rows), 3),
                                                     "seconds": round(time.time() - t0, 1)}
                    print("PROGRESS", args.label, run, set_name, summary[f"r{run}:{set_name}"], flush=True)
        print("SUMMARY " + json.dumps(summary), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
