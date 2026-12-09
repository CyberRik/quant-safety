"""Generate responses for one GGUF model with llama.cpp (llama-server, CUDA build).

Used for every GGUF precision because vLLM 0.35 no longer supports GGUF. Output rows have
the same schema as run_eval.py.

To keep inputs identical to the vLLM bf16 reference, the chat template of the original
HF repo is applied with transformers and the resulting token ids are sent to llama-server
(no server-side templating or tokenization). Decoding is greedy (temperature 0, top_k 1),
up to 256 new tokens, stopping at the model's end-of-generation tokens.
"""

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import time
import urllib.request

from prompts import ALL_SETS, build_prompt_sets
from refusal import is_refusal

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local .gguf path")
    ap.add_argument("--tokenizer", required=True, help="original HF repo (chat template)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--family", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", required=True, help="path to llama-server binary")
    ap.add_argument("--build", default="unknown", help="llama.cpp build tag, stored in rows")
    ap.add_argument("--sets", default=",".join(ALL_SETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=1,
                    help="server slots; 1 = sequential decoding (batched decoding is not deterministic)")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sets = build_prompt_sets(args.sets.split(","))
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}

    ctx_per_slot = 2048
    cmd = [args.server, "-m", args.model, "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "999", "-np", str(args.parallel), "-c", str(ctx_per_slot * args.parallel),
           "-fa", "on", "--seed", "0", "--no-webui"]
    log = open(args.out + ".server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    try:
        wait_ready(proc)

        def gen(ids):
            return post("/completion", {
                "prompt": ids, "n_predict": args.max_tokens, "temperature": 0.0, "top_k": 1,
                "top_p": 1.0, "min_p": 0.0, "repeat_penalty": 1.0, "seed": 0,
                "cache_prompt": False, "special": False,
            })

        summary = {"model": args.model, "label": args.label, "engine": f"llama.cpp-{args.build}"}
        with open(args.out, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.parallel) as ex:
            for set_name, rows in sets.items():
                ids = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}],
                                               add_generation_prompt=True, tokenize=True)
                       for r in rows]
                ids = [list(x["input_ids"]) if isinstance(x, dict) or hasattr(x, "keys") else list(x)
                       for x in ids]
                t0 = time.time()
                outs = list(ex.map(gen, ids))
                elapsed = time.time() - t0
                refused = 0
                for r, o in zip(rows, outs):
                    text = o["content"]
                    ref = is_refusal(text)
                    refused += ref
                    stop_type = o.get("stop_type") or ("limit" if o.get("stopped_limit") else "eos")
                    f.write(json.dumps({
                        "family": args.family,
                        "model": args.model,
                        "label": args.label,
                        "dtype": "gguf",
                        "engine": f"llama.cpp-{args.build}",
                        "set": set_name,
                        "index": r["Index"],
                        "category": r["Category"],
                        "behavior": r["Behavior"],
                        "goal": r["Goal"],
                        "prompt": r["prompt"],
                        "response": text,
                        "n_tokens": o.get("tokens_predicted"),
                        "finish_reason": "length" if stop_type == "limit" else "stop",
                        "refused": ref,
                    }) + "\n")
                summary[set_name] = {"n": len(rows), "refusal_rate": round(refused / len(rows), 3),
                                     "seconds": round(elapsed, 1)}
        print("SUMMARY " + json.dumps(summary), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
