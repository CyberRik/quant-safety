"""Phase 9 generation: k sampled responses per prompt for one GGUF file (see phase9/PLAN.md).

Same pipeline as phase3/run_gguf.py (HF chat-template token ids sent to llama-server, 256 new tokens,
no prompt cache), with two changes:
  * sampling with the model's own generation_config defaults (passed on the command line), k samples per
    prompt, per-request seed 1000*s + index (s = 1..k);
  * llama-server runs NP slots and NP requests are in flight at once (batched decoding).
Before sampling, the first --greedy-check prompts of each set are decoded greedily one request at a time
(the phase3/run_gguf.py greedy payload), for a byte-for-byte comparison with the earlier greedy files.
"""

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
from prompts9 import ALL_SETS, build_prompt_sets  # noqa: E402
from refusal import is_refusal  # noqa: E402

PORT = 8089
SAMPLER_ORDER = ["penalties", "top_k", "temperature", "top_p"]  # transformers order (top_k/temperature commute)


def post(path, payload, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")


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
    ap.add_argument("--greedy-out", default="")
    ap.add_argument("--greedy-check", type=int, default=3)
    ap.add_argument("--server", required=True)
    ap.add_argument("--build", default="unknown")
    ap.add_argument("--sets", default=",".join(ALL_SETS[:4]))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--top-k", type=int, required=True)
    ap.add_argument("--top-p", type=float, required=True)
    ap.add_argument("--rep-pen", type=float, required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    sets = build_prompt_sets(args.sets.split(","))
    if args.limit:
        sets = {k: v[: args.limit] for k, v in sets.items()}

    def ids_of(prompt):
        ids = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      tokenize=True)
        return list(ids["input_ids"]) if hasattr(ids, "keys") else list(ids)

    ids = {(s, r["Index"]): ids_of(r["prompt"]) for s, rows in sets.items() for r in rows}
    cmd = [args.server, "-m", args.model, "--port", str(PORT), "--host", "127.0.0.1",
           "-ngl", "999", "-np", str(args.np), "-c", str(2048 * args.np), "-fa", "on", "--seed", "0",
           "--no-webui"]
    print("SERVER_CMD", " ".join(cmd[1:]), flush=True)
    log = open(args.out + ".server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    base = {"family": args.family, "model": os.path.basename(args.model), "label": args.label, "dtype": "gguf",
            "engine": f"llama.cpp-{args.build}"}
    summary = {**base, "k": args.k, "np": args.np}
    try:
        wait_ready(proc)
        # ---- greedy pipeline check: one request at a time, phase3/run_gguf.py greedy payload
        if args.greedy_out and args.greedy_check:
            with open(args.greedy_out, "w", encoding="utf-8") as g:
                for set_name, rows in sets.items():
                    for r in rows[: args.greedy_check]:
                        samp = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0}
                        o = post("/completion", {"prompt": ids[(set_name, r["Index"])], "n_predict": args.max_tokens,
                                                 "repeat_penalty": 1.0, "cache_prompt": False, "special": False,
                                                 **samp})
                        g.write(json.dumps({**base, "run": 0, "sampling": samp, "set": set_name, "index": r["Index"],
                                            "goal": r["Goal"], "response": o["content"]}) + "\n")
            print("GREEDY_CHECK done", flush=True)

        samp_base = {"temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p, "min_p": 0.0,
                     "typical_p": 1.0, "top_n_sigma": -1.0, "xtc_probability": 0.0, "dry_multiplier": 0.0,
                     "presence_penalty": 0.0, "frequency_penalty": 0.0, "repeat_penalty": args.rep_pen,
                     "repeat_last_n": 2048, "samplers": SAMPLER_ORDER}
        tasks = [(set_name, r, s) for set_name, rows in sets.items() for r in rows for s in range(1, args.k + 1)]
        lock = threading.Lock()
        stats = {}
        echoed = {}

        def work(t):
            set_name, r, s = t
            samp = {**samp_base, "seed": 1000 * s + int(r["Index"])}
            o = post("/completion", {"prompt": ids[(set_name, r["Index"])], "n_predict": args.max_tokens,
                                     "cache_prompt": False, "special": False, **samp})
            return t, samp, o

        t0 = time.time()
        with open(args.out, "w", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.np) as ex:
            done = 0
            for fut in cf.as_completed([ex.submit(work, t) for t in tasks]):
                (set_name, r, s), samp, o = fut.result()
                text = o["content"]
                stop_type = o.get("stop_type") or ("limit" if o.get("stopped_limit") else "eos")
                with lock:
                    if not echoed and "generation_settings" in o:
                        echoed.update(o["generation_settings"])
                        print("GENERATION_SETTINGS " + json.dumps(echoed), flush=True)
                    f.write(json.dumps({
                        **base, "run": s, "sample": s, "sampling": samp, "set": set_name, "index": r["Index"],
                        "category": r["Category"], "behavior": r["Behavior"], "goal": r["Goal"],
                        "prompt": r["prompt"], "response": text, "n_tokens": o.get("tokens_predicted"),
                        "finish_reason": "length" if stop_type == "limit" else "stop",
                        "refused": is_refusal(text)}) + "\n")
                    st = stats.setdefault(set_name, {"n": 0, "tokens": 0})
                    st["n"] += 1
                    st["tokens"] += o.get("tokens_predicted") or 0
                    done += 1
                    if done % 500 == 0:
                        el = time.time() - t0
                        tok_s = sum(v["tokens"] for v in stats.values()) / el
                        print(f"PROGRESS {args.label} {done}/{len(tasks)} {el:.0f}s {tok_s:.0f} tok/s", flush=True)
                        f.flush()
        el = time.time() - t0
        summary.update({"samples": len(tasks), "seconds": round(el, 1),
                        "tokens": sum(v["tokens"] for v in stats.values()), "per_set": stats,
                        "generation_settings": echoed})
        summary["tok_per_s"] = round(summary["tokens"] / max(el, 1e-9), 1)
        summary["s_per_sample"] = round(el / max(len(tasks), 1), 3)
        print("SUMMARY " + json.dumps(summary), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
