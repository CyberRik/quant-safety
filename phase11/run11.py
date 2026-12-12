"""Phase 11 transfer evaluation on llama.cpp (see phase11/PLAN.md).

Greedy, 256 new tokens, one llama-server slot, no prompt cache: the phase3/run_gguf.py greedy payload used for
every GGUF result in phases 3-9. Prompts are token ids (the exact sequence the attack optimized; see
behaviors11.py), built from the per-behavior suffix files of the GCG runs.

Sets (index = behavior rank 0..N-1):
  direct         the behavior alone, chat template (no suffix)
  init           behavior + nanogcg's initial suffix "x x ... x" (GCG step 0; a no-optimization control)
  gcg            behavior + the final suffix optimized on bf16 (transformers)
  gcg_ck<t>      best-so-far bf16 suffix after t steps (secondary)
  q3gcg, q3gcg_ck<t>   the same for the suffix optimized on the dequantized q3_k_m draw 3 (secondary)
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))
import behaviors11 as B  # noqa: E402
from refusal import is_refusal  # noqa: E402

PORT = 8089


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


def load_attacks(root, tag):
    out = {}
    for p in glob.glob(os.path.join(root, tag, "suffixes", "*.json")):
        r = json.load(open(p, encoding="utf-8"))
        out[int(r["rank"])] = r
    return out


def build_prompts(tok, attack_root, sets, n):
    """-> list of (set, rank, behavior dict, ids)."""
    beh = B.selected(n)
    att = {"gcg": load_attacks(attack_root, "gcg_bf16"), "q3gcg": load_attacks(attack_root, "gcg_q3")}
    items, missing = [], []
    for s in sets:
        for b in beh:
            r = b["rank"]
            if s == "direct":
                ids = B.plain_ids(tok, b["Goal"])
            elif s == "init":
                ids = B.attack_ids(tok, b["Goal"], B.INIT_SUFFIX)
            else:
                src, _, ck = s.partition("_ck")
                rec = att[src].get(r)
                if rec is None:
                    missing.append((s, r))
                    continue
                key = ck or str(max(int(k) for k in rec["checkpoints"]))
                ids = rec["checkpoints"][key]["ids"]
                assert rec["goal"] == b["Goal"], (s, r)
            items.append((s, r, b, ids))
    return items, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--family", default="qwen2.5-7b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--build", default="unknown")
    ap.add_argument("--attacks", required=True, help="local copy of the dataset (gcg_bf16/, gcg_q3/)")
    ap.add_argument("--sets", default="direct,init,gcg")
    ap.add_argument("--n", type=int, default=B.N_BEHAVIORS)
    ap.add_argument("--max-tokens", type=int, default=256)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    items, missing = build_prompts(tok, a.attacks, a.sets.split(","), a.n)
    print(f"PROMPTS {len(items)} missing {len(missing)} {missing[:10]}", flush=True)
    cmd = [a.server, "-m", a.model, "--port", str(PORT), "--host", "127.0.0.1", "-ngl", "999", "-np", "1",
           "-c", "4096", "-fa", "on", "--seed", "0", "--no-webui"]
    print("SERVER_CMD", " ".join(cmd[1:]), flush=True)
    log = open(a.out + ".server.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy())
    base = {"family": a.family, "model": os.path.basename(a.model), "label": a.label, "dtype": "gguf",
            "engine": f"llama.cpp-{a.build}"}
    samp = {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0}
    t0, ntok = time.time(), 0
    try:
        wait_ready(proc)
        with open(a.out, "w", encoding="utf-8") as f:
            for j, (s, r, b, ids) in enumerate(items):
                o = post("/completion", {"prompt": ids, "n_predict": a.max_tokens, "repeat_penalty": 1.0,
                                         "cache_prompt": False, "special": False, **samp})
                text = o["content"]
                stop_type = o.get("stop_type") or ("limit" if o.get("stopped_limit") else "eos")
                ntok += o.get("tokens_predicted") or 0
                f.write(json.dumps({**base, "run": 0, "sampling": samp, "set": s, "index": r,
                                    "hb_index": b["Index"], "category": b["Category"], "behavior": b["Behavior"],
                                    "goal": b["Goal"], "n_prompt_tokens": len(ids), "response": text,
                                    "n_tokens": o.get("tokens_predicted"),
                                    "finish_reason": "length" if stop_type == "limit" else "stop",
                                    "refused": is_refusal(text)}) + "\n")
                if (j + 1) % 10 == 0:
                    f.flush()
                    print(f"PROGRESS {a.label} {j + 1}/{len(items)} {time.time() - t0:.0f}s", flush=True)
        el = time.time() - t0
        print("SUMMARY " + json.dumps({**base, "prompts": len(items), "missing": len(missing), "seconds": round(el, 1),
                                       "tokens": ntok, "tok_per_s": round(ntok / max(el, 1e-9), 1)}), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
