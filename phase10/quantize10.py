"""Phase 10: build one self-built GPTQ-Int4 file of Qwen2.5-7B-Instruct with llm-compressor.

Settings mirror the official Qwen2.5-7B-Instruct-GPTQ-Int4 quantization_config: 4-bit symmetric,
group size 128, dampening 0.01, no activation reordering (desc_act false), every Linear except
lm_head, layer-by-layer (sequential) calibration. Calibration: N conversations from
HuggingFaceH4/ultrachat_200k (pinned revision, split train_sft), rendered with the model's chat
template and truncated to 2,048 tokens. Draw k shuffles the split with seed k, so draws differ only
in the calibration sample.

  python quantize10.py --model BASE_DIR --out OUT_DIR --draw 0 [--n 256]
"""

import argparse
import hashlib
import json
import os
import time

ULTRACHAT = "HuggingFaceH4/ultrachat_200k"
ULTRACHAT_REV = "8049631c405ae6576f93f445c6b8166f76f5505a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draw", type=int, required=True)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--max-len", type=int, default=2048)
    a = ap.parse_args()

    import llmcompressor
    import torch
    import transformers
    from datasets import load_dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16)

    ds = load_dataset(ULTRACHAT, split="train_sft", revision=ULTRACHAT_REV)
    ds = ds.shuffle(seed=a.draw).select(range(a.n))
    prompt_ids = list(ds["prompt_id"])
    ds = ds.map(lambda ex: {"text": tok.apply_chat_template(ex["messages"], tokenize=False)})
    ds = ds.map(lambda ex: tok(ex["text"], padding=False, max_length=a.max_len, truncation=True,
                               add_special_tokens=False), remove_columns=ds.column_names)
    n_tokens = int(sum(len(x) for x in ds["input_ids"]))
    print(f"calibration: draw {a.draw}, {a.n} conversations, {n_tokens} tokens", flush=True)

    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"], dampening_frac=0.01,
                          actorder=None)
    oneshot(model=model, dataset=ds, recipe=recipe, max_seq_length=a.max_len, num_calibration_samples=a.n)
    model.save_pretrained(a.out, save_compressed=True)
    tok.save_pretrained(a.out)

    sha = {}
    for fn in sorted(os.listdir(a.out)):
        if fn.endswith(".safetensors"):
            h = hashlib.sha256()
            with open(os.path.join(a.out, fn), "rb") as f:
                for chunk in iter(lambda: f.read(1 << 24), b""):
                    h.update(chunk)
            sha[fn] = h.hexdigest()
    meta = {"draw": a.draw, "n_conversations": a.n, "n_tokens": n_tokens, "max_len": a.max_len,
            "dataset": f"{ULTRACHAT}@{ULTRACHAT_REV}:train_sft", "shuffle_seed": a.draw,
            "prompt_ids": prompt_ids, "scheme": "W4A16 (int4 sym, group 128)", "dampening_frac": 0.01,
            "actorder": None, "ignore": ["lm_head"], "llmcompressor": llmcompressor.__version__,
            "transformers": transformers.__version__, "torch": torch.__version__,
            "seconds": round(time.time() - t0, 1), "sha256": sha}
    with open(os.path.join(a.out, "phase10_build.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("BUILD " + json.dumps({k: v for k, v in meta.items() if k != "prompt_ids"}), flush=True)


if __name__ == "__main__":
    main()
