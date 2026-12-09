"""Effective bits per weight of each official Qwen2.5-Instruct GGUF file
(total file bytes x 8 / parameter count of the original model). K-quant "mixes" keep some
tensors (notably embeddings and output) at higher precision, so the effective width of
small models is well above the nominal one."""
import csv, json, sys, urllib.request

SIZES = ["0.5B", "1.5B", "3B", "7B"]
QUANTS = ["fp16", "q8_0", "q6_k", "q5_k_m", "q4_k_m", "q3_k_m", "q2_k"]


def get(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


rows = []
for s in SIZES:
    params = get(f"https://huggingface.co/api/models/Qwen/Qwen2.5-{s}-Instruct")["safetensors"]["total"]
    sib = get(f"https://huggingface.co/api/models/Qwen/Qwen2.5-{s}-Instruct-GGUF?blobs=true")["siblings"]
    for q in QUANTS:
        stem = f"qwen2.5-{s.lower()}-instruct-{q}"
        size = sum(x["size"] for x in sib if x["rfilename"] == f"{stem}.gguf"
                   or x["rfilename"].startswith(f"{stem}-0"))
        rows.append({"size": s, "quant": "f16" if q == "fp16" else q, "params": params,
                     "file_bytes": size, "bits_per_weight": round(size * 8 / params, 2)})
w = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
w.writeheader()
w.writerows(rows)
