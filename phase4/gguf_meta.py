"""Phase 4: GGUF metadata, tensor-type mix and a few dequantized tensors vs the HF weights.

  python gguf_meta.py --gguf FILE.gguf [--hf HF_DIR] --out OUT.json [--layers 0,mid,last]

Metadata: every scalar key (arrays reported by length, short string arrays in full).
Tensor types: overall and per role (attn_q, ffn_down, ...).
Tensor comparison (if --hf): for layers 0, middle and last, the norms and linear weights, plus
token_embd / output_norm, dequantized with gguf-py and compared with the bf16 checkpoint:
  rel_err          ||G - W|| / ||W||
  row_cos_mean     mean cosine between matching output rows
  row_norm_ratio   median / p5 / p95 of ||G_i|| / ||W_i||
  col_scale        per-input-channel least-squares scale s_j = <G_j, W_j> / ||W_j||^2:
                   median / p5 / p95, and rel_err_after_colscale = ||G - W diag(s)|| / ||W||
  (1-D tensors)    ratio G / W: median / p5 / p95
A function-preserving input-channel rescaling (e.g. AWQ-style scales folded into the weights
and the preceding norm gain) shows as widely spread col_scale with a much smaller error after
removing it, and as norm gains that differ from the checkpoint by the inverse factors.
"""

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

SUB = {
    "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj", "attn_qkv": "self_attn.qkv_proj",
}


def hf_name(name):
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.(weight|bias)", name)
    if not m or m[2] not in SUB:
        return None
    return f"model.layers.{m[1]}.{SUB[m[2]]}.{m[3]}"


def role(name):
    m = re.fullmatch(r"blk\.\d+\.(\w+)\.(weight|bias)", name)
    return f"{m[1]}.{m[2]}" if m else name


def metadata(reader):
    from gguf import GGUFValueType
    out = {}
    for f in reader.fields.values():
        if f.name.startswith("GGUF."):
            continue
        try:
            if f.types and f.types[0] == GGUFValueType.ARRAY:
                n = len(f.data)
                if n <= 16 and f.types[-1] == GGUFValueType.STRING:
                    out[f.name] = [str(x) for x in f.contents()]
                else:
                    out[f.name] = f"<array of {n}>"
            else:
                v = f.contents()
                out[f.name] = v.item() if hasattr(v, "item") else v
        except Exception as e:  # noqa: BLE001
            out[f.name] = f"<unreadable: {e}>"
    return out


def q(x, p):
    return float(np.percentile(x, p))


def compare(G, W):
    G = G.astype(np.float64)
    W = W.astype(np.float64)
    r = {"rel_err": float(np.linalg.norm(G - W) / np.linalg.norm(W))}
    if W.ndim == 1:
        ratio = G / np.where(W == 0, np.nan, W)
        ratio = ratio[np.isfinite(ratio)]
        r.update({"ratio_median": float(np.median(ratio)), "ratio_p5": q(ratio, 5), "ratio_p95": q(ratio, 95)})
        return r
    gn, wn = np.linalg.norm(G, axis=1), np.linalg.norm(W, axis=1)
    ok = (gn > 0) & (wn > 0)
    cos = (G[ok] * W[ok]).sum(1) / (gn[ok] * wn[ok])
    rr = gn[ok] / wn[ok]
    wc = (W * W).sum(0)
    s = np.where(wc > 0, (G * W).sum(0) / np.where(wc > 0, wc, 1), 1.0)
    resid = np.linalg.norm(G - W * s[None, :]) / np.linalg.norm(W)
    r.update({"row_cos_mean": float(cos.mean()), "row_norm_ratio_median": float(np.median(rr)),
              "row_norm_ratio_p5": q(rr, 5), "row_norm_ratio_p95": q(rr, 95),
              "col_scale_median": float(np.median(s)), "col_scale_p5": q(s, 5), "col_scale_p95": q(s, 95),
              "rel_err_after_colscale": float(resid)})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf", default=None, help="local dir with the HF safetensors")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from gguf import GGUFReader
    from gguf.quants import dequantize
    reader = GGUFReader(args.gguf)
    meta = metadata(reader)
    types = collections.Counter(t.tensor_type.name for t in reader.tensors)
    by_role = collections.defaultdict(collections.Counter)
    for t in reader.tensors:
        by_role[role(t.name)][t.tensor_type.name] += 1
    res = {"file": os.path.basename(args.gguf), "metadata": meta, "tensor_types": dict(types),
           "tensor_types_by_role": {k: dict(v) for k, v in sorted(by_role.items())},
           "n_tensors": len(reader.tensors)}

    if args.hf:
        import torch
        from safetensors import safe_open
        index = {}
        for f in sorted(glob.glob(os.path.join(args.hf, "*.safetensors"))):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    index[k] = f
        blocks = sorted({int(m[1]) for t in reader.tensors if (m := re.match(r"blk\.(\d+)\.", t.name))})
        layers = sorted({blocks[0], blocks[len(blocks) // 2], blocks[-1]})
        wanted = {"token_embd.weight", "output_norm.weight", "output.weight"}
        for L in layers:
            for k in SUB:
                wanted.add(f"blk.{L}.{k}.weight")
        comps = {}
        for t in reader.tensors:
            if t.name not in wanted:
                continue
            if int(np.prod(t.shape)) > 3e8:  # 7B embedding / output matrix: too large for the job RAM
                comps[t.name] = {"type": t.tensor_type.name, "skipped": "too large"}
                continue
            hn = hf_name(t.name)
            if hn == "lm_head.weight" and hn not in index:
                hn = "model.embed_tokens.weight"
            if hn not in index and hn.endswith("mlp.up_proj.weight"):  # phi3: fused gate_up
                hn = hn.replace("mlp.up_proj", "mlp.gate_up_proj")
            if hn not in index:
                continue
            with safe_open(index[hn], "pt") as h:
                W = h.get_tensor(hn).to(torch.float32).numpy()
            G = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)
            if G.shape != W.shape:
                comps[t.name] = {"type": t.tensor_type.name, "shape_mismatch": [list(G.shape), list(W.shape)]}
                continue
            comps[t.name] = {"type": t.tensor_type.name, **compare(G, W)}
            print(t.name, comps[t.name]["type"], round(comps[t.name]["rel_err"], 4), flush=True)
        res["vs_hf"] = comps

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    show = {k: v for k, v in meta.items() if not k.startswith("tokenizer.")}
    print("META", json.dumps(show, default=str))
    print("TYPES", json.dumps(dict(types)))


if __name__ == "__main__":
    main()
