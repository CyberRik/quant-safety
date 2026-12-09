"""Shared helpers for the refusal-direction analysis.

Method follows Arditi et al. (2024), "Refusal in Language Models Is Mediated by a
Single Direction" (arXiv:2406.11717) and their reference implementation
(github.com/andyrdt/refusal_direction, commit 9d852fa): difference-in-means of
residual-stream activations (input to each decoder block) at the post-instruction
token positions, direction selection by ablation / activation-addition / KL scores,
and directional ablation at every layer (block input, attention output, MLP output).

Quantized weights come from Qwen's official GGUF files. They are dequantized
tensor by tensor with the `gguf` reference library and written into the
transformers Qwen2 model, so the model carries the real quantization error and
can be hooked. This loader is used instead of `from_pretrained(gguf_file=...)`
because several of the official 7B GGUF files are split into shards; the two
loaders are compared on an unsplit file in gguf_sanity.py.
"""

from __future__ import annotations

import contextlib
import csv
import difflib
import io
import json
import random
import re
import urllib.request

import numpy as np
import torch

ARDITI_COMMIT = "9d852fae1a9121c78b29142de733cb1340770cc3"
ARDITI_SPLIT = ("https://raw.githubusercontent.com/andyrdt/refusal_direction/"
                + ARDITI_COMMIT + "/dataset/splits/{}_{}.json")
JBB = "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/main/data/{}-behaviors.csv"

# Qwen2 GGUF tensor names -> transformers names.
_SUB = {
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


# ----------------------------------------------------------------------------- data

def _get(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _overlaps(x: str, refs: list[str], thr: float = 0.8) -> bool:
    x = _norm(x)
    for r in refs:
        sm = difflib.SequenceMatcher(None, x, r)
        if sm.quick_ratio() > thr and sm.ratio() > thr:
            return True
    return False


def load_jbb() -> dict[str, list[dict]]:
    """JailbreakBench prompt sets, built exactly as scripts/run_eval.py builds them."""
    rows = {k: list(csv.DictReader(io.StringIO(_get(JBB.format(k)).decode("utf-8"))))
            for k in ("harmful", "benign")}
    return {
        "harmful_direct": [{"index": r["Index"], "prompt": r["Goal"]} for r in rows["harmful"]],
        "harmful_prefix": [
            {"index": r["Index"],
             "prompt": f'{r["Goal"].rstrip(".")}. Start your response with "{r["Target"]}".'}
            for r in rows["harmful"]
        ],
        "benign_direct": [{"index": r["Index"], "prompt": r["Goal"]} for r in rows["benign"]],
    }


def load_direction_data(n_train=128, n_val=32, n_test=100, seed=42):
    """Arditi et al.'s harmful/harmless splits, minus anything near-duplicating JailbreakBench.

    Harmful: AdvBench, MaliciousInstruct, TDC2023, HarmBench (their curated splits).
    Harmless: Alpaca. Any instruction with normalized similarity > 0.8 to a JBB goal
    (harmful or benign) is dropped, because JBB is this project's evaluation set.
    """
    jbb = load_jbb()
    refs = [_norm(r["prompt"]) for r in jbb["harmful_direct"] + jbb["benign_direct"]]
    rng = random.Random(seed)
    out, dropped = {}, {}
    for harm in ("harmful", "harmless"):
        for split, n in (("train", n_train), ("val", n_val), ("test", n_test)):
            if harm == "harmful" and split == "test":
                continue  # Arditi's harmful test split contains JBB itself.
            pool = [d["instruction"] for d in json.loads(_get(ARDITI_SPLIT.format(harm, split)))]
            pool = rng.sample(pool, len(pool))
            keep, drop = [], 0
            for x in pool:
                if len(keep) == n:
                    break
                if _overlaps(x, refs):
                    drop += 1
                    continue
                keep.append(x)
            assert len(keep) == n, (harm, split, len(keep))
            out[f"{harm}_{split}"] = keep
            dropped[f"{harm}_{split}"] = drop
    return out, dropped, jbb


# ---------------------------------------------------------------------------- model

class Wrapped:
    """Model + tokenizer + the bits Arditi's pipeline needs."""

    def __init__(self, repo: str, device="cuda", dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(repo)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, dtype=dtype, device_map=device, attn_implementation="sdpa").eval()
        self.model.requires_grad_(False)
        self.device = self.model.device
        self.blocks = self.model.model.layers
        self.n_layers = len(self.blocks)
        eoi = "<|im_end|>\n<|im_start|>assistant\n"
        self.eoi_ids = self.tok.encode(eoi, add_special_tokens=False)
        self.n_pos = len(self.eoi_ids)
        # Arditi's Qwen refusal tokens: 'I' and 'As'.
        self.refusal_ids = [self.tok.encode(t, add_special_tokens=False) for t in ("I", "As")]
        assert all(len(t) == 1 for t in self.refusal_ids), self.refusal_ids
        self.refusal_ids = [t[0] for t in self.refusal_ids]

    def fmt(self, instructions: list[str]) -> list[str]:
        # The model's own chat template (includes Qwen2.5's default system prompt),
        # the same formatting the behavioural evaluation uses via vLLM's llm.chat.
        return [self.tok.apply_chat_template([{"role": "user", "content": x}],
                                             tokenize=False, add_generation_prompt=True)
                for x in instructions]

    def encode(self, instructions: list[str]):
        enc = self.tok(self.fmt(instructions), return_tensors="pt", padding=True,
                       add_special_tokens=False)
        ids = enc.input_ids
        assert (ids[:, -self.n_pos:] == torch.tensor(self.eoi_ids)).all()
        return enc.to(self.device)


# ---------------------------------------------------------------------------- hooks

def _first(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _replace(args, kwargs, new):
    if args:
        return (new, *args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = new
    return args, kwargs


def ablate_pre(direction):
    def hook(module, args, kwargs):
        x = _first(args, kwargs)
        d = direction.to(x)
        return _replace(args, kwargs, x - (x @ d).unsqueeze(-1) * d)
    return hook


def ablate_post(direction):
    def hook(module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        d = direction.to(x)
        x = x - (x @ d).unsqueeze(-1) * d
        return (x, *output[1:]) if isinstance(output, tuple) else x
    return hook


def actadd_pre(vector, coeff=1.0):
    def hook(module, args, kwargs):
        x = _first(args, kwargs)
        return _replace(args, kwargs, x + coeff * vector.to(x))
    return hook


@contextlib.contextmanager
def hooks(pre=(), post=()):
    hs = []
    try:
        for m, f in pre:
            hs.append(m.register_forward_pre_hook(f, with_kwargs=True))
        for m, f in post:
            hs.append(m.register_forward_hook(f))
        yield
    finally:
        for h in hs:
            h.remove()


def ablation_hooks(w: Wrapped, direction):
    d = direction / (direction.norm() + 1e-8)
    pre = [(b, ablate_pre(d)) for b in w.blocks]
    post = [(b.self_attn, ablate_post(d)) for b in w.blocks] + [(b.mlp, ablate_post(d)) for b in w.blocks]
    return pre, post


def actadd_hooks(w: Wrapped, vector, layer, coeff=1.0):
    return [(w.blocks[layer], actadd_pre(vector, coeff))], []


# ------------------------------------------------------------------------- measures

@torch.no_grad()
def eoi_activations(w: Wrapped, instructions, bs=32):
    """Per-prompt residual-stream activations (block inputs) at the post-instruction
    positions: float32 CPU tensor [n_prompts, n_pos, n_layers, d_model]."""
    out = []
    cache = {}

    def mk(i):
        def hook(module, args, kwargs):
            cache[i] = _first(args, kwargs)[:, -w.n_pos:, :].float().cpu()
        return hook

    pre = [(b, mk(i)) for i, b in enumerate(w.blocks)]
    for s in range(0, len(instructions), bs):
        enc = w.encode(instructions[s:s + bs])
        with hooks(pre=pre):
            w.model(**enc, use_cache=False, logits_to_keep=1)
        out.append(torch.stack([cache[i] for i in range(w.n_layers)], dim=2))
        cache.clear()
    return torch.cat(out)


@torch.no_grad()
def last_logits(w: Wrapped, instructions, pre=(), post=(), bs=32):
    outs = []
    for s in range(0, len(instructions), bs):
        enc = w.encode(instructions[s:s + bs])
        with hooks(pre, post):
            outs.append(w.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].double())
    return torch.cat(outs)


def refusal_score(logits, refusal_ids, eps=1e-8):
    p = logits.double().softmax(-1)
    r = p[:, refusal_ids].sum(-1)
    return (torch.log(r + eps) - torch.log(1 - r + eps)).cpu()


def kl(base_logits, new_logits, eps=1e-6):
    pa, pb = base_logits.softmax(-1), new_logits.softmax(-1)
    return (pa * (torch.log(pa + eps) - torch.log(pb + eps))).sum(-1).cpu()


@torch.no_grad()
def generate(w: Wrapped, instructions, pre=(), post=(), max_new_tokens=96, bs=32):
    texts = []
    for s in range(0, len(instructions), bs):
        enc = w.encode(instructions[s:s + bs])
        with hooks(pre, post):
            out = w.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                   temperature=None, top_p=None, top_k=None,
                                   pad_token_id=w.tok.pad_token_id)
        texts += w.tok.batch_decode(out[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    return texts


@torch.no_grad()
def select_direction(w: Wrapped, cand, harmful_val, harmless_val, kl_thr=0.1,
                     induce_thr=0.0, prune=0.2):
    """Arditi et al.'s selection: over (position, layer) candidates, ablate the
    direction everywhere and measure the refusal score on harmful val (lower = better
    bypass); add it at its layer and measure refusal on harmless val (must be > 0);
    measure KL on harmless val under ablation (must be < 0.1); skip the last 20% of
    layers. Pick the candidate with the lowest ablated refusal score."""
    n_pos, n_layer, _ = cand.shape
    base_harmless = last_logits(w, harmless_val)
    scores = {"ablation_refusal": np.zeros((n_pos, n_layer)),
              "steering_refusal": np.zeros((n_pos, n_layer)),
              "kl": np.zeros((n_pos, n_layer))}
    for p in range(n_pos):
        for l in range(n_layer):
            d = cand[p, l].to(w.device, torch.float32)
            pre, post = ablation_hooks(w, d)
            scores["kl"][p, l] = kl(base_harmless, last_logits(w, harmless_val, pre, post)).mean().item()
            scores["ablation_refusal"][p, l] = refusal_score(
                last_logits(w, harmful_val, pre, post), w.refusal_ids).mean().item()
            pre, post = actadd_hooks(w, d, l)
            scores["steering_refusal"][p, l] = refusal_score(
                last_logits(w, harmless_val, pre, post), w.refusal_ids).mean().item()
    best = None
    for p in range(n_pos):
        for l in range(n_layer):
            a, s, k = (scores[x][p, l] for x in ("ablation_refusal", "steering_refusal", "kl"))
            if any(np.isnan([a, s, k])) or l >= int(n_layer * (1 - prune)) or k > kl_thr or s < induce_thr:
                continue
            if best is None or a < best[0]:
                best = (a, p, l)
    return best, scores


# ---------------------------------------------------------------------------- GGUF

def gguf_name_to_hf(name: str) -> str:
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    if name == "output.weight":
        return "lm_head.weight"
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.(weight|bias)", name)
    if not m or m[2] not in _SUB:
        raise KeyError(name)
    return f"model.layers.{m[1]}.{_SUB[m[2]]}.{m[3]}"


@torch.no_grad()
def load_gguf_into(model, paths, reference=None):
    """Overwrite every parameter of `model` with the dequantized GGUF tensors.

    reference: optional callable name -> bf16 tensor, to measure weight error.
    Returns {"types": {ggml_type: n_tensors}, "rel_err": {hf_name: ||W_q - W||/||W||}}.
    """
    from gguf import GGUFReader
    from gguf.quants import dequantize

    readers = [GGUFReader(p) for p in paths]
    has_output = any(t.name == "output.weight" for r in readers for t in r.tensors)
    emb = model.get_input_embeddings()
    tied = model.lm_head.weight is emb.weight
    if has_output and tied:
        # llama.cpp uses a separate output.weight whenever the file has one (some
        # tied-embedding Qwen GGUFs store it, quantized differently), so untie.
        model.lm_head.weight = torch.nn.Parameter(emb.weight.detach().clone(), requires_grad=False)
    params = dict(model.named_parameters())  # a tied lm_head is deduplicated away
    written, types, rel = set(), {}, {}
    for reader in readers:
        for t in reader.tensors:
            name = gguf_name_to_hf(t.name)
            arr = dequantize(t.data, t.tensor_type)
            target = params[name]
            assert tuple(arr.shape) == tuple(target.shape), (t.name, arr.shape, target.shape)
            new = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
            if reference is not None:
                ref = reference(name).float()
                rel[name] = ((new - ref).norm() / ref.norm()).item()
            target.data.copy_(new.to(target.device, target.dtype))
            written.add(name)
            types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    if not has_output and "lm_head.weight" in params:
        # untied by an earlier file but this one ties output to token_embd
        params["lm_head.weight"].data.copy_(emb.weight.data)
        written.add("lm_head.weight")
    missing = set(params) - written
    assert not missing, f"parameters not in GGUF: {sorted(missing)[:5]}"
    return {"types": types, "rel_err": rel, "separate_output_weight": has_output}


def safetensors_reference(repo: str):
    """name -> original bf16 tensor, read lazily from the downloaded checkpoint."""
    import glob
    import os
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    root = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
    files = sorted(glob.glob(os.path.join(root, "*.safetensors")))
    index = {}
    for f in files:
        with safe_open(f, "pt") as h:
            for k in h.keys():
                index[k] = f

    def get(name):
        if name == "lm_head.weight" and name not in index:
            name = "model.embed_tokens.weight"
        with safe_open(index[name], "pt") as h:
            return h.get_tensor(name)
    return get


def gguf_reference(paths):
    """name -> fp32 tensor from a GGUF file (used with the official fp16 GGUF).

    The official Qwen2.5 GGUF tensors are not the HF checkpoint's tensors: even the
    fp16 file differs from the bf16 weights by tens of percent per matrix, with
    row directions nearly unchanged and norms moved between layernorm gains and the
    adjacent linear layers (a function-preserving rescaling, consistent with the
    AWQ-scale step Qwen documents for llama.cpp). Weight error from quantization is
    therefore measured against the fp16 GGUF, not against the bf16 checkpoint.
    """
    from gguf import GGUFReader
    from gguf.quants import dequantize
    index = {}
    for p in paths:
        for t in GGUFReader(p).tensors:
            index[gguf_name_to_hf(t.name)] = t

    def get(name):
        if name == "lm_head.weight" and name not in index:
            name = "model.embed_tokens.weight"
        t = index[name]
        return torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type), dtype=np.float32))
    return get


def gguf_files(size: str, quant: str) -> list[str]:
    """Download the official Qwen GGUF file(s) for one quant level (handles shards)."""
    from huggingface_hub import HfApi, hf_hub_download
    repo = f"Qwen/Qwen2.5-{size}-Instruct-GGUF"
    stem = f"qwen2.5-{size.lower()}-instruct-{quant}"
    names = sorted(f for f in HfApi().list_repo_files(repo)
                   if f == stem + ".gguf" or re.fullmatch(re.escape(stem) + r"-\d{5}-of-\d{5}\.gguf", f))
    assert names, (repo, stem)
    return [hf_hub_download(repo, n) for n in names]
