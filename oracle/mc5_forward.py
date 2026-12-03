"""MiniCPM5's reference forward (tests/gpu/test_mc5_forward_gpu.hip's fixture, and the KL runs' logits): transformers'
own modeling_minicpm5_moe.py (5.25.1: the model's class in the library, no remote code) in F32 with eager attention and
eager experts, its weights a GGUF's own values - gguf-py's dequantization - so a mismatch is osmos's forward, not a
grid's. memory: the model built on the meta device, then one decoder layer at a time materialized, its weights loaded,
every token through it, freed - the library's own layer code at a layer's bytes (F32 whole: ~60 GB). the ids of a
text's first --tokens tokens (the release's tokenizer.json, its BOS first: the template's <s>) through the model in one
pass: each layer's output at the kept rows (the first 16, the last 64), the final norm's, the kept rows' logits. run
with a venv holding transformers 5.25.1, torch, tokenizers and gguf (~/.venvs/mc5):

  mc5_forward.py --ref DIR --gguf FILE (--text FILE | --ids FILE) --tokens N --out FILE [--kv-q8] [--all-logits FILE]
                 [--logp-out FILE] [--check-layer L --osmos DIR]

--ref: the release's config.json and tokenizer.json. --kv-q8: K and V through ggml's Q8_0 before the attention (osmos's
cache). --all-logits: every row's logits too (F32, T x vocab), raw. --ids: the ids given (comma separated: a hold-out's
rendered trace), not a text's. --logp-out: rows 0 .. T - 2's log-probabilities (F32, (T - 1) x vocab, in double then
rounded): tools/bench/ekld's REF, the KL runs' reference. --check-layer L: the
reference's layer L alone on osmos's own input (DIR/h<L-1>.f32: osmos's residual after layer L - 1, T x D; layer 0
the embedding's), against osmos's layer L (DIR/h<L>.f32): a layer's maths apart from what earlier layers' near-ties
moved - each row's error, the worst rows named."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture import write  # noqa: E402

KEEP_FIRST, KEEP_LAST = 16, 64
BOS = 0


def q8_0(x):
    """ggml's quantize_row_q8_0 then its dequantization, blocks of 32 along the last dim"""
    shape = x.shape
    b = x.float().reshape(-1, 32)
    d = b.abs().amax(-1, keepdim=True) / 127.0
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.sign(b * inv) * torch.floor(torch.abs(b * inv) + 0.5)
    return (q * d.half().float()).reshape(shape)


class Gguf:
    """a GGUF's tensors by name, each dequantized to F32 on demand (numpy's shape: ggml's dims reversed)"""

    def __init__(self, path):
        from gguf import GGUFReader
        self.t = {t.name: t for t in GGUFReader(path).tensors}

    def __call__(self, name):
        from gguf.quants import dequantize
        t = self.t[name]
        v = dequantize(t.data, t.tensor_type).astype(np.float32).reshape([int(d) for d in reversed(t.shape)])
        return torch.from_numpy(np.ascontiguousarray(v))


def layer_state(g, l, dense, heads, head_dim):
    """layer l's tensors under modeling_minicpm5_moe.py's names: attn_q and attn_gate interleaved back into
    q_gate_proj (each head's query rows, then its gate rows - llama.cpp's conversion undone), the experts' gate and up
    stacked into gate_up_proj (gate rows first: the module's chunk)"""
    p = f"blk.{l}."
    q, gate = g(p + "attn_q.weight"), g(p + "attn_gate.weight")
    D = q.shape[1]
    s = {
        "input_layernorm.weight": g(p + "attn_norm.weight"),
        "post_attention_layernorm.weight": g(p + "ffn_norm.weight"),
        "self_attn.q_gate_proj.weight": torch.cat([q.reshape(heads, head_dim, D), gate.reshape(heads, head_dim, D)],
                                                  1).reshape(2 * heads * head_dim, D),
        "self_attn.k_proj.weight": g(p + "attn_k.weight"),
        "self_attn.v_proj.weight": g(p + "attn_v.weight"),
        "self_attn.o_proj.weight": g(p + "attn_output.weight"),
    }
    if dense:
        s.update({"mlp.gate_proj.weight": g(p + "ffn_gate.weight"), "mlp.up_proj.weight": g(p + "ffn_up.weight"),
                  "mlp.down_proj.weight": g(p + "ffn_down.weight")})
    else:
        s.update({
            "mlp.gate.weight": g(p + "ffn_gate_inp.weight"),
            "mlp.gate.e_score_correction_bias": g(p + "exp_probs_b.bias"),
            "mlp.experts.gate_up_proj": torch.cat([g(p + "ffn_gate_exps.weight"), g(p + "ffn_up_exps.weight")], 1),
            "mlp.experts.down_proj": g(p + "ffn_down_exps.weight"),
            "mlp.shared_experts.gate_proj.weight": g(p + "ffn_gate_shexp.weight"),
            "mlp.shared_experts.up_proj.weight": g(p + "ffn_up_shexp.weight"),
            "mlp.shared_experts.down_proj.weight": g(p + "ffn_down_shexp.weight"),
        })
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="the release's config.json and tokenizer.json")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--text", help="a text (its ids the release's tokenizer's, BOS first)")
    ap.add_argument("--ids", help="the ids themselves (comma separated, as tools/bench/ekld reads them): not --text")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kv-q8", action="store_true", help="K and V through ggml's Q8_0 (osmos's cache)")
    ap.add_argument("--all-logits", help="every row's logits, raw F32 T x vocab")
    ap.add_argument("--logp-out", help="rows 0 .. T - 2's log-probabilities, F32 (T - 1) x vocab: tools/bench/ekld's REF")
    ap.add_argument("--check-layer", type=int, default=-1)
    ap.add_argument("--osmos", help="osmos's dumped residuals (DIR/h<L>.f32)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.minicpm5_moe import modeling_minicpm5_moe as mod

    if not a.text and not a.ids:
        raise SystemExit("--text or --ids")
    if a.ids:
        ids = [int(x) for x in open(a.ids).read().split(",") if x.strip()]
    else:
        text = open(a.text, encoding="utf-8").read()
        ids = [BOS] + Tokenizer.from_file(os.path.join(a.ref, "tokenizer.json")).encode(text, add_special_tokens=False).ids
    ids = ids[: a.tokens]
    T = len(ids)
    config = AutoConfig.from_pretrained(a.ref)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    config.torch_dtype = torch.float32
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    if type(model).__module__ != mod.__name__:
        raise SystemExit(f"{type(model).__module__}: not transformers' minicpm5_moe")
    if a.kv_q8:
        eager = mod.eager_attention_forward
        mod.eager_attention_forward = lambda m, q, k, v, *r, **kw: eager(m, q, q8_0(k), q8_0(v), *r, **kw)

    g = Gguf(a.gguf)
    D, L, H, hd = config.hidden_size, config.num_hidden_layers, config.num_attention_heads, config.head_dim
    h = g("token_embd.weight")[torch.tensor(ids)][None]  # [1, T, D]
    pos = torch.arange(T)[None]
    rot = mod.MiniCPM5MoeRotaryEmbedding(config=config)
    cos_sin = rot(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    if a.check_layer >= 0:
        l = a.check_layer
        if l:
            h = torch.from_numpy(np.fromfile(os.path.join(a.osmos, f"h{l - 1}.f32"), np.float32).reshape(1, T, D))
        got = np.fromfile(os.path.join(a.osmos, f"h{l}.f32"), np.float32).reshape(T, D)
        layer = model.model.layers[l].to_empty(device="cpu").float()
        layer.load_state_dict(layer_state(g, l, config.mlp_layer_types[l] == "dense", H, hd), strict=True)
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
        ref = (out[0] if isinstance(out, tuple) else out)[0].numpy()
        err = np.abs(ref - got).max(1) / np.abs(ref).max()
        worst = np.argsort(-err)[:4]
        print(f"layer {l} on osmos's input: max error {err.max():.3g} of the largest; median row {np.median(err):.3g}; "
              f"rows past 1e-3: {(err > 1e-3).sum()} of {T}; worst rows {list(worst)} ({', '.join(f'{err[r]:.2g}' for r in worst)})")
        return
    rows = sorted(set(range(min(KEEP_FIRST, T))) | set(range(max(0, T - KEEP_LAST), T)))
    taps = np.zeros((L, len(rows), D), np.float32)
    for l in range(L):
        layer = model.model.layers[l].to_empty(device="cpu").float()
        layer.load_state_dict(layer_state(g, l, config.mlp_layer_types[l] == "dense", H, hd), strict=True)
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
        h = out[0] if isinstance(out, tuple) else out
        taps[l] = h[0, rows].numpy()
        model.model.layers[l] = torch.nn.Identity()  # freed
        print(f"layer {l}: |h| max {h.abs().max().item():.4g}", flush=True)
    norm = model.model.norm.to_empty(device="cpu").float()
    norm.load_state_dict({"weight": g("output_norm.weight")})
    hn = norm(h)[0]
    head = g("output.weight")
    logits = (hn[rows] @ head.T).numpy()
    lp = torch.log_softmax(torch.from_numpy(logits).double(), -1)
    nxt = [(k, r) for k, r in enumerate(rows) if r + 1 < T]
    nll = -np.mean([lp[k, ids[r + 1]].item() for k, r in nxt])
    top1 = np.mean([lp[k].argmax().item() == ids[r + 1] for k, r in nxt])
    print(f"{T} ids; the kept rows' next id: mean NLL {nll:.3f} ({len(nxt)} rows), top-1 {top1:.3f}")
    if a.all_logits:
        with open(a.all_logits, "wb") as f:
            for i in range(0, T, 256):
                f.write((hn[i:i + 256] @ head.T).numpy().astype(np.float32).tobytes())
    if a.logp_out:  # (in double, then F32: ekld's own log-softmax)
        with open(a.logp_out, "wb") as f:
            for i in range(0, T - 1, 256):
                x = (hn[i:min(i + 256, T - 1)] @ head.T).double()
                f.write(torch.log_softmax(x, -1).numpy().astype(np.float32).tobytes())
    write(a.out, {"ids": np.array(ids, np.float32), "rows": np.array(rows, np.float32), "taps": taps,
                  "final": hn[rows].numpy(), "logits": logits})
    print(f"{a.out}: {T} ids, {len(rows)} rows kept, {L} layers' taps")


if __name__ == "__main__":
    main()
