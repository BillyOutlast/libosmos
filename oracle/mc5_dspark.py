"""DSpark's reference drafts on MiniCPM5 (tests/gpu/test_mc5_dspark_gpu.hip's fixture): OpenBMB's drafter
(MiniCPM5-15B-A2.5B-DSpark-GGUF, llama.cpp's architecture dflash) as vLLM's qwen3_dspark / speculator and llama.cpp's
dflash.cpp + dspark.cpp compute it (they agree; ~/bench/minicpm5/ref), in F32 on the GGUF's values, fed by the target's
own hidden states (transformers' modeling_minicpm5_moe.py a layer at a time, oracle/mc5_forward.py's, K and V Q8_0):

- a committed position j's features: the residual after target layers 1, 7, 13, 19, 25 (the file's target_layers 2,
  8, 14, 20, 26: their inputs), concatenated -> fc -> RMSNorm (enc.output_norm) -> each draft layer's k (its k_norm a
  head, NeoX rope at j) and v - the draft layer's input norm not applied.
- a round at anchor position p (the token there: the target has not run it): the block [anchor, mask (5) x 6] at p ..
  p + 6, the target's embedding; 5 Qwen3 layers (q/k norms, NeoX rope base 5e6, GQA 32 / 2, scale 1/sqrt(128)), each
  block query attending to every context position < p and the whole block (not causal); the output norm; the target's
  head at all 7 places (sample_from_anchor: place i predicts p + i + 1).
- the markov chain: prev = anchor; logits_i = base_i + W2 W1[prev] (rank 256); the pick its argmax; prev = the pick.
  the confidence: sigmoid(proj [h_i ; W1[prev]] + b), h_i the normed hidden, prev the token before the pick.

two chains a round: over the whole vocabulary (the reference's) and over base_i's top 16 rescored (q4x_df_select's
way) - their agreement the design's question. each round's drafts against the text's own next tokens: the accepted
prefix (a greedy verify on the teacher's tokens). run with ~/.venvs/mc5:

  mc5_dspark.py --ref DIR --gguf TARGET --dspark DRAFT --text FILE --tokens N --out FILE [--every K]"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fixture import write  # noqa: E402
from mc5_forward import BOS, Gguf, layer_state, q8_0  # noqa: E402

TAPS = (1, 7, 13, 19, 25)
BLOCK, MASK, TOPK = 7, 5, 16


def rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x, pos, base=5e6):
    """NeoX rotate-half over the head (x [..., T, heads, 128], pos [T])"""
    hd = x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
    ang = pos.float()[:, None] * inv[None]
    cos, sin = torch.cat([ang.cos()] * 2, -1)[:, None], torch.cat([ang.sin()] * 2, -1)[:, None]
    rot = torch.cat([-x[..., hd // 2:], x[..., : hd // 2]], -1)
    return x * cos + rot * sin


def target_features(a, ids):
    """the target's residual after each TAPS layer, every row ([T, 5 * D]), and its head and embedding"""
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.models.minicpm5_moe import modeling_minicpm5_moe as mod

    config = AutoConfig.from_pretrained(a.ref)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    eager = mod.eager_attention_forward
    mod.eager_attention_forward = lambda m, q, k, v, *r, **kw: eager(m, q, q8_0(k), q8_0(v), *r, **kw)
    g = Gguf(a.gguf)
    T, H, hd = len(ids), config.num_attention_heads, config.head_dim
    embed = g("token_embd.weight")
    h = embed[torch.tensor(ids)][None]
    pos = torch.arange(T)[None]
    cos_sin = mod.MiniCPM5MoeRotaryEmbedding(config=config)(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    feats = []
    for l in range(max(TAPS) + 1):
        layer = model.model.layers[l].to_empty(device="cpu").float()
        layer.load_state_dict(layer_state(g, l, config.mlp_layer_types[l] == "dense", H, hd), strict=True)
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
        h = out[0] if isinstance(out, tuple) else out
        model.model.layers[l] = torch.nn.Identity()
        if l in TAPS:
            feats.append(h[0].clone())
        print(f"target layer {l}", flush=True)
    return torch.cat(feats, -1), embed, g("output.weight")


class Draft:
    """the drafter's tensors (numpy shapes: ggml's dims reversed)"""

    def __init__(self, path):
        g = Gguf(path)
        self.fc, self.hnorm, self.onorm = g("fc.weight"), g("enc.output_norm.weight"), g("output_norm.weight")
        self.w1, self.w2 = g("markov_w1.weight"), g("markov_w2.weight")  # [V, 256] each
        self.cp, self.cb = g("conf_proj.weight").reshape(-1), g("conf_proj.bias").reshape(-1)
        self.L = [{k: g(f"blk.{l}.{k}.weight") for k in ("attn_norm", "attn_q", "attn_k", "attn_v", "attn_output",
                                                          "attn_q_norm", "attn_k_norm", "ffn_norm", "ffn_gate",
                                                          "ffn_up", "ffn_down")} for l in range(5)]

    def kv(self, L, x, pos):
        k = rope(rms((x @ L["attn_k"].T).view(-1, 2, 128), L["attn_k_norm"]), pos)
        return k, (x @ L["attn_v"].T).view(-1, 2, 128)


def round_at(d, ctx_k, ctx_v, embed, head, ids, p):
    """the block at anchor position p over the context's keys (< p): its normed hidden [7, D], its base logits"""
    pos = torch.arange(p, p + BLOCK)
    x = embed[torch.tensor([ids[p]] + [MASK] * (BLOCK - 1))]
    for l, L in enumerate(d.L):
        xn = rms(x, L["attn_norm"])
        q = rope(rms((xn @ L["attn_q"].T).view(BLOCK, 32, 128), L["attn_q_norm"]), pos)
        kb, vb = d.kv(L, xn, pos)
        k = torch.cat([ctx_k[l][:p], kb]).repeat_interleave(16, 1)  # [keys, 32, 128]
        v = torch.cat([ctx_v[l][:p], vb]).repeat_interleave(16, 1)
        att = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / 128 ** 0.5, -1)
        x = x + torch.einsum("hqk,khd->qhd", att, v).reshape(BLOCK, -1) @ L["attn_output"].T
        xn = rms(x, L["ffn_norm"])
        x = x + (torch.nn.functional.silu(xn @ L["ffn_gate"].T) * (xn @ L["ffn_up"].T)) @ L["ffn_down"].T
    hn = rms(x, d.onorm)
    return hn, hn @ head.T


def chain(d, hn, base, anchor, top):
    """the markov chain's picks and confidences (top 0: the whole vocabulary; else base's top `top` rescored)"""
    prev, picks, conf = anchor, [], []
    for i in range(BLOCK):
        bias_w = d.w1[prev]
        if top:
            cand = torch.topk(base[i], top).indices
            score = base[i][cand] + d.w2[cand] @ bias_w
            pick = int(cand[int(torch.argmax(score))])
        else:
            pick = int(torch.argmax(base[i] + d.w2 @ bias_w))
        conf.append(float(torch.sigmoid(d.cp @ torch.cat([hn[i], bias_w]) + d.cb)[0]))
        picks.append(pick)
        prev = pick
    return picks, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--dspark", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--every", type=int, default=16, help="an anchor every this many positions (from 32)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    from tokenizers import Tokenizer

    text = open(a.text, encoding="utf-8").read()
    ids = ([BOS] + Tokenizer.from_file(os.path.join(a.ref, "tokenizer.json")).encode(text, add_special_tokens=False).ids)
    ids = ids[: a.tokens]
    T = len(ids)
    F, embed, head = target_features(a, ids)
    d = Draft(a.dspark)
    g = rms(F @ d.fc.T, d.hnorm)  # [T, D]
    allpos = torch.arange(T)
    ctx = [d.kv(L, g, allpos) for L in d.L]
    ctx_k, ctx_v = [c[0] for c in ctx], [c[1] for c in ctx]
    anchors = list(range(32, T - BLOCK - 1, a.every))
    full, top, cf, ct, acc_full, acc_top, agree = [], [], [], [], [], [], 0
    for p in anchors:
        hn, base = round_at(d, ctx_k, ctx_v, embed, head, ids, p)
        pf, conf_f = chain(d, hn, base, ids[p], 0)
        pt, conf_t = chain(d, hn, base, ids[p], TOPK)
        full.append(pf), top.append(pt), cf.append(conf_f), ct.append(conf_t)
        agree += sum(x == y for x, y in zip(pf, pt))
        for picks, acc in ((pf, acc_full), (pt, acc_top)):
            n = 0
            while n < BLOCK and picks[n] == ids[p + 1 + n]:
                n += 1
            acc.append(n)
    A = len(anchors)
    print(f"{A} rounds: the teacher's tokens accepted a round - whole vocabulary {np.mean(acc_full):.2f}, top {TOPK} "
          f"{np.mean(acc_top):.2f} (+1 the verify's own); the two chains' picks agree {agree} of {A * BLOCK}")
    write(a.out, {"ids": np.array(ids, np.float32), "anchors": np.array(anchors, np.float32),
                  "drafts": np.array(full, np.float32), "drafts_top": np.array(top, np.float32),
                  "conf": np.array(cf, np.float32), "conf_top": np.array(ct, np.float32),
                  "accepted": np.array(acc_full, np.float32), "accepted_top": np.array(acc_top, np.float32)})
    print(f"{a.out}: {T} ids, {A} rounds")


if __name__ == "__main__":
    main()
