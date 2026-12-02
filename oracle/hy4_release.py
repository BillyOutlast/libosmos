"""the release's own routed experts under a GGUF's names, for oracle/hy4_forward.py --release: tencent/Hy4-flash's
BF16 safetensors (the checkpoint as published) read in place, an expert at a time - blk.L.ffn_gate_exps / ffn_up_exps
from model.layers.L.mlp.experts.gate_up_proj ([E][2 I][latent]: gate the first I rows, up the next - checked against
AngelSlim's GGUF, correlation 0.997 / interleaved ~0, 2026-12-02), ffn_down_exps from experts.down_proj ([E][latent]
[I]). every other tensor the GGUF's (its dense weights AngelSlim's Q8_0 of the release, its head the release's BF16):
a reference whose experts are the release's, not a quant's."""
import json
import re
import struct

import numpy as np

_EXPS = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")


class Release:
    def __init__(self, base, release_dir):
        self.base, self.dir = base, release_dir
        self.kv, self.tensors = base.kv, base.tensors
        self.index = json.load(open(f"{release_dir}/model.safetensors.index.json"))["weight_map"]
        self.heads = {}

    def _head(self, fn):
        if fn not in self.heads:
            with open(f"{self.dir}/{fn}", "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[fn] = (8 + n, json.loads(f.read(n)))
        return self.heads[fn]

    def _bf16(self, name, e, rows):
        fn = self.index[name]
        start, h = self._head(fn)
        m = h[name]
        assert m["dtype"] == "BF16" and len(m["shape"]) == 3, (name, m["dtype"], m["shape"])
        _, r, c = m["shape"]
        lo, hi = rows if rows else (0, r)
        with open(f"{self.dir}/{fn}", "rb") as f:
            f.seek(start + m["data_offsets"][0] + (e * r + lo) * c * 2)
            raw = np.frombuffer(f.read((hi - lo) * c * 2), dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(hi - lo, c)

    def expert(self, name, e):
        m = _EXPS.fullmatch(name)
        if not m:
            return self.base.expert(name, e)
        L, kind = int(m[1]), m[2]
        want = tuple(reversed(self.base.tensors[name][0][:2]))  # the GGUF's [rows][cols] for one expert
        if kind == "down":
            x = self._bf16(f"model.layers.{L}.mlp.experts.down_proj", e, None)
        else:
            I = want[0]
            x = self._bf16(f"model.layers.{L}.mlp.experts.gate_up_proj", e, (0, I) if kind == "gate" else (I, 2 * I))
        assert x.shape == want, (name, x.shape, want)
        return x

    def __getattr__(self, attr):
        return getattr(self.base, attr)
