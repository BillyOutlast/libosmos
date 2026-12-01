#!/usr/bin/env python3
"""overlay.py <source first shard> <out.gguf> <layers: 0-9,20> [kinds: gate,up,down] - an OVERLAY of the source's
routed experts for those layers (blk.L.ffn_{kind}_exps.weight), cloned (btrfs: no space) - kld's OVERLAY tries
them in another pack (evo-A with UD-IQ2_XXS's experts in some layers)"""
import os, re, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "convert"))
import gguf_assemble as A  # noqa: E402
import gguf_delta as D  # noqa: E402
src, out, spec = sys.argv[1:4]
kinds = sys.argv[4].split(',') if len(sys.argv) > 4 else ['gate', 'up', 'down']
layers = set()
for part in spec.split(','):
    a, _, b = part.partition('-')
    layers |= set(range(int(a), int(b or a) + 1))
T = D.tensors(src)
keep = []
for name, (p, dims, ty, off, nb) in T.items():
    m = re.fullmatch(r'blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight', name)
    if m and int(m[1]) in layers and m[2] in kinds:
        keep.append((name, p, dims, ty, off, nb))
kv = [A.s("general.alignment") + struct.pack("<II", 4, 32)]
entries = [(n, d, t, p, off, nb) for n, p, d, t, off, nb in keep]
total, cloned = A.write_cloned_gguf(out + ".part", 3, len(kv), b"".join(kv), 32, entries)
os.rename(out + ".part", out)
print(f"{out}: {len(keep)} tensors, layers {spec}, {total / 1e9:.1f} GB ({cloned / 1e9:.1f} cloned)")
