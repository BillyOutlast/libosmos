"""test_patch_gguf.py - patch_gguf.py on a base it must read and gguf-py cannot: two shards, the second holding a
type-43 tensor (osmos's MXFP8: 33 bytes a 32-value block; gguf-py's 43 is a byte a value). the patch: the base's
architecture, its note, each planned tensor at the plan's type with its .bin's bytes whole and 4,096-aligned; refused,
nothing written, for a name the base lacks or a .bin of another size.

    PYTHONPATH=<llama.cpp>/gguf-py python tools/convert/test_patch_gguf.py
"""
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "install"))
from gguf_scan import scan_header  # noqa: E402

TOOL = os.path.join(HERE, "patch_gguf.py")


def s(t):
    return struct.pack("<Q", len(t)) + t.encode()


def shard(path, kv, tensors):
    """a GGUF v3 at alignment 32: kv [(key, text)], tensors [(name, ne, ggml type, bytes)]"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, v in kv:
        head += s(k) + struct.pack("<I", 8) + s(v)
    data = b""
    for name, ne, ty, raw in tensors:
        head += s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", d) for d in ne)
        head += struct.pack("<IQ", ty, len(data))
        data += raw + b"\0" * (-len(raw) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


def run(*args):
    return subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True)


def main():
    d = tempfile.mkdtemp()
    split = [("split.count", "2")]  # (gguf_scan reads text keys whole; the split's own numbers are not this test's)
    b1, b2 = os.path.join(d, "m-00001-of-00002.gguf"), os.path.join(d, "m-00002-of-00002.gguf")
    shard(b1, [("general.architecture", "hy_v4_flash")] + split,
          [("blk.0.attn_gate.weight", [256, 4], 8, b"\x01" * (1024 // 32 * 34)),  # Q8_0: 34 bytes a 32 values
           ("blk.0.attn_norm.weight", [256], 0, b"\x00" * 1024)])
    shard(b2, split, [("per_layer_token_embd.weight", [96, 64], 43, b"\x02" * (96 * 64 // 32 * 33))])
    bins, plan, out = os.path.join(d, "bins"), os.path.join(d, "plan.txt"), os.path.join(d, "patch.gguf")
    os.makedirs(bins)
    q6 = bytes((i * 7 + 3) & 255 for i in range(210 * 4))  # Q6_K: 210 bytes a 256-value block, 4 rows
    open(os.path.join(bins, "blk.0.attn_gate.weight.bin"), "wb").write(q6)
    open(plan, "w").write("blk.0.attn_gate.weight Q6_K\n")
    r = run(b1, out, "--note", "a test's", plan, bins)
    assert r.returncode == 0, r.stderr
    arch, note = [], []

    def on_kv(key, ty, off, buf):
        if ty != 8:  # (a string's: alignment and the rest skipped)
            return
        n = int.from_bytes(buf[off:off + 8], "little")
        (arch if key == "general.architecture" else note if key == "osmos.patch" else []).append(
            buf[off + 8:off + 8 + n].decode())
    align, start, tensors = scan_header(out, need_tensors=True, on_kv=on_kv)
    assert arch == ["hy_v4_flash"] and note == ["a test's"], (arch, note)
    assert list(tensors) == ["blk.0.attn_gate.weight"], tensors
    ne, ty, off = tensors["blk.0.attn_gate.weight"]
    assert list(ne) == [256, 4] and ty == 14, (ne, ty)
    assert (start + off) % 4096 == 0, (start, off)
    with open(out, "rb") as f:
        f.seek(start + off)
        assert f.read(len(q6)) == q6
    print("  patch: the base's architecture (read past a type-43 shard), the note, Q6_K's bytes whole and aligned")

    for bad_plan, why in (("blk.9.attn_gate.weight Q6_K\n", "not the base's"),
                          ("blk.0.attn_gate.weight Q5_K\n", "bytes")):
        if os.path.exists(out):
            os.remove(out)
        open(plan, "w").write(bad_plan)
        if "blk.9" in bad_plan:
            open(os.path.join(bins, "blk.9.attn_gate.weight.bin"), "wb").write(q6)
        r = run(b1, out, plan, bins)
        assert r.returncode != 0 and why in (r.stdout + r.stderr), (bad_plan, r.stdout, r.stderr)
        assert not os.path.exists(out) and not os.path.exists(out + ".part")
    print("  refused, nothing written: a name the base lacks, a .bin the plan's type does not fill")
    print("[test_patch_gguf] ok")


if __name__ == "__main__":
    main()
