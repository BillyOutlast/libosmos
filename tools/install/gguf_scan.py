"""Standalone stdlib GGUF v3 header scanner shared by tools/install/stamp.py and overlay_q4x.py."""
import struct

INT_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
FIXED_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY, UINT32 = 8, 9, 4
DEFAULT_ALIGN = 32


class GgufScanError(Exception):
    pass


def scan_header(path, max_head=1 << 26, need_tensors=False, on_kv=None):
    """Walk a GGUF v3 header up to max_head bytes.

    Calls on_kv(key, ty, offset, read_text, buf) before skipping each KV's value if provided.
    Returns (align, data_start, tensors) where tensors is {name: (dims, ty, offset)} if need_tensors else {}.
    """
    with open(path, "rb") as f:
        b = f.read(max_head)
    o = 0

    def take(fmt):
        nonlocal o
        sz = struct.calcsize(fmt)
        if o + sz > len(b):
            raise GgufScanError(f"{path}: a header longer than this reads, or truncated")
        v = struct.unpack_from(fmt, b, o)[0]
        o += sz
        return v

    def text():
        nonlocal o
        n = take("<Q")
        if o + n > len(b):
            raise GgufScanError(f"{path}: a string past the header")
        t = b[o:o + n].decode("utf-8", "replace")
        o += n
        return t

    def skip(ty):
        nonlocal o
        if ty == STRING:
            text()
        elif ty == ARRAY:
            sub, n = take("<I"), take("<Q")
            if sub in FIXED_SIZES:
                o += FIXED_SIZES[sub] * n
                if o > len(b):
                    raise GgufScanError(f"{path}: an array past the header")
            else:
                for _ in range(n):
                    skip(sub)
        elif ty in FIXED_SIZES:
            o += FIXED_SIZES[ty]
            if o > len(b):
                raise GgufScanError(f"{path}: a value past the header")
        else:
            raise GgufScanError(f"{path}: a value of type {ty}")

    if b[:4] != b"GGUF":
        raise GgufScanError(f"{path}: not a GGUF")
    o = 4
    if take("<I") != 3:
        raise GgufScanError(f"{path}: not GGUF version 3")
    n_t, n_kv = take("<Q"), take("<Q")
    align = DEFAULT_ALIGN
    for _ in range(n_kv):
        k = text()
        ty = take("<I")
        val_off = o
        if on_kv is not None:
            on_kv(k, ty, val_off, b)
        if k == "general.alignment" and ty == UINT32:
            align = take("<I")
        else:
            skip(ty)
    tensors = {}
    if need_tensors:
        for _ in range(n_t):
            name, nd = text(), take("<I")
            dims = [take("<Q") for _ in range(nd)]
            tensors[name] = (dims, take("<I"), take("<Q"))
    data_start = o + (-o % align)
    return align, data_start, tensors
