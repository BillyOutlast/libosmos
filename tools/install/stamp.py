"""a GGUF's split stamp (split.no, split.count): where in the header its two values are, read, written in place,
and the file's SHA-256 as published (those two values read as another stamp) - the rest of the bytes as they are.

the header walked as GGUF v3 lays it out (the key-values before the tensor infos), not searched for: a value's place
is the parse's, and an integer's width is its type's."""
import hashlib
import struct

from gguf_scan import GgufScanError, INT_FMTS, scan_header

_HEAD = 1 << 24          # the most of a header read: unsloth's are ~6 MB with the tokenizer
_CHUNK = 1 << 24         # a hash's read


class StampError(Exception):
    pass


def _fields(path):
    """{'split.no': (offset, fmt), 'split.count': (offset, fmt)} - each value's place and width"""
    found = {}

    def on_kv(key, t, off, _buf):
        if key in ("split.no", "split.count"):
            if t not in INT_FMTS:
                raise StampError(f"{path}: {key} is not an integer")
            found[key] = (off, INT_FMTS[t])

    try:
        scan_header(path, max_head=_HEAD, need_tensors=False, on_kv=on_kv)
    except GgufScanError as e:
        raise StampError(str(e)) from None
    if set(found) != {"split.no", "split.count"}:
        raise StampError(f"{path}: no split stamp")
    return found


def read(path):
    """(no, count): no 1-based"""
    fields = _fields(path)
    out = []
    with open(path, "rb") as f:
        for key in ("split.no", "split.count"):
            off, fmt = fields[key]
            f.seek(off)
            out.append(struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0])
    return out[0] + 1, out[1]


def _values(path, no, count):
    fields = _fields(path)
    return {fields["split.no"][0]: struct.pack(fields["split.no"][1], no - 1),
            fields["split.count"][0]: struct.pack(fields["split.count"][1], count)}


def write(path, no, count):
    """the stamp set to (no, count) in place: two values of the header, nothing else"""
    if not 1 <= no <= count:
        raise StampError(f"{path}: stamp {no} of {count}")
    with open(path, "r+b") as f:
        for off, v in _values(path, no, count).items():
            f.seek(off)
            f.write(v)


def canonical_sha256(path, published):
    """the SHA-256 of the file with its stamp read as `published` (no, count)"""
    patch = _values(path, *published)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        at = 0
        while True:
            chunk = bytearray(f.read(_CHUNK))
            if not chunk:
                break
            for off, v in patch.items():
                if at <= off < at + len(chunk):
                    chunk[off - at:off - at + len(v)] = v  # (a header value never straddles: the head is one read)
            h.update(chunk)
            at += len(chunk)
    return h.hexdigest()
