#!/usr/bin/env python3
"""requant_hy4_exps.py <first shard> <release dir> <imatrix.gguf> <type> <out dir> [layers a-b] [threads] - Hy4-flash's
routed experts requantized from the release's BF16 (tencent/Hy4-flash: experts.gate_up_proj split - gate the first I
rows, up the next; experts.down_proj) with ggml's quantizers (llama.cpp's libggml-base, MIT), each expert with its own
imatrix column (tools/bench/hy4_calib IMATRIX=: in_sum2 / counts; an expert never picked: none). writes
out/<type>/<name>.bin (its experts in order), out/plan_<type>.txt (tools/convert/patch_gguf.py's plan) and out/err.tsv:
a tensor's imatrix-weighted relative error against BF16 over every expert, and on every 16th expert ours beside the
pack's own (the stock GGUF's, decoded by oracle/hy4_gguf.py). a tensor done is skipped on a re-run. 0.22.3's
osmos-evo-hy4: IQ4_XS, every layer (DESIGN.md "0.22.3").
env GGML_LIB: libggml-base.so (default ~/Projects/llama.cpp/build-hip/bin/libggml-base.so)"""
import ctypes, json, os, struct, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'oracle'))
from hy4_gguf import Gguf

first, rel, imat, tname, out = sys.argv[1:6]
lay = sys.argv[6] if len(sys.argv) > 6 else '1-41'
threads = int(sys.argv[7]) if len(sys.argv) > 7 else 24
TY = {'IQ4_XS': 23, 'IQ4_NL': 20, 'Q4_K': 12, 'Q3_K': 11, 'Q5_K': 13, 'Q4_0': 2}[tname]
lib = ctypes.CDLL(os.environ.get('GGML_LIB', os.path.expanduser('~/Projects/llama.cpp/build-hip/bin/libggml-base.so')))
lib.ggml_quantize_chunk.restype = ctypes.c_size_t
lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_int64, ctypes.c_void_p]
lib.ggml_row_size.restype = ctypes.c_size_t
lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
lib.ggml_quantize_init.argtypes = [ctypes.c_int]
lib.ggml_quantize_init(TY)
class Traits(ctypes.Structure):
    _fields_ = [('type_name', ctypes.c_char_p), ('blck_size', ctypes.c_int64), ('blck_size_interleave', ctypes.c_int64),
                ('type_size', ctypes.c_size_t), ('is_quantized', ctypes.c_bool), ('to_float', ctypes.c_void_p),
                ('from_float_ref', ctypes.c_void_p)]
lib.ggml_get_type_traits.restype = ctypes.POINTER(Traits)
tr = lib.ggml_get_type_traits(TY).contents
assert tr.type_name.decode().upper() == tname, tr.type_name
to_float = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)(tr.to_float)

base, im = Gguf(first), Gguf(imat)
index = json.load(open(f'{rel}/model.safetensors.index.json'))['weight_map']
def st(name):
    fn = f'{rel}/{index[name]}'
    with open(fn, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]; m = json.loads(f.read(n))[name]
    assert m['dtype'] == 'BF16', m
    return fn, 8 + n + m['data_offsets'][0], m['shape']
def bf16(fn, off, count):
    with open(fn, 'rb') as f:
        f.seek(off); raw = np.frombuffer(f.read(count * 2), dtype=np.uint16)
    return (raw.astype(np.uint32) << 16).view(np.float32)

for d in (f'{out}/{tname}',):
    os.makedirs(d, exist_ok=True)
plan_p, err_p = f'{out}/plan_{tname}.txt', f'{out}/err.tsv'
done = set(l.split()[0] for l in open(plan_p)) if os.path.exists(plan_p) else set()
a, b = map(int, lay.split('-'))
pool = ThreadPoolExecutor(threads)

def quant(w, imp):  # one expert [rows][cols] F32 -> bytes, dequantized
    rows, cols = w.shape
    size = lib.ggml_row_size(TY, cols) * rows
    buf = ctypes.create_string_buffer(size)
    w = np.ascontiguousarray(w)
    assert lib.ggml_quantize_chunk(TY, w.ctypes.data, buf, 0, rows, cols,
                                   imp.ctypes.data if imp is not None else None) == size
    q = np.empty(rows * cols, np.float32)
    to_float(ctypes.cast(buf, ctypes.c_void_p), q.ctypes.data, rows * cols)
    return buf.raw, q.reshape(rows, cols)

def werr(w, q, imp):
    i = imp if imp is not None else np.ones(w.shape[1], np.float32)
    return float((((w - q) ** 2) * i).sum()), float(((w ** 2) * i).sum())

for L in range(a, b + 1):
    gu = st(f'model.layers.{L}.mlp.experts.gate_up_proj'); dn = st(f'model.layers.{L}.mlp.experts.down_proj')
    for kind in ('gate', 'up', 'down'):
        name = f'blk.{L}.ffn_{kind}_exps.weight'
        if name in done:
            continue
        t0 = time.time()
        dims = base.tensors[name][0]; cols, rows, E = int(dims[0]), int(dims[1]), int(dims[2])
        s2 = im.tensor(f'{name}.in_sum2').reshape(E, cols); cnt = im.tensor(f'{name}.counts').reshape(E)
        fn, off, shape = dn if kind == 'down' else gu
        R = shape[1]
        def one(e):
            if kind == 'down':
                w = bf16(fn, off + e * R * cols * 2, R * cols).reshape(rows, cols)
            else:
                lo = 0 if kind == 'gate' else rows
                w = bf16(fn, off + (e * R + lo) * cols * 2, rows * cols).reshape(rows, cols)
            imp = (s2[e] / cnt[e]).astype(np.float32) if cnt[e] > 0 else None
            raw, q = quant(w, imp)
            n, d = werr(w, q, imp)
            side = None
            if e % 16 == 0:
                s = base.expert(name, e).reshape(rows, cols)
                side = (n, werr(w, s, imp)[0], d)
            return raw, n, d, side
        res = list(pool.map(one, range(E)))
        path = f'{out}/{tname}/{name}.bin'
        with open(path + '.part', 'wb') as f:
            for r in res:
                f.write(r[0])
        os.replace(path + '.part', path)
        N, D = sum(r[1] for r in res), sum(r[2] for r in res)
        sd = [r[3] for r in res if r[3]]
        ours, stock, sden = (sum(x[i] for x in sd) for i in range(3))
        stock_ty = base.tensors[name][1]
        line = f'{name}\t{tname}\t{N / D:.5f}\tsample ours {ours / sden:.5f} stock(ty {stock_ty}) {stock / sden:.5f}\t{time.time() - t0:.0f}s'
        open(err_p, 'a').write(line + '\n'); print(line, flush=True)
        open(plan_p, 'a').write(f'{name} {tname}\n')
