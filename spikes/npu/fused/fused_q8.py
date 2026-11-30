# Dense Q8_0 -> BFP16 gate+up kernel for AMD XDNA 2 (osmos1.7b / LFM3 FFN: 256 x 2048 -> 1024/1280 cols of gate & up)
# Uses 8-column SPLIT_MATS (cols 0..3 = gate, cols 4..7 = up) so A is streamed once per pass, draining directly into
# Y_gate[:, 0:N_MAT] and Y_up[:, 0:N_MAT] with full output stride N_STRIDE (7680 for osmos1.7b) — zero copy/unpack!
#   MODEL=lfm3 NR=32 python3 fused_q8.py
import os, sys, numpy as np
import aie.iron as iron
from aie.iron import ExternalFunction, In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.config import cxx_header_path
from aie.utils.benchmark import run_iters
from aie.utils import bfp as B

HERE = os.path.dirname(os.path.abspath(__file__))
KD = os.path.expanduser('~/Projects/mlir-aie/aie_kernels')

COLS, ROWS = 8, 4
MAT_COLS = COLS // 2                            # cols 0..3 = gate, cols 4..7 = up
K = int(os.environ.get('K', '2048'))
NR = int(os.environ.get('NR', '32'))            # 32 -> 1024 cols/mat (2 passes); 40 -> 1280 cols/mat (2 passes)
PASSES = int(os.environ.get('PASSES', '2'))
N_MAT = PASSES * MAT_COLS * ROWS * NR           # 1024 (NR=32) or 1280 (NR=40) per matrix
N_STRIDE = int(os.environ.get('N_STRIDE', '7680'))
M_TILE = int(os.environ.get('M_TILE', '32' if NR == 32 else '16'))
M = int(os.environ.get('M', '256'))
HALVES = M // M_TILE
K_STEP = int(os.environ.get('K_STEP', '128'))
WD = int(os.environ.get('WD', '2' if NR == 32 else '1'))
STEPS = K // K_STEP
G_STEP = K_STEP // 32
W_BLK = 34
assert M % M_TILE == 0 and K % K_STEP == 0 and N_MAT <= N_STRIDE

RB = (K // 32) * W_BLK
RW = RB // 4
WS = (G_STEP * W_BLK) // 4
WT = NR * WS
AT = (M_TILE * K_STEP * 9 // 8) // 4
CT = M * NR
TW = N_MAT * RW
TA = STEPS * HALVES * AT
TC = M * N_STRIDE                               # full strided output view (256 x 7680 floats)

def tap(total, off, sizes, strides):
    return TensorAccessPattern((total,), off, sizes, strides)

@iron.jit
def fused_q8(wg: In, wu: In, a: In, cg: Out, cu: Out):
    i32, f32 = np.dtype[np.int32], np.dtype[np.float32]
    wt = np.ndarray[(WT,), i32]
    at = np.ndarray[(AT,), i32]
    ct = np.ndarray[(CT,), f32]
    step = ExternalFunction(
        "fused_q8_step", source_file=os.path.join(HERE, "fused_q8.cc"),
        arg_types=[wt, at, ct, np.int32, np.int32], include_dirs=[cxx_header_path(), KD, HERE],
        compile_flags=[f"-DN_ROWS={NR}", f"-DM_TILE={M_TILE}", f"-DHALVES={HALVES}",
                       f"-DK_STEP={K_STEP}", f"-DROWMAJOR={STEPS}"]
    )
    a3 = ObjectFifo(at, name="A3", depth=2)
    a2 = a3.cons().forward(obj_type=at, name="A2", depth=2)
    w_l3, c_l3, workers = [], [], []
    for col in range(COLS):
        w3 = ObjectFifo(np.ndarray[(ROWS * WT,), i32], name=f"W3_{col}", depth=2)
        w2 = w3.cons().split([WT * r for r in range(ROWS)], obj_types=[wt] * ROWS,
                             names=[f"W2_{col}_{r}" for r in range(ROWS)], depths=[WD] * ROWS)
        c3 = ObjectFifo(np.ndarray[(ROWS * CT,), f32], name=f"C3_{col}", depth=1)
        c2 = c3.prod().join([CT * r for r in range(ROWS)], obj_types=[ct] * ROWS,
                            names=[f"C2_{col}_{r}" for r in range(ROWS)], depths=[1] * ROWS)
        w_l3.append(w3)
        c_l3.append(c3)
        for r in range(ROWS):
            def body(ai, wi, co, fn):
                for _ in range_(PASSES):
                    cc = co.acquire(1)
                    for s in range_(STEPS):
                        xw = wi.acquire(1)
                        for h in range_(HALVES):
                            xa = ai.acquire(1)
                            fn(xw, xa, cc, s, h)
                            ai.release(1)
                        wi.release(1)
                    co.release(1)
            workers.append(Worker(body, fn_args=[a2.cons(), w2[r].cons(), c2[r].prod(), step],
                                  tile=Tile(col, 2 + r), stack_size=0x1100))

    def seq(WG, WU, A, CG, CU, ap, *hs):
        wp, cp = hs[:COLS], hs[COLS:]
        inner_a = next(d for d in range(1024, 0, -1) if TA % d == 0)
        ap.fill(A, tap=tap(TA, 0, [PASSES, TA // inner_a, inner_a], [0, inner_a, 1]))
        for col in range(COLS):
            mc = col % MAT_COLS
            Wm = WG if col < MAT_COLS else WU
            base = mc * ROWS * NR * RW
            wp[col].fill(Wm, tap=tap(TW, base, [PASSES, STEPS, ROWS * NR, WS],
                                     [MAT_COLS * ROWS * NR * RW, WS, RW, 1]))
        for col in range(COLS):
            mc = col % MAT_COLS
            Cm = CG if col < MAT_COLS else CU
            # Direct strided drain into Cm[0..M-1, 0..N_MAT-1] with row stride N_STRIDE!
            cp[col].drain(Cm, tap=tap(TC, mc * ROWS * NR, [PASSES, ROWS, M, NR],
                                      [MAT_COLS * ROWS * NR, NR, N_STRIDE, 1]), wait=True)

    rt = Runtime(seq, [np.ndarray[(TW,), i32], np.ndarray[(TW,), i32], np.ndarray[(TA,), i32],
                       np.ndarray[(TC,), f32], np.ndarray[(TC,), f32], a3.prod()]
                 + [f.prod() for f in w_l3] + [f.cons() for f in c_l3])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

def main():
    sys.path.insert(0, os.path.expanduser('~/Projects/llama.cpp/gguf-py'))
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader("/home/sirg/Models/osmos/osmos1.7b/osmos1.7b-Q8_0.gguf")
    wg_raw = wu_raw = tt = None
    for t in r.tensors:
        if t.name == "blk.0.ffn_gate.weight":
            wg_raw = np.asarray(t.data).reshape(-1).view(np.uint8)[:N_MAT * RB].copy()
            tt = t.tensor_type
        elif t.name == "blk.0.ffn_up.weight":
            wu_raw = np.asarray(t.data).reshape(-1).view(np.uint8)[:N_MAT * RB].copy()
    assert wg_raw is not None and wu_raw is not None
    Wgf = dequantize(wg_raw, tt).astype(np.float32).reshape(N_MAT, K)
    Wuf = dequantize(wu_raw, tt).astype(np.float32).reshape(N_MAT, K)

    rng = np.random.default_rng(7)
    A = rng.standard_normal((M, K)).astype(np.float32) * 0.5
    a_pieces = []
    for s in range(STEPS):
        for h in range(HALVES):
            tile = A[h * M_TILE:(h + 1) * M_TILE, s * K_STEP:(s + 1) * K_STEP]
            sub = tile.reshape(M_TILE // 8, 8, K_STEP // 8, 8).transpose(0, 2, 1, 3)
            a_pieces.append(B.encode(sub, rounding='conv_even').reshape(-1))
    a_bytes = np.concatenate(a_pieces)

    wgt = iron.tensor(wg_raw.view(np.int32), dtype=np.int32, device="npu")
    wut = iron.tensor(wu_raw.view(np.int32), dtype=np.int32, device="npu")
    at = iron.tensor(a_bytes.view(np.int32), dtype=np.int32, device="npu")
    # Fill trailing columns [N_MAT, N_STRIDE) with sentinel 123.5 to prove strided drain NEVER clobbers GPU columns!
    cg_init = np.full(TC, 123.5, dtype=np.float32)
    cu_init = np.full(TC, -456.25, dtype=np.float32)
    cgt = iron.tensor(cg_init, dtype=np.float32, device="npu")
    cut = iron.tensor(cu_init, dtype=np.float32, device="npu")

    bench = run_iters(fused_q8, wgt, wut, at, cgt, cut, warmup=3, iters=15)
    cg_got = cgt.numpy().reshape(M, N_STRIDE)
    cu_got = cut.numpy().reshape(M, N_STRIDE)
    assert np.all(cg_got[:, N_MAT:] == 123.5), "strided drain clobbered gate sentinel!"
    assert np.all(cu_got[:, N_MAT:] == -456.25), "strided drain clobbered up sentinel!"

    ref_g = A.astype(np.float64) @ Wgf.astype(np.float64).T
    ref_u = A.astype(np.float64) @ Wuf.astype(np.float64).T
    corr_g = float(np.corrcoef(cg_got[:, :N_MAT].ravel(), ref_g.ravel())[0, 1])
    corr_u = float(np.corrcoef(cu_got[:, :N_MAT].ravel(), ref_u.ravel())[0, 1])
    us = bench.npu.avg_us
    flop = 2 * 2 * M * N_MAT * K
    print(f"lfm3 q8_0 gate+up ({M}x{K} -> 2x{N_MAT} strided {N_STRIDE}, NR={NR}, MT={M_TILE}): "
          f"corr=({corr_g:.6f}, {corr_u:.6f}), sentinels untouched; {us:.1f} us -> {flop / us / 1e6:.2f} TFLOP/s ({flop / 1e9:.2f} GFLOP)")

if __name__ == "__main__":
    main()
