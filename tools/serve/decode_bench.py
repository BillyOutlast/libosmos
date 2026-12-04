#!/usr/bin/env python3
"""tools/serve/decode_bench.py - fast pure multi-lane decode scaling and bit-exactness check on osmos-serve.

    python tools/serve/decode_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \\
        --prompts <token dir> [--streams 1,2,4,8] [--modes plain,drafted] \\
        [--prompt-len 2048] [--decode 128] [--json out.json] [--against base.json]

every stream receives its own slice of calib16k.txt (offset i * --stride, length --prompt-len) and generates up to
--decode greedy tokens concurrently. reports clean decode throughput strictly after all streams finish prompt prefill,
scaling vs the first stream count, and verifies every stream's answer hashes identically across every stream count and
mode (and --against, when given). exit 0 iff every stream answered with zero hash diffs.
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import Multi, hash_tokens, read_ids  # noqa: E402


def run_one(exe, args, env, prompts, decode, spec):
    eng = Multi(exe, args, env)
    n = len(prompts)
    send_mu = threading.Lock()
    start = threading.Barrier(n + 1)
    results, errors = {}, []

    def worker(i):
        rid = i + 1
        start.wait()
        try:
            with send_mu:
                ts = time.monotonic()
                eng.send(rid, prompts[i], decode, spec=spec)
            r = eng.wait(rid)
            if "err" in r or not r["tokens"]:
                raise RuntimeError(f"stream {i}: {r.get('err', 'no tokens')}")
            with eng.cv:
                times = [t for t, kind, rr in eng.log if kind == "T" and rr == rid]
            results[i] = {
                "stream": i,
                "tokens": len(r["tokens"]),
                "hash": f"{hash_tokens(r['tokens']):016x}",
                "first": times[0] - ts,
                "times": times,
                "accepted": int(r["done"][7]) if len(r["done"]) >= 9 else 0,
                "drafted": int(r["done"][8]) if len(r["done"]) >= 9 else 0,
            }
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for th in threads:
        th.start()
    start.wait()
    for th in threads:
        th.join()
    eng.quit()

    if errors or len(results) != n:
        return {"streams": n, "errors": errors, "turns": [], "clean": 0.0, "dur": 0.0, "accept": None}

    t0 = max(r["times"][0] for r in results.values())
    t1 = max(r["times"][-1] for r in results.values())
    dur = t1 - t0
    clean_toks = sum(sum(1 for t in r["times"] if t > t0) for r in results.values())
    tot_toks = sum(r["tokens"] for r in results.values())
    acc = sum(r["accepted"] for r in results.values())
    dr = sum(r["drafted"] for r in results.values())
    turns = [{k: v for k, v in results[i].items() if k != "times"} for i in range(n)]
    return {
        "streams": n,
        "errors": [],
        "turns": turns,
        "tokens": tot_toks,
        "clean_tokens": clean_toks,
        "dur": dur,
        "clean": clean_toks / dur if dur > 0 else 0.0,
        "accepted": acc,
        "drafted": dr,
        "accept": acc / dr if dr else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--model", required=True)
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--dspark", help="drafter path (enables drafted mode)")
    ap.add_argument("--picks")
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--modes", help="plain,drafted (default: plain, and drafted with --dspark)")
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--stride", type=int, default=512)
    ap.add_argument("--decode", type=int, default=128)
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--max-tokens", default="4096")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--osmos-flag", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--json", help="write results and hashes here")
    ap.add_argument("--against", help="earlier --json: verify every stream hash matches")
    a = ap.parse_args()

    counts = [int(x) for x in a.streams.split(",")]
    modes = a.modes.split(",") if a.modes else ["plain"] + (["drafted"] if a.dspark else [])
    bad = [m for m in modes if m not in ("plain", "drafted")]
    if bad or not modes:
        return print(f"--modes: plain and/or drafted, not {a.modes!r}", file=sys.stderr) or 2
    if "drafted" in modes and not a.dspark:
        return print("--modes drafted needs --dspark (the drafter): nothing would be checked", file=sys.stderr) or 2
    ids = read_ids(f"{a.prompts}/calib16k.txt")
    max_n = max(counts)
    prompts = []
    for i in range(max_n):
        off = (i * a.stride) % len(ids)
        toks = (ids + ids)[off:off + a.prompt_len]
        prompts.append(toks)

    env = dict(os.environ)
    for kv in a.env:
        k, v = kv.split("=", 1)
        env[k] = v

    print(f"streams {a.streams}, modes {','.join(modes)}: prompt_len {a.prompt_len}, decode {a.decode}, "
          f"budget {a.budget}, ctx {a.ctx}", flush=True)
    runs, ok = [], True
    for mode in modes:
        for n in counts:
            args = (["--model", a.model]
                    + (["--engram", a.engram] if a.engram else [])
                    + (["--stream-ngram"] if a.stream_ngram else [])
                    + (["--dspark", a.dspark] if a.dspark and mode == "drafted" else [])
                    + (["--picks", a.picks] if a.picks else [])
                    + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                       "--parallel", str(n), "--no-slots"]
                    + a.osmos_flag)
            res = run_one(a.exe, args, env, prompts[:n], a.decode, 1 if mode == "drafted" else 0)
            res["mode"] = mode
            runs.append(res)
            ok &= not res["errors"] and len(res["turns"]) == n
            acc_s = f"  acc={res['accepted']}/{res['drafted']} ({100 * res['accept']:.1f}%)" if res["accept"] is not None else ""
            print(f"  {mode:7s} S={n}: {res['clean']:6.1f} tok/s  ({res.get('clean_tokens', 0)}/{res.get('tokens', 0)} tok "
                  f"in {res['dur']:.2f}s){acc_s}", flush=True)
            for e in res["errors"]:
                print(f"    ERR {e}", flush=True)

    seen, diff = {}, []
    for res in runs:
        for t in res["turns"]:
            key = str(t["stream"])
            if seen.setdefault(key, (t["hash"], res["mode"], res["streams"]))[0] != t["hash"]:
                h, m, c = seen[key]
                diff.append(f"stream {key}: {t['hash']} at {res['mode']} S={res['streams']}, {h} at {m} S={c}")
    if a.against:
        old = json.load(open(a.against)).get("hashes", {})
        for key, (h, _, _) in sorted(seen.items()):
            if key not in old:
                diff.append(f"stream {key}: missing in {a.against}")
            elif old[key] != h:
                diff.append(f"stream {key}: {h}, {old[key]} in {a.against}")
    if not seen:
        diff.append("no stream answered: nothing was checked")
    for d in diff:
        print(f"  DIFFERENT {d}", flush=True)

    print("\nscaling (clean pure-decode tok/s; x first stream count):")
    for mode in modes:
        base = next((r["clean"] for r in runs if r["mode"] == mode and r["streams"] == counts[0]), 0.0)
        print(f"  {mode:8s} " + "  ".join(
            f"{r['streams']}: {r['clean']:6.1f} ({r['clean'] / base if base else 0.0:.2f}x)"
            for r in runs if r["mode"] == mode))

    if a.json and seen:
        json.dump({"hashes": {k: v[0] for k, v in seen.items()}, "runs": runs}, open(a.json, "w"), indent=1)
    ok &= not diff
    print("\nevery stream answered, every answer bit-exact" if ok else "\nFAILED: error or hash diff above", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
