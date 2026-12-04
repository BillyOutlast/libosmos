#!/usr/bin/env python3
"""tools/serve/throughput_bench.py - total throughput at 1, 2, 4 and 8 streams on osmos-serve --parallel N, the same
seeded work at every count: stream i's prompts and answers its own whatever the count, so its answers must hash the
same at each (lanes batched never change a lane's tokens) - and drafted the same as plain.

    python tools/serve/throughput_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \\
        --prompts <the pack's token files> [--streams 1,2,4,8] [--modes drafted,plain] [--json out.json]

each stream two conversations, four turns of 2,000-4,000 new tokens (seeded), answers up to --answer tokens, greedy:

  A1   a fresh conversation: its prompt read whole
  A2   A continued in place (its lane holds it)
  --   every stream waits here: each lane idle, holding its A
  B1   a second conversation: its lane's A set aside to the slot folder (--slot-ram-gb 0: straight to the SSD)
  --   every stream waits here: each lane holding a B
  A3   A taken back from the slot folder (no lane holds it), B set aside

no time between turns (a stream's next sent when its answer ends): the engine kept busy. per count: answer tokens
over the wall; decode tok/s (answer tokens over the time any stream was decoding; and over the time none read a
prompt beside it - the scaling's) and each stream's own; new prompt
tokens over the time any was reading; first token by how its turn was served (fresh / in place / from the SSD).
exit 0: every turn answered, every stream's hashes the same at every count and mode (and --against's, if given).
"""
import argparse
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_bench import Text, pct  # noqa: E402
from drive import Multi, hash_tokens, read_ids  # noqa: E402
from session_bench import gpu_mib  # noqa: E402

TURNS = (("A", "A1"), ("A", "A2"), ("B", "B1"), ("A", "A3"))
WAIT_BEFORE = {"B1": 0, "A3": 1}  # the barriers: before B1 every lane holds its A; before A3, its B
SERVED = {"A1": "fresh", "A2": "in place", "B1": "fresh", "A3": "from the SSD"}


def workload(seed, i, lo, hi):
    """stream i's turns' new tokens: seeded by the stream alone, so the same at every count"""
    rng = random.Random(f"{seed}.{i}")
    return [rng.randint(lo, hi) for _ in TURNS]


def union(spans):
    """the time covered by (start, end) spans, overlaps once"""
    total, end = 0.0, None
    for s, e in sorted(spans):
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def merged(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def clean_decode(ts):
    """answer tokens over the time some stream decodes and none reads a prompt (another's prompt read in the same
    rounds slows a decode: the plain union mixes the two), each turn's tokens spread evenly over its decode span"""
    reads, win = merged([t["read"] for t in ts]), []
    for s, e in merged([t["decode"] for t in ts]):
        cur = s
        for rs, re_ in reads:
            if re_ <= cur or rs >= e:
                continue
            if rs > cur:
                win.append((cur, rs))
            cur = max(cur, re_)
        if cur < e:
            win.append((cur, e))
    dur, tok = sum(e - s for s, e in win), 0.0
    for t in ts:
        s0, e0 = t["decode"]
        if e0 > s0:
            tok += t["tokens"] * sum(max(0.0, min(e, e0) - max(s, s0)) for s, e in win) / (e0 - s0)
    return tok / dur if dur else 0.0


def run(exe, args, n, plans, text, spec, answer):
    eng = Multi(exe, args)
    notes = [x for x in eng.notes if "budget" in x or "sizing" in x]
    send_mu = threading.Lock()
    start = threading.Barrier(n + 1)
    waits = [threading.Barrier(n), threading.Barrier(n)]
    turns, errors, rid_next = [], [], [0]

    def stream(i):
        hist = {"A": [], "B": []}
        start.wait()
        try:
            for (conv, label), new in zip(TURNS, plans[i]):
                if label in WAIT_BEFORE:
                    waits[WAIT_BEFORE[label]].wait()
                prompt = hist[conv] + text.take(f"{i}.{label}", new)
                with send_mu:
                    rid = rid_next[0] = rid_next[0] + 1
                    ts = time.monotonic()
                    eng.send(rid, prompt, answer, spec=spec)
                r = eng.wait(rid)
                if "err" in r or not r["tokens"]:
                    raise RuntimeError(f"stream {i} {label}: {r.get('err', 'no tokens')}")
                with eng.cv:
                    times = [t for t, kind, rr in eng.log if kind == "T" and rr == rid]
                turns.append({"stream": i, "turn": label, "new": new, "prompt": len(prompt), "reused": r["reused"],
                              "via": r["pp"][0][7] if r["pp"] else "?", "first": times[0] - ts,
                              "read": (ts, times[0]), "decode": (times[0], times[-1]), "tokens": len(r["tokens"]),
                              "hash": f"{hash_tokens(r['tokens']):016x}",
                              "drafted": int(r["done"][8]), "accepted": int(r["done"][7])})
                hist[conv] = prompt + r["tokens"]
        except threading.BrokenBarrierError:
            pass  # (another stream's failure: its error reported)
        except Exception as e:  # noqa: BLE001 - every failure a stream's error, the others released
            errors.append(str(e))
            for w in waits:
                w.abort()

    threads = [threading.Thread(target=stream, args=(i,)) for i in range(n)]
    for th in threads:
        th.start()
    mem0 = gpu_mib()
    start.wait()
    t0 = time.monotonic()
    for th in threads:
        th.join()
    wall = time.monotonic() - t0
    mem1 = gpu_mib()
    eng.quit()
    return {"streams": n, "wall": wall, "turns": sorted(turns, key=lambda t: (t["stream"], t["turn"])),
            "errors": errors, "mem": (mem0, mem1), "notes": notes}


def summarize(res):
    ts = res["turns"]
    answers = sum(t["tokens"] for t in ts)
    dec = union([t["decode"] for t in ts])
    rd = union([t["read"] for t in ts])
    own = [t["tokens"] / (t["decode"][1] - t["decode"][0]) for t in ts if t["decode"][1] > t["decode"][0]]
    firsts = {}
    for t in ts:
        firsts.setdefault(SERVED[t["turn"]], []).append(t["first"])
    drafted, accepted = sum(t["drafted"] for t in ts), sum(t["accepted"] for t in ts)
    return {"answers": answers, "overall": answers / res["wall"], "decode": answers / dec if dec else 0.0,
            "clean": clean_decode(ts),
            "own": statistics.median(own) if own else 0.0, "read": sum(t["new"] for t in ts) / rd if rd else 0.0,
            "firsts": {k: pct(v, 50) for k, v in firsts.items()},
            "via": {k: sum(1 for t in ts if t["via"] == k) for k in sorted({t["via"] for t in ts})},
            "accept": accepted / drafted if drafted else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--engram", help="external Engram table GGUF")
    ap.add_argument("--stream-ngram", action="store_true", help="stream Engram table from SSD")
    ap.add_argument("--picks")
    ap.add_argument("--dspark", help="the drafter (none: plain alone - a pack without one, osmos1.7b)")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--budget", default="auto")
    ap.add_argument("--max-tokens", default="4096")
    ap.add_argument("--ctx", type=int, default=32768, help="each lane's context (a stream's A: ~17K at the most)")
    ap.add_argument("--streams", default="1,2,4,8")
    ap.add_argument("--modes", default="drafted,plain")
    ap.add_argument("--answer", type=int, default=384, help="an answer's most tokens")
    ap.add_argument("--new", default="2000,4000", help="a turn's new tokens: lo,hi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--slot-parent", default=os.path.expanduser("~/bench"), help="the slot folder's parent (SSD)")
    ap.add_argument("--osmos-flag", action="append", default=[], help="a flag more for osmos-serve (--no-guess)")
    ap.add_argument("--json", help="every turn's record written here")
    ap.add_argument("--against", help="an earlier --json: every stream's hashes must match its")
    a = ap.parse_args()
    counts = [int(x) for x in a.streams.split(",")]
    modes = [m for m in a.modes.split(",") if m == "plain" or a.dspark]
    lo, hi = (int(x) for x in a.new.split(","))
    text = Text(read_ids(f"{a.prompts}/calib16k.txt") + read_ids(f"{a.prompts}/p8192.txt"))
    plans = [workload(a.seed, i, lo, hi) for i in range(max(counts))]
    print(f"streams {a.streams}, modes {','.join(modes)}: each stream {len(TURNS)} turns of {lo}-{hi} new tokens "
          f"(seed {a.seed}), answers up to {a.answer}; budget {a.budget}, {a.ctx}-token lanes", flush=True)
    runs, ok = [], True
    for mode in modes:
        for n in counts:
            slots = tempfile.mkdtemp(prefix="osmos-tput-slots-", dir=a.slot_parent)
            args = (["--model", a.model] + (["--engram", a.engram] if a.engram else [])
                    + (["--stream-ngram"] if a.stream_ngram else [])
                    + (["--dspark", a.dspark] if a.dspark and mode == "drafted" else [])
                    + (["--picks", a.picks] if a.picks else [])
                    + ["--budget", a.budget, "--max-tokens", a.max_tokens, "--max-context", str(a.ctx),
                       "--parallel", str(n), "--slot-dir", slots, "--slot-ram-gb", "0"] + a.osmos_flag)
            try:
                res = run(a.exe, args, n, plans, text, 1 if mode == "drafted" else 0, a.answer)
            finally:
                shutil.rmtree(slots, ignore_errors=True)
            res["mode"] = mode
            s = res["summary"] = summarize(res)
            runs.append(res)
            print(f"\n{mode}, {n} stream{'s' if n > 1 else ''}: wall {res['wall']:.1f} s; {len(res['turns'])} of "
                  f"{n * len(TURNS)} turns; VRAM + GTT {res['mem'][0]} -> {res['mem'][1]} MiB (the driver's counters: not "
                  f"the experts' registered host memory - the budget line is theirs)", flush=True)
            for x in res["notes"]:
                print(f"  {x}")
            for e in res["errors"]:
                print(f"  ERR {e}")
            ok &= not res["errors"] and len(res["turns"]) == n * len(TURNS)
            print(f"  answers {s['answers']} tokens: {s['overall']:.1f} tok/s overall, decode {s['decode']:.1f} tok/s "
                  f"(no prompt read beside it {s['clean']:.1f}; a stream's own {s['own']:.1f}); prompts read {s['read']:.0f} tok/s"
                  + (f"; drafts accepted {100 * s['accept']:.0f}%" if s["accept"] is not None else ""))
            print("  first token p50: " + ", ".join(f"{k} {v:.2f} s" for k, v in s["firsts"].items())
                  + "; served: " + ", ".join(f"{k} {v}" for k, v in s["via"].items()), flush=True)
    # every stream's answers: the same at every count and mode
    seen, diff = {}, []
    for res in runs:
        for t in res["turns"]:
            key = f"{t['stream']}.{t['turn']}"
            if seen.setdefault(key, (t["hash"], res["mode"], res["streams"]))[0] != t["hash"]:
                h, m, c = seen[key]
                diff.append(f"stream {key}: {t['hash']} at {res['mode']} x{res['streams']}, {h} at {m} x{c}")
    if a.against:
        old = json.load(open(a.against))
        for key, h in old["hashes"].items():
            if key in seen and seen[key][0] != h:
                diff.append(f"stream {key}: {seen[key][0]}, {h} in {a.against}")
    for d in diff:
        print(f"  DIFFERENT {d}")
    print(f"\nanswers: {len(seen)} stream turns, "
          + ("every one the same at every count and mode" if not diff else f"{len(diff)} different (above)")
          + (f" and as {a.against}'s" if a.against and not diff else ""))
    print("\nscaling (decode tok/s across streams, no prompt read beside it; x the one stream's):")
    for mode in modes:
        base = next((r["summary"]["clean"] for r in runs if r["mode"] == mode and r["streams"] == counts[0]), 0)
        print(f"  {mode:8s} " + "  ".join(
            f"{r['streams']}: {r['summary']['clean']:6.1f} ({r['summary']['clean'] / base if base else 0:.2f}x)"
            for r in runs if r["mode"] == mode))
    if a.json:
        json.dump({"hashes": {k: v[0] for k, v in seen.items()},
                   "runs": [{k: v for k, v in r.items() if k != "notes"} for r in runs]}, open(a.json, "w"), indent=1)
    ok &= not diff
    print("\nevery turn answered, every answer the same" if ok else "\na turn failed or an answer differed (above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
