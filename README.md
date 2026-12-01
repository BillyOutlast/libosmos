# libosmos

An inference engine for five mixture-of-experts models and one small long-context model on one **AMD Strix Halo**
(Ryzen AI MAX+ 395, Radeon 8060S / gfx1151, 128 GB):

- **DeepSeek-V4.1-Flash** (~768B, ~250 GB quantized): experts streamed from the SSD as it runs, 1M context.
- **Qwen3.8-Flash-Next** (~177B, 512 experts): resident in GPU memory on 128 GB (or streamed on less), 512K context.
- **Inkling-2-Small** (Thinking Machines; 384 experts/layer, 158 GB): ~84 GB resident beside SSD-streamed experts, 512K context.
- **Hy4-flash** (Tencent; 220B, ~11B active, AngelSlim Q3_K): backbone resident, 63 GB Engram on SSD, DFly2 drafter, 1M context.
- **Inkling-2-Mini** (Thinking Machines; 26B, middle layers looped 3×): NVFP4 / MXFP8 / BF16 (19.6 GB resident), 1M context.
- **osmos1.7b** (LFM3-1.7B, 1.85 GB Q8_0): latent sparse attention (~4,600 keys/token at any length), 256K context.

**The same input gives the same output, bit for bit**, however it runs: alone or batched across up to 8 concurrent
streams, at any memory budget, plain or drafted, GPU or CPU lane. Every invariant is tested bit-for-bit in
`tests/gpu/` with mutation-checked reference replays.

C, HIP and a little C++. No Python at runtime.

## Quick start

```sh
python3 tools/install/osmos_install.py osmos-evo-1017 --serve      # DeepSeek; or ud-iq1_s, ud-iq1_m, ud-iq2_xxs
python3 tools/install/osmos_install.py qwen38-ud-iq3_xxs --serve   # Qwen; or qwen38-ud-q4_k_xl
python3 tools/install/osmos_install.py osmos-evo-inkling --serve   # Inkling-2-Small
python3 tools/install/osmos_install.py inkling-2-mini --serve      # Inkling-2-Mini; or inkling-2-mini-liberated, inkling-2-mini-liberated-s, hy4-flash, osmos1.7b
```

The installer builds the engine, downloads pinned model files (SHA-256 verified), writes `osmos.json`, and starts
**osmos-api**, an OpenAI-compatible server on port 8091+ (`/v1/chat/completions`, `/v1/models`, `/health`; local
clients only unless `--allow-origin` is set). Useful flags:

- `--abliterated` overlays huihui-ai's abliteration without modifying stock shards (DeepSeek and Qwen).
- `--npu` enables XRT NPU prompt acceleration beside the GPU (DeepSeek, `qwen38-ud-iq3_xxs`, and `osmos1.7b`; opt-in,
  strictly deterministic across splits and batches, bits of its own).
- `--have <dir>` reuses local files; `--doctor` checks GPU memory limit, ROCm, power profile, `O_DIRECT`, and disk.
- `--rig` registers the pack in [rig](https://github.com/mrsirg97-rgb/rig) under `~/.local/share/osmos/<version>`
  (`--rig-dev` uses this checkout). Manage versions with `--upgrade [ver] [--rows ...]`, `--rollback`, `--versions`,
  and `--prune [--yes]`; each version keeps its own frozen `osmos.<version>.json`.

**Sampling & loop signals:** each pack ships with its measured sampling default (`osmos-evo-1017`, `inkling-2-mini`,
`osmos-evo-inkling`: temperature 1.0; `osmos1.7b`: 0.1 / top_k 50; `qwen38-ud-iq3_xxs` and `hy4-flash`: greedy).
Draws are keyed purely by `(seed, position)`, so drafted == plain holds under sampling too (`x-osmos-seed` returns the
drawn seed). Every reply carries `osmos.loop` and `x-osmos-loop` for agent harnesses (`"osmos": {"fill_orphans": true}`
fills orphaned tool calls). Override context with `--ctx` (`512k`, `1m`, ...).

## The packs

| Pack | Files | Context | Pick it for |
| --- | --- | --- | --- |
| `osmos-evo-1017` | 147 GB (UD-IQ1_M + 34 GB delta + 23 GB patch) + 203 GB Engram | 1M | **default DeepSeek**: halfway from IQ1_M to IQ2_XXS quality, faster than either |
| `ud-iq1_s` / `ud-iq1_m` / `ud-iq2_xxs` | 122 / 140 / 165 GB + 203 GB Engram | 1M | stock unsloth DeepSeek quants (speed -> closest to BF16) |
| `qwen38-ud-iq3_xxs` | 84 GB + 3 GB MTP head | 512K | Qwen, fully resident in GPU memory (`qwen38-ud-q4_k_xl`: 111 GB, SSD n-gram) |
| `osmos-evo-inkling` | 158 GB (UD-IQ1_S + 55.5 GB delta) + 1.3 GB drafter | 512K | Inkling-2-Small (IQ2_S/IQ3_XXS down, Q5_K attn/head, Q8 KV) |
| `hy4-flash` | 92 GB (~79 GiB resident) + 63 GB Engram + 1.7 GB DFly2 | 1M | Tencent Hy4-flash 220B (~11B active), AngelSlim Q3_K |
| `inkling-2-mini` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | Inkling-2-Mini as released: fast prompts, 1M context, most room to spare |
| `inkling-2-mini-liberated` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`), native NVFP4 / MXFP8 weights, 1M context |
| `inkling-2-mini-liberated-s` | 12.15 GB (14.1 GiB resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`) `Q2_0-hybrid` (NVFP4 core + Q2_0 outer + Q8_0 dense): faster & leaner |
| `osmos1.7b` | 1.85 GB + 0.8 MB LSA maps | 256K | small fast agent model (LFM3-1.7B, sparse long context) |

## Benchmarks (osmos 0.21.0)

All benchmarks below were measured on one AMD Strix Halo (`performance` profile, nothing else running) on `osmos 0.21.0`.
Every multi-stream and single-stream benchmark hashes every stream's and every turn's output tokens: across 1, 2, 4,
and 8 concurrent streams, plain and drafted, and against prior release baselines (`0.20.x` / `0.18.0`), all packs
produce **0 hash diffs**.

### Pure decode scaling (`tools/serve/decode_bench.py`)

- **What it does:** Sends distinct 2,048-token prompts to `N` concurrent streams (`1, 2, 4, 8`; `1, 2, 4` for
  SSD-streamed `osmos-evo-inkling`), decodes 128 greedy tokens per stream in both plain and drafted modes, measures
  aggregate decode throughput strictly after all streams finish prefill, and checks every stream's answer hash across
  all stream counts, modes, and the prior release baseline.
- **Why we run it:** Isolates pure post-prefill decode bandwidth, batched drafter efficiency, and multi-lane scaling
  from prompt prefill and slot I/O noise, while proving bit-exact stream-count and drafted == plain invariance.

| Pack | Plain: 1 / 2 / 4 / 8 streams (scaling) | Drafted: 1 / 2 / 4 / 8 streams (scaling) |
| --- | ---: | ---: |
| `osmos1.7b` (no drafter) | 101.0 / 196.1 / 360.8 / **544.6 tok/s (5.39×)** | |
| `qwen38-ud-iq3_xxs` | 29.6 / 51.3 / 61.0 / **97.4 tok/s (3.30×)** | 40.1 / 61.9 / 78.1 / **109.6 tok/s (2.73×)** |
| `inkling-2-mini` | 29.2 / 42.4 / 58.8 / **82.9 tok/s (2.84×)** | 35.7 / 51.6 / 71.9 / **98.6 tok/s (2.76×)** |
| `inkling-2-mini-liberated` | 29.2 / 42.3 / 65.2 / **86.2 tok/s (2.95×)** | 34.4 / 50.0 / 79.6 / **103.3 tok/s (3.00×)** |
| `inkling-2-mini-liberated-s` | 35.5 / 41.4 / 64.2 / **84.7 tok/s (2.38×)** | 42.1 / 48.9 / 74.9 / **99.2 tok/s (2.36×)** |
| `osmos-evo-1017` | 17.1 / 28.9 / 38.7 / **60.6 tok/s (3.54×)** | 26.5 / 39.9 / 50.6 / **63.5 tok/s (2.40×)** |
| `hy4-flash` | 13.8 / 18.3 / 36.5 / **48.0 tok/s (3.47×)** | 17.0 / 28.3 / 43.7 / **54.0 tok/s (3.19×)** |
| `osmos-evo-inkling` (1 / 2 / 4) | 12.6 / 20.9 / **23.3 tok/s (1.84×)** | 16.1 / 24.9 / **32.4 tok/s (2.01×)** |

### Multi-conversation throughput (`tools/serve/throughput_bench.py`)

- **What it does:** Drives `osmos-serve --parallel N` across `1, 2, 4, 8` streams (`1, 2, 4` for `osmos-evo-inkling`),
  each stream running 4 seeded turns of 2K–4K new prompt tokens (up to 384 answer tokens) across two alternating
  conversations — exercising fresh starts, in-place continuation, and SSD slot save/restore (`--slot-ram-gb 0`) — in
  both drafted and plain modes with full cross-stream/mode/baseline hash verification.
- **Why we run it:** Measures realistic mixed prefill, decode, and KV-slot swap throughput under concurrency rather
  than single-turn decode alone, and proves bit-exactness across slot save/restore and interleaved scheduling.

| Pack | Drafted clean decode: 1 / 2 / 4 / 8 streams | Plain clean decode: 1 / 2 / 4 / 8 streams | S=8 drafted wall (S=4 Small) |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (no drafter) | | 96.2 / 171.7 / 272.5 / **361.3 tok/s** | **47.5 s** (plain) |
| `qwen38-ud-iq3_xxs` | **76.1** / 64.8 / 72.3 / **75.7 tok/s** | 30.7 / 34.4 / 39.6 / **56.7 tok/s** | **178.8 s** |
| `inkling-2-mini` | 37.6 / 39.4 / 52.5 / **57.4 tok/s** | 28.9 / 32.4 / 43.8 / **52.4 tok/s** | **166.4 s** |
| `osmos-evo-1017` | 32.6 / **37.4** / 34.2 / 33.4 tok/s | 17.8 / 24.2 / 30.1 / **34.6 tok/s** | 519.8 s |
| `hy4-flash` | 29.4 / 31.4 / 32.8 / **35.4 tok/s** | 17.9 / 20.2 / 21.9 / **29.7 tok/s** | **329.1 s** |
| `osmos-evo-inkling` (1 / 2 / 4) | **22.5** / 22.3 / 18.6 tok/s | **17.6** / 17.2 / 17.0 tok/s | 318.3 s |

### Concurrent coding agents (`tools/serve/agent_bench.py`)

- **What it does:** Simulates 4 concurrent coding agents × 8 turns each (4K–12K initial prompt, 150–2K tool results with
  10% 5K–20K file reads, 0.5–5 s tool sleeps; 98,757 new prompt tokens, up to 8,003 answer tokens, 131K context,
  drafted where available).
- **Why we run it:** Captures real end-to-end agent responsiveness — p50/p95 time-to-first-token, turn-completion
  latency, and total wall time — where `libevt` prompt-vs-decode scheduling, prefix caching, and batched drafting
  dominate user-visible latency. Every pack answered 32/32 turns with 28/28 later turns continuing in place.

| Metric | `osmos1.7b` | `inkling-2-mini` | `qwen38-ud-iq3_xxs` | `hy4-flash` | `osmos-evo-1017` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wall time (all 32 turns) | **75.5 s** | **151.4 s** | **181.2 s** | **359.0 s** | **453.7 s**\* |
| First token, p50 / p95 | **0.82 / 5.63 s** | **1.53 / 17.85 s** | **2.33 / 24.08 s** | **3.91 / 54.08 s** | **7.85 / 53.33 s** |
| Turn done, p50 / p95 | **6.03 / 10.66 s** | **9.89 / 30.43 s** | **11.95 / 42.68 s** | **35.55 / 83.83 s** | **50.10 / 84.03 s** |

\*`osmos-evo-1017` auto-sized to a 106.3 GiB memory budget (`--fill 8`).

### Recorded agent session replay (`tools/serve/session_bench.py`)

- **What it does:** Replays a real recorded `rig` coding session step by step through the full `osmos-api` HTTP server
  in both shipped pack sampling mode and greedy mode (drafted and plain), verifying that every reply parses cleanly in
  the model's native chat/tool dialect, never loops, matches drafted == plain bit-for-bit, holds flat GPU memory, and
  matches prior release baselines with 0 answer diffs.
- **Why we run it:** Exercises the entire production stack — HTTP streaming, chat templates, special-token defusing,
  tool-call parsing, position-keyed sampling, prefix reuse, and speculative verification — on real multi-turn agent
  traffic. All 9 `session_bench.py --fast` replays (6 greedy + 3 sampled, 72/72 steps) plus all 6 packs in shipped mode
  passed with **0 diffs** against `0.20.1` / `0.18.0` baselines and **0 loops**.

| Pack | Shipped mode | Step-0 prompt (`0.20.1 → 0.21.0`) | Median decode, drafted / plain (`--fast`) | Wall (`--fast`, drafted / plain) |
| --- | --- | ---: | ---: | ---: |
| `osmos1.7b` | T=0.1, top\_k=50 | 5,368 → **5,649 tok/s (+5.2%)** | **92.3** tok/s (92.1 greedy) | **10.3 s** |
| `inkling-2-mini` | T=1.0, kv\_q8 | 1,291 → **1,393 tok/s (+7.9%)** | **81.6** / 28.5 tok/s (**87.4** / 28.7 greedy) | **29.2** / 40.4 s (23.5 greedy) |
| `qwen38-ud-iq3_xxs` | greedy | 868 → **914 tok/s (+5.2%)** | **68.9** / 30.8 tok/s | **28.3** / 41.1 s |
| `hy4-flash` | greedy | 498 → **554 tok/s (+11.2%)** | **35.6** / 18.1 tok/s | **42.2** / 53.2 s |
| `osmos-evo-1017` | T=1.0, top\_p=1.0 | 205 → **241 tok/s (+17.4%)** | **41.3** / 18.6 tok/s (**42.2** / 18.4 greedy) | **73.2** / 89.3 s (72.9 greedy) |
| `osmos-evo-inkling` | T=1.0 | 344 → **378 tok/s (+9.7%)** | **35.9** tok/s (28.5 / 18.1 greedy) | **84.9 s** (80.3 / 92.4 greedy) |

### XDNA 2 NPU prompt acceleration (`--npu`, opt-in)

- **What it does:** Runs 8,192-token prompt prefill (`step=4096`) with AMD XDNA 2 statically partitioned alongside the
  Radeon 8060S GPU (`dbench`, `q4x_bench`, `lfm3_run`), paired with live end-to-end hardware determinism tests
  (`tests/gpu/test_npu_live_gpu.hip`).
- **Why we run it:** Offloads prompt-phase FFN compute onto the idle 32-core XDNA 2 NPU without hurting bandwidth-bound
  decode, while strictly preserving split, batch (`S=1 == S=2`), and repeat bit-exactness (0 differing bits).

| Pack | Partition | GPU-only 8K prompt | GPU + XDNA 2 NPU | Quality & Determinism |
| --- | --- | ---: | ---: | --- |
| `osmos-evo-1017` | static Bresenham `share=0.08` | 630 tok/s | **646 tok/s (+2.5%)** | identical greedy tokens; static `"NPU2"` ownership |
| `qwen38-ud-iq3_xxs` | static Bresenham `share=0.06` | 938 tok/s | **947 tok/s (+1.0%)** | identical greedy tokens; 0 differing bits across splits & `S=2` |
| `osmos1.7b` | static dense `Q8_0` cols `[0, 1024)` | 7,038 tok/s | **7,118 tok/s** (peak **7,164**, +1.1–2.7%) | `KL 0.000122`, `dPPL +0.026%`, 64/64 greedy match, 0 differing bits across splits, `S=2`, `max=128` |

### Inkling-2 long-context prefill (0.21.2)

- **What it does:** Two-pass full-attention prefill (`fa_interior_kernel` + `fa_tail_kernel` in `kernels/attn_core_kernel.h`) eliminates 127 VGPR spills -> **0 spills** on interior tiles (23.0 TFLOPs on Mini / 22.4 TFLOPs on Small, 1.80–1.93× kernel throughput at 512K `q8/q8`) with **0-ULP bit-exact** outputs (34/34 microbench hashes and 5/5 real-model `ink2_engine` logit dumps identical via `cmp`).
- **Measured end-to-end (`ink2_engine`, `KVQ8=1`, 4,096-token steps, `performance` profile, `0.21.1 → 0.21.2`):**

| Pack | Context | `0.21.1` wall / tok/s | `0.21.2` wall / tok/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `inkling-2-mini` | 128K | 138.8 s (944.0 tok/s) | **125.3 s (1,046.4 tok/s)** | **+10.8%** |
| `inkling-2-mini` | 256K | 398.7 s (657.5 tok/s) | **337.8 s (776.1 tok/s)** | **+18.0%** |
| `inkling-2-mini` | 512K | 1,247.1 s (420.4 tok/s) | **1,002.6 s (522.9 tok/s)** | **+24.4%** (−4.1 min) |
| `osmos-evo-inkling` | 128K | 555.7 s (235.9 tok/s) | **503.8 s (260.2 tok/s)** | **+10.3%** (−51.9 s) |
| `osmos-evo-inkling` | 256K | 1,160.0 s (226.0 tok/s) | **1,111.8 s (235.8 tok/s)** | **+4.3%** (−48.2 s) |

### The machine

| | |
| --- | --- |
| Hardware | AMD Ryzen AI Halo (RAH-001, BIOS 04.01): Ryzen AI MAX+ 395 (16 Zen 5 cores, Radeon 8060S / gfx1151, 40 CUs) |
| Memory & SSD | 128 GB LPDDR5X (~113 GiB GPU via `ttm pages_limit=29637704`); Micron 4600 2 TB NVMe (PCIe 4.0 x4, ~7.1 GB/s, btrfs) |
| Software & cooling | Linux 7.2.7, ROCm / HIP 7.15, gcc 14.2; raised off surface in open air (keeps sustained clock ~2.6 GHz vs 925 MHz choked) |

**Let your Strix breathe.** On a warm table beside another machine, a sustained DeepSeek run took the GPU to 102 °C
and its clock to 925 MHz: drafted decode after a 64K prompt fell to 17 tok/s, against 29 raised in open air (the same
code, the same tokens). Under sustained load in open air the GPU still runs 95-100 °C, its clock near 2.6 GHz.

The `low-power` profile costs decode little (memory-bound; Mini plain 28.1 vs 28.8 tok/s) and prompts more.

## Quality and long-context measurements

### Objective task evaluation (0.21.2, shipped defaults)

All 6 core packs evaluated end-to-end through `osmos-api` at their shipped sampling, KV, drafter, and reasoning-effort defaults (`max_tokens=4096`, `ctx=16384`; full **HumanEval-164** executed in sandboxed Python, **GSM8K-100** exact numeric match, **Agent-Tool-20** multi-turn tool calling & recovery; **0 HTTP/engine errors and 0 tool-parse errors across all 1,704 items**):

| Pack | Parallel / Effort | HumanEval-164 | GSM8K-100 | Agent-Tool-20 | Agg. tok/s (HE / GSM) |
| --- | --- | ---: | ---: | ---: | ---: |
| `osmos-evo-inkling` | P=4 / `high` | **154/164 (93.9%)** | **97/100 (97.0%)** | **19/20 (95.0%)** | 34.2 / 35.6 |
| `hy4-flash` | P=4 / `high` | **153/164 (93.3%)**\* | **98/100 (98.0%)** | **19/20 (95.0%)** | 49.7 / 48.9 |
| `inkling-2-mini` | P=8 / `high` | **151/164 (92.1%)** | **96/100 (96.0%)** | **16/20 (80.0%)** | 148.9 / 140.7 |
| `osmos-evo-1017` | P=4 / `max` | **149/164 (90.9%)**\* | **99/100 (99.0%)** | **17/20 (85.0%)** | 47.6 / 45.2 |
| `qwen38-ud-iq3_xxs` | P=4 / `xhigh` | **148/164 (90.2%)**\* | **97/100 (97.0%)** | **17/20 (85.0%)** | 110.9 / 104.3 |
| `osmos1.7b` | P=8 / `high` | **110/164 (67.1%)** | **94/100 (94.0%)** | **14/20 (70.0%)** | **508.2 / 481.0** |

\*Every HumanEval miss on `hy4-flash` (11), `osmos-evo-1017` (15), and `qwen38-ud-iq3_xxs` (16) was a `max_tokens=4096` reasoning cutoff — **100% of finished solutions passed** (153/153, 149/149, 148/148).

### Uniform max-context multi-needle recall (0.21.2)

End-to-end `osmos-api` chat evaluation with 10 distinct vault codes planted uniformly across each pack's shipped max context plus 1 unplanted negative control (`NOT_FOUND`), queried in shuffled order with KV prefix reuse (`performance` profile), followed by a 192-token sustained decode at full depth:

| Pack | Shipped context | Planted | Unplanted | Prefill tok/s | Sustained decode | Min free RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hy4-flash` | 1M (1,014K doc) | **10/10** | **1/1** | 406.6 tok/s | 21.45 tok/s | 10.0 GiB |
| `inkling-2-mini` | 1M (1,014K doc) | **10/10** | **1/1** | 251.7 tok/s\* | 10.68 tok/s | 75.9 GiB |
| `osmos-evo-1017` | 1M (1,013K doc) | 7/10\*\* | **1/1** | 285.4 tok/s | 20.80 tok/s | 7.2 GiB |
| `qwen38-ud-iq3_xxs` | 512K (508K doc) | **10/10** | **1/1** | 639.4 tok/s | 36.45 tok/s | 19.8 GiB |
| `osmos-evo-inkling` | 512K (511K doc) | **10/10** | **1/1** | 170.1 tok/s\* | 12.61 tok/s | 8.2 GiB |
| `osmos1.7b` | 256K (250K doc) | **9/10**\*\*\* | **1/1** | **3,775.7 tok/s** | **83.70 tok/s** | 113.9 GiB |

\*Measured prior to 0.21.2's `fa_interior_kernel` optimization (see long-context prefill table above for post-optimization speeds).
\*\*Evaluated at `effort=high` (budget 75); passed the 6 deepest needles (962K–456K) + 256K. Controlled diagnostics confirmed zero engine/KV/drafter bugs: `osmos-evo-1017` hit **10/10** at 14.6K and 59.8K under shipped `effort=max` (budget 100), **40/40** on `LIST_ALL`, **4/4** on pushback across 14.6K–124.7K, and **11/11** teacher-forced at 1.04M below; `ud-iq2_xxs` hit **10/10** at 14.6K and 59.8K on identical code.
\*\*\*`osmos1.7b`'s single miss (`amber` @ 212K) recalled the exact code verbatim inside its reasoning trace before hitting the `max_tokens=1024` reply cap.

### DeepSeek (`osmos-evo-1017`)

**1M-context needle recall** (1,038,695-token rig session, 11 planted facts + 1 unplanted, teacher-forced probability):

| Distance back | 985K | 881K | 787K | 687K | 587K | 487K | 388K | 267K | 188K | 78K | 12K | never planted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos-evo-1017` | 0.986 | 0.992 | 0.995 | 0.993 | 0.998 | 0.996 | 0.998 | 0.994 | 0.955 | 0.995 | 0.996 | 0.0000 |
| `ud-iq2_xxs` | 0.998 | 0.998 | 0.999 | 1.000 | 0.999 | 0.999 | 0.999 | 0.999 | 0.983 | 0.999 | 0.998 | 0.0000 |

**KL divergence from DeepSeek's MXFP4/BF16 original** (lower is closer): `ud-iq2_xxs` 0.126 wiki / 0.036 agent
(92.4% top-1); `osmos-evo-1017` **0.158 / 0.042 (91.2%)**; `ud-iq1_m` 0.190 / 0.048 (90.3%); `ud-iq1_s` 0.259 / 0.066
(88.1%). `osmos-evo-1017` upgrades `ud-iq1_m`'s layers 20-39 expert down projections to Q2_K, attention/head to GPTQ
Q5_K, and layers 10-19 expert gate/up to IQ2_XXS (`tools/evo`), shipped as a reflinked delta on
[Hugging Face](https://huggingface.co/mrsirg97-rgb/osmos-evo-1017).

### Qwen3.8 (`qwen38-ud-iq3_xxs`)

**512K-context needle recall** (YaRN past native 262K; 457,506-token rig session, 11/11 top-1):

| Distance back | 418K | 375K | 344K | 298K | 255K | 210K | 159K | 110K | 60K | 20K | 10K | never planted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen38-ud-iq3_xxs` | 0.988 | 0.991 | 0.998 | 0.995 | 0.995 | 0.994 | 0.964 | 0.994 | 0.982 | 0.997 | 0.993 | 0.0000 |

### Other packs at long context

- **`osmos-evo-inkling` (512K, `q8/q8` KV):** upgraded from 256K `q8/q5` to 512K `q8/q8` in `0.21.2` (**10/10** planted + 1/1 unplanted at 511K vs 8/10 at 256K `q8/q5`, auto-sized `98.0 GiB` resident budget, `8.2 GiB` min free RAM); `ink2_engine` prefill 260 / 236 tok/s at 128K / 256K; sustained decode 12.61 tok/s at 512K; KL **0.1959** vs BF16 (top-1 85.5%).
- **`inkling-2-mini` (1M):** `ink2_engine` prefill **1,046 / 776 / 523 tok/s** at 128K / 256K / 512K; 10/10 planted + 1/1 unplanted at 1,014K (16.3–20.0 tok/s needle replies, 10.68 tok/s prose); Q8 KV cache is 17 KiB/token (17 GiB at 1M); KL **1.11e-3** vs `llama.cpp` (64/64 top-1); `liberated-s` vs `liberated` KL 0.0634 (median 0.0246, 90.4% top-1).
- **`hy4-flash` (1M):** 10/10 planted + 1/1 unplanted at 1,014K (406.6 tok/s prefill, **21.45 tok/s** sustained DFly2 decode, 10.0 GiB min free RAM); ~11 KB/token Q8_0 MLA cache (Q3_K vs BF16 KL 0.0556, 59/64 top-1; Q8_0 vs F32 MLA median KL 0.0120, 90.2% top-1; F32 cache KL 1e-11 vs Tencent reference).
- **`osmos1.7b` (256K):** [LFM3-1.7B](https://huggingface.co/mrsirg97-rgb/osmos1.7b) fine-tune with LSA maps (~4,600
  keys/token past 4,612); prefill **3,776 tok/s** at 250K, sustained decode **83.7 tok/s** at 251K (`6.3 GiB` GPU peak); Q8_0 vs BF16 KL **0.00034** (99.0% top-1), LSA vs dense KL 0.0163 / 0.0492 at 16K / 32K.

## How it works

- **Shared expert cache (the membrane):** dense weights stay in GPU memory while routed experts share one LRU cache
  sized to available RAM (leaving 8 GiB free via `--fill`). Calibration fills hot experts at load; misses stream via
  `O_DIRECT` into registered host memory scheduled by [libevt](https://github.com/mrsirg97-rgb/libevt); prompts read
  through a separate pool with lookahead so they never evict decode's hot experts.
- **Bit-exact unified int8 decode (`kernels/q8.h`, `kernels/lane.h`):** every MoE family decodes routed experts at any
  batch size through one int8 `v_dot4` kernel with fixed-order scaling (identical bits on GPU and AVX-512 CPU lane, no
  threshold switch that shifts bits). Dense matmuls run on matrix cores with f16 activations and F32 sums.
- **Multi-lane batching & drafting:** `osmos-serve --parallel N` batches active lanes through shared `attn_core_run_many`
  and per-family multi-run kernels. Ink2, Hy4, and DS4 draft all active lanes in a single batched WMMA/MoE pass
  (`oseq_draft_all`), with deterministic confidence-ranked draft allocation (`draft_rank_alloc`) and residency-aware
  cutoffs (`--draft-max`, `--draft-cum`).
- **Compact caches & rollback:** FP8/FP4 MLA caches (DeepSeek: ~0.9 KB/token), Q8_0 MLA (Hy4: ~11 KB/token), Q8_0 KV
  (Qwen: 6.8 GB/512K; Mini: 17 GB/1M), Q4_0 KV + LSA maps (osmos1.7b), with exact state rollback for rejected drafts
  (including DeltaNet recurrence and conv tails).

See [DESIGN.md](DESIGN.md) for every measurement, kernel derivation, and reverted experiment.

## Requirements, build, and test

- **System:** AMD Ryzen AI MAX+ 395 (`gfx1151`), Linux with ROCm 7.x (tested on HIP 7.15, Linux 7.2, gcc 14), NVMe SSD
  supporting `O_DIRECT` (`ext4`, `btrfs`, `xfs`). Raise GPU memory limit via `options ttm pages_limit=29637704` in
  `/etc/modprobe.d/ttm.conf` (smaller machines stream experts automatically; minimum dense builds: 7-40 GiB). Optional
  `--npu` requires `amdxdna` + `libxrt-dev`; CPU lane uses AVX-512 VNNI/VBMI.

```sh
make -j16 && make -j16 serve api    # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan
make api-test && python3 tools/install/test_install.py
make gpu-tests                      # GPU and whole-model tests (exit 77 = skipped without GPU/model)
make bench                          # per-engine microbenchmarks (dbench, q4x_bench, ...)
```

The C engine API is in `include/osmos/run/engine.h` (every header documents its contract at the bottom and fails closed
with a reason in `err`).

## Reproduce the numbers

```sh
powerprofilesctl set performance

# Multi-stream throughput (1/2/4/8 streams, plain & drafted, hash-verified)
python3 tools/serve/throughput_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --prompts <token dir> --streams 1,2,4,8 --modes plain,drafted

# Pure 2K-prompt decode scaling & bit-exactness check
python3 tools/serve/decode_bench.py --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --prompts <token dir> --streams 1,2,4,8 --modes plain,drafted

# 4 concurrent agents x 8 turns (add --fast --plain for a ~30s regression check)
python3 tools/serve/agent_bench.py --only osmos --model <first shard> [--dspark <drafter>] [--picks <file>] \
  --budget auto --max-tokens 4096 --prompts <token dir>

# Recorded 122-step rig session replay (add --fast for an 8-step prefix check compatible with full --against baselines)
python3 tools/serve/session_bench.py --fixture <fixture.json> --config ~/Models/osmos/<pack>/osmos.json \
  --pack <pack> --plain [--sampled] [--against <baseline.answers.json>]
```

Generate token files for any pack with `bin/osmos-api --tokenize --model <first shard> < text`.

## Layout

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers, each with its contract in a trailing comment |
| `src/model/`, `src/mem/` | GGUF, weights, Engram, `moe_route`; expert membrane cache and `O_DIRECT` readers |
| `src/run/`, `src/ds4/`, `src/q4x/` | Unified engine interface and sizing; DeepSeek forward/drafter; Qwen forward/drafters |
| `src/ink2/`, `src/hy4/`, `src/lfm3/`, `src/q35/`, `src/lsa/` | Inkling-2, Hy4-flash, LFM3 (`osmos1.7b`), Qwen3.5, and LSA |
| `src/serve/`, `src/text/`, `src/cpu/`, `src/npu/` | Conversation slots; tokenizers & chat templates; AVX-512 CPU lane; XRT NPU |
| `kernels/` | HIP/CUDA-portable kernels (`port.h`) and shared arithmetic contracts (`lane.h`, `quant.h`) |
| `tests/`, `tests/gpu/`, `tests/api/` | Host tests, GPU/whole-model bit-exactness tests, HTTP API tests |
| `oracle/`, `tools/` | Reference forwards; `osmos-api`, `osmos-serve`, installer, and benchmarks |

## Credits

- [libevt](https://github.com/mrsirg97-rgb/libevt) (MIT, the same author): event scheduler under expert reads and `osmos-serve --parallel`.
- [Project Maya](https://github.com/mw00/project-maya) (MIT): DeepSeek reference (`oracle/LICENSE.maya`) and upstreamed AMD work ([#643](https://github.com/mw00/project-maya/pull/643), [#356](https://github.com/mw00/project-maya/pull/356), [#587](https://github.com/mw00/project-maya/pull/587), `MAYA-UPSTREAM-PATCHES.md`).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): quant formats, IQ grid tables, and `qwen4exp` reference.
- [DeepSeek](https://github.com/deepseek-ai), [Qwen](https://huggingface.co/Qwen), [Thinking Machines](https://huggingface.co/thinkingmachines) (Inkling-2, Apache 2.0), [Liquid AI](https://huggingface.co/LiquidAI) (LFM3-1.7B, LFM Open License v1.0), [osmos1.7b](https://huggingface.co/mrsirg97-rgb/osmos1.7b), [Tencent](https://huggingface.co/tencent) & [AngelSlim](https://huggingface.co/AngelSlim) (Hy4-flash & DFly2): models and modeling references.
- [vLLM](https://github.com/vllm-project/vllm) (Apache 2.0): DFly2 speculator reference.
- [unsloth](https://huggingface.co/unsloth), [PG-19](https://huggingface.co/datasets/deepmind/pg19) (Apache 2.0), [eaddario/imatrix-calibration](https://huggingface.co/datasets/eaddario/imatrix-calibration) (MIT), [huihui-ai](https://huggingface.co/huihui-ai), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab): quants, calibration datasets, overlays, and GSQ-RCO.

## Contributing and license

`CONTRIBUTING.md` covers the workflow and measurement discipline; `CHANGELOG.md` covers each release. MIT (`LICENSE`);
third-party material keeps its own license.
