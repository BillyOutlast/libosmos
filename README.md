# libosmos

An inference engine for five mixture-of-experts models and one small long-context model on one **AMD Strix Halo**
(Ryzen AI MAX+ 395, Radeon 8060S / gfx1151, 128 GB):

- **DeepSeek-V4.1-Flash** (~768B, ~250 GB quantized): experts streamed from the SSD as it runs, 1M context.
- **Qwen3.8-Flash-Next** (~177B, 512 experts): resident in GPU memory on 128 GB (or streamed on less), 512K context.
- **Inkling-2-Small** (Thinking Machines; 384 experts/layer, 158 GB): ~84 GB resident beside SSD-streamed experts, 256K context.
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
| `osmos-evo-inkling` | 158 GB (UD-IQ1_S + 55.5 GB delta) + 1.3 GB drafter | 256K | Inkling-2-Small (IQ2_S/IQ3_XXS down, Q5_K attn/head) |
| `hy4-flash` | 92 GB (~79 GiB resident) + 63 GB Engram + 1.7 GB DFly2 | 1M | Tencent Hy4-flash 220B (~11B active), AngelSlim Q3_K |
| `inkling-2-mini` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | Inkling-2-Mini as released: fast prompts, 1M context, most room to spare |
| `inkling-2-mini-liberated` | 19.6 GB (all resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`), native NVFP4 / MXFP8 weights, 1M context |
| `inkling-2-mini-liberated-s` | 12.15 GB (14.1 GiB resident) + 0.4 GB drafter | 1M | liberated Inkling-2-Mini (`s3bo2a10`) `Q2_0-hybrid` (NVFP4 core + Q2_0 outer + Q8_0 dense): faster & leaner |
| `osmos1.7b` | 1.85 GB + 0.8 MB LSA maps | 256K | small fast agent model (LFM3-1.7B, sparse long context) |

## Speed

Measured on one Strix Halo (`performance` profile, nothing else running). All 6 packs produce bit-for-bit identical
answers across 1, 2, 4, and 8 streams and between plain and drafted (0 hash diffs against 0.20.1 / 0.19.0 / 0.18.x baselines).

### Single-stream & XDNA 2 NPU highlights (osmos 0.21.0)

- **Bit-exact single-stream (`S=1`) gains** (`tools/serve/session_bench.py --fast`, shipped mode, 0.20.1 -> 0.21.0, all 6 packs 8/8 `diff: ok`):
  - `osmos1.7b`: prompt **5,649** (+5.2%), median decode **92.3 tok/s** (+19.8%), wall **-11.4%**.
  - `osmos-evo-inkling`: prompt **378** (+9.7%), median decode **35.9 tok/s** (+25.4%), wall **-10.6%**.
  - `hy4-flash`: prompt **554** (+11.2%), median decode **35.7 tok/s** (+1.9%), wall **-9.4%**.
  - `osmos-evo-1017`: prompt **241** (+17.4%), median decode **41.7 tok/s** (+1.6%), wall **-6.8%**.
  - `inkling-2-mini`: prompt **1,393** (+7.9%), median decode **81.6 tok/s** (+3.2%), wall **-4.5%**.
  - `qwen38-ud-iq3_xxs`: prompt **914** (+5.2%), median decode **68.8 tok/s** (+1.8%), wall **-2.5%**.
- **XDNA 2 NPU prompt offload (`--npu`, opt-in, 0 differing bits across splits & batches):** `osmos-evo-1017` 8K prompt `630 ->` **646 tok/s** (+2.5%), `qwen38-ud-iq3_xxs` `938 ->` **947 tok/s** (+1.0%), `osmos1.7b` dense `Q8_0` `7,038 ->` **7,118 tok/s** mean (peak **7,164 tok/s**, +1.1–2.7%, KL `0.000122`).

### Multi-stream throughput (osmos 0.20.0)

**Seeded multi-conversation workload** (`tools/serve/throughput_bench.py`, `osmos-serve --parallel N`, 4 turns of
2K-4K new tokens per stream across two conversations with fresh, in-place, and SSD-slot turns; clean decode tok/s when
no stream is reading a prompt):

| Pack | Drafted: 1 / 2 / 4 / 8 streams | Plain: 1 / 2 / 4 / 8 streams | Peak multi-lane gain vs 0.19.0 |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (no drafter) | | 90.1 / 160.6 / 257.6 / **343.5** tok/s | **+43.9%** at S=8 (wall -22.9%) |
| `qwen38-ud-iq3_xxs` | 75.9 / 67.6 / 63.5 / **70.6** | 30.4 / 32.9 / 41.4 / **56.9** | **+9.2%** drafted / **+9.7%** plain at S=8 |
| `inkling-2-mini` | 36.8 / 40.0 / 52.4 / **57.0** | 28.4 / 32.7 / 44.0 / **50.9** | **+28.0%** drafted / **+13.1%** plain at S=8 |
| `osmos-evo-1017` | 33.2 / **37.9** / 36.0 / 34.6 | 18.3 / 24.3 / 29.6 / **36.4** | **+12.7%** at S=2 / **+8.0%** at S=8 drafted |
| `hy4-flash` | 28.7 / 30.3 / 31.5 / **35.1** | 18.0 / 20.7 / 20.8 / **29.6** | **+21.3%** at S=4 / **+19.5%** at S=8 drafted |
| `osmos-evo-inkling` (1/2/4) | 19.5 / **20.6** / 18.7 | 16.0 / 15.7 / **16.6** | **+5.5%** at S=2 drafted / **+10.2%** at S=4 plain |

**Pure 2K-prompt decode scaling** (`tools/serve/decode_bench.py`, 2,048-token distinct prompts, 128-token greedy
answers, strictly post-prefill decode tok/s; Small measured at 1 and 4 streams):

| Pack | Plain: S=1 -> S=8 (scaling) | Drafted: S=1 -> S=8 (scaling) |
| --- | ---: | ---: |
| `osmos1.7b` (no drafter) | 95.2 -> **543.8 tok/s (5.71x)** | |
| `qwen38-ud-iq3_xxs` | 30.0 -> **96.5 tok/s (3.22x)** | 39.7 -> **106.7 tok/s (2.69x)** |
| `inkling-2-mini` | 28.6 -> **81.2 tok/s (2.84x)** | 34.7 -> **96.0 tok/s (2.77x)** |
| `osmos-evo-1017` | 17.3 -> **62.0 tok/s (3.58x)** | 27.4 -> **64.7 tok/s (2.37x)** |
| `hy4-flash` | 14.1 -> **47.4 tok/s** | 18.5 -> **52.5 tok/s** |
| `osmos-evo-inkling` (S=1 -> S=4) | 12.5 -> **26.4 tok/s (2.11x)** | 15.4 -> **30.6 tok/s (1.99x)** |

### Agents (osmos 0.20.0)

`tools/serve/agent_bench.py` (Maya's harness ported): 4 concurrent agents × 8 turns each (4K-12K initial prompt,
150-2K tool results with 10% 5K-20K file reads, 0.5-5 s tool sleep; 98,757 new prompt tokens, up to 8,003 answer
tokens, 131K context, drafted where available). Every turn answered and every later turn continued in place:

| | `osmos1.7b` | `inkling-2-mini` | `qwen38-ud-iq3_xxs` | `hy4-flash` | `osmos-evo-1017` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wall time, all 32 turns (0.19.0) | **78.2 s** (88.6) | **162.2 s** (201.4) | **178.0 s** (187.7) | **383.1 s** (418.7) | 433.7 s (426.0*) |
| First token, p50 / p95 | **0.85 / 5.4 s** | **1.58 / 19.0 s** | 2.28 / 25.4 s | **4.23 / 45.2 s** | 8.25 / 52.2 s |
| Turn done, p50 / p95 | **6.5 / 11.3 s** | **10.2 / 32.6 s** | **9.7 / 42.5 s** | **37.3 / 89.8 s** | 46.4 / **83.9 s** |

\*`osmos-evo-1017` sized to 109.2 GiB RAM budget here vs 110.4 GiB in 0.19.0.

### Single-stream speed, startup TTFT, and recorded agent session

Single-stream `osmos-api` speed (~3K prompt, 256-token code / prose answers at temperature 0), cold/warm startup TTFT
(launch to first token; warm reuses `.osmos-fit-<hash>`), and 122-step recorded rig session replay
(`tools/serve/session_bench.py`, context 6K -> 88K-108K, **bold** = shipped sampling; 0.19.0 full 1,098/1,098 steps,
re-verified on 0.20.0 via `session_bench.py --fast` across all 9 replays, 72/72 steps drafted == plain == 0.18.0):

| Pack | Prompt (~3K) | Decode drafted (code/prose) | Decode plain (code/prose) | TTFT first / later | 122-step session (drafted / plain) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `inkling-2-mini` | 1,254 tok/s | **46.0** / **42.6** tok/s | 29.0 / 29.1 | 5.6 / **3.9 s** | **49.7** / 22.5 tok/s (T=1; 54.5 greedy) |
| `qwen38-ud-iq3_xxs` | 963 | **51.5** / **44.2** | 30.9 / 31.0 | 20.2 / **14.7 s** | **60.4** / 29.0 (greedy) |
| `osmos-evo-1017` | 398 | **28.5** / **23.8** | 18.6 / 19.1 | 27.8 / **21.0 s** | **35.3** / 19.0 (T=1; 41.9 greedy) |
| `hy4-flash` | 480 | **27.2** / **25.0** | 19.0 / 19.0 | 20.6 / **15.5 s** | **33.5** / 17.7 (greedy) |
| `osmos-evo-inkling` | 370 | **21.3** / **20.2** | 16.3 / 17.2 | 37.7 / **19.3 s** | 23.8 / 13.3 (greedy) |
| `osmos1.7b` | **5,706** | | **96.5** / **96.1** | 1.0 / **0.8 s** | **71.0** (T=0.1; 82.8 greedy) |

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

- **`osmos-evo-inkling` (256K):** prompts 355 / 302 / 185 tok/s at 8K / 64K / 248K; decode after 64K / 248K drafted
  **18.1 / 22.0** (plain 9.2 / 7.3); KL 0.197 vs BF16 (top-1 85.8%).
- **`inkling-2-mini` (1M):** prompts 1,045 / 775 tok/s at 37K / 131K; decode after 131K **24.2** drafted / 17.0 plain;
  Q8 KV cache is 17 KiB/token (17 GiB at 1M); needle recalled at 900K inside a 1,000,652-token prompt (212 tok/s); KL
  1.1e-3 vs llama.cpp.
- **`hy4-flash` (1M):** prompts 448 / 414 tok/s at 32K / 128K; DFly2 decode at 128K / 913K **18.8 / 17.0 tok/s**
  (913K book needle recalled in 45 min, ~98 GiB GPU memory at 1M; ~11 KB/token Q8_0 MLA cache, KL 0.033 vs Tencent
  reference; F32 cache KL 1e-11).
- **`osmos1.7b` (256K):** [LFM3-1.7B](https://huggingface.co/mrsirg97-rgb/osmos1.7b) fine-tune with LSA maps (~4,600
  keys/token past 4,612); prompts 5,419 / 3,718-3,955 / 3,489-3,653 / 3,332-3,443 tok/s at 3K / 32K / 128K / 256K;
  decode 87-100 tok/s at 32K-128K, 84-90 at 256K; 9/9 needle recall across 32K/128K/256K; KL 0.00038 vs BF16 (99.0%
  top-1).

## Against other engines

Measured on the same machine (`performance` profile, greedy, osmos 0.9.0 baseline).

| Comparison | Prompt | Decode, plain | Decode, drafted | Notes |
| --- | --- | --- | --- | --- |
| **DeepSeek UD-IQ2_XXS vs [Maya](https://github.com/mw00/project-maya) v1.1.65** (64K) | 2K: **330** vs 220; 8K: **580** vs 440 | **14.7 / 14.4 / 13.7** vs 12.6 / 10.8 / 9.8 | **29.0 / 22.1 / 27.4** vs 17.6 / 10.9 / 11.0 | 1.3-1.5× prompts, 1.3× plain, 2.0× drafted |
| **Qwen3.8 UD-IQ3_XXS vs [llama.cpp](https://github.com/ggml-org/llama.cpp) 7d7f028** | 2K: **1,012** vs 574; 64K: **865** vs 374 | **29.1** vs 26.5 (16K: **28.5** vs 24.0) | **50.7** (MTP) vs n/a | 1.7-2.3× prompts, 1.19× plain at 16K |
| **Qwen3.8 UD-IQ3_XXS vs [Strata](https://github.com/Niko1221/Strata) 0.2.13.1** (128K) | 2K/4K/16K: **898/884/891** vs 517/666/742 | 29.1-29.2 vs **29.4-30.7** (**2.14** vs 2.45 Wh) | DFlash2: **83.5/63.2/75.4** vs 71.4/54.3/59.9 (**1.44** vs 1.85 Wh) | 1.2-1.7× prompts; 1.16-1.26× DFlash2 on 22% less energy |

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
