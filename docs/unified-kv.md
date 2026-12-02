# Unified Paged KV Cache (v0.22.0)

One shared paged GPU KV pool per engine across all six model families (`ink2`, `q4x`, `lfm3`, `q35`, `hy4`, `ds4`) and their full-context MTP drafters, eliminating `O(N * max_ctx)` static per-lane pre-allocation under `--parallel N` while preserving **0-ULP bit-exactness**, `SCOPE.md` resource ownership, `0`-spill `fa_interior_kernel` performance, and full HIP + CUDA portability.

## Why

Today, every `oseq_create()` eagerly allocates and `hipMemset(0)`s full contiguous `max_ctx` buffers for every `--parallel N` lane (including full-context MTP drafter layers and long-context indexers). On a 128 GB Strix Halo (`--fill 8` ~ 115 GiB usable):

| Family / Pack | Shipped `max_ctx` | `O(max_ctx)` / lane (v0.21.2) | `O(1)` fixed / lane | `--parallel 4` KV Today | `--parallel 8` KV Today | Shared `1x max_ctx` Pool + 8x fixed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`inkling-2-mini`** (`kv_q8` + MTP) | 1M | **21.00 GiB** (17.0 base + 4.0 MTP) | 1.06 GiB | **84.0 GiB** | **168.0 GiB (OOM)** | **29.5 GiB** (-147 GiB) |
| **`osmos-evo-inkling`** (`kv_q8` + MTP) | 512K | **10.50 GiB** (8.5 base + 2.0 MTP) | 1.13 GiB | **42.0 GiB** | **84.0 GiB (OOM / thrash)** | **19.5 GiB** (-73.5 GiB) |
| **`qwen38-ud-iq3_xxs`** (+ MTP) | 512K | **7.72 GiB** (7.13 base + 0.59 MTP) | 0.99 GiB | **30.9 GiB** | **61.8 GiB** | **15.6 GiB** (-54.0 GiB) |
| **`hy4-flash`** (`kv8` + DFly2) | 1M | **10.88 GiB** (9.38 MLA + 1.50 grp) | 0.13 GiB | **43.5 GiB (OOM)** | **87.0 GiB (OOM)** | **11.9 GiB** (-76.1 GiB) |
| **`osmos1.7b`** (LFM3 + LSA) | 256K | **2.03 GiB** (1.59 KV + 0.43 LSA) | 0.03 GiB | **8.1 GiB** | **16.2 GiB** | **2.3 GiB** (-14.1 GiB) |
| **`qwen35-27b`** (dense) | 256K / 512K | **8.50 / 17.00 GiB** (+1.2/2.3 LSA) | 1.32 GiB | **34 / 68 GiB** | **68 / 136 GiB (OOM)** | **19.0 / 27.5 GiB** |
| **`osmos-evo-1017`** (DS4 + DSpark) | 1M | **0.87 GiB** (0.72 ckv + 0.17 ik) | 0.07 GiB | **3.5 GiB** | **7.0 GiB** | **1.4 GiB** (-6.1 GiB) |

In addition, `hy4`, `ds4`, and `lfm3` had no lightweight `mark_save`/`mark_load`, causing `Conv.prompt` and `Conv.user` to duplicate entire multi-GiB KV states into unbudgeted host `malloc` RAM (`4 lanes * 2 marks * 10.9 GiB = 87 GiB` on Hy4 @ 1M).

## Locked Design Decisions

1. **Single coupled page ID (`phys`) per logical token page**: Each sequence owns one logical-to-physical page table (`int32_t h_pages[max_pages]`, device mirror `int32_t d_pages[max_pages]`) mapping logical page `p = pos / KV_PAGE_TOKENS` to physical page `phys in [0, total_pages)`. Every `O(max_ctx)` GPU array in the engine — full-layer K/V, MLA `cache`, QSA `ixk`, Hy4 `groups`, LSA `ik`/`cent`/`mem`, DS4 `ckv`/`ik`, and MTP full-layer `mk`/`mv`/`mixk` — is allocated once as `[total_pages][page_rows][row_bytes]` on the family `Forward` and indexed by the exact same `phys = d_pages[pos >> 9]`.
2. **Page size `KV_PAGE_TOKENS = 512` (`page_shift = 9`)**:
   - Exact `2 * ATTN_UNIT (256)`: `fa_interior_kernel` (`ST=3, kStage=48`, 236-239/240 VGPRs) loops over 512-key pages with `10*48 + 1*32` stages (+3.1% barriers, 2 WMMA tiles to hide next-page prefetch, 0 extra VGPRs, 0 spills, 0-ULP bit-exact).
   - Exact `1:1` with `fa_whole_kernel` (`4 * 128 = 512`), `LSA_WINDOW = 512` (single contiguous D2H/H2D in `lsa_closer`), Hy4 `ix_score_mm2_kernel` (`128 * 4 = 512`), and DS4 `index_score_dot4` (`256 * 2 = 512`).
   - Page table at 1M context is 2,048 entries (**8 KiB/lane**); average tail waste is 256 tokens (~2.8-5.25 MiB/lane).
   - `AttnCoreDesc.page_size` remains parameterized (`0` or power-of-2 `>= ATTN_UNIT`) for unit testing both 256 and 512.
3. **Default `--kv-tokens auto` sizing (`Option A`)**: Default `kv_tokens = max(max_ctx, N * 512)` for all `--parallel N >= 1` - `max_ctx` at every shipped context; the floor gives each lane one page when `--max-context` is below `N * 512` (overridable via `--kv-tokens N|Nk|Nm|auto`, `--kv-gb`, or `osmos.json` `"kv_tokens"` / `"kv_gb"`; `osmos-api` takes the same `--kv-tokens` / `--kv-gb`). Protects streamed MoE expert caches, keeps `--parallel 1` byte-identical to v0.21.2, and guarantees any single request can reach `max_ctx`.
4. **Lightweight `mark_save` / `mark_load` across all 6 families**: Implement `O(1)`-only marks for `lfm3`, `hy4`, and `ds4` (matching `ink2`, `q4x`, `q35`), trimming tail KV pages past `h.pos` on `mark_load` and eliminating unbudgeted host KV copies in `Conv.prompt`/`Conv.user`.
5. **4-tier pool pressure & strict FIFO wait-queue admission (`tools/serve/multi.c`)**:
   - Tier 1: Reclaim LRU `IDLE` lanes holding GPU pages (`conv_set_aside` -> `Slots` + `conv_restart`).
   - Tier 2: Strict FIFO admission backpressure (`wait[0]` only, starvation-free) + read a piece only for a `READING` lane whose own next piece fits beside the decode reserve (one page per `ANSWERING` lane), else pause the reads while the answers go on; a piece refused part-way resumes from what it read, never past its end + trim speculative draft overshoot when tight.
   - Tier 3: Lossless preemption of the most recently admitted `READING` lane (0 tokens emitted) back to the front of `m->wait[]` when `ANSWERING` lanes need pages, or (no lane answering) for an older reading lane's piece - never a lane older than the one it makes room for.
   - Tier 4: Clean single-lane `ERR <rid> KV cache pool full` on the youngest `ANSWERING` lane that steps this round (a lane ending this round - its last token pending - ends whole), never `FATAL`, never marking sibling lanes `broken`. A prompt is admitted only if it and its answer's first token fit the whole pool.

## Per-Family Paged vs `O(1)` Split

| Family | Paged in `KvPool` (`B = 512`) | Kept `O(1)` Per Sequence | Special Invariants |
| --- | --- | --- | --- |
| **Inkling-2** | 8 full slots `kw`/`vw` + MTP full `mk`/`mv` | 40 sliding `Ink2Tail`, conv tails, MTP local rings, DFlash2 rings | MTP draft writes only its own block keys (`own_k`/`own_v`) and reads `[mfrom, pos)`: no reservation past `pos` |
| **Qwen3.8** | 12 QSA `kc`/`vc`/`ixk` + MTP `mkc`/`mvc`/`mixk` | 36 DeltaNet `ssm`/`conv` rings, `ple_hist`, `ixr`, MTP `mixr`/`pend`, DFlash2 | Reserve up to `pos + block` before MTP draft |
| **LFM3** | 6 full `kc`/`vc` + LSA `ik`/`cent`/`mem` | 13 shortconv rings, 5 sliding rings, DFlash2 | `lfm3_kv_turn` takes `block_table`; `lsa_closer` uses physical page pointers & joins before trim; lightweight mark refuses across a YaRN stage (`kv_turn`); across closed LSA blocks it joins the closer, trims, and sets `closed` back (the next read rebuilds `cent`/`mem` from `ik` before it reads them) |
| **Qwen3.5** | 16 full `kc`/`vc` + optional LSA `ik`/`cent`/`mem` | 48 DeltaNet `ssm`/`conv` rings | `lsa_closer` join-before-trim |
| **Hy4** | 12 sparse MLA `cache` + `groups` | 30 sliding MLA rings, 12 `keys` rings, DFly2 snapshots | Reserve up to `pos + HY4_DFLY_DRAFTS + 1` before DFly2 draft; lightweight mark saves sliding rings + `keys` + last 2 tokens |
| **DeepSeek** | 4 KV-source `ckv` (`FP4_E4M3`) + `ik` (`FP4_POW2`), `512/r` rows/page | 40 FP8 `ring`, 3 `pend_kvc`/`pend_sc`, `dring` | `ops_kv_unpack_paged` for prompt F32 unpack; lightweight mark saves rings + `pend` + `dring` + `dec_from` |

## Non-Negotiable Contracts & Proof Gates

1. **0-ULP bit-exactness** vs v0.21.2 across all 6 families — verified with deliberately shuffled/reversed non-contiguous physical page assignments (`phys[p+1] != phys[p] + 1`).
2. **All-or-nothing pre-flight reservation**: `kv_pool_reserve_gpu` checks total pages across all lanes in a step before mutating GPU state; refusal leaves every sequence unbroken (`broken == false`).
3. **`SCOPE.md` resource ownership**: `Forward` owns its `KvPool` and physical slabs (tracked in `OsmosLedger`); `*Seq` owns its `KvSeqPages` and `O(1)` buffers and returns all physical pages on trim/reset/destroy.
4. **Zero driver VMM hacks**: Standard `hipMalloc` / `hipMemcpyAsync` only, preserving full `cuda.mk` portability.
5. **`fa_interior_kernel` ceiling**: `<= 240` VGPRs, `0` spills, 0-ULP bit-exact across all 6 instantiations.
6. **`Slots` wire compatibility**: `oseq_save_to` / `oseq_load_from` stream logical pages `0 .. ceil(pos / 512) - 1` into the existing sequential byte format.

## Phased Rollout

- **Phase 0**: Pure-C `KvPool` (`include/osmos/mem/kv_pool.h`, `src/mem/kv_pool.c`) + HIP page-table helper (`include/osmos/mem/kv_pool_hip.h`, `src/mem/hip_kv_pool.c`) + host/ASan/TSan unit tests (`tests/test_kv_pool.c`).
- **Phase 1**: `attn_core` block-table paging (`attn_core.h`, `attn_core*.h`, `attn_core.hip`) + shuffled non-contiguous tests in `test_attn_core_gpu` + `fa_interior_kernel` ISA/microbench gate.
- **Phase 2**: Inkling-2 (`ink2`) target + MTP full-layer paging.
- **Phase 3**: Qwen3.8 (`q4x`) KV + QSA `ixk` + MTP paging.
- **Phase 4**: LFM3 (`lfm3`) + Qwen3.5 (`q35`) KV + `kv_turn` + LSA paging + LFM3 lightweight marks.
- **Phase 5**: Hy4 (`hy4`) MLA + `groups` + DFly2 boundary paging + Hy4 lightweight marks.
- **Phase 6**: DeepSeek (`ds4`) FP4 `ckv`/`ik` + `ops_kv_unpack_paged` + DS4 lightweight marks.
- **Phase 7**: Engine/fit/serve/API (`--kv-tokens`, `--kv-gb`, `OsmosKvStats`, 4-tier backpressure & strict FIFO admission) + ledger/fill/slot/parallel/pressure tests.
- **Phase 8**: Full 6-pack deterministic verification & multi-lane benchmarks (`session_bench`, `throughput_bench`, `agent_bench`), docs & version bump (`0.22.0`).
