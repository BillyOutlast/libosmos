/* the NPU (AMD XDNA2): a prompt step's hottest routed experts, beside the GPU - their gate and up (D -> FF, two
   matrices a launch) and their down (FF -> D), through XRT: an expert part of NPU_TOKENS tokens a launch, its weights
   read in place, its A and C in hipMalloc'd memory the GPU writes and reads (npu_pack.h), no copy. built with NPU=1;
   else every call fails, npu_built false */
#ifndef OSMOS_NPU_NPU_H
#define OSMOS_NPU_NPU_H

#include "osmos/err.h"
#include "osmos/mem/ledger.h"
#include <stdbool.h>
#include <stdint.h>


typedef enum NpuKind
{
  NPU_GATE_UP = 0,  /* D -> FF, gate and up: 24 rows a core a pass (2304 = 3 passes x 32 cores x 24) */
  NPU_DOWN = 1,     /* FF -> D: 16 rows a core a pass, its tile those rows whole (5120 = 10 x 32 x 16) */
  NPU_DENSE_GU = 2, /* D -> FF dense Q8_0 gate and up: NPU_DENSE_TOKENS tokens/slice, strided drain */
  NPU_KINDS
} NpuKind;

#define NPU_GATE_UP_ROWS 24u
#define NPU_DOWN_ROWS 16u
#define NPU_DENSE_TOKENS 256u
#define NPU_DENSE_LFM3_COLS 1024u
#define NPU_DENSE_LFM3_MTILE 32u

/* Deterministic static expert-ID assignment: cardinality round(share * E), uniformly distributed across [0, E).
   Pure function of (e, E, share) alone — independent of token count, chunk size, batch size, and prefix reuse. */
static inline uint32_t npu_expert_count(uint32_t E, float share)
{
  if (!E || !(share > 0.0f))
    return 0;
  uint32_t k = (uint32_t)(share * (double)E + 0.5);
  return k > E ? E : k;
}

static inline bool npu_owns_expert(uint32_t e, uint32_t E, float share)
{
  const uint32_t k = npu_expert_count(E, share);
  if (!k || e >= E)
    return false;
  if (k >= E)
    return true;
  return ((uint64_t)(e + 1) * k) / E > ((uint64_t)e * k) / E;
}

typedef struct Npu Npu;

typedef struct NpuStats
{
  uint64_t calls; /* npu_run's */
  uint64_t parts; /* launches */
  double wait_us; /* the host's time in npu_run: the launches and their waits */
} NpuStats;

bool npu_built(void);

/* the kernels from dir, a subdirectory a format and kind (e.g. iq2xxs/ gate + up, iq2xxs-down/: each final.xclbin
   and insts.bin, its own hardware context, all live at once), for an expert of D -> FF -> D; A for at most max_parts
   parts of either kind (GPU memory through l: borrowed, NULL counts nothing; its dma-buf the NPU's). none found:
   NULL */
Npu *npu_open(struct OsmosLedger *l, const char *dir, uint32_t D, uint32_t FF, uint32_t max_parts, char err[OSMOS_ERR]);
bool npu_has(const Npu *n, NpuKind kind, uint32_t qtype); /* a kernel for a GGUF type id */
void npu_close(Npu *n);

/* a host region the weights are read from, registered with HIP (its device address its own); every expert an
   npu_run names must lie in one of these or an npu_device. CPU caches are flushed once at registration: CPU-written
   weights must be populated before npu_region, or read into the region via O_DIRECT DMA after (XDNA 2 does not snoop
   dirty CPU caches) */
bool npu_region(Npu *n, void *base, uint64_t bytes, char err[OSMOS_ERR]);

/* GPU memory the kernels read their weights from or write their rows into (a whole hipMalloc: its dma-buf imported
   and CPU-cache-flushed once so kernel-zeroed fresh pages cannot clobber non-coherent NPU writes); every output an
   npu_run names must lie in one */
bool npu_device(Npu *n, void *dev, uint64_t bytes, char err[OSMOS_ERR]);

void *npu_a(const Npu *n); /* the parts' A streams (device memory; npu_pack_a's dst: K D or FF by the kind) */

/* parts launches of the kind's qtype kernel - part p's weights w0[p] (gate, or the down) and w1[p] (up; unread by the
   down), w_bytes each, in a region; its A the p-th of the kind's size; its rows (NPU_TOKENS of them, row-major, FF wide
   for gate and up, D for the down) written at c0[p] (gate's, or the down's) and c1[p] (up's; the down: unread), each
   in an output. npu_submit starts them without waiting; npu_wait blocks until all complete; npu_run is submit + wait.
   a failed launch or wait drains the rest for at most 1 s; a run still going after that wedges the context: every
   later submit refused, and npu_close then leaks its buffers (the NPU may still write them) rather than free them */
bool npu_submit(Npu *n, NpuKind kind, uint32_t qtype, uint32_t parts, const void *const *w0, const void *const *w1,
                uint64_t w_bytes, void *const *c0, void *const *c1, char err[OSMOS_ERR]);
bool npu_wait(Npu *n, char err[OSMOS_ERR]);
bool npu_run(Npu *n, NpuKind kind, uint32_t qtype, uint32_t parts, const void *const *w0, const void *const *w1,
             uint64_t w_bytes, void *const *c0, void *const *c1, char err[OSMOS_ERR]);

NpuStats npu_stats(const Npu *n);

#endif
