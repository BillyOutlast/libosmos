/* osmos/mem/kv_pool_hip.h: device page-table allocation & incremental H2D upload for KvPool */
#include <hip/hip_runtime_api.h>
#include <stdlib.h>

#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"

bool kv_seq_pages_alloc(KvSeqPages *s, OsmosLedger *l, uint32_t cap_pages)
{
  if (!kv_seq_pages_init(s, cap_pages))
    return false;
  const size_t bytes = (size_t)cap_pages * sizeof(int32_t);
  if (ledger_malloc(l, (void **)&s->d_pages, bytes) != hipSuccess)
  {
    kv_seq_pages_fini(NULL, s);
    return false;
  }
  if (hipMemset(s->d_pages, 0xFF, bytes) != hipSuccess)
  {
    (void)ledger_free(l, s->d_pages);
    s->d_pages = NULL;
    kv_seq_pages_fini(NULL, s);
    return false;
  }
  return true;
}

void kv_seq_pages_free(KvPool *p, KvSeqPages *s, OsmosLedger *l)
{
  if (!s)
    return;
  if (s->d_pages)
    (void)ledger_free(l, s->d_pages), s->d_pages = NULL;
  kv_seq_pages_fini(p, s);
}

bool kv_pool_reserve_gpu(KvPool *p, KvSeqPages *const *seqs, const uint64_t *target_tokens, uint32_t n, void *stream,
                         bool *kv_full, char err[OSMOS_ERR])
{
  if (kv_full)
    *kv_full = false;
  if (!n)
    return true;
  uint32_t stack_old[64];
  uint32_t *old = n <= 64 ? stack_old : malloc((size_t)n * sizeof *old);
  if (!old)
    return osmos_fail(err, "kv pool: out of memory (reservation snapshot)");
  if (!kv_pool_reserve_host(p, seqs, target_tokens, n, old, kv_full, err))
  {
    if (old != stack_old)
      free(old);
    return false;
  }
  bool ok = true;
  for (uint32_t i = 0; ok && i < n; i++)
  {
    KvSeqPages *s = seqs[i];
    if (s->n_pages <= old[i])
      continue;
    if (!s->d_pages)
    {
      ok = false;
      break;
    }
    const uint32_t added = s->n_pages - old[i];
    ok = hipMemcpyAsync(s->d_pages + old[i], s->h_pages + old[i], (size_t)added * sizeof(int32_t),
                        hipMemcpyHostToDevice, (hipStream_t)stream) == hipSuccess;
  }
  if (!ok)
  {
    for (uint32_t i = 0; i < n; i++)
      kv_pool_trim_pages(p, seqs[i], old[i]);
    if (old != stack_old)
      free(old);
    return osmos_fail(err, "kv pool: failed to upload page table to GPU");
  }
  if (old != stack_old)
    free(old);
  return true;
}

bool kv_pool_reserve_one_gpu(KvPool *p, KvSeqPages *s, uint64_t target_tokens, void *stream, bool *kv_full,
                             char err[OSMOS_ERR])
{
  return kv_pool_reserve_gpu(p, &s, &target_tokens, 1, stream, kv_full, err);
}
