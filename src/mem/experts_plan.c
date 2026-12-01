/* the experts' plan (osmos/mem/experts.h): room, stream and warm set for a budget, every family's */
#define _GNU_SOURCE
#include <stdlib.h>
#include <string.h>

#include "osmos/mem/experts.h"

static int rank_cmp_u32(const void *a, const void *b, void *ctx)
{
  const uint64_t *picks = ctx;
  const uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  const uint64_t px = picks[x], py = picks[y];
  return px != py ? (px < py) - (px > py) : (x > y) - (x < y); /* more picks first, then the lower id */
}

uint32_t *experts_order(uint32_t layers, uint32_t experts, const uint64_t *picks, bool per_layer)
{
  const size_t n = (size_t)layers * experts;
  if (!n)
    return NULL;
  uint32_t *order = malloc(n * sizeof *order);
  if (!order)
    return NULL;
  if (!picks)
  {
    for (size_t u = 0; u < n; u++)
      order[u] = (uint32_t)((u % layers) * experts + u / layers);
    return order;
  }
  if (!per_layer)
  {
    for (size_t u = 0; u < n; u++)
      order[u] = (uint32_t)u;
    qsort_r(order, n, sizeof *order, rank_cmp_u32, (void *)picks);
    return order;
  }
  uint32_t *rank = malloc(n * sizeof *rank);
  if (!rank)
    return free(order), NULL;
  for (uint32_t l = 0; l < layers; l++)
  {
    uint32_t *o = rank + (size_t)l * experts;
    for (uint32_t e = 0; e < experts; e++)
      o[e] = e;
    qsort_r(o, experts, sizeof *o, rank_cmp_u32, (void *)(picks + (size_t)l * experts));
  }
  size_t k = 0;
  for (uint32_t r = 0; r < experts; r++)
    for (uint32_t l = 0; l < layers; l++)
      order[k++] = l * experts + rank[(size_t)l * experts + r];
  free(rank);
  return order;
}

bool experts_host_copy(void *dst, const void *src, uint64_t bytes, void *ctx)
{
  (void)ctx;
  memcpy(dst, src, bytes);
  return true;
}

const void **experts_ready_tab(const Membrane *mem, uint32_t layers, uint32_t experts, uint32_t parts)
{
  const size_t n = (size_t)layers * experts;
  if (!mem || !n || !parts || parts > POOL_PARTS)
    return NULL;
  const void **tab = malloc(n * parts * sizeof *tab);
  if (!tab)
    return NULL;
  for (size_t u = 0; u < n; u++)
  {
    const void *dev[POOL_PARTS];
    if (!membrane_ready(mem, (uint32_t)u, dev))
      return free(tab), NULL;
    for (uint32_t k = 0; k < parts; k++)
      tab[((u / experts) * parts + k) * experts + u % experts] = dev[k];
  }
  return tab;
}

uint64_t experts_stream_room(const PoolUnit *units, uint32_t layers, uint32_t experts, const bool *warm,
                             uint64_t grain)
{
  uint64_t most = 0, whole = 0;
  for (uint32_t l = 0; l < layers; l++)
  {
    uint64_t layer = 0, cold = 0;
    for (uint32_t e = 0; e < experts; e++)
    {
      const uint64_t b = pool_unit_bytes(&units[(size_t)l * experts + e], grain);
      layer += b, cold += warm[(size_t)l * experts + e] ? 0 : b;
    }
    most = cold > most ? cold : most, whole = layer > whole ? layer : whole;
  }
  return 2 * most > whole ? 2 * most : whole;
}

bool experts_plan(const PoolUnit *units, uint32_t layers, uint32_t experts, const uint32_t *order, uint64_t room,
                  uint64_t budget, uint64_t fixed, uint64_t grain, ExpertsPlan *p)
{
  const size_t n = (size_t)layers * experts;
  if (!units || !order || !p || !n)
    return false;
  bool *warm = calloc(n, 1);
  if (!warm)
    return false;
  uint64_t all = 0, largest = 0;
  bool every = true;
  for (size_t i = 0; i < n; i++)
  {
    const uint64_t b = pool_unit_bytes(&units[i], grain);
    all += b, largest = b > largest ? b : largest;
    every = every && order[i] < n && !warm[order[i]], warm[order[i] < n ? order[i] : 0] = true;
  }
  if (!every)
    return free(warm), false;
  const uint64_t given = room, floor = (uint64_t)experts * largest;
  uint64_t stream_room = 2 * floor;
  size_t n_warm = 0;
  for (int pass = 0; pass < EXPERTS_PASSES; pass++)
  {
    room = given;
    if (budget) /* the build's whole budget: the experts' pool what the rest leaves (fixed, the stream, the slack) - the
                   budget a ceiling: the two slots' round-up to a whole grain each counted too */
    {
      const uint64_t rest = fixed + stream_room + 4 * largest + 2 * grain;
      room = budget > rest ? budget - rest : 0;
    }
    room = room > all ? all : room < floor ? floor : room;
    n_warm = 0;
    for (uint64_t took = 0; n_warm < n; n_warm++)
    {
      const uint64_t b = pool_unit_bytes(&units[order[n_warm]], grain);
      if (took + b > room)
        break;
      took += b;
    }
    memset(warm, 0, n);
    for (size_t i = 0; i < n_warm; i++)
      warm[order[i]] = true;
    const uint64_t want = n_warm == n ? 3 * largest : experts_stream_room(units, layers, experts, warm, grain);
    const bool settled = want >= stream_room;
    stream_room = want < stream_room ? want : stream_room;
    if (settled || !budget)
      break;
  }
  free(warm);
  *p = (ExpertsPlan){room, stream_room, largest, all, n_warm, false}; /* (huge_pages: the caller's) */
  return true;
}
