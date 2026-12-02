#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/mem/kv_pool.h"

static void test_refusals(void)
{
  char err[OSMOS_ERR] = "";
  assert(!kv_pool_create(0, KV_PAGE_TOKENS, err) && err[0]);
  assert(!kv_pool_create(8, 0, err));
  assert(!kv_pool_create(8, 300, err)); /* non-power-of-two */
  assert(!kv_pool_create((uint32_t)INT32_MAX + 1u, 512, err)); /* past INT32_MAX */
  assert(!kv_pool_create(0, 512, NULL)); /* NULL err on refusal must not crash */
}

static void test_null_err_and_basics(void)
{
  KvPool *p = kv_pool_create(8, KV_PAGE_TOKENS, NULL);
  assert(p);
  assert(kv_pool_total(p) == 8 && kv_pool_used(p) == 0 && kv_pool_free(p) == 8);
  assert(kv_pool_page_tokens(p) == KV_PAGE_TOKENS);
  assert(kv_pages_for(0, 512) == 0);
  assert(kv_pages_for(1, 512) == 1);
  assert(kv_pages_for(512, 512) == 1);
  assert(kv_pages_for(513, 512) == 2);

  KvSeqPages s = {0};
  assert(!kv_seq_pages_init(&s, 0));
  assert(kv_seq_pages_init(&s, 4));
  for (uint32_t i = 0; i < 4; i++)
    assert(s.h_pages[i] == -1);

  /* invalid reservations */
  char err[OSMOS_ERR] = "";
  bool full = false;
  KvSeqPages *arr[1] = {&s};
  uint64_t past_cap[1] = {4ull * KV_PAGE_TOKENS + 1};
  assert(!kv_pool_can_reserve(p, arr, past_cap, 1));
  assert(!kv_pool_reserve_host(p, arr, past_cap, 1, NULL, &full, err));
  assert(!full && err[0]);
  assert(kv_pool_used(p) == 0 && s.n_pages == 0);

  /* grow 1 -> 3 pages, trim back to 1, release */
  uint64_t t1[1] = {1};
  uint32_t old[1] = {99};
  assert(kv_pool_reserve_host(p, arr, t1, 1, old, &full, err));
  assert(old[0] == 0 && s.n_pages == 1 && s.h_pages[0] == 0 && s.h_pages[1] == -1);
  assert(kv_pool_used(p) == 1 && kv_pool_free(p) == 7);

  uint64_t t2[1] = {512}; /* still 1 page -> no-op */
  assert(kv_pool_reserve_host(p, arr, t2, 1, old, &full, err));
  assert(old[0] == 1 && s.n_pages == 1 && kv_pool_used(p) == 1);

  uint64_t t3[1] = {1025}; /* 3 pages */
  assert(kv_pool_reserve_host(p, arr, t3, 1, old, &full, err));
  assert(old[0] == 1 && s.n_pages == 3 && s.h_pages[1] == 1 && s.h_pages[2] == 2);
  assert(kv_pool_used(p) == 3 && kv_pool_free(p) == 5);

  kv_pool_trim(p, &s, 512);
  assert(s.n_pages == 1 && s.h_pages[0] == 0 && s.h_pages[1] == -1 && s.h_pages[2] == -1);
  assert(kv_pool_used(p) == 1 && kv_pool_free(p) == 7);

  kv_pool_release(p, &s);
  assert(s.n_pages == 0 && s.h_pages[0] == -1 && kv_pool_used(p) == 0 && kv_pool_free(p) == 8);

  kv_seq_pages_fini(p, &s);
  kv_pool_destroy(p);
  kv_pool_destroy(NULL);
  printf("  basics & refusals: pages_for, grow, no-op, trim, release, NULL err, past cap\n");
}

/* all-or-nothing multi-sequence reservation and duplicate sequence handling */
static void test_batch_atomic_and_shuffle(void)
{
  char err[OSMOS_ERR] = "";
  KvPool *p = kv_pool_create(6, KV_PAGE_TOKENS, err);
  assert(p);
  kv_pool_shuffle(p, 42);

  KvSeqPages a = {0}, b = {0}, c = {0};
  assert(kv_seq_pages_init(&a, 6) && kv_seq_pages_init(&b, 6) && kv_seq_pages_init(&c, 6));

  /* batch of 3 asking for 2 + 2 + 3 = 7 > 6 must fail atomically (0 allocated!) */
  KvSeqPages *seqs[3] = {&a, &b, &c};
  uint64_t too_big[3] = {1024, 1024, 1025};
  bool full = false;
  assert(!kv_pool_can_reserve(p, seqs, too_big, 3));
  assert(!kv_pool_reserve_host(p, seqs, too_big, 3, NULL, &full, err));
  assert(full && err[0]);
  assert(kv_pool_used(p) == 0 && a.n_pages == 0 && b.n_pages == 0 && c.n_pages == 0);

  /* exact fit: 2 + 2 + 2 = 6 succeeds, all 6 distinct physical IDs in [0, 6) */
  uint64_t exact[3] = {1000, 1024, 513};
  uint32_t old[3] = {0};
  assert(kv_pool_can_reserve(p, seqs, exact, 3));
  assert(kv_pool_reserve_host(p, seqs, exact, 3, old, &full, err));
  assert(!full && kv_pool_used(p) == 6 && kv_pool_free(p) == 0);
  uint8_t seen[6] = {0};
  bool any_noncontig = false;
  int32_t prev = -1;
  for (int k = 0; k < 3; k++)
  {
    assert(old[k] == 0 && seqs[k]->n_pages == 2);
    for (uint32_t j = 0; j < 2; j++)
    {
      int32_t id = seqs[k]->h_pages[j];
      assert(id >= 0 && id < 6 && !seen[id]);
      seen[id] = 1;
      if (prev >= 0 && id != prev + 1)
        any_noncontig = true;
      prev = id;
    }
  }
  assert(any_noncontig);

  /* trim_pages rollback leaves exact free count */
  kv_pool_trim_pages(p, &b, 1);
  assert(b.n_pages == 1 && kv_pool_used(p) == 5 && kv_pool_free(p) == 1);

  /* partial batch failure after some pages already owned must leave existing pages untouched */
  uint64_t grow2[2] = {1536, 1024}; /* a needs +1, b needs +1 => total 2 > 1 free */
  KvSeqPages *pair[2] = {&a, &b};
  assert(!kv_pool_reserve_host(p, pair, grow2, 2, NULL, &full, err));
  assert(full && a.n_pages == 2 && b.n_pages == 1 && kv_pool_used(p) == 5);

  /* fini releases remaining pages cleanly */
  kv_seq_pages_fini(p, &a);
  kv_seq_pages_fini(p, &b);
  kv_seq_pages_fini(p, &c);
  assert(kv_pool_used(p) == 0 && kv_pool_free(p) == 6);
  kv_pool_destroy(p);
  printf("  batch atomic & shuffle: all-or-nothing refusal, distinct shuffled IDs, trim_pages, clean fini\n");
}

/* randomized stress test across 16 concurrent lanes sharing 128 physical pages */
static void test_random_stress(void)
{
  enum { POOL = 128, LANES = 16, CAP = 64, STEPS = 20000 };
  KvPool *p = kv_pool_create(POOL, KV_PAGE_TOKENS, NULL);
  assert(p);
  kv_pool_shuffle(p, 1017);

  KvSeqPages lane[LANES] = {{0}};
  for (int i = 0; i < LANES; i++)
    assert(kv_seq_pages_init(&lane[i], CAP));

  uint8_t owner[POOL];
  memset(owner, 0xFF, sizeof owner);
  uint32_t expected_used = 0;
  srand(220);

  int ok = 0, full_refusals = 0, trims = 0;
  for (int step = 0; step < STEPS; step++)
  {
    const int op = rand() % 10;
    if (op < 5) /* single or multi-lane batch reserve */
    {
      const uint32_t k = 1 + (uint32_t)(rand() % 4);
      KvSeqPages *batch[4];
      uint64_t want[4];
      uint32_t old[4];
      uint32_t picked = 0;
      uint16_t mask = 0;
      while (picked < k)
      {
        int idx = rand() % LANES;
        if (mask & (1u << idx))
          continue;
        mask |= (uint16_t)(1u << idx);
        batch[picked] = &lane[idx];
        uint32_t cur = lane[idx].n_pages;
        uint32_t add = (uint32_t)(rand() % 6);
        uint32_t tgt_p = cur + add <= CAP ? cur + add : CAP;
        want[picked] = (uint64_t)tgt_p * KV_PAGE_TOKENS;
        picked++;
      }
      uint32_t need_sum = 0;
      for (uint32_t i = 0; i < k; i++)
        need_sum += kv_pool_need(p, batch[i], want[i]);
      bool full = false;
      bool res = kv_pool_reserve_host(p, batch, want, k, old, &full, NULL);
      if (need_sum > POOL - expected_used)
      {
        assert(!res && full);
        full_refusals++;
      }
      else
      {
        assert(res && !full);
        for (uint32_t i = 0; i < k; i++)
        {
          uint8_t li = (uint8_t)(batch[i] - lane);
          for (uint32_t j = old[i]; j < batch[i]->n_pages; j++)
          {
            int32_t id = batch[i]->h_pages[j];
            assert(id >= 0 && id < POOL && owner[id] == 0xFF);
            owner[id] = li;
            expected_used++;
          }
        }
        ok++;
      }
    }
    else /* trim or full release */
    {
      int idx = rand() % LANES;
      uint32_t cur = lane[idx].n_pages;
      uint32_t keep = (op == 9 || cur == 0) ? 0 : (uint32_t)(rand() % cur);
      for (uint32_t j = keep; j < cur; j++)
      {
        int32_t id = lane[idx].h_pages[j];
        assert(id >= 0 && id < POOL && owner[id] == (uint8_t)idx);
        owner[id] = 0xFF;
        expected_used--;
      }
      kv_pool_trim(p, &lane[idx], (uint64_t)keep * KV_PAGE_TOKENS);
      assert(lane[idx].n_pages == keep);
      trims++;
    }
    assert(kv_pool_used(p) == expected_used && kv_pool_free(p) == POOL - expected_used);
  }

  for (int i = 0; i < LANES; i++)
    kv_seq_pages_fini(p, &lane[i]);
  assert(kv_pool_used(p) == 0 && kv_pool_free(p) == POOL);
  kv_pool_destroy(p);
  printf("  random stress: %d steps across %d lanes (%d batches ok, %d full refusals, %d trims), zero overlap/leaks\n",
         STEPS, LANES, ok, full_refusals, trims);
}

static void test_tokens_parse(void)
{
  uint32_t v = 7;
  assert(kv_tokens_parse("auto", &v) && v == 0);
  assert(kv_tokens_parse("512", &v) && v == 512);
  assert(kv_tokens_parse("16k", &v) && v == 16384 && kv_tokens_parse("2M", &v) && v == 2097152);
  assert(kv_tokens_parse("4095m", &v) && v == 4095u * 1048576u);
  assert(kv_tokens_parse("4294967295", &v) && v == UINT32_MAX);
  v = 7; /* each refusal leaves *out as it was */
  const char *bad[] = {"511", "0", "", "-1", "4096x", "4k1", "k", "1kk", "4096m", "4294967296", "99999999999999999999",
                       " 512", "AUTO", NULL};
  for (int i = 0; bad[i]; i++)
    assert(!kv_tokens_parse(bad[i], &v) && v == 7);
  assert(!kv_tokens_parse(NULL, &v) && !kv_tokens_parse("512", NULL));
  printf("  kv_tokens_parse: auto, N/Nk/Nm from one page to UINT32_MAX; the rest refused\n");
}

int main(void)
{
  printf("[test_kv_pool] start\n");
  test_refusals();
  test_null_err_and_basics();
  test_batch_atomic_and_shuffle();
  test_random_stress();
  test_tokens_parse();
  printf("[test_kv_pool] ok\n");
  return 0;
}
