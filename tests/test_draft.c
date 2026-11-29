#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "osmos/run/draft.h"

static void check(bool ok, const char *what)
{
  if (!ok)
  {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
  }
}

int main(void)
{
  printf("[test_draft] start\n");
  float cum = 1.0f;
  check(draft_accept(0.8f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.8f) < 1e-6f, "accept first token");
  check(draft_accept(0.7f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.56f) < 1e-6f, "accept second token");
  check(!draft_accept(0.8f, 0.5f, 0.5f, &cum) && fabsf(cum - 0.56f) < 1e-6f, "reject when cumulative drops below floor");

  cum = 1.0f;
  check(!draft_accept(0.49f, 0.5f, 0.1f, &cum) && cum == 1.0f, "reject when per-token conf below floor");
  check(draft_accept(0.5f, 0.5f, 0.5f, &cum) && cum == 0.5f, "accept exact boundary");

  /* NaN and -Inf must fail closed */
  cum = 1.0f;
  check(!draft_accept(NAN, 0.5f, 0.5f, &cum) && cum == 1.0f, "reject NaN p");
  check(!draft_accept(0.9f, NAN, 0.5f, &cum) && cum == 1.0f, "reject NaN conf_min");
  check(!draft_accept(0.9f, 0.5f, NAN, &cum) && cum == 1.0f, "reject NaN cum_min");
  check(!draft_accept(-INFINITY, 0.5f, 0.5f, &cum) && cum == 1.0f, "reject -Inf p");
  cum = NAN;
  check(!draft_accept(0.9f, 0.5f, 0.5f, &cum), "reject NaN cum");

  /* draft_rank_alloc: S=1 passthrough */
  {
    const int avail[1] = {4}, cap[1] = {4};
    const float conf[4] = {0.9f, 0.8f, 0.7f, 0.6f};
    int out[1] = {-1};
    const uint32_t tot = draft_rank_alloc(1, avail, cap, conf, 4, 15, out);
    check(tot == 4 && out[0] == 4, "S=1 passthrough");
  }

  /* draft_rank_alloc: confidence-ranked across 4 lanes under tight budget (no lane-0 starvation) */
  {
    const int avail[4] = {3, 2, 2, 1}, cap[4] = {3, 2, 2, 1};
    /* lane 0: 0.90, 0.72, 0.504
       lane 1: 0.95, 0.57
       lane 2: 0.85, 0.7225
       lane 3: 0.50
       top 5: (1,0)=0.95, (0,0)=0.90, (2,0)=0.85, (2,1)=0.7225, (0,1)=0.72 -> [2, 1, 2, 0] */
    const float conf[4 * 4] = {
        0.90f, 0.80f, 0.70f, 0.0f,
        0.95f, 0.60f, 0.0f,  0.0f,
        0.85f, 0.85f, 0.0f,  0.0f,
        0.50f, 0.0f,  0.0f,  0.0f,
    };
    int out[4] = {0};
    const uint32_t tot = draft_rank_alloc(4, avail, cap, conf, 4, 5, out);
    check(tot == 5 && out[0] == 2 && out[1] == 1 && out[2] == 2 && out[3] == 0, "confidence-ranked top-5");
  }

  /* draft_rank_alloc: deterministic tie-breaking (smaller depth first, then smaller lane) */
  {
    const int avail[3] = {2, 2, 2}, cap[3] = {2, 2, 2};
    const float conf[3 * 2] = {0.8f, 1.0f, 0.8f, 1.0f, 0.8f, 1.0f};
    /* all depths have cum=0.8: depth 0 across lanes 0,1,2 before depth 1 of lane 0 */
    int out[3] = {0};
    const uint32_t tot = draft_rank_alloc(3, avail, cap, conf, 2, 4, out);
    check(tot == 4 && out[0] == 2 && out[1] == 1 && out[2] == 1, "tie-break breadth-first then lane order");
  }

  /* draft_rank_alloc: per-lane cap respected and NaN/out-of-range fails closed */
  {
    const int avail[3] = {3, 3, 2}, cap[3] = {1, 3, 2};
    const float conf[3 * 3] = {
        0.99f, 0.99f, 0.99f,
        0.90f, NAN,   0.99f,
        1.50f, 0.95f, 0.0f,
    };
    int out[3] = {0};
    const uint32_t tot = draft_rank_alloc(3, avail, cap, conf, 3, 6, out);
    check(tot == 2 && out[0] == 1 && out[1] == 1 && out[2] == 0, "cap respected and NaN/>1 fail closed");
  }

  /* draft_rank_alloc: budget=0 and n=0 edge cases */
  {
    const int avail[2] = {2, 2}, cap[2] = {2, 2};
    const float conf[4] = {0.9f, 0.8f, 0.9f, 0.8f};
    int out[2] = {9, 9};
    check(draft_rank_alloc(2, avail, cap, conf, 2, 0, out) == 0 && out[0] == 0 && out[1] == 0, "budget 0");
    check(draft_rank_alloc(0, NULL, NULL, NULL, 0, 5, NULL) == 0, "n 0");
  }

  /* draft_lane_cum_min: S=1 untouched, whole vs streamed multi-lane floors, base floor respected */
  check(fabsf(draft_lane_cum_min(1, true, 0.1f) - 0.1f) < 1e-6f, "S=1 whole passthrough");
  check(fabsf(draft_lane_cum_min(1, false, 0.1f) - 0.1f) < 1e-6f, "S=1 streamed passthrough");
  check(fabsf(draft_lane_cum_min(2, true, 0.1f) - 0.30f) < 1e-6f, "S=2 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 0.1f) - 0.30f) < 1e-6f, "S=8 whole floor 0.30");
  check(fabsf(draft_lane_cum_min(8, true, 0.5f) - 0.50f) < 1e-6f, "higher base preserved");
  check(fabsf(draft_lane_cum_min(2, false, 0.1f) - 0.55f) < 1e-6f, "S=2 streamed floor 0.55");
  check(fabsf(draft_lane_cum_min(4, false, 0.1f) - 0.70f) < 1e-6f, "S=4 streamed floor 0.70");
  check(fabsf(draft_lane_cum_min(8, false, 0.1f) - 0.70f) < 1e-6f, "S=8 streamed floor 0.70");

  printf("[test_draft] ok\n");
  return 0;
}
