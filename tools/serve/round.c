/* a round of --parallel's answering lanes, drafting ones among them (multi.h) */
#include <stdio.h>
#include <string.h>

#include "multi.h"
#include "osmos/err.h"
#include "osmos/run/draft.h"

#define MAX_LANES OSMOS_MAX_LANES
_Static_assert(MAX_LANES <= DRAFT_RANK_MAX_LANES, "draft_rank_alloc covers every lane");

typedef struct Entry
{
  Lane *ln;
  int off, k; /* its tokens in the step: off .. off + k (its token, then its k drafts) */
  int32_t pos;
} Entry;

/* a greedy lane's token printed and its end judged before it is fed: false when the lane is done */
static bool greedy_goes_on(Multi *m, Lane *ln)
{
  lane_tok(m, ln, ln->t), ln->produced++;
  if (server_eos(m->sv, ln->t))
    return lane_finish(m, ln, "stop"), false;
  if (ln->produced >= ln->limit || (uint32_t)oseq_position(ln->c.s) + 1 >= m->sv->max_ctx)
    return lane_finish(m, ln, "length"), false;
  return true;
}

/* a drafting lane's k drafts cut to its own room (its --draft-max, limit and context) */
static int lane_cap(Multi *m, Lane *ln, int k)
{
  if (m->sv->draft_max && k > (int)m->sv->draft_max) /* --draft-max: the verify's rows a lane */
    k = (int)m->sv->draft_max;
  const long long left = ln->limit - ln->produced - 1;
  if (k > left)
    k = left > 0 ? (int)left : 0;
  const uint32_t pos = (uint32_t)oseq_position(ln->c.s);
  if (pos + (uint32_t)k + 2 >= m->sv->max_ctx)
    k = pos + 3 <= m->sv->max_ctx ? (int)(m->sv->max_ctx - pos - 3) : 0;
  return k > 0 ? k : 0;
}

/* a drafting lane after the verify: its token and accepted drafts printed (to an end token, its limit), the state
   rolled back to all but the last printed, the drafter seeded from the verify's rows */
static void settle(Multi *m, const Entry *e, const int32_t *toks, const int32_t *picks)
{
  Lane *ln = e->ln;
  const int32_t *dr = toks + e->off + 1, *pk = picks + e->off;
  int acc = 0;
  while (acc < e->k && pk[acc] == dr[acc])
    acc++;
  ln->drafted += e->k, ln->accepted += acc;
  int printed = 0;
  const char *end = NULL;
  for (int i = 0; i <= acc && !end; i++, printed++)
  {
    const int32_t x = toks[e->off + i];
    lane_tok(m, ln, x), ln->produced++;
    end = server_eos(m->sv, x) ? "stop" : ln->produced >= ln->limit ? "length" : NULL;
  }
  int keep = end ? printed - 1 : acc + 1;
  if (end && e->k + 1 - keep == 1 && !oseq_reach(ln->c.s)) /* a round ending at a block's close: kept fed, not refused */
    keep++;
  bool ok = oseq_rollback(ln->c.s, (uint32_t)(e->k + 1 - keep));
  if (!ok)
    osmos_fail(ln->c.err, "rollback failed");
  ok = ok && (!keep || oseq_seed(ln->c.s, e->pos, e->pos + keep, ln->c.err));
  for (int i = 0; ok && i < keep; i++)
    if (!(ok = ids_push(&ln->c.held, toks[e->off + i])))
      osmos_fail(ln->c.err, "out of memory");
  if (!ok)
  {
    lane_fail(m, ln);
    return;
  }
  ln->t = pk[acc];
  if (end)
    lane_finish(m, ln, end);
  else if ((uint32_t)oseq_position(ln->c.s) + 1 >= m->sv->max_ctx) /* the context's last position: its pick printed,
                                                                      not fed - a greedy lane's last (a drafted answer
                                                                      never a token short of the plain one) */
  {
    lane_tok(m, ln, ln->t), ln->produced++;
    lane_finish(m, ln, server_eos(m->sv, ln->t) ? "stop" : "length");
  }
}

/* the round's lanes in order (a greedy one's token printed first: one at its end left out); the drafting ones' drafts
   and per-token confidences all at once (oseq_draft_all) - a drafter's failure every drafted lane's */
static int lanes_of(Multi *m, Lane **go, int32_t (*dr)[OSMOS_MAX_BLOCK], float (*cf)[OSMOS_MAX_BLOCK], int *k)
{
  OsmosSeq *ds[MAX_LANES];
  int32_t ys[MAX_LANES];
  int n = 0, nd = 0, at[MAX_LANES];
  for (int i = 0; i < m->n; i++)
  {
    Lane *ln = &m->lane[i];
    if (ln->st != ANSWERING)
      continue;
    if (!ln->g.spec && !greedy_goes_on(m, ln))
      continue;
    if (ln->g.spec && (server_eos(m->sv, ln->t) || ln->produced + 1 >= ln->limit ||
                       (uint32_t)oseq_position(ln->c.s) + 1 >= m->sv->max_ctx)) /* its last token: printed and the
        lane finished, not fed (greedy_goes_on's) - its verify's rollback past a block's close would be refused */
    {
      greedy_goes_on(m, ln);
      continue;
    }
    k[n] = 0, go[n] = ln;
    n++;
  }
  const int slack = (int)m->sv->round_tokens - n;
  for (int j = 0; j < n; j++)
    if (go[j]->g.spec && slack > 0 && lane_cap(m, go[j], 1) > 0)
      at[nd] = j, ds[nd] = go[j]->c.s, ys[nd++] = go[j]->t;
  int cnt[MAX_LANES];
  char err[OSMOS_ERR] = "";
  const float cum_min = m->sv->draft_cum > 0.0f
                            ? m->sv->draft_cum
                            : draft_lane_cum_min((uint32_t)n, m->sv->whole, OSMOS_DRAFT_CUM_MIN);
  if (nd && !oseq_draft_all(ds, ys, (uint32_t)nd, OSMOS_DRAFT_CONF_MIN, cum_min, dr, cf, cnt, err))
  {
    bool drafted[MAX_LANES] = {false}; /* a drafter's failure the lanes drafted's: one left out (no slack) goes on */
    for (int d = 0; d < nd; d++)
      drafted[at[d]] = true;
    int kept = 0;
    for (int j = 0; j < n; j++)
      if (drafted[j])
        snprintf(go[j]->c.err, sizeof go[j]->c.err, "%s", err), lane_fail(m, go[j]);
      else
        go[kept] = go[j], k[kept++] = 0;
    return kept;
  }
  for (int j = nd - 1; j >= 0; j--) /* the drafts and confidences to their lanes' rows: at[j] >= j, so the last first */
  {
    k[at[j]] = cnt[j];
    if (at[j] != j)
      memcpy(dr[at[j]], dr[j], sizeof dr[j]), memcpy(cf[at[j]], cf[j], sizeof cf[j]);
  }
  return n;
}

void round_all(Multi *m)
{
  Server *sv = m->sv;
  OsmosSeq *seqs[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t toks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)], picks[MAX_LANES * (OSMOS_MAX_BLOCK + 1)];
  int32_t dr[MAX_LANES][OSMOS_MAX_BLOCK];
  float cf[MAX_LANES][OSMOS_MAX_BLOCK];
  Lane *go[MAX_LANES];
  int kd[MAX_LANES], cap[MAX_LANES], take[MAX_LANES];
  Entry in[MAX_LANES];
  int nin = 0, total = 0;
  const int n = lanes_of(m, go, dr, cf, kd);
  for (int j = 0; j < n; j++)
    cap[j] = go[j]->g.spec ? lane_cap(m, go[j], kd[j]) : 0;
  const uint32_t slack = (int)sv->round_tokens > n ? sv->round_tokens - (uint32_t)n : 0;
  draft_rank_alloc((uint32_t)n, kd, cap, cf[0], OSMOS_MAX_BLOCK, slack, take);
  for (int j = 0; j < n; j++)
  {
    Lane *ln = go[j];
    const int k = take[j];
    in[nin++] = (Entry){ln, total, k, oseq_position(ln->c.s)};
    toks[total] = ln->t;
    memcpy(toks + total + 1, dr[j], (size_t)k * sizeof *toks);
    for (int i = 0; i <= k; i++)
      seqs[total + i] = ln->c.s;
    total += k + 1;
  }
  if (!total)
    return;
  char err[OSMOS_ERR] = "";
  bool any_greedy = false;
  for (int j = 0; j < nin; j++)
    any_greedy |= !osmos_sampled(&in[j].ln->g.samp);
  /* greedy picks in one launch when any active lane is greedy; sampled lanes draw their own rows below */
  if (!osmos_batch(sv->e, seqs, toks, (uint32_t)total, err) ||
      (any_greedy && !osmos_greedy(sv->e, 0, (uint32_t)total, picks, err)))
  {
    for (int j = 0; j < nin; j++)
      snprintf(in[j].ln->c.err, sizeof in[j].ln->c.err, "%s", err), lane_fail(m, in[j].ln);
    return;
  }
  bool failed[MAX_LANES] = {false};
  for (int j = 0; j < nin; j++) /* a lane's row i: its held, then its toks[off .. off + i]; stop on draft mismatch */
  {
    if (osmos_sampled(&in[j].ln->g.samp) &&
        !osmos_sample_batch(sv->e, (uint32_t)in[j].off, (uint32_t)in[j].k + 1, &in[j].ln->g.samp,
                            (uint64_t)in[j].ln->c.held.n + 1, picks + in[j].off, in[j].ln->c.err))
    {
      failed[j] = true, lane_fail(m, in[j].ln);
      continue;
    }
    for (int i = 0; i <= in[j].k && !failed[j]; i++)
    {
      if (!server_answer(sv, &in[j].ln->g.samp, &in[j].ln->c.held, toks + in[j].off, (uint32_t)i + 1,
                         (uint32_t)(in[j].off + i), &picks[in[j].off + i], in[j].ln->c.err))
        failed[j] = true, lane_fail(m, in[j].ln);
      else if (i < in[j].k && picks[in[j].off + i] != toks[in[j].off + i + 1])
        break;
    }
  }
  for (int j = 0; j < nin; j++)
  {
    Lane *ln = in[j].ln;
    if (failed[j])
      continue;
    if (ln->g.spec)
      settle(m, &in[j], toks, picks);
    else if (!ids_push(&ln->c.held, toks[in[j].off]))
      osmos_fail(ln->c.err, "out of memory"), lane_fail(m, ln);
    else
      ln->t = picks[in[j].off];
  }
}
