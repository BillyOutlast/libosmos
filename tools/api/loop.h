#pragma once
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/json.h"

/* the loop signals: what a request's own history says about the agent sending it - a pure function of its
   messages (no model, no state kept), reported beside the answer (its `osmos` field, the x-osmos-loop header). an
   agent's loops are a trajectory's property, invisible a step at a time: these are the cheap ones a server can see */

#define LOOP_TURNS 3          /* assistant turns since its last tool call that make `stuck` (loop 1: "Let me try.") */
#define LOOP_TEXT_REPEATS 3   /* consecutive trailing assistant turns with identical non-empty text (and, with calls,
                                 the same calls or the same results) that make `stuck` */
#define LOOP_PROMPT_REPEATS 3 /* identical multi-turn tokenized prompt resent this many times -> `stuck` */
#define LOOP_UNCHANGED 2      /* the last call (or turn batch) made this many times in a row, each after the same result -
                                 an agent asking again for what it was just told */
#define LOOP_REPEAT_ANY 6     /* the backstop: one call this many times among the recent ones whatever their results
                                 (a loop whose results differ each time: a clock, a counter) - so a few polls
                                 (git status after each edit) are not one */
#define LOOP_WINDOW 16        /* the recent calls looked at */
#define LOOP_IDS 16           /* orphaned ids listed (past it, counted) */
#define LOOP_ID_MAX 64        /* an id's bytes listed */
#define LOOP_NAME_MAX 64      /* a repeated call's name's bytes listed */
/* the result osmos puts where a call's was lost (fill_orphans: the request's osmos.fill_orphans, or the pack's): says
   what happened, nothing of what the result was */
#define LOOP_ORPHAN_TEXT "[tool result dropped from the conversation's history - run the call again if its result is needed]"

typedef struct Loop
{
  unsigned turns_without_call; /* assistant messages since the last one with a tool call (all of them, with none) */
  unsigned assistant_repeats;  /* consecutive trailing assistant turns with identical normalized non-empty content and,
                                  with calls, the same calls or the same results */
  unsigned prompt_repeats;     /* times this exact multi-turn prompt was seen recently on this server with the same
                                  sampling - the same answer again (0: single-turn) */
  unsigned repeat_count;       /* the recent calls' most repeated (name, arguments): its count (0: no calls) */
  unsigned unchanged_repeats;  /* the last call (or turn batch) run at the history's end with identical results */
  char repeat_name[LOOP_NAME_MAX];
  unsigned n_orphan_calls, n_orphan_results; /* a call with no result before the next assistant; a result whose id no
                                                call of the assistant before it has */
  char orphan_calls[LOOP_IDS][LOOP_ID_MAX], orphan_results[LOOP_IDS][LOOP_ID_MAX];
  bool has_assistant; /* true when messages contains at least one assistant turn */
  bool filled;        /* the orphaned calls given LOOP_ORPHAN_TEXT as their result */
  bool stuck;         /* turns_without_call >= LOOP_TURNS, assistant_repeats >= LOOP_TEXT_REPEATS,
                         unchanged_repeats >= LOOP_UNCHANGED, repeat_count >= LOOP_REPEAT_ANY, or
                         prompt_repeats >= LOOP_PROMPT_REPEATS */
} Loop;

/* the signals of messages (an OpenAI request's: roles, tool_calls with ids, tool messages' tool_call_id) */
void loop_read(const Json *messages, Loop *l);
/* body with each orphaned call's result put after its call (and its other results): a new body's JSON into out */
bool loop_fill(const Json *body, JsonBuf *out);
/* "{\"turns_without_call\": ...}" - the loop object inside `"osmos": {"loop": ...}` */
void loop_json_obj(JsonBuf *b, const Loop *l);
/* the x-osmos-loop header's value */
void loop_header(char *out, size_t cap, const Loop *l);
