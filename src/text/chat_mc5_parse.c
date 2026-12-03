#define _GNU_SOURCE /* memmem */
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include "chat_args.h"
#include "chat_qwen_impl.h"
#include "osmos/err.h"
#include "osmos/text/chat_mc5.h"

/* a completion read back as the message the template would render it from (osmos/text/chat_mc5.h): the reasoning
   before </think>, the content before the first <function, each call's params - CDATA verbatim, else unescaped -
   typed by its tool's schema */

#define MAX_PARAMS 64 /* a call's parameters read at most - more refused, not cut (a tool schema's are a handful) */
#define CALL_OPEN "<function name=\""
#define PARAM_OPEN "<param name=\""

/* the tokenizer's special tokens but <|im_end|> (the turn's end, checked apart); "/think" and "/no_think" left out: a
   path's text, never their tokens in a completion's text */
const char *const mchat_refused[] = {"<|im_start|>", MCHAT_BOS, "</s>", "<tool_call>", "</tool_call>", "<|im_sep|>",
                                     "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<tool_response>",
                                     "</tool_response>", "<unk>", "<|thought_begin|>", "<|thought_end|>",
                                     "<|tool_call|>", "<|execute_start|>", "<|execute_end|>", NULL};

static bool starts(Span s, const char *lit) { return s.n >= strlen(lit) && !memcmp(s.p, lit, strlen(lit)); }
static Span past(Span s, size_t n) { return (Span){s.p + n, s.n - n}; }
static Span real(Span s, ptrdiff_t off) { return s.n ? (Span){s.p + off, s.n} : s; }

/* name"> from rest: the name (not empty, no newline, '"' or '<') */
static bool attr(Span *rest, Span *name)
{
  const char *q = memchr(rest->p, '"', rest->n);
  if (!q)
    return false;
  *name = (Span){rest->p, (size_t)(q - rest->p)};
  *rest = past(*rest, name->n + 1);
  return name->n && !memchr(name->p, '\n', name->n) && !memchr(name->p, '<', name->n) && starts(*rest, ">") &&
         (*rest = past(*rest, 1), true);
}

/* &lt; &gt; &quot; &apos; &amp; unescaped (vLLM's minicpm5xml parser's), into u */
static Span unescape(Span s, JsonBuf *u)
{
  static const char *const ent[][2] = {{"&lt;", "<"}, {"&gt;", ">"}, {"&quot;", "\""}, {"&apos;", "'"}, {"&amp;", "&"}};
  for (size_t i = 0; i < s.n;)
  {
    size_t e = 0;
    for (; e < 5 && !starts(past(s, i), ent[e][0]); e++)
      ;
    if (e < 5)
      json_puts(u, ent[e][1]), i += strlen(ent[e][0]);
    else
      json_put(u, s.p + i++, 1);
  }
  return (Span){u->p ? u->p : "", u->n};
}

static bool call(Span *rest, const Json *tools, JsonBuf *calls, ptrdiff_t off, char *err)
{
  Span fn, names[MAX_PARAMS];
  if (!starts(*rest, CALL_OPEN) || (*rest = past(*rest, strlen(CALL_OPEN)), !attr(rest, &fn)))
    return osmos_fail(err, "a tool call's <function name=\"..\"> malformed (a call with no name)");
  fn = real(fn, off);
  JsonBuf args = {0};
  size_t n = 0;
  bool ok = true;
  json_puts(&args, "{");
  while (ok && starts(*rest, PARAM_OPEN))
  {
    Span key, raw;
    JsonBuf u = {0};
    *rest = past(*rest, strlen(PARAM_OPEN));
    ok = attr(rest, &key) && n < MAX_PARAMS;
    for (size_t i = 0; ok && i < n; i++)
      ok = !(names[i].n == key.n && !memcmp(names[i].p, real(key, off).p, key.n));
    if (ok && starts(*rest, "<![CDATA["))
    {
      *rest = past(*rest, 9);
      const char *e = memmem(rest->p, rest->n, "]]>", 3);
      ok = e && (raw = real((Span){rest->p, (size_t)(e - rest->p)}, off), *rest = past(*rest, raw.n + 3),
                 starts(*rest, "</param>"));
    }
    else if (ok)
    {
      const char *e = memmem(rest->p, rest->n, "</param>", 8);
      ok = e && (raw = unescape(real((Span){rest->p, (size_t)(e - rest->p)}, off), &u), *rest = past(*rest, (size_t)(e - rest->p)),
                 true);
    }
    if (ok)
    {
      *rest = past(*rest, 8);
      key = real(key, off);
      json_puts(&args, n ? ", " : ""), json_dump_string(&args, key.p, key.n), json_puts(&args, ": ");
      chat_arg_value(&args, raw.p, raw.n, chat_arg_schema(tools, fn.p, fn.n, key.p, key.n));
      names[n++] = key;
    }
    free(u.p);
  }
  if (!ok)
    return free(args.p), osmos_fail(err, "a tool call's param malformed, unclosed (a param or a CDATA), or repeated");
  json_puts(&args, "}");
  if (!starts(*rest, "</function>"))
    return free(args.p), osmos_fail(err, "a tool call not closed by </function>");
  *rest = past(*rest, 11);
  json_puts(calls, "{\"type\": \"function\", \"function\": {\"name\": "), json_dump_string(calls, fn.p, fn.n);
  json_puts(calls, ", \"arguments\": "), json_dump_string(calls, args.p ? args.p : "", args.n), json_puts(calls, "}}");
  const bool oom = args.oom;
  free(args.p);
  return !oom || osmos_fail(err, "out of memory");
}

bool mchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  if (!text || !shape)
    return osmos_fail(err, "no completion");
  const ptrdiff_t off = text - shape; /* the parse reads the shape; what it gives is the text's */
  const size_t en = strlen(MCHAT_EOS);
  if (len < en || memcmp(shape + len - en, MCHAT_EOS, en))
    return osmos_fail(err, "%s", "no end of turn (" MCHAT_EOS ")");
  Span body = {shape, len - en}, reasoning = {"", 0};
  if (memmem(body.p, body.n, MCHAT_EOS, en))
    return osmos_fail(err, "a special token in the completion's text");
  for (size_t i = 0; mchat_refused[i]; i++)
    if (memmem(body.p, body.n, mchat_refused[i], strlen(mchat_refused[i])))
      return osmos_fail(err, "a special token in the completion's text");
  if (mode == CHAT_THINKING)
  {
    const char *k = memmem(body.p, body.n, "</think>", 8);
    if (!k)
      return osmos_fail(err, "no </think> in a thinking completion");
    reasoning = (Span){body.p, (size_t)(k - body.p)}, body = past(body, reasoning.n + 8);
  }
  const char *at = memmem(body.p, body.n, "<function", 9);
  Span content = {body.p, at ? (size_t)(at - body.p) : body.n}, rest = past(body, content.n);
  content = real(qchat_trim(content), off), reasoning = real(qchat_trim(reasoning), off);
  JsonBuf calls = {0};
  json_puts(&calls, "[");
  for (size_t k = 0; rest.n; k++)
  {
    json_puts(&calls, k ? ", " : "");
    if (!call(&rest, tools && tools->type == JSON_ARRAY ? tools : NULL, &calls, off, err))
      return free(calls.p), false;
    while (rest.n && *rest.p == '\n')
      rest = past(rest, 1);
    if (rest.n && !starts(rest, "<function"))
      return free(calls.p), osmos_fail(err, "text after the tool calls");
  }
  json_puts(&calls, "]");
  json_puts(out, "{\"role\": \"assistant\", \"content\": "), json_dump_string(out, content.p, content.n);
  json_puts(out, ", \"reasoning_content\": "), json_dump_string(out, reasoning.p, reasoning.n);
  json_puts(out, ", \"tool_calls\": "), json_put(out, calls.p, calls.n), json_puts(out, "}");
  const bool oom = calls.oom || out->oom;
  free(calls.p);
  return !oom || osmos_fail(err, "out of memory");
}

bool mchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return mchat_parse_shaped(text, text, len, mode, tools, out, err);
}
