"""tests/fixtures/chat_mc5.jsonl: MiniCPM5's chat template (the release repo's chat_template.jinja, openbmb/
MiniCPM5-15B-A2.5B @7fb38b9 - not the GGUF's embedded copy) as transformers renders it - jinja2's sandbox with
trim_blocks, lstrip_blocks, loopcontrols, its tojson (json.dumps, ensure_ascii False) - over chats chosen to cross the
template's branches: a system message with tools (<tool_def_sep> replaced or not), tools alone, a later system
message, an assistant's reasoning (reasoning_content, or its content's text to the last </think>) and its empty think
block, every turn's thinking kept, tool calls (every argument type, CDATA's three triggers, content before them or
none), tool results merged into one user turn, a non-string result as its JSON, thinking off; the template's refusals
(a call's arguments a JSON string) and osmos's (images, a name or key holding its markup, "]]>" in a CDATA value).
text parts: osmos joins them (the template reads a non-string content as empty) - those cases render the joined text
and say so ("joined"). then completions parsed back (mchat_parse's format: each assistant turn the template renders,
cut at the generation prompt) and out of the format (refused). the C port's test reads it (tests/test_chat_mc5.c).
run: python3 tools/gen_chat_fixtures_mc5.py <chat_template.jinja> > tests/fixtures/chat_mc5.jsonl

a line a case: {"kind": "render", "messages", "tools", "thinking", "out" | "error", "osmos_refuses"?, "joined"?} or
{"kind": "parse", "text", "thinking", "tools", "out" | "error"}."""
import json
import os
import re
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chat_fixtures_common import EOS, RUN, TOOLS, WEATHER, call, schemas, value_of  # noqa: E402

BOS = "<s>"
# the special tokens' text a completion can't hold (the tokenizer's special added tokens; "/think" and "/no_think"
# left out: a path's text, never parsed as their tokens in a completion)
REFUSED = ("<s>", "</s>", "<tool_call>", "</tool_call>", "<|im_sep|>", "<|fim_prefix|>", "<|fim_middle|>",
           "<|fim_suffix|>", "<tool_response>", "</tool_response>", "<|im_start|>", "<unk>", "<|thought_begin|>",
           "<|thought_end|>", "<|tool_call|>", "<|execute_start|>", "<|execute_end|>")


def template(path):
    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    with open(path, encoding="utf-8") as f:
        return env.from_string(f.read())


def render(tpl, messages, tools, thinking, gen=True):
    kw = {"messages": messages, "add_generation_prompt": gen, "bos_token": BOS}
    if not thinking:
        kw["enable_thinking"] = False
    if tools is not None:
        kw["tools"] = tools
    return tpl.render(**kw)


def unescape(s):
    for a, b in (("&lt;", "<"), ("&gt;", ">"), ("&quot;", '"'), ("&apos;", "'"), ("&amp;", "&")):
        s = s.replace(a, b)
    return s


CALL = re.compile(r'<function name="([^"\n<]+)">')
PARAM = re.compile(r'<param name="([^"\n<]+)">')


def parse(text, thinking, tools):
    if not text.endswith(EOS):
        raise ValueError("no end of turn")
    body = text[:-len(EOS)]
    for tok in REFUSED + (EOS,):
        if tok in body:
            raise ValueError("a special token in the text")
    reasoning = ""
    if thinking:
        k = body.find("</think>")
        if k < 0:
            raise ValueError("no </think>")
        reasoning, body = body[:k].strip(), body[k + len("</think>"):]
    k = body.find("<function")
    content = (body if k < 0 else body[:k]).strip()
    rest, calls, sch = ("" if k < 0 else body[k:]), [], schemas(tools)
    while rest:
        m = CALL.match(rest)
        if not m:
            raise ValueError("a call with no name")
        name, rest, args = m.group(1), rest[m.end():], {}
        while True:
            p = PARAM.match(rest)
            if not p:
                break
            key, rest = p.group(1), rest[p.end():]
            if key in args:
                raise ValueError("a repeated parameter")
            if rest.startswith("<![CDATA["):
                end = rest.find("]]>")
                if end < 0:
                    raise ValueError("an unclosed CDATA")
                raw, rest = rest[len("<![CDATA["):end], rest[end + 3:]
                if not rest.startswith("</param>"):
                    raise ValueError("text after a CDATA in a param")
                rest = rest[len("</param>"):]
            else:
                end = rest.find("</param>")
                if end < 0:
                    raise ValueError("an unclosed param")
                raw, rest = unescape(rest[:end]), rest[end + len("</param>"):]
            args[key] = value_of(key, raw, sch.get(name, {}))
        if not rest.startswith("</function>"):
            raise ValueError("an unclosed function")
        rest = rest[len("</function>"):]
        calls.append({"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
        stripped = rest.lstrip("\n")
        if stripped and not stripped.startswith("<function"):
            raise ValueError("text after the calls")
        rest = stripped
    return {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}


U = {"role": "user", "content": "Hello"}
A_CALLS = {"role": "assistant", "content": "", "reasoning_content": "two cities",
           "tool_calls": [call("get_weather", {"city": "Paris", "days": 3}), call("get_weather", {"city": "Tōkyō"})]}
TOOL_TURNS = [{"role": "user", "content": "Weather in Paris and Tōkyō?"}, A_CALLS,
              {"role": "tool", "tool_call_id": "c1", "content": "sun, 21°C"},
              {"role": "tool", "tool_call_id": "c2", "content": "rain"}]
HISTORY = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "reasoning_content": " add \n"},
           {"role": "user", "content": "and 3+3?"}]
SYS = {"role": "system", "content": "You are helpful."}

# (messages, tools, thinking)
RENDER = [
    ([U], None, True),
    ([U], None, False),
    ([SYS, U], None, True),
    ([{"role": "system", "content": "  Be brief.\n"}, U], None, False),
    ([{"role": "system", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "two"}]}, U],
     None, True),
    ([U, {"role": "assistant", "content": "hi"}, {"role": "system", "content": "late"}, U], None, True),
    (HISTORY, None, True),
    (HISTORY, None, False),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "<think>\nr1\n</think>\n\n  final "},
      {"role": "user", "content": "q2"}], None, True),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a</think>b</think> c "}], None, True),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "kept <think> as text"}], None, True),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "\n\nleading newlines", "reasoning_content": "\n\nr\n"}],
     None, True),
    ([{"role": "user", "content": " \x1c padded \xa0 "}], None, True),
    ([{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}], None, True),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], None, True),
    ([{"role": "user", "content": None}], None, True),
    ([U], TOOLS, True),
    ([U], TOOLS, False),
    ([SYS, U], TOOLS, True),
    ([{"role": "system", "content": "Before.<tool_def_sep>After."}, U], TOOLS, True),
    ([SYS, U], [], True),
    ([SYS] + TOOL_TURNS, TOOLS, True),
    (TOOL_TURNS, TOOLS, False),
    (TOOL_TURNS + [{"role": "assistant", "content": "Paris sun, Tōkyō rain.", "reasoning_content": "both in"},
                   {"role": "user", "content": "thanks"}], TOOLS, True),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": " Running it. ", "tool_calls": [
          call("run", {"cmd": "ls -la\n/tmp", "env": {"A": "1", "B": [1, 2.5, None]}, "args": ["x", 2],
                       "dry": True, "rate": 0.25, "note": None}),
          call("run", {"cmd": "echo \"hi\" && a<b"}, wrap=False), call("run", {"cmd": "plain", "rate": 2})]},
      {"role": "tool", "content": "ok"}], TOOLS, True),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [call("run", {})]}],
     TOOLS, False),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": "x", "tool_calls": [call("run", "")]}],
     TOOLS, True),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", "{\"cmd\": \"ls\"}")]}], TOOLS, True),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", {"cmd": "a]]>b\n"})]}], TOOLS, True),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [call("r\"un", {"cmd": "ls"})]}], TOOLS, True),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", {"c<md": "ls"})]}], TOOLS, True),
    ([{"role": "user", "content": "go"}, {"role": "tool", "content": {"rows": [1, 2], "ok": True}}], None, True),
    ([{"role": "user", "content": "go"}, {"role": "tool", "content": None}], None, True),
    ([{"role": "tool", "content": "first"}, U], None, True),
    ([{"role": "user", "content": "Unicode: 日本語 — ü 😀 \"quotes\" \\ back"}], TOOLS, True),
]

PARSE = [
    ("Just text." + EOS, False, None),
    ("let me think\n</think>\n\nThe answer is 4." + EOS, True, None),
    ("no end", False, None),
    ("no think close" + EOS, True, None),
    ("a<|im_start|>b" + EOS, False, None),
    ("a</s>b" + EOS, False, None),
    ("a<tool_call>b" + EOS, False, None),
    ("see src/think.c and /no_think" + EOS, False, None),
    ("</think>empty reasoning" + EOS, True, None),
    ("x</think>\n\n<function name=\"get_weather\"><param name=\"city\">3</param><param name=\"days\">3</param>"
     "</function>" + EOS, True, TOOLS),
    ("<function name=\"run\"><param name=\"cmd\">a &lt; b &amp;&amp; c</param><param name=\"dry\">false</param>"
     "<param name=\"rate\">1.5</param><param name=\"env\">{\"A\": 1}</param></function>" + EOS, False, TOOLS),
    ("<function name=\"run\"><param name=\"cmd\"><![CDATA[x &lt; <y>\n]]></param></function>" + EOS, False, TOOLS),
    ("<function name=\"run\"></function>\n\n<function name=\"get_weather\"><param name=\"city\">Rome</param>"
     "</function>" + EOS, False, TOOLS),
    ("<function name=\"f\"></function>\ntrailing" + EOS, False, None),
    ("<function name=\"\"></function>" + EOS, False, None),
    ("<function name=\"f\"><param name=\"a\">1</param><param name=\"a\">2</param></function>" + EOS, False, None),
    ("<function name=\"f\"><param name=\"a\">1</function>" + EOS, False, None),
    ("<function name=\"f\"><param name=\"a\"><![CDATA[1</param></function>" + EOS, False, None),
    ("<function name=\"f\">" + EOS, False, None),
]


def osmos_refuses(messages):
    """osmos's own refusals: text parts only; a call's name or key free of its markup; no "]]>" in a CDATA value"""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and any(not (isinstance(p, dict) and p.get("type") == "text") for p in c):
            return True
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", tc)
            if any(ch in f.get("name", "") for ch in '\n"<'):
                return True
            args = f.get("arguments")
            if isinstance(args, dict):
                for k, v in args.items():
                    if any(ch in k for ch in '\n"<'):
                        return True
                    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    if "]]>" in s and any(ch in s for ch in "<&\n"):
                        return True
    return False


def joined(messages):
    """osmos's reading of text parts: one string (the template's: empty)"""
    out, any_joined = [], False
    for m in messages:
        c = m.get("content")
        if isinstance(c, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in c):
            m = dict(m, content="".join(p["text"] for p in c))
            any_joined = True
        out.append(m)
    return out, any_joined


def roundtrip(tpl, messages, i, tools):
    """message i (an assistant's), the last: the template's text for it after the generation prompt is the
    completion; parsed, the message the template read"""
    head = render(tpl, messages[:i], tools, True)
    whole = render(tpl, messages[:i + 1], tools, True, gen=False)
    gen = "<|im_start|>assistant\n<think>\n"
    assert head.endswith(gen) and whole.startswith(head[:-len(gen)])
    turn = whole[len(head) - len(gen):]
    assert turn.startswith(gen) and turn.endswith(EOS + "\n"), turn
    text = turn[len(gen):-1]
    return {"kind": "parse", "text": text, "thinking": True, "tools": tools, "out": parse(text, True, tools)}


def main():
    tpl = template(sys.argv[1])
    out = []
    for messages, tools, thinking in RENDER:
        case = {"kind": "render", "messages": messages, "tools": tools, "thinking": thinking}
        refuses = osmos_refuses(messages)
        msgs, was_joined = joined(messages)
        try:
            case["out"] = render(tpl, msgs, tools, thinking)
        except (jinja2.exceptions.TemplateError, TypeError) as e:
            case["error"] = str(e)
        if refuses:
            case["osmos_refuses"] = True
        if was_joined:
            case["joined"] = True
        out.append(case)
        last = len(messages) - 1
        m = messages[last] if messages else {}
        cont = m.get("content")
        if (m.get("role") == "assistant" and "error" not in case and not refuses and
                not (isinstance(cont, str) and ("</think>" in cont or "<think>" in cont)) and
                all(isinstance(c.get("function", c).get("arguments"), dict) for c in m.get("tool_calls") or [])):
            out.append(roundtrip(tpl, msgs, last, tools))
    for text, thinking, tools in PARSE:
        case = {"kind": "parse", "text": text, "thinking": thinking, "tools": tools}
        try:
            case["out"] = parse(text, thinking, tools)
        except ValueError as e:
            case["error"] = str(e)
        out.append(case)
    sys.stdout.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out))


if __name__ == "__main__":
    main()
