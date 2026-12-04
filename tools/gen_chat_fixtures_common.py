"""Shared ChatML/XML fixture generator helpers for tools/gen_chat_fixtures_{qwen,lfm3}.py."""
import json
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

EOS = "<|im_end|>"


class _GenerationExt(jinja2.ext.Extension):
    """HF transformers' {% generation %}...{% endgeneration %} no-op tag for assistant-mask spans."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def make_template(path, gguf_py, extra_extensions=()):
    sys.path.insert(0, gguf_py)
    from gguf import GGUFReader
    src = GGUFReader(path).fields["tokenizer.chat_template"].contents()

    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True,
        extensions=[jinja2.ext.loopcontrols, _GenerationExt, *extra_extensions],
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env.from_string(src)


def no_constant(s):
    raise ValueError(s)


def value_of(name, raw, schema):
    """the template writes a string raw and anything else as its JSON: the text read as JSON when that is a value
    other than a string, of a type the parameter's schema allows (its "type", or an anyOf / oneOf's: pydantic's
    Optional[T]) - else the text itself. no tool, parameter or type: a string, as vLLM's qwen3coder parser reads it"""
    s = schema.get(name) if isinstance(schema.get(name), dict) else {}
    alts = [a for k in ("anyOf", "oneOf") if isinstance(s.get(k), list) for a in s[k] if isinstance(a, dict)]
    allowed = set()
    for t in [s.get("type")] + [a.get("type") for a in alts]:
        allowed.update(x for x in (t if isinstance(t, list) else [t]) if isinstance(x, str))
    allowed = allowed or {"string"}
    try:
        v = json.loads(raw, parse_constant=no_constant)
    except ValueError:
        return raw
    kind = ("boolean" if isinstance(v, bool) else "null" if v is None else "integer" if isinstance(v, int)
            else "number" if isinstance(v, float) else "object" if isinstance(v, dict)
            else "array" if isinstance(v, list) else "string")
    ok = kind != "string" and (kind in allowed or (kind == "integer" and "number" in allowed))
    return v if ok else raw


def schemas(tools):
    out = {}
    for t in tools or []:
        f = t.get("function", t)
        out[f["name"]] = f.get("parameters", {}).get("properties", {})
    return out


def take(rest, lit):
    rest = rest.lstrip(" \t\r\n")
    if not rest.startswith(lit):
        raise ValueError("expected " + lit)
    return rest[len(lit):]


def upto(rest, stop):
    k = rest.find(stop)
    if k < 0:
        raise ValueError("no " + stop)
    return rest[:k], rest[k + len(stop):]


def parse_chatml(text, thinking, tools, extra_forbidden=()):
    if not text.endswith(EOS):
        raise ValueError("no end of turn")
    body = text[:-len(EOS)]
    for tok in ("<|im_start|>", EOS, "<|endoftext|>", *extra_forbidden):
        if tok in body:
            raise ValueError("a special token in the text")
    reasoning = ""
    if thinking:
        reasoning, body = upto(body, "</think>")
        reasoning = reasoning.strip()
    k = body.find("<tool_call>")
    content = (body if k < 0 else body[:k]).strip()
    rest, calls, sch = ("" if k < 0 else body[k:]), [], schemas(tools)
    while rest.strip(" \t\r\n"):
        rest = take(rest, "<tool_call>")
        rest = take(rest, "<function=")
        name, rest = upto(rest, ">")
        if not name or "\n" in name or "<" in name:
            raise ValueError("a function's name")
        args = {}
        while True:
            r2 = rest.lstrip(" \t\r\n")
            if not r2.startswith("<parameter="):
                break
            pname, r2 = upto(r2[len("<parameter="):], ">")
            raw, rest = upto(r2, "</parameter>")
            if not pname or "\n" in pname or pname in args:
                raise ValueError("a parameter's name")
            raw = raw[1:] if raw.startswith("\n") else raw
            raw = raw[:-1] if raw.endswith("\n") else raw
            args[pname] = value_of(pname, raw, sch.get(name, {}))
        rest = take(rest, "</function>")
        rest = take(rest, "</tool_call>")
        calls.append({"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    return {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}


WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
                                            "parameters": {"type": "object", "properties": {
                                                "city": {"type": "string", "description": "the city"},
                                                "days": {"type": "integer", "minimum": 1, "maximum": 7}},
                                                "required": ["city"]}}}
RUN = {"type": "function", "function": {"name": "run", "description": "Run a command — carefully.",
                                        "parameters": {"type": "object", "properties": {
                                            "cmd": {"type": "string"}, "env": {"type": "object"},
                                            "args": {"type": "array"}, "dry": {"type": "boolean"},
                                            "rate": {"type": "number"}, "note": {"type": ["string", "null"]}}}}}
TOOLS = [WEATHER, RUN]


def call(name, args, wrap=True):
    f = {"name": name, "arguments": args}
    return {"id": "c_" + name, "type": "function", "function": f} if wrap else f
