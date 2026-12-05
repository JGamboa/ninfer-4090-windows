"""Hugging Face oracle for the Qwen4 chat frontend (manual; needs the stock tokenizer-compat files).

Renders the checkpoint's `tokenizer-compat/chat_template.jinja` with Jinja2 exactly as transformers
does (trim_blocks, lstrip_blocks, `tojson` with ensure_ascii=False, the `generation` tag as a
pass-through) and tokenizes it with the Hugging Face `tokenizers` library on the stock
`tokenizer-compat/tokenizer.json`. Compares the result with the NInfer frontend driver
(`ninfer_qwen3_5_frontend_test --chat-dump`).

    python tests/qwen4_ref/chat_oracle.py make    <resource_dir> <cases.json>
    # run: ninfer_qwen3_5_frontend_test.exe --chat-dump <resource_dir> <cases.json> <ninfer.json>
    python tests/qwen4_ref/chat_oracle.py compare <resource_dir> <cases.json> <ninfer.json>

<resource_dir> holds the stock tokenizer.json, tokenizer_config.json, chat_template.jinja and
generation_config.json (the files of `Qwen/Qwen4-35B-A3B/tokenizer-compat/` plus the top-level
generation_config.json).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

THINK_OPEN = 248068
THINK_CLOSE = 248069
IM_END = 248046


class _Generation(Extension):
    """`{% generation %}` is a pass-through block (transformers tracks it for loss masks)."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(line)

    def _render(self, caller):
        return caller()


def _environment() -> ImmutableSandboxedEnvironment:
    def raise_exception(message):
        raise ValueError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_Generation]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    return env


def render(template, case) -> str:
    kwargs = {}
    if "enable_thinking" in case:
        kwargs["enable_thinking"] = case["enable_thinking"]
    if case.get("reasoning_effort") == "none":
        # The API's `none` effort is an explicit disable: the frontend renders it as
        # enable_thinking=false, which this template turns into "Reasoning effort is set to off".
        kwargs["enable_thinking"] = False
    elif "reasoning_effort" in case:
        kwargs["reasoning_effort"] = case["reasoning_effort"]
    return template.render(
        messages=case["messages"], add_generation_prompt=True, tools=None, **kwargs
    )


def split_generation(prompt_text: str, generated: str) -> tuple[str, str]:
    """Reference reasoning/content split of a generation given the rendered prompt."""
    opened = prompt_text.rfind("<think>")
    in_reasoning = opened != -1 and "</think>" not in prompt_text[opened:]
    if not in_reasoning:
        return "", generated
    head, close, tail = generated.partition("</think>")
    if not close:
        return head, ""
    return head, tail.lstrip()


def make(resource_dir: Path, cases_path: Path) -> list[dict]:
    template = _environment().from_string((resource_dir / "chat_template.jinja").read_text("utf-8"))
    tokenizer = Tokenizer.from_file(str(resource_dir / "tokenizer.json"))
    cases = json.loads(cases_path.read_text("utf-8"))
    reference = []
    for case in cases:
        try:
            text = render(template, case)
        except ValueError as error:
            reference.append({"error": str(error)})
            continue
        item = {
            "text": text,
            "ids": tokenizer.encode(text, add_special_tokens=False).ids,
            "starts_in_reasoning": text.rfind("<think>") != -1
            and "</think>" not in text[text.rfind("<think>") :],
        }
        if "generated" in case:
            item["reasoning"], item["content"] = split_generation(text, case["generated"])
        reference.append(item)
    out = cases_path.with_suffix(".hf.json")
    out.write_text(json.dumps(reference, ensure_ascii=False), "utf-8")
    print(f"wrote {out} ({len(reference)} cases)")
    return reference


def compare(resource_dir: Path, cases_path: Path, ninfer_path: Path) -> int:
    reference = make(resource_dir, cases_path)
    cases = json.loads(cases_path.read_text("utf-8"))
    ninfer = json.loads(ninfer_path.read_text("utf-8"))
    failures = 0
    for index, (case, ref, got) in enumerate(zip(cases, reference, ninfer)):
        name = case.get("name", str(index))
        if "error" in ref or "error" in got:
            ok = "error" in ref and "error" in got
            print(f"{'ok  ' if ok else 'FAIL'} {name}: error hf={ref.get('error')!r} ninfer={got.get('error')!r}")
            failures += not ok
            continue
        problems = []
        if case.get("literal_user_markers"):
            # The Qwen4 encoder tokenizes message text as data: a literal <think> in user
            # content must stay ordinary text, so only the template's own markers are tokens.
            expected = sum(ref["ids"].count(t) for t in (THINK_OPEN, THINK_CLOSE)) - sum(
                case["messages"][i]["content"].count(s)
                for i in range(len(case["messages"]))
                if case["messages"][i]["role"] == "user"
                for s in ("<think>", "</think>")
            )
            seen = sum(got["ids"].count(t) for t in (THINK_OPEN, THINK_CLOSE))
            if seen != expected:
                problems.append(f"marker tokens {seen} != expected {expected}")
        elif got["ids"] != ref["ids"]:
            at = next(
                (i for i, (a, b) in enumerate(zip(got["ids"], ref["ids"])) if a != b),
                min(len(got["ids"]), len(ref["ids"])),
            )
            problems.append(
                f"ids differ at {at} (ninfer {len(got['ids'])} tokens, hf {len(ref['ids'])})"
            )
        if got["starts_in_reasoning"] != ref["starts_in_reasoning"]:
            problems.append("starts_in_reasoning")
        if "generated" in case and "thinking_budget" not in case:
            for key in ("reasoning", "content"):
                if got.get(key) != ref.get(key):
                    problems.append(f"{key}: ninfer {got.get(key)!r} hf {ref.get(key)!r}")
        print(f"{'FAIL' if problems else 'ok  '} {name} {'; '.join(problems)}")
        failures += bool(problems)
    print(f"{failures} failure(s) of {len(cases)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "make" and len(sys.argv) == 4:
        make(Path(sys.argv[2]), Path(sys.argv[3]))
    elif mode == "compare" and len(sys.argv) == 5:
        sys.exit(compare(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
    else:
        sys.exit(__doc__)
