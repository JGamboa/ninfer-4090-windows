"""Golden token ids for the Muse Glimmer tokenizer, produced by the Hugging Face `tokenizers`
library. The C++ tokenizer must reproduce them exactly (tests/models/qwen3_5/test_muse_tokenizer.cpp).

Usage: python generate_tokenizer_goldens.py <tokenizer.json> <out.json>
Also usable as `--corpus-only <out.json>` to dump the corpus without ids.
"""

import json
import random
import sys

from tokenizers import Tokenizer


def build_corpus():
    c = []
    add = c.append
    # Prose and contractions (case-insensitive suffix handling).
    for text in [
        "", " ", "a", "Hello, world!", "The quick brown fox jumps over the lazy dog.",
        "I'm sure he'll say it's fine; they've done what we'd hoped, haven't they?",
        "DON'T SHOUT, YOU'RE LOUD. WE'LL SEE; HE'D KNOW; I'VE GOT IT; I'M HERE; IT'S ME",
        "Don'T mIx It'S Re'ST 'Re 'Ve 'Ll 'D 'M 'S 'T",
        "rock'n'roll O'Neil l'homme d'accord can't won't y'all '90s 'tis 'twas",
        "it\u2019s curly apostrophe \u2018quoted\u2019 and 'straight' ones",
        "wait'\u017f weird 'ſ long s and 'Ꞩ",
        "'s", "'", "''", "'''s", "x's", "X'S", "'re'", "'ll'd'm's't've",
        "hello  world", "hello   world", " leading", "trailing ", "  both  ",
        "one. Two! Three? Four; five: six, seven",
    ]:
        add(text)
    # Case classes.
    for text in [
        "camelCase PascalCase snake_case SCREAMING_SNAKE_CASE kebab-case",
        "HTTPServer XMLHttpRequest iPhone eBay getHTTPResponseCode parseURLs",
        "ABC DEF abc def AbC dEf ABCdef abcDEF",
        "ÀÉÎÕÜ àéîõü Straße STRASSE ǅ ǈ ǋ ǲ Σίσυφος ΣΊΣΥΦΟΣ",
        "Привет, мир! ПРИВЕТ привет ПрИвЕт",
        "Ελληνικά ΑΒΓΔ αβγδ", "ზოგადი ქართული", "עברית שלום", "مرحبا بالعالم",
        "नमस्ते दुनिया क्षत्रिय", "สวัสดีชาวโลก ภาษาไทย", "ᠮᠣᠩᠭᠣᠯ", "ᚠᚢᚦᚨᚱᚲ",
        "你好，世界！这是一个测试。", "こんにちは世界。カタカナとひらがなと漢字", "안녕하세요 세계 한국어",
        "ʰʲʷ modifier letters ꙮ ʼn ŉ", "e\u0301 a\u0308 n\u0303 combining", "\u0301\u0302abc",
        "a\u0301B\u0301 \u0301", "ａｂｃ ＡＢＣ ０１２ fullwidth", "ǆ ǅ Ǆ", "ᾈ ᾳ",
        "\U0001d400\U0001d41a \U0001d7ce math bold", "𠀀𠀁 supplementary CJK", "𐐀𐐨 deseret",
        "mixedΩmega русскийEnglish 中文English日本語", "ªº ĸ ŉ ƛ ǀ ǁ", "ⅰⅱⅲ ⅠⅡⅢ Ⅻ ↀ",
    ]:
        add(text)
    # Digits.
    for text in [
        "1234567890", "0", "00", "000", "0000", "3.14159265358979", "1,000,000.00",
        "2026-12-19T22:13:00Z", "x=1;y=22;z=333;w=4444", "१२३४ ٣٤٥ ๑๒๓ 一二三",
        "①②③ ⑩ ² ³ ¹ ¼ ½ ¾ x² y³", "Ⅻ ⅷ ↂ", "version 1.2.3-rc4", "0x7fffffff 0b1010 1e-9",
        "a1b22c333d4444", "$1234.56 €99 £100 ¥5000", "123 456\n789", "1\n2\n3\n",
    ]:
        add(text)
    # Whitespace.
    for text in [
        "a b", "a  b", "a   b", "a    b", "a\tb", "a\t\tb", "a \tb", "a\nb", "a\n\nb", "a\n\n\nb",
        "a\r\nb", "a\r\n\r\nb", "a\rb", "a \nb", "a\n b", "a \n \n b", "a\n\n  b", "a  \n  b",
        "\n", "\n\n", "\r\n", " \n", "\n ", "  \n", "\t", "\t\t\t", "   ", "          ",
        "a\u00a0b", "a\u00a0\u00a0b", "a\u2003b", "a\u3000b", "a\u3000\u3000b", "a\u0085b",
        "a\u0085\u0085b", "a\u2028b", "a\u2029b", "a\u200bb", "a\u200b b", "a\ufeffb",
        "a\fb", "a\vb", "a\f\vb", "a\u001cb", "a\u001fb", "\u0085", "\u0085 ", " \u0085",
        "a \u00a0 b", "\u00a0hello", "hello\u00a0", "\u1680x", "x\u202fy", "x\u205fy",
        "x \n\u0085\u2028 y", "trailing spaces   \n", "    indented\n        more\n",
        "text\n\n\n\n\n\nmore\n", " \t \n \t \n", "a\n\n\n   ", "a   \n\n\n\t",
    ]:
        add(text)
    # Punctuation and symbols.
    for text in [
        "!!!", "...", "?!", "a/b/c", "//", "/*", "*/", "-->", "->", "=>", "::", "&&", "||",
        "a/\nb", "a/\n\nb", "a!\n\nb", "a!/\n/b", "a...\n", "'''", '"""', "```python\n", "---\n",
        "####", "# Heading\n\n## Sub\n", "- item\n- item\n", "> quote\n", "| a | b |\n|---|---|\n",
        "[link](http://example.com/a/b?c=d&e=f#g)", "https://example.com/path/to/file.tar.gz",
        "foo@bar.com", "<div class=\"x\">y</div>", "<?xml version=\"1.0\"?>", "{\"a\": [1, 2, {\"b\": null}]}",
        "!\u0301", "!\u0301a", "a!\u0301", "\u00ab guillemets \u00bb \u2014 em dash \u2026 ellipsis",
        "\u2600\u2601 \u2764\ufe0f \u2b50 ", "\U0001f600\U0001f601 emoji \U0001f468\u200d\U0001f469\u200d\U0001f467",
        "\U0001f1fa\U0001f1f8 flags \U0001f3f3\ufe0f\u200d\U0001f308", "\u00a9 \u00ae \u2122 \u00b0 \u00b1",
        " !", "  !", " !!!", " /", "  //", "\t!", "a !\n", "a  !\n", " \u0301", "\u0301 ",
        "x\u00a0!", "\u3002\u3001\uff01", "\u300c\u300d\u3010\u3011", "~`@#$%^&*()_+-={}[]|\\:;\"'<>,.?/",
    ]:
        add(text)
    # Code.
    add("#include <iostream>\n\nint main(int argc, char** argv) {\n    std::cout << \"Hello, \" << argv[0] << '\\n';\n    for (size_t i = 0; i < 10; ++i) { if (i % 2 == 0) continue; }\n    return 0;\n}\n")
    add("def fib(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n\n\nif __name__ == '__main__':\n    print([fib(i) for i in range(20)])\n")
    add("fn main() {\n    let v: Vec<u32> = (1..=10).map(|x| x * x).collect();\n    println!(\"{:?}\", v);\n}\n")
    add("SELECT u.id, COUNT(*) AS n FROM users u JOIN orders o ON o.user_id = u.id WHERE o.total > 100.50 GROUP BY u.id HAVING n >= 3 ORDER BY n DESC LIMIT 10;")
    add("#!/bin/bash\nset -euo pipefail\nfor f in *.txt; do\n  echo \"Processing $f\" >> /var/log/run.log\ndone\n")
    add("\\begin{equation}\n  \\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2}\n\\end{equation}")
    add("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*")
    add(json.dumps({"name": "get_weather", "arguments": {"city": "Z\u00fcrich", "units": "celsius", "days": [1, 2, 3]}}, ensure_ascii=False, indent=2))
    add("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,4 @@\n import os\n+import sys\n \n def f():\n-    pass\n+    return 1\n")
    add("\tif (x) {\n\t\treturn;\n\t}\n\n\n    /* comment */\n")
    add("<table>\n  <tr><td>1</td><td>2</td></tr>\n</table>\n")
    add("key: value\nlist:\n  - a\n  - b\nnested:\n  k: [1, 2, 3]\n")
    # Special tokens and control text.
    for text in [
        "<|begin_of_text|>", "<|start|>user<|message|>Hello<|eot|>", "<|start|>assistant to=self<|message|>x<|eom|>",
        "<|end_of_text|>", "<|finetune_right_pad|>", "<|patch|><|video|><|image_start|><|image_end|>",
        "<|vid_start|><|vid_end|><|vid_frame_separator|><|image|>",
        "<|reserved_special_token_0|><|reserved_special_token_2047|>", "<|reserved_special_token_2048|>",
        "<|start|", "|start|>", "< |start|>", "<|Start|>", "<|start|>\n", "x<|start|>y", "<|eot|><|eot|>",
        "a<|eom|> b", "<|message|>", "<|start|>system<|message|>You are helpful.<|eot|><|start|>user<|message|>Hi<|eot|><|start|>assistant",
        "<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"x\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
        "<tool_output name=\"f\">\nresult\n</tool_output>", "<image> <video> <|patch|> text",
    ]:
        add(text)
    # Long, repetitive and boundary stress.
    add("ab" * 500)
    add("a" * 1000)
    add(" " * 300)
    add("\n" * 100)
    add("word " * 400)
    add("The quick brown fox. " * 120)
    add("0123456789" * 80)
    add("x = [" + ", ".join(str(i * 37 % 1000) for i in range(300)) + "]")
    add(("def f(x):\n    return x + 1\n\n" * 60))
    add("Ünïcödé ✓ — “quotes” … naïve façade coöperate " * 40)
    # Seeded random strings over many scripts.
    rng = random.Random(20261219)
    ranges = [(0x20, 0x7e), (0xa1, 0x24f), (0x370, 0x3ff), (0x400, 0x4ff), (0x590, 0x6ff), (0x900, 0xdff),
              (0xe00, 0xe7f), (0x2000, 0x206f), (0x2190, 0x23ff), (0x3040, 0x30ff), (0x4e00, 0x4fff),
              (0xac00, 0xad00), (0x1f300, 0x1f64f), (0x20000, 0x2002f), (0x300, 0x36f)]
    for i in range(36):
        length = rng.randint(1, 160)
        chars = []
        for _ in range(length):
            if rng.random() < 0.18:
                chars.append(rng.choice([" ", "\n", "\t", "  ", "\r\n", "'", "/", "!", "1", "0"]))
            else:
                lo, hi = rng.choice(ranges)
                chars.append(chr(rng.randint(lo, hi)))
        add("".join(chars))
    for i in range(12):
        data = bytes(rng.randrange(256) for _ in range(rng.randint(1, 80)))
        add(data.decode("utf-8", errors="replace"))
    # De-duplicate while keeping order; drop strings that cannot be valid UTF-8 JSON (lone surrogates).
    seen, out = set(), []
    for text in c:
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            continue
        if text not in seen:
            seen.add(text)
            out.append(text)
    return out


def main():
    if sys.argv[1] == "--corpus-only":
        json.dump(build_corpus(), open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
        return
    tokenizer = Tokenizer.from_file(sys.argv[1])
    cases = []
    for i, text in enumerate(build_corpus()):
        case = {"text": text, "ids": tokenizer.encode(text, add_special_tokens=False).ids}
        if i % 9 == 0:
            case["ids_post_processed"] = tokenizer.encode(text, add_special_tokens=True).ids
        cases.append(case)
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        json.dump({"tokenizer": "Muse-Glimmer-1.5-30B", "cases": cases}, out, ensure_ascii=False,
                  separators=(",", ":"))
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
