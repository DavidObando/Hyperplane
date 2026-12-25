#!/usr/bin/env python3
"""Color G# samples in GitHub-only Markdown with ```ansi fences.

GitHub's Linguist has no G# grammar. This applies the palette documented in the
gsharp README, so both repositories render G# the same way.

    python3 scripts/highlight_gsharp.py            # rewrite README.md
    python3 scripts/highlight_gsharp.py --check    # exit 1 if it is out of date
    python3 scripts/highlight_gsharp.py --plain    # print the samples without escapes

To edit a sample, change its fence to ```gsharp, write plain code and rerun.
Do not use it on the README files under src/: NuGet packs them, and nuget.org
does not render ANSI fences.
"""

import argparse
import pathlib
import re
import sys

ESC = "\x1b"
KEYWORD, TYPE, STRING, NUMBER, COMMENT = "35", "36", "91", "32", "34"

KEYWORDS = set(
    """as async await base break case catch chan class const continue data default defer
    delegate do else enum event fallthrough false finally for func go guard if import in
    init inline interface internal is let lock map nil open operator out override package
    private prop protected public readonly ref rethrow return scope sealed select sequence
    shared slice struct suspend switch throw true try using var when while with yield""".split()
)
PRIMITIVES = set(
    """bool bytestring char decimal float32 float64 int8 int16 int32 int64 nint nuint object
    string uint8 uint16 uint32 uint64 void""".split()
)

FENCE = re.compile(r"^```(gsharp|ansi)\n(.*?)^```$", re.S | re.M)
ESCAPE = re.compile(ESC + r"\[\d+m")
TOKEN = re.compile(
    r"""(?P<comment>//[^\n]*|/\*.*?\*/)
      | (?P<raw>`[^`]*`)
      | (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
      | (?P<number>(?<![\w.])\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?[A-Za-z]*)
      | (?P<path>(?:import|package)[ ][^\n]*)
      | (?P<word>[A-Za-z_]\w*)""",
    re.S | re.X,
)
MEMBER = re.compile(r"[ ]+(?:[A-Z\[]|(?:" + "|".join(PRIMITIVES) + r")\b)|\s*=(?!=)")
INTERPOLATION = re.compile(r"(?<!\$)(\$\{)([^}]*)(\})|(?<!\$)(\$)([A-Za-z_]\w*)")


def color(code, text):
    return f"{ESC}[{code}m{text}{ESC}[0m" if text else ""


def interpolate(text):
    """Leave interpolated code uncolored inside a string, as gsharp's README does."""
    parts, start = [], 0
    for match in INTERPOLATION.finditer(text):
        open_, code, close, sigil, name = match.groups()
        parts += [color(STRING, text[start : match.start()] + (open_ or sigil)), code or name or ""]
        start = match.end() - len(close or "")
    return "".join(parts) + color(STRING, text[start:])


def highlight(source):
    def paint(match):
        kind, text = match.lastgroup, match.group()
        if kind == "comment":
            return color(COMMENT, text)
        if kind == "raw":
            return "\n".join(color(STRING, line) for line in text.split("\n"))
        if kind == "string":
            return interpolate(text)
        if kind == "number":
            return color(NUMBER, text)
        if kind == "path":
            keyword, rest = text.split(" ", 1)
            return f"{color(KEYWORD, keyword)} {rest}"
        if source[: match.start()].endswith("."):
            return text
        if text in KEYWORDS:
            return color(KEYWORD, text)
        # `X int32` and `X = 3` name a member; types never precede either.
        member = MEMBER.match(source, match.end())
        named = text[0].isupper() and not member
        return color(TYPE, text) if text in PRIMITIVES or named else text

    return TOKEN.sub(paint, source)


def main():
    root = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="*", type=pathlib.Path, default=[root / "README.md"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--plain", action="store_true")
    args = parser.parse_args()

    stale = False
    for path in args.files:
        before = path.read_text(encoding="utf-8")
        if args.plain:
            print("\n".join(ESCAPE.sub("", m[2]) for m in FENCE.finditer(before)), end="")
            continue
        after = FENCE.sub(lambda m: f"```ansi\n{highlight(ESCAPE.sub('', m[2]))}```", before)
        if after != before:
            stale = True
            if args.check:
                print(f"{path}: run scripts/highlight_gsharp.py", file=sys.stderr)
            else:
                path.write_text(after, encoding="utf-8")
    return int(args.check and stale)


if __name__ == "__main__":
    sys.exit(main())
