"""The kernels' own numbers, read off their headers: how many, and where in an array each thing lies.

Python hands the kernels arrays whose layout the headers fix (`enum { SN = 256, ... }`, `#define OVER 1.5f`).  Those numbers are
written once, there; every module that needs one takes it from `of`, so that a header and its caller cannot be changed apart.
`tools/field_concerns.py check` fails where a module types one again.
"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
_made = {}


def of(header):
    """{name: number} of one header: its enums (counted on as C counts) and its #defines of a plain number."""
    if header not in _made:
        text, out = re.sub(r"//.*", "", (HERE / header).read_text()), {}
        for body in re.findall(r"enum\s*\{([^}]*)\}", text):
            v = -1
            for item in filter(None, (s.strip() for s in body.split(","))):
                name, _, val = (s.strip() for s in item.partition("="))
                v = int(eval(val, {"__builtins__": {}}, dict(out))) if val else v + 1
                out[name] = v
        for name, val in re.findall(r"^#define[ \t]+([A-Z][A-Z0-9_]*)[ \t]+(-?[0-9][0-9.]*(?:e-?[0-9]+)?)f?[ \t]*$", text, re.M):
            out.setdefault(name, float(val) if re.search(r"[.e]", val) else int(val))
        _made[header] = out
    return _made[header]


def take(header, *names):
    """The numbers of these names, in order; a name the header has not is an error here and not a wrong array later."""
    h = of(header)
    missing = [n for n in names if n not in h]
    if missing:
        raise KeyError(f"{header} has no {', '.join(missing)}")
    return tuple(h[n] for n in names) if len(names) > 1 else h[names[0]]
