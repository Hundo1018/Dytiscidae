"""Where the 3D field code keeps one thing in more than one place: counted off the source.

    PYTHONPATH=. python tools/field_concerns.py            # the table
    PYTHONPATH=. python tools/field_concerns.py check      # exit 1 where two places that must agree do not

A thing kept in two places can be changed in one of them.  Each count below is of such places, found by the syntax tree or by a
pattern that is printed with it; none is judged by eye.  What a pattern cannot find is said beside it.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "experiments" / "field"
KERNELS = ("flow3.h", "cross3.h", "surf3.h")
MODULES = sorted(p.stem for p in FIELD.glob("*3.py")) + ["starts3d"]


def header_numbers():
    """Every name the kernels give a number (`layout3.of`)."""
    sys.path.insert(0, str(FIELD))
    import layout3
    out = {}
    for h in KERNELS:
        for k, v in layout3.of(h).items():
            out.setdefault(k, v)
    return out


def python_numbers():
    """{(module, name): value} of the module-level numbers of the field modules, tuples of names taken apart."""
    out = {}
    for m in MODULES:
        for n in ast.parse((FIELD / f"{m}.py").read_text()).body:
            if not isinstance(n, ast.Assign):
                continue
            for t in n.targets:
                names = [t] if isinstance(t, ast.Name) else list(t.elts) if isinstance(t, ast.Tuple) else []
                vals = [n.value] if isinstance(t, ast.Name) else list(getattr(n.value, "elts", []))
                for a, b in zip(names, vals):
                    if isinstance(a, ast.Name) and isinstance(b, ast.Constant) and isinstance(b.value, (int, float)) and not isinstance(b.value, bool):
                        out[m, a.id] = b.value
    return out


def twice():
    """Numbers typed on both sides, Python and C, under one name: [(module, name, python's, the kernel's)]."""
    h = header_numbers()
    return [(m, k, v, h[k]) for (m, k), v in sorted(python_numbers().items()) if k in h]


def slots():
    """The body's state as the kernels and Python reach it by a bare number: (distinct, uses in C, uses in Python)."""
    c = [x for f in KERNELS for x in re.findall(r"\bB\[(\d+)\]", (FIELD / f).read_text())]
    p = [x for m in MODULES for x in re.findall(r"bodies\[[^\]]*,\s*(\d+)\]", (FIELD / f"{m}.py").read_text())]
    return len(set(c) | set(p)), len(c), len(p)


def switches():
    """{name: [files]} of what turns a part of the code on or off from outside: environment variables and compile-time names."""
    out = {}
    for p in sorted(FIELD.glob("*3.py")) + sorted(FIELD.glob("*3.h")):
        text = p.read_text()
        for k in re.findall(r"DYTISCIDAE_[A-Z0-9_]+", text) + re.findall(r"#if(?:n?def)?\s+([A-Z][A-Z0-9_]+)", text):
            if k not in ("__CUDACC__",) and not k.endswith("_H"):
                out.setdefault(k, set()).add(p.name)
    return {k: sorted(v) for k, v in sorted(out.items())}


def stamps():
    """Where a result is told how it was read: every `read=dict(...)` and `["read"] = ...` in the field modules, as (module, line)."""
    out = []
    for m in MODULES:
        for i, line in enumerate((FIELD / f"{m}.py").read_text().splitlines(), 1):
            if re.search(r"\bread=dict\(|\[\"read\"\]\s*=", line):
                out.append((m, i))
    return out


def strokes():
    """A start's stroke as its table has it (`starts3d.STARTS`) against what the solver is told (`design3.HOW`): per start, the
    numbers both hold, as (key of the table, the table's, key of the solver, the solver's).  A flap or a feather that only one of
    the two holds is not listed."""
    sys.path.insert(0, str(FIELD))
    import design3 as d3
    import starts3d as S
    pair, out = dict(amplitude="flap", twist="feather", mid="mid", turn="turn"), {}
    for n, d in S.STARTS.items():
        how, rows = d3.HOW[n], []
        base = {k: v for k, v in d["stroke"].items() if not isinstance(v, dict)}
        for medium, t in (("air", dict(base, **d["stroke"].get("flight", {}))), ("water", dict(base, **d["stroke"].get("water", {})))):
            if medium == "water" and "tail" in d["stroke"].get("water", {}):
                continue                                              # it swims by its tail, which the table gives under another name
            told = [q for q in how["strokes"][medium] if q.get("flap")]
            for a, b in pair.items():
                if a in t and isinstance(t[a], (int, float)):
                    have = how.get(b) if b == "turn" else (told[0].get(b, 0) if told else None)
                    rows.append((medium, a, t[a], b, have))
        out[n] = rows
    return out


def named():
    """`module.name` written between backticks in the field code's comments and notes, where no such name is in that module: [(file, line, what)].
    A name given without its module, and a claim in plain words, are not found."""
    have = {}
    for m in MODULES:
        tree = ast.parse((FIELD / f"{m}.py").read_text())
        s = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                s.add(n.name)
            elif isinstance(n, ast.Assign):
                for t in n.targets:
                    s |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)} | {x.attr for x in ast.walk(t) if isinstance(x, ast.Attribute)}
            elif isinstance(n, ast.arg):
                s.add(n.arg)
        have[m] = s
    out, seen = [], 0
    for p in sorted(FIELD.glob("*3.py")) + sorted(FIELD.glob("*3.h")) + sorted(FIELD.glob("*.md")) + [ROOT / "CLAUDE.md", ROOT / "AGENTS.md"]:
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m, k in re.findall(r"`([a-z_0-9]+3d?)\.([A-Za-z_][A-Za-z_0-9]*)", line):
                seen += m in have
                if m in have and k not in have[m] and k not in ("py", "h", "md", "json"):
                    out.append((p.name, i, f"{m}.{k}"))
    return out, seen


def main(check=False):
    bad = 0
    t = twice()
    print(f"numbers a module types under a name the kernels' headers give a number (they are to come from `layout3`): {len(t)}")
    for m, k, a, b in t:
        bad += 1
        print(f"  {m}.{k} = {a}, the kernels have {k} = {b}")
    d, c, p = slots()
    print(f"the body's state reached by a bare number: {d} numbers, {c} times in the kernels, {p} times in Python")
    s = switches()
    print(f"switches from outside: {len(s)} ({sum(k.startswith('DYTISCIDAE') for k in s)} environment variables, the rest compile-time)")
    for k, v in s.items():
        print(f"  {k}: {', '.join(v)}")
    st = stamps()
    print(f"places that write how a result was read: {len(st)} in {len({m for m, _ in st})} modules")
    k = strokes()
    rows = [(n, r) for n, rs in k.items() for r in rs]
    off = [(n, r) for n, r in rows if r[4] is not None and float(r[2]) != float(r[4])]
    print(f"a start's stroke, the table's numbers the solver's table repeats: {len(rows)}; of them the two differ in {len(off)}")
    for n, (medium, a, x, b, y) in off:
        print(f"  {n} {medium}: {a} {x} in starts3d, {b} {y} in design3")
    nm, seen = named()
    print(f"names written as `module.name` that the module does not have: {len(nm)} of {seen} looked at")
    for f, i, what in nm[:60]:
        print(f"  {f}:{i} {what}")
    return 1 if check and bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:2] == ["check"]))
