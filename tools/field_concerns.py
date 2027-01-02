"""Where the 3D field code keeps one thing in more than one place: counted off the source.

    PYTHONPATH=. python tools/field_concerns.py            # the table
    PYTHONPATH=. python tools/field_concerns.py check      # exit 1 where a thing stands in a second place again, or a note names what is not there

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
MODULES = sorted(p.stem for p in FIELD.glob("*3.py")) + ["starts3d", "swum_starts"]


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
    """A body's numbers reached by a bare number and not by the header's name for it (`flow3.h`: B_AT, B_VEL, ...): [(file, line)] in the
    kernels that take a body (their code, not their comments; an array of another kind that is also called B is told by its second
    bracket) and in the field modules' `bodies[.., n]`.  A body's numbers reached through another name (a copy called `bod`) are not found."""
    out = []
    for f in ("flow3.h", "cross3.h"):
        for i, line in enumerate((FIELD / f).read_text().splitlines(), 1):
            if re.search(r"\bB\[\d+\](?!\[)", line.partition("//")[0]) and not re.search(r"\b(?:int|float)\s+(?:[A-Za-z_]\w*(?:\[[^\]]*\])*\s*,\s*)*B\[\d+\]", line):      # (but not where an array called B is declared)
                out.append((f, i))
    for m in MODULES:
        if m != "surf3":                                            # (its tank's bodies are another array, with a layout of its own)
            for i, line in enumerate((FIELD / f"{m}.py").read_text().splitlines(), 1):
                if re.search(r"bodies\[[^\]]*,\s*\d+\]", line.partition("#")[0]):
                    out.append((f"{m}.py", i))
    return out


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
    """Where a record of how a result was read is put together by hand: every `read=dict(...)` and `["read"] = dict(...)` in the field
    modules, as (module, line).  They are to be made by `record3.read_as`, which alone knows every switch; adding to a record that is
    there (`dict(q["read"], ...)`) is not making one."""
    out = []
    for m in MODULES:
        for i, line in enumerate((FIELD / f"{m}.py").read_text().splitlines(), 1):
            if re.search(r"\bread=dict\(|\[\"read\"\]\s*=\s*dict\((?!q)", line):
                out.append((m, i))
    return out


def strokes():
    """A stroke's numbers written anywhere but in a start's own entry (`starts3d`, ``drive``): [(file, line)] of every `dict(flap=<a number>, ...)` in the
    field modules and tools outside it, and of any start's entry that still has a ``stroke`` beside its ``drive``.  A stroke built in a
    loop or read from a file is not found."""
    out = []
    for p in sorted(FIELD.glob("*.py")) + sorted((ROOT / "tools").glob("field_*.py")):
        if p.name == "starts3d.py":
            continue
        for n in ast.walk(ast.parse(p.read_text())):
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dict" and any(k.arg == "flap" and isinstance(k.value, ast.Constant) for k in n.keywords):
                out.append((p.name, n.lineno))
    sys.path.insert(0, str(FIELD))
    import design3 as d3
    import starts3d as S
    out += [("starts3d.py", n) for n, d in S.STARTS.items() if "stroke" in d or d3.HOW[n] is not d["drive"]]
    return out


def through():
    """A name of one field module reached through another that only took it in (`t3.worth`, where `worth` is `worth3`'s and trial3 has it by
    `from worth3 import`): [(file, line, what, whose)].  One way to a thing: two ways are one to forget when it moves."""
    own, took = {}, {}
    for p in (FIELD / f"{m}.py" for m in MODULES):
        tree = ast.parse(p.read_text())
        own[p.stem] = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} | {x.id for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) for t in (n.targets if isinstance(n, ast.Assign) else [n.target]) for x in ast.walk(t) if isinstance(x, ast.Name)}
        took[p.stem] = {a.asname or a.name: n.module for n in tree.body if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
    out = []
    for p in sorted(FIELD.glob("*.py")) + sorted((ROOT / "tests").glob("test_*.py")) + sorted((ROOT / "tools").glob("*.py")):
        tree = ast.parse(p.read_text())
        alias = {(a.asname or a.name): a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names if a.name in own}
        for n in ast.walk(tree):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and alias.get(n.value.id) in took:
                m = alias[n.value.id]
                if n.attr in took[m] and n.attr not in own[m] and took[m][n.attr] in own:
                    out.append((p.name, n.lineno, f"{n.value.id}.{n.attr}", took[m][n.attr]))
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
    sl = slots()
    print(f"a body's numbers reached by a bare number (they are to go by the header's names): {len(sl)}")
    for f, i in sl:
        bad += 1
        print(f"  {f}:{i}")
    s = switches()
    print(f"switches from outside: {len(s)} ({sum(k.startswith('DYTISCIDAE') for k in s)} environment variables, the rest compile-time)")
    for k, v in s.items():
        print(f"  {k}: {', '.join(v)}")
    st = stamps()
    print(f"records of how a result was read that are put together by hand (they are to come from `record3.read_as`): {len(st)}")
    for m, i in st:
        bad += 1
        print(f"  {m}.py:{i}")
    k = strokes()
    print(f"a stroke's numbers written outside a start's own entry: {len(k)}")
    for f, i in k:
        bad += 1
        print(f"  {f}:{i}")
    th = through()
    print(f"a module's name reached through another module that only took it in: {len(th)}")
    for f, i, what, whose in th:
        bad += 1
        print(f"  {f}:{i} {what} is {whose}'s")
    nm, seen = named()
    print(f"names written as `module.name` that the module does not have: {len(nm)} of {seen} looked at")
    for f, i, what in nm[:60]:
        bad += 1
        print(f"  {f}:{i} {what}")
    return 1 if check and bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:2] == ["check"]))
