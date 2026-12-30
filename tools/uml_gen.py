"""A class diagram of the 3D field code, read off the source: Mermaid text.

    PYTHONPATH=. python tools/uml_gen.py [most=8]

Of every class in the modules below: its bases, its public methods (the first ``most``, then how many more), and what it has to do with
the other classes, found by the syntax tree alone: `self.x = Other(...)` anywhere in the class is drawn as holding one (*--), any other
use of another class's name inside it as using it (..>).  Nothing is drawn that the source does not say; what the source says in other
ways (a list of them built in a loop, a class handed in by a caller) is not found.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

FIELD = Path(__file__).resolve().parents[1] / "experiments" / "field"
MODULES = ("flow3", "machine3", "design3", "genome3", "evaluate3", "whole3", "surf3", "cross3", "trial3", "observe3", "evolve3")


def classes():
    """{name as drawn: dict(module, node, bases)}; a name two modules use is drawn with its module before it."""
    seen, out = {}, {}
    for m in MODULES:
        for n in ast.parse((FIELD / f"{m}.py").read_text()).body:
            if isinstance(n, ast.ClassDef):
                seen.setdefault(n.name, []).append((m, n))
    for name, where in seen.items():
        for m, n in where:
            out[name if len(where) == 1 else f"{m}_{name}"] = dict(module=m, node=n, plain=name)
    return out


def text(most=8):
    C = classes()
    by_plain = {}
    for k, c in C.items():
        by_plain.setdefault(c["plain"], []).append(k)

    alias = {m: {(n.asname or n.name): n.name for x in ast.walk(ast.parse((FIELD / f"{m}.py").read_text())) if isinstance(x, ast.Import) for n in x.names} for m in MODULES}

    def named(node, module):
        """The drawn name a Name or Attribute stands for, if it is one of the classes (``e3.Run`` is `evaluate3`'s, by the module's own imports)."""
        plain = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        ks = by_plain.get(plain, [])
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in alias[module]:
            of = [k for k in ks if C[k]["module"] == alias[module][node.value.id]]
            return of[0] if of else None
        if len(ks) == 1:
            return ks[0]
        own = [k for k in ks if C[k]["module"] == module]
        return own[0] if own else None

    lines, links = ["classDiagram", "  direction TB"], set()
    for k, c in C.items():
        n, m = c["node"], c["module"]
        methods = [f.name for f in n.body if isinstance(f, ast.FunctionDef) and not f.name.startswith("_")]
        lines.append(f"  class {k} {{")
        lines.append(f"    <<{m}>>")
        lines += [f"    +{f}()" for f in methods[:most]] + ([f"    +{len(methods) - most} more"] if len(methods) > most else [])
        lines.append("  }")
        for b in n.bases:
            base = named(b, m)
            if base and base != k:
                links.add((0, f"  {base} <|-- {k}"))
        held, used = set(), set()
        for x in ast.walk(n):
            if isinstance(x, ast.Assign) and isinstance(x.value, ast.Call) and any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" for t in x.targets):
                o = named(x.value.func, m)
                if o and o != k:
                    held.add(o)
            elif isinstance(x, (ast.Name, ast.Attribute)):
                o = named(x, m)
                if o and o != k:
                    used.add(o)
        bases = {named(b, m) for b in n.bases}
        links |= {(1, f"  {k} *-- {o}") for o in held} | {(2, f"  {k} ..> {o}") for o in used - held - bases}
    return "\n".join(lines + [s for _, s in sorted(links)])


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[1:])
    print(text(int(k.get("most", 8))))
