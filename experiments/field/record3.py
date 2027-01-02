"""What goes with a number so that it can be read again later: which code wrote it (`made`), how it was read and under which switches
(`read_as`, `switches`), and what it spent (`spent`).  The one place such a record is made (`tools/field_concerns.py check`).
"""
from __future__ import annotations

import os
from pathlib import Path

# How sheets that come near a mirror are kept off it (`flow3.h`, contact), stamped on every reading (`read.contact`).  Since 2026-12-28 a sheet
# that stands for its image is met as that image is, by the law two sheets are kept apart by: until then a mirror pushed by a law of its own, and
# a machine built as a half read otherwise than the same one built whole (12 cells: the butterfly's lift by 5 to 13 %, its drives' power by 54 to
# 65 %, the hawkmoth's by 15 %; RESULT_WHOLE3.md).  Typed: a name.  A row without it is not ranked with ones that have it (`evolve3.stale`).
CONTACT = "a mirror pushes as its image"
_made_once = None


def switches(b=None):
    """What was set from outside when a number was read: every environment variable the field code goes by that is set (those named DYTISCIDAE_..
    and SURF3_..), and the compile-time names the kernel was built with (``b``: the backend; None where none is at hand).  Found here and
    nowhere else, so that a switch that is added is in every result's record without anyone remembering it."""
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("DYTISCIDAE_", "SURF3_"))}
    return dict(env=env, defines=None if b is None else sorted(getattr(b, "defines", ())))


def read_as(cells, tip=None, b=None, **own):
    """How a number was read, to go with it (CLAUDE.md, measurement rule 10): the grid, the step, the rule of contact, the switches, and what
    the reading has of its own.  The one place such a record is made (`tools/field_concerns.py check`)."""
    out = dict(cells=float(cells), contact=CONTACT, switches=switches(b))
    if tip is not None:
        out["tip"] = float(tip)
    out.update(own)
    return out


def made():
    """What code wrote a number, to go with it (CLAUDE.md, measurement rule 10): the commit, whether the tree had changes not in it, and a
    hash of this folder's sources as they stood (which tells two uncommitted states apart).  Found once for a process."""
    global _made_once
    if _made_once is None:
        import hashlib
        import subprocess
        here = Path(__file__).resolve().parent

        def git(*a):
            try:
                return subprocess.run(["git", *a], cwd=here, capture_output=True, text=True, timeout=20).stdout.strip()
            except Exception:
                return ""
        h = hashlib.sha256()
        for f in sorted([*here.glob("*.py"), *here.glob("*.h")]):
            h.update(f.name.encode() + b"\0" + f.read_bytes())
        told = here / "COMMIT"                                        # on a rented machine the sources come without their repository: the upload writes the commit beside them
        _made_once = dict(commit=git("rev-parse", "HEAD") or (told.read_text().strip() if told.exists() else None), changed=bool(git("status", "--porcelain", "--", ".")), sources=h.hexdigest()[:16])
    return dict(_made_once)


def spent(r):
    """The power of a reading: what each drive puts in; none takes back what it has spent."""
    return r["muscle"]
