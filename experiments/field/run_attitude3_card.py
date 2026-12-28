"""The attitude reading of every start's best design on a card, in one go and under a cap (PREREG_ATTITUDE3.md, bars A5 to A8).

    python run_attitude3_card.py OUT SEARCH REFERENCE.json [cells=48] [beats=12] [lanes=3] [cap=480] [price=0.000964]

  same   the design of REFERENCE.json (the processor's `attitude3.py` output for one design) again at its cells and beats, here: bar A5
         (`attitude3.alike`).  Not passed: nothing more is run.
  held   every start but the one that goes round, nine ways (`attitude3.py ... half=1`), in ``lanes`` processes side by side on the one card,
         each writing what it has as each design is done; OUT/rows.json is all of them together.

What each stage took goes to OUT/stages.json, its output to OUT/<stage>*.log.  ``cap``: seconds from the start after which no design is begun.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(out, search, reference, cells=48.0, beats=12.0, lanes=3, cap=480.0, price=0.000964):
    sys.path.insert(0, str(HERE))
    import attitude3 as a3
    import evolve3 as v3
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), {}

    def note(stage, **k):
        done[stage] = dict(k, at=round(time.time() - t0, 1), dollars_so_far=round((time.time() - t0) * price, 3))
        (out / "stages.json").write_text(json.dumps(done, indent=1))
        print(stage, json.dumps(done[stage]), flush=True)

    cmd = lambda *a: [sys.executable, "-u", str(HERE / "attitude3.py"), str(search), *map(str, a)]
    ref = json.loads(Path(reference).read_text())
    row = ref["rows"][0]
    t = time.time()
    with open(out / "same.log", "w") as f:
        r = subprocess.run(cmd(out / "same.json", f"cells={row['cells']:g}", f"names={row['name']}", f"index={row['index']}", f"beats={row.get('beats', 8.0):g}"), stdout=f, stderr=subprocess.STDOUT)
    S = v3.Search(search)
    D = S.kinds[row["name"]].G.make(S.kinds[row["name"]].X[row["index"]])
    got = json.loads((out / "same.json").read_text()) if r.returncode == 0 and (out / "same.json").exists() else None
    q = a3.alike(got["held"][0], ref["held"][0], D.size) if got else dict(passed=False, force=None, moment=None)
    note("same", seconds=round(time.time() - t, 1), returned=r.returncode, backend=got["rows"][0].get("backend") if got else None, **q)
    if not q["passed"]:
        return 1
    names = [n for n in S.kinds if n != "rotor"]
    t, P = time.time(), []
    for k in range(lanes):
        mine = names[k::lanes]
        if mine:
            f = open(out / f"held_{k}.log", "w")
            P.append((subprocess.Popen(cmd(out / f"held_{k}.json", f"cells={cells:g}", f"names={','.join(mine)}", f"beats={beats:g}", "half=1", f"cap={cap - (time.time() - t0):.0f}"), stdout=f, stderr=subprocess.STDOUT), f, mine))
    back = [p.wait() for p, _, _ in P]
    rows, held = [], []
    for k in range(len(P)):
        if (out / f"held_{k}.json").exists():
            J = json.loads((out / f"held_{k}.json").read_text())
            rows += J["rows"]
            held += J["held"]
    (out / "rows.json").write_text(json.dumps(dict(rows=rows, held=held), indent=1))
    a3.tell(rows)
    note("held", seconds=round(time.time() - t, 1), returned=back, designs=len(rows), asked=len(names), each=[r["seconds"] for r in rows])
    return 0 if len(rows) == len(names) and not any(back) else 1


if __name__ == "__main__":
    o, s, r, *arg = sys.argv[1:]
    k = dict(a.split("=") for a in arg)
    sys.exit(main(o, s, r, float(k.get("cells", 48)), float(k.get("beats", 12)), int(k.get("lanes", 3)), float(k.get("cap", 480)), float(k.get("price", 0.000964))))
