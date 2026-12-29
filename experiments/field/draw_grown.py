"""DRAW_GROWN: what `observe3.py grow` did to each start's sheets, as one picture.

    python experiments/field/draw_grown.py OUT.png DIR [DIR ...]      # the folders `grow` wrote
    python experiments/field/draw_grown.py OUT.png SEARCH round=N     # a search's own folder: what the shape step after its round N did (`evolve3.Search.reshape`)

A panel a start, each of its sheets laid flat: the material it began with (grey), every change that was put to the flow (its rim: red where
material was to be taken, blue where it was to be added; dashed where the flow read it no better and it was not kept), and the outline it ended
with (black).  Over each panel: what the three held numbers count together, at first and at last.
A search keeps where its tried changes lay since 2026-12-29 (shapes/tried_<round>.npz); of a round before that only the change that was kept
can be drawn, as the rim of what the start's shape gained or lost, and the panel says how many more were tried.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design3 as d3                                                # noqa: E402
import genome3 as g3                                                # noqa: E402

TAKEN, ADDED = "#c0392b", "#1f5fa8"                                 # red, blue: told apart by the legend's words and by where they lie (inside the grey or outside it) as well


def flat(X):
    """A sheet's points [RU, RV, 3] in the plane that fits them best: [RU, RV, 2], the longer way across."""
    P = X.reshape(-1, 3) - X.reshape(-1, 3).mean(0)
    _, _, V = np.linalg.svd(P, full_matrices=False)
    return (P @ V[:2].T).reshape(*X.shape[:2], 2)


def grown(folders):
    """What each start's panel is drawn from, of folders `observe3.py grow` wrote: [dict(name, x, rounds, before, after, picks)]; ``before``,
    ``after``: the shape's own field as the step found it and left it (None: the start's own); ``picks``: [change, RU, RV] bool."""
    out = []
    for f in sorted(q for d in folders for q in Path(d).glob("*.json")):
        r = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        out.append(dict(name=r["name"], x=np.asarray(r["x"], float), rounds=r["rounds"], before=None, after=z["free"], picks=unpacked(z["picks"])))
    return out


def unpacked(packed):
    """[change, RU, RV] bool from rows of bits (`observe3.grow`'s ``picks``)."""
    bits = np.unpackbits(packed, axis=1) if len(packed) else np.zeros((0, d3.RU * d3.RV), np.uint8)
    picks = np.zeros((len(bits), d3.RU, d3.RV), bool)
    if bits.shape[1] < d3.RU * d3.RV:                               # written before 2026-12-28: the start's own patch alone
        picks[(slice(None), *d3.CORE)] = bits[:, :d3.RU0 * d3.RV0].reshape(-1, d3.RU0, d3.RV0)
    else:
        picks[:] = bits[:, :d3.RU * d3.RV].reshape(-1, d3.RU, d3.RV)
    return picks


def searched(folder, round_):
    """The same of a search's own folder, for the shape step after its round ``round_`` (shapes.jsonl, shapes/<start>.npz and, where the
    search kept them, shapes/tried_<round>.npz).  ``picks`` is None where it did not: then ``lost`` says how many changes cannot be drawn."""
    import evolve3 as ev
    S, out = ev.Search(folder), []
    tried = Path(folder) / "shapes" / f"tried_{int(round_):03d}.npz"
    tried = np.load(tried) if tried.exists() else {}
    for line in (Path(folder) / "shapes.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["round"] != int(round_):
            continue
        k = S.kinds[r["name"]]
        at = int(r["shape"])                                         # the start's shape after the step; it took one if a change was kept
        moves = sum(len(q.get("moves", [])) for q in r["rounds"])
        out.append(dict(name=r["name"], x=np.asarray(k.X[int(r["design"])], float), rounds=r["rounds"], before=k.shapes[at - 1 if r["took"] else at], after=k.shapes[at],
                        picks=unpacked(tried[r["name"]]) if r["name"] in tried else None, lost=0 if r["name"] in tried else moves - int(bool(r["took"]))))
    return out


def draw(out, folders, round_=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    files = searched(folders[0], round_) if round_ is not None else grown(folders)
    import starts3d
    zh = starts3d.STARTS                                              # each start's name as its own table has it
    cols = 3
    rows = -(-len(files) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.1 * rows + 0.5), squeeze=False)
    from matplotlib import font_manager
    from draw_flow import font
    path = getattr(font(10), "path", None)                           # the films' own font, which has the Chinese
    if path:
        font_manager.fontManager.addfont(path)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
    plt.rcParams.update({"font.size": 8, "axes.unicode_minus": False})
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, r in zip(axes.ravel(), files):
        G = g3.Genome(r["name"])
        x = r["x"]
        D0, D1 = (G.make(x) if r["before"] is None else G.make(x, r["before"])), (G.make(x) if r["after"] is None else G.make(x, r["after"]))
        picks = r["picks"]
        moves = [(m, q["took"] == f"{m['source']} {m['way']}" and i == int(np.argmax([(n["numbers"] or [0, 0, 0, -1])[3] for n in q["moves"]])))
                 for q in r["rounds"] if "moves" in q for i, m in enumerate(q["moves"])]
        shift = 0.0
        for i in range(G.own):
            P = flat(D0.skins[i].X)
            P[..., 0] += shift - P[..., 0].min()
            shift = P[..., 0].max() + 0.08
            ax.contourf(P[..., 0], P[..., 1], (D0.skins[i].inside > 0).astype(float), levels=[0.5, 1.5], colors=["#c8c8c8"])
            if picks is None:                                       # only what was kept is known: where the material is other than it was
                way = next((m["way"] for m, kept in moves if kept), None)
                gone = (D0.skins[i].inside > 0) != (D1.skins[i].inside > 0)
                if way and gone.any():
                    ax.contour(P[..., 0], P[..., 1], gone.astype(float), levels=[0.5], colors=[TAKEN if way == "less" else ADDED], linewidths=1.3)
            for (m, kept), pick in zip(moves, picks if picks is not None else []):
                if m["sheet"] == i and pick.any():
                    ax.contour(P[..., 0], P[..., 1], pick.astype(float), levels=[0.5], colors=[TAKEN if m["way"] == "less" else ADDED], linewidths=1.3 if kept else 0.6, linestyles="solid" if kept else "dashed")
            ax.contour(P[..., 0], P[..., 1], D1.skins[i].inside, levels=[0.0], colors=["black"], linewidths=0.9)
        stood = [q for q in r["rounds"] if "moves" in q]
        a = stood[0]["now"][3] if stood else float("nan")
        last = stood[-1] if stood else None
        e = max([last["now"][3]] + [m["numbers"][3] for m in last["moves"] if m["numbers"]]) if last and last["took"] else (last["now"][3] if last else float("nan"))
        ax.set_title(f"{zh.get(r['name'], {}).get('zh', r['name'])}\n{a:.3f} → {e:.3f}" + ("" if not stood else f"（{e / a - 1:+.0%}）" if e != a else "（沒有收下任何變更）")
                     + (f"\n另有 {r['lost']} 個試過的變更沒有存位置" if r.get("lost") else ""), fontsize=7.5, loc="left")
        ax.set_aspect("equal")
    keys = [Line2D([], [], color="#c8c8c8", lw=6, label="起點的材料"), Line2D([], [], color="black", lw=0.9, label="最後的外形"),
            Line2D([], [], color=TAKEN, lw=0.6, ls="dashed", label="試過削、沒收"), Line2D([], [], color=ADDED, lw=0.6, ls="dashed", label="試過補、沒收"),
            Line2D([], [], color=TAKEN, lw=1.3, label="削，收下"), Line2D([], [], color=ADDED, lw=1.3, label="補，收下")]
    fig.legend(handles=keys, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.09 if rows > 1 else 0.25, wspace=0.08, hspace=0.45)
    fig.savefig(out, dpi=300)
    return out


if __name__ == "__main__":
    k = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
    print(draw(sys.argv[1], [a for a in sys.argv[2:] if "=" not in a], round_=int(k["round"]) if "round" in k else None))
