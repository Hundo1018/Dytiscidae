"""Paint the fields `run_diverge.py --film` (or any `cross2d.frame_fields`) kept into a film, where a plotting library is.

    python experiments/field/render_frames.py OUT.mp4 FRAMES.npz [--zoom 3] [--top 0.05] [--fps 20] [--crop X0,X1,Y0,Y1]
                                                                 [--steps FIRST,LAST] [--sheet N] [--beside OTHER.npz --labels A,B]

``--top``: the speed (cells a step) the colour scale ends at.  ``--crop``: fluid cells to keep (x from the left, y from the floor).
``--steps``: only the frames whose step lies in that range.  ``--sheet N``: instead of a film, N of those frames evenly spaced,
tiled three across into one picture (OUT is then a .png), for reading a moment frame by frame.
``--beside OTHER.npz``: a film of two records of the same episode side by side, FRAMES on the left and OTHER on the right, over
the steps both have; ``--labels LEFT,RIGHT`` names them on the frames.  A side whose body was lost keeps its last frame
before that, with the period it was lost at written on it.
A line of text on each frame gives the period and the step; a line marks the still water surface (a tick at the left in a film,
across the frame in a sheet).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def frames(src, zoom=3, top=0.05, crop=None, steps=None, line=False, only=None):
    """Yield (step, picture) for each kept frame of a frames file; ``only`` of them evenly spaced."""
    from PIL import Image, ImageDraw
    import cross2d as c
    z = np.load(src)
    per, surface = int(z["per"]), float(z["surface"])
    x0, x1, y0, y1 = crop if crop else (0, z["typ"].shape[2], 0, z["typ"].shape[1])
    keep = [k for k, s in enumerate(z["steps"]) if steps is None or steps[0] <= s <= steps[1]]
    if only is not None:
        keep = [keep[i] for i in np.unique(np.linspace(0, len(keep) - 1, only).round().astype(int))]
    whole = {q: z[q] for q in ("typ", "fill", "speed", "air", "cover")}      # each read once: the file unpacks a whole field every time it is asked for one
    for k in keep:
        f = {q: v[k][y0:y1, x0:x1] for q, v in whole.items()}
        im = Image.fromarray(c.paint(f, zoom, top))
        d = ImageDraw.Draw(im)
        ys = im.size[1] - int(round((surface - y0) * zoom))
        if line:
            d.line([(0, ys), (im.size[0], ys)], fill=(255, 80, 80), width=1)
        else:
            d.line([(0, ys), (4 * zoom, ys)], fill=(255, 255, 255), width=max(1, zoom // 2))
        d.text((6, 4), f"period {z['steps'][k] / per:.2f}  step {int(z['steps'][k])}", fill=(200, 0, 0) if line else (0, 0, 0))
        yield int(z["steps"][k]), im
    yield None, dict(per=per, failed_step=int(z["failed_step"]))


def beside(out, left, right, labels=("", ""), zoom=3, top=0.05, fps=20, crop=None, steps=None):
    """Two records of one episode as one film, over the steps both have."""
    import imageio
    from PIL import Image, ImageDraw
    sides, info = [], []
    for src in (left, right):
        got = list(frames(src, zoom, top, crop, steps))
        info.append(got[-1][1])
        sides.append(dict(got[:-1]))
    common = sorted(set(sides[0]) & set(sides[1]))
    if not common:
        raise SystemExit("the two records share no step")
    wr = imageio.get_writer(out, fps=fps, quality=7, macro_block_size=2)
    kept = [None, None]
    for s in common:
        tiles = []
        for q in (0, 1):
            lost = 0 <= info[q]["failed_step"] <= s
            if not lost or kept[q] is None:
                kept[q] = sides[q][s]
            im = kept[q].copy()
            d = ImageDraw.Draw(im)
            d.text((6, 18), labels[q], fill=(0, 0, 0))
            if lost:
                d.text((6, 32), f"body lost at period {info[q]['failed_step'] / info[q]['per']:.2f}: not computed from here", fill=(200, 0, 0))
            tiles.append(im)
        w, h = tiles[0].size
        page = Image.new("RGB", (2 * w + 4, h), (0, 0, 0))
        page.paste(tiles[0], (0, 0))
        page.paste(tiles[1], (w + 4, 0))
        if page.size[0] % 2 or page.size[1] % 2:                # an encoder wants even sides
            page = page.crop((0, 0, page.size[0] - page.size[0] % 2, page.size[1] - page.size[1] % 2))
        wr.append_data(np.asarray(page))
    wr.close()
    print(dict(out=str(out), frames=len(common), size=list(page.size), first_period=round(common[0] / info[0]["per"], 2), last_period=round(common[-1] / info[0]["per"], 2),
               lost=[i["failed_step"] for i in info]))


def main(out, src, zoom=3, top=0.05, fps=20, crop=None, steps=None, sheet=0, other=None, labels=("", "")):
    from PIL import Image
    if other:
        return beside(out, src, other, labels, zoom, top, fps, crop, steps)
    got = list(frames(src, zoom, top, crop, steps, line=bool(sheet), only=sheet or None))
    info, got = got[-1][1], got[:-1]
    if not got:
        raise SystemExit(f"no frame of {src} lies in steps {steps}")
    if sheet:
        pick = got
        w, h = pick[0][1].size
        rows = (len(pick) + 2) // 3
        page = Image.new("RGB", (3 * w, rows * h), (255, 255, 255))
        for q, (_, im) in enumerate(pick):
            page.paste(im, ((q % 3) * w, (q // 3) * h))
        page.save(out)
        print(dict(out=str(out), size=list(page.size), steps=[s for s, _ in pick], **info))
        return
    import imageio
    wr = imageio.get_writer(out, fps=fps, quality=7, macro_block_size=2)
    for _, im in got:
        wr.append_data(np.asarray(im))
    wr.close()
    print(dict(out=str(out), frames=len(got), size=list(got[0][1].size), first_period=round(got[0][0] / info["per"], 2), last_period=round(got[-1][0] / info["per"], 2),
               failed_step=info["failed_step"]))


if __name__ == "__main__":
    a = sys.argv
    kw = {}
    pair = lambda s: tuple(int(v) for v in s.split(","))
    for name, key, cast in (("--zoom", "zoom", int), ("--top", "top", float), ("--fps", "fps", int), ("--crop", "crop", pair), ("--steps", "steps", pair), ("--sheet", "sheet", int),
                            ("--beside", "other", str), ("--labels", "labels", lambda v: tuple(v.split(",")))):
        if name in a:
            k = a.index(name)
            kw[key] = cast(a[k + 1])
            del a[k:k + 2]
    main(a[1], a[2], **kw)
