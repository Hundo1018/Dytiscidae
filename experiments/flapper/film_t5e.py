"""Film T5e doing P4's chain.  The film is the run it reports: frames are taken inside the rollout, and the same rollout
is read by `p4_read` (K0 to K5) at the end and written next to the film.

    PYTHONPATH=. MUJOCO_GL=osmesa python experiments/flapper/film_t5e.py OUT.mp4 [--lift 0.676] [--hz 6.0] [--dt 5e-4]
                                          [--slow 1]      # the first take-off alone at 1/10 speed, with the strips' forces
"""
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FLY = dict(up="起飛", hold="懸停", go="飛行", down="下降", catch="著陸", out="收翼")


def stage(i, kind, sub, i_dive):
    if kind == "fly":
        return ("1 " if i < i_dive else "3 ") + ("陸地飛到水面" if i < i_dive else "水面飛回岸上") + "：" + FLY.get(sub, "起飛")
    if i < i_dive - 1:
        return "0 陸上爬行"
    return "2 水中：" + dict(pose="收翼準備", ballast="注水下潛、定深", swim="拍翼游動", surface="排水上浮", settle="浮在水面").get(kind, kind)


def main(path, lift=0.676, hz=6.0, dt=5e-4, slow=False):
    import neighbourhood as NB
    import s0b_t5e_jobs as J
    import s0b_t5e_machine as TE
    from PIL import ImageDraw, ImageFont
    TE.CALIB = Path(tempfile.mkdtemp()) / "calib.json"
    big, small = ImageFont.truetype(FONT, 30), ImageFont.truetype(FONT, 18)
    ent, start = J.P4_STARTS["r1"]
    job = NB._set(J.chain("T5e", ent, dt=dt, **start), lift, hz)
    i_dive = job["chain"]["i_dive"]

    def caption(im, f):
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, im.width, 76), fill=(18, 24, 32))
        d.text((16, 4), stage(f["phase"], f["kind"], f["sub"], i_dive), font=big, fill=(255, 255, 255))
        sp = f["speed"]
        d.text((16, 46), f"模擬時間 {f['t']:.1f} 秒　播放速度 {sp:g} 倍　重心高度 {f['com'][2]:+.2f} m　水平位置 {f['com'][0]:.1f} m"
               f"　升力 ×{lift}　拍頻 {hz} Hz", font=small, fill=(200, 215, 230))
        return im

    speed = dict(settle=2.0, pose=3.0, crawl=2.0, up=1.0, hold=2.0, go=4.0, down=2.0, out=0.5, catch=0.5, ballast=8.0, swim=2.0, surface=8.0)
    if slow:
        speed.update(up=0.1, hold=0.1, pose=60.0, settle=20.0)
        job["T"] = 35.5
    job["film"] = dict(path=str(path), size=(1280, 720), distance=3.4, azimuth=120.0, elevation=-12.0, speed=speed, caption=caption)
    if slow:
        job["film"].update(forces=True, particles=1, force_scale=0.12, distance=2.6)
    job["n1"] = dict(depth=0, steps=[])
    r = NB._one(job)
    if isinstance(r.get("film"), dict):
        r["film"].pop("caption", None)
    kept, g = NB.verdict(r)
    Path(str(path) + ".json").write_text(json.dumps(dict(film=Path(path).name, kept=kept, gates=g, abort=r.get("abort"), t_end=r.get("t_end"),
                                                         lift=lift, hz=hz, dt=dt, error=r.get("error"), where=r.get("where")), default=float))
    print(Path(str(path) + ".json").read_text())


if __name__ == "__main__":
    a = sys.argv[2:]
    o = {a[i][2:]: a[i + 1] for i in range(0, len(a) - 1, 2)}
    main(sys.argv[1], float(o.get("lift", 0.676)), float(o.get("hz", 6.0)), float(o.get("dt", 5e-4)), bool(int(o.get("slow", 0))))
