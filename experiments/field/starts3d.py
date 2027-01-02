"""The eleven biomimetic starts of the 3D search: their shape, stiffness and stroke as measured, each number with its source.

    python experiments/field/starts3d.py            # the table: what is measured, what is assumed
    python experiments/field/starts3d.py sources OUT.md

Everything is in units of the wing length R (root to tip).  A shell is a sheet with two material coordinates: ``s`` from the
root (0) to the tip (1) and ``xi`` from the leading edge (0) to the trailing edge (1).  Body axes: x aft, y to the right wing
tip, z up.  A shell's rest shape is ``surface(shell, s, xi)`` in the shell's own axes (chord along x, span along y); where it
sits on the machine is ``mount``.  A tag says where a number is from: M measured or stated in the source, A assumed by me
because no source that could be read here gives it.  Nothing here is a design choice of the search: the search starts from it
and may change all of it.
"""
from __future__ import annotations

import sys

import numpy as np

SRC = dict(
    ristroph="Ristroph & Childress 2014, J. R. Soc. Interface 11:20130992, doi 10.1098/rsif.2013.0992",
    liu="Liu, Kuykendoll, Rhew & Jones 2004, NASA/TM-2004-213085 (3D scans of a seagull, crane, merganser and owl wing)",
    lapsansky="Lapsansky, Zatz & Tobalske 2020, eLife 9:e55774, doi 10.7554/eLife.55774",
    heers="Morphological evolution of bird wings, 1,096 scans of 178 species, PMC10657351",
    nakata="Nakata & Liu, Proc. R. Soc. B, doi 10.1098/rspb.2011.1023",
    ohara="O'Hara 2012, dissertation AFIT/DS/ENY/12-06, DTIC ADA566759 (forewing of Manduca sexta)",
    sims="Sims, Palazotto & Norris 2010, Int. J. Micro Air Vehicles 2(3):119 (forewing of Manduca sexta, clamped)",
    willmott="Willmott & Ellington 1997, J. Exp. Biol. 200:2723, as given by Gau et al. 2022, Biol. Lett., doi 10.1098/rsbl.2022.0063, supplement, table 1",
    zheng="Zheng, Hedrick & Mittal 2013, PLoS ONE 8:e53060, doi 10.1371/journal.pone.0053060 (table 1: butterfly, hawkmoth)",
    sunlan="Sun & Lan 2004, arXiv physics/0404041, after Norberg 1972 and 1975 (Aeshna juncea)",
    usherwood="Usherwood & Lehmann 2008, J. R. Soc. Interface, doi 10.1098/rsif.2008.0124",
    bomphrey="Bomphrey et al. 2016, Phil. Trans. R. Soc. B 371:20150389, doi 10.1098/rstb.2015.0389 (scans of 52 dragonflies)",
    johansson="Johansson & Henningsson 2021, J. R. Soc. Interface 18:20200854, doi 10.1098/rsif.2020.0854",
    delfly="De Clercq et al., DelFly II flow measurements, delfly.nl/publications/DelFly1.pdf",
    heitzig="Heitzig et al. 2019, IMAV2019-15",
    vonbusse="Von Busse et al. 2012, Biology Open 1:1226, doi 10.1242/bio.20122964 (Leptonycteris yerbabuenae)",
    qi="Qi et al. 2023, Heliyon 9:e14200, doi 10.1016/j.heliyon.2023.e14200 (diving beetle)",
    park="Park & Choi 2007, IUTAM symposium, Monash (table 1: Cypselurus hiraii)",
    fish="Fish et al. 2016, Aerospace 3:20, doi 10.3390/aerospace3030020 (Mobula/Manta)",
    menzer="Menzer et al. 2022, Biomimetics 7:45, doi 10.3390/biomimetics7020045 (manta, from video)",
    liguo="Li, Guo et al. 2018, R. Soc. Open Sci. 5:171307, doi 10.1098/rsos.171307 (flapping wing rotor)",
    combes="Combes & Daniel 2003, J. Exp. Biol. 206:2979 and 2989 (16 insect species; flexural stiffness)",
    laitone="Laitone 1997, Exp. Fluids 23:405 and Sunada et al. 1997 (thin plates of 5 % camber below Re 70,000)",
)


def beta_chord(r2, cbar):
    """Ellington's law of wing shape (1984): the chord along the span from the mean chord and the radius of the second moment of area."""
    r1 = (r2 / 0.929) ** (1.0 / 0.732)
    k = r1 * (1 - r1) / (r2 * r2 - r1 * r1) - 1
    p, q = r1 * k, (1 - r1) * k
    u = np.linspace(0, 1, 4001)
    f = lambda s: np.clip(s, 1e-9, 1) ** (p - 1) * np.clip(1 - s, 0, 1) ** (q - 1)
    norm = np.trapezoid(f(np.clip(u, 1e-4, 1 - 1e-4)), u)
    return lambda s: cbar * f(np.asarray(s, float)) / norm


def smooth(points):
    """A smooth curve through (s, x) points (monotone cubic, so it does not overshoot)."""
    from scipy.interpolate import PchipInterpolator
    P = np.asarray(points, float)
    return PchipInterpolator(P[:, 0], P[:, 1])


def outline(le, te, cbar=None):
    """(leading edge, trailing edge) as functions of s; with ``cbar`` the chords are scaled so that their mean is that."""
    u = np.linspace(0, 1, 2001)
    k = 1.0 if cbar is None else cbar / np.trapezoid(te(u) - le(u), u)
    return (lambda s: np.asarray(le(np.asarray(s, float)))), (lambda s: le(np.asarray(s, float)) + k * (te(np.asarray(s, float)) - le(np.asarray(s, float))))


def about_axis(chord, axis=0.25, sweep=lambda s: 0 * s):
    """Edges from a chord law: ``axis`` of the chord lies on the line x = sweep(s)."""
    return (lambda s: sweep(np.asarray(s, float)) - axis * chord(s)), (lambda s: sweep(np.asarray(s, float)) + (1 - axis) * chord(s))


def arc(m, at=0.5):
    """Camber line of height ``m(s)`` chords, its highest point at ``at`` of the chord (two parabolas that meet there)."""
    def z(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        h = m(s) if callable(m) else m
        return h * np.where(xi < at, (2 * at * xi - xi ** 2) / at ** 2, ((1 - 2 * at) + 2 * at * xi - xi ** 2) / (1 - at) ** 2)
    return z


def bird(species="merganser"):
    """Liu et al.'s fits: chord, camber line, thickness and twist of a scanned bird wing, as functions of s = 2y/b and xi = x/c.
    The exponent of s in the two amplitude laws is unreadable in the copy fetched here; 1.4 is used."""
    P = dict(merganser=dict(S=(3.9385, 0.7466, 1.840), zc=(0.14, 1.333), A=(-23.1743, 58.3057, -64.3674, 25.7629), zt=(0.05, 4.0),
                            E=(39.1, -323.8, 978.7, -1417.0, 1001.0), c0=0.423, D=(30.9953, -3.2438, -0.2076)),
             seagull=dict(S=(3.8735, -0.807, 0.771), zc=(0.14, 1.333), A=(-15.246, 26.482, -18.975, 4.6232), zt=(0.10, 3.546),
                          E=(26.08, -209.92, 637.21, -945.68, 695.03), c0=0.388, D=(5.2788, -4.1069, -1.8684)))[species]

    def chord(s):
        s = np.clip(np.asarray(s, float), 0, 1)
        ok = np.where(s <= 0.5, 1.0, 4 * s * (1 - s))
        return P["c0"] * (ok + sum(e * (s ** (n + 3) - s ** 8) for n, e in enumerate(P["E"])))

    def camber(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        a, k = P["zc"]
        return a / (1 + k * s ** 1.4) * xi * (1 - xi) * sum(c * (2 * xi - 1) ** n for n, c in enumerate(P["S"]))

    def thick(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        a, k = P["zt"]
        return a / (1 + k * s ** 1.4) * sum(c * (xi ** (n + 2) - np.sqrt(xi)) for n, c in enumerate(P["A"]))

    def twist(s):
        s = np.asarray(s, float)
        return sum(d * t for d, t in zip(P["D"], (s, 4 * s ** 3 - 3 * s, 16 * s ** 5 - 20 * s ** 3 + 5 * s)))
    return chord, camber, thick, twist


ZERO2 = lambda s, xi: 0.0 * (np.asarray(s, float) + np.asarray(xi, float))
ZERO1 = lambda s: 0.0 * np.asarray(s, float)


def thinning(root=1.0, tip=0.2, edge=2.0, width=0.15):
    """Relative areal mass of an insect-like wing: heavier at the root and along the leading edge, light at the tip and behind."""
    def t(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        return (root + (tip - root) * s) * (1 + edge * np.exp(-(xi / width) ** 2))
    return t


def falling(k, edge=2.0, width=0.15):
    """The same for a wing whose mass a unit area falls off along the span as exp(-k s)."""
    def t(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        return np.exp(-k * s) * (1 + edge * np.exp(-(xi / width) ** 2))
    return t


def film(frame=4.0, width=0.06):
    """Relative areal mass of a film on a stiff frame all round the edge."""
    def t(s, xi):
        s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
        d = np.minimum(np.minimum(xi, 1 - xi), 1 - s)
        return 1 + frame * np.exp(-(d / width) ** 2)
    return t


def shell(le, te, camber=ZERO2, twist=ZERO1, lift=ZERO1, mass=thinning(), axis=0.25, thick=None, **mount):
    """``thick``: the section's thickness over its chord where it is thicker than a film, else None."""
    return dict(le=le, te=te, camber=camber, twist=twist, lift=lift, mass=mass, axis=axis, thick=thick, mount=dict(dict(x=0.0, z=0.0, pitch=0.0, roll=0.0, yaw=0.0, scale=1.0, y=0.0), **mount))


def surface(sh, s, xi):
    """[..., 3] the rest shape in the shell's own axes: chord along x, span along y, z normal; twist (deg, nose up) about the ``axis`` line."""
    s, xi = np.broadcast_arrays(np.asarray(s, float), np.asarray(xi, float))
    a, b = sh["le"](s), sh["te"](s)
    c = np.maximum(b - a, 0.0)
    x, z = a + xi * c, sh["camber"](s, xi) * c
    x0, th = a + sh["axis"] * c, np.radians(sh["twist"](s))
    return np.stack([x0 + (x - x0) * np.cos(th) + z * np.sin(th), s, sh["lift"](s) - (x - x0) * np.sin(th) + z * np.cos(th)], -1)


def place(sh, P):
    """The shell's own axes to the machine's: scaled, pitched (nose up), yawed, rolled (tip up) about its root, then moved to it."""
    m = sh["mount"]
    P = np.asarray(P, float) * m["scale"]
    for ang, i, j in ((m["pitch"], 2, 0), (m["yaw"], 0, 1), (m["roll"], 1, 2)):
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        Q = P.copy()
        Q[..., i], Q[..., j] = c * P[..., i] - s * P[..., j], s * P[..., i] + c * P[..., j]
        P = Q
    return P + np.array([m["x"], m["y"], m["z"]])


# One start is one entry, and everything that says what it is stands in it:
#   shells     its sheets as built: outline, camber, twist, mass, where they are mounted
#   drive      what the solver is told: the symmetry of its box (kind), stiffness (ratio of along to across; the power
#              of the local mass it goes with; whether it falls towards the tip), turns of the root a beat (turn), and the strokes of each sheet in each medium.
#              flap: degrees from end to end; feather: degrees either way; phase: part of a beat; mid: degrees; pitch: degrees the chord is turned in the middle
#              of both strokes alike.  A wing's held rows make the stroke, as one piece (twisting a sheet that is held along a wide root takes twenty times the
#              work of the flow, all of it stretch); a fin grown on along its whole root, ``along``, bends and twists by muscles spread along its span.
#              This is the only place a stroke's numbers stand: `design3.start` builds from it, `design3.HOW` is a view of it, and the drives that were set
#              in the flow (`design3.FITTED`) are kept with `told` of it and not used when it has changed since.
#   measured   what its source gives that the solver is not told (every start is brought to one wing length and one tip speed): beats a second, the stroke
#              plane, and the like.  For the page of sources and for holding what the solver makes against (`seen3.py`); nothing computes from it.
#   table      the page of sources: each number, whether measured (M) or assumed (A), and where from.
# A start stands in the box as its source has it: its body along x, level, and its stroke plane as far from the level as its sheet is mounted (a sheet's
# ``pitch`` is 90 degrees less its source's stroke plane, since it flaps about its chord's line).  Until 2027-01-02 every start was turned about y by a
# ``frame`` that laid its first sheet level, so that each beat straight up and down whatever its source said: a hawkmoth, whose plane stands 18 degrees
# from the level when it hovers, was flown turned by 72, and what holds such an animal up was read as pull (the user, 2027-01-02: as the sources have it).
# A new start is a new entry here, and `python experiments/field/design3.py keep` for its stiffness.
_same = lambda *shells: dict(air=shells, water=shells)
_still = dict(flap=0, feather=0)


def told(name):
    """What stands for a start's ``drive`` as it is written now: a short hash of it.  What was made of a start's drive (the drives set in the flow) carries
    this, and is not the start's any more when it differs."""
    import hashlib
    import json
    return hashlib.sha256(json.dumps(STARTS[name]["drive"], sort_keys=True).encode()).hexdigest()[:16]


def _starts():
    out = {}
    u = lambda f: (lambda s: f(np.asarray(s, float)))
    # 1 ------------------------------------------------------------- four wings that open and close
    half = lambda s: 0.5 * 0.60 * np.clip(np.sin(np.pi * np.clip(0.06 + 0.94 * np.asarray(s, float), 0, 1) ** 1.25), 0, 1) ** 0.55
    out["jellyfish"] = dict(zh="水母式開合翼", kind="machine", symmetry="double mirror",
        shells=[shell(lambda s: -half(s), half, mass=film(), axis=0.5, pitch=0, roll=-55, z=0.25, y=0.12)],
        around=4, measured=dict(f=19.0),
        drive=dict(kind="half-turn", yaw=(-45, 45), twin=True, ratio=1, power=2, taper=False, strokes=_same(dict(flap=50, feather=0), dict(flap=50, feather=0, phase=0.25))), length=80.0, body=(0.10, 0.10, 0.30), mass=2.1,
        table=[("外形", "翼長 80 mm，四片", "M", "ristroph"), ("弦長與輪廓", "最寬 0.60 R 的圓角花瓣形（原圖只有影像）", "A", None),
               ("構造與受力彎曲", "Mylar 薄膜撐在一圈碳纖框上；高頻拍動時翼沿翼展明顯彎曲", "M", "ristroph"), ("靜止時的彎度", "0（由膜撐在平面框上推得）", "A", None),
               ("厚度與剛度", "框硬、膜軟；框與膜的重量比 4", "A", None),
               ("動作", "19 Hz（5.5 V）時升力等於體重 2.1 g；相鄰兩對差四分之一拍", "M", "ristroph"), ("拍幅", "50 度（原圖只有影像）", "A", None)])
    # 2 ------------------------------------------------------------- a bird that flies in both
    ch, cam, thk, tw = bird("merganser")
    out["alcid"] = dict(zh="海雀式單對翼", kind="animal", symmetry="mirror",
        shells=[shell(*about_axis(ch, 0.25, lambda s: 0.10 * np.clip(s - 0.45, 0, 1) ** 1.2), camber=cam, twist=lambda s: tw(s) * 0.0 - 6.0 * np.asarray(s, float),
                      mass=lambda s, xi: 0.15 + thk(s, xi) / 0.03, thick=thk, pitch=8, y=0.09)],
        measured=dict(f=9.0, plane=79, water=dict(f=3.0, plane=92)),
        drive=dict(kind="mirror-y", ratio=4, power=1, strokes=dict(air=(dict(flap=88, feather=22, mid=5),), water=(dict(flap=87, feather=22, mid=5),))), length=None, body=(0.55, 0.09, 0.10), mass=None,
        table=[("外形", "秋沙鴨翼掃描：根弦 0.423 R，弦長分佈用它的多項式", "M", "liu"), ("彎度", "同一掃描：根部 14%、翼尖 6% 弦長，最高點在 58% 弦長", "M", "liu"), ("彎度的旁證", "178 種鳥的中位數：內翼 11%、外翼 7%", "M", "heers"),
               ("幅度律的指數", "檔案裡讀不出來，用 1.4", "A", None), ("扭轉", "根到尖 −6 度（該掃描的扭轉是標本姿勢，不用）", "A", None),
               ("厚度", "同一掃描的厚度分佈", "M", "liu"), ("動作", "空中 7–11 Hz、拍動面 79 度；水中 2–4 Hz、92 度，拍幅水中較大", "M", "lapsansky"),
               ("拍幅", "空中 88 度、水中 87 度（角嘴海雀，該文引 Kikuchi 2015）", "M", "lapsansky"), ("翼尖沿展向的羽轉", "±22 度", "A", None)])
    # 3 ------------------------------------------------------------- hovering insect, one pair
    c3 = beta_chord(0.51, 0.354)
    rise = lambda s: 0.05 * np.tanh((0.52 - np.asarray(s, float)) / 0.15)          # concave up at the root, down at the tip, turning at 52 % of the span
    out["hawkmoth"] = dict(zh="天蛾單對翼", kind="animal", symmetry="mirror",
        shells=[shell(*about_axis(c3, 0.22, lambda s: 0.05 * np.asarray(s, float) ** 2), camber=lambda s, xi: -arc(1.0)(s, xi) * rise(s), twist=lambda s: 4.0 - 10.0 * np.asarray(s, float),
                      mass=falling(2.21), pitch=72, y=0.10)],                       # 2.21: the second moment's radius of the mass is then 0.383 R
        measured=dict(f=26.1, plane=18),
        drive=dict(kind="mirror-y", ratio=20, power=1, strokes=_same(dict(flap=115, feather=48))), length=48.3, body=(0.42, 0.10, 0.10), mass=1.5,
        table=[("外形", "翼長 49.6 mm，前後翼合計 17.4 cm²：平均弦 0.354 R", "M", "zheng"), ("弦長分佈", "Ellington 1984 的形狀律，二次矩半徑 0.51 R", "A", None),
               ("彎度", "約 5% 弦長；根部向上凹、翼尖向下凹，在 52% 翼展處轉向", "M", "ohara"), ("扭轉", "靜止時根到尖 −10 度", "A", None),
               ("厚度與剛度", "膜 5 µm，翼脈外徑根部 400–500 µm；翼脈 7.4 GPa、膜 2.4 GPa；第一彎曲 65 Hz、第一扭轉 110 Hz", "M", "ohara"),
               ("真空中的自然頻率", "86、106、155 Hz；空氣中低 26.5 %", "M", "sims"), ("質量", "兩側共 0.092 g；質量的二次矩半徑 0.383 R（面積的是 0.518 R）", "M", "willmott"),
               ("剛度分佈", "展向比弦向硬 1–2 個數量級，由根到尖急降", "M", "combes"), ("動作", "26.1 Hz，拍幅 2 弧度（115 度）", "M", "nakata"),
               ("拍動面與羽轉", "拍動面 18 度，羽轉 ±48 度", "A", None)])
    # 4 ------------------------------------------------------------- two pairs, one behind the other
    c4, c5 = beta_chord(0.61, 0.171), beta_chord(0.52, 0.243)
    # (until 2027-01-02: feather 42 either way and no pitch, which stands the chord 46 to 52 degrees to its path both going down and going up; Sun & Lan give 52 going
    #  down and 8 going up.  With 67 either way about 24 the fore wing stands 49.4 and 7.5, the hind wing 55.7 and 12.3, at 60 % of the span (`seen3.py`).)
    out["dragonfly"] = dict(zh="蜻蜓前後翼", kind="animal", symmetry="mirror",
        shells=[shell(*about_axis(c4, 0.30, lambda s: 0.02 * np.asarray(s, float)), camber=arc(0.03), twist=lambda s: -6.0 * np.asarray(s, float), pitch=38, y=0.07, x=-0.11),
                shell(*about_axis(c5, 0.22, lambda s: 0.03 * np.asarray(s, float)), camber=arc(0.04), twist=lambda s: -6.0 * np.asarray(s, float), pitch=38, y=0.07, x=0.10, scale=0.97)],
        measured=dict(f=36.0, plane=52, attack=dict(down=52, up=8)),
        drive=dict(kind="mirror-y", ratio=20, power=1, strokes=_same(dict(flap=69, feather=67, pitch=24), dict(flap=69, feather=67, pitch=24, phase=0.5))), length=47.4, body=(0.85, 0.045, 0.055), mass=0.754,
        table=[("外形", "前翼 47.4 × 8.1 mm、後翼 46.0 × 11.2 mm（長 × 平均弦）", "M", "sunlan"), ("弦長分佈", "前翼二次矩半徑 0.61 R", "M", "sunlan"), ("後翼的弦長分佈", "二次矩半徑 0.52 R", "A", None),
               ("彎度", "3–4%；掃描顯示整片有皺褶，皺褶比格子細，改用剛度的方向性代表", "A", None), ("扭轉", "根到尖 −6 度", "A", None),
               ("前後間距", "根部相距 1.25 個弦長（機械模型）", "M", "usherwood"), ("動作", "36 Hz、拍幅 69 度、後翼領先半拍、拍動面 52–60 度；下拍攻角 52 度、上拍 8 度", "M", "sunlan"),
               ("剛度分佈", "展向硬、弦向軟，由根到尖急降", "M", "combes")])
    # 5 ------------------------------------------------------------- broad wings that clap above the back
    le = smooth([(0, -0.03), (0.3, -0.17), (0.6, -0.30), (0.85, -0.37), (1.0, -0.33)])
    te = smooth([(0, 0.60), (0.2, 0.74), (0.4, 0.68), (0.55, 0.47), (0.68, 0.24), (0.82, 0.08), (0.94, -0.10), (1.0, -0.27)])
    out["butterfly"] = dict(zh="蝴蝶杯形拍合", kind="animal", symmetry="mirror",
        shells=[shell(*outline(le, te, 0.629), camber=arc(lambda s: 0.08 * (1 - 0.3 * np.asarray(s, float)), 0.45), twist=lambda s: -8.0 * np.asarray(s, float), axis=0.3, pitch=11, y=0.05)],
        measured=dict(f=11.0, plane=78.5),
        drive=dict(kind="mirror-y", ratio=10, power=1, strokes=_same(dict(flap=120, feather=30, mid=25))), length=30.1, body=(0.45, 0.05, 0.06), mass=0.29,
        table=[("外形", "小紅蛺蝶：翼長 30.1 mm，兩側前後翼合計 11.4 cm²，平均弦 0.63 R", "M", "zheng"), ("輪廓", "前翼與後翼當成一片；輪廓點由我描", "A", None),
               ("彎度", "拍合時向內成杯形（方向反轉）；兩翼可彎時推進衝量多 22%、效率多 28%", "M", "johansson"), ("彎度大小", "靜止 8% 弦長", "A", None),
               ("扭轉", "一拍之內最大近 40 度", "M", "zheng"), ("動作", "拍幅 120 度，拍動面 78.5 度", "M", "zheng"), ("拍頻", "11 Hz", "A", None), ("厚度與剛度", "同天蛾的分佈", "A", None)])
    # 6 ------------------------------------------------------------- two wings on each side that clap and peel
    ch6 = smooth([(0, 0.57), (0.55, 0.58), (0.8, 0.54), (0.93, 0.42), (1.0, 0.20)])
    k6 = 0.521 / np.trapezoid(ch6(np.linspace(0, 1, 501)), np.linspace(0, 1, 501))
    out["delfly"] = dict(zh="DelFly 四翼拍合", kind="machine", symmetry="double mirror",
        shells=[shell(u(lambda s: 0 * s), u(lambda s: k6 * ch6(s)), mass=lambda s, xi: 1 + 14 * np.exp(-(np.asarray(xi, float) / 0.05) ** 2) + 3 * np.exp(-((np.asarray(xi, float) - 0.35 - 0.3 * np.asarray(s, float)) / 0.03) ** 2),
                      axis=0.0, pitch=0, roll=13, y=0.05, z=0.01)],
        around=2, measured=dict(f=13.0, plane=90),
        drive=dict(kind="mirror-y+mirror-z", ratio=1, power=2, taper=False, strokes=_same(dict(flap=44, feather=0, mid=9))), length=140.0, body=(0.30, 0.04, 0.05), mass=17.0,
        table=[("外形", "半翼展 140 mm，平均弦 73 mm（0.52 R），上反角 12 度", "M", "delfly"), ("輪廓", "內段等弦、翼尖圓角", "A", None),
               ("構造", "Mylar 薄膜、前緣硬桿加斜撐", "M", "heitzig"), ("靜止時的彎度", "0，彎度來自受力（由構造推得）", "A", None), ("前緣桿與斜撐的重量比", "14 與 3", "A", None),
               ("動作", "13 Hz，拍幅 44–48 度，上下兩片拍合再剝開；升力 0.21 N，雷諾數 14,700", "M", "delfly")])
    # 7 ------------------------------------------------------------- membrane between fingers
    le = smooth([(0, 0.0), (0.18, -0.08), (0.38, -0.17), (0.5, -0.17), (0.72, -0.09), (0.9, 0.04), (1.0, 0.14)])
    te = smooth([(0, 0.36), (0.2, 0.29), (0.40, 0.36), (0.55, 0.26), (0.70, 0.27), (0.85, 0.20), (1.0, 0.17)])
    out["bat"] = dict(zh="蝙蝠膜翼", kind="animal", symmetry="mirror",
        shells=[shell(*outline(le, te, 0.33), camber=arc(lambda s: 0.14 - 0.06 * np.asarray(s, float), 0.35), twist=lambda s: 6.0 - 14.0 * np.asarray(s, float), axis=0.3,
                      mass=lambda s, xi: 0.6 + 2.0 * np.exp(-(np.asarray(xi, float) / 0.12) ** 2) + 1.2 * sum(np.exp(-((np.asarray(s, float) - q - 0.10 * np.asarray(xi, float)) / 0.03) ** 2) for q in (0.38, 0.62)),
                      pitch=60, y=0.10)],
        measured=dict(f=12.0, plane=30),
        drive=dict(kind="mirror-y", ratio=3, power=2, strokes=_same(dict(flap=110, feather=35, mid=5))), length=None, body=(0.35, 0.11, 0.10), mass=None,
        table=[("外形", "平均弦 0.33 R，輪廓點由我描（原文的翼展與面積在影像表裡）", "A", None), ("彎度", "中速 0.11 以上，7 m/s 時約 0.04；慢飛時前緣下折約 25 度", "M", "vonbusse"),
               ("彎度分佈", "根部 14%、翼尖 8%，最高點在 35% 弦長", "A", None), ("厚度與剛度", "皮膜軟、指骨硬；指骨位置由我描", "A", None),
               ("動作", "懸停 11–13.8 Hz，拍動面小於 30 度", "M", "vonbusse"), ("拍幅", "110 度", "A", None)])
    # 8 ------------------------------------------------------------- a rowing leg with a fringe, and flight wings
    oar = lambda s: 0.30 * np.clip(np.sin(np.pi * np.clip(np.asarray(s, float), 0, 1) ** 1.6), 0, 1) ** 0.8 + 0.035
    c8 = beta_chord(0.53, 0.33)
    out["beetle"] = dict(zh="龍蝨後足加飛行翼", kind="animal", symmetry="mirror",
        shells=[shell(lambda s: -0.5 * oar(s), lambda s: 0.5 * oar(s), camber=arc(lambda s: 0.16 * np.clip(np.asarray(s, float) * 2 - 0.4, 0, 1)), axis=0.5,
                      mass=lambda s, xi: 0.25 + 4.0 * np.exp(-((np.asarray(xi, float) - 0.5) / 0.08) ** 2) * (1.2 - np.asarray(s, float)), scale=0.62, pitch=90, yaw=-15, roll=-8, x=0.18, y=0.24, z=-0.04),
                shell(*about_axis(c8, 0.20, lambda s: 0.04 * np.asarray(s, float) ** 2), camber=arc(0.05), twist=lambda s: 4.0 - 9.0 * np.asarray(s, float), pitch=65, x=-0.10, y=0.18, z=0.12)],
        measured=dict(f=5.6, plane=0, flight=dict(f=36.0, plane=25)),
        drive=dict(kind="mirror-y", ratio=8, power=1, strokes=dict(air=(_still, dict(flap=130, feather=45)), water=(dict(flap=70, feather=0), _still))), length=None, body=(0.50, 0.29, 0.165), mass=None,
        table=[("身體", "長 36.3 mm（36 × 21 × 12）", "M", "qi"), ("後足外形", "脛節加跗節當成一片槳，長 0.62 R、最寬 0.33 倍槳長；游泳毛直徑 5–20 µm，分佈在兩緣", "A", None),
               ("彎度", "毛扇向後凹 16%：划水時張開、回程時收攏的替代", "A", None), ("動作", "划水 105 毫秒、擺角約 70 度；推力峰值約為回程阻力峰值的 3 倍（前進）與 8 倍（後退）；效率 0.47；雷諾數 2,674–5,982", "M", "qi"),
               ("飛行翼", "沒有查到龍蝨飛行的量測；用一般甲蟲的比例：平均弦 0.33 R、拍幅 130 度、36 Hz", "A", None)])
    # 9 ------------------------------------------------------------- long pectoral fins, a tail that drives
    c9 = beta_chord(0.50, 0.235)
    c9b = beta_chord(0.50, 0.42)
    out["flyingfish"] = dict(zh="飛魚翼加尾鰭", kind="animal", symmetry="mirror",
        shells=[shell(*about_axis(c9, 0.25, lambda s: 0.28 * np.asarray(s, float)), camber=arc(0.06, 0.4), twist=lambda s: -5.0 * np.asarray(s, float), pitch=12, roll=12, x=-0.25, y=0.07),
                shell(*about_axis(c9b, 0.25, lambda s: 0.55 * np.asarray(s, float)), camber=arc(0.0), scale=0.34, pitch=0, x=0.78, y=0.0)],
        measured=dict(f=12.0, plane=90, water=dict(f=12.0)),
        drive=dict(kind="mirror-y", ratio=6, power=1, tail=1, body=(0.68, 0.08, 0.09), strokes=dict(air=(dict(flap=30, feather=20, mid=8), _still), water=(_still, dict(flap=60, feather=0)))), length=126.0, body=(0.80, 0.08, 0.09), mass=None,
        table=[("外形", "體長 205 mm、翼展 252 mm、展弦比 8.5；胸鰭共 7,468 mm²、平均弦 29.6 mm（0.235 R）；腹鰭共 1,858 mm²", "M", "park"), ("安裝", "上反角 5–22 度，胸鰭安裝角 8–15 度", "M", "park"),
               ("滑翔", "最大升阻比 4.4", "M", "park"), ("後掠與彎度", "後掠 0.28 R、彎度 6%", "A", None),
               ("推進", "原種用尾鰭左右擺；這裡改成上下擺，才能左右對稱計算", "A", None), ("動作", "胸鰭拍動 30 度、尾鰭 60 度", "A", None)])
    # 10 ------------------------------------------------------------ body and fin in one
    le = smooth([(0, 0.0), (0.2, 0.06), (0.45, 0.20), (0.7, 0.42), (0.88, 0.66), (1.0, 0.90)])
    te = smooth([(0, 1.0), (0.2, 0.93), (0.45, 0.82), (0.7, 0.80), (0.88, 0.86), (1.0, 0.94)])
    fin = lambda s, xi: (0.18 - 0.13 * np.asarray(s, float)) * 2.6 * np.sqrt(np.clip(np.asarray(xi, float), 0, 1)) * (1 - np.clip(np.asarray(xi, float), 0, 1))
    # (until 2027-01-02 the wave stood in the table and nothing was told of it: the fin beat as one, root and tip together.  Fish et al.'s 2.23 is 2 pi b over the
    #  wave's length, b the fin's span: the tip is 2.23 radians behind the root.  Told to the three groups of muscles along the span, each later by its place; what
    #  the fin's own bending then makes of it is not a wave of exactly that length.)
    out["manta"] = dict(zh="魟魚波動翼", kind="animal", symmetry="mirror",
        shells=[shell(*outline(le, te, 0.571), camber=arc(lambda s: 0.03 * (1 - np.asarray(s, float)), 0.4), axis=0.4, twist=ZERO1,
                      mass=lambda s, xi: fin(s, xi) / 0.05 + 0.2, thick=fin, pitch=0, x=-0.5, y=0.0)],
        measured=dict(f=1.0, plane=90),
        drive=dict(kind="mirror-y", hold=0.17, ratio=3, power=1, strokes=_same(dict(flap=66, feather=30, along=(0.35, 0.35, 0.30), wave=2.23))), length=None, body=(0.52, 0.20, 0.09), mass=None,
        table=[("外形", "展弦比 3.5；體長 1.85 m 對翼展 3.50 m", "M", "fish"), ("輪廓", "後掠三角形，輪廓點由我描", "A", None), ("厚度", "根部 18%、翼尖 5% 弦長的對稱翼型", "A", None),
               ("扭轉", "3/4 翼展處最大 30 度", "M", "fish"), ("動作", "行進波，波數 2.23（2πb/λ，b 是翼展：翼尖比翼根晚 2.23 弧度）；原文文字說弦向，公式用的是展向座標，這裡照公式沿翼展", "M", "fish"), ("拍幅", "翼尖上下行程 1.10 個體長，換成 66 度", "M", "menzer"), ("效率", "0.89（原文的計算）", "M", "fish")])
    # 11 ------------------------------------------------------------ flaps up and down and turns round
    ell = lambda s: 0.278 * 4 / np.pi * np.sqrt(np.clip(1 - (2 * np.asarray(s, float) - 1) ** 2, 0, 1))
    # (until 2026-12-30: turn=1.10 and no pitch.  Li & Guo's wing stands 20 degrees to the level going down and 60 going up, where this one stood 40 both ways.  RESULT_SPIN3.md)
    out["rotor"] = dict(zh="拍動旋翼", kind="machine", symmetry="half turn",
        shells=[shell(*about_axis(ell, 0.25), camber=ZERO2, twist=ZERO1, mass=thinning(1.0, 0.5, 4.0, 0.08), pitch=0, y=0.06)],
        measured=dict(f=10.0, plane=90, turning=1.10, attack=dict(down=70, up=30)),                 # turning: the rate of turning over 2 Phi f (Li & Guo), which is 0.428 of a turn a beat at a flap of 70 degrees; not turns a beat
        drive=dict(kind="half-turn", turn=0.428, ratio=8, power=1, strokes=_same(dict(flap=70, feather=40, pitch=20))), length=98.0, body=(0.05, 0.05, 0.12), mass=None,
        table=[("外形", "橢圓翼，翼長 98 mm，翼長除以平均弦 3.6", "M", "liguo"), ("靜止時的彎度", "0（原文的計算沒有提到彎度）", "A", None), ("動作", "10 Hz、上下拍 70 度；下拍俯仰 −20 度、上拍 60 度；自轉速度比 1.10（自轉角速度除以 2Φf，即每拍 0.428 圈）；這組算例雷諾數約 1,600（主要算例 2,500 用的是下拍 −15 度）", "M", "liguo"),
               ("厚度與剛度", "前緣硬、後緣軟", "A", None)])
    return out


STARTS = _starts()


def mean_chord(sh, n=2001):
    u = (np.arange(n) + 0.5) / n
    return float(np.mean(sh["te"](u) - sh["le"](u)))


def table_md():
    L = ["# 十一個起點的外形、剛度與動作：數字與來源", "",
         "長度以翼長 R 為單位。「量測」是來源裡讀到的數字，「假設」是這裡能讀到的來源都沒有、由我先定的值；搜尋可以改掉其中任何一項。", ""]
    for i, (k, d) in enumerate(STARTS.items(), 1):
        L += [f"## {i}. {d['zh']}", "", "| 項目 | 數值 | 依據 |", "|---|---|---|"]
        L += [f"| {a} | {b} | {'量測：' + SRC[src] if tag == 'M' else '假設'} |" for a, b, tag, src in d["table"]] + [""]
    n = [t for d in STARTS.values() for _, _, t, _ in d["table"]]
    L += [f"量測 {n.count('M')} 項，假設 {n.count('A')} 項。", ""]
    return "\n".join(L)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "sources":
        open(sys.argv[2], "w").write(table_md())
    for k, d in STARTS.items():
        tags = [t for _, _, t, _ in d["table"]]
        print(f"{k:11s} {d['zh']:　<9s} mean chord / R {[round(mean_chord(sh), 3) for sh in d['shells']]}  measured {tags.count('M')}, assumed {tags.count('A')}")
