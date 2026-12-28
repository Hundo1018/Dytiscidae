"""census_windows.py <cid> <steps> <core,core,...> <t0> [<t0> ...]   pair.py censuses in parallel, one posed window per core (pixi python); the acceptance tool of NOTES "Pair layout search": 444 steps of beat 3 = 12 windows of 37 from t0 = 0.4445 + 0.0185 k"""
import sys, os, json, io, contextlib
from multiprocessing import Pool
sys.path.insert(0, '/home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px')
import re
cid, steps, cores, t0s = sys.argv[1], int(sys.argv[2]), [int(c) for c in sys.argv[3].split(',')], [float(a) for a in sys.argv[4:]]
def init(q):
    os.sched_setaffinity(0, (q.get(),))
def work(a):
    i, t0 = a
    import pair as PR
    buf = io.StringIO()
    out = PR.ROOT / cid / f"census_w{int(round(t0 * 2000)):05d}.jsonl"
    with contextlib.redirect_stdout(buf):
        rows = PR.census(cid, steps, t0=t0, tag=f"_w{int(round(t0 * 2000)):05d}", out=out)
    return t0, rows
if __name__ == '__main__':
    from multiprocessing import Manager
    m = Manager(); q = m.Queue()
    for c in cores: q.put(c)
    meta = json.load(open(f'/home/hundo/Projects/Dytiscidae/.cfd/cases/PX/{cid}/px_meta.json'))
    nb = meta['mesh']['background']['cells']
    with Pool(len(cores), init, (q,)) as p:
        res = sorted(p.map(work, list(enumerate(t0s)), chunksize=1))
    tot = dict(steps=0, porous=0, rim=0, wall=0, blank=0, pmax=0)
    for t0, rows in res:
        if not rows: print(f"t0 {t0}: NO ROWS"); continue
        por = [r['porous'] + r['special'] for r in rows]
        rim = [sum(r[w]['rim_hole'] for w in meta['wings']) for r in rows]
        wal = [sum(r[w]['wall_not_calculated'] for w in meta['wings']) for r in rows]
        ch = [sum(r[w]['hole'] for w in meta['wings']) for r in rows]
        bl = [r['bg_hole'] > 0.5 * nb for r in rows]
        print(f"t0 {t0:.4f} steps {len(rows)} (asked {steps}): porous max {max(por)} (steps>0: {sum(p > 0 for p in por)}), rim_hole max {max(rim)} ({sum(x > 0 for x in rim)}), "
              f"wall unsolved max {max(wal)} ({sum(x > 0 for x in wal)}), comp holes max {max(ch)}, bg_hole {min(r['bg_hole'] for r in rows)}-{max(r['bg_hole'] for r in rows)}, blanked steps {sum(bl)}")
        tot['steps'] += len(rows); tot['porous'] += sum(p > 0 for p in por); tot['rim'] += sum(x > 0 for x in rim); tot['wall'] += sum(x > 0 for x in wal); tot['blank'] += sum(bl); tot['pmax'] = max(tot['pmax'], max(por))
    print("TOTAL", tot)
    # the per-step counts kept in the repo: px/census_<cid>.jsonl, one row per time, merged over calls
    here = os.path.dirname(os.path.abspath(__file__))
    keep = os.path.join(here if os.path.exists(os.path.join(here, 'pair.py')) else '/home/hundo/Projects/Dytiscidae/dytiscidae/experiments/flapper/px', f'census_{cid}.jsonl')
    allr = {}
    if os.path.exists(keep):
        for l in open(keep):
            r = json.loads(l); allr[round(r['t'], 4)] = r
    for t0, rows in res:
        for r in rows or []:
            allr[round(r['t'], 4)] = r
    with open(keep, 'w') as fh:
        for k in sorted(allr):
            fh.write(json.dumps(allr[k]) + '\n')
    print("kept", len(allr), "rows in", keep)
