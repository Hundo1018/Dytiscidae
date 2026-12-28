"""Offline regression checks. No solver, cloud client or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace
import unittest

from tools import flapper_jobs as jobs
from tools.run_costs import events, report
from experiments.flapper.px.post_pz import attempts, checked_forces, recovery, verdict


class ResearchOps(unittest.TestCase):
    def test_archive_promotions(self):
        from tools.promotion_review import RESULTS, summarize
        rows = []
        for run in range(44, 48):
            rows.extend(json.loads((RESULTS/f"events_arch{run}.json").read_text())["promote"])
        stats = summarize(rows)
        self.assertEqual((stats["n"], stats["short"], stats["retained"]), (477, 107, 8))
        self.assertEqual((stats["t2_positive"], stats["t2_positive_long"]), (23, 0))

    def test_duplicate_generation_and_missing_timing(self):
        data = report(['{"generation": 0}', '{"generation": 0}'])
        self.assertEqual((data["rows"], data["unique"], data["stages"]), (2, 1, {}))

    def test_round_wall_counted_once(self):
        data = events([json.dumps(dict(kind="verification_batch", dispatched=2,
                                       returned=2, verify_wall=10, refine_wall=3)),
                       *[json.dumps(dict(kind="promote", verify_wall=10))]*2])
        self.assertEqual(data["times"]["verify_wall"]["total"], 10)

    def test_planning_and_collection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"jobs.json"
            jobs.publish(path, [dict(id="a"), dict(id="b")])
            args = SimpleNamespace(jobs=path, results=[], fresh=True, revision="example",
                                   solver="0", workers=12, cap=4, cores=8, available_gb=3,
                                   worker_gb=2, rate=1, nodes=2, hours=2, storage=1,
                                   currency="test", budget=4)
            m = jobs.plan(args)
            self.assertEqual(m["capacity"]["effective"], 1)
            self.assertFalse(m["allowed"])
            args.budget = 5
            m = jobs.plan(args)
            self.assertTrue(m["allowed"])
            for e in reversed(m["entries"]):
                folder = root/e["key"]
                folder.mkdir()
                row = dict(e["job"], abort="recorded failure")
                jobs.publish(folder/"job.json", [e["job"]])
                jobs.publish(folder/"row.jsonl", row)
                jobs.publish(folder/"done.json", dict(key=e["key"], revision="example",
                                                     checksum=jobs.digest(row)))
            self.assertEqual([r["id"] for r in jobs.collect(m, root)], ["a", "b"])
            with self.assertRaises(FileExistsError):
                jobs.publish(folder/"row.jsonl", {})
            (folder/"row.jsonl").write_text("{}")
            with self.assertRaises(ValueError):
                list(jobs.collect(m, root))

    def test_restart(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for n in (0, 1):
                p = root/"postProcessing"/"forces"/str(n)/"force.dat"
                p.parent.mkdir(parents=True)
                p.write_text("1 1 2 3 4 5 6\n")
            self.assertEqual(len(checked_forces(root, 1)), 1)
            for bad in ("3 1", "1 2", "2 nan", "2.2 1"):
                p.write_text(bad+" 2 3 4 5 6\n")
                with self.assertRaises(ValueError):
                    checked_forces(root, 1)
            (root/"log.pimpleFoam").write_text("ClockTime = 4 s\n")
            (root/"log.pimpleFoam.resume2").write_text("ClockTime = 2 s\nEnd\n")
            self.assertEqual(attempts(root)["wall_s"], 6)
            self.assertTrue(attempts(root)["ended"])

    def test_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"px_meta.json").write_text("{}")
            (root/"system").mkdir()
            (root/"system/decomposeParDict").write_text("numberOfSubdomains 2;")
            for rank in range(2):
                p = root/f"processor{rank}"/"1.5"
                p.mkdir(parents=True)
                for name in ("U", "p"):
                    (p/name).touch()
            self.assertEqual(recovery(root)["state"], "inspect")
            self.assertEqual(recovery(root, True)["state"], "running")
            self.assertEqual(recovery(root, False)["state"], "resume_candidate")
            (p/"U").unlink()
            self.assertEqual(recovery(root, False)["state"], "inspect")

    def test_requeue_plan(self):
        from experiments.flapper.px.requeue import plan
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cid in ("fresh", "cut", "odd"):
                (root/cid).mkdir()
                (root/cid/"px_meta.json").write_text("{}")
            (root/"cut/system").mkdir()
            (root/"cut/system/decomposeParDict").write_text("numberOfSubdomains 2;")
            for rank in range(2):
                p = root/"cut"/f"processor{rank}"/"1.5"
                p.mkdir(parents=True)
                for name in ("U", "p"):
                    (p/name).touch()
            (root/"odd/processor0/1.5").mkdir(parents=True)
            got = {cid: (state, action) for cid, state, action, _ in plan(root, ["fresh", "cut", "odd"])}
            self.assertEqual(got, dict(fresh=("prepared", "run"), cut=("resume_candidate", "resume"),
                                       odd=("inspect", "stop")))

    def test_plate(self):
        self.assertTrue(verdict({}, {}).startswith("unknown"))
        keys = ("pz_ghi", "pz_gmid", "pz_gmid_dt2")
        rows = {k: dict(CL=1, r_m=1, dt=.5 if k.endswith("dt2") else 1,
                        window_cycles=[5, 6], integrity={"last_step": 12},
                        health=dict(ended=True, rc="0")) for k in keys}
        ok = dict.fromkeys(keys, True)
        self.assertTrue(verdict(rows, ok).startswith("qualified"))
        rows["pz_gmid_dt2"]["CL"] = 1.1
        self.assertTrue(verdict(rows, ok).startswith("undecided"))


if __name__ == "__main__":
    unittest.main()
