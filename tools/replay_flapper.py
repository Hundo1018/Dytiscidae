"""Replay existing chain rows through the same collector without scheduling work."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from flapper_jobs import collect, digest, publish


def replay(rows, revision):
    keys = ("id", "dt", "phases", "chain", "entrainment", "reset_parts", "start",
            "x0", "yaw0_deg", "T", "seed", "motor", "machine")
    manifest = dict(entries=[], revision=revision, solver="legacy-unknown")
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("duplicate result")
    with TemporaryDirectory() as tmp:
        for row in rows:
            job = {k: row[k] for k in keys if k in row}
            key = digest([revision, manifest["solver"], job])
            manifest["entries"].append(dict(key=key, status="pending", job=job))
        for item, row in reversed(list(zip(manifest["entries"], rows))):
            path = Path(tmp)/item["key"]
            path.mkdir()
            publish(path/"job.json", [item["job"]])
            publish(path/"row.jsonl", row)
            publish(path/"done.json", dict(key=item["key"], revision=revision,
                                          checksum=digest(row)))
        restored = list(collect(manifest, Path(tmp)))
        if restored != rows:
            raise ValueError("ordered collection changed results")
        return dict(order=[r["id"] for r in restored],
                    longest_s=max(r["wall_s"] for r in rows),
                    serial_s=sum(r["wall_s"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--revision", required=True, help="snapshot containing the archived rows")
    args = p.parse_args()
    records = []
    for file in args.paths:
        with file.open() as f:
            records.extend(json.loads(line) for line in f)
    print(json.dumps(replay(records, args.revision)))
