"""Audit archived promotion extracts, including categories outside A8's top six."""
from collections import Counter
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1]/"experiments/triphibian_diagnosis/results"


def summarize(rows):
    passed = [r for r in rows if r["t2f"] > 0]
    short = [r for r in rows if r["t15"][2] >= 0.15]
    long = [r for r in rows if r["t15"][1] >= 0.15]
    return dict(n=len(rows), short=len(short), long=len(long),
                retained=sum(r["t15"][1] >= 0.15 for r in short),
                t2_positive=len(passed),
                t2_positive_zero_short_mission=sum(r["t1f"] == 0 for r in passed),
                t2_positive_long=sum(r["t2f"] > 0 for r in long),
                stops=Counter(r["leg_fail"] or r["battery"] or "unknown" for r in rows))


if __name__ == "__main__":
    all_rows = []
    for n in range(44, 48):
        rows = json.loads((RESULTS/f"events_arch{n}.json").read_text())["promote"]
        print(n, json.dumps(summarize(rows)))
        all_rows.extend(rows)
    print("all", json.dumps(summarize(all_rows)))
    for domain in ("air", "water", "land"):
        print(domain, json.dumps(summarize([r for r in all_rows if r["t15"][0] == domain])))
