"""Recompute the scheduler's record of 27 September to 26 October 2026 and the census of collected uploads.

Inputs (this folder): ledger_extract_2026-09-27_2026-10-26.jsonl and census_uploads.csv. With --ledger PATH it reads
a full scheduler ledger instead (results/framework/_brain/weed/inc/inc_campaign.jsonl on the lab server); the counts
are the same, since the extract holds every event they use. Writes summary.json next to this file and prints it.

    python3 count_agent_record.py
    python3 count_agent_record.py --ledger ~/weed_llm_benchmark/results/framework/_brain/weed/inc/inc_campaign.jsonl
"""
import argparse
import collections
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
W0, W1 = "2026-09-27T11:42:01Z", "2026-10-26T23:59:59Z"   # the ledger's first line; the day of the follow-up decision
CUT = "2026-10-07T16:49:59Z"                              # end of the window counted on 2026-10-11 (306 actions)


def who(v):
    return "person's account" if str(v or "").startswith("human") else "scheduler"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", default=os.path.join(HERE, "ledger_extract_2026-09-27_2026-10-26.jsonl"))
    ap.add_argument("--ledger", help="a full inc_campaign.jsonl instead of the extract")
    ap.add_argument("--census", default=os.path.join(HERE, "census_uploads.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "summary.json"))
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.ledger or a.extract) if l.strip()]
    win = [r for r in rows if W0 <= r["utc"] <= W1]
    ex = [r for r in win if r["event"] == "executed"]
    early = [r for r in ex if r["utc"] <= CUT]
    late = [r for r in ex if r["utc"] > CUT]
    jobs = {str(j) for r in ex for j in (r.get("job_ids") or [])}
    jobs_early = {str(j) for r in early for j in (r.get("job_ids") or [])}
    per_day = collections.defaultdict(collections.Counter)
    for r in ex:
        per_day[r["utc"][:10]][r.get("basis")] += 1
    failed = [r for r in win if r["event"] == "failed"]
    held = [r for r in win if r["event"] == "lane_held"]
    released = [r for r in rows if r["event"] == "lane_released" and r["utc"] >= W0]
    paused = [r for r in win if r["event"] == "paused"]
    resumed = [r for r in win if r["event"] == "resumed"]

    def source_of(r):
        if r.get("source"):
            return r["source"]
        for i, x in enumerate(r.get("argv") or []):
            if x == "--source":
                return r["argv"][i + 1]
        return None

    quarantines = [{"utc": r["utc"], "rule": (r.get("trigger") or [None])[0], "source": source_of(r)}
                   for r in ex if r.get("lever") == "L24"]
    data_hold = [r for r in held if r.get("lane") == "DATA"][-1]
    data_release = next(r for r in released if r.get("lane") == "DATA" and r["utc"] > data_hold["utc"])

    out = {
        "window": [W0, W1],
        "executed": len(ex),
        "executed_by_basis": dict(collections.Counter(r.get("basis") for r in ex)),
        "cluster_jobs": len(jobs),
        "executed_to_2026-10-07": {"n": len(early), "by_basis": dict(collections.Counter(r.get("basis") for r in early)),
                                   "cluster_jobs": len(jobs_early)},
        "executed_after_2026-10-07": {"n": len(late), "by_basis": dict(collections.Counter(r.get("basis") for r in late)),
                                      "by_lever": dict(collections.Counter(r.get("lever") for r in late))},
        "executed_by_lever": dict(collections.Counter(r.get("lever") for r in ex).most_common()),
        "executed_per_utc_day": {d: dict(c) for d, c in sorted(per_day.items())},
        "failed": {"n": len(failed), "charged": sum(1 for r in failed if r.get("charged")),
                   "to_2026-10-07": sum(1 for r in failed if r["utc"] <= CUT),
                   "after_2026-10-07_by_lever": dict(collections.Counter(r.get("lever") for r in failed if r["utc"] > CUT))},
        "lane_holds": [{"utc": r["utc"], "lane": r.get("lane")} for r in held],
        "lane_releases": [{"utc": r["utc"], "lane": r.get("lane"), "by": who(r.get("decided_by"))} for r in released],
        "automatic_pauses": [r["utc"] for r in paused],
        "resumed": [{"utc": r["utc"], "by": who(r.get("decided_by"))} for r in resumed],
        "quarantines": quarantines,
        "data_lane_held": [data_hold["utc"], data_release["utc"]],
    }

    with open(a.census, newline="") as f:
        up = list(csv.DictReader(f))
    cat = collections.defaultdict(lambda: [0, 0])
    for u in up:
        cat[u["category"]][0] += 1
        cat[u["category"]][1] += int(u["files"])
    out["census"] = {"uploads": len(up), "files": sum(int(u["files"]) for u in up),
                     "by_category": {k: {"uploads": v[0], "files": v[1]} for k, v in sorted(cat.items())},
                     "by_provider": dict(collections.Counter(u["provider"] for u in up).most_common())}

    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
