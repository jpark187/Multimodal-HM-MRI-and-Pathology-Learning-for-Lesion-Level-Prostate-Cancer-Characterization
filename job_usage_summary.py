#!/usr/bin/env python3
"""
job_usage_summary.py - summarise Slurm job history per job name: requested vs peak RAM, GPUs, run time.

Usage (on the cluster):
  python3 job_usage_summary.py [--users <user1>,<user2>,<user3>] [--since 2026-10-01] [--out ~/job_usage_summary.csv]
"""
import argparse
import csv
import os
import re
import subprocess
from collections import defaultdict

FIELDS = "JobID,JobName,User,State,Elapsed,ReqMem,MaxRSS,AllocTRES"


def gb(s):
    """'16G', '4000Mn', '1234567K', '2.5T' -> GB (float) or None."""
    m = re.match(r"([\d.]+)\s*([KMGT]?)", s or "")
    if not m:
        return None
    v = float(m.group(1))
    return v * {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1, "T": 1024, "": 1 / 1024 ** 3}[m.group(2)]


def hours(s):
    """'1-02:03:04' or '02:03:04' or '03:04' -> hours."""
    if not s:
        return 0.0
    d, _, t = s.rpartition("-")
    parts = [float(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return (float(d) if d else 0) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="<user1>,<user2>,<user3>")
    ap.add_argument("--since", default="2026-10-01")
    ap.add_argument("--out", default=os.path.expanduser("~/job_usage_summary.csv"))
    ap.add_argument("--from_file", help="parse a saved sacct --parsable2 dump instead of calling sacct")
    args = ap.parse_args()

    if args.from_file:
        text = open(args.from_file).read()
    else:
        text = subprocess.run(["sacct", "-u", args.users, "--starttime", args.since, "--parsable2",
                               "--format=" + FIELDS], stdout=subprocess.PIPE,
                              universal_newlines=True, check=True).stdout
    rows = list(csv.DictReader(text.splitlines(), delimiter="|"))

    jobs = {}
    for r in rows:  # main job rows first: name, user, request, GPUs
        base, _, step = r["JobID"].partition(".")
        if not step:
            gpus = re.search(r"gres/gpu=(\d+)", r["AllocTRES"] or "")
            jobs[base] = {"name": r["JobName"], "user": r["User"], "state": r["State"].split()[0],
                          "hours": hours(r["Elapsed"]), "req_gb": gb(r["ReqMem"]),
                          "gpus": int(gpus.group(1)) if gpus else 0, "peak_gb": gb(r["MaxRSS"])}
    for r in rows:  # step rows hold the measured peak memory
        base, _, step = r["JobID"].partition(".")
        if step and base in jobs:
            p = gb(r["MaxRSS"])
            if p is not None and (jobs[base]["peak_gb"] is None or p > jobs[base]["peak_gb"]):
                jobs[base]["peak_gb"] = p

    groups = defaultdict(list)
    for j in jobs.values():
        groups[(j["user"], j["name"])].append(j)

    out = []
    for (user, name), js in sorted(groups.items()):
        ok = [j for j in js if j["state"] == "COMPLETED"] or js
        mx = lambda k: max((j[k] for j in ok if j[k] is not None), default=None)
        out.append({"user": user, "job_name": name, "runs": len(js),
                    "completed": sum(j["state"] == "COMPLETED" for j in js),
                    "gpus": mx("gpus"), "req_mem_gb": round(mx("req_gb") or 0, 1),
                    "peak_mem_gb": round(mx("peak_gb") or 0, 1),
                    "max_hours": round(mx("hours") or 0, 2)})

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["user"])
        w.writeheader()
        w.writerows(out)
    print(f"{'user':<9} {'job_name':<28} {'runs':>4} {'ok':>4} {'gpu':>3} {'req_GB':>7} {'peak_GB':>7} {'max_h':>6}")
    for o in out:
        print(f"{o['user']:<9} {o['job_name'][:28]:<28} {o['runs']:>4} {o['completed']:>4} {o['gpus']:>3} "
              f"{o['req_mem_gb']:>7} {o['peak_mem_gb']:>7} {o['max_hours']:>6}")
    print(f"\nSaved {args.out}  (stats from completed runs where available)")


if __name__ == "__main__":
    main()
