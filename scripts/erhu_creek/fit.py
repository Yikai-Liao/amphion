#!/usr/bin/env python3
"""Optional, offline provenance checks and refits. Rendering never calls this tool."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import body_fit
import engine
import finger_fit
import motion
import numpy as np
import radiation_fit
from body_fit import CAL, read_json, save
from synthesis import INPUTS, SESSION


def check(binary, folder, workers):
    """Verify the current physical settings and rescore historical measurements separately."""
    report = {}
    motion.trends(folder / "archParameters.json")
    report["bow_profiles"] = motion.same_bow_profiles(
        read_json(folder / "archParameters.json"), read_json(INPUTS / "archParameters.json")
    )
    pads = read_json(CAL / "pad.json")
    selected = pads["candidates"][pads["selected"]]
    pad = selected["geometry"]
    report["pad"] = np.allclose(
        [v * 0.001 for v in pad[:3]] + pad[3:], SESSION["profiles"]["v62"]["felt"]
    )
    old = np.array(read_json(CAL / "box3-measured.json"))
    recorded_loss = body_fit.cost(old, np.repeat(body_fit.target(), 2, axis=0))
    report["historical_loss"] = (
        abs(recorded_loss - read_json(CAL / "box3.json")["loss"]) < 1e-9
    )
    print(
        f"Archived box3 measurements: {recorded_loss:.9f}. The earlier search ran before the released driver."
    )
    report["cloud"] = body_fit.verify(binary, "cloud", folder / "cloud")
    report["finger"] = finger_fit.run(binary, folder, workers)
    save(folder / "checks.json", report)
    return all(report.values())


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=("check", "body", "radiation", "finger", "legacy"),
        nargs="?",
        default="check",
    )
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument(
        "--generations", type=int, help="shorter exploratory run for body or legacy"
    )
    parser.add_argument("--out", type=Path, help="new directory for results")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use cached crates and local Git history only",
    )
    args = parser.parse_args()
    if args.offline:
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
    base = engine.ROOT / "target" / "erhu-creek"
    folder = (args.out or base / ("fit-" + args.step)).resolve()
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        parser.error("choose a new --out folder for this experiment")
    if args.generations is not None:
        limit = {"body": 38, "legacy": 36}.get(args.step, 0)
        if not 1 <= args.generations <= limit:
            parser.error("invalid generation count for this step")
    binary = engine.build("perform", "reference", base / "cache", args.offline)
    folder.mkdir(exist_ok=True, parents=True)
    ok = True
    if args.step == "check":
        ok = check(binary, folder, args.jobs)
    elif args.step == "finger":
        ok = finger_fit.run(binary, folder, args.jobs, grid=True)
    elif args.step == "radiation":
        for name in ("touch", "seat1", "hall4"):
            fit = radiation_fit.refit(binary, name, folder)
            ok = ok and fit["ok"] and fit["max_abs_knot_delta"] < 1.0e-5
    else:
        name = "cloud" if args.step == "body" else "box3"
        if args.step == "legacy":
            print(
                "Legacy search on the committed solver. Its result can differ from the historical winner."
            )
            body_fit.verify(binary, name, folder / "replay")
        best = body_fit.search(binary, name, folder, args.jobs, args.generations)
        expected = read_json(CAL / (name + ".json"))
        if args.step == "body" and args.generations in (None, expected["gens"]):
            winner = dict(read_json(folder / "cloud.json")["params"])
            original = dict(read_json(INPUTS / "cloud.json")["params"])
            equal = winner == original
            print("Matches every recorded parameter:", equal)
            print("Difference in objective:", best - expected["loss"])
            ok = equal
    print("Results:", folder)
    if not ok:
        print(
            "Reference differences detected. Keep the released parameters for listening.",
            file=sys.stderr,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Creek fit: {exc}", file=sys.stderr)
        sys.exit(1)
