#!/usr/bin/env python3
"""Rebuild Creek in a clean checkout. Run from any working directory."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

# Set these before importing NumPy/SciPy. BLAS order affects bow endpoints.
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import engine
from synthesis import REF, SESSION, TAKES, controls, digest, render

DUETS = SESSION["duets"]
KEYS = [*TAKES, "midi", "piano", *DUETS]


def select(names):
    todo = set(KEYS if "all" in names else names)
    for duet, solo in DUETS.items():
        if duet in todo:
            todo.update((solo, "piano"))
    return [name for name in KEYS if name in todo]


def file_stem(key):
    if key == "midi":
        return "Creek-MIDI-2c69f10"
    if key == "piano":
        return "Creek-Piano"
    if key in DUETS:
        return {
            "duo": "Creek-V6.2-Duo",
            "v61-duo": "Creek-V6.1-Duo",
            "v60-duo": "Creek-V6-Duo",
        }[key]
    return TAKES[key]["output"]


def show(key, record):
    report = record["check"]
    print(
        f"{key:18} {report['status']:28} {record['lufs']:7.2f} LUFS  "
        f"{record['true_peak_db_x4']:6.2f} dBTP (4x)  {record['pcm24_sha256'][:12]}",
        flush=True,
    )


def json_write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def control_status(checks):
    bad = [name for name, value in REF["controls"].items() if checks.get(name) != value]
    if bad:
        print("Control hashes differ:", ", ".join(bad), file=sys.stderr)
    else:
        print(f"All {len(checks)} MIDI and motion hashes match.", flush=True)
    return not bad


def check_existing(folder):
    import master

    manifest = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    comparisons = {}
    score = folder / "performance"
    checks = {name: digest(score / name) for name in REF["controls"]}
    if checks != manifest["controls"]:
        raise ValueError("MIDI or control file changed after rendering")
    for key, old in manifest["tracks"].items():
        if key not in KEYS:
            raise ValueError("unknown track in report")
        wav = folder / (file_stem(key) + ".wav")
        info = master.measure(wav, key)
        if key not in DUETS:
            raw = folder / "raw" / (key + ".wav")
            master.read(raw, "FLOAT")
            info["raw_sha256"] = digest(raw)
        if any(info[k] != old[k] for k in info if k.endswith("_sha256")):
            raise ValueError(f"{key}: generated file changed after rendering")
        info["check"] = master.verdict(key, info)
        show(key, info)
        comparisons[key] = info
    return checks, comparisons


def generate(options, folder, cache):
    import listen
    import master

    todo = select(options.take)
    score = folder / "performance"
    raw = folder / "raw"
    raw.mkdir(parents=True)
    checks = controls(score)
    info = {
        "engine": options.engine,
        "erhu_revision": engine.ERHU
        if options.engine == "reference"
        else "working tree",
        "midi_revision": engine.MIDI
        if "midi" in todo and not options.motion_only
        else None,
        "piano_revision": engine.PIANO
        if "piano" in todo and not options.motion_only
        else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            k: version(k) for k in ["mido", "numpy", "scipy", "pyloudnorm", "soundfile"]
        },
        "sample_rate_hz": SESSION["sample_rate_hz"],
        "frames": SESSION["frames"],
        "controls": checks,
        "tracks": {},
    }
    if options.motion_only:
        json_write(folder / "report.json", info)
        return checks, {}
    paths = {}
    if any(key in TAKES for key in todo):
        paths["erhu"] = engine.build("perform", options.engine, cache, options.offline)
    if "piano" in todo:
        paths["piano"] = engine.build("piano", "reference", cache, options.offline)
    if "midi" in todo:
        paths["midi"] = engine.build("midi", "reference", cache, options.offline)
    info["rustc"] = subprocess.check_output(["rustc", "-Vv"], text=True).strip()
    if options.engine == "checkout" and (engine.ROOT / ".git").exists():
        info["checkout_commit"] = subprocess.check_output(
            ["git", "-C", str(engine.ROOT), "rev-parse", "HEAD"], text=True
        ).strip()

    def render_one(key):
        driver = paths["erhu" if key in TAKES else key]
        print(f"Rendering {key} ...", flush=True)
        return render(driver, key, score, raw / (key + ".wav"), cache)

    def finish(key, record, path):
        record["check"] = master.verdict(key, record)
        if options.mp3:
            master.encode(path, key)
            encoded = digest(path.with_suffix(".mp3"))
            expected = REF["tracks"][key].get("mp3_sha256")
            record["mp3"] = {
                "sha256": encoded,
                "matches_reference": encoded == expected if expected else None,
            }
        info["tracks"][key] = record
        show(key, record)

    # One measurement at a time limits memory use on small machines.
    singles = [k for k in todo if k not in DUETS]
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        for key, stats in zip(singles, pool.map(render_one, singles)):
            path = folder / (file_stem(key) + ".wav")
            stats.update(master.solo(raw / (key + ".wav"), path, key))
            finish(key, stats, path)
    for key in todo:
        if key in DUETS:
            path = folder / (file_stem(key) + ".wav")
            stats = master.duet(
                raw / (DUETS[key] + ".wav"), folder / "Creek-Piano.wav", path, key
            )
            finish(key, stats, path)
    json_write(folder / "report.json", info)
    listen.page(folder, [(k, file_stem(k), info["tracks"][k]) for k in todo])
    return checks, info["tracks"]


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--take",
        nargs="+",
        choices=[*KEYS, "all"],
        default=[SESSION["default"]],
        help="one or more takes (default: long-soft). 'all' includes piano.",
    )
    parser.add_argument(
        "--engine",
        choices=("reference", "checkout"),
        default="reference",
        help="original committed erhu core or current checkout",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="new output folder, defaults to target/erhu-creek/<selection>",
    )
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument(
        "--mp3", action="store_true", help="also encode 320 kb/s MP3 with FFmpeg"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require reference SHA-256 for every input and WAV",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="require cached Cargo crates and Git objects",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--motion-only",
        action="store_true",
        help="rebuild score, MIDI and motion without Cargo",
    )
    mode.add_argument(
        "--verify", action="store_true", help="remeasure an existing --out directory"
    )
    mode.add_argument(
        "--list", action="store_true", help="show take names and filenames"
    )
    opt = parser.parse_args()
    if opt.list:
        for k in KEYS:
            print(f"{k:18} {file_stem(k)}.wav")
        return 0
    if opt.offline:
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
        os.environ["CARGO_NET_OFFLINE"] = "true"
    if opt.mp3 and not shutil.which("ffmpeg"):
        parser.error("--mp3 requires ffmpeg with libmp3lame")
    base = engine.ROOT / "target" / "erhu-creek"
    label = "performance" if opt.motion_only else opt.engine + "-" + "-".join(opt.take)
    if len(label) > 75:
        label = opt.engine + "-selection"
    out = (opt.out or base / label).resolve()
    if opt.verify:
        checks, records = check_existing(out)
    else:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            parser.error(
                f"{out} is not empty. Use --verify or choose a new --out folder."
            )
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix="creek-") as stage:
            result = Path(stage) / "render"
            checks, records = generate(opt, result, base / "cache")
            if not out.exists():
                result.rename(out)
            else:
                for child in result.iterdir():
                    child.rename(out / child.name)
    exact = control_status(checks)
    print(f"Report: {out / 'report.json'}")
    if records:
        print(f"Listen: {out / 'index.html'}")
    status = {record["check"]["status"] for record in records.values()}
    if opt.strict and (not exact or status - {"exact"}):
        print("Strict reference check failed.", file=sys.stderr)
        return 1
    return 1 if "different" in status else 0


if __name__ == "__main__":
    try:
        sys.exit(run())
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Creek: {error}", file=sys.stderr)
        sys.exit(1)
