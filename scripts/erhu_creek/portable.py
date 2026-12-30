#!/usr/bin/env python3
"""Pack locally rendered Creek takes into a single offline 16-bit FLAC player."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import listen
import master
import numpy as np
import render
import soundfile as sf
from engine import HERE
from synthesis import RATE, REF, digest

ARCHIVE = json.loads((HERE / "web_references.json").read_text(encoding="utf-8"))


def selection(available, page=None, picks=None):
    names = list(ARCHIVE["pages"][page].values()) if page else list(picks or available)
    if not names or not set(names).issubset(render.KEYS):
        raise ValueError("expected a render.py session with at least one known track")
    missing = [k for k in names if k not in available]
    if missing:
        raise ValueError("render the following takes first: " + " ".join(missing))
    return list(dict.fromkeys(names))


def encode(samples):
    mono = np.array_equal(samples[:, 0], samples[:, 1])
    buf = io.BytesIO()
    sf.write(
        buf, samples[:, 0] if mono else samples, RATE, format="FLAC", subtype="PCM_16"
    )
    return buf.getvalue()


def pack(folder, key, record, strict):
    stem = render.file_stem(key)
    wav = folder / (stem + ".wav")
    sha = digest(wav)
    if sha != record["pcm24_sha256"]:
        raise ValueError(f"{key}: WAV changed after rendering")
    source_match = sha == REF["tracks"][key]["pcm24_sha256"]
    # The original players converted the gain-adjusted floating-point solo
    # directly to FLAC. They loaded the already mastered piano from PCM24.
    if key in render.DUETS or key == "piano":
        data = master.read(wav, "PCM_24")
    else:
        raw = folder / "raw" / (key + ".wav")
        raw_hash = digest(raw)
        if raw_hash != record["raw_sha256"]:
            raise ValueError(f"{key}: raw WAV changed after rendering")
        source_match = source_match and raw_hash == REF["tracks"][key]["raw_sha256"]
        data = master.read(raw, "FLOAT")
    if key not in render.DUETS:
        master.level(data, master.target(key))
    payload = encode(data)
    del data
    flac_hash = hashlib.sha256(payload).hexdigest()
    reference = ARCHIVE["flac16_sha256"].get(key)
    if strict and (not source_match or reference not in (None, flac_hash)):
        raise ValueError(f"{key}: reference hash mismatch")
    check = "WAV exact" if source_match else "WAV differs"
    if reference:
        check += " / " + ("FLAC exact" if reference == flac_hash else "FLAC differs")
    else:
        check += " / no archived FLAC"
    x, sr = sf.read(io.BytesIO(payload), always_2d=True)
    if sr != RATE or len(x) != render.SESSION["frames"]:
        raise ValueError(f"{key}: invalid FLAC timing")
    # Dry copies encode a single channel. Report the same dual-mono level
    # convention as the original dry masters.
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    row = listen.track(key, stem + ".flac", x, record)
    row.update(
        hash=flac_hash,
        check=check,
        wavHash=sha,
        audio=base64.b64encode(payload).decode("ascii"),
        lufs=round(float(master.METER.integrated_loudness(x)), 5),
        peak=round(master.peak_db(x), 4),
    )
    print(f"{key:18} {check}  {flac_hash[:12]}", flush=True)
    return row


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="output directory previously written by render.py"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--take",
        nargs="+",
        choices=render.KEYS,
        help="ordered subset of rendered tracks",
    )
    group.add_argument(
        "--page",
        choices=ARCHIVE["pages"],
        help="select modeled takes from a historical listening page",
    )
    parser.add_argument("--out", type=Path, help="new standalone HTML file")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="require matching WAVs and any archived FLAC hashes",
    )
    opts = parser.parse_args()
    folder = opts.folder.resolve()
    out = (opts.out or folder / "Creek-Listen.html").resolve()
    if out.suffix.lower() != ".html" or out.exists():
        parser.error("choose an unused .html filename")
    record = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    tracks = record["tracks"]
    names = selection(tracks, opts.page, opts.take)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "index.html"
        listen.write(staged, (pack(folder, k, tracks[k], opts.strict) for k in names))
        staged.rename(out)
    print(f"Listen: {out}")


if __name__ == "__main__":
    try:
        run()
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Creek FLAC: {error}", file=sys.stderr)
        sys.exit(1)
