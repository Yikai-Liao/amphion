"""Offline performance and synthesis. One subprocess and one environment per take."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

from engine import HERE, MIDI

INPUTS = HERE / "inputs"
SESSION = json.loads((HERE / "takes.json").read_text(encoding="utf-8"))
TAKES = SESSION["takes"]
REF = json.loads((HERE / "references.json").read_text(encoding="utf-8"))
FRAMES = SESSION["frames"]
RATE = SESSION["sample_rate_hz"]


def digest(path: Path) -> str:
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def controls(folder: Path):
    """Derive all motion tables from the score. No dependency on absolute paths."""
    import parts
    from motion import Performance

    parts.write(folder)
    Performance(folder).generate()
    return {name: digest(folder / name) for name in REF["controls"]}


def environment(take):
    # Clear probe, pluck and geometry overrides before constructing an explicit session.
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("ERHU_")}
    cfg = {**SESSION["geometry"], **SESSION["profiles"][take["profile"]], **take}
    angle, distance, height = cfg["receiver"]
    env.update(
        ERHU_FROG=str(cfg["bow_start_m"]),
        ERHU_ANGLE=str(angle),
        ERHU_RANGE=str(distance),
        ERHU_HEIGHT=str(height),
        ERHU_SHEAR=str(cfg["axial_transfer"]),
        ERHU_WALL=str(cfg["wall_m"]),
        ERHU_RAD=str(INPUTS / (cfg["radiation"] + ".json")),
    )
    for key in ("foot", "felt", "stop", "hair"):
        if key in cfg:
            env["ERHU_" + key.upper()] = ",".join(map(str, cfg[key]))
    return env


def variant(source: Path, dest: Path, changes):
    """Keep the other preset values fixed for each soundbox experiment."""
    spec = json.loads(source.read_text(encoding="utf-8"))
    fixed = {row[0] for row in spec["params"]}
    if not changes or not fixed.issuperset(changes):
        raise ValueError(f"invalid soundbox parameter in {changes}")
    for row in spec["params"]:
        if row[0] in changes:
            row[1] = float(changes[row[0]])
    dest.write_text(
        json.dumps(spec, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return dest


def render(binary: Path, key: str, folder: Path, dest: Path, cache: Path):
    if key == "midi":
        preset = cache / MIDI[:12] / "data/presets/erhu_calibrated.json"
        cmd = [binary, folder / "erhu-events.txt", dest, preset]
        env = None
    elif key == "piano":
        cmd = [binary, folder / "piano-events.json", dest]
        env = None
    else:
        take = TAKES[key]
        trace = folder / (take["motion"] + ".f64")
        if trace.stat().st_size != ((FRAMES // 48) + 1) * 64:
            raise ValueError(f"wrong motion length in {trace.name}")
        body = INPUTS / (take["body"] + ".json")
        if "variant" in take:
            changes = SESSION["body_variants"][take["variant"]]
            body = variant(body, dest.with_suffix(".json"), changes)
        cmd = [binary, trace, dest, body, str(take["room"])]
        env = environment(take)
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, check=True)
    info = json.loads(result.stdout)
    if info["frames"] != FRAMES:
        raise ValueError(f"{key}: unexpected length")
    if key in TAKES:
        expected = FRAMES if take["room"] else 0
        if info["fdn_steps"] != expected:
            raise ValueError(f"{key}: unexpected room activity")
    info["raw_sha256"] = digest(dest)
    return info
