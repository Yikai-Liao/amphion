"""Build the offline drivers with Cargo. Never reset, patch or switch the checkout."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The second parent of the erhu merge, before the change to the FDN port angles.
ERHU = "e5c3ec350945d0fe10e6b0cc78337e006f7f58bb"
# The original accompaniment used a separate, older ConcertPiano build.
PIANO = "b27707d7d77a2c801a67ec59f59c11acb9d5cdd8"
MIDI = "2c69f10b0783e39cf4998cfe92ba14e0cef11658"
REVISIONS = {"perform": ERHU, "knock": ERHU, "piano": PIANO, "midi": MIDI}
SOURCES = ("crates/amphion-core/Cargo.toml", "crates/amphion-core/src", "data/presets")
CORE_WORKSPACE = """[workspace]
resolver = "3"
members = ["crates/amphion-core"]

[workspace.package]
edition = "2024"
license = "MIT OR Apache-2.0"
rust-version = "1.85"
"""


def copy_if_changed(path: Path, data: bytes):
    if not path.is_file() or path.read_bytes() != data:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


def pinned_source(sha: str, cache: Path, binary: str) -> Path:
    """Materialize exactly the committed core and its include_str! inputs, without media."""
    if sha not in REVISIONS.values():
        raise ValueError("unrecognized source revision")
    dst = cache / sha[:12]
    try:
        source = subprocess.run(
            ["git", "-C", str(ROOT), "archive", "--format=zip", sha, *SOURCES],
            capture_output=True,
            check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", b"").decode(errors="replace").strip()
        raise RuntimeError(
            f"Cannot read Amphion {sha} from Git. {detail}\n"
            "Use a normal clone with Git installed. For a shallow clone, run "
            "'git fetch --unshallow origin'. A source ZIP has no Git history. "
            "For erhu only, --engine checkout uses the current checkout instead."
        ) from error
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            name = entry.filename
            if not any(name == path or name.startswith(path + "/") for path in SOURCES):
                raise ValueError(f"unexpected archived path {name}")
            if not name.endswith((".rs", ".toml", ".json")):
                continue
            path = dst / name
            if not path.resolve().is_relative_to(dst.resolve()):
                raise ValueError(f"invalid archived path {name}")
            copy_if_changed(path, archive.read(entry))
    copy_if_changed(dst / "Cargo.toml", CORE_WORKSPACE.encode())
    driver = dst / "scripts" / HERE.name
    for rel in ("Cargo.toml", "Cargo.lock", f"src/bin/{binary}.rs"):
        copy_if_changed(driver / rel, (HERE / rel).read_bytes())
    return driver


def build(binary: str, mode: str, cache: Path, offline: bool = False) -> Path:
    if binary not in REVISIONS or mode not in ("reference", "checkout"):
        raise ValueError("invalid engine or driver")
    if not shutil.which("cargo"):
        raise RuntimeError(
            "Cargo is required. Install stable Rust with edition 2024 support."
        )
    if mode == "checkout" and binary == "perform":
        src, tag = HERE, "checkout"
    else:
        sha = REVISIONS[binary]
        src, tag = pinned_source(sha, cache, binary), sha[:12]
    cmd = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--bin",
        binary,
        "--manifest-path",
        str(src / "Cargo.toml"),
        "--message-format=json-render-diagnostics",
    ]
    if offline:
        cmd.append("--offline")
    env = dict(os.environ)
    env.setdefault("CARGO_BUILD_JOBS", "3")
    # Keep different revisions isolated, even if both have the same crate version.
    env["CARGO_TARGET_DIR"] = str(cache / "build" / tag)
    result = subprocess.run(cmd, cwd=src, env=env, stdout=subprocess.PIPE, check=True)
    artifacts = [json.loads(line) for line in result.stdout.splitlines()]
    paths = [
        Path(a["executable"])
        for a in artifacts
        if a.get("executable") and a["target"]["name"] == binary
    ]
    if len(paths) != 1 or not paths[0].is_file():
        raise RuntimeError(f"could not locate Cargo output for {binary}")
    return paths[0]
