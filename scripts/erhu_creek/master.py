"""A single constant gain per whole track, plus independent file and level checks."""

from __future__ import annotations

import itertools
import subprocess
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly
from synthesis import FRAMES, RATE, REF, SESSION, TAKES, digest

METER = pyln.Meter(RATE, filter_class="DeMan")
TITLES = {
    "long": "新运弓独奏",
    "long-dry": "新运弓干声",
    "long-soft": "新运弓柔和版",
    "long-soft-dry": "新运弓柔和干声",
    "soft": "柔和版独奏",
    "soft-dry": "柔和版干声",
    "legato": "连弓独奏",
    "legato-dry": "连弓干声",
    "v62": "二胡独奏",
    "v62-dry": "干声",
    "v61": "二胡独奏",
    "v61-dry": "干声",
    "v60": "二胡独奏",
    "v60-dry": "干声",
    "v60-duo": "二胡与钢琴",
    "duo": "二胡与钢琴",
    "v61-duo": "二胡与钢琴",
}
EXPERIMENT_TITLES = {
    "window-276": "后窗开口 27.60% 干声",
    "window-503": "后窗开口 50.34% 干声",
    "window-720": "后窗开口 72.00% 干声",
    "test-touch": "双峰试验 · 明亮干声",
    "test-seat1": "双峰试验 · 柔和干声",
}


def read(path: Path, subtype):
    info = sf.info(path)
    if (
        info.channels != 2
        or info.frames != FRAMES
        or info.samplerate != RATE
        or info.subtype != subtype
    ):
        raise ValueError(f"expected 48 kHz stereo {subtype}, {FRAMES} frames in {path}")
    x, _ = sf.read(path, always_2d=True)
    if not np.isfinite(x).all() or not np.any(x):
        raise ValueError(f"invalid signal in {path}")
    return x


def target(key):
    return SESSION["piano_lufs" if key == "piano" else "master_lufs"]


def level(x, goal):
    loud = float(METER.integrated_loudness(x))
    if not np.isfinite(loud):
        raise ValueError("non-finite loudness")
    x *= 10 ** ((goal - loud) / 20)
    return loud


def peak_db(x):
    # Overlap by 128 frames across chunk boundaries. For measurement only.
    peak = 0.0
    for i in range(0, len(x), RATE * 4):
        j = max(0, i - 128)
        block = resample_poly(x[j : i + RATE * 4 + 128], 4, 1, axis=0)
        peak = max(
            peak, float(np.max(abs(block[(i - j) * 4 : (i - j + RATE * 4) * 4])))
        )
    return float(20 * np.log10(peak))


def descriptor(x):
    # Retain coarse section levels and band energies for cross-platform diagnostics.
    # These measurements are never fed back to the synthesizer or the master.
    power = np.mean(x[: 85 * RATE].reshape(17, -1) ** 2, axis=1)
    block = 4096
    samples = x[: (len(x) // block) * block].reshape(-1, block, 2)[::2]
    window = np.hanning(block)
    density = np.sum(
        abs(np.fft.rfft(samples * window[None, :, None], axis=1)) ** 2, axis=(0, 2)
    )
    freq = np.fft.rfftfreq(block, 1 / RATE)
    bands = (90, 500, 1000, 2000, 4000, 8000, 16000)
    energy = [
        density[(freq >= low) & (freq < high)].sum()
        for low, high in itertools.pairwise(bands)
    ]

    def db(v):
        return (10 * np.log10(np.maximum(1.0e-20, v))).round(3).tolist()

    return {"section_db": db(power), "band_db": db(energy / np.sum(density))}


def measure(path, key):
    x = read(path, "PCM_24")
    if key in TAKES and not TAKES[key]["room"] and not np.array_equal(x[:, 0], x[:, 1]):
        raise ValueError(f"dry channels differ for {key}")
    loud = float(METER.integrated_loudness(x))
    peak = peak_db(x)
    if abs(loud - target(key)) > 0.05 or not np.isfinite(loud) or peak > -0.5:
        raise ValueError(
            f"{key}: loudness {loud:.3f} LUFS, estimated true peak {peak:.3f} dBTP"
        )
    return dict(
        pcm24_sha256=digest(path),
        lufs=round(loud, 5),
        true_peak_db_x4=round(peak, 4),
        **descriptor(x),
    )


def save(x, path, key):
    if not np.isfinite(x).all() or np.max(np.abs(x)) >= 1:
        raise ValueError(f"non-finite or clipping master: {key}")
    sf.write(path, x, RATE, subtype="PCM_24")
    return measure(path, key)


def solo(raw, wav, key):
    x = read(raw, "FLOAT")
    if key == "piano":
        # Only the piano tail gets this cosine taper, after the pedal lifts.
        n = round(0.36 * RATE)
        x[-n:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, n)))[:, None]
    before = level(x, target(key))
    info = save(x, wav, key)
    info["before_lufs"] = round(before, 6)
    info["gain_db"] = round(target(key) - before, 6)
    return info


def duet(erhu_raw, piano_master, wav, key):
    # Match the original session: erhu is still floating point at this step.
    y = read(erhu_raw, "FLOAT")
    x = read(piano_master, "PCM_24")
    level(y, target(key))
    level(x, target("piano"))
    y += x
    level(y, target(key))
    return save(y, wav, key)


def verdict(key, info):
    ref = REF["tracks"][key]
    matches = {
        field: info.get(field) == ref[field]
        for field in ("raw_sha256", "pcm24_sha256")
        if field in ref
    }
    errors = {}
    for field in ("section_db", "band_db"):
        if field in ref:
            errors[field] = round(
                float(np.max(abs(np.array(ref[field]) - info[field]))), 4
            )
    if "true_peak_db_x4" in ref:
        errors["peak_db"] = round(
            abs(ref["true_peak_db_x4"] - info["true_peak_db_x4"]), 4
        )
    if all(matches.values()):
        status = "exact"
    elif len(errors) == 3 and max(errors.values()) <= 0.5:
        status = "levels close, hash differs"
    else:
        status = "different"
    return {"status": status, "match": matches, "max_abs_delta": errors}


def encode(wav, key):
    rev = "6.1" if key.startswith("v61") else "6" if key.startswith("v60") else "6.2"
    title = EXPERIMENT_TITLES.get(key, f"V{rev} {TITLES.get(key, key)}")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav),
            "-map_metadata",
            "-1",
            "-metadata",
            f"title=溪桥暮归 · {title}",
            "-metadata",
            f"album=Amphion 二胡试音室 0{rev}",
            "-metadata",
            "artist=Amphion",
            "-ar",
            "48000",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            str(wav.with_suffix(".mp3")),
        ],
        check=True,
    )
