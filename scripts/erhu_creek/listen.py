"""Create a file:// listening desk using only this run's audio."""

import json

import numpy as np
import soundfile as sf
from engine import HERE


def track(key, name, samples, stats):
    peak = np.max(np.abs(samples), axis=1)
    envelope = [round(float(np.max(block)), 4) for block in np.array_split(peak, 420)]
    return {
        "key": key,
        "path": name,
        "lufs": stats["lufs"],
        "peak": stats["true_peak_db_x4"],
        "hash": stats["pcm24_sha256"],
        "check": stats["check"]["status"],
        "wave": envelope,
    }


def write(target, rows):
    template = (HERE / "player.html").read_text(encoding="utf-8")
    before, marker, after = template.partition("__TRACKS__")
    if not marker:
        raise ValueError("missing player template marker")
    # At most one encoded track in flight when packing a large listening session.
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(before + "[")
        for index, row in enumerate(rows):
            if index:
                stream.write(",")
            stream.write(
                json.dumps(row, separators=(",", ":"), allow_nan=False).replace(
                    "<", "\\u003c"
                )
            )
        stream.write("]" + after)


def page(folder, tracks):
    def rows():
        for key, stem, stats in tracks:
            path = folder / (stem + ".wav")
            samples, _ = sf.read(path, dtype="float32", always_2d=True)
            yield track(key, path.name, samples, stats)

    write(folder / "index.html", rows())
