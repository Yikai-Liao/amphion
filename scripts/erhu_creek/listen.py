"""Create a file:// listening desk using only this run's PCM files."""

import json

import numpy as np
import soundfile as sf
from engine import HERE


def page(folder, tracks):
    data = []
    for key, stem, stats in tracks:
        path = folder / (stem + ".wav")
        mono, _ = sf.read(path, dtype="float32", always_2d=True)
        peak = np.max(np.abs(mono), axis=1)
        envelope = [
            round(float(np.max(block)), 4) for block in np.array_split(peak, 420)
        ]
        data.append(
            {
                "key": key,
                "path": path.name,
                "lufs": stats["lufs"],
                "peak": stats["true_peak_db_x4"],
                "hash": stats["pcm24_sha256"],
                "check": stats["check"]["status"],
                "wave": envelope,
            }
        )
    template = (HERE / "player.html").read_text(encoding="utf-8")
    encoded = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (folder / "index.html").write_text(
        template.replace("__TRACKS__", encoded), encoding="utf-8"
    )
