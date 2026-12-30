"""Fast reproducibility tests. No Rust build or external recordings required."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import motion
import numpy as np
from synthesis import FRAMES, INPUTS, REF, SESSION, TAKES, controls, environment

import master
import render


class Creek(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory()
        cls.folder = Path(cls.temp.name)
        with redirect_stdout(io.StringIO()):
            cls.hashes = controls(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def trace(self, name):
        x = np.fromfile(self.folder / (name + ".f64"), "<f8").reshape(-1, 8)
        self.assertEqual((len(x) - 1) * 48, FRAMES)
        self.assertTrue(np.isfinite(x).all())
        return x

    def test_score(self):
        data = json.loads((self.folder / "song-notes.json").read_text(encoding="utf-8"))
        notes = data["notes"]
        self.assertEqual((len(data["bars"]), len(notes)), (24, 179))
        self.assertEqual(len({n["bow"] for n in notes}), 62)
        self.assertEqual(np.count_nonzero(np.diff([n["string"] for n in notes])), 22)
        self.assertEqual(
            len(json.loads((self.folder / "silk1-shifts.json").read_text())["rows"]),
            103,
        )
        self.assertEqual(
            sum(
                r[1] == 1
                for r in json.loads((self.folder / "piano-events.json").read_text())
            ),
            211,
        )
        for part in ("song.mid", "piano.mid", "Creek-Duo.mid"):
            self.assertEqual(self.hashes[part], REF["controls"][part])

    def test_paired_comparisons(self):
        shared, separate, legato, long = [
            self.trace(s) for s in ("common62", "separate62", "silk1", "swell1")
        ]
        np.testing.assert_array_equal(shared[:, :3], separate[:, :3])
        np.testing.assert_array_equal(shared[:, :3], legato[:, :3])
        np.testing.assert_array_equal(legato[:, 3:], long[:, 3:])
        np.testing.assert_array_equal(legato[:, 3], legato[:, 4])
        self.assertFalse(np.array_equal(legato[:, 0], long[:, 0]))
        self.assertFalse(np.array_equal(shared[:, 3:], legato[:, 3:]))
        for key in ("long", "legato"):
            dry = TAKES[key + "-dry"]
            self.assertEqual(dry["room"], 0)
            self.assertEqual(dry["motion"], TAKES[key]["motion"])
            self.assertEqual(environment(dry), environment(TAKES[key]))
        self.assertEqual(TAKES["soft"]["motion"], TAKES["legato"]["motion"])
        self.assertEqual(TAKES["long-soft"]["motion"], TAKES["long"]["motion"])

    def test_physical_bow_limits(self):
        for name in {t["motion"] for t in TAKES.values()}:
            x = self.trace(name)
            position = SESSION["geometry"]["bow_start_m"] + x[:, 0].cumsum() * 0.001
            self.assertGreater(position.min(), 0.024)
            self.assertLess(position.max(), 0.711)
            self.assertTrue(np.isin(x[:, 7], (0.0, 1.0)).all())
            self.assertLess(np.max(np.abs(x[:, 1])), 1.35)
            self.assertTrue((x[:, 2:7] > 0).all())

    def test_reject_inherited_overrides(self):
        with patch.dict(
            os.environ,
            {
                "ERHU_CAPTURE": "stale",
                "ERHU_PLUCK": "1,0.8,1",
                "ERHU_STOP": "old",
                "ERHU_RAD": "old",
            },
        ):
            env = environment(TAKES["v61"])
            self.assertTrue(
                {"ERHU_CAPTURE", "ERHU_PLUCK", "ERHU_STOP", "ERHU_FELT"}.isdisjoint(env)
            )
            self.assertEqual(Path(env["ERHU_RAD"]), INPUTS / "seat1.json")
            self.assertEqual(
                environment(TAKES["legato"])["ERHU_STOP"], "0.00038,4.95,640.0"
            )

    def test_coverage(self):
        self.assertEqual(set(render.KEYS), set(REF["tracks"]))
        self.assertEqual(
            len(render.KEYS), len({render.file_stem(k) for k in render.KEYS})
        )
        self.assertEqual(set(render.select(["duo"])), {"duo", "legato", "piano"})
        for key, take in TAKES.items():
            for field in ("body", "radiation"):
                self.assertTrue((INPUTS / (take[field] + ".json")).is_file(), key)
            self.assertIn(take["motion"] + ".f64", self.hashes)
        ref = REF["tracks"]["long-soft"]
        self.assertEqual(master.verdict("long-soft", ref)["status"], "exact")
        alternate = dict(ref, pcm24_sha256="changed")
        self.assertNotEqual(master.verdict("long-soft", alternate)["status"], "exact")
        alternate["true_peak_db_x4"] += 1.0
        self.assertEqual(master.verdict("long-soft", alternate)["status"], "different")

    def test_measured_bow_profiles(self):
        fitted = motion.trends()
        original = json.loads((INPUTS / "archParameters.json").read_text())
        for name, parameters in fitted.items():
            np.testing.assert_allclose(
                parameters, original[name]["params"], atol=2.0e-5
            )


if __name__ == "__main__":
    unittest.main()
