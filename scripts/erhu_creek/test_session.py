"""Fast reproducibility tests. No Rust build or external recordings required."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import master
import motion
import numpy as np
import portable
import render
import resonator
import soundfile as sf
from synthesis import FRAMES, INPUTS, REF, SESSION, TAKES, controls, environment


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

    def test_original_mp3_tags(self):
        for key, title, album in [
            ("v60-duo", "V6 二胡与钢琴", "06"),
            ("v61", "V6.1 二胡独奏", "06.1"),
            ("window-503", "后窗开口 50.34% 干声", "06.2"),
            ("test-seat1", "双峰试验 · 柔和干声", "06.2"),
        ]:
            with patch("master.subprocess.run") as run:
                master.encode(Path("take.wav"), key)
                args = run.call_args.args[0]
                self.assertIn("title=溪桥暮归 · " + title, args)
                self.assertIn("album=Amphion 二胡试音室 " + album, args)

    def test_archived_player_map(self):
        pages = portable.ARCHIVE["pages"]
        choices = [
            portable.selection(render.KEYS, key) for key in ("v60", "v61", "v62")
        ]
        self.assertEqual(list(map(len, choices)), [5, 9, 18])
        self.assertEqual(pages["v62"]["warm"], "long-soft")
        self.assertEqual(pages["v61"]["stage"], "v61")
        self.assertEqual(set().union(*choices), set(portable.ARCHIVE["flac16_sha256"]))
        with self.assertRaisesRegex(ValueError, "render the following"):
            portable.selection(["long-soft"], "v61")

    def test_embedded_flac_channels(self):
        mono = np.zeros((4800, 2))
        mono[0] = 0.5
        stereo = mono.copy()
        stereo[15, 1] = -0.25
        for samples, channels in [(mono, 1), (stereo, 2)]:
            data = portable.encode(samples)
            with sf.SoundFile(io.BytesIO(data)) as audio:
                self.assertEqual((audio.format, audio.subtype), ("FLAC", "PCM_16"))
                self.assertEqual((audio.samplerate, audio.channels), (48000, channels))
                np.testing.assert_array_equal(
                    audio.read(always_2d=True), samples[:, :channels]
                )

    def test_soundbox_comparisons(self):
        baseline = TAKES["long-dry"]
        # Identical dry audio, distinct ID3 titles for the two listening sets.
        control = REF["tracks"]["window-503"].copy()
        original = REF["tracks"]["long-dry"].copy()
        self.assertNotEqual(control.pop("mp3_sha256"), original.pop("mp3_sha256"))
        self.assertEqual(control, original)
        for name in (
            "window-276",
            "window-503",
            "window-720",
            "test-touch",
            "test-seat1",
        ):
            take = TAKES[name]
            self.assertEqual(take["motion"], baseline["motion"])
            self.assertEqual(take["body"], baseline["body"])
            self.assertEqual(take["room"], 0)
            if name.startswith("window"):
                self.assertEqual(environment(take), environment(baseline))
            if "variant" in take:
                changes = SESSION["body_variants"][take["variant"]]
                params = resonator.variant(
                    resonator.CLOUD, self.folder / (name + ".json"), changes
                )
                measured = dict(
                    json.loads(params.read_text(encoding="utf-8"))["params"]
                )
                self.assertEqual(measured, {**resonator.SPECS, **changes})
        with self.assertRaises(ValueError):
            resonator.variant(resonator.CLOUD, self.folder / "bad.json", {"unknown": 0})

    def test_impulse_delays_and_polarity(self):
        prefix = self.folder / "test-impulse"
        taps = np.zeros((2, 88))
        taps[0, 0], taps[1, 80] = 1, -2
        desc = {
            "front": taps.ravel().tolist(),
            "rear": [3],
            "delay": 2,
            "fs": 48000,
            "gain": 0.5,
        }
        prefix.with_suffix(".json").write_text(json.dumps(desc), encoding="utf-8")
        state = np.zeros((5, 89), dtype="<f8")
        state[0, [0, 80, 88]] = 1
        state.tofile(prefix.with_suffix(".f64"))
        pressure = resonator.split_pressure(prefix)
        expected = np.array([[1, 0, 0], [-1, -2, 0], [0, 2, 3], [0, 0, -3], [0, 0, 0]])
        np.testing.assert_array_equal(pressure, 24000 * expected)

    def test_single_stroke_controls(self):
        self.assertEqual(resonator.sweep_motion().shape, (24 * 860 + 1, 8))
        for key in motion.NAMES:
            trace = resonator.stroke(key)
            ref = resonator.MEASURED["strokes"][f"main-{key}"]
            self.assertEqual(trace.shape, (ref["duration_ms"] + 1, 8))
            self.assertTrue(np.isfinite(trace).all())
            np.testing.assert_array_equal(trace[:, 3], trace[:, 4])
            self.assertLess(float(np.max(abs(trace[:, 1]))), 1.35)

    def test_measured_bow_profiles(self):
        path = self.folder / "archParameters.json"
        motion.trends(path)
        fitted = json.loads(path.read_text())
        original = json.loads((INPUTS / "archParameters.json").read_text())
        self.assertTrue(motion.same_bow_profiles(fitted, original))
        fitted["quick"]["params"][1] = 0.35
        self.assertTrue(motion.same_bow_profiles(fitted, original))
        fitted["slow"]["params"][1] = 0.25
        self.assertFalse(motion.same_bow_profiles(fitted, original))


if __name__ == "__main__":
    unittest.main()
