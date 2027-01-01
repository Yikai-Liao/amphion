"""Compile the Creek score into mechanical controls at 1 kHz, before audio synthesis."""

import itertools
import json
import shutil
from math import cos, pi, sin
from pathlib import Path

import mido
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import LinearConstraint, least_squares, minimize
from score import GESTURES

INPUTS = Path(__file__).resolve().parent / "inputs"


def hz(k):
    return 440.0 * 2 ** ((k - 69) / 12)


L = 0.42
T0 = np.array([51.68, 51.50])
Z = T0 / (2 * L * np.array([hz(62), hz(69)]))
TICK = 1000


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return (3.0 - 2.0 * t) * t * t


def playload(v, beta, length, s, eta=0.275):
    b = np.clip(beta * L / length, 0.045, 0.24)
    return np.clip(eta * 2 * Z[s] * (np.abs(v) + 0.03) / (b * 0.76), 0.0, 1.35)


def strokes(target, edge=0.025, limit=0.710):
    # Joint constrained least-squares over endpoints. The wrist never teleports at a bar line.
    n = len(target)
    direction = (-1.0) ** np.arange(n)
    M = np.diff(np.eye(n + 1), axis=0) * direction[:, None]
    weights = 1.0 / np.maximum(0.085, target) ** 1.6

    def objective(p):
        delta = M @ p - target
        return 0.5 * np.dot(weights * delta, delta) + 0.004 * np.sum((p - 0.35) ** 2)

    def grad(p):
        return M.T @ ((M @ p - target) * weights) + 0.008 * (p - 0.35)

    r = minimize(
        objective,
        np.where(np.arange(n + 1) % 2, 0.59, 0.12),
        jac=grad,
        bounds=[(edge, limit)] * (n + 1),
        constraints=[LinearConstraint(M, 0.033, limit - edge)],
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 350},
    )
    if not r.success:
        raise ValueError(r.message)
    return r.x


def shift_shape(start, travel, n, prev, marked):
    # 10-90 % travel / ms versus interval in semitones. Coefficients from
    # single-gesture slide duration fits; do not infer a musical tempo.
    d = n["dur"]
    if not marked or abs(start) < 0.46 or d < 0.25 or n["open"]:
        return None
    if prev and prev["string"] == n["string"] and prev["bow"] == n["bow"]:
        interval = n["key"] - prev["key"]
        if (
            1 <= abs(interval) <= 3
            and interval * start < 0
            and abs(start) > 0.62 * abs(interval)
        ):
            start = -float(interval)
    slope, off = (16.10449, 93.9204) if start < 0 else (14.72742, 85.87143)
    desired = (off + slope * max(1.6, abs(start))) * 0.001
    # Short grace notes are local finger landings, not whole-arm shifts.
    scale = min(1.0, abs(start) / 1.65) ** 0.56
    desired *= scale
    # For cubic smoothstep the 10-90 % span occupies 60.84 % of the ramp.
    ramp = np.clip(desired / 0.6084, 0.05, min(0.48 * d, 0.326))
    return start, ramp


def group(key):
    return (
        "open_D"
        if key == 62
        else "A4"
        if key == 69
        else "inner_stopped"
        if key < 69
        else "upper_stopped"
    )


def observed():
    measurements = json.loads((INPUTS / "real-tail.json").read_text())
    groups = {}
    for row in measurements:
        d = row["full"]
        if d and d["fit"] >= 0.86 and d["margin"] >= 25 and d["end_db"] <= -27:
            groups.setdefault(row["group"], []).append(
                (d["ms"] / (d["start_ms"] + d["ms"]), d["ms"] * 0.001)
            )
    return {k: np.median(v, 0) for k, v in groups.items()}


PEG = T0 * 2.0 ** (np.array([-10.0, -11.0]) / 600.0)


def rim(x, center=0.043, delta=0.30, grip=1.0, factor=1.0, outer=None):
    x = x.copy()
    if outer is None:
        outer = center
    to_outer = gaussian_filter1d((x[:, 1] < 0.0).astype(float), 24.0)
    sign = x[:, 1] > 0
    # Preserve the tilt displacement about the nominal edge. A narrower
    # ribbon and less wrist tilt reduce its excursion.
    prev = x[:, 2].copy()
    c = center + (outer - center) * to_outer
    rest = 0.106 * 0.42 - 0.001 * 0.42 * to_outer
    x[:, 2] = c + delta * (prev - rest)
    # Same ratio of load to the Schelleng estimate on every note of
    # the same string, with unchanged timing of zero crossings.
    x[:, 1] *= prev / x[:, 2] * np.where(sign, grip, factor)
    assert abs(x[:, 1]).max() < 1.35 and np.isfinite(x).all()
    return x


G = {"center": 0.043, "delta": 0.30, "grip": 0.88, "factor": 1.06}

CODES = {62: 1, 64: 10, 67: 12, 69: 2, 74: 16, 76: 17, 79: 19}
NAMES = {k: f"detache_p_{n:03d}" for k, n in CODES.items()}


def shape(u, p):
    a, r, b, w, m = p
    return (1 - a * (1 - smooth(u / r))) * np.exp(
        -m * np.maximum(0.0, (u - b) / (1 - b)) ** w
    )


RISE_MIN, RISE_MAX = 0.21, 0.55


def same_bow_profiles(fitted, archived):
    """Compare measured statistics and all identifiable parameters at recorded precision."""

    def canonical(rows):
        result = {}
        for name, row in rows.items():
            a, rise, knee, power, mass = row["params"]
            # In shape(), zero attack cancels the entire rise term. Different
            # least-squares backends can then return any admissible rise time.
            if a == 0 and RISE_MIN <= rise <= RISE_MAX:
                rise = None
            result[name] = {**row, "params": [a, rise, knee, power, mass]}
        return result

    return canonical(fitted) == canonical(archived)


def trends(save=None):
    data = json.loads((INPUTS / "arc-dynamics.json").read_text())
    u = (np.arange(20) + 0.5) / 20.0
    out = {}
    for g in ["slow", "long", "quick", "middle"]:
        rows = [
            r for k, r in data.items() if k not in NAMES.values() and r["group"] == g
        ]
        ref = np.median([r["parts"] for r in rows], 0)

        # First acceleration and final unloading are separate from the gross
        # movement. Fit from 7.5% to 92.5% of an isolated stroke.
        def err(p, ref=ref):
            z = 20 * np.log10(shape(u, p))
            z -= np.median(z[5:10])
            return z[1:-1] - ref[1:-1]

        result = least_squares(
            err,
            [0.36, 0.35, 0.415, 2.0, 2.8],
            bounds=(
                [0.0, RISE_MIN, 0.32, 1.35, 1.45],
                [0.66, RISE_MAX, 0.61, 3.1, 4.1],
            ),
        )
        p = result.x.round(5).tolist()
        out[g] = {
            "n": len(rows),
            "db": ref.round(2).tolist(),
            "params": p,
            "mae": round(float(np.mean(abs(err(p)))), 3),
        }
    if save:
        save.write_text(json.dumps(out, indent=1))
    return {k: v["params"] for k, v in out.items()}


class Performance:
    """Per-score state. No audio, network or environment settings enter this stage."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.notes = json.loads(
            (folder / "song-notes.json").read_text(encoding="utf-8")
        )["notes"]
        self.groups = [
            list(g) for _, g in itertools.groupby(self.notes, lambda n: n["bow"])
        ]
        self.time = np.arange(round((self.notes[-1]["end"] + 2.0) * TICK) + 1) / TICK

    def midi_lanes(self):
        controls = {11: [], 74: [], 128: []}
        t = 0
        for msg in mido.MidiFile(self.folder / "song.mid"):
            t += msg.time
            if msg.type == "control_change" and msg.control in [11, 74]:
                controls[msg.control].append((t, msg.value))
            if msg.type == "aftertouch":
                controls[128].append((t, msg.value))

        def lane(key):
            a = np.array(controls[key])
            return np.interp(self.time, a[:, 0], a[:, 1]) / 127.0

        return lane(11), lane(74), lane(128)

    def segment(self, i):
        g = self.groups[i]
        start = g[0]["at"]
        if i > 0 and start - self.groups[i - 1][-1]["end"] < 0.075:
            start = (start + self.groups[i - 1][-1]["end"]) * 0.5
        finish = g[-1]["end"]
        if i + 1 < len(self.groups) and self.groups[i + 1][0]["at"] - finish < 0.075:
            finish = (finish + self.groups[i + 1][0]["at"]) * 0.5
        return round(TICK * start), round(TICK * finish)

    def fingers(
        self,
        level=1.0,
        peg=(-12.0, -8.0),
        press_share=0.32,
        art=1.0,
        player=0.0,
        slide=0.0,
    ):
        """Left hand rolling position and pressing tension are separate. Open strings have neither."""
        t = self.time
        pitch = np.zeros((len(t), 2))
        pressure = np.zeros_like(pitch)
        active = np.zeros_like(t)
        last = 0.0
        strokes_by_hand = [-1, -1]
        for j, n in enumerate(self.notes):
            prev = self.notes[j - 1] if j else {}
            nxt = self.notes[j + 1] if j + 1 < len(self.notes) else {}
            s, k, d = n["string"], n["key"], n["dur"]
            a = round(n["at"] * TICK)
            b = round(n["end"] * TICK)
            low = [62, 69][s]
            first = not prev or prev["bow"] != n["bow"]
            across = prev and prev["string"] != s
            delta = k - prev.get("key", k)
            start, travel, wait, width, exit = GESTURES.get(
                (n["bar"], n["n"]),
                (
                    -0.075 * np.clip(delta, -3, 3) if not first else -0.076,
                    min(0.048, 0.20 * d),
                    min(0.156, 0.33 * d),
                    0.17 * smooth((d - 0.20) / 0.35),
                    -0.025,
                ),
            )
            marked = (n["bar"], n["n"]) in GESTURES
            # A smooth shift is a conscious gesture. An unmarked finger landing is local.
            if art and (not marked or d < 0.175):
                start *= 0.42
                travel = min(travel, 0.042)
            elif art and marked:
                start *= 0.78 if n["bar"] in (1, 2, 9, 11, 12, 15, 16, 21, 22) else 0.93
                travel *= 0.90
            if n["open"]:
                start = width = exit = 0.0
            if slide:
                shift = shift_shape(start, travel, n, prev, marked)
                if shift is not None:
                    start = (1.0 - slide) * start + slide * shift[0]
                    travel += (shift[1] - travel) * slide
            if d < 0.205:
                width = 0.0
            # Pressure is never represented by a negative pull on a stopped string.
            # The light initial fretless stop has some tension and a correspondingly longer string.
            u = np.arange(b - a) / TICK
            r = u / d
            main = width > 0.2 and d > 0.69
            span = width * (1.27 if main else 0.90) * level
            # Late vibrato on the response and return, continuous rolling at the climax.
            late = (n["bar"], n["n"]) in {
                (1, 4),
                (2, 1),
                (4, 1),
                (8, 1),
                (17, 4),
                (20, 4),
                (23, 3),
            }
            if player:
                if late and main:
                    wait = min(0.96, 0.31 * d)
                    span = min(0.375, span)
                if not main and not marked:
                    span *= 0.54
                if main and not late:
                    wait = min(wait, 0.185)
            rise = min(0.31, d * 0.38)
            fall = min(0.236 if n["last"] else 0.148, d * 0.34)
            depth = smooth((u - wait) / rise) * smooth((d - u) / fall)
            if main and d > 1.18:
                # Two hand impulses over a long note, a relaxed middle and a tapered release.
                depth *= 0.82 + 0.19 * np.cos(2 * pi * (r - 0.37) * 2.12)
            elif main:
                depth *= 0.84 + 0.16 * np.sin(pi * r)
            else:
                depth *= 0.87
            # Recorded erhu vibratos in Yang et al. average 6.18 Hz. Phrase starts can be slower.
            rate = (
                5.53
                + 0.19 * cos(0.92 * j)
                + (0.68 + 0.14 * sin(0.7 * j)) * smooth((u - wait) / 0.42)
                + 0.12 * np.sin(pi * r * 2.3)
            )
            if player:
                # ErhuPT isolated rolls and delayed vibratos stay slower than the
                # six-player recordings of long embellished notes. Use both
                # ranges in this score, with the faster hand near the climax.
                seed = 4.66 + 0.21 * cos(0.67 * j) + 0.09 * sin(j)
                crest = (
                    5.02 if late else (6.25 if n["bar"] in (6, 18, 19, 20) else 5.52)
                )
                observed = seed + (crest - seed) * smooth(
                    (u - wait) / min(0.64, 0.52 * d)
                )
                observed += 0.14 * np.sin(pi * r * 2.4 + 0.70 * j) - 0.29 * smooth(
                    (u - 0.74 * d) / (0.26 * d)
                )
                rate = (1.0 - player) * rate + player * observed
            phase = last + 2 * pi * np.cumsum(rate) / TICK
            last = phase[-1]
            press = (
                press_share * (0.78 + 0.23 * sin(n["bar"] * 0.68))
                if main
                else press_share * 0.47
            )
            # Position rolls either way. Loading increases the effective tension on the unsupported string.
            cycle = np.sin(phase)
            if player and main:
                # A pressing finger spends a little more time at the loaded part of the roll.
                cycle += player * (
                    0.046 * np.cos(2 * phase + 1.4) + 0.025 * np.sin(3 * phase + 0.4)
                )
            roll = (
                span * depth * (1.0 - press) * (cycle + 0.075 * np.sin(2 * phase - 0.3))
            )
            load = (
                span
                * depth
                * press
                * (np.sin(phase + 0.37) - 0.21 * np.cos(2 * phase + 0.74))
            )
            glide = start * (1.0 - smooth(u / min(travel, 0.56 * d))) + exit * smooth(
                (u - d + min(0.19, 0.3 * d)) / min(0.19, 0.3 * d)
            )
            settle = (
                0.0
                if n["open"]
                else 0.028 * sin(0.71 * j) * np.sin(pi * r)
                + 0.026 * (1 - smooth(u / 0.098)) * np.sign(delta)
            )
            base_load = 0 if n["open"] else 0.10 + 0.12 * depth
            # base_load is countered by finger placement, while the cyclic pressure changes pitch.
            stopped = k - low + glide + roll + settle - base_load
            press_pitch = base_load + load
            lead = 0.0 if first or across else min(0.005 if art else 0.011, d * 0.088)
            first_key = max(0, a - round(lead * TICK))
            if first and not across and prev:
                first_key = max(round(TICK * prev["end"]), a - (15 if art else 10))
            if across or j == 0:
                first_key = max(0, a - 35)
            # A 1-30 ms gap must not open the string between legato notes.
            # Prepare the arriving finger before moving the bow across. Leave
            # the previous one briefly stopped so the outgoing string can ring.
            before = strokes_by_hand[s]
            if art:
                if before > 0 and first_key > before:
                    stop = min(first_key, before + 130)
                    pitch[before:stop, s] = pitch[before - 1, s]
                    pressure[before:stop, s] = pressure[before - 1, s]
                release = b
            else:
                release = (
                    min(len(t), b + 95)
                    if not nxt or nxt["string"] != s or nxt["at"] - n["end"] > 0.1
                    else b
                )
            strokes_by_hand[s] = b
            sl = slice(first_key, release)
            ix = np.clip(np.arange(first_key, release) - a, 0, b - a - 1)
            pitch[sl, s] = np.maximum(0.0, stopped[ix])
            pressure[sl, s] = np.maximum(0.0, np.broadcast_to(press_pitch, u.shape)[ix])
            active[a:] = s
        for s in range(2):
            before = strokes_by_hand[s]
            if art:
                pitch[before : before + 130, s] = pitch[before - 1, s]
                pressure[before : before + 130, s] = pressure[before - 1, s]
            else:
                pitch[:, s] = gaussian_filter1d(pitch[:, s], 4.5)
            pressure[:, s] = gaussian_filter1d(pressure[:, s], 4.7 if art else 5.3)
        length = np.minimum(L, L / 2 ** (pitch / 12))
        tension = T0 * 2 ** ((np.array(peg)[None, :] * 0.01 + pressure) / 6)
        return length, tension, active.astype(int)

    def plan(
        self,
        name="first",
        speed=0.234,
        boost=1.26,
        grip=(0.275, 0.365),
        contact=(0.080, 0.076),
        level=1.0,
        peg=(-12.0, -8.0),
        press_share=0.32,
        art=0.0,
        touch=0.0,
        player=0.0,
        slide=0.0,
        transfer=None,
        roll_ms=None,
        release=None,
    ):
        t = self.time
        expr, place, push = self.midi_lanes()
        length, tension, active = self.fingers(
            level, peg, press_share, art, player, slide
        )
        vel = np.zeros_like(t)
        load = np.zeros_like(t)
        damp = np.zeros_like(t)
        nv = np.zeros_like(t)
        phrase = np.ones_like(t)
        bite = np.zeros_like(t)
        for j, n in enumerate(self.notes):
            a = round(n["at"] * TICK)
            b = round(n["end"] * TICK)
            nv[a:] = n["velocity"] / 85.0
            u = t[a:b] - n["at"]
            d = n["dur"]
            r = u / d
            fresh = j == 0 or self.notes[j - 1]["bow"] != n["bow"]
            # Small hand acceleration on articulated strokes and a slower redistribution
            # of bow on long notes. Independence of short strokes and vibrato matters.
            frac = smooth((d - 0.22) / 0.60)
            arc = (
                0.88 + 0.24 * np.sin(pi * r) ** 2 + 0.06 * np.sin(2 * pi * r + 0.77 * j)
            )
            phrase[a:b] += art * (
                frac * (arc - 1.0)
                + 0.12 * (1.0 - frac) * np.exp(-(((u - 0.053) / 0.051) ** 2))
            )
            if player:
                # Release arm weight towards the tip, then renew it where the left hand rolls.
                if n["open"] and d > 1.4:
                    arc2 = (
                        0.89
                        + 0.19 * np.sin(pi * r + 0.17)
                        + 0.075 * np.cos(3.8 * pi * r + 0.51)
                    )
                elif d > 0.8:
                    late = (n["bar"], n["n"]) in {
                        (1, 4),
                        (2, 1),
                        (4, 1),
                        (8, 1),
                        (17, 4),
                        (20, 4),
                        (23, 3),
                    }
                    summit = 0.65 if late else 0.43 + 0.1 * sin(j * 0.66)
                    arc2 = (
                        0.84
                        + 0.33 * np.exp(-(((r - summit) / 0.225) ** 2))
                        - 0.086 * np.exp(-(((r - 0.14) / 0.11) ** 2))
                    )
                else:
                    arc2 = (
                        1.0
                        - 0.065 * np.exp(-(((u - 0.008) / 0.016) ** 2))
                        + 0.07 * np.exp(-(((u - 0.082) / 0.06) ** 2))
                    )
                phrase[a:b] *= (1.0 - player) + player * arc2
            if slide:
                stroke = GESTURES.get((n["bar"], n["n"]))
                if stroke and not n["open"] and d >= 0.25 and abs(stroke[0]) > 0.5:
                    start = stroke[0]
                    # The arm slightly releases weight during a slide, and
                    # regains it near the landing. Act at the bow, before friction.
                    window = min(0.46 * d, 0.21, 0.132 * abs(start) ** 0.65)
                    moving = np.sin(np.pi * np.clip(u / window, 0.0, 1.0)) ** 2
                    phrase[a:b] *= (
                        1.0 - slide * (0.095 if start < 0 else 0.165) * moving
                    )
                    phrase[a:b] *= 1.0 + slide * 0.057 * np.exp(
                        -(((u - window - 0.038) / 0.075) ** 2)
                    )
            bite[a:b] = art * (
                (0.30 if fresh else 0.06)
                * np.exp(-(((u - 0.017) / (0.033 if fresh else 0.014)) ** 2))
                - 0.085 * frac * np.sin(2 * pi * r + 0.56 * j)
            )
        intensity = gaussian_filter1d(nv, 32.0) * gaussian_filter1d(expr, 26.0) / 0.78
        # A change in fingering need not be a new stroke. Move continuously within the written slur.
        path = np.zeros_like(t)
        body = np.where(active, boost, 1.0)
        desired = (
            speed
            * (0.23 + 0.77 * intensity)
            * gaussian_filter1d(body, 42.0)
            * gaussian_filter1d(phrase, 16.0)
        )
        start_end = [self.segment(i) for i in range(len(self.groups))]
        if touch:
            desired *= np.clip((intensity + 0.12) ** (0.46 * touch), 0.69, 1.20)
        if transfer is not None:
            # At a simultaneous string change and reversal roll the hand at the
            # actual bow turnaround. The first note in the score starts a few ms
            # later. Crossings within a single stroke do not reverse the bow.
            for i, (a, b) in enumerate(start_end):
                if not i:
                    continue
                g0 = self.groups[i][0]
                prev = self.groups[i - 1][-1]
                if g0["string"] == prev["string"] or g0["at"] - prev["end"] > 0.075:
                    continue
                hit = round(g0["at"] * TICK)
                zero = a + round(transfer * TICK)
                if zero < hit:
                    active[zero:hit] = g0["string"]
                elif zero > hit:
                    active[hit:zero] = prev["string"]
        target = []
        for i, (a, b) in enumerate(start_end):
            g = self.groups[i]
            d = (b - a) / TICK
            u = np.arange(b - a) / TICK
            fresh = not i or g[0]["at"] - self.groups[i - 1][-1]["end"] > 0.10
            finish = g[-1]["last"]
            rise = min(0.26 * d, 0.101 if fresh else (0.058 if d > 0.92 else 0.038))
            fall = min(0.32 * d, 0.125 if finish else (0.044 if d > 0.87 else 0.032))
            if art:
                rise = min(0.28 * d, 0.072 if fresh else (0.046 if d > 0.94 else 0.028))
                fall = min(0.3 * d, 0.151 if finish else (0.032 if d > 0.9 else 0.022))
            if touch:
                # Slow stroke force and velocity have independent rise times. A fast
                # connected reversal retains some load even at zero stick speed.
                rise = min(
                    0.42 * d,
                    (0.172 + 0.04 * cos(i * 2.37))
                    if fresh
                    else (0.055 if d > 0.87 else 0.029),
                )
                fall = min(0.30 * d, 0.209 if finish else (0.049 if d > 0.9 else 0.024))
                if finish and release:
                    # Duration of the motion, not a fade on the sound. The target
                    # is an observed fraction of the last note, capped by its duration.
                    q = release(g[-1])
                    fall = min(0.82 * g[-1]["dur"], 0.66 * d, max(0.10, q))
                if player:
                    # Accent strength affects how early load and speed meet.
                    dyn = smooth((g[0]["velocity"] - 67) / 31.0)
                    if fresh:
                        rise = min(0.43 * d, (0.200 - 0.128 * dyn))
                    else:
                        rise = min(0.23 * d, 0.059 - 0.030 * dyn)
                sweep = 0.065 * np.sin(pi * u / d) + 0.074 * np.sin(
                    pi * (u / d * 2 + 0.32 + 0.42 * cos(i))
                )
                # A gentle catch followed by a longer push; a lifted bow needs time
                # to regain contact, while a connected reversal is much quicker.
                attack = (
                    (0.20 * smooth(u / 0.044) + 0.80 * smooth(u / rise))
                    if fresh
                    else smooth(u / rise)
                )
                envelope = attack * smooth((d - u) / fall) * (1.0 + touch * sweep)
                if fresh:
                    envelope *= 0.65 + 0.35 * smooth(u / min(0.48, 0.50 * d))
                if player and not finish:
                    envelope *= (
                        1.0
                        + 0.12 * np.exp(-(((u - min(0.108, 0.28 * d)) / 0.084) ** 2))
                        - 0.06 * np.sin(pi * u / d)
                    )
                if player and i == len(self.groups) - 1 and not release:
                    # Restrain the end of the last open string at the hand.
                    envelope *= (0.93 + 0.09 * np.cos(2.0 * pi * u / d - 0.8)) * (
                        1.0 - 0.21 * smooth((u - 0.65 * d) / (0.34 * d))
                    )
                portion = desired[a:b] * envelope
            else:
                portion = desired[a:b] * smooth(u / rise) * smooth((d - u) / fall)
            vel[a:b] = portion
            target.append(portion.sum() / TICK)
            # Hands start loading slightly ahead of motion and release later at a connected bow reversal.
            load[a:b] = smooth(u / (0.020 if art else 0.042)) if fresh else 1.0
            if finish:
                # Load releases after the stick starts slowing. Preserve the
                # contact until the slower edge of the bow leaves the string.
                letting = (
                    min(0.095, d * 0.21)
                    if not release
                    else max(0.062, min(0.34, fall * 0.33))
                )
                load[a:b] *= smooth((d - u) / letting)
            if finish:
                damp[
                    b + 20 : (
                        start_end[i + 1][0] - 12 if i + 1 < len(self.groups) else len(t)
                    )
                ] = 1.0
        positions = strokes(np.array(target))
        stats = []
        for i, (a, b) in enumerate(start_end):
            segment_m = positions[i + 1] - positions[i]
            vel[a:b] *= segment_m / target[i]
            stats.append(
                {
                    "i": i + 1,
                    "a": a,
                    "b": b,
                    "start_m": round(positions[i], 5),
                    "end_m": round(positions[i + 1], 5),
                    "peak_ms": round(max(abs(vel[a:b])), 4),
                    "n": len(self.groups[i]),
                    "bar": self.groups[i][0]["bar"],
                }
            )
        path[:] = positions[0] + np.cumsum(vel) / TICK
        # Tilt is bounded. Hair rides along the rim rather than ranging over the vibrating length.
        beta = (
            gaussian_filter1d(np.choose(active, contact), 44.0)
            + 0.0055 * (0.48 - gaussian_filter1d(place, 34.0))
            + 0.0028 * (path - 0.32)
        )
        # The normal-load transfer changes sign through zero when the bow moves to the other string.
        # The bow's along-hair velocity stays continuous, including through an inner/outer crossing.
        rolling_speed = gaussian_filter1d(abs(vel), 14.0)
        eta = np.choose(active, grip) * (
            1.0 + 0.15 * (gaussian_filter1d(push, 22.0) - 0.44)
        )
        eta *= 1.0 + gaussian_filter1d(bite, 10.0)
        if touch:
            rolling_speed = 0.60 * rolling_speed + 0.40 * gaussian_filter1d(
                abs(vel), 51.0
            )
            eta *= np.clip(
                1.0 + touch * (0.07 - 0.13 * smooth((rolling_speed - 0.16) / 0.18)),
                0.65,
                1.45,
            )
        if player:
            # Small tilt at the ends as the wrist rolls. The touch point
            # remains confined to the same region above the bridge.
            beta += player * 0.0024 * (np.cos(np.pi * (path - 0.025) / 0.685))
            eta *= 1.0 + 0.065 * player * np.sin(2.0 * np.pi * path / 0.685 + 0.46)
        delta = (1 - 2 * active) * playload(
            rolling_speed, beta, length[np.arange(len(t)), active], active, eta
        )
        if roll_ms is None:
            load *= gaussian_filter1d(
                delta, 6.45 if transfer is not None else (4.7 if art else 6.5)
            )
        else:
            # Only increase the wrist transfer time where a transfer occurs.
            # Do not smear the attack of a same-string bow change.
            w = np.zeros(len(delta))
            for m in 1 + np.flatnonzero(np.diff(active)):
                a = max(0, m - 36)
                b = min(len(w), m + 37)
                w[a:b] = np.maximum(
                    w[a:b], smooth((36 - abs(np.arange(a, b) - m)) / 15)
                )
            load *= (1 - w) * gaussian_filter1d(delta, 4.7) + w * gaussian_filter1d(
                delta, roll_ms
            )
        load[np.abs(load) < 0.003] = 0.0
        controls = np.c_[vel, load, beta * L, length, tension, damp]
        assert (
            np.isfinite(controls).all()
            and np.max(np.abs(vel)) < 1.8
            and np.all(load[damp > 0] == 0)
        )
        assert path.min() >= 0.024 and path.max() <= 0.711
        controls.astype("<f8").tofile(self.folder / (name + ".f64"))
        (self.folder / (name + "-bow.json")).write_text(json.dumps(stats, indent=1))
        print(
            name,
            len(t),
            len(stats),
            "length",
            round(path.min(), 4),
            round(path.max(), 4),
            "stroke",
            round(abs(np.diff(positions)).max(), 4),
            "peak speed",
            abs(vel).max().round(4),
            "tension N",
            tension.min().round(2),
            tension.max().round(2),
            "signed N",
            load.min().round(2),
            load.max().round(2),
        )
        return controls

    def movement(
        self, name, scale=1.48, grip=(0.278, 0.350), speed=0.220, level=1.17, roll=6.45
    ):
        q = observed()

        def timing(n):
            # The inner string stopped on A4 is not the outer open A.
            g = "inner_stopped" if n["key"] == 69 and not n["open"] else group(n["key"])
            ratio, seconds = q[g]
            # Avoid assuming that release durations scale without limit.
            return float(scale * min(ratio * n["dur"], seconds))

        return self.plan(
            name,
            speed=speed,
            boost=1.12,
            grip=grip,
            contact=(0.106, 0.105),
            level=level,
            peg=(-10.0, -11.0),
            art=0.915,
            touch=0.77,
            player=1.0,
            slide=0.975,
            transfer=0.0,
            roll_ms=roll,
            release=timing,
        )

    def across(self, source="ending2", out="simul", lag=0, deflection=1.0):
        x = np.fromfile(self.folder / (source + ".f64"), "<f8").reshape(-1, 8)
        side = np.zeros(len(x), int)
        crossings = []
        for i, n in enumerate(self.notes[1:], 1):
            if n["string"] == self.notes[i - 1]["string"]:
                continue
            begin = round(n["at"] * 1000)
            # Work around the signed-load crossing; where the hair is already
            # unloaded, move the finger during the rest.
            span = np.arange(begin - 65, begin + 66)
            k = span[
                (np.abs(x[span, 1]) > 0.0001)
                & (np.signbit(x[span, 1]) == bool(n["string"]))
            ]
            if len(k):
                t = k.min()
                old = span[(span < t) & (abs(x[span, 1]) > 0.0001)]
                if len(old):
                    t = round((old[-1] + t + 1) * 0.5)
                elif t >= begin:
                    t = begin - 12
            else:
                t = begin
            t += lag
            crossings.append(int(t))
            side[t:] = n["string"]
        length = x[np.arange(len(x)), 3 + side]
        pushed = x[np.arange(len(x)), 5 + side] / PEG[side]
        # Common finger position; tension increase is described by each
        # string's own tuned tension and a shared fractional extension.
        x[np.arange(len(x)), 4 - side] = length
        x[np.arange(len(x)), 6 - side] = PEG[1 - side] * (
            1.0 + deflection * (pushed - 1.0)
        )
        assert np.isfinite(x).all() and np.all(x[:, 3] == x[:, 4])
        x.astype("<f8").tofile(self.folder / (out + ".f64"))
        shutil.copyfile(
            self.folder / (source + "-bow.json"), self.folder / (out + "-bow.json")
        )
        print(out, crossings, flush=True)
        return x

    def guided(self, name, src="simul", **options):
        x = np.fromfile(self.folder / (src + ".f64"), "<f8").reshape(-1, 8)
        y = rim(x, **options)
        y.astype("<f8").tofile(self.folder / (name + ".f64"))
        shutil.copyfile(
            self.folder / (src + "-bow.json"), self.folder / (name + "-bow.json")
        )
        return y

    def connect(self, src, name, start=0.024, carry=0.18):
        raw = np.fromfile(self.folder / (src + ".f64"), "<f8").reshape(-1, 8)
        x = raw.copy()
        rows = []
        assert (x[:, 3] == x[:, 4]).all()
        for j, b in enumerate(self.notes[1:], 1):
            a = self.notes[j - 1]
            if (
                a["string"] != b["string"]
                or a["bow"] != b["bow"]
                or a["key"] == b["key"]
            ):
                continue
            if b["at"] - a["end"] > 0.015:
                continue
            if min(a["dur"], b["dur"]) < 0.060:
                continue
            p = round(b["at"] * TICK)
            marked = (b["bar"], b["n"]) in GESTURES
            # A finger replaces another at a new point, or a single finger shifts
            # along the string. The latter is already in motion for marked slides.
            la = raw[p - 11, 3]
            lb = raw[p + 3, 3]
            step = 12.0 * np.log2(la / lb)
            if abs(step) < 0.22:
                continue
            tempo = min(1.0, min(a["dur"], b["dur"]) / 0.27)
            peak = min(0.80, abs(step) / 2.0)
            d = start * (0.78 + 0.32 * tempo) * (0.82 + 0.30 * peak)
            single = not (a["open"] or b["open"])
            # Open-string releases and new finger taps are relatively rapid.
            # The nominal free length is a reduced description during the swap.
            if not single:
                d = min(0.017, d * 0.5)
            if marked and single:
                d *= 1.24
            d = min(0.50 * b["dur"], 0.54 * a["dur"], d)
            before = max(10, round(d * TICK * (0.48 if step < 0 else 0.36)))
            after = max(5, round(d * TICK * 0.75))
            i0 = p - before
            i1 = p + after
            ix = np.arange(i0, i1)
            u = (ix - i0) / (i1 - i0)
            # Put the previous finger in motion a little before a connected
            # note. During a finger exchange both positions represent a single
            # equivalent compliance boundary, not a literal point velocity.
            alpha = smooth(u)
            if single and carry:
                alpha += carry * u * (1.0 - u) * np.sin(np.pi * (u - 0.24))
            alpha = np.maximum.accumulate(np.clip(alpha, 0.0, 1.0))
            if single and marked:
                target = np.interp(
                    np.maximum(ix, p + 1), np.arange(i0, i1 + 1), raw[i0 : i1 + 1, 3]
                )
            else:
                target = raw[i1, 3]
            x[ix, 3] = x[ix, 4] = raw[i0, 3] + alpha * (target - raw[i0, 3])
            # Pressure relaxes through a slide or a move between adjacent contacts.
            if single:
                transit = 1.0 - 0.32 * np.sin(np.pi * u) ** 2
                for s in [0, 1]:
                    tension = (1.0 - alpha) * raw[i0, 5 + s] + alpha * raw[i1, 5 + s]
                    x[ix, 5 + s] = PEG[s] + transit * (tension - PEG[s])
            rows.append([p, round(step, 3), before, after, marked, single])
        assert (
            np.all(x[:, 3] == x[:, 4])
            and np.isfinite(x).all()
            and (x[:, 3] <= L + 1e-9).all()
        )
        x.astype("<f8").tofile(self.folder / (name + ".f64"))
        shutil.copyfile(
            self.folder / (src + "-bow.json"), self.folder / (name + "-bow.json")
        )
        (self.folder / (name + "-shifts.json")).write_text(
            json.dumps({"source": src, "nominal_s": start, "rows": rows}, indent=1)
        )
        print(
            name,
            "shifts",
            len(rows),
            np.quantile([i[2] + i[3] for i in rows], [0.10, 0.50, 0.9]),
            flush=True,
        )
        return x

    def arm(self, tag, depth=0.8, damping=0.62, scale=0.93, source="silk1"):
        # No read of a reference waveform, or of renderer output.
        x = np.fromfile(self.folder / (source + ".f64"), "<f8").reshape(-1, 8)
        rows = json.loads((self.folder / (source + "-bow.json")).read_text())
        arch = json.loads((INPUTS / "archParameters.json").read_text())
        vel = x[:, 0].copy()
        controls = []
        for stroke, g in zip(rows, self.groups):
            a, b = stroke["a"], stroke["b"]
            for n in g:
                if n["dur"] < 0.68:
                    continue
                lo = max(a, round(n["at"] * 1000))
                hi = min(b, round(n["end"] * 1000))
                u = np.arange(hi - lo) / (hi - lo)
                start = n is g[0]
                last = n is g[-1]
                free = last and n["last"]
                style = (
                    "long"
                    if n["dur"] > 3.2
                    else "slow"
                    if n["velocity"] < 84
                    else ("quick" if n["velocity"] < 94 else "middle")
                )
                # In a slur there is no second bow catch. Retain the exchange,
                # and only use the first part of the release until the next note.
                attack, rise, knee, power, mass = arch[style]["params"]
                v0 = vel[lo:hi]
                weight = smooth((n["dur"] - 0.68) / 0.48)
                # The last D already has a free bow ending measured on four independent D strokes.
                # Its late release in the score should not be replaced by a second one.
                if free:
                    safe = smooth((u - 0.015) / 0.16) * smooth((0.72 - u) / 0.19)
                    local = depth * weight * 0.57
                else:
                    safe = smooth((u - 0.014) / (0.095 if start else 0.13)) * smooth(
                        (0.98 - u) / 0.19
                    )
                    local = depth * weight
                phase = (
                    u
                    if free
                    else np.minimum(u, knee)
                    + (u - knee).clip(0) * (0.69 if last else 0.595)
                )
                arc = shape(phase, (scale * attack, rise, knee, power, damping * mass))
                # Fit the scale inside the free interval, preserving the integral
                # of the velocity and the original direction. The endpoint velocity
                # and its slope are left unchanged.
                denom = np.sum(arc * safe)
                if denom < 1e-7 or local < 0.005:
                    continue
                target = arc * (np.sum(safe * v0) / denom)
                change = (target - v0) * safe
                v1 = v0 + local * change
                assert np.all(v1 * v0 >= -1e-10) and abs(v1.sum() - v0.sum()) < 1e-8
                controls.append([n["bar"], n["n"], lo, hi, style, round(local, 4)])
                vel[lo:hi] = v1
            stroke["peak_ms"] = round(float(np.max(abs(vel[a:b]))), 4)
        oldpos = rows[0]["start_m"] + np.cumsum(x[:, 0]) * 0.001
        pos = rows[0]["start_m"] + np.cumsum(vel) * 0.001
        maxdrift = max(abs((pos - oldpos)[q["b"] - 1]) for q in rows)
        assert (
            maxdrift < 1e-8
            and pos.min() >= 0.024
            and pos.max() <= 0.711
            and max(abs(vel)) < 0.69
        )

        # Recompute the very small rim motion due to change in tilt along the
        # hair, and the speed-dependent normal load including the wrist lag.
        def tilt(s):
            return 0.0024 * np.cos(np.pi * (s - 0.025) / 0.685) + 0.0028 * (s - 0.32)

        def drive(v, s):
            mean = 0.60 * gaussian_filter1d(abs(v), 14.0) + 0.40 * gaussian_filter1d(
                abs(v), 51.0
            )
            eta = 1.0 + 0.77 * (0.07 - 0.13 * smooth((mean - 0.16) / 0.18))
            return (
                (mean + 0.03)
                * eta
                * (1.0 + 0.065 * np.sin(2.0 * np.pi * s / 0.685 + 0.46))
            )

        now = x.copy()
        now[:, 0] = vel
        now[:, 2] += G["delta"] * L * (tilt(pos) - tilt(oldpos))
        now[:, 1] *= (
            gaussian_filter1d(drive(vel, pos) / drive(x[:, 0], oldpos), 5.2)
            * x[:, 2]
            / now[:, 2]
        )
        assert np.all(abs(now[:, 1]) < 1.35) and np.isfinite(now).all()
        assert np.array_equal(now[:, 3:], x[:, 3:]) and np.array_equal(
            x[:, 1] < 0, now[:, 1] < 0
        )
        assert np.min(now[:, 2]) > 0.041 and np.max(now[:, 2]) < 0.045
        now.astype("<f8").tofile(self.folder / (tag + ".f64"))
        (self.folder / (tag + "-bow.json")).write_text(json.dumps(rows, indent=1))
        log = {
            "depth": depth,
            "fall": damping,
            "rise_factor": scale,
            "gestures": controls,
            "max_turn_error_m": float(maxdrift),
            "bounds_m": [float(pos.min()), float(pos.max())],
            "peak_m_s": float(np.max(abs(vel))),
            "max_pressure_N": float(np.max(abs(now[:, 1]))),
            "timing_displacement_m": float(np.max(abs(pos - oldpos))),
        }
        (self.folder / (tag + "-arm.json")).write_text(json.dumps(log, indent=1))
        print(
            tag,
            len(controls),
            log["peak_m_s"],
            log["timing_displacement_m"],
            maxdrift,
            flush=True,
        )
        return now

    def generate(self):
        # 6.1 uses the original bow releases. The shared stop, guided bow,
        # adjacent finger exchange and long bows are individually reversible.
        self.plan(
            "wrist",
            speed=0.220,
            boost=1.12,
            grip=(0.278, 0.350),
            contact=(0.106, 0.105),
            level=1.17,
            peg=(-10.0, -11.0),
            art=0.915,
            touch=0.77,
            player=1.0,
            slide=0.975,
            transfer=0.0,
            roll_ms=6.45,
        )
        self.movement("ending2", scale=2.10)
        self.across("ending2", "joint62")
        self.guided("common62", src="joint62", **G)
        self.guided("separate62", src="ending2", **G)
        self.connect("common62", "silk1", 0.036)
        self.arm("swell1", 0.94, 0.81)
