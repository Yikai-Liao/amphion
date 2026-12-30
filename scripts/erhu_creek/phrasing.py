"""Encode bow, pressure and stopped-finger motion. Render only with the local Amphion physical instrument."""

import json
from collections import defaultdict
from math import cos, exp, pi, sin

import mido
import numpy as np
from score import GESTURES, PPQ, ease, plan


def quant(v):
    return min(max(0, round(v)), 127)


def midi(folder, name="song", version=3):
    N, B, T, _tm, tk = plan()
    events = []

    def queue(t, pri, ev):
        events.append((t, pri, ev))

    def cc(t, control, value):
        queue(t, 3, mido.Message("control_change", control=control, value=quant(value)))

    queue(0, 0, mido.MetaMessage("track_name", name="The Footbridge at Dusk - Erhu"))
    queue(0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4))
    queue(0, 0, mido.MetaMessage("key_signature", key="Dm"))
    for tick, tempo in [(0, 480000)] + T:
        queue(tick, 0, mido.MetaMessage("set_tempo", tempo=tempo))
    for i, title in [
        (0, "I. A distant boat"),
        (8, "II. Ripples"),
        (16, "III. Across the bridge"),
        (20, "Coda"),
    ]:
        queue(B[i]["tick"], 1, mido.MetaMessage("marker", text=title))
    for c, v in [(101, 0), (100, 0), (6, 5), (38, 0), (101, 127), (100, 127)]:
        cc(0, c, v)
    bows = defaultdict(list)
    for n in N:
        bows[n["bow"]].append(n)
    vib = 0.56
    prev = None
    string = 0
    for j, n in enumerate(N):
        bar = n["bar"]
        ix = n["n"]
        k = n["key"]
        t = n["at"]
        d = n["dur"]
        v = n["velocity"]
        group = bows[n["bow"]]
        begin = group[0]["at"]
        length = group[-1]["end"] - begin
        first = group[0] == n
        leg = not first
        newphrase = prev is None or prev["last"]
        rapid = 9 <= bar <= 16
        interval = 0 if prev is None else k - prev["key"]
        if first or not (0 <= k - [62, 69][string] <= 10):
            string = int(k >= 69)
        isopen = k == [62, 69][string]
        # Written dynamic markings for this phrase, before the bow touches the string.
        expressive = {
            (4, 1): -4,
            (6, 1): 4,
            (7, 5): -3,
            (7, 6): -3,
            (8, 1): -1,
            (9, 1): 5,
            (10, 1): 4,
            (11, 7): 4,
            (12, 1): 2,
            (13, 1): 4,
            (15, 5): 6,
            (17, 1): 3,
            (17, 2): 2,
            (18, 6): 5,
            (19, 1): 8,
            (19, 3): 5,
            (19, 5): 3,
            (19, 7): 5,
            (20, 1): -3,
            (22, 1): 3,
            (22, 5): -3,
            (23, 1): -1,
            (23, 3): -1,
            (24, 1): -3,
        }
        v += expressive.get((bar, ix), 0)
        if version >= 3:
            v += {
                (10, 2): 5,
                (13, 1): 4,
                (17, 1): 5,
                (17, 5): 5,
                (17, 6): 2,
                (17, 7): 3,
                (9, 1): 4,
                (18, 1): -2,
                (4, 1): -2,
                (19, 4): -3,
                (14, 1): -2,
            }.get((bar, ix), 0)
        n["velocity"] = v
        # A low leading pitch is held just below its target, then settled during the vowel.
        start, trans, wait, amp, end = GESTURES.get(
            (bar, ix),
            (
                -min(0.59, abs(interval) * 0.105)
                * np.sign(interval)
                * (0.62 + 0.32 * sin(1.74 * j))
                if leg
                else -0.17 * (0.99 + 0.73 * cos(2.07 * j)),
                min(0.079 + 0.011 * cos(j), 0.23 * d),
                min(0.18 + 0.062 * cos(j * 3.71), d * 0.33),
                (0.195 + 0.046 * sin(2.26 * j)) * ease((d - 0.16) / 0.44),
                (-0.035 + 0.093 * sin(4.273 * j)) * ease(d / 0.5),
            ),
        )
        if isopen:
            start = amp = end = 0.0
        if d < 0.20:
            amp = 0.0
        glide = min(trans, d * 0.62)
        dark = n["color"]
        onset = n["dyn"]
        bendtime = min(0.215, d * 0.32)
        # No pitch wobble is added to an open string. The moving bridge can still pull it slightly.
        n["string"] = string
        n["open"] = isopen
        queue(n["tick"], 5, mido.Message("note_on", note=k, velocity=v))
        queue(n["stop"], 2, mido.Message("note_off", note=k, velocity=0))
        size = max(9, round(d / 0.0043))
        dt = d / size
        s = n["bow"]
        speed0 = 4.63 + 0.38 * sin(1.123 * j) + 0.22 * cos(0.49 * j)
        for a in range(size):
            u = a / size
            x = u * d
            z = t + x
            tq = tk(z)
            if a == 0:
                tq = n["tick"]
            if tq >= n["stop"]:
                continue
            rate = (
                speed0
                + 0.94 * ease((x - wait) / 0.63)
                + 0.31 * sin(z * 7.99)
                + 0.24 * sin(z * 13.34)
            )
            vib += 2 * pi * dt * rate
            # Rolling hand with a slower first oscillation, then relax toward the next finger.
            tilt = (
                amp
                * ease((x - wait) / min(0.27, d * 0.32))
                * ease((d - x) / min((0.214 if n["last"] else 0.127), d * 0.36))
            )
            tilt *= 0.95 + 0.156 * sin(7.1 * z) + 0.114 * cos(12.19 * z)
            roll = tilt * (
                sin(vib) + 0.174 * sin(2 * vib + 0.62) - 0.061 * cos(3 * vib - 0.51)
            )
            pitch = 0.0
            if not isopen:
                pitch = (
                    start * (1 - ease(x / max(0.001, glide)))
                    + end * ease((x - d + bendtime) / bendtime)
                    + roll
                )
                if abs(start) > 0.68:
                    pitch += (
                        -np.sign(start)
                        * 0.082
                        * exp(-(((x - glide - 0.022) / 0.046) ** 2))
                    )
                pitch += (
                    0.014 * sin(14.98 * z)
                    + 0.009 * cos(22.23 * z)
                    + 0.034 * sin(pi * u) * sin(0.72 * j + 2.7 * x)
                )
            queue(tq, 3, mido.Message("pitchwheel", pitch=round(8191 * pitch / 5)))
            if a % 2:
                continue
            age = z - begin
            r = age / length
            left = length - age
            beat = 2 * pi * r
            # Expression evolves across a bow, keeping the finger changes continuous.
            launch = min(
                (0.155 if newphrase else 0.112 if not rapid else 0.06), length * 0.23
            )
            tail = min(
                (0.406 if group[-1]["last"] else 0.114 if not rapid else 0.074),
                length * 0.34,
            )
            peak = sin(pi * r) ** 1.32
            level = (88 + onset + 5.1 * cos(1.62 * s)) + (
                18.0 + 5.25 * sin(0.98 * s)
            ) * peak
            level += (
                4.5 * sin(5.31 * z) + 2.86 * cos(8.62 * z) + 2.0 * sin(vib + 0.2) * tilt
            )
            level += (7.8 * sin(0.51 * s) + 1.4 * cos(s * 0.7)) * (2 * r - 1)
            level -= (
                (0.41 if newphrase else 0.12 if not rapid else 0.16)
                * level
                * (1 - ease(age / launch))
            )
            level -= (
                (0.82 if group[-1]["last"] else 0.125 if not rapid else 0.185)
                * level
                * (1 - ease(left / tail))
            )
            if d > 1.0:
                level += 5.6 * sin(2 * pi * u + 0.29 * j) * sin(pi * u)
            if bar == 19:
                level += 4.0 * sin(pi * u)
            if bar == 24 and ix == 4:
                level = np.interp(
                    r,
                    [0, 0.12, 0.25, 0.38, 0.63, 0.81, 0.91, 0.98, 1],
                    [71, 89, 99, 101, 82, 61, 37, 15, 5],
                ) + 2.23 * sin(10.1 * x)
            # Movement toward the bridge, load at the grip, and release; controls are in MIDI units.
            pressure = (
                50
                + dark * 0.75
                + 8 * cos(1.537 * s)
                + 22 * peak
                + 9.1 * sin(6.5 * z + 0.8)
                + 3.7 * cos(13.17 * z)
            )
            pressure += (8 * ease(age / 0.04) - 11) * (
                1.0 - ease(age / 0.12)
            ) + 9 * roll
            touch = (
                42
                + dark
                + 10.2 * sin(0.85 * s)
                + 20 * peak
                + 9 * sin(beat + 0.64 * s)
                + 3.8 * cos(8.56 * z)
            )
            if length > 1.8:
                pulse = sin(1.36 * beat - 0.58 + 0.44 * s)
                pressure += 11 * pulse
                touch += 9 * pulse
            if bar in (8, 20) and k == 69 and d > 1:
                pressure = (
                    28
                    + 70 * ease(u / 0.51)
                    - 66 * ease((u - 0.53) / 0.45)
                    + 3.8 * cos(11 * x)
                )
                touch = (
                    27
                    + 57 * ease(u / 0.52)
                    - 49 * ease((u - 0.45) / 0.51)
                    + 5.7 * sin(8 * x)
                )
            if bar == 23 and ix < 4:
                pressure = 65 + 13 * sin(beat - 0.88) + 12 * peak + 3.6 * cos(9.2 * z)
                touch = 52 + 16 * peak + 10 * sin(beat - 0.52) + 3.6 * sin(6 * z)
            if version >= 3:
                # Give the first note after the rest time to speak before leaning on it.
                if (bar, ix) in ((9, 1), (13, 1), (17, 1)):
                    level += 10 * ease(x / 0.035) + 5
                    pressure += 10 + 9 * sin(pi * u)
                    touch += 11 * ease((d - x) / 0.04)
                if (bar, ix) == (10, 2):
                    level += 9 + 5 * sin(pi * u)
                    pressure = 53 + 29 * ease(x / 0.09) - 20 * ease((x - 0.21) / 0.07)
                    touch = 38 + 31 * ease(x / 0.13) - 12 * ease((x - 0.19) / 0.08)
                if bar == 17 and ix >= 5:
                    level += 14 * (1 - ease(age / 0.72))
                    pressure += 15 + 8 * sin(6.2 * z)
                    touch += 17 + 5 * cos(4.6 * z)
                if bar == 17 and ix == 4:
                    level += 1.35
                if version == 4:
                    if (bar, ix) == (10, 2):
                        level += 6
                        pressure = 29 + 18 * sin(pi * u)
                        touch = 66 - 32 * sin(pi * u)
                    if (bar, ix) in ((9, 1), (13, 1), (17, 1)):
                        touch += 10
                        pressure -= 26
            if n["last"]:
                relax = 1 - ease(left / min(0.51, d * 0.61))
                touch -= 22 * relax
                pressure -= 19 * relax
            if bar == 24 and ix == 4:
                pressure = np.interp(
                    r, [0, 0.13, 0.25, 0.41, 0.68, 1], [44, 24, 64, 93, 43, 13]
                ) + 3.4 * cos(9.3 * x)
                touch = np.interp(
                    r, [0, 0.1, 0.32, 0.47, 0.59, 0.82, 1], [42, 26, 74, 85, 55, 27, 13]
                ) + 1.9 * sin(6.2 * x)
            cc(tq, 11, level)
            if a % 4 == 0:
                cc(tq, 74, touch)
                queue(tq, 3, mido.Message("aftertouch", value=quant(pressure)))
        prev = n
    out = mido.MidiFile(type=0, ticks_per_beat=PPQ)
    tr = mido.MidiTrack()
    out.tracks.append(tr)
    tick = 0
    state = {}
    for time, pri, ev in sorted(events, key=lambda r: r[:2]):
        if ev.type in ("pitchwheel", "control_change", "aftertouch"):
            h = (ev.type, getattr(ev, "control", -1))
            value = ev.pitch if ev.type == "pitchwheel" else ev.value
            if state.get(h) == value and getattr(ev, "control", -1) not in (
                100,
                101,
                6,
                38,
            ):
                continue
            state[h] = value
        ev.time = time - tick
        tick = time
        tr.append(ev)
    path = folder / (name + ".mid")
    out.save(path)
    (folder / (name + "-notes.json")).write_text(
        json.dumps({"notes": N, "bars": B}, ensure_ascii=False, indent=1),
        encoding="utf8",
    )
    count = 0
    current = None
    t = 0
    for ev in mido.MidiFile(path):
        t += ev.time
        if ev.type == "note_on":
            assert (
                current is None
                and ev.note == N[count]["key"]
                and abs(t - N[count]["at"]) < 0.000001
            )
            current = ev.note
            count += 1
        if ev.type == "note_off":
            assert ev.note == current and abs(t - N[count - 1]["end"]) < 0.000001
            current = None
    assert count == len(N) and current is None and t < 91
    print(
        "MIDI",
        len(N),
        "notes",
        len(bows),
        "bow groups",
        len(tr),
        "events",
        round(t, 3),
        "seconds",
        flush=True,
    )
    return path
