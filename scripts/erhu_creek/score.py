"""溪桥暮归 · original erhu solo, 24 bars in 4/4.
1 unit = 1/8 beat. Each slash is a fresh bow. Pitches use scientific pitch notation,
with lower-case d...a for octave 5. No pre-recorded material is used.
"""

import math

import numpy as np

PPQ = 960
# Four local pulse lengths in milliseconds, a bow-speed bias, bow contact focus,
# and individually shaped groups. Within a token, pitch:span:velocity.
BARS = [
    # I   underneath the bridge
    (
        [990, 916, 884, 938],
        0,
        -3,
        "D:4:72 F:6:82 G:2:78 A:12:87 / G:3:78 A:1:75 c:4:84",
    ),
    ([1025, 896, 852, 965], 1, 3, "d:10:92 c:2:79 A:4:74 / G:6:85 F:2:79 G:6:76 _:2"),
    (
        [902, 876, 903, 884],
        2,
        4,
        "A:4:78 d:6:93 c:2:80 / A:8:87 G:4:79 / F:4:78 E:4:71",
    ),
    ([991, 886, 978, 1160], -3, -7, "F:10:86 G:2:70 F:2:78 E:2:66 / D:13:76 _:3"),
    (
        [971, 869, 821, 845],
        2,
        2,
        "D:4:79 F:6:89 G:2:81 A:10:91 / G:2:79 A:2:81 c:2:85 d:4:91",
    ),
    ([961, 802, 788, 875], 6, 10, "f:11:103 d:1:89 c:4:80 / d:6:95 A:4:79 c:6:85"),
    (
        [854, 791, 852, 767],
        2,
        4,
        "G:4:81 A:3:87 c:1:82 A:4:89 / G:4:86 F:8:78 / E:2:71 F:2:76 / G:4:78",
    ),
    ([905, 956, 922, 1072], -3, -2, "A:22:89 / G:2:73 F:4:67 _:4"),
    # II  ripples, light short strokes
    (
        [718, 691, 658, 696],
        4,
        5,
        "D:2:79 F:2:82 G:2:86 A:2:88 / c:6:93 A:2:77 / G:4:86 A:2:83 G:2:74 / F:6:84 E:2:70",
    ),
    (
        [679, 641, 652, 678],
        2,
        0,
        "D:4:78 / A:4:83 / G:2:80 F:2:75 G:4:86 / F:3:79 E:1:70 D:4:73 / F:4:84 G:4:81",
    ),
    (
        [670, 634, 680, 636],
        6,
        12,
        "A:2:81 c:2:86 d:4:93 / A:2:76 c:2:81 d:4:88 / f:6:104 e:2:88 / d:4:91 c:4:80",
    ),
    (
        [706, 684, 645, 764],
        3,
        4,
        "d:12:97 c:2:84 A:2:78 / G:3:82 A:1:80 c:4:88 / A:6:81 _:2",
    ),
    (
        [649, 624, 638, 619],
        0,
        -2,
        "F:2:72 G:2:81 A:4:88 / G:2:81 F:2:77 D:4:72 / G:2:85 A:2:81 c:4:92 / A:2:80 G:2:77 E:4:73",
    ),
    (
        [635, 657, 609, 597],
        5,
        6,
        "F:4:87 / A:4:91 / d:6:95 c:2:84 / d:2:92 c:2:85 A:2:83 G:2:80 / F:2:82 G:2:84 A:2:88 c:2:92",
    ),
    (
        [659, 663, 731, 659],
        9,
        13,
        "d:4:94 c:2:86 d:2:93 / f:8:104 / g:6:108 f:2:92 / d:3:97 c:1:87 d:4:89",
    ),
    (
        [678, 711, 810, 1036],
        1,
        8,
        "A:4:85 c:4:89 / d:4:94 f:4:97 / e:3:88 d:1:79 c:4:84 A:4:76 _:4",
    ),
    # III  return, one last climb, settling on the open D
    (
        [1008, 931, 951, 893],
        -6,
        -8,
        "D:4:66 F:6:76 G:2:71 A:12:82 / G:3:71 A:1:74 c:4:81",
    ),
    ([974, 944, 839, 934], 5, 7, "d:12:95 c:4:80 / A:4:85 c:3:90 d:1:86 / f:8:98"),
    (
        [1163, 951, 853, 902],
        9,
        16,
        "g:12:109 f:4:94 / e:2:89 d:6:97 / c:3:87 d:1:92 f:4:101",
    ),
    ([1104, 936, 991, 1023], 1, 4, "d:14:99 c:2:80 / G:1:75 A:11:82 _:4"),
    (
        [937, 930, 816, 867],
        -1,
        -2,
        "F:4:77 G:4:79 A:6:89 c:2:82 / G:6:84 A:2:76 F:6:78 E:2:70",
    ),
    ([939, 861, 921, 925], 0, 3, "D:6:76 A:2:82 c:4:88 A:4:81 / G:10:84 F:2:72 E:4:69"),
    ([1023, 1106, 1119, 1210], -5, -7, "F:6:82 G:2:76 A:12:83 / G:2:75 F:2:69 E:8:74"),
    ([1130, 1100, 1448, 1640], -5, -6, "D:8:70 F:3:76 E:1:63 / D:20:72"),
]
KEY = {
    "D": 62,
    "E": 64,
    "F": 65,
    "G": 67,
    "A": 69,
    "B": 70,
    "c": 72,
    "d": 74,
    "e": 76,
    "f": 77,
    "g": 79,
}
# entry (semitones), slide duration in seconds, vibrato onset, peak swing, release.
# These serve individual musical phrases. None of them alter the synthesis model.
GESTURES = {
    (1, 2): (-2.48, 0.152, 0.25, 0.18, 0.03),
    (1, 4): (-0.57, 0.132, 0.32, 0.29, -0.16),
    (2, 1): (-1.42, 0.192, 0.18, 0.32, -0.34),
    (2, 4): (-0.39, 0.088, 0.14, 0.19, -0.09),
    (2, 6): (-0.74, 0.10, 0.14, 0.14, -0.27),
    (3, 2): (-1.07, 0.092, 0.14, 0.16, -0.24),
    (3, 6): (0.82, 0.071, 0.084, 0.08, -0.12),
    (4, 1): (-0.86, 0.184, 0.31, 0.31, -0.04),
    (5, 2): (-1.52, 0.104, 0.19, 0.20, 0.02),
    (5, 4): (-1.32, 0.153, 0.21, 0.28, -0.26),
    (6, 1): (-2.75, 0.224, 0.28, 0.35, -0.42),
    (6, 4): (-0.48, 0.064, 0.14, 0.24, -0.29),
    (7, 6): (0.81, 0.105, 0.20, 0.27, -0.25),
    (8, 1): (-1.13, 0.152, 0.365, 0.305, -0.34),
    (9, 5): (-0.68, 0.082, 0.12, 0.16, -0.08),
    (11, 7): (-1.02, 0.105, 0.14, 0.19, -0.24),
    (12, 1): (-0.63, 0.11, 0.16, 0.26, -0.24),
    (15, 4): (-0.84, 0.087, 0.13, 0.21, -0.08),
    (15, 5): (-0.80, 0.094, 0.12, 0.22, -0.32),
    (16, 4): (-0.92, 0.10, 0.08, 0.14, -0.18),
    (17, 2): (-2.83, 0.231, 0.26, 0.16, -0.07),
    (17, 4): (-0.30, 0.07, 0.47, 0.21, -0.22),
    (18, 1): (-1.67, 0.203, 0.23, 0.32, -0.36),
    (18, 6): (-2.14, 0.143, 0.16, 0.26, 0.16),
    (19, 1): (-1.50, 0.232, 0.31, 0.39, -0.29),
    (19, 4): (0.84, 0.114, 0.14, 0.27, -0.24),
    (19, 7): (-0.86, 0.101, 0.1, 0.18, -0.31),
    (20, 1): (1.97, 0.193, 0.33, 0.36, -0.54),
    (20, 4): (-1.75, 0.114, 0.39, 0.23, -0.24),
    (21, 1): (0.76, 0.116, 0.16, 0.13, 0.04),
    (21, 3): (-0.36, 0.084, 0.13, 0.25, -0.11),
    (22, 5): (-0.44, 0.097, 0.20, 0.29, -0.17),
    (23, 1): (-0.89, 0.155, 0.18, 0.22, 0.04),
    (23, 3): (-1.56, 0.246, 0.36, 0.32, -0.24),
    (23, 6): (0.78, 0.185, 0.26, 0.24, -0.84),
    (24, 2): (-1.76, 0.15, 0.16, 0.1, -0.45),
}


def ease(u):
    a = max(0, min(1, u))
    return a * a * (3 - 2 * a)


def plan():
    tempo = []
    delay = 480
    tick = delay
    times = [0]
    base = [0.0]
    for i, (beats, dyn, color, pattern) in enumerate(BARS):
        for j, b in enumerate(beats):
            times.append(tick)
            base.append(
                base[-1]
                + (tick - times[-2]) * (tempo[-1][1] if tempo else 480000) / (PPQ * 1e6)
            )
            tempo.append((tick, 1000 * b))
            tick += PPQ
    times.append(tick)
    base.append(base[-1] + tempo[-1][1] / 1e6)

    def tm(t):
        return float(np.interp(t, times, base))

    def tk(s):
        return round(np.interp(s, base, times))

    notes = []
    rests = []
    bars = []
    bow = 0
    for i, (beats, dyn, color, pattern) in enumerate(BARS):
        tick = delay + i * PPQ * 4
        k = 0
        bars.append(
            {"bar": i + 1, "time": tm(tick), "tick": tick, "end": tm(tick + 4 * PPQ)}
        )
        for group in pattern.split("/"):
            bow += 1
            for tok in group.split():
                label, u, *v = tok.split(":")
                span = int(u) * PPQ // 8
                if label == "_":
                    rests.append([tm(tick), tm(tick + span)])
                else:
                    k += 1
                    # Keep small attacks ahead of the pulse. Major downbeats keep their written time.
                    edge = (
                        0.0 if k == 1 else 0.010 * math.sin(1.638 * len(notes)) - 0.004
                    )
                    start = tick + round(
                        edge * PPQ * 1000 / beats[(tick - bars[-1]["tick"]) // PPQ]
                    )
                    notes.append(
                        {
                            "bar": i + 1,
                            "n": k,
                            "bow": bow,
                            "num": label,
                            "key": KEY[label],
                            "velocity": int(v[0]),
                            "tick": start,
                            "at": tm(start),
                            "endtick": tick + span,
                            "unit": int(u),
                            "dyn": dyn,
                            "color": color,
                        }
                    )
                tick += span
        assert tick == delay + (i + 1) * PPQ * 4, (i, tick - delay - i * PPQ * 4)
    assert not GESTURES.keys() - {(n["bar"], n["n"]) for n in notes}
    # Carry a single stroke past the bar line. The finger can stay on the lower string.
    for bar in (2, 6, 8, 12, 15, 18, 19):
        prev = next(n for n in reversed(notes) if n["bar"] == bar - 1)
        stop = next(n["bow"] for n in notes if n["bar"] == bar)
        for n in notes:
            if n["bow"] == stop:
                n["bow"] = prev["bow"]
    for j, n in enumerate(notes):
        nxt = notes[j + 1] if j < len(notes) - 1 else None
        slur = bool(nxt and n["bow"] == nxt["bow"])
        rest = nxt is None or tm(n["endtick"]) < nxt["at"] - 0.055
        g = (
            0.0
            if rest
            else 0.001
            if slur
            else 0.0228 + 0.0034 * (1 + math.cos(j * 1.83))
        )
        if not slur and not rest and n["unit"] < 4:
            g = 0.022
        e = tm(n["endtick"]) if rest else nxt["at"] - g
        n.update(stop=tk(e), end=tm(tk(e)), legout=slur, last=rest)
        n["dur"] = n["end"] - n["at"]
        assert n["dur"] > 0.054
    return notes, bars, tempo, tm, tk
