"""Repeat the fingertip search using three positions and a fixed pluck energy."""

from __future__ import annotations

import concurrent.futures
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from body_fit import CAL, read_json, save, simulate, trial
from motion import hz
from scipy.stats import linregress
from synthesis import INPUTS, SESSION, TAKES, environment

SR = 48000


def pitch(x):
    # Weighted magnitude sum. Check for an octave/missing fundamental via lag.
    s = x[: min(len(x), round(0.080 * SR))]
    z = s * np.hanning(len(s))
    m = abs(np.fft.rfft(z, 16384))
    f = np.arange(277.0, 1444.0, 0.5)
    h = np.arange(1, 10)
    peaks = np.interp(f[:, None] * h[None, :] * 16384 / SR, np.arange(len(m)), m)
    ac = np.fft.irfft(m * m)
    cn = np.interp(SR / f, np.arange(len(ac)), ac) / ac[0]
    w = (peaks**0.70).sum(1) * np.maximum(0.03, 1.0 + cn)
    i = np.argmax(w)
    signal = peaks[i]
    mask = signal > signal.max() * 0.09
    return float(f[i]), float(cn[i]), int(mask.sum())


def pluck_sigma(y, k):
    fr, _, _ = pitch(y)
    # A quiet fundamental need not be the strongest line; we have the
    # oscillator's nominal pitch for the synth and test the measured centre too.
    if abs(12 * np.log2(fr / hz(k))) > 0.5:
        fr = hz(k)
    n = 1536
    t = np.arange(336, 6800, 96)
    times = t / 48000 + 0.016
    z = np.asarray([y[i : i + n] for i in t]) * np.hanning(n)
    c = abs(
        z @ np.exp((-2j * np.pi * fr / 48000) * np.arange(n)[:, None] * np.arange(1, 9))
    )
    p0 = c[:9].max()
    a = np.c_[np.linalg.norm(c, axis=1), c]
    db = 20 * np.log10(a / p0 + 1e-12)
    rows = []
    for col in db.T:
        j = np.where(col < -42.0)[0]
        b = max(j[0] if len(j) else len(col), 29)
        f = linregress(times[:b], col[:b])
        rows.append(
            {
                "sigma": round(float(-f.slope * np.log(10.0) / 20), 3),
                "r2": round(f.rvalue**2, 4),
                "first_db": round(float(col[0]), 2),
                "last_db": round(float(col[b - 1]), 2),
                "time_ms": int(2 * (b - 1)),
            }
        )
    return {"midi": k, "partials": rows, "f0": round(fr, 2)}


def run(binary, folder, workers, grid=False):
    config = read_json(CAL / "finger.json")
    keys = config["first_test" if grid else "final_test"]
    target = {int(k): v for k, v in config["reference"].items()}
    positions = config["positions"]
    fitted = SESSION["profiles"]["v62"]["stop"]
    tipsets = list(product(*config["grid"])) if grid else [None, fitted]
    body = "box3" if grid else "cloud"
    take = TAKES["v61-dry" if grid else "legato-dry"]
    folder.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder) as tmp:
        base = Path(tmp)
        for k in keys:
            side = int(k >= 69)
            a = trial(k, 0.0, 0.105, 0.28, 0.224, dev=0.0)
            a[:, 1] = a[:, 7] = 0.0
            a[:, 4 - side] = a[:, 3 + side]
            a.astype("<f8").tofile(base / f"{k}.f64")

        def invoke(item):
            i, (j, k, b) = item
            env = environment(take)
            env.pop("ERHU_STOP", None)
            env["ERHU_FROG"] = ".335"
            if tipsets[j] is not None:
                env["ERHU_STOP"] = ",".join(str(x) for x in tipsets[j])
            env["ERHU_PLUCK"] = f"{int(k >= 69)},{b},0.00012"
            y = base / f"{i}.wav"
            stats = simulate(
                binary, base / f"{k}.f64", y, INPUTS / (body + ".json"), env
            )
            x, _ = sf.read(y)
            data = pluck_sigma(x.mean(1), k)
            data.update(position=b, contact=j, balance=stats["max_balance_error_j"])
            return data

        jobs = enumerate(product(range(len(tipsets)), keys, positions))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(invoke, jobs))

    def averages(i, k, j):
        a = [
            r["partials"][j]["sigma"]
            for r in rows
            if r["midi"] == k and r["contact"] == i
        ]
        return float(np.median(a))

    summary = []
    for i, v in enumerate(tipsets):
        pl = {
            k: np.round([averages(i, k, j) for j in range(6)], 2).tolist() for k in keys
        }
        diffs = []
        weights = []
        for k in keys:
            if k == 62:
                continue
            for j, (n, t) in enumerate(target[k][:4]):
                if n < 3:
                    continue
                diffs.append(abs(pl[k][j] - t))
                weights.append(([0.64, 1.0, 0.55, 0.40][j]) * min(n, 5))
        err = round(float(np.average(diffs, weights=weights)), 3)
        summary.append({"id": i, "cost": err, "med": pl})

    best = min(summary, key=lambda r: r["cost"])
    costs = [q["cost"] for q in summary]
    recorded = config["scores" if grid else "final_costs"]
    print("Stopped-note decay errors (1/s):", costs if not grid else best["cost"])
    print("Selected mass, resistance, stiffness:", tipsets[best["id"]])
    report = {
        "params": tipsets,
        "summary": summary,
        "renders": rows,
        "costs": costs,
        "reference": recorded,
    }
    save(folder / ("finger-grid.json" if grid else "finger-check.json"), report)
    return list(tipsets[best["id"]] or []) == fitted and np.allclose(
        costs, recorded, atol=0.01
    )
