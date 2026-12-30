"""Optional dry soundbox tests for Creek V6.2. All sound comes from the solver."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "2"

import engine
import master
import numpy as np
import soundfile as sf
from body_fit import CAL, read_json, save, simulate, spectrum, trial
from motion import NAMES, T0, G, L, hz, playload, rim, shape, smooth
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from synthesis import INPUTS, RATE, SESSION, TAKES, digest, environment, variant

CLOUD = INPUTS / "cloud.json"
MEASURED = read_json(CAL / "resonator.json")
OPENING = "cavity.window_open_frac"
TENSION = "skin.tension_n_m"
SPECS = dict(read_json(CLOUD)["params"])
RATES = (SPECS[OPENING], 0.253, 0.276, 0.299, 0.322, 0.340, 0.700, 0.720)
NOTES = (62, 64, 66, 67, 69, 71, 73, 74, 76, 78, 79, 81)
FFT = 192000
PEG = T0 * 2.0 ** (np.array([-10.0, -11.0]) / 600.0)


def tap(binary, preset, folder, one=False):
    args = [binary, preset, folder]
    if one:
        args.append("one")
    subprocess.run(args, check=True)
    rows = read_json(folder / "rig.json")
    data = {}
    for row in rows:
        label = row["label"]
        x = np.fromfile(folder / (label + ".f64"), "<f8").reshape(-1, 6)
        if x.shape != (19200, 6) or not np.isfinite(x).all():
            raise ValueError("invalid bare soundbox trace")
        data[label] = x / row["tap_ns"]
        row["first_two_hz"] = peaks(data[label]).tolist()
    return rows, data


def peaks(x):
    pressure = x[:, 4] + x[:, 5]
    db = 20 * np.log10(1e-16 + abs(np.fft.rfft(pressure, n=FFT) / RATE))
    freq = np.fft.rfftfreq(FFT, 1 / RATE)
    result = []
    for left, right in ((350, 560), (725, 1100)):
        lo, hi = np.searchsorted(freq, [left, right])
        idx = lo + np.argmax(db[lo:hi])
        if not lo < idx < hi - 1:
            raise ValueError("resonance outside the search interval")
        a, b, c = db[idx - 1 : idx + 2]
        result.append(freq[idx] + 0.125 * (c - a) / max(1e-12, 2 * b - a - c))
    return np.array(result)


def bare(binary, root):
    rows, data = tap(binary, CLOUD, root / "controls")
    if np.max(abs(data["main"] - data["repeat"])) > 1e-12 * np.max(abs(data["main"])):
        raise ValueError("impulse response is not linear at this amplitude")
    for row in rows:
        target = MEASURED["peaks_hz"][row["label"]]
        if np.max(abs(np.array(row["first_two_hz"]) - target)) > 0.05:
            raise ValueError("unexpected resonance in " + row["label"])
    start = [SPECS[TENSION], SPECS[OPENING]]
    steps = []

    # Two pressure peaks in a simplified unloaded model. The second target
    # is only a proxy for the measured membrane mode. No audio drives this fit.
    with TemporaryDirectory(dir=root) as tmp:

        def loss(v):
            folder = Path(tmp) / str(len(steps))
            candidate = variant(
                CLOUD, folder.with_suffix(".json"), {TENSION: v[0], OPENING: v[1]}
            )
            trial_rows, _ = tap(binary, candidate, folder, one=True)
            pair = trial_rows[0]["first_two_hz"]
            steps.append([*v, *pair])
            return np.array(pair) - [462.0, 900.0]

        fit = least_squares(
            loss,
            start,
            bounds=([1150.0, 0.22], [4500.0, 0.72]),
            x_scale=[4000.0, 0.5],
            diff_step=0.0006,
            ftol=1e-8,
            gtol=1e-6,
            max_nfev=16,
        )
    if not fit.success or np.max(abs(fit.fun)) >= 1:
        raise ValueError("two-peak fit failed")
    saved = SESSION["body_variants"]["two-peak"]
    chosen = dict(zip((TENSION, OPENING), np.round(fit.x, 6)))
    spec = variant(CLOUD, root / "trial.json", chosen)
    test, traces = tap(binary, spec, root / "trial", one=True)
    actual = test[0]["first_two_hz"]
    if (
        abs(chosen[TENSION] - saved[TENSION]) > 0.1
        or abs(chosen[OPENING] - saved[OPENING]) > 0.0001
    ):
        raise ValueError("trial body differs from saved fit")
    complete = {**data, "trial": traces["main"]}
    pressure = {key: x[:, 4] + x[:, 5] for key, x in complete.items()}
    gain = 0.32 / np.max(abs(pressure["main"]))
    for key, wave in pressure.items():
        sf.write(root / (key + ".wav"), wave * gain, RATE, subtype="FLOAT")
    save(
        root / "knock.json",
        {
            "controls": rows,
            "fit": test[0],
            "steps": steps,
            "parameters": chosen,
            "shared_gain": gain,
        },
    )
    print(f"Trial body: {actual[0]:.3f} Hz, {actual[1]:.3f} Hz, {chosen}", flush=True)
    return chosen == saved


def sweep_motion():
    """12 pitches at two bow speeds. One fixed trace for all eight rear openings."""
    seq = []
    for fast in range(2):
        for key in NOTES:
            s = int(key >= 69)
            velocity = ((0.162, 0.202), (0.264, 0.317))[fast][s]
            contact = ((0.1065, 0.1055), (0.105, 0.104))[fast][s]
            x = trial(
                key,
                (-1 if len(seq) % 2 else 1) * velocity,
                contact,
                (0.278, 0.35)[s],
                0.86,
                dev=(-10.0, -11.0)[s],
            )
            x[:, 4 - s] = x[:, 3 + s]
            x[:, 6 - s] = PEG[1 - s] * (x[:, 5 + s] / PEG[s])
            seq.append(rim(x, **G))
    c = np.vstack(seq + [seq[-1][-1:]])
    pos = 0.298 + np.cumsum(c[:, 0]) * 0.001
    if pos.min() <= 0.016 or pos.max() >= 0.75:
        raise ValueError("sweep outside bow")
    return c.astype("<f8")


def sweep(binary, root, jobs):
    control = root / "sweep.f64"
    sweep_motion().tofile(control)
    exact = digest(control) == MEASURED["sweep_motion_sha256"]
    env = environment(TAKES["long-dry"])
    env["ERHU_FROG"] = "0.298"

    def solve(fraction):
        ref = MEASURED["sweep"][str(fraction)]
        tag = f"window-{round(fraction * 10000)}"
        body = variant(CLOUD, root / (tag + ".json"), {OPENING: fraction})
        wav = root / (tag + ".wav")
        stats = simulate(binary, control, wav, body, env)
        x, sr = sf.read(wav)
        if (
            sr != RATE
            or x.shape != (24 * 41280, 2)
            or not np.array_equal(x[:, 0], x[:, 1])
        ):
            raise ValueError(f"invalid dry sweep at {fraction}")
        # No level matching. Take the steady portion of each 0.86 second bow.
        y = x[:, 0].reshape(2, 12, 41280)[:, :, 9600:31000]
        rms = 10 * np.log10((y * y).mean(axis=2))
        levels = {str(k): rms[:, i].round(5).tolist() for i, k in enumerate(NOTES)}
        drift = max(
            float(np.max(abs(np.subtract(levels[k], v))))
            for k, v in ref["rms_dbfs"].items()
        )
        if not np.isfinite(rms).all() or drift > 0.1:
            raise ValueError(
                f"window {fraction}: unexpected level drift {drift:.4f} dB"
            )
        # Keep each selectable stroke sample-accurate in a file:// browser.
        for idx, clip in enumerate(x[:, 0].reshape(24, 41280)):
            sf.write(root / f"{tag}-{idx}.wav", clip, RATE, subtype="FLOAT")
        sha = digest(wav)
        return {
            "fraction": fraction,
            "raw_sha256": sha,
            "raw_match": sha == ref["raw_sha256"],
            "rms_dbfs": levels,
            "max_error_db": drift,
            "balance_j": stats["max_balance_error_j"],
        }

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(solve, RATES))
    for row in rows:
        row["delta_from_72_db"] = {
            k: np.subtract(v, rows[-1]["rms_dbfs"][k]).round(3).tolist()
            for k, v in row["rms_dbfs"].items()
        }
        diff = row["delta_from_72_db"]
        print(
            f"{row['fraction']:.3%} vs 72%, A4 {diff['69']}, A5 {diff['81']} dB",
            flush=True,
        )
    save(
        root / "sweep.json",
        {"control_sha256": digest(control), "notes": NOTES, "rows": rows},
    )
    return exact and all(row["raw_match"] for row in rows)


def stroke(key):
    """Isolated bow. Combine the original release with the measured arc class."""
    dyn = read_json(INPUTS / "arc-dynamics.json")[NAMES[key]]
    params = read_json(INPUTS / "archParameters.json")[dyn["group"]]["params"]
    n = MEASURED["strokes"][f"main-{key}"]["duration_ms"]
    t = np.arange(n + 1) * 0.001
    d = n / 1000.0
    u = t / d
    s = int(key >= 69)
    slow = d > 3.2
    open_note = (62, 69)[s]
    stopped = float(key != open_note)
    fall = min(d * 0.53, 1.42 if slow else 1.11)
    release = smooth((d - 0.066 - t) / fall)
    travel = stopped * (
        -0.046 * (1.0 - smooth(t / 0.062))
        + 0.023 * np.sin(1.7 * np.pi * u)
        + (0.024 + 0.014 * s)
        * np.sin(2 * np.pi * (4.77 * t + 0.13 * t * t))
        * smooth((u - 0.3) / 0.32)
        * release
    )
    pressure = 0.1 * stopped
    length = L / 2 ** ((key - open_note) / 12)
    speaking = length * 2 ** ((pressure - travel) / 12.0)
    x = np.zeros((n + 1, 8))
    x[:, 3:5] = speaking[:, None]
    x[:, 5:7] = PEG * 2 ** (pressure / 6.0)

    # The earlier finger table used n/1000. The arc fitter used n*0.001.
    # Retain both rounding paths when replaying the archived motion.
    initial_u = u
    d = n * 0.001
    u = t / d
    pace = (0.186, 0.219)[s]
    a, sw, b, w, m = params
    v = pace * shape(u, (a * 0.93, sw, b, w, m * 0.75))
    v *= smooth(t / (0.078 if slow else 0.028)) * smooth(
        (d - t - 0.014) / min(0.075, 0.033 * d)
    )
    if not slow:
        v *= 1.0 + 0.085 * np.exp(-(((t - 0.070) / 0.044) ** 2))
    if v.sum() > 650.0:
        v *= 650.0 / v.sum()
    if a < 0.01:
        # Use the previous attack only on the near-flat attack class.
        arc = (
            (0.63 + 0.37 * smooth(initial_u / 0.48))
            if slow
            else (0.96 + 0.060 * np.cos(2 * np.pi * initial_u * 1.72))
        )
        aim = (
            (0.984 + 0.057 * np.cos(2 * np.pi * (initial_u - 0.59)))
            if slow
            else (0.92 + 0.070 * np.cos(2 * np.pi * (initial_u - 0.43)))
        )
        prev = pace * arc * aim * release * smooth(t / (0.078 if slow else 0.028))
        if not slow:
            prev *= 1.0 + 0.13 * np.exp(-(((t - 0.062) / 0.057) ** 2))
        distance = prev.sum() * 0.001
        if distance > 0.65:
            prev *= 0.65 / distance
        v = prev + smooth((t - 0.145) / 0.126) * (v - prev)
    pos = 0.047 + np.cumsum(v) * 0.001
    beta = (
        (0.106, 0.105)[s]
        + 0.0024 * np.cos(np.pi * (pos - 0.025) / 0.685)
        + 0.0028 * (pos - 0.32)
    )
    speed = 0.59 * gaussian_filter1d(v, 14.0) + 0.41 * gaussian_filter1d(v, 49.0)
    grip = (0.278, 0.35)[s] * (1.0 + 0.065 * np.sin(2 * np.pi * pos / 0.685 + 0.46))
    grip *= 1.05 - 0.11 * smooth((speed - 0.16) / 0.18)
    load = playload(speed, beta, speaking, s, grip)
    x[:, 0] = v
    x[:, 1] = (1 - 2 * s) * load * smooth(t / 0.030) * smooth((d - t) / 0.074)
    x[:, 2] = beta * L
    if np.max(pos) >= 0.711:
        raise ValueError("isolated stroke exceeds bow length")
    return rim(x, **G).astype("<f8")


CHANNELS = (
    "sum",
    "skin",
    "wall",
    "window",
    "without-skin",
    "without-wall",
    "without-window",
)


def split_pressure(prefix):
    """Apply the actual receiver delays and signs before differentiating the volume flows."""
    obs = read_json(prefix.with_suffix(".json"))
    taps = np.array(obs["front"]).reshape(-1, 88)
    state = np.fromfile(prefix.with_suffix(".f64"), "<f8").reshape(-1, 89)
    flows = np.zeros((len(state), 3))
    for col, (lo, hi) in enumerate(((0, 80), (80, 88))):
        projected = state[:, lo:hi] @ taps[:, lo:hi].T
        for delay, x in enumerate(projected.T):
            flows[delay:, col] += x[: len(state) - delay]
    for i, c in enumerate(obs["rear"]):
        delay = i + obs["delay"]
        flows[delay:, 2] += c * state[: len(state) - delay, 88]
    return np.diff(flows, axis=0, prepend=np.zeros((1, 3))) * obs["fs"] * obs["gain"]


def path_levels(x, key):
    total = x.sum(1)
    channels = np.column_stack([total, x, total[:, None] - x])
    section = channels[round(0.24 * len(x)) : round(0.62 * len(x))]
    energy = np.mean(section**2, axis=0)
    levels = 10 * np.log10(np.maximum(energy / energy[0], 1e-22))
    frames = np.array(
        [
            spectrum(total[i : i + 3072], RATE, hz(key))
            for i in range(0, len(x) - 3072, 864)
        ]
    )
    active = frames[:, 1] > frames[:, 1].max() - 20
    cents = round(float(np.median(frames[active, 0])), 2)
    pitch = hz(key) * 2 ** (cents / 1200)
    freq = np.fft.rfftfreq(len(section), 1.0 / RATE)
    bins = np.fft.rfft(section * np.hanning(len(section))[:, None], axis=0)
    h2 = np.sum(abs(bins[abs(freq - 2 * pitch) < 32]) ** 2, axis=0)
    delta = 10 * np.log10(np.maximum(h2[4:] / h2[0], 1e-22))
    return channels, levels, delta


def parts(binary, root):
    """Solo the receiver paths while leaving the three mechanisms coupled."""
    candidate = variant(
        CLOUD, root / "trial.json", SESSION["body_variants"]["two-peak"]
    )
    records = {}
    for name, ref in MEASURED["strokes"].items():
        model, n = name.split("-")
        key = int(n)
        folder = root / name
        folder.mkdir()
        trace = folder / "motion.f64"
        wav = folder / "dry.wav"
        stroke(key).tofile(trace)
        # Dispose of the 89-channel observer dump after projecting one note.
        with TemporaryDirectory(dir=folder) as tmp:
            prefix = Path(tmp) / "observer"
            env = environment(TAKES["long-dry"])
            env.update(ERHU_FROG="0.047", ERHU_CAPTURE=str(prefix))
            simulate(binary, trace, wav, CLOUD if model == "main" else candidate, env)
            x = split_pressure(prefix)
        raw, sr = sf.read(wav)
        if (
            sr != RATE
            or raw.shape != (len(x), 2)
            or not np.array_equal(raw[:, 0], raw[:, 1])
        ):
            raise ValueError(name + ": invalid dry recording")
        channels, levels, h2 = path_levels(x, key)
        residual = channels[:, 0] - raw[:, 0]
        error_db = 10 * np.log10(
            max(1e-30, np.mean(residual**2) / np.mean(raw[:, 0] ** 2))
        )
        if (
            not np.isfinite(channels).all()
            or np.max(abs(channels)) >= 1
            or error_db > -140
        ):
            raise ValueError(f"{name}: pressure reconstruction error {error_db} dB")
        if (
            np.max(abs(levels - ref["integrated_db"])) > 0.1
            or np.max(abs(h2 - ref["h_delta_db"])) > 0.1
        ):
            raise ValueError(f"{name}: receiver path levels differ from the session")
        for label, samples in zip(CHANNELS, channels.T):
            sf.write(folder / (label + ".wav"), samples, RATE, subtype="FLOAT")
        # Match the original listening aid. Never mix this monitor into any take.
        wall = channels[:, 2]
        gain = min(
            40.0,
            -24.0 - float(master.METER.integrated_loudness(wall)),
            20 * np.log10(0.57 / np.max(abs(wall))),
        )
        sf.write(
            folder / "wall-monitor.wav", wall * 10 ** (gain / 20), RATE, subtype="FLOAT"
        )
        info = {
            "raw_sha256": digest(wav),
            "control_sha256": digest(trace),
            "integrated_db": levels.round(3).tolist(),
            "h2_delta_db": h2.round(3).tolist(),
            "reconstruction_error_db": float(error_db),
            "monitor_gain_db": float(gain),
        }
        info["exact"] = all(info[k] == ref[k] for k in ("raw_sha256", "control_sha256"))
        records[name] = info
        print(
            f"{name}: wall {levels[2]:.3f}, without wall {levels[5]:+.3f}, "
            f"without window {levels[6]:+.3f}, residual {error_db:.1f} dB",
            flush=True,
        )
    save(root / "paths.json", {"columns": CHANNELS, "items": records})
    return all(r["exact"] for r in records.values())


def page(root, results):
    import json

    rows = {}
    if "parts" in results:
        rows["parts"] = read_json(root / "parts/paths.json")["items"]
    if "sweep" in results:
        rows["sweep"] = read_json(root / "sweep/sweep.json")
    if "bare" in results:
        taps = read_json(root / "bare/knock.json")
        rows["bare"] = {row["label"]: row["first_two_hz"] for row in taps["controls"]}
        rows["bare"]["trial"] = taps["fit"]["first_two_hz"]
    html = (engine.HERE / "resonator.html").read_text(encoding="utf-8")
    values = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    (root / "index.html").write_text(
        html.replace("__STUDIES__", values), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", choices=("all", "parts", "bare", "sweep"), default="all"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="also require reference hashes and exact fit parameters",
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    opts = parser.parse_args()
    if opts.offline:
        os.environ["GIT_NO_LAZY_FETCH"] = "1"
        os.environ["CARGO_NET_OFFLINE"] = "true"
    base = engine.ROOT / "target" / "erhu-creek"
    out = (opts.out or base / ("resonator-" + opts.study)).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("choose an empty --out directory")
    studies = ["parts", "bare", "sweep"] if opts.study == "all" else [opts.study]
    results = {}
    for name in studies:
        driver = "knock" if name == "bare" else "perform"
        exe = engine.build(driver, "reference", base / "cache", opts.offline)
        folder = out / name
        folder.mkdir(parents=True)
        if name == "sweep":
            results[name] = sweep(exe, folder, opts.jobs)
        elif name == "parts":
            results[name] = parts(exe, folder)
        else:
            results[name] = bare(exe, folder)
        print(
            name,
            "exact"
            if results[name]
            else "within tolerance, different reference values",
            flush=True,
        )
    save(out / "report.json", {"revision": engine.ERHU, "exact": results})
    page(out, results)
    print(f"Listen: {out / 'index.html'}")
    return int(opts.strict and not all(results.values()))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Soundbox: {error}", file=sys.stderr)
        sys.exit(1)
