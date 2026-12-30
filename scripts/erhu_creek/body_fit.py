"""Optional reproduction of the two 19-variable Creek body fits.
Read only isolated-note statistics, never reference recordings. Keep the winners
in inputs/ immutable. Candidate files and all solver logs go to the run folder.
"""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import time

import numpy as np
import soundfile as sf
from engine import HERE
from motion import T0, TICK, L, hz, playload, smooth
from scipy.stats import qmc
from synthesis import INPUTS, TAKES, digest, environment

CAL = HERE / "calibration"
KEYS = [62, 64, 66, 67, 69, 71, 74, 76, 78]
dur = 0.410


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def simulate(binary, control, output, preset, env):
    result = subprocess.run(
        [binary, control, output, preset, "0"],
        env=env,
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


def trial(key, v=0.25, beta=0.083834, eta=0.275, dur=0.55, side=None, dev=0.0):
    t = np.arange(round(dur * TICK)) / TICK
    s = int(key >= 69) if side is None else side
    initial = [62, 69][s]
    x = np.tile(np.r_[0.0, 0.0, beta * L, L, L, T0, 0.0], (len(t), 1))
    x[:, s + 3] = L / 2 ** ((key - initial) / 12)
    x[:, s + 5] *= 2 ** (dev / 600)
    x[:, 0] = v * smooth((t - 0.014) / 0.058) * smooth((dur - 0.075 - t) / 0.054)
    x[:, 1] = (
        (1 - 2 * s)
        * playload(x[:, 0], beta, x[:, s + 3], s, eta)
        * smooth((t - 0.004) / 0.022)
        * smooth((dur - 0.074 - t) / 0.030)
    )
    x[:, 7] = t > dur - 0.073
    return x


def db(e):
    return 10 * np.log10(np.maximum(e, 1e-13))


def freq_peak(P, f0, bins):
    k = np.clip(np.round(f0 / bins).astype(int), 1, len(P) - 2)
    y0, y1, y2 = (
        np.log(P[k - 1] + 1e-20),
        np.log(P[k] + 1e-20),
        np.log(P[k + 1] + 1e-20),
    )
    return (
        k + np.clip(0.5 * (y2 - y0) / np.maximum(2 * y1 - y0 - y2, 1e-13), -1, 1)
    ) * bins


def spectrum(x, fs=48000, f=None, nfft=8192):
    q = np.fft.rfftfreq(nfft, 1 / fs)
    a = np.fft.rfft(x * np.hanning(len(x)), nfft)
    P = abs(a) ** 2
    delta = q[1]
    if f is None:
        raise ValueError()
    # Estimate f0 from the joint evidence of the lowest six harmonics, then refine locally.
    candidates = np.arange(f * 0.91, f * 1.09, delta / 12)
    idx = candidates[:, None] * np.arange(1, 7) / delta
    S = np.interp(idx, np.arange(len(q)), P)
    fo = candidates[np.argmax(np.sqrt(S).sum(1))]
    hs = fo * np.arange(1.0, 16.0)
    h = np.clip(np.round(hs / delta).astype(int), 1, len(q) - 2)
    fh = freq_peak(P, hs, delta) / np.arange(1.0, 16.0)
    fo = np.average(fh[:6], weights=P[h[:6]] + 1e-24)
    spread = max(2 * fs / len(x), 32.0)
    # Power near each harmonic, and separately power in the bins >2 main lobes from a harmonic.
    coeff = np.round(q / fo).astype(int)
    near = np.abs(q - fo * coeff) <= spread
    E = np.bincount(coeff[near], weights=P[near], minlength=18)[1:16]
    residual = P[(q >= 160) & (q <= 11000) & (~near)].sum()
    total = P[(q >= 160) & (q <= 11000)].sum() + 1e-24

    def band(l, r):
        return db(P[(q >= l) & (q < r)].sum() / total)

    return np.r_[
        1200 * np.log2(fo / f),
        db(np.mean(x * x)),
        db(residual / total),
        np.dot(q, P) / (P.sum() + 1e-30),
        band(160, 650),
        band(650, 1400),
        band(1400, 2500),
        band(2500, 4500),
        band(4500, 9000),
        db(E / total),
    ]


def target(keys=KEYS):
    a = read_json(CAL / "detache.json")

    def sel(k):
        return [r for r in a if r["midi"] == k and r["id"].startswith("detache_p_")]

    def vec(x):
        return np.r_[
            0.0,
            x["rms_db"],
            x["resid_db"],
            x["power_centroid"],
            x["bands_db"],
            x["harm_db"],
        ]

    return np.vstack([np.median([vec(x) for x in sel(k)], axis=0) for k in keys])


def subharmonic(A):
    return 10 * np.log10(1e-12 + np.sum(10 ** (0.1 * A[:, 9:23:2]), 1))


def body_loss(A, REF):
    if A.shape != REF.shape or not np.isfinite(A).all() or any(A[:, 1] < -75):
        return 4e3

    def err(x):
        return np.mean(np.sqrt(1.0 + x * x) - 1.0)

    def rel(x):
        return x - np.mean(x)

    def power(a, b):
        return (np.maximum(-36.0, a) - np.maximum(-36.0, b)) / 6.0

    # More leverage on the strongest audible partials in the real instrument.
    real = REF[:, 9:18]
    mag = A[:, 9:18]
    diff = power(mag, real)
    h = err(
        diff
        * np.array([1.25, 1.30, 1.2, 1.25, 1.18, 1.1, 0.63, 0.50, 0.46])
        * (1.0 + 0.55 * (real > -12))
    )
    # Long-bow level is relative across pitches; absolute microphone gain is unknown.
    b = err(power(A[:, 4:9], REF[:, 4:9]) * np.array([0.65, 1.30, 1.48, 1.0, 0.80]))
    cent = err(np.log2(np.maximum(230, A[:, 3]) / REF[:, 3]) / 0.27)
    lev = err(rel(A[:, 1] - 0.7 * REF[:, 1]) / 3.0)
    spread = err(rel(A[:, 1]) / 4.0)
    texture = err(np.maximum(0.0, A[:, 2] - np.clip(REF[:, 2], -27.0, -23.0)) / 4.2)
    tune = err(A[:, 0] / 11.0)
    # Inverse-SNR gate; energetic zones between partials are not formants.
    contour = err(
        (
            np.diff(np.maximum(-28.0, mag[:, :5]), axis=1)
            - np.diff(np.maximum(-28.0, real[:, :5]), axis=1)
        )
        / 9.0
    )
    return float(
        1.9 * h
        + 1.2 * b
        + 0.76 * cent
        + 1.25 * lev
        + 0.50 * spread
        + 2.1 * texture
        + 0.42 * tune
        + 0.34 * contour
    )


BASE_CENTER = (0.106, 0.105)
SPEED = [(0.17, 0.255), (0.199, 0.325)]
GRIP = [(0.247, 0.229), (0.291, 0.256)]
PEG = [-7.0, -6.0]


def one(k, fast, d=dur, reverse=1.0):
    s = int(k >= 69)
    return trial(
        k,
        reverse * SPEED[s][fast],
        BASE_CENTER[s] + (0.001 if not fast else -0.0007),
        GRIP[s][fast],
        d,
        dev=PEG[s],
    )


def rim_sequence(keys=KEYS):
    strokes = []
    for idx, k in enumerate(keys):
        a = one(k, 0)
        b = one(k, 1)
        x = smooth((np.arange(len(a)) * 0.001 - 0.163) / 0.051)[:, None]
        # Alternate gradually accelerating and decelerating strokes.
        strokes.append(a + (b - a) * (1 - x if idx % 2 == 0 else x))
    return np.vstack(strokes + [strokes[-1][-1:]])


def features(y, keys=KEYS):
    a = []
    for i, k in enumerate(keys):
        b = round(i * dur * 48000)
        for u in [0.091, 0.236]:
            n = b + round(u * 48000)
            a.append(spectrum(y[n : n + 3072], 48000, hz(k)))
    return np.array(a)


def cost(a, t):
    if not np.isfinite(a).all() or np.min(a[:, 1]) < -74:
        return 1.0e3
    score = (body_loss(a[0::2], t[0::2]) + body_loss(a[1::2], t[1::2])) * 0.5
    # If almost all power lands at even harmonics, check for pitch doubling.
    penalty = max(0.0, -15.0 - np.min(subharmonic(a)))
    toohigh = max(0.0, np.max(abs(a[:, 0])) - 17.0)
    shift = np.abs(np.log2(np.maximum(250, a[1::2, 3]) / np.maximum(250, a[::2, 3])))
    shake = np.mean((np.maximum(0.0, abs(a[1::2, 1] - a[0::2, 1]) - 4.0) / 4) ** 2)
    balance = np.mean(np.maximum(0.0, abs(a[:, 1] - np.median(a[:, 1])) - 4.0) ** 2)
    hf = np.mean(np.maximum(0.0, a[:, 8] - np.clip(t[:, 8], -35.0, -21.0)))
    miss = np.mean(
        np.maximum(0.0, (t[:, 9:15] - a[:, 9:15]) - 6.0) * (t[:, 9:15] > -8.0)
    )
    return float(
        score
        + 0.14 * penalty
        + 0.05 * toohigh
        + 0.38 * np.mean(shift)
        + 0.30 * shake
        + 0.018 * balance
        + 0.035 * hf
        + 0.073 * miss
    )


def pad_sequence():
    strokes = []
    for i, k in enumerate(KEYS):
        s = int(k >= 69)

        def drive(j, s=s, k=k, i=i):
            speed = [(0.176, 0.216), (0.253, 0.308)][j][s]
            tip = [(0.1065, 0.1056), (0.105, 0.1045)][j][s]
            eta = [(0.278, 0.35), (0.270, 0.333)][j][s]
            return trial(
                k, (-1 if i % 2 else 1.0) * speed, tip, eta, dur, dev=(-10.0, -11.0)[s]
            )

        a, b = drive(0), drive(1)
        u = smooth((np.arange(len(a)) * 0.001 - 0.165) / 0.047)[:, None]
        strokes.append(a + (b - a) * (1.0 - u if i % 3 == 0 else u))
    result = np.vstack(strokes + [strokes[-1][-1:]])
    position = 0.32 + np.cumsum(result[:, 0]) * 0.001
    assert position.min() > 0.03 and position.max() < 0.71
    return result


def measurements(y):
    b = []
    for j, k in enumerate(KEYS):
        base = round(j * dur * 48000)
        for t0 in [(0.080, 0.111), (0.227, 0.259)]:
            z = [
                spectrum(
                    y[base + round(t * 48000) : base + round(t * 48000) + 3072],
                    48000,
                    hz(k),
                )
                for t in t0
            ]
            b.append(np.mean(z, 0))
    return np.asarray(b)


def objective(a, t):
    if not np.isfinite(a).all() or min(a[:, 1]) < -73:
        return 1.0e3
    low, high = a[::2], a[1::2]

    def norm(z):
        return np.sqrt(1.0 + z * z) - 1.0

    def dbdiff(x, y, floor=-35):
        return np.maximum(x, floor) - np.maximum(y, floor)

    ref, amp = t[:, 9:15], a[:, 9:15]
    # Treat all 9 pitches equally. Reward recovery of substantial components;
    # avoid an excessive relative weight on components below the audible floor.
    partials = norm(dbdiff(amp, ref) / 4.2) * (1.0 + 0.64 * (ref > -13.0))
    band = norm(dbdiff(a[:, 4:9], t[:, 4:9]) / 4.7)
    hshape = np.linalg.norm(10 ** (0.05 * amp) - 10 ** (0.05 * ref), axis=1)
    level = a[:, 1] - 0.60 * t[:, 1]
    level = level - np.mean(level.reshape(-1, 2), 0)[np.arange(len(a)) % 2]
    return float(
        1.58 * partials.mean()
        + 0.63 * partials.mean(1).max()
        + 0.86 * band.mean()
        + 0.56 * norm(np.log2(a[:, 3] / t[:, 3]) / 0.30).mean()
        + 1.85 * hshape.mean()
        + 1.12 * hshape.max()
        + 0.47 * norm(level / 3.0).mean()
        + 0.16 * norm(a[:, 0] / 8).mean()
        + 0.36 * norm(np.maximum(0.0, abs(a[:, 0]) - 9.0) / 7.0).max()
        + 0.50
        * norm(np.maximum(0.0, a[:, 2] - np.clip(t[:, 2], -28.0, -22.0)) / 4).mean()
        + 0.24 * norm(np.maximum(0.0, a[:, 8] - np.maximum(-34.0, t[:, 8])) / 4).mean()
        + 0.40 * norm(np.log2(high[:, 3] / low[:, 3]) / 0.30).mean()
        + 0.22 * norm(np.maximum(0.0, -11.0 - subharmonic(a)) / 3).max()
        + 0.33 * norm(np.maximum(0.0, -9.0 - subharmonic(a)) / 3).mean()
    )


def setup(name, root):
    if name not in ("cloud", "box3"):
        raise ValueError(name)
    padded = name == "cloud"
    config = read_json(CAL / (name + ".json"))
    pattern = pad_sequence() if padded else rim_sequence()
    root.mkdir(exist_ok=True, parents=True)
    path = root / "isolated.f64"
    pattern.astype("<f8").tofile(path)
    env = environment(TAKES["legato-dry" if padded else "v60-dry"])
    env.pop("ERHU_STOP", None)
    if padded:
        env["ERHU_FROG"] = ".32"
        env["ERHU_RAD"] = str(INPUTS / (config["prior"] + ".json"))
    else:
        env.pop("ERHU_FROG")
        env.pop("ERHU_RAD")
    if digest(path) != config["control_sha256"]:
        print(f"{name} training motion hash differs from Windows reference")
    return config, path, env


def score(binary, name, body, control, env, wav):
    info = simulate(binary, control, wav, body, env)
    y, sr = sf.read(wav, always_2d=True)
    if sr != 48000:
        raise ValueError("wrong sample rate")
    measure, compare = (
        (measurements, objective) if name == "cloud" else (features, cost)
    )
    vec = measure(y.mean(1))
    return compare(vec, np.repeat(target(KEYS), 2, axis=0)), vec, info


def verify(binary, name, root):
    config, path, env = setup(name, root)
    loss, vec, info = score(
        binary, name, INPUTS / (name + ".json"), path, env, root / "check.wav"
    )
    print(f"{name}: body loss {loss:.8f}, recorded {config['loss']:.8f}", flush=True)
    report = {
        "loss": loss,
        "expected": config["loss"],
        "render": info,
        "measurements": vec.tolist(),
    }
    save(root / "check.json", report)
    return abs(loss - config["loss"]) < 0.001


def search(binary, name, root, workers, limit=None):
    config, control, env = setup(name, root)
    limits = config["params"]
    dim = len(limits)
    folder = CAL if name == "box3" else INPUTS
    template = read_json(folder / (config["init"] + ".json"))
    init = dict(template["params"])
    mean = np.clip(
        np.array(
            [
                np.log(init[k] / a) / np.log(b / a) if m else (init[k] - a) / (b - a)
                for k, a, b, m in limits
            ]
        ),
        0.0,
        1.0,
    )

    def spec(z):
        r = init.copy()
        for v, (k, a, b, m) in zip(z, limits):
            r[k] = float(np.clip(a * (b / a) ** v if m else a + (b - a) * v, a, b))
        r["bow.beta"] = 0.1055
        r["bow.schelleng_ratio"] = 0.269
        return {"instrument": "erhu", "params": list(r.items())}

    def fit(pair):
        j, z = pair
        path = root / f"spec{j}.json"
        save(path, spec(z))
        loss, vec, info = score(binary, name, path, control, env, root / f"test{j}.wav")
        return loss, z, vec, info

    start = time.time()
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    sigma = config["sigma"]
    gens = config["gens"] if limit is None else limit
    best = float("inf")
    history = []
    lam = 12
    mu = lam // 2
    C = np.eye(dim)
    w = np.log(mu + 0.5) - np.log(1 + np.arange(mu))
    w /= sum(w)
    eff = 1.0 / (w @ w)
    cc = (4.0 + eff / dim) / (dim + 4.0 + 2 * eff / dim)
    cs = (eff + 2) / (dim + eff + 5)
    c1 = 2 / ((dim + 1.3) ** 2 + eff)
    cm = min(1.0 - c1, 2 * (eff - 2 + 1 / eff) / ((dim + 2) ** 2 + eff))
    damp = 1 + 2 * max(0, np.sqrt((eff - 1) / (dim + 1)) - 1) + cs
    expected = np.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))
    ps = np.zeros(dim)
    pc = np.zeros(dim)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as threads:
        for i in range(gens):
            vals, basis = np.linalg.eigh(C)
            rootC = (basis * np.sqrt(vals)) @ basis.T
            invC = (basis * (1 / np.sqrt(vals))) @ basis.T
            cloud = np.clip(
                mean + sigma * rng.normal(size=(lam, dim)) @ rootC, 0.0, 1.0
            )
            if i == 0:
                cloud[0] = mean
                q = 3 if name == "cloud" else lam - 1
                cloud[1 : q + 1] = qmc.LatinHypercube(dim, seed=seed).random(q)
            rows = list(threads.map(fit, enumerate(cloud)))
            rows.sort(key=lambda r: r[0])
            if rows[0][0] < best:
                best, z, v, info = rows[0]
                save(root / (name + ".json"), spec(z))
                (root / f"best{i:02}.json").write_text(json.dumps(spec(z), indent=2))
                (root / "fit.json").write_text(
                    json.dumps(
                        {
                            "generation": i,
                            "loss": best,
                            "render": info,
                            "measurements": v.tolist(),
                        },
                        indent=1,
                    )
                )
            allcosts = [r[0] for r in rows]
            print(
                f"{i:02d} t{time.time() - start:.0f}s best {best:.3f}, "
                f"round {min(allcosts):.3f}/{np.median(allcosts):.2f}  sigma {sigma:.3f}",
                flush=True,
            )
            history.append(
                {
                    "generation": i,
                    "best": float(best),
                    "losses": list(map(float, allcosts)),
                    "sigma": float(sigma),
                }
            )
            save(root / "history.json", history)
            yy = (np.array([r[1] for r in rows[:mu]]) - mean) / sigma
            y = w @ yy
            mean = np.clip(mean + sigma * y, 0.0, 1.0)
            ps = (1 - cs) * ps + np.sqrt(cs * (2.0 - cs) * eff) * invC @ y
            hs = (
                np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * i + 2))
                < (1.4 + 2 / (dim + 1)) * expected
            )
            pc = (1 - cc) * pc + int(hs) * np.sqrt(cc * (2 - cc) * eff) * y
            C = (
                (1 - c1 - cm + c1 * (1 - int(hs)) * cc * (2 - cc)) * C
                + c1 * np.outer(pc, pc)
                + cm * (yy.T * w) @ yy
            )
            sigma *= np.exp(cs / damp * (np.linalg.norm(ps) / expected - 1))

    print(f"{name} winner {best:.9f} (reference {config['loss']:.9f})")
    return best
