"""Regenerate the passive radiation observer from isolated mechanical sweeps.

Only propagation to the receiver is differentiated. Every fitted observer is
checked against an independent full forward evaluation through the Rust core.
"""

from __future__ import annotations

import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from body_fit import CAL, KEYS, one, read_json, save, simulate, target, trial
from motion import hz
from scipy.optimize import minimize
from synthesis import INPUTS, TAKES, digest, environment

KEY = {"hall4": "v60-dry", "seat1": "v61-dry", "touch": "legato-dry"}


def sweep(name, alt, duration=0.52):
    trials = []
    for i, k in enumerate(KEYS):
        if name == "touch":
            s = int(k >= 69)
            v = [(0.179, 0.217), (0.250, 0.298)][alt][s]
            beta = (0.106, 0.105)[s] + (0.0008 if i % 2 else -0.0005)
            x = trial(
                k,
                (-1 if (i + alt) % 2 else 1.0) * v,
                beta,
                (0.278, 0.35)[s],
                duration,
                dev=(-10.0, -11.0)[s],
            )
            # The original observer fit used a common stop with independent
            # string tensions. Rim guidance was added later to the full score.
            x[:, 3:5] = np.min(x[:, 3:5], axis=1, keepdims=True)
        else:
            x = one(k, alt, duration, -1.0 if alt else 1.0)
        trials.append(x)
    return np.vstack(trials + [trials[-1][-1:]])


def capture(p, binary, preset, name, alt, env):
    p.mkdir(exist_ok=True)
    control = p / "sweep.f64"
    sweep(name, alt).astype("<f8").tofile(control)
    if digest(control) != read_json(CAL / (name + ".json"))["control_sha256"][alt]:
        print(f"{name} sweep {alt} differs from Windows reference")
    simulate(
        binary,
        control,
        p / "raw.wav",
        preset,
        dict(env, ERHU_CAPTURE=str(p / "motion")),
    )
    info = json.loads((p / "motion.json").read_text())
    f = np.array(info["frequencies"])
    m = len(f)
    signal = np.fromfile(p / "motion.f64", "<f8").reshape(-1, m + 1)
    delays = np.array(info["front"]).reshape(-1, m)
    # Tape the propagation state in modal coordinates. Each column is the
    # contribution to flow of one mode *before* pressure differentiation.
    flow = np.zeros_like(signal)
    n = len(signal)
    for i, c in enumerate(delays):
        flow[i:, :m] += signal[: n - i, :m] * c
    for i, c in enumerate(info["rear"]):
        j = i + info["delay"]
        flow[j:, m] += signal[: n - j, m] * c
    flow *= info["fs"] * info["gain"]
    yy = np.diff(flow.sum(1), prepend=0.0)
    ref, _sr = sf.read(p / "raw.wav", always_2d=True)
    peak = max(abs(yy - ref.mean(1)))
    print(p.name, "mode count", m, "max pressure replay error", peak, flush=True)
    if peak >= 2e-6:
        raise ValueError("pressure replay mismatch")
    np.save(p / "flow.npy", flow)

    (p / "motion.f64").unlink()


CONV = 10 / np.log(10.0)
BAND = [160.0, 650.0, 1400.0, 2500.0, 4500.0, 9000.0]


def setup(p, knots=12, cap=1.55, width=0.165):
    meta = json.loads((p / "0" / "motion.json").read_text())
    f = np.array(meta["frequencies"])
    low, high = 470.0, 9000.0
    w = np.exp(
        -0.5
        * (
            (
                np.log(f.clip(low, high))[:, None]
                - np.linspace(np.log(low), np.log(high), knots)
            )
            / width
        )
        ** 2
    )
    w /= np.maximum(1e-30, w.sum(1)[:, None])
    return w, {
        "f_min_hz": low,
        "f_max_hz": high,
        "rbf_width": width,
        "sigma_min_s_inv": 0.25,
        "sigma_max_s_inv": 18000.0,
        "max_admittance_log": 1.8,
        "max_rad_log": cap,
        "fdn_phi_min_rad": 0.0001,
        "fdn_phi_max_rad": 0.70,
        "fdn_gain_min": 0.05,
        "fdn_gain_max": 0.9999,
        "max_fdn_rad_log": 1.8,
    }


def project(x, basis, cap):
    t = np.tanh((basis @ x) / cap)
    g = np.exp(cap * t)
    return np.r_[g, 1.0], (g * (1.0 - t * t))[:, None] * basis


def preset(x, bounds):
    return {
        "instrument": "erhu",
        "bounds": bounds,
        "admittance_knots": [0.0] * len(x),
        "damp_knots": [0.0] * len(x),
        "rad_gain_knots": x.tolist(),
        "rad_parity_knots": [],
        "fdn_phi_logits": [],
        "fdn_gain_logits": [],
        "fdn_rad_log": [],
    }


class Tape:
    def __init__(self, p, n=3072):
        self.n = n
        seq = []
        self.keys = []
        self.levels = []
        for j in range(2):
            folder = p / str(j)
            raw = np.load(folder / "flow.npy", mmap_mode="r")

            dur = 0.52
            for i, k in enumerate(KEYS):
                self.keys.append(k)
                for t in [0.098, 0.178, 0.271, 0.358]:
                    a = round((i * dur + t) * 48000)
                    seq.append(raw[a - 1 : a + n])
        self.nw = 4
        self.flow = np.array(seq)
        self.flat = self.flow.reshape(-1, self.flow.shape[2])
        self.window = np.hanning(n)
        self.batch = len(self.keys)
        self.ref = target(self.keys)
        fq = np.fft.rfftfreq(n, 1.0 / 48000)
        mask = []
        for k in self.keys:
            # Four-bin support accounts for the measured pitch offsets of played notes.
            h = hz(k) * np.arange(1, 10)
            harm = abs(fq[None, :] - h[:, None]) < np.maximum(43.0, 0.024 * h[:, None])
            bands = [(fq >= lo) & (fq < hi) for lo, hi in itertools.pairwise(BAND)]
            common = (fq >= 160) & (fq < 11000)
            mask.append(np.vstack([common, fq * common, bands, harm]))
        self.mask = np.array(mask, dtype=float)
        self.want = np.concatenate([self.ref[:, 4:9], self.ref[:, 9:18]], 1)
        # A quiet distant upper partial should not set a hard null in a physical body.
        self.wgt = np.array(
            [
                0.5,
                1.3,
                1.35,
                1.05,
                1.2,
                1.52,
                1.43,
                1.51,
                1.39,
                1.35,
                1.29,
                0.84,
                0.57,
                0.46,
            ]
        )[None, :] * (1.0 + 0.46 * (self.want > -12.0))

    def adjoint(self, g):
        n, b, nw = self.n, self.batch, self.nw
        delayed = (self.flat @ g).reshape(-1, n + 1)
        x = delayed[:, 1:] - delayed[:, :-1]
        z = np.fft.rfft(x * self.window, axis=-1)
        power = (z.real * z.real + z.imag * z.imag).reshape(b, nw, -1).mean(1)
        e = (self.mask @ power[..., None])[..., 0]
        all_e = e[:, 0:1] + 1e-18
        relative = e[:, 2:] / all_e
        floor = 10 ** (-3.55)
        delta = CONV * np.log((relative + floor) / (10 ** (0.1 * self.want) + floor))
        scaled = delta / 5.0
        val = np.mean((np.sqrt(1.0 + scaled**2) - 1.0) * self.wgt)
        gr = self.wgt * scaled / np.sqrt(1.0 + scaled**2) / (5.0 * delta.size)
        de = np.zeros_like(e)
        de[:, 2:] = gr * CONV / (e[:, 2:] + floor * all_e)
        de[:, 0:1] = -(de[:, 2:] * relative).sum(1, keepdims=True)
        c = e[:, 1] / all_e[:, 0]
        dc = np.log(c / self.ref[:, 3])
        val += 0.36 * np.mean((dc / 0.25) ** 2)
        dlog = 0.72 * dc / (b * 0.25**2)
        de[:, 1] += dlog / e[:, 1]
        de[:, 0] -= dlog / e[:, 0]
        # Level is relative across keys, with one free global gain per bow speed.
        a = CONV * np.log(all_e[:, 0]) - 0.65 * self.ref[:, 1]
        a = a.reshape(2, -1)
        a -= a.mean(1, keepdims=True)
        val += 0.33 * np.mean((a / 4.0) ** 2)
        de[:, 0] += 0.66 * a.ravel() * CONV / (16.0 * b * all_e[:, 0])
        # Reverse pressure difference / travel-line history. The tape has already
        # contracted the time-shift operators for each mode separately.
        dP = (de[:, None, :] @ self.mask)[:, 0]
        dx = (
            np.fft.irfft(z * np.repeat(dP / nw, nw, axis=0), n=n, axis=1)
            * n
            * self.window
        )
        state_grad = np.zeros_like(delayed)
        state_grad[:, 1:] += dx
        state_grad[:, :-1] -= dx
        grad = state_grad.ravel() @ self.flat
        return val, grad


def optimize(binary, name, p, folder, env, body):
    k, cap, width, reg = 17, 1.60, 0.120, 0.026
    tag = name
    basis, bounds = setup(p, k, cap, width)
    tape = Tape(p)

    def fg(x):
        g, j = project(x, basis, cap)
        loss, grad = tape.adjoint(g)
        diff = np.diff(x)
        pen = reg * (np.mean(x * x) + 0.40 * np.mean(diff * diff))
        dp = reg * (2 * x / k + 0.80 * (np.r_[0.0, diff] - np.r_[diff, 0.0]) / (k - 1))
        return loss + pen, grad[:-1] @ j + dp

    x0 = np.zeros(k)
    result = {"tag": tag, "knots": k, "regularization": reg, "initial": fg(x0)[0]}

    def verify(x, key):
        eps = 2e-5
        a = fg(x)[1]
        b = np.array(
            [
                (fg(x + u * eps)[0] - fg(x - u * eps)[0]) / (2 * eps)
                for u in np.eye(len(x))
            ]
        )
        r = abs(a - b) / np.maximum(abs(a) + abs(b), 1e-7)
        print(key, "relative error", r.max(), flush=True)
        result[key] = {
            "rel": r.tolist(),
            "max_rel_err": r.max(),
            "max_abs_err": abs(a - b).max(),
        }
        if r.max() >= 1.0e-5:
            raise ValueError("finite difference check failed")

    verify(np.linspace(0.128, -0.211, k), "central_fd")
    sol = minimize(
        fg,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-2.4, 2.4)] * k,
        options={"maxiter": 110, "ftol": 1e-12, "gtol": 1e-7},
    )
    x = sol.x
    gains = project(x, basis, cap)[0]
    verify(x * 0.84 + 0.017, "near_fit_fd")
    print(
        "loss",
        round(result["initial"], 5),
        "->",
        round(sol.fun, 5),
        "gain min/max",
        min(gains),
        max(gains),
        "iters",
        sol.nit,
    )
    result.update(
        {
            "iters": sol.nit,
            "ok": bool(sol.success),
            "loss": sol.fun,
            "min": float(min(gains)),
            "max": float(max(gains)),
        }
    )
    dst = folder / (name + ".json")
    dst.write_text(json.dumps(preset(x, bounds), indent=2))
    fitted = dict(env, ERHU_RAD=str(dst))
    for j in range(2):
        d = p / str(j)
        simulate(binary, d / "sweep.f64", d / "fitted.wav", body, fitted)
        tape = np.load(d / "flow.npy", mmap_mode="r")
        audio, _sr = sf.read(d / "fitted.wav", always_2d=True)
        diff = np.diff(tape @ gains, prepend=0.0) - audio.mean(1)
        peak = np.max(abs(diff))
        print("Rust forward vs tape", peak)
        if peak >= 2e-6:
            raise ValueError("Rust forward mismatch")
        result["pressure_max_abs_" + str(j)] = float(peak)

    original = read_json(INPUTS / (name + ".json"))["rad_gain_knots"]
    result["max_abs_knot_delta"] = float(max(abs(np.array(original) - x)))
    result["reference_loss"] = read_json(CAL / (name + ".json"))["loss"]
    save(folder / (name + "-fit.json"), result)
    print(
        f"{name} maximum knot difference {result['max_abs_knot_delta']:.6g}", flush=True
    )
    return result


def refit(binary, name, folder):
    folder.mkdir(exist_ok=True, parents=True)
    take = TAKES[KEY[name]]
    body = INPUTS / (take["body"] + ".json")
    env = environment(take)
    env.pop("ERHU_RAD")
    if name == "touch":
        env["ERHU_FROG"] = ".338"
    else:
        env.pop("ERHU_FROG")
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        p = Path(tmp)
        for i in [0, 1]:
            capture(p / str(i), binary, body, name, i, env)
        return optimize(binary, name, p, folder, env, body)
