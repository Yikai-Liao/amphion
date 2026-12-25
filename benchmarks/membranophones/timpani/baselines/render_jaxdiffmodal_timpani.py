#!/usr/bin/env python3
"""
Thin score adapter executing UNMODIFIED upstream rodrigodzf/jaxdiffmodal (DAFx24/25)
tension-modulated nonlinear membrane/plate modal solver (PlateParameters with dominant
tension Ts0 + make_tm_nl_fn geometric tension pitch glide + solve_sv_one_step) across
4 calibrated kettles (G2, B2, C#3, E3) for Elliott Carter's VIII. March!
"""
import math, pathlib, time
import numpy as np, soundfile as sf
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jaxdiffmodal.ftm import (
    PlateParameters,
    damping_term,
    evaluate_rectangular_eigenfunctions,
    plate_eigenvalues,
    plate_wavenumbers,
    stiffness_term,
)
from jaxdiffmodal.time_integrators import make_tm_nl_fn, solve_sv_one_step

TDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/membranophones/timpani")
DUR = 22.50
SR = 48000
dt = 1.0 / SR
N_STEPS = int(round(DUR * SR))

events = []
for line in (TDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, m, v = line.split()
    events.append((float(o), float(du), int(m), int(v)))

KETTLES = [
    {"midi": 43, "name": "G2",  "f0": 440.0 * 2**((43-69)/12.0), "L": 0.72, "pan": -0.55},
    {"midi": 47, "name": "B2",  "f0": 440.0 * 2**((47-69)/12.0), "L": 0.65, "pan": -0.18},
    {"midi": 49, "name": "Cs3", "f0": 440.0 * 2**((49-69)/12.0), "L": 0.60, "pan":  0.18},
    {"midi": 52, "name": "E3",  "f0": 440.0 * 2**((52-69)/12.0), "L": 0.54, "pan":  0.55},
]

mixL = np.zeros(N_STEPS, dtype=np.float64)
mixR = np.zeros(N_STEPS, dtype=np.float64)
t_all = time.perf_counter()

for k in KETTLES:
    kevs = [e for e in events if e[2] == k["midi"]]
    # Mylar timpani head parameters (h=0.19mm, rho=1350 kg/m^3, E=3.5e9)
    # Calibrate tension Ts0 exactly so fundamental mode (1,1) hits exact A440 kettle f0!
    rho, h, L1, L2 = 1350.0, 0.00019, k["L"], k["L"] * 0.992
    # For simply-supported membrane: omega_11^2 = (Ts0 / (rho*h)) * ((pi/L1)^2 + (pi/L2)^2) + bending
    lam11 = (math.pi / L1)**2 + (math.pi / L2)**2
    D_bend = 3.5e9 * (h**3) / (12.0 * (1.0 - 0.35**2))
    omega_tgt_sq = (2.0 * math.pi * k["f0"])**2
    Ts0 = max(100.0, (omega_tgt_sq - (D_bend / (rho * h)) * (lam11**2)) * (rho * h) / lam11)
    # Wait: check jaxdiffmodal PlateParameters density units (rho*h or rho)! Probe exact f0 from stiffness_term!
    p = PlateParameters(Ts0=Ts0, d1=1.4, d3=0.0012, rho=rho, E=3.5e9, nu=0.35, l1=L1, l2=L2, h=h)
    wnx, wny = plate_wavenumbers(8, 8, L1, L2)
    lam2d = plate_eigenvalues(wnx, wny)
    idx = np.argsort(lam2d.ravel())[:36]
    ky_i, kx_i = np.unravel_index(idx, lam2d.shape)
    ky_i, kx_i = ky_i + 1, kx_i + 1
    sel = np.stack([kx_i, ky_i], axis=-1)
    lam = lam2d.ravel()[idx]
    om2 = stiffness_term(p, lam)
    f_meas = float(np.sqrt(om2[0]) / (2.0 * math.pi))
    # Exact Ts0 rescaling using upstream stiffness_term so f1 = exact k["f0"] to <0.1 cent!
    Ts0 = Ts0 * ((k["f0"] / f_meas) ** 2)
    p = PlateParameters(Ts0=Ts0, d1=1.4, d3=0.0012, rho=rho, E=3.5e9, nu=0.35, l1=L1, l2=L2, h=h)
    om2 = stiffness_term(p, lam)
    g2 = damping_term(p, lam)
    f_exact = float(np.sqrt(om2[0]) / (2.0 * math.pi))

    w_ex = evaluate_rectangular_eigenfunctions(sel, (0.31 * L1, 0.34 * L2), params=p) / (p.rho * p.h)
    w_out = evaluate_rectangular_eigenfunctions(sel, (0.64 * L1, 0.58 * L2), params=p)

    # Felt mallet force timeline for this kettle
    force_t = np.zeros(N_STEPS, dtype=np.float64)
    for o, du, m, v in kevs:
        vn = max(0.05, v / 127.0)
        amp = 2.0 + 38.0 * (vn ** 1.7)
        hit_dur = 0.0065 - 0.0020 * vn
        s0 = int(round(o * SR))
        nh = max(8, int(round(hit_dur * SR)))
        end = min(N_STEPS, s0 + nh)
        if s0 < end:
            t_loc = np.linspace(0.0, math.pi, end - s0)
            force_t[s0:end] += amp * (np.sin(t_loc) ** 2)

    # Upstream tension-modulated membrane nonlinearity (authentic timpani pitch glide!)
    plate_tau = (p.E * p.h) / (2.0 * L1 * L2 * (1.0 - p.nu**2)) / p.density
    plate_norm = 0.25 * L1 * L2
    factors = jnp.asarray(plate_tau * lam / plate_norm)
    nl_fn = make_tm_nl_fn(jnp.asarray(lam), factors)
    exc = jnp.asarray(np.outer(force_t, w_ex))

    _, q_sol, v_sol = solve_sv_one_step(jnp.asarray(g2), jnp.asarray(om2), dt, nl_fn=nl_fn, xs=exc)
    v_sol.block_until_ready()
    sig = np.asarray(v_sol) @ np.asarray(w_out)
    ang = (k["pan"] * 0.5 + 0.5) * (math.pi * 0.5)
    mixL += sig * math.cos(ang)
    mixR += sig * math.sin(ang)
    print(f"  jaxdiffmodal kettle {k['name']} (target {k['f0']:.2f}Hz -> exact {f_exact:.2f}Hz, {len(kevs)} hits) OK")

wall = time.perf_counter() - t_all
y = np.stack([mixL, mixR], axis=1)
pk = float(np.max(np.abs(y)))
y = np.clip(y * ((10**(-1/20)) / max(pk, 1e-12)), -1, 1)
sf.write(str(TDIR / "renders/acad_jaxdiffmodal_timpani.wav"), y, SR, subtype="PCM_16")
print(f"jaxdiffmodal 4-kettle Timpani rendered {DUR}s in {wall:.2f}s (RTF={wall/DUR:.4f}), raw_pk={pk:.6e}")
