#!/usr/bin/env python3
"""
Thin score adapter executing UNMODIFIED upstream rodrigodzf/jaxdiffmodal (DAFx24/25)
Foppl-von Karman nonlinear modal plate solver (exact compute_coupling_matrix + make_vk_nl_fn
+ solve_sv_one_step from jaxdiffmodal) with 144 transverse flexural modes spanning ~38 Hz .. 4.2 kHz
and 20 Airy stress modes.
"""
import math, pathlib, time
import numpy as np, soundfile as sf
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from jaxdiffmodal.coupling import compute_coupling_matrix
from jaxdiffmodal.ftm import (
    PlateParameters,
    damping_term,
    evaluate_rectangular_eigenfunctions,
    plate_eigenvalues,
    plate_wavenumbers,
    stiffness_term,
)
from jaxdiffmodal.time_integrators import make_vk_nl_fn, solve_sv_one_step

GDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/idiophones/bronze_gong")
DUR = 25.50
SR = 48000
dt = 1.0 / SR
N_STEPS = int(round(DUR * SR))

events = []
for line in (GDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, m, v = line.split()
    events.append((float(o), float(du), int(m), int(v)))

# Thin B20 bronze gong plate (0.48m x 0.45m x 2.0mm -> f1 ~ 35 Hz, 144 modes span 35 Hz .. 4.1 kHz!)
# Realistic orchestral tam-tam damping (d1=1.45, d3=0.00030 so 0-16s stays warm and 19-25.5s decays cleanly)
plate_params = PlateParameters(
    Ts0=0.0,
    d1=1.45,
    d3=0.00030,
    rho=8600.0,
    E=1.1e11,
    nu=0.34,
    l1=0.48,
    l2=0.45,
    h=0.0020,
)
n_modes_x, n_modes_y = 18, 18
n_modes = 144  # full broadband flexural spectrum up to ~4 kHz
n_psi = 20     # 20 Airy stress potential modes

t_setup0 = time.perf_counter()
wnx, wny = plate_wavenumbers(n_modes_x, n_modes_y, plate_params.l1, plate_params.l2)
lambda_mu_2d = plate_eigenvalues(wnx, wny)
indices = np.argsort(lambda_mu_2d.ravel())[:n_modes]
ky_indices, kx_indices = np.unravel_index(indices, lambda_mu_2d.shape)
ky_indices, kx_indices = ky_indices + 1, kx_indices + 1
selected_indices = np.stack([kx_indices, ky_indices], axis=-1)
lambda_mu = lambda_mu_2d.ravel()[indices]

omega_mu_squared = stiffness_term(plate_params, lambda_mu)
gamma2_mu = damping_term(plate_params, lambda_mu)
freqs_hz = np.sqrt(np.asarray(omega_mu_squared)) / (2.0 * math.pi)
print(f"jaxdiffmodal FvK bronze plate: {n_modes} modes, f1={freqs_hz[0]:.2f}Hz .. fmax={freqs_hz[-1]:.1f}Hz")

H0, H1, H2 = compute_coupling_matrix(
    n_psi, n_modes, plate_params.l1, plate_params.l2, kx_indices, ky_indices
)
plate_norm = 0.25 * plate_params.l1 * plate_params.l2
scale = plate_params.E / (2.0 * plate_params.rho * plate_norm)
H1_scaled = jnp.array(H1 * np.sqrt(scale))
print(f"Computed FvK coupling tensor H1 {H1_scaled.shape} in {time.perf_counter()-t_setup0:.2f}s")

weights_ex = evaluate_rectangular_eigenfunctions(
    selected_indices, (0.43 * plate_params.l1, 0.47 * plate_params.l2), params=plate_params
) / (plate_params.rho * plate_params.h)
weights_L = evaluate_rectangular_eigenfunctions(
    selected_indices, (0.27 * plate_params.l1, 0.34 * plate_params.l2), params=plate_params
)
weights_R = evaluate_rectangular_eigenfunctions(
    selected_indices, (0.71 * plate_params.l1, 0.63 * plate_params.l2), params=plate_params
)

# Calibrated soft yarn-beater force for 157-stroke continuous roll:
# Keeps 0-16.5s warm & linear-to-mildly-nonlinear, then crosses FvK wave-turbulence threshold
# right at the ff climax crash (t=17.3-18.3s, vel=115..127) without premature saturation!
force_t = np.zeros(N_STEPS, dtype=np.float64)
for idx, (o, du, m, v) in enumerate(events):
    vn = max(0.05, v / 127.0)
    amp = 4.0 + 72.0 * (vn ** 1.65)
    hit_dur = 0.0130 - 0.0055 * vn
    s0 = int(round(o * SR))
    nh = max(8, int(round(hit_dur * SR)))
    end = min(N_STEPS, s0 + nh)
    if s0 < end:
        t_loc = np.linspace(0.0, math.pi, end - s0)
        force_t[s0:end] += amp * (np.sin(t_loc) ** 2)

modal_excitation = jnp.asarray(np.outer(force_t, weights_ex))
nl_fn = make_vk_nl_fn(H1_scaled)

t0 = time.perf_counter()
_, modal_sol, modal_vel = solve_sv_one_step(
    jnp.asarray(gamma2_mu),
    jnp.asarray(omega_mu_squared),
    dt,
    nl_fn=nl_fn,
    xs=modal_excitation,
)
modal_sol.block_until_ready()
wall = time.perf_counter() - t0

vel_np = np.asarray(modal_vel)
if not np.all(np.isfinite(vel_np)):
    raise RuntimeError("Non-finite samples in jaxdiffmodal FvK solve! Reduce force slightly.")
yL = vel_np @ np.asarray(weights_L)
yR = vel_np @ np.asarray(weights_R)
y = np.stack([yL, yR], axis=1)
pk = float(np.max(np.abs(y)))
y = np.clip(y * ((10.0 ** (-1.0 / 20.0)) / max(pk, 1e-12)), -1.0, 1.0)
sf.write(str(GDIR / "renders/acad_jaxdiffmodal_vkplate.wav"), y, SR, subtype="PCM_16")
print(f"jaxdiffmodal 144m FvK plate rendered {DUR}s in {wall:.3f}s (RTF={wall/DUR:.4f}), raw_pk={pk:.6e}")
