#!/usr/bin/env python3
"""
Thin score adapter executing UNMODIFIED upstream Edinburgh-Acoustics-and-Audio-Group/ness
(Stefan Bilbao's 3D MultiPlate3D `bassdrum`: dual circular nonlinear/linear coupled membranes
`drumtop` + `drumbottom` embedded inside a cylindrical shell in a 3D FDTD `AirboxIndexed`).
Note honestly: Open-source NESS v0.1.1 includes Bilbao's 3D dual-head airbox drum model but does
NOT ship the separate unilateral 16-wire snare-bed extension from Bilbao & Torin (JASA 2015).
"""
import math, pathlib, subprocess, tempfile, time
from fractions import Fraction
import numpy as np, soundfile as sf
from scipy import signal

NESS_GPU = "/home/lyk/code/amphion/benchmarks/_upstream/bin/ness-framework-gpu"
SDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/membranophones/snare_drum")
DUR = 19.15
SR_SIM = 16000  # 8 kHz Nyquist captures full dual-head membrane + cavity acoustics on RTX 2080 Ti

events = []
for line in (SDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, m, v = line.split()
    events.append((float(o), float(du), int(m), int(v)))

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    # 14-inch concert snare geometry (R=0.178m, H_shell=0.15m) embedded in tight 0.48x0.48x0.36m 3D airbox
    # Mylar batter/resonant heads: rho=1350 kg/m^3, H=0.20mm, T=2800 N/m (f1 ~ 215 Hz!), E=3.5e9, nu=0.35, T60=0.42s, sig1=0.0008
    inst_txt = td / "snare_3d.txt"
    # Note: NESS InstrumentParserMP3D::adjustPos maps airbox_output coords in [-1, 1] -> [0, 1] of box!
    # Shell spans z in [-0.36, +0.36] normalized; place mics OUTSIDE the drum at z = +0.82 (batter) & -0.82 (resonant).
    inst_txt.write_text(f"""# mpversion 0.1
samplerate {SR_SIM}
bassdrum 0.56 0.56 0.42 340.0 1.21 0.15 0.178 1350.0 0.00020 2600.0 3.5e9 0.35 0.42 0.0008
airbox_output 0.35 0.25 0.82 -0.3
airbox_output -0.35 -0.25 -0.82 0.3
""")
    score_lines = [f"duration {DUR:.4f}"]
    for idx, (o, du, m, v) in enumerate(events):
        vn = max(0.05, v / 127.0)
        amp = 4.0 + 75.0 * (vn ** 1.8)
        hit_dur = 0.0020 - 0.0008 * vn
        sx = 0.45 + 0.06 * math.sin(idx * 1.9)
        sy = 0.48 + 0.06 * math.cos(idx * 1.3)
        score_lines.append(f"strike {o:.6f} drumtop {sx:.4f} {sy:.4f} {hit_dur:.6f} {amp:.3f}")
    score_txt = td / "snare_score.txt"
    score_txt.write_text("\n".join(score_lines) + "\n")

    out_base = td / "ness_snare"
    t0 = time.perf_counter()
    res = subprocess.run(
        [NESS_GPU, "-i", str(inst_txt), "-s", str(score_txt), "-o", str(out_base), "-c", "stereo", "-linear", "-iterinv", "4", "-max_threads", "1"],
        env={"NESS_LOG_LEVEL": "3", "PATH": "/usr/bin:/bin"},
        capture_output=True, text=True, check=True
    )
    wall = time.perf_counter() - t0
    print(res.stderr[-300:])
    y, sr_in = sf.read(str(td / "ness_snare-mix.wav"), always_2d=True)
    mono = y.mean(axis=1)
    if sr_in != 48000:
        fr = Fraction(48000, sr_in).limit_denominator(1000)
        mono = signal.resample_poly(mono, fr.numerator, fr.denominator)
    n_tot = int(round(DUR * 48000))
    if len(mono) < n_tot: mono = np.pad(mono, (0, n_tot - len(mono)))
    else: mono = mono[:n_tot]
    pk = float(np.max(np.abs(mono)))
    mono = np.clip(mono * ((10**(-1/20)) / max(pk, 1e-12)), -1, 1)
    sf.write(str(SDIR / "renders/acad_ness_3d_dualhead_drum.wav"), mono, 48000, subtype="PCM_16")
    print(f"NESS 3D Dual-Head Drum rendered {DUR}s in {wall:.3f}s (RTF={wall/DUR:.4f}), raw_pk={pk:.6f}")
