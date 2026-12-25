#!/usr/bin/env python3
"""
Thin score adapter executing UNMODIFIED upstream Edinburgh-Acoustics-and-Audio-Group/ness
(Stefan Bilbao & Craig Webb's 3D MultiPlate3D: AirboxIndexed + cylindrical drumshell + circular
membrane FDTD, GPU CUDA accelerated via ness-framework-gpu) across all 4 calibrated orchestral
timpani kettles (G2, B2, C#3, E3) for Elliott Carter's Eight Pieces for Four Timpani: VIII. March!
"""
import math, pathlib, subprocess, tempfile, time
from fractions import Fraction
import numpy as np, soundfile as sf
from scipy import signal

NESS_GPU = "/home/lyk/code/amphion/benchmarks/_upstream/bin/ness-framework-gpu"
TDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/membranophones/timpani")
DUR = 22.50
SR_SIM = 8000  # 4 kHz Nyquist (>3x above entire timpani kettle bandwidth; 16x faster 3D FDTD!)

KETTLES = [
    {"midi": 43, "name": "G2",  "f0": 440.0 * 2**((43-69)/12.0), "R": 0.40, "pan": -0.55, "T_init": 987.0},
    {"midi": 47, "name": "B2",  "f0": 440.0 * 2**((47-69)/12.0), "R": 0.36, "pan": -0.18, "T_init": 1039.0},
    {"midi": 49, "name": "Cs3", "f0": 440.0 * 2**((49-69)/12.0), "R": 0.33, "pan":  0.18, "T_init": 1077.0},
    {"midi": 52, "name": "E3",  "f0": 440.0 * 2**((52-69)/12.0), "R": 0.29, "pan":  0.55, "T_init": 1235.0},
]

events = []
for line in (TDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, m, v = line.split()
    events.append((float(o), float(du), int(m), int(v)))

def make_kettle_inst(R: float, T: float, sr: int) -> str:
    box_xy = round(2.0 * R + 0.16, 3)
    H_shell = round(0.85 * R, 3)
    box_z = round(H_shell + 0.22, 3)
    bz = round(-0.5 * H_shell - 0.04, 3)
    cz = round(bz + H_shell, 3)
    z_mic = round(0.5 * box_z - 0.04, 3)
    # Note: NESS InstrumentParserMP3D::adjustPos maps airbox_output coords in [-1, 1] -> [0, 1] of box!
    # Kettle rim is at cz (+0.13m, ~+0.46 normalized); place overhead stereo mics OUTSIDE at z = +0.86.
    return f"""# mpversion 0.1
samplerate {sr}
airbox {box_xy} {box_xy} {box_z} 340.0 1.21
drumshell kettle 0.0 0.0 {bz} {R} {H_shell}
membrane drumtop {R} 0.0 0.0 {cz} 1350.0 0.00019 {T:.2f} 3.5e9 0.35 3.6 0.00035
airbox_output 0.32 0.22 0.86 -0.35
airbox_output -0.32 -0.22 0.86 0.35
"""

def probe_kettle_f0(kinfo: dict, T: float, td: pathlib.Path) -> float:
    inst = td / f"probe_{kinfo['name']}.txt"
    sc = td / f"probe_{kinfo['name']}_s.txt"
    out = td / f"probe_{kinfo['name']}_o"
    inst.write_text(make_kettle_inst(kinfo["R"], T, SR_SIM))
    sc.write_text("duration 0.40\nstrike 0.02 drumtop 0.72 0.50 0.006 40.0\n")
    subprocess.run(
        [NESS_GPU, "-i", str(inst), "-s", str(sc), "-o", str(out), "-c", "stereo", "-linear", "-iterinv", "4"],
        env={"NESS_LOG_LEVEL": "5", "PATH": "/usr/bin:/bin"},
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    y, sr_in = sf.read(str(td / f"probe_{kinfo['name']}_o-mix.wav"), always_2d=True)
    m = y[int(0.05*sr_in):].mean(axis=1)
    sp = np.abs(np.fft.rfft(m * np.hanning(len(m)), n=32768))
    fr = np.fft.rfftfreq(32768, 1/sr_in)
    mk = (fr >= 0.80 * kinfo["f0"]) & (fr <= 1.22 * kinfo["f0"])
    return float(fr[mk][np.argmax(sp[mk])])

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    t_cal0 = time.perf_counter()
    cal_T = {}
    for k in KETTLES:
        T = k["T_init"]
        for _ in range(2):
            f_meas = probe_kettle_f0(k, T, td)
            T = T * ((k["f0"] / max(f_meas, 20.0)) ** 2)
        f_fin = probe_kettle_f0(k, T, td)
        cal_T[k["midi"]] = T
        print(f"Calibrated NESS 3D GPU kettle {k['name']} (target {k['f0']:.2f} Hz): T={T:.1f} N/m -> f0={f_fin:.2f} Hz", flush=True)
    print(f"Calibration total: {time.perf_counter()-t_cal0:.1f}s", flush=True)

    t_all0 = time.perf_counter()
    mixL = np.zeros(int(round(DUR * 48000)), dtype=np.float64)
    mixR = np.zeros(int(round(DUR * 48000)), dtype=np.float64)
    for k in KETTLES:
        kevs = [e for e in events if e[2] == k["midi"]]
        inst = td / f"k_{k['name']}.txt"
        sc = td / f"k_{k['name']}_s.txt"
        out = td / f"k_{k['name']}_o"
        inst.write_text(make_kettle_inst(k["R"], cal_T[k["midi"]], SR_SIM))
        lines = [f"duration {DUR:.4f}"]
        for idx, (o, du, m, v) in enumerate(kevs):
            vn = max(0.05, v / 127.0)
            amp = 6.0 + 75.0 * (vn ** 1.6)
            hit_dur = 0.0065 - 0.0020 * vn
            sx = 0.72 + 0.03 * math.sin(idx * 1.5)
            sy = 0.50 + 0.04 * math.cos(idx * 1.1)
            lines.append(f"strike {o:.6f} drumtop {sx:.4f} {sy:.4f} {hit_dur:.6f} {amp:.3f}")
        sc.write_text("\n".join(lines) + "\n")
        tk0 = time.perf_counter()
        subprocess.run(
            [NESS_GPU, "-i", str(inst), "-s", str(sc), "-o", str(out), "-c", "stereo", "-linear", "-iterinv", "4"],
            env={"NESS_LOG_LEVEL": "4", "PATH": "/usr/bin:/bin"},
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        kw = time.perf_counter() - tk0
        y, sr_in = sf.read(str(td / f"k_{k['name']}_o-mix.wav"), always_2d=True)
        m = y.mean(axis=1)
        fr = Fraction(48000, sr_in).limit_denominator(1000)
        m48 = signal.resample_poly(m, fr.numerator, fr.denominator)
        n_tot = int(round(DUR * 48000))
        if len(m48) < n_tot: m48 = np.pad(m48, (0, n_tot - len(m48)))
        else: m48 = m48[:n_tot]
        ang = (k["pan"] * 0.5 + 0.5) * (math.pi * 0.5)
        mixL += m48 * math.cos(ang)
        mixR += m48 * math.sin(ang)
        print(f"  Kettle {k['name']} rendered in {kw:.2f}s (sr_in={sr_in}), rms={20*math.log10(float(np.sqrt(np.mean(m48**2)))+1e-12):.1f}dB", flush=True)
    wall = time.perf_counter() - t_all0
    y = np.stack([mixL, mixR], axis=1)
    pk = float(np.max(np.abs(y)))
    y = np.clip(y * ((10**(-1/20)) / max(pk, 1e-12)), -1, 1)
    sf.write(str(TDIR / "renders/acad_ness_3d_timpani.wav"), y, 48000, subtype="PCM_16")
    print(f"NESS 3D GPU 4-Kettle Timpani rendered {DUR}s in {wall:.2f}s (RTF={wall/DUR:.3f}), raw_pk={pk:.6f}", flush=True)
