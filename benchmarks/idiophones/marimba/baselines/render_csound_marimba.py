#!/usr/bin/env python3
"""
Thin MIDI/event adapter calling UNMODIFIED upstream Csound 7.0:
  1) acad_csound_bilbao_barmodel: Stefan Bilbao's upstream `barmodel` 1D stiff Euler-Bernoulli
     FDTD bar opcode (free-free boundaries kbcL=3, kbcR=3, calibrated iK -> exact A4=440Hz f0).
  2) oss_csound_cook_marimba: Perry Cook's upstream `marimba` physical modeling opcode
     with official STK rawwaves/marmstk1.raw excitation table.
"""
import math, pathlib, subprocess, tempfile, time
import numpy as np, soundfile as sf

CSOUND = "/home/lyk/code/amphion/benchmarks/_upstream/bin/csound"
MDIR = pathlib.Path("/home/lyk/code/amphion/benchmarks/idiophones/marimba")
STK_RAW = pathlib.Path("/home/lyk/code/amphion/benchmarks/_upstream/stk/rawwaves/marmstk1.raw")

events = []
for line in (MDIR / "events.txt").read_text().splitlines():
    if not line.strip() or line.startswith("#"): continue
    o, du, m, v = line.split()
    events.append((float(o), float(du), int(m), int(v)))
DUR = 28.08
SR = 48000

with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td)
    # Probe Csound barmodel with dcblock2 across 3 stiffness values to get exact K -> f0 map
    probe_f = {}
    for Ktest in (30.0, 60.0, 100.0):
        probe_csd = td / f"probe_{int(Ktest)}.csd"
        probe_wav = td / f"probe_{int(Ktest)}.wav"
        probe_csd.write_text(f"""<CsoundSynthesizer>
<CsOptions>
-W -f -o {probe_wav} -m0
</CsOptions>
<CsInstruments>
sr = {SR}
ksmps = 16
nchnls = 1
0dbfs = 1.0
instr 1
  a1 barmodel 3, 3, {Ktest}, 0.002, 0, 1.5, 0.5, 1000.0, 0.22
  a1 dcblock2 a1
  out a1
endin
</CsInstruments>
<CsScore>
i 1 0 0.6
</CsScore>
</CsoundSynthesizer>
""")
        subprocess.run([CSOUND, str(probe_csd)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y, _ = sf.read(str(probe_wav))
        # Use 0.05..0.55s steady decay so broadband strike transient doesn't skew fundamental
        seg = y[int(0.05*SR):int(0.55*SR)]
        sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=65536))
        fr = np.fft.rfftfreq(65536, 1/SR)
        mk = (fr >= 60) & (fr <= 1200)
        probe_f[Ktest] = float(fr[mk][np.argmax(sp[mk])])
    print("Csound barmodel probes (K -> f0):", probe_f)
    # Exact linear fit K(f0) = slope * f0
    k_per_hz = float(np.mean([K / f for K, f in probe_f.items()]))
    print(f"Exact k_per_hz = {k_per_hz:.6f} (f0/K = {1.0/k_per_hz:.4f})")

    score_lines = []
    for o, du, m, v in events:
        f0 = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        iK = f0 * k_per_hz
        amp = max(0.05, v / 127.0)
        t30 = max(0.45, min(1.8, 1.1 * (220.0 / f0) ** 0.45))
        pan = max(0.18, min(0.82, 0.25 + 0.50 * ((m - 40.0) / 28.0)))
        score_lines.append(f"i 1 {o:.6f} {max(du, t30*1.4):.4f} {iK:.6f} {t30:.4f} {amp:.4f} {pan:.4f}")
    score_lines.append(f"e {DUR:.4f}")

    bar_csd = td / "barmodel.csd"
    bar_raw = td / "barmodel_raw.wav"
    bar_csd.write_text(f"""<CsoundSynthesizer>
<CsOptions>
-W -f -o {bar_raw} -m0
</CsOptions>
<CsInstruments>
sr = {SR}
ksmps = 16
nchnls = 2
0dbfs = 1.0
instr 1
  iK   = p4
  iT30 = p5
  iamp = p6
  ipan = p7
  ; Stefan Bilbao's upstream Csound barmodel (free-free Euler-Bernoulli 1D FDTD bar)
  ; Wide soft yarn mallet footprint (iwid=0.28), strong HF wooden loss (ib=0.008)
  a1 barmodel 3, 3, iK, 0.008, 0, iT30, 0.48, iamp * 1500.0, 0.28
  a1 dcblock2 a1
  aenv linseg 1, p3 - 0.03, 1, 0.03, 0
  a1 = a1 * aenv
  outs a1 * cos(ipan * 1.5707963), a1 * sin(ipan * 1.5707963)
endin
</CsInstruments>
<CsScore>
{chr(10).join(score_lines)}
</CsScore>
</CsoundSynthesizer>
""")
    t0 = time.perf_counter()
    subprocess.run([CSOUND, str(bar_csd)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wall = time.perf_counter() - t0
    yb, _ = sf.read(str(bar_raw))
    n_tot = int(round(DUR * SR))
    if len(yb) < n_tot: yb = np.pad(yb, ((0, n_tot - len(yb)), (0, 0)))
    else: yb = yb[:n_tot]
    pk = float(np.max(np.abs(yb)))
    yb = np.clip(yb * ((10**(-1/20)) / max(pk, 1e-12)), -1, 1)
    sf.write(str(MDIR / "renders/acad_csound_bilbao_barmodel.wav"), yb, SR, subtype="PCM_16")
    print(f"Csound barmodel (calibrated) rendered {DUR}s in {wall:.3f}s (RTF={wall/DUR:.4f}), raw_pk={pk:.5f}")
    # Verify first note G2 = 98.0 Hz!
    seg = yb[int(0.38*SR):int(0.55*SR), :].mean(axis=1)
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=65536))
    fr = np.fft.rfftfreq(65536, 1/SR)
    mk = (fr >= 60) & (fr <= 400)
    print(f"Verify first note (expected G2 = 98.0 Hz): measured = {fr[mk][np.argmax(sp[mk])]:.2f} Hz")

    # 2) Perry Cook's upstream Csound `marimba` opcode with official STK marmstk1.raw table
    stk_wav = td / "marmstk1.wav"
    raw_i16 = np.frombuffer(STK_RAW.read_bytes(), dtype=">i2").astype(np.float64) / 32768.0
    sf.write(str(stk_wav), raw_i16, 44100, subtype="FLOAT")
    cook_lines = [f'f 1 0 0 1 "{stk_wav}" 0 0 1']
    for o, du, m, v in events:
        f0 = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        amp = max(0.05, v / 127.0)
        pan = max(0.18, min(0.82, 0.25 + 0.50 * ((m - 40.0) / 28.0)))
        cook_lines.append(f"i 1 {o:.6f} {max(du, 1.35):.4f} {f0:.4f} {amp:.4f} {pan:.4f}")
    cook_lines.append(f"e {DUR:.4f}")
    cook_csd = td / "cook_marimba.csd"
    cook_raw = td / "cook_marimba_raw.wav"
    cook_csd.write_text(f"""<CsoundSynthesizer>
<CsOptions>
-W -f -o {cook_raw} -m0
</CsOptions>
<CsInstruments>
sr = {SR}
ksmps = 16
nchnls = 2
0dbfs = 1.0
instr 1
  ifreq = p4
  iamp  = p5
  ipan  = p6
  a1 marimba iamp * 0.45, ifreq, 0.22 + 0.14 * iamp, 0.42, 1, 0, 0, 1, 0.08
  aenv linseg 1, p3 - 0.03, 1, 0.03, 0
  a1 = a1 * aenv
  outs a1 * cos(ipan * 1.5707963), a1 * sin(ipan * 1.5707963)
endin
</CsInstruments>
<CsScore>
{chr(10).join(cook_lines)}
</CsScore>
</CsoundSynthesizer>
""")
    t1 = time.perf_counter()
    subprocess.run([CSOUND, str(cook_csd)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wall_c = time.perf_counter() - t1
    yc, _ = sf.read(str(cook_raw))
    if len(yc) < n_tot: yc = np.pad(yc, ((0, n_tot - len(yc)), (0, 0)))
    else: yc = yc[:n_tot]
    pkc = float(np.max(np.abs(yc)))
    yc = np.clip(yc * ((10**(-1/20)) / max(pkc, 1e-12)), -1, 1)
    sf.write(str(MDIR / "renders/oss_csound_cook_marimba.wav"), yc, SR, subtype="PCM_16")
    print(f"Csound Perry Cook marimba rendered {DUR}s in {wall_c:.3f}s (RTF={wall_c/DUR:.4f}), raw_pk={pkc:.5f}")
