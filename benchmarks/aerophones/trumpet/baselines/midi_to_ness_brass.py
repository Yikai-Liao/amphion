#!/usr/bin/env python3
"""Academic SOTA Thin MIDI-to-NeSS Score Adapter: Bb Trumpet via upstream Edinburgh NeSS Brass FDTD.

Upstream repo: https://github.com/Edinburgh-Acoustics-and-Audio-Group/ness
Upstream commit SHA: 14c7b47e4cb32eda09bc75ad938cff90d5ff245b
Physics: Bilbao & Chick (2013) / Harrison et al. (2015-2018) 1D nonlinear Webster-Euler horn FDTD
with thermoviscous losses, radiation impedance, 3 physical piston valves (default/bypass branches),
and outward-striking lip reed model.

Generates standard NeSS .m instrument + score files and executes the unmodified
benchmarks/_upstream/bin/ness-framework binary.
"""
import argparse
import json
import pathlib
import re
import subprocess
import tempfile
import time
import mido
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

# Calibrated 3-valve Bb trumpet fingering & lip resonance table for upstream NESS trumpet bore
# (Leg=1400mm from examples/instrument_brass.m with physical Bb valve slides vbl=[176, 84, 275] mm;
#  valveopening: 1 = open/default branch, 0 = depressed/bypass branch).
TRUMPET_CAL = {
    57: ((1, 0, 1), 182.0),  # A3  (220.00 Hz) - V2
    58: ((1, 1, 1), 178.0),  # Bb3 (233.08 Hz) - Open
    59: ((0, 0, 0), 192.0),  # B3  (246.94 Hz) - V123
    60: ((0, 1, 0), 192.0),  # C4  (261.63 Hz) - V13
    61: ((1, 0, 0), 210.0),  # C#4 (277.18 Hz) - V23
    62: ((1, 1, 0), 217.3),  # D4  (293.66 Hz) - V3
    63: ((0, 1, 1), 248.9),  # Eb4 (311.13 Hz) - V1
    64: ((1, 0, 1), 263.7),  # E4  (329.63 Hz) - V2
    65: ((1, 1, 1), 279.4),  # F4  (349.23 Hz) - Open
    66: ((1, 0, 0), 318.2),  # F#4 (369.99 Hz) - V23
    67: ((1, 1, 0), 337.1),  # G4  (392.00 Hz) - V3
    68: ((0, 1, 1), 355.0),  # Ab4 (415.30 Hz) - V1
    69: ((1, 0, 1), 380.0),  # A4  (440.00 Hz) - V2
    70: ((1, 1, 1), 400.9),  # Bb4 (466.16 Hz) - Open
    71: ((1, 1, 0), 430.0),  # B4  (493.88 Hz) - V3
    72: ((0, 1, 1), 475.0),  # C5  (523.25 Hz) - V1
    73: ((1, 0, 1), 515.0),  # C#5 (554.37 Hz) - V2
    74: ((1, 1, 1), 560.0),  # D5  (587.33 Hz) - Open
    75: ((0, 1, 1), 609.8),  # Eb5 (622.25 Hz) - V1
}


def parse_midi_notes(midi_path: pathlib.Path):
    mid = mido.MidiFile(str(midi_path))
    active = {}
    notes = []
    t = 0.0
    for msg in mid:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (t, msg.velocity)
        elif msg.type in ("note_off", "note_on") and msg.note in active:
            on, vel = active.pop(msg.note)
            notes.append((on, max(on + 0.02, t), msg.note, vel))
    notes.sort(key=lambda x: x[0])
    return notes


def build_ness_files(notes, dur_s: float, inst_path: pathlib.Path, score_path: pathlib.Path):
    inst_txt = """% 3-valved Bb trumpet (upstream NeSS examples/instrument_brass.m bore, physical Bb valve slides)
custominstrument=1;
FS=44100;
temperature=20;
vpos=[600,630,660];
vdl=[20,20,20];
vbl=[176.0,84.0,275.0];
xmeg=10;x0eg=[80,200,545];Leg=1400;
rmeg=20;r0eg=[4,9,3;9,12,1;12,12,1];
rbeg=130;fbeg=6;
"""
    inst_path.write_text(inst_txt)

    lip_pts = []
    pres_pts = [(0.0, 0.0)]
    valve_pts = []

    def get_cal(m):
        if m in TRUMPET_CAL:
            return TRUMPET_CAL[m]
        f = 440.0 * (2.0 ** ((m - 69) / 12.0))
        return ((1, 1, 1), f * 0.85)

    first_v, first_fl = get_cal(notes[0][2])
    lip_pts.append((0.0, first_fl))
    valve_pts.append((0.0, *first_v))

    for i, (on, off, midi, vel) in enumerate(notes):
        (v1, v2, v3), fl = get_cal(midi)
        vn = vel / 127.0
        # Physical trumpet mouth pressure (2.4 - 5.2 kPa), scaling with velocity and register
        p_note = (2300.0 + 2100.0 * vn) * (1.0 + 0.018 * max(0, midi - 60))

        # Avoid overlapping timestamps with previous note release
        next_on = notes[i + 1][0] if i + 1 < len(notes) else dur_s
        eff_off = min(off, next_on - 0.012) if (next_on - off) < 0.015 else off
        eff_off = max(on + 0.025, eff_off)

        t_pre = max(pres_pts[-1][0] + 0.001, on - 0.008)
        t_on = max(t_pre + 0.001, on)
        t_atk = min(eff_off - 0.005, t_on + 0.004)
        t_rel = max(t_atk + 0.002, eff_off - 0.008)
        t_end = max(t_rel + 0.002, eff_off)

        # Move valves & lips smoothly (5 ms mechanical piston motion, avoids valve impulse spike)
        if t_pre > lip_pts[-1][0] + 0.006:
            lip_pts.append((t_pre - 0.005, lip_pts[-1][1]))
            lip_pts.append((t_pre, fl))
            valve_pts.append((t_pre - 0.005, *valve_pts[-1][1:]))
            valve_pts.append((t_pre, v1, v2, v3))
        elif t_pre > lip_pts[-1][0] + 1e-4:
            lip_pts.append((t_pre, fl))
            valve_pts.append((t_pre, v1, v2, v3))

        pres_pts.append((t_on - 0.001 if t_on - 0.001 > pres_pts[-1][0] else t_on, 0.0))
        pres_pts.append((t_atk, p_note))
        pres_pts.append((t_rel, p_note * 0.94))
        pres_pts.append((t_end, 0.0))

    lip_pts.append((dur_s, lip_pts[-1][1]))
    pres_pts.append((dur_s, 0.0))
    valve_pts.append((dur_s, *valve_pts[-1][1:]))

    # Enforce strictly increasing timestamps for NeSS BreakpointFunction
    def dedup(pts):
        out = []
        for p in pts:
            if out and p[0] <= out[-1][0] + 1e-5:
                p = (out[-1][0] + 1e-4,) + p[1:]
            out.append(p)
        return out

    lip_pts = dedup(lip_pts)
    pres_pts = dedup(pres_pts)
    valve_pts = dedup(valve_pts)

    lip_s = "; ".join(f"{t:.5f},{v:.2f}" for t, v in lip_pts)
    pres_s = "; ".join(f"{t:.5f},{v:.1f}" for t, v in pres_pts)
    valv_s = "; ".join(f"{t:.5f},{v1},{v2},{v3}" for t, v1, v2, v3 in valve_pts)

    score_txt = f"""maxout=0.95;
T={dur_s:.3f};
Sr=[0,1.46e-5];
mu=[0,5.37e-5];
sigma=[0,10];
H=[0,0.00029];
w=[0,0.01];
lip_frequency=[{lip_s}];
pressure=[{pres_s}];
vibamp=[0,0.006];
vibfreq=[0,5.2];
tremamp=[0,0];
tremfreq=[0,0];
noiseamp=[0,0.005];
valveopening=[{valv_s}];
valvevibfreq=[0,0,0,0];
valvevibamp=[0,0,0,0];
"""
    score_path.write_text(score_txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--midi", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--save-ness-dir", default=None)
    args = ap.parse_args()

    notes = parse_midi_notes(pathlib.Path(args.midi))
    work_dir = pathlib.Path(args.save_ness_dir) if args.save_ness_dir else pathlib.Path(tempfile.mkdtemp(prefix="ness_brass_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    inst_m = work_dir / "ness_instrument_trumpet.m"
    score_m = work_dir / "ness_score_trumpet.m"
    build_ness_files(notes, args.duration, inst_m, score_m)

    t0 = time.perf_counter()
    subprocess.run(
        ["/home/lyk/code/amphion/benchmarks/_upstream/bin/ness-framework",
         "-i", str(inst_m), "-s", str(score_m), "-o", "trumpet_out"],
        cwd=str(work_dir), check=True, capture_output=True, text=True
    )
    wall_s = time.perf_counter() - t0

    raw_44k = work_dir / "trumpet_out.wav"
    raw_48k = work_dir / "trumpet_48k.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(raw_44k), "-ar", "48000", "-t", f"{args.duration:.6f}", "-c:a", "pcm_s24le", str(raw_48k)],
        check=True
    )
    x, sr = sf.read(str(raw_48k))
    # Gentle 45 Hz HPF for DC/subsonic valve-thump removal (lowest trumpet pitch is A3=220 Hz)
    xf = sosfiltfilt(butter(2, 45.0, btype="highpass", fs=sr, output="sos"), x)
    tmp = work_dir / "trumpet_hpf.wav"
    sf.write(str(tmp), xf, sr, subtype="PCM_24")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(tmp), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, check=True)
    lufs = float(re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", r.stderr)[-1])
    tp = float(re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", r.stderr)[-1])
    gain = 10.0 ** (min(-18.0 - lufs, -1.0 - tp) / 20.0)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.clip(xf * gain, -0.999, 0.999), sr, subtype="PCM_24")
    print(json.dumps({"engine": "ness_brass_trumpet", "wall_s": round(wall_s, 4), "audio_s": args.duration, "rtf": round(wall_s / args.duration, 5)}))


if __name__ == "__main__":
    main()
