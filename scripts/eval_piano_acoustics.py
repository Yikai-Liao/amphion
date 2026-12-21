#!/usr/bin/env python3
"""
5-Way Objective Concert Acoustic & 48 kHz Comb-Notched Physical Noise Forensics
(Real Yamaha C5 / Disklavier vs Amphion v5 vs Amphion v6 vs Amphion v7 vs Amphion v8 Tribology-CubeCL-GPU)
plus EBU R128 -18.0 LUFS Normalization and 320k MP3 Packaging.
Strictly read-only against mit_zero_bypass_lab, SalamanderGrandPiano, and gpu_cubecl_lab_v7.
"""
from __future__ import annotations
import json
import math
import os
import pathlib
import re
import subprocess
import numpy as np

LAB_RO = pathlib.Path("/home/lyk/code/.amphion-specs/mit_zero_bypass_lab")
SDIR = pathlib.Path("/home/lyk/code/.amphion-specs/kontakt_lab/banks/SalamanderGrandPiano/Samples")
SMD = LAB_RO / "smd"
OUT5 = LAB_RO / "out_v5"
OUT6 = LAB_RO / "out_v6"
V7_ROOT = pathlib.Path("/home/lyk/code/.amphion-specs/gpu_cubecl_lab_v7")
OUT7 = V7_ROOT / "out_v7_gpu"

V8_ROOT = pathlib.Path("/home/lyk/code/.amphion-specs/gpu_cubecl_lab_v8")
OUT8 = V8_ROOT / "out_v8_gpu"
CLOSEUPS = V8_ROOT / "closeups_ref"
os.environ["TMPDIR"] = str(V8_ROOT / "tmp")
SR = 48000

PIECES = [
    ("01_chopin_op10_no4_torrent", "01_chopin_op10_no4_torrent_real_norm.wav", True),
    ("02_chopin_op10_no3_tristesse", "02_chopin_op10_no3_tristesse_real_norm.wav", False),
    ("03_ravel_jeux_deau", "03_ravel_jeux_deau_real_norm.wav", True),
    ("04_rachmaninoff_op39_no1", "04_rachmaninoff_op39_no1_real_norm.wav", True),
]

BANDS = [
    (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 1600),
    (1600, 2500), (2500, 4000), (4000, 6000), (6000, 9000), (9000, 13000),
]

def decode_mono(path: pathlib.Path, dur: float = 65.0) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-t", str(dur), "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"
    ])
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)

def align_peak(x: np.ndarray) -> np.ndarray:
    pk = float(np.max(np.abs(x))) + 1e-12
    i0 = int(np.argmax(np.abs(x) > 0.035 * pk))
    return x[i0:] / pk

def envelope_equal_loudness_15ms(x_raw: np.ndarray) -> list[float]:
    xn = align_peak(x_raw)
    seg200 = xn[:min(len(xn), int(0.200 * SR))]
    rms200 = float(np.sqrt(np.mean(seg200 ** 2) + 1e-24))
    xn = xn / (rms200 / (10.0 ** (-10.0 / 20.0)) + 1e-15)
    win = int(0.015 * SR)
    pts_ms = [0, 10, 20, 30, 40, 60, 100, 150, 250, 500, 700, 900]
    out = []
    for ms in pts_ms:
        i0 = int((ms / 1000.0) * SR)
        seg = xn[i0:min(len(xn), i0 + win)]
        r = float(np.sqrt(np.mean(seg ** 2) + 1e-24)) if len(seg) > 0 else 1e-12
        out.append(round(float(20.0 * math.log10(r + 1e-15)), 2))
    return out

def comb_notched_band_db(x_raw: np.ndarray, f0: float, inharm_b: float, t0_s: float, t1_s: float, f_lo: float, f_hi: float) -> float:
    xn = align_peak(x_raw)
    s0 = int(t0_s * SR)
    s1 = min(len(xn), int(t1_s * SR))
    seg = xn[s0:s1]
    if len(seg) < 64:
        return -120.0
    w = np.hanning(len(seg))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / SR)
    psd = (np.abs(np.fft.rfft(seg * w)) ** 2) / (np.sum(w ** 2) * len(seg) + 1e-30)
    mask = (freqs >= f_lo) & (freqs < f_hi)
    fb = freqs[mask]
    pb = psd[mask]
    if len(fb) == 0:
        return -120.0
    notch_hz = max(24.0, 0.22 * f0) if (t1_s - t0_s) <= 0.08 else max(16.0, 0.14 * f0)
    hmask = np.zeros_like(fb, dtype=bool)
    max_k = int(f_hi / max(f0 * 0.8, 10.0)) + 4
    for k in range(1, max_k + 1):
        fk = k * f0 * math.sqrt(1.0 + inharm_b * k * k)
        if f_lo - notch_hz <= fk <= f_hi + notch_hz:
            hmask |= (np.abs(fb - fk) <= notch_hz)
    nonharm = pb[~hmask] if np.any(~hmask) else pb
    return round(float(10.0 * math.log10(float(np.sum(nonharm)) + 1e-30)), 2)

def c3_glass_metrics(x_raw: np.ndarray, f0: float = 130.8128) -> dict:
    xn = align_peak(x_raw)
    seg_a = xn[int(0.015 * SR):min(len(xn), int(0.095 * SR))]
    wa = np.hanning(len(seg_a))
    fa = np.fft.rfftfreq(len(seg_a), 1.0 / SR)
    pa = (np.abs(np.fft.rfft(seg_a * wa)) ** 2) / (np.sum(wa ** 2) * len(seg_a) + 1e-30)

    def b_db(f, p, lo, hi):
        m = (f >= lo) & (f < hi)
        return float(10.0 * math.log10(float(np.sum(p[m])) + 1e-30))

    att_25_4 = b_db(fa, pa, 2500.0, 4000.0)
    att_4_7 = b_db(fa, pa, 4000.0, 7000.0)

    seg_s = xn[int(0.100 * SR):min(len(xn), int(0.500 * SR))]
    ws = np.hanning(len(seg_s))
    fs_arr = np.fft.rfftfreq(len(seg_s), 1.0 / SR)
    ps = (np.abs(np.fft.rfft(seg_s * ws)) ** 2) / (np.sum(ws ** 2) * len(seg_s) + 1e-30)
    bm = (fs_arr >= 1000.0) & (fs_arr <= 3500.0)
    fb, pb = fs_arr[bm], ps[bm]
    B_est = 0.00016
    hmask = np.zeros_like(fb, dtype=bool)
    for k in range(6, 30):
        fk = k * f0 * math.sqrt(1.0 + B_est * k * k)
        if 980.0 <= fk <= 3550.0:
            hmask |= (np.abs(fb - fk) <= 18.0)
    peak_n = float(np.max(pb[hmask])) if np.any(hmask) else float(np.max(pb))
    floor_n = float(np.median(pb[~hmask])) if np.any(~hmask) else float(np.median(pb))
    needle_db = float(10.0 * math.log10((peak_n + 1e-30) / (floor_n + 1e-30)))

    seg_t = xn[:min(len(xn), int(0.035 * SR))]
    wt = np.hanning(len(seg_t))
    ft = np.fft.rfftfreq(len(seg_t), 1.0 / SR)
    pt = (np.abs(np.fft.rfft(seg_t * wt)) ** 2) / (np.sum(wt ** 2) * len(seg_t) + 1e-30)
    tm = (ft >= 80.0) & (ft <= 2500.0)
    ft_b, pt_b = ft[tm], pt[tm]
    th_h = np.zeros_like(ft_b, dtype=bool)
    for k in range(1, 20):
        th_h |= (np.abs(ft_b - k * f0) <= 28.0)
    thud_ratio = float(10.0 * math.log10((float(np.sum(pt_b[~th_h])) + 1e-30) / (float(np.sum(pt_b[th_h])) + 1e-30)))

    return {
        "attack_2500_4000_db": round(att_25_4, 2),
        "attack_4000_7000_db": round(att_4_7, 2),
        "attack_tilt_4_7_minus_2_5_4_db": round(att_4_7 - att_25_4, 2),
        "sustain_1_3_5k_needle_to_floor_db": round(needle_db, 2),
        "onset_0_35ms_thud_to_harm_db": round(thud_ratio, 2),
    }

def welch_bands(x: np.ndarray) -> np.ndarray:
    win, hop = 8192, 4096
    w = np.hanning(win)
    acc = np.zeros(win // 2 + 1)
    cnt = 0
    for i in range(0, len(x) - win, hop):
        seg = x[i:i + win]
        if float(np.sqrt(np.mean(seg ** 2))) < 1e-4:
            continue
        acc += np.abs(np.fft.rfft(seg * w)) ** 2
        cnt += 1
    acc /= max(cnt, 1)
    f = np.fft.rfftfreq(win, 1.0 / SR)
    out = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        out.append(float(10.0 * math.log10(float(np.mean(acc[m])) + 1e-25)))
    return np.array(out, dtype=np.float64)

def norm_to_mp3(raw_w: pathlib.Path, dur_s: float, fade_st: float, out_mp3: pathlib.Path) -> tuple[str, float]:
    trim_w = raw_w.with_name(raw_w.stem + "_trim.wav")
    norm_w = raw_w.with_name(raw_w.stem + "_norm.wav")
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_w), "-t", f"{dur_s:.2f}",
        "-af", f"afade=t=out:st={fade_st:.2f}:d=1.5", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(trim_w)
    ], check=True)
    eb = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(trim_w), "-af", "ebur128=peak=true", "-f", "null", "-"
    ], capture_output=True, text=True, check=True)
    m_i = re.findall(r"I:\s*(-?\d+\.\d+)\s*LUFS", eb.stderr)
    m_tp = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", eb.stderr)
    gain_db = min(-18.0 - float(m_i[-1]), -1.0 - float(m_tp[-1]))
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(trim_w),
        "-af", f"volume={gain_db:.4f}dB", "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(norm_w)
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(norm_w),
        "-ar", "48000", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "320k", str(out_mp3)
    ], check=True)
    trim_w.unlink(missing_ok=True)
    norm_w.unlink(missing_ok=True)
    return m_i[-1], gain_db

def main():
    CLOSEUPS.mkdir(parents=True, exist_ok=True)
    for slug, _, _ in PIECES:
        raw_w = OUT8 / f"{slug}_raw.wav"
        out_mp3 = OUT8 / f"{slug}_C_amphion_v8_tribology_cubecl_gpu.mp3"
        lufs_i, g_db = norm_to_mp3(raw_w, 65.00, 63.50, out_mp3)
        print(f"NORM_V8_OK {slug}: raw_LUFS={lufs_i} gain={g_db:+.2f}dB -> {out_mp3.name}")

    show_raw = OUT8 / "00_concert_grand_showcase_raw.wav"
    if show_raw.exists():
        show_mp3 = OUT8 / "00_concert_grand_showcase_v8_cubecl_gpu.mp3"
        lufs_s, g_s = norm_to_mp3(show_raw, 14.00, 12.50, show_mp3)
        print(f"NORM_SHOWCASE_V8_OK: raw_LUFS={lufs_s} gain={g_s:+.2f}dB -> {show_mp3.name}")

    # Close-up MP3 exports for web AB audition
    if (OUT8 / "grid_m84_v12.wav").exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT8 / "grid_m84_v12.wav"), "-t", "1.5", "-ar", "48000", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS / "v8_c6_wood.mp3")], check=True)
    if (OUT8 / "grid_m21_v12.wav").exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT8 / "grid_m21_v12.wav"), "-t", "1.8", "-ar", "48000", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS / "v8_a0_scrape.mp3")], check=True)
    for p_src, p_dst, vol_db, dur in [
        ("probe_pure_noteoff_rail_c4.wav", "v8_noteoff_c4.mp3", 12, "1.2"),
        ("probe_noteoff_release_c4.wav", "v8_noteoff_full_c4.mp3", 4, "1.4"),
        ("probe_pedal_down_up.wav", "v8_pedal_down.mp3", 14, "2.5"),
    ]:
        if (OUT8 / p_src).exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT8 / p_src), "-t", dur, "-ar", "48000", "-ac", "2", "-af", f"volume={vol_db}dB", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS / p_dst)], check=True)

    # Comb-notched 48 kHz forensics comparison: Real vs v7 vs v8
    a0_r, a0_7, a0_8 = decode_mono(SDIR / "A0v12.flac", 1.5), decode_mono(OUT7 / "grid_m21_v12.wav", 1.5), decode_mono(OUT8 / "grid_m21_v12.wav", 1.5)
    c3_r, c3_7, c3_8 = decode_mono(SDIR / "C3v12.flac", 1.5), decode_mono(OUT7 / "grid_m48_v12.wav", 1.5), decode_mono(OUT8 / "grid_m48_v12.wav", 1.5)
    c4_r, c4_7, c4_8 = decode_mono(SDIR / "C4v12.flac", 1.5), decode_mono(OUT7 / "grid_m60_v12.wav", 1.5), decode_mono(OUT8 / "grid_m60_v12.wav", 1.5)
    c6_r, c6_7, c6_8 = decode_mono(SDIR / "C6v12.flac", 1.5), decode_mono(OUT7 / "grid_m84_v12.wav", 1.5), decode_mono(OUT8 / "grid_m84_v12.wav", 1.5)

    forensics = {
        "C6_wood_knock_80_650Hz_0_60ms_db": {
            "real": comb_notched_band_db(c6_r, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
            "v7": comb_notched_band_db(c6_7, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
            "v8": comb_notched_band_db(c6_8, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
        },
        "C3_body_halo_650_2500Hz_80_480ms_db": {
            "real": comb_notched_band_db(c3_r, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
            "v7": comb_notched_band_db(c3_7, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
            "v8": comb_notched_band_db(c3_8, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
        },
        "A0_wound_scrape_precursor_2500_6000Hz_0_60ms_db": {
            "real": comb_notched_band_db(a0_r, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
            "v7": comb_notched_band_db(a0_7, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
            "v8": comb_notched_band_db(a0_8, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
        },
        "C4_steel_scrape_2500_6000Hz_0_60ms_db": {
            "real": comb_notched_band_db(c4_r, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
            "v7": comb_notched_band_db(c4_7, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
            "v8": comb_notched_band_db(c4_8, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
        },
        "C4_duplex_sheen_6000_13500Hz_0_60ms_db": {
            "real": comb_notched_band_db(c4_r, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
            "v7": comb_notched_band_db(c4_7, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
            "v8": comb_notched_band_db(c4_8, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
        },
    }

    c4_pk = float(np.max(np.abs(c4_8))) + 1e-12
    if (OUT8 / "probe_pure_noteoff_rail_c4.wav").exists():
        rel_pcm = decode_mono(OUT8 / "probe_pure_noteoff_rail_c4.wav", 1.2)
        rel_rms_db = round(float(20.0 * math.log10((float(np.sqrt(np.mean(rel_pcm[:int(0.35 * SR)] ** 2))) + 1e-15) / c4_pk)), 2)
        win_5ms = 240
        hop_25 = 120
        best_s, best_e = 0, -1.0
        for s in range(0, min(len(rel_pcm) - win_5ms, int(0.35 * SR)), hop_25):
            e = float(np.mean(rel_pcm[s:s + win_5ms] ** 2))
            if e > best_e:
                best_e, best_s = e, s
        forensics["NoteOff_pure_rail_rel_C4_peak"] = {
            "real_mean_rms_350ms_db": -14.27,
            "v7_rms_350ms_db": None,
            "v8_rms_350ms_db": rel_rms_db,
            "v8_peak_delay_ms": round(best_s * 1000.0 / SR, 2),
            "real_peak_delay_window_ms": [107.0, 191.1],
        }
    if (OUT8 / "probe_pedal_down_up.wav").exists():
        ped_pcm = decode_mono(OUT8 / "probe_pedal_down_up.wav", 2.5)
        pd_seg = ped_pcm[int(0.08 * SR):min(len(ped_pcm), int(0.43 * SR))]
        pu_seg = ped_pcm[int(1.88 * SR):min(len(ped_pcm), int(2.23 * SR))]
        forensics["Pedal_trapwork_rel_C4_peak"] = {
            "real_pedal_down_rms_db": -25.78,
            "v7_pedal_down_rms_db": None,
            "v8_pedal_down_rms_db": round(float(20.0 * math.log10((float(np.sqrt(np.mean(pd_seg ** 2))) + 1e-15) / c4_pk)), 2),
            "real_pedal_up_rms_db": -36.34,
            "v8_pedal_up_rms_db": round(float(20.0 * math.log10((float(np.sqrt(np.mean(pu_seg ** 2))) + 1e-15) / c4_pk)), 2),
        }

    err6_all, err7_all, err8_all = [], [], []
    err6_held, err7_held, err8_held = [], [], []
    piece_summary = {}
    piece_band_err_v8 = {}
    for slug, real_fn, is_held_out in PIECES:
        br = welch_bands(decode_mono(SMD / real_fn, 65.0))
        b6 = welch_bands(decode_mono(OUT6 / f"{slug}_B_amphion_mit_model.mp3", 65.0))
        b7 = welch_bands(decode_mono(OUT7 / f"{slug}_C_amphion_v7_cubecl_bptt_gpu.mp3", 65.0))
        b8 = welch_bands(decode_mono(OUT8 / f"{slug}_C_amphion_v8_tribology_cubecl_gpu.mp3", 65.0))
        e6, e7, e8 = b6 - br, b7 - br, b8 - br
        err6_all.append(e6); err7_all.append(e7); err8_all.append(e8)
        if is_held_out:
            err6_held.append(e6); err7_held.append(e7); err8_held.append(e8)
        piece_summary[slug] = {
            "held_out": is_held_out,
            "v6_mae_db": round(float(np.mean(np.abs(e6))), 2),
            "v7_cubecl_gpu_mae_db": round(float(np.mean(np.abs(e7))), 2),
            "v8_tribology_gpu_mae_db": round(float(np.mean(np.abs(e8))), 2),
        }
        piece_band_err_v8[slug] = [round(float(val), 2) for val in e8]

    m6, m7, m8 = np.mean(err6_all, axis=0), np.mean(err7_all, axis=0), np.mean(err8_all, axis=0)
    mh6, mh7, mh8 = np.mean(err6_held, axis=0), np.mean(err7_held, axis=0), np.mean(err8_held, axis=0)
    bands_dict = {}
    for idx, (lo, hi) in enumerate(BANDS):
        bands_dict[f"{lo}-{hi}Hz"] = {
            "v6_err_db": round(float(m6[idx]), 2),
            "v7_err_db": round(float(m7[idx]), 2),
            "v8_err_db": round(float(m8[idx]), 2),
        }

    report = {
        "c3_glassiness": {
            "real_yamaha_c5": c3_glass_metrics(c3_r),
            "amphion_v7_cubecl_gpu": c3_glass_metrics(c3_7),
            "amphion_v8_tribology_gpu": c3_glass_metrics(c3_8),
        },
        "c3_equal_loudness_15ms_env_db": {
            "real": envelope_equal_loudness_15ms(c3_r),
            "v7": envelope_equal_loudness_15ms(c3_7),
            "v8": envelope_equal_loudness_15ms(c3_8),
        },
        "comb_notched_48khz_forensics": forensics,
        "smd_4piece_pieces": piece_summary,
        "smd_v8_per_piece_10band_err_db": piece_band_err_v8,
        "smd_v8_mean_10band_err_db": [round(float(val), 2) for val in m8],
        "smd_10band_mean_err_db": bands_dict,
        "smd_4piece_overall_10band_mae_db": {
            "v6": round(float(np.mean(np.abs(m6))), 2),
            "v7_cubecl_gpu": round(float(np.mean(np.abs(m7))), 2),
            "v8_tribology_gpu": round(float(np.mean(np.abs(m8))), 2),
            "unsampled_piano_v0_2_1": 5.64,
        },
        "smd_3piece_heldout_10band_mae_db": {
            "v6": round(float(np.mean(np.abs(mh6))), 2),
            "v7_cubecl_gpu": round(float(np.mean(np.abs(mh7))), 2),
            "v8_tribology_gpu": round(float(np.mean(np.abs(mh8))), 2),
        },
    }
    out_rep = V8_ROOT / "eval_v8_cubecl_smd_and_noise_report.json"
    out_rep.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
