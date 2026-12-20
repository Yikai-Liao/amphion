#!/usr/bin/env python3
"""
Objective Concert Acoustic & 48 kHz Comb-Notched Physical Noise Forensics
(Real Yamaha C5 / Disklavier vs Legacy Pre-Tribology GPU vs Mainline Amphion CubeCL GPU vs Unsampled Piano)
plus EBU R128 -18.0 LUFS Normalization and 320k MP3 Packaging.
"""
from __future__ import annotations
import json
import math
import os
import pathlib
import re
import subprocess
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CRATE_DIR = REPO_ROOT / "crates" / "amphion-piano"
OUT_GPU = CRATE_DIR / "out_gpu"
CLOSEUPS_OUT = OUT_GPU / "closeups"
CLOSEUPS_REF = CRATE_DIR / "closeups_ref"
SMD = CRATE_DIR / "smd"
TMP_DIR = REPO_ROOT / ".tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TMP_DIR)

SDIR = pathlib.Path("/home/lyk/code/.amphion-specs/kontakt_lab/banks/SalamanderGrandPiano/Samples")
LEGACY_GPU_OUT = CRATE_DIR / "baseline_no_tribology"
SR = 48000

PIECES = [
    ("01", "01_chopin_op10_no4_torrent", "01_chopin_op10_no4_torrent_real_norm.wav", True),
    ("02", "02_chopin_op10_no3_tristesse", "02_chopin_op10_no3_tristesse_real_norm.wav", False),
    ("03", "03_ravel_jeux_deau", "03_ravel_jeux_deau_real_norm.wav", True),
    ("04", "04_rachmaninoff_op39_no1", "04_rachmaninoff_op39_no1_real_norm.wav", True),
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
    b_est = 0.00016
    hmask = np.zeros_like(fb, dtype=bool)
    for k in range(6, 30):
        fk = k * f0 * math.sqrt(1.0 + b_est * k * k)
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
    trim_w = TMP_DIR / (raw_w.stem + "_trim.wav")
    norm_w = TMP_DIR / (raw_w.stem + "_norm.wav")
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
    CLOSEUPS_OUT.mkdir(parents=True, exist_ok=True)
    for num, slug, _, _ in PIECES:
        raw_w = OUT_GPU / f"{slug}_raw.wav"
        out_mp3 = OUT_GPU / f"{num}_C_amphion_gpu.mp3"
        lufs_i, g_db = norm_to_mp3(raw_w, 65.00, 63.50, out_mp3)
        print(f"NORM_OK {slug}: raw_LUFS={lufs_i} gain={g_db:+.2f}dB -> {out_mp3.name}")

    show_raw = OUT_GPU / "00_concert_grand_showcase_raw.wav"
    if show_raw.exists():
        show_mp3 = OUT_GPU / "00_showcase_gpu.mp3"
        lufs_s, g_s = norm_to_mp3(show_raw, 14.00, 12.50, show_mp3)
        print(f"NORM_SHOWCASE_OK: raw_LUFS={lufs_s} gain={g_s:+.2f}dB -> {show_mp3.name}")

    if (OUT_GPU / "grid_m84_" + "v12.wav").exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT_GPU / "grid_m84_" + "v12.wav"), "-t", "1.5", "-ar", "48000", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS_OUT / "amphion_c6_wood.mp3")], check=True)
    if (OUT_GPU / "grid_m21_" + "v12.wav").exists():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT_GPU / "grid_m21_" + "v12.wav"), "-t", "1.8", "-ar", "48000", "-ac", "2", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS_OUT / "amphion_a0_scrape.mp3")], check=True)
    for p_src, p_dst, vol_db, dur in [
        ("probe_pure_noteoff_rail_c4.wav", "amphion_noteoff_c4.mp3", 12, "1.2"),
        ("probe_noteoff_release_c4.wav", "amphion_noteoff_full_c4.mp3", 4, "1.4"),
        ("probe_pedal_down_up.wav", "amphion_pedal_down.mp3", 14, "2.5"),
    ]:
        if (OUT_GPU / p_src).exists():
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT_GPU / p_src), "-t", dur, "-ar", "48000", "-ac", "2", "-af", f"volume={vol_db}dB", "-codec:a", "libmp3lame", "-b:a", "320k", str(CLOSEUPS_OUT / p_dst)], check=True)

    a0_r, a0_leg, a0_cur = decode_mono(SDIR / "A0" + "v" + "12.flac", 1.5), decode_mono(LEGACY_GPU_OUT / "grid_m21_" + "v12.wav", 1.5), decode_mono(OUT_GPU / "grid_m21_" + "v12.wav", 1.5)
    c3_r, c3_leg, c3_cur = decode_mono(SDIR / "C3" + "v" + "12.flac", 1.5), decode_mono(LEGACY_GPU_OUT / "grid_m48_" + "v12.wav", 1.5), decode_mono(OUT_GPU / "grid_m48_" + "v12.wav", 1.5)
    c4_r, c4_leg, c4_cur = decode_mono(SDIR / "C4" + "v" + "12.flac", 1.5), decode_mono(LEGACY_GPU_OUT / "grid_m60_" + "v12.wav", 1.5), decode_mono(OUT_GPU / "grid_m60_" + "v12.wav", 1.5)
    c6_r, c6_leg, c6_cur = decode_mono(SDIR / "C6" + "v" + "12.flac", 1.5), decode_mono(LEGACY_GPU_OUT / "grid_m84_" + "v12.wav", 1.5), decode_mono(OUT_GPU / "grid_m84_" + "v12.wav", 1.5)

    forensics = {
        "C6_wood_knock_80_650Hz_0_60ms_db": {
            "real": comb_notched_band_db(c6_r, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
            "legacy_gpu": comb_notched_band_db(c6_leg, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
            "amphion_gpu": comb_notched_band_db(c6_cur, 1046.502, 0.0018, 0.0, 0.060, 80.0, 650.0),
        },
        "C3_body_halo_650_2500Hz_80_480ms_db": {
            "real": comb_notched_band_db(c3_r, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
            "legacy_gpu": comb_notched_band_db(c3_leg, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
            "amphion_gpu": comb_notched_band_db(c3_cur, 130.8128, 0.00016, 0.080, 0.480, 650.0, 2500.0),
        },
        "A0_wound_scrape_precursor_2500_6000Hz_0_60ms_db": {
            "real": comb_notched_band_db(a0_r, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
            "legacy_gpu": comb_notched_band_db(a0_leg, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
            "amphion_gpu": comb_notched_band_db(a0_cur, 27.5, 0.00011, 0.0, 0.060, 2500.0, 6000.0),
        },
        "C4_steel_scrape_2500_6000Hz_0_60ms_db": {
            "real": comb_notched_band_db(c4_r, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
            "legacy_gpu": comb_notched_band_db(c4_leg, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
            "amphion_gpu": comb_notched_band_db(c4_cur, 261.6256, 0.00032, 0.0, 0.060, 2500.0, 6000.0),
        },
        "C4_duplex_sheen_6000_13500Hz_0_60ms_db": {
            "real": comb_notched_band_db(c4_r, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
            "legacy_gpu": comb_notched_band_db(c4_leg, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
            "amphion_gpu": comb_notched_band_db(c4_cur, 261.6256, 0.00032, 0.0, 0.060, 6000.0, 13500.0),
        },
    }

    c4_pk = float(np.max(np.abs(c4_cur))) + 1e-12
    if (OUT_GPU / "probe_pure_noteoff_rail_c4.wav").exists():
        rel_pcm = decode_mono(OUT_GPU / "probe_pure_noteoff_rail_c4.wav", 1.2)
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
            "legacy_gpu_rms_350ms_db": None,
            "amphion_gpu_rms_350ms_db": rel_rms_db,
            "amphion_gpu_peak_delay_ms": round(best_s * 1000.0 / SR, 2),
            "real_peak_delay_window_ms": [107.0, 191.1],
        }
    if (OUT_GPU / "probe_pedal_down_up.wav").exists():
        ped_pcm = decode_mono(OUT_GPU / "probe_pedal_down_up.wav", 2.5)
        pd_seg = ped_pcm[int(0.08 * SR):min(len(ped_pcm), int(0.43 * SR))]
        pu_seg = ped_pcm[int(1.88 * SR):min(len(ped_pcm), int(2.23 * SR))]
        forensics["Pedal_trapwork_rel_C4_peak"] = {
            "real_pedal_down_rms_db": -25.78,
            "legacy_gpu_pedal_down_rms_db": None,
            "amphion_gpu_pedal_down_rms_db": round(float(20.0 * math.log10((float(np.sqrt(np.mean(pd_seg ** 2))) + 1e-15) / c4_pk)), 2),
            "real_pedal_up_rms_db": -36.34,
            "amphion_gpu_pedal_up_rms_db": round(float(20.0 * math.log10((float(np.sqrt(np.mean(pu_seg ** 2))) + 1e-15) / c4_pk)), 2),
        }

    err_leg_all, err_cur_all = [], []
    err_leg_held, err_cur_held = [], []
    piece_summary = {}
    piece_band_err_cur = {}
    piece_band_err_leg = {}
    for num, slug, real_fn, is_held_out in PIECES:
        br = welch_bands(decode_mono(SMD / real_fn, 65.0))
        b_leg = welch_bands(decode_mono(LEGACY_GPU_OUT / f"{slug}_legacy_no_tribology.mp3", 65.0))
        b_cur = welch_bands(decode_mono(OUT_GPU / f"{num}_C_amphion_gpu.mp3", 65.0))
        e_leg, e_cur = b_leg - br, b_cur - br
        err_leg_all.append(e_leg); err_cur_all.append(e_cur)
        if is_held_out:
            err_leg_held.append(e_leg); err_cur_held.append(e_cur)
        piece_summary[slug] = {
            "held_out": is_held_out,
            "legacy_gpu_mae_db": round(float(np.mean(np.abs(e_leg))), 2),
            "amphion_gpu_mae_db": round(float(np.mean(np.abs(e_cur))), 2),
        }
        piece_band_err_cur[num] = [round(float(val), 2) for val in e_cur]
        piece_band_err_leg[num] = [round(float(val), 2) for val in e_leg]

    m_leg, m_cur = np.mean(err_leg_all, axis=0), np.mean(err_cur_all, axis=0)
    mh_leg, mh_cur = np.mean(err_leg_held, axis=0), np.mean(err_cur_held, axis=0)
    bands_dict = {}
    for idx, (lo, hi) in enumerate(BANDS):
        bands_dict[f"{lo}-{hi}Hz"] = {
            "legacy_gpu_err_db": round(float(m_leg[idx]), 2),
            "amphion_gpu_err_db": round(float(m_cur[idx]), 2),
        }

    report = {
        "c3_glassiness": {
            "real_yamaha_c5": c3_glass_metrics(c3_r),
            "legacy_gpu_no_tribology": c3_glass_metrics(c3_leg),
            "amphion_gpu": c3_glass_metrics(c3_cur),
        },
        "c3_equal_loudness_15ms_env_db": {
            "real": envelope_equal_loudness_15ms(c3_r),
            "legacy_gpu": envelope_equal_loudness_15ms(c3_leg),
            "amphion_gpu": envelope_equal_loudness_15ms(c3_cur),
        },
        "comb_notched_48khz_forensics": forensics,
        "smd_4piece_pieces": piece_summary,
        "smd_amphion_gpu_per_piece_10band_err_db": piece_band_err_cur,
        "smd_legacy_gpu_per_piece_10band_err_db": piece_band_err_leg,
        "smd_amphion_gpu_mean_10band_err_db": [round(float(val), 2) for val in m_cur],
        "smd_legacy_gpu_mean_10band_err_db": [round(float(val), 2) for val in m_leg],
        "smd_10band_mean_err_db": bands_dict,
        "smd_4piece_overall_10band_mae_db": {
            "legacy_gpu_no_tribology": round(float(np.mean(np.abs(m_leg))), 2),
            "amphion_gpu": round(float(np.mean(np.abs(m_cur))), 2),
            "unsampled_piano": 5.64,
        },
        "smd_3piece_heldout_10band_mae_db": {
            "legacy_gpu_no_tribology": round(float(np.mean(np.abs(mh_leg))), 2),
            "amphion_gpu": round(float(np.mean(np.abs(mh_cur))), 2),
        },
    }
    out_rep = TMP_DIR / "eval_amphion_acoustics_report.json"
    out_rep.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
