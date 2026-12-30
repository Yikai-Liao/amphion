#!/usr/bin/env python3
"""
Amphion Canonical Objective Acoustic Evaluator.

Shared evaluation yardstick across all instrument families (Keyboard, Chordophones,
Aerophones, Membranophones, Idiophones). Implements the metric suite specified in
README.md, scripts/eval_piano_acoustics.py, and historical amphion-cli/src/timbre.rs,
reporting both raw and loudness-matched spectral distances so level offsets and pure
timbral/spectral-shape fidelity are transparently separated.

CLI:
  benchmarks/.venv/bin/python benchmarks/eval_acoustics.py \
      --candidate <wav> --reference <master.wav> \
      [--midi <score.mid>] [--mode pitched|percussive] [--out <metrics.json>]

Self-test:
  benchmarks/.venv/bin/python benchmarks/eval_acoustics.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import librosa
import mido
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal, stats

POWER_FLOOR = 1e-12  # -120 dBFS
ONSET_POWER_FLOOR = 1e-9  # -90 dBFS
ACTIVE_FRAME_FLOOR = 1e-7  # -70 dBFS
FRAME_HOP_SECONDS = 0.05

OCTAVE_10_BANDS = [
    (60.0, 120.0),
    (120.0, 250.0),
    (250.0, 500.0),
    (500.0, 1000.0),
    (1000.0, 1600.0),
    (1600.0, 2500.0),
    (2500.0, 4000.0),
    (4000.0, 6000.0),
    (6000.0, 9000.0),
    (9000.0, 13000.0),
]


@dataclass
class AudioData:
    stereo: np.ndarray  # shape (N, 2), float64
    mono: np.ndarray  # shape (N,), float64
    sr: int
    channels_original: int


@dataclass
class ScoreNote:
    seconds: float
    end: float
    note: int
    velocity: int
    channel: int


def load_audio(path: pathlib.Path) -> AudioData:
    """Load audio file as float64 stereo + mono, falling back to ffmpeg if needed."""
    try:
        data, sr = sf.read(str(path), always_2d=True, dtype="float64")
    except Exception:
        # Fallback for formats soundfile cannot decode (e.g. certain MP3/M4A)
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate,channels",
                "-of",
                "csv=p=0",
                str(path),
            ],
            text=True,
        ).strip()
        parts = probe.split(",")
        sr = int(parts[0])
        ch = int(parts[1])
        raw = subprocess.check_output(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-f",
                "f64le",
                "-acodec",
                "pcm_f64le",
                "-",
            ]
        )
        data = np.frombuffer(raw, dtype=np.float64).reshape(-1, ch)

    if sr <= 0:
        raise ValueError(f"Invalid sample rate {sr} in {path}")
    if data.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite PCM samples found in {path}")

    orig_ch = data.shape[1]
    if orig_ch == 1:
        mono = data[:, 0].copy()
        stereo = np.repeat(data, 2, axis=1)
    else:
        stereo = data[:, :2].copy()
        mono = np.mean(data, axis=1)
    return AudioData(stereo=stereo, mono=mono, sr=int(sr), channels_original=orig_ch)


def resample_audio(audio: AudioData, target_sr: int) -> AudioData:
    """Anti-aliased polyphase resampling to target_sr."""
    if audio.sr == target_sr:
        return audio
    frac = Fraction(target_sr, audio.sr).limit_denominator(1000)
    up, down = frac.numerator, frac.denominator
    # Kaiser beta=14.77 provides >100 dB stopband attenuation
    l_res = signal.resample_poly(audio.stereo[:, 0], up, down, window=("kaiser", 14.77))
    r_res = signal.resample_poly(audio.stereo[:, 1], up, down, window=("kaiser", 14.77))
    stereo = np.stack([l_res, r_res], axis=1)
    mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    return AudioData(
        stereo=stereo,
        mono=mono,
        sr=target_sr,
        channels_original=audio.channels_original,
    )


def measure_levels(audio: AudioData) -> dict[str, Any]:
    """Measure BS.1770-4 integrated LUFS, 4x true peak dBTP, RMS dBFS, DC mean."""
    stereo = audio.stereo
    n = stereo.shape[0]
    dur = n / audio.sr
    lufs: float | None = None
    try:
        if dur >= 0.41:
            meter = pyln.Meter(audio.sr)
            val = float(meter.integrated_loudness(stereo))
            if math.isfinite(val):
                lufs = val
        elif dur >= 0.11:
            meter = pyln.Meter(audio.sr, block_size=0.1)
            val = float(meter.integrated_loudness(stereo))
            if math.isfinite(val):
                lufs = val
    except Exception:
        lufs = None

    # 4x oversampled true peak
    tp_l = float(np.max(np.abs(signal.resample_poly(stereo[:, 0], 4, 1))))
    tp_r = float(np.max(np.abs(signal.resample_poly(stereo[:, 1], 4, 1))))
    tp = max(tp_l, tp_r)
    sample_peak = float(np.max(np.abs(stereo)))
    rms_mono = float(np.sqrt(np.mean(audio.mono**2)))

    # Active-frame RMS (frames > 1e-4)
    hop = min(4096, max(1, n))
    if n >= 4096:
        frames = np.lib.stride_tricks.sliding_window_view(audio.mono, 4096)[::2048]
        frm_rms = np.sqrt(np.mean(frames**2, axis=1))
        active = frm_rms[frm_rms > 1e-4]
        active_rms = float(np.sqrt(np.mean(active**2))) if active.size > 0 else rms_mono
    else:
        active_rms = rms_mono

    return {
        "duration_s": round(dur, 4),
        "sample_rate_hz": audio.sr,
        "channels": audio.channels_original,
        "frames": n,
        "integrated_lufs": round(lufs, 3) if lufs is not None else None,
        "rms_dbfs": round(20.0 * math.log10(max(rms_mono, 1e-15)), 3),
        "active_rms_dbfs": round(20.0 * math.log10(max(active_rms, 1e-15)), 3),
        "sample_peak_dbfs": round(20.0 * math.log10(max(sample_peak, 1e-15)), 3),
        "true_peak_dbtp": round(20.0 * math.log10(max(tp, 1e-15)), 3),
        "dc_mean": [round(float(np.mean(stereo[:, 0])), 8), round(float(np.mean(stereo[:, 1])), 8)],
    }


def compute_loudness_match_gain(
    cand: AudioData,
    ref: AudioData,
    cand_levels: dict[str, Any],
    ref_levels: dict[str, Any],
) -> tuple[float, str]:
    """Return (gain_db, method) to match candidate loudness to reference."""
    cand_rms = float(np.sqrt(np.mean(cand.mono**2)))
    ref_rms = float(np.sqrt(np.mean(ref.mono**2)))
    if cand_rms < 1e-10 or ref_rms < 1e-10:
        return 0.0, "silent_skip"

    c_lufs = cand_levels["integrated_lufs"]
    r_lufs = ref_levels["integrated_lufs"]
    if c_lufs is not None and r_lufs is not None and c_lufs > -70.0 and r_lufs > -70.0:
        return float(r_lufs - c_lufs), "bs1770_lufs"

    c_act = cand_levels["active_rms_dbfs"]
    r_act = ref_levels["active_rms_dbfs"]
    return float(r_act - c_act), "active_rms"


def centered_stft_power(samples: np.ndarray, size: int, hop: int, total_len: int) -> np.ndarray:
    """
    Centered periodic Hann-windowed one-sided power spectrum normalized to
    mean-square units, matching historical amphion-cli/src/timbre.rs.
    Centers: 0, hop, 2*hop, ... < max(total_len, 1).
    Returns array of shape (n_frames, size // 2 + 1).
    """
    n_centers = max(1, (max(total_len, 1) + hop - 1) // hop)
    half = size // 2
    max_end = (n_centers - 1) * hop - half + size
    pad_right = max(0, max_end - len(samples))
    padded = np.pad(samples, (half, pad_right), mode="constant")

    win = signal.windows.hann(size, sym=False)
    win_energy = float(np.sum(win**2))

    # Extract strided frames aligned to center * hop
    starts = np.arange(n_centers) * hop
    idx = starts[:, None] + np.arange(size)[None, :]
    frames = padded[idx] * win[None, :]

    spec = np.fft.rfft(frames, axis=1)
    power = (spec.real**2 + spec.imag**2) / (size * win_energy)
    if size > 1:
        power[:, 1:-1] *= 2.0
    return power


def single_frame_power(samples: np.ndarray, center: int, size: int) -> np.ndarray:
    """Single centered periodic Hann-windowed one-sided power spectrum."""
    half = size // 2
    start = center - half
    end = start + size
    buf = np.zeros(size, dtype=np.float64)
    src_s = max(0, start)
    src_e = min(len(samples), end)
    if src_e > src_s:
        buf[src_s - start : src_e - start] = samples[src_s:src_e]
    win = signal.windows.hann(size, sym=False)
    win_energy = float(np.sum(win**2))
    spec = np.fft.rfft(buf * win)
    power = (spec.real**2 + spec.imag**2) / (size * win_energy)
    if size > 1:
        power[1:-1] *= 2.0
    return power


def erb_band_masks(n_bins: int, sr: int, n_bands: int = 24) -> list[np.ndarray]:
    """24 ERB-spaced band boolean masks from 50 Hz to min(16 kHz, sr/2)."""
    freqs = np.fft.rfftfreq((n_bins - 1) * 2, 1.0 / sr)
    erb = lambda hz: math.log(1.0 + 0.00437 * hz)
    low = erb(50.0)
    high = erb(min(16000.0, sr * 0.5))
    masks = []
    for b in range(n_bands):
        f0 = (math.exp(low + (high - low) * b / n_bands) - 1.0) / 0.00437
        f1 = (math.exp(low + (high - low) * (b + 1) / n_bands) - 1.0) / 0.00437
        masks.append((freqs >= f0) & (freqs <= f1))
    return masks


def compute_reference_distances(
    cand: np.ndarray,
    ref: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """Multi-resolution STFT (512/1024/4096) + 24-band ERB MAE + 10-band octave Welch MAE."""
    total_len = max(len(cand), len(ref))
    scales = []
    erb_all_mae = 0.0
    erb_active_mae = 0.0
    erb_per_band_err: list[float] = []

    for size in (512, 1024, 4096):
        hop = size // 4
        p_c = centered_stft_power(cand, size, hop, total_len)
        p_r = centered_stft_power(ref, size, hop, total_len)

        mag_c = np.sqrt(p_c)
        mag_r = np.sqrt(p_r)
        diff_sq = float(np.sum((mag_c - mag_r) ** 2))
        ref_sq = float(np.sum(p_r))
        sc = math.sqrt(diff_sq / max(ref_sq, POWER_FLOOR))

        log_c = 10.0 * np.log10(np.maximum(p_c, POWER_FLOOR))
        log_r = 10.0 * np.log10(np.maximum(p_r, POWER_FLOOR))
        log_mae = float(np.mean(np.abs(log_c - log_r)))

        scales.append(
            {
                "window_samples": size,
                "hop_samples": hop,
                "log_magnitude_mae_db": round(log_mae, 4),
                "spectral_convergence": round(sc, 6),
            }
        )

        if size == 4096:
            masks = erb_band_masks(p_c.shape[1], sr, 24)
            erb_c = np.zeros((p_c.shape[0], 24), dtype=np.float64)
            erb_r = np.zeros((p_r.shape[0], 24), dtype=np.float64)
            for b, m in enumerate(masks):
                if np.any(m):
                    erb_c[:, b] = 10.0 * np.log10(np.maximum(np.sum(p_c[:, m], axis=1), POWER_FLOOR))
                    erb_r[:, b] = 10.0 * np.log10(np.maximum(np.sum(p_r[:, m], axis=1), POWER_FLOOR))
                else:
                    erb_c[:, b] = -120.0
                    erb_r[:, b] = -120.0
            erb_diff = erb_c - erb_r
            erb_all_mae = float(np.mean(np.abs(erb_diff)))
            active_mask = (np.sum(p_r, axis=1) > ACTIVE_FRAME_FLOOR) | (
                np.sum(p_c, axis=1) > ACTIVE_FRAME_FLOOR
            )
            if np.any(active_mask):
                erb_active_mae = float(np.mean(np.abs(erb_diff[active_mask])))
                erb_per_band_err = [round(float(v), 3) for v in np.mean(erb_diff[active_mask], axis=0)]
            else:
                erb_active_mae = erb_all_mae
                erb_per_band_err = [round(float(v), 3) for v in np.mean(erb_diff, axis=0)]

    # 10-band octave Welch MAE (matching scripts/eval_piano_acoustics.py)
    oct10 = compute_octave_10band(cand, ref, sr)

    mean_log_mae = sum(s["log_magnitude_mae_db"] for s in scales) / len(scales)
    mean_sc = sum(s["spectral_convergence"] for s in scales) / len(scales)
    return {
        "mr_stft": {
            "scales": scales,
            "mean_log_magnitude_mae_db": round(mean_log_mae, 4),
            "mean_spectral_convergence": round(mean_sc, 6),
        },
        "erb_24band": {
            "erb_mae_db": round(erb_all_mae, 4),
            "erb_active_mae_db": round(erb_active_mae, 4),
            "per_band_signed_err_db": erb_per_band_err,
        },
        "octave_10band": oct10,
    }


def welch_10band_db(x: np.ndarray, sr: int) -> np.ndarray:
    """Exact 10-band Welch PSD matching scripts/eval_piano_acoustics.py."""
    win, hop = 8192, 4096
    if len(x) < win:
        x = np.pad(x, (0, win - len(x)))
    w = np.hanning(win)
    frames = np.lib.stride_tricks.sliding_window_view(x, win)[::hop]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = frames[rms > 1e-4]
    if active.shape[0] == 0:
        active = frames[:1]
    psd = np.mean(np.abs(np.fft.rfft(active * w[None, :], axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    out = []
    for lo, hi in OCTAVE_10_BANDS:
        m = (freqs >= lo) & (freqs < hi)
        val = float(np.mean(psd[m])) if np.any(m) else 0.0
        out.append(10.0 * math.log10(val + 1e-25))
    return np.array(out, dtype=np.float64)


def compute_octave_10band(cand: np.ndarray, ref: np.ndarray, sr: int) -> dict[str, Any]:
    bc = welch_10band_db(cand, sr)
    br = welch_10band_db(ref, sr)
    err = bc - br
    bands_dict = {
        f"{int(lo)}-{int(hi)}Hz": round(float(err[i]), 3)
        for i, (lo, hi) in enumerate(OCTAVE_10_BANDS)
    }
    return {
        "mae_db": round(float(np.mean(np.abs(err))), 4),
        "signed_band_err_db": bands_dict,
    }


def parse_midi_notes(midi_path: pathlib.Path, duration_s: float) -> list[ScoreNote]:
    """Parse Format 0/1 SMF into ScoreNote lifetimes respecting tempo map and CC64 sustain."""
    mid = mido.MidiFile(str(midi_path))
    merged = mido.merge_tracks(mid.tracks)
    tpb = mid.ticks_per_beat
    tempo = 500000  # 120 BPM default
    t_sec = 0.0

    notes: list[ScoreNote] = []
    held: list[bool] = []
    pedal = [False] * 16

    for msg in merged:
        if msg.time > 0:
            t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            ch = msg.channel
            for prev in notes:
                if prev.channel == ch and prev.note == msg.note and math.isinf(prev.end):
                    prev.end = t_sec
            notes.append(
                ScoreNote(
                    seconds=t_sec,
                    end=math.inf,
                    note=int(msg.note),
                    velocity=int(msg.velocity),
                    channel=int(ch),
                )
            )
            held.append(True)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            ch = msg.channel
            for idx, prev in enumerate(notes):
                if prev.channel == ch and prev.note == msg.note and math.isinf(prev.end):
                    held[idx] = False
                    if not pedal[ch]:
                        prev.end = t_sec
        elif msg.type == "control_change":
            ch = msg.channel
            if msg.control == 64:
                pedal[ch] = msg.value >= 64
                if not pedal[ch]:
                    for idx, prev in enumerate(notes):
                        if prev.channel == ch and not held[idx] and math.isinf(prev.end):
                            prev.end = t_sec
            elif msg.control in (120, 123):
                for idx, prev in enumerate(notes):
                    if prev.channel == ch and math.isinf(prev.end):
                        prev.end = t_sec
                        held[idx] = False

    for n in notes:
        n.end = min(n.end, duration_s)
    return notes


def midi_to_hz(note: int) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def energy_between(power: np.ndarray, sr: int, low: float, high: float) -> float:
    n_fft = (len(power) - 1) * 2
    freqs = np.arange(len(power), dtype=np.float64) * (sr / n_fft)
    m = (freqs >= low) & (freqs <= high)
    return float(np.sum(power[m]))


def harmonic_energy(power: np.ndarray, sr: int, fundamental: float) -> float:
    n_fft = (len(power) - 1) * 2
    bin_hz = sr / n_fft
    freqs = np.arange(len(power), dtype=np.float64) * bin_hz
    harm = np.round(freqs / max(fundamental, 1e-6))
    tol = max(bin_hz * 1.5, fundamental * 0.025)
    m = (harm >= 1.0) & (harm <= 8.0) & (np.abs(freqs - harm * fundamental) <= tol)
    return float(np.sum(power[m]))


def spectral_peaks(power: np.ndarray, sr: int) -> list[tuple[float, float]]:
    """Parabolic log-interpolated spectral peaks in 40..8000 Hz."""
    if len(power) < 3:
        return []
    n_fft = (len(power) - 1) * 2
    bin_hz = sr / n_fft
    maximum = float(np.max(power))
    if maximum < ONSET_POWER_FLOOR:
        return []
    freqs = np.arange(1, len(power) - 1, dtype=np.float64) * bin_hz
    left = power[:-2]
    mid = power[1:-1]
    right = power[2:]
    mask = (
        (freqs >= 40.0)
        & (freqs <= 8000.0)
        & (mid > maximum * 0.001)
        & (mid >= ONSET_POWER_FLOOR)
        & (mid > left)
        & (mid > right)
    )
    idxs = np.nonzero(mask)[0]
    peaks: list[tuple[float, float]] = []
    for k in idxs:
        b = int(k) + 1
        ll = math.log(max(float(power[b - 1]), 1e-30))
        lm = math.log(float(power[b]))
        lr = math.log(max(float(power[b + 1]), 1e-30))
        denom = ll - 2.0 * lm + lr
        offset = 0.5 * (ll - lr) / denom if abs(denom) > 1e-18 else 0.0
        offset = max(-0.5, min(0.5, offset))
        peaks.append(((b + offset) * bin_hz, float(power[b])))
    return peaks


def peaks_to_chroma(peaks: list[tuple[float, float]]) -> np.ndarray:
    ch = np.zeros(12, dtype=np.float64)
    for hz, p in peaks:
        pitch = 69.0 + 12.0 * math.log2(hz / 440.0)
        lower = math.floor(pitch)
        frac = pitch - lower
        idx = lower % 12
        ch[idx] += p * (1.0 - frac)
        ch[(idx + 1) % 12] += p * frac
    return ch


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-30:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, 0.0, 1.0))


def compute_pitch_fidelity(
    cand: np.ndarray,
    sr: int,
    ref: np.ndarray | None,
    notes: list[ScoreNote] | None,
    mode: str,
) -> dict[str, Any]:
    """Time-aligned 12-bin chroma cosine similarity and p90 pitch cent error."""
    max_len = len(cand) if ref is None else max(len(cand), len(ref))
    dur = max_len / sr
    if notes:
        dur = max(dur, max(n.seconds for n in notes))

    size = next_pow2(int(round(sr * 0.17)))
    ref_sims: list[float] = []
    score_sims: list[float] = []
    cents_errors: list[float] = []

    frame_idx = 0
    while frame_idx * FRAME_HOP_SECONDS < dur:
        t = (frame_idx + 0.5) * FRAME_HOP_SECONDS
        center = int(round(t * sr))
        peaks = spectral_peaks(single_frame_power(cand, center, size), sr)
        actual_chroma = peaks_to_chroma(peaks)

        if ref is not None:
            ref_peaks = spectral_peaks(single_frame_power(ref, center, size), sr)
            ref_chroma = peaks_to_chroma(ref_peaks)
            if float(np.sum(ref_chroma)) > 0.0 or float(np.sum(actual_chroma)) > 0.0:
                ref_sims.append(cosine_sim(actual_chroma, ref_chroma))

        if notes is not None:
            active = [n for n in notes if n.seconds <= t < n.end]
            expected = np.zeros(12, dtype=np.float64)
            for n in active:
                expected[n.note % 12] += (n.velocity / 127.0) ** 2
                if mode == "pitched" and n.channel != 9:
                    f0 = midi_to_hz(n.note)
                    near = [
                        (hz, p)
                        for hz, p in peaks
                        if abs(1200.0 * math.log2(hz / f0)) < 80.0
                    ]
                    if near:
                        best_hz = max(near, key=lambda x: x[1])[0]
                        cents_errors.append(abs(1200.0 * math.log2(best_hz / f0)))

            score_actual = np.zeros(12, dtype=np.float64)
            for hz, p in peaks:
                matched = False
                for n in active:
                    f0 = midi_to_hz(n.note)
                    for h in range(1, 9):
                        if abs(1200.0 * math.log2(hz / (f0 * h))) < 80.0:
                            matched = True
                            break
                    if matched:
                        break
                if matched:
                    pitch = 69.0 + 12.0 * math.log2(hz / 440.0)
                    score_actual[int(round(pitch)) % 12] += p

            if float(np.sum(expected)) > 0.0 or float(np.sum(score_actual)) > 0.0:
                score_sims.append(cosine_sim(score_actual, expected))
        elif mode == "pitched":
            for hz, _ in peaks:
                pitch = 69.0 + 12.0 * math.log2(hz / 440.0)
                cents_errors.append(100.0 * abs(pitch - round(pitch)))

        frame_idx += 1

    ref_mean = float(np.mean(ref_sims)) if ref_sims else None
    score_mean = float(np.mean(score_sims)) if score_sims else None
    headline_chroma = ref_mean if ref_mean is not None else score_mean
    p90 = float(np.percentile(cents_errors, 90)) if cents_errors else None
    med = float(np.median(cents_errors)) if cents_errors else None

    return {
        "mode": mode,
        "hop_seconds": FRAME_HOP_SECONDS,
        "frame_count": frame_idx,
        "mean_frame_chroma_cosine_similarity": round(headline_chroma, 5)
        if headline_chroma is not None
        else None,
        "reference_chroma_cosine_similarity": round(ref_mean, 5)
        if ref_mean is not None
        else None,
        "score_chroma_cosine_similarity": round(score_mean, 5)
        if score_mean is not None
        else None,
        "pitch_cent_error_p90": round(p90, 3) if p90 is not None else None,
        "pitch_cent_error_median": round(med, 3) if med is not None else None,
        "tuning_observation_count": len(cents_errors),
        "tuning_gate_applicable": mode == "pitched",
        "tuning_gate_pass": (p90 <= 15.0) if (mode == "pitched" and p90 is not None) else None,
        "chroma_gate_pass": (headline_chroma >= 0.85)
        if (mode == "pitched" and headline_chroma is not None)
        else None,
    }


def compute_onset_metrics(
    cand: np.ndarray,
    sr: int,
    ref: np.ndarray | None,
    notes: list[ScoreNote] | None,
    mode: str,
) -> dict[str, Any]:
    """MIDI-guided onset recall, onset timing MAE (ms), velocity Spearman rho, and ref onset alignment."""
    out: dict[str, Any] = {}

    if notes is not None:
        default_size = next_pow2(int(round(sr * 0.03)))
        # Fine-grid 2 ms RMS/flux curve for onset timing MAE estimation
        fine_hop = max(1, int(round(sr * 0.002)))
        fine_win = next_pow2(int(round(sr * 0.01)))
        fine_p = centered_stft_power(cand, fine_win, fine_hop, len(cand))
        fine_flux = np.zeros(fine_p.shape[0], dtype=np.float64)
        if fine_p.shape[0] > 1:
            fine_flux[1:] = np.sum(np.maximum(fine_p[1:] - fine_p[:-1], 0.0), axis=1)
        fine_times = np.arange(fine_p.shape[0], dtype=np.float64) * (fine_hop / sr)

        detected = 0
        velocities: list[float] = []
        jumps: list[float] = []
        timing_abs_ms: list[float] = []
        timing_signed_ms: list[float] = []

        distinct_times = sorted({round(n.seconds, 6) for n in notes})

        for note in notes:
            next_t = math.inf
            for dt_t in distinct_times:
                if dt_t > note.seconds + 1e-6:
                    next_t = dt_t
                    break
            avail = min(next_t - note.seconds, 0.10)
            size = default_size
            while size > 2 and (size / sr) > avail:
                size //= 2
            half_w = (size / sr) / 2.0
            before = single_frame_power(cand, int(round((note.seconds - half_w) * sr)), size)
            is_perc = (mode == "percussive") or (note.channel == 9)
            pre = (
                float(np.sum(before))
                if is_perc
                else harmonic_energy(before, sr, midi_to_hz(note.note))
            )
            pre_total = float(np.sum(before))

            best_jump = 0.0
            heard = False
            for delay in (0.0, 0.02, 0.04, 0.06):
                center_s = note.seconds + half_w + delay
                if center_s + half_w > note.seconds + avail + 1e-6:
                    continue
                after = single_frame_power(cand, int(round(center_s * sr)), size)
                post = (
                    float(np.sum(after))
                    if is_perc
                    else harmonic_energy(after, sr, midi_to_hz(note.note))
                )
                flux = float(np.sum(np.maximum(after - before, 0.0)))
                jump = max(post - pre, 0.0)
                best_jump = max(best_jump, jump)
                cond_main = (
                    post > ONSET_POWER_FLOOR
                    and jump > max(ONSET_POWER_FLOOR, pre * 0.15)
                    and flux > max(ONSET_POWER_FLOOR, pre_total * 0.10)
                )
                cond_broad = post > ONSET_POWER_FLOOR and flux > 1e-5
                if cond_main or cond_broad:
                    heard = True

            if heard:
                detected += 1
                # Estimate onset peak timing within [-25ms, +min(avail, 80ms)]
                lo_t = max(0.0, note.seconds - 0.025)
                hi_t = note.seconds + min(avail, 0.080)
                idx_mask = (fine_times >= lo_t) & (fine_times <= hi_t)
                if np.any(idx_mask):
                    sub_flux = fine_flux[idx_mask]
                    sub_t = fine_times[idx_mask]
                    peak_idx = int(np.argmax(sub_flux))
                    if sub_flux[peak_idx] > 0.0:
                        err_ms = (float(sub_t[peak_idx]) - note.seconds) * 1000.0
                        timing_signed_ms.append(err_ms)
                        timing_abs_ms.append(abs(err_ms))

            velocities.append(float(note.velocity))
            jumps.append(best_jump)

        vel_rho: float | None = None
        if len(velocities) >= 2 and np.std(velocities) > 0 and np.std(jumps) > 0:
            rho = float(stats.spearmanr(velocities, jumps).statistic)
            if math.isfinite(rho):
                vel_rho = round(rho, 4)

        out["midi_onsets"] = {
            "expected_note_count": len(notes),
            "detected_note_count": detected,
            "missed_note_count": len(notes) - detected,
            "onset_recall_rate": round(detected / len(notes), 4) if notes else 0.0,
            "onset_timing_mae_ms": round(float(np.mean(timing_abs_ms)), 3)
            if timing_abs_ms
            else None,
            "onset_timing_median_ms": round(float(np.median(timing_abs_ms)), 3)
            if timing_abs_ms
            else None,
            "onset_timing_bias_ms": round(float(np.mean(timing_signed_ms)), 3)
            if timing_signed_ms
            else None,
            "velocity_to_onset_rank_correlation": vel_rho,
        }

    if ref is not None:
        hop_o = max(1, int(round(sr * 0.005)))
        env_c = librosa.onset.onset_strength(y=cand.astype(np.float32), sr=sr, hop_length=hop_o)
        env_r = librosa.onset.onset_strength(y=ref.astype(np.float32), sr=sr, hop_length=hop_o)
        n_e = min(len(env_c), len(env_r))
        env_corr = None
        if n_e >= 4 and np.std(env_c[:n_e]) > 1e-12 and np.std(env_r[:n_e]) > 1e-12:
            env_corr = round(float(np.corrcoef(env_c[:n_e], env_r[:n_e])[0, 1]), 4)

        on_r = librosa.onset.onset_detect(
            onset_envelope=env_r, sr=sr, hop_length=hop_o, units="time", backtrack=False
        )
        on_c = librosa.onset.onset_detect(
            onset_envelope=env_c, sr=sr, hop_length=hop_o, units="time", backtrack=False
        )
        matched_errs_ms: list[float] = []
        used_c: set[int] = set()
        for tr in on_r:
            best_j = None
            best_d = 0.050  # 50 ms tolerance
            for j, tc in enumerate(on_c):
                if j in used_c:
                    continue
                d = abs(float(tc) - float(tr))
                if d <= best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used_c.add(best_j)
                matched_errs_ms.append(best_d * 1000.0)

        out["reference_onsets"] = {
            "onset_envelope_correlation": env_corr,
            "reference_detected_onsets": int(len(on_r)),
            "candidate_detected_onsets": int(len(on_c)),
            "matched_onsets_50ms": len(matched_errs_ms),
            "reference_onset_recall_50ms": round(len(matched_errs_ms) / len(on_r), 4)
            if len(on_r) > 0
            else None,
            "reference_onset_timing_mae_ms": round(float(np.mean(matched_errs_ms)), 3)
            if matched_errs_ms
            else None,
        }

    return out


def spectral_centroid_from_power(power: np.ndarray, sr: int, low: float = 50.0, high: float = 16000.0) -> float:
    n_fft = (len(power) - 1) * 2
    freqs = np.arange(len(power), dtype=np.float64) * (sr / n_fft)
    m = (freqs >= low) & (freqs <= min(high, sr * 0.5))
    e = float(np.sum(power[m]))
    if e <= 1e-30:
        return 0.0
    return float(np.sum(freqs[m] * power[m]) / e)


def compute_bloom_for_signal(
    samples: np.ndarray,
    sr: int,
    onset_times: list[float],
) -> dict[str, Any]:
    """
    Measure struck/nonlinear spectral bloom: compare initial attack window [0, 40ms]
    against post-attack bloom window [120, 600ms] across strikes.
    """
    if not onset_times:
        # Fallback: first audible peak onset
        pk = float(np.max(np.abs(samples)))
        if pk < 1e-6:
            return {
                "strikes_measured": 0,
                "attack_centroid_hz": None,
                "bloom_centroid_hz": None,
                "centroid_bloom_ratio": None,
                "hf_bloom_db": None,
            }
        idx0 = int(np.argmax(np.abs(samples) > 0.05 * pk))
        onset_times = [idx0 / sr]

    att_cs, blm_cs, hf_ratios_db = [], [], []
    dur = len(samples) / sr
    size = 4096

    for i, t0 in enumerate(onset_times):
        t_next = onset_times[i + 1] if i + 1 < len(onset_times) else dur
        avail = t_next - t0
        if avail < 0.20:
            continue
        # Attack center at +20ms
        p_att = single_frame_power(samples, int(round((t0 + 0.020) * sr)), 2048)
        # Bloom average across 120ms..min(600ms, avail-20ms)
        t_b0 = t0 + 0.120
        t_b1 = min(t0 + 0.600, t_next - 0.020)
        if t_b1 <= t_b0:
            continue
        ts = np.linspace(t_b0, t_b1, num=5)
        p_blm = np.mean([single_frame_power(samples, int(round(t * sr)), size) for t in ts], axis=0)

        e_att = energy_between(p_att, sr, 50.0, 16000.0)
        e_blm = energy_between(p_blm, sr, 50.0, 16000.0)
        if e_att < ONSET_POWER_FLOOR or e_blm < ONSET_POWER_FLOOR:
            continue

        c_att = spectral_centroid_from_power(p_att, sr, 50.0, 16000.0)
        c_blm = spectral_centroid_from_power(p_blm, sr, 50.0, 16000.0)
        if c_att > 1.0:
            att_cs.append(c_att)
            blm_cs.append(c_blm)
            hf_att = energy_between(p_att, sr, 2000.0, 12000.0) / max(e_att, 1e-30)
            hf_blm = energy_between(p_blm, sr, 2000.0, 12000.0) / max(e_blm, 1e-30)
            hf_ratios_db.append(10.0 * math.log10(max(hf_blm, 1e-12) / max(hf_att, 1e-12)))

    if not att_cs:
        return {
            "strikes_measured": 0,
            "attack_centroid_hz": None,
            "bloom_centroid_hz": None,
            "centroid_bloom_ratio": None,
            "hf_bloom_db": None,
        }

    mean_att = float(np.mean(att_cs))
    mean_blm = float(np.mean(blm_cs))
    return {
        "strikes_measured": len(att_cs),
        "attack_centroid_hz": round(mean_att, 2),
        "bloom_centroid_hz": round(mean_blm, 2),
        "centroid_bloom_ratio": round(mean_blm / max(mean_att, 1.0), 4),
        "hf_bloom_db": round(float(np.mean(hf_ratios_db)), 3),
    }


def compute_timbre_evolution(
    cand: np.ndarray,
    sr: int,
    ref: np.ndarray | None,
    notes: list[ScoreNote] | None,
) -> dict[str, Any]:
    """Frame-wise spectral centroid trajectory, per-note early/late evolution, and spectral bloom."""
    result: dict[str, Any] = {}

    # Frame-wise centroid trajectory on active frames
    total_len = len(cand) if ref is None else max(len(cand), len(ref))
    p_c = centered_stft_power(cand, 4096, 1024, total_len)
    freqs = np.fft.rfftfreq(4096, 1.0 / sr)
    band = (freqs >= 50.0) & (freqs <= min(16000.0, sr * 0.5))
    fb = freqs[band]
    ec = np.sum(p_c[:, band], axis=1)
    cent_c = np.sum(p_c[:, band] * fb[None, :], axis=1) / np.maximum(ec, 1e-30)

    if ref is not None:
        p_r = centered_stft_power(ref, 4096, 1024, total_len)
        er = np.sum(p_r[:, band], axis=1)
        cent_r = np.sum(p_r[:, band] * fb[None, :], axis=1) / np.maximum(er, 1e-30)
        act = (er > 1e-6) & (ec > 1e-9)
        if np.any(act):
            c_mae_hz = float(np.mean(np.abs(cent_c[act] - cent_r[act])))
            c_log_cents = float(
                np.mean(np.abs(1200.0 * np.log2(np.maximum(cent_c[act], 1.0) / np.maximum(cent_r[act], 1.0))))
            )
            result["centroid_trajectory"] = {
                "active_frames": int(np.sum(act)),
                "candidate_mean_centroid_hz": round(float(np.mean(cent_c[act])), 2),
                "reference_mean_centroid_hz": round(float(np.mean(cent_r[act])), 2),
                "centroid_mae_hz": round(c_mae_hz, 2),
                "centroid_mae_cents": round(c_log_cents, 2),
            }
        else:
            result["centroid_trajectory"] = {"active_frames": 0}
    else:
        act = ec > 1e-6
        result["centroid_trajectory"] = {
            "active_frames": int(np.sum(act)),
            "candidate_mean_centroid_hz": round(float(np.mean(cent_c[act])), 2) if np.any(act) else None,
        }

    # Per-note early vs late centroid & harmonic evolution
    if notes:
        size = next_pow2(int(round(sr * 0.04)))
        ratios, retentions, hnrs, hcounts = [], [], [], []
        ref_ratios, ref_hnrs = [], []
        for n in notes:
            dur = n.end - n.seconds
            if dur < 0.10:
                continue
            t_early = n.seconds + 0.03
            t_late = n.seconds + min(dur * 0.75, 0.50)
            f0 = midi_to_hz(n.note)

            pe = single_frame_power(cand, int(round(t_early * sr)), size)
            pl = single_frame_power(cand, int(round(t_late * sr)), size)
            ce = spectral_centroid_from_power(pe, sr)
            cl = spectral_centroid_from_power(pl, sr)
            he = harmonic_energy(pe, sr, f0)
            hl = harmonic_energy(pl, sr, f0)
            aud_l = energy_between(pl, sr, 50.0, 16000.0)
            if cl > 1.0 and ce > 1.0:
                ratios.append(ce / cl)
            if he > ONSET_POWER_FLOOR:
                retentions.append(hl / he)
            hnrs.append(10.0 * math.log10(max(min(hl, aud_l), 1e-30) / max(aud_l - min(hl, aud_l), 1e-30)))
            bin_hz = sr / size
            hc = sum(
                1
                for h in range(1, 9)
                if energy_between(pl, sr, f0 * h - bin_hz * 1.5, f0 * h + bin_hz * 1.5)
                > aud_l * 0.001
            )
            hcounts.append(hc)

            if ref is not None:
                rpe = single_frame_power(ref, int(round(t_early * sr)), size)
                rpl = single_frame_power(ref, int(round(t_late * sr)), size)
                rce = spectral_centroid_from_power(rpe, sr)
                rcl = spectral_centroid_from_power(rpl, sr)
                if rcl > 1.0 and rce > 1.0:
                    ref_ratios.append(rce / rcl)
                rhl = harmonic_energy(rpl, sr, f0)
                raud = energy_between(rpl, sr, 50.0, 16000.0)
                ref_hnrs.append(
                    10.0 * math.log10(max(min(rhl, raud), 1e-30) / max(raud - min(rhl, raud), 1e-30))
                )

        result["note_evolution"] = {
            "measurable_notes": len(hnrs),
            "candidate_mean_early_to_late_centroid_ratio": round(float(np.mean(ratios)), 4)
            if ratios
            else None,
            "reference_mean_early_to_late_centroid_ratio": round(float(np.mean(ref_ratios)), 4)
            if ref_ratios
            else None,
            "candidate_mean_harmonic_retention": round(float(np.mean(retentions)), 4)
            if retentions
            else None,
            "candidate_mean_steady_hnr_db": round(float(np.mean(hnrs)), 3) if hnrs else None,
            "reference_mean_steady_hnr_db": round(float(np.mean(ref_hnrs)), 3)
            if ref_hnrs
            else None,
            "candidate_mean_harmonic_count": round(float(np.mean(hcounts)), 2) if hcounts else None,
        }

    # Spectral bloom (using MIDI note onsets or audio onsets)
    if notes:
        distinct_onsets = sorted({round(n.seconds, 4) for n in notes})
    else:
        hop_o = max(1, int(round(sr * 0.005)))
        src = ref if ref is not None else cand
        distinct_onsets = [
            float(t)
            for t in librosa.onset.onset_detect(
                y=src.astype(np.float32), sr=sr, hop_length=hop_o, units="time"
            )
        ]

    bloom_c = compute_bloom_for_signal(cand, sr, distinct_onsets)
    bloom_block: dict[str, Any] = {"candidate": bloom_c}
    if ref is not None:
        bloom_r = compute_bloom_for_signal(ref, sr, distinct_onsets)
        bloom_block["reference"] = bloom_r
        if (
            bloom_c["centroid_bloom_ratio"] is not None
            and bloom_r["centroid_bloom_ratio"] is not None
        ):
            bloom_block["centroid_bloom_ratio_diff"] = round(
                bloom_c["centroid_bloom_ratio"] - bloom_r["centroid_bloom_ratio"], 4
            )
    result["spectral_bloom"] = bloom_block
    return result


def compute_artifacts(audio: AudioData) -> dict[str, Any]:
    """DC, sub-20Hz subsonic, >=18kHz ultrasonic/Nyquist, and clipping artifact checks."""
    samples = audio.mono
    sr = audio.sr
    size = 16384
    p = centered_stft_power(samples, size, size // 2, len(samples))
    freqs = np.fft.rfftfreq(size, 1.0 / sr)

    low = float(np.sum(p[:, freqs <= 20.0]))
    audible = float(np.sum(p[:, (freqs >= 20.0) & (freqs <= 18000.0)]))
    musical = float(np.sum(p[:, (freqs >= 50.0) & (freqs <= 16000.0)]))
    ultra = float(np.sum(p[:, freqs >= 18000.0]))

    subsonic_db = 10.0 * math.log10(max(low, 1e-30) / max(audible, 1e-30))
    ultra_db = (
        10.0 * math.log10(max(ultra, 1e-30) / max(musical, 1e-30)) if sr > 36000 else None
    )

    mean_val = float(np.mean(samples))
    rms = float(np.sqrt(np.mean(samples**2)))
    dc_db = 20.0 * math.log10(max(abs(mean_val), 1e-30) / max(rms, 1e-30))
    clip_frac = float(np.mean(np.abs(audio.stereo) >= 0.9999))

    return {
        "dc_offset_db": round(dc_db, 3),
        "subsonic_ratio_db": round(subsonic_db, 3),
        "ultrasonic_nyquist_ratio_db": round(ultra_db, 3) if ultra_db is not None else None,
        "clipping_sample_fraction": round(clip_frac, 6),
        "audible_signal_present": audible > ONSET_POWER_FLOOR,
        "dc_gate_pass": (dc_db < -60.0) and (subsonic_db < -30.0),
        "ultrasonic_gate_pass": (ultra_db < -30.0) if ultra_db is not None else None,
        "ultrasonic_strict_gate_pass": (ultra_db < -45.0) if ultra_db is not None else None,
        "readme_limits_db": {"dc": -60.0, "subsonic": -30.0, "ultrasonic": -30.0},
    }


def _zero_phase_butter(
    x: np.ndarray,
    sr: int,
    fc_lo: float | None = None,
    fc_hi: float | None = None,
) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth filter safely clamped below 0.45 * sr."""
    if x.size < 18 or sr <= 0:
        return np.zeros_like(x)
    nyq_lim = 0.45 * sr
    if fc_lo is not None and fc_hi is not None:
        lo = max(10.0, float(fc_lo))
        hi = min(nyq_lim, float(fc_hi))
        if hi <= lo * 1.05:
            return np.zeros_like(x)
        sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    elif fc_lo is not None:
        lo = max(10.0, float(fc_lo))
        if lo >= nyq_lim:
            return np.zeros_like(x)
        sos = signal.butter(2, lo, btype="highpass", fs=sr, output="sos")
    elif fc_hi is not None:
        hi = min(nyq_lim, float(fc_hi))
        if hi <= 10.0:
            return np.zeros_like(x)
        sos = signal.butter(2, hi, btype="lowpass", fs=sr, output="sos")
    else:
        return x.copy()
    return signal.sosfiltfilt(sos, x)


def _side_over_mid_db(stereo: np.ndarray) -> float:
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])
    e_m = float(np.sum(mid * mid))
    e_s = float(np.sum(side * side))
    if e_m <= 1e-24 and e_s <= 1e-24:
        return -120.0
    return max(-120.0, min(60.0, 10.0 * math.log10(max(e_s, 1e-24) / max(e_m, 1e-24))))


def _band_iacc(stereo: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> float:
    lb = _zero_phase_butter(stereo[:, 0], sr, lo_hz, hi_hz)
    rb = _zero_phase_butter(stereo[:, 1], sr, lo_hz, hi_hz)
    if float(np.sum(lb * lb)) <= 1e-24 or float(np.sum(rb * rb)) <= 1e-24:
        return 1.0
    max_lag = min(int(round(sr * 0.001)), max(0, len(lb) - 16))
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a = lb[lag:]
            b = rb[: len(rb) - lag]
        else:
            a = lb[: len(lb) + lag]
            b = rb[-lag:]
        denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        if denom > 1e-24:
            best = max(best, abs(float(np.dot(a, b)) / denom))
    return float(min(1.0, max(0.0, best)))


def compute_stereo_field_hygiene(cand: AudioData, ref: AudioData | None = None) -> dict[str, Any]:
    """Mid (0.5-4 kHz) & High (4-12 kHz) IACC (|tau| <= 1 ms) and side/mid ratio (dB)."""
    c_mid = _band_iacc(cand.stereo, cand.sr, 500.0, 4000.0)
    c_hi = _band_iacc(cand.stereo, cand.sr, 4000.0, 12000.0)
    c_sm = _side_over_mid_db(cand.stereo)
    out: dict[str, Any] = {
        "cand_iacc_mid_0_5_4k": round(c_mid, 4),
        "cand_iacc_hi_4_12k": round(c_hi, 4),
        "cand_side_over_mid_db": round(c_sm, 3),
        "ref_is_stereo": False,
    }
    if ref is not None:
        r_mid = _band_iacc(ref.stereo, ref.sr, 500.0, 4000.0)
        r_hi = _band_iacc(ref.stereo, ref.sr, 4000.0, 12000.0)
        r_sm = _side_over_mid_db(ref.stereo)
        out.update(
            {
                "ref_iacc_mid_0_5_4k": round(r_mid, 4),
                "ref_iacc_hi_4_12k": round(r_hi, 4),
                "ref_side_over_mid_db": round(r_sm, 3),
                "diff_iacc_mid_0_5_4k": round(c_mid - r_mid, 4),
                "diff_iacc_hi_4_12k": round(c_hi - r_hi, 4),
                "diff_side_over_mid_db": round(c_sm - r_sm, 3),
                "ref_is_stereo": bool(r_sm > -15.0),
            }
        )
    return out


def compute_attack_ultrasonic_ratio_db(
    mono: np.ndarray,
    sr: int,
    onset_times: list[float] | None = None,
) -> float:
    """Median 0-20 ms attack >14 kHz / total energy ratio in dB."""
    if sr <= 28000 or mono.size < 16:
        return -120.0
    win_len = max(16, int(round(0.020 * sr)))
    starts: list[int] = []
    if onset_times:
        for t0 in onset_times[:48]:
            idx = max(0, int(round(t0 * sr)))
            if idx + 16 < mono.size:
                starts.append(idx)
    if not starts:
        pk = float(np.max(np.abs(mono)))
        if pk <= 1e-12:
            return -120.0
        starts = [int(np.argmax(np.abs(mono) >= 0.10 * pk))]

    vals: list[float] = []
    for idx0 in starts:
        seg = mono[idx0 : min(mono.size, idx0 + win_len)]
        if seg.size < 16:
            continue
        if float(np.sqrt(np.mean(seg * seg))) < 1e-6:
            continue
        n_fft = next_pow2(max(seg.size, 1024))
        w = signal.windows.hann(seg.size, sym=False)
        spec = np.fft.rfft(seg * w, n=n_fft)
        pw = spec.real**2 + spec.imag**2
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        e_ultra = float(np.sum(pw[freqs >= 14000.0]))
        e_tot = float(np.sum(pw[freqs >= 20.0]))
        if e_tot > 1e-24:
            vals.append(max(-120.0, 10.0 * math.log10(max(e_ultra, 1e-24) / e_tot)))
    return round(float(np.median(vals)), 3) if vals else -120.0


def compute_unpitched_hf_sustain_crest(mono: np.ndarray, sr: int) -> float:
    """Linear crest factor (peak / rms) of 2.5-8 kHz band in sustain window."""
    if sr <= 0 or mono.size < 32:
        return 0.0
    pk_idx = int(np.argmax(np.abs(mono)))
    if abs(float(mono[pk_idx])) <= 1e-12:
        return 0.0
    s0 = pk_idx + int(round(0.080 * sr))
    s1 = min(mono.size, pk_idx + int(round(0.600 * sr)))
    if s1 <= s0 + 32:
        s0, s1 = mono.size // 4, mono.size
    if s1 <= s0 + 16:
        return 0.0
    bp = _zero_phase_butter(mono, sr, 2500.0, 8000.0)
    seg = bp[s0:s1]
    rms = float(np.sqrt(np.mean(seg * seg)))
    if rms <= 1e-15:
        return 0.0
    return round(float(np.max(np.abs(seg)) / rms), 3)


def _max_ncc_near_period(sig: np.ndarray, sr: int, f0: float) -> float:
    t0 = sr / f0
    lag_lo = max(1, int(math.floor(t0 * 0.97)))
    lag_hi = max(lag_lo, int(math.ceil(t0 * 1.03)))
    if lag_hi + 16 >= sig.size:
        return 0.0
    best = 0.0
    for lag in range(lag_lo, lag_hi + 1):
        a = sig[: sig.size - lag]
        b = sig[lag:]
        denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b)))
        if denom > 1e-24:
            best = max(best, float(np.dot(a, b) / denom))
    return float(min(1.0, max(0.0, best)))


def _cycle_saw_minus_sine(seg: np.ndarray, sr: int, f0: float) -> float:
    period = sr / f0
    n_cyc = int(math.floor(seg.size / period))
    if n_cyc < 1 or period < 4.0:
        return 0.0
    n_resamp = 128
    max_h = min(16, max(1, int(math.floor(0.45 * sr / f0))))
    saw_norm = math.sqrt(sum(1.0 / (k * k) for k in range(1, max_h + 1)))
    ks = np.arange(1, max_h + 1, dtype=np.float64)
    signs = np.where((ks % 2) == 1, 1.0, -1.0)
    sk = signs / (ks * saw_norm)
    phis = (2.0 * math.pi * np.arange(n_resamp, dtype=np.float64)) / n_resamp
    k_phi = np.outer(phis, ks)
    cos_kp = np.cos(k_phi)
    sin_kp = np.sin(k_phi)

    n_samp = min(7, n_cyc)
    max_start = max(0.0, seg.size - period - 1.0)
    grid_rel = period * (np.arange(n_resamp, dtype=np.float64) / n_resamp)
    x_idx = np.arange(seg.size, dtype=np.float64)
    scale = math.sqrt(2.0 / n_resamp)
    diffs: list[float] = []
    for ci in range(n_samp):
        start = 0.0 if n_samp == 1 else max_start * (ci / (n_samp - 1))
        cyc = np.interp(start + grid_rel, x_idx, seg)
        cyc -= np.mean(cyc)
        norm = float(np.linalg.norm(cyc))
        if norm <= 1e-12:
            continue
        spec = np.fft.fft(cyc / norm)
        corr_sine = min(1.0, scale * float(abs(spec[1])))
        re_k = spec.real[1 : max_h + 1]
        im_k = spec.imag[1 : max_h + 1]
        saw_scores = np.abs(scale * ((cos_kp @ (sk * im_k)) - (sin_kp @ (sk * re_k))))
        corr_saw = min(1.0, float(np.max(saw_scores)))
        diffs.append(corr_saw - corr_sine)
    return float(np.median(diffs)) if diffs else 0.0


def _h4_plus_db_for_segment(seg: np.ndarray, sr: int, f0: float) -> float | None:
    if seg.size < 32 or f0 <= 0.0:
        return None
    n_fft = next_pow2(max(seg.size, 1024))
    w = signal.windows.hann(seg.size, sym=False)
    spec = np.fft.rfft(seg * w, n=n_fft)
    pw = spec.real**2 + spec.imag**2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_hz = sr / n_fft
    tol = max(1.5 * bin_hz, 0.03 * f0)
    nyq_cap = 0.48 * sr
    e_13 = 0.0
    e_4p = 0.0
    for k in range(1, 17):
        fk = k * f0
        if fk >= nyq_cap:
            break
        ek = float(np.sum(pw[(freqs >= fk - tol) & (freqs <= fk + tol)]))
        if k <= 3:
            e_13 += ek
        else:
            e_4p += ek
    if e_13 <= 1e-24 and e_4p <= 1e-24:
        return None
    return max(-120.0, min(120.0, 10.0 * math.log10(max(e_4p, 1e-24) / max(e_13, 1e-24))))


def compute_sustain_hygiene_metrics(
    mono: np.ndarray,
    sr: int,
    f0_hz: float,
    t0_s: float,
    t1_s: float,
) -> dict[str, float] | None:
    """Per-note sustain anti-sawtooth, square-skew, periodicity, roughness, and HIR metrics."""
    if sr <= 0 or f0_hz <= 0.0 or t1_s <= t0_s:
        return None
    i0 = max(0, int(round(t0_s * sr)))
    i1 = min(mono.size, int(round(t1_s * sr)))
    seg = mono[i0:i1]
    if seg.size < max(64, int(math.ceil(2.0 * sr / f0_hz))):
        return None
    rms = float(np.sqrt(np.mean(seg * seg)))
    if rms < 1e-5:
        return None

    n_fft = next_pow2(max(seg.size, 1024))
    w = signal.windows.hann(seg.size, sym=False)
    spec = np.fft.rfft(seg * w, n=n_fft)
    pw = spec.real**2 + spec.imag**2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bin_hz = sr / n_fft
    tol = max(1.5 * bin_hz, 0.03 * f0_hz)
    nyq_cap = 0.48 * sr

    e_13 = e_4p = e_odd = e_even = 0.0
    for k in range(1, 17):
        fk = k * f0_hz
        if fk >= nyq_cap:
            break
        ek = float(np.sum(pw[(freqs >= fk - tol) & (freqs <= fk + tol)]))
        if k <= 3:
            e_13 += ek
        else:
            e_4p += ek
        if k >= 2:
            if k % 2 == 1:
                e_odd += ek
            else:
                e_even += ek

    h4_db = max(-120.0, min(120.0, 10.0 * math.log10(max(e_4p, 1e-24) / max(e_13, 1e-24))))
    oddev_db = max(-120.0, min(120.0, 10.0 * math.log10(max(e_odd, 1e-24) / max(e_even, 1e-24))))

    hi_hz = min(20.5 * f0_hz, 0.45 * sr)
    band_m = (freqs >= 0.5 * f0_hz) & (freqs <= hi_hz)
    max_k = max(1, int(math.floor(hi_hz / f0_hz)))
    h_idx = np.rint(freqs / f0_hz).astype(np.int64)
    is_harm = band_m & (h_idx >= 1) & (h_idx <= max_k) & (np.abs(freqs - h_idx * f0_hz) <= tol)
    e_harm = float(np.sum(pw[is_harm]))
    e_inter = float(np.sum(pw[band_m & (~is_harm)]))
    floor = max(e_harm + e_inter, 1e-24) * 1e-12
    hir_db = max(-120.0, min(120.0, 10.0 * math.log10(max(e_harm, floor) / max(e_inter, floor))))

    fc_hf = max(2.0 * f0_hz, 1200.0)
    hf = _zero_phase_butter(seg, sr, fc_lo=fc_hf)
    total_e = float(np.sum(seg * seg))
    hf_e = float(np.sum(hf * hf))
    if hf_e < total_e * 1e-8:
        hf_wave_ncc = 0.0
        hf_env_per = 0.0
    else:
        hf_wave_ncc = _max_ncc_near_period(hf, sr, f0_hz)
        env = np.abs(signal.hilbert(hf))
        env -= np.mean(env)
        hf_env_per = _max_ncc_near_period(env, sr, f0_hz)

    saw_minus_sine = _cycle_saw_minus_sine(seg, sr, f0_hz)

    d_rms = float(np.sqrt(np.mean(np.diff(seg) ** 2))) * sr
    neff = d_rms / max(2.0 * math.pi * f0_hz * rms, 1e-15)
    zcr_hz = float(np.sum(np.signbit(seg[1:]) != np.signbit(seg[:-1]))) * (sr / max(1, seg.size - 1))
    zcr_over_2f0 = zcr_hz / max(2.0 * f0_hz, 1e-12)

    return {
        "h4_plus_over_h1_3_db": h4_db,
        "odd_over_even_db": oddev_db,
        "cycle_saw_minus_sine": saw_minus_sine,
        "hf_wave_ncc": hf_wave_ncc,
        "hf_env_periodicity": hf_env_per,
        "hir_db": hir_db,
        "neff": neff,
        "zcr_over_2f0": zcr_over_2f0,
    }


def evaluate_signal_hygiene(
    cand: AudioData,
    ref: AudioData | None,
    notes: list[ScoreNote] | None,
    mode: str,
) -> dict[str, Any]:
    """Compute v4 anti-sawtooth, anti-buzz, decay-clearing, ultrasonic, and stereo hygiene metrics."""
    stereo = compute_stereo_field_hygiene(cand, ref)
    onsets = sorted({round(n.seconds, 4) for n in notes}) if notes else None
    att_u_c = compute_attack_ultrasonic_ratio_db(cand.mono, cand.sr, onsets)
    att_u_r = compute_attack_ultrasonic_ratio_db(ref.mono, ref.sr, onsets) if ref is not None else None
    crest_c = compute_unpitched_hf_sustain_crest(cand.mono, cand.sr)
    crest_r = compute_unpitched_hf_sustain_crest(ref.mono, ref.sr) if ref is not None else None

    keys = (
        "h4_plus_over_h1_3_db",
        "odd_over_even_db",
        "cycle_saw_minus_sine",
        "hf_wave_ncc",
        "hf_env_periodicity",
        "hir_db",
        "neff",
        "zcr_over_2f0",
    )
    cand_rows: list[dict[str, float]] = []
    ref_rows: list[dict[str, float]] = []
    cand_att_sus: list[float] = []
    ref_att_sus: list[float] = []

    if mode != "percussive" and notes:
        eligible = [n for n in notes if (n.end - n.seconds) >= 0.25]
        if not eligible:
            eligible = [n for n in notes if (n.end - n.seconds) >= 0.18]
        for nt in eligible[:32]:
            f0 = midi_to_hz(nt.note)
            if f0 < 40.0 or f0 > cand.sr * 0.22:
                continue
            dur = nt.end - nt.seconds
            t0 = nt.seconds + (0.140 if dur >= 0.25 else 0.080)
            t1 = min(nt.seconds + 0.360, nt.end - 0.010)
            mc = compute_sustain_hygiene_metrics(cand.mono, cand.sr, f0, t0, t1)
            if mc is None:
                continue
            if ref is not None:
                mr = compute_sustain_hygiene_metrics(ref.mono, ref.sr, f0, t0, t1)
                if mr is None:
                    continue
                ref_rows.append(mr)
            cand_rows.append(mc)

            ai0 = max(0, int(round(nt.seconds * cand.sr)))
            ai1 = min(cand.mono.size, int(round((nt.seconds + min(0.060, dur)) * cand.sr)))
            hc_att = _h4_plus_db_for_segment(cand.mono[ai0:ai1], cand.sr, f0)
            if hc_att is not None:
                if ref is not None:
                    hr_att = _h4_plus_db_for_segment(ref.mono[ai0 : min(ref.mono.size, ai1)], ref.sr, f0)
                    if hr_att is not None:
                        cand_att_sus.append(mc["h4_plus_over_h1_3_db"] - hc_att)
                        ref_att_sus.append(ref_rows[-1]["h4_plus_over_h1_3_db"] - hr_att)
                else:
                    cand_att_sus.append(mc["h4_plus_over_h1_3_db"] - hc_att)

    sustain: dict[str, Any] = {"n_win": len(cand_rows)}
    if cand_rows:
        sustain["cand"] = {k: round(float(np.median([r[k] for r in cand_rows])), 4) for k in keys}
        if ref_rows:
            sustain["ref"] = {k: round(float(np.median([r[k] for r in ref_rows])), 4) for k in keys}
            sustain["diff"] = {
                k: round(sustain["cand"][k] - sustain["ref"][k], 4) for k in keys
            }
    if cand_att_sus:
        c_as = float(np.median(cand_att_sus))
        sustain["h4_att_to_sus_db"] = {"cand": round(c_as, 3)}
        if ref_att_sus:
            r_as = float(np.median(ref_att_sus))
            sustain["h4_att_to_sus_db"].update(
                {"ref": round(r_as, 3), "diff_db": round(c_as - r_as, 3)}
            )

    return {
        "stereo": stereo,
        "attack_ultrasonic_ratio_db": {
            "cand": att_u_c,
            "ref": att_u_r,
            "diff_db": round(att_u_c - att_u_r, 3) if att_u_r is not None else None,
        },
        "unpitched_hf_sustain_crest": {
            "cand": crest_c,
            "ref": crest_r,
            "diff": round(crest_c - crest_r, 3) if crest_r is not None else None,
        },
        "sustain": sustain,
    }


def evaluate(
    candidate_path: pathlib.Path,
    reference_path: pathlib.Path | None,
    midi_path: pathlib.Path | None,
    mode: str,
) -> dict[str, Any]:
    cand = load_audio(candidate_path)
    cand_levels = measure_levels(cand)

    ref: AudioData | None = None
    ref_levels: dict[str, Any] | None = None
    if reference_path is not None:
        ref = resample_audio(load_audio(reference_path), cand.sr)
        ref_levels = measure_levels(ref)

    max_dur = cand.mono.size / cand.sr
    if ref is not None:
        max_dur = max(max_dur, ref.mono.size / cand.sr)

    notes = parse_midi_notes(midi_path, max_dur) if midi_path is not None else None

    report: dict[str, Any] = {
        "schema_version": "amphion-eval-acoustics-v1",
        "mode": mode,
        "candidate_path": str(candidate_path),
        "reference_path": str(reference_path) if reference_path else None,
        "midi_path": str(midi_path) if midi_path else None,
        "candidate_levels": cand_levels,
        "reference_levels": ref_levels,
    }

    if ref is not None and ref_levels is not None:
        gain_db, gain_method = compute_loudness_match_gain(cand, ref, cand_levels, ref_levels)
        gain_lin = 10.0 ** (gain_db / 20.0)
        cand_matched = cand.mono * gain_lin

        raw_dist = compute_reference_distances(cand.mono, ref.mono, cand.sr)
        matched_dist = compute_reference_distances(cand_matched, ref.mono, cand.sr)
        report["loudness_matching"] = {
            "method": gain_method,
            "gain_applied_db": round(gain_db, 4),
        }
        report["distance_raw"] = raw_dist
        report["distance_loudness_matched"] = matched_dist

    pitch = compute_pitch_fidelity(
        cand.mono,
        cand.sr,
        ref.mono if ref is not None else None,
        notes,
        mode,
    )
    onsets = compute_onset_metrics(
        cand.mono,
        cand.sr,
        ref.mono if ref is not None else None,
        notes,
        mode,
    )
    timbre = compute_timbre_evolution(
        cand.mono,
        cand.sr,
        ref.mono if ref is not None else None,
        notes,
    )
    artifacts = compute_artifacts(cand)

    report["pitch_fidelity"] = pitch
    report["onsets"] = onsets
    report["timbre_evolution"] = timbre
    report["artifacts"] = artifacts

    signal_hygiene = evaluate_signal_hygiene(cand, ref, notes, mode)
    report["signal_hygiene"] = signal_hygiene

    # Flat summary for easy benchmark table extraction
    summary: dict[str, Any] = {
        "mode": mode,
        "candidate_lufs": cand_levels["integrated_lufs"],
        "reference_lufs": ref_levels["integrated_lufs"] if ref_levels else None,
        "chroma_cosine": pitch["mean_frame_chroma_cosine_similarity"],
        "pitch_cent_error_p90": pitch["pitch_cent_error_p90"],
        "dc_gate_pass": artifacts["dc_gate_pass"],
        "ultrasonic_gate_pass": artifacts["ultrasonic_gate_pass"],
        "centroid_bloom_ratio_cand": timbre["spectral_bloom"]["candidate"]["centroid_bloom_ratio"],
        "stereo_iacc_mid": signal_hygiene["stereo"]["cand_iacc_mid_0_5_4k"],
        "stereo_side_over_mid_db": signal_hygiene["stereo"]["cand_side_over_mid_db"],
        "attack_ultrasonic_ratio_db": signal_hygiene["attack_ultrasonic_ratio_db"]["cand"],
    }
    if ref is not None:
        summary.update(
            {
                "gain_matched_db": report["loudness_matching"]["gain_applied_db"],
                "mr_stft_mae_db_raw": report["distance_raw"]["mr_stft"]["mean_log_magnitude_mae_db"],
                "mr_stft_mae_db_matched": report["distance_loudness_matched"]["mr_stft"][
                    "mean_log_magnitude_mae_db"
                ],
                "mr_stft_sc_raw": report["distance_raw"]["mr_stft"]["mean_spectral_convergence"],
                "mr_stft_sc_matched": report["distance_loudness_matched"]["mr_stft"][
                    "mean_spectral_convergence"
                ],
                "erb_24_mae_db_raw": report["distance_raw"]["erb_24band"]["erb_mae_db"],
                "erb_24_mae_db_matched": report["distance_loudness_matched"]["erb_24band"][
                    "erb_mae_db"
                ],
                "erb_24_active_mae_db_matched": report["distance_loudness_matched"]["erb_24band"][
                    "erb_active_mae_db"
                ],
                "octave_10_mae_db_raw": report["distance_raw"]["octave_10band"]["mae_db"],
                "octave_10_mae_db_matched": report["distance_loudness_matched"]["octave_10band"][
                    "mae_db"
                ],
                "centroid_bloom_ratio_ref": timbre["spectral_bloom"]["reference"][
                    "centroid_bloom_ratio"
                ],
            }
        )
    if "midi_onsets" in onsets:
        mo = onsets["midi_onsets"]
        summary.update(
            {
                "onset_recall": mo["onset_recall_rate"],
                "onset_timing_mae_ms": mo["onset_timing_mae_ms"],
                "velocity_rank_corr": mo["velocity_to_onset_rank_correlation"],
            }
        )
    report["summary"] = summary
    return report


def run_self_test() -> None:
    """Deterministic falsification self-test verifying identity, gain, tuning, timing, artifacts, bloom."""
    sr = 48000
    dur = 2.0
    t = np.arange(int(sr * dur)) / sr

    def synth_phrase(detune_cents: float = 0.0, delay_s: float = 0.0, gain: float = 1.0) -> np.ndarray:
        y = np.zeros_like(t)
        notes = [(0.10, 60, 60), (0.60, 64, 90), (1.10, 67, 120)]
        for t0, m, vel in notes:
            ts = t0 + delay_s
            mask = (t >= ts) & (t < ts + 0.45)
            dt = t[mask] - ts
            f0 = midi_to_hz(m) * (2.0 ** (detune_cents / 1200.0))
            amp = (vel / 127.0) * 0.25 * gain
            env = np.minimum(dt / 0.005, 1.0) * np.exp(-dt * 4.0)
            sig = np.zeros_like(dt)
            for h in range(1, 6):
                sig += (1.0 / h) * np.sin(2.0 * math.pi * f0 * h * dt)
            y[mask] += amp * env * sig
        return y

    def write_test_midi(path: pathlib.Path) -> None:
        mid = mido.MidiFile(ticks_per_beat=480)
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        tr.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM => 960 ticks/s
        events = []
        for t0, m, vel in [(0.10, 60, 60), (0.60, 64, 90), (1.10, 67, 120)]:
            events.append((int(round(t0 * 960)), mido.Message("note_on", note=m, velocity=vel)))
            events.append((int(round((t0 + 0.40) * 960)), mido.Message("note_off", note=m, velocity=0)))
        events.sort(key=lambda x: x[0])
        prev = 0
        for tk, msg in events:
            msg.time = tk - prev
            tr.append(msg)
            prev = tk
        mid.save(str(path))

    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        midi_p = tmp / "test.mid"
        write_test_midi(midi_p)

        ref_y = synth_phrase()
        ref_p = tmp / "ref.wav"
        sf.write(str(ref_p), ref_y, sr, subtype="PCM_24")

        # 1. Identity test -> 0 dB error, recall 1.0, tuning ~0 cents, velocity rho 1.0
        r_id = evaluate(ref_p, ref_p, midi_p, "pitched")
        s_id = r_id["summary"]
        assert s_id["mr_stft_mae_db_raw"] == 0.0, f"Identity MR-STFT raw != 0: {s_id}"
        assert s_id["mr_stft_mae_db_matched"] == 0.0, f"Identity MR-STFT matched != 0: {s_id}"
        assert s_id["erb_24_mae_db_raw"] == 0.0, f"Identity ERB != 0: {s_id}"
        assert s_id["octave_10_mae_db_raw"] == 0.0, f"Identity 10-band != 0: {s_id}"
        assert s_id["chroma_cosine"] > 0.999, f"Identity chroma < 0.999: {s_id}"
        assert s_id["pitch_cent_error_p90"] < 3.0, f"Identity pitch error too high: {s_id}"
        assert s_id["onset_recall"] == 1.0, f"Identity onset recall != 1.0: {s_id}"
        assert s_id["onset_timing_mae_ms"] < 6.0, f"Identity onset timing > 6ms: {s_id}"
        assert s_id["velocity_rank_corr"] > 0.99, f"Identity velocity corr != 1.0: {s_id}"
        assert s_id["dc_gate_pass"] and s_id["ultrasonic_gate_pass"], f"Identity artifact gate failed"

        # 2. Level-offset (-6 dB) -> raw shows ~6 dB error, loudness-matched recovers ~0 dB
        quiet_p = tmp / "quiet.wav"
        sf.write(str(quiet_p), synth_phrase(gain=0.5), sr, subtype="PCM_24")
        r_q = evaluate(quiet_p, ref_p, midi_p, "pitched")
        s_q = r_q["summary"]
        assert abs(s_q["gain_matched_db"] - 6.02) < 0.15, f"Expected +6 dB match gain: {s_q}"
        assert s_q["octave_10_mae_db_raw"] > 5.5, f"Raw 10-band should catch -6dB offset: {s_q}"
        assert s_q["octave_10_mae_db_matched"] < 0.1, f"Matched 10-band should be ~0 dB: {s_q}"
        assert s_q["erb_24_active_mae_db_matched"] < 0.1, f"Matched ERB should be ~0 dB: {s_q}"

        # 3. Detuned (+30 cents) -> fails tuning gate (> 15 cents)
        det_p = tmp / "detuned.wav"
        sf.write(str(det_p), synth_phrase(detune_cents=30.0), sr, subtype="PCM_24")
        r_d = evaluate(det_p, ref_p, midi_p, "pitched")
        assert r_d["pitch_fidelity"]["pitch_cent_error_p90"] > 25.0, f"Detuned not caught: {r_d['pitch_fidelity']}"
        assert r_d["pitch_fidelity"]["tuning_gate_pass"] is False

        # 4. Time-shifted (+40 ms) + noise -> degrades MR-STFT and onset timing MAE
        rng = np.random.default_rng(42)
        shift_p = tmp / "shifted_noisy.wav"
        sf.write(
            str(shift_p),
            synth_phrase(delay_s=0.040) + rng.normal(0.0, 0.02, size=len(t)),
            sr,
            subtype="PCM_24",
        )
        r_s = evaluate(shift_p, ref_p, midi_p, "pitched")
        assert r_s["summary"]["mr_stft_mae_db_matched"] > 5.0
        assert r_s["summary"]["onset_timing_mae_ms"] > 25.0

        # 5. DC + 20 kHz ultrasonic contamination -> fails artifact gates
        bad_p = tmp / "artifacts.wav"
        sf.write(
            str(bad_p),
            ref_y + 0.05 + 0.08 * np.sin(2.0 * math.pi * 20000.0 * t),
            sr,
            subtype="PCM_24",
        )
        r_b = evaluate(bad_p, ref_p, midi_p, "pitched")
        assert r_b["artifacts"]["dc_gate_pass"] is False
        assert r_b["artifacts"]["ultrasonic_gate_pass"] is False

        # 6. Percussive spectral bloom test (low-freq attack -> blooming 3.5 kHz shimmer at 200..500ms)
        gong_y = np.zeros_like(t)
        m_g = t >= 0.10
        dt_g = t[m_g] - 0.10
        low_env = np.exp(-dt_g * 3.0)
        bloom_env = np.clip((dt_g - 0.05) / 0.25, 0.0, 1.0) * np.exp(-dt_g * 1.5)
        gong_y[m_g] = 0.25 * low_env * np.sin(2.0 * math.pi * 180.0 * dt_g) + 0.20 * bloom_env * (
            np.sin(2.0 * math.pi * 3200.0 * dt_g) + np.sin(2.0 * math.pi * 4700.0 * dt_g)
        )
        gong_p = tmp / "gong.wav"
        sf.write(str(gong_p), gong_y, sr, subtype="PCM_24")
        r_g = evaluate(gong_p, gong_p, None, "percussive")
        blm = r_g["timbre_evolution"]["spectral_bloom"]["candidate"]
        assert blm["centroid_bloom_ratio"] is not None and blm["centroid_bloom_ratio"] > 3.0, (
            f"Expected strong upward bloom ratio > 3.0: {blm}"
        )
        assert blm["hf_bloom_db"] is not None and blm["hf_bloom_db"] > 6.0

    print("SELF_TEST_PASSED: identity, gain-match, detune, shift+noise, DC/ultrasonic, percussive bloom all verified.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Amphion canonical objective acoustic evaluator.")
    parser.add_argument("--candidate", type=pathlib.Path, help="Candidate WAV/audio file")
    parser.add_argument("--reference", type=pathlib.Path, default=None, help="Master reference WAV/audio file")
    parser.add_argument("--midi", type=pathlib.Path, default=None, help="Aligned MIDI score (.mid)")
    parser.add_argument(
        "--mode",
        choices=["pitched", "percussive"],
        default="pitched",
        help="Evaluation mode (pitched applies 12-TET tuning/chroma gates; percussive focuses on spectral/onset/bloom)",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Output JSON report path")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic falsification self-tests")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.candidate is None:
        parser.error("--candidate is required unless --self-test is specified")

    report = evaluate(args.candidate, args.reference, args.midi, args.mode)
    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload)
    else:
        sys.stdout.write(payload)


if __name__ == "__main__":
    main()
