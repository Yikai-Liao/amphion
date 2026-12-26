#!/usr/bin/env python3
"""
Amphion Multi-Faceted Acoustic Audit, Gate-0 Score Alignment, Diverse Objective
Metrics & 6-Panel Visual Differential Analysis Pipeline.

CLI Examples:
  # Full audit (Gate-0 + all renders + 6-panel visual diffs) for one instrument:
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 benchmarks/.venv/bin/python \
      scripts/audit_instrument.py benchmarks/aerophones/clarinet

  # Fast Gate-0 alignment sweep across all 10 non-piano instruments:
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 benchmarks/.venv/bin/python \
      scripts/audit_instrument.py --all --gate0-only

  # Fast author-iteration audit for a single new Amphion render:
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 benchmarks/.venv/bin/python \
      scripts/audit_instrument.py benchmarks/membranophones/snare_drum \
      --only-candidate benchmarks/membranophones/snare_drum/renders/amphion_snare_sota.wav
"""

from __future__ import annotations

import os

# Enforce ultra-safe CPU-only anti-freeze thread caps before heavy numerical imports
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import json
import math
import pathlib
import sys
import warnings
from dataclasses import dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import mido
import numpy as np
from scipy import signal, stats

# Reuse canonical metric definitions from benchmarks/eval_acoustics.py
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BENCHMARKS_DIR = REPO_ROOT / "benchmarks"
if str(BENCHMARKS_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARKS_DIR))

import eval_acoustics as ea  # noqa: E402
import librosa  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ALL_NON_PIANO_INSTRUMENTS = [
    "aerophones/clarinet",
    "aerophones/concert_flute",
    "aerophones/trumpet",
    "chordophones/bowed_cello",
    "chordophones/classical_guitar",
    "chordophones/erhu",
    "chordophones/violin",
    "membranophones/snare_drum",
    "membranophones/timpani",
    "idiophones/bronze_gong",
    "idiophones/marimba",
]

SIX_BANDS: list[tuple[str, str, float, float]] = [
    ("sub", "Sub\n20-80Hz", 20.0, 80.0),
    ("bass", "Bass\n80-250Hz", 80.0, 250.0),
    ("low_mid", "LowMid\n250-800Hz", 250.0, 800.0),
    ("mid", "Mid\n0.8-2.5k", 800.0, 2500.0),
    ("presence", "Pres/Wire\n2.5-8k", 2500.0, 8000.0),
    ("air", "Air\n8-16k", 8000.0, 16000.0),
]

PITCH_CLASS_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


@dataclass
class MidiEventNote:
    start: float
    end: float
    note: int
    velocity: int
    channel: int


@dataclass
class ParsedMidi:
    notes: list[MidiEventNote]
    pitchwheels: list[tuple[float, int, float]]  # (time_s, channel, semitones)
    bend_range_by_channel: dict[int, float]
    duration_s: float
    same_pitch_overlaps: int = 0

    def pitch_offset_at(self, t: float, channel: int) -> float:
        """Latest pitch-bend offset in semitones on `channel` at time `t`."""
        offset = 0.0
        for pt, ch, semi in self.pitchwheels:
            if pt > t:
                break
            if ch == channel:
                offset = semi
        return offset

    def to_ea_notes(self) -> list[ea.ScoreNote]:
        return [
            ea.ScoreNote(
                seconds=n.start,
                end=n.end,
                note=n.note,
                velocity=n.velocity,
                channel=n.channel,
            )
            for n in self.notes
        ]


def midi_note_name(midi: int) -> str:
    octave = (midi // 12) - 1
    return f"{PITCH_CLASS_NAMES[midi % 12]}{octave}"


def detect_instrument_mode(inst_dir: pathlib.Path, parsed_midi: ParsedMidi | None) -> str:
    """
    Classify instrument into:
      - 'percussive': unpitched percussion (snare_drum, bronze_gong)
      - 'pitched_perc': pitched percussion (timpani)
      - 'pitched': melodic/harmonic instruments (winds, strings, marimba)
    """
    slug = inst_dir.name.lower()
    if slug in ("snare_drum", "bronze_gong"):
        return "percussive"
    if slug == "timpani":
        return "pitched_perc"
    if parsed_midi is not None and parsed_midi.notes:
        unique_pitches = {n.note for n in parsed_midi.notes}
        channels = {n.channel for n in parsed_midi.notes}
        if channels == {9} or len(unique_pitches) <= 1:
            return "percussive"
    return "pitched"


def parse_midi_full(midi_path: pathlib.Path, max_duration_s: float) -> ParsedMidi:
    """Parse SMF respecting tempo map, CC64 sustain, and 14-bit pitchwheel + RPN bend range."""
    mid = mido.MidiFile(str(midi_path))
    merged = mido.merge_tracks(mid.tracks)
    tpb = mid.ticks_per_beat
    tempo = 500000
    t_sec = 0.0

    notes: list[MidiEventNote] = []
    held: list[bool] = []
    pedal = [False] * 16
    rpn_msb = [127] * 16
    rpn_lsb = [127] * 16
    bend_range: dict[int, float] = {ch: 2.0 for ch in range(16)}
    pitchwheels: list[tuple[float, int, float]] = []
    same_pitch_overlaps = 0

    for msg in merged:
        if msg.time > 0:
            t_sec += mido.tick2second(msg.time, tpb, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            ch = int(msg.channel)
            for prev in notes:
                if prev.channel == ch and prev.note == msg.note and math.isinf(prev.end):
                    prev.end = t_sec
                    same_pitch_overlaps += 1
            notes.append(
                MidiEventNote(
                    start=t_sec,
                    end=math.inf,
                    note=int(msg.note),
                    velocity=int(msg.velocity),
                    channel=ch,
                )
            )
            held.append(True)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            ch = int(msg.channel)
            for idx, prev in enumerate(notes):
                if prev.channel == ch and prev.note == msg.note and math.isinf(prev.end):
                    held[idx] = False
                    if not pedal[ch]:
                        prev.end = t_sec
        elif msg.type == "control_change":
            ch = int(msg.channel)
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
            elif msg.control == 101:
                rpn_msb[ch] = msg.value
            elif msg.control == 100:
                rpn_lsb[ch] = msg.value
            elif msg.control == 6 and rpn_msb[ch] == 0 and rpn_lsb[ch] == 0:
                bend_range[ch] = float(msg.value)
        elif msg.type == "pitchwheel":
            ch = int(msg.channel)
            semi = (msg.pitch / 8192.0) * bend_range[ch]
            pitchwheels.append((t_sec, ch, semi))

    for n in notes:
        if math.isinf(n.end):
            n.end = min(max_duration_s, max(t_sec, n.start + 0.1))
        else:
            n.end = min(n.end, max(max_duration_s, n.start + 0.02))

    return ParsedMidi(
        notes=notes,
        pitchwheels=pitchwheels,
        bend_range_by_channel=bend_range,
        duration_s=t_sec,
        same_pitch_overlaps=same_pitch_overlaps,
    )


def synthesize_midi_harmonic_template(
    parsed: ParsedMidi,
    sr: int,
    duration_s: float,
    n_harmonics: int = 6,
) -> np.ndarray:
    """
    Synthesize a clean phase-continuous multi-harmonic audio template from `score.mid`
    (including pitchwheel trajectories) for pitchgram/chroma alignment checks.
    """
    n_samples = max(1, int(round(duration_s * sr)))
    y = np.zeros(n_samples, dtype=np.float64)

    # Pre-group pitchwheel events by channel for fast lookup
    pw_by_ch: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for ch in range(16):
        evs = [(t, s) for t, c, s in parsed.pitchwheels if c == ch]
        if evs:
            ts = np.array([e[0] for e in evs], dtype=np.float64)
            ss = np.array([e[1] for e in evs], dtype=np.float64)
            pw_by_ch[ch] = (ts, ss)

    for note in parsed.notes:
        i0 = max(0, int(round(note.start * sr)))
        i1 = min(n_samples, int(round(note.end * sr)))
        if i1 <= i0 + 8:
            i1 = min(n_samples, i0 + max(16, int(0.06 * sr)))
        if i1 <= i0:
            continue

        length = i1 - i0
        t_rel = np.arange(length, dtype=np.float64) / sr
        t_abs = note.start + t_rel

        if note.channel in pw_by_ch:
            pw_t, pw_s = pw_by_ch[note.channel]
            idx = np.searchsorted(pw_t, t_abs, side="right") - 1
            semi = np.where(idx >= 0, pw_s[np.maximum(idx, 0)], 0.0)
            freq = 440.0 * np.power(2.0, ((note.note + semi) - 69.0) / 12.0)
            phase = 2.0 * math.pi * np.cumsum(freq) / sr
        else:
            f0 = ea.midi_to_hz(note.note)
            phase = 2.0 * math.pi * f0 * t_rel

        amp = (note.velocity / 127.0) ** 1.2
        att_n = min(length // 2, max(1, int(0.005 * sr)))
        rel_n = min(length // 2, max(1, int(0.010 * sr)))
        env = np.ones(length, dtype=np.float64)
        env[:att_n] = np.linspace(0.0, 1.0, att_n)
        env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)

        sig = np.zeros(length, dtype=np.float64)
        base_f0 = ea.midi_to_hz(note.note)
        for h in range(1, n_harmonics + 1):
            if base_f0 * h < sr * 0.45:
                sig += (1.0 / (h ** 0.85)) * np.sin(h * phase)

        y[i0:i1] += amp * env * sig

    mx = float(np.max(np.abs(y)))
    if mx > 1e-12:
        y /= mx
    return y


def compute_log_spectrogram_db(
    mono: np.ndarray,
    sr: int,
    n_fft: int = 4096,
    hop_length: int = 512,
    total_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (times_s, freqs_hz, power_db) using centered Hann STFT."""
    t_len = len(mono) if total_len is None else total_len
    power = ea.centered_stft_power(mono, n_fft, hop_length, t_len)  # (T, F)
    db = 10.0 * np.log10(np.maximum(power, 1e-12))
    times = np.arange(power.shape[0], dtype=np.float64) * (hop_length / sr)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return times, freqs, db.T  # (F, T)


def extract_f0_pyin_fast(
    mono: np.ndarray,
    sr: int,
    fmin: float = 40.0,
    fmax: float = 2200.0,
    hop_s: float = 0.016,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast pYIN F0 tracking downsampled to 16 kHz. Returns (times_s, f0_hz_with_nan, voiced_prob)."""
    target_sr = 16000
    if sr != target_sr:
        y16 = signal.resample_poly(mono, target_sr // math.gcd(sr, target_sr), sr // math.gcd(sr, target_sr))
    else:
        y16 = mono
    hop = max(64, int(round(target_sr * hop_s)))
    frame_len = 2048
    fmin_clamped = max(32.0, float(fmin))
    fmax_clamped = min(target_sr * 0.45, max(fmin_clamped * 2.0, float(fmax)))
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y16.astype(np.float32),
        fmin=fmin_clamped,
        fmax=fmax_clamped,
        sr=target_sr,
        frame_length=frame_len,
        hop_length=hop,
    )
    times = librosa.frames_to_time(np.arange(len(f0)), sr=target_sr, hop_length=hop)
    f0_clean = np.where(voiced_flag & np.isfinite(f0), f0, np.nan)
    return times, f0_clean, voiced_prob


def compute_semitone_pitchgram(
    power_tf: np.ndarray,
    freqs: np.ndarray,
    midi_lo: int = 24,
    midi_hi: int = 108,
) -> np.ndarray:
    """Project STFT power (T, F) into 85 semitone bins [midi_lo .. midi_hi]. Returns (T, n_midi)."""
    n_midi = midi_hi - midi_lo + 1
    out = np.zeros((power_tf.shape[0], n_midi), dtype=np.float64)
    for idx, m in enumerate(range(midi_lo, midi_hi + 1)):
        f_lo = ea.midi_to_hz(m - 0.5)
        f_hi = ea.midi_to_hz(m + 0.5)
        mask = (freqs >= f_lo) & (freqs < f_hi)
        if np.any(mask):
            out[:, idx] = np.sum(power_tf[:, mask], axis=1)
    # Log compression stabilizes bright vs warm harmonic balances
    return np.log1p(1e6 * out)


def pitchgram_to_chroma(pg: np.ndarray, midi_lo: int = 24) -> np.ndarray:
    """Fold (T, n_midi) pitchgram into 12-bin chroma (T, 12)."""
    ch = np.zeros((pg.shape[0], 12), dtype=np.float64)
    for idx in range(pg.shape[1]):
        pc = (midi_lo + idx) % 12
        ch[:, pc] += pg[:, idx]
    return ch


def frame_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between (T, D) arrays."""
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = na * nb
    sim = np.zeros(len(na), dtype=np.float64)
    valid = denom > 1e-12
    sim[valid] = np.sum(a[valid] * b[valid], axis=1) / denom[valid]
    return np.clip(sim, 0.0, 1.0)


def compute_rms_envelope(mono: np.ndarray, sr: int, hop_s: float = 0.010, win_s: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-aligned RMS envelope (linear) at hop_s."""
    hop = max(1, int(round(sr * hop_s)))
    win = max(hop, int(round(sr * win_s)))
    half = win // 2
    padded = np.pad(mono, (half, half), mode="constant")
    n_frames = max(1, (len(mono) + hop - 1) // hop)
    starts = np.arange(n_frames) * hop
    rms = np.zeros(n_frames, dtype=np.float64)
    for i, s in enumerate(starts):
        seg = padded[s : s + win]
        rms[i] = math.sqrt(float(np.mean(seg * seg))) if seg.size > 0 else 0.0
    times = starts / sr
    return times, rms


def compute_onset_xcorr_lag_ms(
    master_env: np.ndarray,
    midi_env: np.ndarray,
    hop_s: float,
    max_lag_s: float = 2.0,
) -> tuple[float, float, float]:
    """
    Cross-correlate master onset envelope vs MIDI onset impulse curve.
    Positive lag means master audio events occur LATER than MIDI timestamps.
    Returns (best_lag_ms, best_corr, zero_lag_corr).
    """
    n = min(len(master_env), len(midi_env))
    if n < 10:
        return 0.0, 0.0, 0.0
    a = master_env[:n].astype(np.float64)
    b = midi_env[:n].astype(np.float64)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0, 0.0, 0.0
    a = (a - np.mean(a)) / np.std(a)
    b = (b - np.mean(b)) / np.std(b)
    max_lag = min(n // 2, int(round(max_lag_s / hop_s)))
    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.zeros(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        if lag >= 0:
            corrs[idx] = float(np.dot(a[lag:], b[: n - lag])) / max(1, n - lag)
        else:
            corrs[idx] = float(np.dot(a[: n + lag], b[-lag:])) / max(1, n + lag)
    best_i = int(np.argmax(corrs))
    zero_i = max_lag
    return float(lags[best_i] * hop_s * 1000.0), float(corrs[best_i]), float(corrs[zero_i])


# ---------------------------------------------------------------------------
# PART A: GATE-0 SCORE-TO-MASTER ALIGNMENT AUDIT
# ---------------------------------------------------------------------------


def run_gate0_audit(
    inst_dir: pathlib.Path,
    master: ea.AudioData,
    parsed_midi: ParsedMidi,
    mode: str,
    out_dir: pathlib.Path,
    make_plot: bool = True,
) -> dict[str, Any]:
    """Run comprehensive Gate-0 score.mid vs master.wav alignment audit."""
    sr = master.sr
    mono = master.mono
    dur = len(mono) / sr
    notes = parsed_midi.notes

    # Band-clean copy for Gate-0 active/chroma/onset analysis (strips sub-instrument studio HVAC rumble!)
    min_note_hz = ea.midi_to_hz(min(n.note for n in notes)) if notes else 60.0
    hpf_hz = 0.0
    if mode in ("pitched", "pitched_perc") and min_note_hz > 85.0:
        hpf_hz = min(220.0, max(55.0, min_note_hz * 0.72))
        sos_hp = signal.butter(4, hpf_hz, btype="highpass", fs=sr, output="sos")
        mono_clean = signal.sosfiltfilt(sos_hp, mono)
    else:
        mono_clean = mono

    # 1. Time coverage & active-audio overlap (computed on HVAC-cleaned signal)
    rms_t, rms_lin = compute_rms_envelope(mono_clean, sr, hop_s=0.020, win_s=0.040)
    rms_db = 20.0 * np.log10(np.maximum(rms_lin, 1e-9))
    peak_rms_db = float(np.max(rms_db)) if rms_db.size else -90.0
    active_audio = rms_db > (peak_rms_db - 28.0)
    active_audio_duty_cycle = float(np.mean(active_audio)) if active_audio.size else 0.0

    # MIDI coverage mask on same 20 ms grid (with 80ms pre-buffer and natural ring tail)
    tail_pad = 0.65 if mode in ("percussive", "pitched_perc") else 0.45
    midi_cov = np.zeros_like(rms_t, dtype=bool)
    midi_strict = np.zeros_like(rms_t, dtype=bool)
    for n in notes:
        midi_cov |= (rms_t >= n.start - 0.08) & (rms_t <= n.end + tail_pad)
        midi_strict |= (rms_t >= n.start) & (rms_t <= max(n.end, n.start + 0.04))

    uncovered_audio_frac = (
        float(np.sum(active_audio & (~midi_cov)) / np.sum(active_audio))
        if np.any(active_audio)
        else 0.0
    )
    silent_midi_frac = (
        float(np.sum(midi_strict & (rms_db < peak_rms_db - 40.0)) / np.sum(midi_strict))
        if np.any(midi_strict)
        else 0.0
    )

    first_note_s = min((n.start for n in notes), default=0.0)
    last_note_end_s = max((n.end for n in notes), default=0.0)
    last_note_start_s = max((n.start for n in notes), default=0.0)
    active_audio_times = rms_t[active_audio]
    audio_active_start_s = float(active_audio_times[0]) if active_audio_times.size else 0.0
    audio_active_end_s = float(active_audio_times[-1]) if active_audio_times.size else dur
    audio_active_span = max(0.01, audio_active_end_s - audio_active_start_s)
    midi_span = max(0.0, last_note_end_s - first_note_s)
    time_coverage_ratio = midi_span / audio_active_span

    # Half-clip HF/LF spectral balance jump (detects sudden percussion/accompaniment entry mid-recording!)
    # Guarded by median MIDI pitch stability so ascending solo passages (e.g. violin E4->E6) don't false-trigger.
    half_idx = len(mono) // 2
    half_t = dur * 0.5
    hf_lf_jump_db = 0.0
    half_pitch_shift_st = 0.0
    if notes:
        p_h1 = [n.note for n in notes if n.start < half_t]
        p_h2 = [n.note for n in notes if n.start >= half_t]
        if p_h1 and p_h2:
            half_pitch_shift_st = abs(float(np.median(p_h2)) - float(np.median(p_h1)))
    if half_idx > 4096:
        ratios_h = []
        for seg_h in (mono[:half_idx], mono[half_idx:]):
            sp_h = np.abs(np.fft.rfft(seg_h * np.hanning(len(seg_h)))) ** 2
            fr_h = np.fft.rfftfreq(len(seg_h), 1.0 / sr)
            e_lo = float(np.sum(sp_h[(fr_h >= 80.0) & (fr_h < 1000.0)]))
            e_hi = float(np.sum(sp_h[(fr_h >= 2000.0) & (fr_h < 12000.0)]))
            ratios_h.append(10.0 * math.log10(max(e_hi, 1e-20) / max(e_lo, 1e-20)))
        hf_lf_jump_db = abs(ratios_h[1] - ratios_h[0])

    # 2. Onset alignment (bidirectional: MIDI->Master AND Master->MIDI + lag cross-correlation)
    hop_o = max(1, int(round(sr * 0.005)))
    hop_o_s = hop_o / sr
    master_onset_env = librosa.onset.onset_strength(
        y=mono_clean.astype(np.float32), sr=sr, hop_length=hop_o
    ).astype(np.float64)
    n_o = len(master_onset_env)
    onset_times_grid = np.arange(n_o, dtype=np.float64) * hop_o_s

    # Build smoothed MIDI onset impulse curve
    midi_imp = np.zeros(n_o, dtype=np.float64)
    distinct_midi_onsets = sorted({round(n.start, 4) for n in notes})
    for n in notes:
        idx = int(round(n.start / hop_o_s))
        if 0 <= idx < n_o:
            midi_imp[idx] += n.velocity / 127.0
    k_sigma = max(1.0, 0.010 / hop_o_s)
    k_half = int(round(3 * k_sigma))
    kx = np.arange(-k_half, k_half + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / k_sigma) ** 2)
    midi_onset_env = np.convolve(midi_imp, kern, mode="same")

    global_lag_ms, global_xcorr_peak, global_xcorr_zero = compute_onset_xcorr_lag_ms(
        master_onset_env, midi_onset_env, hop_o_s, max_lag_s=2.0
    )

    # Detected audio onsets (sensitive enough to catch musical notes, ignoring floor noise)
    master_peaks_idx = librosa.onset.onset_detect(
        onset_envelope=master_onset_env,
        sr=sr,
        hop_length=hop_o,
        backtrack=False,
        delta=0.10 * float(np.percentile(master_onset_env, 95)) if n_o > 0 else 0.1,
        wait=max(1, int(round(0.030 / hop_o_s))),
    )
    master_peaks_t = master_peaks_idx * hop_o_s

    # Match MIDI onsets -> master onset peaks within +-65 ms
    tol_s = 0.065
    m2a_matched_errs_ms: list[float] = []
    m2a_signed_ms: list[float] = []
    used_audio: set[int] = set()
    for tm in distinct_midi_onsets:
        best_j = None
        best_abs = tol_s
        best_signed = 0.0
        for j, ta in enumerate(master_peaks_t):
            if j in used_audio:
                continue
            d = float(ta - tm)
            if abs(d) <= best_abs:
                best_abs = abs(d)
                best_signed = d
                best_j = j
        if best_j is not None:
            used_audio.add(best_j)
            m2a_matched_errs_ms.append(best_abs * 1000.0)
            m2a_signed_ms.append(best_signed * 1000.0)

    # Also run eval_acoustics MIDI onset recall (harmonic/flux detector)
    ea_notes = parsed_midi.to_ea_notes()
    ea_mode = "percussive" if mode == "percussive" else "pitched"
    ea_onsets = ea.compute_onset_metrics(mono, sr, None, ea_notes, ea_mode)
    ea_midi_onsets = ea_onsets.get("midi_onsets", {})

    midi_to_master_peak_recall = (
        len(m2a_matched_errs_ms) / len(distinct_midi_onsets) if distinct_midi_onsets else 0.0
    )
    master_to_midi_recall = (
        len(used_audio) / len(master_peaks_t) if len(master_peaks_t) > 0 else 0.0
    )
    onset_timing_mae_ms = float(np.mean(m2a_matched_errs_ms)) if m2a_matched_errs_ms else None
    onset_timing_bias_ms = float(np.mean(m2a_signed_ms)) if m2a_signed_ms else None

    # 3. Synthesized harmonic template vs Master (Pitchgram + Chroma + Transposition/Octave scan)
    stft_n = 4096
    stft_hop = 512
    master_power_tf = ea.centered_stft_power(mono, stft_n, stft_hop, len(mono))
    master_clean_power_tf = (
        ea.centered_stft_power(mono_clean, stft_n, stft_hop, len(mono))
        if hpf_hz > 0.0
        else master_power_tf
    )
    stft_freqs = np.fft.rfftfreq(stft_n, 1.0 / sr)
    stft_times = np.arange(master_power_tf.shape[0], dtype=np.float64) * (stft_hop / sr)
    master_db_ft = 10.0 * np.log10(np.maximum(master_power_tf.T, 1e-12))

    chroma_curve_t = stft_times
    chroma_curve = np.zeros(len(stft_times), dtype=np.float64)
    chroma_active_mask = np.zeros(len(stft_times), dtype=bool)
    both_active = np.zeros(len(stft_times), dtype=bool)

    pitch_diag: dict[str, Any] = {}
    f0_t = np.array([], dtype=np.float64)
    f0_hz = np.array([], dtype=np.float64)
    midi_contour_hz = np.array([], dtype=np.float64)

    if mode in ("pitched", "pitched_perc") and notes:
        template_wav = synthesize_midi_harmonic_template(parsed_midi, sr, dur, n_harmonics=6)
        tmpl_power_tf = ea.centered_stft_power(template_wav, stft_n, stft_hop, len(mono))

        pg_master = compute_semitone_pitchgram(master_clean_power_tf, stft_freqs, 24, 108)
        pg_tmpl = compute_semitone_pitchgram(tmpl_power_tf, stft_freqs, 24, 108)
        ch_master = pitchgram_to_chroma(pg_master, 24)
        ch_tmpl = pitchgram_to_chroma(pg_tmpl, 24)

        e_master = np.sum(master_clean_power_tf, axis=1)
        e_tmpl = np.sum(tmpl_power_tf, axis=1)
        m_thresh = max(1e-8, float(np.max(e_master)) * 1e-3)
        t_thresh = max(1e-8, float(np.max(e_tmpl)) * 1e-4)
        chroma_active_mask = (e_master > m_thresh) | (e_tmpl > t_thresh)
        both_active = (e_master > m_thresh) & (e_tmpl > t_thresh)

        chroma_curve = frame_cosine_similarity(ch_master, ch_tmpl)
        chroma_mean_all_active = (
            float(np.mean(chroma_curve[chroma_active_mask])) if np.any(chroma_active_mask) else 0.0
        )
        chroma_mean_both_active = (
            float(np.mean(chroma_curve[both_active])) if np.any(both_active) else 0.0
        )
        chroma_median_active = (
            float(np.median(chroma_curve[chroma_active_mask])) if np.any(chroma_active_mask) else 0.0
        )

        # Scan all 12 pitch-class shifts (-6..+5) for transposition detection
        chroma_shift_scores: dict[int, float] = {}
        for sh in range(-6, 6):
            shifted = np.roll(ch_tmpl, sh, axis=1)
            s_vec = frame_cosine_similarity(ch_master, shifted)
            chroma_shift_scores[sh] = (
                float(np.mean(s_vec[both_active])) if np.any(both_active) else 0.0
            )
        best_pc_shift = max(chroma_shift_scores, key=lambda k: chroma_shift_scores[k])
        best_pc_chroma = chroma_shift_scores[best_pc_shift]
        pc_gain = best_pc_chroma - chroma_shift_scores[0]

        # Scan semitone pitchgram shifts (-12..+12) to separate octave vs transposition
        pg_shift_scores: dict[int, float] = {}
        for sh in range(-12, 13):
            if sh > 0:
                shifted_pg = np.pad(pg_tmpl[:, :-sh], ((0, 0), (sh, 0)), mode="constant")
            elif sh < 0:
                shifted_pg = np.pad(pg_tmpl[:, -sh:], ((0, 0), (0, -sh)), mode="constant")
            else:
                shifted_pg = pg_tmpl
            s_pg = frame_cosine_similarity(pg_master, shifted_pg)
            pg_shift_scores[sh] = float(np.mean(s_pg[both_active])) if np.any(both_active) else 0.0
        best_semi_shift = max(pg_shift_scores, key=lambda k: pg_shift_scores[k])
        best_semi_pg = pg_shift_scores[best_semi_shift]
        semi_pg_gain = best_semi_pg - pg_shift_scores[0]

        # Also get canonical eval_acoustics score_chroma for direct comparison
        ea_pitch = ea.compute_pitch_fidelity(mono, sr, None, ea_notes, "pitched")

        # Track master F0 via fast pYIN (on HVAC-cleaned signal)
        pitches = [n.note for n in notes]
        fmin_track = max(35.0, ea.midi_to_hz(max(24, min(pitches) - 14)))
        fmax_track = min(2800.0, ea.midi_to_hz(min(104, max(pitches) + 14)))
        f0_t, f0_hz, _ = extract_f0_pyin_fast(mono_clean, sr, fmin=fmin_track, fmax=fmax_track, hop_s=0.016)

        # Build MIDI expected F0 contour at f0_t (nearest active note for polyphony, NaN when silent)
        midi_contour_hz = np.full_like(f0_t, np.nan)
        signed_cents_list: list[float] = []
        abs_cents_list: list[float] = []
        octave_folded_abs_cents: list[float] = []
        poly_note_frames = 0
        voiced_overlap_frames = 0

        for i, t_cur in enumerate(f0_t):
            active_n = [n for n in notes if n.start <= t_cur <= n.end]
            if not active_n:
                continue
            if len(active_n) > 1:
                poly_note_frames += 1
            cand_f0s = [
                ea.midi_to_hz(n.note + parsed_midi.pitch_offset_at(float(t_cur), n.channel))
                for n in active_n
            ]
            # Nominal contour: highest-velocity / latest active note
            midi_contour_hz[i] = cand_f0s[-1]

            if np.isfinite(f0_hz[i]) and f0_hz[i] > 0:
                voiced_overlap_frames += 1
                diffs = [1200.0 * math.log2(float(f0_hz[i]) / cf) for cf in cand_f0s]
                best_diff = min(diffs, key=abs)
                signed_cents_list.append(best_diff)
                abs_cents_list.append(abs(best_diff))
                # Fold to [-600, 600] to check pitch class ignoring octave
                folded = ((best_diff + 600.0) % 1200.0) - 600.0
                octave_folded_abs_cents.append(abs(folded))

        f0_abs_med = float(np.median(abs_cents_list)) if abs_cents_list else None
        f0_abs_p90 = float(np.percentile(abs_cents_list, 90)) if abs_cents_list else None
        f0_signed_med = float(np.median(signed_cents_list)) if signed_cents_list else None
        f0_within_50c = (
            float(np.mean(np.array(abs_cents_list) <= 50.0)) if abs_cents_list else 0.0
        )
        f0_within_100c = (
            float(np.mean(np.array(abs_cents_list) <= 100.0)) if abs_cents_list else 0.0
        )
        f0_near_octave_frac = (
            float(np.mean((np.abs(np.abs(signed_cents_list) - 1200.0) <= 100.0)))
            if signed_cents_list
            else 0.0
        )

        pitch_diag = {
            "template_chroma_cosine_mean": round(chroma_mean_all_active, 4),
            "template_chroma_cosine_both_active": round(chroma_mean_both_active, 4),
            "template_chroma_cosine_median": round(chroma_median_active, 4),
            "ea_score_chroma_cosine": ea_pitch.get("score_chroma_cosine_similarity"),
            "ea_pitch_cent_error_median": ea_pitch.get("pitch_cent_error_median"),
            "ea_pitch_cent_error_p90": ea_pitch.get("pitch_cent_error_p90"),
            "best_chroma_shift_semitones": int(best_pc_shift),
            "chroma_at_shift_0": round(chroma_shift_scores[0], 4),
            "chroma_at_best_shift": round(best_pc_chroma, 4),
            "chroma_shift_gain": round(pc_gain, 4),
            "best_pitchgram_shift_semitones": int(best_semi_shift),
            "pitchgram_at_shift_0": round(pg_shift_scores[0], 4),
            "pitchgram_at_best_shift": round(best_semi_pg, 4),
            "pitchgram_shift_gain": round(semi_pg_gain, 4),
            "pyin_voiced_overlap_frames": int(voiced_overlap_frames),
            "polyphonic_frame_fraction": round(poly_note_frames / max(1, len(f0_t)), 3),
            "pyin_f0_abs_median_cents": round(f0_abs_med, 2) if f0_abs_med is not None else None,
            "pyin_f0_abs_p90_cents": round(f0_abs_p90, 2) if f0_abs_p90 is not None else None,
            "pyin_f0_signed_median_cents": round(f0_signed_med, 2) if f0_signed_med is not None else None,
            "pyin_f0_within_50c_frac": round(f0_within_50c, 4),
            "pyin_f0_within_100c_frac": round(f0_within_100c, 4),
            "pyin_f0_near_octave_err_frac": round(f0_near_octave_frac, 4),
        }

    # 4. Per-quarter (Q1..Q4) chronological drift / missing-section analysis
    quarters: list[dict[str, Any]] = []
    q_edges = np.linspace(0.0, dur, 5)
    for qi in range(4):
        t0, t1 = float(q_edges[qi]), float(q_edges[qi + 1])
        q_notes = [n for n in notes if t0 <= n.start < t1]
        q_master_peaks = [t for t in master_peaks_t if t0 <= t < t1]

        # Robust per-quarter nearest-peak timing error (bounded to +-120ms so missed ghost/legato notes don't jump to adjacent notes)
        q_near_signed: list[float] = []
        q_near_abs: list[float] = []
        if master_peaks_t.size > 0:
            for n in q_notes:
                diffs = master_peaks_t - n.start
                j = int(np.argmin(np.abs(diffs)))
                if abs(float(diffs[j])) <= 0.120:
                    q_near_signed.append(float(diffs[j]) * 1000.0)
                    q_near_abs.append(abs(float(diffs[j])) * 1000.0)
        q_lag_ms = float(np.median(q_near_signed)) if q_near_signed else 0.0
        q_mae_ms = float(np.mean(q_near_abs)) if q_near_abs else 0.0

        # Quarter active audio & coverage
        rm_mask = (rms_t >= t0) & (rms_t < t1)
        q_act_audio = active_audio[rm_mask]
        q_uncov = (
            float(np.sum(q_act_audio & (~midi_cov[rm_mask])) / np.sum(q_act_audio))
            if np.any(q_act_audio)
            else 0.0
        )

        q_info: dict[str, Any] = {
            "quarter": f"Q{qi + 1}",
            "window_s": [round(t0, 2), round(t1, 2)],
            "midi_note_count": len(q_notes),
            "master_onset_count": len(q_master_peaks),
            "onset_signed_med_ms": round(q_lag_ms, 1),
            "onset_nearest_mae_ms": round(q_mae_ms, 1),
            "uncovered_audio_frac": round(q_uncov, 3),
        }
        if mode in ("pitched", "pitched_perc"):
            cm = (stft_times >= t0) & (stft_times < t1) & both_active
            q_info["chroma_mean"] = round(float(np.mean(chroma_curve[cm])), 4) if np.any(cm) else None
        quarters.append(q_info)

    # IOI regularity check ONLY for continuous fast ostinato/arpeggio scores (all IOIs < 260ms, no multi-beat rests)
    midi_iois_ms = np.diff(distinct_midi_onsets) * 1000.0 if len(distinct_midi_onsets) >= 8 else np.array([])
    is_ostinato = (
        midi_iois_ms.size >= 40
        and float(np.percentile(midi_iois_ms, 95)) < 260.0
        and float(np.median(midi_iois_ms)) < 200.0
    )
    fast_ioi_cv = (
        float(np.std(midi_iois_ms) / max(np.median(midi_iois_ms), 1.0)) if is_ostinato else 0.0
    )
    mean_strike_gap_s = (dur / max(1, len(distinct_midi_onsets))) if distinct_midi_onsets else dur

    # 5. Automated Gate-0 anomaly detection & verdict
    anomalies: list[str] = []
    severity = "PASS"

    def flag(msg: str, level: str = "FAIL") -> None:
        nonlocal severity
        anomalies.append(f"[{level}] {msg}")
        if level == "FAIL":
            severity = "FAIL"
        elif level == "WARN" and severity == "PASS":
            severity = "WARN"

    if not notes:
        flag("EMPTY_MIDI: score.mid contains 0 notes!", "FAIL")
    if uncovered_audio_frac > 0.20:
        flag(
            f"UNCOVERED_AUDIO: {uncovered_audio_frac*100:.1f}% of active master audio has NO score.mid notes (truncated MIDI or missing bars)",
            "FAIL",
        )
    elif uncovered_audio_frac > 0.10:
        flag(
            f"PARTIAL_UNCOVERED_AUDIO: {uncovered_audio_frac*100:.1f}% of active master audio falls outside score.mid note spans",
            "WARN",
        )
    if silent_midi_frac > 0.25:
        flag(
            f"SILENT_MIDI_NOTES: {silent_midi_frac*100:.1f}% of MIDI note duration occurs during silence in master.wav",
            "FAIL",
        )
    if time_coverage_ratio < 0.78:
        flag(
            f"SHORT_MIDI_COVERAGE: MIDI span ({midi_span:.2f}s) covers only {time_coverage_ratio*100:.1f}% of master active span ({audio_active_span:.2f}s)",
            "FAIL",
        )
    if mode == "pitched" and hf_lf_jump_db >= 9.0 and half_pitch_shift_st <= 4.0:
        flag(
            f"MASTER_ACCOMPANIMENT_CONTAMINATION: HF(2-12k)/LF(80-1k) jumps by {hf_lf_jump_db:.1f} dB between halves with stable pitch register (Δpitch={half_pitch_shift_st:.1f}st — suspected percussion/accompaniment entry!)",
            "FAIL",
        )
    if mode == "percussive" and active_audio_duty_cycle > 0.75 and mean_strike_gap_s > 0.45:
        flag(
            f"SPARSE_MIDI_FOR_CONTINUOUS_ROLL: master.wav is continuously active ({active_audio_duty_cycle*100:.0f}% duty cycle) while score.mid has only {len(distinct_midi_onsets)} sparse strikes (mean gap {mean_strike_gap_s*1000:.0f} ms — missing continuous mallet roll/swell density!)",
            "FAIL",
        )
    if parsed_midi.same_pitch_overlaps >= 5:
        flag(
            f"OVERLAPPING_SAME_PITCH_NOTES: score.mid has {parsed_midi.same_pitch_overlaps} overlapping same-pitch note_on events without prior note_off",
            "WARN",
        )
    if fast_ioi_cv > 0.20 and float(np.median(midi_iois_ms)) < 200.0:
        flag(
            f"RHYTHMIC_IOI_JITTER: fast-pulse MIDI IOIs jitter wildly (min={np.min(midi_iois_ms):.0f}ms, med={np.median(midi_iois_ms):.0f}ms, max={np.max(midi_iois_ms):.0f}ms, CV={fast_ioi_cv:.2f})",
            "WARN",
        )

    if abs(global_lag_ms) > 60.0 and global_xcorr_peak > 0.25:
        flag(
            f"GLOBAL_TIME_OFFSET: onset xcorr peaks at {global_lag_ms:+.1f} ms (r={global_xcorr_peak:.2f} vs 0ms r={global_xcorr_zero:.2f})",
            "FAIL",
        )
    elif abs(global_lag_ms) > 30.0 and global_xcorr_peak > 0.25:
        flag(
            f"MINOR_TIME_OFFSET: onset xcorr peaks at {global_lag_ms:+.1f} ms (r={global_xcorr_peak:.2f})",
            "WARN",
        )

    # Check quarter-to-quarter nearest-onset MAE / drift (only when matched onset MAE exceeds 38ms across many notes)
    valid_q_maes = [q["onset_nearest_mae_ms"] for q in quarters if q["midi_note_count"] >= 6]
    ea_mae = ea_midi_onsets.get("onset_timing_mae_ms")
    if valid_q_maes and max(valid_q_maes) > 38.0 and (ea_mae is None or ea_mae > 22.0) and len(distinct_midi_onsets) >= 40:
        flag(
            f"ONSET_TIMING_JITTER_OR_DRIFT: per-quarter nearest-onset MAE reaches {max(valid_q_maes):.1f} ms (ea_mae={ea_mae}ms, Q1..Q4={valid_q_maes})",
            "WARN",
        )

    if midi_to_master_peak_recall < 0.50 and (ea_midi_onsets.get("onset_recall_rate") or 0.0) < 0.70:
        flag(
            f"LOW_MIDI_ONSET_RECALL: only {midi_to_master_peak_recall*100:.1f}% of MIDI onsets match master audio peaks (ea_recall={ea_midi_onsets.get('onset_recall_rate')})",
            "FAIL",
        )
    if (
        len(master_peaks_t) >= 6
        and master_to_midi_recall < 0.45
        and len(distinct_midi_onsets) < 0.65 * len(master_peaks_t)
        and uncovered_audio_frac > 0.12
    ):
        flag(
            f"MISSING_SCORE_NOTES: only {master_to_midi_recall*100:.1f}% of master audio onsets ({len(master_peaks_t)}) are covered by score.mid ({len(distinct_midi_onsets)} distinct onsets) with {uncovered_audio_frac*100:.1f}% uncovered audio",
            "FAIL",
        )

    if mode in ("pitched", "pitched_perc") and pitch_diag:
        ch_mean = pitch_diag["template_chroma_cosine_mean"]
        ch_both = pitch_diag["template_chroma_cosine_both_active"]
        sh_pc = pitch_diag["best_chroma_shift_semitones"]
        sh_gain = pitch_diag["chroma_shift_gain"]
        sh_semi = pitch_diag["best_pitchgram_shift_semitones"]
        semi_gain = pitch_diag["pitchgram_shift_gain"]
        f0_med = pitch_diag["pyin_f0_abs_median_cents"]
        f0_signed = pitch_diag["pyin_f0_signed_median_cents"]
        f0_oct = pitch_diag["pyin_f0_near_octave_err_frac"]

        if sh_pc != 0 and sh_gain >= 0.08:
            flag(
                f"TRANSPOSITION_ERROR: shifting score.mid by {sh_pc:+d} semitones raises Chroma from {pitch_diag['chroma_at_shift_0']:.3f} -> {pitch_diag['chroma_at_best_shift']:.3f} (+{sh_gain:.3f})!",
                "FAIL",
            )
        if abs(sh_semi) == 12 and semi_gain >= 0.06:
            flag(
                f"OCTAVE_ERROR: shifting score.mid by {sh_semi:+d} semitones raises Pitchgram similarity from {pitch_diag['pitchgram_at_shift_0']:.3f} -> {pitch_diag['pitchgram_at_best_shift']:.3f} (+{semi_gain:.3f})!",
                "FAIL",
            )
        elif sh_semi != 0 and semi_gain >= 0.08 and sh_pc == 0:
            flag(
                f"PITCH_REGISTER_SHIFT: best pitchgram alignment at {sh_semi:+d} semitones (+{semi_gain:.3f})",
                "WARN",
            )

        if mode == "pitched":
            if ch_both < 0.62:
                flag(
                    f"LOW_SCORE_CHROMA: template chroma cosine={ch_both:.3f} (all_active={ch_mean:.3f}, ea_score_chroma={pitch_diag['ea_score_chroma_cosine']}) — score pitches do not match master!",
                    "FAIL",
                )
            elif ch_both < 0.74:
                flag(
                    f"MODERATE_SCORE_CHROMA: template chroma cosine={ch_both:.3f} (ea_score_chroma={pitch_diag['ea_score_chroma_cosine']}) — inspect visually for wrong notes or drift",
                    "WARN",
                )

            if f0_med is not None and f0_med > 80.0 and pitch_diag["polyphonic_frame_fraction"] < 0.25:
                flag(
                    f"F0_MISMATCH: pYIN median |F0 error| = {f0_med:.1f} cents (signed median = {f0_signed:+.1f} cents, within 50c = {pitch_diag['pyin_f0_within_50c_frac']*100:.1f}%)",
                    "FAIL",
                )
            elif f0_med is not None and f0_med > 35.0 and pitch_diag["polyphonic_frame_fraction"] < 0.25:
                flag(
                    f"F0_OFFSET_OR_VIBRATO: pYIN median |F0 error| = {f0_med:.1f} cents (signed = {f0_signed:+.1f} cents)",
                    "WARN",
                )
            if f0_oct > 0.30 and pitch_diag["polyphonic_frame_fraction"] < 0.25:
                flag(
                    f"OCTAVE_TRACKING_DISCREPANCY: {f0_oct*100:.1f}% of voiced frames are ~1 octave away from score.mid",
                    "WARN",
                )

            # Check per-quarter chroma collapse
            q_chromas = [(q["quarter"], q["chroma_mean"]) for q in quarters if q.get("chroma_mean") is not None]
            if len(q_chromas) >= 2:
                vals = [v for _, v in q_chromas]
                if max(vals) - min(vals) > 0.28 and min(vals) < 0.55:
                    bad_qs = [f"{qn}={v:.2f}" for qn, v in q_chromas if v < 0.55]
                    flag(
                        f"SECTION_CHROMA_COLLAPSE: chroma collapses in {', '.join(bad_qs)} while peak quarter is {max(vals):.2f} (missing bars / drift / wrong section!)",
                        "FAIL",
                    )

    report: dict[str, Any] = {
        "schema_version": "amphion-gate0-alignment-v1",
        "instrument": inst_dir.name,
        "family": inst_dir.parent.name,
        "mode": mode,
        "verdict": severity,
        "anomalies": anomalies,
        "summary": {
            "master_duration_s": round(dur, 3),
            "midi_note_count": len(notes),
            "distinct_midi_onsets": len(distinct_midi_onsets),
            "pitchwheel_events": len(parsed_midi.pitchwheels),
            "midi_pitch_range": [min(n.note for n in notes), max(n.note for n in notes)] if notes else None,
            "midi_pitch_names": [
                midi_note_name(min(n.note for n in notes)),
                midi_note_name(max(n.note for n in notes)),
            ]
            if notes
            else None,
            "midi_first_note_s": round(first_note_s, 3),
            "midi_last_note_start_s": round(last_note_start_s, 3),
            "midi_last_note_end_s": round(last_note_end_s, 3),
            "audio_active_span_s": [round(audio_active_start_s, 3), round(audio_active_end_s, 3)],
            "time_coverage_ratio": round(time_coverage_ratio, 4),
            "uncovered_master_audio_frac": round(uncovered_audio_frac, 4),
            "silent_midi_frac": round(silent_midi_frac, 4),
            "hvac_clean_hpf_hz": round(hpf_hz, 1),
            "half_clip_hf_lf_jump_db": round(hf_lf_jump_db, 2),
            "same_pitch_overlaps": parsed_midi.same_pitch_overlaps,
            "active_audio_duty_cycle": round(active_audio_duty_cycle, 3),
        },
        "onset_alignment": {
            "global_xcorr_lag_ms": round(global_lag_ms, 2),
            "global_xcorr_peak": round(global_xcorr_peak, 4),
            "global_xcorr_at_0ms": round(global_xcorr_zero, 4),
            "master_detected_onsets": int(len(master_peaks_t)),
            "midi_to_master_peak_recall_65ms": round(midi_to_master_peak_recall, 4),
            "master_to_midi_peak_recall_65ms": round(master_to_midi_recall, 4),
            "onset_timing_mae_ms": round(onset_timing_mae_ms, 2) if onset_timing_mae_ms is not None else None,
            "onset_timing_bias_ms": round(onset_timing_bias_ms, 2) if onset_timing_bias_ms is not None else None,
            "ea_midi_onset_recall": ea_midi_onsets.get("onset_recall_rate"),
            "ea_midi_onset_mae_ms": ea_midi_onsets.get("onset_timing_mae_ms"),
        },
        "pitch_alignment": pitch_diag,
        "quarters": quarters,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gate0_alignment.json").write_text(json.dumps(report, indent=2) + "\n")

    if make_plot:
        plot_gate0_alignment(
            out_path=out_dir / "gate0_alignment.png",
            inst_label=f"{inst_dir.parent.name}/{inst_dir.name}",
            mode=mode,
            report=report,
            stft_times=stft_times,
            stft_freqs=stft_freqs,
            master_db_ft=master_db_ft,
            parsed_midi=parsed_midi,
            f0_t=f0_t,
            f0_hz=f0_hz,
            midi_contour_hz=midi_contour_hz,
            rms_t=rms_t,
            rms_db=rms_db,
            onset_times_grid=onset_times_grid,
            master_onset_env=master_onset_env,
            chroma_t=chroma_curve_t,
            chroma_curve=chroma_curve,
            chroma_active_mask=chroma_active_mask,
            dur=dur,
        )

    return report


def plot_gate0_alignment(
    out_path: pathlib.Path,
    inst_label: str,
    mode: str,
    report: dict[str, Any],
    stft_times: np.ndarray,
    stft_freqs: np.ndarray,
    master_db_ft: np.ndarray,
    parsed_midi: ParsedMidi,
    f0_t: np.ndarray,
    f0_hz: np.ndarray,
    midi_contour_hz: np.ndarray,
    rms_t: np.ndarray,
    rms_db: np.ndarray,
    onset_times_grid: np.ndarray,
    master_onset_env: np.ndarray,
    chroma_t: np.ndarray,
    chroma_curve: np.ndarray,
    chroma_active_mask: np.ndarray,
    dur: float,
) -> None:
    """Render 3-panel Gate-0 alignment plot: Spectrogram+MIDI, F0/Centroid, RMS/Onsets/Chroma."""
    fig = plt.figure(figsize=(16, 10.5), dpi=140, facecolor="white")
    gs = gridspec.GridSpec(3, 1, height_ratios=[2.4, 1.3, 1.2], hspace=0.22)

    verdict = report["verdict"]
    verdict_color = {"PASS": "#1b7a3d", "WARN": "#b86b00", "FAIL": "#c62828"}.get(verdict, "#333")
    s = report["summary"]
    oa = report["onset_alignment"]
    pa = report["pitch_alignment"]

    # Panel 1: Log-Freq STFT Spectrogram (40-8000 Hz) + MIDI note rectangles + onset ticks
    ax1 = fig.add_subplot(gs[0])
    fmask = (stft_freqs >= 40.0) & (stft_freqs <= 8000.0)
    f_sub = stft_freqs[fmask]
    db_sub = master_db_ft[fmask, :]
    vmax = float(np.percentile(db_sub, 99.7))
    vmin = vmax - 72.0

    im = ax1.pcolormesh(
        stft_times,
        f_sub,
        db_sub,
        shading="auto",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    ax1.set_yscale("log")
    ax1.set_ylim(40.0, 8000.0)
    ax1.set_xlim(0.0, max(dur, s["midi_last_note_end_s"]))
    ax1.set_ylabel("Frequency (Hz, log)")

    # Overlay score.mid note rectangles in bright cyan + yellow onset ticks
    for n in parsed_midi.notes:
        f0 = ea.midi_to_hz(n.note)
        width = max(0.025, n.end - n.start)
        if mode != "percussive":
            y_lo = f0 * (2.0 ** (-0.42 / 12.0))
            y_hi = f0 * (2.0 ** (+0.42 / 12.0))
            rect = patches.Rectangle(
                (n.start, y_lo),
                width,
                y_hi - y_lo,
                linewidth=1.1,
                edgecolor="#00ffff",
                facecolor="#00ffff",
                alpha=0.28,
                zorder=4,
            )
            ax1.add_patch(rect)
            # Crisp top/bottom edge so it stands out on bright harmonics
            ax1.plot([n.start, n.start + width], [f0, f0], color="#00ffff", lw=1.2, alpha=0.95, zorder=5)
        # Yellow onset vertical tick along bottom
        ax1.plot([n.start, n.start], [40.0, 62.0], color="#ffee33", lw=1.1, alpha=0.85, zorder=6)
        if mode == "percussive":
            ax1.axvline(n.start, color="#00ffff", lw=0.7, alpha=0.45, ls="--", zorder=4)

    # If pitchwheel exists, draw continuous pitch-bent F0 trace in bright yellow
    if parsed_midi.pitchwheels and f0_t.size > 0 and midi_contour_hz.size > 0:
        ax1.plot(f0_t, midi_contour_hz, color="#ffee33", lw=1.5, alpha=0.95, label="MIDI + Pitchwheel F0", zorder=7)

    # Colorbar
    cbar = fig.colorbar(im, ax=ax1, pad=0.01, fraction=0.02)
    cbar.set_label("dB", fontsize=8)

    title_bits = [
        f"Gate-0 Score Alignment: {inst_label} [{mode}] — VERDICT: {verdict}",
        f"Notes={s['midi_note_count']} ({s['midi_pitch_names'][0]}..{s['midi_pitch_names'][1]})" if s["midi_pitch_names"] else f"Notes={s['midi_note_count']}",
        f"Dur={s['master_duration_s']}s | Cov={s['time_coverage_ratio']*100:.0f}% | UncovAudio={s['uncovered_master_audio_frac']*100:.1f}%",
        f"Lag={oa['global_xcorr_lag_ms']:+.0f}ms | M2A={oa['midi_to_master_peak_recall_65ms']*100:.0f}% | A2M={oa['master_to_midi_peak_recall_65ms']*100:.0f}%",
    ]
    if pa:
        title_bits.append(
            f"Chroma={pa['template_chroma_cosine_both_active']:.3f} (bestShift={pa['best_chroma_shift_semitones']:+d}st:{pa['chroma_at_best_shift']:.3f}) | F0med={pa['pyin_f0_abs_median_cents']}c"
        )
    ax1.set_title(" | ".join(title_bits[:2]) + "\n" + " | ".join(title_bits[2:]), fontsize=9.5, fontweight="bold", color=verdict_color)

    # Legend proxy
    leg_handles = [
        patches.Patch(facecolor="#00ffff", edgecolor="#00ffff", alpha=0.5, label="score.mid notes (F0)"),
        plt.Line2D([0], [0], color="#ffee33", lw=1.5, label="MIDI onset ticks" + (" / pitchwheel" if parsed_midi.pitchwheels else "")),
    ]
    ax1.legend(handles=leg_handles, loc="upper right", fontsize=8, framealpha=0.75)

    # Panel 2: Tracked F0 vs MIDI Pitch Contour (or Percussive Spectral Centroid + Velocity stems)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    if mode in ("pitched", "pitched_perc") and parsed_midi.notes:
        # Shade misaligned intervals in light red where chroma < 0.45
        if chroma_t.size > 1:
            bad = chroma_active_mask & (chroma_curve < 0.45)
            ax2.fill_between(chroma_t, 0, 128, where=bad, color="#ff4444", alpha=0.14, label="Low chroma (<0.45)")

        for n in parsed_midi.notes:
            w = max(0.025, n.end - n.start)
            rect = patches.Rectangle(
                (n.start, n.note - 0.35),
                w,
                0.70,
                facecolor="#00bcd4",
                edgecolor="#007c91",
                alpha=0.55,
                lw=0.8,
            )
            ax2.add_patch(rect)

        if parsed_midi.pitchwheels and f0_t.size > 0:
            midi_f_midi = 69.0 + 12.0 * np.log2(np.maximum(midi_contour_hz, 1.0) / 440.0)
            midi_f_midi = np.where(np.isfinite(midi_contour_hz), midi_f_midi, np.nan)
            ax2.plot(f0_t, midi_f_midi, color="#006064", lw=1.4, label="MIDI+PW pitch")

        if f0_t.size > 0 and np.any(np.isfinite(f0_hz)):
            f0_midi = 69.0 + 12.0 * np.log2(np.maximum(f0_hz, 1.0) / 440.0)
            f0_midi = np.where(np.isfinite(f0_hz), f0_midi, np.nan)
            ax2.scatter(f0_t, f0_midi, s=7, color="#e65100", alpha=0.85, label="Master tracked F0 (pYIN)", zorder=5)

        p_min = min(n.note for n in parsed_midi.notes)
        p_max = max(n.note for n in parsed_midi.notes)
        if f0_t.size > 0 and np.any(np.isfinite(f0_hz)):
            valid_m = 69.0 + 12.0 * np.log2(f0_hz[np.isfinite(f0_hz)] / 440.0)
            p_min = min(p_min, int(np.percentile(valid_m, 5)))
            p_max = max(p_max, int(np.percentile(valid_m, 95)))
        ax2.set_ylim(max(20, p_min - 4), min(108, p_max + 4))
        ax2.set_ylabel("Pitch (MIDI note)")
        ax2.grid(True, alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8, framealpha=0.85)
    else:
        # Percussive mode: spectral centroid + 2.5-12kHz energy vs MIDI velocity stems
        p_lin = np.power(10.0, master_db_ft / 10.0)
        b_all = (stft_freqs >= 40.0) & (stft_freqs <= 16000.0)
        b_hf = (stft_freqs >= 2500.0) & (stft_freqs <= 12000.0)
        e_all = np.sum(p_lin[b_all, :], axis=0)
        cent = np.sum(p_lin[b_all, :] * stft_freqs[b_all, None], axis=0) / np.maximum(e_all, 1e-20)
        cent = np.where(e_all > float(np.max(e_all)) * 1e-5, cent, np.nan)
        hf_db = 10.0 * np.log10(np.maximum(np.sum(p_lin[b_hf, :], axis=0), 1e-12))

        ax2.plot(stft_times, cent, color="#e65100", lw=1.1, label="Master Spectral Centroid (Hz)")
        ax2.set_ylabel("Centroid (Hz)", color="#e65100")
        ax2.set_ylim(0, max(5000.0, float(np.nanpercentile(cent, 98)) * 1.15) if np.any(np.isfinite(cent)) else 8000.0)
        ax2.grid(True, alpha=0.25)
        ax2_r = ax2.twinx()
        ax2_r.plot(stft_times, hf_db, color="#1565c0", lw=0.9, alpha=0.7, label="2.5-12kHz Energy (dB)")
        ax2_r.set_ylabel("2.5-12kHz (dB)", color="#1565c0")
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    # Panel 3: Master RMS + Onset-Strength + MIDI Velocity Stems + Frame Chroma curve
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    norm_onset = master_onset_env / max(1e-9, float(np.max(master_onset_env)))
    ax3.fill_between(onset_times_grid, 0.0, norm_onset, color="#90a4ae", alpha=0.45, label="Master Onset Strength")
    # Normalized RMS curve (mapped [peak-55dB, peak] -> [0, 1])
    rms_norm = np.clip((rms_db - (float(np.max(rms_db)) - 55.0)) / 55.0, 0.0, 1.0)
    ax3.plot(rms_t, rms_norm, color="#263238", lw=1.1, label="Master RMS (norm 55dB)")

    if parsed_midi.notes:
        m_t = [n.start for n in parsed_midi.notes]
        m_v = [n.velocity / 127.0 for n in parsed_midi.notes]
        ax3.vlines(m_t, 0.0, m_v, color="#00acc1", lw=1.1, alpha=0.8, label="MIDI Onset Velocity")

    if mode in ("pitched", "pitched_perc") and chroma_t.size > 0:
        # Smooth chroma for readability
        win_k = max(1, int(round(0.20 / max(1e-6, chroma_t[1] - chroma_t[0])))) if len(chroma_t) > 1 else 1
        ch_plot = np.where(chroma_active_mask, chroma_curve, np.nan)
        # Moving average ignoring NaNs
        if win_k > 1:
            valid = np.isfinite(ch_plot).astype(np.float64)
            vals = np.where(np.isfinite(ch_plot), ch_plot, 0.0)
            k = np.ones(win_k, dtype=np.float64)
            num = np.convolve(vals, k, mode="same")
            den = np.convolve(valid, k, mode="same")
            ch_smooth = np.where(den > 0.5, num / np.maximum(den, 1e-9), np.nan)
        else:
            ch_smooth = ch_plot
        ax3.plot(chroma_t, ch_smooth, color="#d32f2f", lw=1.3, label="Frame Chroma Sim (Master vs MIDI)")
        ax3.axhline(0.50, color="#d32f2f", ls=":", lw=0.9, alpha=0.7)

    # Quarter dividers
    for q in report["quarters"][1:]:
        ax3.axvline(q["window_s"][0], color="#757575", ls="--", lw=0.7, alpha=0.5)

    ax3.set_ylim(0.0, 1.08)
    ax3.set_ylabel("Norm / Chroma")
    ax3.set_xlabel("Time (s)")
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right", fontsize=7.8, ncol=2, framealpha=0.85)

    # Footer with anomalies
    footer = "ANOMALIES: " + (" | ".join(report["anomalies"][:4]) if report["anomalies"] else "NONE — Score aligns cleanly with master.wav.")
    fig.text(
        0.5,
        0.01,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=verdict_color,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f7", edgecolor=verdict_color, lw=0.9),
    )

    fig.subplots_adjust(left=0.06, right=0.95, top=0.92, bottom=0.08)
    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# PART B: DIVERSE MULTI-DIMENSIONAL OBJECTIVE METRICS & DIFFERENTIAL DIAGNOSIS
# ---------------------------------------------------------------------------


def compute_welch_ltas(mono: np.ndarray, sr: int, n_fft: int = 8192) -> tuple[np.ndarray, np.ndarray]:
    """Compute Long-Term Average Spectrum (active frames Welch PSD, dB)."""
    hop = n_fft // 2
    if len(mono) < n_fft:
        x = np.pad(mono, (0, n_fft - len(mono)))
    else:
        x = mono
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames**2, axis=1))
    pk = float(np.max(rms)) if rms.size else 0.0
    active = frames[rms > max(1e-5, pk * 0.01)]
    if active.shape[0] == 0:
        active = frames[:1]
    win = np.hanning(n_fft)
    win_e = float(np.sum(win**2))
    spec = np.fft.rfft(active * win[None, :], axis=1)
    psd = np.mean((spec.real**2 + spec.imag**2) / (n_fft * win_e), axis=0)
    psd[1:-1] *= 2.0
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    return freqs, psd


def compute_six_band_bias(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Return (6-band signed bias dict in dB, freqs, cand_psd, ref_psd)."""
    freqs, psd_c = compute_welch_ltas(cand_matched, sr, 8192)
    _, psd_r = compute_welch_ltas(ref, sr, 8192)
    biases: dict[str, float] = {}
    for key, _, lo, hi in SIX_BANDS:
        m = (freqs >= lo) & (freqs < min(hi, sr * 0.5))
        ec = float(np.sum(psd_c[m])) if np.any(m) else 0.0
        er = float(np.sum(psd_r[m])) if np.any(m) else 0.0
        biases[key] = round(10.0 * math.log10(max(ec, 1e-18) / max(er, 1e-18)), 3)
    return biases, freqs, psd_c, psd_r


def compute_texture_and_hnr(mono: np.ndarray, sr: int) -> dict[str, float]:
    """
    Compute Spectral Centroid (Hz), Spectral Rolloff 85% (Hz),
    Spectral Flatness (ratio & dB), and Autocorrelation HNR (dB) on active frames.
    """
    n_fft = 4096
    hop = 1024
    power = ea.centered_stft_power(mono, n_fft, hop, len(mono))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    band_20_20k = (freqs >= 20.0) & (freqs <= min(20000.0, sr * 0.5))
    band_50_16k = (freqs >= 50.0) & (freqs <= min(16000.0, sr * 0.5))

    frame_e = np.sum(power[:, band_20_20k], axis=1)
    max_e = float(np.max(frame_e)) if frame_e.size else 0.0
    active = frame_e > max(1e-9, max_e * 1e-4)  # within 40 dB of loudest frame
    if not np.any(active):
        active = np.ones(len(frame_e), dtype=bool)

    p_act = power[active]
    p_50 = p_act[:, band_50_16k]
    f_50 = freqs[band_50_16k]
    e_50 = np.maximum(np.sum(p_50, axis=1), 1e-24)

    # Centroid (energy-weighted mean across active frames)
    centroids = np.sum(p_50 * f_50[None, :], axis=1) / e_50
    mean_centroid = float(np.mean(centroids))

    # Rolloff 85%
    p_20 = p_act[:, band_20_20k]
    f_20 = freqs[band_20_20k]
    cumsum = np.cumsum(p_20, axis=1)
    thresh = 0.85 * np.maximum(cumsum[:, -1:], 1e-24)
    idx85 = np.argmax(cumsum >= thresh, axis=1)
    mean_rolloff85 = float(np.mean(f_20[idx85]))

    # Spectral Flatness (Wiener entropy on 50-16000 Hz AND Presence/Wire 2.5-8 kHz)
    log_mean = np.mean(np.log(np.maximum(p_50, 1e-20)), axis=1)
    arith_mean = np.mean(np.maximum(p_50, 1e-20), axis=1)
    flatness_frames = np.exp(log_mean) / np.maximum(arith_mean, 1e-20)
    mean_flatness = float(np.mean(flatness_frames))
    mean_flatness_db = float(10.0 * math.log10(max(mean_flatness, 1e-12)))

    band_pres = (freqs >= 2500.0) & (freqs <= min(8000.0, sr * 0.5))
    p_pr = p_act[:, band_pres]
    pres_flat_frames = np.exp(np.mean(np.log(np.maximum(p_pr, 1e-20)), axis=1)) / np.maximum(
        np.mean(np.maximum(p_pr, 1e-20), axis=1), 1e-20
    )
    pres_flat_db = float(10.0 * math.log10(max(float(np.mean(pres_flat_frames)), 1e-12)))

    # LTAS Spectral Roughness / Comb-Peakiness (150-4000 Hz: std of LTAS_dB minus 1/3-octave smooth trend)
    ltas_f, ltas_psd = compute_welch_ltas(mono, sr, 8192)
    rm_mask = (ltas_f >= 150.0) & (ltas_f <= 4000.0)
    ltas_db = 10.0 * np.log10(np.maximum(ltas_psd[rm_mask], 1e-14))
    sm_w = 25
    if ltas_db.size > sm_w:
        smooth = np.convolve(ltas_db, np.ones(sm_w) / sm_w, mode="same")
        ltas_roughness_db = float(np.std(ltas_db[sm_w // 2 : -sm_w // 2] - smooth[sm_w // 2 : -sm_w // 2]))
    else:
        ltas_roughness_db = 0.0

    # Autocorrelation HNR (Boersma method) on active 40ms frames
    win_n = int(round(sr * 0.040))
    step_n = int(round(sr * 0.020))
    lag_min = max(1, int(sr / 2000.0))
    lag_max = min(win_n // 2, int(sr / 50.0))
    win = np.hanning(win_n)
    # Window autocorrelation for Boersma normalization
    n_fft_ac = 1 << (2 * win_n - 1).bit_length()
    w_fft = np.fft.rfft(win, n_fft_ac)
    w_ac = np.fft.irfft(w_fft * np.conj(w_fft), n_fft_ac)[: lag_max + 1]
    w_ac = np.maximum(w_ac / max(w_ac[0], 1e-20), 1e-6)

    hnrs: list[float] = []
    if len(mono) >= win_n:
        starts = np.arange(0, len(mono) - win_n + 1, step_n)
        # Frame RMS filter
        seg_rms = np.array([math.sqrt(float(np.mean(mono[s : s + win_n] ** 2))) for s in starts])
        pk_rms = float(np.max(seg_rms)) if seg_rms.size else 0.0
        for s, r_val in zip(starts, seg_rms):
            if r_val <= max(1e-5, pk_rms * 0.03):
                continue
            seg = (mono[s : s + win_n] - float(np.mean(mono[s : s + win_n]))) * win
            f_seg = np.fft.rfft(seg, n_fft_ac)
            ac = np.fft.irfft(f_seg * np.conj(f_seg), n_fft_ac)[: lag_max + 1]
            if ac[0] <= 1e-20:
                continue
            r_norm = (ac / ac[0]) / w_ac
            r_peak = float(np.max(r_norm[lag_min : lag_max + 1]))
            r_peak = min(0.999, max(0.001, r_peak))
            hnrs.append(10.0 * math.log10(r_peak / (1.0 - r_peak)))

    mean_hnr_db = float(np.median(hnrs)) if hnrs else 0.0
    return {
        "spectral_centroid_hz": round(mean_centroid, 2),
        "spectral_rolloff85_hz": round(mean_rolloff85, 2),
        "spectral_flatness": round(mean_flatness, 6),
        "spectral_flatness_db": round(mean_flatness_db, 3),
        "presence_flatness_db": round(pres_flat_db, 3),
        "ltas_roughness_db": round(ltas_roughness_db, 3),
        "hnr_db": round(mean_hnr_db, 3),
    }


def compute_transient_and_dynamics(
    cand: np.ndarray,
    ref: np.ndarray,
    sr: int,
    onset_times: list[float],
) -> dict[str, Any]:
    """
    Compute Crest Factor (global & per-onset window), Attack Sharpness (10ms onset energy ratio
    & 10-90% rise time), RMS Envelope Pearson r, and Dynamic Range P95-P10 (dB).
    """

    def global_crest_db(x: np.ndarray) -> float:
        rms = math.sqrt(float(np.mean(x * x)))
        pk = float(np.max(np.abs(x)))
        return 20.0 * math.log10(max(pk, 1e-12) / max(rms, 1e-12))

    def dynamic_range_p95_p10(x: np.ndarray) -> float:
        _, r_lin = compute_rms_envelope(x, sr, hop_s=0.025, win_s=0.050)
        r_db = 20.0 * np.log10(np.maximum(r_lin, 1e-9))
        pk = float(np.max(r_db)) if r_db.size else -90.0
        act = r_db[r_db > max(-65.0, pk - 50.0)]
        if act.size < 4:
            act = r_db
        return float(np.percentile(act, 95) - np.percentile(act, 10))

    def per_onset_transient_stats(x: np.ndarray, onsets: list[float]) -> tuple[float, float, float]:
        """Return (median_onset_crest_db, median_10ms_ratio_db, median_rise_10_90_ms)."""
        crests: list[float] = []
        ratios_10ms: list[float] = []
        rises_ms: list[float] = []
        env_win = max(1, int(round(sr * 0.002)))  # 2 ms RMS smoothing
        k_env = np.ones(env_win, dtype=np.float64) / env_win

        for t0 in onsets:
            # Search local onset peak in [t0 - 15ms, t0 + 60ms]
            s_lo = max(0, int(round((t0 - 0.015) * sr)))
            s_hi = min(len(x), int(round((t0 + 0.060) * sr)))
            if s_hi <= s_lo + env_win * 2:
                continue
            seg_search = x[s_lo:s_hi]
            pk_local_val = float(np.max(np.abs(seg_search)))
            if pk_local_val < 1e-4:
                continue
            pk_rel = int(np.argmax(np.abs(seg_search)))
            pk_idx = s_lo + pk_rel

            # Smooth envelope from [pk_idx - 30ms .. pk_idx + 110ms]
            w0 = max(0, pk_idx - int(round(0.030 * sr)))
            w1 = min(len(x), pk_idx + int(round(0.110 * sr)))
            sub = x[w0:w1]
            if len(sub) < int(round(0.050 * sr)):
                continue
            env = np.sqrt(np.convolve(sub * sub, k_env, mode="same"))
            pk_in_sub = pk_idx - w0
            env_pk = float(np.max(env[max(0, pk_in_sub - env_win) : min(len(env), pk_in_sub + env_win + 1)]))
            if env_pk < 1e-5:
                continue

            # Find attack start: walk backwards from pk_in_sub to first dip below 10% of env_pk
            pre = env[: pk_in_sub + 1]
            below_10 = np.nonzero(pre <= 0.10 * env_pk)[0]
            start_sub = int(below_10[-1]) if below_10.size else max(0, pk_in_sub - int(round(0.015 * sr)))
            # Find 90% crossing forward from start_sub
            post_start = env[start_sub : pk_in_sub + 1]
            above_90 = np.nonzero(post_start >= 0.90 * env_pk)[0]
            end_90 = start_sub + (int(above_90[0]) if above_90.size else (pk_in_sub - start_sub))
            rises_ms.append(max(0.0, (end_90 - start_sub) * 1000.0 / sr))

            # 10ms onset energy vs [10ms .. 100ms] sustain energy
            att_start = w0 + start_sub
            att_10 = min(len(x), att_start + int(round(0.010 * sr)))
            sus_100 = min(len(x), att_start + int(round(0.100 * sr)))
            if att_10 > att_start and sus_100 > att_10 + 16:
                p_10 = float(np.mean(x[att_start:att_10] ** 2))
                p_90 = float(np.mean(x[att_10:sus_100] ** 2))
                ratios_10ms.append(10.0 * math.log10(max(p_10, 1e-14) / max(p_90, 1e-14)))

            # Local 100ms onset-window crest factor
            c_end = min(len(x), att_start + int(round(0.100 * sr)))
            win_seg = x[att_start:c_end]
            if win_seg.size > 32:
                w_rms = math.sqrt(float(np.mean(win_seg * win_seg)))
                w_pk = float(np.max(np.abs(win_seg)))
                if w_rms > 1e-7:
                    crests.append(20.0 * math.log10(w_pk / w_rms))

        return (
            float(np.median(crests)) if crests else global_crest_db(x),
            float(np.median(ratios_10ms)) if ratios_10ms else 0.0,
            float(np.median(rises_ms)) if rises_ms else 0.0,
        )

    c_g_crest = global_crest_db(cand)
    r_g_crest = global_crest_db(ref)
    c_on_crest, c_10ms, c_rise = per_onset_transient_stats(cand, onset_times)
    r_on_crest, r_10ms, r_rise = per_onset_transient_stats(ref, onset_times)

    # Full-phrase RMS envelope correlation (10ms hop)
    n_len = max(len(cand), len(ref))
    c_pad = np.pad(cand, (0, n_len - len(cand)))
    r_pad = np.pad(ref, (0, n_len - len(ref)))
    _, env_c = compute_rms_envelope(c_pad, sr, hop_s=0.010, win_s=0.025)
    _, env_r = compute_rms_envelope(r_pad, sr, hop_s=0.010, win_s=0.025)
    n_e = min(len(env_c), len(env_r))
    rms_r_lin = (
        float(np.corrcoef(env_c[:n_e], env_r[:n_e])[0, 1])
        if n_e > 4 and np.std(env_c[:n_e]) > 1e-12 and np.std(env_r[:n_e]) > 1e-12
        else 0.0
    )
    env_c_db = np.clip(20.0 * np.log10(np.maximum(env_c[:n_e], 1e-6)), -60.0, 0.0)
    env_r_db = np.clip(20.0 * np.log10(np.maximum(env_r[:n_e], 1e-6)), -60.0, 0.0)
    rms_r_db = (
        float(np.corrcoef(env_c_db, env_r_db)[0, 1])
        if n_e > 4 and np.std(env_c_db) > 1e-12 and np.std(env_r_db) > 1e-12
        else 0.0
    )

    c_dr = dynamic_range_p95_p10(cand)
    r_dr = dynamic_range_p95_p10(ref)

    return {
        "crest_factor_global_db": {
            "cand": round(c_g_crest, 3),
            "ref": round(r_g_crest, 3),
            "diff_db": round(c_g_crest - r_g_crest, 3),
        },
        "crest_factor_onset_db": {
            "cand": round(c_on_crest, 3),
            "ref": round(r_on_crest, 3),
            "diff_db": round(c_on_crest - r_on_crest, 3),
        },
        "attack_sharpness_10ms_ratio_db": {
            "cand": round(c_10ms, 3),
            "ref": round(r_10ms, 3),
            "diff_db": round(c_10ms - r_10ms, 3),
        },
        "attack_rise_time_10_90_ms": {
            "cand": round(c_rise, 2),
            "ref": round(r_rise, 2),
            "diff_ms": round(c_rise - r_rise, 2),
        },
        "rms_envelope_pearson_r": round(rms_r_lin, 4),
        "rms_envelope_db_pearson_r": round(rms_r_db, 4),
        "dynamic_range_p95_p10_db": {
            "cand": round(c_dr, 3),
            "ref": round(r_dr, 3),
            "diff_db": round(c_dr - r_dr, 3),
        },
    }


def compute_f0_comparison(
    cand_f0_t: np.ndarray,
    cand_f0_hz: np.ndarray,
    ref_f0_t: np.ndarray,
    ref_f0_hz: np.ndarray,
    notes: list[MidiEventNote],
) -> dict[str, Any]:
    """Compare candidate F0 trajectory vs reference F0 trajectory and measure within-note warble/jitter."""
    n = min(len(cand_f0_hz), len(ref_f0_hz))
    both = np.isfinite(cand_f0_hz[:n]) & np.isfinite(ref_f0_hz[:n]) & (cand_f0_hz[:n] > 0) & (ref_f0_hz[:n] > 0)
    if np.any(both):
        errs = np.abs(1200.0 * np.log2(cand_f0_hz[:n][both] / ref_f0_hz[:n][both]))
        f0_med = float(np.median(errs))
        f0_p90 = float(np.percentile(errs, 90))
    else:
        f0_med, f0_p90 = None, None

    # Measure within-note F0 jitter (high-frequency deviation around local linear trend in sustained notes)
    def note_jitter_cents(ft: np.ndarray, fhz: np.ndarray) -> float | None:
        stds: list[float] = []
        for nt in notes:
            if nt.end - nt.start < 0.16:
                continue
            m = (ft >= nt.start + 0.04) & (ft <= nt.end - 0.04) & np.isfinite(fhz) & (fhz > 0)
            if np.sum(m) >= 5:
                cents = 1200.0 * np.log2(fhz[m] / ea.midi_to_hz(nt.note))
                # Frame-to-frame second-difference / local std after removing linear slope
                t_m = ft[m]
                p = np.polyfit(t_m, cents, 1)
                resid = cents - np.polyval(p, t_m)
                stds.append(float(np.std(resid)))
        return float(np.median(stds)) if stds else None

    c_jit = note_jitter_cents(cand_f0_t, cand_f0_hz)
    r_jit = note_jitter_cents(ref_f0_t, ref_f0_hz)
    jit_ratio = (c_jit / max(r_jit, 1.0)) if (c_jit is not None and r_jit is not None) else None

    return {
        "voiced_overlap_frames": int(np.sum(both)),
        "f0_vs_master_median_cents": round(f0_med, 2) if f0_med is not None else None,
        "f0_vs_master_p90_cents": round(f0_p90, 2) if f0_p90 is not None else None,
        "within_note_f0_jitter_cand_cents": round(c_jit, 2) if c_jit is not None else None,
        "within_note_f0_jitter_ref_cents": round(r_jit, 2) if r_jit is not None else None,
        "within_note_f0_jitter_ratio": round(jit_ratio, 2) if jit_ratio is not None else None,
    }


def generate_differential_diagnosis(
    metrics: dict[str, Any],
    mode: str,
    inst_slug: str,
    min_midi_hz: float = 40.0,
) -> list[str]:
    """Produce plain-English differential diagnosis flagging all acoustic anomalies."""
    flags: list[str] = []
    if metrics.get("is_master_self"):
        return ["MASTER_REFERENCE (self-check baseline)"]

    sb = metrics["spectral"]["six_band_signed_bias_db"]
    tex = metrics["texture_harmonicity"]
    tr = metrics["transient_dynamics"]
    pf = metrics["pitch_fidelity"]
    art = metrics["artifacts"]

    # 1. 6-Band Signed Spectral Bias (skip Sub/Bass deficit if instrument fundamental is strictly above that band)
    band_hints = {
        "sub": ("SUB_EXCESS", "SUB_DEFICIT", "20-80Hz", "sub-bass rumble", "sub-bass weight"),
        "bass": ("BASS_BOOM", "BASS_THIN", "80-250Hz", "muddy low-end boom", "warmth / fundamental body"),
        "low_mid": ("LOWMID_MUD", "LOWMID_HOLLOW", "250-800Hz", "boxy/muddy low-mids", "wooden/shell body resonance"),
        "mid": ("MID_HONK", "MID_SCOOP", "800-2.5kHz", "nasal/honky midrange", "core midrange projection"),
        "presence": (
            "PRESENCE_EXCESS",
            "PRESENCE_DEFICIT",
            "2.5-8kHz",
            "harsh buzz / metallic edge",
            "snare wire / crisp brightness" if inst_slug == "snare_drum" else "presence / brilliance / articulation",
        ),
        "air": (
            "AIR_EXCESS",
            "AIR_DEFICIT",
            "8-16kHz",
            "hissy/aliasing top-end",
            "snare wire sizzle / air shimmer" if inst_slug in ("snare_drum", "bronze_gong") else "air / breath / upper shimmer",
        ),
    }
    for key, (hi_code, lo_code, rng, hi_desc, lo_desc) in band_hints.items():
        val = sb[key]
        if key == "sub" and mode == "pitched" and min_midi_hz > 100.0 and val < 0:
            continue
        if key == "bass" and mode == "pitched" and min_midi_hz > 260.0 and val < 0:
            continue
        if val <= -5.0:
            flags.append(f"{lo_code}: {val:+.1f} dB in {rng} (lacks {lo_desc})")
        elif val >= 5.0:
            flags.append(f"{hi_code}: {val:+.1f} dB in {rng} (excess {hi_desc})")

    # 2. Texture & Harmonicity (Centroid, Rolloff, Flatness, HNR)
    c_err_pct = tex["spectral_centroid_err_pct"]
    if c_err_pct <= -25.0:
        flags.append(
            f"TIMBRE_DARK: centroid {tex['spectral_centroid_hz']['cand']:.0f} Hz vs master {tex['spectral_centroid_hz']['ref']:.0f} Hz ({c_err_pct:+.0f}%)"
        )
    elif c_err_pct >= 25.0:
        flags.append(
            f"TIMBRE_BRIGHT_HARSH: centroid {tex['spectral_centroid_hz']['cand']:.0f} Hz vs master {tex['spectral_centroid_hz']['ref']:.0f} Hz ({c_err_pct:+.0f}%)"
        )

    r_err_pct = tex["spectral_rolloff85_err_pct"]
    if r_err_pct <= -30.0:
        flags.append(
            f"HF_ROLLOFF_MUTE: 85% rolloff {tex['spectral_rolloff85_hz']['cand']:.0f} Hz vs master {tex['spectral_rolloff85_hz']['ref']:.0f} Hz ({r_err_pct:+.0f}%)"
        )
    elif r_err_pct >= 35.0:
        flags.append(
            f"HF_ROLLOFF_EXCESS: 85% rolloff {tex['spectral_rolloff85_hz']['cand']:.0f} Hz vs master {tex['spectral_rolloff85_hz']['ref']:.0f} Hz ({r_err_pct:+.0f}%)"
        )

    hnr_diff = tex["hnr_db"]["diff_db"]
    flat_diff = tex["spectral_flatness_db"]["diff_db"]
    rough_diff = tex.get("ltas_roughness_db", {}).get("diff_db", 0.0)
    pres_flat_diff = tex.get("presence_flatness_db", {}).get("diff_db", 0.0)
    if mode == "percussive":
        if hnr_diff >= 4.0 or flat_diff <= -6.0:
            flags.append(
                f"TOO_TONAL_ELECTRONIC: HNR {tex['hnr_db']['cand']:+.1f} dB vs master {tex['hnr_db']['ref']:+.1f} dB (flatness {flat_diff:+.1f} dB — rings like tonal/synth drum instead of noisy acoustic texture)"
            )
        if rough_diff >= 1.4 or pres_flat_diff <= -3.5:
            flags.append(
                f"HOLLOW_BASIN_COMB_RING: LTAS comb roughness {rough_diff:+.2f} dB (2.5-8kHz flatness {pres_flat_diff:+.1f} dB — sharp metallic/basin modal spikes instead of smooth broadband acoustic texture)"
            )
    else:
        if hnr_diff <= -4.5:
            flags.append(
                f"NOISY_OR_UNSTABLE_TONE: HNR {tex['hnr_db']['cand']:+.1f} dB vs master {tex['hnr_db']['ref']:+.1f} dB ({hnr_diff:+.1f} dB — excessive noise/scrape/buzz)"
            )
        elif hnr_diff >= 6.0 and flat_diff <= -5.0:
            flags.append(
                f"OVER_SYNTHETIC_PURE: HNR {tex['hnr_db']['cand']:+.1f} dB vs master {tex['hnr_db']['ref']:+.1f} dB (lacks organic acoustic breath/rosin/room texture)"
            )

    if sb["presence"] >= 5.0 and (hnr_diff <= -2.5 or r_err_pct >= 25.0):
        flags.append(
            f"HARSH_BUZZ: {sb['presence']:+.1f} dB excess in 2.5-8kHz combined with HNR/rolloff mismatch (buzzy/sawtooth/nasal character)"
        )

    # 3. Transients & Dynamics
    crest_diff = tr["crest_factor_onset_db"]["diff_db"]
    g_crest_diff = tr["crest_factor_global_db"]["diff_db"]
    if crest_diff <= -3.0 or g_crest_diff <= -4.0:
        flags.append(
            f"CREST_WEAK: onset crest {crest_diff:+.1f} dB (global {g_crest_diff:+.1f} dB) lower transient punch than master"
        )

    att_diff = tr["attack_sharpness_10ms_ratio_db"]["diff_db"]
    rise_diff = tr["attack_rise_time_10_90_ms"]["diff_ms"]
    if att_diff <= -3.0:
        flags.append(
            f"ATTACK_SLUGGISH: 10ms onset energy ratio {att_diff:+.1f} dB weaker than master (rise time {rise_diff:+.1f} ms)"
        )
    elif mode == "percussive" and att_diff >= 4.5:
        flags.append(
            f"DECAY_TOO_SHORT_CLICKY: 10ms/90ms ratio {att_diff:+.1f} dB higher than master (abrupt click / insufficient broadband wire/body bloom)"
        )

    env_r = tr["rms_envelope_pearson_r"]
    if env_r < 0.72:
        flags.append(
            f"ENVELOPE_MISMATCH: RMS envelope Pearson r={env_r:.3f} (poor phrasing/sustain/decay match to master)"
        )

    dr_diff = tr["dynamic_range_p95_p10_db"]["diff_db"]
    if dr_diff <= -5.5:
        flags.append(
            f"DYNAMICS_FLAT: P95-P10 dynamic range {dr_diff:+.1f} dB narrower than master (lifeless/compressed dynamics)"
        )

    on_mae = tr.get("onset_timing_mae_ms")
    if on_mae is not None and on_mae > 22.0:
        flags.append(f"ONSET_TIMING_DRIFT: onset timing MAE={on_mae:.1f} ms vs score/master")

    # 4. Pitch & Artifacts
    if mode in ("pitched", "pitched_perc"):
        ch_cos = pf.get("frame_chroma_cosine_vs_master")
        if ch_cos is not None and ch_cos < 0.75:
            flags.append(f"CHROMA_LOW: frame chroma cosine={ch_cos:.3f} vs master")
        f0_p90 = pf.get("f0_vs_midi_p90_cents")
        f0_med = pf.get("f0_vs_master_median_cents")
        if mode == "pitched" and f0_p90 is not None and f0_p90 > 20.0:
            flags.append(f"PITCH_OUT_OF_TUNE: P90 pitch error={f0_p90:.1f} cents (vs master median={f0_med}c)")
        jit_r = pf.get("within_note_f0_jitter_ratio")
        if mode == "pitched" and jit_r is not None and jit_r >= 2.5 and (pf.get("within_note_f0_jitter_cand_cents") or 0) > 12.0:
            flags.append(
                f"PITCH_WARBLE: within-note F0 jitter {pf['within_note_f0_jitter_cand_cents']:.1f}c ({jit_r:.1f}x master)"
            )

    if not art.get("dc_gate_pass", True):
        flags.append(
            f"ARTIFACT_DC_SUBSONIC: DC={art['dc_offset_db']:.1f}dB, subsonic={art['subsonic_ratio_db']:.1f}dB"
        )
    if art.get("ultrasonic_gate_pass") is False:
        flags.append(f"ARTIFACT_ULTRASONIC: >=18kHz energy={art['ultrasonic_nyquist_ratio_db']:.1f}dB")
    if (art.get("clipping_sample_fraction") or 0.0) > 1e-4:
        flags.append(f"ARTIFACT_CLIPPING: {art['clipping_sample_fraction']*100:.3f}% samples clipped")

    if not flags:
        flags.append("NO_MAJOR_ANOMALIES — balanced across spectrum, texture, transient, and pitch checks.")
    return flags


def audit_single_candidate(
    model_id: str,
    cand_path: pathlib.Path,
    master: ea.AudioData,
    master_levels: dict[str, Any],
    master_tex: dict[str, float],
    master_f0_t: np.ndarray,
    master_f0_hz: np.ndarray,
    parsed_midi: ParsedMidi,
    onset_times: list[float],
    mode: str,
    inst_slug: str,
    is_master_self: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute full multi-dimensional objective metrics for `cand_path` against `master`.
    Returns (metrics_dict, cand_matched_mono, ltas_freqs, cand_psd).
    """
    cand = ea.resample_audio(ea.load_audio(cand_path), master.sr)
    cand_levels = ea.measure_levels(cand)
    gain_db, gain_method = ea.compute_loudness_match_gain(cand, master, cand_levels, master_levels)
    cand_matched = cand.mono * (10.0 ** (gain_db / 20.0))

    # Spectral distances (canonical eval_acoustics)
    raw_dist = ea.compute_reference_distances(cand.mono, master.mono, master.sr)
    matched_dist = ea.compute_reference_distances(cand_matched, master.mono, master.sr)
    six_band, ltas_freqs, cand_psd, _ = compute_six_band_bias(cand_matched, master.mono, master.sr)

    # Texture & Harmonicity
    cand_tex = master_tex if is_master_self else compute_texture_and_hnr(cand_matched, master.sr)
    cent_err_pct = 100.0 * (cand_tex["spectral_centroid_hz"] - master_tex["spectral_centroid_hz"]) / max(
        master_tex["spectral_centroid_hz"], 1.0
    )
    roll_err_pct = 100.0 * (cand_tex["spectral_rolloff85_hz"] - master_tex["spectral_rolloff85_hz"]) / max(
        master_tex["spectral_rolloff85_hz"], 1.0
    )

    # Transients & Dynamics
    trans_dyn = compute_transient_and_dynamics(cand_matched, master.mono, master.sr, onset_times)

    # Onsets & Pitch (canonical eval_acoustics + pYIN F0 comparison)
    ea_mode = "percussive" if mode == "percussive" else "pitched"
    ea_notes = parsed_midi.to_ea_notes() if parsed_midi.notes else None
    ea_onsets = ea.compute_onset_metrics(cand_matched, master.sr, master.mono, ea_notes, ea_mode)
    ea_pitch = ea.compute_pitch_fidelity(cand_matched, master.sr, master.mono, ea_notes, ea_mode)

    onset_mae_midi = ea_onsets.get("midi_onsets", {}).get("onset_timing_mae_ms")
    onset_mae_ref = ea_onsets.get("reference_onsets", {}).get("reference_onset_timing_mae_ms")
    trans_dyn["onset_timing_mae_ms"] = onset_mae_midi if onset_mae_midi is not None else onset_mae_ref
    trans_dyn["onset_timing_mae_vs_midi_ms"] = onset_mae_midi
    trans_dyn["onset_timing_mae_vs_master_ms"] = onset_mae_ref
    trans_dyn["midi_onset_recall"] = ea_onsets.get("midi_onsets", {}).get("onset_recall_rate")

    f0_comp: dict[str, Any] = {}
    if mode in ("pitched", "pitched_perc") and parsed_midi.notes:
        if is_master_self:
            cand_f0_t, cand_f0_hz = master_f0_t, master_f0_hz
        else:
            pitches = [n.note for n in parsed_midi.notes]
            fmin_t = max(35.0, ea.midi_to_hz(max(24, min(pitches) - 14)))
            fmax_t = min(2800.0, ea.midi_to_hz(min(104, max(pitches) + 14)))
            cand_f0_t, cand_f0_hz, _ = extract_f0_pyin_fast(cand_matched, master.sr, fmin=fmin_t, fmax=fmax_t)
        f0_comp = compute_f0_comparison(cand_f0_t, cand_f0_hz, master_f0_t, master_f0_hz, parsed_midi.notes)

    artifacts = ea.compute_artifacts(cand)

    metrics: dict[str, Any] = {
        "schema_version": "amphion-audit-full-metrics-v1",
        "model_id": model_id,
        "candidate_path": str(cand_path),
        "mode": mode,
        "is_master_self": is_master_self,
        "loudness": {
            "candidate_lufs": cand_levels["integrated_lufs"],
            "reference_lufs": master_levels["integrated_lufs"],
            "gain_applied_db": round(gain_db, 3),
            "method": gain_method,
            "true_peak_dbtp": cand_levels["true_peak_dbtp"],
        },
        "spectral": {
            "mr_stft_mae_db": matched_dist["mr_stft"]["mean_log_magnitude_mae_db"],
            "mr_stft_mae_db_raw": raw_dist["mr_stft"]["mean_log_magnitude_mae_db"],
            "mr_stft_sc": matched_dist["mr_stft"]["mean_spectral_convergence"],
            "erb_24_mae_db": matched_dist["erb_24band"]["erb_mae_db"],
            "erb_24_active_mae_db": matched_dist["erb_24band"]["erb_active_mae_db"],
            "octave_10_mae_db": matched_dist["octave_10band"]["mae_db"],
            "octave_10_mae_db_raw": raw_dist["octave_10band"]["mae_db"],
            "six_band_signed_bias_db": six_band,
        },
        "texture_harmonicity": {
            "spectral_centroid_hz": {
                "cand": cand_tex["spectral_centroid_hz"],
                "ref": master_tex["spectral_centroid_hz"],
                "diff_hz": round(cand_tex["spectral_centroid_hz"] - master_tex["spectral_centroid_hz"], 2),
            },
            "spectral_centroid_err_pct": round(cent_err_pct, 2),
            "spectral_rolloff85_hz": {
                "cand": cand_tex["spectral_rolloff85_hz"],
                "ref": master_tex["spectral_rolloff85_hz"],
                "diff_hz": round(cand_tex["spectral_rolloff85_hz"] - master_tex["spectral_rolloff85_hz"], 2),
            },
            "spectral_rolloff85_err_pct": round(roll_err_pct, 2),
            "spectral_flatness": {
                "cand": cand_tex["spectral_flatness"],
                "ref": master_tex["spectral_flatness"],
            },
            "spectral_flatness_db": {
                "cand": cand_tex["spectral_flatness_db"],
                "ref": master_tex["spectral_flatness_db"],
                "diff_db": round(cand_tex["spectral_flatness_db"] - master_tex["spectral_flatness_db"], 3),
            },
            "presence_flatness_db": {
                "cand": cand_tex["presence_flatness_db"],
                "ref": master_tex["presence_flatness_db"],
                "diff_db": round(cand_tex["presence_flatness_db"] - master_tex["presence_flatness_db"], 3),
            },
            "ltas_roughness_db": {
                "cand": cand_tex["ltas_roughness_db"],
                "ref": master_tex["ltas_roughness_db"],
                "diff_db": round(cand_tex["ltas_roughness_db"] - master_tex["ltas_roughness_db"], 3),
            },
            "hnr_db": {
                "cand": cand_tex["hnr_db"],
                "ref": master_tex["hnr_db"],
                "diff_db": round(cand_tex["hnr_db"] - master_tex["hnr_db"], 3),
            },
        },
        "transient_dynamics": trans_dyn,
        "pitch_fidelity": {
            "frame_chroma_cosine_vs_master": ea_pitch.get("reference_chroma_cosine_similarity"),
            "frame_chroma_cosine_vs_score": ea_pitch.get("score_chroma_cosine_similarity"),
            "f0_vs_midi_median_cents": ea_pitch.get("pitch_cent_error_median"),
            "f0_vs_midi_p90_cents": ea_pitch.get("pitch_cent_error_p90"),
            **f0_comp,
        },
        "artifacts": artifacts,
    }
    min_midi_hz = ea.midi_to_hz(min(n.note for n in parsed_midi.notes)) if parsed_midi.notes else 40.0
    metrics["diagnosis"] = generate_differential_diagnosis(metrics, mode, inst_slug, min_midi_hz=min_midi_hz)
    return metrics, cand_matched, ltas_freqs, cand_psd


# ---------------------------------------------------------------------------
# PART C: 6-PANEL VISUAL COMPARISON & DIFF DASHBOARD
# ---------------------------------------------------------------------------


def find_major_onset_time(ref_mono: np.ndarray, sr: int, onset_times: list[float]) -> float:
    """Pick the first genuinely prominent onset (peak >= 35% of overall peak) for 0-60ms transient zoom."""
    global_pk = float(np.max(np.abs(ref_mono))) if ref_mono.size else 1.0
    if onset_times:
        for t0 in onset_times:
            i0 = max(0, int(round((t0 - 0.010) * sr)))
            i1 = min(len(ref_mono), int(round((t0 + 0.080) * sr)))
            if i1 > i0 and float(np.max(np.abs(ref_mono[i0:i1]))) >= 0.35 * global_pk:
                return float(t0)
        return float(onset_times[0])
    # Fallback: first crossing of 20% peak
    idx = int(np.argmax(np.abs(ref_mono) >= 0.20 * global_pk))
    return idx / sr


def plot_visual_diff_dashboard(
    out_path: pathlib.Path,
    inst_label: str,
    mode: str,
    sr: int,
    master_mono: np.ndarray,
    best_sota_id: str | None,
    best_sota_mono: np.ndarray | None,
    best_sota_metrics: dict[str, Any] | None,
    amphion_id: str,
    amphion_mono: np.ndarray,
    amphion_metrics: dict[str, Any],
    parsed_midi: ParsedMidi,
    onset_times: list[float],
    master_f0_t: np.ndarray,
    master_f0_hz: np.ndarray,
) -> None:
    """Render 6-panel visual comparison & differential analysis PNG."""
    total_len = max(
        len(master_mono),
        len(amphion_mono),
        len(best_sota_mono) if best_sota_mono is not None else 0,
    )
    dur = total_len / sr

    n_fft = 4096
    hop = 512
    t_spec, f_spec, db_master = compute_log_spectrogram_db(master_mono, sr, n_fft, hop, total_len)
    _, _, db_amph = compute_log_spectrogram_db(amphion_mono, sr, n_fft, hop, total_len)
    if best_sota_mono is not None:
        _, _, db_sota = compute_log_spectrogram_db(best_sota_mono, sr, n_fft, hop, total_len)
    else:
        db_sota = np.full_like(db_master, -120.0)

    fmask = (f_spec >= 40.0) & (f_spec <= 12000.0)
    f_sub = f_spec[fmask]
    m_sub = db_master[fmask, :]
    s_sub = db_sota[fmask, :]
    a_sub = db_amph[fmask, :]
    vmax = float(np.percentile(m_sub, 99.7))
    vmin = vmax - 74.0

    # Signed diff masked where both master and amphion are deep floor silence
    diff_sub = a_sub - m_sub
    silent_both = (m_sub < vmin + 4.0) & (a_sub < vmin + 4.0)
    diff_sub = np.where(silent_both, 0.0, np.clip(diff_sub, -24.0, 24.0))

    fig = plt.figure(figsize=(19, 13.5), dpi=140, facecolor="white")
    outer = gridspec.GridSpec(3, 2, height_ratios=[1.0, 1.0, 1.15], hspace=0.28, wspace=0.14)

    def style_spec(ax: plt.Axes, data: np.ndarray, title: str, cmap: str = "magma", lo: float = vmin, hi: float = vmax, overlay_midi: bool = False) -> Any:
        im = ax.pcolormesh(t_spec, f_sub, data, shading="auto", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_yscale("log")
        ax.set_ylim(40.0, 12000.0)
        ax.set_xlim(0.0, dur)
        ax.set_ylabel("Freq (Hz)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        if overlay_midi and parsed_midi.notes:
            for n in parsed_midi.notes:
                f0 = ea.midi_to_hz(n.note)
                w = max(0.02, n.end - n.start)
                if mode != "percussive":
                    ax.plot([n.start, n.start + w], [f0, f0], color="#00ffff", lw=1.0, alpha=0.85)
                ax.plot([n.start, n.start], [40.0, 62.0], color="#ffee33", lw=0.9, alpha=0.8)
        return im

    # Panel 1: Master Spectrogram + score.mid
    ax1 = fig.add_subplot(outer[0, 0])
    im1 = style_spec(ax1, m_sub, f"1. Master Reference ({inst_label}) + score.mid", overlay_midi=True)
    fig.colorbar(im1, ax=ax1, pad=0.01, fraction=0.025).set_label("dB", fontsize=8)

    # Panel 2: Best Upstream SOTA Spectrogram
    ax2 = fig.add_subplot(outer[0, 1], sharex=ax1, sharey=ax1)
    if best_sota_id and best_sota_metrics:
        s_sp = best_sota_metrics["spectral"]
        sota_title = f"2. Best Upstream SOTA: {best_sota_id} (MR-STFT={s_sp['mr_stft_mae_db']:.2f}, ERB24={s_sp['erb_24_mae_db']:.2f})"
    else:
        sota_title = "2. Best Upstream SOTA (none available)"
    im2 = style_spec(ax2, s_sub, sota_title)
    fig.colorbar(im2, ax=ax2, pad=0.01, fraction=0.025).set_label("dB", fontsize=8)

    # Panel 3: Amphion Spectrogram
    ax3 = fig.add_subplot(outer[1, 0], sharex=ax1, sharey=ax1)
    a_sp = amphion_metrics["spectral"]
    a_tr = amphion_metrics["transient_dynamics"]
    a_tex = amphion_metrics["texture_harmonicity"]
    amph_title = (
        f"3. Amphion: {amphion_id} (MR-STFT={a_sp['mr_stft_mae_db']:.2f}, ERB24={a_sp['erb_24_mae_db']:.2f}, "
        f"10Band={a_sp['octave_10_mae_db']:.2f}, CrestDiff={a_tr['crest_factor_onset_db']['diff_db']:+.1f}dB)"
    )
    im3 = style_spec(ax3, a_sub, amph_title)
    fig.colorbar(im3, ax=ax3, pad=0.01, fraction=0.025).set_label("dB", fontsize=8)

    # Panel 4: Signed Spectrogram Diff (Amphion - Master, RdBu_r, +-24 dB)
    ax4 = fig.add_subplot(outer[1, 1], sharex=ax1, sharey=ax1)
    im4 = style_spec(
        ax4,
        diff_sub,
        "4. Signed Spectrogram Diff (Amphion − Master, dB) [Red=Excess, Blue=Deficit]",
        cmap="RdBu_r",
        lo=-24.0,
        hi=24.0,
    )
    fig.colorbar(im4, ax=ax4, pad=0.01, fraction=0.025).set_label("Δ dB", fontsize=8)

    # Panel 5 (bottom-left): Subdivided into 5a (LTAS curves) + 5b (6-Band Signed Bias bar chart)
    gs5 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2, 0], width_ratios=[1.15, 1.0], wspace=0.28)
    ax5a = fig.add_subplot(gs5[0, 0])
    freqs_l, psd_m = compute_welch_ltas(master_mono, sr, 8192)
    _, psd_a = compute_welch_ltas(amphion_mono, sr, 8192)
    lm = (freqs_l >= 30.0) & (freqs_l <= 16000.0)
    # Smooth LTAS slightly for readability (5-bin median/mean)
    k_sm = np.ones(5) / 5.0
    ltas_m_db = np.convolve(10.0 * np.log10(np.maximum(psd_m[lm], 1e-14)), k_sm, mode="same")
    ltas_a_db = np.convolve(10.0 * np.log10(np.maximum(psd_a[lm], 1e-14)), k_sm, mode="same")
    ax5a.plot(freqs_l[lm], ltas_m_db, color="#111111", lw=1.8, label="Master")
    if best_sota_mono is not None:
        _, psd_s = compute_welch_ltas(best_sota_mono, sr, 8192)
        ltas_s_db = np.convolve(10.0 * np.log10(np.maximum(psd_s[lm], 1e-14)), k_sm, mode="same")
        ax5a.plot(freqs_l[lm], ltas_s_db, color="#ef6c00", lw=1.3, alpha=0.9, label=best_sota_id)
    ax5a.plot(freqs_l[lm], ltas_a_db, color="#0277bd", lw=1.6, label=amphion_id)
    ax5a.set_xscale("log")
    ax5a.set_xlim(30.0, 16000.0)
    peak_ltas = float(np.max(ltas_m_db))
    ax5a.set_ylim(peak_ltas - 68.0, peak_ltas + 8.0)
    ax5a.set_xlabel("Frequency (Hz, log)")
    ax5a.set_ylabel("PSD (dB)")
    ax5a.set_title("5a. Long-Term Average Spectrum (LTAS)", fontsize=9.5, fontweight="bold")
    ax5a.grid(True, which="both", alpha=0.22)
    ax5a.legend(loc="lower left", fontsize=7.5)

    ax5b = fig.add_subplot(gs5[0, 1])
    band_keys = [b[0] for b in SIX_BANDS]
    band_labels = [b[1] for b in SIX_BANDS]
    x_pos = np.arange(len(band_keys))
    amph_bias = [a_sp["six_band_signed_bias_db"][k] for k in band_keys]
    bar_w = 0.36
    if best_sota_metrics is not None:
        sota_bias = [best_sota_metrics["spectral"]["six_band_signed_bias_db"][k] for k in band_keys]
        ax5b.bar(x_pos - bar_w / 2, sota_bias, width=bar_w, color="#ef6c00", alpha=0.80, label=best_sota_id)
        bars_a = ax5b.bar(x_pos + bar_w / 2, amph_bias, width=bar_w, color="#0277bd", alpha=0.92, label=amphion_id)
    else:
        bars_a = ax5b.bar(x_pos, amph_bias, width=0.5, color="#0277bd", alpha=0.92, label=amphion_id)
    ax5b.axhline(0.0, color="#222222", lw=0.9)
    ax5b.axhline(3.0, color="#888888", ls="--", lw=0.7)
    ax5b.axhline(-3.0, color="#888888", ls="--", lw=0.7)
    for bar, v in zip(bars_a, amph_bias):
        va = "bottom" if v >= 0 else "top"
        dy = 0.5 if v >= 0 else -0.5
        ax5b.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.1f}", ha="center", va=va, fontsize=7.2, fontweight="bold", color="#01579b")
    ax5b.set_xticks(x_pos)
    ax5b.set_xticklabels(band_labels, fontsize=7.5)
    y_lim = max(12.0, max(abs(v) for v in amph_bias) + 4.5)
    ax5b.set_ylim(-y_lim, y_lim)
    ax5b.set_ylabel("Signed Bias (dB)")
    ax5b.set_title("5b. 6-Band Signed Bias vs Master", fontsize=9.5, fontweight="bold")
    ax5b.grid(True, axis="y", alpha=0.25)
    ax5b.legend(loc="best", fontsize=7.2)

    # Panel 6 (bottom-right): Subdivided into 6a (0-60ms Attack Transient Zoom) + 6b (RMS Envelope & F0/Centroid Overlay)
    gs6 = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2, 1], height_ratios=[1.0, 1.05], hspace=0.42)
    ax6a = fig.add_subplot(gs6[0, 0])
    t_onset = find_major_onset_time(master_mono, sr, onset_times)
    i0 = max(0, int(round((t_onset - 0.005) * sr)))
    i1 = min(total_len, i0 + int(round(0.065 * sr)))
    t_ms = (np.arange(i1 - i0) / sr) * 1000.0 - 5.0

    def slice_pad(x: np.ndarray, a: int, b: int) -> np.ndarray:
        out = np.zeros(b - a, dtype=np.float64)
        s0 = max(0, a)
        s1 = min(len(x), b)
        if s1 > s0:
            out[s0 - a : s1 - a] = x[s0:s1]
        return out

    w_m = slice_pad(master_mono, i0, i1)
    w_a = slice_pad(amphion_mono, i0, i1)
    ax6a.plot(t_ms, w_m, color="#111111", lw=1.1, alpha=0.85, label="Master")
    if best_sota_mono is not None:
        w_s = slice_pad(best_sota_mono, i0, i1)
        ax6a.plot(t_ms, w_s, color="#ef6c00", lw=0.85, alpha=0.70, label=best_sota_id)
    ax6a.plot(t_ms, w_a, color="#0277bd", lw=1.0, alpha=0.88, label=amphion_id)
    ax6a.axvline(0.0, color="#c62828", ls=":", lw=0.9)
    ax6a.set_xlim(-5.0, 60.0)
    ax6a.set_xlabel("Time from Major Onset (ms)", fontsize=8.5)
    ax6a.set_ylabel("Amplitude")
    ax6a.set_title(
        f"6a. Attack Transient Zoom @ t={t_onset:.2f}s (10ms Ratio Δ={a_tr['attack_sharpness_10ms_ratio_db']['diff_db']:+.1f}dB, Rise={a_tr['attack_rise_time_10_90_ms']['cand']:.1f} vs {a_tr['attack_rise_time_10_90_ms']['ref']:.1f}ms)",
        fontsize=9.0,
        fontweight="bold",
    )
    ax6a.grid(True, alpha=0.22)
    ax6a.legend(loc="upper right", fontsize=7.2, ncol=3)

    ax6b = fig.add_subplot(gs6[1, 0])
    rt_m, rms_m = compute_rms_envelope(master_mono, sr, hop_s=0.015, win_s=0.030)
    rt_a, rms_a = compute_rms_envelope(amphion_mono, sr, hop_s=0.015, win_s=0.030)
    rms_m_db = np.clip(20.0 * np.log10(np.maximum(rms_m, 1e-6)), -60.0, 0.0)
    rms_a_db = np.clip(20.0 * np.log10(np.maximum(rms_a, 1e-6)), -60.0, 0.0)
    ax6b.plot(rt_m, rms_m_db, color="#111111", lw=1.2, label="Master RMS")
    if best_sota_mono is not None:
        rt_s, rms_s = compute_rms_envelope(best_sota_mono, sr, hop_s=0.015, win_s=0.030)
        ax6b.plot(rt_s, np.clip(20.0 * np.log10(np.maximum(rms_s, 1e-6)), -60.0, 0.0), color="#ef6c00", lw=0.9, alpha=0.75, label=f"{best_sota_id} RMS")
    ax6b.plot(rt_a, rms_a_db, color="#0277bd", lw=1.1, alpha=0.9, label=f"{amphion_id} RMS")
    ax6b.set_xlim(0.0, dur)
    ax6b.set_ylim(-60.0, 2.0)
    ax6b.set_xlabel("Time (s)", fontsize=8.5)
    ax6b.set_ylabel("RMS (dBFS)")
    ax6b.grid(True, alpha=0.22)

    # Secondary axis: F0 Contour Overlay (pitched) or HNR/HF envelope (percussive)
    if mode in ("pitched", "pitched_perc") and parsed_midi.notes and master_f0_t.size > 0:
        ax6b_r = ax6b.twinx()
        pitches = [n.note for n in parsed_midi.notes]
        fmin_t = max(35.0, ea.midi_to_hz(max(24, min(pitches) - 14)))
        fmax_t = min(2800.0, ea.midi_to_hz(min(104, max(pitches) + 14)))
        af0_t, af0_hz, _ = extract_f0_pyin_fast(amphion_mono, sr, fmin=fmin_t, fmax=fmax_t)
        m_midi = np.where(np.isfinite(master_f0_hz), 69.0 + 12.0 * np.log2(np.maximum(master_f0_hz, 1.0) / 440.0), np.nan)
        a_midi = np.where(np.isfinite(af0_hz), 69.0 + 12.0 * np.log2(np.maximum(af0_hz, 1.0) / 440.0), np.nan)
        ax6b_r.plot(master_f0_t, m_midi, color="#2e7d32", lw=1.1, ls="--", alpha=0.85, label="Master F0")
        ax6b_r.plot(af0_t, a_midi, color="#d81b60", lw=1.0, alpha=0.85, label="Amphion F0")
        ax6b_r.set_ylabel("F0 (MIDI)", color="#880e4f")
        ax6b_r.set_ylim(max(20, min(pitches) - 5), min(108, max(pitches) + 5))
        l1, lb1 = ax6b.get_legend_handles_labels()
        l2, lb2 = ax6b_r.get_legend_handles_labels()
        ax6b.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=6.8, ncol=3, framealpha=0.8)
    else:
        ax6b.legend(loc="lower right", fontsize=7.2, ncol=3, framealpha=0.8)

    ax6b.set_title(
        f"6b. Full-Phrase RMS Envelope (r={a_tr['rms_envelope_pearson_r']:.3f}, DR={a_tr['dynamic_range_p95_p10_db']['cand']:.1f} vs {a_tr['dynamic_range_p95_p10_db']['ref']:.1f}dB) & F0 Overlay",
        fontsize=9.0,
        fontweight="bold",
    )

    # Bottom diagnosis banner
    diag_lines = amphion_metrics["diagnosis"][:4]
    stats_line = (
        f"Centroid: {a_tex['spectral_centroid_hz']['cand']:.0f} vs {a_tex['spectral_centroid_hz']['ref']:.0f} Hz ({a_tex['spectral_centroid_err_pct']:+.0f}%) | "
        f"Rolloff85: {a_tex['spectral_rolloff85_hz']['cand']:.0f} vs {a_tex['spectral_rolloff85_hz']['ref']:.0f} Hz ({a_tex['spectral_rolloff85_err_pct']:+.0f}%) | "
        f"HNR: {a_tex['hnr_db']['cand']:+.1f} vs {a_tex['hnr_db']['ref']:+.1f} dB | "
        f"Flatness: {a_tex['spectral_flatness_db']['cand']:.1f} vs {a_tex['spectral_flatness_db']['ref']:.1f} dB"
    )
    banner = stats_line + "\nDIAGNOSIS: " + "  |  ".join(diag_lines)
    has_issue = any(not d.startswith("NO_MAJOR") for d in diag_lines)
    b_col = "#b71c1c" if has_issue else "#1b5e20"
    fig.text(
        0.5,
        0.008,
        banner,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color=b_col,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fafafa", edgecolor=b_col, lw=1.0),
    )

    fig.subplots_adjust(left=0.055, right=0.96, top=0.95, bottom=0.085)
    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ORCHESTRATION PER INSTRUMENT
# ---------------------------------------------------------------------------


def audit_instrument(
    inst_dir: pathlib.Path,
    gate0_only: bool = False,
    only_candidate: pathlib.Path | None = None,
    best_baseline_override: pathlib.Path | None = None,
    mode_override: str = "auto",
    skip_plots: bool = False,
    out_dir_override: pathlib.Path | None = None,
) -> dict[str, Any]:
    inst_dir = inst_dir.resolve()
    master_path = inst_dir / "master.wav"
    midi_path = inst_dir / "score.mid"
    renders_dir = inst_dir / "renders"
    out_dir = out_dir_override if out_dir_override is not None else (inst_dir / "audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not master_path.exists():
        raise FileNotFoundError(f"Missing master.wav in {inst_dir}")
    if not midi_path.exists():
        raise FileNotFoundError(f"Missing score.mid in {inst_dir}")

    master = ea.load_audio(master_path)
    dur = len(master.mono) / master.sr
    parsed_midi = parse_midi_full(midi_path, dur)
    mode = detect_instrument_mode(inst_dir, parsed_midi) if mode_override == "auto" else mode_override

    # 1. Gate-0 Audit
    gate0 = run_gate0_audit(inst_dir, master, parsed_midi, mode, out_dir, make_plot=not skip_plots)
    if gate0_only:
        return {"instrument": inst_dir.name, "family": inst_dir.parent.name, "gate0": gate0}

    # 2. Precompute master features once
    master_levels = ea.measure_levels(master)
    master_tex = compute_texture_and_hnr(master.mono, master.sr)

    if parsed_midi.notes:
        onset_times = sorted({round(n.start, 4) for n in parsed_midi.notes})
    else:
        hop_o = max(1, int(round(master.sr * 0.005)))
        onset_times = [
            float(t)
            for t in librosa.onset.onset_detect(y=master.mono.astype(np.float32), sr=master.sr, hop_length=hop_o, units="time")
        ]

    master_f0_t = np.array([], dtype=np.float64)
    master_f0_hz = np.array([], dtype=np.float64)
    if mode in ("pitched", "pitched_perc") and parsed_midi.notes:
        pitches = [n.note for n in parsed_midi.notes]
        fmin_t = max(35.0, ea.midi_to_hz(max(24, min(pitches) - 14)))
        fmax_t = min(2800.0, ea.midi_to_hz(min(104, max(pitches) + 14)))
        master_f0_t, master_f0_hz, _ = extract_f0_pyin_fast(master.mono, master.sr, fmin=fmin_t, fmax=fmax_t)

    # 3. Discover candidate WAVs
    all_renders = sorted(renders_dir.glob("*.wav")) if renders_dir.exists() else []
    upstream_wavs = [p for p in all_renders if not p.stem.startswith("amphion_")]
    amphion_wavs = [p for p in all_renders if p.stem.startswith("amphion_")]

    if only_candidate is not None:
        only_candidate = only_candidate.resolve()
        # Keep existing cached upstream metrics if present, else audit upstream baselines too so we have Best SOTA
        targets: list[tuple[str, pathlib.Path, bool]] = []
        if best_baseline_override is not None:
            targets.append((best_baseline_override.stem, best_baseline_override.resolve(), False))
        else:
            for p in upstream_wavs:
                targets.append((p.stem, p, False))
        targets.append((only_candidate.stem, only_candidate, False))
    else:
        targets = [("master", master_path, True)]
        for p in all_renders:
            targets.append((p.stem, p, False))

    model_metrics: dict[str, dict[str, Any]] = {}
    matched_audio_cache: dict[str, np.ndarray] = {}

    for model_id, wav_path, is_self in targets:
        m, matched_mono, _, _ = audit_single_candidate(
            model_id=model_id,
            cand_path=wav_path,
            master=master,
            master_levels=master_levels,
            master_tex=master_tex,
            master_f0_t=master_f0_t,
            master_f0_hz=master_f0_hz,
            parsed_midi=parsed_midi,
            onset_times=onset_times,
            mode=mode,
            inst_slug=inst_dir.name,
            is_master_self=is_self,
        )
        model_metrics[model_id] = m
        matched_audio_cache[model_id] = matched_mono
        (out_dir / f"{model_id}_full_metrics.json").write_text(json.dumps(m, indent=2) + "\n")

    # 4. Identify Best Upstream SOTA (lowest loudness-matched MR-STFT MAE dB among non-amphion renders)
    if best_baseline_override is not None and best_baseline_override.stem in model_metrics:
        best_sota_id: str | None = best_baseline_override.stem
    else:
        non_amph = [
            (mid, m["spectral"]["mr_stft_mae_db"])
            for mid, m in model_metrics.items()
            if not m["is_master_self"] and not mid.startswith("amphion_")
        ]
        non_amph.sort(key=lambda x: x[1])
        best_sota_id = non_amph[0][0] if non_amph else None

    # 5. Generate 6-panel Visual Diff Dashboards for Amphion renders (or the requested --only-candidate)
    visual_targets = [only_candidate.stem] if only_candidate is not None else [p.stem for p in amphion_wavs]
    generated_plots: list[str] = []
    if not skip_plots:
        for vid in visual_targets:
            if vid not in model_metrics:
                continue
            v_path = out_dir / f"visual_diff_{vid}.png"
            plot_visual_diff_dashboard(
                out_path=v_path,
                inst_label=f"{inst_dir.parent.name}/{inst_dir.name}",
                mode=mode,
                sr=master.sr,
                master_mono=master.mono,
                best_sota_id=best_sota_id,
                best_sota_mono=matched_audio_cache.get(best_sota_id) if best_sota_id else None,
                best_sota_metrics=model_metrics.get(best_sota_id) if best_sota_id else None,
                amphion_id=vid,
                amphion_mono=matched_audio_cache[vid],
                amphion_metrics=model_metrics[vid],
                parsed_midi=parsed_midi,
                onset_times=onset_times,
                master_f0_t=master_f0_t,
                master_f0_hz=master_f0_hz,
            )
            generated_plots.append(str(v_path))

    # 6. Write combined audit_report.json
    leaderboard = []
    for mid, m in model_metrics.items():
        if m["is_master_self"]:
            continue
        leaderboard.append(
            {
                "model_id": mid,
                "is_amphion": mid.startswith("amphion_"),
                "mr_stft_mae_db": m["spectral"]["mr_stft_mae_db"],
                "erb_24_mae_db": m["spectral"]["erb_24_mae_db"],
                "octave_10_mae_db": m["spectral"]["octave_10_mae_db"],
                "six_band_bias_db": m["spectral"]["six_band_signed_bias_db"],
                "centroid_err_pct": m["texture_harmonicity"]["spectral_centroid_err_pct"],
                "rolloff85_err_pct": m["texture_harmonicity"]["spectral_rolloff85_err_pct"],
                "hnr_diff_db": m["texture_harmonicity"]["hnr_db"]["diff_db"],
                "crest_onset_diff_db": m["transient_dynamics"]["crest_factor_onset_db"]["diff_db"],
                "attack_10ms_diff_db": m["transient_dynamics"]["attack_sharpness_10ms_ratio_db"]["diff_db"],
                "rms_env_r": m["transient_dynamics"]["rms_envelope_pearson_r"],
                "chroma_vs_master": m["pitch_fidelity"]["frame_chroma_cosine_vs_master"],
                "f0_p90_cents": m["pitch_fidelity"]["f0_vs_midi_p90_cents"],
                "diagnosis": m["diagnosis"],
            }
        )
    leaderboard.sort(key=lambda r: r["mr_stft_mae_db"])

    combined = {
        "schema_version": "amphion-audit-report-v1",
        "instrument": inst_dir.name,
        "family": inst_dir.parent.name,
        "mode": mode,
        "best_upstream_sota": best_sota_id,
        "gate0": {
            "verdict": gate0["verdict"],
            "anomalies": gate0["anomalies"],
            "json_path": str(out_dir / "gate0_alignment.json"),
            "png_path": str(out_dir / "gate0_alignment.png"),
        },
        "visual_diff_pngs": generated_plots,
        "leaderboard": leaderboard,
    }
    if only_candidate is None:
        (out_dir / "audit_report.json").write_text(json.dumps(combined, indent=2) + "\n")

    return combined


def print_console_summary(res: dict[str, Any], gate0_only: bool) -> None:
    inst = f"{res['family']}/{res['instrument']}"
    if gate0_only:
        g0 = res["gate0"]
        s = g0["summary"]
        oa = g0["onset_alignment"]
        pa = g0["pitch_alignment"]
        ch_str = (
            f"chroma={pa['template_chroma_cosine_both_active']:.3f} (bestShift={pa['best_chroma_shift_semitones']:+d}st:{pa['chroma_at_best_shift']:.3f}, pgShift={pa['best_pitchgram_shift_semitones']:+d}st) f0med={pa['pyin_f0_abs_median_cents']}c"
            if pa
            else "percussive"
        )
        print(
            f"[{g0['verdict']:4s}] {inst:32s} | notes={s['midi_note_count']:3d} cov={s['time_coverage_ratio']*100:5.1f}% uncov={s['uncovered_master_audio_frac']*100:4.1f}% "
            f"| lag={oa['global_xcorr_lag_ms']:+5.0f}ms M2A={oa['midi_to_master_peak_recall_65ms']*100:3.0f}% A2M={oa['master_to_midi_peak_recall_65ms']*100:3.0f}% | {ch_str}"
        )
        for a in g0["anomalies"]:
            print(f"       -> {a}")
        return

    print(f"\n=== AUDIT: {inst} [{res['mode']}] | Gate-0: {res['gate0']['verdict']} | Best SOTA: {res['best_upstream_sota']} ===")
    for a in res["gate0"]["anomalies"]:
        print(f"  Gate-0: {a}")
    print(
        f"  {'Model':28s} {'MRSTFT':>6s} {'ERB24':>6s} {'10Bnd':>6s} {'PresΔ':>6s} {'AirΔ':>6s} {'Cent%':>6s} {'HNRΔ':>6s} {'CrstΔ':>6s} {'AttΔ':>6s} {'EnvR':>5s} {'Chrm':>5s}"
    )
    for row in res["leaderboard"]:
        sb = row["six_band_bias_db"]
        ch = f"{row['chroma_vs_master']:.3f}" if row["chroma_vs_master"] is not None else "  -  "
        print(
            f"  {row['model_id']:28s} {row['mr_stft_mae_db']:6.2f} {row['erb_24_mae_db']:6.2f} {row['octave_10_mae_db']:6.2f} "
            f"{sb['presence']:+6.1f} {sb['air']:+6.1f} {row['centroid_err_pct']:+5.0f}% {row['hnr_diff_db']:+6.1f} "
            f"{row['crest_onset_diff_db']:+6.1f} {row['attack_10ms_diff_db']:+6.1f} {row['rms_env_r']:5.2f} {ch:>5s}"
        )
        if row["is_amphion"]:
            for d in row["diagnosis"]:
                print(f"      * {d}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Amphion Multi-Faceted Acoustic Audit, Gate-0 Alignment & 6-Panel Visual Diff Pipeline."
    )
    parser.add_argument("inst_dir", nargs="?", type=pathlib.Path, help="Instrument directory under benchmarks/<family>/<inst>")
    parser.add_argument("--all", action="store_true", help="Run across all 10 non-piano benchmark instruments")
    parser.add_argument("--gate0-only", action="store_true", help="Run only Gate-0 score.mid alignment audit")
    parser.add_argument("--only-candidate", type=pathlib.Path, default=None, help="Fast iteration mode: audit a single candidate WAV against master & best upstream SOTA")
    parser.add_argument("--best-baseline", type=pathlib.Path, default=None, help="Override upstream SOTA baseline WAV for 6-panel visual diff")
    parser.add_argument("--mode", choices=["auto", "pitched", "percussive", "pitched_perc"], default="auto")
    parser.add_argument("--skip-plots", action="store_true", help="Skip PNG generation")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None, help="Override output audit directory")
    args = parser.parse_args()

    if not args.all and args.inst_dir is None:
        parser.error("Provide <inst_dir> or --all")

    dirs = (
        [BENCHMARKS_DIR / rel for rel in ALL_NON_PIANO_INSTRUMENTS if (BENCHMARKS_DIR / rel / "master.wav").exists()]
        if args.all
        else [args.inst_dir]
    )
    for d in dirs:
        res = audit_instrument(
            inst_dir=d,
            gate0_only=args.gate0_only,
            only_candidate=args.only_candidate,
            best_baseline_override=args.best_baseline,
            mode_override=args.mode,
            skip_plots=args.skip_plots,
            out_dir_override=args.out_dir,
        )
        print_console_summary(res, gate0_only=args.gate0_only)


if __name__ == "__main__":
    main()
