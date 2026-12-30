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
    "chordophones/guzheng",
    "chordophones/pipa",
    "chordophones/violin",
    "membranophones/snare_drum",
    "membranophones/timpani",
    "idiophones/bronze_gong",
    "idiophones/marimba",
]


def discover_benchmark_targets(bench_dir: pathlib.Path) -> list[pathlib.Path]:
    """Discover all single-piece and multi-piece (pieces/<id>) benchmark directories."""
    targets: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for rel in ALL_NON_PIANO_INSTRUMENTS:
        base = bench_dir / rel
        if not base.is_dir():
            continue
        if (base / "master.wav").exists() and (base / "score.mid").exists():
            resolved = base.resolve()
            if resolved not in seen:
                targets.append(base)
                seen.add(resolved)
        pieces_dir = base / "pieces"
        if pieces_dir.is_dir():
            for pdir in sorted(pieces_dir.iterdir()):
                if pdir.is_dir() and (pdir / "master.wav").exists() and (pdir / "score.mid").exists():
                    resolved = pdir.resolve()
                    if resolved not in seen:
                        targets.append(pdir)
                        seen.add(resolved)
    return targets


def format_target_label(inst_dir: pathlib.Path) -> tuple[str, str]:
    """Return (family_or_group, target_name) handling both <fam>/<inst> and <fam>/<inst>/pieces/<pid>."""
    if inst_dir.parent.name == "pieces" and inst_dir.parent.parent.parent.name:
        fam = inst_dir.parent.parent.parent.name
        inst = inst_dir.parent.parent.name
        return f"{fam}/{inst}", inst_dir.name
    return inst_dir.parent.name, inst_dir.name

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
      - 'pitched': melodic/harmonic instruments (winds, strings, marimba, guzheng, pipa)
    """
    slug = inst_dir.parent.parent.name.lower() if inst_dir.parent.name == "pieces" else inst_dir.name.lower()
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

    # Pre-note noise floor provenance check (transparently distinguishes synthetic/studio digital zero vs live room mic)
    pre_n = min(len(mono), max(0, int(round(max(0.0, first_note_s - 0.015) * sr))))
    if pre_n >= int(0.020 * sr):
        pre_rms = math.sqrt(float(np.mean(mono[:pre_n] ** 2)))
        pre_note_floor_db: float | None = round(20.0 * math.log10(max(pre_rms, 1e-12)), 2)
        if pre_note_floor_db <= -110.0:
            audio_provenance_hint = "exact_digital_zero_studio_render"
        elif pre_note_floor_db <= -72.0:
            audio_provenance_hint = "ultra_quiet_studio_or_render"
        else:
            audio_provenance_hint = "live_mic_acoustic_floor"
    else:
        pre_note_floor_db = None
        audio_provenance_hint = "starts_immediately_unknown"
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

        # Polyphony-safe high-resolution per-note harmonic salience verification (works cleanly down to C2=65Hz!)
        # Uses a 16384-pt zero-padded Hann FFT (2.93 Hz/bin at 48 kHz) and semitone-proportional +-41c bands
        # so +-1 semitone neighbors never overlap even on low cello/timpani/marimba bass notes.
        note_confirmed = 0
        note_checked = 0
        note_salience_margins_db: list[float] = []
        note_unconfirmed_list: list[dict[str, Any]] = []
        n_fft_hr = 16384
        freqs_hr = np.fft.rfftfreq(n_fft_hr, 1.0 / sr)
        for nt in notes:
            t_a = nt.start + 0.012
            t_b = min(nt.end, nt.start + 0.30)
            if t_b <= t_a + 0.015:
                t_a = nt.start
                t_b = min(dur, nt.start + 0.08)
            i_a = max(0, int(round(t_a * sr)))
            i_b = min(len(mono_clean), int(round(t_b * sr)))
            if i_b - i_a < 128:
                continue
            seg_n = mono_clean[i_a:i_b]
            if len(seg_n) > n_fft_hr:
                seg_n = seg_n[:n_fft_hr]
            win_n = np.hanning(len(seg_n))
            spec_n = np.fft.rfft(seg_n * win_n, n=n_fft_hr)
            avg_pow = (spec_n.real**2 + spec_n.imag**2) / max(float(np.sum(win_n * win_n)), 1e-12)
            tot_pow = float(np.sum(avg_pow))
            if tot_pow <= 1e-12:
                continue
            t_mid = 0.5 * (t_a + t_b)
            semi_pw = parsed_midi.pitch_offset_at(float(t_mid), nt.channel)

            def _harm_salience(midi_pitch: float) -> float:
                f0_h = ea.midi_to_hz(midi_pitch)
                s_val = 0.0
                # Include H1..H4 (timpani & low strings project strongly in H2..H4; timpani modes ~1.0, 1.5, 2.0)
                harm_weights = ((1, 1.0), (2, 0.7), (3, 0.4), (4, 0.25))
                for h_idx, h_wt in harm_weights:
                    fh = f0_h * h_idx
                    if fh < sr * 0.45:
                        bw = max(2.2, fh * 0.024)  # +-41 cents (< half a semitone!)
                        bm = (freqs_hr >= fh - bw) & (freqs_hr <= fh + bw)
                        if np.any(bm):
                            s_val += h_wt * float(np.max(avg_pow[bm]))
                return s_val

            p_target = nt.note + semi_pw
            s_tgt = _harm_salience(p_target)
            # Compare against +-1.0 and +-2.0 semitone off-grid neighbors (exclude other simultaneously active chord notes)
            active_chord_pitches = {
                n2.note + parsed_midi.pitch_offset_at(float(t_mid), n2.channel)
                for n2 in notes
                if n2.start <= t_mid <= n2.end
            }
            nb_vals = []
            for delta_st in (-1.0, 1.0, -2.0, 2.0):
                p_nb = p_target + delta_st
                if all(abs(p_nb - cp) > 0.65 for cp in active_chord_pitches):
                    nb_vals.append(_harm_salience(p_nb))
            s_nb = float(np.median(nb_vals)) if nb_vals else (tot_pow / max(1, len(freqs_hr)))
            margin_db = 10.0 * math.log10(max(s_tgt, 1e-18) / max(s_nb, 1e-18))
            note_checked += 1
            note_salience_margins_db.append(margin_db)
            if margin_db >= 2.0:
                note_confirmed += 1
            else:
                note_unconfirmed_list.append(
                    {
                        "t_s": round(nt.start, 3),
                        "note": midi_note_name(nt.note),
                        "margin_db": round(margin_db, 2),
                    }
                )
        note_confirm_rate = (note_confirmed / note_checked) if note_checked > 0 else 1.0
        note_salience_med_db = float(np.median(note_salience_margins_db)) if note_salience_margins_db else 0.0
        chroma_p10_both = (
            float(np.percentile(chroma_curve[both_active], 10)) if np.any(both_active) else 0.0
        )

        pitch_diag = {
            "template_chroma_cosine_mean": round(chroma_mean_all_active, 4),
            "template_chroma_cosine_both_active": round(chroma_mean_both_active, 4),
            "template_chroma_cosine_median": round(chroma_median_active, 4),
            "template_chroma_cosine_p10_both": round(chroma_p10_both, 4),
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
            "note_pitch_checked_count": int(note_checked),
            "note_pitch_confirm_rate": round(note_confirm_rate, 4),
            "note_pitch_salience_median_db": round(note_salience_med_db, 2),
            "unconfirmed_notes_sample": note_unconfirmed_list[:8],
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

            if f0_med is not None and f0_med > 45.0 and pitch_diag["polyphonic_frame_fraction"] < 0.25:
                flag(
                    f"F0_MISMATCH: pYIN median |F0 error| = {f0_med:.1f} cents (signed median = {f0_signed:+.1f} cents, within 50c = {pitch_diag['pyin_f0_within_50c_frac']*100:.1f}%)",
                    "FAIL",
                )
            elif f0_med is not None and f0_med > 25.0 and pitch_diag["polyphonic_frame_fraction"] < 0.25:
                flag(
                    f"F0_OFFSET_OR_VIBRATO: pYIN median |F0 error| = {f0_med:.1f} cents (signed = {f0_signed:+.1f} cents)",
                    "WARN",
                )
            if pitch_diag["note_pitch_checked_count"] >= 8:
                ncr = pitch_diag["note_pitch_confirm_rate"]
                if ncr < 0.78:
                    flag(
                        f"LOW_NOTE_PITCH_CONFIRM: only {ncr*100:.1f}% of MIDI notes confirmed by harmonic salience in master.wav (median margin {pitch_diag['note_pitch_salience_median_db']:+.1f} dB — wrong notes or misaligned score!)",
                        "FAIL",
                    )
                elif ncr < 0.88:
                    flag(
                        f"PARTIAL_NOTE_PITCH_CONFIRM: {ncr*100:.1f}% of MIDI notes confirmed by harmonic salience (median margin {pitch_diag['note_pitch_salience_median_db']:+.1f} dB)",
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
        elif mode == "pitched_perc" and pitch_diag.get("note_pitch_checked_count", 0) >= 6:
            ncr = pitch_diag["note_pitch_confirm_rate"]
            if ncr < 0.65:
                flag(
                    f"LOW_PITCHED_PERC_CONFIRM: only {ncr*100:.1f}% of pitched-percussion notes confirmed by harmonic salience (median margin {pitch_diag['note_pitch_salience_median_db']:+.1f} dB)",
                    "FAIL",
                )
            elif ncr < 0.80:
                flag(
                    f"PARTIAL_PITCHED_PERC_CONFIRM: {ncr*100:.1f}% of pitched-percussion notes confirmed by harmonic salience",
                    "WARN",
                )

    fam_label, target_name = format_target_label(inst_dir)
    report: dict[str, Any] = {
        "schema_version": "amphion-gate0-alignment-v2",
        "instrument": target_name,
        "family": fam_label,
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
            "pre_note_floor_db": pre_note_floor_db,
            "audio_provenance_hint": audio_provenance_hint,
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


def compute_frame_hnr_series(
    mono: np.ndarray,
    sr: int,
    win_s: float = 0.040,
    step_s: float = 0.020,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized Boersma autocorrelation HNR (dB) and RMS (dBFS) on overlapping frames.
    Returns (frame_center_times_s, hnr_db, frame_rms_db).
    """
    win_n = max(64, int(round(sr * win_s)))
    step_n = max(16, int(round(sr * step_s)))
    if len(mono) < win_n:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    lag_min = max(1, int(sr / 2000.0))
    lag_max = min(win_n // 2, int(sr / 50.0))
    if lag_max <= lag_min:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    win = np.hanning(win_n)
    n_fft_ac = 1 << (2 * win_n - 1).bit_length()
    w_fft = np.fft.rfft(win, n_fft_ac)
    w_ac = np.fft.irfft(w_fft * np.conj(w_fft), n_fft_ac)[: lag_max + 1]
    w_ac = np.maximum(w_ac / max(float(w_ac[0]), 1e-20), 1e-6)

    frames = np.lib.stride_tricks.sliding_window_view(mono, win_n)[::step_n]
    starts = np.arange(frames.shape[0], dtype=np.float64) * step_n
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-12))

    segs = (frames - np.mean(frames, axis=1, keepdims=True)) * win[None, :]
    f_seg = np.fft.rfft(segs, n=n_fft_ac, axis=1)
    ac = np.fft.irfft(f_seg * np.conj(f_seg), n=n_fft_ac, axis=1)[:, : lag_max + 1]
    ac0 = ac[:, 0]
    safe_ac0 = np.maximum(ac0, 1e-20)
    r_norm = (ac / safe_ac0[:, None]) / w_ac[None, :]
    r_peak = np.clip(np.max(r_norm[:, lag_min : lag_max + 1], axis=1), 0.001, 0.999)
    hnr_db = 10.0 * np.log10(r_peak / (1.0 - r_peak))
    hnr_db = np.where(ac0 > 1e-20, hnr_db, np.nan)
    times = (starts + 0.5 * win_n) / sr
    return times, hnr_db, rms_db


def compute_comb_peak_prominence(
    ltas_freqs: np.ndarray,
    cand_psd: np.ndarray,
    ref_psd: np.ndarray,
    cand_matched: np.ndarray,
    ref_mono: np.ndarray,
    sr: int,
    parsed_midi: ParsedMidi,
    mode: str,
    f_lo: float = 150.0,
    f_hi: float = 4000.0,
) -> dict[str, Any]:
    """
    Detector 1: Basin / Metallic Ringing & Narrowband Comb-Spike Detector (ALL modes).
    1) High-res log-frequency LTAS (150-4000 Hz) 1/3-octave running median prominence
       (cand_max, ref_max, diff_max, diff_p95, plus unmatched excess peaks).
    2) Log-frequency 1/12-octave narrowband (Amphion - Master) curve over 100-2500 Hz
       (eliminates 3:1 linear-bin high-frequency dilution & sm_w boundary chop): measures
       max positive narrowband spike (> +8.0 dB) and active peak-to-valley comb ripple (> 14.0 dB).
    3) For percussion (percussive / pitched_perc), post-hit 30-180 ms tail narrowband
       peak-to-median prominence (catches ringing metallic basins after transient decay).
    """
    mask = (ltas_freqs >= f_lo) & (ltas_freqs <= min(f_hi, float(ltas_freqs[-1])))
    f_band = ltas_freqs[mask]
    if f_band.size < 16:
        return {
            "cand_max_db": 0.0,
            "ref_max_db": 0.0,
            "diff_max_db": 0.0,
            "cand_p95_db": 0.0,
            "ref_p95_db": 0.0,
            "diff_p95_db": 0.0,
            "cand_peak_hz": None,
            "unmatched_excess_max_db": 0.0,
            "unmatched_excess_p95_db": 0.0,
            "unmatched_peak_hz": None,
            "top_excess_peaks": [],
            "narrowband_100_2500_spike_max_db": 0.0,
            "narrowband_100_2500_spike_hz": None,
            "narrowband_100_2500_p2v_db": 0.0,
            "post_hit_tail_30_180ms": None,
            "gate_pass": True,
        }

    db_c = 10.0 * np.log10(np.maximum(cand_psd[mask], 1e-14))
    db_r = 10.0 * np.log10(np.maximum(ref_psd[mask], 1e-14))

    # (A) 150-4000 Hz uniform log2-frequency grid (~127 bins/octave) for 1/3-octave running median
    n_grid = 600
    grid = np.linspace(math.log2(float(f_band[0])), math.log2(float(f_band[-1])), n_grid)
    step = float(grid[1] - grid[0])
    med_k = max(3, int(round((1.0 / 3.0) / step)) | 1)

    c_log = np.interp(grid, np.log2(f_band), db_c)
    r_log = np.interp(grid, np.log2(f_band), db_r)
    prom_c = c_log - signal.medfilt(c_log, kernel_size=med_k)
    prom_r = r_log - signal.medfilt(r_log, kernel_size=med_k)

    cand_max = float(np.max(prom_c))
    ref_max = float(np.max(prom_r))
    diff_max = cand_max - ref_max
    cand_p95 = float(np.percentile(prom_c, 95))
    ref_p95 = float(np.percentile(prom_r, 95))
    diff_p95 = cand_p95 - ref_p95
    cand_peak_hz = float(2.0 ** grid[int(np.argmax(prom_c))])

    # Frequency-aligned excess prominence
    excess_prom = prom_c - np.maximum(prom_r, 0.0)
    unm_max = float(np.max(excess_prom))
    unm_p95 = float(np.percentile(excess_prom, 95))
    unm_peak_hz = float(2.0 ** grid[int(np.argmax(excess_prom))])

    min_sep = max(3, int(round((1.0 / 10.0) / step)))
    pks, _ = signal.find_peaks(excess_prom, height=5.0, distance=min_sep)
    top_peaks = sorted(
        [{"hz": round(float(2.0 ** grid[int(i)]), 1), "prom_db": round(float(excess_prom[int(i)]), 2)} for i in pks],
        key=lambda x: -x["prom_db"],
    )[:4]

    # (B) Log-frequency 1/12-octave narrowband (Amphion - Master) over 100-2500 Hz (ALL modes!)
    # Equal-log-width semitone bins prevent high-frequency linear-bin 3:1 dilution and sm_w boundary chop
    # while absorbing subtle +-15c pitched vibrato shifts.
    edges_12 = 100.0 * (2.0 ** (np.arange(0, int(math.ceil(math.log2(25.0) * 12.0)) + 1) / 12.0))
    edges_12 = edges_12[edges_12 <= min(2600.0, float(ltas_freqs[-1]))]
    nb_spike_max = 0.0
    nb_spike_hz: float | None = None
    nb_p2v = 0.0
    if edges_12.size >= 10:
        centers_12 = np.sqrt(edges_12[:-1] * edges_12[1:])
        c12 = np.zeros(centers_12.size, dtype=np.float64)
        r12 = np.zeros(centers_12.size, dtype=np.float64)
        full_db_c = 10.0 * np.log10(np.maximum(cand_psd, 1e-14))
        full_db_r = 10.0 * np.log10(np.maximum(ref_psd, 1e-14))
        for bi, (lo_b, hi_b) in enumerate(zip(edges_12[:-1], edges_12[1:])):
            bm = (ltas_freqs >= lo_b) & (ltas_freqs < hi_b)
            if np.any(bm):
                c12[bi] = 10.0 * math.log10(max(float(np.mean(cand_psd[bm])), 1e-14))
                r12[bi] = 10.0 * math.log10(max(float(np.mean(ref_psd[bm])), 1e-14))
            else:
                c12[bi] = float(np.interp(centers_12[bi], ltas_freqs, full_db_c))
                r12[bi] = float(np.interp(centers_12[bi], ltas_freqs, full_db_r))
        d12 = c12 - r12
        # Local 1/2-octave (7-semitone) running median detrend isolates narrowband comb spikes/valleys
        d12_det = d12 - signal.medfilt(d12, kernel_size=7)
        act12 = (r12 > float(np.max(r12)) - 35.0) & (c12 > float(np.max(c12)) - 45.0)
        if np.any(act12):
            act_idx = np.where(act12)[0]
            j_pk = int(np.argmax(d12_det[act12]))
            nb_spike_max = float(d12_det[act12][j_pk])
            nb_spike_hz = float(centers_12[act_idx[j_pk]])
            nb_p2v = float(np.max(d12_det[act12]) - np.min(d12_det[act12]))

    # (C) Percussion post-hit 30-180 ms tail narrowband peak-to-median (100-2500 Hz log grid)
    tail_info: dict[str, Any] | None = None
    fail_tail = False
    if mode in ("percussive", "pitched_perc") and parsed_midi.notes:
        segs_c: list[np.ndarray] = []
        segs_r: list[np.ndarray] = []
        n_len = min(len(cand_matched), len(ref_mono))
        sorted_notes = sorted(parsed_midi.notes, key=lambda n: n.start)
        for idx, nt in enumerate(sorted_notes):
            i0 = max(0, int(round((nt.start + 0.030) * sr)))
            t_cap = nt.start + 0.180
            if idx + 1 < len(sorted_notes):
                t_cap = min(t_cap, max(nt.start + 0.055, sorted_notes[idx + 1].start - 0.005))
            i1 = min(n_len, int(round(t_cap * sr)))
            if i1 - i0 >= int(0.025 * sr):
                segs_c.append(cand_matched[i0:i1])
                segs_r.append(ref_mono[i0:i1])
        if segs_c:
            ft, ptc = compute_welch_ltas(np.concatenate(segs_c), sr, 4096)
            _, ptr = compute_welch_ltas(np.concatenate(segs_r), sr, 4096)
            mt = (ft >= 100.0) & (ft <= min(2500.0, float(ft[-1])))
            if int(np.sum(mt)) >= 12:
                g_tail = np.linspace(math.log2(float(ft[mt][0])), math.log2(float(ft[mt][-1])), 500)
                st_tail = float(g_tail[1] - g_tail[0])
                wk_tail = max(3, int(round((1.0 / 3.0) / st_tail)) | 1)
                tc_l = np.interp(g_tail, np.log2(ft[mt]), 10.0 * np.log10(np.maximum(ptc[mt], 1e-14)))
                tr_l = np.interp(g_tail, np.log2(ft[mt]), 10.0 * np.log10(np.maximum(ptr[mt], 1e-14)))
                pt_c = tc_l - signal.medfilt(tc_l, kernel_size=wk_tail)
                pt_r = tr_l - signal.medfilt(tr_l, kernel_size=wk_tail)
                td_l = (tc_l - tr_l) - signal.medfilt(tc_l - tr_l, kernel_size=wk_tail)
                tail_c_p2m = float(np.max(pt_c))
                tail_r_p2m = float(np.max(pt_r))
                tail_diff_p2m = tail_c_p2m - tail_r_p2m
                tail_diff_max = float(np.max(td_l))
                tail_peak_hz = float(2.0 ** g_tail[int(np.argmax(pt_c))])
                fail_tail = tail_diff_p2m > 3.5
                tail_info = {
                    "cand_peak_to_median_db": round(tail_c_p2m, 3),
                    "ref_peak_to_median_db": round(tail_r_p2m, 3),
                    "diff_peak_to_median_db": round(tail_diff_p2m, 3),
                    "diff_spike_max_db": round(tail_diff_max, 3),
                    "cand_peak_hz": round(tail_peak_hz, 1),
                    "gate_pass": not fail_tail,
                }

    fail_narrowband = (nb_spike_max > 8.0) or (nb_p2v > 14.0)
    fail_global = (diff_max > 4.5) or (diff_p95 > 2.5)
    fail_perc_unmatched = (mode == "percussive") and (unm_max > 6.5) and (unm_p95 > 2.5)
    gate_pass = not (fail_narrowband or fail_global or fail_perc_unmatched or fail_tail)

    return {
        "cand_max_db": round(cand_max, 3),
        "ref_max_db": round(ref_max, 3),
        "diff_max_db": round(diff_max, 3),
        "cand_p95_db": round(cand_p95, 3),
        "ref_p95_db": round(ref_p95, 3),
        "diff_p95_db": round(diff_p95, 3),
        "cand_peak_hz": round(cand_peak_hz, 1),
        "unmatched_excess_max_db": round(unm_max, 3),
        "unmatched_excess_p95_db": round(unm_p95, 3),
        "unmatched_peak_hz": round(unm_peak_hz, 1),
        "top_excess_peaks": top_peaks,
        "narrowband_100_2500_spike_max_db": round(nb_spike_max, 3),
        "narrowband_100_2500_spike_hz": round(nb_spike_hz, 1) if nb_spike_hz is not None else None,
        "narrowband_100_2500_p2v_db": round(nb_p2v, 3),
        "post_hit_tail_30_180ms": tail_info,
        "gate_pass": gate_pass,
    }


def precompute_local_frame_features(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """Precompute shared 3-scale STFT frame MAEs, ERB-24 frame MAE, HNR series & RMS envelopes once."""
    n_len = max(len(cand_matched), len(ref))
    c_pad = np.pad(cand_matched, (0, n_len - len(cand_matched)))
    r_pad = np.pad(ref, (0, n_len - len(ref)))

    scales_t: list[np.ndarray] = []
    scales_mae: list[np.ndarray] = []
    erb_t = np.array([], dtype=np.float64)
    erb_mae = np.array([], dtype=np.float64)

    for sz in (512, 1024, 4096):
        hop = sz // 4
        p_c = ea.centered_stft_power(c_pad, sz, hop, n_len)
        p_r = ea.centered_stft_power(r_pad, sz, hop, n_len)
        log_c = 10.0 * np.log10(np.maximum(p_c, ea.POWER_FLOOR))
        log_r = 10.0 * np.log10(np.maximum(p_r, ea.POWER_FLOOR))
        f_mae = np.mean(np.abs(log_c - log_r), axis=1)
        f_t = np.arange(len(f_mae), dtype=np.float64) * (hop / sr)
        scales_t.append(f_t)
        scales_mae.append(f_mae)

        if sz == 4096:
            masks = ea.erb_band_masks(p_c.shape[1], sr, 24)
            ec = np.full((p_c.shape[0], 24), -120.0, dtype=np.float64)
            er = np.full((p_r.shape[0], 24), -120.0, dtype=np.float64)
            for b, m in enumerate(masks):
                if np.any(m):
                    ec[:, b] = 10.0 * np.log10(np.maximum(np.sum(p_c[:, m], axis=1), ea.POWER_FLOOR))
                    er[:, b] = 10.0 * np.log10(np.maximum(np.sum(p_r[:, m], axis=1), ea.POWER_FLOOR))
            erb_t = f_t
            erb_mae = np.mean(np.abs(ec - er), axis=1)

    ht_c, hnr_c, hrms_c = compute_frame_hnr_series(c_pad, sr, win_s=0.040, step_s=0.020)
    ht_r, hnr_r, hrms_r = compute_frame_hnr_series(r_pad, sr, win_s=0.040, step_s=0.020)
    st_c, srms_c = compute_rms_envelope(c_pad, sr, hop_s=0.050, win_s=0.200)
    st_r, srms_r = compute_rms_envelope(r_pad, sr, hop_s=0.050, win_s=0.200)

    return {
        "n_len": n_len,
        "dur": n_len / sr,
        "c_pad": c_pad,
        "r_pad": r_pad,
        "scales_t": scales_t,
        "scales_mae": scales_mae,
        "erb_t": erb_t,
        "erb_mae": erb_mae,
        "ht_c": ht_c,
        "hnr_c": hnr_c,
        "hrms_c": hrms_c,
        "ht_r": ht_r,
        "hnr_r": hnr_r,
        "hrms_r": hrms_r,
        "st_c": st_c,
        "srms_c_db": 20.0 * np.log10(np.maximum(srms_c, 1e-12)),
        "srms_r_db": 20.0 * np.log10(np.maximum(srms_r, 1e-12)),
    }


def compute_worst_1s_windows(
    feats: dict[str, Any],
    sr: int,
    parsed_midi: ParsedMidi,
    mode: str,
    cand_f0_t: np.ndarray,
    cand_f0_hz: np.ndarray,
    ref_f0_t: np.ndarray,
    ref_f0_hz: np.ndarray,
    is_master_self: bool = False,
) -> dict[str, Any]:
    """
    Detector 2: Overlapping 1.0 s (0.5 s hop) Local Glitch / Buzzer / Hum Detector.
    Computes per-window mr_stft_db, hnr_db, rms_diff_db, f0_err_cents, sustained 100ms
    voiced HNR collapse, and spurious rest-window hum; returns Top-3 worst windows.
    """
    dur = float(feats["dur"])
    n_len = int(feats["n_len"])
    c_pad = feats["c_pad"]
    r_pad = feats["r_pad"]
    scales_t = feats["scales_t"]
    scales_mae = feats["scales_mae"]
    ht_c, hnr_c, hrms_c = feats["ht_c"], feats["hnr_c"], feats["hrms_c"]
    ht_r, hnr_r, hrms_r = feats["ht_r"], feats["hnr_r"], feats["hrms_r"]
    st_c = feats["st_c"]
    srms_c_db = feats["srms_c_db"]
    srms_r_db = feats["srms_r_db"]

    # Build 50ms MIDI-active mask (with small 80ms release margin) for detecting sub-window spurious hum in rests
    in_note_50 = np.zeros(len(st_c), dtype=bool)
    for nt in parsed_midi.notes:
        in_note_50 |= (st_c >= nt.start - 0.025) & (st_c <= nt.end + 0.080)

    win_starts = [float(t) for t in np.arange(0.0, max(0.0, dur - 1.0) + 1e-6, 0.5)]
    if dur > 1.05 and (dur - 1.0 - win_starts[-1]) > 0.20:
        win_starts.append(dur - 1.0)
    if not win_starts:
        win_starts = [0.0]

    windows: list[dict[str, Any]] = []
    n_h = min(len(ht_c), len(ht_r))

    for t0 in win_starts:
        t1 = min(dur, t0 + 1.0)
        if t1 - t0 < 0.20:
            continue

        # Per-window 3-scale MR-STFT MAE (dB)
        ms_vals = []
        for ft, fmae in zip(scales_t, scales_mae):
            mk = (ft >= t0) & (ft < t1)
            if np.any(mk):
                ms_vals.append(float(np.mean(fmae[mk])))
        mr_w = 0.0 if is_master_self else (float(np.mean(ms_vals)) if ms_vals else 0.0)

        # Per-window RMS (dBFS)
        i0 = max(0, int(round(t0 * sr)))
        i1 = min(n_len, int(round(t1 * sr)))
        rc_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(c_pad[i0:i1] ** 2))), 1e-12)) if i1 > i0 else -120.0
        rr_db = 20.0 * math.log10(max(math.sqrt(float(np.mean(r_pad[i0:i1] ** 2))), 1e-12)) if i1 > i0 else -120.0
        rms_diff = 0.0 if is_master_self else (rc_db - rr_db)

        # Per-window median HNR on active frames
        hnr_c_w: float | None = None
        hnr_r_w: float | None = None
        hnr_diff: float | None = None
        min_100ms_hnr_diff: float | None = None
        if n_h > 0:
            hm = (ht_c[:n_h] >= t0) & (ht_c[:n_h] < t1)
            hc_act = hnr_c[:n_h][hm & (hrms_c[:n_h] > -45.0) & np.isfinite(hnr_c[:n_h])]
            hr_act = hnr_r[:n_h][hm & (hrms_r[:n_h] > -45.0) & np.isfinite(hnr_r[:n_h])]
            if hc_act.size >= 3:
                hnr_c_w = float(np.median(hc_act))
            if hr_act.size >= 3:
                hnr_r_w = float(np.median(hr_act))
            if hnr_c_w is not None and hnr_r_w is not None and rr_db > -45.0 and rc_db > -45.0:
                hnr_diff = 0.0 if is_master_self else (hnr_c_w - hnr_r_w)

            # Sustained ~100ms (4 consecutive 20ms-hop frames spanning 100ms) voiced-interior HNR collapse
            if not is_master_self and mode != "percussive" and np.any(hm):
                idx_hm = np.where(hm)[0]
                if idx_hm.size >= 4:
                    best_drop = 0.0
                    found_voiced = False
                    for k in range(0, idx_hm.size - 3):
                        sl = idx_hm[k : k + 4]
                        if (
                            np.all(hrms_r[sl] > -34.0)
                            and np.all(hnr_r[sl] >= 16.0)
                            and np.all(hrms_c[sl] > -45.0)
                            and np.all(np.isfinite(hnr_c[sl]))
                        ):
                            d_sub = float(np.mean(hnr_c[sl] - hnr_r[sl]))
                            if (not found_voiced) or d_sub < best_drop:
                                best_drop = d_sub
                                found_voiced = True
                    if found_voiced:
                        min_100ms_hnr_diff = best_drop

        # Spurious rest hum (whole 1s rest gate + 200ms rest sub-window outside MIDI notes)
        whole_rest_hum = (not is_master_self) and (rr_db < -55.0) and (rc_db > -45.0)
        sub_hum_excess = 0.0
        sub_hum_level = -120.0
        if not is_master_self and st_c.size > 0:
            sm_w = (st_c >= t0) & (st_c < t1) & (~in_note_50) & (srms_r_db < -46.0) & (srms_c_db > -40.0)
            if np.any(sm_w):
                excess_arr = srms_c_db[sm_w] - srms_r_db[sm_w]
                j_max = int(np.argmax(excess_arr))
                sub_hum_excess = float(excess_arr[j_max])
                sub_hum_level = float(srms_c_db[sm_w][j_max])
        sub_rest_hum = (not is_master_self) and (sub_hum_excess > 10.0) and (sub_hum_level > -40.0)
        rest_hum_flag = whole_rest_hum or sub_rest_hum

        # Per-window F0 error (cents)
        f0_err_med: float | None = None
        f0_err_p90: float | None = None
        if mode != "percussive" and cand_f0_t.size > 0 and ref_f0_t.size > 0:
            n_f = min(len(cand_f0_hz), len(ref_f0_hz))
            fm = (
                (cand_f0_t[:n_f] >= t0)
                & (cand_f0_t[:n_f] < t1)
                & np.isfinite(cand_f0_hz[:n_f])
                & np.isfinite(ref_f0_hz[:n_f])
                & (cand_f0_hz[:n_f] > 0)
                & (ref_f0_hz[:n_f] > 0)
            )
            if int(np.sum(fm)) >= 4:
                errs = np.abs(1200.0 * np.log2(cand_f0_hz[:n_f][fm] / ref_f0_hz[:n_f][fm]))
                f0_err_med = 0.0 if is_master_self else float(np.median(errs))
                f0_err_p90 = 0.0 if is_master_self else float(np.percentile(errs, 90))

        windows.append(
            {
                "t_start": round(t0, 2),
                "t_end": round(t1, 2),
                "mr_stft_db": round(mr_w, 3),
                "hnr_cand_db": round(hnr_c_w, 2) if hnr_c_w is not None else None,
                "hnr_ref_db": round(hnr_r_w, 2) if hnr_r_w is not None else None,
                "hnr_diff_db": round(hnr_diff, 2) if hnr_diff is not None else None,
                "min_100ms_hnr_diff_db": round(min_100ms_hnr_diff, 2) if min_100ms_hnr_diff is not None else None,
                "rms_cand_db": round(rc_db, 2),
                "rms_ref_db": round(rr_db, 2),
                "rms_diff_db": round(rms_diff, 2),
                "f0_err_cents": round(f0_err_med, 1) if f0_err_med is not None else None,
                "f0_err_p90_cents": round(f0_err_p90, 1) if f0_err_p90 is not None else None,
                "rest_hum_detected": rest_hum_flag,
                "rest_hum_excess_db": round(sub_hum_excess if sub_rest_hum else (rms_diff if whole_rest_hum else 0.0), 2),
            }
        )

    if not windows:
        return {
            "window_count": 0,
            "mean_mr_stft_db": 0.0,
            "worst_1s_mr_stft_db": 0.0,
            "min_voiced_hnr_diff_db": 0.0,
            "min_voiced_100ms_hnr_diff_db": 0.0,
            "spurious_rest_hum_detected": False,
            "gate_pass": True,
            "top3": [],
        }

    mean_mr = float(np.mean([w["mr_stft_db"] for w in windows]))
    worst_mr = max(w["mr_stft_db"] for w in windows)
    hnr_diffs = [w["hnr_diff_db"] for w in windows if w["hnr_diff_db"] is not None]
    min_hnr_diff = min(hnr_diffs) if hnr_diffs else 0.0
    sub_hnr_diffs = [w["min_100ms_hnr_diff_db"] for w in windows if w["min_100ms_hnr_diff_db"] is not None]
    min_100ms_hnr = min(sub_hnr_diffs) if sub_hnr_diffs else 0.0
    any_rest_hum = any(w["rest_hum_detected"] for w in windows)

    # Classify cause & rank each window by local severity
    for w in windows:
        mr_ex = max(0.0, w["mr_stft_db"] - mean_mr)
        hd = w["hnr_diff_db"]
        shd = w["min_100ms_hnr_diff_db"]
        rd = w["rms_diff_db"]
        rr = w["rms_ref_db"]
        f0e = w["f0_err_cents"]
        f0p90 = w["f0_err_p90_cents"]

        is_buzzer = (
            (w["mr_stft_db"] > mean_mr + 5.0)
            or (mode != "percussive" and hd is not None and hd < -10.0)
            or (mode != "percussive" and shd is not None and shd < -12.0)
        )
        if w["rest_hum_detected"] and is_buzzer:
            cause = "LOCAL_BUZZER_AND_HUM"
        elif w["rest_hum_detected"]:
            cause = "SPURIOUS_HUM"
        elif is_buzzer:
            cause = "LOCAL_BUZZER_OR_GLITCH"
        elif mode != "percussive" and ((f0e is not None and f0e > 50.0) or (f0p90 is not None and f0p90 > 90.0)):
            cause = "LOCAL_PITCH_GLITCH"
        elif rr > -32.0 and rd < -6.0:
            cause = "LOCAL_LEVEL_COLLAPSE"
        elif rr > -32.0 and rd > 6.0:
            cause = "LOCAL_LEVEL_SURGE"
        else:
            cause = "LOCAL_SPECTRAL_SPIKE"

        score = (
            mr_ex * 1.2
            + (max(0.0, -hd - 4.0) * 0.9 if (mode != "percussive" and hd is not None) else 0.0)
            + (max(0.0, -shd - 8.0) * 0.75 if (mode != "percussive" and shd is not None) else 0.0)
            + (12.0 + max(0.0, w["rest_hum_excess_db"]) * 0.4 if w["rest_hum_detected"] else 0.0)
            + (max(0.0, abs(rd) - 5.0) * 0.55 if rr > -32.0 else 0.0)
            + (max(0.0, f0e - 30.0) * 0.08 if (mode != "percussive" and f0e is not None) else 0.0)
        )
        w["cause"] = cause
        w["severity_score"] = round(score, 3)

    # Greedy non-overlapping NMS for Top-3 distinct worst windows (prefer >= 1.0 s separation)
    ranked = sorted(windows, key=lambda x: (-x["severity_score"], -x["mr_stft_db"]))
    top3: list[dict[str, Any]] = []
    for cand_w in ranked:
        if all(abs(cand_w["t_start"] - picked["t_start"]) >= 1.0 for picked in top3):
            top3.append(cand_w)
            if len(top3) == 3:
                break
    if len(top3) < 3:
        for cand_w in ranked:
            if cand_w not in top3:
                top3.append(cand_w)
                if len(top3) == 3:
                    break

    for rank_i, w in enumerate(top3, start=1):
        w["label"] = f"W{rank_i}"
        parts = [f"MR-STFT {w['mr_stft_db']:.1f} dB"]
        if mode != "percussive":
            if w["hnr_diff_db"] is not None and w["hnr_diff_db"] <= -4.0:
                parts.append(f"HNR Δ {w['hnr_diff_db']:+.1f} dB")
            elif w["min_100ms_hnr_diff_db"] is not None and w["min_100ms_hnr_diff_db"] <= -10.0:
                parts.append(f"100ms HNR Δ {w['min_100ms_hnr_diff_db']:+.1f} dB")
        if w["rest_hum_detected"]:
            parts.append(f"rest energy {w['rest_hum_excess_db']:+.1f} dB")
        elif w["rms_ref_db"] > -35.0 and abs(w["rms_diff_db"]) >= 5.0:
            parts.append(f"RMS Δ {w['rms_diff_db']:+.1f} dB")
        if w["f0_err_cents"] is not None and w["f0_err_cents"] >= 35.0:
            parts.append(f"F0 {w['f0_err_cents']:.0f}c")
        w["summary"] = f"t={w['t_start']:.1f}-{w['t_end']:.1f}s: {' / '.join(parts)} -> {w['cause']}"

    fail_mr = (worst_mr > mean_mr + 5.0)
    fail_hnr = (mode != "percussive") and ((min_hnr_diff < -10.0) or (min_100ms_hnr < -12.0))
    fail_hum = any_rest_hum
    gate_pass = is_master_self or (not (fail_mr or fail_hnr or fail_hum))

    return {
        "window_count": len(windows),
        "mean_mr_stft_db": round(mean_mr, 3),
        "worst_1s_mr_stft_db": round(worst_mr, 3),
        "worst_minus_mean_mr_stft_db": round(worst_mr - mean_mr, 3),
        "min_voiced_hnr_diff_db": round(min_hnr_diff, 2),
        "min_voiced_100ms_hnr_diff_db": round(min_100ms_hnr, 2),
        "spurious_rest_hum_detected": any_rest_hum,
        "gate_pass": gate_pass,
        "top3": top3,
    }


def compute_high_register_stability(
    feats: dict[str, Any],
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    parsed_midi: ParsedMidi,
    mode: str,
    is_master_self: bool = False,
) -> dict[str, Any] | None:
    """
    Detector 4: Upper-Register Collapse Detector (for pitched instruments).
    Splits active MIDI notes into upper-third vs lower-two-thirds pitch register and
    compares frame MR-STFT, ERB-24, chroma cosine, and register RMS balance.
    """
    if mode not in ("pitched", "pitched_perc") or not parsed_midi.notes:
        return None
    pitches = [n.note for n in parsed_midi.notes]
    p_min, p_max = min(pitches), max(pitches)
    if p_max - p_min < 5:
        return None

    p_cut = p_min + (2.0 / 3.0) * (p_max - p_min)
    dur = float(feats["dur"])
    t_grid = np.arange(0.0, dur, 0.020, dtype=np.float64)
    if t_grid.size < 10:
        return None

    hi_mask = np.zeros(t_grid.size, dtype=bool)
    lo_mask = np.zeros(t_grid.size, dtype=bool)
    for i, t_cur in enumerate(t_grid):
        act = [n.note for n in parsed_midi.notes if n.start <= t_cur <= n.end]
        if act:
            if max(act) >= p_cut:
                hi_mask[i] = True
            else:
                lo_mask[i] = True

    if int(np.sum(hi_mask)) < 5 or int(np.sum(lo_mask)) < 5:
        return None

    # Interpolate precomputed 3-scale MR-STFT and ERB-24 frame errors onto t_grid
    mr_scales = [np.interp(t_grid, ft, fmae) for ft, fmae in zip(feats["scales_t"], feats["scales_mae"])]
    mr_t = np.mean(mr_scales, axis=0)
    erb_t = np.interp(t_grid, feats["erb_t"], feats["erb_mae"]) if feats["erb_t"].size > 0 else np.zeros_like(t_grid)

    # Spectral-peak chroma cosine similarity at 50ms hop (canonical eval_acoustics definition)
    size_ch = ea.next_pow2(int(round(sr * 0.17)))
    ch_times: list[float] = []
    ch_vals: list[float] = []
    n_ch_frames = max(1, int(dur / ea.FRAME_HOP_SECONDS))
    for fi in range(n_ch_frames):
        tc = (fi + 0.5) * ea.FRAME_HOP_SECONDS
        ctr = int(round(tc * sr))
        if is_master_self:
            ch_times.append(tc)
            ch_vals.append(1.0)
        else:
            p_c = ea.spectral_peaks(ea.single_frame_power(cand_matched, ctr, size_ch), sr)
            p_r = ea.spectral_peaks(ea.single_frame_power(ref, ctr, size_ch), sr)
            ch_c = ea.peaks_to_chroma(p_c)
            ch_r = ea.peaks_to_chroma(p_r)
            if float(np.sum(ch_r)) > 0.0 or float(np.sum(ch_c)) > 0.0:
                ch_times.append(tc)
                ch_vals.append(float(ea.cosine_sim(ch_c, ch_r)))
    ch_t = np.interp(t_grid, ch_times, ch_vals) if ch_times else np.ones_like(t_grid)

    # Register RMS balance on 20ms grid (catches high-register volume collapse like Violin E5-E6)
    rt_c, r_c = compute_rms_envelope(feats["c_pad"], sr, hop_s=0.020, win_s=0.040)
    rt_r, r_r = compute_rms_envelope(feats["r_pad"], sr, hop_s=0.020, win_s=0.040)
    rc_db = np.interp(t_grid, rt_c, 20.0 * np.log10(np.maximum(r_c, 1e-9)))
    rr_db = np.interp(t_grid, rt_r, 20.0 * np.log10(np.maximum(r_r, 1e-9)))
    rms_diff_t = rc_db - rr_db

    hi_mr = 0.0 if is_master_self else float(np.mean(mr_t[hi_mask]))
    lo_mr = 0.0 if is_master_self else float(np.mean(mr_t[lo_mask]))
    mr_diff = hi_mr - lo_mr

    hi_erb = 0.0 if is_master_self else float(np.mean(erb_t[hi_mask]))
    lo_erb = 0.0 if is_master_self else float(np.mean(erb_t[lo_mask]))
    erb_diff = hi_erb - lo_erb

    hi_ch = 1.0 if is_master_self else float(np.mean(ch_t[hi_mask]))
    lo_ch = 1.0 if is_master_self else float(np.mean(ch_t[lo_mask]))
    ch_diff = hi_ch - lo_ch

    hi_rms_diff = 0.0 if is_master_self else float(np.mean(rms_diff_t[hi_mask]))
    lo_rms_diff = 0.0 if is_master_self else float(np.mean(rms_diff_t[lo_mask]))
    rms_collapse = hi_rms_diff - lo_rms_diff

    gate_pass = is_master_self or not (
        (ch_diff < -0.15) or (mr_diff > 3.5) or (erb_diff > 3.5) or (rms_collapse < -4.5)
    )

    return {
        "pitch_range": [midi_note_name(p_min), midi_note_name(p_max)],
        "upper_third_cutoff_midi": round(p_cut, 2),
        "upper_third_cutoff_name": midi_note_name(int(round(p_cut))),
        "upper_third_frames": int(np.sum(hi_mask)),
        "lower_two_thirds_frames": int(np.sum(lo_mask)),
        "upper_third_mr_stft_db": round(hi_mr, 3),
        "lower_two_thirds_mr_stft_db": round(lo_mr, 3),
        "mr_stft_diff_db": round(mr_diff, 3),
        "upper_third_erb_24_db": round(hi_erb, 3),
        "lower_two_thirds_erb_24_db": round(lo_erb, 3),
        "erb_24_diff_db": round(erb_diff, 3),
        "upper_third_chroma": round(hi_ch, 4),
        "lower_two_thirds_chroma": round(lo_ch, 4),
        "chroma_diff": round(ch_diff, 4),
        "upper_third_rms_diff_db": round(hi_rms_diff, 2),
        "lower_two_thirds_rms_diff_db": round(lo_rms_diff, 2),
        "rms_collapse_db": round(rms_collapse, 2),
        "gate_pass": gate_pass,
    }


def compute_dynamic_expression_fidelity(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    parsed_midi: ParsedMidi,
    mode: str,
    phrase_dr_cand: float,
    phrase_dr_ref: float,
    is_master_self: bool = False,
) -> dict[str, Any]:
    """
    Detector 5: Emotional Contrast / Phrasing Detector.
    Measures per-note RMS loudness Pearson correlation (note_loudness_corr) and
    dynamic range ratio (cand_dr_db / ref_dr_db) across all MIDI notes in score.mid.
    """
    notes = sorted(parsed_midi.notes, key=lambda n: n.start)
    n_len = min(len(cand_matched), len(ref))
    cand_dbs: list[float] = []
    ref_dbs: list[float] = []

    for idx, nt in enumerate(notes):
        i0 = max(0, int(round(nt.start * sr)))
        if mode == "percussive":
            next_t = notes[idx + 1].start if idx + 1 < len(notes) else (nt.start + 0.18)
            win_end = min(max(nt.end, nt.start + 0.06), max(nt.start + 0.05, min(next_t, nt.start + 0.18)))
        else:
            win_end = max(nt.end, nt.start + 0.05)
        i1 = min(n_len, int(round(win_end * sr)))
        if i1 <= i0 + 16:
            continue
        ec = math.sqrt(float(np.mean(cand_matched[i0:i1] ** 2)))
        er = math.sqrt(float(np.mean(ref[i0:i1] ** 2)))
        cand_dbs.append(20.0 * math.log10(max(ec, 1e-7)))
        ref_dbs.append(20.0 * math.log10(max(er, 1e-7)))

    if len(ref_dbs) < 4:
        return {
            "note_count": len(ref_dbs),
            "note_loudness_corr": 1.0,
            "cand_dr_db": round(phrase_dr_cand, 3),
            "ref_dr_db": round(phrase_dr_ref, 3),
            "dr_diff_db": round(phrase_dr_cand - phrase_dr_ref, 3),
            "dr_ratio": round(phrase_dr_cand / max(phrase_dr_ref, 1.0), 3),
            "phrase_dr_diff_db": round(phrase_dr_cand - phrase_dr_ref, 3),
            "gate_pass": True,
        }

    c_arr = np.array(cand_dbs, dtype=np.float64)
    r_arr = np.array(ref_dbs, dtype=np.float64)
    # Exclude completely silent MIDI notes in reference (>45 dB below loudest note) if enough active remain
    act = r_arr >= (float(np.max(r_arr)) - 45.0)
    if int(np.sum(act)) >= 4:
        c_arr = c_arr[act]
        r_arr = r_arr[act]

    if is_master_self:
        corr = 1.0
    elif float(np.std(c_arr)) > 1e-9 and float(np.std(r_arr)) > 1e-9:
        corr = float(np.corrcoef(c_arr, r_arr)[0, 1])
    else:
        corr = 0.0

    cand_dr = float(np.percentile(c_arr, 95) - np.percentile(c_arr, 5))
    ref_dr = float(np.percentile(r_arr, 95) - np.percentile(r_arr, 5))
    dr_diff = 0.0 if is_master_self else (cand_dr - ref_dr)
    dr_ratio = 1.0 if is_master_self else (cand_dr / max(ref_dr, 1.0))
    phrase_dr_diff = 0.0 if is_master_self else (phrase_dr_cand - phrase_dr_ref)

    gate_pass = is_master_self or not (
        (corr < 0.60) or (abs(dr_diff) > 6.0) or (phrase_dr_diff < -3.0)
    )

    return {
        "note_count": int(c_arr.size),
        "note_loudness_corr": round(corr, 4),
        "cand_dr_db": round(cand_dr, 3),
        "ref_dr_db": round(ref_dr, 3),
        "dr_diff_db": round(dr_diff, 3),
        "dr_ratio": round(dr_ratio, 3),
        "cand_phrase_dr_db": round(phrase_dr_cand, 3),
        "ref_phrase_dr_db": round(phrase_dr_ref, 3),
        "phrase_dr_diff_db": round(phrase_dr_diff, 3),
        "gate_pass": gate_pass,
    }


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

    # LTAS Spectral Roughness / Comb-Peakiness (100-2500 Hz uniform log-frequency grid minus 1/3-oct running median;
    # avoids linear-bin 3:1 high-frequency dilution and sm_w=25 low-frequency boundary chop)
    ltas_f, ltas_psd = compute_welch_ltas(mono, sr, 8192)
    rm_mask = (ltas_f >= 100.0) & (ltas_f <= min(2500.0, float(ltas_f[-1])))
    f_rm = ltas_f[rm_mask]
    if f_rm.size >= 16:
        ltas_db = 10.0 * np.log10(np.maximum(ltas_psd[rm_mask], 1e-14))
        g_rm = np.linspace(math.log2(float(f_rm[0])), math.log2(float(f_rm[-1])), 500)
        step_rm = float(g_rm[1] - g_rm[0])
        wk_rm = max(3, int(round((1.0 / 3.0) / step_rm)) | 1)
        ltas_log = np.interp(g_rm, np.log2(f_rm), ltas_db)
        ltas_roughness_db = float(np.std(ltas_log - signal.medfilt(ltas_log, kernel_size=wk_rm)))
    else:
        ltas_roughness_db = 0.0

    # Autocorrelation HNR (Boersma method) on active 40ms frames (vectorized)
    _, hnr_series, hrms_db = compute_frame_hnr_series(mono, sr, win_s=0.040, step_s=0.020)
    if hrms_db.size > 0:
        pk_db = float(np.max(hrms_db))
        active_hnr = hnr_series[(hrms_db > max(-100.0, pk_db - 30.46)) & np.isfinite(hnr_series)]
        mean_hnr_db = float(np.median(active_hnr)) if active_hnr.size > 0 else 0.0
    else:
        mean_hnr_db = 0.0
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
            "ratio": round(c_rise / max(r_rise, 0.1), 3) if r_rise >= 0.5 else 1.0,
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


# ---------------------------------------------------------------------------
# PART B2: v3 MICRO-PHYSICS METRICS (PURE NUMPY / SCIPY / LIBROSA, ZERO TORCH)
# ---------------------------------------------------------------------------


def compute_hpss_split(mono: np.ndarray, margin: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Fast harmonic-percussive separation via librosa STFT median filtering."""
    h, p = librosa.effects.hpss(mono.astype(np.float32), n_fft=2048, hop_length=512, margin=margin)
    return h.astype(np.float64), p.astype(np.float64)


def compute_hpss_dual_track(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    ref_hpss: tuple[np.ndarray, np.ndarray] | None = None,
    is_master_self: bool = False,
) -> dict[str, Any]:
    """
    v3 Detector A: HPSS Dual-Track Metric Suite.
    Separates Harmonic (sustained tonal body) and Percussive (pluck nail / bow grab / mallet strike / rosin noise)
    components so L1 broadband averages cannot mask transient collapse or excessive scrape/buzz.
    """
    h_ref, p_ref = ref_hpss if ref_hpss is not None else compute_hpss_split(ref)
    if is_master_self:
        h_cand, p_cand = h_ref, p_ref
    else:
        h_cand, p_cand = compute_hpss_split(cand_matched)

    e_h_ref = float(np.mean(h_ref * h_ref))
    e_p_ref = float(np.mean(p_ref * p_ref))
    e_h_cand = float(np.mean(h_cand * h_cand))
    e_p_cand = float(np.mean(p_cand * p_cand))

    ph_ref_db = 10.0 * math.log10(max(e_p_ref, 1e-18) / max(e_h_ref, 1e-18))
    ph_cand_db = 10.0 * math.log10(max(e_p_cand, 1e-18) / max(e_h_cand, 1e-18))
    ph_diff_db = 0.0 if is_master_self else (ph_cand_db - ph_ref_db)

    if is_master_self:
        h_mr = 0.0
        h_erb = 0.0
        p_mr = 0.0
        p_erb = 0.0
        h_six = {b[0]: 0.0 for b in SIX_BANDS}
        p_six = {b[0]: 0.0 for b in SIX_BANDS}
    else:
        h_dist = ea.compute_reference_distances(h_cand, h_ref, sr)
        p_dist = ea.compute_reference_distances(p_cand, p_ref, sr)
        h_mr = float(h_dist["mr_stft"]["mean_log_magnitude_mae_db"])
        h_erb = float(h_dist["erb_24band"]["erb_mae_db"])
        p_mr = float(p_dist["mr_stft"]["mean_log_magnitude_mae_db"])
        p_erb = float(p_dist["erb_24band"]["erb_mae_db"])
        h_six, _, _, _ = compute_six_band_bias(h_cand, h_ref, sr)
        p_six, _, _, _ = compute_six_band_bias(p_cand, p_ref, sr)

    return {
        "harmonic_mr_stft_mae_db": round(h_mr, 3),
        "harmonic_erb_24_mae_db": round(h_erb, 3),
        "harmonic_six_band_bias_db": h_six,
        "percussive_mr_stft_mae_db": round(p_mr, 3),
        "percussive_erb_24_mae_db": round(p_erb, 3),
        "percussive_six_band_bias_db": p_six,
        "percussive_to_harmonic_ratio_db": {
            "cand": round(ph_cand_db, 3),
            "ref": round(ph_ref_db, 3),
            "diff_db": round(ph_diff_db, 3),
        },
    }


def compute_attack_window_metrics(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    onset_times: list[float],
    is_master_self: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    v3 Detector B: Onset-Aligned -5..+80 ms High-Resolution Attack Window Analysis.
    Averages aligned 512-pt/64-hop (~1.3 ms) STFTs across active onsets to isolate
    0..60 ms attack transient fidelity and attack-vs-sustain HF contrast.
    """
    pre_s = 0.005
    post_s = 0.080
    n_pre = int(round(pre_s * sr))
    n_post = int(round(post_s * sr))
    win_len = n_pre + n_post
    n_fft = 512
    hop = 64
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    win = np.hanning(n_fft)
    win_e = float(np.sum(win * win))

    n_len = min(len(cand_matched), len(ref))
    global_pk = float(np.max(np.abs(ref[:n_len]))) if n_len > 0 else 1.0
    selected_onsets: list[float] = []
    for t0 in onset_times:
        if selected_onsets and (t0 - selected_onsets[-1]) < 0.070:
            continue
        s0 = max(0, int(round((t0 - 0.008) * sr)))
        s1 = min(n_len, int(round((t0 + 0.060) * sr)))
        if s1 > s0 + n_fft and float(np.max(np.abs(ref[s0:s1]))) >= 0.08 * global_pk:
            selected_onsets.append(float(t0))
        if len(selected_onsets) >= 48:
            break

    if not selected_onsets:
        selected_onsets = [find_major_onset_time(ref, sr, onset_times)]

    n_frames = max(1, 1 + (win_len - n_fft) // hop)
    times_ms = (np.arange(n_frames, dtype=np.float64) * hop + 0.5 * n_fft - n_pre) * (1000.0 / sr)
    acc_c = np.zeros((n_frames, len(freqs)), dtype=np.float64)
    acc_r = np.zeros((n_frames, len(freqs)), dtype=np.float64)
    sus_hf_c: list[float] = []
    sus_hf_r: list[float] = []
    att_hf_c: list[float] = []
    att_hf_r: list[float] = []
    hf_mask = (freqs >= 2500.0) & (freqs <= min(16000.0, sr * 0.48))
    att_t_mask = (times_ms >= 0.0) & (times_ms <= 40.0)
    used = 0

    for t0 in selected_onsets:
        ctr = int(round(t0 * sr))
        i0 = ctr - n_pre
        i1 = ctr + n_post
        seg_c = np.zeros(win_len, dtype=np.float64)
        seg_r = np.zeros(win_len, dtype=np.float64)
        s0 = max(0, i0)
        s1 = min(n_len, i1)
        if s1 <= s0 + n_fft:
            continue
        seg_c[s0 - i0 : s1 - i0] = cand_matched[s0:s1]
        seg_r[s0 - i0 : s1 - i0] = ref[s0:s1]

        fr_c = np.lib.stride_tricks.sliding_window_view(seg_c, n_fft)[::hop][:n_frames]
        fr_r = np.lib.stride_tricks.sliding_window_view(seg_r, n_fft)[::hop][:n_frames]
        sc = np.fft.rfft(fr_c * win[None, :], axis=1)
        sr_f = np.fft.rfft(fr_r * win[None, :], axis=1)
        pc = (sc.real**2 + sc.imag**2) / (n_fft * win_e)
        pr = (sr_f.real**2 + sr_f.imag**2) / (n_fft * win_e)
        acc_c += pc
        acc_r += pr
        used += 1

        # Attack (0..40ms) vs Sustain (80..220ms) HF energy contrast
        if np.any(att_t_mask) and np.any(hf_mask):
            att_hf_c.append(float(np.mean(pc[att_t_mask][:, hf_mask])))
            att_hf_r.append(float(np.mean(pr[att_t_mask][:, hf_mask])))
        su0 = ctr + int(round(0.080 * sr))
        su1 = min(n_len, ctr + int(round(0.220 * sr)))
        if su1 - su0 >= n_fft:
            sf_c = np.lib.stride_tricks.sliding_window_view(cand_matched[su0:su1], n_fft)[:: (n_fft // 2)]
            sf_r = np.lib.stride_tricks.sliding_window_view(ref[su0:su1], n_fft)[:: (n_fft // 2)]
            spc = np.fft.rfft(sf_c * win[None, :], axis=1)
            spr = np.fft.rfft(sf_r * win[None, :], axis=1)
            sus_hf_c.append(float(np.mean(((spc.real**2 + spc.imag**2) / (n_fft * win_e))[:, hf_mask])))
            sus_hf_r.append(float(np.mean(((spr.real**2 + spr.imag**2) / (n_fft * win_e))[:, hf_mask])))

    if used > 0:
        acc_c /= used
        acc_r /= used

    db_c = 10.0 * np.log10(np.maximum(acc_c, 1e-12))
    db_r = 10.0 * np.log10(np.maximum(acc_r, 1e-12))
    win_0_60 = (times_ms >= 0.0) & (times_ms <= 60.0)
    f_eval = (freqs >= 80.0) & (freqs <= min(16000.0, sr * 0.48))
    if np.any(win_0_60) and np.any(f_eval):
        mae_0_60 = 0.0 if is_master_self else float(np.mean(np.abs(db_c[win_0_60][:, f_eval] - db_r[win_0_60][:, f_eval])))
    else:
        mae_0_60 = 0.0

    att_six_bias: dict[str, float] = {}
    mean_pc_60 = np.mean(acc_c[win_0_60], axis=0) if np.any(win_0_60) else np.mean(acc_c, axis=0)
    mean_pr_60 = np.mean(acc_r[win_0_60], axis=0) if np.any(win_0_60) else np.mean(acc_r, axis=0)
    for key, _, lo, hi in SIX_BANDS:
        bm = (freqs >= lo) & (freqs < min(hi, sr * 0.5))
        if np.any(bm) and not is_master_self:
            ec = float(np.sum(mean_pc_60[bm]))
            er = float(np.sum(mean_pr_60[bm]))
            att_six_bias[key] = round(10.0 * math.log10(max(ec, 1e-18) / max(er, 1e-18)), 3)
        else:
            att_six_bias[key] = 0.0

    if att_hf_r and sus_hf_r:
        c_contrast = 10.0 * math.log10(max(float(np.mean(att_hf_c)), 1e-18) / max(float(np.mean(sus_hf_c)), 1e-18))
        r_contrast = 10.0 * math.log10(max(float(np.mean(att_hf_r)), 1e-18) / max(float(np.mean(sus_hf_r)), 1e-18))
        contrast_diff = 0.0 if is_master_self else (c_contrast - r_contrast)
    else:
        c_contrast, r_contrast, contrast_diff = 0.0, 0.0, 0.0

    summary = {
        "aligned_onset_count": int(used),
        "attack_0_60ms_mae_db": round(mae_0_60, 3),
        "attack_0_60ms_six_band_bias_db": att_six_bias,
        "attack_vs_sustain_hf_contrast_db": {
            "cand": round(c_contrast, 3),
            "ref": round(r_contrast, 3),
            "diff_db": round(contrast_diff, 3),
        },
    }
    plot_data = {
        "times_ms": times_ms,
        "freqs_hz": freqs,
        "cand_db_ft": db_c.T,
        "ref_db_ft": db_r.T,
    }
    return summary, plot_data


def is_free_decay_pitched(inst_slug: str, mode: str) -> bool:
    """True for free-decay pitched instruments where sustain sawtooth/periodicity gates apply."""
    if mode != "pitched":
        return False
    return inst_slug.lower() in (
        "classical_guitar",
        "guzheng",
        "pipa",
        "concert_piano",
        "piano",
        "harpsichord",
        "concert_harpsichord",
        "marimba",
    )


def is_bowed_or_wind(inst_slug: str) -> bool:
    """True for self-sustained Helmholtz bowed/wind instruments."""
    return inst_slug.lower() in (
        "violin",
        "concert_violin",
        "bowed_cello",
        "cello",
        "erhu",
        "clarinet",
        "concert_flute",
        "flute",
        "trumpet",
    )


def compute_harmonic_ratio_waterfall(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    parsed_midi: ParsedMidi,
    mode: str,
    is_master_self: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    """
    v4 Detector C: Pitchwheel-Aware Normalized f/f0 = [0.5, 1..10] Harmonic Decay Waterfall (0..600 ms).
    Exposes overtone collapse (e.g. high-register H2-H5 sine collapse), muted upper harmonics,
    and subharmonic wolf notes (0.5*f0) that broadband STFT averages completely hide.
    """
    if mode not in ("pitched", "pitched_perc") or not parsed_midi.notes:
        return None, None

    n_fft = 2048
    hop = 256
    n_len = max(len(cand_matched), len(ref))
    c_pad = np.pad(cand_matched, (0, n_len - len(cand_matched)))
    r_pad = np.pad(ref, (0, n_len - len(ref)))
    p_c = ea.centered_stft_power(c_pad, n_fft, hop, n_len)
    p_r = ea.centered_stft_power(r_pad, n_fft, hop, n_len)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    times = np.arange(p_c.shape[0], dtype=np.float64) * (hop / sr)

    ratios = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0], dtype=np.float64)
    t_rel_ms = np.arange(0.0, 601.0, 20.0, dtype=np.float64)  # 31 time slices: 0..600 ms
    n_h = len(ratios)
    n_t = len(t_rel_ms)

    sum_c = np.zeros((n_h, n_t), dtype=np.float64)
    sum_r = np.zeros((n_h, n_t), dtype=np.float64)
    cnt = np.zeros((n_h, n_t), dtype=np.float64)

    cand_notes = [n for n in parsed_midi.notes if (n.end - n.start) >= 0.065]
    if not cand_notes:
        cand_notes = parsed_midi.notes[:40]
    else:
        cand_notes = cand_notes[:48]

    for nt in cand_notes:
        for ti, tms in enumerate(t_rel_ms):
            t_abs = nt.start + tms * 1e-3
            if t_abs > min(nt.end - 0.010, times[-1] if times.size else 0.0):
                break
            fi = int(round(t_abs * sr / hop))
            if fi < 0 or fi >= p_c.shape[0]:
                continue
            semi = parsed_midi.pitch_offset_at(float(t_abs), nt.channel)
            f0 = ea.midi_to_hz(nt.note + semi)
            if f0 < 40.0:
                continue

            # Reference fundamental bin energy for normalizing harmonic balance
            bw1 = max(18.0, f0 * 0.04)
            m1 = (freqs >= f0 - bw1) & (freqs <= f0 + bw1)
            if not np.any(m1):
                continue
            e1_c = float(np.sum(p_c[fi, m1]))
            e1_r = float(np.sum(p_r[fi, m1]))
            if e1_r <= 1e-11:
                continue
            e1_c_safe = max(e1_c, 1e-14)

            for hi, mult in enumerate(ratios):
                fh = f0 * mult
                if fh >= sr * 0.45 or fh < 25.0:
                    continue
                bwh = max(18.0, fh * 0.038)
                mh = (freqs >= fh - bwh) & (freqs <= fh + bwh)
                if not np.any(mh):
                    continue
                eh_c = float(np.sum(p_c[fi, mh]))
                eh_r = float(np.sum(p_r[fi, mh]))
                sum_c[hi, ti] += 10.0 * math.log10(max(eh_c, 1e-15) / e1_c_safe)
                sum_r[hi, ti] += 10.0 * math.log10(max(eh_r, 1e-15) / e1_r)
                cnt[hi, ti] += 1.0

    valid = cnt >= 2.0
    wf_c = np.where(valid, sum_c / np.maximum(cnt, 1.0), np.nan)
    wf_r = np.where(valid, sum_r / np.maximum(cnt, 1.0), np.nan)
    wf_diff = np.zeros_like(wf_c) if is_master_self else (wf_c - wf_r)

    # Indices: 0->0.5, 1->1.0, 2..5->H2..H5, 6..10->H6..H10
    v_h2_10 = valid[2:, :]
    v_h2_5 = valid[2:6, :]
    v_h6_10 = valid[6:, :]
    v_h05 = valid[0, :]

    mae_h2_10 = 0.0 if (is_master_self or not np.any(v_h2_10)) else float(np.mean(np.abs(wf_diff[2:, :][v_h2_10])))
    mae_h2_5 = 0.0 if (is_master_self or not np.any(v_h2_5)) else float(np.mean(np.abs(wf_diff[2:6, :][v_h2_5])))
    bias_h2_5 = 0.0 if (is_master_self or not np.any(v_h2_5)) else float(np.mean(wf_diff[2:6, :][v_h2_5]))
    bias_h6_10 = 0.0 if (is_master_self or not np.any(v_h6_10)) else float(np.mean(wf_diff[6:, :][v_h6_10]))
    h05_cand = float(np.nanmean(wf_c[0, v_h05])) if np.any(v_h05) else -60.0
    h05_ref = float(np.nanmean(wf_r[0, v_h05])) if np.any(v_h05) else -60.0
    h05_excess = 0.0 if is_master_self else (h05_cand - h05_ref)

    # Upper-harmonic (H4..H8) decay slope difference over 0..60 ms vs 140..360 ms (dB per 100 ms)
    t_early = (t_rel_ms >= 0.0) & (t_rel_ms <= 60.0)
    t_late = (t_rel_ms >= 140.0) & (t_rel_ms <= 360.0)
    early_c = wf_c[4:9, t_early]
    late_c = wf_c[4:9, t_late]
    early_r = wf_r[4:9, t_early]
    late_r = wf_r[4:9, t_late]
    if np.any(np.isfinite(early_c)) and np.any(np.isfinite(late_c)) and np.any(np.isfinite(early_r)) and np.any(np.isfinite(late_r)):
        slope_c = (float(np.nanmean(late_c)) - float(np.nanmean(early_c))) / 2.20
        slope_r = (float(np.nanmean(late_r)) - float(np.nanmean(early_r))) / 2.20
        slope_diff = 0.0 if is_master_self else (slope_c - slope_r)
    else:
        slope_c, slope_r, slope_diff = 0.0, 0.0, 0.0

    per_harmonic_bias: dict[str, float | None] = {}
    for hi, mult in enumerate(ratios):
        key = "H0.5" if mult < 1.0 else f"H{int(mult)}"
        if np.any(valid[hi]):
            per_harmonic_bias[key] = round(float(np.nanmean(wf_diff[hi, valid[hi]])), 2)
        else:
            per_harmonic_bias[key] = None

    summary = {
        "notes_analyzed": len(cand_notes),
        "overtone_h2_h10_mae_db": round(mae_h2_10, 3),
        "overtone_h2_h5_mae_db": round(mae_h2_5, 3),
        "overtone_h2_h5_bias_db": round(bias_h2_5, 3),
        "overtone_h6_h10_bias_db": round(bias_h6_10, 3),
        "subharmonic_h05_cand_db": round(h05_cand, 2),
        "subharmonic_h05_ref_db": round(h05_ref, 2),
        "subharmonic_h05_excess_db": round(h05_excess, 3),
        "harmonic_decay_slope_db_per_100ms": {
            "cand": round(slope_c, 3),
            "ref": round(slope_r, 3),
            "diff": round(slope_diff, 3),
        },
        "per_harmonic_bias_db": per_harmonic_bias,
    }
    plot_data = {
        "ratios": ratios,
        "t_rel_ms": t_rel_ms,
        "wf_cand_db": wf_c,
        "wf_ref_db": wf_r,
        "wf_diff_db": wf_diff,
    }
    return summary, plot_data


def compute_mps_distance(
    cand_matched: np.ndarray,
    ref: np.ndarray,
    sr: int,
    is_master_self: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """
    v3 Detector D: Pure-NumPy 2D Modulation Power Spectrum (MPS / JTFS-style texture invariant).
    Measures joint temporal modulation (0.5..45 Hz: vibrato, yaozhi/lunzhi tremolo, rosin chatter)
    x spectral modulation (0..6 cyc/oct: broad formants vs sharp comb ringing). Zero PyTorch needed.
    """
    hop = max(1, int(round(sr * 0.010)))  # 10 ms hop -> 100 Hz temporal frame rate (50 Hz Nyquist)
    n_fft = 2048
    n_len = max(len(cand_matched), len(ref))
    c_pad = np.pad(cand_matched, (0, n_len - len(cand_matched)))
    r_pad = np.pad(ref, (0, n_len - len(ref)))

    p_c = ea.centered_stft_power(c_pad, n_fft, hop, n_len)
    p_r = ea.centered_stft_power(r_pad, n_fft, hop, n_len)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    # Project onto 64 uniform log2-frequency bands (50 Hz .. 16000 Hz, ~8.3 octaves -> ~7.7 bins/oct)
    f_lo, f_hi = 50.0, min(16000.0, sr * 0.48)
    n_bands = 64
    oct_span = math.log2(f_hi / f_lo)
    edges = f_lo * (2.0 ** np.linspace(0.0, oct_span, n_bands + 1))
    fb = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    for b in range(n_bands):
        m = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if np.any(m):
            fb[b, m] = 1.0 / float(np.sum(m))
        else:
            nearest = int(np.argmin(np.abs(freqs - math.sqrt(edges[b] * edges[b + 1]))))
            fb[b, nearest] = 1.0

    log_c = 10.0 * np.log10(np.maximum(p_c @ fb.T, 1e-10))  # (T, 64)
    log_r = 10.0 * np.log10(np.maximum(p_r @ fb.T, 1e-10))

    # 2D Welch-windowed FFT over 128-frame (1.28 s) overlapping patches
    t_win = 128
    t_hop = 64
    if log_c.shape[0] < t_win:
        pad_t = t_win - log_c.shape[0]
        log_c = np.pad(log_c, ((0, pad_t), (0, 0)), mode="edge")
        log_r = np.pad(log_r, ((0, pad_t), (0, 0)), mode="edge")

    w2d = np.outer(np.hanning(t_win), np.hanning(n_bands))
    w2d_norm = float(np.sum(w2d * w2d))
    mps_c = np.zeros((t_win // 2 + 1, n_bands // 2 + 1), dtype=np.float64)
    mps_r = np.zeros_like(mps_c)
    n_patches = 0
    for s in range(0, log_c.shape[0] - t_win + 1, t_hop):
        pc_blk = log_c[s : s + t_win] - np.mean(log_c[s : s + t_win])
        pr_blk = log_r[s : s + t_win] - np.mean(log_r[s : s + t_win])
        fc = np.fft.rfft2(pc_blk * w2d)
        fr_m = np.fft.rfft2(pr_blk * w2d)
        # Fold positive/negative temporal modulations into one-sided magnitude spectrum
        # (rfft2 has full axis 0, half axis 1 -> combine +f_t and -f_t symmetrically)
        mag_c = (fc.real**2 + fc.imag**2) / w2d_norm
        mag_r = (fr_m.real**2 + fr_m.imag**2) / w2d_norm
        pos_c = mag_c[: t_win // 2 + 1].copy()
        pos_r = mag_r[: t_win // 2 + 1].copy()
        pos_c[1:-1] = 0.5 * (pos_c[1:-1] + mag_c[t_win - 1 : t_win // 2 : -1])
        pos_r[1:-1] = 0.5 * (pos_r[1:-1] + mag_r[t_win - 1 : t_win // 2 : -1])
        mps_c += pos_c
        mps_r += pos_r
        n_patches += 1

    if n_patches > 0:
        mps_c /= n_patches
        mps_r /= n_patches

    ft_hz = np.fft.rfftfreq(t_win, d=hop / sr)
    ff_cpo = np.fft.rfftfreq(n_bands, d=oct_span / n_bands)
    t_mask = (ft_hz >= 0.5) & (ft_hz <= 45.0)
    f_mask = ff_cpo <= 6.0

    # Normalize total modulation energy to compare modulation-shape texture independently of overall gain
    dc_c = np.maximum(mps_c[np.ix_(t_mask, f_mask)], 1e-12)
    dc_r = np.maximum(mps_r[np.ix_(t_mask, f_mask)], 1e-12)
    db_c = 10.0 * np.log10(dc_c / max(float(np.mean(dc_c)), 1e-12))
    db_r = 10.0 * np.log10(dc_r / max(float(np.mean(dc_r)), 1e-12))
    db_diff = np.zeros_like(db_c) if is_master_self else (db_c - db_r)

    ft_sub = ft_hz[t_mask]
    ff_sub = ff_cpo[f_mask]
    mps_mae = float(np.mean(np.abs(db_diff)))

    vib_m = (ft_sub >= 4.0) & (ft_sub <= 10.0)
    trem_m = (ft_sub > 10.0) & (ft_sub <= 30.0)
    fine_spec_m = ff_sub >= 2.0
    vib_bias = float(np.mean(db_diff[vib_m, :])) if np.any(vib_m) else 0.0
    trem_bias = float(np.mean(db_diff[trem_m, :])) if np.any(trem_m) else 0.0
    fine_spec_bias = float(np.mean(db_diff[:, fine_spec_m])) if np.any(fine_spec_m) else 0.0

    summary = {
        "mps_log_mae_db": round(mps_mae, 3),
        "vibrato_4_10hz_bias_db": round(vib_bias, 3),
        "tremolo_10_30hz_bias_db": round(trem_bias, 3),
        "fine_spectral_mod_gt2cpo_bias_db": round(fine_spec_bias, 3),
    }
    plot_data = {
        "ft_hz": ft_sub,
        "ff_cpo": ff_sub,
        "mps_diff_db": db_diff,
    }
    return summary, plot_data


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

    loud = metrics["loudness"]
    sb = metrics["spectral"]["six_band_signed_bias_db"]
    tex = metrics["texture_harmonicity"]
    tr = metrics["transient_dynamics"]
    pf = metrics["pitch_fidelity"]
    art = metrics["artifacts"]
    w1s = metrics.get("worst_1s_windows", {})

    # 0. Anti-Overfitting Hard Gates (always surfaced FIRST so they are never hidden by averages!)
    lufs_err = loud.get("lufs_match_error_db")
    tp_dbtp = loud.get("true_peak_dbtp")
    lufs_fail = (lufs_err is not None and abs(lufs_err) > 0.5) or (tp_dbtp is not None and tp_dbtp > -0.5)
    if lufs_fail:
        l_bits = []
        if lufs_err is not None and abs(lufs_err) > 0.5:
            l_bits.append(f"cand {loud['candidate_lufs']:.2f} vs ref {loud['reference_lufs']:.2f} LUFS (Δ={lufs_err:+.2f}, limit ±0.5)")
        if tp_dbtp is not None and tp_dbtp > -0.5:
            l_bits.append(f"true peak {tp_dbtp:+.2f} dBTP > -0.5 dBTP")
        flags.append(f"HARD_FAIL: LOUDNESS_MISMATCH: {'; '.join(l_bits)}")

    comb = tex.get("comb_peak_prominence_db")
    if comb and not comb.get("gate_pass", True):
        peaks_txt = ", ".join(f"{p['hz']:.0f}Hz(+{p['prom_db']:.1f}dB)" for p in comb.get("top_excess_peaks", [])[:3])
        c_bits = []
        if comb.get("narrowband_100_2500_spike_max_db", 0.0) > 8.0 or comb.get("narrowband_100_2500_p2v_db", 0.0) > 14.0:
            c_bits.append(
                f"100-2500Hz nbSpike={comb['narrowband_100_2500_spike_max_db']:+.1f} dB @ {comb.get('narrowband_100_2500_spike_hz')} Hz, p2v={comb['narrowband_100_2500_p2v_db']:.1f} dB"
            )
        if comb["diff_max_db"] > 4.5 or comb["diff_p95_db"] > 2.5:
            c_bits.append(
                f"combProm Δmax={comb['diff_max_db']:+.1f} dB, Δp95={comb['diff_p95_db']:+.1f} dB @ {comb.get('cand_peak_hz')} Hz"
            )
        elif mode == "percussive" and comb["unmatched_excess_max_db"] > 6.5 and comb["unmatched_excess_p95_db"] > 2.5:
            c_bits.append(
                f"unmatched spikes +{comb['unmatched_excess_max_db']:.1f} dB (p95 +{comb['unmatched_excess_p95_db']:.1f} dB)"
            )
        tail_i = comb.get("post_hit_tail_30_180ms")
        if tail_i and not tail_i.get("gate_pass", True):
            c_bits.append(
                f"tail30-180ms p2m {tail_i['cand_peak_to_median_db']:.1f} vs {tail_i['ref_peak_to_median_db']:.1f} dB ({tail_i['diff_peak_to_median_db']:+.1f} dB @ {tail_i['cand_peak_hz']} Hz)"
            )
        flags.append(
            f"HARD_FAIL: NARROWBAND_COMB_SPIKE: {'; '.join(c_bits)}" + (f" [spikes: {peaks_txt}]" if peaks_txt else "")
        )

    if w1s and not w1s.get("gate_pass", True):
        top_w = w1s.get("top3", [])
        detail = "; ".join(f"{w['label']} {w['summary']}" for w in top_w[:2]) if top_w else (
            f"worst1s MR-STFT {w1s.get('worst_1s_mr_stft_db')} vs mean {w1s.get('mean_mr_stft_db')} dB"
        )
        flags.append(f"HARD_FAIL: LOCAL_GLITCH_WINDOW: {detail}")

    hireg = pf.get("high_register_stability")
    if hireg and not hireg.get("gate_pass", True):
        flags.append(
            f"HARD_FAIL: HIGH_REGISTER_COLLAPSE (>={hireg['upper_third_cutoff_name']}): ΔMR-STFT {hireg['mr_stft_diff_db']:+.1f} dB, ΔERB24 {hireg['erb_24_diff_db']:+.1f} dB, ΔChroma {hireg['chroma_diff']:+.3f}, upper RMS Δ {hireg['rms_collapse_db']:+.1f} dB"
        )

    dyn_expr = tr.get("dynamic_expression_fidelity")
    flat_dyn_failed = bool(dyn_expr and not dyn_expr.get("gate_pass", True))
    if flat_dyn_failed:
        flags.append(
            f"HARD_FAIL: DYNAMICS_FLAT: phrase DR Δ={dyn_expr.get('phrase_dr_diff_db', 0.0):+.1f} dB (limit >=-3.0), note r={dyn_expr['note_loudness_corr']:.2f}, note DR {dyn_expr['cand_dr_db']:.1f} vs {dyn_expr['ref_dr_db']:.1f} dB ({dyn_expr['dr_ratio']:.2f}x)"
        )

    env_r = tr["rms_envelope_pearson_r"]
    env_hard_failed = env_r < 0.72
    if env_hard_failed:
        flags.append(
            f"HARD_FAIL: ENVELOPE_MISMATCH: RMS envelope Pearson r={env_r:.3f} < 0.72 (poor phrasing/sustain/decay match to master)"
        )

    rise_info = tr["attack_rise_time_10_90_ms"]
    rise_ratio = rise_info.get("ratio", 1.0)
    rise_hard_failed = (rise_info["ref"] >= 0.5) and (rise_ratio > 2.5 or rise_ratio < 0.4)
    if rise_hard_failed:
        flags.append(
            f"HARD_FAIL: ATTACK_RISE_TIME: cand {rise_info['cand']:.2f} ms vs ref {rise_info['ref']:.2f} ms ({rise_ratio:.2f}x, limit 0.4x..2.5x)"
        )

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

    if env_r < 0.72 and not env_hard_failed:
        flags.append(
            f"ENVELOPE_MISMATCH: RMS envelope Pearson r={env_r:.3f} (poor phrasing/sustain/decay match to master)"
        )

    dr_diff = tr["dynamic_range_p95_p10_db"]["diff_db"]
    if dr_diff <= -5.5 and not flat_dyn_failed:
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

    # 5. v3 Micro-Physics Diagnostics (HPSS, 0..60 ms Attack Window, f/f0 Waterfall, 2D MPS)
    v3 = metrics.get("v3_micro_physics", {})
    hpss = v3.get("hpss_dual_track")
    if hpss:
        ph_diff = hpss["percussive_to_harmonic_ratio_db"]["diff_db"]
        if abs(ph_diff) >= 6.0:
            tag = "HPSS_PERCUSSIVE_EXCESS" if ph_diff > 0 else "HPSS_PERCUSSIVE_DEFICIT"
            flags.append(
                f"{tag}: P/H ratio {ph_diff:+.1f} dB vs master (H-MR={hpss['harmonic_mr_stft_mae_db']:.2f}, P-MR={hpss['percussive_mr_stft_mae_db']:.2f} dB)"
            )
    att_w = v3.get("attack_window_0_60ms")
    if att_w:
        att_sb = att_w.get("attack_0_60ms_six_band_bias_db", {})
        att_pres = att_sb.get("presence", 0.0)
        att_air = att_sb.get("air", 0.0)
        if att_pres <= -6.0 or att_air <= -7.0:
            flags.append(
                f"ATTACK_0_60MS_HF_DEFICIT: 0-60ms Pres={att_pres:+.1f}dB Air={att_air:+.1f}dB (MAE={att_w['attack_0_60ms_mae_db']:.2f}dB, att/sus HF Δ={att_w['attack_vs_sustain_hf_contrast_db']['diff_db']:+.1f}dB)"
            )
        elif att_pres >= 6.0 or att_air >= 7.0:
            flags.append(
                f"ATTACK_0_60MS_HF_EXCESS: 0-60ms Pres={att_pres:+.1f}dB Air={att_air:+.1f}dB (MAE={att_w['attack_0_60ms_mae_db']:.2f}dB)"
            )
    wf = v3.get("harmonic_ratio_waterfall")
    if wf:
        if wf["overtone_h2_h5_bias_db"] <= -6.0:
            flags.append(
                f"OVERTONE_H2_H5_COLLAPSE: H2..H5 relative to H1 averages {wf['overtone_h2_h5_bias_db']:+.1f} dB below master (H2..H5 MAE={wf.get('overtone_h2_h5_mae_db', 0.0):.2f} dB, H2..H10 MAE={wf['overtone_h2_h10_mae_db']:.2f} dB)"
            )
        if wf["subharmonic_h05_excess_db"] >= 6.0 and wf["subharmonic_h05_cand_db"] > -36.0:
            flags.append(
                f"SUBHARMONIC_WOLF_EXCESS: 0.5*f0 subharmonic is {wf['subharmonic_h05_excess_db']:+.1f} dB above master (cand {wf['subharmonic_h05_cand_db']:.1f} dB rel H1)"
            )
    mps = v3.get("modulation_power_spectrum")
    if mps and mps["mps_log_mae_db"] >= 5.5:
        flags.append(
            f"MPS_MODULATION_MISMATCH: 2D MPS MAE={mps['mps_log_mae_db']:.2f} dB (vib4-10Hz={mps['vibrato_4_10hz_bias_db']:+.1f}, trem10-30Hz={mps['tremolo_10_30hz_bias_db']:+.1f}, fineSpec={mps['fine_spectral_mod_gt2cpo_bias_db']:+.1f})"
        )

    # 6. v4 Anti-Sawtooth / Anti-Buzz / Stereo Hygiene Hard Gates
    v4 = metrics.get("v4_signal_hygiene", {})
    v4_gates = v4.get("gates", {})
    sus = v4.get("sustain", {})
    sus_d = sus.get("diff", {})
    sus_c = sus.get("cand", {})
    sus_r = sus.get("ref", {})
    n_win = int(sus.get("n_win", 0))
    st = v4.get("stereo", {})
    att_u = v4.get("attack_ultrasonic_ratio_db", {})
    if v4_gates.get("sustain_h4_buzz_pass") is False:
        flags.append(f"HARD_FAIL: SUSTAIN_H4_BUZZ: ΔH4+/H1-3={sus_d.get('h4_plus_over_h1_3_db', 0.0):+.2f} dB > +4.0 dB (n={n_win})")
    if v4_gates.get("odd_even_square_skew_pass") is False:
        flags.append(f"HARD_FAIL: ODD_EVEN_SQUARE_SKEW: ΔOdd/Even={sus_d.get('odd_over_even_db', 0.0):+.2f} dB > +4.5 dB (n={n_win})")
    if v4_gates.get("cycle_sawtooth_flip_pass") is False:
        flags.append(
            f"HARD_FAIL: CYCLE_SAWTOOTH_FLIP: cand={sus_c.get('cycle_saw_minus_sine', 0.0):+.3f} vs ref={sus_r.get('cycle_saw_minus_sine', 0.0):+.3f} (Δ={sus_d.get('cycle_saw_minus_sine', 0.0):+.3f})"
        )
    if v4_gates.get("sustain_periodicity_excess_pass") is False:
        flags.append(
            f"HARD_FAIL: SUSTAIN_PERIODICITY_EXCESS: ΔHF_NCC={sus_d.get('hf_wave_ncc', 0.0):+.3f}, ΔHF_env={sus_d.get('hf_env_periodicity', 0.0):+.3f}"
        )
    if v4_gates.get("derivative_roughness_zcr_pass") is False:
        flags.append(
            f"HARD_FAIL: DERIVATIVE_ROUGHNESS_ZCR: ΔNeff={sus_d.get('neff', 0.0):+.2f}, Δ(ZCR/2f0)={sus_d.get('zcr_over_2f0', 0.0):+.2f}"
        )
    if v4_gates.get("sterile_no_breath_warn"):
        flags.append(
            f"WARN: STERILE_NO_BREATH: Δ(ZCR/2f0)={sus_d.get('zcr_over_2f0', 0.0):+.2f} < -1.2 (bowed/wind lacks organic breath/rosin turbulence)"
        )
    if v4_gates.get("decay_inversion_or_attack_hash_pass") is False:
        h4as = sus.get("h4_att_to_sus_db", {})
        flags.append(
            f"HARD_FAIL: DECAY_INVERSION_OR_ATTACK_HASH: ΔH4_att->sus={h4as.get('diff_db', 0.0):+.2f} dB (ref {h4as.get('ref', 0.0):+.2f}), 0-20ms >14kHz Δ={att_u.get('diff_db', 0.0):+.2f} dB"
        )
    if v4_gates.get("stereo_field_collapse_pass") is False:
        flags.append(
            f"HARD_FAIL: STEREO_FIELD_COLLAPSE: ΔIACC_mid={st.get('diff_iacc_mid_0_5_4k', 0.0):+.3f}, ΔS/M={st.get('diff_side_over_mid_db', 0.0):+.2f} dB (cand S/M {st.get('cand_side_over_mid_db', -120.0):.1f} vs ref {st.get('ref_side_over_mid_db', -120.0):.1f} dB)"
        )
    if v4_gates.get("interharmonic_floor_deficit_pass") is False:
        flags.append(f"HARD_FAIL: INTERHARMONIC_FLOOR_DEFICIT: ΔHIR={sus_d.get('hir_db', 0.0):+.2f} dB > +3.0 dB (n={n_win})")
    elif v4_gates.get("interharmonic_floor_deficit_warn"):
        flags.append(f"WARN: INTERHARMONIC_FLOOR_DEFICIT: ΔHIR={sus_d.get('hir_db', 0.0):+.2f} dB > +3.0 dB (n={n_win} < 8)")

    if not flags:
        flags.append("NO_MAJOR_ANOMALIES — balanced across spectrum, texture, transient, pitch, v3 micro-physics, and v4 hygiene checks.")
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
    master_hpss: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Compute full multi-dimensional objective metrics (v3) for `cand_path` against `master`.
    Returns (metrics_dict, cand_matched_mono, ltas_freqs, cand_psd, v3_plot_payload).
    """
    cand = ea.resample_audio(ea.load_audio(cand_path), master.sr)
    cand_levels = ea.measure_levels(cand)
    gain_db, gain_method = ea.compute_loudness_match_gain(cand, master, cand_levels, master_levels)
    cand_matched = cand.mono * (10.0 ** (gain_db / 20.0))

    # Spectral distances (canonical eval_acoustics)
    raw_dist = ea.compute_reference_distances(cand.mono, master.mono, master.sr)
    matched_dist = ea.compute_reference_distances(cand_matched, master.mono, master.sr)
    six_band, ltas_freqs, cand_psd, ref_psd = compute_six_band_bias(cand_matched, master.mono, master.sr)

    # Detector 1: Comb Peak Prominence, 100-2500Hz Log-Grid Narrowband Comb Spike & Percussion 30-180ms Tail
    comb_prom = compute_comb_peak_prominence(
        ltas_freqs, cand_psd, ref_psd, cand_matched, master.mono, master.sr, parsed_midi, mode
    )
    if is_master_self:
        comb_prom["diff_max_db"] = 0.0
        comb_prom["diff_p95_db"] = 0.0
        comb_prom["unmatched_excess_max_db"] = 0.0
        comb_prom["unmatched_excess_p95_db"] = 0.0
        comb_prom["top_excess_peaks"] = []
        comb_prom["narrowband_100_2500_spike_max_db"] = 0.0
        comb_prom["narrowband_100_2500_p2v_db"] = 0.0
        if comb_prom.get("post_hit_tail_30_180ms") is not None:
            comb_prom["post_hit_tail_30_180ms"]["diff_peak_to_median_db"] = 0.0
            comb_prom["post_hit_tail_30_180ms"]["diff_spike_max_db"] = 0.0
            comb_prom["post_hit_tail_30_180ms"]["gate_pass"] = True
        comb_prom["gate_pass"] = True

    # Detector 3: Raw Exported Loudness Alignment Gate (tightened: ±0.5 LUFS & true peak <= -0.5 dBTP)
    c_lufs = cand_levels.get("integrated_lufs")
    r_lufs = master_levels.get("integrated_lufs")
    c_tp = cand_levels.get("true_peak_dbtp")
    if is_master_self:
        lufs_err: float | None = 0.0
        lufs_gate_pass = True
    else:
        if c_lufs is not None and r_lufs is not None:
            lufs_err = round(float(c_lufs) - float(r_lufs), 3)
        else:
            lufs_err = None
        lufs_ok = True if lufs_err is None else (abs(lufs_err) <= 0.5)
        tp_ok = True if c_tp is None else (float(c_tp) <= -0.5)
        lufs_gate_pass = lufs_ok and tp_ok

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

    # Detector 5: Dynamic Expression Fidelity (per-note RMS correlation & dynamic range)
    dyn_expr = compute_dynamic_expression_fidelity(
        cand_matched=cand_matched,
        ref=master.mono,
        sr=master.sr,
        parsed_midi=parsed_midi,
        mode=mode,
        phrase_dr_cand=trans_dyn["dynamic_range_p95_p10_db"]["cand"],
        phrase_dr_ref=trans_dyn["dynamic_range_p95_p10_db"]["ref"],
        is_master_self=is_master_self,
    )
    trans_dyn["dynamic_expression_fidelity"] = dyn_expr

    # Onsets & Pitch (canonical eval_acoustics + pYIN F0 comparison)
    ea_mode = "percussive" if mode == "percussive" else "pitched"
    ea_notes = parsed_midi.to_ea_notes() if parsed_midi.notes else None
    ea_onsets = ea.compute_onset_metrics(cand_matched, master.sr, master.mono, ea_notes, ea_mode)
    ea_pitch = ea.compute_pitch_fidelity(cand_matched, master.sr, master.mono, ea_notes, ea_mode)

    onset_mae_midi = ea_onsets.get("midi_onsets", {}).get("onset_timing_mae_ms")
    onset_mae_ref = ea_onsets.get("reference_onsets", {}).get("reference_onset_timing_mae_ms")
    onset_rec_midi = ea_onsets.get("midi_onsets", {}).get("onset_recall_rate")
    onset_rec_ref = ea_onsets.get("reference_onsets", {}).get("reference_onset_recall_50ms")
    trans_dyn["onset_timing_mae_ms"] = onset_mae_midi if onset_mae_midi is not None else onset_mae_ref
    trans_dyn["onset_timing_mae_vs_midi_ms"] = onset_mae_midi
    trans_dyn["onset_timing_mae_vs_master_ms"] = onset_mae_ref
    trans_dyn["onset_recall"] = onset_rec_midi if onset_rec_midi is not None else onset_rec_ref
    trans_dyn["midi_onset_recall"] = onset_rec_midi
    trans_dyn["reference_onset_recall_50ms"] = onset_rec_ref

    f0_comp: dict[str, Any] = {}
    cand_f0_t = np.array([], dtype=np.float64)
    cand_f0_hz = np.array([], dtype=np.float64)
    if mode in ("pitched", "pitched_perc") and parsed_midi.notes:
        if is_master_self:
            cand_f0_t, cand_f0_hz = master_f0_t, master_f0_hz
        else:
            pitches = [n.note for n in parsed_midi.notes]
            fmin_t = max(35.0, ea.midi_to_hz(max(24, min(pitches) - 14)))
            fmax_t = min(2800.0, ea.midi_to_hz(min(104, max(pitches) + 14)))
            cand_f0_t, cand_f0_hz, _ = extract_f0_pyin_fast(cand_matched, master.sr, fmin=fmin_t, fmax=fmax_t)
        f0_comp = compute_f0_comparison(cand_f0_t, cand_f0_hz, master_f0_t, master_f0_hz, parsed_midi.notes)

    # Detectors 2 & 4: Shared local frame features -> Worst 1s Windows + High-Register Stability
    local_feats = precompute_local_frame_features(cand_matched, master.mono, master.sr)
    worst_1s = compute_worst_1s_windows(
        feats=local_feats,
        sr=master.sr,
        parsed_midi=parsed_midi,
        mode=mode,
        cand_f0_t=cand_f0_t,
        cand_f0_hz=cand_f0_hz,
        ref_f0_t=master_f0_t,
        ref_f0_hz=master_f0_hz,
        is_master_self=is_master_self,
    )
    high_reg = compute_high_register_stability(
        feats=local_feats,
        cand_matched=cand_matched,
        ref=master.mono,
        sr=master.sr,
        parsed_midi=parsed_midi,
        mode=mode,
        is_master_self=is_master_self,
    )

    artifacts = ea.compute_artifacts(cand)

    # v4 Anti-Sawtooth / Anti-Buzz / Stereo Signal Hygiene
    v4_hygiene = ea.evaluate_signal_hygiene(cand, master, ea_notes, ea_mode)
    if is_master_self:
        st_blk = v4_hygiene["stereo"]
        st_blk["diff_iacc_mid_0_5_4k"] = 0.0
        st_blk["diff_iacc_hi_4_12k"] = 0.0
        st_blk["diff_side_over_mid_db"] = 0.0
        v4_hygiene["attack_ultrasonic_ratio_db"]["diff_db"] = 0.0
        v4_hygiene["unpitched_hf_sustain_crest"]["diff"] = 0.0
        if "diff" in v4_hygiene["sustain"]:
            for k in v4_hygiene["sustain"]["diff"]:
                v4_hygiene["sustain"]["diff"][k] = 0.0
        if "h4_att_to_sus_db" in v4_hygiene["sustain"] and "diff_db" in v4_hygiene["sustain"]["h4_att_to_sus_db"]:
            v4_hygiene["sustain"]["h4_att_to_sus_db"]["diff_db"] = 0.0

    free_decay_pitched = is_free_decay_pitched(inst_slug, mode)
    bowed_or_wind = is_bowed_or_wind(inst_slug)
    sus_blk = v4_hygiene["sustain"]
    n_win = int(sus_blk.get("n_win", 0))
    sus_d = sus_blk.get("diff", {})
    sus_c = sus_blk.get("cand", {})
    sus_r = sus_blk.get("ref", {})
    h4_as = sus_blk.get("h4_att_to_sus_db", {})
    st_blk = v4_hygiene["stereo"]
    att_u_diff = v4_hygiene["attack_ultrasonic_ratio_db"].get("diff_db")

    sustain_h4_buzz_pass = is_master_self or n_win == 0 or (sus_d.get("h4_plus_over_h1_3_db", 0.0) <= 4.0)
    odd_even_square_skew_pass = is_master_self or n_win == 0 or (sus_d.get("odd_over_even_db", 0.0) <= 4.5)
    cycle_saw_flip_pass = is_master_self or (not free_decay_pitched) or n_win == 0 or not (
        sus_d.get("cycle_saw_minus_sine", 0.0) > 0.08
        or (sus_r.get("cycle_saw_minus_sine", 0.0) < 0.0 and sus_c.get("cycle_saw_minus_sine", 0.0) > 0.0)
    )
    sustain_periodicity_pass = is_master_self or (not free_decay_pitched) or n_win == 0 or not (
        sus_d.get("hf_wave_ncc", 0.0) > 0.08 or sus_d.get("hf_env_periodicity", 0.0) > 0.10
    )
    deriv_rough_pass = is_master_self or n_win == 0 or not (
        sus_d.get("neff", 0.0) > 0.60 or sus_d.get("zcr_over_2f0", 0.0) > 0.75
    )
    sterile_no_breath_warn = (not is_master_self) and bowed_or_wind and n_win > 0 and (sus_d.get("zcr_over_2f0", 0.0) < -1.2)
    decay_inv_fail = (
        (not is_master_self)
        and free_decay_pitched
        and n_win > 0
        and h4_as.get("ref", 0.0) < -0.5
        and h4_as.get("diff_db", 0.0) > 0.5
    )
    att_hash_fail = (
        (not is_master_self)
        and mode != "percussive"
        and att_u_diff is not None
        and att_u_diff > 10.0
    )
    decay_inv_or_att_hash_pass = not (decay_inv_fail or att_hash_fail)
    stereo_collapse_pass = is_master_self or (not st_blk.get("ref_is_stereo", False)) or not (
        st_blk.get("diff_iacc_mid_0_5_4k", 0.0) > 0.25
        or st_blk.get("diff_side_over_mid_db", 0.0) < -8.0
    )
    hir_excess = (not is_master_self) and n_win > 0 and (sus_d.get("hir_db", 0.0) > 3.0)
    interharmonic_pass = not (hir_excess and n_win >= 8)
    interharmonic_warn = hir_excess and n_win < 8

    v4_hygiene["gates"] = {
        "free_decay_pitched": free_decay_pitched,
        "bowed_or_wind": bowed_or_wind,
        "sustain_h4_buzz_pass": sustain_h4_buzz_pass,
        "odd_even_square_skew_pass": odd_even_square_skew_pass,
        "cycle_sawtooth_flip_pass": cycle_saw_flip_pass,
        "sustain_periodicity_excess_pass": sustain_periodicity_pass,
        "derivative_roughness_zcr_pass": deriv_rough_pass,
        "sterile_no_breath_warn": sterile_no_breath_warn,
        "decay_inversion_or_attack_hash_pass": decay_inv_or_att_hash_pass,
        "stereo_field_collapse_pass": stereo_collapse_pass,
        "interharmonic_floor_deficit_pass": interharmonic_pass,
        "interharmonic_floor_deficit_warn": interharmonic_warn,
    }

    # v3 Micro-Physics Metrics (pure NumPy / SciPy / Librosa — zero PyTorch!)
    hpss_metrics = compute_hpss_dual_track(
        cand_matched, master.mono, master.sr, ref_hpss=master_hpss, is_master_self=is_master_self
    )
    attack_metrics, attack_plot = compute_attack_window_metrics(
        cand_matched, master.mono, master.sr, onset_times, is_master_self=is_master_self
    )
    waterfall_metrics, waterfall_plot = compute_harmonic_ratio_waterfall(
        cand_matched, master.mono, master.sr, parsed_midi, mode, is_master_self=is_master_self
    )
    mps_metrics, mps_plot = compute_mps_distance(
        cand_matched, master.mono, master.sr, is_master_self=is_master_self
    )
    v3_plot_payload: dict[str, Any] = {
        "attack_plot": attack_plot,
        "waterfall_plot": waterfall_plot,
        "mps_plot": mps_plot,
    }

    env_gate_pass = is_master_self or (trans_dyn["rms_envelope_pearson_r"] >= 0.72)
    rise_info = trans_dyn["attack_rise_time_10_90_ms"]
    rise_ratio = rise_info.get("ratio", 1.0)
    rise_gate_pass = is_master_self or not ((rise_info["ref"] >= 0.5) and (rise_ratio > 2.5 or rise_ratio < 0.4))

    hard_failures: list[str] = []
    if not lufs_gate_pass:
        hard_failures.append("LOUDNESS_MISMATCH")
    if not comb_prom["gate_pass"]:
        hard_failures.append("NARROWBAND_COMB_SPIKE")
    if not worst_1s["gate_pass"]:
        hard_failures.append("LOCAL_GLITCH_WINDOW")
    if high_reg is not None and not high_reg["gate_pass"]:
        hard_failures.append("HIGH_REGISTER_COLLAPSE")
    if not dyn_expr["gate_pass"]:
        hard_failures.append("DYNAMICS_FLAT")
    if not env_gate_pass:
        hard_failures.append("ENVELOPE_MISMATCH")
    if not rise_gate_pass:
        hard_failures.append("ATTACK_RISE_TIME")
    if not sustain_h4_buzz_pass:
        hard_failures.append("SUSTAIN_H4_BUZZ")
    if not odd_even_square_skew_pass:
        hard_failures.append("ODD_EVEN_SQUARE_SKEW")
    if not cycle_saw_flip_pass:
        hard_failures.append("CYCLE_SAWTOOTH_FLIP")
    if not sustain_periodicity_pass:
        hard_failures.append("SUSTAIN_PERIODICITY_EXCESS")
    if not deriv_rough_pass:
        hard_failures.append("DERIVATIVE_ROUGHNESS_ZCR")
    if not decay_inv_or_att_hash_pass:
        hard_failures.append("DECAY_INVERSION_OR_ATTACK_HASH")
    if not stereo_collapse_pass:
        hard_failures.append("STEREO_FIELD_COLLAPSE")
    if not interharmonic_pass:
        hard_failures.append("INTERHARMONIC_FLOOR_DEFICIT")
    hard_pass = len(hard_failures) == 0

    metrics: dict[str, Any] = {
        "schema_version": "amphion-audit-full-metrics-v4",
        "model_id": model_id,
        "candidate_path": str(cand_path),
        "mode": mode,
        "is_master_self": is_master_self,
        "hard_pass": hard_pass,
        "hard_failures": hard_failures,
        "loudness": {
            "candidate_lufs": c_lufs,
            "reference_lufs": r_lufs,
            "lufs_match_error_db": lufs_err,
            "abs_lufs_error_db": round(abs(lufs_err), 3) if lufs_err is not None else None,
            "lufs_gate_pass": lufs_gate_pass,
            "gain_applied_db": round(gain_db, 3),
            "method": gain_method,
            "true_peak_dbtp": cand_levels["true_peak_dbtp"],
            "duration_s": cand_levels.get("duration_s"),
        },
        "spectral": {
            "mr_stft_mae_db": matched_dist["mr_stft"]["mean_log_magnitude_mae_db"],
            "mr_stft_mae_db_raw": raw_dist["mr_stft"]["mean_log_magnitude_mae_db"],
            "mr_stft_sc": matched_dist["mr_stft"]["mean_spectral_convergence"],
            "erb_24_mae_db": matched_dist["erb_24band"]["erb_mae_db"],
            "erb_24_active_mae_db": matched_dist["erb_24band"]["erb_active_mae_db"],
            "octave_10_mae_db": matched_dist["octave_10band"]["mae_db"],
            "octave_10_mae_db_raw": raw_dist["octave_10band"]["mae_db"],
            "octave_10_signed_db": matched_dist["octave_10band"].get("signed_band_err_db"),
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
            "comb_peak_prominence_db": comb_prom,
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
            "high_register_stability": high_reg,
        },
        "worst_1s_windows": worst_1s,
        "anti_overfitting_gates": {
            "all_pass": hard_pass,
            "hard_pass": hard_pass,
            "failed_gates": hard_failures,
            "hard_failures": hard_failures,
            "lufs_match_error_db": lufs_err,
            "true_peak_dbtp": c_tp,
            "comb_peak_prominence_pass": comb_prom["gate_pass"],
            "narrowband_comb_spike_pass": comb_prom["gate_pass"],
            "worst_1s_windows_pass": worst_1s["gate_pass"],
            "lufs_gate_pass": lufs_gate_pass,
            "high_register_stability_pass": True if high_reg is None else high_reg["gate_pass"],
            "dynamic_expression_fidelity_pass": dyn_expr["gate_pass"],
            "envelope_match_pass": env_gate_pass,
            "attack_rise_time_pass": rise_gate_pass,
            **v4_hygiene["gates"],
        },
        "v3_micro_physics": {
            "hpss_dual_track": hpss_metrics,
            "attack_window_0_60ms": attack_metrics,
            "harmonic_ratio_waterfall": waterfall_metrics,
            "modulation_power_spectrum": mps_metrics,
        },
        "v4_signal_hygiene": v4_hygiene,
        "artifacts": artifacts,
    }
    min_midi_hz = ea.midi_to_hz(min(n.note for n in parsed_midi.notes)) if parsed_midi.notes else 40.0
    metrics["diagnosis"] = generate_differential_diagnosis(metrics, mode, inst_slug, min_midi_hz=min_midi_hz)
    return metrics, cand_matched, ltas_freqs, cand_psd, v3_plot_payload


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

    # Panel 4: Signed Spectrogram Diff (Amphion - Master, RdBu_r, +-24 dB) + Top-3 Worst 1s Glitch Boxes
    ax4 = fig.add_subplot(outer[1, 1], sharex=ax1, sharey=ax1)
    a_w1s = amphion_metrics.get("worst_1s_windows", {})
    top3_w = a_w1s.get("top3", [])
    if top3_w:
        w_tags = " ".join(f"{w['label']}[{w['t_start']:.1f}-{w['t_end']:.1f}s]" for w in top3_w[:3])
        p4_title = f"4. Signed Diff (Amphion − Master, dB) | Worst 1s: {w_tags}"
    else:
        p4_title = "4. Signed Spectrogram Diff (Amphion − Master, dB) [Red=Excess, Blue=Deficit]"
    im4 = style_spec(
        ax4,
        diff_sub,
        p4_title,
        cmap="RdBu_r",
        lo=-24.0,
        hi=24.0,
    )
    for w_item in top3_w[:3]:
        wt0 = float(w_item["t_start"])
        wt1 = float(w_item["t_end"])
        ax4.axvspan(wt0, wt1, facecolor="#ffee00", alpha=0.14, zorder=5)
        w_rect = patches.Rectangle(
            (wt0, 42.0),
            max(0.05, wt1 - wt0),
            11650.0,
            fill=False,
            edgecolor="#ffee00",
            linestyle="--",
            linewidth=1.8,
            zorder=6,
        )
        ax4.add_patch(w_rect)
        ax4.text(
            0.5 * (wt0 + wt1),
            9200.0,
            f"[{w_item['label']}]",
            ha="center",
            va="top",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#ffee00", edgecolor="#222222", lw=0.8, alpha=0.92),
            zorder=7,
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
    a_comb = a_tex.get("comb_peak_prominence_db", {})
    if a_comb:
        ax5a.set_title(
            f"5a. LTAS (nbSpike={a_comb.get('narrowband_100_2500_spike_max_db', 0.0):+.1f}dB, p2v={a_comb.get('narrowband_100_2500_p2v_db', 0.0):.1f}dB, Δmax={a_comb['diff_max_db']:+.1f})",
            fontsize=8.3,
            fontweight="bold",
        )
    else:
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

    # Bottom diagnosis banner (3 crisp lines surfacing ALL 6 anti-overfitting metrics without horizontal clipping)
    a_loud = amphion_metrics.get("loudness", {})
    a_pf = amphion_metrics.get("pitch_fidelity", {})
    a_comb = a_tex.get("comb_peak_prominence_db", {})
    a_hireg = a_pf.get("high_register_stability")
    a_dyn = a_tr.get("dynamic_expression_fidelity", {})

    stats_line = (
        f"Centroid: {a_tex['spectral_centroid_hz']['cand']:.0f} vs {a_tex['spectral_centroid_hz']['ref']:.0f} Hz ({a_tex['spectral_centroid_err_pct']:+.0f}%) | "
        f"Rolloff85: {a_tex['spectral_rolloff85_hz']['cand']:.0f} vs {a_tex['spectral_rolloff85_hz']['ref']:.0f} Hz ({a_tex['spectral_rolloff85_err_pct']:+.0f}%) | "
        f"HNR: {a_tex['hnr_db']['cand']:+.1f} vs {a_tex['hnr_db']['ref']:+.1f} dB | "
        f"Flatness: {a_tex['spectral_flatness_db']['cand']:.1f} vs {a_tex['spectral_flatness_db']['ref']:.1f} dB"
    )

    lufs_err_v = a_loud.get("lufs_match_error_db")
    lufs_str = f"{lufs_err_v:+.2f}" if lufs_err_v is not None else "n/a"
    tp_v = a_loud.get("true_peak_dbtp")
    tp_str = f"{tp_v:.1f}dBTP" if tp_v is not None else "n/a"
    comb_str = (
        f"nbSpk={a_comb.get('narrowband_100_2500_spike_max_db', 0.0):+.1f}/p2v={a_comb.get('narrowband_100_2500_p2v_db', 0.0):.1f}/Δmax={a_comb['diff_max_db']:+.1f}dB"
        if a_comb
        else "n/a"
    )
    tail_i = a_comb.get("post_hit_tail_30_180ms") if a_comb else None
    if tail_i:
        comb_str += f"/tailΔ={tail_i['diff_peak_to_median_db']:+.1f}dB"
    w1_str = (
        f"{a_w1s['worst_1s_mr_stft_db']:.1f}/{a_w1s['mean_mr_stft_db']:.1f}dB (100msHNR={a_w1s['min_voiced_100ms_hnr_diff_db']:+.1f})"
        if a_w1s
        else "n/a"
    )
    hireg_str = (
        f">={a_hireg['upper_third_cutoff_name']}: ΔMR={a_hireg['mr_stft_diff_db']:+.1f}dB ΔCh={a_hireg['chroma_diff']:+.2f} RMSΔ={a_hireg['rms_collapse_db']:+.1f}dB"
        if a_hireg
        else "n/a"
    )
    dyn_str = (
        f"r={a_dyn['note_loudness_corr']:.2f} phDRΔ={a_dyn.get('phrase_dr_diff_db', 0.0):+.1f}dB EnvR={a_tr['rms_envelope_pearson_r']:.2f} Rise={a_tr['attack_rise_time_10_90_ms'].get('ratio', 1.0):.2f}x"
        if a_dyn
        else "n/a"
    )
    anti_line = f"GATES: LUFS Δ={lufs_str}({tp_str}) | Comb({comb_str}) | W1s({w1_str}) | HiReg({hireg_str}) | Dyn({dyn_str})"

    diag_all = amphion_metrics["diagnosis"]
    hard_pass = amphion_metrics.get("hard_pass", True)
    hard_failures = amphion_metrics.get("hard_failures", [])
    if not hard_pass:
        gate_prefix = f"HARD_FAIL ({len(hard_failures)}): {', '.join(hard_failures)}  ||  "
        diag_short = gate_prefix + "  |  ".join(diag_all[:2])
    else:
        diag_short = "HARD_PASS (0 hard failures)  ||  " + "  |  ".join(diag_all[:3])
    if len(diag_short) > 225:
        diag_short = diag_short[:222] + "..."
    banner = f"{stats_line}\n{anti_line}\n{diag_short}"
    has_issue = (not hard_pass) or any(not d.startswith("NO_MAJOR") for d in diag_all)
    b_col = "#b71c1c" if has_issue else "#1b5e20"
    fig.text(
        0.5,
        0.006,
        banner,
        ha="center",
        va="bottom",
        fontsize=7.6,
        color=b_col,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fafafa", edgecolor=b_col, lw=1.0),
    )

    fig.subplots_adjust(left=0.055, right=0.96, top=0.95, bottom=0.105)
    fig.savefig(str(out_path), dpi=140)
    plt.close(fig)


def plot_v3_micro_physics_dashboard(
    out_path: pathlib.Path,
    inst_label: str,
    amphion_id: str,
    amphion_metrics: dict[str, Any],
    v3_plot_payload: dict[str, Any],
    best_sota_id: str | None = None,
    best_sota_metrics: dict[str, Any] | None = None,
) -> None:
    """Render companion 2x2 v3 Micro-Physics visual diff PNG (HPSS, -5..+80ms Attack, f/f0 Waterfall, 2D MPS)."""
    v3 = amphion_metrics.get("v3_micro_physics", {})
    hpss = v3.get("hpss_dual_track", {})
    att_m = v3.get("attack_window_0_60ms", {})
    wf_m = v3.get("harmonic_ratio_waterfall")
    mps_m = v3.get("modulation_power_spectrum", {})

    fig = plt.figure(figsize=(16.5, 11.0), dpi=140, facecolor="white")
    gs = gridspec.GridSpec(2, 2, hspace=0.30, wspace=0.22)

    # Panel A (Top-Left): HPSS Harmonic vs Percussive 6-Band Signed Bias
    ax1 = fig.add_subplot(gs[0, 0])
    band_keys = [b[0] for b in SIX_BANDS]
    band_labels = [b[1] for b in SIX_BANDS]
    x_pos = np.arange(len(band_keys))
    h_bias = [hpss.get("harmonic_six_band_bias_db", {}).get(k, 0.0) for k in band_keys]
    p_bias = [hpss.get("percussive_six_band_bias_db", {}).get(k, 0.0) for k in band_keys]
    w_bar = 0.36
    b1 = ax1.bar(x_pos - w_bar / 2, h_bias, width=w_bar, color="#1565c0", alpha=0.90, label=f"Harmonic (MR={hpss.get('harmonic_mr_stft_mae_db', 0):.2f})")
    b2 = ax1.bar(x_pos + w_bar / 2, p_bias, width=w_bar, color="#d84315", alpha=0.88, label=f"Percussive (MR={hpss.get('percussive_mr_stft_mae_db', 0):.2f})")
    ax1.axhline(0.0, color="#222222", lw=0.9)
    ax1.axhline(3.0, color="#888888", ls="--", lw=0.7)
    ax1.axhline(-3.0, color="#888888", ls="--", lw=0.7)
    for bar, v in list(zip(b1, h_bias)) + list(zip(b2, p_bias)):
        va = "bottom" if v >= 0 else "top"
        dy = 0.4 if v >= 0 else -0.4
        ax1.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.1f}", ha="center", va=va, fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(band_labels, fontsize=7.8)
    ylim_hp = max(12.0, max((abs(v) for v in h_bias + p_bias), default=8.0) + 4.0)
    ax1.set_ylim(-ylim_hp, ylim_hp)
    ax1.set_ylabel("Signed Bias vs Master (dB)")
    ph_d = hpss.get("percussive_to_harmonic_ratio_db", {})
    ax1.set_title(
        f"A. HPSS Dual-Track 6-Band Bias (P/H Δ={ph_d.get('diff_db', 0.0):+.1f} dB, cand {ph_d.get('cand', 0.0):.1f} vs ref {ph_d.get('ref', 0.0):.1f})",
        fontsize=9.2,
        fontweight="bold",
    )
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="best", fontsize=7.8)

    # Panel B (Top-Right): Aligned -5..+80 ms Differential Attack Spectrogram (Amphion - Master)
    ax2 = fig.add_subplot(gs[0, 1])
    ap = v3_plot_payload.get("attack_plot")
    if ap is not None:
        t_ms = ap["times_ms"]
        f_hz = ap["freqs_hz"]
        fm = (f_hz >= 100.0) & (f_hz <= 16000.0)
        diff_att = np.clip(ap["cand_db_ft"][fm, :] - ap["ref_db_ft"][fm, :], -24.0, 24.0)
        im2 = ax2.pcolormesh(t_ms, f_hz[fm], diff_att, shading="auto", cmap="RdBu_r", vmin=-24.0, vmax=24.0)
        ax2.set_yscale("log")
        ax2.set_ylim(100.0, 16000.0)
        ax2.axvline(0.0, color="#111111", ls="--", lw=1.0)
        ax2.axvline(60.0, color="#555555", ls=":", lw=0.9)
        fig.colorbar(im2, ax=ax2, pad=0.015, fraction=0.03).set_label("Δ dB", fontsize=8)
    ax2.set_xlabel("Time from Aligned Onset (ms)")
    ax2.set_ylabel("Frequency (Hz, log)")
    att_ct = att_m.get("attack_vs_sustain_hf_contrast_db", {})
    ax2.set_title(
        f"B. Aligned -5..+80 ms Attack Diff (n={att_m.get('aligned_onset_count', 0)}, 0-60ms MAE={att_m.get('attack_0_60ms_mae_db', 0):.2f} dB, Att/Sus HF Δ={att_ct.get('diff_db', 0):+.1f} dB)",
        fontsize=8.8,
        fontweight="bold",
    )

    # Panel C (Bottom-Left): Normalized f/f0 Harmonic-Ratio Decay Waterfall Diff (0..250 ms)
    ax3 = fig.add_subplot(gs[1, 0])
    wp = v3_plot_payload.get("waterfall_plot")
    if wp is not None and wf_m is not None:
        ratios = wp["ratios"]
        t_rel = wp["t_rel_ms"]
        diff_wf = np.clip(wp["wf_diff_db"], -20.0, 20.0)
        im3 = ax3.imshow(
            diff_wf,
            aspect="auto",
            origin="lower",
            extent=[float(t_rel[0]), float(t_rel[-1]), -0.5, len(ratios) - 0.5],
            cmap="RdBu_r",
            vmin=-20.0,
            vmax=20.0,
            interpolation="nearest",
        )
        ax3.set_yticks(np.arange(len(ratios)))
        ax3.set_yticklabels(["0.5" if r < 1.0 else f"{int(r)}" for r in ratios], fontsize=8.0)
        fig.colorbar(im3, ax=ax3, pad=0.015, fraction=0.03).set_label("Δ dB (rel H1)", fontsize=8)
        ax3.set_xlabel("Note Elapsed Time (ms)")
        ax3.set_ylabel("Harmonic Ratio (f / f0)")
        ax3.set_title(
            f"C. f/f0 Waterfall Diff 0-600ms (H2-H5 Δ={wf_m['overtone_h2_h5_bias_db']:+.1f} MAE={wf_m.get('overtone_h2_h5_mae_db', 0.0):.1f} dB, H6-H10 Δ={wf_m['overtone_h6_h10_bias_db']:+.1f} dB, H0.5={wf_m['subharmonic_h05_excess_db']:+.1f} dB)",
            fontsize=8.3,
            fontweight="bold",
        )
    else:
        ax3.text(0.5, 0.5, "Unpitched / Percussive Mode\n(f/f0 waterfall not applicable)", ha="center", va="center", fontsize=10, color="#666")
        ax3.set_title("C. f/f0 Harmonic Decay Waterfall (N/A)", fontsize=9.2, fontweight="bold")
        ax3.set_xticks([])
        ax3.set_yticks([])

    # Panel D (Bottom-Right): 2D Modulation Power Spectrum Diff (Temporal x Spectral Mod)
    ax4 = fig.add_subplot(gs[1, 1])
    mp = v3_plot_payload.get("mps_plot")
    if mp is not None:
        ft_hz = mp["ft_hz"]
        ff_cpo = mp["ff_cpo"]
        mps_diff = np.clip(mp["mps_diff_db"], -16.0, 16.0)
        im4 = ax4.pcolormesh(ft_hz, ff_cpo, mps_diff.T, shading="auto", cmap="RdBu_r", vmin=-16.0, vmax=16.0)
        ax4.axvline(4.0, color="#333333", ls=":", lw=0.8)
        ax4.axvline(10.0, color="#333333", ls=":", lw=0.8)
        ax4.axvline(30.0, color="#333333", ls=":", lw=0.8)
        fig.colorbar(im4, ax=ax4, pad=0.015, fraction=0.03).set_label("Δ dB", fontsize=8)
    ax4.set_xlabel("Temporal Modulation (Hz) [4-10: Vibrato | 10-30: Tremolo/Lunzhi]")
    ax4.set_ylabel("Spectral Modulation (cyc/oct)")
    ax4.set_title(
        f"D. 2D Modulation Power Spectrum Diff (MPS MAE={mps_m.get('mps_log_mae_db', 0):.2f} dB, Vib={mps_m.get('vibrato_4_10hz_bias_db', 0):+.1f}, Trem={mps_m.get('tremolo_10_30hz_bias_db', 0):+.1f})",
        fontsize=8.6,
        fontweight="bold",
    )

    sota_tag = f" | Best SOTA: {best_sota_id}" if best_sota_id else ""
    fig.suptitle(
        f"Amphion v3 Micro-Physics Audit: {inst_label} — {amphion_id}{sota_tag}",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.95, top=0.92, bottom=0.065)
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
    fam_label, target_name = format_target_label(inst_dir)
    if gate0_only:
        return {"instrument": target_name, "family": fam_label, "gate0": gate0}

    # 2. Precompute master features once
    master_levels = ea.measure_levels(master)
    master_tex = compute_texture_and_hnr(master.mono, master.sr)
    master_hpss = compute_hpss_split(master.mono)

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
    v3_plot_cache: dict[str, dict[str, Any]] = {}
    inst_slug = inst_dir.parent.parent.name if inst_dir.parent.name == "pieces" else inst_dir.name

    for model_id, wav_path, is_self in targets:
        m, matched_mono, _, _, v3_payload = audit_single_candidate(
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
            inst_slug=inst_slug,
            is_master_self=is_self,
            master_hpss=master_hpss,
        )
        model_metrics[model_id] = m
        matched_audio_cache[model_id] = matched_mono
        v3_plot_cache[model_id] = v3_payload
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

    # 5. Generate 6-panel Visual Diff Dashboards + companion 2x2 v3 Micro-Physics PNGs
    visual_targets = [only_candidate.stem] if only_candidate is not None else [p.stem for p in amphion_wavs]
    generated_plots: list[str] = []
    if not skip_plots:
        for vid in visual_targets:
            if vid not in model_metrics:
                continue
            v_path = out_dir / f"visual_diff_{vid}.png"
            plot_visual_diff_dashboard(
                out_path=v_path,
                inst_label=f"{fam_label}/{target_name}",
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
            v3_path = out_dir / f"visual_diff_{vid}_v3_micro.png"
            plot_v3_micro_physics_dashboard(
                out_path=v3_path,
                inst_label=f"{fam_label}/{target_name}",
                amphion_id=vid,
                amphion_metrics=model_metrics[vid],
                v3_plot_payload=v3_plot_cache[vid],
                best_sota_id=best_sota_id,
                best_sota_metrics=model_metrics.get(best_sota_id) if best_sota_id else None,
            )
            generated_plots.append(str(v3_path))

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
                "hard_pass": m["hard_pass"],
                "hard_failures": m["hard_failures"],
                "lufs_match_error_db": m["loudness"].get("lufs_match_error_db"),
                "comb_prom_diff_max_db": m["texture_harmonicity"]["comb_peak_prominence_db"]["diff_max_db"],
                "comb_nb_spike_max_db": m["texture_harmonicity"]["comb_peak_prominence_db"]["narrowband_100_2500_spike_max_db"],
                "comb_nb_p2v_db": m["texture_harmonicity"]["comb_peak_prominence_db"]["narrowband_100_2500_p2v_db"],
                "comb_unmatched_max_db": m["texture_harmonicity"]["comb_peak_prominence_db"]["unmatched_excess_max_db"],
                "worst_1s_mr_stft_db": m["worst_1s_windows"]["worst_1s_mr_stft_db"],
                "note_loudness_corr": m["transient_dynamics"]["dynamic_expression_fidelity"]["note_loudness_corr"],
                "attack_rise_ratio": m["transient_dynamics"]["attack_rise_time_10_90_ms"].get("ratio"),
                "hpss_p_mr_stft_db": m["v3_micro_physics"]["hpss_dual_track"]["percussive_mr_stft_mae_db"],
                "hpss_ph_diff_db": m["v3_micro_physics"]["hpss_dual_track"]["percussive_to_harmonic_ratio_db"]["diff_db"],
                "attack_0_60ms_mae_db": m["v3_micro_physics"]["attack_window_0_60ms"]["attack_0_60ms_mae_db"],
                "overtone_h2_h5_mae_db": (
                    m["v3_micro_physics"]["harmonic_ratio_waterfall"].get("overtone_h2_h5_mae_db")
                    if m["v3_micro_physics"]["harmonic_ratio_waterfall"] is not None
                    else None
                ),
                "overtone_h2_h5_bias_db": (
                    m["v3_micro_physics"]["harmonic_ratio_waterfall"]["overtone_h2_h5_bias_db"]
                    if m["v3_micro_physics"]["harmonic_ratio_waterfall"] is not None
                    else None
                ),
                "stereo_iacc_mid": m["v4_signal_hygiene"]["stereo"]["cand_iacc_mid_0_5_4k"],
                "stereo_side_over_mid_db": m["v4_signal_hygiene"]["stereo"]["cand_side_over_mid_db"],
                "mps_log_mae_db": m["v3_micro_physics"]["modulation_power_spectrum"]["mps_log_mae_db"],
                "failed_anti_overfit_gates": m["hard_failures"],
                "diagnosis": m["diagnosis"],
            }
        )
    leaderboard.sort(key=lambda r: r["mr_stft_mae_db"])

    combined = {
        "schema_version": "amphion-audit-report-v4",
        "instrument": target_name,
        "family": fam_label,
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
            f"chroma={pa['template_chroma_cosine_both_active']:.3f} (bestShift={pa['best_chroma_shift_semitones']:+d}st:{pa['chroma_at_best_shift']:.3f}, pgShift={pa['best_pitchgram_shift_semitones']:+d}st) "
            f"noteOK={pa.get('note_pitch_confirm_rate', 1.0)*100:4.0f}% f0med={pa['pyin_f0_abs_median_cents']}c"
            if pa
            else "percussive"
        )
        prov = s.get("audio_provenance_hint", "?")
        prov_tag = "ZERO" if prov.startswith("exact_digital") else ("STDO" if prov.startswith("ultra_quiet") else ("LIVE" if prov.startswith("live_mic") else "UNK"))
        print(
            f"[{g0['verdict']:4s}] {inst:44s} [{prov_tag:4s}] | notes={s['midi_note_count']:3d} cov={s['time_coverage_ratio']*100:5.1f}% "
            f"| lag={oa['global_xcorr_lag_ms']:+5.0f}ms M2A={oa['midi_to_master_peak_recall_65ms']*100:3.0f}% A2M={oa['master_to_midi_peak_recall_65ms']*100:3.0f}% | {ch_str}"
        )
        for a in g0["anomalies"]:
            print(f"       -> {a}")
        return

    print(f"\n=== AUDIT v4: {inst} [{res['mode']}] | Gate-0: {res['gate0']['verdict']} | Best SOTA: {res['best_upstream_sota']} ===")
    for a in res["gate0"]["anomalies"]:
        print(f"  Gate-0: {a}")
    print(
        f"  {'Model':28s} {'MRSTFT':>6s} {'ERB24':>6s} {'Att60':>6s} {'HPSS-P':>6s} {'H2-5Δ':>6s} {'MPS':>5s} {'LUFSΔ':>6s} {'CombΔ':>6s} {'W1sMR':>6s} {'Cent%':>6s} {'HNRΔ':>6s}"
    )
    for row in res["leaderboard"]:
        ld = f"{row['lufs_match_error_db']:+6.2f}" if row.get("lufs_match_error_db") is not None else "   -  "
        h25 = f"{row['overtone_h2_h5_bias_db']:+6.1f}" if row.get("overtone_h2_h5_bias_db") is not None else "   -  "
        print(
            f"  {row['model_id']:28s} {row['mr_stft_mae_db']:6.2f} {row['erb_24_mae_db']:6.2f} {row['attack_0_60ms_mae_db']:6.2f} "
            f"{row['hpss_p_mr_stft_db']:6.2f} {h25} {row['mps_log_mae_db']:5.2f} {ld} {row['comb_prom_diff_max_db']:+6.1f} "
            f"{row['worst_1s_mr_stft_db']:6.2f} {row['centroid_err_pct']:+5.0f}% {row['hnr_diff_db']:+6.1f}"
        )
        if row["is_amphion"]:
            gates = row.get("hard_failures", [])
            verdict_tag = "HARD_PASS" if row.get("hard_pass", False) else f"HARD_FAIL ({len(gates)}): " + ", ".join(gates)
            print(f"      [{verdict_tag}]")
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
    parser.add_argument("--skip-plots", "--no-plot", action="store_true", dest="skip_plots", help="Skip matplotlib figure/PNG generation")
    parser.add_argument("--out-dir", type=pathlib.Path, default=None, help="Override output audit directory")
    args = parser.parse_args()

    if not args.all and args.inst_dir is None:
        parser.error("Provide <inst_dir> or --all")

    dirs = discover_benchmark_targets(BENCHMARKS_DIR) if args.all else [args.inst_dir]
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
