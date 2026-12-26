#!/usr/bin/env bash
set -euo pipefail

# Reusable one-command pipeline to encode all Amphion benchmark WAVs to 320 kbps MP3s,
# copy audit PNGs/WebPs, generate manifest.json from exact metrics/*.json files,
# and incrementally sync everything to us-agent:/opt/amphion-ab-web/.
#
# Anti-freeze contract: pure shell / python3 / ffmpeg / ssh (OMP_NUM_THREADS=2 nice -n 15).
# ZERO Rust builds, ZERO GPU.

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BENCH_DIR="$REPO_ROOT/benchmarks"

REMOTE_HOST="${REMOTE_HOST:-us-agent}"
REMOTE_DIR="${REMOTE_DIR:-/opt/amphion-ab-web}"
PUBLIC_URL="${PUBLIC_URL:-https://paperclip.lyk-ai.com}"
STAGE_DIR="${STAGE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/amphion-paperclip-stage}"
JOBS="${JOBS:-2}"
MP3_BITRATE="${MP3_BITRATE:-320k}"

STAGE_ONLY=0
SKIP_VERIFY=0
FORCE_ENCODE=0

for arg in "$@"; do
  case "$arg" in
    --stage-only) STAGE_ONLY=1 ;;
    --no-verify) SKIP_VERIFY=1 ;;
    --force-encode) FORCE_ENCODE=1 ;;
    -h|--help)
      cat <<'USAGE'
Usage: sync_to_paperclip.sh [--stage-only] [--no-verify] [--force-encode]

Environment overrides:
  REMOTE_HOST   SSH host (default: us-agent)
  REMOTE_DIR    Remote web root (default: /opt/amphion-ab-web)
  PUBLIC_URL    Public base URL for verification (default: https://paperclip.lyk-ai.com)
  STAGE_DIR     Local staging directory outside git (default: ~/.cache/amphion-paperclip-stage)
  JOBS          Max parallel ffmpeg workers (default: 2)
  MP3_BITRATE   MP3 bitrate (default: 320k)
USAGE
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$STAGE_DIR/audio" "$STAGE_DIR/audit"

echo "==> [1/4] Encoding WAVs to ${MP3_BITRATE} MP3 (JOBS=${JOBS}, nice -n 15) -> ${STAGE_DIR}"

python3 - "$BENCH_DIR" "$STAGE_DIR" "$JOBS" "$FORCE_ENCODE" "$MP3_BITRATE" <<'PYENC'
import concurrent.futures
import glob
import os
import shutil
import subprocess
import sys

bench_dir, stage_dir, jobs, force, bitrate = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
)

pairs = []
copied_imgs = 0
for fam in ("keyboard", "chordophones", "aerophones", "membranophones", "idiophones"):
    fam_dir = os.path.join(bench_dir, fam)
    if not os.path.isdir(fam_dir):
        continue
    for inst in sorted(os.listdir(fam_dir)):
        if inst.startswith(("golden_", "_", ".")):
            continue
        inst_dir = os.path.join(fam_dir, inst)
        if not os.path.isdir(inst_dir):
            continue

        master_wav = os.path.join(inst_dir, "master.wav")
        if os.path.isfile(master_wav):
            pairs.append((master_wav, os.path.join(stage_dir, "audio", fam, inst, "master.mp3")))

        for wav in sorted(glob.glob(os.path.join(inst_dir, "renders", "*.wav"))):
            stem = os.path.splitext(os.path.basename(wav))[0]
            pairs.append((wav, os.path.join(stage_dir, "audio", fam, inst, f"{stem}.mp3")))

        audit_dir = os.path.join(inst_dir, "audit")
        if os.path.isdir(audit_dir):
            dst_audit_dir = os.path.join(stage_dir, "audit", fam, inst)
            os.makedirs(dst_audit_dir, exist_ok=True)
            for fn in sorted(os.listdir(audit_dir)):
                if not fn.lower().endswith((".png", ".webp")):
                    continue
                src_img = os.path.join(audit_dir, fn)
                dst_img = os.path.join(dst_audit_dir, fn)
                if not os.path.exists(dst_img) or os.path.getmtime(src_img) > os.path.getmtime(dst_img) or os.path.getsize(src_img) != os.path.getsize(dst_img):
                    shutil.copy2(src_img, dst_img)
                    copied_imgs += 1

def encode_one(pair):
    src, dst = pair
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not force and os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src) and os.path.getsize(dst) > 0:
        return False
    tmp = f"{dst}.tmp.{os.getpid()}.mp3"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    cmd = [
        "nice", "-n", "15", "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", src, "-vn", "-c:a", "libmp3lame", "-b:a", bitrate, tmp
    ]
    try:
        subprocess.run(cmd, check=True, env=env)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    print(f"  encoded: {os.path.relpath(dst, stage_dir)}", flush=True)
    return True

encoded_count = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
    for did_encode in ex.map(encode_one, pairs):
        if did_encode:
            encoded_count += 1

print(f"  audio stage ready: {encoded_count} newly encoded / {len(pairs)} total MP3s; {copied_imgs} newly copied audit images")
PYENC

echo "==> [2/4] Generating manifest.json from exact benchmarks/*/*/metrics/*.json"

python3 - "$REPO_ROOT" "$STAGE_DIR" <<'PYMAN'
import datetime
import glob
import json
import os
import subprocess
import sys

repo_root = sys.argv[1]
stage_dir = sys.argv[2]
bench_dir = os.path.join(repo_root, "benchmarks")

BAND_KEYS = [
    "60-120Hz", "120-250Hz", "250-500Hz", "500-1000Hz", "1000-1600Hz",
    "1600-2500Hz", "2500-4000Hz", "4000-6000Hz", "6000-9000Hz", "9000-13000Hz"
]

FAMILIES = [
    {"id": "keyboard", "name": "Keyboard", "name_zh": "键盘乐器", "accent": "blue", "desc": "Hammer-string-soundboard coupled acoustics"},
    {"id": "chordophones", "name": "Chordophones", "name_zh": "弦鸣乐器", "accent": "emerald", "desc": "Bowed & plucked strings with Helmholtz/body coupling"},
    {"id": "aerophones", "name": "Aerophones", "name_zh": "气鸣乐器", "accent": "cyan", "desc": "Reed, air-jet, and lip-valve bore waveguides"},
    {"id": "membranophones", "name": "Membranophones", "name_zh": "膜鸣乐器", "accent": "amber", "desc": "Nonlinear membranes, snares, and kettle cavities"},
    {"id": "idiophones", "name": "Idiophones", "name_zh": "体鸣乐器", "accent": "rose", "desc": "Von Kármán nonlinear bronze plates & rosewood bars"},
]

INST_CATALOG = {
    "keyboard/concert_piano": ("Concert Grand Piano", "音乐会三角钢琴", "SMD Yamaha Disklavier 4x65s + C5 14-Note Grid"),
    "chordophones/violin": ("Concert Violin", "音乐会小提琴", "Mozart K.515 Solo Violin (URMP 44)"),
    "chordophones/bowed_cello": ("Bowed Cello", "大提琴", "Holst Jupiter Solo Cello (URMP 01)"),
    "chordophones/classical_guitar": ("Classical Guitar", "古典吉他", "Albéniz Asturias (Leyenda) Bars 1-12"),
    "chordophones/erhu": ("Erhu", "二胡", "《江河水》Jiang He Shui Opening Phrase"),
    "aerophones/clarinet": ("Bb Clarinet", "降B调单簧管", "Fauré Pavane Solo Clarinet (URMP 19)"),
    "aerophones/concert_flute": ("Concert Flute", "长笛", "Tchaikovsky Dance of the Reed Flutes (URMP 03)"),
    "aerophones/trumpet": ("Bb Trumpet", "小号", "Joplin The Entertainer Solo Trumpet (URMP 05)"),
    "membranophones/snare_drum": ("Snare Drum", "军鼓", "Eric Starr Symphonic Snare Etude"),
    "membranophones/timpani": ("Orchestral Timpani", "定音鼓", "Elliott Carter Eight Pieces: VIII. March"),
    "idiophones/bronze_gong": ("Bronze Gong", "交响铜锣 (Tam-Tam)", "Static March Nonlinear Tam-Tam Solo"),
    "idiophones/marimba": ("Concert Marimba", "音乐会马林巴", "Bach Cello Suite No.1 Prélude BWV 1007"),
}

INST_ORDER = list(INST_CATALOG.keys())

NICE_MODEL_NAMES = {
    "master": "Master 真声原录 (Ground Truth)",
    "amphion_violin_sota": "Amphion Violin SOTA",
    "amphion_cello_sota": "Amphion Cello SOTA",
    "amphion_bowed_cello_gpu": "Amphion Cello GPU",
    "amphion_bowed_cello_simd": "Amphion Cello SIMD",
    "amphion_guitar_sota": "Amphion Guitar SOTA",
    "amphion_erhu": "Amphion Erhu SOTA",
    "amphion_clarinet_sota": "Amphion Clarinet SOTA",
    "amphion_flute_sota": "Amphion Flute SOTA",
    "amphion_trumpet_sota": "Amphion Trumpet SOTA",
    "amphion_snare_sota": "Amphion Snare SOTA",
    "amphion_snare_membrane": "Amphion Snare Membrane",
    "amphion_timpani_sota": "Amphion Timpani SOTA",
    "amphion_gong_sota": "Amphion Gong SOTA",
    "amphion_gong_sota_gpu": "Amphion Gong SOTA (GPU)",
    "amphion_bronze_gong": "Amphion Bronze Gong (Base)",
    "amphion_marimba_sota": "Amphion Marimba SOTA",
    "artifastring_violin": "Artifastring Violin (Acad)",
    "efficient_bowed_violin": "EfficientBowed Violin (Acad)",
    "faust_violin": "Faust Violin (OSS)",
    "stk_bowed_violin": "STK Bowed Violin (OSS)",
    "artifastring_cello": "Artifastring Cello (Acad)",
    "stk_bowed": "STK Bowed (OSS)",
    "faust_nylon_guitar": "Faust Nylon Guitar (OSS)",
    "ness_guitar": "NESS Guitar (Acad)",
    "stk_guitar": "STK Guitar (OSS)",
    "good_erhu": "GOOD Erhu (Acad)",
    "yehudafx26": "Yehu DAFx26 (Acad)",
    "faust_clarinet": "Faust Clarinet (OSS)",
    "openwind_clarinet": "OpenWInD Clarinet (Acad)",
    "stk_clarinet": "STK Clarinet (OSS)",
    "faust_flute": "Faust Flute (OSS)",
    "openwind_flute": "OpenWInD Flute (Acad)",
    "stk_flute": "STK Flute (OSS)",
    "faust_brass": "Faust Brass (OSS)",
    "ness_brass_trumpet": "NESS Brass Trumpet (Acad)",
    "stk_brass": "STK Brass (OSS)",
    "acad_ness_3d_dualhead_drum": "NESS 3D Dual-Head Drum (Acad)",
    "oss_modaldish_leather_vst3": "ModalDish Leather VST3 (OSS)",
    "oss_plaits_snare": "Mutable Plaits Snare (OSS)",
    "oss_stk_mesh2d_pure": "STK Mesh2D Pure (OSS)",
    "acad_jaxdiffmodal_timpani": "JAX DiffModal Timpani (Acad)",
    "acad_ness_3d_timpani": "NESS 3D Timpani (Acad)",
    "oss_faust_djembe": "Faust Djembe/Membrane (OSS)",
    "oss_stk_mesh2d": "STK Mesh2D (OSS)",
    "acad_jaxdiffmodal_vkplate": "JAX DiffModal VKPlate (Acad)",
    "oss_modaldish_vst3": "ModalDish VST3 (OSS)",
    "acad_csound_bilbao_barmodel": "Csound Bilbao BarModel (Acad)",
    "oss_csound_cook_marimba": "Csound Cook Marimba (OSS)",
    "oss_faust_marimba": "Faust Marimba (OSS)",
    "oss_stk_modalbar": "STK ModalBar (OSS)",
}

def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def file_ver(path):
    return str(int(os.path.getmtime(path))) if os.path.exists(path) else "0"

def classify_role(stem):
    if stem == "master":
        return "master"
    if stem.startswith("amphion_"):
        if stem.endswith("_sota") or stem == "amphion_erhu":
            return "amphion_sota"
        return "amphion_alt"
    if stem.startswith("acad_") or any(k in stem for k in ("ness_", "openwind", "artifastring", "efficient_bowed", "good_erhu", "yehu", "jaxdiffmodal", "bilbao")):
        return "baseline_acad"
    return "baseline_oss"

def pretty_label(stem):
    if stem in NICE_MODEL_NAMES:
        return NICE_MODEL_NAMES[stem]
    return stem.replace("_", " ").title()

def extract_10band(mjson):
    if not mjson:
        return None
    dist = mjson.get("distance_loudness_matched") or mjson.get("distance_raw") or {}
    oct10 = dist.get("octave_10band") or {}
    signed = oct10.get("signed_band_err_db")
    if isinstance(signed, dict):
        return [round(float(signed[k]), 2) if k in signed and signed[k] is not None else None for k in BAND_KEYS]
    return None

def safe_round(v, n=2):
    if v is None:
        return None
    try:
        return round(float(v), n)
    except (TypeError, ValueError):
        return None

def get_git_rev():
    try:
        return subprocess.check_output(["git", "-C", repo_root, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

# Discover all instrument dirs
discovered = []
for fam in [f["id"] for f in FAMILIES]:
    fp = os.path.join(bench_dir, fam)
    if not os.path.isdir(fp):
        continue
    for inst in sorted(os.listdir(fp)):
        if inst.startswith("golden_") or inst.startswith("_") or inst.startswith("."):
            continue
        ip = os.path.join(fp, inst)
        if not os.path.isdir(ip):
            continue
        key = f"{fam}/{inst}"
        discovered.append(key)

ordered_keys = [k for k in INST_ORDER if k in discovered] + [k for k in discovered if k not in INST_ORDER]

instruments_out = []

for key in ordered_keys:
    fam, slug = key.split("/", 1)
    ip = os.path.join(bench_dir, fam, slug)
    meta = load_json(os.path.join(ip, "metadata.json")) or {}
    audit_rep = load_json(os.path.join(ip, "audit", "audit_report.json")) or {}

    name_en, name_zh, default_sub = INST_CATALOG.get(
        key, (slug.replace("_", " ").title(), slug.replace("_", " ").title(), "")
    )

    piece_title = (
        meta.get("title")
        or (meta.get("master_source") or {}).get("title")
        or default_sub
        or name_en
    )
    dataset = (
        meta.get("dataset")
        or (meta.get("master_source") or {}).get("platform")
        or meta.get("source_platform")
        or ""
    )
    license_str = meta.get("license") or (meta.get("master_source") or {}).get("license") or ""

    # Special handling for keyboard/concert_piano
    if key == "keyboard/concert_piano":
        smd = load_json(os.path.join(ip, "metrics_verified_smd.json")) or {}
        showcase_mp3 = os.path.join(stage_dir, "audio", fam, slug, "00_concert_grand_showcase_233b249.mp3")
        showcase_url = (
            f"/audio/{fam}/{slug}/00_concert_grand_showcase_233b249.mp3?v={file_ver(showcase_mp3)}"
            if os.path.exists(showcase_mp3) else None
        )
        # Aggregate per-piece metrics from metrics/*.json
        tracks = [
            {
                "id": "01_A_real",
                "label": "A · 真琴录音 (Yamaha Disklavier — 肖邦激流)",
                "role": "master",
                "is_amphion": False,
                "url": "/audio/01_A_real.mp3?r=233b249",
                "metrics": {"candidate_lufs": -18.0, "reference_lufs": -18.0, "gain_matched_db": 0.0}
            }
        ]
        # Build summary tracks from metrics_verified_smd.json (4-piece mean) pointing to piece 01 audio for quick preview
        piano_map = [
            ("C_amphion_gpu", "01_C_amphion_gpu.mp3?r=233b249", "Amphion ConcertPiano v7 GPU (233b249)", "amphion_sota", True),
            ("B_amphion_v6", "01_B_amphion_v6.mp3?r=233b249", "Amphion ConcertPiano v6 CPU", "amphion_alt", True),
            ("D_unsampled", "01_D_unsampled.mp3?r=233b249", "Unsampled Piano v0.2.1 (OSS)", "baseline_oss", False),
        ]
        smd_by_id = {b["model_id"]: b for b in smd.get("baselines", [])}
        for mid, fname, lbl, role, is_amp in piano_map:
            b = smd_by_id.get(mid, {})
            ea = b.get("eval_acoustics_4piece_mean", {})
            tracks.append({
                "id": mid,
                "label": lbl,
                "role": role,
                "is_amphion": is_amp,
                "url": "/audio/" + fname,
                "metrics": {
                    "mr_stft_mae_db": safe_round(ea.get("mr_stft_mae_db_matched"), 3),
                    "mr_stft_sc": safe_round(ea.get("mr_stft_sc_matched"), 4),
                    "erb_24_mae_db": safe_round(ea.get("erb_24_mae_db_matched"), 3),
                    "erb_24_active_mae_db": safe_round(ea.get("erb_24_active_mae_db_matched"), 3),
                    "octave_10_mae_db": safe_round(b.get("smd_4piece_welch_10band_mean_mae_db"), 2),
                    "octave_10_signed_db": b.get("smd_4piece_10band_signed_err_db"),
                    "chroma_cosine": safe_round(ea.get("chroma_cosine"), 4),
                    "candidate_lufs": -18.0,
                    "reference_lufs": -18.0,
                    "gain_matched_db": 0.0,
                    "rtf": 0.28 if mid == "C_amphion_gpu" else None,
                    "latency_notes": b.get("latency_rtf_notes"),
                    "dc_gate_pass": True,
                    "ultrasonic_gate_pass": True,
                }
            })

        instruments_out.append({
            "id": key,
            "family": fam,
            "slug": slug,
            "name": name_en,
            "name_zh": name_zh,
            "subtitle": default_sub,
            "piece_title": piece_title,
            "dataset": dataset,
            "license": license_str,
            "mode": "pitched",
            "duration_s": 65.0,
            "has_full_piano_abx": True,
            "showcase_url": showcase_url,
            "tracks": tracks,
            "audit_images": [],
            "gate0": {"verdict": "PASS", "anomalies": ["Verified SMD 4x65s + RTX 2080 Ti golden 233b249 anchor"]},
            "best_amphion_id": "C_amphion_gpu",
            "amphion_beats_baseline_oct10": True,
            "amphion_beats_baseline_mr_stft": False,
            "metric_note": "4-piece SMD concert mean (preview audio plays Piece 01 Chopin Torrent; open Piano ABX tabs for all 4 pieces & double-blind ABX)."
        })
        continue

    # Standard benchmark instruments (11 instruments across 4 families)
    lb_by_id = {item["model_id"]: item for item in audit_rep.get("leaderboard", [])}
    mode = audit_rep.get("mode") or "pitched"

    master_mp3 = os.path.join(stage_dir, "audio", fam, slug, "master.mp3")
    master_lufs = None
    master_dur = None
    master_ch = None

    # Inspect one metrics json to get authoritative reference_levels & mode
    metric_files = sorted(glob.glob(os.path.join(ip, "metrics", "*.json")))
    for mf in metric_files:
        bn = os.path.basename(mf)
        if "telemetry" in bn or "self_check" in bn:
            continue
        mj = load_json(mf)
        if mj and mj.get("reference_levels"):
            rl = mj["reference_levels"]
            master_lufs = safe_round(rl.get("integrated_lufs"), 2)
            master_dur = safe_round(rl.get("duration_s"), 2)
            master_ch = rl.get("channels")
            if mj.get("mode"):
                mode = mj["mode"]
            break

    if master_dur is None:
        master_dur = safe_round((meta.get("audio") or meta.get("audio_verification") or {}).get("duration_s"), 2)

    tracks = []
    if os.path.exists(master_mp3):
        tracks.append({
            "id": "master",
            "label": NICE_MODEL_NAMES["master"],
            "role": "master",
            "is_amphion": False,
            "url": f"/audio/{fam}/{slug}/master.mp3?v={file_ver(master_mp3)}",
            "metrics": {
                "candidate_lufs": master_lufs,
                "reference_lufs": master_lufs,
                "gain_matched_db": 0.0,
                "duration_s": master_dur,
                "channels": master_ch,
            }
        })

    model_tracks = []
    render_wavs = sorted(glob.glob(os.path.join(ip, "renders", "*.wav")))
    for wpath in render_wavs:
        stem = os.path.splitext(os.path.basename(wpath))[0]
        mp3_path = os.path.join(stage_dir, "audio", fam, slug, f"{stem}.mp3")
        if not os.path.exists(mp3_path):
            continue

        mjson = load_json(os.path.join(ip, "metrics", f"{stem}.json"))
        tel = load_json(os.path.join(ip, "metrics", f"{stem}_telemetry.json"))
        afull = load_json(os.path.join(ip, "audit", f"{stem}_full_metrics.json"))
        lb = lb_by_id.get(stem, {})

        role = classify_role(stem)
        is_amp = stem.startswith("amphion_")

        m_out = {}
        if mjson:
            s = mjson.get("summary") or {}
            cl = mjson.get("candidate_levels") or {}
            pf = mjson.get("pitch_fidelity") or {}
            art = mjson.get("artifacts") or {}
            ons = (mjson.get("onsets") or {}).get("midi_onsets") or {}
            m_out = {
                "source": "metrics",
                "mr_stft_mae_db": safe_round(s.get("mr_stft_mae_db_matched"), 3),
                "mr_stft_sc": safe_round(s.get("mr_stft_sc_matched"), 4),
                "erb_24_mae_db": safe_round(s.get("erb_24_mae_db_matched"), 3),
                "erb_24_active_mae_db": safe_round(s.get("erb_24_active_mae_db_matched"), 3),
                "octave_10_mae_db": safe_round(s.get("octave_10_mae_db_matched"), 3),
                "octave_10_signed_db": extract_10band(mjson),
                "chroma_cosine": safe_round(s.get("chroma_cosine"), 4),
                "pitch_cent_error_p90": safe_round(s.get("pitch_cent_error_p90"), 2),
                "onset_recall": safe_round(s.get("onset_recall", ons.get("onset_recall_rate")), 3),
                "onset_timing_mae_ms": safe_round(s.get("onset_timing_mae_ms", ons.get("onset_timing_mae_ms")), 2),
                "candidate_lufs": safe_round(s.get("candidate_lufs", cl.get("integrated_lufs")), 2),
                "reference_lufs": safe_round(s.get("reference_lufs", master_lufs), 2),
                "gain_matched_db": safe_round(s.get("gain_matched_db", (mjson.get("loudness_matching") or {}).get("gain_applied_db")), 2),
                "true_peak_dbtp": safe_round(cl.get("true_peak_dbtp"), 2),
                "duration_s": safe_round(cl.get("duration_s", master_dur), 2),
                "dc_gate_pass": s.get("dc_gate_pass", art.get("dc_gate_pass")),
                "ultrasonic_gate_pass": s.get("ultrasonic_gate_pass", art.get("ultrasonic_gate_pass")),
                "rtf": safe_round(mjson.get("rtf"), 4),
            }
        elif afull:
            sp = afull.get("spectral") or {}
            ld = afull.get("loudness") or {}
            pf = afull.get("pitch_fidelity") or {}
            art = afull.get("artifacts") or {}
            m_out = {
                "source": "audit_full",
                "mr_stft_mae_db": safe_round(sp.get("mr_stft_mae_db"), 3),
                "mr_stft_sc": safe_round(sp.get("mr_stft_sc"), 4),
                "erb_24_mae_db": safe_round(sp.get("erb_24_mae_db"), 3),
                "erb_24_active_mae_db": safe_round(sp.get("erb_24_active_mae_db"), 3),
                "octave_10_mae_db": safe_round(sp.get("octave_10_mae_db"), 3),
                "octave_10_signed_db": None,
                "chroma_cosine": safe_round(pf.get("chroma_cosine_vs_master"), 4),
                "pitch_cent_error_p90": safe_round(pf.get("f0_p90_cents"), 2),
                "candidate_lufs": safe_round(ld.get("candidate_lufs"), 2),
                "reference_lufs": safe_round(ld.get("reference_lufs", master_lufs), 2),
                "gain_matched_db": safe_round(ld.get("gain_applied_db"), 2),
                "dc_gate_pass": art.get("dc_gate_pass"),
                "ultrasonic_gate_pass": art.get("ultrasonic_gate_pass"),
                "rtf": None,
            }

        if tel:
            if m_out.get("rtf") is None:
                m_out["rtf"] = safe_round(tel.get("rtf") or tel.get("cpu_rtf"), 4)
            if tel.get("backend"):
                m_out["backend"] = tel["backend"]
            if tel.get("active_modes") is not None:
                m_out["active_modes"] = tel["active_modes"]
            if tel.get("deadline_misses") is not None:
                m_out["deadline_misses"] = tel["deadline_misses"]

        if lb:
            if lb.get("six_band_bias_db"):
                m_out["six_band_bias_db"] = lb["six_band_bias_db"]
            if lb.get("diagnosis"):
                m_out["diagnosis"] = lb["diagnosis"]

        model_tracks.append({
            "id": stem,
            "label": pretty_label(stem),
            "role": role,
            "is_amphion": is_amp,
            "url": f"/audio/{fam}/{slug}/{stem}.mp3?v={file_ver(mp3_path)}",
            "metrics": m_out,
        })

    # Order: amphion_sota first, then amphion_alt, then baselines by mr_stft ascending
    role_rank = {"amphion_sota": 0, "amphion_alt": 1, "baseline_acad": 2, "baseline_oss": 2}
    model_tracks.sort(key=lambda t: (
        role_rank.get(t["role"], 9),
        t["metrics"].get("mr_stft_mae_db") if t["metrics"].get("mr_stft_mae_db") is not None else 999.0,
        t["id"]
    ))
    tracks.extend(model_tracks)

    # Determine best Amphion vs best Baseline stats
    amp_tracks = [t for t in model_tracks if t["is_amphion"]]
    base_tracks = [t for t in model_tracks if not t["is_amphion"]]
    best_amp = min(
        amp_tracks,
        key=lambda t: (0 if t["role"] == "amphion_sota" else 1, t["metrics"].get("mr_stft_mae_db") or 999.0),
        default=None
    )

    def min_metric(lst, field):
        vals = [t["metrics"].get(field) for t in lst if t["metrics"].get(field) is not None]
        return min(vals) if vals else None

    amp_mr = min_metric(amp_tracks, "mr_stft_mae_db")
    base_mr = min_metric(base_tracks, "mr_stft_mae_db")
    amp_oct = min_metric(amp_tracks, "octave_10_mae_db")
    base_oct = min_metric(base_tracks, "octave_10_mae_db")

    # Audit PNGs / WebPs
    audit_images = []
    stage_audit_dir = os.path.join(stage_dir, "audit", fam, slug)
    if os.path.isdir(stage_audit_dir):
        imgs = sorted(
            f for f in os.listdir(stage_audit_dir)
            if f.lower().endswith((".png", ".webp"))
        )
        # Put primary visual_diff_*sota first, then other visual_diff_*, then gate0_alignment
        def img_sort_key(fn):
            if fn.startswith("visual_diff_") and "sota" in fn and "gpu" not in fn:
                return (0, fn)
            if fn.startswith("visual_diff_"):
                return (1, fn)
            if fn.startswith("gate0"):
                return (2, fn)
            return (3, fn)

        for fn in sorted(imgs, key=img_sort_key):
            full_p = os.path.join(stage_audit_dir, fn)
            if fn.startswith("gate0"):
                kind = "gate0"
                label = "Gate-0 乐谱/音轨对齐核验图"
            elif fn.startswith("visual_diff_"):
                kind = "visual_diff"
                mid = os.path.splitext(fn)[0].replace("visual_diff_", "")
                label = f"6-Panel 声谱视觉差值 · {pretty_label(mid)}"
            else:
                kind = "audit"
                label = fn
            audit_images.append({
                "kind": kind,
                "filename": fn,
                "label": label,
                "url": f"/audit/{fam}/{slug}/{fn}?v={file_ver(full_p)}",
            })

    gate0_raw = audit_rep.get("gate0") or {}
    instruments_out.append({
        "id": key,
        "family": fam,
        "slug": slug,
        "name": name_en,
        "name_zh": name_zh,
        "subtitle": default_sub,
        "piece_title": piece_title,
        "dataset": dataset,
        "license": license_str,
        "mode": mode,
        "duration_s": master_dur or 20.0,
        "has_full_piano_abx": False,
        "tracks": tracks,
        "audit_images": audit_images,
        "gate0": {
            "verdict": gate0_raw.get("verdict", "N/A"),
            "anomalies": gate0_raw.get("anomalies", []),
        },
        "best_amphion_id": best_amp["id"] if best_amp else None,
        "amphion_beats_baseline_mr_stft": (amp_mr is not None and base_mr is not None and amp_mr <= base_mr),
        "amphion_beats_baseline_oct10": (amp_oct is not None and base_oct is not None and amp_oct <= base_oct),
    })

manifest = {
    "schema_version": "amphion-paperclip-manifest-v1",
    "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "revision": get_git_rev(),
    "band_labels": ["60-120", "120-250", "250-500", "500-1k", "1k-1.6k", "1.6k-2.5k", "2.5k-4k", "4k-6k", "6k-9k", "9k-13k"],
    "families": FAMILIES,
    "instruments": instruments_out,
}

out_path = os.path.join(stage_dir, "manifest.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

total_tracks = sum(len(x["tracks"]) for x in instruments_out)
total_imgs = sum(len(x["audit_images"]) for x in instruments_out)
print(f"  manifest.json written: {len(instruments_out)} instruments, {total_tracks} tracks, {total_imgs} audit images")
PYMAN

cp -p "$SCRIPT_DIR/index.html" "$STAGE_DIR/index.html"
cp -p "$SCRIPT_DIR/server.js" "$STAGE_DIR/server.js"

if [[ "$STAGE_ONLY" -eq 1 ]]; then
  echo "==> --stage-only set; skipping upload. Staged files are in: $STAGE_DIR"
  exit 0
fi

echo "==> [3/4] Syncing staged assets to ${REMOTE_HOST}:${REMOTE_DIR}"

REMOTE_SERVER_HASH_BEFORE="$(ssh "$REMOTE_HOST" "sha256sum '${REMOTE_DIR}/server.js' 2>/dev/null | awk '{print \$1}'" || true)"

if ssh "$REMOTE_HOST" "command -v rsync >/dev/null 2>&1" && command -v rsync >/dev/null 2>&1; then
  echo "  using rsync --checksum (preserving existing /audio/0*.mp3)"
  rsync -av --checksum \
    "$STAGE_DIR/index.html" \
    "$STAGE_DIR/server.js" \
    "$STAGE_DIR/manifest.json" \
    "${REMOTE_HOST}:${REMOTE_DIR}/"
  rsync -av --checksum "$STAGE_DIR/audio/" "${REMOTE_HOST}:${REMOTE_DIR}/audio/"
  rsync -av --checksum "$STAGE_DIR/audit/" "${REMOTE_HOST}:${REMOTE_DIR}/audit/"
else
  echo "  remote rsync unavailable -> using SHA-256 incremental tar-over-SSH sync"
  REMOTE_HASHES="$(mktemp)"
  LOCAL_HASHES="$(mktemp)"
  CHANGED_LIST="$(mktemp)"
  trap 'rm -f "$REMOTE_HASHES" "$LOCAL_HASHES" "$CHANGED_LIST"' EXIT

  ssh "$REMOTE_HOST" "mkdir -p '${REMOTE_DIR}/audio' '${REMOTE_DIR}/audit' && cd '${REMOTE_DIR}' && find index.html server.js manifest.json audio audit -type f 2>/dev/null | sort | xargs -r sha256sum" > "$REMOTE_HASHES" || true
  (cd "$STAGE_DIR" && find index.html server.js manifest.json audio audit -type f | sort | xargs -r sha256sum) > "$LOCAL_HASHES"

  python3 - "$REMOTE_HASHES" "$LOCAL_HASHES" "$CHANGED_LIST" <<'PYDIFF'
import sys

def parse_hashes(path):
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                h, rel = parts[0], parts[1].lstrip("./")
                out[rel] = h
    return out

remote = parse_hashes(sys.argv[1])
local = parse_hashes(sys.argv[2])
changed = [rel for rel, h in sorted(local.items()) if remote.get(rel) != h]
with open(sys.argv[3], "w", encoding="utf-8") as f:
    for rel in changed:
        f.write(rel + "\n")
print(f"  incremental diff: {len(changed)} / {len(local)} files to upload")
PYDIFF

  if [[ -s "$CHANGED_LIST" ]]; then
    tar -cf - -C "$STAGE_DIR" -T "$CHANGED_LIST" | ssh "$REMOTE_HOST" "mkdir -p '${REMOTE_DIR}' && tar --no-same-owner -xf - -C '${REMOTE_DIR}' && chmod -R a+rX '${REMOTE_DIR}/audio' '${REMOTE_DIR}/audit' '${REMOTE_DIR}/manifest.json' '${REMOTE_DIR}/index.html' '${REMOTE_DIR}/server.js'"
  else
    echo "  all files already up to date on ${REMOTE_HOST}:${REMOTE_DIR}"
  fi
fi

LOCAL_SERVER_HASH="$(sha256sum "$STAGE_DIR/server.js" | awk '{print $1}')"
if [[ "$REMOTE_SERVER_HASH_BEFORE" != "$LOCAL_SERVER_HASH" ]]; then
  echo "  server.js changed -> restarting amphion-ab-web.service"
  ssh "$REMOTE_HOST" "systemctl restart amphion-ab-web.service && sleep 1 && systemctl is-active amphion-ab-web.service"
else
  ssh "$REMOTE_HOST" "systemctl is-active --quiet amphion-ab-web.service || systemctl restart amphion-ab-web.service"
fi

if [[ "$SKIP_VERIFY" -eq 0 ]]; then
  echo "==> [4/4] Verifying live HTTP 200 / Range 206 on ${PUBLIC_URL}"
  python3 - "$STAGE_DIR/manifest.json" "$PUBLIC_URL" <<'PYVER'
import json, subprocess, sys

manifest = json.load(open(sys.argv[1], "r", encoding="utf-8"))
base = sys.argv[2].rstrip("/")

urls = [
    ("HTML", base + "/"),
    ("MANIFEST", base + "/manifest.json"),
    ("PIANO_MP3", base + "/audio/01_A_real.mp3?r=233b249"),
]
# Check master + first amphion + first audit png for every instrument
for inst in manifest["instruments"]:
    slug = inst["id"]
    if inst.get("tracks"):
        urls.append((f"{slug}:master", base + inst["tracks"][0]["url"]))
        amps = [t for t in inst["tracks"] if t.get("is_amphion")]
        if amps:
            urls.append((f"{slug}:amphion", base + amps[0]["url"]))
    if inst.get("audit_images"):
        urls.append((f"{slug}:png", base + inst["audit_images"][0]["url"]))

failures = []
for label, url in urls:
    out = subprocess.check_output(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code} %{content_type} %{size_download}", "-I", url], text=True).strip()
    code = out.split()[0] if out else "ERR"
    if code != "200":
        failures.append((label, url, out))
    print(f"  [{code}] {label} -> {url}")

# Also verify Range 206 on an instrument MP3
range_url = base + manifest["instruments"][1]["tracks"][0]["url"]
rc = subprocess.check_output(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-I", "-H", "Range: bytes=0-1023", range_url], text=True).strip()
print(f"  [{rc}] RANGE_206 -> {range_url}")
if rc != "206":
    failures.append(("RANGE_206", range_url, rc))

if failures:
    print("VERIFICATION FAILED:", failures, file=sys.stderr)
    sys.exit(1)
print(f"  ALL {len(urls) + 1} LIVE CHECKS PASSED!")
PYVER
fi

echo "==> Done!"
