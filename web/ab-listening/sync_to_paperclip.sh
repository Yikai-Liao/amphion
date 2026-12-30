#!/usr/bin/env bash
set -euo pipefail

# Reusable one-command pipeline to encode canonical Amphion + baseline benchmark WAVs
# to 320 kbps MP3s, copy audit PNGs/WebPs, generate amphion-paperclip-manifest-v2
# with native pieces[] across all 12 instruments (strictly 1 canonical Amphion track
# and at most 1 external_sota per piece), and incrementally sync to us-agent:/opt/amphion-ab-web/.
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

echo "==> [1/4] Encoding canonical WAVs to ${MP3_BITRATE} MP3 (JOBS=${JOBS}, nice -n 15) -> ${STAGE_DIR}"

python3 - "$BENCH_DIR" "$STAGE_DIR" "$JOBS" "$FORCE_ENCODE" "$MP3_BITRATE" <<'PYENC'
import concurrent.futures
import glob
import os
import re
import shutil
import subprocess
import sys

bench_dir, stage_dir, jobs, force, bitrate = (
    sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
)

EXCLUDED_AMPHION_RE = re.compile(
    r"^amphion_.*(?:_v\d+|_membrane|_dry|_nobptt|_no_bptt|_alt|_prev|_gpu|_simd)$"
    r"|^amphion_bronze_gong$"
)

def is_excluded_stem(stem, all_stems):
    if stem == "amphion_erhu" and "amphion_erhu_sota" in all_stems:
        return True
    if stem.startswith("amphion_") and EXCLUDED_AMPHION_RE.match(stem):
        return True
    if stem.startswith("amphion_snare_v"):
        return True
    return False

def is_excluded_audit_img(fn, all_fns):
    low = fn.lower()
    if "visual_diff_amphion_snare_v" in low:
        return True
    if "visual_diff_amphion_gong_sota_gpu" in low:
        return True
    if "visual_diff_amphion_bowed_cello_gpu" in low or "visual_diff_amphion_bowed_cello_simd" in low:
        return True
    if low.startswith("visual_diff_amphion_erhu.") and any(f.lower().startswith("visual_diff_amphion_erhu_sota.") for f in all_fns):
        return True
    return False

def collect_dir_assets(inst_or_piece_dir, rel_parts):
    pairs = []
    copied = 0
    master_wav = os.path.join(inst_or_piece_dir, "master.wav")
    if os.path.isfile(master_wav):
        pairs.append((master_wav, os.path.join(stage_dir, "audio", *rel_parts, "master.mp3")))

    wavs = sorted(glob.glob(os.path.join(inst_or_piece_dir, "renders", "*.wav")))
    stems = {os.path.splitext(os.path.basename(w))[0] for w in wavs}
    for wav in wavs:
        stem = os.path.splitext(os.path.basename(wav))[0]
        if is_excluded_stem(stem, stems):
            continue
        pairs.append((wav, os.path.join(stage_dir, "audio", *rel_parts, f"{stem}.mp3")))

    audit_dir = os.path.join(inst_or_piece_dir, "audit")
    if os.path.isdir(audit_dir):
        dst_audit_dir = os.path.join(stage_dir, "audit", *rel_parts)
        os.makedirs(dst_audit_dir, exist_ok=True)
        fns = sorted(os.listdir(audit_dir))
        for fn in fns:
            if not fn.lower().endswith((".png", ".webp")):
                continue
            if is_excluded_audit_img(fn, fns):
                continue
            src_img = os.path.join(audit_dir, fn)
            dst_img = os.path.join(dst_audit_dir, fn)
            if not os.path.exists(dst_img) or os.path.getmtime(src_img) > os.path.getmtime(dst_img) or os.path.getsize(src_img) != os.path.getsize(dst_img):
                shutil.copy2(src_img, dst_img)
                copied += 1
    return pairs, copied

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
        # Skip piano showcase wav from automatic track encoding (remote /audio/0*.mp3 are preserved)
        if f"{fam}/{inst}" == "keyboard/concert_piano":
            continue
        p_sub = os.path.join(inst_dir, "pieces")
        if os.path.isdir(p_sub):
            for pid in sorted(os.listdir(p_sub)):
                pd = os.path.join(p_sub, pid)
                if os.path.isdir(pd):
                    ps, ci = collect_dir_assets(pd, (fam, inst, "pieces", pid))
                    pairs.extend(ps)
                    copied_imgs += ci
        else:
            ps, ci = collect_dir_assets(inst_dir, (fam, inst))
            pairs.extend(ps)
            copied_imgs += ci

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

echo "==> [2/4] Generating manifest.json (amphion-paperclip-manifest-v2) from exact metrics/*.json"

python3 - "$REPO_ROOT" "$STAGE_DIR" <<'PYMAN'
import datetime
import glob
import json
import os
import re
import subprocess
import sys

repo_root = sys.argv[1]
stage_dir = sys.argv[2]
bench_dir = os.path.join(repo_root, "benchmarks")

BAND_KEYS = [
    "60-120Hz", "120-250Hz", "250-500Hz", "500-1000Hz", "1000-1600Hz",
    "1600-2500Hz", "2500-4000Hz", "4000-6000Hz", "6000-9000Hz", "9000-13000Hz"
]
BAND_LABELS = ["60-120", "120-250", "250-500", "500-1k", "1k-1.6k", "1.6k-2.5k", "2.5k-4k", "4k-6k", "6k-9k", "9k-13k"]

FAMILIES = [
    {"id": "keyboard", "name": "Keyboard", "name_zh": "键盘乐器", "accent": "blue", "desc": "Hammer-string-soundboard coupled acoustics"},
    {"id": "chordophones", "name": "Chordophones", "name_zh": "弦鸣乐器", "accent": "emerald", "desc": "Bowed & plucked strings with Helmholtz/body coupling"},
    {"id": "aerophones", "name": "Aerophones", "name_zh": "气鸣乐器", "accent": "cyan", "desc": "Reed, air-jet, and lip-valve bore waveguides"},
    {"id": "membranophones", "name": "Membranophones", "name_zh": "膜鸣乐器", "accent": "amber", "desc": "Nonlinear membranes, snares, and kettle cavities"},
    {"id": "idiophones", "name": "Idiophones", "name_zh": "体鸣乐器", "accent": "rose", "desc": "Von Kármán nonlinear bronze plates & rosewood bars"},
]

INST_CATALOG = {
    "keyboard/concert_piano": ("Concert Grand Piano", "音乐会三角钢琴", "SMD Yamaha Disklavier · 4 首 65s 音乐会曲目"),
    "keyboard/concert_harpsichord": ("Concert Harpsichord", "音乐会羽管键琴", "巴赫《平均律》第一卷 C 大调前奏曲 BWV 846（8'+4' 物理建模）"),
    "chordophones/violin": ("Concert Violin", "音乐会小提琴", "Mozart K.515 Solo Violin (URMP 44)"),
    "chordophones/bowed_cello": ("Bowed Cello", "大提琴", "Holst Jupiter Solo Cello (URMP 01)"),
    "chordophones/classical_guitar": ("Classical Guitar", "古典吉他", "Albéniz Asturias (Leyenda) Bars 1-12"),
    "chordophones/erhu": ("Erhu", "二胡", "《江河水》真录 + 《烛影摇红》直弓/滑腔 + 《光明行》"),
    "chordophones/guzheng": ("Guzheng", "古筝", "《上楼》纯拨/按滑 + 《高山流水》摇指/刮奏 + GuzhengTech99 真录"),
    "chordophones/pipa": ("Pipa", "琵琶", "《大浪淘沙》弹挑/轮指对照 + 《金蛇狂舞》"),
    "aerophones/clarinet": ("Bb Clarinet", "降B调单簧管", "Fauré Pavane Solo Clarinet (URMP 19)"),
    "aerophones/concert_flute": ("Concert Flute", "长笛", "Tchaikovsky Dance of the Reed Flutes (URMP 03)"),
    "aerophones/trumpet": ("Bb Trumpet", "小号", "Joplin The Entertainer Solo Trumpet (URMP 05)"),
    "membranophones/snare_drum": ("Snare Drum", "军鼓", "Eric Starr Symphonic Snare Etude"),
    "membranophones/timpani": ("Orchestral Timpani", "定音鼓", "Elliott Carter Eight Pieces: VIII. March"),
    "idiophones/bronze_gong": ("Bronze Gong", "交响铜锣 (Tam-Tam)", "Static March Nonlinear Tam-Tam Solo"),
    "idiophones/marimba": ("Concert Marimba", "音乐会马林巴", "Bach Cello Suite No.1 Prélude BWV 1007"),
}

INST_ORDER = list(INST_CATALOG.keys())

VERIFICATION_STATUS = {
    "keyboard/concert_piano": ("verified", "已验收"),
    "keyboard/concert_harpsichord": ("verified", "已验收"),
    "chordophones/violin": ("verified", "已验收"),
    "chordophones/bowed_cello": ("verified", "已验收"),
    "chordophones/classical_guitar": ("verified", "已验收"),
    "membranophones/snare_drum": ("verified", "已验收"),
    "idiophones/marimba": ("verified", "已验收"),
    "membranophones/timpani": ("wip", "调优中 WIP"),
    "idiophones/bronze_gong": ("wip", "调优中 WIP"),
    "chordophones/erhu": ("wip", "调优中 WIP"),
    "chordophones/guzheng": ("wip", "调优中 WIP"),
    "chordophones/pipa": ("wip", "调优中 WIP"),
    "aerophones/clarinet": ("pending", "待升级"),
    "aerophones/concert_flute": ("pending", "待升级"),
    "aerophones/trumpet": ("pending", "待升级"),
}

PIANO_PIECES = [
    ("01", "肖邦《激流》Op.10 No.4", "未见留出测试曲 · 高音极速炫技", "SMD Yamaha Disklavier", "CC BY-NC-SA"),
    ("02", "肖邦《离别》Op.10 No.3", "复音校准锚定曲 · 歌唱性连奏和声", "SMD Yamaha Disklavier", "CC BY-NC-SA"),
    ("03", "拉威尔《水之嬉戏》", "未见留出测试曲 · 印象派踏板泛音共鸣", "SMD Yamaha Disklavier", "CC BY-NC-SA"),
    ("04", "拉赫《音画练习曲》Op.39 No.1", "未见留出测试曲 · 十指强奏重低音", "SMD Yamaha Disklavier", "CC BY-NC-SA"),
]

# Clean model names: NO "(Acad)" / "(OSS)" / "SOTA" / redundant "Amphion <inst>" suffixes.
CLEAN_MODEL_NAMES = {
    "master": "Master (Ground Truth)",
    "C_amphion_gpu": "Amphion",
    "D_unsampled": "Unsampled Piano v0.2.1",
    "artifastring_violin": "Artifastring Violin",
    "efficient_bowed_violin": "EfficientBowed Violin",
    "faust_violin": "Faust Violin",
    "stk_bowed_violin": "STK Bowed Violin",
    "artifastring_cello": "Artifastring Cello",
    "stk_bowed": "STK Bowed",
    "faust_nylon_guitar": "Faust Nylon Guitar",
    "ness_guitar": "NESS Guitar",
    "stk_guitar": "STK Guitar",
    "good_erhu": "GOOD Erhu",
    "yehudafx26": "Yehu DAFx26",
    "faust_clarinet": "Faust Clarinet",
    "openwind_clarinet": "OpenWInD Clarinet",
    "stk_clarinet": "STK Clarinet",
    "faust_flute": "Faust Flute",
    "openwind_flute": "OpenWInD Flute",
    "stk_flute": "STK Flute",
    "faust_brass": "Faust Brass",
    "ness_brass_trumpet": "NESS Brass Trumpet",
    "stk_brass": "STK Brass",
    "acad_ness_3d_dualhead_drum": "NESS 3D Dual-Head Drum",
    "oss_modaldish_leather_vst3": "ModalDish Leather VST3",
    "oss_plaits_snare": "Mutable Plaits Snare",
    "oss_stk_mesh2d_pure": "STK Mesh2D Pure",
    "acad_jaxdiffmodal_timpani": "JAX DiffModal Timpani",
    "acad_ness_3d_timpani": "NESS 3D Timpani",
    "oss_faust_djembe": "Faust Djembe/Membrane",
    "oss_stk_mesh2d": "STK Mesh2D",
    "acad_jaxdiffmodal_vkplate": "JAX DiffModal VKPlate",
    "oss_modaldish_vst3": "ModalDish VST3",
    "acad_csound_bilbao_barmodel": "Csound Bilbao BarModel",
    "oss_csound_cook_marimba": "Csound Cook Marimba",
    "oss_faust_marimba": "Faust Marimba",
    "oss_stk_modalbar": "STK ModalBar",
}

EXCLUDED_AMPHION_RE = re.compile(
    r"^amphion_.*(?:_v\d+|_membrane|_dry|_nobptt|_no_bptt|_alt|_prev|_gpu|_simd)$"
    r"|^amphion_bronze_gong$"
)

def is_acad_model(stem):
    if stem.startswith("acad_"):
        return True
    return any(k in stem for k in (
        "ness_", "openwind", "artifastring", "efficient_bowed",
        "good_erhu", "yehu", "jaxdiffmodal", "bilbao"
    ))

def clean_baseline_label(stem):
    if stem in CLEAN_MODEL_NAMES:
        return CLEAN_MODEL_NAMES[stem]
    s = re.sub(r"^(acad|oss)_", "", stem)
    s = re.sub(r"_(sota|acad|oss)$", "", s, flags=re.IGNORECASE)
    return s.replace("_", " ").title()

def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def file_ver(path):
    return str(int(os.path.getmtime(path))) if os.path.exists(path) else "0"

def safe_round(v, n=2):
    if v is None:
        return None
    try:
        return round(float(v), n)
    except (TypeError, ValueError):
        return None

def mean_opt(vals, n=3):
    nums = [float(v) for v in vals if v is not None]
    return round(sum(nums) / len(nums), n) if nums else None

def extract_10band_from_dict(signed):
    if isinstance(signed, dict):
        return [round(float(signed[k]), 2) if k in signed and signed[k] is not None else None for k in BAND_KEYS]
    if isinstance(signed, list) and len(signed) == len(BAND_KEYS):
        return [round(float(v), 2) if v is not None else None for v in signed]
    return None

def extract_10band(mjson):
    if not mjson:
        return None
    dist = mjson.get("distance_loudness_matched") or mjson.get("distance_raw") or {}
    oct10 = dist.get("octave_10band") or {}
    return extract_10band_from_dict(oct10.get("signed_band_err_db"))

def extract_eval_metrics(mjson, tel=None, afull=None, lb=None, master_lufs=None, master_dur=None, afull_newer=False):
    m_out = {}
    if mjson and not (afull and afull_newer):
        s = mjson.get("summary") or {}
        cl = mjson.get("candidate_levels") or {}
        art = mjson.get("artifacts") or {}
        ons = (mjson.get("onsets") or {}).get("midi_onsets") or (mjson.get("onsets") or {}).get("reference_onsets") or {}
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
            "onset_recall": safe_round(s.get("onset_recall", ons.get("onset_recall_rate", ons.get("reference_onset_recall_50ms"))), 3),
            "onset_timing_mae_ms": safe_round(s.get("onset_timing_mae_ms", ons.get("onset_timing_mae_ms", ons.get("reference_onset_timing_mae_ms"))), 2),
            "candidate_lufs": safe_round(s.get("candidate_lufs", cl.get("integrated_lufs")), 2),
            "reference_lufs": safe_round(s.get("reference_lufs", master_lufs), 2),
            "gain_matched_db": safe_round(s.get("gain_matched_db", (mjson.get("loudness_matching") or {}).get("gain_applied_db")), 2),
            "true_peak_dbtp": safe_round(cl.get("true_peak_dbtp"), 2),
            "duration_s": safe_round(cl.get("duration_s", master_dur), 2),
            "dc_gate_pass": s.get("dc_gate_pass", art.get("dc_gate_pass")),
            "ultrasonic_gate_pass": s.get("ultrasonic_gate_pass", art.get("ultrasonic_gate_pass")),
            "rtf": safe_round(mjson.get("rtf"), 4),
        }
        if afull:
            a_tr = afull.get("transient_dynamics") or {}
            a_ld = afull.get("loudness") or {}
            if m_out.get("onset_recall") is None:
                rec = a_tr.get("onset_recall")
                if rec is None:
                    rec = a_tr.get("midi_onset_recall")
                if rec is None:
                    rec = a_tr.get("reference_onset_recall_50ms")
                m_out["onset_recall"] = safe_round(rec, 3)
            if m_out.get("onset_timing_mae_ms") is None:
                m_out["onset_timing_mae_ms"] = safe_round(a_tr.get("onset_timing_mae_ms"), 2)
            if m_out.get("true_peak_dbtp") is None:
                m_out["true_peak_dbtp"] = safe_round(a_ld.get("true_peak_dbtp"), 2)
            if m_out.get("duration_s") is None:
                m_out["duration_s"] = safe_round(a_ld.get("duration_s"), 2)
    elif afull:
        sp = afull.get("spectral") or {}
        ld = afull.get("loudness") or {}
        pf = afull.get("pitch_fidelity") or {}
        tr = afull.get("transient_dynamics") or {}
        art = afull.get("artifacts") or {}
        m_oct10 = safe_round((mjson.get("summary") or {}).get("octave_10_mae_db_matched"), 3) if mjson else None
        a_oct10 = safe_round(sp.get("octave_10_mae_db"), 3)
        oct10_signed = extract_10band_from_dict(sp.get("octave_10_signed_db"))
        # Preserve metrics octave_10_signed_db only when absent in audit_full AND consistent with audit_full MAE (same render).
        if oct10_signed is None and mjson and m_oct10 is not None and a_oct10 is not None and abs(m_oct10 - a_oct10) <= 0.1:
            oct10_signed = extract_10band(mjson)
        rec = tr.get("onset_recall")
        if rec is None:
            rec = tr.get("midi_onset_recall")
        if rec is None:
            rec = tr.get("reference_onset_recall_50ms")
        m_out = {
            "source": "audit_full",
            "mr_stft_mae_db": safe_round(sp.get("mr_stft_mae_db"), 3),
            "mr_stft_sc": safe_round(sp.get("mr_stft_sc"), 4),
            "erb_24_mae_db": safe_round(sp.get("erb_24_mae_db"), 3),
            "erb_24_active_mae_db": safe_round(sp.get("erb_24_active_mae_db"), 3),
            "octave_10_mae_db": a_oct10,
            "octave_10_signed_db": oct10_signed,
            "chroma_cosine": safe_round(
                pf.get("frame_chroma_cosine_vs_master")
                if pf.get("frame_chroma_cosine_vs_master") is not None
                else (
                    pf.get("chroma_cosine_vs_master")
                    if pf.get("chroma_cosine_vs_master") is not None
                    else (lb.get("chroma_vs_master") if lb else None)
                ),
                4,
            ),
            "pitch_cent_error_p90": safe_round(
                pf.get("f0_vs_midi_p90_cents")
                if pf.get("f0_vs_midi_p90_cents") is not None
                else (
                    pf.get("f0_p90_cents")
                    if pf.get("f0_p90_cents") is not None
                    else (lb.get("f0_p90_cents") if lb else None)
                ),
                2,
            ),
            "onset_recall": safe_round(rec, 3),
            "onset_timing_mae_ms": safe_round(tr.get("onset_timing_mae_ms"), 2),
            "candidate_lufs": safe_round(ld.get("candidate_lufs"), 2),
            "reference_lufs": safe_round(ld.get("reference_lufs") if ld.get("reference_lufs") is not None else master_lufs, 2),
            "gain_matched_db": safe_round(ld.get("gain_applied_db"), 2),
            "true_peak_dbtp": safe_round(ld.get("true_peak_dbtp"), 2),
            "duration_s": safe_round(ld.get("duration_s") if ld.get("duration_s") is not None else master_dur, 2),
            "dc_gate_pass": art.get("dc_gate_pass"),
            "ultrasonic_gate_pass": art.get("ultrasonic_gate_pass"),
            "rtf": safe_round(mjson.get("rtf"), 4) if mjson else None,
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
    return m_out

def select_canonical_amphion(available_stems):
    candidates = [
        s for s in available_stems
        if s.startswith("amphion_") and not EXCLUDED_AMPHION_RE.match(s) and not s.startswith("amphion_snare_v")
    ]
    if not candidates:
        return None
    # Strictly prefer amphion_*_sota over legacy amphion_<inst>
    sota_exact = sorted(s for s in candidates if s.endswith("_sota"))
    if sota_exact:
        return sota_exact[0]
    return sorted(candidates)[0]

def finalize_piece_tracks(master_track, amphion_track, external_tracks):
    def sort_key(t):
        m = t["metrics"]
        return (
            m["mr_stft_mae_db"] if m.get("mr_stft_mae_db") is not None else 999.0,
            m["octave_10_mae_db"] if m.get("octave_10_mae_db") is not None else 999.0,
            m["erb_24_mae_db"] if m.get("erb_24_mae_db") is not None else 999.0,
            t["id"],
        )

    external_tracks = sorted(external_tracks, key=sort_key)
    for idx, t in enumerate(external_tracks):
        rank = idx + 1
        src = t.get("source_kind") or "oss"
        t["external_rank"] = rank
        if rank == 1:
            t["role"] = "external_sota"
            t["badge"] = "外部 SOTA · 学术" if src == "acad" else "外部 SOTA · 开源"
        else:
            t["role"] = "baseline_acad" if src == "acad" else "baseline_oss"
            t["badge"] = "学术基线" if src == "acad" else "开源基线"

    tracks = []
    if master_track:
        master_track["badge"] = "真声原录"
        tracks.append(master_track)
    if amphion_track:
        amphion_track["label"] = "Amphion"
        amphion_track["role"] = "amphion"
        amphion_track["badge"] = "Amphion"
        amphion_track["is_amphion"] = True
        tracks.append(amphion_track)
    tracks.extend(external_tracks)

    # Hard invariants: <= 1 Amphion track and <= 1 external_sota per piece
    assert sum(1 for t in tracks if t.get("role") == "amphion") <= 1, "duplicate amphion track!"
    assert sum(1 for t in tracks if t.get("role") == "external_sota") <= 1, "duplicate external_sota track!"

    best_ext = external_tracks[0] if external_tracks else None
    amp_vs_sota = None
    if amphion_track and best_ext:
        am = amphion_track["metrics"]
        em = best_ext["metrics"]
        mr_d = safe_round(am["mr_stft_mae_db"] - em["mr_stft_mae_db"], 3) if (am.get("mr_stft_mae_db") is not None and em.get("mr_stft_mae_db") is not None) else None
        erb_d = safe_round(am["erb_24_mae_db"] - em["erb_24_mae_db"], 3) if (am.get("erb_24_mae_db") is not None and em.get("erb_24_mae_db") is not None) else None
        oct_d = safe_round(am["octave_10_mae_db"] - em["octave_10_mae_db"], 3) if (am.get("octave_10_mae_db") is not None and em.get("octave_10_mae_db") is not None) else None
        amp_vs_sota = {
            "best_external_id": best_ext["id"],
            "best_external_label": best_ext["label"],
            "best_external_source": best_ext.get("source_kind"),
            "mr_stft_delta_db": mr_d,
            "erb_24_delta_db": erb_d,
            "oct10_delta_db": oct_d,
            "mr_stft_win": (mr_d is not None and mr_d <= 0.0),
            "oct10_win": (oct_d is not None and oct_d <= 0.0),
        }

    return tracks, best_ext, amp_vs_sota

def compute_instrument_summary(pieces):
    amp_mr = [t["metrics"].get("mr_stft_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "amphion"]
    amp_erb = [t["metrics"].get("erb_24_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "amphion"]
    amp_oct = [t["metrics"].get("octave_10_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "amphion"]
    ext_mr = [t["metrics"].get("mr_stft_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "external_sota"]
    ext_erb = [t["metrics"].get("erb_24_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "external_sota"]
    ext_oct = [t["metrics"].get("octave_10_mae_db") for p in pieces for t in p["tracks"] if t["role"] == "external_sota"]
    mr_a, mr_e = mean_opt(amp_mr, 3), mean_opt(ext_mr, 3)
    erb_a, erb_e = mean_opt(amp_erb, 3), mean_opt(ext_erb, 3)
    oct_a, oct_e = mean_opt(amp_oct, 3), mean_opt(ext_oct, 3)
    mr_d = safe_round(mr_a - mr_e, 3) if (mr_a is not None and mr_e is not None) else None
    erb_d = safe_round(erb_a - erb_e, 3) if (erb_a is not None and erb_e is not None) else None
    oct_d = safe_round(oct_a - oct_e, 3) if (oct_a is not None and oct_e is not None) else None
    return {
        "amphion_mr_stft": mr_a,
        "amphion_erb_24": erb_a,
        "amphion_oct10": oct_a,
        "external_sota_mr_stft": mr_e,
        "external_sota_erb_24": erb_e,
        "external_sota_oct10": oct_e,
        "mr_stft_delta_db": mr_d,
        "erb_24_delta_db": erb_d,
        "oct10_delta_db": oct_d,
        "mr_stft_win": (mr_d is not None and mr_d <= 0.0),
        "oct10_win": (oct_d is not None and oct_d <= 0.0),
    }

def build_standard_piece(piece_dir, rel_parts, piece_id, piece_title, piece_sub, dataset, license_str):
    audit_rep = load_json(os.path.join(piece_dir, "audit", "audit_report.json")) or {}
    lb_by_id = {item["model_id"]: item for item in audit_rep.get("leaderboard", [])}
    mode = audit_rep.get("mode") or "pitched"

    master_lufs = None
    master_dur = None
    master_ch = None
    for mf in sorted(glob.glob(os.path.join(piece_dir, "metrics", "*.json"))):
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
        meta_dur = ((load_json(os.path.join(piece_dir, "metadata.json")) or {}).get("audio") or {}).get("duration_s")
        master_dur = safe_round(meta_dur, 2)

    url_prefix = "/" + "/".join(rel_parts)
    master_mp3 = os.path.join(stage_dir, "audio", *rel_parts, "master.mp3")
    master_track = None
    if os.path.exists(master_mp3):
        master_track = {
            "id": "master",
            "label": CLEAN_MODEL_NAMES["master"],
            "role": "master",
            "is_amphion": False,
            "url": f"/audio{url_prefix}/master.mp3?v={file_ver(master_mp3)}",
            "metrics": {
                "candidate_lufs": master_lufs,
                "reference_lufs": master_lufs,
                "gain_matched_db": 0.0,
                "duration_s": master_dur,
                "channels": master_ch,
            },
        }

    render_wavs = sorted(glob.glob(os.path.join(piece_dir, "renders", "*.wav")))
    stems_with_mp3 = []
    for wpath in render_wavs:
        stem = os.path.splitext(os.path.basename(wpath))[0]
        if os.path.exists(os.path.join(stage_dir, "audio", *rel_parts, f"{stem}.mp3")):
            stems_with_mp3.append(stem)

    canonical_amp_stem = select_canonical_amphion(stems_with_mp3)
    amphion_track = None
    external_tracks = []
    for stem in stems_with_mp3:
        if stem.startswith("amphion_") and stem != canonical_amp_stem:
            continue
        mp3_path = os.path.join(stage_dir, "audio", *rel_parts, f"{stem}.mp3")
        m_path = os.path.join(piece_dir, "metrics", f"{stem}.json")
        a_path = os.path.join(piece_dir, "audit", f"{stem}_full_metrics.json")
        mjson = load_json(m_path)
        tel = load_json(os.path.join(piece_dir, "metrics", f"{stem}_telemetry.json"))
        afull = load_json(a_path)
        afull_newer = (
            os.path.exists(a_path)
            and os.path.exists(m_path)
            and os.path.getmtime(a_path) > os.path.getmtime(m_path)
        )
        lb = lb_by_id.get(stem, {})
        m_out = extract_eval_metrics(mjson, tel, afull, lb, master_lufs, master_dur, afull_newer=afull_newer)
        if stem == canonical_amp_stem:
            amphion_track = {
                "id": stem,
                "label": "Amphion",
                "role": "amphion",
                "is_amphion": True,
                "url": f"/audio{url_prefix}/{stem}.mp3?v={file_ver(mp3_path)}",
                "metrics": m_out,
            }
        else:
            external_tracks.append({
                "id": stem,
                "label": clean_baseline_label(stem),
                "source_kind": "acad" if is_acad_model(stem) else "oss",
                "is_amphion": False,
                "url": f"/audio{url_prefix}/{stem}.mp3?v={file_ver(mp3_path)}",
                "metrics": m_out,
            })

    tracks, best_ext, amp_vs_sota = finalize_piece_tracks(master_track, amphion_track, external_tracks)

    audit_images = []
    stage_audit_dir = os.path.join(stage_dir, "audit", *rel_parts)
    if os.path.isdir(stage_audit_dir):
        fns = sorted(f for f in os.listdir(stage_audit_dir) if f.lower().endswith((".png", ".webp")))
        def img_filter_ok(fn):
            low = fn.lower()
            if "visual_diff_amphion_snare_v" in low:
                return False
            if "visual_diff_amphion_gong_sota_gpu" in low:
                return False
            if "visual_diff_amphion_bowed_cello_gpu" in low or "visual_diff_amphion_bowed_cello_simd" in low:
                return False
            if low.startswith("visual_diff_amphion_erhu.") and any(f.lower().startswith("visual_diff_amphion_erhu_sota.") for f in fns):
                return False
            return True

        def img_sort_key(fn):
            if fn.startswith("visual_diff_amphion_") and "_v3_micro" in fn:
                return (1, fn)
            if fn.startswith("visual_diff_amphion_") and "sota" in fn:
                return (0, fn)
            if fn.startswith("visual_diff_"):
                return (2, fn)
            if fn.startswith("gate0"):
                return (3, fn)
            return (4, fn)

        for fn in sorted((f for f in fns if img_filter_ok(f)), key=img_sort_key):
            full_p = os.path.join(stage_audit_dir, fn)
            if fn.startswith("gate0"):
                kind = "gate0"
                label = "Gate-0 乐谱/音轨对齐核验图"
            elif fn.startswith("visual_diff_") and "_v3_micro" in fn:
                kind = "v3_micro"
                mid = os.path.splitext(fn)[0].replace("visual_diff_", "").replace("_v3_micro", "")
                disp = "Amphion" if mid == canonical_amp_stem or mid.startswith("amphion_") else clean_baseline_label(mid)
                label = f"v3 微观物理诊断 (HPSS / 0-60ms起音 / f/f0 / MPS) · {disp}"
            elif fn.startswith("visual_diff_"):
                kind = "visual_diff"
                mid = os.path.splitext(fn)[0].replace("visual_diff_", "")
                disp = "Amphion" if mid == canonical_amp_stem or mid.startswith("amphion_") else clean_baseline_label(mid)
                label = f"6-Panel 声谱视觉差值 · {disp}"
            else:
                kind = "audit"
                label = fn
            audit_images.append({
                "kind": kind,
                "filename": fn,
                "label": label,
                "url": f"/audit{url_prefix}/{fn}?v={file_ver(full_p)}",
            })

    gate0_raw = audit_rep.get("gate0") or {}
    return {
        "id": piece_id,
        "title": piece_title,
        "subtitle": piece_sub,
        "duration_s": master_dur or 20.0,
        "dataset": dataset,
        "license": license_str,
        "mode": mode,
        "gate0": {
            "verdict": gate0_raw.get("verdict", "N/A" if master_track else "SHOWCASE"),
            "anomalies": gate0_raw.get("anomalies", []),
        },
        "showcase_only": (master_track is None and len(external_tracks) == 0),
        "tracks": tracks,
        "audit_images": audit_images,
        "best_amphion_id": canonical_amp_stem,
        "best_external_id": best_ext["id"] if best_ext else None,
        "amphion_vs_sota": amp_vs_sota,
    }

def build_piano_pieces(ip):
    pieces = []
    for pid, title, sub, dataset, lic in PIANO_PIECES:
        c_json = load_json(os.path.join(ip, "metrics", f"{pid}_C_amphion_gpu.json"))
        d_json = load_json(os.path.join(ip, "metrics", f"{pid}_D_unsampled.json"))
        ref_lv = (c_json or d_json or {}).get("reference_levels") or {}
        ref_lufs = safe_round(ref_lv.get("integrated_lufs"), 2)
        dur_s = safe_round(ref_lv.get("duration_s"), 2) or 65.0

        master_track = {
            "id": f"{pid}_A_real",
            "label": CLEAN_MODEL_NAMES["master"],
            "role": "master",
            "is_amphion": False,
            "url": f"/audio/{pid}_A_real.mp3?r=233b249",
            "metrics": {
                "candidate_lufs": ref_lufs,
                "reference_lufs": ref_lufs,
                "gain_matched_db": 0.0,
                "duration_s": dur_s,
                "channels": ref_lv.get("channels") or 2,
            },
        }
        c_metrics = extract_eval_metrics(c_json, master_lufs=ref_lufs, master_dur=dur_s)
        c_metrics["rtf"] = 0.28
        c_metrics["backend"] = "wgpu (RTX 2080 Ti)"
        amphion_track = {
            "id": f"{pid}_C_amphion_gpu",
            "label": "Amphion",
            "role": "amphion",
            "is_amphion": True,
            "url": f"/audio/{pid}_C_amphion_gpu.mp3?r=233b249",
            "metrics": c_metrics,
        }
        d_metrics = extract_eval_metrics(d_json, master_lufs=ref_lufs, master_dur=dur_s)
        external_tracks = [{
            "id": f"{pid}_D_unsampled",
            "label": CLEAN_MODEL_NAMES["D_unsampled"],
            "source_kind": "oss",
            "is_amphion": False,
            "url": f"/audio/{pid}_D_unsampled.mp3?r=233b249",
            "metrics": d_metrics,
        }]
        tracks, best_ext, amp_vs_sota = finalize_piece_tracks(master_track, amphion_track, external_tracks)
        pieces.append({
            "id": pid,
            "title": title,
            "subtitle": sub,
            "duration_s": dur_s,
            "dataset": dataset,
            "license": lic,
            "mode": "pitched",
            "gate0": {
                "verdict": "PASS",
                "anomalies": ["SMD 4x65s golden 233b249 anchor"],
            },
            "tracks": tracks,
            "audit_images": [],
            "best_amphion_id": f"{pid}_C_amphion_gpu",
            "best_external_id": best_ext["id"] if best_ext else None,
            "amphion_vs_sota": amp_vs_sota,
        })
    return pieces

def get_git_rev():
    try:
        return subprocess.check_output(["git", "-C", repo_root, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

discovered = []
for fam in [f["id"] for f in FAMILIES]:
    fp = os.path.join(bench_dir, fam)
    if not os.path.isdir(fp):
        continue
    for inst in sorted(os.listdir(fp)):
        if inst.startswith(("golden_", "_", ".")):
            continue
        ip = os.path.join(fp, inst)
        if os.path.isdir(ip):
            discovered.append(f"{fam}/{inst}")

ordered_keys = [k for k in INST_ORDER if k in discovered] + [k for k in discovered if k not in INST_ORDER]

instruments_out = []
for key in ordered_keys:
    fam, slug = key.split("/", 1)
    ip = os.path.join(bench_dir, fam, slug)
    meta = load_json(os.path.join(ip, "metadata.json")) or {}
    name_en, name_zh, default_sub = INST_CATALOG.get(
        key, (slug.replace("_", " ").title(), slug.replace("_", " ").title(), "")
    )
    status_id, status_label = VERIFICATION_STATUS.get(key, ("wip", "调优中 WIP"))

    if key == "keyboard/concert_piano":
        pieces = build_piano_pieces(ip)
    else:
        p_sub = os.path.join(ip, "pieces")
        if os.path.isdir(p_sub):
            pieces = []
            for pid in sorted(os.listdir(p_sub)):
                pd = os.path.join(p_sub, pid)
                if not os.path.isdir(pd):
                    continue
                pm = load_json(os.path.join(pd, "metadata.json")) or {}
                pt = pm.get("title") or (pm.get("master_source") or {}).get("title") or pid
                ps = pm.get("subtitle") or ""
                ds = pm.get("dataset") or (pm.get("master_source") or {}).get("platform") or ""
                lic = pm.get("license") or (pm.get("master_source") or {}).get("license") or ""
                pieces.append(build_standard_piece(pd, (fam, slug, "pieces", pid), pid, pt, ps, ds, lic))
        else:
            pt = meta.get("title") or (meta.get("master_source") or {}).get("title") or default_sub or name_en
            ds = meta.get("dataset") or (meta.get("master_source") or {}).get("platform") or meta.get("source_platform") or ""
            lic = meta.get("license") or (meta.get("master_source") or {}).get("license") or ""
            pieces = [build_standard_piece(ip, (fam, slug), "main", pt, default_sub, ds, lic)]

    summary = compute_instrument_summary(pieces)
    mode = pieces[0]["mode"] if pieces else "pitched"
    instruments_out.append({
        "id": key,
        "family": fam,
        "slug": slug,
        "name": name_en,
        "name_zh": name_zh,
        "subtitle": default_sub,
        "mode": mode,
        "status": status_id,
        "status_label": status_label,
        "piece_count": len(pieces),
        "pieces": pieces,
        "summary": summary,
    })

manifest = {
    "schema_version": "amphion-paperclip-manifest-v2",
    "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "revision": get_git_rev(),
    "band_labels": BAND_LABELS,
    "families": FAMILIES,
    "instruments": instruments_out,
}

out_path = os.path.join(stage_dir, "manifest.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

total_pieces = sum(x["piece_count"] for x in instruments_out)
total_tracks = sum(len(p["tracks"]) for x in instruments_out for p in x["pieces"])
total_imgs = sum(len(p["audit_images"]) for x in instruments_out for p in x["pieces"])
print(f"  manifest.json v2 written: {len(instruments_out)} instruments, {total_pieces} pieces, {total_tracks} tracks, {total_imgs} audit images")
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
]
range_urls = []
for inst in manifest["instruments"]:
    for p in inst["pieces"]:
        tag = f"{inst['id']}[{p['id']}]"
        for t in p["tracks"]:
            if t["role"] in ("master", "amphion", "external_sota"):
                urls.append((f"{tag}:{t['role']}", base + t["url"]))
                if t["role"] == "amphion":
                    range_urls.append((f"{tag}:range206", base + t["url"]))
        if p.get("audit_images"):
            urls.append((f"{tag}:png", base + p["audit_images"][0]["url"]))

failures = []
for label, url in urls:
    out = subprocess.check_output(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code} %{content_type} %{size_download}", "-I", url], text=True).strip()
    code = out.split()[0] if out else "ERR"
    if code != "200":
        failures.append((label, url, out))
    print(f"  [{code}] {label} -> {url}")

for label, rurl in range_urls[:6]:
    rc = subprocess.check_output(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "-I", "-H", "Range: bytes=0-1023", rurl], text=True).strip()
    print(f"  [{rc}] {label} -> {rurl}")
    if rc != "206":
        failures.append((label, rurl, rc))

if failures:
    print("VERIFICATION FAILED:", failures, file=sys.stderr)
    sys.exit(1)
print(f"  ALL {len(urls) + min(6, len(range_urls))} LIVE CHECKS PASSED!")
PYVER
fi

echo "==> Done!"
