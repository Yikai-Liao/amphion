# Benchmark Curation & SOTA Baseline Reproduction: Keyboard, Membranophones, and Idiophones

**Curator Role:** `sota-perc-keys` (Amphion Benchmark Curator & SOTA Baseline Reproducer)  
**Workspace Revision Audited:** `45b3852` (clean `233b249` baseline on `main`)  
**Canonical Evaluator:** [`benchmarks/eval_acoustics.py`](file:///home/lyk/code/amphion/benchmarks/eval_acoustics.py) (shared across all 5 Hornbostel–Sachs / Keyboard families) + [`scripts/eval_piano_acoustics.py`](file:///home/lyk/code/amphion/scripts/eval_piano_acoustics.py) (10-band Welch piano protocol)  
**Integrity Standard:** Zero sandbagging / zero faking of SOTA baselines (#9), verified real open-license acoustic master recordings (zero fabricated audio), and mandatory direct audio listening via `read_file` (`AudioOptions`) under Gate G10 (#37).

---

## 1. Executive Summary & Unified Cross-Family Benchmark Table

This report curates real, open-license acoustic master benchmarks and reproduces **canonical, non-sandbagged Open-Source Engineering SOTA and Academic SOTA baselines** across **5 representative instruments** spanning Keyboard, Membranophones, and Idiophones:

1. **Keyboard — Concert Grand Piano** (audit of completed `233b249` SOTA baseline on 4 × 65 s SMD Yamaha Disklavier recordings + SalamanderGrandPiano v3 held-out grid, bridged onto the unified `eval_acoustics.py` schema).
2. **Membranophone — Concert Snare Drum** (live CC0 Majestic symphonic snare drum solo etude, 19.15 s, 73 strokes, 18.6 dB dynamic range).
3. **Membranophone — Orchestral Timpani** (live CC BY-SA 4.0 Adams Universal 4-kettle F-major triad F2–A2–C3–F3, 10.00 s, displaying exact `1 : 1.505 : 1.99 : 2.46` baffled air-loaded kettle partials).
4. **Idiophone — Bronze Gong (28-inch Orchestral Tam-Tam)** (University of Iowa MIS anechoic 24-bit gain-locked `mf` + `ff` two-strike sequence, 20.00 s, exhibiting `+20.21 dB` nonlinear high-frequency spectral bloom).
5. **Idiophone — Concert Marimba** (University of Iowa MIS 2012 anechoic 24-bit / 96 kHz rosewood concert marimba chromatic sequence C4–F4, 22.50 s, exact `1 : 4.000` arch-undercut overtone tuning).

### Master Quantitative & Perceptual Comparison Table

> **Metric Interpretation Note:** All metrics below are loudness-matched (`distance_loudness_matched`) from `benchmarks/eval_acoustics.py` unless noted. On anechoic narrow-bandwidth pitched percussion (`Timpani`, `Marimba`), real microphones carry an analog self-noise floor around `-55` to `-65 dBFS` in silent upper octaves (`4–16 kHz`), whereas pure digital physical models sit at the `-120 dBFS` mathematical floor, inflating broadband 10-band / 24-band ERB MAE by ~15–25 dB. Accordingly, both **full-band** and **in-band** octave MAE are reported alongside **Gate G10 direct ear ranking**.

| Family / Instrument | Model / Baseline | Type | CPU RTF (or GPU Lat.) | MR-STFT MAE (dB) ↓ | Spectral Conv. ↓ | ERB-24 Active MAE (dB) ↓ | Oct-10 MAE (dB) ↓ | In-Band Oct MAE (dB) ↓ | Onset Recall / MAE (ms) | Vel. Spearman ρ ↑ | Pitch Med / P90 (cents) ↓ | Bloom Ratio (Cand / Ref) | HF Bloom (dB, Cand / Ref) | DC / US Gates | **Ear Rank (Gate G10)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Keyboard: Concert Piano** *(4×65s SMD)* | **Amphion ConcertPiano (`233b249`)** | Amphion GPU SOTA | 1.97 ms/128f (RTX 2080 Ti) | 4.84 | 0.804 | 8.14 | **4.20*** *(4.68 avg)* | **4.20*** | n/a *(poly)* | n/a | Chroma **0.715** | n/a | n/a | PASS / PASS | **#1 (Best Synth)** |
| | Unsampled Piano v0.2.1 | OSS Eng. SOTA | <0.30 CPU | **4.49** | **0.760** | **7.21** | 5.64* *(5.69 avg)* | 5.64* | n/a *(poly)* | n/a | Chroma **0.727** | n/a | n/a | PASS / PASS | **#2** |
| | Amphion Piano v6 CPU | Legacy CPU | CPU MT | 4.97 | 0.844 | 8.60 | 4.15* *(4.52 avg)* | 4.15* | n/a *(poly)* | n/a | Chroma 0.721 | n/a | n/a | PASS / PASS | — |
| **Membranophone: Snare Drum** *(19.15s, 73 hits)* | **STK `Mesh2D` + Snare Bed** | OSS Eng. SOTA | **0.0027** | **17.09** | 0.906 | **13.04** | **1.65** | **1.65** | **1.000** / 2.8 | 0.960 | n/a *(unpitched)* | 0.60 / 0.41 | -5.29 / -4.60 | PASS / FAIL (-19 dB) | **#1 (Best Synth)** |
| | **Bilbao & Torin (2015) 2D FDTD** | Academic SOTA | 0.3082 | 17.58 | 0.979 | 20.20 | 9.89 | 9.89 | **1.000** / 1.4 | **0.984** | n/a *(unpitched)* | 0.67 / 0.41 | -2.86 / -4.60 | **PASS / PASS** | **#2** |
| | Amphion `snare_membrane` (`45b3852`) | Amphion Legacy | 0.1001 | 19.21 | **0.804** | 24.62 | 3.33 | 3.33 | **1.000** / **1.2** | 0.979 | n/a *(unpitched)* | 1.89 / 0.41 | +2.82 / -4.60 | PASS / FAIL (-17 dB) | **#3 (Weakest)** |
| **Membranophone: Timpani** *(10.00s, 4 kettles)* | **Rhaouti–Bilbao 4-Kettle Cavity** | Academic SOTA | 0.2071 | 8.13 | **1.147** | 35.34 | 38.53 | 25.45 *(60–1k)* | **1.000** / **5.6** | 0.200† | **1.2 / 5.0 c** | **1.09** / 1.08 | +4.42 / -5.79 | **PASS / PASS** | **#1 (Far Best)** |
| | **STK `Mesh2D` 4-Kettle** | OSS Eng. SOTA | **0.0041** | **7.85** | 1.246 | **28.78** | **27.75** | **19.59** *(60–1k)* | **1.000** / 41.6 | **0.800** | 4.7 / 25.9 c | 0.99 / 1.08 | -5.19 / -5.79 | **PASS / PASS** | **#2** |
| **Idiophone: Bronze Gong** *(20.00s, mf+ff)* | **Olivier Doaré `ModalDish` (256m)** | OSS Eng. SOTA | **0.0329** | 4.31 | 0.824 | 23.98 | 39.81 | 39.81 | **1.000** / 33.0 | **1.000** | n/a *(inharm.)* | 0.99 / 1.88 | -5.70 / +20.21 | **PASS / PASS** | **#1 (Best Overall)** |
| | **Ducceschi `VKPlate` SAV FvK** | Academic SOTA | 0.3578 | 10.92 | 1.050 | 33.13 | **10.77** | **10.77** | **1.000** / **5.0** | **1.000** | n/a *(inharm.)* | **6.93** / 1.88 | **+11.35** / +20.21 | **PASS / PASS** | **#2 (True FvK Bloom)** |
| | Amphion `bronze_gong` (`45b3852`) | Amphion Legacy | 0.1665 | **3.88** | **0.696** | **19.28** | 39.55 | 39.55 | **1.000** / 31.0 | **1.000** | n/a *(inharm.)* | 1.05 / 1.88 | -1.07 / +20.21 | **PASS / PASS** | **#3 (Harsh/Synthetic)** |
| **Idiophone: Marimba** *(22.50s, C4–F4)* | **Chaigne & Doutaut Bar FDTD+Tube** | Academic SOTA | 0.2812 | **10.70** | 0.942 | 29.52 | 24.91 | 23.89 *(250–4k)* | **1.000** / **3.1** | 0.414 | **0.5 / 7.2 c** | **1.02** / 1.00 | +38.91 / -10.82 | **PASS / PASS** | **#1 (Closest to Master)** |
| | **STK `ModalBar` (Preset 0)** | OSS Eng. SOTA | **0.0077** | 10.80 | **0.755** | **28.85** | **24.09** | **19.89** *(250–4k)* | **1.000** / 4.8 | **0.621** | **0.2 / 0.5 c** | 0.65 / 1.00 | -6.42 / -10.82 | **PASS / PASS** | **#2** |

*\* Concert Piano Oct-10 MAE reports the exact `scripts/eval_piano_acoustics.py` 4-piece mean-band Welch MAE (`4.20 dB` vs `5.64 dB` Unsampled Piano vs `4.15 dB` v6), alongside the per-piece average (`4.68` vs `5.69` vs `4.52 dB`).*  
*† Timpani has only 4 narrow-velocity strikes (`vel = 88..112`) across 4 distinct pitches/drum sizes whose dipole radiation efficiency varies with $k R$, making 4-point velocity Spearman rank noisy.*

### Key Gate G10 Lesson (Why Direct Audio Listening Is Mandatory)
Look at **Bronze Gong** and **Timpani** in the table above:
- On **Bronze Gong**, legacy `amphion_bronze_gong` achieves the *lowest* MR-STFT (`3.88 dB`) and ERB-24 (`19.28 dB`), **yet by ear it is unambiguously the worst of the three** — producing a harsh, buzz-saw `tanh^3` clipping burst immediately at attack (`6.8s`) followed by a sparse, electronic 64-mode drone, whereas `ModalDish` (`4.31 dB` MR-STFT) produces a deep, majestic 256-mode shimmering tam-tam wash, and `VKPlate` SAV FvK (`10.77 dB` Oct-10 MAE) is the only baseline generating authentic first-principles cubic von Kármán high-frequency spectral bloom (`+11.35 dB`)!
- On **Timpani**, `STK Mesh2D` has lower ERB-24 (`28.78 dB` vs `35.34 dB`), **yet by ear `Rhaouti–Bilbao` is dramatically closer to a real orchestral kettle drum** (`1.2 c` median / `5.0 c` p90 tuning, exact `1 : 1.50 : 1.99 : 2.46` baffled air-loaded partials, warm felt mallet thump, natural cross-kettle ring).

---

## 2. Unified Benchmark Directory & Schema

Every curated instrument under `benchmarks/` follows one standardized layout so Wave-2 synthesis authors and automated CI/Oracle gates share a single reproducible contract:

```text
benchmarks/
├── eval_acoustics.py                        # Canonical shared evaluator (verifier)
├── keyboard/
│   ├── concert_piano/
│   │   ├── metadata.json                    # Verified SMD + Salamander provenance & 233b249 invariants
│   │   ├── metrics_verified_smd.json        # 4-piece 10-band Welch + eval_acoustics.py + C3 envelope
│   │   └── metrics/{01..04}_{C_amphion_gpu,D_unsampled,B_amphion_v6}.json
│   └── golden_233b249/                      # Local RTX 2080 Ti regression anchor (verifier)
├── membranophones/
│   ├── snare_drum/
│   │   ├── master.wav                       # 48 kHz 16-bit PCM real acoustic master (19.15 s)
│   │   ├── score.mid                        # Time-aligned MIDI (73 strokes, verified <2 ms)
│   │   ├── events.txt                       # Microsecond-exact parsed score for C++ runners
│   │   ├── metadata.json                    # Source URL, license, SHA-256, audio/score audit
│   │   ├── summary.json                     # Unified summary schema across all baselines
│   │   ├── baselines/{oss_stk_mesh2d_snare.cpp, acad_bilbao_torin_snare_fdtd.cpp}
│   │   ├── renders/{oss_stk_mesh2d_snare, acad_bilbao_torin_snare_fdtd, amphion_snare_membrane}.wav
│   │   └── metrics/{oss_stk_mesh2d_snare, acad_bilbao_torin_snare_fdtd, amphion_snare_membrane}.json
│   └── timpani/                             # Identical schema (10.00 s, 4 kettles F2-A2-C3-F3)
└── idiophones/
    ├── bronze_gong/                         # Identical schema (20.00 s, gain-locked mf + ff)
    └── marimba/                             # Identical schema (22.50 s, C4-F4 chromatic)
```

---

## 3. Keyboard Audit: Concert Grand Piano (`benchmarks/keyboard/concert_piano/`)

### 3.1 Provenance, Clean-Room Contract & Hardware Verification (`233b249`)
- **Codebase Audited:** [`crates/amphion-piano/`](file:///home/lyk/code/amphion/crates/amphion-piano/src/main.rs), [`canonical_discrete_spec.json`](file:///home/lyk/code/amphion/crates/amphion-piano/canonical_discrete_spec.json), [`piano_spec_yamaha_c5.json`](file:///home/lyk/code/amphion/crates/amphion-piano/piano_spec_yamaha_c5.json), [`scripts/eval_piano_acoustics.py`](file:///home/lyk/code/amphion/scripts/eval_piano_acoustics.py), [`web/ab-listening/index.html`](file:///home/lyk/code/amphion/web/ab-listening/index.html), and live `-18.0 LUFS` audio streams at `https://paperclip.lyk-ai.com/audio/{01..04}_{A_real,B_amphion_v6,C_amphion_gpu,D_unsampled}.mp3?r=233b249`.
- **Master Corpus & Licenses:**
  - **Saarland Music Data (SMD)** MIDI-Audio Piano Music (Yamaha Disklavier concert grand real recordings, 4 × 65.0 s excerpts; CC BY-NC-SA 3.0 Germany, Saarland University / MPI Informatik):
    1. `01_chopin_op10_no4_torrent` *(held-out)* — Chopin Étude Op. 10 No. 4 (rapid high-register passagework)
    2. `02_chopin_op10_no3_tristesse` *(calibration anchor)* — Chopin Étude Op. 10 No. 3 (cantabile legato & harmony)
    3. `03_ravel_jeux_deau` *(held-out)* — Ravel *Jeux d'eau* (impressionist pedal overtone wash)
    4. `04_rachmaninoff_op39_no1` *(held-out)* — Rachmaninoff Étude-Tableau Op. 39 No. 1 (heavy fortissimo bass chords)
  - **SalamanderGrandPiano v3** (Yamaha C5, 14-note 9-train / 5-held-out velocity grid; CC BY 3.0, Alexander Holm).
- **Verified `poteto-contract-v2` Invariants** (SHA-256 `3d9174a69c23234e311d6b7a51b4aab6ab155168c9cb8815d07778f94c93592c`):
  - Full 88-key 2-DOF $C^2$ wool-crown hammer + trichord unisons + SAV nonlinear string tension + longitudinal precursors + 560 M-orthonormal Reissner–Mindlin core modes + 3,536 CubeCL `0.11.4` (`wgpu<wgsl>`) upper orthotropic ribbed-spruce modes (**4,096 total modes**) + 64-channel unitary FWHT FDN.
  - `#![forbid(unsafe_code)]`, **0** hand-written `.cu`/`.wgsl` shader files, `post_eq_bypass = true`, `exported_nuisance_c = [0.0; 12]` (L2 norm `0.0`), unseen 5-note held-out loss **`12.4737`** (`decay MAE = 4.41 dB`).
  - **Live RTX 2080 Ti Verification** ([`benchmarks/keyboard/golden_233b249/gpu_verify_report.json`](file:///home/lyk/code/amphion/benchmarks/keyboard/golden_233b249/gpu_verify_report.json)):
    - CPU `f64` vs GPU `f32` parity: **`-128.84 dB`** relative RMS (`0.000038 dB` early / `0.000145 dB` sustain 16-band MAE, max band drift `0.00181 dB` $\ll 0.05\text{ dB}$ gate).
    - 12,800-frame lossless relative energy drift (`f32`): **`2.35e-5`**; dissipative max positive energy step: **`0.0`**.
    - Steady-state 128-frame (2.667 ms budget) synchronous `read_one()` latency on RTX 2080 Ti: single piano (4,096 modes) `mean = 1.97 ms, p50 = 1.87 ms` (`p99 = 3.51 ms` under contention — motivating Wave-2A double-buffered async staging!); 14-instance full polyphony (57,344 modes) `mean = 2.09 ms, p50 = 1.85 ms`.

### 3.2 Independently Re-Verified SMD Quantitative Results (10-Band Welch + Unified `eval_acoustics.py`)

Directly recomputed from all 16 live `-18.0 LUFS` 65-second SMD audio tracks (reproducing `web/ab-listening/index.html` to `0.00 dB` precision) and evaluated with `benchmarks/eval_acoustics.py` ([`metrics_verified_smd.json`](file:///home/lyk/code/amphion/benchmarks/keyboard/concert_piano/metrics_verified_smd.json)):

| Piece (65 s @ -18.0 LUFS) | Split | Amphion v7 GPU (`233b249`) Oct-10 / MR-STFT / ERB-24act / Chroma | Unsampled Piano v0.2.1 (OSS) Oct-10 / MR-STFT / ERB-24act / Chroma | Amphion v6 CPU Oct-10 / MR-STFT / ERB-24act / Chroma |
|---|---|---|---|---|
| `01_chopin_op10_no4_torrent` | Held-out | **4.94** / 4.74 / 7.43 dB / 0.704 | 6.21 / **4.33** / **7.09** dB / **0.765** | **3.85** / 4.66 / 7.36 dB / 0.705 |
| `02_chopin_op10_no3_tristesse` | Calib anchor | **4.87** / 5.67 / 10.85 dB / 0.657 | 5.53 / **5.23** / **8.03** dB / **0.714** | 5.33 / 5.82 / 11.22 dB / 0.691 |
| `03_ravel_jeux_deau` | Held-out | **4.61** / 4.28 / 7.23 dB / **0.796** | 4.93 / **4.01** / **6.94** dB / 0.722 | 4.96 / 4.73 / 8.56 dB / 0.777 |
| `04_rachmaninoff_op39_no1` | Held-out | **4.31** / 4.68 / 7.04 dB / 0.703 | 6.10 / **4.40** / **6.79** dB / **0.705** | **3.93** / 4.66 / 7.25 dB / 0.708 |
| **4-Piece Mean-Band Welch MAE** | **Overall** | **4.20 dB** *(3-held-out: 4.42 dB)* | **5.64 dB** *(3-held-out: 5.68 dB)* | **4.15 dB** *(3-held-out: 4.08 dB)* |
| **4-Piece `eval_acoustics.py` Mean** | **Overall** | 4.84 dB MR-STFT / 8.14 dB ERB-24 / 0.715 | **4.49 dB** MR-STFT / **7.21 dB** ERB-24 / **0.727** | 4.97 dB MR-STFT / 8.60 dB ERB-24 / 0.721 |

- **10-Band Signed Spectral Balance (4-piece mean, 60 Hz → 13 kHz):**
  - Amphion v7 GPU: `[+3.16, +7.37, +1.48, -0.51, -4.64, -1.95, -0.48, +1.19, -7.69, -13.48] dB`
  - Unsampled Piano v0.2.1: `[-4.95, +1.74, +2.19, -2.93, -4.31, -4.38, -3.38, -9.06, -11.28, -12.19] dB`
- **C3 Equal-Loudness 15 ms Decay Envelope (0 → 900 ms):** Real Yamaha `-12.52 → -9.22 (40ms bloom) → -26.06 dB` (`-16.84 dB` drop); Amphion v7 GPU `-10.15 → -7.84 (10ms) → -23.46 dB` (tracks natural concert decay within `2.6 dB` at 900 ms); Unsampled Piano `-12.32 → -10.61 → -18.23 dB` (`+7.8 dB` overly slow sustain tail).
- **Honest Trade-Off Diagnosed:** Amphion v7 GPU beats Unsampled Piano cleanly on long-term tonal balance (`4.20` vs `5.64 dB`, especially in bass `60–120 Hz` and presence `2.5–6 kHz`) and decay curvature, while Unsampled Piano edges Amphion by `0.35 dB` MR-STFT / `0.93 dB` active ERB-24 primarily due to Amphion's `+7.37 dB` upper-bass excess (`120–250 Hz`) and `Piece 02` slow-legato frame-level envelope mismatch (`10.85` vs `8.03 dB`).

### 3.3 Direct Auditory Review (Gate G10 — Chopin Op. 10 No. 4, 0–15 s)
- **Real Yamaha Disklavier (`01_A_real.mp3`):** Authoritative felt-hammer punch with wooden soundboard chest bloom, crystalline upper-register shimmer (`6–13 kHz`) free of harshness, rich left-hand bass weight, and natural hall air.
- **Amphion ConcertPiano GPU (`01_C_amphion_gpu.mp3`):** Convincing concert-grand identity with crisp polyphonic articulation, warm left-hand bass authority, and clean zero-artifact transients. Mildly darker air above `6 kHz` (`-7.7 / -13.5 dB`) and slightly boxier `120–250 Hz` chest warmth than the live Yamaha C5, with a slightly drier mechanical release.
- **Unsampled Piano v0.2.1 (`01_D_unsampled.mp3`):** Noticeably thinner low bass (`-4.95 dB` at `60–120 Hz`) and audibly muted/veiled treble (`-9.06 dB` at `4–6 kHz`), with slightly more uniform synthetic attack feel in rapid 16th-note runs and overly persistent tail sustain.
- **Perceptual Ranking:** `Real Yamaha C5 > Amphion v7 CubeCL GPU > Unsampled Piano v0.2.1`.

---

## 4. Membranophone 1: Concert Snare Drum (`benchmarks/membranophones/snare_drum/`)

### 4.1 Real Master Recording & Verified Time-Aligned MIDI
- **Master Source:** `SYMPHONIC SNARE SOLO.wav` by `tubbers` ([Freesound #454682](https://freesound.org/people/tubbers/sounds/454682/)), live recording of Eric Starr's concert snare etude performed on a real **Majestic symphonic snare drum** at ~100 BPM.
- **License:** **CC0 1.0 Universal (Public Domain Dedication)**.
- **Excerpt & Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/master.wav)):** Clean continuous **19.15 s** phrase (`0.978–20.128 s` of original, `0.15 s` pre-roll before beat 1, clean 1.0 s natural decay after the accented closing stroke; 48 kHz mono 16-bit PCM; peak `-1.00 dBFS`, RMS `-20.75 dBFS`, crest factor `19.75 dB`, dynamic range P95/P05 `46.5 dB`, full bandwidth through `16 kHz`). SHA-256 recorded in [`metadata.json`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/metadata.json).
- **MIDI Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/score.mid)):** **73 exact time-aligned strokes** (GM Ch. 10, note 38 Acoustic Snare), velocities calibrated across **`32..124`** capturing accents, sixteenth-note runs, and the dramatic **18.6 dB pianissimo echo passage** (`12.11–13.90 s`). Onsets verified to `< 2 ms` via sample-level 12%-of-local-peak backtracking (`1.2–2.8 ms` measured timing MAE across all renderers).

### 4.2 SOTA Baselines Reproduced & Amphion Legacy Engine
1. **Open-Source Engineering SOTA — STK `Mesh2D` + Snare Bed** ([`oss_stk_mesh2d_snare.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/oss_stk_mesh2d_snare.cpp)):
   - Compiles directly against upstream **`thestk/stk`** (`Mesh2D.cpp`, `BiQuad.cpp`, `OnePole.cpp`, `Stk.cpp`; MIT-like STK license).
   - Pitch-calibrated `11×10` 2D rectilinear digital waveguide mesh batter head (`f1 = 215 Hz`, dynamic pitch glide, alternating strike coordinates) coupled to a canonical Cook/Scavone/Faust 3-band `stk::BiQuad` metallic snare-wire resonator bed driven by membrane envelope + 13.5 kHz band-limited excitation.
   - **Wall-clock speed:** `0.051 s` for 19.15 s (**`RTF = 0.0027`**).
2. **Academic SOTA — Bilbao & Torin (2015) 2D FDTD Coupled Dual-Head + Air Cavity + 16 Unilateral Snare Wires** ([`acad_bilbao_torin_snare_fdtd.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/acad_bilbao_torin_snare_fdtd.cpp)):
   - Faithful first-principles C++ implementation of Bilbao & Torin (*JASA* 137(3):1518–1530, 2015) & Bilbao (*Numerical Sound Synthesis*, Ch. 11, 2009), oversampled 2× (`96 kHz`):
     - `25×25` circularly masked 2D FDTD batter membrane ($R = 0.178\text{ m}$, $\rho_b = 0.26\text{ kg/m}^2$, $c_b = 112\text{ m/s}$, Berger geometric tension pitch glide, frequency-dependent damping $\sigma_{0,b}, \sigma_{1,b}$, Hunt–Crossley hickory drumstick impact $F_h = K_h [w_b - y_h]_+^{2.2}$).
     - Strictly passive bidirectional cylindrical enclosed air cavity ($p_{\text{cav}} = K_{\text{cav}} \Delta V + R_{\text{cav}} \Delta \dot{V}$) driving a thinner `25×25` circular resonant (snare-side) FDTD membrane ($\rho_r = 0.11\text{ kg/m}^2$, $c_r = 148\text{ m/s}$).
     - **16 individual snare wire strands** spanning the resonant head diameter with unilateral nonlinear penalty collision $f_{s,m} = K_s [u_s - w_r - g_m]_+^{1.5}$ exciting exact-rotation metallic helical coil modes (`1.8–11.5 kHz`).
   - **Wall-clock speed:** `5.90 s` for 19.15 s (**`RTF = 0.3082`**).
3. **Amphion Existing Engine (`amphion_snare_membrane`)**:
   - Rendered via `./target/release/amphion render-midi --archetype snare_membrane --backend simd` (`1.92 s`, **`RTF = 0.1001`**).

### 4.3 Quantitative Evaluation & Direct Auditory Review (Gate G10)
- **Quantitative Results ([`summary.json`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/summary.json)):**
  - `oss_stk_mesh2d_snare`: **17.09 dB** MR-STFT, **13.04 dB** ERB-24 active, **1.65 dB** Oct-10 MAE, `1.000` onset recall (`2.8 ms`), `0.960` vel-ρ, `DC=PASS (-180/-37 dB)`, `US=FAIL (-19 dB)` (snare noise brightness extends cleanly past 16 kHz).
  - `acad_bilbao_torin_snare_fdtd`: **17.58 dB** MR-STFT, **20.20 dB** ERB-24 active, `9.89 dB` Oct-10 MAE, `1.000` onset recall (`1.4 ms`), **`0.984`** vel-ρ, **`DC=PASS (-160/-39 dB)`**, **`US=PASS (-46 dB)`**.
  - `amphion_snare_membrane`: `19.21 dB` MR-STFT, `24.62 dB` ERB-24 active, `3.33 dB` Oct-10 MAE, `1.000` onset recall (`1.2 ms`), `0.979` vel-ρ, `DC=PASS`, `US=FAIL (-17 dB)` (unfiltered white noise leaks above 18 kHz in `crates/amphion-core/src/snare.rs`).
- **Direct Auditory Review (`read_file` AudioOptions):**
  - **`master.wav`:** Razor-crisp symphonic snare snap, complex high-density metallic wire sizzle that dynamically softens into delicate whispery brush-like taps during the `12–14 s` pianissimo echo, balanced body tone around `200–450 Hz`, clean natural hall tail.
  - **`oss_stk_mesh2d_snare.wav`:** **Best-sounding current synthesizer.** Authentic snare-drum identity: crisp `Mesh2D` drumhead attack blended cleanly with sizzling metallic wire decay, clearly tracks the `12–14 s` pianissimo echo drop in both loudness and wire brightness, zero clicks or stability glitches. Slightly repetitive static noise texture on rapid 16th-note runs compared to real unilateral wire bounce.
  - **`acad_bilbao_torin_snare_fdtd.wav`:** **Best physical membrane & velocity-tracking realism**, rock-solid stable across all 73 hits. The 2D circular FDTD batter+resonant heads deliver genuine woody/skin dispersion and subtle dynamic pitch glide, and the 16 unilateral wires produce authentic metallic chatter with crisp micro-variation on every stroke. However, the tonal head body (`240–320 Hz`) sits slightly too prominent relative to the snare-wire crack (sounding slightly like a moderately loose concert snare strainer), explaining its higher `9.89 dB` Oct-10 MAE vs `STK Mesh2D`.
  - **`amphion_snare_membrane.wav`:** **Weakest by ear.** Sounds like a dry, boxy woodblock/cardboard knock (`185 Hz` resonant thud) accompanied by a thin, overly bright muffled hiss; lacks true 2D head dispersion, bottom-head air coupling, and metallic wire sizzle, and compresses the `12–14 s` pianissimo echo section far too much.
- **Perceptual Ranking:** `Master > STK Mesh2D + Snare > Bilbao–Torin 2D FDTD > Amphion legacy snare_membrane`.

---

## 5. Membranophone 2: Orchestral Timpani (`benchmarks/membranophones/timpani/`)

### 5.1 Real Master Recording & Verified Time-Aligned MIDI
- **Master Source:** [`File:Timpani_F_major_triad.ogg`](https://commons.wikimedia.org/wiki/File:Timpani_F_major_triad.ogg) by `Schrauber5` on Wikimedia Commons — real live recording of an **Adams Universal 4-kettle timpani set** with Remo Renaissance heads playing an ascending F-major triad (`F2 → A2 → C3 → F3`).
- **License:** **CC BY-SA 4.0**.
- **Excerpt & Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/master.wav)):** Trimmed cleanly after `1.05 s` pre-strike handling noise, smooth fade tail to **10.00 s** (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-18.90 dBFS`, crest `17.90 dB`, dynamic range `61.3 dB`). Spectral inspection directly verifies the textbook baffled hemispherical air-loaded timpani series across all 4 kettles: **`(1,1) : (2,1) : (3,1) : (4,1) : (5,1) = 1.00 : 1.505 : 1.99 : 2.46 : 2.93`** (e.g., on C3 = `130.8 Hz`, dominant radiating modes appear at `132.6, 198.5, 260.7, 322.3 Hz`), plus natural sympathetic cross-kettle ringing!
- **MIDI Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/score.mid)):** 4 time-aligned strikes verified via 4th-order `250 Hz` high-pass mallet-transient detection (`< 2 ms`, immune to prior kettle bass decay):
  - `0.3931 s`: **F2** (MIDI 41, `87.31 Hz`, vel 92)
  - `1.7324 s`: **A2** (MIDI 45, `110.00 Hz`, vel 102)
  - `3.0567 s`: **C3** (MIDI 48, `130.81 Hz`, vel 112)
  - `4.5093 s`: **F3** (MIDI 53, `174.61 Hz`, vel 86)

### 5.2 SOTA Baselines Reproduced
1. **Open-Source Engineering SOTA — STK `Mesh2D` 4-Kettle** ([`oss_stk_mesh2d.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/oss_stk_mesh2d.cpp)):
   - Compiles directly against upstream **`thestk/stk`** (`Mesh2D.cpp`, `OnePole.cpp`, `Stk.cpp`).
   - Because `stk::Mesh2D` fixes `NXMAX = NYMAX = 12`, running it naively at 48 kHz yields `~2 kHz` (which would sandbag it!). To evaluate `Mesh2D` at its genuine canonical best, each of the 4 persistent kettles clocks an `11×10` `stk::Mesh2D` at its exact DFT-calibrated sub-rate ($f_1 / f_{\text{mesh}} = 0.0476845$) with Catmull–Rom cubic Hermite interpolation to `48 kHz`, anti-image LP filtering, and a `5.5 ms` felt-mallet raised-cosine strike at `(0.28, 0.32)`.
   - **Wall-clock speed:** `0.041 s` for 10.00 s (**`RTF = 0.0041`**).
2. **Academic SOTA — Rhaouti, Chaigne & Joly (1999) / Bilbao & Webb (2013) Coupled 4-Kettle Baffled Circular Membrane + Hemispherical Air Cavity** ([`acad_rhaouti_bilbao_timpani.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/acad_rhaouti_bilbao_timpani.cpp)):
   - Faithful C++ reproduction of Rhaouti, Chaigne & Joly (*JASA* 105(6):3545–3562, 1999) & Bilbao & Webb (*JASA* 133(5), 2013), 2× oversampled (`96 kHz`):
     - 4 persistent physical kettles (`32" F2, 29" A2, 26" C3, 23" F3`), each with 48 circular Bessel eigenmodes $(m=0..7, n=1..6)$ incorporating baffled hemispherical air-cavity mass loading & compressibility that tunes the preferred asymmetric modes $(m,1)$ to **`1.000 : 1.500 : 1.985 : 2.455 : 2.920 : 3.380`** while strongly radiation-damping the pitchless axisymmetric $(0,1)$ monopole (`T60 = 0.42 s`) and applying physical dipole $k R$ radiation weighting.
     - Nonlinear Hunt–Crossley German felt mallet ($m_h = 36\text{ g}$, $\alpha = 2.8$, $\beta = 0.22$) striking at $r_0 = 0.72 R$, Berger geometric tension pitch glide, and subtle acoustic cross-kettle sympathetic drive.
   - **Wall-clock speed:** `2.07 s` for 10.00 s (**`RTF = 0.2071`**).
3. *(Amphion currently has no `Timpani` archetype at `45b3852` — target for Wave-2C `Archetype::Timpani = 8`.)*

### 5.3 Quantitative Evaluation & Direct Auditory Review (Gate G10)
- **Quantitative Results ([`summary.json`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/summary.json)):**
  - `acad_rhaouti_bilbao_timpani`: `8.13 dB` MR-STFT, **`1.147`** SC, **`1.2 c` median / `5.0 c` p90** pitch error (3× better than the 15-cent gate!), `0.830` score chroma, `1.000` onset recall (**`5.6 ms`** MAE), **`1.09` vs `1.08`** centroid bloom match, **`DC=PASS (-91/-33 dB)`**, **`US=PASS (-90 dB)`**. *(Note: Broadband Oct-10 `38.53 dB` / ERB-24 `35.34 dB` is dominated by `master.wav`'s `-55 dBFS` room-noise floor in `2–13 kHz` vs `-120 dBFS` mathematical silence in the physical model.)*
  - `oss_stk_mesh2d`: **`7.85 dB`** MR-STFT, `1.246` SC, `4.7 c` median / `25.9 c` p90 pitch error (rectilinear mesh dispersion pushes upper overtones off-pitch), `0.911` score chroma, `1.000` onset recall (`41.6 ms` softer onset rise), **`DC=PASS (-108/-44 dB)`**, **`US=PASS (-92 dB)`**.
- **Direct Auditory Review (`read_file` AudioOptions):**
  - **`master.wav`:** Deep, noble, resonant orchestral kettledrum triad (`F2–A2–C3–F3`) with unmistakable velvet felt-mallet thump, glowing musical-fifth `(2,1)` overtone prominence, natural downward pitch settle, and lingering sympathetic ring across kettles.
  - **`acad_rhaouti_bilbao_timpani.wav`:** **Strikingly realistic — closest baseline across the entire percussion benchmark to its live master.** Warm felt mallet attack, dead-on `F2–A2–C3–F3` concert intonation, authentic `1 : 1.5 : 2.0 : 2.46` harmonic kettle resonance, subtle realistic pitch glide on impact, and lush stereo orchestral kettle sustain. Slightly drier/cleaner than the live hall room sound of `master.wav`, which Wave-2's `UnitaryFdnBank` room/shell body will complete effortlessly.
  - **`oss_stk_mesh2d.wav`:** Respectable pitched low drum (honestly tuned to exact `F2–A2–C3–F3`), zero glitches, ultra-fast (`0.0041` RTF), **but clearly inferior by ear**: rectangular waveguide-mesh overtones lack the baffled circular kettle's harmonic `1 : 1.5 : 2.0` alignment, making it sound more muffled, hollow, and tom-like than a concert timpani.
- **Perceptual Ranking:** `Master > Rhaouti–Bilbao 4-Kettle Cavity >> STK Mesh2D`.

---

## 6. Idiophone 1: Bronze Gong / 28-inch Tam-Tam (`benchmarks/idiophones/bronze_gong/`)

### 6.1 Real Master Recording & Verified Time-Aligned MIDI
- **Master Source:** **University of Iowa Electronic Music Studios MIS** — 28-inch Orchestral Bronze Tam-Tam ([`28tamtam.mf.aif`](https://theremin.music.uiowa.edu/sound%20files/MIS/Percussion/gongs%20%26%20tamtams/28tamtam.mf.aif) + [`28tamtam.ff.aif`](https://theremin.music.uiowa.edu/sound%20files/MIS/Percussion/gongs%20%26%20tamtams/28tamtam.ff.aif)), recorded at 24-bit in the 27,000 cu ft anechoic chamber at Wendell Johnson Speech and Hearing Center with **locked fixed microphone gain** across dynamic layers (`-10.66 dB` physical peak SPL ratio between `mf` and `ff`).
- **License:** **Unrestricted Public Use** (University of Iowa EMS MIS: *"freely available on this website and may be downloaded and used for any projects, without restrictions"*).
- **Excerpt & Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/master.wav)):** Gain-locked **20.00 s** two-dynamic showcase (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-22.25 dBFS`, dynamic range `33.7 dB`):
  - **Strike 1 (`0.300 s`, `mf`, MIDI vel 64):** Warm, predominantly linear low-mode ring (`20–200 Hz` dominant; HF `>1.5 kHz` stays `-27.9 dB` below total).
  - **Strike 2 (`6.800 s`, `ff`, MIDI vel 120):** Triggers dramatic nonlinear **Föppl–von Kármán spectral bloom** — spectral centroid surges from `918 Hz` (0.02–0.20 s) to **`1,371 Hz`** (0.40–1.20 s, `+49%`), and `eval_acoustics.py` measures **`centroid_bloom_ratio = 1.885`** and **`hf_bloom_db = +20.21 dB`**, shimmering down cleanly through `20.00 s`.
- **MIDI Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/score.mid)):** 2 strikes at `0.300 s` (MIDI 43, vel 64) and `6.800 s` (MIDI 43, vel 120).

### 6.2 SOTA Baselines Reproduced & Amphion Legacy Engine
1. **Open-Source Engineering SOTA — Olivier Doaré's `ModalDish` (2026)** ([`oss_modaldish_plate.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/baselines/oss_modaldish_plate.cpp)):
   - Direct standalone C++ reproduction of `PlateSynth.cpp` from cloned [`odoare/ModalDish`](https://github.com/odoare/ModalDish) (2026; note AGPL-3.0 upstream — reproduced strictly as an offline benchmark reference outside `crates/`):
     - **256 circular free-edge plate modes** (Weyl constant modal density `72 Hz .. 10 kHz`), RBJ constant-0dB-peak modal filters with `ModalDish`'s exact `1/zeta` acceleration compensation (`compZetaRef = 1e-3`), Berger tension stiffening (`nlGain = 500`, `gammaSlewTauSec = 2.988 ms`), 8-band windowed cubic cascade ladder (`tanh^3`) with progressive band attack delays (`90 ms * b`), `69.4 ms` low-band energy depletion, and dual-pickup stereo readout.
   - **Wall-clock speed:** `0.659 s` for 20.00 s (**`RTF = 0.0329`**).
2. **Academic SOTA — Ducceschi & Bilbao `Nemus-Project/VKPlate` SAV Föppl–von Kármán Nonlinear Modal Plate** ([`acad_ducceschi_vkplate_sav.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/baselines/acad_ducceschi_vkplate_sav.cpp)):
   - Direct first-principles C++ translation of cloned [`Nemus-Project/VKPlate/main.m`](https://github.com/Nemus-Project/VKPlate) (Ducceschi, Touzé, Bilbao & Webb, *JSV* 2014; Bilbao, Ducceschi & Webb SAV 2023), 2× oversampled (`96 kHz`):
     - `Nm = 128` flexural bronze plate modes (`72 Hz .. 9.2 kHz`) + `Np = 48` Airy stress modes $\eta_p = -\frac{E L_z}{2\zeta_p^4}(\sum H_{ijp} q_i q_j + \kappa_p q_p)$ with sparse axisymmetric von Kármán tensor $H_{ijp}$ (~1,440 triads) + shallow-dome curvature $\kappa_p$, nonnegative complete-square potential $U = \frac{1}{2\rho L_z E L_z}\sum \zeta_p^4 \eta_p^2 \ge 0$, and **exact Sherman–Morrison–Woodbury linearly-implicit SAV time-stepping** (zero Newton loops, unconditionally stable!).
     - Heavy soft tam-tam beater only excites modes `< 380 Hz`; **100% of high-frequency shimmer emerges purely from FvK wave-turbulence cascade!**
   - **Wall-clock speed:** `7.16 s` for 20.00 s (**`RTF = 0.3578`**).
3. **Amphion Existing Engine (`amphion_bronze_gong`)**:
   - Rendered via `./target/release/amphion render-midi --archetype bronze_gong --backend simd` (`3.33 s`, **`RTF = 0.1665`**).

### 6.3 Quantitative Evaluation & Direct Auditory Review (Gate G10)
- **Quantitative Results ([`summary.json`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/summary.json)):**
  - `oss_modaldish_plate`: `4.31 dB` MR-STFT, `0.824` SC, `23.98 dB` ERB-24 active, `39.81 dB` Oct-10, `1.000` onset recall, `1.000` vel-ρ, `DC=PASS / US=PASS`, `RTF = 0.0329`.
  - `acad_ducceschi_vkplate_sav`: `10.92 dB` MR-STFT, `1.050` SC, `33.13 dB` ERB-24 active, **`10.77 dB` Oct-10 MAE** (nearly 4× closer to real broadband balance than both ModalDish and Amphion!), **`5.0 ms`** onset timing, **`+11.35 dB` HF spectral bloom** (`6.93×` centroid bloom ratio — the **ONLY** baseline achieving genuine positive nonlinear HF bloom!), `DC=PASS / US=PASS`.
  - `amphion_bronze_gong`: **`3.88 dB`** MR-STFT, **`0.696`** SC, **`19.28 dB`** ERB-24 active, `39.55 dB` Oct-10, `hf_bloom_db = -1.07 dB` (no net HF bloom!), `DC=PASS / US=PASS`.
- **Direct Auditory Review (`read_file` AudioOptions):**
  - **`master.wav`:** Awesome anechoic 28-inch bronze tam-tam — dark booming `mf` at `0.3 s`, then at `6.8 s` a thunderous low wave followed `~0.5–1.0 s` later by an enveloping, dense, chaotic metallic shimmer bloom washing cleanly across `1–6 kHz` and decaying naturally for 13 seconds.
  - **`oss_modaldish_plate.wav`:** **Most convincing overall gong sound by ear.** Warm, deep 72 Hz bronze rumble on `mf`, followed at `6.8 s` by a lush, smooth, delayed multi-band metallic roar/shimmer with spacious stereo spread and zero harsh clipping. Slightly darker in `2–5 kHz` air than the real 28" Tam-Tam (explaining its `39.81 dB` upper-octave MAE), but clearly sounds like a real large bronze tam-tam.
  - **`acad_ducceschi_vkplate_sav.wav`:** **Scientifically remarkable first-principles nonlinear physics!** Completely clean, calm linear metallic ring on `mf` (`0.3 s`), then after the `6.8 s` `ff` impact, real cubic Föppl–von Kármán wave turbulence ignites into an unmistakable cascading broadband bronze crash (`10–17 s`) before settling cleanly back down! Weaknesses heard candidly: the 128-mode sparse CPU tensor has a slightly more bell-like initial pitch on attack and ignites later (`~2.5–3.5 s` post-hit vs real `0.5–1.2 s`) than a 512-mode GPU shallow-shell solver will.
  - **`amphion_bronze_gong.wav`:** **Fails Gate G10 despite winning MR-STFT (`3.88 dB`)!** On `mf` it sounds like a sparse, hollow metallic drone; on `ff` (`6.8 s`) it immediately produces a **harsh, synthetic buzz-saw `tanh^3` distortion burst** at attack (`6.8–7.3 s`) that sounds electronically clipped rather than acoustically blooming, followed by an unnaturally thin 64-mode metallic tail. Directly validates Wave-2's replacement of `gong.rs` with the **256–512 mode CubeCL `AiryFvkShellKernel`**!
- **Perceptual Ranking:** `Master > ModalDish (256m) > Ducceschi VKPlate SAV FvK >> Amphion legacy bronze_gong`.

---

## 7. Idiophone 2: Concert Marimba (`benchmarks/idiophones/marimba/`)

### 7.1 Real Master Recording & Verified Time-Aligned MIDI
- **Master Source:** **University of Iowa Electronic Music Studios MIS 2012** — Concert Rosewood Marimba, yarn mallets, `mf` ([`Marimba.yarn.mf.C4B4.aif`](https://theremin.music.uiowa.edu/sound%20files/MIS/Percussion/Marimba/Marimba.yarn.mf.C4B4.aif), 24-bit / **96 kHz** stereo anechoic chamber recording cleanly downsampled to `48 kHz`).
- **License:** **Unrestricted Public Use** (University of Iowa EMS MIS).
- **Excerpt & Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/master.wav)):** Uninterrupted continuous **22.50 s** recording of 6 consecutive chromatic rosewood bars (`C4, C#4, D4, D#4, E4, F4`) played live with yarn mallets (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-24.91 dBFS`, crest `23.91 dB`, dynamic range `45.5 dB`). Direct spectral audit verifies:
  - Concert orchestral tuning at **`A4 = 443.4 Hz`** (`+13 cents` uniformly across all 6 bars — standard Yamaha/Adams concert marimba tuning, well inside the 15-cent gate).
  - Exact triple-octave rosewood arch-undercut ratio across all 6 bars: **`f2 / f0 = 3.997, 3.997, 4.002, 4.007, 4.000, 4.006`**!
- **MIDI Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/score.mid)):** 6 exact time-aligned chromatic notes (`C4=60` @ `0.4710 s`, `C#4=61` @ `4.0446 s`, `D4=62` @ `7.9842 s`, `D#4=63` @ `11.7831 s`, `E4=64` @ `15.8366 s`, `F4=65` @ `19.4677 s`, velocities `83..97`), verified `< 2 ms`.

### 7.2 SOTA Baselines Reproduced
1. **Open-Source Engineering SOTA — STK `ModalBar` (Preset 0 = Marimba)** ([`oss_stk_modalbar.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/oss_stk_modalbar.cpp)):
   - Compiles directly against genuine upstream **`thestk/stk`** (`ModalBar.cpp`, `Modal.cpp`, `BiQuad.cpp`, `FileWvIn.cpp`, `FileRead.cpp`, `OnePole.cpp`, `SineWave.cpp`, `Envelope.cpp`, `Stk.cpp`) using official `rawwaves/marmstk1.raw`.
   - 8-voice polyphonic free-ringing bar bank (no artificial `noteOff` damper cutoff), pole radii rate-adapted cleanly from 44.1 kHz to 48 kHz (`r^{44100/48000}`) so canonical STK T60 is preserved honestly, soft concert yarn mallet hardness (`0.28 + 0.20 * amp`), stereo bar panning.
   - **Wall-clock speed:** `0.173 s` for 22.50 s (**`RTF = 0.0077`**).
2. **Academic SOTA — Chaigne & Doutaut (1997) / Bilbao (2009) 1D Arch-Undercut Euler–Bernoulli Bar FDTD + Yarn Mallet + Coupled Helmholtz Resonator Tube** ([`acad_chaigne_bar_fdtd.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/acad_chaigne_bar_fdtd.cpp)):
   - Faithful first-principles C++ implementation of Chaigne & Doutaut (*JASA* 101(1):539–557, 1997) & Bilbao (*Numerical Sound Synthesis*, Ch. 7, 2009), 2× oversampled (`96 kHz`):
     - 6 dedicated physical Honduran rosewood bars (`N = 48` grid points, natural variational free-free bending boundaries $M = V = 0$), with arch-undercut depth automatically calibrated by bisection + symmetric Jacobi eigensolve so every bar hits **exact `f2 / f1 = 4.000`** and midpoint-prewarped `A4 = 440 Hz` fundamental to `< 0.5 cents`.
     - Solved via unconditionally-stable implicit pentadiagonal LU $\theta$-scheme (`theta = 0.5`), struck by a nonlinear Hunt–Crossley 26 g yarn mallet ($F = K_m [u(x_0) - y_m]_+^{2.5}(1 + \beta \dot{\delta})$) with 3-node spatial footprint, and **bidirectionally coupled** to a tuned quarter-wave aluminum Helmholtz resonator tube ($Q \approx 50$).
   - **Wall-clock speed:** `6.33 s` for 22.50 s (**`RTF = 0.2812`**).
3. *(Amphion currently has no `Marimba` archetype at `45b3852` — target for Wave-2C `Archetype::Marimba = 9`.)*

### 7.3 Quantitative Evaluation & Direct Auditory Review (Gate G10)
- **Quantitative Results ([`summary.json`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/summary.json)):**
  - `acad_chaigne_bar_fdtd`: **`10.70 dB`** MR-STFT, `0.942` SC, `29.52 dB` ERB-24 active, `24.91 dB` Oct-10 (`23.89 dB` in-band `250–4k`), **`0.5 c` median / `7.2 c` p90** pitch error, `1.000` onset recall (**`3.1 ms`** MAE), **`1.02` vs `1.00`** centroid stability, **`DC=PASS (-102/-46 dB)`**, **`US=PASS (-88 dB)`**.
  - `oss_stk_modalbar`: `10.80 dB` MR-STFT, **`0.755`** SC, **`28.85 dB`** ERB-24 active, **`24.09 dB`** Oct-10 (`19.89 dB` in-band), **`0.2 c` median / `0.5 c` p90** pitch error, `1.000` onset recall (`4.8 ms`), **`0.621`** vel-ρ, **`DC=PASS (-155/-42 dB)`**, **`US=PASS (-60 dB)`**.
  - *(Note: On both marimba baselines, `score_chroma` reads ~`0.11–0.18` because `score.mid` marks 2.8 s note durations while real marimba bars decay naturally below `-90 dBFS` after ~0.8–1.0 s, causing silent tail frames to score 0; during active sustain frames, pitch accuracy is `0.2–0.5 cents` median!)*
- **Direct Auditory Review (`read_file` AudioOptions):**
  - **`master.wav`:** Pristine anechoic rosewood concert marimba — warm, hollow wooden "tok" yarn attack, instantly blooming pure fundamental boosted by the resonator tube, subtle sparkling `4×` double-octave overtone that fades quickly (`~120 ms`) leaving a velvety singing rosewood sustain.
  - **`acad_chaigne_bar_fdtd.wav`:** **Exceptionally close to `master.wav` by ear!** Warm, organic yarn mallet knock, rich fundamental warmth from the coupled Helmholtz resonator tube, accurate rosewood decay envelope, exact `1 : 4.00` overtone sparkle, zero metallic harshness or artifacts. Slightly rounder/softer initial wood click than `master.wav`, easily dialed in via yarn contact stiffness during Wave-2C physical calibration.
  - **`oss_stk_modalbar.wav`:** Classic, clean, immediately recognizable STK marimba with dead-on pitch and blazing speed (`0.0077` RTF), **but audibly thinner and more "xylophone/woodblock-like" than `acad_chaigne_bar_fdtd` and `master.wav`**: the `marmstk1.raw` excitation adds a brighter percussive slap and the 4-mode `BiQuad` bank lacks the warm fundamental air-column bloom of a real coupled Helmholtz resonator tube.
- **Perceptual Ranking:** `Master > Chaigne & Doutaut Undercut Bar FDTD + Tube > STK ModalBar`.

---

## 8. Concrete Wave-2 Targets for Amphion (Beat Every Baseline Quantitatively & By Ear)

To surpass **both** Open-Source Engineering SOTA and Academic SOTA across all 5 instruments inside Amphion's unified `PLIM-SAV-PH` + `CubeCL 0.11.4` narrow waist (preserving all `233b249` Piano invariants while passing Gate G9 & Gate G10):

1. **Concert Piano (Wave-2B):** Preserve `233b249` bit/spectral parity (`4.20 dB` SMD 10-band Welch MAE, `12.4737` held-out loss, `< 1e-11` Hamiltonian drift, `< 0.05 dB` CPU/GPU parity) while retiring `crates/amphion-piano` cleanly into `amphion-core/src/instruments/keyboard/` + double-buffered async CubeCL staging to drop `p99.9` 128-frame latency firmly below `2.667 ms`.
2. **Snare Drum (Wave-2C):** Replace legacy `snare.rs`'s 1-way modal knock + unfiltered white noise (`19.21 dB` MR-STFT, `US=FAIL`) with bidirectional batter `ModalBank` $\leftrightarrow$ `HelmholtzCavityPort` $\leftrightarrow$ resonant `ModalBank` + `UnilateralBarrierBedSav` (16–24 snare wires with band-limited helical modes `< 16 kHz`) + lightweight physical calibration of wire-to-head balance — target: **beat `STK Mesh2D` (`< 15 dB` MR-STFT, `< 11 dB` ERB-24, `< 2 dB` Oct-10, `DC/US=PASS`) AND surpass both baselines by ear** with crisp concert wire crack + dynamic pianissimo sensitivity.
3. **Timpani (Wave-2C):** Implement 4-kettle baffled air-loaded `ModalBank` + `HelmholtzCavityPort` + `MalletContactSav` + Berger tension glide + `UnitaryFdnBank` hall/shell body — target: **preserve `Rhaouti–Bilbao`'s `<= 5 cent` p90 tuning and warm orchestral kettle bloom while cutting CPU/GPU RTF `< 0.08` and adding natural hall air**.
4. **Bronze Gong (Wave-2C):** Replace legacy `gong.rs`'s 64-mode `tanh` burst (`hf_bloom = -1.07 dB`, fails Gate G10) with CubeCL `AiryFvkShellKernel` (**256–512 coupled shallow-shell modes, 64 Airy modes, nonnegative complete-square potential $V_{\text{shell}} \ge 0$**) — target: **combine `ModalDish`'s lush 256-mode stereo warmth and 0.5–1.2 s bloom timing with `VKPlate`'s true first-principles positive HF bloom (`+12 to +22 dB`, Oct-10 MAE `< 8 dB`) at `< 0.7 ms/128f` on RTX 2080 Ti**.
5. **Marimba (Wave-2C):** Implement arch-undercut `ModalBank` (`1 : 4.00 : 10.0` modes) + `MalletContactSav` + bidirectional `DiracJunction` $\leftrightarrow$ `HelmholtzCavityPort` quarter-wave resonator tube — target: **match or beat `Chaigne Bar FDTD` warmth and `<= 5 cent` tuning at `< 0.02` SIMD RTF** (15× faster than 1D FDTD!).

---

## 9. Engineering Lessons, Pitfalls & Rejected Alternatives

1. **Rejected Master Candidates Caught Only by Provenance Audit + Direct Listening (Gate G10):**
   - *Freesound #401721 (`marimba descending.WAV`)* sounded deceptively musical on initial audition, but inspecting Freesound metadata revealed *"Marimba sound made using a keyboard"* — immediately rejected in favor of **University of Iowa MIS 2012** 24-bit/96 kHz anechoic rosewood marimba (`Marimba.yarn.mf.C4B4.aif`, verified `f2/f0 = 3.997..4.007`).
   - *Freesound #322589 (`λόγος Timpani`)*, *#484370*, and Wikimedia *`Exemple_marimba.ogg`* were rejected after direct listening revealed heavy cinematic reverb/drones, electronic drum processing, or ensemble compression/clipping (`pk = 1.44`).
2. **Numerical & Physical Pitfalls Caught by Direct Ear Audit During SOTA Reproduction:**
   - **Non-passive cavity phase lag blow-up (`acad_bilbao_torin_snare_fdtd.cpp`):** Adding an ad-hoc phase-lagged 1st cavity mode (`+0.12 * cav_w * cav_v`) into an explicit 2D FDTD batter/resonant pressure loop broke Port-Hamiltonian skew-symmetry and exploded into a 60 Hz unstable oscillation at `t = 7.0 s`. Replacing it with a strictly passive bidirectional cavity spring+damper (`K_cav * vol_diff + R_cav * vol_vel`) and exact-rotation metallic coil modes eliminated instability completely (`DC = -160 dB`, `US = -46 dB`).
   - **Sub-threshold von Kármán linearity (`acad_ducceschi_vkplate_sav.cpp`):** Initial `nl_strength = 4.2e5` kept `ff` below the physical wave-turbulence buckling threshold ($w_{\max}/L_z \ll 1$), sounding like a static linear bell. Raising the impact regime into $w_{\max}/L_z \sim 2.5\text{–}4.0$ at `ff` (while keeping `mf` linear) ignited authentic delayed cubic FvK energy cascade (`+11.35 dB` HF bloom, `10.77 dB` Oct-10 MAE).
   - **Proxy-metric deception (`amphion_bronze_gong` & `Timpani`/`Marimba` ERB-24):** Legacy `amphion_bronze_gong` scored the lowest MR-STFT (`3.88 dB`) and ERB-24 (`19.28 dB`) while sounding harshly clipped and electronically distorted at `6.8 s` (`hf_bloom = -1.07 dB` vs real `+20.21 dB`). Conversely, on anechoic narrow-band pitched percussion (`Timpani`, `Marimba`), analog microphone noise (`-55` to `-65 dBFS` in `4–16 kHz`) penalizes clean `-120 dBFS` physical models by `+15..25 dB` in broadband ERB/Oct-10 MAE — proving why Gate G10 direct listening + in-band/bloom/tuning diagnostics are indispensable.
   - **Legacy `snare.rs` ultrasonic leak & `STK Mesh2D` pitch trap:** Auditing `amphion_snare_membrane` revealed an ultrasonic artifact failure (`-16.8 dB > -30 dB` limit) from unfiltered white noise in `crates/amphion-core/src/snare.rs`. Meanwhile, `STK Mesh2D` hardcodes `NXMAX = NYMAX = 12` (`~2 kHz` naive pitch at 48 kHz), requiring DFT-calibrated sub-rate cubic Hermite interpolation to avoid sandbagging STK on low orchestral drums.
   - **Concert Piano honest trade-off (`eval_acoustics.py`):** While `Amphion 233b249` beats `Unsampled Piano v0.2.1` decisively on 4-piece 10-band Welch tonal balance (`4.20 dB` vs `5.64 dB`) and by ear, unified frame-level `eval_acoustics.py` reveals `Unsampled Piano` slightly ahead on frame MR-STFT (`4.49` vs `4.84 dB`) and active ERB-24 (`7.21` vs `8.14 dB`), pointing directly at `120–250 Hz` (`+7.37 dB`) and `6–13 kHz` (`-7.7 / -13.5 dB`) for future refinement.

