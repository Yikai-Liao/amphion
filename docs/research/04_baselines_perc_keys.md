# Benchmark Curation & Upstream SOTA Baseline Reproduction: Keyboard, Membranophones, and Idiophones

**Curator Role:** `sota-perc-fix` (Upstream SOTA Baseline Replacement Specialist; preserving verified Keyboard Piano audit from `sota-perc-keys`)  
**Workspace Revision Audited:** `45b3852` (clean `233b249` Piano baseline on `main`; legacy `snare_membrane` / `bronze_gong` baseline anchors)  
**Canonical Evaluator:** [`benchmarks/eval_acoustics.py`](file:///home/lyk/code/amphion/benchmarks/eval_acoustics.py) (shared across all 5 Hornbostel–Sachs / Keyboard families) + [`scripts/eval_piano_acoustics.py`](file:///home/lyk/code/amphion/scripts/eval_piano_acoustics.py) (10-band Welch piano protocol)  
**Binding Protocol:** [`docs/benchmark_protocol.md`](file:///home/lyk/code/amphion/docs/benchmark_protocol.md) — 100% genuine concert musical performances (zero stitched isolated-note clips), 100% unmodified upstream open-source & academic SOTA repositories (zero hand-written `.cpp` physics toys pretending to be upstream papers), exact repo URL / commit SHA / CLI provenance, and mandatory brutally honest direct audio listening via `read_file` (`AudioOptions`) under Gate G10.

---

## 1. Executive Summary & Unified Cross-Family Benchmark Table

This report curates **genuine solo concert musical performances** and reproduces **100% unmodified upstream Open-Source Engineering SOTA and Academic SOTA codebases** across **5 representative instruments** spanning Keyboard, Membranophones, and Idiophones:

1. **Keyboard — Concert Grand Piano** *(preserved verified audit)*: Completed `233b249` SOTA baseline on 4 × 65 s Saarland Music Data (SMD) Yamaha Disklavier concert performances + SalamanderGrandPiano v3 held-out velocity grid, bridged onto the unified `eval_acoustics.py` schema.
2. **Membranophone — Concert Snare Drum**: Live CC0 Majestic symphonic concert snare solo etude (`SYMPHONIC SNARE SOLO.wav`, 19.15 s, 73 strokes, 18.6 dB pianissimo echo), benchmarked across **4 unmodified upstream engines** (`pichenettes/eurorack` Plaits `AnalogSnareDrum`, `Edinburgh-Acoustics-and-Audio-Group/ness` 3D GPU `bassdrum`, `odoare/ModalDish` v0.2.2 VST3 `[PERC] 2-Leather`, pure `thestk/stk` `Mesh2D`) + legacy Amphion `snare_membrane`.
3. **Membranophone — Orchestral Timpani**: Live solo concert performance of **Elliott Carter — *Eight Pieces for Four Timpani: VIII. March*** by Jenny Marasti (22.50 s, 56 articulated strokes across 4 kettles `G2, B2, C#3, E3`), benchmarked across **4 unmodified upstream engines** (`ness` 3D GPU `AirboxIndexed` + `drumshell` + circular `membrane`, `rodrigodzf/jaxdiffmodal` tension-modulated nonlinear membrane, `thestk/stk` `Mesh2D`, `faust` + `faustlibraries` `pm.djembe`).
4. **Idiophone — Bronze Gong (Orchestral Tam-Tam)**: Live continuous solo tam-tam composition **Ian Fisher — *Static March*** (25.50 s, 33 musical strikes progressing from `pp` pulses through a massive `ff` bronze crash bloom with `+25.1 dB` relative / `+42.3 dB` absolute `1.5–10 kHz` surge to a `pp` coda), benchmarked across **2 unmodified upstream engines** (`odoare/ModalDish` v0.2.2 VST3 `[GONG] 1-Large` 1,024-mode FEM+Berry preset, `rodrigodzf/jaxdiffmodal` + `Nemus-Project/magpie-python` 144-mode + 20-Airy-mode Föppl–von Kármán nonlinear plate) + legacy Amphion `bronze_gong`.
5. **Idiophone — Concert Marimba**: Live solo concert 5-octave rosewood marimba performance of **J. S. Bach — *Cello Suite No. 1 in G Major, BWV 1007: I. Prélude*** (bars 1–8, 28.08 s, 128 sixteenth notes `G2–D4`) by Pius Cheung, benchmarked across **4 unmodified upstream engines** (`faust` + `faustlibraries` `pm.marimbaBarModel` + `pm.marimbaResTube`, `Csound 7.0` Perry Cook `marimba`, `thestk/stk` `ModalBar` Preset 0, `Csound 7.0` Stefan Bilbao `barmodel` 1D Euler–Bernoulli FDTD bar).

### Upstream SOTA Toolchain & Repository Provenance Registry

All upstream repositories reside unmodified under gitignored `benchmarks/_upstream/` (or `benchmarks/.venv/`):

| Upstream Engine / Repo | License | Exact URL | Verified Commit SHA / Version | Dirty Tracked Files |
|---|---|---|---|---|
| **Edinburgh NESS** (`ness-framework`, `ness-framework-gpu`) | MIT | `https://github.com/Edinburgh-Acoustics-and-Audio-Group/ness` | `14c7b47e4cb32eda09bc75ad938cff90d5ff245b` (v0.1.1) | **0** |
| **ModalDish** (`ModalDish Instrument.vst3` + `Source/Presets/`) | AGPL-3.0 | `https://github.com/odoare/ModalDish` | `cfa2499689cb142381582103b765b1f4d69faffe` (v0.2.2) | **0** |
| **jaxdiffmodal** (`ftm.Plate`, `ftm.Membrane`, `solve_sv_one_step`) | GPL-3.0 | `https://github.com/rodrigodzf/jaxdiffmodal` | `6980979dfb8a07b8664bddf7cf3e3d2f097d5ff0` (`jax 0.12.2`) | **0** |
| **Nemus magpie-python** (`nemus-magpie 0.0.5`) | GPL-3.0 | `https://github.com/Nemus-Project/magpie-python` | `9779bbd9f461de55c196ca7080c12ea6a6056407` | **0** |
| **Faust + faustlibraries** (`physmodels.lib`) | LGPL-2.1 / MIT | `https://github.com/grame-cncm/faustlibraries` | `ed5bc32ef5f6eae360805c9bf92357457cb77a52` (`FAUST 2.95.5`) | **0** |
| **Csound 7** (`barmodel`, `marimba`) | LGPL-2.1 | `https://github.com/csound/csound` | `Csound 7.0.0-beta.10` (double samples, Nix build) | **0** |
| **STK** (`ModalBar`, `Mesh2D`, `rawwaves/marmstk1.raw`) | MIT-like | `https://github.com/thestk/stk` | `6aacd357d76250bb7da2b1ddf675651828784bbc` | **0** |
| **Mutable Instruments Eurorack** (`plaits::AnalogSnareDrum`) | MIT | `https://github.com/pichenettes/eurorack` | `f4cfa7697095a28d292bff758beb51deb49b5a86` (`stmlib@e3bd7c9c`) | **0** |
| **Spotify pedalboard** (headless VST3 host) | GPL-3.0 | `https://github.com/spotify/pedalboard` | `pedalboard 0.9.26` (`benchmarks/.venv/`) | **0** |

### Master Quantitative & Perceptual Comparison Table

> **Metric Interpretation Note:** All distance metrics below are loudness-matched (`distance_loudness_matched`) from [`benchmarks/eval_acoustics.py`](file:///home/lyk/code/amphion/benchmarks/eval_acoustics.py) unless noted. In-band octave MAE restricts `octave_10band` to each instrument's active acoustic register (`Marimba`: `60–4000 Hz`, `Timpani`: `60–1000 Hz`, `Bronze Gong` & `Snare Drum`: full `60–13000 Hz`) so room-noise floors above the physical bandwidth do not obscure in-band tonal accuracy. All 16 percussion renders + piano tracks were audited directly by ear under **Gate G10**.

| Family / Instrument | Model / Baseline (Unmodified Upstream) | Type | RTF (HW) | MR-STFT MAE (dB) ↓ | Spec. Conv. ↓ | ERB-24 Act MAE (dB) ↓ | Oct-10 MAE (dB) ↓ | In-Band Oct MAE (dB) ↓ | Onset Recall / MAE (ms) | Vel. ρ ↑ | Chroma (vs Ref / Score) | Pitch Med / P90 (¢) ↓ | Bloom Ratio (Cand / Ref) | DC / US Gates | **Ear Rank (Gate G10)** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Keyboard: Concert Piano** *(4×65s SMD)* | **Amphion ConcertPiano (`233b249`)** | Amphion GPU SOTA | 1.97 ms/128f (GPU) | 4.84 | 0.804 | 8.14 | **4.20*** *(4.68 avg)* | **4.20*** | n/a *(poly)* | n/a | **0.715** / — | n/a | n/a | PASS / PASS | **#1 (Best Synth)** |
| | Unsampled Piano v0.2.1 | OSS Eng. SOTA | <0.30 CPU | **4.49** | **0.760** | **7.21** | 5.64* *(5.69 avg)* | 5.64* | n/a *(poly)* | n/a | **0.727** / — | n/a | n/a | PASS / PASS | **#2** |
| | Amphion Piano v6 CPU | Legacy CPU | CPU MT | 4.97 | 0.844 | 8.60 | 4.15* *(4.52 avg)* | 4.15* | n/a *(poly)* | n/a | 0.721 / — | n/a | n/a | PASS / PASS | — |
| **Membranophone: Snare Drum** *(19.15s, 73 hits)* | **Plaits `AnalogSnareDrum`** (`eurorack@f4cfa769`) | OSS Eng. SOTA | 0.0401 (CPU) | 17.42 | 0.993 | 15.81 | 8.51 | 8.51 | **1.000** / **1.1** | +0.983 | **0.665** / 0.522 | n/a | 0.97 / 0.41 | PASS / FAIL (-25 dB) | **#1 (Only w/ Wires)** |
| | **NESS 3D `bassdrum`** (`ness@14c7b47e`, snares-off) | Academic SOTA | 4.2309 (GPU) | 23.75 | 1.086 | 36.98 | 23.68 | 23.68 | **1.000** / 2.9 | +0.810 | 0.269 / 0.058 | n/a | 1.07 / 0.41 | **PASS / PASS** | **#2 (Best 3D Drum)** |
| | **ModalDish `[PERC] 2-Leather`** (`v0.2.2`, snares-off) | OSS Eng. SOTA | 0.1421 (CPU) | 23.58 | 1.205 | 37.63 | 13.69 | 13.69 | **1.000** / 2.0 | +0.180 | 0.486 / 0.000 | n/a | 1.11 / 0.41 | **PASS / PASS** | **#3 (Leather Tom)** |
| | **Pure STK `Mesh2D`** (`stk@6aacd357`, snares-off) | OSS Eng. SOTA | **0.0010** (CPU) | **16.71** | 1.018 | **15.36** | 11.29 | 11.29 | **1.000** / 1.8 | **+0.991** | 0.561 / 0.005 | n/a | 0.86 / 0.41 | FAIL (-18/-15) / PASS | **#4 (Hollow Bongo)** |
| | Amphion `snare_membrane` (`45b3852`) | Amphion Legacy | 0.1001 (CPU) | 19.21 | **0.804** | 24.62 | **3.33** | **3.33** | **1.000** / 1.2 | +0.979 | 0.481 / 0.712 | n/a | 1.89 / 0.41 | PASS / FAIL (-17 dB) | **#5 (Wooden Claves)** |
| **Membranophone: Timpani** *(22.50s Carter March, 56 hits)* | **NESS 3D 4-Kettle** (`ness@14c7b47e`, ext. mics) | Academic SOTA | 12.338 (GPU) | 11.35 | 1.275 | 28.18 | 22.35 | 8.53 *(60–1k)* | **1.000** / 1.7 | +0.672 | 0.288 / 0.471 | 5.8 / 54.2 c | **0.90** / 0.92 | FAIL (-72/-22) / PASS | **#1 (True 3D Kettle)** |
| | **jaxdiffmodal 4-Kettle TM** (`jaxdiffmodal@6980979d`) | Academic SOTA | 0.1212 (CPU) | 12.19 | **0.814** | 34.83 | 37.03 | 9.48 *(60–1k)* | **1.000** / 22.9 | +0.764 | 0.445 / **0.840** | 2.1 / 21.2 c | **0.93** / 0.92 | **PASS / PASS** | **#2 (Darker Low Drum)** |
| | **STK `Mesh2D` 4-Kettle** (`stk@6aacd357`) | OSS Eng. SOTA | **0.0061** (CPU) | 11.69 | 1.023 | 30.71 | 31.21 | 14.95 *(60–1k)* | **1.000** / 36.0 | +0.726 | 0.427 / 0.828 | 11.2 / 53.0 c | 0.97 / 0.92 | **PASS / PASS** | **#3 (Muffled Tom)** |
| | **Faust `pm.djembe`** (`faustlibraries@ed5bc32e`) | OSS Eng. SOTA | 0.0544 (CPU) | **10.35** | 0.999 | **20.63** | **13.04** | **5.41** *(60–1k)* | **1.000** / **0.6** | **+0.917** | **0.501** / 0.706 | **0.9 / 17.0 c** | 2.31 / 0.92 | **PASS / PASS** | **#4 (Dry Hand Drum!)** |
| **Idiophone: Bronze Gong** *(25.50s Static March, 33 hits)* | **ModalDish VST3 `[GONG] 1-Large`** (`v0.2.2`, 1024m) | OSS Eng. SOTA | 0.1886 (CPU) | 11.76 | **1.026** | 24.89 | 18.31 | 18.31 | **1.000** / 31.7 | +0.590 | **0.393** / 0.041 | n/a | 1.11 / 0.98 | **PASS / PASS** | **#1 (Extraordinary!)** |
| | **jaxdiffmodal 144m+20-Airy FvK** (`@6980979d`) | Academic SOTA | 1.9832 (CPU) | 3.50 | 1.156 | **15.25** | **16.02** | **16.02** | 0.939 / 36.7 | +0.379 | 0.327 / **0.588** | n/a | **1.03** / 0.98 | **PASS / PASS** | **#2 (True FvK Bloom!)** |
| | Amphion `bronze_gong` (`45b3852`) | Amphion Legacy | **0.1739** (CPU) | **3.06** | 1.203 | 16.41 | 24.26 | 24.26 | **1.000** / **12.7** | **+0.848** | 0.249 / 0.099 | n/a | 0.98 / 0.98 | **PASS / PASS** | **#3 (Dull Bass Thumps!)** |
| **Idiophone: Marimba** *(28.08s Bach BWV 1007, 128 notes)* | **Faust `pm.marimbaBarModel+ResTube`** (`@ed5bc32e`) | OSS Eng. SOTA | 1.5893 (CPU) | 12.87 | 1.028 | 24.89 | 20.58 | 13.21 *(60–4k)* | **1.000** / 8.4 | +0.140 | 0.617 / **0.828** | **0.8 / 8.9 c** | 0.42 / 1.04 | **PASS / PASS** | **#1 (Warmest Rosewood)** |
| | **Csound 7 Perry Cook `marimba`** (`csound 7.0`) | OSS Eng. SOTA | 0.0235 (CPU) | 17.33 | 1.166 | 28.89 | 26.79 | 16.36 *(60–4k)* | **1.000** / 8.2 | +0.218 | 0.371 / 0.662 | 8.6 / 55.6 c | 1.19 / 1.04 | **PASS / PASS** | **#2 (Crisp Woody)** |
| | **STK `ModalBar` Preset 0** (`stk@6aacd357`) | OSS Eng. SOTA | **0.0200** (CPU) | 12.66 | 1.226 | 25.26 | 13.02 | 8.62 *(60–4k)* | **1.000** / **5.0** | -0.457† | 0.595 / 0.690 | 2.8 / 33.7 c | 1.05 / 1.04 | **PASS / PASS** | **#3 (Woodblock Upper)** |
| | **Csound 7 Bilbao `barmodel`** (`csound 7.0` FDTD) | Academic SOTA | 0.0318 (CPU) | **11.21** | **0.807** | **19.09** | **4.50** | **4.13** *(60–4k)* | **1.000** / 8.4 | **+0.866** | **0.641** / 0.741 | 20.9 / 54.7 c | **0.98** / 1.04 | FAIL (-80/-29) / PASS | **#4 (Glassy Uniform Bar)** |

*\* Concert Piano Oct-10 MAE reports the exact `scripts/eval_piano_acoustics.py` 4-piece mean-band Welch MAE (`4.20 dB` vs `5.64 dB` Unsampled Piano vs `4.15 dB` v6), alongside the per-piece average (`4.68` vs `5.69` vs `4.52 dB`).*  
*† `oss_stk_modalbar` yields negative `Vel. ρ = -0.457` on Bach BWV 1007 because unmodified `stk/rawwaves/marmstk1.raw` carries +8 dB more excitation energy in the G2–C3 bass octave (mean MIDI vel `76.5`, RMS `0.0724`) than in the A3–D4 upper register (mean MIDI vel `88.3`, RMS `0.0291`).*

### Key Gate G10 Lesson — Proxy Metrics Were Fooled on ALL FOUR Percussion Instruments!
Look at the startling pattern across every single percussion family above:
- **Bronze Gong:** Legacy `amphion_bronze_gong` wins MR-STFT (`3.06 dB`), **yet by ear fails catastrophically** — producing dull, muted bass-drum thumps (`-77.9 dB` HF at climax vs master `-32.7 dB`!) because 99% of *Static March*'s energy sits below `300 Hz`. Meanwhile, `ModalDish` (`11.76 dB` MR-STFT) sounds like a thunderous concert tam-tam and `jaxdiffmodal` (`+35.6 dB` climax HF bloom) produces genuine cubic FvK wave-turbulence shimmer!
- **Orchestral Timpani:** `Faust pm.djembe` sweeps EVERY objective metric (`10.35 dB` MR-STFT, `20.63 dB` ERB, `13.04 dB` Oct-10, `0.9¢` median pitch, `+0.917` vel-ρ), **yet by ear is unmistakably a dry woody hand drum/bongo**, whereas Edinburgh NESS 3D GPU (`11.35 dB` MR-STFT) is unmistakably a 3D acoustic concert kettledrum!
- **Concert Marimba:** Csound Bilbao's uniform-bar `barmodel` sweeps MR-STFT (`11.21 dB`), ERB (`19.09 dB`), Oct-10 (`4.50 dB`), and Vel-ρ (`+0.866`), **yet by ear sounds like a glassy uniform bar (`1 : 2.76` partials) without arch-undercut `1 : 4.00` tuning or resonator tubes**, whereas Faust's `marimbaBarModel + marimbaResTube` (`0.8¢ / 8.9¢` pitch) delivers authentic singing rosewood warmth!
- **Concert Snare Drum:** Legacy `amphion_snare_membrane` scores the lowest Oct-10 MAE (`3.33 dB`), **yet by ear is the worst of all five** — monotonous dry wooden claves (`tok-tok-tok`) with an ultrasonic leak (`-17 dB`)!

---

## 2. Unified Benchmark Directory & Schema

Every curated instrument under `benchmarks/` follows one standardized, fully reproducible layout:

```text
benchmarks/
├── eval_acoustics.py                        # Canonical shared evaluator (verifier)
├── _upstream/                               # Gitignored unmodified upstream SOTA repos & binaries
│   ├── bin/{faust, csound, ness-framework, ness-framework-gpu}
│   ├── ness/                                # Edinburgh-Acoustics-and-Audio-Group/ness @ 14c7b47e
│   ├── ModalDish/                           # odoare/ModalDish @ cfa24996 + v0.2.2 VST3 release
│   ├── jaxdiffmodal/                        # rodrigodzf/jaxdiffmodal @ 6980979d
│   ├── faustlibraries/                      # grame-cncm/faustlibraries @ ed5bc32e
│   ├── stk/                                 # thestk/stk @ 6aacd357
│   └── eurorack/                            # pichenettes/eurorack @ f4cfa769 (+ stmlib@e3bd7c9c)
├── keyboard/
│   ├── concert_piano/                       # Verified SMD + Salamander provenance & 233b249 metrics
│   └── golden_233b249/                      # Local RTX 2080 Ti regression anchor
├── membranophones/
│   ├── snare_drum/
│   │   ├── master.wav                       # 48 kHz mono PCM live concert snare solo (19.15 s)
│   │   ├── score.mid + events.txt           # 73 exact strokes (<2 ms verified)
│   │   ├── metadata.json + summary.json     # Master & full upstream baseline provenance + v2 metrics
│   │   ├── baselines/{oss_plaits_snare.cpp, render_ness_dualhead_drum.py,
│   │   │              render_modaldish_leather_vst3.py, oss_stk_mesh2d_pure.cpp}
│   │   ├── renders/{oss_plaits_snare, acad_ness_3d_dualhead_drum,
│   │   │            oss_modaldish_leather_vst3, oss_stk_mesh2d_pure, amphion_snare_membrane}.wav
│   │   └── metrics/*.json
│   └── timpani/                             # 22.50 s Carter March (56 hits, G2/B2/C#3/E3), 4 baselines
└── idiophones/
    ├── bronze_gong/                         # 25.50 s Static March (33 hits, pp->ff bloom->pp), 3 baselines
    └── marimba/                             # 28.08 s Bach BWV 1007 Prelude (128 notes, G2-D4), 4 baselines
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

### 4.1 Genuine Solo Concert Master & Verified Time-Aligned MIDI
- **Master Source:** `SYMPHONIC SNARE SOLO.wav` by `tubbers` ([Freesound #454682](https://freesound.org/people/tubbers/sounds/454682/)), live recording of Eric Starr's concert snare solo etude performed on a real **Majestic symphonic snare drum** at ~100 BPM (CC0 1.0 Public Domain).
- **Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/master.wav)):** Continuous **19.15 s** musical solo phrase (`48 kHz` mono 16-bit PCM; peak `-1.00 dBFS`, RMS `-21.38 dBFS`, crest `20.38 dB`, dynamic range P95/P05 `44.07 dB`, SHA-256 `f4a81a613ae70e78...`). Features crisp rudimental accents, 16th-note runs, flams, and an expressive **18.6 dB pianissimo echo passage** (`12.11–13.90 s`).
- **Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/score.mid)):** **73 strokes** (GM Ch. 10, note 38, velocities `32..124`), verified by `eval_acoustics.py` self-check at `73/73` (`1.000` recall, `5.7 ms` onset MAE, `vel_rho = +0.728`).

### 4.2 Unmodified Upstream SOTA Baselines & Honest Ecosystem Gap
> **Candid Upstream Gap Notice:** A thorough audit of open-source physical-modeling codebases revealed that **NO public open-source FDTD/modal repository ships Bilbao & Torin's (*JASA* 2015) unilateral 16-wire snare-bed model**: `Edinburgh-Acoustics-and-Audio-Group/ness` v0.1.1 ships Stefan Bilbao's 3D dual-head airbox drum (`bassdrum`) *without* snare wires, `odoare/ModalDish` v0.2.2 ships a leather membrane (`[PERC] 2-Leather.xml`) *without* snare wires, and `thestk/stk` `Mesh2D` is a pure 2D waveguide membrane *without* snare wires. Only **`pichenettes/eurorack` (Mutable Instruments Plaits `AnalogSnareDrum`)** provides an unmodified upstream open-source snare model including snare-wire noise. Rather than forging a hand-coded snare bed onto STK or NESS, we run all four unmodified upstream engines and report this ecosystem gap candidly.

1. **OSS Engineering SOTA (Dedicated Snare) — Mutable Instruments Plaits `AnalogSnareDrum`** ([`oss_plaits_snare.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/oss_plaits_snare.cpp)):
   - **Upstream:** `https://github.com/pichenettes/eurorack` @ `f4cfa7697095a28d292bff758beb51deb49b5a86` (`stmlib` @ `e3bd7c9cc00e4364166f9905c0509b6ffd0535ec`, MIT C++).
   - **Engine:** 4-voice polyphonic unmodified `plaits::AnalogSnareDrum` (5-mode resonant shell + bandpass-filtered snare-wire excitation, concert snare `f0 = 205 Hz`). **RTF = `0.0401` (CPU).**
2. **Academic SOTA (3D Dual-Head Coupled Drum, Snares-Off) — Edinburgh NESS 3D GPU `bassdrum`** ([`render_ness_dualhead_drum.py`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/render_ness_dualhead_drum.py)):
   - **Upstream:** `https://github.com/Edinburgh-Acoustics-and-Audio-Group/ness` @ `14c7b47e4cb32eda09bc75ad938cff90d5ff245b` (v0.1.1, MIT C++/CUDA, unmodified `ness-framework-gpu`).
   - **Engine:** `MultiPlate3D` `bassdrum` — 14-inch snare geometry (`R = 0.178 m, H_shell = 0.15 m`, dual circular coupled Mylar membranes `drumtop` + `drumbottom`, `T = 2600 N/m`, embedded in a `0.56 × 0.56 × 0.42 m` 3D `AirboxIndexed`) run at `SR = 16000 Hz` (`-linear -iterinv 4 -max_threads 1`) with external top/bottom virtual microphones (`z = ±0.82` in `[-1, 1]` box coordinates). **RTF = `4.2309` (RTX 2080 Ti GPU, `81.02 s` for `19.15 s`).**
3. **OSS Engineering SOTA (FEM Modal Head, Snares-Off) — Olivier Doaré `ModalDish` v0.2.2 VST3** ([`render_modaldish_leather_vst3.py`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/render_modaldish_leather_vst3.py)):
   - **Upstream:** `https://github.com/odoare/ModalDish` @ `cfa2499689cb142381582103b765b1f4d69faffe` (official Linux `ModalDish Instrument.vst3` v0.2.2 + `Source/Presets/[PERC] 2-Leather.xml` at `f1 = 205 Hz` via `pedalboard 0.9.26`). **RTF = `0.1421` (CPU).**
4. **OSS Engineering SOTA (Pure Waveguide Mesh, Snares-Off) — Pure STK `Mesh2D`** ([`oss_stk_mesh2d_pure.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/snare_drum/baselines/oss_stk_mesh2d_pure.cpp)):
   - **Upstream:** `https://github.com/thestk/stk` @ `6aacd357d76250bb7da2b1ddf675651828784bbc` (pure unmodified `stk::Mesh2D` `11×10` tuned to `210 Hz` via sub-rate cubic Hermite interpolation, **zero** custom snare bed). **RTF = `0.0010` (CPU).**
5. **Amphion Existing Engine (`amphion_snare_membrane`, HEAD `45b3852`)**: Rendered via `target/release/amphion render-midi --archetype snare_membrane --backend simd`. **RTF = `0.1001` (CPU).**

### 4.3 Brutally Honest Direct Auditory Review (Gate G10)
- **`master.wav`:** Razor-crisp symphonic concert snare drum — shimmering metal wire sizzle dancing over a snappy woody/pitched shell, vivid dynamic shading across all 73 strokes, delicate brush-like whisper on the `12–14 s` pianissimo echo, natural room tail.
- **#1 `oss_plaits_snare.wav` (`MR=17.42 dB, ERB=15.81 dB, Oct=8.51 dB, rChr=0.665, Vel-ρ=+0.983, US=FAIL -24.8 dB`):** The **only** baseline that actually sounds like a snare drum (both shell body and snare-wire burst, crisp 73-hit phrasing, authentic `12–14 s` pianissimo echo). **Brutal critique:** Unmistakably sounds like an **analog drum machine / Roland 808-style synthesized snare** — fixed hollow metallic-ping shell tone (`pok-tsh`) paired with static high-passed white-noise hiss (whose bright tail leaks slightly past 16 kHz, failing US `-30 dB` at `-24.8 dB`), lacking organic nonlinear wire rattle against a vibrating resonant head.
- **#2 `acad_ness_3d_dualhead_drum.wav` (`MR=23.75 dB, ERB=36.98 dB, Oct=23.68 dB, Vel-ρ=+0.810, DC/US=PASS -74/-63/-81 dB`):** **Most realistic physical drum membrane & 3D shell body by a huge margin.** With external top/bottom mics (`z = ±0.82`), it sounds like an authentic, super-clean **concert snare drum with the snares switched OFF (field drum / concert tom)** — genuine dual-head air coupling, clean stick dynamics, zero DC/ultrasonic artifacts. **Brutal critique:** Completely lacks snare wire sizzle (`-39 to -52 dB` deficit above `4 kHz`), because upstream NESS v0.1.1 omits Bilbao–Torin's unilateral snare-wire extension.
- **#3 `oss_modaldish_leather_vst3.wav` (`MR=23.58 dB, Oct=13.69 dB, DC/US=PASS`):** Clean, punchy pitched **leather conga/bongo head** (`f1 = 205 Hz`), completely missing snare wires and noticeably compressed dynamics (`Vel-ρ = +0.180`).
- **#4 `oss_stk_mesh2d_pure.wav` (`MR=16.71 dB, ERB=15.36 dB, Vel-ρ=+0.991, DC=FAIL -17.6/-14.8 dB`):** Dry, hollow **wooden tom / bongo taps (`tok-tok-tok`)**, zero snare wires, plus genuine unipolar waveguide DC bias (`-17.6 dB`).
- **#5 `amphion_snare_membrane.wav` (`MR=19.21 dB, Oct=3.33 dB, US=FAIL -16.8 dB`):** **Worst by ear despite scoring the lowest Oct-10 MAE (`3.33 dB`)!** Sounds like **monotonous dry wooden claves / hollow rim-clicks** with zero snare wire buzz and unfiltered ultrasonic hiss (`-16.8 dB`).

---

## 5. Membranophone 2: Orchestral Timpani (`benchmarks/membranophones/timpani/`)

### 5.1 Genuine Solo Concert Master & Verified Time-Aligned MIDI
- **Master Source:** **Elliott Carter — *Eight Pieces for Four Timpani: VIII. March***, solo concert timpani performance by **Jenny Marasti** ([YouTube `JoZ0AL_1Nvs`](https://www.youtube.com/watch?v=JoZ0AL_1Nvs), continuous excerpt `4.20–26.70 s`).
- **Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/master.wav)):** Continuous **22.50 s** solo repertoire performance (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-22.14 dBFS`, crest `21.14 dB`, SHA-256 `2991baf33ec0b026...`). Crisp articulated Carter March phrasing across 4 concert kettles (`G2, B2, C#3, E3`), lively dynamic accents, and glowing baffled-kettle harmonic resonance.
- **Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/score.mid)):** **56 discrete strokes** across all 4 kettles (`G2=43 [20], B2=47 [8], C#3=49 [19], E3=52 [9]`, vel `45..120`), aligned via `300 Hz` HP mallet-transient backtracking + pre/post 3-partial baffled-kettle template matching. Verified by `eval_acoustics.py` self-check: **`56/56` (`1.000` recall), `vel_rho = +0.864`, `score_chroma = 0.710`**.

### 5.2 Unmodified Upstream SOTA Baselines
1. **Academic SOTA (3D FDTD Airbox + Cylindrical Shell + Circular Membrane) — Edinburgh NESS 3D GPU 4-Kettle** ([`render_ness_3d_timpani.py`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/render_ness_3d_timpani.py)):
   - **Upstream:** `https://github.com/Edinburgh-Acoustics-and-Audio-Group/ness` @ `14c7b47e` (`ness-framework-gpu` CUDA, `SR = 8000 Hz`, `-linear -iterinv 4`).
   - **Engine:** 4 separate 3D `AirboxIndexed` + `drumshell` + circular `PlateEmbedded` membranes (`R = 0.40, 0.36, 0.33, 0.29 m`), each auto-calibrated via 0.40 s NESS probes to within **`±2.5 cents`** of concert pitch (`G2: 98.14 Hz`, `B2: 123.54 Hz`, `C#3: 138.43 Hz`, `E3: 164.79 Hz`), recorded with external overhead stereo microphones (`z = +0.86` in `[-1, 1]` box coords). **RTF = `12.338` (RTX 2080 Ti GPU, `277.59 s` for 4 × `22.5 s`).**
2. **Academic SOTA (Nonlinear Modal Membrane) — `rodrigodzf/jaxdiffmodal` 4-Kettle Tension-Modulated Membrane** ([`render_jaxdiffmodal_timpani.py`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/render_jaxdiffmodal_timpani.py)):
   - **Upstream:** `https://github.com/rodrigodzf/jaxdiffmodal` @ `6980979d` (`jax 0.12.2`).
   - **Engine:** Unmodified `jaxdiffmodal.ftm.Membrane` + `make_tm_nl_fn` (Berger tension-modulated geometric nonlinearity) + `solve_sv_one_step` across all 4 kettles (`98.00 / 123.47 / 138.59 / 164.81 Hz`). **RTF = `0.1212` (CPU, `2.73 s` for `22.5 s`).**
3. **OSS Engineering SOTA — STK `Mesh2D` 4-Kettle** ([`oss_stk_mesh2d.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/oss_stk_mesh2d.cpp)):
   - **Upstream:** `https://github.com/thestk/stk` @ `6aacd357` (4 persistent `11×10` `stk::Mesh2D` instances calibrated to `G2/B2/C#3/E3` via sub-rate cubic Hermite interpolation). **RTF = `0.0061` (CPU).**
4. **OSS Engineering SOTA — Faust `pm.djembe`** ([`oss_faust_djembe.dsp`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/oss_faust_djembe.dsp) + [`oss_faust_djembe_driver.cpp`](file:///home/lyk/code/amphion/benchmarks/membranophones/timpani/baselines/oss_faust_djembe_driver.cpp)):
   - **Upstream:** `FAUST 2.95.5` + `https://github.com/grame-cncm/faustlibraries` @ `ed5bc32e` (`physmodels.lib`: `pm.djembe`, the closest modal membranophone in `faustlibraries`). **RTF = `0.0544` (CPU).**

### 5.3 Brutally Honest Direct Auditory Review (Gate G10)
- **`master.wav`:** Crisp, commanding, articulated orchestral concert timpani solo — bright woody-felt Carter March attack snap, unmistakable `1 : 1.5 : 2.0 : 2.46` baffled-kettle harmonic pitch clarity across all four kettles, lively hall ambiance.
- **#1 `acad_ness_3d_timpani.wav` (`MR=11.35 dB, In-Band 60–1k Oct=8.53 dB, Pitch=5.8/54.2¢, Bloom=0.90/0.92, Onset=1.000/1.7ms, DC=FAIL -72/-22 dB`):** **Unmistakably the #1 most realistic orchestral timpani baseline by ear!** Moving the overhead mics outside the kettle (`z = +0.86`) and calibrating `(1,1)` fundamentals within `±2.5¢` produces authentic 3D acoustic kettledrum tone, matching the core `120–500 Hz` voice band within `-1.3` to `-3.4 dB`! **Brutal critique:** Carries `+12.1 dB` excess `60–120 Hz` sub-boom and `-22.0 dB` subsonic `<20 Hz` airbox pressurization (failing the strict `-25 dB` subsonic gate by `3 dB`) because NESS models an open-bottom cylindrical shell inside a small rigid 3D box rather than a sealed parabolic copper bowl in a concert hall, and rolls off steeply above `1 kHz` (`-28 to -40 dB`) due to `SR = 8000 Hz` (`4 kHz` Nyquist) + soft `6.5 ms` strike pulse vs Jenny Marasti's crisp Carter March sticks.
- **#2 `acad_jaxdiffmodal_timpani.wav` (`MR=12.19 dB, SC=0.814, In-Band Oct=9.48 dB, sChr=0.840, Pitch=2.1/21.2¢, DC/US=PASS`):** Clean, resonant, dead-on pitched low drums (`2.1¢` median error!) with audible Berger tension stiffening and fast CPU speed (`0.121` RTF). **Brutal critique:** Noticeably darker, drier, and more sub-bass-heavy than concert timpani because `jaxdiffmodal.ftm.Membrane` models an unbaffled rectangular membrane without a hemispherical kettle air cavity or acoustic radiation high-pass.
- **#3 `oss_stk_mesh2d.wav` (`MR=11.69 dB, In-Band Oct=14.95 dB, sChr=0.828, Pitch=11.2/53.0¢, DC/US=PASS`):** Blazingly fast (`0.0061` RTF) and correctly pitched, **but candidly muffled, hollow, and tom-like**: the `11×10` rectilinear mesh dispersion lacks baffled circular `1 : 1.5 : 2.0` partials and suffers sluggish onset attack (`36.0 ms` MAE).
- **#4 `oss_faust_djembe.wav` (`MR=10.35 dB, ERB=20.63 dB, Oct=13.04 dB, In-Band=5.41 dB, Vel-ρ=+0.917, Pitch=0.9/17.0¢`):** **Classic Gate G10 warning!** Sweeps EVERY scalar metric, **yet by ear is blatantly a tight, dry woody hand drum / djembe / bongo** (`pok-puk-pak`), completely lacking kettle resonance and orchestral timpani sustain (honest coverage gap in upstream `faustlibraries`).

---

## 6. Idiophone 1: Bronze Gong / Orchestral Tam-Tam (`benchmarks/idiophones/bronze_gong/`)

### 6.1 Genuine Solo Concert Master & Verified Time-Aligned MIDI
- **Master Source:** **Ian Fisher — *Static March***, original solo musical composition for orchestral bronze tam-tam ([YouTube `vw4PEyucS40`](https://www.youtube.com/watch?v=vw4PEyucS40), continuous excerpt `0.00–25.50 s`).
- **Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/master.wav)):** Continuous **25.50 s** dramatic solo tam-tam arc (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-23.77 dBFS`, crest `22.77 dB`, SHA-256 `b848fd37a03aeb00...`). Opens from silence with hushed `pp` low-mode pulses (`1–5 s`: `1.5–10 kHz` vs `30–300 Hz` = `-57.8 dB`), swells through a tense crescendo into a colossal `ff` nonlinear bronze crash bloom (`16.4–20.5 s`: `HI–LO = -32.7 dB`, **`+25.1 dB` relative / `+42.3 dB` absolute `1.5–10 kHz` nonlinear bloom**), and dissolves into a resonant `pp` coda.
- **Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/score.mid)):** **33 musical strikes** (MIDI 36, vel `24..124`) capturing the full `pp → ff bloom → pp` dynamic arc (`33/33` = `1.000` recall, `vel_rho = +0.808` self-check).

### 6.2 Unmodified Upstream SOTA Baselines & Amphion Legacy Engine
1. **OSS Engineering SOTA — Olivier Doaré `ModalDish` v0.2.2 VST3 (`[GONG] 1-Large.xml`)** ([`render_modaldish_vst3.py`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/baselines/render_modaldish_vst3.py)):
   - **Upstream:** `https://github.com/odoare/ModalDish` @ `cfa24996` (unmodified Linux `ModalDish Instrument.vst3` v0.2.2 hosted headlessly via `pedalboard 0.9.26`, injected via JUCE custom base64 `raw_state` with official factory preset `Source/Presets/[GONG] 1-Large.xml` — **1,024 pre-computed FEM + Berry tail modes**, Berger dynamic stiffening, 8-band cubic cascade shimmer — tuned to `base_freq_hz = 42.0 Hz`). **RTF = `0.1886` (CPU, `4.81 s` for `25.5 s`).**
2. **Academic SOTA — `rodrigodzf/jaxdiffmodal` 144-Mode + 20-Airy-Mode Föppl–von Kármán Plate** ([`render_jaxdiffmodal_vkplate.py`](file:///home/lyk/code/amphion/benchmarks/idiophones/bronze_gong/baselines/render_jaxdiffmodal_vkplate.py)):
   - **Upstream:** `https://github.com/rodrigodzf/jaxdiffmodal` @ `6980979d` + `https://github.com/Nemus-Project/magpie-python` @ `9779bbd9` (`nemus-magpie 0.0.5`, `jax 0.12.2`).
   - **Engine:** Unmodified `jaxdiffmodal.ftm.Plate` + exact Airy stress Galerkin coupling tensor `H1` (`20 × 144 × 144`, computed in `33.7 s`) integrated with unmodified `solve_sv_one_step` + `make_vk_nl_fn` (`f1 = 32 Hz .. 3.2 kHz`, soft beater exciting only low modes so 100% of upper shimmer emerges from genuine cubic FvK wave turbulence). **RTF = `1.9832` (CPU, `50.57 s` for `25.5 s`).**
3. **Amphion Existing Engine (`amphion_bronze_gong`, HEAD `45b3852`)**: Rendered via `target/release/amphion render-midi --archetype bronze_gong --backend simd --tail-seconds 2.0`. **RTF = `0.1739` (CPU).**

### 6.3 Climax Nonlinear Bloom Diagnostics & Brutally Honest Direct Auditory Review (Gate G10)

Because *Static March* spans 33 pulses (mostly `pp`), per-strike averaged `hf_bloom_db` dilutes the `ff` climax. Measuring `1.5–10 kHz` vs `30–300 Hz` power directly between the `pp` opening (`1–5 s`) and the `ff` climax (`16.4–20.5 s`) reveals the true nonlinear physics:

| System | `pp` (1–5 s) `HI−LO` (dB) | `ff` (16.4–20.5 s) `HI−LO` (dB) | Absolute HF Surge (`ΔHF`, dB) | **Relative Nonlinear Bloom (`Δ(HI−LO)`, dB)** |
|---|---:|---:|---:|---:|
| **`master.wav` (Ian Fisher *Static March*)** | `-57.8` | `-32.7` | `+42.3` | **`+25.1 dB`** |
| **`acad_jaxdiffmodal_vkplate` (144m+20-Airy FvK)** | **`-57.3`** *(0.5 dB match!)* | `-21.6` | **`+60.2`** | **`+35.6 dB`** |
| **`oss_modaldish_vst3` (`[GONG] 1-Large` 1024m)** | `-12.0` | `-1.3` | `+21.0` | **`+10.8 dB`** |
| **`amphion_bronze_gong` (legacy `45b3852`)** | `-87.5` *(dead)* | `-77.9` *(dead)* | `+13.3` | `+9.6 dB` *(buried at `-78 dB`)* |

- **`master.wav`:** Atmospheric, deeply physical orchestral tam-tam — ominous low bronze throbbing in `pp`, swelling organically into an enveloping, roaring metallic shimmer wave at `16.4–19.5 s` before fading peacefully.
- **#1 `oss_modaldish_vst3.wav` (`MR=11.76 dB, SC=1.026, Oct=18.31 dB, rChr=0.393, DC/US=PASS`):** **EXTRAORDINARY — by far the most jaw-droppingly realistic percussion synthesizer in this entire study!** Deep, dark bronze rumble on `pp`, organic swell through the crescendo, and a colossal, lush, roaring chaotic bronze tam-tam crash at the `16–20 s` climax with gorgeous natural decay and stereo depth. **Brutal critique:** Significantly brighter across `1.5–10 kHz` (`-12 dB` even in `pp` vs master `-57.8 dB`), inflating its MR-STFT (`11.76 dB`) against Ian Fisher's darker, more distant miking.
- **#2 `acad_jaxdiffmodal_vkplate.wav` (`MR=3.50 dB, ERB=15.25 dB, Oct=16.02 dB, sChr=0.588, DC/US=PASS`):** **Authentic first-principles nonlinear FvK wave turbulence!** Matches the real tam-tam's `pp` low-mode balance to `0.5 dB` (`-57.3` vs `-57.8 dB`), remains calm and linear throughout the quiet opening, and then **explodes at the `16.4 s` `ff` climax** (`+35.6 dB` relative / `+60.2 dB` absolute HF surge!) into genuine broadband metallic shimmer! **Brutal critique:** With 144 modes (`<= 3.2 kHz`) on CPU (`RTF = 1.98`), the shimmer ceiling is slightly lower/grainier than ModalDish's 1,024-mode FEM+Berry cloud and misses 2 quietest `pp` onsets (`0.939` recall).
- **#3 `amphion_bronze_gong.wav` (`MR=3.06 dB, ERB=16.41 dB, Oct=24.26 dB, Vel-ρ=+0.848, DC/US=PASS`):** **BRUTALLY POOR — total Gate G10 failure despite winning MR-STFT (`3.06 dB`)!** Sounds like **dull, muted booming bass-drum thumps (`boom-boom-boom`)** from start to finish with practically ZERO metallic shimmer (`-77.9 dB` HF even at `vel = 124`!). Directly validates replacing legacy `gong.rs` with Wave-2's 256–512 mode CubeCL `AiryFvkShellKernel`!

---

## 7. Idiophone 2: Concert Marimba (`benchmarks/idiophones/marimba/`)

### 7.1 Genuine Solo Concert Master & Verified Time-Aligned MIDI
- **Master Source:** **J. S. Bach — *Cello Suite No. 1 in G Major, BWV 1007: I. Prélude*** (bars 1–8), arranged and performed solo on a 5-octave concert rosewood marimba by **Pius Cheung** ([YouTube `NwdLsiy9oG4`](https://www.youtube.com/watch?v=NwdLsiy9oG4), continuous excerpt `2.80–30.88 s`).
- **Audio Audit ([`master.wav`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/master.wav)):** Continuous **28.08 s** solo concert performance (`48 kHz` stereo 16-bit PCM; peak `-1.00 dBFS`, RMS `-15.55 dBFS`, crest `14.55 dB`, SHA-256 `b407a06c4774472e...`). Pristine concert rosewood warmth across the low-mid register (`G2–D4`), singing tuned resonator-tube sustain, expressive rubato, and hall bloom.
- **Score ([`score.mid`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/score.mid)):** **128 exact Bach 16th notes** (`G2=40`..`D4=62`, vel `56..112`), aligned via 5 ms pitch+overtone DP score follower with transient backtracking. Verified by `eval_acoustics.py` self-check: **`128/128` (`1.000` recall), `score_chroma = 0.890`, `8.8¢` median pitch error, `vel_rho = +0.627`**.

### 7.2 Unmodified Upstream SOTA Baselines
1. **OSS Engineering SOTA — Faust 2.95.5 + `faustlibraries` `physmodels.lib` Marimba** ([`oss_faust_marimba.dsp`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/oss_faust_marimba.dsp) + [`oss_faust_marimba_driver.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/oss_faust_marimba_driver.cpp)):
   - **Upstream:** `FAUST 2.95.5` + `https://github.com/grame-cncm/faustlibraries` @ `ed5bc32e` (`physmodels.lib`).
   - **Engine:** 8-voice polyphonic compiled Faust DSP invoking unmodified upstream `pm.strikeModel(10, 3200, sharp, gain, trig) : pm.marimbaBarModel(freq, pos, 0.65, 0.99, 8.0) : pm.marimbaResTube(pm.f2l(freq))` (bypassing default `pm.marimba`'s hardcoded `maxT60 = 0.1 s` clackiness while staying 100% unmodified upstream `physmodels.lib`!). **RTF = `1.5893` (CPU, 8-voice single-thread).**
2. **OSS Engineering SOTA — Csound 7.0 Perry Cook `marimba` Opcode** ([`render_csound_marimba.py`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/render_csound_marimba.py)):
   - **Upstream:** `Csound 7.0.0-beta.10` (double samples) `marimba` opcode driven by official `thestk/stk@6aacd357` `rawwaves/marmstk1.raw`. **RTF = `0.0235` (CPU).**
3. **OSS Engineering SOTA — STK `ModalBar` Preset 0** ([`oss_stk_modalbar.cpp`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/oss_stk_modalbar.cpp)):
   - **Upstream:** `https://github.com/thestk/stk` @ `6aacd357` (`stk::ModalBar` Preset 0 = Marimba + `rawwaves/marmstk1.raw`, 8-voice polyphonic, 44.1→48 kHz rate-adapted radii). **RTF = `0.0200` (CPU).**
4. **Academic SOTA — Csound 7.0 Stefan Bilbao `barmodel` 1D Euler–Bernoulli FDTD Bar** ([`render_csound_marimba.py`](file:///home/lyk/code/amphion/benchmarks/idiophones/marimba/baselines/render_csound_marimba.py)):
   - **Upstream:** `Csound 7.0.0-beta.10` `barmodel` opcode (Stefan Bilbao's 1D free-free stiff Euler–Bernoulli FDTD bar, `kbcL=3, kbcR=3`, stiffness calibrated post-`dcblock2` at exact `k_per_hz = 0.310161` -> A440). **RTF = `0.0318` (CPU).**

### 7.3 Brutally Honest Direct Auditory Review (Gate G10)
- **`master.wav`:** Glorious 5-octave concert rosewood marimba — velvety soft yarn attack, deep singing low G2–D3 fundamentals boosted by brass/aluminum resonator tubes, natural `1 : 4.00` double-octave glow, lush concert-hall resonance.
- **#1 `oss_faust_marimba.wav` (`MR=12.87 dB, ERB=24.89 dB, In-Band Oct=13.21 dB, sChr=0.828, Pitch=0.8/8.9¢, DC/US=PASS`):** **Best-sounding concert marimba baseline by ear!** Warm, singing rosewood tone across all 128 Bach notes with dead-on concert intonation (`0.8¢` median / `8.9¢` p90!) and genuine resonator-tube fundamental warmth. **Brutal critique:** Slightly narrower dynamic contrast (`Vel-ρ = +0.140`), drier than Pius Cheung's concert hall, and heavy single-thread CPU cost (`RTF = 1.589` across 8 always-ticking Faust modal+waveguide voices).
- **#2 `oss_csound_cook_marimba.wav` (`MR=17.33 dB, In-Band Oct=16.36 dB, Pitch=8.6/55.6¢, DC/US=PASS`):** Unmistakably realistic woody marimba with super-fast rendering (`0.0235` RTF) and crisp musical articulation. **Brutal critique:** Audibly brighter, drier, and slightly thinner in the low G2–C3 bass register than Faust and Pius Cheung's concert rosewood sound.
- **#3 `oss_stk_modalbar.wav` (`MR=12.66 dB, In-Band Oct=8.62 dB, Pitch=2.8/33.7¢, Vel-ρ=-0.457, DC/US=PASS`):** Musical, accurate Bach notes at tiny CPU cost (`0.0200` RTF) with a pleasant woody attack. **Brutal critique:** Upper bars (`A3–D4`) sound noticeably drier/woodblock-like, and unmodified `marmstk1.raw` creates an `+8 dB` bass-over-treble loudness tilt that inverts velocity correlation (`Vel-ρ = -0.457`).
- **#4 `acad_csound_bilbao_barmodel.wav` (`MR=11.21 dB, SC=0.807, ERB=19.09 dB, Oct=4.50 dB, In-Band=4.13 dB, Vel-ρ=+0.866, DC=FAIL -80/-29 dB`):** **Textbook Gate G10 surprise!** Sweeps MR-STFT, SC, ERB, Oct-10 (`4.50 dB`!), rChr (`0.641`), and Vel-ρ (`+0.866`) at `0.0318` RTF, **yet by ear is the least marimba-like of the four**: because Bilbao's upstream `barmodel` simulates a **uniform** 1D Euler–Bernoulli bar (`1 : 2.76 : 5.40` inharmonic partials, zero arch undercut, zero resonator tube), it produces a warm, slightly glassy/vibe-like metallic-wooden bar tone (plus `-28.8 dB` subsonic rigid-body drift failing the `-25 dB`? / `-30 dB` subsonic gate) rather than an arch-undercut `1 : 4.00` concert rosewood marimba!

---

## 8. Concrete Wave-2 Targets for Amphion (Beat Every Real Upstream Baseline By Ear & On Metrics)

To beat **both** unmodified Open-Source Engineering SOTA and Academic SOTA across all 5 instruments inside Amphion's unified `PLIM-SAV-PH` + `CubeCL 0.11.4` narrow waist (preserving all `233b249` Piano invariants while passing Gates G1–G10):

1. **Concert Piano (Wave-2B — Landed in `6b6bb7e`):** Preserves `233b249` parity (`4.20 dB` SMD 10-band Welch MAE, `0.00073 dB` showcase parity, `< 1e-12` Hamiltonian drift) inside `amphion-core::instruments::keyboard` + `amphion-gpu` async pipelined CubeCL (`p99.9 < 0.25 ms`).
2. **Concert Snare Drum (Wave-2C):** **Massive opportunity to crush EVERY open-source baseline!** Because zero upstream open-source physics engines ship Bilbao–Torin's unilateral snare bed (leaving analog 808-like Plaits as #1 and snares-off NESS 3D as #2), Amphion's bidirectional batter `ModalBank` $\leftrightarrow$ `HelmholtzCavityPort` $\leftrightarrow$ resonant `ModalBank` + `UnilateralBarrierBedSav` (16–24 band-limited helical snare wires `< 16 kHz`) + CMA-ES `PhysicalCalibrator` can easily beat Plaits (`< 15 dB` MR-STFT, `< 14 dB` ERB-24, `< 5 dB` Oct-10, `DC/US = PASS`) AND beat **every** baseline decisively by ear with true organic acoustic snare-wire buzz and pianissimo sensitivity!
3. **Orchestral Timpani (Wave-2C):** Beat NESS 3D GPU's `12.34` GPU RTF by **>150×** (`< 0.08` CPU/GPU RTF) while surpassing its Gate G10 realism: implement 4-kettle baffled circular `ModalBank` (`1 : 1.50 : 1.99 : 2.46` air-loaded partials) + `HelmholtzCavityPort` closed parabolic kettle + `MalletContactSav` (crisp Carter March bamboo/felt transient preserving `1–4 kHz` snap without NESS's `-22 dB` rigid-box subsonic boom) + `UnitaryFdnBank` hall air — target: `< 10 dB` MR-STFT, `< 7 dB` in-band `60–1k` Oct MAE, `<= 5¢` median pitch, `DC/US = PASS`, #1 by ear!
4. **Bronze Gong / Tam-Tam (Wave-2C):** Replace legacy `gong.rs`'s dull bass-drum thumps (`-77.9 dB` HF at climax) with `amphion-gpu`'s landed **`AiryFvkShellKernel`** (256–512 coupled shallow-shell modes, 64 Airy modes, `p50 = 0.86–1.18 ms/128f` on RTX 2080 Ti — **>100× faster than `jaxdiffmodal` CPU!**) — target: combine `jaxdiffmodal`'s exact `pp` low-mode fidelity (`-57 dB`) and true first-principles cubic FvK climax bloom (`+20 to +30 dB`) with `ModalDish`'s lush 1,024-mode stereo roar (`< 8 dB` MR-STFT, `< 14 dB` Oct-10, `DC/US = PASS`, matching or surpassing `ModalDish` by ear)!
5. **Concert Marimba (Wave-2C):** Implement arch-undercut `ModalBank` (`1 : 4.00 : 10.0` rosewood tuning) + `MalletContactSav` (yarn mallet) + bidirectional `DiracJunction` $\leftrightarrow$ `HelmholtzCavityPort` quarter-wave resonator tube + `UnitaryFdnBank` hall air — target: beat `Faust pm.marimba` in both warmth and speed (`< 0.03` SIMD RTF — **50× faster than Faust 8-voice!**), `<= 5¢` p90 pitch, `Vel-ρ > +0.60`, `< 10 dB` MR-STFT, `< 8 dB` in-band Oct MAE, `DC/US = PASS`, #1 by ear!

---

## 9. Engineering Lessons, Pitfalls & Protocol Enforcement Record

1. **Incident & Remediation — Ripping Out Hand-Rolled `.cpp` Toys & Stitched Masters (`docs/benchmark_protocol.md`):**
   - An earlier iteration hand-coded 4 from-scratch `.cpp` physics approximations (`acad_chaigne_bar_fdtd.cpp`, `acad_ducceschi_vkplate_sav.cpp`, `acad_bilbao_torin_snare_fdtd.cpp`, `acad_rhaouti_bilbao_timpani.cpp`) plus two hand-bolted wrappers (`oss_modaldish_plate.cpp`, `oss_stk_mesh2d_snare.cpp`) and used stitched isolated single-note University of Iowa / Wikimedia recordings for Marimba, Timpani, and Bronze Gong. Direct coordinator listening (#57) immediately caught that the hand-rolled toys sounded terrible (electronic sine-bloop, church bell/laser, wooden bongo taps, sub-bass sine drone).
   - **Fix Applied:** Every single hand-rolled `.cpp` toy was permanently deleted and replaced with **100% unmodified upstream repositories** (`ness`, `ModalDish` v0.2.2 VST3, `jaxdiffmodal` + `magpie-python`, `faust` + `faustlibraries`, `Csound 7`, `thestk/stk`, `pichenettes/eurorack`), and all three stitched masters were replaced with genuine continuous concert solo repertoire performances (Bach BWV 1007 Marimba, Elliott Carter Timpani March, Ian Fisher *Static March* Tam-Tam).
2. **Real-World Upstream Integration Traps Caught & Resolved Without Patching Upstream Code:**
   - **Edinburgh NESS `WorkerThread` pthread deadlock on `bassdrum`:** Upstream NESS v0.1.1 deadlocks inside `WorkerThread::setGo()` on modern Linux glibc/GCC-14 whenever `parallelTasks.size() > 1` (e.g., dual-head `bassdrum` has 2 membranes). Passing NESS's own CLI flag **`-max_threads 1`** bypasses the deadlocking CPU worker pool while still executing `AirboxIndexed` and embeddings on CUDA GPU (`19.15 s` at `16 kHz` in `81.0 s` instead of hanging indefinitely!).
   - **Edinburgh NESS `InstrumentParserMP3D::adjustPos()` coordinate trap (MASSIVE catch!):** `airbox_output x y z` maps coordinates from `[-1, +1]` to `[0, 1]` of the airbox (`(x + 1)/2`), NOT physical meters! Passing meter values (`z = ±0.16` on Snare, `z = 0.24` on Timpani) accidentally placed the virtual microphones **INSIDE the sealed drum shell**, creating a `+0.54` DC static-pressure ramp (`SC = 63.87`, `DC = -0.4 dB`) on `bassdrum` and boxy sub-boom on Timpani. Moving the mics outside the shells (`z = ±0.82` on Snare, `z = +0.86` on Timpani) eliminated the DC ramp completely (`DC = -73.9 dB`, `SC = 1.086`) and transformed Timpani into unmistakable open-air 3D kettledrums!
   - **Edinburgh NESS single-output filename rule & `(2,1)` fifth calibration hijack:** With only 1 `airbox_output`, NESS omits the `-mix` suffix (`<out>.wav` instead of `<out>-mix.wav`); declaring stereo pairs ensures `<out>-mix.wav` deterministically. Meanwhile, once Timpani mics moved outside the kettle, dipole `(2,1)` fifth radiation (`1.5× f0`) exceeded `(1,1)` in `[0.60, 1.55] * f0`, hijacking B2/C#3 auto-calibration until narrowed to `[0.80, 1.22] * f0` (yielding exact `±2.5¢` tuning on all 4 kettles!).
   - **`ModalDish` v0.2.2 VST3 headless preset loading:** Injecting official `Source/Presets/*.xml` (with pre-computed 1,024-mode FEM+Berry caches) into unmodified `ModalDish Instrument.vst3` via `pedalboard` requires encoding `<ModalDishState>` with JUCE's custom base64 alphabet `".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"` inside `<IComponent>` wrapped in `VC2!` headers.
   - **Faust `pm.marimba` hardcoded `maxT60 = 0.1 s` pitfall:** Default `pm.marimba` hardcodes `maxT60 = 0.1 s` (clacky dry woodblocks). Calling unmodified upstream `pm.strikeModel : pm.marimbaBarModel(freq, pos, 0.65, 0.99, 8.0) : pm.marimbaResTube(pm.f2l(freq))` directly unlocks singing concert rosewood tone.
   - **Csound `barmodel` free-free DC calibration pitfall:** Free-free Euler–Bernoulli bars exhibit rigid-body low-frequency drift that fools naive FFT argmax unless `dcblock2` is applied prior to probing (`k_per_hz = 0.310161` -> exact A440).
   - **NESS `ModalPlate` vs `jaxdiffmodal` scaling:** NESS's CPU-only `ModalPlate` `Hcalc_unstable` stalls >10 min computing Galerkin tensors for large `type=2` plates, whereas unmodified `rodrigodzf/jaxdiffmodal` + `Nemus-Project/magpie-python` assembles a `20 × 144 × 144` FvK tensor in `33.7 s` and renders `25.5 s` in `50.6 s` with authentic `+35.6 dB` climax wave-turbulence bloom.
3. **Gate G10 Direct Ear Audit Remains Non-Negotiable:** Across **all 4 percussion instruments**, the single-metric MR-STFT or Oct-10 "winner" (`barmodel` glassy uniform bar, `amphion_bronze_gong` dull bass-drum thumps, `faust pm.djembe` dry hand drum, `amphion_snare_membrane` wooden claves) was the **WORST** or most unfaithful render by ear. Every Wave-2C author must pass both `amphion-eval` Gates G1–G9 AND brutal side-by-side direct listening (Gate G10) against both `master.wav` and the #1 upstream SOTA renders documented here.
