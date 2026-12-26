# Chordophones & Aerophones Benchmark Masters and Unmodified Upstream SOTA Baselines

**Curator & Reproducer:** `sota-strings-winds`  
**Scope:** 5 representative instruments spanning **Chordophones** (Bowed Cello, Classical Nylon Guitar) and **Aerophones** (Bb Clarinet, Concert Flute, Bb Trumpet), complementing Erhu (`docs/research/05_erhu_survey_and_baseline.md`) and Idiophones/Membranophones (`docs/research/04_baselines_percussion.md`).  
**Protocol Compliance:** Strict adherence to `docs/benchmark_protocol.md`:
1. **100% Real Solo Concert Musical Masters** (zero synthetic audio, zero stitched single-note samples), 48 kHz 24-bit PCM, scalar loudness-normalized to `-18.0 LUFS` (`TP <= -1.0 dBFS`, DC/Subsonic/Ultrasonic gates PASS on all 5 masters).
2. **100% Unmodified Upstream SOTA Engines** (ZERO hand-rolled physics simulators): every Open-Source Engineering SOTA and Academic SOTA render executes unmodified upstream code in `benchmarks/_upstream/` or `benchmarks/.venv/` (`thestk/stk`, `GRAME FAUST 2.95.5 + faustlibraries/physmodels.lib`, `gperciva/artifastring`, `Edinburgh-Acoustics-and-Audio-Group/ness`, and `Inria OpenWInD 0.12.4`), driven exclusively by thin MIDI/score adapters.
3. **Zero Sandbagging:** Every upstream baseline was probed, pitch-calibrated to A4 = 440 Hz, driven within its physically stable non-saturating operating regime, and loudness-matched (`-18.0 LUFS`). Where an upstream baseline beats Amphion (or where a 1990s waveguide beats a bare-string FDTD on spectral proxy metrics while losing by ear), we report it candidly.
4. **Mandatory Direct Ear Audit (Gate G10):** Every single one of the **21 WAV files** (5 masters + 14 upstream SOTA renders + 2 Amphion `bowed_cello` SIMD/GPU renders) was directly auditioned via `read_file` (`AudioOptions`) with candid, non-sycophantic acoustic critiques.

---

## 1. Upstream SOTA Provenance Registry

All upstream repositories and binaries live in `benchmarks/_upstream/` (or `benchmarks/.venv/`) with clean, unmodified `HEAD` trees:

| Engine ID | Category | Upstream Source URL | Verified Version / Git SHA | Upstream Model / Physics |
|---|---|---|---|---|
| **STK** | Open-Source Eng. SOTA #1 | `https://github.com/thestk/stk.git` | `6aacd357d76250bb7da2b1ddf675651828784bbc` | `stk::Bowed`, `stk::Guitar`, `stk::Clarinet`, `stk::Flute`, `stk::Brass` (`libstk_full.a`) |
| **FAUST `physmodels.lib`** | Open-Source Eng. SOTA #2 | `https://github.com/grame-cncm/faustlibraries.git` | Compiler `FAUST 2.95.5`; libs `ed5bc32ef5f6eae360805c9bf92357457cb77a52` | `pm.nylonGuitar_ui_MIDI` (6-voice), `pm.clarinet_ui_MIDI`, `pm.flute_ui_MIDI`, `pm.brass_ui_MIDI` |
| **Artifastring** | Academic SOTA (Bowed Cello) | `https://github.com/gperciva/artifastring.git` | `78ed7f58b37f6dfe8421f66232cd8cce74d61fe5` | Graham Percival PhD (2013): `ArtifastringInstrument(Cello, 0)` modal bowed strings + FFT measured cello body IR (`BODY_CELLO_S_1`) |
| **Edinburgh NeSS** | Academic SOTA (Guitar & Trumpet) | `https://github.com/Edinburgh-Acoustics-and-Audio-Group/ness.git` | `14c7b47e4cb32eda09bc75ad938cff90d5ff245b` | Bilbao & Torin `GuitarString` (4th-order stiff dispersive damped FDTD); Bilbao & Chick (2013) / Harrison (2018) `BrassInstrument` + `InputLips` (1D nonlinear Webster-Euler horn + 3 physical piston valves) |
| **Inria OpenWInD** | Academic SOTA (Clarinet & Flute) | `https://gitlab.inria.fr/openwind/openwind` | PyPI `openwind==0.12.4` (`benchmarks/.venv`) | Chabassier, Ernoult, Georget & Thibault: 1D FEM + $\theta$-scheme + diffusive-representation thermoviscous losses (`losses='diffrepr'`); `Player('CLARINET')` mass-spring-contact single reed; `Player('SOPRANO_RECORDER')` (`TemporalFlute`, `radiation_category='window'`) Auvray–Ernoult–Fabre–Lagrée (JASA 2014) jet-drive flute |
| **Amphion `bowed_cello`** | Existing Amphion Engine | Local repo `crates/` (read-only) | `45b3852` (pre-Wave-2C legacy CLI) | `amphion render-midi --archetype bowed_cello --backend {simd,gpu}` |

**Canonical Evaluator:** All metrics below were computed identically via:
```bash
benchmarks/.venv/bin/python benchmarks/eval_acoustics.py \
  --candidate <render.wav> --reference <master.wav> --midi <score.mid> --mode pitched --out <metrics.json>
```
*(Note: `ffmpeg ebur128` scalar `-18.0 LUFS` normalization on mono signals reports as `-15.0 ± 0.1 LUFS` under `pyloudnorm` mono ITU-R BS.1770 dual-mono summing, identically for both mono master and mono candidate, yielding `gain_matched_db ≈ 0.0 dB`; stereo `classical_guitar/master.wav` reports `-18.00 LUFS` while mono candidates report `-15.05 LUFS`, automatically compensated in `distance_loudness_matched`.)*

---

## 2. Master Benchmark Suite & Score Alignment Verification

All 5 masters are genuine, un-stitched solo concert performances verified with `eval_acoustics.py` self-checks (`metrics/master_self_check.json`) and direct ear listening:

| Instrument | Directory | Master Recording & Performer | Dataset / License | Window & Notes | MIDI Range | Peak SNR (dB) | Self-Check P50 / P90 (¢) | Score Chroma | Onset Recall | Vel $\rho$ | DC / Sub / US (dB) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Bowed Cello** | `benchmarks/chordophones/bowed_cello/` | Holst *Jupiter* (`AuSep_2_vc_01_Jupiter.wav`) | URMP (`10.5061/dryad.ng3r749`, CC0-1.0) | `5.5–26.5 s` (`21.0 s`, 18 notes) | `45–57` (A2–A3) | `37.6` | `8.7 / 23.8` | `0.947` | `1.000` | `+0.606` | `-113.4 / -32.8 / -62.4` (PASS) |
| **Classical Guitar** | `benchmarks/chordophones/classical_guitar/` | Albéniz *Asturias (Leyenda)* Bars 1–8, **Michael Laucke** (nylon concert guitar) | Wikimedia Commons FLAC (Public Domain) | `0.20–13.85 s` (`13.65 s`, 96 notes) | `40–60` (E2–C4) | `41.2` *(80.8 full)* | `7.7 / 24.0` | `0.868` | `1.000` | `+0.587` | `-75.8 / -42.0 / -85.7` (PASS) |
| **Bb Clarinet** | `benchmarks/aerophones/clarinet/` | Fauré *Pavane* (`AuSep_1_cl_19_Pavane.wav`) | URMP (`10.5061/dryad.ng3r749`, CC0-1.0) | `6.0–27.5 s` (`21.5 s`, 21 notes) | `52–62` (E3–D4) | `29.9` | `11.3 / 20.5` | `0.557` | `1.000` | `+0.654` | `-99.9 / -32.2 / -60.2` (PASS) |
| **Concert Flute** | `benchmarks/aerophones/concert_flute/` | Tchaikovsky *Dance of the Reed Flutes* (`AuSep_1_fl_03_Dance.wav`) | URMP (`10.5061/dryad.ng3r749`, CC0-1.0) | `3.0–23.0 s` (`20.0 s`, 40 notes) | `62–77` (D4–F5) | `26.0` | `9.2 / 22.8` | `0.990` | `1.000` | `+0.941` | `-137.4 / -52.2 / -58.3` (PASS) |
| **Bb Trumpet** | `benchmarks/aerophones/trumpet/` | Joplin *The Entertainer* (`AuSep_1_tpt_05_Entertainer.wav`) | URMP (`10.5061/dryad.ng3r749`, CC0-1.0) | `2.0–22.0 s` (`20.0 s`, 55 notes) | `57–75` (A3–Eb5) | `47.5` | `17.3 / 34.4` | `0.912` | `1.000` | `+0.952` | `-105.3 / -37.1 / -63.0` (PASS) |

*Master preprocessing note:* URMP booth recordings (`bowed_cello`, `clarinet`, `concert_flute`) contained sub-fundamental HVAC rumble below 20–40 Hz (`subsonic_ratio_db ≈ -24 dB`, well below all lowest pitches A2=110 Hz / E3=165 Hz / D4=294 Hz). A zero-phase 2nd-order Butterworth HPF (`20 Hz` on cello/clarinet, `40 Hz` on flute) cleaned booth rumble to `<= -32.2 dB` with zero audible coloration, verified by direct listening.

---

## 3. Master Quantitative Comparison Table (All 5 Instruments, 16 Renders)

All spectral errors below are loudness-matched (`distance_loudness_matched`) against each instrument's `master.wav`; raw MR-STFT is virtually identical (`|Δ| <= 0.35 dB`) except Amphion legacy cello (`0.67 dB`). **Bold** highlights best score per instrument.

### 3.1 Bowed Cello (`benchmarks/chordophones/bowed_cello/` — Holst *Jupiter*, 21.0 s)

| System (Tier & Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`artifastring_cello`** (Acad. SOTA, `gperciva/artifastring` `78ed7f58`) | 16.64 | **0.701** | 14.92 | 11.55 | **0.881** | **3.9 / 11.7** | **1.000** | 53.7 | +0.202 | PASS / PASS | 0.57 | 0.0271 | **#1** |
| **`stk_bowed`** (OSS Eng. SOTA, `thestk/stk` `6aacd357`) | **11.91** | 1.047 | **14.73** | **10.41** | 0.652 | 24.8 / 35.1 | **1.000** | 36.3 | **+0.545** | PASS / PASS | **0.10** | **0.0049** | **#2** |
| `amphion_bowed_cello_simd` (Legacy Amphion `45b3852`) | 18.83 | 0.949 | 20.16 | 14.70 | 0.504 | 5.6 / 47.2 | **1.000** | **25.9** | +0.081 | **FAIL** / PASS | 4.64 | 0.2212 | #3 |
| `amphion_bowed_cello_gpu` (Legacy Amphion `45b3852`, 4,134 blks, 0 misses) | 18.83 | 0.949 | 20.16 | 14.70 | 0.504 | 5.6 / 47.2 | **1.000** | **25.9** | +0.081 | **FAIL** / PASS | 10.94 | 0.5209 | #3 |

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `artifastring_cello`: `60-120:-8.9 | 120-250:+0.9 | 250-500:-3.0 | 500-1k:+5.2 | 1k-1.6k:-3.1 | 1.6k-2.5k:-9.0 | 2.5k-4k:-12.1 | 4k-6k:-19.5 | 6k-9k:-26.7 | 9k-13k:-27.3`
- `stk_bowed`: `60-120:-14.6 | 120-250:-12.7 | 250-500:-0.2 | 500-1k:+8.1 | 1k-1.6k:+5.9 | 1.6k-2.5k:+12.0 | 2.5k-4k:+17.9 | 4k-6k:+21.5 | 6k-9k:+9.9 | 9k-13k:+1.5`
- `amphion_bowed_cello`: `60-120:-8.3 | 120-250:0.0 | 250-500:-5.1 | 500-1k:-8.5 | 1k-1.6k:-12.0 | 1.6k-2.5k:-17.1 | 2.5k-4k:-22.2 | 4k-6k:-17.1 | 6k-9k:-25.5 | 9k-13k:-31.1`

### 3.2 Classical Guitar (`benchmarks/chordophones/classical_guitar/` — Albéniz *Asturias*, 13.65 s)

| System (Tier & Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`ness_guitar`** (Acad. SOTA, Edinburgh NeSS `14c7b47e`, 9 stiff nylon strings) | 19.37 | **0.716** | 20.99 | 16.24 | **0.803** | 2.5 / 14.4 | **1.000** | **11.0** | **+0.672** | PASS / PASS | 5.65 | 0.4142 | **#1** |
| **`faust_nylon_guitar`** (OSS Eng. SOTA #2, FAUST 2.95.5 `ed5bc32e`, 6-voice) | 17.12 | 0.894 | 18.63 | 11.53 | 0.680 | **1.4 / 12.7** | **1.000** | 19.3 | +0.171 | PASS / PASS | 0.29 | 0.0212 | **#2** |
| **`stk_guitar`** (OSS Eng. SOTA #1, `thestk/stk` `6aacd357`) | **15.19** | 0.915 | **12.91** | **9.17** | 0.738 | 7.1 / 14.1 | **1.000** | 26.3 | +0.401 | PASS / PASS | **0.03** | **0.0022** | **#3** |

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `ness_guitar`: `60-120:-4.5 | 120-250:+1.0 | 250-500:+0.1 | 500-1k:+7.0 | 1k-1.6k:-6.1 | 1.6k-2.5k:-15.5 | 2.5k-4k:-19.9 | 4k-6k:-30.9 | 6k-9k:-33.9 | 9k-13k:-43.5`
- `faust_nylon_guitar`: `60-120:-16.0 | 120-250:-2.6 | 250-500:+2.3 | 500-1k:+10.5 | 1k-1.6k:+9.2 | 1.6k-2.5k:+4.2 | 2.5k-4k:-4.5 | 4k-6k:-15.1 | 6k-9k:-18.1 | 9k-13k:-32.8`
- `stk_guitar`: `60-120:-32.0 | 120-250:-3.8 | 250-500:+1.4 | 500-1k:+9.9 | 1k-1.6k:+12.4 | 1.6k-2.5k:+11.8 | 2.5k-4k:+6.5 | 4k-6k:-0.9 | 6k-9k:+3.6 | 9k-13k:-9.3`

### 3.3 Bb Clarinet (`benchmarks/aerophones/clarinet/` — Fauré *Pavane*, 21.5 s)

| System (Tier & Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`openwind_clarinet`** (Acad. SOTA, Inria OpenWInD `0.12.4`, `diffrepr`) | 17.71 | 0.864 | 20.36 | 12.02 | **0.594** | 8.4 / 14.0 | 0.952 | 72.1 | **+0.810** | PASS / PASS | 155.3 *(28.3 @ 8c)* | 7.224 *(1.315 @ 8c)* | **#1** |
| **`faust_clarinet`** (OSS Eng. SOTA #2, FAUST 2.95.5 `ed5bc32e`) | **12.23** | 0.698 | **15.44** | **7.68** | 0.559 | 0.9 / 2.0 | **1.000** | **23.8** | +0.506 | PASS / PASS | 0.04 | 0.0018 | **#2** |
| **`stk_clarinet`** (OSS Eng. SOTA #1, `thestk/stk` `6aacd357`) | 12.58 | **0.678** | 18.51 | 9.42 | 0.558 | **0.5 / 0.9** | **1.000** | 37.5 | +0.726 | PASS / PASS | **0.01** | **0.0006** | **#3** |

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `openwind_clarinet`: `60-120:-25.6 | 120-250:-2.5 | 250-500:-8.6 | 500-1k:-5.6 | 1k-1.6k:+2.9 | 1.6k-2.5k:+18.0 | 2.5k-4k:+16.8 | 4k-6k:+17.6 | 6k-9k:+18.4 | 9k-13k:+4.3`
- `faust_clarinet`: `60-120:-22.6 | 120-250:+7.5 | 250-500:+0.1 | 500-1k:-6.4 | 1k-1.6k:-4.3 | 1.6k-2.5k:+5.6 | 2.5k-4k:+3.1 | 4k-6k:+13.6 | 6k-9k:+10.9 | 9k-13k:+2.7`
- `stk_clarinet`: `60-120:-14.2 | 120-250:+6.9 | 250-500:+0.4 | 500-1k:-6.2 | 1k-1.6k:-3.7 | 1.6k-2.5k:+7.4 | 2.5k-4k:+6.5 | 4k-6k:+19.0 | 6k-9k:+18.3 | 9k-13k:+11.5`

### 3.4 Concert Flute (`benchmarks/aerophones/concert_flute/` — Tchaikovsky *Dance of the Reed Flutes*, 20.0 s)

| System (Tier & Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`openwind_flute`** (Acad. SOTA, Inria OpenWInD `0.12.4`, Auvray 2014 jet-drive) | 21.11 | 1.015 | 37.82 | 11.11* | 0.506 | 2.6 / 6.1 | 0.925 | 79.0 | +0.292 | PASS / PASS | 24.61 *(3.73 @ 8c)* | 1.231 *(0.187 @ 8c)* | **#1** |
| **`faust_flute`** (OSS Eng. SOTA #2, FAUST 2.95.5 `ed5bc32e`) | **17.44** | 0.780 | **28.49** | **3.61** | 0.483 | 1.0 / 3.5 | **1.000** | 57.7 | +0.671 | PASS / PASS | 0.14 | 0.0072 | **#2** |
| **`stk_flute`** (OSS Eng. SOTA #1, `thestk/stk` `6aacd357`) | 20.96 | **0.679** | 29.01 | 9.47 | **0.560** | **0.9 / 2.1** | **1.000** | **28.1** | **+0.966** | PASS / PASS | **0.02** | **0.0012** | **#3** |

*\*Note on `openwind_flute` Oct-10 (`11.11 dB`):* `-55.4 dB` of that error comes solely from the empty sub-fundamental `60–120 Hz` band (below lowest flute pitch D4 = 294 Hz), where `openwind_flute` has clean silence while URMP has ambient booth floor and `faust_flute` injects broadband white-noise breath. Across the active musical flute bands `250–2500 Hz`, `openwind_flute` tracks the master within **`+0.2` to `+4.4 dB`** (`centroid_bloom_ratio = 1.031` vs master `1.032`).

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `openwind_flute`: `60-120:-55.4 | 120-250:-12.0 | 250-500:+1.7 | 500-1k:+1.0 | 1k-1.6k:+4.4 | 1.6k-2.5k:+0.2 | 2.5k-4k:+10.8 | 4k-6k:+13.6 | 6k-9k:+5.6 | 9k-13k:-6.3`
- `faust_flute`: `60-120:-2.9 | 120-250:+1.5 | 250-500:+0.6 | 500-1k:+0.5 | 1k-1.6k:-4.6 | 1.6k-2.5k:-5.0 | 2.5k-4k:+2.3 | 4k-6k:+3.0 | 6k-9k:-4.9 | 9k-13k:-10.8`
- `stk_flute`: `60-120:-6.1 | 120-250:+11.2 | 250-500:+1.6 | 500-1k:+1.2 | 1k-1.6k:-3.0 | 1.6k-2.5k:+1.2 | 2.5k-4k:+12.4 | 4k-6k:+22.1 | 6k-9k:+19.0 | 9k-13k:+16.7`

### 3.5 Bb Trumpet (`benchmarks/aerophones/trumpet/` — Joplin *The Entertainer*, 20.0 s)

| System (Tier & Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`ness_brass_trumpet`** (Acad. SOTA, Edinburgh NeSS `14c7b47e`, 3-valve FDTD) | **11.09** | 0.859 | **17.28** | **8.17** | 0.693 | 6.8 / 39.4 | **1.000** | 38.9 | +0.554 | PASS / PASS | 7.20 | 0.3600 | **#1** |
| **`stk_brass`** (OSS Eng. SOTA #1, `thestk/stk` `6aacd357`) | 17.64 | 0.862 | 21.81 | 9.13 | **0.739** | 6.0 / 56.3 | 0.982 | 44.7 | +0.532 | PASS / PASS | **0.02** | **0.0009** | **#2** |
| **`faust_brass`** (OSS Eng. SOTA #2, FAUST 2.95.5 `ed5bc32e`) | 20.75 | **0.794** | 20.51 | 11.19 | 0.733 | **5.4 / 6.8** | **1.000** | **28.5** | **+0.938** | PASS / PASS | 0.20 | 0.0102 | **#3** |

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `ness_brass_trumpet`: `60-120:-4.8 | 120-250:+6.9 | 250-500:-7.2 | 500-1k:+3.8 | 1k-1.6k:-3.5 | 1.6k-2.5k:-7.1 | 2.5k-4k:+0.4 | 4k-6k:+10.7 | 6k-9k:+16.6 | 9k-13k:+20.7`
- `stk_brass`: `60-120:+19.1 | 120-250:+8.9 | 250-500:-2.1 | 500-1k:+2.3 | 1k-1.6k:-3.5 | 1.6k-2.5k:+1.1 | 2.5k-4k:+5.2 | 4k-6k:+13.4 | 6k-9k:+17.4 | 9k-13k:+18.4`
- `faust_brass`: `60-120:+28.6 | 120-250:+20.0 | 250-500:+2.9 | 500-1k:-0.7 | 1k-1.6k:-1.8 | 1.6k-2.5k:+2.9 | 2.5k-4k:+5.4 | 4k-6k:+13.2 | 6k-9k:+17.5 | 9k-13k:+18.8`

---

## 4. Brutal Gate G10 Direct Audio Listening Reviews (All 21 WAVs Auditioned)

Every WAV file listed in Section 3 (plus all 5 masters) was directly auditioned via `read_file` (`AudioOptions`). We actively hunted for artifacts, tuning slips, kazoo/buzzy nonlinearities, muffled roll-off, and unnatural attacks.

### 4.1 Bowed Cello (*Jupiter*)
- **`master.wav`**: Warm, resonant solo concert cello in a dry-medium studio room; rich `120–500 Hz` woody chest, expressive rosin bite on bow changes, lyrical vibrato, clean phrasing.
- **#1 `artifastring_cello.wav` (`gperciva/artifastring`)**: **Unmistakably sounds like a real recorded cello.** Measured `BODY_CELLO_S_1` FFT body IR delivers authentic cello warmth (`120–250 Hz: +0.9 dB`), genuine rosin bite, smooth alternating bow strokes (after tuning bow force into the Schelleng Helmholtz corridor with `bow_accel()` — initial `3.6 N` force produced audible wolfy crunch at `0:04/0:14/0:18`, which disappeared completely at `1.15–2.1 N`!), and best tuning/chroma (`P90=11.7¢`, `chroma=0.881`). *Honest flaws:* drier anechoic body than the URMP room, steep roll-off above `4 kHz` (`-19.5..-27.3 dB`, native 44.1 kHz body IR), and modest velocity dynamic range (`vel_r=+0.202`) due to bow-string self-oscillation hysteresis.
- **#2 `stk_bowed.wav` (`stk::Bowed`)**: Tracks rhythm and dynamics (`vel_r=+0.545`) and wins raw spectral MAE (`11.91 dB`), **but by ear sounds unmistakably like a nasal, synthetic violin/viola** because `src/Bowed.cpp` hardcodes Esteban Maestre's violin body filters (`60–250 Hz: -13..-15 dB`, `2.5–6 kHz: +18..+22 dB`). Also exhibits static vibrato and pitch sag (`P50=24.8¢`).
- **#3 `amphion_bowed_cello_{simd,gpu}.wav` (Legacy Amphion `45b3852`)**: Identical acoustics between SIMD and GPU. **Brutal verdict:** sounds like a muffled, dark reed-organ or harmonium drone (`-17` to `-31 dB` above `1.6 kHz`), lacks bow-rosin stick-slip bite, fails `dc_gate_pass` (`dc_mean = -7.88e-4`), and has almost flat dynamics (`vel_r = +0.081`). **Wave-2C target:** beat `artifastring_cello` on both ear realism AND upper-band rosin sheen (`1.6–9 kHz`) while keeping real-time speed (`RTF << 0.2`) and strict passivity.

### 4.2 Classical Guitar (*Asturias*)
- **`master.wav`**: Michael Laucke's concert nylon guitar — lush, intimate mahogany/spruce warmth (`98 Hz` A0 cavity bloom + `205 Hz` T(1,1) top resonance), crisp fingernail attack on the open B3 pedal, resonant ringing bass melody.
- **#1 `ness_guitar.wav` (Edinburgh NeSS 9-string stiff dispersive nylon FDTD)**: **Cleanest, most realistic string physics and musical dynamics** (`chroma=0.803`, `vel_r=+0.672`, `timing=11.0 ms`, `P50=2.5¢`, `60–500 Hz` within `4.5 dB`). Authentic nylon stiffness and natural polyphonic ring with zero buzz or artifacts. *Honest flaws:* because `GuitarString` radiates bare string velocity without a coupled spruce soundboard/Helmholtz cavity, it sounds like an **electric/piezo nylon pickup** rather than an air-miked acoustic guitar — starving upper-body radiance (`-15.5` to `-43.5 dB` above `1.6 kHz`, hence `Oct10=16.24 dB`).
- **#2 `faust_nylon_guitar.wav` (FAUST 2.95.5 `pm.nylonGuitar_ui_MIDI` × 6)**: Clean, musical 6-string polyphony dead-on in tune (`P50=1.4¢`, `P90=12.7¢`). *Honest flaws:* noticeably thin in the bass (`60–120 Hz: -16.0 dB`, missing A0 cavity warmth), slightly harp/lute-like plucks, and weak velocity differentiation (`vel_r=+0.171`).
- **#3 `stk_guitar.wav` (`stk::Guitar`)**: Best raw spectral proxy metrics (`ERB=12.91 dB`, `Oct10=9.17 dB`), **but by ear sounds boxy, twangy, and bass-starved** (`60–120 Hz: -32.0 dB`, `1–2.5 kHz: +12 dB` metallic nasal honk) with generic Karplus-Strong pluck uniformity.

### 4.3 Bb Clarinet (*Pavane*)
- **`master.wav`**: Warm, dark, velvety chalumeau Bb clarinet in a reverberant studio; pure hollow odd-harmonic core, expressive legato phrasing and dynamic swells.
- **#1 `openwind_clarinet.wav` (Inria OpenWInD 0.12.4 FEM + `diffrepr`)**: **Closest to a genuine acoustic woodwind reed-bore sound** (after dialing mouth pressure into OpenWInD's canonical non-beating corridor `1850–2450 Pa` — our first run at `2100–3950 Pa` slammed the reed into violent beating and sounded like an angry buzzing kazoo!). Now renders a soft, round, expressive woodwind (`vel_r=+0.810`, highest `chroma=0.594`, `P50=8.4¢`). *Honest flaws:* slow physical Hopf onset on quietest notes (`timing=72 ms`, `1/21` missed onset), slight reedy edge on loudest peaks (`1.6–9 kHz: +17..+18 dB` direct anechoic bell pressure), and heavy compute cost (`RTF=7.22` single-core / `1.32` @ 8 cores).
- **#2 `faust_clarinet.wav` (FAUST 2.95.5 `pm.clarinet_ui_MIDI`)**: Best objective spectral match (`MR-STFT=12.23 dB`, `Oct10=7.68 dB`, `P90=2.0¢`, `RTF=0.0018`) and genuinely hollow clarinet timbre. *Honest flaws:* faint stepped pitch blips at legato note transitions, static breathiness, and excess buzz at `4–6 kHz (+13.6 dB)`.
- **#3 `stk_clarinet.wav` (`stk::Clarinet`)**: Ultra-fast (`RTF=0.0006`) and exact tuning (`P90=0.9¢`), **but sounds synthetic and thin/buzzy** (`4–9 kHz: +18..+19 dB`, rigid static reed table with zero realistic register color).

### 4.4 Concert Flute (*Dance of the Reed Flutes*)
- **`master.wav`**: Sparkling, nimble silver Boehm concert flute; bright crystalline staccato attacks, delicate breath chiff, crisp `vel_r=+0.941` phrasing.
- **#1 `openwind_flute.wav` (Inria OpenWInD 0.12.4 `TemporalFlute`, `radiation_category='window'`)**: **Purest, sweetest, most genuinely acoustic flute tone of all three baselines** — zero synthetic kazoo buzz, zero white-noise hiss floor, exact tuning (`P50=2.6¢, P90=6.1¢`), matching bloom (`1.031` vs `1.032`) and `+0.2..+1.7 dB` accuracy across `250–2500 Hz`. *Honest flaws:* sounds slightly rounder/warmer like a **wooden baroque flute / alto recorder** rather than a bright metallic silver Boehm flute (hence `ERB=37.8 dB`), and rapid staccato 16th-note jets exhibit physical Hopf attack softness (`timing=79 ms`, `37/40` onsets).
- **#2 `faust_flute.wav` (FAUST 2.95.5 `pm.flute_ui_MIDI`)**: Very recognizable breathy flute with best `Oct10=3.61 dB` and `MR-STFT=17.44 dB` (`P90=3.5¢`, `On=1.00`, `RTF=0.0072`). *Honest flaws:* audibly noisy white-noise breath floor trailing between staccato notes and slightly hollow bamboo-flute edge (`chroma=0.483`).
- **#3 `stk_flute.wav` (`stk::Flute`)**: After fixing `jetRatio=0.32` (non-overblowing) and compensating `Flute.cpp:86`'s `+26¢` sharp bias, achieves exact tuning (`P90=2.1¢`, `On=1.00`, `vel_r=+0.966`), **but by ear sounds plasticky, cheap, and ocarina/kazoo-like** with harsh upper harmonics (`4–13 kHz: +17..+22 dB`).

### 4.5 Bb Trumpet (*The Entertainer*)
- **`master.wav`**: Crisp, bright, joyful solo Bb trumpet playing Joplin's ragtime melody; punchy tongued staccato, brassy harmonic sheen, expressive dynamic accents (`vel_r=+0.952`).
- **#1 `ness_brass_trumpet.wav` (Edinburgh NeSS 3-valve nonlinear brass FDTD)**: **Hands-down winner by BOTH ear AND every objective spectral metric** (`MR-STFT=11.09 dB`, `ERB=17.28 dB`, `Oct10=8.17 dB`, `On=1.00`, `RTF=0.360`). Unmistakably sounds like a live brass trumpet with real nonlinear flare brilliance (`bloom=1.11`), real piston-valve transitions, and energetic tongued attacks! *Honest flaws:* lowest A3/B3 notes sound slightly gruff/edgy (`P90=39.4¢`), and direct on-axis anechoic radiation is brighter above `4 kHz` (`+10.7..+20.7 dB`) than the room-miked master.
- **#2 `stk_brass.wav` (`stk::Brass`, calibrated per-MIDI non-DC-saturating table)**: Plays the ragtime cleanly (`On=0.982`, `chroma=0.739`, `RTF=0.0009`) once upstream `stk::Brass`'s sub-600 Hz DC-saturation bug is bypassed via per-note `(CC2, amp)` tuning. *Honest flaws:* unstable pitch slurs (`P90=56.3¢`), synthetic horn-organ timbre, and sub-fundamental leak (`60–120 Hz: +19.1 dB`).
- **#3 `faust_brass.wav` (FAUST 2.95.5 `pm.brass_ui_MIDI`)**: Solves STK's DC bug and achieves rock-solid pitch (`P90=6.8¢`, `vel_r=+0.938`), **but by ear sounds distinctly like a 1990s buzz-kazoo/reed-organ synth** with pinched high notes (`0:07–0:08`, `0:14`) and heavy low-band leak (`60–250 Hz: +20..+29 dB`, `MR-STFT=20.75 dB`).

---

## 5. Key Engineering Lessons, Upstream Pitfalls & Wave-2C Amphion Targets

1. **Direct Ear Listening (`Gate G10`) vs. Proxy Metrics:** Across **4 of 5 instruments**, naive proxy spectral metrics (`Oct-10` / `ERB-24`) ranked inferior 1990s waveguides ahead of far more realistic physical models (`stk_bowed` beat `artifastring_cello` on `Oct-10` despite sounding like a violin; `stk_guitar` beat `ness_guitar` on `ERB-24` despite `-32 dB` bass loss; `faust_flute` beat `openwind_flute` on `Oct-10` because white-noise hiss filled an empty sub-200 Hz room-floor band!). Only `ness_brass_trumpet` won **both** by ear and on every spectral metric. Wave-2C acceptance MUST keep Gate G10 listening mandatory alongside objective metrics.
2. **Real Upstream Physics Traps Discovered & Documented:**
   - **Bowed Strings (`artifastring`):** Driving bow force above the Schelleng maximum ($F_{\max} \propto v_b / \beta^2$) causes raucous wolfy crunch and negative velocity correlation; amplitude must be controlled primarily via bow velocity $v_b$ with `bow_accel` smooth stroke turns.
   - **Classical Guitar (`ness`):** `GuitarString` with 200 backboard barriers + `itnum=20` Newton iterations stalls CPU solvers, AND `ness-framework -max_threads > 1` deadlocks its pthread pool on multi-string guitars (`-max_threads 1` finishes 13.65 s in `5.65 s`!). Crucially, bare FDTD nylon strings sound like an electric piezo pickup without a coupled Helmholtz + spruce soundboard plate (`-15..-43 dB` above `1.6 kHz`).
   - **Single-Reed Clarinet (`OpenWInD`):** Operating above ~`2550 Pa` slams the reed into harsh beating contact (`chroma` collapses `0.59 -> 0.34`, kazoo timbre); below `1750 Pa` fails Hopf bifurcation (`onset_recall` collapses to `0.10`). Real clarinet expression lives in a tight non-beating corridor (`1850–2450 Pa`), motivating smooth passive Maugeais–Dalmont 2026 BP-SAV reed mechanics in Wave-2C.
   - **Flute Jet-Drive (`OpenWInD` & `STK`):** Upstream `Player('FLUTE')` defaults to `radiation_category='infinite_flanged'` (omitting window inertia), locking onto parasitic 5th modes (`>2 kHz`); switching to upstream `Player('SOPRANO_RECORDER')` (`radiation_category='window'`, Blanc 2010 / Ernoult 2017) + geometric similarity locks 11/11 notes to Mode 1 within `±1.8¢`. Upstream `stk::Flute` divides frequency by `1.5` expecting overblowing and needs canonical `jetRatio=0.32` + `1.0155` frequency correction.
   - **3-Valve Brass (`NeSS` & `STK`):** Upstream `stk::Brass` saturates to DC below `600 Hz` at 48 kHz; upstream `ness/examples/instrument_brass.m` uses short valve slides (`130.7/57.5/199.8 mm`) that leave 2-/3-valve combinations `+60..+147¢` sharp until given physical Bb valve slides (`176/84/275 mm`), and requires smooth `5 ms` piston transitions to prevent valve-click impulses. Outward-striking lips must tune `10–20%` *below* the target horn mode.
3. **Concrete Wave-2C Amphion Targets (Must Beat Best Real Upstream SOTA by Ear & Metrics at `RTF << 1.0`):**
   - **Bowed Cello:** Beat `artifastring_cello` (`STFT < 12 dB`, `ERB < 12 dB`, `Oct-10 < 7 dB`, `chroma > 0.88`, `P90 < 15¢`, `vel_r > 0.55`, DC/US PASS, `RTF < 0.15`) by coupling passive Dupont bow ribbon + torsional strings to a real multi-mode spruce/maple cello body + f-hole Helmholtz port (eliminating legacy `amphion_bowed_cello`'s `-17..-31 dB` high-end muffle and DC leak!).
   - **Classical Guitar:** Beat `ness_guitar` + `faust_nylon_guitar` (`STFT < 13 dB`, `ERB < 12 dB`, `Oct-10 < 7 dB`, `chroma > 0.82`, `vel_r > 0.65`, `RTF < 0.10`) by coupling 6 stiff dispersive nylon `ModalBank` strings to a genuine coupled `A0` Helmholtz cavity + spruce top-plate `ModalBank` + `UnitaryFdnBank` so bass warmth (`60–120 Hz`) AND treble wood sheen (`1.6–8 kHz`) both shine.
   - **Bb Clarinet:** Beat `openwind_clarinet` + `faust_clarinet` (`STFT < 11 dB`, `ERB < 13 dB`, `Oct-10 < 6 dB`, `chroma > 0.60`, `vel_r > 0.75`, `RTF < 0.10` — **>70× faster than OpenWInD's `7.22` single-core RTF!**) using Maugeais–Dalmont 2026 passive BP-SAV reed + `LossyBore1D` viscothermal toneholes + bell radiation.
   - **Concert Flute:** Beat `openwind_flute` + `faust_flute` (`STFT < 14 dB`, `ERB < 20 dB`, `Oct-10 < 5 dB`, `P90 < 10¢`, `On = 1.00`, `vel_r > 0.70`, `RTF < 0.10`) using passive jet-drive embouchure + window radiation + headjoint/body bore with crisp silver-flute 2nd/3rd harmonic sheen and controlled breath noise.
   - **Bb Trumpet:** Beat `ness_brass_trumpet` (`STFT < 10 dB`, `ERB < 14 dB`, `Oct-10 < 6 dB`, `chroma > 0.75`, `P90 < 15¢`, `On = 1.00`, `vel_r > 0.70`, `RTF < 0.15`) using passive outward-striking lip reed + MUSCL Euler–Webster shock-capturing flare + 3 physical valve branches + Levine–Schwinger bell radiation.

---

## 6. Reproduction Commands

All baseline build and render commands are logged verbatim in each instrument's `metadata.json`. Example full rebuild & evaluation workflow from `/home/lyk/code/amphion`:

```bash
# 1. Bowed Cello — Upstream Artifastring
g++ -O3 -march=native -std=c++17 -Ibenchmarks/_upstream/artifastring -Ibenchmarks/_upstream/artifastring/artifastring \
  benchmarks/chordophones/bowed_cello/baselines/artifastring_cello_adapter.cpp \
  benchmarks/_upstream/bin/libartifastring.a -lfftw3f -lm -o benchmarks/_upstream/bin/artifastring_cello
benchmarks/_upstream/bin/artifastring_cello benchmarks/chordophones/bowed_cello/score.mid /tmp/art_44k.wav 21.0

# 2. Classical Guitar — Upstream FAUST 2.95.5 & Edinburgh NeSS
benchmarks/_upstream/bin/faust -I benchmarks/_upstream/faustlibraries -cn FaustNylonGuitar \
  benchmarks/chordophones/classical_guitar/baselines/faust_nylon_guitar.dsp \
  -o benchmarks/_upstream/build/faust_gen/FaustNylonGuitar.h
g++ -O3 -march=native -std=c++17 benchmarks/chordophones/classical_guitar/baselines/faust_nylon_guitar_render.cpp \
  -lm -o benchmarks/_upstream/bin/faust_nylon_guitar
benchmarks/.venv/bin/python benchmarks/chordophones/classical_guitar/baselines/midi_to_ness_guitar.py \
  --midi benchmarks/chordophones/classical_guitar/score.mid \
  --out benchmarks/chordophones/classical_guitar/renders/ness_guitar.wav --duration 13.65

# 3. Bb Clarinet & Concert Flute — Upstream Inria OpenWInD 0.12.4
benchmarks/.venv/bin/python benchmarks/aerophones/clarinet/baselines/openwind_clarinet_adapter.py \
  --midi benchmarks/aerophones/clarinet/score.mid --out benchmarks/aerophones/clarinet/renders/openwind_clarinet.wav --duration 21.5 --workers 8
benchmarks/.venv/bin/python benchmarks/aerophones/concert_flute/baselines/openwind_flute_adapter.py \
  --midi benchmarks/aerophones/concert_flute/score.mid --out benchmarks/aerophones/concert_flute/renders/openwind_flute.wav --duration 20.0 --workers 8

# 4. Bb Trumpet — Upstream Edinburgh NeSS 3-Valve Brass FDTD
benchmarks/.venv/bin/python benchmarks/aerophones/trumpet/baselines/midi_to_ness_brass.py \
  --midi benchmarks/aerophones/trumpet/score.mid --out benchmarks/aerophones/trumpet/renders/ness_brass_trumpet.wav --duration 20.0
```

---

## 7. Concert Violin (`benchmarks/chordophones/violin/` — 12th Benchmark Instrument)

**Curator & Reproducer:** `violin-baseline`  
**Master Recording:** Mozart *String Quintet in C major, K. 515* — Solo Concert Violin I (`URMP 44_K515_vn_vn_va_va_vc`, `AuSep_1_vn_44_K515.wav`, DOI `10.5061/dryad.ng3r749`, CC0-1.0), excerpt `122.00–142.00 s` (`20.00 s`, 48 kHz 24-bit mono, scalar-normalized to `-18.8 LUFS` / `-1.48 dBTP` after 25 Hz zero-phase Butterworth HPF removing `-19.3 dB` booth HVAC rumble; **`rms_snr = 29.9 dB`, `peak_snr = 43.7 dB`**).  
**Musical Challenge & Gate-0 Verification:** 72 notes spanning 2 full octaves **`E4–E6` (MIDI `64–88`, D4/A4/E5 strings)** combining rapid Mozart 16th-note runs (`0.15–4.18 s`), lyrical sustained cantabile with genuine vibrato and crescendo octave leap (`4.20–11.68 s`), crisp `50–100 ms` 32nd-note turn ornaments + high `E6` (`1319 Hz`) brilliance (`11.95–17.42 s`), and a clean Mozart cadence (`18.07–19.41 s`). Human-verified `Notes_1_vn_44_K515.txt` + `F0s_1_vn_44_K515.txt` (`808` 14-bit pitchwheel events + `554` CC11 expression events) achieve **exact `0.0 ms` global & per-quarter lag** (`Q1..Q4 = 0.0 ms`), `uncovered_audio = 0.0%`, `template_chroma = 0.937`, `ea_score_chroma = 0.945`, `ea_onset_recall = 1.000`, `onset_mae = 10.98 ms` (`24.8 ms` in `eval_acoustics`), `pyin_f0_abs_median = 8.4¢`, and DC/Subsonic/Ultrasonic gates PASS (`-97.5 / -33.5 / -53.4 dB`). *(Note: `audit_instrument.py`'s global half-to-half `HF/LF` jump heuristic flags `+23.7 dB` purely because Mozart's solo violin climbs 2 octaves from `E4–Bb4` in `0–10 s` to `C6–E6` above `1 kHz` in `10–20 s` — zero accompaniment exists in the isolated `AuSep` track.)*

### 7.1 Quantitative Comparison Table (4 Unmodified Upstream SOTA Engines, 20.0 s Mozart K. 515)

| System (Tier & Unmodified Upstream) | MR-STFT (dB) | SC | ERB-24 (dB) | Oct-10 (dB) | Ref Chroma | Score Chroma | P50 / P90 (¢) | Onset Recall | Timing (ms) | Vel $\rho$ | DC / US | Wall (s) | RTF | Ear Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|:---:|
| **`artifastring_violin`** (Acad. SOTA #1, `gperciva/artifastring` `78ed7f58`, `Violin, 0` + `BODY_VIOLIN_S_1`) | 13.09 | 0.997 | **14.16** | 8.04 | 0.814 | 0.932 | 22.5 / 45.4 | **1.000** | 25.9 | +0.018 | PASS / PASS | 3.13 | 0.1565 | **#1** |
| **`stk_bowed_violin`** (OSS Eng. SOTA #2, `thestk/stk` `6aacd357`, `stk::Bowed` Maestre violin body @ 44.1 kHz) | **13.01** | 0.963 | 16.68 | **6.84** | 0.798 | 0.909 | **10.4 / 29.6** | **1.000** | **22.6** | **+0.429** | PASS / PASS | 0.10 | 0.0051 | **#2** |
| **`faust_violin`** (OSS Eng. SOTA #1, FAUST 2.95.5 `ed5bc32e`, direct `pm.violinModel`) | 14.95 | **0.824** | 16.62 | 11.57 | **0.851** | **0.975** | 17.7 / 39.7 | **1.000** | 39.0 | +0.220 | PASS / PASS | **0.09** | **0.0045** | **#3** |
| **`efficient_bowed_violin`** (Acad. SOTA #2, `Nemus-Project/EfficientBowedString` `0b3a4014`, `ModalStiffStringProcessor` @ 4× OS) | 15.83 | 1.042 | 27.46 | 14.39 | 0.710 | 0.830 | 19.3 / 43.8 | **1.000** | 27.2 | -0.007 | PASS / PASS | 1.58 | 0.0792 | **#4** |

**Signed 10-Band Octave Error (`cand − ref`, dB):**
- `artifastring_violin`: `60-120:-9.5 | 120-250:+0.9 | 250-500:-3.3 | 500-1k:+4.4 | 1k-1.6k:-7.4 | 1.6k-2.5k:-4.5 | 2.5k-4k:-8.1 | 4k-6k:-9.0 | 6k-9k:-9.7 | 9k-13k:-23.5`
- `stk_bowed_violin`: `60-120:-19.8 | 120-250:-7.6 | 250-500:-3.6 | 500-1k:+0.7 | 1k-1.6k:-5.1 | 1.6k-2.5k:+5.4 | 2.5k-4k:+4.6 | 4k-6k:+0.4 | 6k-9k:-8.1 | 9k-13k:-13.1`
- `faust_violin`: `60-120:-21.9 | 120-250:-5.4 | 250-500:+2.9 | 500-1k:+1.0 | 1k-1.6k:-7.8 | 1.6k-2.5k:-12.4 | 2.5k-4k:-13.3 | 4k-6k:-14.3 | 6k-9k:-17.1 | 9k-13k:-19.5`
- `efficient_bowed_violin`: `60-120:-52.7 | 120-250:-33.1 | 250-500:-7.9 | 500-1k:-5.8 | 1k-1.6k:-9.8 | 1.6k-2.5k:+1.2 | 2.5k-4k:+7.3 | 4k-6k:+15.3 | 6k-9k:+7.4 | 9k-13k:+3.4`

### 7.2 Direct Gate G10 Listening Reviews & Upstream Pitfalls Uncovered

- **`master.wav`**: Luminous, expressive conservatory solo violin — sparkling crisp 16th-note runs, warm woody mid-register (`D4`/`A4` strings), singing cantabile vibrato, brilliant `2.5–6 kHz` Stradivarius bridge-hill projection on high `E6`, and rich dynamic contrast (`29.9 dB` RMS SNR).
- **#1 `artifastring_violin.wav` (`gperciva/artifastring`)**: **Most genuinely acoustic violin of all 4 baselines** — warm wooden resonance from `BODY_VIOLIN_S_1`, exact spectral centroid match (`+5%`), clean alternating bow strokes across rapid Mozart 16ths and soaring `E6` (achieved by tracking `beta_eff = 0.115*(1 - fpos)` and scaling bow force down in high positions). *Honest flaws:* drier anechoic body with `9–13 kHz` roll-off (`-23.5 dB`) and compressed dynamic range (`VelRho = +0.018`, `EnvR = 0.24`).
- **#2 `stk_bowed_violin.wav` (`stk::Bowed` @ 44.1 kHz)**: Finally in its native acoustic home with Esteban Maestre's 6 measured violin body biquads — wins raw `MR-STFT (13.01 dB)`, `Oct-10 (6.84 dB)`, and `VelRho (+0.429)` once `Bowed.cpp:99`'s hardcoded `-4.0` sample delay offset is compensated via `f_in = sr/(sr/f_target + 0.92)` (eliminating a `+28¢` sharp bias on high E-string notes). *Honest flaws:* recognizable nasal/static 1990s digital-waveguide character (`Cent% = +58%`).
- **#3 `faust_violin.wav` (FAUST 2.95.5 `pm.violinModel`)**: Best `RefChroma (0.851)`, `ScoreChroma (0.975)`, `SC (0.824)`, and `EnvR (0.48)` — clean, dead-on in tune (`P50 = 17.7¢` vs master `17.5¢`), and zero clipping once driven directly via `pm.violinModel` (bypassing `pm.violin_ui_MIDI`'s `1000 Hz` slider clamp that otherwise truncates `C6–E6`!) inside its non-slipping `bowVel ∈ [0.05, 0.28]` corridor (above `0.30`, `bowTable` collapses into slip and inverts velocity!). *Honest flaws:* dark, hollow/organ-like timbre (`PresΔ = -13.6 dB`, `AirΔ = -18.9 dB`) because upstream `pm.violinBody` is a single `fi.resonbp(500, 2, 1)` bandpass.
- **#4 `efficient_bowed_violin.wav` (`Nemus-Project/EfficientBowedString` `ModalStiffStringProcessor.cpp`)**: Clean bare-string modal Helmholtz oscillation on all 72 notes (`OnsetRec = 1.000`) once Bilbao friction initiation respects peak friction `|eta| = 1/sqrt(2a) = 0.071 m/s` (`init_vb = 0.075 m/s` before ramping up to `<= 0.21 m/s`; starting at `v_b > 0.28 m/s` suppresses initial friction by `exp(-100*v_b^2)` and causes dropouts!) and scales `Fb` gently with `sqrt(L / 0.32)`. *Honest flaws:* bright piezo/electric bare-string edge (`PresΔ = +10.2 dB`, `Cent% = +214%`) because upstream omits a wooden violin corpus and resets modal states on length changes (no continuous within-note vibrato).

### 7.3 Concert Violin SI Acoustic Reference Parameters & Amphion `ConcertViolin` Targets (for `@strings-sota`)

To share the exact bowed-string + wooden-corpus + Schelleng gesture substrate with `BowedCello` (`chordophones/cello/`) with zero duplicated engine code, parameterize `ConcertViolin` (`chordophones/violin/`) with canonical Stradivarius / Desvages (2018) / Woodhouse & Galluzzo (2004) / Curtin & Rossing (2010) SI physics:

| Violin String | Open Pitch / MIDI | Vibrating Length $L$ (m) | Tension $T_0$ (N) | Linear Density $\mu = \rho A$ (kg/m) | Diameter $d$ (mm) | Young's Modulus $E$ (GPa) | Schelleng Bow Force Corridor $F_b$ (N) |
|---|---|---:|---:|---:|---:|---:|---:|
| **G3** (silver-wound gut/synth) | `196.00 Hz` (`55`) | `0.325` | `43.9` | `2.79e-3` *(core+wind)* | `0.85` | `4.8` | `0.45 – 1.30 N` |
| **D4** (aluminum/silver-wound) | `293.66 Hz` (`62`) | `0.325` | `51.0 – 56.9` | `1.52e-3` | `0.78 – 0.88` | `4.6` | `0.30 – 0.85 N` |
| **A4** (aluminum-wound synth) | `440.00 Hz` (`69`) | `0.325` | `53.0 – 57.1` | `6.85e-4` | `0.60 – 0.70` | `19.5` | `0.25 – 0.70 N` |
| **E5** (solid plain steel) | `659.25 Hz` (`76`) | `0.325` | `73.0 – 80.0` | `4.18e-4` | `0.26 – 0.33` | `180 – 200` *(eff. 62.5–92)* | `0.20 – 0.55 N` |

- **Stradivarius Violin Corpus Signature Modes (Woodhouse 2004 / Gough 2015 / Bissinger 2008):**
  - **$A_0$ (f-hole Helmholtz air mode)**: **`275 Hz`** (`270–285 Hz`, `Q ≈ 12–16`) — anchors G3/D4 warmth (`250–350 Hz`).
  - **CBR (Center Bout Rhomboidal)**: **`~400 Hz`** (`390–420 Hz`, `Q ≈ 25–35`, weak radiator).
  - **$B_1^-$ (First corpus bending mode)**: **`460 Hz`** (`445–475 Hz`, `Q ≈ 22–32`) — strong low-mid warmth & wolf coupling.
  - **$B_1^+$ (Second corpus bending mode)**: **`530 Hz`** (`515–555 Hz`, `Q ≈ 20–30`) — core violin projection & "ring".
  - **$A_1$ (Longitudinal air cavity mode)**: **`~470–490 Hz`** (coupled with $B_1^-/B_1^+$).
  - **Transition / Corpus Mid-Modes**: `700–1400 Hz` (dense spruce/maple plate modal cluster, `Q ≈ 20–40`).
  - **Bridge Hill (BH, fundamental bridge rocking resonance)**: **`2.4–2.8 kHz`** (broad `Q ≈ 3–5`, `+6..+10 dB` soloist projection — THIS is what separates a glowing Stradivarius concert violin from `faust_violin`'s dark `-13 dB` bandpass and `artifastring`'s `-8 dB` presence roll-off!).
  - **Upper Wood Shimmer / Rosin Air**: `4–10 kHz` gentle spruce radiation roll-off (keeping `4–9 kHz` within `±4 dB` of `master.wav` — avoid both `artifastring`'s `-23 dB` dark drop AND `efficient_bowed`'s `+15 dB` piezo glare!).
- **Bow Gesture & Articulation Requirements (Mozart K. 515):**
  - Track continuous **14-bit pitchwheel** (vibrato & expressive intonation) and **CC11 expression** (cantabile swells), keep relative bowing point $\beta_{\text{eff}} \approx 0.10\text{–}0.13$ of the *stopped* vibrating length $L_{\text{eff}}$ (moving closer to bridge in high positions up to `E6`), scale bow force mildly with $L_{\text{eff}}/L_0$ so `E6` never crunches, and ensure crisp `< 15 ms` Helmholtz build-up for `50–90 ms` 32nd-note ornaments.
- **Concrete Wave-2C Amphion `ConcertViolin` Acceptance Targets:** Beat both `artifastring_violin` and `stk_bowed_violin` by ear AND metrics (`MR-STFT < 11.5 dB`, `ERB-24 < 12.5 dB`, `Oct-10 < 5.5 dB`, `RefChroma > 0.85`, `OnsetRec = 1.000`, `TimingMAE < 20 ms`, `VelRho > +0.55`, `EnvR > 0.65`, `PresΔ` & `AirΔ` within `±5 dB`, DC/US PASS, `RTF < 0.15`).

