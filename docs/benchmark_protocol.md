# Amphion Benchmark & SOTA Comparison Protocol (Binding Repo Contract)

This document establishes the non-negotiable rules for all master acoustic references, open-source/academic SOTA baselines, and perceptual evaluations in `/home/lyk/code/amphion/benchmarks/`. It exists specifically to eliminate the root causes of an earlier Wave-1 incident (commit `0311334`) where:
1. Isolated single-note sample archives (Iowa MIS / Wikimedia single hits) were stitched together as `master.wav` (reward hacking),
2. Hand-written from-scratch `.cpp` approximations were labeled as "Academic SOTA" instead of executing real upstream author code, and
3. Sycophantic verification rubber-stamped clearly synthetic-sounding renders.

---

## 1. Clean-Room Scope Boundary (Do NOT Conflate `crates/` with `benchmarks/`)

- **Amphion Deliverables (`crates/**`)**: Must remain 100% clean-room MIT/Apache-2.0 Rust (`#![forbid(unsafe_code)]`, zero copied GPL/unlicensed source, zero embedded audio samples, zero static post-EQ).
- **Local Benchmarks (`benchmarks/**`)**: **ZERO license restriction** applies to local A/B listening references or upstream SOTA comparison engines.
  - Real concert master recordings (commercial/conservatory/YouTube/Wikimedia/URMP/GuitarSet/MusicNet/SMD) are expected for local comparison (audio binaries `*.wav`/`*.mp3`/`*.flac` are gitignored).
  - Real upstream SOTA engines regardless of license (GPL-3.0 `unsampled-piano`, GPL-3.0 `jaxdiffmodal`, GPL-3.0 `SAV-string-simulations`, academic `OpenWInD`, MIT `ness`, `ModalDish`, `Nemus-Project/*`, `SilvinWillemsen/*`, `faust` + `physmodels.lib`, `gperciva/artifastring`, `thestk/stk`) MUST be cloned/installed under gitignored `benchmarks/_upstream/` or `benchmarks/.venv/` and executed unmodified.

---

## 2. Hard Rule 1 — Real Upstream SOTA Engines ONLY (Zero Hand-Rolled Toys)

1. **Unmodified Upstream Execution**: Every Open-Source Engineering SOTA and Academic SOTA baseline MUST run **actual pre-existing upstream author code** cloned into `benchmarks/_upstream/<repo>` or installed into `benchmarks/.venv/`.
2. **Thin Drivers Only**: Only thin score/MIDI adapter wrappers or upstream config/preset files may be written by us. **Writing a standalone from-scratch `.cpp`/`.py` physics simulator and calling it "Academic SOTA" is STRICTLY FORBIDDEN.**
3. **Mandatory Provenance Metadata (`metadata.json`)**: Every baseline MUST record:
   - Exact upstream repository URL and exact `git rev-parse HEAD` commit SHA (or exact PyPI/compiler version),
   - Exact unmodified upstream engine/model class/preset invoked,
   - Exact build & render command line, and
   - Canonical tuning/gain/rate configuration (zero sandbagging: proper A4=440 Hz tuning, proper driving regime, proper loudness normalization).
4. **Honest Gap Disclosure**: Only if a thorough search confirms NO public runnable upstream academic repo exists for a specific instrument (e.g. a specialized traditional instrument like Erhu) may we omit an academic-upstream row for that instrument — instead running the closest genuine upstream SOTA (e.g. `artifastring` / `Nemus-Project/EfficientBowedString` / `faust` bowed string) and documenting the gap honestly.

---

## 3. Hard Rule 2 — Real Master Concert Performances ONLY (Anti-Reward-Hacking)

1. **No Isolated Single-Note Stitching**: Stitching isolated chromatic single notes or sparse single drum hits (e.g. Iowa MIS 1-note-per-3.5s) as `master.wav` is **strictly rejected as reward hacking**.
2. **Required Musical Complexity**: Every `master.wav` MUST be a **genuine musical performance of a real repertoire piece** by a real musician (10–30 s excerpt), featuring real phrasing, dynamic contrast, articulation transitions, rolls/chords/fast passages/vibrato/portamento appropriate to the instrument (comparable in musical challenge to Piano's SMD Chopin/Ravel/Rachmaninoff, Guitar's Albéniz *Asturias*, and Erhu's *江河水*).
3. **Verified Score Alignment**: `score.mid` MUST accurately match `master.wav` onset times, pitches, velocities, and (for fretless/wind instruments) continuous pitch-bend/expression curves.

---

## 4. Hard Rule 3 — Hostile Dual-Lock Verification (`verifier` + Coordinator)

Before ANY baseline or Amphion synthesis phase is committed or reported:
1. **Mechanical Provenance Audit**: `verifier` MUST inspect `benchmarks/_upstream/` and build logs to prove every baseline links/runs real upstream code (zero hand-rolled physics files), and inspect `master.wav` + `score.mid` to prove it is a real musical performance.
2. **Hostile Ear Audit (Zero Sycophancy)**: Both `verifier` AND the Coordinator MUST directly listen via `read_file` (`AudioOptions`) to `master.wav`, every upstream SOTA render, and Amphion's render, actively checking for failure artifacts (sine-wave bloops, wooden bongo taps, kazoos, laser sweeps, muffled drones, harsh clipping, metallic comb buzz, lifeless envelopes).
3. **Hard Veto**: Any render that sounds clearly broken, misconfigured, or synthetic is **REJECTED bluntly** regardless of how good MR-STFT/ERB/energy metrics look.
