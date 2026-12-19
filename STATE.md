# Amphion Overhaul Campaign State (poteto-contract-v2)

- Repository: `/home/lyk/code/amphion-cleanup` (`refactor/slim-workspace`)
- Contract: `poteto-contract-v2` (4 Anti-Fraud Gates active)
- Grounded Open-Source SOTA Models (`/home/lyk/code/.amphion-specs/oss_sota/`):
  - `ConcertPiano`: `6bf36ad` baseline preserved + `midly` `bend.as_f64()` pitch fix.
  - `BowedCello`: Russo, Ducceschi & Bilbao (`Nemus-Project/EfficientBowedString`) + Desvages SI strings + Stradivari `102/180/225/1650 Hz` body formants.
  - `BronzeGong`: Olivier Doare `odoare/ModalDish` (2026) viscous/material damping, Berger stretching pitch-glide, 8-band DAG cubic cascade + passive source depletion, free-ring `NoteOff`.
  - `SnareMembrane`: `donjmilligan/drum-foundary` (2026) + `rodrigodzf/jaxdiffmodal` (DAFx 2025) fast air-loaded Bessel membrane + body-coupled snare wire bed, free-ring `NoteOff`.
  - `Body`: Das et al. `orchidas/DiffGFDN` (IEEE TASLP 2025) 2-group Givens-coupled orthogonal FDN + unified CPU/WGSL 256-mode Stage-1 over `GpuUploadFrame` / `GpuReadbackFrame`.
- Production Targets:
  - `target/release/amphion` (`--backend auto|gpu|gpu-async|simd`, scalar-only `ebur128-stream`)
  - `target/release/libamphion_vst3.so` (`amphion-gpu` linked & installed in `AmphionPlugin::initialize`)
- External Blockers:
  - Commercial Native Instruments Kontakt is NOT installed on `mechanic`; fake `*_kontakt_24bit*` labels removed and open-source `sfizz` 16-bit SFZ baselines labeled truthfully.
