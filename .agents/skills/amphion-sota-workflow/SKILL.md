---
name: amphion-sota-workflow
description: >-
  Operational runbook for Amphion physical-instrument worktree development, fast Stage-1/2
  calibration, multi-agent branch integration, and Paperclip A/B listening portal sync. Use
  when calibrating instruments, managing share worktrees, integrating verified branches, or
  deploying approved audio renders to paperclip.lyk-ai.com.
---

# Amphion SOTA Engineering & Delivery Runbook

## 1. Worktree & Shared Build Cache Hygiene
1. Always share the single build cache and put environment variables **before** `nice -n 15`:
   ```bash
   CARGO_TARGET_DIR=/home/lyk/code/amphion/target CARGO_BUILD_JOBS=3 RAYON_NUM_THREADS=3 OMP_NUM_THREADS=2 nice -n 15 \
     cargo build --release -p amphion-eval --example render_sota --example calibrate_sota
   ```
   (Scale `CARGO_BUILD_JOBS=4` / `RAYON_NUM_THREADS=5..6` only when the user explicitly confirms the workstation is dedicated/idle.)
2. Pass `--repo-root <worktree>` (or `AMPHION_REPO_ROOT=<worktree>`) to `render_sota` and `calibrate_sota` so worktrees reuse precompiled binaries without recompiling duplicate 2 GB `target/` trees.
3. `workspace:"share"` worktrees inherit any uncommitted dirty files from the parent checkout. Inspect `git status` immediately on startup, discard unrelated inherited files inside your own share worktree (`git checkout -- .` before branching), and `git add` **strictly scoped files** when committing.
4. Wrap every GPU test, render, or benchmark in `flock /tmp/amphion_gpu.lock`.

## 2. Fast Inner-Loop Calibration & Final Validation
1. **Root-cause diagnosis first**: Read full instrument source, listen to `master.wav` vs current render (`<= 2` audio files per turn), and verify physical causes before editing or calibrating.
2. **Fast Stage-1 SI exploration**: Use bounded durations (`--max-seconds 6.0..10.0`) and `audit_instrument.py --no-plot` during inner optimization iterations to avoid burning 20–40 min per trial on full renders and matplotlib plotting.
3. **Stage-2 passive BPTT**: Run `--stage2-only --verify-fd` confirming `max_rel_err < 1e-5`, and always ablate `--bptt` vs `--no-bptt` on full-duration wet & pure-dry (`--dry` / `room_mix == 0.0`) renders before adopting a BPTT preset.
4. **Final full-duration gate**: Render full-duration wet AND pure-dry WAVs, measure single-core CPU RTF (`RAYON_NUM_THREADS=1`), run full plotted `audit_instrument.py` (without `--no-plot`), and blind-listen before handing off objective `{branch, commit, worktree, scope}` metadata to an independent verifier.

## 3. Safe Multi-Branch Verification & Integration
1. Immediately pin every verifier-`APPROVED` commit to a local ref (`git branch -f verified/<target>-<shortsha> <sha>`) and copy its verified wet/dry WAVs and audit PNG into scratch before killing the author's worktree.
2. Integrate verified commits onto an integration branch inside a dedicated share worktree (`integration/sota-wave`), verifying `cargo clippy --workspace --all-targets -- -D warnings` (0 warnings) and full regression tests — never run `git checkout` in `/home/lyk/code/amphion` while another agent is writing there.
3. Once main checkout is clean, fast-forward `main` and push `origin/main` promptly; keep all `*.wav`, `*.mp3`, and `benchmarks/**/audit/*.png` gitignored.

## 4. Paperclip A/B Portal Sync (`https://paperclip.lyk-ai.com/`)
1. Run from a clean verified worktree (never dirtying `/home/lyk/code/amphion`): ensure missing gitignored `master.wav`/baselines are linked read-only, stage ONLY verifier-`APPROVED` `renders/amphion_*_sota.wav` & `audit/visual_diff_*.png`, and remove obsolete `[UNVERIFIED WIP]` renders.
2. Refresh `metrics/amphion_*_sota.json` via `benchmarks/.venv/bin/python benchmarks/eval_acoustics.py` (and `audit_instrument.py --no-plot`) so `manifest.json` metrics match the uploaded audio exactly.
3. Run `bash web/ab-listening/sync_to_paperclip.sh` and confirm live `HTTP 200` / `Range 206` spot checks on `https://paperclip.lyk-ai.com/`.
