# Overhaul execution record

## Scope and constraints

Starting revision 7cc9a6bc6f94bc0eb43f0590c8a89face1a846e5 on refactor/slim-workspace.
Dispatch authority is /home/lyk/code/.amphion-specs/overhaul_contract.md.
All changes are local. No push or PR is authorized.
Production DSP changes require staged open-source equations and dry integration evidence.
Tests retain all behavioral assertions except tests of explicitly deleted dead APIs.

## Stop-bleeding slice

Restored the full body configuration from 6bf36ad alongside piano radiation exponent 1.35
and hammer click scale 20.0. Kept midly bend.as_f64().
A partial body restoration failed the frozen Bach onset assertion at
crates/amphion-core/tests/physics_verification.rs:224. Full restoration passed.
Removed unused modal/scattering facades, pedal helper and unpopulated diagnostics.
Kept contact_stick_duty for production instrumentation in the model slice.
Replaced the CLI output filter and ad hoc meter with ebur128-stream 0.2.
Normalization applies scalar gain only and reports DC means.

Verification logs are under tmp/ during execution.
cargo test --workspace --release passed after full restoration.
cargo fmt --all -- --check passed.
Clippy currently fails on the locked nih_plug export macro expanding the upstream
vst3_com trailing-semicolon lint. No behavioral assertion has been weakened.

## Grounding blockers

The staged oss_sota directory has no distributed snare-wire collision implementation
or complete parameter table. Snare replacement is BLOCKED by worker Gate 1.
The staged bowed MATLAB damping function includes -omega/18000, while the C++
ComputeDampCoeff uses integer division static_cast<float>(-1 / 18000), yielding zero.
The MATLAB equation is the authority for that coefficient.

## Remaining acceptance

Reconcile and implement available source-grounded models and Givens body.
Unify production CPU/GPU equations and live buffer ABI, wire plugin and CLI.
Run dry probes, full machine gates and production builds.
Repair benchmark provenance and render exact requested MIDIs.
Record any remaining blockers honestly and retain reproducible evidence.
