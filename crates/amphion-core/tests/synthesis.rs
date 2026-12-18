//! Behavioral coverage through the public narrow-waist API.

use amphion_core::{
    AmphionSynth, Archetype, BlockTelemetryFrame, BodyBlockStats, BodyCoProcessor, CaptureProbe,
    MAX_BLOCK_FRAMES, MAX_VOICES, MacroParams, ModalSolver, NullProbe, PARAM_METADATA, PatchState,
    SimdBodySolver, param_id,
};

fn patch(archetype: Archetype) -> PatchState {
    PatchState {
        archetype,
        params: MacroParams::default(),
    }
}

fn synth() -> AmphionSynth {
    AmphionSynth::new(48_000.0, MAX_BLOCK_FRAMES, patch(Archetype::ConcertPiano)).unwrap()
}

#[test]
fn all_archetypes_render_finite_audible_stereo_at_common_rates() {
    for rate in [44_100.0, 47_952.0, 48_000.0, 96_000.0] {
        for archetype in [
            Archetype::ConcertPiano,
            Archetype::BowedCello,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ] {
            let mut synth = AmphionSynth::new(rate, 256, patch(archetype)).unwrap();
            let mut left = [0.0; 256];
            let mut right = [0.0; 256];
            let silent = synth.process_block(&mut left, &mut right, &mut NullProbe);
            assert_eq!(silent.peak_output, 0.0);
            synth.note_on(48, 0.8);
            synth.note_on(55, 0.6);
            synth.note_on(60, 0.7);
            let mut peak = 0.0_f64;
            let mut stereo_difference = 0.0;
            for _ in 0..32 {
                let stats = synth.process_block(&mut left, &mut right, &mut NullProbe);
                assert!(stats.linear_energy_j.is_finite());
                assert!(stats.kinetic_energy_j.is_finite());
                assert!(stats.linear_energy_j >= 0.0);
                assert!(stats.active_modes >= 3);
                assert!(!stats.used_gpu);
                assert!(!stats.deadline_missed);
                peak = peak.max(stats.peak_output);
                for (l, r) in left.iter().zip(right) {
                    assert!(l.is_finite() && r.is_finite());
                    stereo_difference += f64::from((l - r).abs());
                }
            }
            assert!(peak > 1e-5, "{archetype:?} at {rate} produced silence");
            assert!(stereo_difference > 1e-5);
        }
    }
}

#[test]
fn polyphony_is_bounded_and_probe_gets_returned_telemetry() {
    let mut synth = synth();
    for note in 30..30 + MAX_VOICES as u8 + 10 {
        synth.note_on(note, 0.8);
    }
    let mut probe = CaptureProbe::default();
    let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut probe);
    assert!(stats.active_modes > MAX_VOICES as u32);
    assert!(stats.active_modes <= MAX_VOICES as u32 * 64);
    assert_eq!(probe.frames.len(), 1);
    assert_eq!(probe.frames[0].active_modes, stats.active_modes);
    assert_eq!(probe.frames[0].peak_output, stats.peak_output);
    assert_eq!(probe.frames[0].linear_energy_j, stats.linear_energy_j);
    synth.reset();
    let stats = synth.process_block(&mut [f32::NAN; 64], &mut [f32::NAN; 64], &mut NullProbe);
    assert_eq!(stats.peak_output, 0.0);
    assert_eq!(stats.active_modes, 0);
    assert_eq!(stats.linear_energy_j, 0.0);
}

#[test]
fn parameter_changes_use_shared_ids_and_preserve_sanitized_patch() {
    let mut synth = synth();
    for (index, metadata) in PARAM_METADATA.iter().enumerate() {
        assert!(synth.set_macro_param(metadata.param_id(), 0.75));
        assert_eq!(synth.patch().params.as_array()[index], 0.75);
    }
    let before = synth.patch().clone();
    assert!(!synth.set_macro_param(0, 0.1));
    assert_eq!(synth.patch(), &before);
    assert!(synth.set_macro_param(param_id("body.size"), f64::INFINITY));
    assert_eq!(synth.patch().params.body_size, 1.0);
    let mut invalid = patch(Archetype::BronzeGong);
    invalid.params.exciter_friction = f64::NAN;
    invalid.params.perf_damping_pedal = -1.0;
    synth.set_patch(invalid);
    assert!(synth.patch().params.is_valid());
    assert_eq!(synth.patch().archetype, Archetype::BronzeGong);
}

fn released_energy(pedal: u8) -> f64 {
    let mut synth = synth();
    synth.note_on(60, 1.0);
    synth.control_change(64, pedal);
    synth.note_off(60);
    let mut stats = BlockTelemetryFrame::default();
    for _ in 0..64 {
        stats = synth.process_block(&mut [0.0; 256], &mut [0.0; 256], &mut NullProbe);
    }
    stats.kinetic_energy_j + stats.linear_energy_j + stats.body_energy_j
}

#[test]
fn pedal_sustains_released_voices_and_midi_silence_is_immediate() {
    assert!(released_energy(127) > released_energy(0) * 2.0);
    let mut synth = synth();
    synth.note_on(60, 0.8);
    synth.control_change(123, 0);
    let stats = synth.process_block(&mut [0.0; 32], &mut [0.0; 32], &mut NullProbe);
    assert!(stats.peak_output > 0.0);
    synth.control_change(120, 0);
    let stats = synth.process_block(&mut [0.0; 32], &mut [0.0; 32], &mut NullProbe);
    assert_eq!(stats.peak_output, 0.0);
    synth.note_on(60, 0.0);
    synth.note_on(255, 1.0);
    synth.note_on(60, f64::NAN);
    let stats = synth.process_block(&mut [0.0; 32], &mut [0.0; 32], &mut NullProbe);
    assert_eq!(stats.active_modes, 0);
}

#[test]
fn invalid_configuration_is_rejected_and_variable_blocks_work() {
    for rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(AmphionSynth::new(rate, 256, patch(Archetype::ConcertPiano)).is_err());
    }
    for size in [0, MAX_BLOCK_FRAMES + 1] {
        assert!(AmphionSynth::new(48_000.0, size, patch(Archetype::ConcertPiano)).is_err());
    }
    let mut synth = synth();
    synth.note_on(60, 1.0);
    assert!(synth.set_sample_rate(f64::NAN).is_err());
    for rate in [44_100.0, 96_000.0, 48_000.0] {
        synth.set_sample_rate(rate).unwrap();
        for frames in [0, 1, 3, 31, 64, 255, 256] {
            let mut left = [f32::NAN; 256];
            let mut right = [f32::NAN; 256];
            let stats =
                synth.process_block(&mut left[..frames], &mut right[..frames], &mut NullProbe);
            assert!(stats.peak_output.is_finite());
            assert!(
                left[..frames]
                    .iter()
                    .chain(&right[..frames])
                    .all(|x| x.is_finite())
            );
            assert!(left[frames..].iter().all(|x| x.is_nan()));
        }
    }
}

#[test]
#[should_panic(expected = "assertion")]
fn unequal_stereo_lengths_are_rejected() {
    synth().process_block(&mut [0.0; 64], &mut [0.0; 63], &mut NullProbe);
}

#[test]
#[should_panic(expected = "assertion")]
fn oversized_blocks_are_rejected() {
    synth().process_block(&mut [0.0; 257], &mut [0.0; 257], &mut NullProbe);
}

#[test]
fn block_partitioning_does_not_change_the_audio() {
    let mut whole = synth();
    let mut split = synth();
    whole.note_on(60, 0.8);
    split.note_on(60, 0.8);
    let mut left = [0.0; 256];
    let mut right = [0.0; 256];
    let mut split_left = [0.0; 256];
    let mut split_right = [0.0; 256];
    whole.process_block(&mut left, &mut right, &mut NullProbe);
    for (l, r) in split_left.chunks_mut(17).zip(split_right.chunks_mut(17)) {
        split.process_block(l, r, &mut NullProbe);
    }
    assert_eq!(left, split_left);
    assert_eq!(right, split_right);
}

struct TestBody {
    calls: usize,
    reject_prepare: bool,
    missed_call: usize,
    invalid_call: usize,
}

impl BodyCoProcessor for TestBody {
    fn prepare(&mut self, _: f64, _: usize, _: &PatchState) -> Result<(), &'static str> {
        if self.reject_prepare {
            Err("no device")
        } else {
            Ok(())
        }
    }

    fn reset(&mut self) {
        self.calls = 0;
    }

    fn process_block(&mut self, _: &[f32], left: &mut [f32], right: &mut [f32]) -> BodyBlockStats {
        self.calls += 1;
        left.fill(if self.calls == self.invalid_call {
            f32::NAN
        } else {
            0.25
        });
        right.fill(-0.125);
        BodyBlockStats {
            hamiltonian_energy_j: 0.5,
            shader_duration_ns: 123,
            wakeup_duration_ns: 456,
            used_gpu: true,
            deadline_missed: self.calls == self.missed_call,
        }
    }
}

fn accelerator(reject: bool, missed: usize, invalid: usize) -> Box<dyn BodyCoProcessor> {
    Box::new(TestBody {
        calls: 0,
        reject_prepare: reject,
        missed_call: missed,
        invalid_call: invalid,
    })
}

#[test]
fn gpu_deadlines_and_invalid_samples_select_the_current_cpu_state() {
    let mut reference = synth();
    let mut accelerated = synth();
    assert!(
        accelerated
            .set_body_coprocessor(Some(accelerator(false, 2, 3)))
            .is_none()
    );
    reference.note_on(60, 0.8);
    accelerated.note_on(60, 0.8);
    for call in 1..=4 {
        let mut expected_left = [0.0; 64];
        let mut expected_right = [0.0; 64];
        let mut left = [0.0; 64];
        let mut right = [0.0; 64];
        reference.process_block(&mut expected_left, &mut expected_right, &mut NullProbe);
        let stats = accelerated.process_block(&mut left, &mut right, &mut NullProbe);
        assert_eq!(stats.gpu_shader_ns, 123);
        assert_eq!(stats.gpu_wakeup_ns, 456);
        assert!(stats.body_energy_j.is_finite());
        if [2, 3].contains(&call) {
            assert!(!stats.used_gpu);
            assert!(stats.deadline_missed);
            assert_eq!(left, expected_left);
            assert_eq!(right, expected_right);
        } else {
            assert!(stats.used_gpu);
            assert!(!stats.deadline_missed);
            assert_eq!(stats.body_energy_j, 0.5);
            assert_eq!(left, [0.25; 64]);
            assert_eq!(right, [-0.125; 64]);
        }
    }
    assert!(accelerated.set_body_coprocessor(None).is_some());
    let mut left = [0.0; 64];
    let mut right = [0.0; 64];
    let mut expected_left = [0.0; 64];
    let mut expected_right = [0.0; 64];
    accelerated.process_block(&mut left, &mut right, &mut NullProbe);
    reference.process_block(&mut expected_left, &mut expected_right, &mut NullProbe);
    assert_eq!(left, expected_left);
    assert_eq!(right, expected_right);
}

#[test]
fn unavailable_coprocessor_uses_builtin_and_reset_reaches_installed_processor() {
    let mut synth = synth();
    synth.set_body_coprocessor(Some(accelerator(true, 0, 0)));
    synth.note_on(60, 0.8);
    let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut NullProbe);
    assert!(!stats.used_gpu);
    assert!(stats.peak_output > 0.0);
    synth.set_body_coprocessor(Some(accelerator(false, 1, 0)));
    let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut NullProbe);
    assert!(stats.deadline_missed);
    synth.reset();
    let stats = synth.process_block(&mut [0.0; 64], &mut [0.0; 64], &mut NullProbe);
    assert!(stats.deadline_missed);
    assert_eq!(stats.peak_output, 0.0);
}

#[test]
fn builtin_body_has_a_passive_tail_and_reset_clears_energy() {
    let mut body = SimdBodySolver::default();
    body.prepare(48_000.0, 256, &patch(Archetype::ConcertPiano))
        .unwrap();
    let mut input = [0.0; 256];
    input[0] = 1.0;
    let mut stats = body.process_block(&input, &mut [0.0; 256], &mut [0.0; 256]);
    assert!(stats.hamiltonian_energy_j > 0.0);
    for _ in 0..32 {
        let next = body.process_block(&[0.0; 256], &mut [0.0; 256], &mut [0.0; 256]);
        assert!(next.hamiltonian_energy_j <= stats.hamiltonian_energy_j);
        stats = next;
    }
    body.reset();
    let stats = body.process_block(&[0.0; 256], &mut [0.0; 256], &mut [0.0; 256]);
    assert_eq!(stats, BodyBlockStats::default());
}

#[test]
fn modal_solver_retained_modes_remain_finite_near_the_culling_boundary() {
    for rate in [44_100.0, 48_000.0, 96_000.0] {
        let mut modal = ModalSolver::new(rate, &[100.0, rate * 0.45, rate * 0.6], 2.0).unwrap();
        modal.excite(1.0);
        for _ in 0..4096 {
            assert!(modal.step().is_finite(), "unstable modal state at {rate}");
        }
    }
}
