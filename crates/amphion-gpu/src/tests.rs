use super::*;
use amphion_core::{AmphionSynth, Archetype, NullProbe, SimdBodySolver};

fn patch(archetype: Archetype) -> PatchState {
    PatchState {
        archetype,
        params: Default::default(),
    }
}

#[test]
fn energy_rates_and_simd_vs_gpu_parity_across_all_archetypes() {
    let mut gpu = match GpuDirectBodySolver::new() {
        Ok(gpu) => {
            println!(
                "adapter: {} backend: {:?}",
                gpu.adapter_info().name,
                gpu.adapter_info().backend
            );
            Some(gpu)
        }
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            None
        }
        Err(e) => panic!("{e}"),
    };

    for archetype in [
        Archetype::ConcertPiano,
        Archetype::BowedCello,
        Archetype::BronzeGong,
        Archetype::SnareMembrane,
    ] {
        for rate in [44_100.0, 47_952.0, 96_000.0] {
            let p = patch(archetype);
            let mut simd_body = SimdBodySolver::default();
            simd_body.prepare(rate, 256, &p).unwrap();

            if let Some(gpu) = &mut gpu {
                gpu.prepare(rate, 256, &p).unwrap();
                gpu.reset();
            }

            let mut impulse = [0.0f32; 256];
            impulse[0] = 1.0;
            impulse[1] = -0.45;
            let mut prev_energy = f64::INFINITY;

            for block in 0..10 {
                let drive = if block == 0 { &impulse } else { &[0.0f32; 256] };
                let mut cpu_l = [0.0f32; 256];
                let mut cpu_r = [0.0f32; 256];
                let cpu_stats = simd_body.process_block(drive, &mut cpu_l, &mut cpu_r);
                assert!(cpu_l.iter().chain(&cpu_r).all(|v| v.is_finite()));
                if block > 0 {
                    assert!(cpu_stats.hamiltonian_energy_j <= prev_energy * (1.0 + 1e-6));
                }
                prev_energy = cpu_stats.hamiltonian_energy_j;

                if let Some(gpu) = &mut gpu {
                    let mut gpu_l = [0.0f32; 256];
                    let mut gpu_r = [0.0f32; 256];
                    let gpu_stats = gpu.process_block(drive, &mut gpu_l, &mut gpu_r);
                    assert!(gpu_stats.used_gpu);
                    assert!(!gpu_stats.deadline_missed);
                    assert!(gpu_stats.shader_duration_ns > 0);
                    let rms = (cpu_l
                        .iter()
                        .zip(&gpu_l)
                        .chain(cpu_r.iter().zip(&gpu_r))
                        .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                        .sum::<f64>()
                        / 512.0)
                        .sqrt();
                    if block == 0 {
                        println!(
                            "{archetype:?} rate={rate} energy={:.6e} cpu_vs_gpu_rms={rms:.6e}",
                            gpu_stats.hamiltonian_energy_j
                        );
                    }
                    assert!(
                        rms < 1e-4,
                        "{archetype:?} rate={rate} block={block} RMS mismatch {rms}"
                    );
                }
            }
        }
    }
}

#[test]
fn async_coprocessor_hits_gpu_in_realtime_without_heap_allocations() {
    let probe_gpu = GpuDirectBodySolver::new();
    let has_gpu = match probe_gpu {
        Ok(_) => true,
        Err(ref e) if e.starts_with("no adapter:") => false,
        Err(e) => panic!("{e}"),
    };
    drop(probe_gpu);

    let p = patch(Archetype::BowedCello);
    let mut cpu_synth = AmphionSynth::new(48_000.0, 256, p.clone()).unwrap();
    let mut gpu_synth = AmphionSynth::new(48_000.0, 256, p).unwrap();
    let coproc = GpuBodyCoProcessor::new();
    println!(
        "coproc worker alive at start: {}",
        coproc.sync.alive.load(Ordering::Acquire)
    );
    gpu_synth.set_body_coprocessor(Some(Box::new(coproc)));

    cpu_synth.note_on(48, 0.85);
    gpu_synth.note_on(48, 0.85);

    let mut gpu_hits = 0usize;
    let total_blocks = 40usize;
    let mut max_rms = 0.0f64;

    for _ in 0..total_blocks {
        let mut cl = [0.0f32; 256];
        let mut cr = [0.0f32; 256];
        let mut gl = [0.0f32; 256];
        let mut gr = [0.0f32; 256];
        cpu_synth.process_block(&mut cl, &mut cr, &mut NullProbe);
        let frame = assert_no_alloc::assert_no_alloc(|| {
            gpu_synth.process_block(&mut gl, &mut gr, &mut NullProbe)
        });
        if frame.used_gpu {
            gpu_hits += 1;
        }
        let rms = (cl
            .iter()
            .zip(&gl)
            .chain(cr.iter().zip(&gr))
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 512.0)
            .sqrt();
        max_rms = max_rms.max(rms);
    }
    println!("async GPU hits: {gpu_hits}/{total_blocks}, max synth parity RMS={max_rms:.6e}");
    assert!(max_rms < 1e-4, "CPU vs async GPU synth drift {max_rms}");
    if has_gpu {
        assert!(
            gpu_hits * 100 >= total_blocks * 80,
            "expected >= 80% GPU block hit rate, got {gpu_hits}/{total_blocks}"
        );
    }
}

#[test]
fn deadline_epoch_fallback() {
    let p = patch(Archetype::BronzeGong);
    let (send, _jobs) = rtrb::RingBuffer::new(2);
    let (mut results, recv) = rtrb::RingBuffer::new(2);
    let tables = build_tables(47_952.0, 256, &p).unwrap();
    let mut gfdn = CoupledDiffGfdn::default();
    gfdn.prepare(47_952.0, &p);
    let mut body = GpuBodyCoProcessor {
        state: State::default(),
        tables,
        gfdn: gfdn.clone(),
        capacity: MAX_BLOCK_FRAMES,
        epoch: 7,
        level: Level::new(),
        send,
        recv,
        sync: Arc::new(WorkerSync {
            stop: AtomicBool::new(false),
            alive: AtomicBool::new(false),
            active_epoch: AtomicU64::new(0),
            last_gpu_epoch: AtomicU64::new(0),
        }),
        worker: None,
    };
    let mut expected_state = State::default();
    let mut expected_gfdn = gfdn;
    for _ in 0..4 {
        let mut poison = GpuReadbackFrame::default();
        poison.body_left.fill(99.0);
        results
            .push(Completion {
                epoch: body.epoch,
                readback: poison,
            })
            .ok()
            .unwrap();

        let mut upload = tables.upload_header;
        upload.frame_count = 256;
        upload.bridge_excitation.fill(0.25);
        let mut rb = GpuReadbackFrame::default();
        dispatch!(Level::new(), simd => reference_stage1(simd, &mut expected_state, &tables, &upload, &mut rb));
        let mut wanted_l = [0.0f32; 256];
        let mut wanted_r = [0.0f32; 256];
        finalize_stereo(
            &tables,
            &mut expected_gfdn,
            &upload,
            &rb,
            &mut wanted_l,
            &mut wanted_r,
            false,
            true,
        );

        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        let stats = body.process_block(&[0.25; 256], &mut l, &mut r);
        assert!(!stats.used_gpu);
        assert!(stats.deadline_missed);
        assert_eq!(l[127], wanted_l[127]);
        assert_eq!(body.state.words, expected_state.words);
    }
    body.reset();
    assert_eq!(body.state.words, State::default().words);
    assert!(build_tables(f64::NAN, 256, &p).is_err());
}
