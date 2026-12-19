use super::*;
fn patch() -> PatchState {
    PatchState {
        archetype: amphion_core::Archetype::BronzeGong,
        params: Default::default(),
    }
}
fn cpu(state: &mut State, cfg: Config, input: &[f32]) -> [f32; 513] {
    let mut audio = [0.0; 513];
    dispatch!(Level::new(), simd => reference(simd, state, cfg, input, &mut audio));
    audio
}
#[test]
fn energy_rates_and_gpu_parity() {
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
    for rate in [44100.0, 47952.0, 96000.0] {
        let cfg = configuration(rate, 256, &patch()).unwrap();
        assert_eq!(cfg.dt, (1.0 / rate) as f32);
        let mut state = State::default();
        state.words[0] = 0.01;
        state.words[1] = -0.005;
        let stretch = state.words[0].powi(2) + (1.0 + 1.0 / 7.0) * state.words[1].powi(2);
        state.words[512] = (1.0 + 0.5 * cfg.k * stretch * stretch).sqrt();
        if let Some(gpu) = &mut gpu {
            gpu.cfg = cfg;
            gpu.upload(state);
            gpu.reset = false;
        }
        let mut energy = f32::INFINITY;
        let mut gpu_energy = f32::INFINITY;
        for block in 0..12 {
            let audio = cpu(&mut state, cfg, &[0.0; 256]);
            assert!(audio.iter().all(|v| v.is_finite()));
            assert!(audio[512] <= energy * (1.0 + 2e-5));
            energy = audio[512];
            if let Some(gpu) = &mut gpu {
                let actual = gpu.render(&[0.0; 256]).unwrap();
                assert!(actual[512] <= gpu_energy * (1.0 + 2e-5));
                gpu_energy = actual[512];
                assert!(actual[512] <= energy * 1.001 + 1e-5);
                let rms = (audio[..512]
                    .iter()
                    .zip(&actual)
                    .map(|(a, b)| (a - b).powi(2) as f64)
                    .sum::<f64>()
                    / 512.0)
                    .sqrt();
                println!("rate={rate} block={block} energy={energy:.8e} parity RMS={rms:.8e}");
                assert!(rms < 1e-4);
            }
        }
    }
}
#[test]
fn deadline_epoch_fallback() {
    // A disconnected worker makes missing deadlines deterministic.
    let (send, _jobs) = rtrb::RingBuffer::new(1);
    let (mut results, recv) = rtrb::RingBuffer::new(1);
    let cfg = configuration(47952.0, 256, &patch()).unwrap();
    let mut body = GpuBodyCoProcessor {
        state: State::default(),
        cfg,
        capacity: N,
        epoch: 7,
        level: Level::new(),
        send,
        recv,
        stop: Arc::new((AtomicBool::new(false), AtomicU64::new(0))),
        gpu_nanos: 0,
        cpu_nanos: 0,
        worker: None,
    };
    let mut expected = State::default();
    for _ in 0..4 {
        results
            .push(Completion {
                epoch: body.epoch,
                audio: [99.0; 513],
                nanos: 0,
            })
            .ok()
            .unwrap();
        let wanted = cpu(&mut expected, cfg, &[0.25; 256]);
        let mut l = [0.0; 256];
        let mut r = l;
        let stats = body.process_block(&[0.25; 256], &mut l, &mut r);
        assert!(!stats.used_gpu);
        assert!(stats.deadline_missed);
        assert_eq!(l[127], wanted[254]);
        assert_eq!(body.state.words, expected.words);
    }
    body.reset();
    assert_eq!(body.state.words, State::default().words);
    assert!(configuration(f64::NAN, 256, &patch()).is_err());
}
