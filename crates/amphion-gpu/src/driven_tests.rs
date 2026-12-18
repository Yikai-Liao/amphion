use super::*;
#[test]
fn driven_entry_points_and_resync() {
    let patch = PatchState {
        archetype: amphion_core::Archetype::BronzeGong,
        params: Default::default(),
    };
    let mut gpu = match GpuDirectBodySolver::new() {
        Ok(gpu) => gpu,
        Err(e) if e.starts_with("no adapter:") => {
            println!("SKIP GPU: {e}");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    for rate in [1000.0, 44100.0, 47952.0, 96000.0] {
        for frames in [1, 128, 256] {
            gpu.prepare(rate, frames, &patch).unwrap();
            gpu.reset();
            let mut state = State::default();
            let cfg = configuration(rate, frames, &patch).unwrap();
            for epoch in 0..4 {
                let input: Vec<_> = (0..frames)
                    .map(|i| ((i + epoch * frames) as f32 * 0.017).sin() * 200.0)
                    .collect();
                let start = state;
                let mut expected = [0.0; 513];
                dispatch!(Level::new(), simd => reference(simd, &mut state, cfg, &input, &mut expected));
                if epoch == 2 {
                    continue;
                }
                if epoch == 3 {
                    // Restore the CPU-authoritative state after the missed GPU block.
                    gpu.upload(start);
                    gpu.reset = false;
                }
                let mut l = vec![0.0; frames];
                let mut r = l.clone();
                assert!(gpu.process_block(&input, &mut l, &mut r).used_gpu);
                let rms = (l
                    .iter()
                    .enumerate()
                    .map(|(i, l)| {
                        (l - expected[2 * i]).powi(2) as f64
                            + (r[i] - expected[2 * i + 1]).powi(2) as f64
                    })
                    .sum::<f64>()
                    / (2 * frames) as f64)
                    .sqrt();
                println!("driven rate={rate} frames={frames} epoch={epoch} RMS={rms:.8e}");
                assert!(rms < 1e-4);
            }
        }
    }
}
