use super::*;

#[test]
fn driven_entry_points_and_resync() {
    let patch = PatchState {
        archetype: amphion_core::Archetype::ConcertPiano,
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
    for rate in [1_000.0, 44_100.0, 47_952.0, 96_000.0] {
        for frames in [1, 128, 256] {
            gpu.prepare(rate, frames, &patch).unwrap();
            gpu.reset();
            let mut state = State::default();
            let tables = build_tables(rate, frames, &patch).unwrap();
            let mut cpu_gfdn = CoupledDiffGfdn::default();
            cpu_gfdn.prepare(rate, &patch);

            for epoch in 0..4 {
                let input: Vec<f32> = (0..frames)
                    .map(|i| ((i + epoch * frames) as f32 * 0.017).sin() * 1.0)
                    .collect();
                let start_state = state;
                let mut upload = tables.upload_header;
                upload.frame_count = frames as u32;
                upload.bridge_excitation[..frames].copy_from_slice(&input);
                let mut rb = GpuReadbackFrame::default();
                dispatch!(Level::new(), simd => reference_stage1(simd, &mut state, &tables, &upload, &mut rb));
                let mut expected_l = vec![0.0f32; frames];
                let mut expected_r = vec![0.0f32; frames];
                finalize_stereo(
                    &tables,
                    &mut cpu_gfdn,
                    &upload,
                    &rb,
                    &mut expected_l,
                    &mut expected_r,
                    false,
                    false,
                );

                if epoch == 2 {
                    // Simulate a skipped GPU dispatch while Stage-2 GFDN advances on CPU.
                    gpu.gfdn = cpu_gfdn.clone();
                    continue;
                }
                if epoch == 3 {
                    // Resynchronize GPU modal state from the CPU-authoritative shadow state.
                    gpu.upload_state(&start_state);
                    gpu.reset_pending = false;
                }
                let mut l = vec![0.0f32; frames];
                let mut r = vec![0.0f32; frames];
                let stats = gpu.process_block(&input, &mut l, &mut r);
                assert!(stats.used_gpu);
                let rms = (l
                    .iter()
                    .zip(&expected_l)
                    .chain(r.iter().zip(&expected_r))
                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                    .sum::<f64>()
                    / (2 * frames) as f64)
                    .sqrt();
                println!("driven rate={rate} frames={frames} epoch={epoch} RMS={rms:.8e}");
                assert!(rms < 1e-4);
            }
        }
    }
}
