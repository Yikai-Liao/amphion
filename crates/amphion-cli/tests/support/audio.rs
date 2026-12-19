use super::audio::{condition, measure};
#[test]
fn normalization_is_scalar_only_and_reports_bs1770_levels() {
    for rate in [44_100, 48_000, 96_000] {
        let source: Vec<f32> = (0..rate)
            .map(|i| {
                let t = f64::from(i) / f64::from(rate);
                (0.15 * (std::f64::consts::TAU * 997.0 * t).sin()
                    + 0.03 * (std::f64::consts::TAU * 8_003.0 * t).sin()) as f32
            })
            .collect();
        let mut left = source.clone();
        let mut right = source.clone();
        let levels = condition(&mut left, &mut right, rate, -23.0).unwrap();
        assert!((levels.integrated_lufs.unwrap() + 23.0).abs() < 0.01);
        assert!(levels.true_peak <= 10.0_f64.powf(-1.0 / 20.0) + 1e-6);
        let gain = left[123] / source[123];
        for (&a, &b) in left.iter().zip(&source) {
            assert!(
                (a - gain * b).abs() < 1e-7,
                "normalization changed waveform"
            );
        }
        assert_eq!(left, right);
    }
}
#[test]
fn silence_and_dc_are_reported_without_waveform_filtering() {
    let mut l = vec![0.01; 48_000];
    let mut r = l.clone();
    condition(&mut l, &mut r, 48_000, -23.0).unwrap();
    assert!(l.iter().all(|s| *s == l[0]));
    assert_eq!(
        measure(&[0.0; 64], &[0.0; 64], 48_000)
            .unwrap()
            .integrated_lufs,
        None
    );
}
