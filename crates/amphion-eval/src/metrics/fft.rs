//! Pure-Rust radix-2 FFT, centered Hann STFT power spectra, and ERB band masks.
//!
//! Matches `benchmarks/eval_acoustics.py`'s exact periodic/symmetric Hann windowing
//! and one-sided mean-square power normalization with zero external C dependencies.

use std::f64::consts::TAU;

/// Smallest power of two `>= n.max(1)`.
#[inline]
pub(crate) fn next_pow2(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

/// Precomputed bit-reversal and twiddle plan for a power-of-two radix-2 FFT.
#[derive(Clone, Debug)]
pub(crate) struct Radix2Fft {
    size: usize,
    bit_rev: Vec<usize>,
    twiddle_cos: Vec<f64>,
    twiddle_sin: Vec<f64>,
}

impl Radix2Fft {
    /// Builds a reusable radix-2 FFT plan for `size` (must be a power of two).
    pub(crate) fn new(size: usize) -> Self {
        assert!(size.is_power_of_two(), "FFT size must be a power of two");
        let bits = size.trailing_zeros();
        let mut bit_rev = vec![0_usize; size];
        for (i, slot) in bit_rev.iter_mut().enumerate() {
            *slot = if bits == 0 {
                0
            } else {
                i.reverse_bits() >> (usize::BITS - bits)
            };
        }
        let half = size / 2;
        let mut twiddle_cos = Vec::with_capacity(half);
        let mut twiddle_sin = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -TAU * (k as f64) / (size as f64);
            let (s, c) = angle.sin_cos();
            twiddle_cos.push(c);
            twiddle_sin.push(s);
        }
        Self {
            size,
            bit_rev,
            twiddle_cos,
            twiddle_sin,
        }
    }

    /// Computes one-sided squared magnitude `|X[k]|^2` for `k in 0..=size/2` from real input.
    pub(crate) fn real_power_spectrum(&self, input: &[f64], out_sq: &mut [f64]) {
        let mut re = vec![0.0_f64; self.size];
        let mut im = vec![0.0_f64; self.size];
        self.real_power_spectrum_with_scratch(input, &mut re, &mut im, out_sq);
    }

    /// Computes in-place forward complex radix-2 DFT `X[k] = sum_n x[n] * exp(-j*2*pi*k*n/N)`.
    ///
    /// Inputs `(re, im)` must have length `>= self.size` in natural time order; upon return
    /// they hold the complex spectrum in natural frequency order.
    pub(crate) fn complex_fft_in_place(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.size;
        for (i, &rev) in self.bit_rev.iter().enumerate() {
            if i < rev {
                re.swap(i, rev);
                im.swap(i, rev);
            }
        }
        let mut len = 2_usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut base = 0_usize;
            while base < n {
                for j in 0..half {
                    let tw = j * step;
                    let wr = self.twiddle_cos[tw];
                    let wi = self.twiddle_sin[tw];
                    let u_r = re[base + j];
                    let u_i = im[base + j];
                    let t_r = wr * re[base + j + half] - wi * im[base + j + half];
                    let t_i = wr * im[base + j + half] + wi * re[base + j + half];
                    re[base + j] = u_r + t_r;
                    im[base + j] = u_i + t_i;
                    re[base + j + half] = u_r - t_r;
                    im[base + j + half] = u_i - t_i;
                }
                base += len;
            }
            len <<= 1;
        }
    }

    /// Computes one-sided squared magnitude reusing caller-provided `re`/`im` scratch buffers.
    pub(crate) fn real_power_spectrum_with_scratch(
        &self,
        input: &[f64],
        re: &mut [f64],
        im: &mut [f64],
        out_sq: &mut [f64],
    ) {
        let n = self.size;
        im[..n].fill(0.0);
        for (i, slot) in re[..n].iter_mut().enumerate() {
            *slot = input.get(i).copied().unwrap_or(0.0);
        }
        self.complex_fft_in_place(re, im);
        let bins = n / 2 + 1;
        for k in 0..bins {
            out_sq[k] = re[k] * re[k] + im[k] * im[k];
        }
    }
}

/// Periodic Hann window (`signal.windows.hann(size, sym=False)`).
pub(crate) fn periodic_hann(size: usize) -> (Vec<f64>, f64) {
    let mut win = Vec::with_capacity(size);
    let mut energy = 0.0_f64;
    let inv = if size > 0 { 1.0 / size as f64 } else { 0.0 };
    for i in 0..size {
        let w = 0.5 * (1.0 - (TAU * i as f64 * inv).cos());
        energy += w * w;
        win.push(w);
    }
    (win, energy)
}

/// Symmetric Hann window (`np.hanning(size)`).
pub(crate) fn symmetric_hann(size: usize) -> Vec<f64> {
    if size <= 1 {
        return vec![1.0; size];
    }
    let denom = (size - 1) as f64;
    (0..size)
        .map(|i| 0.5 * (1.0 - (TAU * i as f64 / denom).cos()))
        .collect()
}

/// Centered periodic Hann-windowed one-sided STFT power spectrum normalized to mean-square units.
///
/// Matches `benchmarks/eval_acoustics.py::centered_stft_power` bin-for-bin.
/// Returns flattened `[n_frames * n_bins]` and `(n_frames, n_bins)`.
pub(crate) fn centered_stft_power(
    samples: &[f64],
    size: usize,
    hop: usize,
    total_len: usize,
) -> (Vec<f64>, usize, usize) {
    let plan = Radix2Fft::new(size);
    let (win, win_energy) = periodic_hann(size);
    centered_stft_power_with_plan(&plan, &win, win_energy, samples, size, hop, total_len)
}

/// Centered STFT reusing a precomputed [`Radix2Fft`] plan and periodic Hann window.
pub(crate) fn centered_stft_power_with_plan(
    plan: &Radix2Fft,
    win: &[f64],
    win_energy: f64,
    samples: &[f64],
    size: usize,
    hop: usize,
    total_len: usize,
) -> (Vec<f64>, usize, usize) {
    let n_centers = total_len.max(1).div_ceil(hop.max(1)).max(1);
    let n_bins = size / 2 + 1;
    let half = size / 2;
    let norm = 1.0 / (size as f64 * win_energy.max(1e-30));

    let mut frame_buf = vec![0.0_f64; size];
    let mut re = vec![0.0_f64; size];
    let mut im = vec![0.0_f64; size];
    let mut power = vec![0.0_f64; n_centers * n_bins];
    for f in 0..n_centers {
        let center = (f * hop) as isize;
        let start = center - half as isize;
        fill_windowed_frame(samples, start, win, &mut frame_buf);
        let row = &mut power[f * n_bins..(f + 1) * n_bins];
        plan.real_power_spectrum_with_scratch(&frame_buf, &mut re, &mut im, row);
        normalize_onesided_power(row, norm, size);
    }
    (power, n_centers, n_bins)
}

/// Single centered periodic Hann-windowed one-sided power spectrum matching `single_frame_power`.
pub(crate) fn single_frame_power(
    samples: &[f64],
    center: isize,
    size: usize,
    plan: &Radix2Fft,
    win: &[f64],
    win_energy: f64,
) -> Vec<f64> {
    let n_bins = size / 2 + 1;
    let mut frame_buf = vec![0.0_f64; size];
    fill_windowed_frame(samples, center - (size / 2) as isize, win, &mut frame_buf);
    let mut row = vec![0.0_f64; n_bins];
    plan.real_power_spectrum(&frame_buf, &mut row);
    normalize_onesided_power(&mut row, 1.0 / (size as f64 * win_energy.max(1e-30)), size);
    row
}

fn fill_windowed_frame(samples: &[f64], start: isize, win: &[f64], dst: &mut [f64]) {
    let n_samples = samples.len() as isize;
    for (i, slot) in dst.iter_mut().enumerate() {
        let idx = start + i as isize;
        let s = if idx >= 0 && idx < n_samples {
            samples[idx as usize]
        } else {
            0.0
        };
        *slot = s * win[i];
    }
}

fn normalize_onesided_power(row: &mut [f64], norm: f64, size: usize) {
    let last = row.len().saturating_sub(1);
    for (k, val) in row.iter_mut().enumerate() {
        let scale = if size > 1 && k > 0 && k < last {
            2.0 * norm
        } else {
            norm
        };
        *val *= scale;
    }
}

/// Computes bin index lists for `n_bands` ERB-spaced bands across `50 Hz .. min(16 kHz, sr / 2)`.
pub(crate) fn erb_band_bins(n_bins: usize, sample_rate_hz: f64, n_bands: usize) -> Vec<Vec<usize>> {
    let n_fft = ((n_bins - 1) * 2) as f64;
    let bin_hz = sample_rate_hz / n_fft;
    let erb = |hz: f64| (1.0 + 0.00437 * hz).ln();
    let low = erb(50.0);
    let high = erb(16_000.0_f64.min(0.5 * sample_rate_hz));

    (0..n_bands)
        .map(|b| {
            let f0 = ((low + (high - low) * b as f64 / n_bands as f64).exp() - 1.0) / 0.00437;
            let f1 = ((low + (high - low) * (b + 1) as f64 / n_bands as f64).exp() - 1.0) / 0.00437;
            (0..n_bins)
                .filter(|&k| {
                    let hz = k as f64 * bin_hz;
                    hz >= f0 && hz <= f1
                })
                .collect()
        })
        .collect()
}

/// Sums one-sided power bins inside `[low_hz, high_hz]`.
pub(crate) fn energy_between(power: &[f64], sample_rate_hz: f64, low_hz: f64, high_hz: f64) -> f64 {
    let n_fft = ((power.len() - 1) * 2) as f64;
    let bin_hz = sample_rate_hz / n_fft;
    power
        .iter()
        .enumerate()
        .filter_map(|(k, &p)| {
            let hz = k as f64 * bin_hz;
            (hz >= low_hz && hz <= high_hz).then_some(p)
        })
        .sum()
}

/// Computes power-weighted spectral centroid in hertz across `[low_hz, min(high_hz, sr / 2)]`.
pub(crate) fn spectral_centroid_from_power(
    power: &[f64],
    sample_rate_hz: f64,
    low_hz: f64,
    high_hz: f64,
) -> f64 {
    let n_fft = ((power.len() - 1) * 2) as f64;
    let bin_hz = sample_rate_hz / n_fft;
    let hi = high_hz.min(0.5 * sample_rate_hz);
    let mut e_sum = 0.0_f64;
    let mut f_sum = 0.0_f64;
    for (k, &p) in power.iter().enumerate() {
        let hz = k as f64 * bin_hz;
        if hz >= low_hz && hz <= hi {
            e_sum += p;
            f_sum += hz * p;
        }
    }
    if e_sum <= 1e-30 { 0.0 } else { f_sum / e_sum }
}
