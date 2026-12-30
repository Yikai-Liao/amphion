//! Stack-resident conservative `N+1`-port (`N <= MAX_SCHUR_PORTS - 1`) Woodbury / Schur-complement
//! bridge-slope coupler connecting plucked strings (`q`-coordinate boundary slope force
//! `F = -T dy/dx`) simultaneously to a soundboard [`ModalBank`] + [`ModalAccess`].
//!
//! Guarantees exact zero-work discrete energy conservation (`Delta H == 0` to `< 1e-13`)
//! across both polarizations and supports multi-zone bridge arrays (e.g., Guzheng's 21 movable
//! `雁柱` bridges grouped across 3 spatial soundboard zones of 7 strings each).

use super::string::PluckedString;
use crate::math::simd;
use crate::phs::{
    DiracJunction, MAX_SCHUR_PORTS, ModalAccess, ModalBank, PrimitiveUsageCounters,
    SchurPortWorkspace,
};
use fearless_simd::{Level, dispatch, prelude::*};
use fearless_simd_macros::simd;

#[allow(clippy::too_many_arguments)]
#[simd]
fn bridge_gather_and_scatter_simd<S: Simd>(
    simd: S,
    strings: &mut [PluckedString],
    port_to_str: &[usize],
    active_n: usize,
    c_bridge: f64,
    y_b: f64,
    v_b0: f64,
    dt: f64,
    is_vertical: bool,
    bridge_wake: bool,
) -> (f64, u64) {
    let lanes = S::f64s::LEN;
    let mut sum_w0 = 0.0_f64;
    let mut sum_ys = 0.0_f64;
    for &s in port_to_str.iter().take(active_n) {
        let st = &strings[s];
        let (bank, beta, y_raw, n_modes) = if is_vertical {
            (&st.vert_bank, &st.bridge_v_beta, st.bridge_v_y, st.n_vert)
        } else {
            (&st.horiz_bank, &st.bridge_h_beta, st.bridge_h_y, st.n_horiz)
        };
        let pr = bank.pitch_ratio;
        let n = n_modes.min(bank.padded_len);
        let vec_end = (n / lanes) * lanes;
        let mut acc = S::f64s::splat(simd, 0.0);
        let mut k = 0;
        while k < vec_end {
            acc += S::f64s::from_slice(simd, &beta[k..k + lanes])
                * S::f64s::from_slice(simd, &bank.q[k..k + lanes]);
            k += lanes;
        }
        let mut dot: f64 = acc.as_slice().iter().copied().sum();
        while k < n {
            dot += beta[k] * bank.q[k];
            k += 1;
        }
        sum_w0 += pr.sqrt() * dot;
        sum_ys += y_raw * pr;
    }

    let mut counters = PrimitiveUsageCounters::default();
    let (f_mid, w_b_mid) = DiracJunction::cayley_2way_counted(
        &mut counters,
        c_bridge * sum_ys,
        c_bridge * y_b,
        sum_w0,
        v_b0,
        dt,
    );
    let lam_s = -c_bridge * w_b_mid;
    let lam_b = c_bridge * f_mid;

    if lam_s != 0.0 {
        let wake = bridge_wake || lam_s.abs() > 1e-15;
        for &s in port_to_str.iter().take(active_n) {
            let st = &mut strings[s];
            if wake {
                st.wake();
            }
            let (bank, beta, n_modes) = if is_vertical {
                (&mut st.vert_bank, &st.bridge_v_beta, st.n_vert)
            } else {
                (&mut st.horiz_bank, &st.bridge_h_beta, st.n_horiz)
            };
            let scale = bank.pitch_ratio.sqrt() * dt * lam_s;
            let v_scale = S::f64s::splat(simd, scale);
            let n = n_modes.min(bank.padded_len);
            let vec_end = (n / lanes) * lanes;
            let mut k = 0;
            while k < vec_end {
                let qv = S::f64s::from_slice(simd, &bank.q[k..k + lanes])
                    + v_scale * S::f64s::from_slice(simd, &beta[k..k + lanes]);
                qv.store_slice(&mut bank.q[k..k + lanes]);
                k += lanes;
            }
            while k < n {
                bank.q[k] += scale * beta[k];
                k += 1;
            }
        }
    }
    (lam_b, counters.dirac_junction_solves)
}

#[derive(Clone, Copy)]
enum BridgePol {
    Vertical,
    Horizontal,
}

/// Bridge velocity threshold (`m / s`) above which unplucked open sympathetic strings wake.
const SYMPATHETIC_BRIDGE_VEL_THRESH: f64 = 1.0e-6;

/// Stack-resident passive bridge-slope Schur solver for plucked chordophones.
#[derive(Clone, Debug)]
pub struct PluckedSchurBridge {
    ws: SchurPortWorkspace,
    simd_level: Level,
    sympathetic_coupling: bool,
}

impl PluckedSchurBridge {
    /// Creates a pre-allocated zero-heap Schur bridge solver.
    pub fn new() -> Self {
        Self {
            ws: SchurPortWorkspace::new(MAX_SCHUR_PORTS),
            simd_level: Level::new(),
            sympathetic_coupling: false,
        }
    }

    /// Enables passive sympathetic waking of unplucked open strings via bridge velocity
    /// (`|v_bridge| > 1e-6 m/s`) through the reciprocal Schur junction.
    #[inline]
    pub fn with_sympathetic_coupling(mut self, enabled: bool) -> Self {
        self.sympathetic_coupling = enabled;
        self
    }

    /// Returns Gate G9 narrow-waist primitive execution counters.
    #[inline]
    pub fn usage_counters(&self) -> PrimitiveUsageCounters {
        self.ws.usage_counters()
    }

    /// Exact zero-work conservative midpoint vertical bridge-slope coupling between
    /// `strings` (`len <= MAX_SCHUR_PORTS - 1`) and `(body_bank, body_acc)`.
    ///
    /// Returns the exact vertical bridge impulse `dt * lam_body` (`N * s`).
    pub fn couple_vertical_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_bridge: f64,
        dt: f64,
        lossless_audit: bool,
    ) -> f64 {
        self.couple_slice(
            strings,
            body_bank,
            body_acc,
            c_bridge,
            dt,
            lossless_audit,
            BridgePol::Vertical,
        )
    }

    /// Exact zero-work conservative midpoint horizontal bridge-slope coupling between
    /// `strings` (`len <= MAX_SCHUR_PORTS - 1`) and `(body_bank, body_acc)`.
    ///
    /// Returns the exact horizontal bridge impulse `dt * lam_body` (`N * s`).
    pub fn couple_horizontal_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_horiz: f64,
        dt: f64,
        lossless_audit: bool,
    ) -> f64 {
        self.couple_slice(
            strings,
            body_bank,
            body_acc,
            c_horiz,
            dt,
            lossless_audit,
            BridgePol::Horizontal,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn couple_slice(
        &mut self,
        strings: &mut [PluckedString],
        body_bank: &mut ModalBank,
        body_acc: &ModalAccess,
        c_bridge: f64,
        dt: f64,
        lossless_audit: bool,
        pol: BridgePol,
    ) -> f64 {
        let n_str = strings.len().min(MAX_SCHUR_PORTS - 1);
        let y_b = body_acc.eff_inv_mass;
        if n_str == 0 || c_bridge <= 0.0 || y_b <= 0.0 {
            return 0.0;
        }
        let lvl = self.simd_level;
        let cn = body_bank.padded_len;
        let v_b0 = simd::dot_f64(lvl, &body_acc.phi[..cn], &body_bank.p[..cn]);
        let bridge_wake = self.sympathetic_coupling && v_b0.abs() > SYMPATHETIC_BRIDGE_VEL_THRESH;
        if !lossless_audit
            && !bridge_wake
            && strings.iter().take(n_str).all(|s| !s.is_active())
        {
            return 0.0;
        }

        let mut port_to_str = [0_usize; MAX_SCHUR_PORTS];
        let mut active_n = 0_usize;
        for (s, st) in strings.iter().enumerate().take(n_str) {
            if lossless_audit || bridge_wake || st.is_active() {
                port_to_str[active_n] = s;
                active_n += 1;
            }
        }
        if active_n == 0 {
            return 0.0;
        }

        // Exact O(n) Cayley star-graph solve (mathematically identical to dense Schur on the
        // diagonal-plus-star bridge graph) under a single SIMD dispatch per zone.
        let is_vertical = matches!(pol, BridgePol::Vertical);
        let (lam_b, solves) = dispatch!(lvl, simd => {
            bridge_gather_and_scatter_simd(
                simd,
                strings,
                &port_to_str,
                active_n,
                c_bridge,
                y_b,
                v_b0,
                dt,
                is_vertical,
                bridge_wake,
            )
        });
        self.ws.solves_executed += solves;
        if lam_b == 0.0 {
            return 0.0;
        }
        let dt_lam = dt * lam_b;
        let p = &mut body_bank.p[..cn];
        let phi = &body_acc.phi[..cn];
        for m in 0..cn {
            p[m] += dt_lam * phi[m];
        }
        dt_lam
    }
}

impl Default for PluckedSchurBridge {
    fn default() -> Self {
        Self::new()
    }
}
