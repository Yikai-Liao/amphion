//! Local fingertip termination on the speaking side of a stopped string.
//! The action file supplies the two speaking lengths. A pressed fingertip
//! responds to transverse end force, independently at the two contact spots.
//! Its velocity is condensed into the same implicit midpoint junction as the
//! bow and the bridge. No state-dependent gain or change to rendered samples.
use super::{
    geometry::BuiltString,
    params::{ErhuPhysicalSpec, STRING_TRANS_MODES as N},
};
use crate::phs::ModalBank;
pub(super) fn validate(p: &ErhuPhysicalSpec) -> Result<(), &'static str> {
    if let Some([m, r, k]) = p.stop_contact {
        if !(0.00002..=0.01).contains(&m)
            || !(0.4..=70.).contains(&r)
            || !(50.0..=30000.).contains(&k)
        {
            return Err("invalid fingertip mass, resistance or stiffness");
        }
    }
    Ok(())
}
#[derive(Clone, Debug)]
pub(super) struct Finger {
    mass: f64,
    resistance: f64,
    spring: f64,
    pub pressed: bool,
    x: f64,
    v: f64,
    pub beta: [f64; N],
    free: f64,
    inv_d: f64,
    loss: f64,
}
impl Finger {
    pub fn new(spec: &ErhuPhysicalSpec, beta: &[f64]) -> Self {
        let [mass, resistance, spring] = spec.stop_contact.unwrap_or([0., 0., 0.]);
        // The slope of sin(k pi x/L) at x=0 has no alternating signs.
        Self {
            mass,
            resistance,
            spring,
            pressed: false,
            x: 0.,
            v: 0.,
            beta: core::array::from_fn(|i| beta[i].abs()),
            free: 0.,
            inv_d: 0.,
            loss: 0.,
        }
    }
    pub fn enabled(&self) -> bool {
        self.mass > 0.
    }
    pub fn clear(&mut self) -> f64 {
        let released = self.energy();
        self.v = 0.;
        self.x = 0.;
        self.pressed = false;
        released
    }
    pub fn energy(&self) -> f64 {
        0.5 * (self.mass * self.v * self.v + self.spring * self.x * self.x)
    }
    pub fn commit(&mut self, bank: &mut ModalBank, scale: f64, dt: f64) -> f64 {
        if !self.pressed {
            return 0.;
        }
        // Gather after applying bow and bridge forces and before reflecting.
        let endpoint = bank.gather_bridge_slope(&self.beta, scale);
        let vmid = self.free + 0.5 * dt * self.inv_d * endpoint;
        bank.scatter_bridge_slope(&self.beta, scale, -vmid, dt);
        self.x += dt * vmid;
        self.v = 2. * vmid - self.v;
        dt * self.loss * vmid * vmid
    }
}
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct EndMap {
    bow: [f64; 3],
    bridge: f64,
    diag: f64,
}
impl EndMap {
    pub fn update(&mut self, s: &BuiltString, scale: f64, dt: f64, diag: f64) {
        if !s.finger.enabled() {
            return;
        }
        let b = &s.finger.beta;
        self.bow = core::array::from_fn(|i| {
            s.bank
                .slope_velocity_cross(b, scale, &s.bow_accesses[i].phi, dt * 0.5)
        });
        // The two slopes have equal squared norms. Polarize the same primitive
        // to obtain the signed cross mobility without accessing private tables.
        let sum: [f64; N] = core::array::from_fn(|i| b[i] + s.bridge_beta[i]);
        self.bridge = 0.5 * s.bank.bridge_slope_mobility(&sum, scale, dt) - diag;
        self.diag = diag;
    }
    #[allow(clippy::too_many_arguments)]
    pub fn condense(
        &self,
        st: &mut BuiltString,
        scale: f64,
        side: usize,
        active: usize,
        dt: f64,
        lossless: bool,
        y: &mut [[f64; 16]; 16],
        w: &mut [f64; 16],
    ) {
        let f = &mut st.finger;
        if !f.pressed {
            return;
        }
        let h = dt * 0.5;
        f.loss = if lossless { 0. } else { f.resistance };
        // M dv/dt = beta^T q - Rv - Kx, dq/dt|tip = -beta v.
        // Eliminating v_m gives a signed rank-one update. The bow-to-slope
        // and slope-to-bow blocks are opposite; both slope blocks are symmetric.
        f.inv_d = (f.mass + h * f.loss + h * h * (f.spring + self.diag)).recip();
        f.free = (f.mass * f.v - h * f.spring * f.x) * f.inv_d;
        let vel = f.free + h * f.inv_d * st.bank.gather_bridge_slope(&f.beta, scale);
        let a = h * h * f.inv_d;
        let j = 3 + side;
        w[j] -= h * self.bridge * vel;
        y[j][j] -= a * self.bridge * self.bridge;
        if side == active {
            for k in 0..3 {
                w[k] += h * self.bow[k] * vel;
                let z = a * self.bridge * self.bow[k];
                y[j][k] -= z;
                y[k][j] += z;
                for l in 0..3 {
                    y[k][l] += a * self.bow[k] * self.bow[l];
                }
            }
        }
    }
}
/// Initialize the modal strain for the static displacement under a single
/// transverse point force. The j-th component is proportional to sin(j pi x/L)
/// divided by its modal frequency. This diagnostic starts at release, at rest.
pub(super) fn deflect(st: &mut BuiltString, fraction: f64, energy: f64) {
    let mut q = [0.; N];
    let mut square = 0.;
    for (i, val) in q.iter_mut().enumerate() {
        let k = (i + 1) as f64;
        *val = (std::f64::consts::PI * k * fraction).sin() / st.bank.freq_hz[i];
        square += (*val) * (*val);
    }
    let scale = (2. * energy / square).sqrt();
    for (v, z) in st.bank.q[..N].iter_mut().zip(q) {
        *v = scale * z;
    }
}
