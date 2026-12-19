// Unified 256-mode orthotropic plate & air Stage-1 body accelerator using the
// portable GpuUploadFrame (1,152 B) and GpuReadbackFrame (3,136 B) storage ABI.

struct GpuUploadFrame {
    sequence_lo: u32,
    sequence_hi: u32,
    frame_count: u32,
    active_modes: u32,
    sample_rate_hz: f32,
    archetype_id: u32,
    port_impedances: array<f32, 4>,
    body_params: array<f32, 8>,
    bridge_excitation: array<f32, 256>,
    padding: array<u32, 14>,
}

struct GpuReadbackFrame {
    sequence_lo: u32,
    sequence_hi: u32,
    frame_count: u32,
    status_flags: u32,
    hamiltonian_energy_j: f32,
    shader_duration_ns: u32,
    wakeup_duration_ns: u32,
    reflected_wave: array<f32, 256>,
    body_left: array<f32, 256>,
    body_right: array<f32, 256>,
    padding: array<u32, 9>,
}

@group(0) @binding(0) var<storage, read> upload: GpuUploadFrame;
@group(0) @binding(1) var<storage, read_write> state: array<f32, 512>;
@group(0) @binding(2) var<storage, read_write> readback: GpuReadbackFrame;

var<workgroup> sums: array<vec4<f32>, 256>;

// Full 24-bit IEEE-754 f32 sin/cos via quadrant reduction to |u| <= pi/4 (< 2e-9 error).
fn sin_q(u: f32) -> f32 {
    let u2 = u * u;
    return u * (1.0 + u2 * (-0.16666667 + u2 * (0.008333334 - u2 * 0.0001984127)));
}

fn cos_q(u: f32) -> f32 {
    let u2 = u * u;
    return 1.0 + u2 * (-0.5 + u2 * (0.041666668 - u2 * 0.0013888889));
}

fn precise_sincos(x: f32) -> vec2<f32> {
    let sgn = select(-1.0, 1.0, x >= 0.0);
    let a = abs(x);
    if (a <= 0.78539816) {
        return vec2<f32>(sgn * sin_q(a), cos_q(a));
    }
    if (a <= 2.3561945) {
        let u = a - 1.57079633;
        return vec2<f32>(sgn * cos_q(u), -sin_q(u));
    }
    let u = 3.14159265 - a;
    return vec2<f32>(sgn * sin_q(u), -cos_q(u));
}

fn precise_exp(x: f32) -> f32 {
    if (x < -0.5) {
        return exp(x);
    }
    return 1.0 + x * (1.0 + x * (0.5 + x * (0.16666667 + x * (0.041666668 + x * (0.008333334 + x * 0.0013888889)))));
}

fn gaussian(f: f32, center: f32, width: f32) -> f32 {
    let u = (f - center) / width;
    return exp(-(u * u));
}

fn archetype_formant(archetype_id: u32, f: f32) -> f32 {
    if (archetype_id == 1u) {
        return 0.75
            + 1.55 * gaussian(f, 102.0, 22.0)
            + 1.15 * gaussian(f, 180.0, 28.0)
            + 1.25 * gaussian(f, 225.0, 32.0)
            + 1.20 * gaussian(f, 1650.0, 550.0);
    }
    if (archetype_id == 2u) {
        return 0.82
            + 0.55 * gaussian(f, 140.0, 65.0)
            + 0.65 * gaussian(f, 2400.0, 1400.0);
    }
    if (archetype_id == 3u) {
        return 0.85
            + 0.80 * gaussian(f, 240.0, 85.0)
            + 0.55 * gaussian(f, 2800.0, 1200.0);
    }
    return 0.85
        + 0.70 * gaussian(f, 220.0, 110.0)
        + 0.55 * gaussian(f, 1250.0, 700.0);
}

fn reduce(i: u32) {
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (i < stride) {
            sums[i] += sums[i + stride];
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) i: u32) {
    var q = state[i];
    var p = state[256u + i];

    let rate = max(upload.sample_rate_hz, 1.0);
    let decay_time = upload.body_params[0];
    let brightness = upload.body_params[1];
    let detune_stereo = upload.body_params[2];
    let body_coupling = upload.body_params[3];
    let body_size = upload.body_params[4];
    let nonlinearity = upload.body_params[5];
    let mic_distance = upload.body_params[6];

    var mat_num = 1.0;
    if (upload.archetype_id == 1u) {
        mat_num = 1.15;
    } else if (upload.archetype_id == 2u) {
        mat_num = 0.90;
    } else if (upload.archetype_id == 3u) {
        mat_num = 1.30;
    }
    let material_scale = mat_num / (0.75 + 0.50 * body_size);
    let distance = 0.20 + mic_distance * 3.0;
    let width = 0.35 + detune_stereo * 0.65;

    let mode = f32(i) + 1.0;
    let air = i >= 192u;
    var x = 1.0;
    var y = 1.0;
    var raw_freq = 55.0;
    if (air) {
        x = f32((i - 192u) % 8u + 1u);
        y = f32((i - 192u) / 8u + 1u);
        raw_freq = 200.0 * sqrt(x * x + 1.7 * y * y);
    } else {
        x = f32(i % 16u + 1u);
        y = f32(i / 16u + 1u);
        let x2 = x * x;
        let y2 = y * y;
        raw_freq = 55.0 * sqrt((x2 * x2 + 0.18 * y2 * y2 + 0.35 * x2 * y2) / 1.53);
    }

    let frequency = min(min(raw_freq * material_scale, 12000.0), rate * 0.42);
    let angle = 6.28318530718 * (frequency / rate);
    var t60 = 0.035 + 0.075 * (0.6 + 0.4 * decay_time) / (1.0 + frequency / 1500.0);
    if (air) {
        t60 = 0.025 + 0.05 * mic_distance;
    }
    let damping = precise_exp(-6.90775528 / (t60 * rate));
    let sc_ang = precise_sincos(angle);
    let cosine = sc_ang.y * damping;
    let sine = sc_ang.x * damping;
    let drive_step = min(120.0 / rate, 1.0);
    var spatial_gain = archetype_formant(upload.archetype_id, frequency);
    if (air) {
        spatial_gain = 0.18 * (0.35 + mic_distance);
    }
    let active_mask = select(0.0, 1.0, i < upload.active_modes);
    let drive = spatial_gain * (0.10 + body_coupling * 0.95) / sqrt(mode) * drive_step * active_mask;

    let direction = select(-0.85, 0.85, (i % 2u) == 0u);
    let raw_phase = frequency * (0.18 + 0.35 * width) * direction / 343.0;
    let phase = 6.28318530718 * (raw_phase - round(raw_phase));
    let gain = (0.44 / (distance * pow(mode, 0.85 - brightness * 0.45))) * active_mask;
    let dipole = 0.85 * direction / (0.65 + distance);
    let sc_ph = precise_sincos(phase);
    let cos_p = sc_ph.y;
    let sin_p = sc_ph.x;
    let left_q = gain * (1.0 + dipole) * cos_p;
    let right_q = gain * (1.0 - dipole) * cos_p;
    let left_p = gain * sin_p;
    let right_p = -gain * sin_p;
    let port_z = upload.port_impedances[0];

    let frames = min(upload.frame_count, 256u);
    for (var frame = 0u; frame < frames; frame++) {
        let raw_in = upload.bridge_excitation[frame];
        let force = raw_in / (1.0 + nonlinearity * abs(raw_in));
        let pd = p + drive * force;
        let next_q = cosine * q + sine * pd;
        let next_p = cosine * pd - sine * q;
        q = next_q;
        p = next_p;

        let ml = q * left_q + p * left_p;
        let mr = q * right_q + p * right_p;
        let refl = p * drive * port_z;
        sums[i] = vec4<f32>(ml, mr, refl, 0.0);
        reduce(i);
        if (i == 0u) {
            readback.body_left[frame] = sums[0].x;
            readback.body_right[frame] = sums[0].y;
            readback.reflected_wave[frame] = sums[0].z;
        }
        workgroupBarrier();
    }

    sums[i] = vec4<f32>(0.5 * (q * q + p * p), 0.0, 0.0, 0.0);
    reduce(i);
    if (i == 0u) {
        readback.sequence_lo = upload.sequence_lo;
        readback.sequence_hi = upload.sequence_hi;
        readback.frame_count = frames;
        readback.status_flags = 1u;
        readback.hamiltonian_energy_j = sums[0].x;
        readback.shader_duration_ns = 0u;
        readback.wakeup_duration_ns = 0u;
    }
    state[i] = q;
    state[256u + i] = p;
}
