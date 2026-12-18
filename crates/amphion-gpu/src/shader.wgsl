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
};

struct ModalState {
    modes: array<vec4<f32>, 32>,
    initialized: u32,
    padding: array<u32, 63>,
};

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
};

@group(0) @binding(0)
var<storage, read> upload: GpuUploadFrame;

@group(0) @binding(1)
var<storage, read_write> modal_state: ModalState;

@group(0) @binding(2)
var<storage, read_write> readback: GpuReadbackFrame;

var<workgroup> modal_left: array<f32, 32>;
var<workgroup> modal_right: array<f32, 32>;
var<workgroup> energy: array<f32, 32>;

fn base_frequency(archetype_id: u32) -> f32 {
    switch archetype_id {
        case 0u: {
            return 95.0;
        }
        case 1u: {
            return 165.0;
        }
        case 2u: {
            return 73.0;
        }
        default: {
            return 185.0;
        }
    }
}

@compute @workgroup_size(32)
fn main(@builtin(local_invocation_index) idx: u32) {
    let decay_time = upload.body_params[0];
    let brightness = upload.body_params[1];
    let detune_stereo = upload.body_params[2];
    let body_coupling = upload.body_params[3];
    let body_size = upload.body_params[4];
    let nonlinearity = upload.body_params[5];
    let mic_distance = upload.body_params[6];
    let sample_rate = max(upload.sample_rate_hz, 1e-6);
    let base_hz = base_frequency(upload.archetype_id) / (0.5 + body_size * 1.5);
    let distance = 0.2 + mic_distance * 3.0;
    let width = detune_stereo * 0.3;
    let direct_gain = (0.42 + 0.28 * brightness) / (0.65 + 0.35 * distance);
    let direct_pan = 0.14 * width;
    let direct_left = direct_gain * (1.0 + direct_pan);
    let direct_right = direct_gain * (1.0 - direct_pan);

    if (upload.active_modes == 0u) {
        modal_state.modes[idx] = vec4<f32>(0.0);
        if (idx == 0u) {
            modal_state.initialized = 0u;
        }
        workgroupBarrier();
        if (idx == 0u) {
            readback.sequence_lo = upload.sequence_lo;
            readback.sequence_hi = upload.sequence_hi;
            readback.frame_count = upload.frame_count;
            readback.status_flags = 1u;
            readback.hamiltonian_energy_j = 0.0;
            readback.shader_duration_ns = 0u;
            readback.wakeup_duration_ns = 0u;
        }
        return;
    }

    let mode = f32(idx + 1u);
    let frequency = min(base_hz * pow(mode, 1.22), sample_rate * 0.42);
    let angle = 6.283185307 * frequency / sample_rate;
    let damping = exp(-(1.0 + mode * 0.08) / ((0.15 + decay_time * 3.0) * sample_rate));
    let cosine = cos(angle) * damping;
    let sine = sin(angle) * damping;
    let drive_step = min(120.0 / sample_rate, 1.0);
    let drive = (0.08 + body_coupling * 0.95) / sqrt(mode) * drive_step;
    let direction = select(-0.7, 0.7, (idx % 2u) == 0u);
    let phase = 6.283185307 * frequency * width * direction / 343.0;
    let gain = 0.14 / (distance * pow(mode, 0.95 - brightness * 0.55));
    let dipole = direction / (1.0 + distance);
    let left_q = gain * (1.0 + dipole) * cos(phase);
    let right_q = gain * (1.0 - dipole) * cos(phase);
    let left_p = gain * sin(phase);
    let right_p = -gain * sin(phase);
    var q = modal_state.modes[idx].x;
    var p = modal_state.modes[idx].y;

    for (var t = 0u; t < min(upload.frame_count, 256u); t = t + 1u) {
        let input = upload.bridge_excitation[t];
        let force = input / (1.0 + nonlinearity * abs(input));
        let p_driven = p + drive * force;
        let next_q = cosine * q + sine * p_driven;
        let next_p = cosine * p_driven - sine * q;
        q = next_q;
        p = next_p;
        modal_left[idx] = left_q * q + left_p * p;
        modal_right[idx] = right_q * q + right_p * p;
        workgroupBarrier();
        if (idx == 0u) {
            var sum_left = direct_left * force;
            var sum_right = direct_right * force;
            for (var mode_idx = 0u; mode_idx < 32u; mode_idx = mode_idx + 1u) {
                sum_left = sum_left + modal_left[mode_idx];
                sum_right = sum_right + modal_right[mode_idx];
            }
            readback.body_left[t] = sum_left;
            readback.body_right[t] = sum_right;
            readback.reflected_wave[t] = 0.0;
        }
        workgroupBarrier();
    }

    modal_state.modes[idx] = vec4<f32>(q, p, 0.0, 0.0);
    energy[idx] = 0.5 * (q * q + p * p);
    workgroupBarrier();
    if (idx == 0u) {
        var total_energy = 0.0;
        for (var mode_idx = 0u; mode_idx < 32u; mode_idx = mode_idx + 1u) {
            total_energy = total_energy + energy[mode_idx];
        }
        readback.sequence_lo = upload.sequence_lo;
        readback.sequence_hi = upload.sequence_hi;
        readback.frame_count = upload.frame_count;
        readback.status_flags = 1u;
        readback.hamiltonian_energy_j = total_energy;
        readback.shader_duration_ns = 0u;
        readback.wakeup_duration_ns = 0u;
    }
}
