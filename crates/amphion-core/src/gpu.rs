//! Portable storage-buffer frames shared with WGSL accelerator kernels.

/// Largest bridge or audio block carried by the accelerator ABI.
pub const MAX_BLOCK_FRAMES: usize = 256;

/// Number of 32-bit scalar words in GpuUploadFrame (1,152 bytes).
pub const GPU_UPLOAD_WORDS: usize = 288;

/// Number of 32-bit scalar words in GpuReadbackFrame (3,136 bytes).
pub const GPU_READBACK_WORDS: usize = 784;

/// Write-combined host upload using only WGSL-compatible scalar storage.
///
/// Words are in native byte order. Sequence words form a little-word-order u64.
/// Only the first `frame_count` array entries are valid. Explicit padding must
/// remain zero. The layout has no implicit padding and occupies 1,152 bytes.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct GpuUploadFrame {
    /// Low 32 bits of the monotonically increasing block sequence.
    pub sequence_lo: u32,
    /// High 32 bits of the block sequence.
    pub sequence_hi: u32,
    /// Number of valid samples, at most MAX_BLOCK_FRAMES.
    pub frame_count: u32,
    /// Number of active body modes.
    pub active_modes: u32,
    /// Output sample rate in hertz.
    pub sample_rate_hz: f32,
    /// Instrument family discriminant from Archetype.
    pub archetype_id: u32,
    /// Positive reference impedances for the four scattering ports.
    pub port_impedances: [f32; 4],
    /// Normalized decay time, brightness, stereo detune, body coupling, body
    /// size, nonlinearity, microphone distance, and damping pedal, in that order.
    pub body_params: [f32; 8],
    /// Bridge excitation in normalized force units.
    pub bridge_excitation: [f32; MAX_BLOCK_FRAMES],
    /// Zero-filled words completing the final cache line.
    pub padding: [u32; 14],
}

impl Default for GpuUploadFrame {
    fn default() -> Self {
        Self {
            sequence_lo: 0,
            sequence_hi: 0,
            frame_count: 0,
            active_modes: 0,
            sample_rate_hz: 0.0,
            archetype_id: 0,
            port_impedances: [0.0; 4],
            body_params: [0.0; 8],
            bridge_excitation: [0.0; MAX_BLOCK_FRAMES],
            padding: [0; 14],
        }
    }
}

impl GpuUploadFrame {
    /// Packs the upload frame into its exact 288-word WGSL storage representation.
    pub fn to_words(&self) -> [u32; GPU_UPLOAD_WORDS] {
        let mut w = [0u32; GPU_UPLOAD_WORDS];
        w[0] = self.sequence_lo;
        w[1] = self.sequence_hi;
        w[2] = self.frame_count;
        w[3] = self.active_modes;
        w[4] = self.sample_rate_hz.to_bits();
        w[5] = self.archetype_id;
        for (i, v) in self.port_impedances.iter().enumerate() {
            w[6 + i] = v.to_bits();
        }
        for (i, v) in self.body_params.iter().enumerate() {
            w[10 + i] = v.to_bits();
        }
        for (i, v) in self.bridge_excitation.iter().enumerate() {
            w[18 + i] = v.to_bits();
        }
        w[274..288].copy_from_slice(&self.padding);
        w
    }
}

/// Host-cached accelerator result using only WGSL-compatible scalar storage.
///
/// The sequence echoes the upload. Only the first `frame_count` array entries
/// are valid. Explicit padding must remain zero. The layout has no implicit
/// padding and occupies 3,136 bytes.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct GpuReadbackFrame {
    /// Low 32 bits of the matching upload sequence.
    pub sequence_lo: u32,
    /// High 32 bits of the matching upload sequence.
    pub sequence_hi: u32,
    /// Number of valid samples, at most MAX_BLOCK_FRAMES.
    pub frame_count: u32,
    /// Accelerator-defined completion and error flags.
    pub status_flags: u32,
    /// Total body Hamiltonian energy in joules.
    pub hamiltonian_energy_j: f32,
    /// Shader execution duration in nanoseconds.
    pub shader_duration_ns: u32,
    /// Host wakeup duration in nanoseconds.
    pub wakeup_duration_ns: u32,
    /// Reflected wave returned to the bridge.
    pub reflected_wave: [f32; MAX_BLOCK_FRAMES],
    /// Left body radiation output.
    pub body_left: [f32; MAX_BLOCK_FRAMES],
    /// Right body radiation output.
    pub body_right: [f32; MAX_BLOCK_FRAMES],
    /// Zero-filled words completing the final cache line.
    pub padding: [u32; 9],
}

impl Default for GpuReadbackFrame {
    fn default() -> Self {
        Self {
            sequence_lo: 0,
            sequence_hi: 0,
            frame_count: 0,
            status_flags: 0,
            hamiltonian_energy_j: 0.0,
            shader_duration_ns: 0,
            wakeup_duration_ns: 0,
            reflected_wave: [0.0; MAX_BLOCK_FRAMES],
            body_left: [0.0; MAX_BLOCK_FRAMES],
            body_right: [0.0; MAX_BLOCK_FRAMES],
            padding: [0; 9],
        }
    }
}

impl GpuReadbackFrame {
    /// Unpacks a 784-word WGSL storage buffer into a typed readback frame.
    pub fn from_words(w: &[u32; GPU_READBACK_WORDS]) -> Self {
        let mut reflected_wave = [0.0f32; MAX_BLOCK_FRAMES];
        let mut body_left = [0.0f32; MAX_BLOCK_FRAMES];
        let mut body_right = [0.0f32; MAX_BLOCK_FRAMES];
        let mut padding = [0u32; 9];
        for i in 0..MAX_BLOCK_FRAMES {
            reflected_wave[i] = f32::from_bits(w[7 + i]);
            body_left[i] = f32::from_bits(w[263 + i]);
            body_right[i] = f32::from_bits(w[519 + i]);
        }
        padding.copy_from_slice(&w[775..784]);
        Self {
            sequence_lo: w[0],
            sequence_hi: w[1],
            frame_count: w[2],
            status_flags: w[3],
            hamiltonian_energy_j: f32::from_bits(w[4]),
            shader_duration_ns: w[5],
            wakeup_duration_ns: w[6],
            reflected_wave,
            body_left,
            body_right,
            padding,
        }
    }
}
