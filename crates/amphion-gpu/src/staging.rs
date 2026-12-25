//! Persistent double-buffered CubeCL device & host staging ring (minimal PCIe traffic).
//!
//! # Design & Information Hiding
//! - **Hides**: CubeCL `MemoryAllocationMode::Persistent` exact-fit device allocation
//!   for both `f32` (RT default) and native `f64` (CUDA / Vulkan SPIR-V), in-place
//!   `Client::write` buffer overwrite semantics, on-GPU final stereo reduction target
//!   (`final_stereo_lr_dev`, `1 KiB` readback for 128 frames in `f32`), and rotating
//!   double-buffered staging slots (`STAGING_RING_SLOTS = 2`).
//! - **Contract**: In primary port-only mode (`core_modes == 0`), each 128-frame `f32`
//!   block transfers strictly `<= 3 KiB` over PCIe (`2 KiB` drive upload + `1 KiB`
//!   reduced stereo readback). All CubeCL calls execute on the worker/offline thread,
//!   never on the `assert_no_alloc` audio thread.
//! - **Failure**: Methods return `Err(String)` on length mismatch or readback error.

use crate::GpuPrecision;
use cubecl::bytes::Bytes;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

/// Number of rotating persistent device staging slots (double-buffered).
pub const STAGING_RING_SLOTS: usize = 2;

/// Allocates a persistent contiguous `f32` tensor inside CubeCL's persistent pool.
pub fn persistent_tensor_f32(client: &Client, data: &[f32]) -> TensorHandle {
    let len = data.len().max(1);
    let bytes = if data.is_empty() {
        Bytes::from_elems(vec![0.0_f32])
    } else {
        Bytes::from_elems(data.to_vec())
    };
    let handle = client.memory_persistent_allocation(bytes, |b| client.create(b));
    TensorHandle::new_contiguous(vec![len], handle, ElemType::Float(FloatKind::F32))
}

/// Allocates a persistent contiguous `f64` tensor inside CubeCL's persistent pool.
pub fn persistent_tensor_f64(client: &Client, data: &[f64]) -> TensorHandle {
    let len = data.len().max(1);
    let bytes = if data.is_empty() {
        Bytes::from_elems(vec![0.0_f64])
    } else {
        Bytes::from_elems(data.to_vec())
    };
    let handle = client.memory_persistent_allocation(bytes, |b| client.create(b));
    TensorHandle::new_contiguous(vec![len], handle, ElemType::Float(FloatKind::F64))
}

/// Allocates a persistent `f32` or `f64` tensor from `f64` source data matching `precision`.
pub fn persistent_tensor_float(
    client: &Client,
    data: &[f64],
    precision: GpuPrecision,
) -> TensorHandle {
    match precision {
        GpuPrecision::F32 => {
            let v: Vec<f32> = data.iter().map(|&x| x as f32).collect();
            persistent_tensor_f32(client, &v)
        }
        GpuPrecision::F64 => persistent_tensor_f64(client, data),
    }
}

/// Allocates a persistent contiguous `u32` tensor inside CubeCL's persistent pool.
pub fn persistent_tensor_u32(client: &Client, data: &[u32]) -> TensorHandle {
    let len = data.len().max(1);
    let bytes = if data.is_empty() {
        Bytes::from_elems(vec![0_u32])
    } else {
        Bytes::from_elems(data.to_vec())
    };
    let handle = client.memory_persistent_allocation(bytes, |b| client.create(b));
    TensorHandle::new_contiguous(vec![len], handle, ElemType::UInt(UIntKind::U32))
}

/// Overwrites an existing persistent `f32` device tensor in place (same VRAM buffer).
pub fn write_tensor_f32_in_place(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f32],
) -> Result<(), String> {
    let expected = tensor.shape().first().copied().unwrap_or(0);
    if data.len() != expected {
        return Err(format!(
            "persistent f32 write mismatch: got {}, expected {expected}",
            data.len()
        ));
    }
    client.write(&tensor.handle, Bytes::from_elems(data.to_vec()));
    Ok(())
}

/// Overwrites an existing persistent `f64` device tensor in place (same VRAM buffer).
pub fn write_tensor_f64_in_place(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f64],
) -> Result<(), String> {
    let expected = tensor.shape().first().copied().unwrap_or(0);
    if data.len() != expected {
        return Err(format!(
            "persistent f64 write mismatch: got {}, expected {expected}",
            data.len()
        ));
    }
    client.write(&tensor.handle, Bytes::from_elems(data.to_vec()));
    Ok(())
}

/// Overwrites a persistent `f32` or `f64` device tensor in place from `f32` host slice.
pub fn write_tensor_from_f32(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f32],
    precision: GpuPrecision,
) -> Result<(), String> {
    match precision {
        GpuPrecision::F32 => write_tensor_f32_in_place(client, tensor, data),
        GpuPrecision::F64 => {
            let v: Vec<f64> = data.iter().map(|&x| f64::from(x)).collect();
            write_tensor_f64_in_place(client, tensor, &v)
        }
    }
}

/// Overwrites an existing persistent `u32` device tensor in place.
pub fn write_tensor_u32_in_place(
    client: &Client,
    tensor: &TensorHandle,
    data: &[u32],
) -> Result<(), String> {
    let expected = tensor.shape().first().copied().unwrap_or(0);
    if data.len() != expected {
        return Err(format!(
            "persistent u32 write mismatch: got {}, expected {expected}",
            data.len()
        ));
    }
    client.write(&tensor.handle, Bytes::from_elems(data.to_vec()));
    Ok(())
}

/// Reads back a persistent `f32` tensor into a pre-allocated `f32` host slice.
pub fn read_tensor_f32_into(
    client: &Client,
    tensor: &TensorHandle,
    dst: &mut [f32],
) -> Result<(), String> {
    let bytes = client
        .read_one(tensor.handle.clone())
        .map_err(|err| format!("cubecl f32 readback failed: {err:?}"))?;
    let floats = f32::from_bytes(&bytes);
    if floats.len() < dst.len() {
        return Err(format!(
            "cubecl f32 readback underflow: got {}, expected {}",
            floats.len(),
            dst.len()
        ));
    }
    dst.copy_from_slice(&floats[..dst.len()]);
    Ok(())
}

/// Reads back a persistent `f32` or `f64` tensor into an `f64` host slice (lossless for both).
pub fn read_tensor_as_f64_into(
    client: &Client,
    tensor: &TensorHandle,
    dst: &mut [f64],
    precision: GpuPrecision,
) -> Result<(), String> {
    let bytes = client
        .read_one(tensor.handle.clone())
        .map_err(|err| format!("cubecl readback failed: {err:?}"))?;
    match precision {
        GpuPrecision::F32 => {
            let floats = f32::from_bytes(&bytes);
            if floats.len() < dst.len() {
                return Err("cubecl f32 readback underflow".into());
            }
            for (to, &from) in dst.iter_mut().zip(floats) {
                *to = f64::from(from);
            }
        }
        GpuPrecision::F64 => {
            let floats = f64::from_bytes(&bytes);
            if floats.len() < dst.len() {
                return Err("cubecl f64 readback underflow".into());
            }
            dst.copy_from_slice(&floats[..dst.len()]);
        }
    }
    Ok(())
}

/// Capacity parameters describing a [`GpuStagingRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagingRingConfig {
    /// Maximum audio frames staged per dispatch block (e.g. `128` or `512`).
    pub max_frames: usize,
    /// Optional CPU-coupled core modes uploaded per frame (`0` in primary port-only mode!).
    pub core_modes: usize,
    /// Workgroups per instance (`wgs_per_inst`).
    pub wgs_per_instance: usize,
    /// Number of concurrent instances (`1` normal, `14` stress).
    pub instances: usize,
    /// Element precision (`F32` RT default or native `F64`).
    pub precision: GpuPrecision,
}

/// One persistent device buffer slot inside [`GpuStagingRing`].
pub struct StagingSlot {
    /// Coalesced SoA core displacement buffer (`[1]` dummy in port-only `core_modes == 0` mode).
    pub core_q_dev: TensorHandle,
    /// Coalesced SoA core velocity buffer (`[1]` dummy in port-only `core_modes == 0` mode).
    pub core_v_dev: TensorHandle,
    /// Per-frame low-dimensional port drive `[max_frames * 4]` (`2 KiB` for 128f `f32`).
    pub drive_dev: TensorHandle,
    /// Per-workgroup intermediate stereo sums `[instances * wgs_per_instance * max_frames * 2]`.
    pub wg_audio_lr_dev: TensorHandle,
    /// Final GPU-reduced stereo output `[instances * max_frames * 2]` (`1 KiB` for 128f `f32`).
    pub final_stereo_lr_dev: TensorHandle,
}

impl StagingSlot {
    fn new(client: &Client, cfg: StagingRingConfig) -> Self {
        let core_len = (cfg.max_frames * cfg.core_modes).max(1);
        let drive_len = (cfg.max_frames * 4).max(1);
        let wg_len = (cfg.instances * cfg.wgs_per_instance * cfg.max_frames * 2).max(1);
        let final_len = (cfg.instances * cfg.max_frames * 2).max(1);
        Self {
            core_q_dev: persistent_tensor_float(client, &vec![0.0_f64; core_len], cfg.precision),
            core_v_dev: persistent_tensor_float(client, &vec![0.0_f64; core_len], cfg.precision),
            drive_dev: persistent_tensor_float(client, &vec![0.0_f64; drive_len], cfg.precision),
            wg_audio_lr_dev: persistent_tensor_float(client, &vec![0.0_f64; wg_len], cfg.precision),
            final_stereo_lr_dev: persistent_tensor_float(
                client,
                &vec![0.0_f64; final_len],
                cfg.precision,
            ),
        }
    }
}

/// Persistent double-buffered device & host staging ring for minimal-PCIe block streaming.
pub struct GpuStagingRing {
    config: StagingRingConfig,
    slots: [StagingSlot; STAGING_RING_SLOTS],
    active_slot: usize,
    /// Pre-allocated host-side core displacement slice `[max_frames * core_modes]`.
    pub host_core_q: Box<[f32]>,
    /// Pre-allocated host-side core velocity slice `[max_frames * core_modes]`.
    pub host_core_v: Box<[f32]>,
    /// Pre-allocated host-side port drive slice `[max_frames * 4]`.
    pub host_drive: Box<[f32]>,
    /// Pre-allocated host-side reduced stereo readback slice `[instances * max_frames * 2]`.
    pub host_stereo_out: Box<[f64]>,
}

impl GpuStagingRing {
    /// Allocates two persistent device slots and matching host-side staging buffers.
    pub fn new(client: &Client, config: StagingRingConfig) -> Result<Self, String> {
        if config.max_frames == 0 || config.wgs_per_instance == 0 || config.instances == 0 {
            return Err("staging ring requires positive frames, workgroups, and instances".into());
        }
        let slots = [
            StagingSlot::new(client, config),
            StagingSlot::new(client, config),
        ];
        Ok(Self {
            config,
            slots,
            active_slot: 0,
            host_core_q: vec![0.0_f32; config.max_frames * config.core_modes].into_boxed_slice(),
            host_core_v: vec![0.0_f32; config.max_frames * config.core_modes].into_boxed_slice(),
            host_drive: vec![0.0_f32; config.max_frames * 4].into_boxed_slice(),
            host_stereo_out: vec![0.0_f64; config.instances * config.max_frames * 2]
                .into_boxed_slice(),
        })
    }

    /// Returns the ring's immutable capacity configuration.
    #[inline]
    pub fn config(&self) -> StagingRingConfig {
        self.config
    }

    /// Exact PCIe bytes uploaded per block (strictly `2,048 B` for 128f `f32` when `core_modes == 0`).
    #[inline]
    pub fn pcie_upload_bytes(&self) -> usize {
        let elem = match self.config.precision {
            GpuPrecision::F32 => 4,
            GpuPrecision::F64 => 8,
        };
        (self.config.max_frames * 4 + self.config.max_frames * self.config.core_modes * 2) * elem
    }

    /// Exact PCIe bytes read back per block (strictly `1,024 B` per 128f `f32` instance).
    #[inline]
    pub fn pcie_readback_bytes(&self) -> usize {
        let elem = match self.config.precision {
            GpuPrecision::F32 => 4,
            GpuPrecision::F64 => 8,
        };
        self.config.instances * self.config.max_frames * 2 * elem
    }

    /// Returns the currently active rotating slot index (`0` or `1`).
    #[inline]
    pub fn active_slot_index(&self) -> usize {
        self.active_slot
    }

    /// Returns an immutable view of device slot `index`.
    #[inline]
    pub fn slot(&self, index: usize) -> &StagingSlot {
        &self.slots[index % STAGING_RING_SLOTS]
    }

    /// Advances the active slot index modulo [`STAGING_RING_SLOTS`].
    #[inline]
    pub fn advance_slot(&mut self) -> usize {
        self.active_slot = (self.active_slot + 1) % STAGING_RING_SLOTS;
        self.active_slot
    }

    /// Uploads current host staging slices into persistent device buffers of `slot_idx` in place.
    pub fn upload_slot(&self, client: &Client, slot_idx: usize) -> Result<(), String> {
        let slot = self.slot(slot_idx);
        let p = self.config.precision;
        if self.config.core_modes > 0 {
            write_tensor_from_f32(client, &slot.core_q_dev, &self.host_core_q, p)?;
            write_tensor_from_f32(client, &slot.core_v_dev, &self.host_core_v, p)?;
        }
        write_tensor_from_f32(client, &slot.drive_dev, &self.host_drive, p)
    }

    /// Reads back the GPU-reduced final stereo buffer (`1 KiB` for 128f `f32`) into `host_stereo_out`.
    pub fn readback_reduced_slot(
        &mut self,
        client: &Client,
        slot_idx: usize,
    ) -> Result<&[f64], String> {
        let slot = self.slot(slot_idx);
        let handle = if self.config.wgs_per_instance == 1 {
            slot.wg_audio_lr_dev.clone()
        } else {
            slot.final_stereo_lr_dev.clone()
        };
        read_tensor_as_f64_into(
            client,
            &handle,
            &mut self.host_stereo_out,
            self.config.precision,
        )?;
        Ok(&self.host_stereo_out)
    }

    /// Copies reduced stereo output for `instance` into `out_l`/`out_r`.
    pub fn copy_instance_stereo(
        &self,
        instance: usize,
        frames: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let max_f = self.config.max_frames;
        let count = frames.min(max_f).min(out_l.len()).min(out_r.len());
        let base = instance * max_f * 2;
        for f in 0..count {
            out_l[f] = self.host_stereo_out[base + f * 2] as f32;
            out_r[f] = self.host_stereo_out[base + f * 2 + 1] as f32;
        }
    }
}
