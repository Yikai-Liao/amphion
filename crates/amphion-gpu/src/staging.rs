//! Persistent double-buffered CubeCL device & host staging ring (minimal PCIe traffic).
//!
//! # Design & Information Hiding
//! - **Hides**: CubeCL `MemoryAllocationMode::Persistent` exact-fit device allocation
//!   for both `f32` (RT default) and native `f64` (CUDA / Vulkan SPIR-V), multi-instance
//!   batched drive/core/output buffers (`[instances * max_frames * drive_stride]`),
//!   exact prefix & subrange `Handle::offset_start`/`offset_end` PCIe transfers (uploading
//!   and reading ONLY `active_count` prefix bytes inside fixed-size slabs!), dirty-tracked
//!   `active_inst_dev` and `room_mix_dev` uploads (zero upload in steady state), on-GPU
//!   final stereo reduction target (`final_stereo_lr_dev`, `1 KiB` per 128f `f32` instance),
//!   and rotating double-buffered staging slots (`STAGING_RING_SLOTS = 2`).
//! - **Contract**: In primary port-only 2-port mode (`core_modes == 0, drive_stride == 4`),
//!   each active 128-frame `f32` instance transfers strictly `<= 3 KiB` over PCIe (`2 KiB`
//!   drive upload + `1 KiB` reduced stereo readback; 32 active instances = `64 KiB` upload +
//!   `32 KiB` readback = `96 KiB` total). Pre-allocated host staging buffers avoid double
//!   conversions and redundant copies; under CubeCL 0.11.4's safe owned-`Bytes` `Client::write`
//!   contract (`#![forbid(unsafe_code)]`), all `K` active instances in a slab pack into a
//!   single prefix upload per wave and all slabs across all buckets complete in ONE combined
//!   `client.read(handles)` fence. All CubeCL calls execute strictly off the `assert_no_alloc`
//!   audio thread.
//! - **Failure**: Methods return `Err(String)` on length mismatch or readback error.

use crate::GpuPrecision;
use cubecl::bytes::Bytes;
use cubecl::ir::{ElemType, FloatKind, UIntKind};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;

/// Number of rotating persistent device staging slots (double-buffered).
pub const STAGING_RING_SLOTS: usize = 2;

#[inline]
const fn float_elem_bytes(precision: GpuPrecision) -> usize {
    match precision {
        GpuPrecision::F32 => 4,
        GpuPrecision::F64 => 8,
    }
}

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
            let len = v.len().max(1);
            let bytes = if v.is_empty() {
                Bytes::from_elems(vec![0.0_f32])
            } else {
                Bytes::from_elems(v)
            };
            let handle = client.memory_persistent_allocation(bytes, |b| client.create(b));
            TensorHandle::new_contiguous(vec![len], handle, ElemType::Float(FloatKind::F32))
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
    let mut staged = Vec::with_capacity(data.len());
    staged.extend_from_slice(data);
    client.write(&tensor.handle, Bytes::from_elems(staged));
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
    let mut staged = Vec::with_capacity(data.len());
    staged.extend_from_slice(data);
    client.write(&tensor.handle, Bytes::from_elems(staged));
    Ok(())
}

/// Overwrites a persistent `f32` or `f64` device tensor in place from an `f64` host slice.
pub fn write_tensor_from_f64(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f64],
    precision: GpuPrecision,
) -> Result<(), String> {
    write_tensor_subrange_from_f64(client, tensor, 0, data, precision)
}

/// Overwrites element range `[elem_offset .. elem_offset + data.len()]` of a persistent
/// `f32` or `f64` tensor in place via `Handle::offset_start`/`offset_end` (sub-slab PCIe write).
pub fn write_tensor_subrange_from_f64(
    client: &Client,
    tensor: &TensorHandle,
    elem_offset: usize,
    data: &[f64],
    precision: GpuPrecision,
) -> Result<(), String> {
    let total = tensor.shape().first().copied().unwrap_or(0);
    let end = elem_offset
        .checked_add(data.len())
        .ok_or_else(|| "tensor subrange offset overflow".to_string())?;
    if end > total {
        return Err(format!(
            "persistent float subrange write out of bounds: {elem_offset}..{end} > {total}"
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let elem_b = float_elem_bytes(precision);
    let mut handle = tensor.handle.clone();
    if elem_offset > 0 {
        handle = handle.offset_start((elem_offset * elem_b) as u64);
    }
    if end < total {
        handle = handle.offset_end(((total - end) * elem_b) as u64);
    }
    let bytes = match precision {
        GpuPrecision::F32 => {
            let mut staged = Vec::with_capacity(data.len());
            staged.extend(data.iter().map(|&x| x as f32));
            Bytes::from_elems(staged)
        }
        GpuPrecision::F64 => {
            let mut staged = Vec::with_capacity(data.len());
            staged.extend_from_slice(data);
            Bytes::from_elems(staged)
        }
    };
    client.write(&handle, bytes);
    Ok(())
}

/// Overwrites a persistent `f32` or `f64` device tensor in place from an `f32` host slice
/// in a single pass (zero double-copy for `F64`).
pub fn write_tensor_from_f32(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f32],
    precision: GpuPrecision,
) -> Result<(), String> {
    let expected = tensor.shape().first().copied().unwrap_or(0);
    if data.len() != expected {
        return Err(format!(
            "persistent float write mismatch: got {}, expected {expected}",
            data.len()
        ));
    }
    write_tensor_prefix_from_f32(client, tensor, data, precision)
}

/// Overwrites the prefix `[0..data.len()]` of a persistent `f32`/`f64` tensor in place using
/// `Handle::offset_end`, transferring ONLY the active prefix bytes over PCIe.
pub fn write_tensor_prefix_from_f32(
    client: &Client,
    tensor: &TensorHandle,
    data: &[f32],
    precision: GpuPrecision,
) -> Result<(), String> {
    let total = tensor.shape().first().copied().unwrap_or(0);
    if data.len() > total {
        return Err(format!(
            "persistent float prefix write overflow: got {}, capacity {total}",
            data.len()
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let elem_b = float_elem_bytes(precision);
    let mut handle = tensor.handle.clone();
    if data.len() < total {
        handle = handle.offset_end(((total - data.len()) * elem_b) as u64);
    }
    let bytes = match precision {
        GpuPrecision::F32 => {
            let mut staged = Vec::with_capacity(data.len());
            staged.extend_from_slice(data);
            Bytes::from_elems(staged)
        }
        GpuPrecision::F64 => {
            let mut staged = Vec::with_capacity(data.len());
            staged.extend(data.iter().map(|&x| f64::from(x)));
            Bytes::from_elems(staged)
        }
    };
    client.write(&handle, bytes);
    Ok(())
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
    write_tensor_subrange_u32(client, tensor, 0, data)
}

/// Overwrites element range `[elem_offset .. elem_offset + data.len()]` of a persistent `u32`
/// tensor in place via `Handle::offset_start`/`offset_end`.
pub fn write_tensor_subrange_u32(
    client: &Client,
    tensor: &TensorHandle,
    elem_offset: usize,
    data: &[u32],
) -> Result<(), String> {
    let total = tensor.shape().first().copied().unwrap_or(0);
    let end = elem_offset
        .checked_add(data.len())
        .ok_or_else(|| "u32 tensor subrange offset overflow".to_string())?;
    if end > total {
        return Err(format!(
            "persistent u32 subrange write out of bounds: {elem_offset}..{end} > {total}"
        ));
    }
    if data.is_empty() {
        return Ok(());
    }
    let mut handle = tensor.handle.clone();
    if elem_offset > 0 {
        handle = handle.offset_start((elem_offset * 4) as u64);
    }
    if end < total {
        handle = handle.offset_end(((total - end) * 4) as u64);
    }
    let mut staged = Vec::with_capacity(data.len());
    staged.extend_from_slice(data);
    client.write(&handle, Bytes::from_elems(staged));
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
    unpack_float_bytes_as_f64(&bytes, dst, precision)
}

/// Unpacks raw CubeCL readback [`Bytes`] (`f32` or `f64`) directly into pre-allocated `dst`.
pub fn unpack_float_bytes_as_f64(
    bytes: &Bytes,
    dst: &mut [f64],
    precision: GpuPrecision,
) -> Result<(), String> {
    match precision {
        GpuPrecision::F32 => {
            let floats = f32::from_bytes(bytes);
            if floats.len() < dst.len() {
                return Err("cubecl f32 readback underflow".into());
            }
            for (to, &from) in dst.iter_mut().zip(floats) {
                *to = f64::from(from);
            }
        }
        GpuPrecision::F64 => {
            let floats = f64::from_bytes(bytes);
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
    /// Drive floats per frame (`4` for `[fv, fh, core_l, core_r]`, `5` with 3rd port `fl`).
    pub drive_stride: usize,
    /// Workgroups per instance (`wgs_per_inst`).
    pub wgs_per_instance: usize,
    /// Number of concurrent instances (`1` normal, `8`/`16`/`32` slab/symphony batch).
    pub instances: usize,
    /// Element precision (`F32` RT default or native `F64`).
    pub precision: GpuPrecision,
}

/// One persistent device buffer slot inside [`GpuStagingRing`].
pub struct StagingSlot {
    /// Interleaved per-frame core displacement+velocity `[instances * max_frames * 2 * core_modes]` (`[1]` if `core_modes == 0`).
    pub core_qv_dev: TensorHandle,
    /// Per-instance per-frame port drive `[instances * max_frames * drive_stride]` (`2 KiB/inst` for 128f `f32` 2-port).
    pub drive_dev: TensorHandle,
    /// Per-batch-slot smooth FDN room-mix ramp `[instances * 2]` (`[mix_start, mix_end]` in `[0, 2]`).
    pub room_mix_dev: TensorHandle,
    /// Per-workgroup intermediate stereo sums `[instances * wgs_per_instance * max_frames * 2]`.
    pub wg_audio_lr_dev: TensorHandle,
    /// Final GPU-reduced stereo output `[instances * max_frames * 2]` (`1 KiB/inst` for 128f `f32`).
    pub final_stereo_lr_dev: TensorHandle,
}

impl StagingSlot {
    fn new(client: &Client, cfg: StagingRingConfig) -> Self {
        let core_len = (cfg.instances * cfg.max_frames * 2 * cfg.core_modes).max(1);
        let drive_len = (cfg.instances * cfg.max_frames * cfg.drive_stride).max(1);
        let wg_len = (cfg.instances * cfg.wgs_per_instance * cfg.max_frames * 2).max(1);
        let final_len = (cfg.instances * cfg.max_frames * 2).max(1);
        let unity_mix = vec![1.0_f64; (cfg.instances * 2).max(2)];
        Self {
            core_qv_dev: persistent_tensor_float(client, &vec![0.0_f64; core_len], cfg.precision),
            drive_dev: persistent_tensor_float(client, &vec![0.0_f64; drive_len], cfg.precision),
            room_mix_dev: persistent_tensor_float(client, &unity_mix, cfg.precision),
            wg_audio_lr_dev: persistent_tensor_float(client, &vec![0.0_f64; wg_len], cfg.precision),
            final_stereo_lr_dev: persistent_tensor_float(
                client,
                &vec![0.0_f64; final_len],
                cfg.precision,
            ),
        }
    }
}

/// Persistent double-buffered device & host staging ring for minimal-PCIe batched streaming.
pub struct GpuStagingRing {
    config: StagingRingConfig,
    slots: [StagingSlot; STAGING_RING_SLOTS],
    active_slot: usize,
    room_mix_dirty: [bool; STAGING_RING_SLOTS],
    /// Pre-allocated host-side packed `[core_q, core_v]` slice `[instances * max_frames * 2 * core_modes]`.
    pub host_core_qv: Box<[f32]>,
    /// Pre-allocated host-side port drive slice `[instances * max_frames * drive_stride]`.
    pub host_drive: Box<[f32]>,
    /// Pre-allocated host-side room-mix ramps `[instances * 2]` (`[mix_start, mix_end]`).
    pub host_room_mix: Box<[f32]>,
    /// Pre-allocated host-side reduced stereo readback slice `[instances * max_frames * 2]`.
    pub host_stereo_out: Box<[f64]>,
}

impl GpuStagingRing {
    /// Allocates two persistent device slots and matching host-side staging buffers.
    pub fn new(client: &Client, config: StagingRingConfig) -> Result<Self, String> {
        if config.max_frames == 0
            || config.wgs_per_instance == 0
            || config.instances == 0
            || config.drive_stride < 4
        {
            return Err(
                "staging ring requires positive frames, workgroups, instances, and drive_stride >= 4"
                    .into(),
            );
        }
        let slots = [
            StagingSlot::new(client, config),
            StagingSlot::new(client, config),
        ];
        Ok(Self {
            config,
            slots,
            active_slot: 0,
            room_mix_dirty: [false; STAGING_RING_SLOTS],
            host_core_qv: vec![0.0_f32; config.instances * config.max_frames * 2 * config.core_modes]
                .into_boxed_slice(),
            host_drive: vec![0.0_f32; config.instances * config.max_frames * config.drive_stride]
                .into_boxed_slice(),
            host_room_mix: vec![1.0_f32; config.instances * 2].into_boxed_slice(),
            host_stereo_out: vec![0.0_f64; config.instances * config.max_frames * 2]
                .into_boxed_slice(),
        })
    }

    /// Returns the ring's immutable capacity configuration.
    #[inline]
    pub fn config(&self) -> StagingRingConfig {
        self.config
    }

    /// Exact PCIe bytes uploaded per block across all configured instances
    /// (`2,048 B` per 128f `f32` instance in port-only 2-port mode).
    #[inline]
    pub fn pcie_upload_bytes(&self) -> usize {
        self.pcie_upload_bytes_for(self.config.instances)
    }

    /// Exact PCIe bytes uploaded for `active_count` active instances.
    #[inline]
    pub fn pcie_upload_bytes_for(&self, active_count: usize) -> usize {
        let elem = float_elem_bytes(self.config.precision);
        active_count
            * (self.config.max_frames * self.config.drive_stride
                + self.config.max_frames * self.config.core_modes * 2)
            * elem
    }

    /// Exact PCIe bytes read back per block (`1,024 B` per 128f `f32` instance).
    #[inline]
    pub fn pcie_readback_bytes(&self) -> usize {
        self.pcie_readback_bytes_for(self.config.instances)
    }

    /// Exact PCIe bytes read back for `active_count` active instances.
    #[inline]
    pub fn pcie_readback_bytes_for(&self, active_count: usize) -> usize {
        let elem = float_elem_bytes(self.config.precision);
        active_count * self.config.max_frames * 2 * elem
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

    /// Packs per-frame `(core_q, core_v)` slices for compact batch slot `batch_pos` into `host_core_qv`.
    pub fn pack_core_qv_for_slot(&mut self, batch_pos: usize, core_q: &[f32], core_v: &[f32]) {
        let cm = self.config.core_modes;
        if cm == 0 {
            return;
        }
        let frames = self.config.max_frames;
        let dst_base = batch_pos * frames * 2 * cm;
        for f in 0..frames {
            let src = f * cm;
            let dst = dst_base + f * 2 * cm;
            self.host_core_qv[dst..dst + cm].copy_from_slice(&core_q[src..src + cm]);
            self.host_core_qv[dst + cm..dst + 2 * cm].copy_from_slice(&core_v[src..src + cm]);
        }
    }

    /// Updates `host_room_mix[..ramps.len() * 2]` and marks device slots dirty only if changed.
    pub fn set_room_mix_ramps(&mut self, ramps: &[(f32, f32)]) -> Result<(), String> {
        if ramps.len() > self.config.instances {
            return Err("room_mix ramp slice exceeds staging capacity".into());
        }
        let mut changed = false;
        for (i, &(s, e)) in ramps.iter().enumerate() {
            if !s.is_finite() || !e.is_finite() || !(0.0..=2.0).contains(&s) || !(0.0..=2.0).contains(&e) {
                return Err(format!(
                    "room_mix ramp[{i}] = ({s}, {e}) must be finite and within [0.0, 2.0]"
                ));
            }
            if self.host_room_mix[i * 2] != s || self.host_room_mix[i * 2 + 1] != e {
                self.host_room_mix[i * 2] = s;
                self.host_room_mix[i * 2 + 1] = e;
                changed = true;
            }
        }
        if changed {
            self.room_mix_dirty = [true; STAGING_RING_SLOTS];
        }
        Ok(())
    }

    /// Uploads ONLY the `active_count` prefix of host staging slices into persistent device
    /// buffers of `slot_idx` in place (zero wasted PCIe traffic for unused slab slots!).
    pub fn upload_slot_prefix(
        &mut self,
        client: &Client,
        slot_idx: usize,
        active_count: usize,
    ) -> Result<(), String> {
        if active_count == 0 || active_count > self.config.instances {
            return Err("upload_slot_prefix active_count out of bounds".into());
        }
        let idx = slot_idx % STAGING_RING_SLOTS;
        let slot = &self.slots[idx];
        let p = self.config.precision;
        if self.room_mix_dirty[idx] {
            write_tensor_from_f32(client, &slot.room_mix_dev, &self.host_room_mix, p)?;
            self.room_mix_dirty[idx] = false;
        }
        if self.config.core_modes > 0 {
            let core_len = active_count * self.config.max_frames * 2 * self.config.core_modes;
            write_tensor_prefix_from_f32(
                client,
                &slot.core_qv_dev,
                &self.host_core_qv[..core_len],
                p,
            )?;
        }
        let drv_len = active_count * self.config.max_frames * self.config.drive_stride;
        write_tensor_prefix_from_f32(client, &slot.drive_dev, &self.host_drive[..drv_len], p)
    }

    /// Uploads caller-provided drive directly (plus packed `host_core_qv` if `core_modes > 0`)
    /// into `slot_idx` without an extra copy into `host_drive`.
    pub fn upload_slot_direct_drive(
        &mut self,
        client: &Client,
        slot_idx: usize,
        active_count: usize,
        drive: &[f32],
    ) -> Result<(), String> {
        let idx = slot_idx % STAGING_RING_SLOTS;
        let slot = &self.slots[idx];
        let p = self.config.precision;
        if self.room_mix_dirty[idx] {
            write_tensor_from_f32(client, &slot.room_mix_dev, &self.host_room_mix, p)?;
            self.room_mix_dirty[idx] = false;
        }
        if self.config.core_modes > 0 {
            let core_len = active_count * self.config.max_frames * 2 * self.config.core_modes;
            write_tensor_prefix_from_f32(
                client,
                &slot.core_qv_dev,
                &self.host_core_qv[..core_len],
                p,
            )?;
        }
        write_tensor_prefix_from_f32(client, &slot.drive_dev, drive, p)
    }

    /// Returns a prefix-trimmed CubeCL [`Handle`] covering ONLY `0..active_count` stereo outputs
    /// so multiple slabs/buckets can be read back together in ONE single `client.read(handles)`.
    pub fn readback_handle_prefix(&self, slot_idx: usize, active_count: usize) -> Handle {
        let slot = self.slot(slot_idx);
        let tensor = if self.config.wgs_per_instance == 1 {
            &slot.wg_audio_lr_dev
        } else {
            &slot.final_stereo_lr_dev
        };
        let elem = float_elem_bytes(self.config.precision);
        let full_elems = self.config.instances * self.config.max_frames * 2;
        let active_elems = active_count.min(self.config.instances) * self.config.max_frames * 2;
        let mut handle = tensor.handle.clone();
        if active_elems < full_elems {
            handle = handle.offset_end(((full_elems - active_elems) * elem) as u64);
        }
        handle
    }

    /// Unpacks `active_count` reduced stereo frames from raw CubeCL readback [`Bytes`] into
    /// pre-allocated `host_stereo_out`.
    pub fn unpack_readback_prefix(
        &mut self,
        bytes: &Bytes,
        active_count: usize,
    ) -> Result<&[f64], String> {
        let active_elems = active_count.min(self.config.instances) * self.config.max_frames * 2;
        unpack_float_bytes_as_f64(
            bytes,
            &mut self.host_stereo_out[..active_elems],
            self.config.precision,
        )?;
        Ok(&self.host_stereo_out[..active_elems])
    }

    /// Reads back the GPU-reduced final stereo buffer for `active_count` instances in ONE
    /// `read_one` call into `host_stereo_out`.
    pub fn readback_reduced_slot_prefix(
        &mut self,
        client: &Client,
        slot_idx: usize,
        active_count: usize,
    ) -> Result<&[f64], String> {
        let handle = self.readback_handle_prefix(slot_idx, active_count);
        let bytes = client
            .read_one(handle)
            .map_err(|err| format!("cubecl readback failed: {err:?}"))?;
        self.unpack_readback_prefix(&bytes, active_count)
    }

    /// Reads back all configured instances from `slot_idx` into `host_stereo_out`.
    pub fn readback_reduced_slot(
        &mut self,
        client: &Client,
        slot_idx: usize,
    ) -> Result<&[f64], String> {
        self.readback_reduced_slot_prefix(client, slot_idx, self.config.instances)
    }

    /// Copies reduced stereo output for compact batch position `batch_pos` into `out_l`/`out_r`.
    pub fn copy_instance_stereo(
        &self,
        batch_pos: usize,
        frames: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let max_f = self.config.max_frames;
        let count = frames.min(max_f).min(out_l.len()).min(out_r.len());
        let base = batch_pos * max_f * 2;
        for f in 0..count {
            out_l[f] = self.host_stereo_out[base + f * 2] as f32;
            out_r[f] = self.host_stereo_out[base + f * 2 + 1] as f32;
        }
    }

    /// Copies reduced stereo outputs for `0..batch_count` compact instances into flat
    /// `[batch_count * frames]` slices `out_l`/`out_r`.
    pub fn copy_batch_stereo(
        &self,
        batch_count: usize,
        frames: usize,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let max_f = self.config.max_frames;
        let count = batch_count.min(self.config.instances);
        let f_cnt = frames.min(max_f);
        for b in 0..count {
            let src_base = b * max_f * 2;
            let dst_base = b * f_cnt;
            for f in 0..f_cnt {
                out_l[dst_base + f] = self.host_stereo_out[src_base + f * 2] as f32;
                out_r[dst_base + f] = self.host_stereo_out[src_base + f * 2 + 1] as f32;
            }
        }
    }
}
