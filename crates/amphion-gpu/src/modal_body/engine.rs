//! Persistent multi-instance GPU engine wrapper for [`super::kernel`].
//!
//! # Design & Information Hiding
//! - **Hides**: Strictly **8-storage-buffer WebGPU-baseline-compliant** persistent VRAM tensor
//!   allocations (`upper_state`, `body_params`, `fdn_state`, `fdn_u32`, `drive`, `room_mix`,
//!   `core_qv`, `wg_audio_lr`) in `f32` or native `f64`, per-slot subrange table updates via
//!   `Handle::offset_start`/`offset_end`, prefix-only PCIe uploads/readbacks for partial slab
//!   waves, GPU-side zero-alloc reset, and split upload/launch/readback hooks for multi-slab
//!   single-fence `client.read(handles)` execution inside [`crate::SharedGpuScheduler`].
//! - **Contract**: Zero `std::thread` dependencies (`wasm32` + WebGPU AudioWorklet ready).
//!   Supports single-instance `process_block`, full multi-instance `batch_process_blocks`,
//!   and pipelined `stage_and_launch_active` + `unpack_readback_bytes`.
//! - **Failure**: Construction and table updates validate precision & tables before GPU access.

use super::kernel::{
    amphion_modal_body_fdn_kernel, reduce_workgroups_stereo_kernel, reset_modal_body_state_kernel,
};
use super::spec::{MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables, fdn_mixer_kernel_id};
use crate::staging::{
    GpuStagingRing, StagingRingConfig, persistent_tensor_float, persistent_tensor_u32,
    read_tensor_as_f64_into, write_tensor_from_f32, write_tensor_subrange_from_f64,
    write_tensor_subrange_u32,
};
use crate::{GpuPrecision, GpuRuntime};
#[cfg(not(target_arch = "wasm32"))]
use cubecl::bytes::Bytes;
use cubecl::prelude::*;
#[cfg(not(target_arch = "wasm32"))]
use cubecl::server::Handle;
use cubecl::std::tensor::TensorHandle;
use std::sync::atomic::{AtomicU64, Ordering};

struct BlockTimer {
    #[cfg(not(target_arch = "wasm32"))]
    start: std::time::Instant,
}

impl BlockTimer {
    #[inline]
    fn start() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            start: std::time::Instant::now(),
        }
    }

    #[inline]
    fn elapsed_ns(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }
}

/// Persistent GPU engine owning heterogeneous multi-instance modal/FDN state and a
/// double-buffered [`GpuStagingRing`] (`<= 8` storage bindings, `wasm32`-clean).
pub struct ModalBodyGpuEngine {
    runtime: GpuRuntime,
    config: ModalBodyConfig,
    has_port3: bool,
    /// Binding 0: `[cap * 2 * um]` -> per-instance `[q[um], p[um]]`.
    upper_state: TensorHandle,
    /// Binding 1: `[cap * per_inst_params]` -> per-instance `[upper_params | fdn_params | core_rad]`.
    body_params: TensorHandle,
    /// Binding 2: `[cap * fc * fstride | cap * fc]` -> `[fdn_buf | fdn_lp_state]`.
    fdn_state: TensorHandle,
    /// Binding 3: `[cap * fc | cap * fc | cap]` -> `[fdn_ptrs | fdn_lens | active_inst_map]`.
    fdn_u32: TensorHandle,
    per_inst_params: usize,
    fdn_lens_host: Vec<u32>,
    fdn_lp_alpha_host: Vec<f64>,
    active_inst_host: Vec<u32>,
    identity_inst_map: Vec<u32>,
    staging: GpuStagingRing,
    dispatches: AtomicU64,
}

impl ModalBodyGpuEngine {
    /// Initializes persistent GPU tables (replicated across `0..config.instances`),
    /// zeroed modal/FDN/LP states, and a minimal-PCIe double-buffered staging ring.
    pub fn new(
        runtime: GpuRuntime,
        config: ModalBodyConfig,
        tables: &ModalBodyTables,
    ) -> Result<Self, String> {
        let single_cfg = config.single_instance();
        tables.validate(&single_cfg).map_err(str::to_string)?;
        config.validate().map_err(str::to_string)?;
        runtime.validate_precision(config.precision)?;
        let has_port3 = tables.has_port3(config.upper_modes as usize);
        let inst = config.instances as usize;
        let (um, cm, fc) = (
            config.upper_modes as usize,
            config.core_modes as usize,
            config.fdn_channels as usize,
        );
        let per_inst_params = upper_plane_count(has_port3) * um + (5 * fc + 3) + 4 * cm;
        let mut body_params_host = vec![0.0_f64; inst * per_inst_params];
        let mut fdn_lens_host = vec![1_u32; inst * fc];
        let mut fdn_lp_alpha_host = vec![1.0_f64; inst];

        for i in 0..inst {
            pack_single_instance_params(
                &single_cfg,
                has_port3,
                tables,
                &mut body_params_host[i * per_inst_params..(i + 1) * per_inst_params],
                &mut fdn_lens_host[i * fc..(i + 1) * fc],
                &mut fdn_lp_alpha_host[i],
            )?;
        }

        Self::from_packed_hosts(
            runtime,
            config,
            has_port3,
            per_inst_params,
            &body_params_host,
            fdn_lens_host,
            fdn_lp_alpha_host,
        )
    }

    /// Initializes a heterogeneous multi-instance GPU batch engine from distinct per-instance
    /// tables (`tables_per_instance.len() == config.instances`).
    pub fn new_batch(
        runtime: GpuRuntime,
        config: ModalBodyConfig,
        tables_per_instance: &[ModalBodyTables],
    ) -> Result<Self, String> {
        config.validate().map_err(str::to_string)?;
        runtime.validate_precision(config.precision)?;
        let inst = config.instances as usize;
        if tables_per_instance.len() != inst {
            return Err(format!(
                "new_batch table count mismatch: got {}, expected {inst}",
                tables_per_instance.len()
            ));
        }
        let single_cfg = config.single_instance();
        let (um, cm, fc) = (
            config.upper_modes as usize,
            config.core_modes as usize,
            config.fdn_channels as usize,
        );
        let has_port3 = tables_per_instance.iter().any(|t| t.has_port3(um));
        let per_inst_params = upper_plane_count(has_port3) * um + (5 * fc + 3) + 4 * cm;
        let mut body_params_host = vec![0.0_f64; inst * per_inst_params];
        let mut fdn_lens_host = vec![1_u32; inst * fc];
        let mut fdn_lp_alpha_host = vec![1.0_f64; inst];

        for (i, tbl) in tables_per_instance.iter().enumerate() {
            pack_single_instance_params(
                &single_cfg,
                has_port3,
                tbl,
                &mut body_params_host[i * per_inst_params..(i + 1) * per_inst_params],
                &mut fdn_lens_host[i * fc..(i + 1) * fc],
                &mut fdn_lp_alpha_host[i],
            )?;
        }

        Self::from_packed_hosts(
            runtime,
            config,
            has_port3,
            per_inst_params,
            &body_params_host,
            fdn_lens_host,
            fdn_lp_alpha_host,
        )
    }

    /// Allocates a fixed-capacity slab engine initialized with neutral passive tables, ready
    /// for subrange per-slot [`Self::update_instance_tables`] registration.
    pub fn new_slab(
        runtime: GpuRuntime,
        single_inst_config: ModalBodyConfig,
        slab_capacity: usize,
        has_port3: bool,
    ) -> Result<Self, String> {
        if slab_capacity == 0 {
            return Err("slab capacity must be positive".into());
        }
        let cfg = single_inst_config.with_instances(slab_capacity as u32);
        let neutral = ModalBodyTables::neutral_for_config(&single_inst_config, has_port3)
            .map_err(str::to_string)?;
        Self::new(runtime, cfg, &neutral)
    }

    fn from_packed_hosts(
        runtime: GpuRuntime,
        config: ModalBodyConfig,
        has_port3: bool,
        per_inst_params: usize,
        body_params_host: &[f64],
        fdn_lens_host: Vec<u32>,
        fdn_lp_alpha_host: Vec<f64>,
    ) -> Result<Self, String> {
        let client = runtime.client();
        let p = config.precision;
        let (inst, um, fc, fs) = (
            config.instances as usize,
            config.upper_modes as usize,
            config.fdn_channels as usize,
            config.fdn_stride as usize,
        );
        let drive_stride = if has_port3 {
            ModalBodyTables::DRIVE_STRIDE_3PORT
        } else {
            ModalBodyTables::DRIVE_STRIDE_2PORT
        };
        let staging = GpuStagingRing::new(
            client,
            StagingRingConfig {
                max_frames: config.frames as usize,
                core_modes: config.core_modes as usize,
                drive_stride,
                wgs_per_instance: config.workgroups_per_instance() as usize,
                instances: inst,
                precision: p,
            },
        )?;
        let identity_inst_map: Vec<u32> = (0..inst).map(|i| i as u32).collect();

        let mut fdn_u32_init = vec![0_u32; (2 * inst * fc + inst).max(1)];
        if fc > 0 {
            fdn_u32_init[inst * fc..2 * inst * fc].copy_from_slice(&fdn_lens_host);
        }
        fdn_u32_init[2 * inst * fc..2 * inst * fc + inst].copy_from_slice(&identity_inst_map);

        let upper_state_len = (inst * 2 * um).max(1);
        let fdn_state_len = (inst * fc * fs + inst * fc).max(1);

        Ok(Self {
            upper_state: persistent_tensor_float(client, &vec![0.0; upper_state_len], p),
            body_params: persistent_tensor_float(client, body_params_host, p),
            fdn_state: persistent_tensor_float(client, &vec![0.0; fdn_state_len], p),
            fdn_u32: persistent_tensor_u32(client, &fdn_u32_init),
            per_inst_params,
            fdn_lens_host,
            fdn_lp_alpha_host,
            active_inst_host: identity_inst_map.clone(),
            identity_inst_map,
            staging,
            dispatches: AtomicU64::new(0),
            runtime,
            config,
            has_port3,
        })
    }

    /// Returns the immutable engine configuration.
    #[inline]
    pub fn config(&self) -> ModalBodyConfig {
        self.config
    }

    /// Returns whether this engine is compiled with the optional 3rd longitudinal drive port.
    #[inline]
    pub fn has_port3(&self) -> bool {
        self.has_port3
    }

    /// Returns per-frame drive stride (`4` for 2-port `[fv, fh, core_l, core_r]`, `5` for 3-port).
    #[inline]
    pub fn drive_stride(&self) -> usize {
        self.staging.config().drive_stride
    }

    /// Returns the underlying GPU runtime metadata.
    #[inline]
    pub fn runtime(&self) -> &GpuRuntime {
        &self.runtime
    }

    /// Returns an immutable view of the staging ring.
    #[inline]
    pub fn staging(&self) -> &GpuStagingRing {
        &self.staging
    }

    /// Returns a mutable view of the staging ring for direct zero-copy worker packing.
    #[inline]
    pub fn staging_mut(&mut self) -> &mut GpuStagingRing {
        &mut self.staging
    }

    /// Returns total CubeCL kernel launches executed on this engine (Gate G9 telemetry).
    #[inline]
    pub fn gpu_dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    /// Returns exact PCIe upload + readback bytes per full-capacity audio block.
    #[inline]
    pub fn pcie_bytes_per_block(&self) -> (usize, usize) {
        (
            self.staging.pcie_upload_bytes(),
            self.staging.pcie_readback_bytes(),
        )
    }

    /// Cold-path subrange update of parameter tables for ONLY slot `inst` via
    /// `Handle::offset_start`/`offset_end` (never re-uploads sibling instances' tables!).
    pub fn update_instance_tables(
        &mut self,
        inst: usize,
        tables: &ModalBodyTables,
    ) -> Result<(), String> {
        let cap = self.config.instances as usize;
        if inst >= cap {
            return Err(format!(
                "instance index {inst} out of bounds for slab capacity {cap}"
            ));
        }
        let single_cfg = self.config.single_instance();
        let fc = self.config.fdn_channels as usize;
        let mut slot_params = vec![0.0_f64; self.per_inst_params];
        let mut slot_lens = vec![1_u32; fc];
        let mut slot_lp = 1.0_f64;
        pack_single_instance_params(
            &single_cfg,
            self.has_port3,
            tables,
            &mut slot_params,
            &mut slot_lens,
            &mut slot_lp,
        )?;
        self.fdn_lp_alpha_host[inst] = slot_lp;
        if fc > 0 {
            self.fdn_lens_host[inst * fc..(inst + 1) * fc].copy_from_slice(&slot_lens);
        }

        let client = self.runtime.client();
        write_tensor_subrange_from_f64(
            client,
            &self.body_params,
            inst * self.per_inst_params,
            &slot_params,
            self.config.precision,
        )?;
        if fc > 0 {
            write_tensor_subrange_u32(client, &self.fdn_u32, cap * fc + inst * fc, &slot_lens)?;
        }
        Ok(())
    }

    /// Configures per-block smooth passive FDN `room_mix` ramps `[mix_start, mix_end]` in
    /// `[0.0, 2.0]` for compact batch slots `0..ramps.len()`.
    pub fn set_room_mix_ramps(&mut self, ramps: &[(f32, f32)]) -> Result<(), String> {
        self.staging.set_room_mix_ramps(ramps)
    }

    fn sync_active_inst_map(&mut self, entries: &[u32]) -> Result<(), String> {
        let cap = self.config.instances as usize;
        if entries.is_empty() || entries.len() > cap {
            return Err("active instance entry count out of engine capacity".into());
        }
        let mut changed = false;
        for (i, &val) in entries.iter().enumerate() {
            if self.active_inst_host[i] != val {
                self.active_inst_host[i] = val;
                changed = true;
            }
        }
        if changed {
            let fc = self.config.fdn_channels as usize;
            let map_offset = 2 * cap * fc;
            write_tensor_subrange_u32(
                self.runtime.client(),
                &self.fdn_u32,
                map_offset,
                &self.active_inst_host[..entries.len()],
            )?;
        }
        Ok(())
    }

    /// Zeroes all persistent GPU modal, FDN, and LP state tensors in VRAM via compute kernel
    /// (zero host heap allocation, zero PCIe transfer).
    pub fn reset(&self) -> Result<(), String> {
        self.launch_reset_range(0, self.config.instances);
        Ok(())
    }

    /// Zeroes persistent GPU modal, FDN, and LP state for a single instance `inst` in VRAM.
    pub fn reset_instance(&self, inst: usize) -> Result<(), String> {
        if inst >= self.config.instances as usize {
            return Err(format!(
                "reset_instance index {inst} out of bounds for capacity {}",
                self.config.instances
            ));
        }
        self.launch_reset_range(inst as u32, 1);
        Ok(())
    }

    fn launch_reset_range(&self, inst_start: u32, count: u32) {
        let client = self.runtime.client();
        let cc = CubeCount::Static(count, 1, 1);
        let cd = CubeDim::new_1d(MODAL_WORKGROUP_THREADS);
        match self.config.precision {
            GpuPrecision::F32 => reset_modal_body_state_kernel::launch::<f32>(
                client,
                cc,
                cd,
                self.upper_state.clone().into_arg(),
                self.fdn_state.clone().into_arg(),
                self.fdn_u32.clone().into_arg(),
                self.config.instances,
                inst_start,
                self.config.upper_modes,
                self.config.fdn_channels,
                self.config.fdn_stride,
            ),
            GpuPrecision::F64 => reset_modal_body_state_kernel::launch::<f64>(
                client,
                cc,
                cd,
                self.upper_state.clone().into_arg(),
                self.fdn_state.clone().into_arg(),
                self.fdn_u32.clone().into_arg(),
                self.config.instances,
                inst_start,
                self.config.upper_modes,
                self.config.fdn_channels,
                self.config.fdn_stride,
            ),
        }
    }

    /// Seeds initial `(upper_q, upper_p, fdn_buf, fdn_ptrs)` in place and clears `fdn_lp_state`.
    pub fn seed_state(
        &self,
        upper_q: &[f32],
        upper_p: &[f32],
        fdn_buf: &[f32],
        fdn_ptrs: &[u32],
    ) -> Result<(), String> {
        let client = self.runtime.client();
        let p = self.config.precision;
        let (inst, um, fc, fs) = (
            self.config.instances as usize,
            self.config.upper_modes as usize,
            self.config.fdn_channels as usize,
            self.config.fdn_stride as usize,
        );
        if um > 0 {
            if upper_q.len() != inst * um || upper_p.len() != inst * um {
                return Err("seed_state upper_q/upper_p slice length mismatch".into());
            }
            let mut packed = vec![0.0_f32; inst * 2 * um];
            for i in 0..inst {
                let dst = i * 2 * um;
                packed[dst..dst + um].copy_from_slice(&upper_q[i * um..(i + 1) * um]);
                packed[dst + um..dst + 2 * um].copy_from_slice(&upper_p[i * um..(i + 1) * um]);
            }
            write_tensor_from_f32(client, &self.upper_state, &packed, p)?;
        }
        if fc > 0 {
            if fdn_buf.len() != inst * fc * fs || fdn_ptrs.len() != inst * fc {
                return Err("seed_state fdn_buf/fdn_ptrs slice length mismatch".into());
            }
            let mut packed_fdn = vec![0.0_f32; inst * fc * fs + inst * fc];
            packed_fdn[..inst * fc * fs].copy_from_slice(fdn_buf);
            write_tensor_from_f32(client, &self.fdn_state, &packed_fdn, p)?;
            write_tensor_subrange_u32(client, &self.fdn_u32, 0, fdn_ptrs)?;
        }
        Ok(())
    }

    /// Launches one pre-uploaded slot for all configured instances (plus on-GPU stereo
    /// reduction if `wgs_per_inst > 1`).
    pub fn launch_slot(&self, slot_idx: usize) {
        self.launch_slot_active(slot_idx, self.config.instances);
    }

    /// Launches one pre-uploaded slot for `active_instances` (`1..=config.instances`) mapped
    /// via `active_inst_map` along `CUBE_POS_Y`.
    pub fn launch_slot_active(&self, slot_idx: usize, active_instances: u32) {
        let slot = self.staging.slot(slot_idx);
        let client = self.runtime.client();
        let wpi = self.config.workgroups_per_instance();
        let cc = CubeCount::Static(wpi, active_instances, 1);
        let cd = CubeDim::new_1d(MODAL_WORKGROUP_THREADS);
        match self.config.precision {
            GpuPrecision::F32 => {
                amphion_modal_body_fdn_kernel::launch::<f32>(
                    client,
                    cc,
                    cd,
                    self.upper_state.clone().into_arg(),
                    self.body_params.clone().into_arg(),
                    self.fdn_state.clone().into_arg(),
                    self.fdn_u32.clone().into_arg(),
                    slot.drive_dev.clone().into_arg(),
                    slot.room_mix_dev.clone().into_arg(),
                    slot.core_qv_dev.clone().into_arg(),
                    slot.wg_audio_lr_dev.clone().into_arg(),
                    self.config.instances,
                    self.config.upper_modes,
                    self.config.core_modes,
                    self.config.fdn_channels,
                    self.config.fdn_stride,
                    fdn_mixer_kernel_id(self.config.mixer_kind),
                    self.config.frames,
                    self.config.lossless,
                    self.has_port3,
                );
                if wpi > 1 && !self.config.lossless {
                    reduce_workgroups_stereo_kernel::launch::<f32>(
                        client,
                        CubeCount::Static(active_instances, 1, 1),
                        CubeDim::new_1d(self.config.frames.min(256)),
                        slot.wg_audio_lr_dev.clone().into_arg(),
                        slot.final_stereo_lr_dev.clone().into_arg(),
                        wpi,
                        self.config.frames,
                    );
                }
            }
            GpuPrecision::F64 => {
                amphion_modal_body_fdn_kernel::launch::<f64>(
                    client,
                    cc,
                    cd,
                    self.upper_state.clone().into_arg(),
                    self.body_params.clone().into_arg(),
                    self.fdn_state.clone().into_arg(),
                    self.fdn_u32.clone().into_arg(),
                    slot.drive_dev.clone().into_arg(),
                    slot.room_mix_dev.clone().into_arg(),
                    slot.core_qv_dev.clone().into_arg(),
                    slot.wg_audio_lr_dev.clone().into_arg(),
                    self.config.instances,
                    self.config.upper_modes,
                    self.config.core_modes,
                    self.config.fdn_channels,
                    self.config.fdn_stride,
                    fdn_mixer_kernel_id(self.config.mixer_kind),
                    self.config.frames,
                    self.config.lossless,
                    self.has_port3,
                );
                if wpi > 1 && !self.config.lossless {
                    reduce_workgroups_stereo_kernel::launch::<f64>(
                        client,
                        CubeCount::Static(active_instances, 1, 1),
                        CubeDim::new_1d(self.config.frames.min(256)),
                        slot.wg_audio_lr_dev.clone().into_arg(),
                        slot.final_stereo_lr_dev.clone().into_arg(),
                        wpi,
                        self.config.frames,
                    );
                }
            }
        }
        self.dispatches.fetch_add(1, Ordering::Relaxed);
    }

    /// Uploads instance-0 port drive into the active slot, runs GPU + on-GPU stereo reduction,
    /// and reads back `1 KiB` (single-instance synchronous offline / Gate-G5 API).
    pub fn process_block(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<u64, String> {
        let frames = self.config.frames as usize;
        let cm = self.config.core_modes as usize;
        let ds = self.drive_stride();
        if drive.len() < frames * ds || out_l.len() < frames || out_r.len() < frames {
            return Err("modal body block buffers smaller than configured frames".into());
        }
        if cm > 0 {
            let need = frames * cm;
            if core_q.len() < need || core_v.len() < need {
                return Err("core_q/core_v slice smaller than frames * core_modes".into());
            }
            self.staging.pack_core_qv_for_slot(0, core_q, core_v);
        }
        self.sync_active_inst_map(&[0])?;
        let t0 = BlockTimer::start();
        let slot_idx = self.staging.active_slot_index();
        self.staging.upload_slot_direct_drive(
            self.runtime.client(),
            slot_idx,
            1,
            &drive[..frames * ds],
        )?;
        self.launch_slot_active(slot_idx, 1);
        self.staging
            .readback_reduced_slot_prefix(self.runtime.client(), slot_idx, 1)?;
        self.staging.advance_slot();
        let dur_ns = t0.elapsed_ns();
        self.staging.copy_instance_stereo(0, frames, out_l, out_r);
        Ok(dur_ns)
    }

    /// Processes ALL `0..config.instances` heterogeneous bodies in **ONE** GPU upload +
    /// **ONE** batched launch + **ONE** `read_one` stereo transfer.
    pub fn batch_process_blocks(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<u64, String> {
        let inst = self.config.instances as usize;
        let frames = self.config.frames as usize;
        let cm = self.config.core_modes as usize;
        let ds = self.drive_stride();
        let total_drv = inst * frames * ds;
        let total_out = inst * frames;
        if drive.len() < total_drv || out_l.len() < total_out || out_r.len() < total_out {
            return Err(format!(
                "batch_process_blocks buffer underflow: expected drive>={total_drv}, out>={total_out}"
            ));
        }
        if cm > 0 {
            let need = frames * cm;
            if core_q.len() < inst * need || core_v.len() < inst * need {
                return Err("batch_process_blocks core_q/core_v slice too small".into());
            }
            for i in 0..inst {
                self.staging.pack_core_qv_for_slot(
                    i,
                    &core_q[i * need..(i + 1) * need],
                    &core_v[i * need..(i + 1) * need],
                );
            }
        }
        let id_map = self.identity_inst_map.clone();
        self.sync_active_inst_map(&id_map)?;
        let t0 = BlockTimer::start();
        let slot_idx = self.staging.active_slot_index();
        self.staging.upload_slot_direct_drive(
            self.runtime.client(),
            slot_idx,
            inst,
            &drive[..total_drv],
        )?;
        self.launch_slot_active(slot_idx, self.config.instances);
        self.staging
            .readback_reduced_slot_prefix(self.runtime.client(), slot_idx, inst)?;
        self.staging.advance_slot();
        let dur_ns = t0.elapsed_ns();
        self.staging.copy_batch_stereo(inst, frames, out_l, out_r);
        Ok(dur_ns)
    }

    /// Pipelined multi-slab helper (Phase 1+2): uploads ONLY the `active_inst_entries.len()`
    /// prefix, launches the batched kernel + reduction, and returns the prefix-trimmed readback
    /// [`Handle`] so [`crate::SharedGpuScheduler`] can combine ALL active slabs across ALL
    /// buckets into ONE single `client.read(handles)` fence!
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn upload_and_launch_staged_active(
        &mut self,
        active_inst_entries: &[u32],
    ) -> Result<(usize, Handle), String> {
        let count = active_inst_entries.len();
        if count == 0 || count > self.config.instances as usize {
            return Err("active batch size out of slab capacity bounds".into());
        }
        self.sync_active_inst_map(active_inst_entries)?;
        let slot_idx = self.staging.active_slot_index();
        self.staging
            .upload_slot_prefix(self.runtime.client(), slot_idx, count)?;
        self.launch_slot_active(slot_idx, count as u32);
        let read_handle = self.staging.readback_handle_prefix(slot_idx, count);
        self.staging.advance_slot();
        Ok((count, read_handle))
    }

    /// Pipelined multi-slab helper (Phase 3): unpacks raw readback [`Bytes`] from a combined
    /// `client.read(handles)` into `self.staging.host_stereo_out`.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn unpack_staged_readback(
        &mut self,
        bytes: &Bytes,
        active_count: usize,
    ) -> Result<(), String> {
        self.staging.unpack_readback_prefix(bytes, active_count)?;
        Ok(())
    }

    /// Dispatches a pre-staged slot across all configured instances and reads the reduced stereo
    /// buffer (GPU compute + readback latency benchmark).
    pub fn benchmark_preloaded_step(&mut self) -> Result<u64, String> {
        let id_map = self.identity_inst_map.clone();
        self.sync_active_inst_map(&id_map)?;
        let t0 = BlockTimer::start();
        let slot_idx = self.staging.active_slot_index();
        self.launch_slot(slot_idx);
        self.staging
            .readback_reduced_slot(self.runtime.client(), slot_idx)?;
        self.staging.advance_slot();
        Ok(t0.elapsed_ns())
    }

    /// Reads persistent GPU state and returns total stored Hamiltonian energy (J) for instance 0.
    pub fn measure_energy_j(&self) -> Result<f64, String> {
        self.measure_instance_energy_j(0)
    }

    /// Reads persistent GPU state and returns total stored Hamiltonian energy (J) for `inst`,
    /// including modal, FDN delay-line, and passive 1-pole LP state energy.
    pub fn measure_instance_energy_j(&self, inst: usize) -> Result<f64, String> {
        let total_inst = self.config.instances as usize;
        if inst >= total_inst {
            return Err(format!(
                "measure_instance_energy_j index {inst} out of bounds for {total_inst}"
            ));
        }
        let client = self.runtime.client();
        let p = self.config.precision;
        let (um, fc, fs) = (
            self.config.upper_modes as usize,
            self.config.fdn_channels as usize,
            self.config.fdn_stride as usize,
        );
        let mut energy = 0.0_f64;
        if um > 0 {
            let mut st = vec![0.0_f64; total_inst * 2 * um];
            read_tensor_as_f64_into(client, &self.upper_state, &mut st, p)?;
            let base = inst * 2 * um;
            for m in 0..um {
                let qv = st[base + m];
                let pv = st[base + um + m];
                energy += 0.5 * (qv * qv + pv * pv);
            }
        }
        if fc > 0 {
            let mut fdn = vec![0.0_f64; total_inst * fc * fs + total_inst * fc];
            read_tensor_as_f64_into(client, &self.fdn_state, &mut fdn, p)?;
            let fdn_base = inst * fc * fs;
            let lens_base = inst * fc;
            for c in 0..fc {
                let len = self.fdn_lens_host[lens_base + c] as usize;
                for i in 0..len {
                    energy += 0.5 * fdn[fdn_base + c * fs + i].powi(2);
                }
            }
            let lp_alpha = self.fdn_lp_alpha_host[inst];
            if !self.config.lossless && (1e-12..0.999_999).contains(&lp_alpha) {
                let lp_base = total_inst * fc * fs + inst * fc;
                let lp_w = 0.5 * (1.0 - lp_alpha) / lp_alpha;
                for &v in &fdn[lp_base..lp_base + fc] {
                    energy += lp_w * v * v;
                }
            }
        }
        Ok(energy)
    }
}

#[inline]
const fn upper_plane_count(has_port3: bool) -> usize {
    if has_port3 {
        ModalBodyTables::UPPER_PLANES_3PORT
    } else {
        ModalBodyTables::UPPER_PLANES_2PORT
    }
}

fn pack_single_instance_params(
    single_cfg: &ModalBodyConfig,
    engine_has_port3: bool,
    tables: &ModalBodyTables,
    dst_params: &mut [f64],
    dst_fdn_lens: &mut [u32],
    dst_lp_alpha: &mut f64,
) -> Result<(), String> {
    tables.validate(single_cfg).map_err(str::to_string)?;
    let (um, cm, fc) = (
        single_cfg.upper_modes as usize,
        single_cfg.core_modes as usize,
        single_cfg.fdn_channels as usize,
    );
    let tbl_has_port3 = tables.has_port3(um);
    if tbl_has_port3 && !engine_has_port3 {
        return Err("cannot load 3-port tables into a 2-port ModalBodyGpuEngine".into());
    }
    let up_planes = upper_plane_count(engine_has_port3);
    let up_len = up_planes * um;
    if um > 0 {
        let copy_len = if tbl_has_port3 { 8 * um } else { 7 * um };
        dst_params[..copy_len].copy_from_slice(&tables.upper_params_soa[..copy_len]);
        if engine_has_port3 && !tbl_has_port3 {
            dst_params[7 * um..8 * um].fill(0.0);
        }
    }
    let fp_len = 5 * fc + 3;
    let fp_off = up_len;
    dst_params[fp_off..fp_off + 5 * fc + 2].copy_from_slice(&tables.fdn_params_soa[..5 * fc + 2]);
    let lp_alpha = tables.fdn_lp_alpha(fc);
    dst_params[fp_off + 5 * fc + 2] = lp_alpha;
    *dst_lp_alpha = lp_alpha;

    if cm > 0 {
        let cr_off = fp_off + fp_len;
        dst_params[cr_off..cr_off + 4 * cm].copy_from_slice(&tables.core_rad_soa);
    }
    if fc > 0 {
        dst_fdn_lens.copy_from_slice(&tables.fdn_lens);
    }
    Ok(())
}
