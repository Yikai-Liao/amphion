//! Persistent GPU engine wrapper for [`crate::modal_body_kernel`].
//!
//! # Design & Information Hiding
//! - **Hides**: Persistent VRAM tensor allocations in `f32` or native `f64`, double-buffered
//!   [`GpuStagingRing`] (`<= 3 KiB` PCIe per 128-frame `f32` block in port-only mode),
//!   workgroup-to-stereo reduction dispatch, and Hamiltonian energy measurement.
//! - **Contract**: Zero per-block GPU or host heap allocations after [`ModalBodyGpuEngine::new`].
//! - **Failure**: Construction validates precision & tables before GPU allocation.

use crate::modal_body_kernel::{amphion_modal_body_fdn_kernel, reduce_workgroups_stereo_kernel};
use crate::modal_body_spec::{MODAL_WORKGROUP_THREADS, ModalBodyConfig, ModalBodyTables};
use crate::staging::{
    GpuStagingRing, StagingRingConfig, persistent_tensor_float, persistent_tensor_u32,
    read_tensor_as_f64_into, write_tensor_from_f32, write_tensor_u32_in_place,
};
use crate::{GpuPrecision, GpuRuntime};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Persistent GPU engine owning modal/FDN state and a double-buffered [`GpuStagingRing`].
pub struct ModalBodyGpuEngine {
    runtime: GpuRuntime,
    config: ModalBodyConfig,
    upper_q: TensorHandle,
    upper_p: TensorHandle,
    upper_params: TensorHandle,
    core_rad: TensorHandle,
    fdn_buf: TensorHandle,
    fdn_lens: TensorHandle,
    fdn_ptrs: TensorHandle,
    fdn_params: TensorHandle,
    fdn_lens_host: Vec<u32>,
    staging: GpuStagingRing,
    dispatches: AtomicU64,
}

impl ModalBodyGpuEngine {
    /// Initializes persistent GPU tables, zeroed states, and minimal-PCIe staging ring.
    pub fn new(
        runtime: GpuRuntime,
        config: ModalBodyConfig,
        tables: &ModalBodyTables,
    ) -> Result<Self, String> {
        tables.validate(&config).map_err(str::to_string)?;
        runtime.validate_precision(config.precision)?;
        let client = runtime.client();
        let p = config.precision;
        let (inst, um, fc, fs) = (
            config.instances as usize,
            config.upper_modes as usize,
            config.fdn_channels as usize,
            config.fdn_stride as usize,
        );
        let staging = GpuStagingRing::new(
            client,
            StagingRingConfig {
                max_frames: config.frames as usize,
                core_modes: config.core_modes as usize,
                wgs_per_instance: config.workgroups_per_instance() as usize,
                instances: inst,
                precision: p,
            },
        )?;
        Ok(Self {
            upper_q: persistent_tensor_float(client, &vec![0.0; (inst * um).max(1)], p),
            upper_p: persistent_tensor_float(client, &vec![0.0; (inst * um).max(1)], p),
            upper_params: persistent_tensor_float(client, &tables.upper_params_soa, p),
            core_rad: persistent_tensor_float(client, &tables.core_rad_soa, p),
            fdn_buf: persistent_tensor_float(client, &vec![0.0; (inst * fc * fs).max(1)], p),
            fdn_lens: persistent_tensor_u32(client, &tables.fdn_lens),
            fdn_ptrs: persistent_tensor_u32(client, &vec![0_u32; (inst * fc).max(1)]),
            fdn_params: persistent_tensor_float(client, &tables.fdn_params_soa, p),
            fdn_lens_host: tables.fdn_lens.clone(),
            staging,
            dispatches: AtomicU64::new(0),
            runtime,
            config,
        })
    }

    /// Returns the immutable engine configuration.
    #[inline]
    pub fn config(&self) -> ModalBodyConfig {
        self.config
    }

    /// Returns the underlying GPU runtime metadata.
    #[inline]
    pub fn runtime(&self) -> &GpuRuntime {
        &self.runtime
    }

    /// Returns total CubeCL kernel launches executed on this engine (Gate G9 telemetry).
    #[inline]
    pub fn gpu_dispatches(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    /// Returns exact PCIe upload + readback bytes per audio block.
    #[inline]
    pub fn pcie_bytes_per_block(&self) -> (usize, usize) {
        (
            self.staging.pcie_upload_bytes(),
            self.staging.pcie_readback_bytes(),
        )
    }

    /// Zeroes all persistent GPU modal and FDN state tensors in place.
    pub fn reset(&self) -> Result<(), String> {
        let client = self.runtime.client();
        let p = self.config.precision;
        let (inst, um, fc, fs) = (
            self.config.instances as usize,
            self.config.upper_modes as usize,
            self.config.fdn_channels as usize,
            self.config.fdn_stride as usize,
        );
        if um > 0 {
            let z = vec![0.0_f32; inst * um];
            write_tensor_from_f32(client, &self.upper_q, &z, p)?;
            write_tensor_from_f32(client, &self.upper_p, &z, p)?;
        }
        if fc > 0 {
            write_tensor_from_f32(client, &self.fdn_buf, &vec![0.0_f32; inst * fc * fs], p)?;
            write_tensor_u32_in_place(client, &self.fdn_ptrs, &vec![0_u32; inst * fc])?;
        }
        Ok(())
    }

    /// Seeds initial `(upper_q, upper_p, fdn_buf, fdn_ptrs)` in place.
    pub fn seed_state(
        &self,
        upper_q: &[f32],
        upper_p: &[f32],
        fdn_buf: &[f32],
        fdn_ptrs: &[u32],
    ) -> Result<(), String> {
        let client = self.runtime.client();
        let p = self.config.precision;
        if self.config.upper_modes > 0 {
            write_tensor_from_f32(client, &self.upper_q, upper_q, p)?;
            write_tensor_from_f32(client, &self.upper_p, upper_p, p)?;
        }
        if self.config.fdn_channels > 0 {
            write_tensor_from_f32(client, &self.fdn_buf, fdn_buf, p)?;
            write_tensor_u32_in_place(client, &self.fdn_ptrs, fdn_ptrs)?;
        }
        Ok(())
    }

    /// Launches one pre-uploaded slot (plus on-GPU stereo reduction if `wgs_per_inst > 1`).
    pub fn launch_slot(&self, slot_idx: usize) {
        let slot = self.staging.slot(slot_idx);
        let client = self.runtime.client();
        let cc = CubeCount::Static(self.config.total_workgroups(), 1, 1);
        let cd = CubeDim::new_1d(MODAL_WORKGROUP_THREADS);
        let wpi = self.config.workgroups_per_instance();
        match self.config.precision {
            GpuPrecision::F32 => {
                amphion_modal_body_fdn_kernel::launch::<f32>(
                    client,
                    cc,
                    cd,
                    self.upper_q.clone().into_arg(),
                    self.upper_p.clone().into_arg(),
                    self.upper_params.clone().into_arg(),
                    self.core_rad.clone().into_arg(),
                    self.fdn_buf.clone().into_arg(),
                    self.fdn_lens.clone().into_arg(),
                    self.fdn_ptrs.clone().into_arg(),
                    self.fdn_params.clone().into_arg(),
                    slot.core_q_dev.clone().into_arg(),
                    slot.core_v_dev.clone().into_arg(),
                    slot.drive_dev.clone().into_arg(),
                    slot.wg_audio_lr_dev.clone().into_arg(),
                    self.config.upper_modes,
                    self.config.core_modes,
                    self.config.fdn_channels,
                    self.config.fdn_stride,
                    self.config.mixer_kind as u32,
                    self.config.frames,
                    self.config.lossless,
                );
                if wpi > 1 && !self.config.lossless {
                    reduce_workgroups_stereo_kernel::launch::<f32>(
                        client,
                        CubeCount::Static(self.config.instances, 1, 1),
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
                    self.upper_q.clone().into_arg(),
                    self.upper_p.clone().into_arg(),
                    self.upper_params.clone().into_arg(),
                    self.core_rad.clone().into_arg(),
                    self.fdn_buf.clone().into_arg(),
                    self.fdn_lens.clone().into_arg(),
                    self.fdn_ptrs.clone().into_arg(),
                    self.fdn_params.clone().into_arg(),
                    slot.core_q_dev.clone().into_arg(),
                    slot.core_v_dev.clone().into_arg(),
                    slot.drive_dev.clone().into_arg(),
                    slot.wg_audio_lr_dev.clone().into_arg(),
                    self.config.upper_modes,
                    self.config.core_modes,
                    self.config.fdn_channels,
                    self.config.fdn_stride,
                    self.config.mixer_kind as u32,
                    self.config.frames,
                    self.config.lossless,
                );
                if wpi > 1 && !self.config.lossless {
                    reduce_workgroups_stereo_kernel::launch::<f64>(
                        client,
                        CubeCount::Static(self.config.instances, 1, 1),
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

    /// Uploads port drive into active slot, runs GPU + on-GPU stereo reduction, reads `1 KiB`.
    pub fn process_block(
        &mut self,
        core_q: &[f32],
        core_v: &[f32],
        drive: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) -> Result<u64, String> {
        let (frames, cm) = (self.config.frames as usize, self.config.core_modes as usize);
        if drive.len() < frames * 4 || out_l.len() < frames || out_r.len() < frames {
            return Err("modal body block buffers smaller than configured frames".into());
        }
        if cm > 0 {
            let need = frames * cm;
            if core_q.len() < need || core_v.len() < need {
                return Err("core_q/core_v slice smaller than frames * core_modes".into());
            }
            self.staging.host_core_q.copy_from_slice(&core_q[..need]);
            self.staging.host_core_v.copy_from_slice(&core_v[..need]);
        }
        self.staging
            .host_drive
            .copy_from_slice(&drive[..frames * 4]);
        let t0 = Instant::now();
        let slot_idx = self.staging.active_slot_index();
        self.staging.upload_slot(self.runtime.client(), slot_idx)?;
        self.launch_slot(slot_idx);
        self.staging
            .readback_reduced_slot(self.runtime.client(), slot_idx)?;
        self.staging.advance_slot();
        let dur_ns = t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        self.staging.copy_instance_stereo(0, frames, out_l, out_r);
        Ok(dur_ns)
    }

    /// Dispatches a pre-staged slot and reads the reduced stereo buffer (latency benchmark).
    pub fn benchmark_preloaded_step(&mut self) -> Result<u64, String> {
        let t0 = Instant::now();
        let slot_idx = self.staging.active_slot_index();
        self.launch_slot(slot_idx);
        self.staging
            .readback_reduced_slot(self.runtime.client(), slot_idx)?;
        self.staging.advance_slot();
        Ok(t0.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64)
    }

    /// Reads persistent GPU state and returns total stored Hamiltonian energy (J) for instance 0.
    pub fn measure_energy_j(&self) -> Result<f64, String> {
        let client = self.runtime.client();
        let p = self.config.precision;
        let (um, fc, fs) = (
            self.config.upper_modes as usize,
            self.config.fdn_channels as usize,
            self.config.fdn_stride as usize,
        );
        let mut energy = 0.0_f64;
        if um > 0 {
            let (mut q, mut pv) = (vec![0.0_f64; um], vec![0.0_f64; um]);
            read_tensor_as_f64_into(client, &self.upper_q, &mut q, p)?;
            read_tensor_as_f64_into(client, &self.upper_p, &mut pv, p)?;
            for (&qv, &pp) in q.iter().zip(&pv) {
                energy += 0.5 * (qv * qv + pp * pp);
            }
        }
        if fc > 0 {
            let mut fdn = vec![0.0_f64; fc * fs];
            read_tensor_as_f64_into(client, &self.fdn_buf, &mut fdn, p)?;
            for (c, &len) in self.fdn_lens_host.iter().enumerate() {
                for i in 0..(len as usize) {
                    energy += 0.5 * fdn[c * fs + i].powi(2);
                }
            }
        }
        Ok(energy)
    }
}
