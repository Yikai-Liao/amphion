//! Unified pure-Rust `CubeCL 0.11.4` GPU compute runtime for Amphion.
//!
//! # Native Backend Priority & Mixed Precision
//! First-class native backends take strict priority over WebGPU WGSL fallback:
//! 1. **Native CUDA** (`feature = "cuda"`, PTX via LLVM or NVRTC, native `f32` + `f64`)
//! 2. **Native Vulkan SPIR-V** (`feature = "vulkan"`, direct `wgpu-spirv` bypassing WGSL, native `f32` + `f64`)
//! 3. **Native Metal MSL** (`feature = "metal"`, direct `wgpu-msl` on macOS, `f32`)
//! 4. **WebGPU WGSL Fallback** (`feature = "webgpu"`, fallback only, `f32`)
//!
//! All compute kernels are generic over `<F: Float>` and `#![forbid(unsafe_code)]`,
//! defaulting to cancellation-free `f32` for maximum real-time occupancy while exposing
//! native hardware `f64` on CUDA and Vulkan SPIR-V for `< 1e-11` Hamiltonian verification.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod airy_fvk;
pub mod cpu_reference;
mod legacy_bridge;
pub mod modal_body;
#[cfg(not(target_arch = "wasm32"))]
pub mod scheduler;
pub mod staging;

pub use airy_fvk::{
    AIRY_RSAV_FRAME_STRIDE, AIRY_WORKGROUP_THREADS, AiryFvkGpuEngine, AiryShellConfig,
    AiryShellDiagnostics, AiryShellTables, CompiledAiryTables, MAX_AIRY_MODES,
    amphion_airy_fvk_shell_kernel,
};
pub use amphion_core::{GpuReadbackFrame, GpuUploadFrame};
pub use cpu_reference::{AiryFvkCpuRef, ModalBodyCpuRef};
pub use legacy_bridge::{GpuBodyCoProcessor, GpuDirectBodySolver};
pub use modal_body::{
    ACTIVE_INST_INDEX_MASK, ACTIVE_INST_RESET_FLAG, FdnMixerKind, MODAL_WORKGROUP_THREADS,
    ModalBodyConfig, ModalBodyGpuEngine, ModalBodyTables, amphion_modal_body_fdn_kernel,
    apply_unitary_mixer_f64, reduce_workgroups_stereo_kernel, reset_modal_body_state_kernel,
};
#[cfg(not(target_arch = "wasm32"))]
pub use scheduler::{
    AiryBucketKey, BucketKind, GpuSlotHandle, ModalBucketKey, SchedulerConfig, SchedulerStats,
    SharedGpuScheduler, SlotExchangeStats,
};
pub use staging::{GpuStagingRing, STAGING_RING_SLOTS, StagingRingConfig, StagingSlot};

use cubecl::device::{Device, WgpuDevice, WgpuDeviceKind};
use cubecl::ir::{ElemType, FloatKind, features::TypeUsage};
use cubecl::prelude::*;

/// Native or fallback GPU backend family selected by [`GpuRuntime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuBackendKind {
    /// First-class native NVIDIA CUDA (LLVM NVPTX or NVRTC).
    Cuda,
    /// First-class direct Vulkan SPIR-V (bypasses WGSL).
    VulkanSpirv,
    /// First-class native Metal MSL on macOS.
    MetalMsl,
    /// WebGPU WGSL fallback (used only when native backends are unavailable or explicitly requested).
    WebGpuWgsl,
}

/// Floating-point precision executed by CubeCL compute kernels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuPrecision {
    /// Real-time default: cancellation-free `f32` (maximum throughput & occupancy on consumer GPUs).
    #[default]
    F32,
    /// Native hardware `f64` (supported on CUDA and Vulkan SPIR-V adapters with FP64 ALU).
    F64,
}

/// Adapter selection preference for initializing [`GpuRuntime`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GpuDevicePreference {
    /// Automatic native-first priority: CUDA -> Vulkan SPIR-V -> Metal MSL -> WebGPU WGSL fallback.
    #[default]
    AutoHardware,
    /// Explicit native CUDA device index.
    Cuda(usize),
    /// Explicit direct Vulkan SPIR-V discrete GPU index.
    VulkanSpirv(usize),
    /// Explicit native Metal MSL device.
    MetalMsl,
    /// Explicit WebGPU WGSL fallback (discrete GPU preferred).
    WebGpuFallback,
    /// Specific discrete GPU index on best available native graphics API.
    Discrete(usize),
    /// Specific integrated GPU index.
    Integrated(usize),
}

/// Hardware, backend, and precision capability metadata for an initialized CubeCL adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuAdapterInfo {
    /// Hardware adapter name (e.g. `"NVIDIA GeForce RTX 2080 Ti"`).
    pub name: String,
    /// CubeCL runtime backend label (e.g. `"cuda<nvptx>"`, `"wgpu<spirv>"`, `"wgpu<wgsl>"`).
    pub backend: String,
    /// Classified backend tier.
    pub backend_kind: GpuBackendKind,
    /// Compilation cache target fingerprint.
    pub fingerprint: String,
    /// Whether the selected adapter corresponds to a physical GPU card.
    pub is_physical_gpu: bool,
    /// Whether the adapter supports native hardware `f64` arithmetic & storage buffers.
    pub supports_f64: bool,
}

/// Shared handle to an initialized CubeCL `0.11.4` compute client and adapter metadata.
#[derive(Clone)]
pub struct GpuRuntime {
    device: Device,
    client: Client,
    info: GpuAdapterInfo,
}

impl GpuRuntime {
    /// Selects the highest-priority physical GPU backend automatically
    /// (CUDA -> Vulkan SPIR-V -> Metal MSL -> WebGPU WGSL fallback).
    pub fn auto_hardware() -> Result<Self, String> {
        Self::new(GpuDevicePreference::AutoHardware)
    }

    /// Initializes a CubeCL runtime matching `preference`.
    pub fn new(preference: GpuDevicePreference) -> Result<Self, String> {
        let (device, client, kind) = init_backend(preference)?;
        let props = client.properties();
        let f64_usage = props.features.type_usage(ElemType::Float(FloatKind::F64));
        let supports_f64 = f64_usage.contains(TypeUsage::Arithmetic)
            && f64_usage.contains(TypeUsage::Buffer)
            && kind != GpuBackendKind::WebGpuWgsl;
        let backend = if kind == GpuBackendKind::WebGpuWgsl {
            "wgpu<wgsl>".to_string()
        } else {
            client.name().to_string()
        };
        let info = GpuAdapterInfo {
            name: props.identity.name.clone(),
            backend,
            backend_kind: kind,
            fingerprint: props.identity.fingerprint.clone(),
            is_physical_gpu: props.identity.physical.is_some(),
            supports_f64,
        };
        Ok(Self {
            device,
            client,
            info,
        })
    }

    /// Returns the selected CubeCL [`Device`].
    #[inline]
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the CubeCL compute [`Client`].
    #[inline]
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Returns adapter identification and capability metadata.
    #[inline]
    pub fn adapter_info(&self) -> &GpuAdapterInfo {
        &self.info
    }

    /// Returns true if native hardware `f64` kernels are supported on this adapter.
    #[inline]
    pub fn supports_f64(&self) -> bool {
        self.info.supports_f64
    }

    /// Validates that `precision` is supported on this adapter.
    pub fn validate_precision(&self, precision: GpuPrecision) -> Result<(), String> {
        if precision == GpuPrecision::F64 && !self.info.supports_f64 {
            return Err(format!(
                "adapter '{}' ({}) does not support native hardware f64",
                self.info.name, self.info.backend
            ));
        }
        Ok(())
    }
}

fn classify_wgpu_client(client: &Client) -> GpuBackendKind {
    let name = client.name();
    if name.contains("spirv") || name.contains("spv") {
        GpuBackendKind::VulkanSpirv
    } else if name.contains("msl") || name.contains("metal") {
        GpuBackendKind::MetalMsl
    } else {
        GpuBackendKind::WebGpuWgsl
    }
}

#[cfg(any(feature = "vulkan", feature = "metal", feature = "webgpu"))]
fn try_wgpu_device(device: Device) -> Option<(Device, Client, GpuBackendKind)> {
    let client = device.client();
    let kind = classify_wgpu_client(&client);
    Some((device, client, kind))
}

#[cfg(any(feature = "vulkan", feature = "metal", feature = "webgpu"))]
fn try_wgsl_fallback_client() -> Result<(Device, Client, GpuBackendKind), String> {
    use cubecl::__private::Runtime as _;
    use cubecl::wgpu::{WgpuRuntime, WgslCompiler};
    for kind in [
        WgpuDeviceKind::DiscreteGpu(0),
        WgpuDeviceKind::IntegratedGpu(0),
        WgpuDeviceKind::VirtualGpu(0),
    ] {
        if let Ok(dev) = Device::wgpu(kind.clone()) {
            let wgpu_dev = WgpuDevice::new(kind);
            let client = WgpuRuntime::<WgslCompiler>::client(&wgpu_dev);
            return Ok((dev, client, GpuBackendKind::WebGpuWgsl));
        }
    }
    Err("no adapter: no physical GPU available for WebGPU WGSL fallback".into())
}

fn init_backend(pref: GpuDevicePreference) -> Result<(Device, Client, GpuBackendKind), String> {
    match pref {
        GpuDevicePreference::AutoHardware => {
            // 1. First-class native CUDA (NVIDIA)
            #[cfg(feature = "cuda")]
            if let Ok(dev) = Device::cuda(0) {
                let client = dev.client();
                return Ok((dev, client, GpuBackendKind::Cuda));
            }
            // 2. First-class native Vulkan SPIR-V (bypasses WGSL)
            #[cfg(feature = "vulkan")]
            for kind in [
                WgpuDeviceKind::DiscreteGpu(0),
                WgpuDeviceKind::IntegratedGpu(0),
                WgpuDeviceKind::VirtualGpu(0),
            ] {
                if let Ok(dev) = Device::vulkan(kind)
                    && let Some(found) = try_wgpu_device(dev)
                {
                    return Ok(found);
                }
            }
            // 3. First-class native Metal MSL (macOS)
            #[cfg(feature = "metal")]
            if let Ok(dev) = Device::metal_msl(WgpuDeviceKind::DefaultDevice)
                && let Some(found) = try_wgpu_device(dev)
            {
                return Ok(found);
            }
            // 4. WebGPU WGSL fallback ONLY
            #[cfg(any(feature = "webgpu", feature = "vulkan", feature = "metal"))]
            for kind in [
                WgpuDeviceKind::DiscreteGpu(0),
                WgpuDeviceKind::IntegratedGpu(0),
                WgpuDeviceKind::VirtualGpu(0),
            ] {
                if let Ok(dev) = Device::wgpu(kind)
                    && let Some(found) = try_wgpu_device(dev)
                {
                    return Ok(found);
                }
            }
            Err(
                "no adapter: no physical GPU found via CUDA, Vulkan SPIR-V, Metal, or WebGPU"
                    .into(),
            )
        }
        GpuDevicePreference::Cuda(idx) => {
            #[cfg(feature = "cuda")]
            {
                let dev = Device::cuda(idx).map_err(|e| format!("no adapter: {e}"))?;
                let client = dev.client();
                Ok((dev, client, GpuBackendKind::Cuda))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = idx;
                Err("no adapter: amphion-gpu built without `cuda` feature".into())
            }
        }
        GpuDevicePreference::VulkanSpirv(idx) => {
            #[cfg(feature = "vulkan")]
            {
                let dev = Device::vulkan(WgpuDeviceKind::DiscreteGpu(idx))
                    .map_err(|e| format!("no adapter: {e}"))?;
                let client = dev.client();
                let kind = classify_wgpu_client(&client);
                Ok((dev, client, kind))
            }
            #[cfg(not(feature = "vulkan"))]
            {
                let _ = idx;
                Err("no adapter: amphion-gpu built without `vulkan` feature".into())
            }
        }
        GpuDevicePreference::MetalMsl => {
            #[cfg(feature = "metal")]
            {
                let dev = Device::metal_msl(WgpuDeviceKind::DefaultDevice)
                    .map_err(|e| format!("no adapter: {e}"))?;
                let client = dev.client();
                let kind = classify_wgpu_client(&client);
                Ok((dev, client, kind))
            }
            #[cfg(not(feature = "metal"))]
            Err("no adapter: amphion-gpu built without `metal` feature".into())
        }
        GpuDevicePreference::WebGpuFallback => {
            #[cfg(any(feature = "webgpu", feature = "vulkan", feature = "metal"))]
            {
                try_wgsl_fallback_client()
            }
            #[cfg(not(any(feature = "webgpu", feature = "vulkan", feature = "metal")))]
            Err("no adapter: amphion-gpu built without `webgpu` feature".into())
        }
        GpuDevicePreference::Discrete(idx) => {
            #[cfg(feature = "vulkan")]
            if let Ok(dev) = Device::vulkan(WgpuDeviceKind::DiscreteGpu(idx))
                && let Some(found) = try_wgpu_device(dev)
            {
                return Ok(found);
            }
            #[cfg(any(feature = "webgpu", feature = "vulkan", feature = "metal"))]
            {
                let dev = Device::wgpu(WgpuDeviceKind::DiscreteGpu(idx))
                    .map_err(|e| format!("no adapter: {e}"))?;
                let client = dev.client();
                let kind = classify_wgpu_client(&client);
                Ok((dev, client, kind))
            }
            #[cfg(not(any(feature = "webgpu", feature = "vulkan", feature = "metal")))]
            {
                let _ = idx;
                Err("no adapter: no wgpu backend enabled".into())
            }
        }
        GpuDevicePreference::Integrated(idx) => {
            #[cfg(any(feature = "webgpu", feature = "vulkan", feature = "metal"))]
            {
                let dev = Device::wgpu(WgpuDeviceKind::IntegratedGpu(idx))
                    .map_err(|e| format!("no adapter: {e}"))?;
                let client = dev.client();
                let kind = classify_wgpu_client(&client);
                Ok((dev, client, kind))
            }
            #[cfg(not(any(feature = "webgpu", feature = "vulkan", feature = "metal")))]
            {
                let _ = idx;
                Err("no adapter: no wgpu backend enabled".into())
            }
        }
    }
}
