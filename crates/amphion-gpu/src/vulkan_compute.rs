//! Direct Vulkan compute execution for the shared body accelerator ABI.

use crate::VulkanAdapterInfo;
use amphion_core::{GpuReadbackFrame, GpuUploadFrame};
use std::borrow::Cow;
use std::ptr;
use std::time::Instant;
use wgpu_hal::{Adapter as _, CommandEncoder as _, Device as _, Instance as _, Queue as _};
use wgpu_types::{
    BindGroupLayoutEntry, BindingType, BufferBindingType, BufferSize, BufferUses, Features, Limits,
    MemoryHints, ShaderStages,
};

const UPLOAD_SIZE: u64 = std::mem::size_of::<GpuUploadFrame>() as u64;
// Private WGSL storage holds 256 vec4 modal states. Public frame sizes stay fixed.
const STATE_SIZE: u64 = 256 * 16;
const READBACK_SIZE: u64 = std::mem::size_of::<GpuReadbackFrame>() as u64;

enum BufferKind {
    UploadHost,
    UploadDevice,
    ModalState,
    OutputDevice,
    ReadbackHost,
}

struct BufferSet {
    upload_host: wgpu_hal::vulkan::Buffer,
    upload_device: wgpu_hal::vulkan::Buffer,
    modal_state: wgpu_hal::vulkan::Buffer,
    output_device: wgpu_hal::vulkan::Buffer,
    readback_host: wgpu_hal::vulkan::Buffer,
}

/// A synchronous Vulkan compute solver with fixed-size staging and device resources.
pub struct VulkanCompute {
    _instance: wgpu_hal::vulkan::Instance,
    device: wgpu_hal::vulkan::Device,
    queue: wgpu_hal::vulkan::Queue,
    adapter_info: VulkanAdapterInfo,
    buffers: BufferSet,
    _bind_group_layout: Option<wgpu_hal::vulkan::BindGroupLayout>,
    _pipeline_layout: Option<wgpu_hal::vulkan::PipelineLayout>,
    bind_group: Option<wgpu_hal::vulkan::BindGroup>,
    pipeline: Option<wgpu_hal::vulkan::ComputePipeline>,
    fence: Option<wgpu_hal::vulkan::Fence>,
    fence_value: wgpu_hal::FenceValue,
    encoder: wgpu_hal::vulkan::CommandEncoder,
    reset_requested: bool,
}

impl VulkanCompute {
    /// Opens the best available Vulkan adapter and creates the compute resources.
    pub fn new() -> Result<Self, String> {
        let descriptor = wgpu_hal::InstanceDescriptor {
            name: "Amphion GPU",
            flags: wgpu_types::InstanceFlags::default(),
            memory_budget_thresholds: wgpu_types::MemoryBudgetThresholds::default(),
            backend_options: wgpu_types::BackendOptions::default(),
            telemetry: None,
            display: None,
        };
        let instance = unsafe { wgpu_hal::vulkan::Instance::init(&descriptor) }
            .map_err(|error| error.to_string())?;
        let mut adapters = unsafe { instance.enumerate_adapters(None) };
        adapters.sort_by_key(|exposed| adapter_rank(exposed.info.device_type));
        let exposed = adapters
            .pop()
            .ok_or_else(|| "no Vulkan adapter available".to_owned())?;
        let adapter_info = VulkanAdapterInfo {
            name: exposed.info.name.clone(),
            vendor: exposed.info.vendor,
            device: exposed.info.device,
        };
        let opened = unsafe {
            exposed.adapter.open(
                Features::empty(),
                &Limits::default(),
                &MemoryHints::default(),
            )
        }
        .map_err(|error| error.to_string())?;
        let device = opened.device;
        let queue = opened.queue;

        let shader_source = include_str!("shader.wgsl");
        let module = naga::front::wgsl::parse_str(shader_source)
            .map_err(|error| error.emit_to_string(shader_source))?;
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .map_err(|error| error.to_string())?;
        let shader = unsafe {
            device
                .create_shader_module(
                    &wgpu_hal::ShaderModuleDescriptor {
                        label: Some("amphion-body"),
                        runtime_checks: wgpu_types::ShaderRuntimeChecks::checked(),
                    },
                    wgpu_hal::ShaderInput::Naga(wgpu_hal::NagaShader {
                        module: Cow::Owned(module),
                        info,
                        debug_source: None,
                    }),
                )
                .map_err(|error| error.to_string())?
        };

        let layout_entries = [
            storage_entry(
                0,
                BufferBindingType::Storage { read_only: true },
                UPLOAD_SIZE,
            ),
            storage_entry(
                1,
                BufferBindingType::Storage { read_only: false },
                STATE_SIZE,
            ),
            storage_entry(
                2,
                BufferBindingType::Storage { read_only: false },
                READBACK_SIZE,
            ),
        ];
        let bind_group_layout = unsafe {
            device
                .create_bind_group_layout(&wgpu_hal::BindGroupLayoutDescriptor {
                    label: Some("amphion-body-layout"),
                    flags: wgpu_hal::BindGroupLayoutFlags::empty(),
                    entries: &layout_entries,
                })
                .map_err(|error| error.to_string())?
        };
        let pipeline_layout = unsafe {
            device
                .create_pipeline_layout(&wgpu_hal::PipelineLayoutDescriptor {
                    label: Some("amphion-body-pipeline-layout"),
                    flags: wgpu_hal::PipelineLayoutFlags::empty(),
                    bind_group_layouts: &[Some(&bind_group_layout)],
                    immediate_size: 0,
                })
                .map_err(|error| error.to_string())?
        };
        let constants = naga::back::PipelineConstants::default();
        let pipeline = unsafe {
            device
                .create_compute_pipeline(&wgpu_hal::ComputePipelineDescriptor {
                    label: Some("amphion-body-pipeline"),
                    layout: &pipeline_layout,
                    stage: wgpu_hal::ProgrammableStage {
                        module: &shader,
                        entry_point: "main",
                        constants: &constants,
                        zero_initialize_workgroup_memory: true,
                    },
                    cache: None,
                })
                .map_err(|error| error.to_string())?
        };
        unsafe {
            device.destroy_shader_module(shader);
        }

        let buffers = create_buffers(&device).map_err(|error| error.to_string())?;
        let bind_group = create_bind_group(&device, &bind_group_layout, &buffers)
            .map_err(|error| error.to_string())?;
        let fence = unsafe { device.create_fence() }.map_err(|error| error.to_string())?;
        let encoder = unsafe {
            device
                .create_command_encoder(&wgpu_hal::CommandEncoderDescriptor {
                    label: Some("amphion-body-encoder"),
                    queue: &queue,
                })
                .map_err(|error| error.to_string())?
        };

        let mut solver = Self {
            _instance: instance,
            device,
            queue,
            adapter_info,
            buffers,
            _bind_group_layout: Some(bind_group_layout),
            _pipeline_layout: Some(pipeline_layout),
            bind_group: Some(bind_group),
            pipeline: Some(pipeline),
            fence: Some(fence),
            fence_value: 0,
            encoder,
            reset_requested: false,
        };
        solver.initialize_state()?;
        Ok(solver)
    }

    /// Returns metadata for the selected physical adapter.
    pub fn adapter_info(&self) -> &VulkanAdapterInfo {
        &self.adapter_info
    }

    /// Requests modal state reset without allocating or blocking.
    pub fn reset(&mut self) {
        self.reset_requested = true;
    }

    /// Executes one block synchronously and returns its GPU readback.
    pub fn process(&mut self, mut upload: GpuUploadFrame) -> Result<GpuReadbackFrame, String> {
        if self.reset_requested {
            upload.active_modes = 0;
            self.reset_requested = false;
        }
        let start = Instant::now();
        self.write_upload(&upload)?;
        let first_dispatch = self.fence_value == 1;

        unsafe {
            self.encoder
                .begin_encoding(Some("amphion-body-dispatch"))
                .map_err(|error| error.to_string())?;
            self.transition_buffer(
                BufferKind::UploadHost,
                if first_dispatch {
                    BufferUses::empty()
                } else {
                    BufferUses::MAP_WRITE
                },
                BufferUses::COPY_SRC,
            );
            self.transition_buffer(
                BufferKind::UploadDevice,
                if first_dispatch {
                    BufferUses::empty()
                } else {
                    BufferUses::STORAGE_READ_ONLY
                },
                BufferUses::COPY_DST,
            );
            self.encoder.copy_buffer_to_buffer(
                &self.buffers.upload_host,
                &self.buffers.upload_device,
                std::iter::once(wgpu_hal::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: BufferSize::new(UPLOAD_SIZE).unwrap(),
                }),
            );
            self.transition_buffer(
                BufferKind::UploadHost,
                BufferUses::COPY_SRC,
                BufferUses::MAP_WRITE,
            );
            self.transition_buffer(
                BufferKind::UploadDevice,
                BufferUses::COPY_DST,
                BufferUses::STORAGE_READ_ONLY,
            );
            self.transition_buffer(
                BufferKind::OutputDevice,
                if first_dispatch {
                    BufferUses::empty()
                } else {
                    BufferUses::COPY_SRC
                },
                BufferUses::STORAGE_READ_WRITE,
            );
            self.encoder
                .begin_compute_pass(&wgpu_hal::ComputePassDescriptor {
                    label: Some("amphion-body-compute"),
                    timestamp_writes: None,
                });
            self.encoder
                .set_compute_pipeline(self.pipeline.as_ref().unwrap());
            self.encoder.set_bind_group(
                self._pipeline_layout.as_ref().unwrap(),
                0,
                self.bind_group.as_ref().unwrap(),
                &[],
            );
            self.encoder.dispatch_workgroups([1, 1, 1]);
            self.encoder.end_compute_pass();
            self.transition_buffer(
                BufferKind::OutputDevice,
                BufferUses::STORAGE_READ_WRITE,
                BufferUses::COPY_SRC,
            );
            self.transition_buffer(
                BufferKind::ReadbackHost,
                if first_dispatch {
                    BufferUses::empty()
                } else {
                    BufferUses::MAP_READ
                },
                BufferUses::COPY_DST,
            );
            self.encoder.copy_buffer_to_buffer(
                &self.buffers.output_device,
                &self.buffers.readback_host,
                std::iter::once(wgpu_hal::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: BufferSize::new(READBACK_SIZE).unwrap(),
                }),
            );
            self.transition_buffer(
                BufferKind::ReadbackHost,
                BufferUses::COPY_DST,
                BufferUses::MAP_READ,
            );
            let command_buffer = self
                .encoder
                .end_encoding()
                .map_err(|error| error.to_string())?;
            self.fence_value += 1;
            self.queue
                .submit(
                    &[&command_buffer],
                    &[],
                    (self.fence.as_ref().unwrap(), self.fence_value),
                )
                .map_err(|error| error.to_string())?;
            self.device
                .wait(self.fence.as_ref().unwrap(), self.fence_value, None)
                .map_err(|error| error.to_string())?;
            self.encoder.reset_all(std::iter::once(command_buffer));
        }

        let duration_ns = start.elapsed().as_nanos().min(u32::MAX as u128) as u32;
        let mut result = self.read_readback()?;
        result.shader_duration_ns = duration_ns;
        result.wakeup_duration_ns = duration_ns;
        Ok(result)
    }

    fn initialize_state(&mut self) -> Result<(), String> {
        unsafe {
            self.encoder
                .begin_encoding(Some("amphion-body-init"))
                .map_err(|error| error.to_string())?;
            self.transition_buffer(
                BufferKind::ModalState,
                BufferUses::empty(),
                BufferUses::COPY_DST,
            );
            self.encoder
                .clear_buffer(&self.buffers.modal_state, 0..STATE_SIZE);
            self.transition_buffer(
                BufferKind::ModalState,
                BufferUses::COPY_DST,
                BufferUses::STORAGE_READ_WRITE,
            );
            let command_buffer = self
                .encoder
                .end_encoding()
                .map_err(|error| error.to_string())?;
            self.fence_value += 1;
            self.queue
                .submit(
                    &[&command_buffer],
                    &[],
                    (self.fence.as_ref().unwrap(), self.fence_value),
                )
                .map_err(|error| error.to_string())?;
            self.device
                .wait(self.fence.as_ref().unwrap(), self.fence_value, None)
                .map_err(|error| error.to_string())?;
            self.encoder.reset_all(std::iter::once(command_buffer));
        }
        Ok(())
    }

    fn write_upload(&self, frame: &GpuUploadFrame) -> Result<(), String> {
        unsafe {
            let mapping = self
                .device
                .map_buffer(&self.buffers.upload_host, 0..UPLOAD_SIZE)
                .map_err(|error| error.to_string())?;
            ptr::copy_nonoverlapping(
                frame as *const GpuUploadFrame as *const u8,
                mapping.ptr.as_ptr(),
                UPLOAD_SIZE as usize,
            );
            if !mapping.is_coherent {
                self.device.flush_mapped_ranges(
                    &self.buffers.upload_host,
                    std::iter::once(0..UPLOAD_SIZE),
                );
            }
            self.device.unmap_buffer(&self.buffers.upload_host);
        }
        Ok(())
    }

    fn read_readback(&self) -> Result<GpuReadbackFrame, String> {
        unsafe {
            let mapping = self
                .device
                .map_buffer(&self.buffers.readback_host, 0..READBACK_SIZE)
                .map_err(|error| error.to_string())?;
            if !mapping.is_coherent {
                self.device.invalidate_mapped_ranges(
                    &self.buffers.readback_host,
                    std::iter::once(0..READBACK_SIZE),
                );
            }
            let mut frame = GpuReadbackFrame::default();
            ptr::copy_nonoverlapping(
                mapping.ptr.as_ptr(),
                &mut frame as *mut GpuReadbackFrame as *mut u8,
                READBACK_SIZE as usize,
            );
            self.device.unmap_buffer(&self.buffers.readback_host);
            Ok(frame)
        }
    }

    fn transition_buffer(&mut self, kind: BufferKind, from: BufferUses, to: BufferUses) {
        let buffer = match kind {
            BufferKind::UploadHost => &self.buffers.upload_host,
            BufferKind::UploadDevice => &self.buffers.upload_device,
            BufferKind::ModalState => &self.buffers.modal_state,
            BufferKind::OutputDevice => &self.buffers.output_device,
            BufferKind::ReadbackHost => &self.buffers.readback_host,
        };
        unsafe {
            self.encoder
                .transition_buffers(std::iter::once(wgpu_hal::BufferBarrier {
                    buffer,
                    usage: wgpu_hal::StateTransition { from, to },
                }));
        }
    }
}

impl Drop for VulkanCompute {
    fn drop(&mut self) {
        unsafe {
            let _ = self.queue.wait_for_idle();
            if let Some(fence) = self.fence.take() {
                self.device.destroy_fence(fence);
            }
            if let Some(pipeline) = self.pipeline.take() {
                self.device.destroy_compute_pipeline(pipeline);
            }
            if let Some(bind_group) = self.bind_group.take() {
                self.device.destroy_bind_group(bind_group);
            }
            if let Some(pipeline_layout) = self._pipeline_layout.take() {
                self.device.destroy_pipeline_layout(pipeline_layout);
            }
            if let Some(bind_group_layout) = self._bind_group_layout.take() {
                self.device.destroy_bind_group_layout(bind_group_layout);
            }
        }
    }
}

fn adapter_rank(device_type: wgpu_types::DeviceType) -> u8 {
    match device_type {
        wgpu_types::DeviceType::DiscreteGpu => 4,
        wgpu_types::DeviceType::IntegratedGpu => 3,
        wgpu_types::DeviceType::VirtualGpu => 2,
        wgpu_types::DeviceType::Other => 1,
        wgpu_types::DeviceType::Cpu => 0,
    }
}

fn storage_entry(binding: u32, buffer_type: BufferBindingType, size: u64) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility: ShaderStages::COMPUTE,
        ty: BindingType::Buffer {
            ty: buffer_type,
            has_dynamic_offset: false,
            min_binding_size: BufferSize::new(size),
        },
        count: None,
    }
}

fn create_buffers(device: &wgpu_hal::vulkan::Device) -> Result<BufferSet, wgpu_hal::DeviceError> {
    let create = |label, size, usage, memory_flags| unsafe {
        device.create_buffer(&wgpu_hal::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            memory_flags,
        })
    };
    let (upload_host, _) = create(
        "amphion-upload-host",
        UPLOAD_SIZE,
        BufferUses::MAP_WRITE | BufferUses::COPY_SRC,
        wgpu_hal::MemoryFlags::PREFER_COHERENT,
    )?;
    let (upload_device, _) = create(
        "amphion-upload-device",
        UPLOAD_SIZE,
        BufferUses::STORAGE_READ_ONLY | BufferUses::COPY_DST,
        wgpu_hal::MemoryFlags::empty(),
    )?;
    let (modal_state, _) = create(
        "amphion-modal-state",
        STATE_SIZE,
        BufferUses::STORAGE_READ_WRITE | BufferUses::COPY_DST,
        wgpu_hal::MemoryFlags::empty(),
    )?;
    let (output_device, _) = create(
        "amphion-output-device",
        READBACK_SIZE,
        BufferUses::STORAGE_READ_WRITE | BufferUses::COPY_SRC,
        wgpu_hal::MemoryFlags::empty(),
    )?;
    let (readback_host, _) = create(
        "amphion-readback-host",
        READBACK_SIZE,
        BufferUses::MAP_READ | BufferUses::COPY_DST,
        wgpu_hal::MemoryFlags::PREFER_COHERENT,
    )?;
    Ok(BufferSet {
        upload_host,
        upload_device,
        modal_state,
        output_device,
        readback_host,
    })
}

fn create_bind_group(
    device: &wgpu_hal::vulkan::Device,
    layout: &wgpu_hal::vulkan::BindGroupLayout,
    buffers: &BufferSet,
) -> Result<wgpu_hal::vulkan::BindGroup, wgpu_hal::DeviceError> {
    let bindings = [
        wgpu_hal::BufferBinding::new_unchecked(
            &buffers.upload_device,
            0,
            BufferSize::new(UPLOAD_SIZE).unwrap(),
        ),
        wgpu_hal::BufferBinding::new_unchecked(
            &buffers.modal_state,
            0,
            BufferSize::new(STATE_SIZE).unwrap(),
        ),
        wgpu_hal::BufferBinding::new_unchecked(
            &buffers.output_device,
            0,
            BufferSize::new(READBACK_SIZE).unwrap(),
        ),
    ];
    unsafe {
        device.create_bind_group(&wgpu_hal::BindGroupDescriptor {
            label: Some("amphion-body-bind-group"),
            layout,
            buffers: &bindings,
            samplers: &[],
            textures: &[],
            entries: &[
                wgpu_hal::BindGroupEntry {
                    binding: 0,
                    resource_index: 0,
                    count: 1,
                },
                wgpu_hal::BindGroupEntry {
                    binding: 1,
                    resource_index: 1,
                    count: 1,
                },
                wgpu_hal::BindGroupEntry {
                    binding: 2,
                    resource_index: 2,
                    count: 1,
                },
            ],
            acceleration_structures: &[],
            external_textures: &[],
        })
    }
}
