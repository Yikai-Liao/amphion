//! GLES compute LR-FvK-SAV with a SIMD reference and bounded real-time handoff.
#![forbid(unsafe_code)]
use amphion_core::{BodyBlockStats, BodyCoProcessor, PatchState};
pub use amphion_core::{GpuReadbackFrame, GpuUploadFrame};
use fearless_simd::{Level, dispatch, f32x4, prelude::*};
use fearless_simd_macros::simd;
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};
const N: usize = 256;
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Config {
    dt: f32,
    k: f32,
    frames: u32,
    unused: u32,
}
#[derive(Clone, Copy)]
struct State {
    words: [f32; 513],
}
impl Default for State {
    fn default() -> Self {
        let mut words = [0.0; 513];
        words[512] = 1.0;
        Self { words }
    }
}
fn configuration(rate: f64, frames: usize, patch: &PatchState) -> Result<Config, &'static str> {
    let dt = (1.0 / rate) as f32;
    if !rate.is_finite()
        || rate <= 0.0
        || !dt.is_finite()
        || dt <= 0.0
        || !(dt * 28000.0).powi(2).is_finite()
        || !(2.0 / dt).is_finite()
        || !(1..=N).contains(&frames)
    {
        return Err("unsupported rate or block capacity");
    }
    Ok(Config {
        dt,
        k: (patch.params.sanitized().body_nonlinearity * 1e8) as f32,
        frames: frames as u32,
        unused: 0,
    })
}
fn sum(mut x: [f32; N]) -> f32 {
    for stride in [128, 64, 32, 16, 8, 4, 2, 1] {
        for i in 0..stride {
            x[i] += x[i + stride];
        }
    }
    x[0]
}
// Fixed-rank membrane stretching, implicit midpoint linear stiffness and
// Sherman-Morrison SAV coupling. The one-sided Risse servo is passive.
#[simd]
fn reference<S: Simd>(
    simd: S,
    state: &mut State,
    cfg: Config,
    input: &[f32],
    audio: &mut [f32; 513],
) {
    let dt = cfg.dt;
    let mut a = [0.0; N];
    let mut w = a;
    let mut inv = a;
    for i in 0..N {
        a[i] = 1.0 + (i % 7) as f32 / 7.0;
        w[i] = std::f32::consts::TAU * (55.0 + 17.0 * i as f32);
        inv[i] = 1.0 / (1.0 + dt * 3.0 + dt * dt * w[i] * w[i] * 0.25);
    }
    for (frame, force) in input.iter().enumerate() {
        let stretch = sum(std::array::from_fn(|i| a[i] * state.words[i].powi(2)));
        let mut terms = [0.0; N];
        let target = (1.0 + 0.5 * cfg.k * stretch * stretch).sqrt();
        let r = state.words[512].min(target);
        let mut g = [0.0; N];
        let mut base = g;
        let mut factor = g;
        let mut dot = g;
        for i in 0..N {
            g[i] = cfg.k * stretch * a[i] * state.words[i] / target;
            base[i] = (dt * state.words[N + i]
                + dt * dt
                    * 0.5
                    * (*force / (i as f32 + 1.0).sqrt() - w[i] * w[i] * state.words[i] - g[i] * r))
                * inv[i];
            factor[i] = dt * dt * 0.25 * g[i] * inv[i];
            terms[i] = g[i] * base[i];
            dot[i] = g[i] * factor[i];
        }
        let correction = sum(terms) / (1.0 + sum(dot));
        for i in (0..N).step_by(4) {
            let dq = f32x4::from_slice(simd, &base[i..i + 4])
                - f32x4::from_slice(simd, &factor[i..i + 4]) * correction;
            let q = f32x4::from_slice(simd, &state.words[i..i + 4]) + dq;
            let p = dq * (2.0 / dt) - f32x4::from_slice(simd, &state.words[N + i..N + i + 4]);
            dq.store_slice(&mut terms[i..i + 4]);
            q.store_slice(&mut state.words[i..i + 4]);
            p.store_slice(&mut state.words[N + i..N + i + 4]);
        }
        state.words[512] = r + sum(std::array::from_fn(|i| terms[i] * g[i]));
        audio[2 * frame] = *force * 0.36 + sum(std::array::from_fn(|i| state.words[N + i] * 0.125));
        audio[2 * frame + 1] = *force * 0.34
            + sum(std::array::from_fn(|i| {
                state.words[N + i] * if i % 2 == 0 { 0.125 } else { -0.125 }
            }));
    }
    audio[512] = sum(std::array::from_fn(|i| {
        0.5 * (state.words[N + i].powi(2) + (w[i] * state.words[i]).powi(2))
    })) + 0.5 * (state.words[512].powi(2) - 1.0);
}
/// Synchronous offline runner. Device resources are allocated at construction.
/// Preparation preserves state. Rendering blocks until the readback completes.
pub struct GpuDirectBodySolver {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind: wgpu::BindGroup,
    config: wgpu::Buffer,
    drive: wgpu::Buffer,
    state: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    info: wgpu::AdapterInfo,
    cfg: Config,
    capacity: usize,
    reset: bool,
}
impl GpuDirectBodySolver {
    pub fn new() -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::GL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .map_err(|e| format!("no adapter: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .map_err(|e| e.to_string())?;
        let buffer = |size, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as U;
        let config = buffer(16, U::UNIFORM | U::COPY_DST);
        let drive = buffer(1024, U::STORAGE | U::COPY_DST);
        let state = buffer(2052, U::STORAGE | U::COPY_DST);
        let output = buffer(2052, U::STORAGE | U::COPY_SRC);
        let readback = buffer(2052, U::MAP_READ | U::COPY_DST);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("LR-FvK-SAV"),
            source: wgpu::ShaderSource::Wgsl(include_str!("fvk_sav.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let entries: Vec<_> = [&config, &drive, &state, &output]
            .iter()
            .enumerate()
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            bind,
            config,
            drive,
            state,
            output,
            readback,
            info,
            cfg: Config {
                dt: 1.0 / 48000.0,
                k: 1e8,
                frames: N as u32,
                unused: 0,
            },
            capacity: N,
            reset: true,
        })
    }
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }
    fn upload(&self, state: State) {
        self.queue
            .write_buffer(&self.state, 0, bytemuck::cast_slice(&state.words));
    }
    fn render(&mut self, input: &[f32]) -> Result<[f32; 513], String> {
        if self.reset {
            self.upload(State::default());
            self.reset = false;
        }
        let mut drive = [0.0; N];
        for (to, from) in drive.iter_mut().zip(input) {
            *to = if from.is_finite() { *from } else { 0.0 };
        }
        self.cfg.frames = input.len() as u32;
        self.queue
            .write_buffer(&self.config, 0, bytemuck::bytes_of(&self.cfg));
        self.queue
            .write_buffer(&self.drive, 0, bytemuck::cast_slice(&drive));
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, 2052);
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        self.device
            .poll(wgpu::PollType::Wait)
            .map_err(|e| e.to_string())?;
        rx.recv()
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let mut result = [0.0f32; 513];
        {
            let mapped = self.readback.slice(..).get_mapped_range();
            result.copy_from_slice(bytemuck::cast_slice(&mapped));
        }
        self.readback.unmap();
        if result.iter().all(|v| v.is_finite()) {
            Ok(result)
        } else {
            Err("nonfinite GPU result".into())
        }
    }
}
fn output(
    audio: &[f32; 513],
    left: &mut [f32],
    right: &mut [f32],
    used_gpu: bool,
    deadline_missed: bool,
) -> BodyBlockStats {
    for (i, (l, r)) in left.iter_mut().zip(right).enumerate() {
        *l = audio[2 * i];
        *r = audio[2 * i + 1];
    }
    BodyBlockStats {
        hamiltonian_energy_j: audio[512] as f64,
        used_gpu,
        deadline_missed,
        ..Default::default()
    }
}
impl BodyCoProcessor for GpuDirectBodySolver {
    fn prepare(
        &mut self,
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.cfg = configuration(rate, frames, patch)?;
        self.capacity = frames;
        Ok(())
    }
    fn reset(&mut self) {
        self.reset = true;
    }
    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(input.len() <= self.capacity);
        assert_eq!(input.len(), left.len());
        assert_eq!(input.len(), right.len());
        match self.render(input) {
            Ok(audio) => output(&audio, left, right, true, false),
            Err(_) => output(&[0.0; 513], left, right, false, true),
        }
    }
}
#[derive(Clone, Copy)]
struct Job {
    epoch: u64,
    state: State,
    cfg: Config,
    drive: [f32; N],
}
struct Completion {
    epoch: u64,
    audio: [f32; 513],
    nanos: u64,
}
/// Allocation-free audio seam. A continuously advanced SIMD state is authoritative.
/// Only a completion matching the current epoch can replace CPU audio. Every job
/// carries that epoch's starting state, making late completion and reset harmless.
/// GPU admission compares measured worker cost against measured CPU work.
pub struct GpuBodyCoProcessor {
    state: State,
    cfg: Config,
    capacity: usize,
    epoch: u64,
    level: Level,
    send: rtrb::Producer<Job>,
    recv: rtrb::Consumer<Completion>,
    stop: Arc<(AtomicBool, AtomicU64)>,
    gpu_nanos: u64,
    cpu_nanos: u64,
    worker: Option<std::thread::JoinHandle<()>>,
}
impl Default for GpuBodyCoProcessor {
    fn default() -> Self {
        Self::new()
    }
}
impl GpuBodyCoProcessor {
    pub fn new() -> Self {
        let (send, mut jobs) = rtrb::RingBuffer::<Job>::new(1);
        let (mut results, recv) = rtrb::RingBuffer::new(1);
        let stop = Arc::new((AtomicBool::new(false), AtomicU64::new(0)));
        let shutdown = stop.clone();
        let worker = std::thread::spawn(move || {
            let Ok(mut gpu) = GpuDirectBodySolver::new() else {
                return;
            };
            let mut previous = None;
            while !shutdown.0.load(Ordering::Relaxed) {
                if let Ok(job) = jobs.pop() {
                    let start = Instant::now();
                    gpu.cfg = job.cfg;
                    if previous != Some(shutdown.1.load(Ordering::Acquire))
                        || previous != Some(job.epoch.wrapping_sub(1))
                    {
                        gpu.upload(job.state);
                    }
                    gpu.reset = false;
                    previous = Some(job.epoch);
                    if let Ok(audio) = gpu.render(&job.drive[..job.cfg.frames as usize]) {
                        let _ = results.push(Completion {
                            epoch: job.epoch,
                            audio,
                            nanos: start.elapsed().as_nanos() as u64,
                        });
                    }
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
        });
        Self {
            state: State::default(),
            cfg: Config {
                dt: 1.0 / 48000.0,
                k: 1e8,
                frames: N as u32,
                unused: 0,
            },
            capacity: N,
            epoch: 0,
            level: Level::new(),
            send,
            recv,
            stop,
            gpu_nanos: 0,
            cpu_nanos: 0,
            worker: Some(worker),
        }
    }
}
impl Drop for GpuBodyCoProcessor {
    fn drop(&mut self) {
        self.stop.0.store(true, Ordering::Relaxed);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
impl BodyCoProcessor for GpuBodyCoProcessor {
    fn prepare(
        &mut self,
        rate: f64,
        frames: usize,
        patch: &PatchState,
    ) -> Result<(), &'static str> {
        self.cfg = configuration(rate, frames, patch)?;
        self.capacity = frames;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }
    fn reset(&mut self) {
        self.state = State::default();
        self.epoch = self.epoch.wrapping_add(1);
    }
    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(input.len() <= self.capacity);
        assert_eq!(input.len(), left.len());
        assert_eq!(input.len(), right.len());
        self.epoch = self.epoch.wrapping_add(1);
        let mut drive = [0.0; N];
        for (to, from) in drive.iter_mut().zip(input) {
            *to = if from.is_finite() { *from } else { 0.0 };
        }
        // Stale completions inform crossover timing but never replace current audio.
        while let Ok(done) = self.recv.pop() {
            self.gpu_nanos = done.nanos;
        }
        let admit =
            input.len() >= 128 && (self.epoch % 64 == 0 || self.gpu_nanos <= self.cpu_nanos);
        let mut cfg = self.cfg;
        cfg.frames = input.len() as u32;
        let submitted = admit
            && self
                .send
                .push(Job {
                    epoch: self.epoch,
                    state: self.state,
                    cfg,
                    drive,
                })
                .is_ok();
        let start = Instant::now();
        let mut audio = [0.0; 513];
        dispatch!(self.level, simd => reference(simd, &mut self.state, cfg, &drive[..input.len()], &mut audio));
        self.cpu_nanos = start.elapsed().as_nanos() as u64;
        if let Ok(done) = self.recv.pop() {
            self.gpu_nanos = done.nanos;
            if submitted && done.epoch == self.epoch {
                self.stop.1.store(self.epoch, Ordering::Release);
                return output(&done.audio, left, right, true, false);
            }
        }
        output(&audio, left, right, false, admit)
    }
}
#[cfg(test)]
mod driven_tests;
#[cfg(test)]
mod tests;
