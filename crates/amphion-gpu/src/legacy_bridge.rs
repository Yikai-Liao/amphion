//! Async lock-free backward-compatible [`GpuBodyCoProcessor`] bridge on CubeCL `0.11.4`.
//!
//! # Design & Information Hiding
//! - **Hides**: Dedicated GPU worker thread over [`GpuDirectBodySolver`], pre-allocated
//!   boxed `rtrb` free-list recycling (tiny stack frame even on 2 MiB debug stacks and
//!   zero audio-thread allocations!), and lazy CPU shadow fallback only on deadline miss.
//! - **Contract**: Implements [`amphion_core::BodyCoProcessor`] for `amphion-cli` and
//!   `amphion-vst3` compatibility until Wave-2C migrates them to [`crate::CubeClBodyCoProcessor`].

pub use crate::legacy_bridge_solver::GpuDirectBodySolver;
use crate::legacy_bridge_solver::{
    BridgeState, BridgeTables, mix_bridge_stereo, step_lazy_bridge_shadow,
};
use amphion_core::{
    BodyBlockStats, BodyCoProcessor, CoupledDiffGfdn, MAX_BLOCK_FRAMES, PatchState,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc::sync_channel,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

struct BridgeJob {
    epoch: u64,
    frames: usize,
    resync: bool,
    tables_changed: bool,
    state: BridgeState,
    tables: BridgeTables,
    input: [f32; MAX_BLOCK_FRAMES],
}

struct BridgeCompletion {
    epoch: u64,
    shader_ns: u64,
    energy: f64,
    modal_l: [f32; MAX_BLOCK_FRAMES],
    modal_r: [f32; MAX_BLOCK_FRAMES],
    end_state: BridgeState,
}

struct BridgeSync {
    stop: AtomicBool,
    alive: AtomicBool,
    active_epoch: AtomicU64,
}

/// Real-time allocation-free CubeCL body coprocessor implementing [`amphion_core::BodyCoProcessor`].
///
/// Runs a dedicated `rtrb` CubeCL worker thread with pre-allocated boxed jobs and invokes
/// the lazy CPU shadow fallback strictly on missed deadlines (zero redundant CPU compute).
pub struct GpuBodyCoProcessor {
    state: Box<BridgeState>,
    tables: Box<BridgeTables>,
    gfdn: Box<CoupledDiffGfdn>,
    capacity: usize,
    epoch: u64,
    resync_gpu: bool,
    tables_changed: bool,
    shadow_runs: u64,
    send: rtrb::Producer<Box<BridgeJob>>,
    free_job_rx: rtrb::Consumer<Box<BridgeJob>>,
    recv: rtrb::Consumer<Box<BridgeCompletion>>,
    free_done_tx: rtrb::Producer<Box<BridgeCompletion>>,
    sync: Arc<BridgeSync>,
    worker: Option<JoinHandle<()>>,
}

impl Default for GpuBodyCoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuBodyCoProcessor {
    /// Spawns the dedicated CubeCL `rtrb` worker thread with pre-allocated recycled buffers.
    pub fn new() -> Self {
        let cap = 3usize;
        let (send, mut jobs) = rtrb::RingBuffer::<Box<BridgeJob>>::new(cap);
        let (mut free_job_tx, free_job_rx) = rtrb::RingBuffer::<Box<BridgeJob>>::new(cap);
        let (mut results, recv) = rtrb::RingBuffer::<Box<BridgeCompletion>>::new(cap);
        let (mut free_done_tx, mut free_done_rx) =
            rtrb::RingBuffer::<Box<BridgeCompletion>>::new(cap);
        for _ in 0..cap {
            let _ = free_job_tx.push(Box::new(BridgeJob {
                epoch: 0,
                frames: 0,
                resync: false,
                tables_changed: false,
                state: BridgeState::default(),
                tables: BridgeTables::neutral(),
                input: [0.0; MAX_BLOCK_FRAMES],
            }));
            let _ = free_done_tx.push(Box::new(BridgeCompletion {
                epoch: 0,
                shader_ns: 0,
                energy: 0.0,
                modal_l: [0.0; MAX_BLOCK_FRAMES],
                modal_r: [0.0; MAX_BLOCK_FRAMES],
                end_state: BridgeState::default(),
            }));
        }
        let sync = Arc::new(BridgeSync {
            stop: AtomicBool::new(false),
            alive: AtomicBool::new(false),
            active_epoch: AtomicU64::new(0),
        });
        let worker_sync = sync.clone();
        let (ready_tx, ready_rx) = sync_channel(1);

        let worker = thread::spawn(move || {
            let Ok(mut gpu) = GpuDirectBodySolver::new() else {
                let _ = ready_tx.send(false);
                return;
            };
            worker_sync.alive.store(true, Ordering::Release);
            let _ = ready_tx.send(true);
            while !worker_sync.stop.load(Ordering::Acquire) {
                if let Ok(mut job) = jobs.pop() {
                    while let Ok(newer) = jobs.pop() {
                        let _ = free_job_tx.push(job);
                        job = newer;
                    }
                    if job.epoch >= worker_sync.active_epoch.load(Ordering::Acquire) {
                        if job.resync {
                            let _ = gpu.upload_state(&job.state);
                            gpu.reset_pending = false;
                        }
                        let tbl = job.tables_changed.then_some(&job.tables);
                        if let Ok((energy, shader_ns, end_state)) =
                            gpu.dispatch_stage1(&job.input[..job.frames], tbl)
                            && let Ok(mut done) = free_done_rx.pop()
                        {
                            for i in 0..job.frames {
                                done.modal_l[i] = gpu.host_out[i * 2];
                                done.modal_r[i] = gpu.host_out[i * 2 + 1];
                            }
                            done.epoch = job.epoch;
                            done.shader_ns = shader_ns;
                            done.energy = energy;
                            done.end_state = end_state;
                            let _ = results.push(done);
                        }
                    }
                    let _ = free_job_tx.push(job);
                } else {
                    thread::park_timeout(Duration::from_millis(2));
                }
            }
            worker_sync.alive.store(false, Ordering::Release);
        });
        let _ = ready_rx.recv_timeout(Duration::from_millis(1500));
        Self {
            state: Box::default(),
            tables: Box::new(BridgeTables::neutral()),
            gfdn: Box::default(),
            capacity: MAX_BLOCK_FRAMES,
            epoch: 0,
            resync_gpu: true,
            tables_changed: true,
            shadow_runs: 0,
            send,
            free_job_rx,
            recv,
            free_done_tx,
            sync,
            worker: Some(worker),
        }
    }

    /// Returns true if the background CubeCL worker initialized a hardware GPU.
    #[inline]
    pub fn worker_alive(&self) -> bool {
        self.sync.alive.load(Ordering::Acquire)
    }

    /// Returns the cumulative number of lazy CPU shadow fallbacks invoked on missed deadlines.
    #[inline]
    pub fn cpu_shadow_runs(&self) -> u64 {
        self.shadow_runs
    }
}

impl Drop for GpuBodyCoProcessor {
    fn drop(&mut self) {
        self.sync.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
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
        *self.tables = BridgeTables::build(rate, frames, patch)?;
        self.tables_changed = true;
        self.gfdn.prepare(rate, patch);
        self.capacity = frames;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    fn reset(&mut self) {
        *self.state = BridgeState::default();
        self.gfdn.reset();
        self.resync_gpu = true;
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn process_block(
        &mut self,
        input: &[f32],
        left: &mut [f32],
        right: &mut [f32],
    ) -> BodyBlockStats {
        assert!(
            input.len() <= self.capacity && input.len() == left.len() && input.len() == right.len()
        );
        if input.is_empty() {
            return BodyBlockStats::default();
        }
        self.epoch = self.epoch.wrapping_add(1);
        self.sync.active_epoch.store(self.epoch, Ordering::Release);
        while let Ok(stale) = self.recv.pop() {
            let _ = self.free_done_tx.push(stale);
        }

        let worker_live = self.worker.is_some() && self.sync.alive.load(Ordering::Acquire);
        let admit = input.len() >= 64 && worker_live;
        let mut submitted = false;
        if admit && let Ok(mut job) = self.free_job_rx.pop() {
            job.epoch = self.epoch;
            job.frames = input.len();
            job.resync = self.resync_gpu;
            job.tables_changed = self.tables_changed;
            job.state = *self.state;
            if self.tables_changed {
                job.tables = *self.tables;
            }
            job.input[..input.len()].copy_from_slice(input);
            submitted = self.send.push(job).is_ok();
            if submitted {
                self.resync_gpu = false;
                self.tables_changed = false;
                if let Some(w) = &self.worker {
                    w.thread().unpark();
                }
            }
        }

        let wait_start = Instant::now();
        if submitted {
            let block_ns =
                ((input.len() as f64 / self.tables.sample_rate_hz) * 1.0e9).max(0.0) as u64;
            let budget_ns = (block_ns * 80 / 100).min(4_500_000);
            loop {
                if let Ok(done) = self.recv.pop() {
                    if done.epoch == self.epoch {
                        *self.state = done.end_state;
                        mix_bridge_stereo(
                            &self.tables,
                            &mut self.gfdn,
                            input,
                            &done.modal_l[..input.len()],
                            &done.modal_r[..input.len()],
                            left,
                            right,
                        );
                        let stats = BodyBlockStats {
                            hamiltonian_energy_j: done.energy,
                            shader_duration_ns: done.shader_ns,
                            wakeup_duration_ns: wait_start.elapsed().as_nanos() as u64,
                            used_gpu: true,
                            deadline_missed: false,
                        };
                        let _ = self.free_done_tx.push(done);
                        return stats;
                    }
                    let _ = self.free_done_tx.push(done);
                }
                if wait_start.elapsed().as_nanos() as u64 >= budget_ns {
                    break;
                }
                std::hint::spin_loop();
            }
        }

        self.resync_gpu = true;
        self.shadow_runs += 1;
        let (mut ml, mut mr) = ([0.0_f32; MAX_BLOCK_FRAMES], [0.0_f32; MAX_BLOCK_FRAMES]);
        let energy = step_lazy_bridge_shadow(
            &mut self.state,
            &self.tables,
            input,
            &mut ml[..input.len()],
            &mut mr[..input.len()],
        );
        mix_bridge_stereo(
            &self.tables,
            &mut self.gfdn,
            input,
            &ml[..input.len()],
            &mr[..input.len()],
            left,
            right,
        );
        BodyBlockStats {
            hamiltonian_energy_j: energy,
            shader_duration_ns: 0,
            wakeup_duration_ns: 0,
            used_gpu: false,
            deadline_missed: admit,
        }
    }
}
