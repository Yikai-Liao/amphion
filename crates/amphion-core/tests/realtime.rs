//! Counts actual heap operations on the calling audio thread.

use amphion_core::{
    AmphionSynth, Archetype, BodyBlockStats, BodyCoProcessor, MacroParams, ModalSolver, NullProbe,
    PARAM_METADATA, PatchState, SimdBodySolver,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static OPERATIONS: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

fn count_operation() {
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        let _ = OPERATIONS.try_with(|count| count.set(count.get() + 1));
    }
}

// SAFETY: Every allocation operation is forwarded unchanged to System. The
// thread-local counters contain no allocated data and cannot recursively allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_operation();
        // SAFETY: The caller supplies the valid layout required by GlobalAlloc.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_operation();
        // SAFETY: The caller supplies the valid layout required by GlobalAlloc.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        count_operation();
        // SAFETY: The allocation and layout are passed through unchanged.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_operation();
        // SAFETY: The caller guarantees the allocation and new size are valid.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn without_heap_operations(action: impl FnOnce()) {
    struct StopTracking;

    impl Drop for StopTracking {
        fn drop(&mut self) {
            TRACKING.with(|tracking| tracking.set(false));
        }
    }

    OPERATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let guard = StopTracking;
    action();
    drop(guard);
    let count = OPERATIONS.with(Cell::get);
    assert_eq!(count, 0, "real-time operation touched the heap");
}

fn patch() -> PatchState {
    PatchState {
        archetype: Archetype::ConcertPiano,
        params: MacroParams::default(),
    }
}

#[test]
fn standalone_lifecycle_and_full_polyphony_never_touch_the_heap() {
    without_heap_operations(|| {
        let mut synth = AmphionSynth::new(48_000.0, 256, patch()).unwrap();
        let mut left = [0.0; 256];
        let mut right = [0.0; 256];
        for note in 24..100 {
            synth.note_on(note, 0.8);
        }
        for block in 0..16 {
            synth.process_block(&mut left, &mut right, &mut NullProbe);
            synth.note_off(24 + block);
        }
        for metadata in PARAM_METADATA {
            assert!(synth.set_macro_param(metadata.param_id(), 0.7));
        }
        synth.set_patch(patch());
        synth.set_sample_rate(96_000.0).unwrap();
        synth.set_pitch_bend(0.8);
        synth.control_change(64, 127);
        synth.control_change(123, 0);
        synth.process_block(&mut left, &mut right, &mut NullProbe);
        synth.control_change(120, 0);
        synth.reset();
    });
}

#[test]
fn modal_step_and_builtin_body_processing_never_touch_the_heap() {
    let mut modal = ModalSolver::new(48_000.0, &[110.0, 220.0, 440.0], 2.0).unwrap();
    let mut body = SimdBodySolver::default();
    without_heap_operations(|| {
        modal.excite(1.0);
        body.prepare(48_000.0, 256, &patch()).unwrap();
        for _ in 0..32 {
            assert!(modal.step().is_finite());
            body.process_block(&[0.25; 256], &mut [0.0; 256], &mut [0.0; 256]);
        }
        body.reset();
    });
}

struct IntermittentBody {
    miss: bool,
}

impl BodyCoProcessor for IntermittentBody {
    fn prepare(&mut self, _: f64, _: usize, _: &PatchState) -> Result<(), &'static str> {
        Ok(())
    }

    fn reset(&mut self) {
        self.miss = false;
    }

    fn process_block(&mut self, _: &[f32], left: &mut [f32], right: &mut [f32]) -> BodyBlockStats {
        left.fill(0.0);
        right.fill(0.0);
        self.miss = !self.miss;
        BodyBlockStats {
            used_gpu: true,
            deadline_missed: self.miss,
            ..BodyBlockStats::default()
        }
    }
}

#[test]
fn accelerator_installation_rendering_fallback_and_removal_do_not_touch_the_heap() {
    let mut synth = AmphionSynth::new(48_000.0, 256, patch()).unwrap();
    // Box allocation and final destruction belong to the control thread.
    let processor: Box<dyn BodyCoProcessor> = Box::new(IntermittentBody { miss: false });
    let mut removed = None;
    without_heap_operations(|| {
        assert!(synth.set_body_coprocessor(Some(processor)).is_none());
        synth.note_on(60, 0.8);
        for _ in 0..16 {
            synth.process_block(&mut [0.0; 256], &mut [0.0; 256], &mut NullProbe);
        }
        synth.set_sample_rate(44_100.0).unwrap();
        synth.set_patch(patch());
        synth.set_macro_param(PARAM_METADATA[0].param_id(), 0.7);
        synth.reset();
        removed = synth.set_body_coprocessor(None);
    });
    assert!(removed.is_some());
}

#[test]
fn circular_plate_geometry_and_hammer_launch_are_allocation_free_on_note_on() {
    without_heap_operations(|| {
        for archetype in [
            Archetype::ConcertPiano,
            Archetype::BronzeGong,
            Archetype::SnareMembrane,
        ] {
            let mut synth = AmphionSynth::new(
                48_000.0,
                256,
                PatchState {
                    archetype,
                    params: MacroParams::default(),
                },
            )
            .unwrap();
            for _ in 0..16 {
                synth.note_on(48, 0.8);
                synth.process_block(&mut [0.0; 256], &mut [0.0; 256], &mut NullProbe);
            }
        }
    });
}
