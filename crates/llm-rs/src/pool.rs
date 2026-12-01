//! Persistent fork-join thread pool (asm: `shared/threads.asm`).
//!
//! The calling thread is worker 0 and `n - 1` OS threads are workers
//! `1..n`. A job is published by bumping a generation counter; workers spin
//! on it for a while (no syscalls while tokens stream) and then sleep on a
//! condition variable (no idle CPU between chat turns).

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

pub const MAX_THREADS: usize = 64;
const SPIN_BEFORE_SLEEP: u32 = 1 << 16;
const SPIN_BEFORE_YIELD: u32 = 1 << 12;

type Job = dyn Fn(usize, usize) + Sync;

struct Inner {
    n: usize,
    generation: AtomicU64,
    remaining: AtomicUsize,
    job: UnsafeCell<Option<*const Job>>,
    shutdown: AtomicBool,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
}

// SAFETY: `job` is written only by `run` while every worker is idle (between
// `remaining == 0` and the next generation bump) and read only by workers
// after they observe that bump with Acquire ordering.
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct Pool {
    inner: Arc<Inner>,
    workers: Vec<JoinHandle<()>>,
}

impl Pool {
    pub fn new(n: usize) -> Pool {
        let n = n.clamp(1, MAX_THREADS);
        let inner = Arc::new(Inner {
            n,
            generation: AtomicU64::new(0),
            remaining: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            shutdown: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        });
        let workers = (1..n)
            .map(|tid| {
                let inner = Arc::clone(&inner);
                thread::Builder::new()
                    .name(format!("llm-worker-{tid}"))
                    .spawn(move || worker(&inner, tid))
                    .expect("spawn worker thread")
            })
            .collect();
        Pool { inner, workers }
    }

    pub fn threads(&self) -> usize {
        self.inner.n
    }

    /// Runs `f(tid, n)` on every worker (`tid` in `0..n`) and returns once
    /// all calls have finished.
    pub fn run(&self, f: &(dyn Fn(usize, usize) + Sync)) {
        let inner = &*self.inner;
        if inner.n == 1 {
            f(0, 1);
            return;
        }
        // SAFETY: the borrow is erased to 'static only for the duration of
        // this call; we do not return until every worker is done with it.
        let ptr: *const Job = unsafe { std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const Job>(f) };
        unsafe { *inner.job.get() = Some(ptr) };
        inner.remaining.store(inner.n - 1, Relaxed);
        inner.generation.fetch_add(1, SeqCst);
        wake_sleepers(inner);

        f(0, inner.n);

        let mut spins = 0u32;
        while inner.remaining.load(Acquire) != 0 {
            if spins < SPIN_BEFORE_YIELD {
                spins += 1;
                spin_loop();
            } else {
                thread::yield_now();
            }
        }
    }
}

fn wake_sleepers(inner: &Inner) {
    // Dekker pairing with the worker: generation is bumped (SeqCst) before
    // `sleepers` is read; a worker increments `sleepers` before re-reading
    // the generation. One side always sees the other.
    if inner.sleepers.load(SeqCst) > 0 {
        let _g = inner.lock.lock().unwrap();
        inner.cv.notify_all();
    }
}

fn worker(inner: &Inner, tid: usize) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            let g = inner.generation.load(Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if spins < SPIN_BEFORE_SLEEP {
                spins += 1;
                spin_loop();
                continue;
            }
            let mut guard = inner.lock.lock().unwrap();
            inner.sleepers.fetch_add(1, SeqCst);
            while inner.generation.load(SeqCst) == seen {
                guard = inner.cv.wait(guard).unwrap();
            }
            inner.sleepers.fetch_sub(1, SeqCst);
        }
        if inner.shutdown.load(Acquire) {
            return;
        }
        // SAFETY: see `unsafe impl Sync for Inner`.
        let job = unsafe { &*(*inner.job.get()).expect("job published") };
        job(tid, inner.n);
        inner.remaining.fetch_sub(1, Release);
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, SeqCst);
        self.inner.generation.fetch_add(1, SeqCst);
        wake_sleepers(&self.inner);
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

/// Static split of `0..total` into `n` ranges whose bounds are multiples of
/// `align` (the asm partitions matmul rows 4 at a time). Each row is always
/// computed the same way, so results do not depend on `n`.
pub fn split(total: usize, tid: usize, n: usize, align: usize) -> (usize, usize) {
    let per = total.div_ceil(n).div_ceil(align) * align;
    let r0 = (tid * per).min(total);
    let r1 = (r0 + per).min(total);
    (r0, r1)
}

/// Default thread count: `min(32, max(1, available - 1))`, leaving one core
/// of headroom. `available_parallelism` already honours the affinity mask
/// and, on Linux, the cgroup CPU quota.
pub fn default_threads() -> usize {
    let avail = thread::available_parallelism().map_or(1, |n| n.get());
    avail.saturating_sub(1).clamp(1, 32)
}

/// Raw pointer that may be shared across workers that write disjoint parts.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    /// Method access makes closures capture the whole (Sync) wrapper rather
    /// than its raw-pointer field.
    #[inline(always)]
    pub fn get(&self) -> *mut T {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_covers_everything_once() {
        for total in [0, 1, 5, 64, 1000, 151936] {
            for n in 1..=9 {
                let mut next = 0;
                for tid in 0..n {
                    let (a, b) = split(total, tid, n, 4);
                    assert!(a <= b);
                    if a < b {
                        assert_eq!(a, next);
                        next = b;
                    }
                }
                assert_eq!(next, total);
            }
        }
    }

    #[test]
    fn runs_every_worker_many_times() {
        let pool = Pool::new(4);
        let hits = AtomicUsize::new(0);
        for _ in 0..2000 {
            pool.run(&|_, _| {
                hits.fetch_add(1, Relaxed);
            });
        }
        assert_eq!(hits.load(Relaxed), 8000);
    }

    #[test]
    fn wakes_after_sleeping() {
        let pool = Pool::new(3);
        pool.run(&|_, _| {});
        thread::sleep(std::time::Duration::from_millis(300));
        let hits = AtomicUsize::new(0);
        pool.run(&|_, _| {
            hits.fetch_add(1, Relaxed);
        });
        assert_eq!(hits.load(Relaxed), 3);
    }
}
