//! Shared pure-Rust `PosixCoreRuntime` handling libc/pthread/math/TLS/GuestFS stubs.
//!
//! Zero host `dlopen`, zero host libc struct pointers: every synchronization primitive,
//! TLS slot, errno cell, and file descriptor lives strictly in Rust state or
//! [`GuestMemory`].

use std::collections::{HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::ir::FxBuildHasher;
use crate::ir::interp::IrCpuState;
use crate::ir::memory::{GuestMemory, PageCell, Perm, PAGE_SIZE};
use crate::ir::safepoint::{
    signal_bit, SafepointGuard, SafepointRegistry, SigMaskOp, VcpuSafepoint, WaitCvGuard,
};
use crate::loader::{align_up, BinaryKind, LoadedImage, ELF_TCB_SIZE};

use super::profile::{AbiProfile, AbiProfileKind};

/// Fast bijective hasher for aligned integer addresses (mutexes, conds, once cells, guards).
///
/// Rotating out low alignment zero bits before Fibonacci multiplication prevents bucket-0
/// collisions in `hashbrown` while mixing upper bits into the low bucket index.
#[derive(Default)]
struct PtrFxHasher<const ROT: u32>(u64);

impl<const ROT: u32> std::hash::Hasher for PtrFxHasher<ROT> {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut s = self.0;
        for &b in bytes {
            s = (s.rotate_left(5) ^ (b as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = s;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let h = i.rotate_right(ROT).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

#[derive(Copy, Clone, Default)]
struct PtrFxBuildHasher<const ROT: u32>;

impl<const ROT: u32> std::hash::BuildHasher for PtrFxBuildHasher<ROT> {
    type Hasher = PtrFxHasher<ROT>;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        PtrFxHasher(0)
    }
}

const POSIX_ESRCH: i32 = 3;
const POSIX_EINTR: i32 = 4;
const POSIX_ENOTDIR: i32 = 20;
const POSIX_EISDIR: i32 = 21;
const POSIX_ENOTEMPTY_LINUX: i32 = 39;
const POSIX_ENOTEMPTY_DARWIN: i32 = 66;
const SA_NODEFER_LINUX: i32 = 0x4000_0000;
const SA_NODEFER_DARWIN: i32 = 0x0010;

/// Stored POSIX `sigaction` entry for a guest signal number.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SignalAction {
    pub handler: u64,
    pub mask: u64,
    pub flags: i32,
}

impl SignalAction {
    #[inline]
    pub fn callable_handler(self) -> Option<u64> {
        if self.handler != 0 && self.handler != 1 {
            Some(self.handler)
        } else {
            None
        }
    }

    #[inline]
    pub fn is_nodefer(self, kind: AbiProfileKind) -> bool {
        let bit = match kind {
            AbiProfileKind::AndroidBionic => SA_NODEFER_LINUX,
            AbiProfileKind::DarwinArm64 => SA_NODEFER_DARWIN,
        };
        (self.flags & bit) != 0
    }
}

/// Step outcome for cooperative two-phase `pthread_cond_wait` / `pthread_cond_timedwait`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CondWaitStep {
    Woken,
    TimedOut,
    SignalPending,
}

enum SemWaitResult {
    Acquired,
    TimedOut,
    Interrupted,
}

const STACK_CHK_CANARY: u64 = 0x5052_4F53_4345_4E31;
const PTHREAD_MUTEX_RECURSIVE_LINUX: i32 = 1;
const PTHREAD_MUTEX_RECURSIVE_DARWIN: i32 = 2;

/// Outcome produced by dispatching a guest import stub.
#[derive(Clone, Debug, PartialEq)]
pub enum StubResult {
    Return(u64),
    ReturnF64(f64),
    /// Blocking POSIX stub (`pthread_mutex_lock`, `pthread_rwlock_*`, etc.) was
    /// interrupted by a deliverable guest signal before acquiring/completing;
    /// caller delivers pending signal(s) and re-enters the stub without advancing `pc`.
    Interrupted,
    /// Blocking POSIX stub (`sem_wait`, `sem_timedwait`, `nanosleep`, `usleep`) was
    /// interrupted by a deliverable guest signal; caller delivers pending signal(s)
    /// while original registers are intact, then returns `-1` with `errno = EINTR`.
    InterruptedEintr,
    Exit(i32),
    Unhandled(String),
}

const THREAD_MUTEX_CACHE_BITS: u32 = 5;
const THREAD_MUTEX_CACHE_SIZE: usize = 1 << THREAD_MUTEX_CACHE_BITS;

struct ThreadMutexCache {
    gen: u64,
    entries: [(u64, Option<Arc<GuestMutex>>); THREAD_MUTEX_CACHE_SIZE],
}

impl ThreadMutexCache {
    fn new() -> Self {
        Self {
            gen: u64::MAX,
            entries: std::array::from_fn(|_| (0, None)),
        }
    }

    #[inline(always)]
    fn slot(addr: u64) -> usize {
        ((addr >> 3).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - THREAD_MUTEX_CACHE_BITS))
            as usize
    }

    #[inline]
    fn clear(&mut self, new_gen: u64) {
        for entry in &mut self.entries {
            entry.0 = 0;
            entry.1 = None;
        }
        self.gen = new_gen;
    }
}

impl Clone for ThreadMutexCache {
    fn clone(&self) -> Self {
        Self::new()
    }
}

/// Per-vCPU POSIX execution context (private `errno`, TLS pointers, stack metadata, safepoint).
#[derive(Clone)]
pub struct ThreadExecContext {
    pub tid: u64,
    pub errno_addr: u64,
    pub errno_val: i32,
    pub tls_base: u64,
    pub tls_static_addr: u64,
    pub stack_base: u64,
    pub stack_size: u64,
    pub sigmask: u64,
    pub safepoint: Option<Arc<VcpuSafepoint>>,
    mutex_cache: ThreadMutexCache,
}

impl ThreadExecContext {
    pub fn new(tid: u64) -> Self {
        Self {
            tid,
            errno_addr: 0,
            errno_val: 0,
            tls_base: 0,
            tls_static_addr: 0,
            stack_base: 0,
            stack_size: 0,
            sigmask: 0,
            safepoint: None,
            mutex_cache: ThreadMutexCache::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_thread_state(
        tid: u64,
        tls_base: u64,
        tls_static_addr: u64,
        stack_base: u64,
        stack_size: u64,
        sigmask: u64,
        safepoint: Option<Arc<VcpuSafepoint>>,
    ) -> Self {
        Self {
            tid,
            errno_addr: 0,
            errno_val: 0,
            tls_base,
            tls_static_addr,
            stack_base,
            stack_size,
            sigmask,
            safepoint,
            mutex_cache: ThreadMutexCache::new(),
        }
    }
}

/// Outcome of entering `pthread_once`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OnceAction {
    AlreadyDone,
    RunInit,
    Interrupted,
}

const MUTEX_WAITERS_BIT: u64 = 1u64 << 63;

#[inline(always)]
fn mutex_owner_tag(tid: u64) -> u64 {
    let tag = tid & !MUTEX_WAITERS_BIT;
    if tag == 0 { 1 } else { tag }
}

struct GuestMutex {
    kind: i32,
    /// Bits `0..63`: owning guest `tid` (0 = unlocked).
    /// Bit `63` (`MUTEX_WAITERS_BIT`): at least one waiter may be parked on `cv`.
    state: AtomicU64,
    recursion: AtomicU32,
    /// Count of threads currently parked in `cv.wait`/`cv.wait_timeout`.
    /// Invariant: while `*slow_waiters > 0`, `MUTEX_WAITERS_BIT` stays set in `state`.
    slow_waiters: Mutex<u32>,
    cv: Arc<Condvar>,
}

impl GuestMutex {
    fn new(kind: i32) -> Self {
        Self {
            kind,
            state: AtomicU64::new(0),
            recursion: AtomicU32::new(0),
            slow_waiters: Mutex::new(0),
            cv: Arc::new(Condvar::new()),
        }
    }

    /// Acquire the mutex, returning `true` on acquisition (or shutdown) and `false` if
    /// interrupted by a deliverable guest signal before acquiring.
    #[inline]
    fn lock(
        &self,
        tid: u64,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> bool {
        let tag = mutex_owner_tag(tid);
        if self
            .state
            .compare_exchange(0, tag, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            self.recursion.store(1, Ordering::Relaxed);
            return true;
        }
        if (self.state.load(Ordering::Relaxed) & !MUTEX_WAITERS_BIT) == tag {
            let r = self.recursion.load(Ordering::Relaxed);
            self.recursion.store(r + 1, Ordering::Relaxed);
            return true;
        }
        self.lock_slow(tag, 1, sp, regs, shutdown)
    }

    /// Re-acquire the mutex after `pthread_cond_wait`, returning `true` on acquisition
    /// (or shutdown) and `false` if interrupted by a deliverable guest signal.
    #[inline]
    fn relock_step(
        &self,
        tid: u64,
        saved_recursion: u32,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> bool {
        let tag = mutex_owner_tag(tid);
        let target_rec = saved_recursion.max(1);
        if self
            .state
            .compare_exchange(0, tag, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            self.recursion.store(target_rec, Ordering::Relaxed);
            return true;
        }
        self.lock_slow(tag, target_rec, sp, regs, shutdown)
    }

    #[cold]
    #[inline(never)]
    fn lock_slow(
        &self,
        tag: u64,
        acquire_rec: u32,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> bool {
        let mut waiters = self.slow_waiters.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        loop {
            let cur = self.state.load(Ordering::Acquire);
            let owner = cur & !MUTEX_WAITERS_BIT;
            if owner == 0 {
                let desired = if *waiters > 0 {
                    tag | MUTEX_WAITERS_BIT
                } else {
                    tag
                };
                if self
                    .state
                    .compare_exchange(cur, desired, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    self.recursion.store(acquire_rec, Ordering::Relaxed);
                    return true;
                }
                continue;
            }
            if owner == tag {
                let r = self.recursion.load(Ordering::Relaxed);
                self.recursion.store(r + 1, Ordering::Relaxed);
                return true;
            }
            if shutdown.load(Ordering::Acquire) {
                return true;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return false;
                }
            }
            if (cur & MUTEX_WAITERS_BIT) == 0
                && self
                    .state
                    .compare_exchange(
                        cur,
                        cur | MUTEX_WAITERS_BIT,
                        Ordering::AcqRel,
                        Ordering::Relaxed,
                    )
                    .is_err()
            {
                continue;
            }
            *waiters += 1;
            if sp.is_some() {
                let (next, _) = self
                    .cv
                    .wait_timeout(waiters, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                waiters = next;
            } else {
                waiters = self.cv.wait(waiters).unwrap_or_else(|e| e.into_inner());
            }
            *waiters -= 1;
        }
    }

    #[inline]
    fn trylock(&self, tid: u64, recursive_val: i32) -> bool {
        let tag = mutex_owner_tag(tid);
        if self
            .state
            .compare_exchange(0, tag, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            self.recursion.store(1, Ordering::Relaxed);
            return true;
        }
        let cur = self.state.load(Ordering::Acquire);
        let owner = cur & !MUTEX_WAITERS_BIT;
        if owner == 0 {
            if self
                .state
                .compare_exchange(
                    cur,
                    tag | MUTEX_WAITERS_BIT,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                self.recursion.store(1, Ordering::Relaxed);
                return true;
            }
            return false;
        }
        if owner == tag && self.kind == recursive_val {
            let r = self.recursion.load(Ordering::Relaxed);
            self.recursion.store(r + 1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    #[inline]
    fn unlock(&self, tid: u64) {
        let tag = mutex_owner_tag(tid);
        let cur = self.state.load(Ordering::Relaxed);
        if (cur & !MUTEX_WAITERS_BIT) == tag {
            let rec = self.recursion.load(Ordering::Relaxed);
            if rec > 1 {
                self.recursion.store(rec - 1, Ordering::Relaxed);
                return;
            }
            self.recursion.store(0, Ordering::Relaxed);
            if self
                .state
                .compare_exchange(tag, 0, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
            self.unlock_slow_owner();
            return;
        }
        self.unlock_slow_non_owner();
    }

    #[cold]
    #[inline(never)]
    fn unlock_slow_owner(&self) {
        let waiters = self.slow_waiters.lock().unwrap_or_else(|e| e.into_inner());
        if *waiters > 0 {
            self.state.store(MUTEX_WAITERS_BIT, Ordering::Release);
            self.cv.notify_one();
        } else {
            self.state.store(0, Ordering::Release);
        }
    }

    #[cold]
    #[inline(never)]
    fn unlock_slow_non_owner(&self) {
        let waiters = self.slow_waiters.lock().unwrap_or_else(|e| e.into_inner());
        if (self.state.load(Ordering::Acquire) & !MUTEX_WAITERS_BIT) == 0 {
            return;
        }
        let rec = self.recursion.load(Ordering::Relaxed);
        if rec > 1 {
            self.recursion.store(rec - 1, Ordering::Relaxed);
            return;
        }
        self.recursion.store(0, Ordering::Relaxed);
        if *waiters > 0 {
            self.state.store(MUTEX_WAITERS_BIT, Ordering::Release);
            self.cv.notify_one();
        } else {
            self.state.store(0, Ordering::Release);
        }
    }

    /// Release ownership for `pthread_cond_wait` (caller holds `cond.mu`), returning
    /// the saved recursion count to restore upon relocking.
    fn unlock_for_cond(&self) -> u32 {
        let waiters = self.slow_waiters.lock().unwrap_or_else(|e| e.into_inner());
        let saved = self.recursion.swap(0, Ordering::Relaxed).max(1);
        if *waiters > 0 {
            self.state.store(MUTEX_WAITERS_BIT, Ordering::Release);
            self.cv.notify_one();
        } else {
            self.state.store(0, Ordering::Release);
        }
        saved
    }

    fn release_if_owned_by(&self, tid: u64) {
        let tag = mutex_owner_tag(tid);
        if (self.state.load(Ordering::Acquire) & !MUTEX_WAITERS_BIT) != tag {
            return;
        }
        let waiters = self.slow_waiters.lock().unwrap_or_else(|e| e.into_inner());
        if (self.state.load(Ordering::Acquire) & !MUTEX_WAITERS_BIT) == tag {
            self.recursion.store(0, Ordering::Relaxed);
            if *waiters > 0 {
                self.state.store(MUTEX_WAITERS_BIT, Ordering::Release);
                self.cv.notify_all();
            } else {
                self.state.store(0, Ordering::Release);
            }
        }
    }
}

struct GuestCond {
    mu: Mutex<u64>,
    cv: Arc<Condvar>,
    clock_id: AtomicI32,
}

impl GuestCond {
    fn new(clock_id: i32) -> Self {
        Self {
            mu: Mutex::new(0),
            cv: Arc::new(Condvar::new()),
            clock_id: AtomicI32::new(clock_id),
        }
    }

    /// Phase 1: atomically snapshot the condition sequence counter and release `mtx`.
    /// Lock order: `cond.mu` -> `mtx.state` (brief non-blocking unlock).
    fn begin_wait(&self, mtx: &GuestMutex) -> (u64, u32) {
        let seq = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        let start_seq = *seq;
        let saved_rec = mtx.unlock_for_cond();
        (start_seq, saved_rec)
    }

    /// Phase 2: wait on `cond` while NOT holding `mtx`.
    /// Returns `CondWaitStep::SignalPending` if a deliverable guest signal arrives so
    /// the caller can run the signal handler without holding or reacquiring `mtx`, then
    /// resume waiting with the exact same `start_seq` and `deadline` (zero lost wakeups).
    fn wait_step(
        &self,
        start_seq: u64,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        deadline: Option<Instant>,
        shutdown: &AtomicBool,
    ) -> CondWaitStep {
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        let mut seq = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if *seq != start_seq || shutdown.load(Ordering::Acquire) {
                return CondWaitStep::Woken;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return CondWaitStep::SignalPending;
                }
            }
            match deadline {
                None => {
                    if let Some(s) = sp {
                        let (next, _) = self
                            .cv
                            .wait_timeout(seq, Duration::from_millis(2))
                            .unwrap_or_else(|e| e.into_inner());
                        seq = next;
                        if *seq != start_seq || shutdown.load(Ordering::Acquire) {
                            return CondWaitStep::Woken;
                        }
                        if s.pending_signal_relaxed() != 0 {
                            return CondWaitStep::SignalPending;
                        }
                    } else {
                        seq = self.cv.wait(seq).unwrap_or_else(|e| e.into_inner());
                    }
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        return CondWaitStep::TimedOut;
                    }
                    let remaining = dl.saturating_duration_since(now);
                    let slice = if sp.is_some() {
                        remaining.min(Duration::from_millis(2))
                    } else {
                        remaining
                    };
                    let (next, res) = self
                        .cv
                        .wait_timeout(seq, slice)
                        .unwrap_or_else(|e| e.into_inner());
                    seq = next;
                    if *seq != start_seq || shutdown.load(Ordering::Acquire) {
                        return CondWaitStep::Woken;
                    }
                    if let Some(s) = sp {
                        if s.pending_signal_relaxed() != 0 {
                            return CondWaitStep::SignalPending;
                        }
                    }
                    if res.timed_out() && Instant::now() >= dl {
                        return CondWaitStep::TimedOut;
                    }
                }
            }
        }
    }

    /// Combined wait used only when called directly through `PosixCoreRuntime` outside
    /// `Arm64Process`'s cooperative signal-delivery loop.
    fn wait(
        &self,
        mtx: &GuestMutex,
        tid: u64,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        timeout: Option<Duration>,
        shutdown: &AtomicBool,
    ) -> bool {
        let (start_seq, saved_rec) = self.begin_wait(mtx);
        let deadline = timeout.map(|d| Instant::now() + d);
        let step = self.wait_step(start_seq, sp, regs, deadline, shutdown);
        if !shutdown.load(Ordering::Acquire) {
            let _ = mtx.relock_step(tid, saved_rec, sp, regs, shutdown);
        }
        matches!(step, CondWaitStep::TimedOut)
    }

    fn signal(&self) {
        let mut seq = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        self.cv.notify_one();
    }

    fn broadcast(&self) {
        let mut seq = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        *seq = seq.wrapping_add(1);
        self.cv.notify_all();
    }
}

#[derive(Default)]
struct GuestRwLockState {
    readers: u32,
    writer: bool,
}

struct GuestRwLock {
    state: Mutex<GuestRwLockState>,
    cv: Arc<Condvar>,
}

impl GuestRwLock {
    fn new() -> Self {
        Self {
            state: Mutex::new(GuestRwLockState::default()),
            cv: Arc::new(Condvar::new()),
        }
    }

    fn rdlock(
        &self,
        single_thread: bool,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.writer && single_thread {
            st.readers += 1;
            return true;
        }
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        while st.writer {
            if shutdown.load(Ordering::Acquire) {
                return true;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return false;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(st, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
                if shutdown.load(Ordering::Acquire) {
                    return true;
                }
                if st.writer && s.pending_signal_relaxed() != 0 {
                    return false;
                }
            } else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        st.readers += 1;
        true
    }

    fn wrlock(
        &self,
        single_thread: bool,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if (st.writer || st.readers > 0) && single_thread {
            st.writer = true;
            return true;
        }
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        while st.writer || st.readers > 0 {
            if shutdown.load(Ordering::Acquire) {
                return true;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return false;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(st, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                st = next;
                if shutdown.load(Ordering::Acquire) {
                    return true;
                }
                if (st.writer || st.readers > 0) && s.pending_signal_relaxed() != 0 {
                    return false;
                }
            } else {
                st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
        }
        st.writer = true;
        true
    }

    fn unlock(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.writer {
            st.writer = false;
            self.cv.notify_all();
        } else if st.readers > 0 {
            st.readers -= 1;
            if st.readers == 0 {
                self.cv.notify_all();
            }
        }
    }
}

struct GuestSem {
    count: Mutex<i32>,
    cv: Arc<Condvar>,
}

impl GuestSem {
    fn new(initial: i32) -> Self {
        Self {
            count: Mutex::new(initial),
            cv: Arc::new(Condvar::new()),
        }
    }

    fn post(&self) {
        let mut c = self.count.lock().unwrap_or_else(|e| e.into_inner());
        *c = c.saturating_add(1);
        self.cv.notify_one();
    }

    fn wait(
        &self,
        single_thread: bool,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> SemWaitResult {
        let mut c = self.count.lock().unwrap_or_else(|e| e.into_inner());
        if *c > 0 {
            *c -= 1;
            return SemWaitResult::Acquired;
        }
        if single_thread {
            return SemWaitResult::TimedOut;
        }
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        while *c <= 0 {
            if shutdown.load(Ordering::Acquire) {
                return SemWaitResult::Interrupted;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return SemWaitResult::Interrupted;
                }
                let (next, _) = self
                    .cv
                    .wait_timeout(c, Duration::from_millis(2))
                    .unwrap_or_else(|e| e.into_inner());
                c = next;
                if shutdown.load(Ordering::Acquire)
                    || (*c <= 0 && s.pending_signal_relaxed() != 0)
                {
                    return SemWaitResult::Interrupted;
                }
            } else {
                c = self.cv.wait(c).unwrap_or_else(|e| e.into_inner());
            }
        }
        *c -= 1;
        SemWaitResult::Acquired
    }

    fn trywait(&self) -> bool {
        let mut c = self.count.lock().unwrap_or_else(|e| e.into_inner());
        if *c > 0 {
            *c -= 1;
            true
        } else {
            false
        }
    }

    fn timedwait(
        &self,
        timeout: Duration,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> SemWaitResult {
        let mut c = self.count.lock().unwrap_or_else(|e| e.into_inner());
        if *c > 0 {
            *c -= 1;
            return SemWaitResult::Acquired;
        }
        if timeout.is_zero() {
            return SemWaitResult::TimedOut;
        }
        let _guard = SafepointGuard::enter(sp, regs);
        let _cv_guard = WaitCvGuard::enter(sp, &self.cv);
        let deadline = Instant::now() + timeout;
        loop {
            if *c > 0 {
                *c -= 1;
                return SemWaitResult::Acquired;
            }
            if shutdown.load(Ordering::Acquire) {
                return SemWaitResult::Interrupted;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return SemWaitResult::Interrupted;
                }
            }
            let now = Instant::now();
            if now >= deadline {
                return SemWaitResult::TimedOut;
            }
            let remaining = deadline.saturating_duration_since(now);
            let slice = if sp.is_some() {
                remaining.min(Duration::from_millis(2))
            } else {
                remaining
            };
            let (next, res) = self
                .cv
                .wait_timeout(c, slice)
                .unwrap_or_else(|e| e.into_inner());
            c = next;
            if *c > 0 {
                *c -= 1;
                return SemWaitResult::Acquired;
            }
            if shutdown.load(Ordering::Acquire) {
                return SemWaitResult::Interrupted;
            }
            if let Some(s) = sp {
                if s.pending_signal_relaxed() != 0 {
                    return SemWaitResult::Interrupted;
                }
            }
            if res.timed_out() && Instant::now() >= deadline {
                return SemWaitResult::TimedOut;
            }
        }
    }

    fn getvalue(&self) -> i32 {
        *self.count.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct OnceCellState {
    /// 0 = not started, 1 = running, 2 = completed
    state: Mutex<u8>,
    cv: Arc<Condvar>,
}

impl OnceCellState {
    fn new() -> Self {
        Self {
            state: Mutex::new(0),
            cv: Arc::new(Condvar::new()),
        }
    }
}

struct SyncTableInner {
    mutexes: HashMap<u64, Arc<GuestMutex>, PtrFxBuildHasher<3>>,
    mutex_attrs: HashMap<u64, i32, PtrFxBuildHasher<3>>,
    conds: HashMap<u64, Arc<GuestCond>, PtrFxBuildHasher<3>>,
    cond_attrs: HashMap<u64, i32, PtrFxBuildHasher<3>>,
    rwlocks: HashMap<u64, Arc<GuestRwLock>, PtrFxBuildHasher<3>>,
    sems: HashMap<u64, Arc<GuestSem>, PtrFxBuildHasher<3>>,
}

struct SyncTable {
    inner: Mutex<SyncTableInner>,
    /// Incremented whenever a mutex is explicitly initialized or destroyed so per-thread
    /// mutex caches invalidate immediately without holding `inner`.
    mutex_gen: AtomicU64,
}

impl SyncTable {
    fn new() -> Self {
        Self {
            inner: Mutex::new(SyncTableInner {
                mutexes: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                mutex_attrs: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                conds: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                cond_attrs: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                rwlocks: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                sems: HashMap::with_hasher(PtrFxBuildHasher::<3>),
            }),
            mutex_gen: AtomicU64::new(0),
        }
    }

    fn get_or_create_mutex(&self, addr: u64) -> Arc<GuestMutex> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.mutexes
            .entry(addr)
            .or_insert_with(|| Arc::new(GuestMutex::new(0)))
            .clone()
    }

    fn get_or_create_mutex_with_gen(&self, addr: u64) -> (Arc<GuestMutex>, u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let gen = self.mutex_gen.load(Ordering::Relaxed);
        let mtx = t
            .mutexes
            .entry(addr)
            .or_insert_with(|| Arc::new(GuestMutex::new(0)))
            .clone();
        (mtx, gen)
    }

    fn init_mutex(&self, addr: u64, attr_addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let kind = if attr_addr != 0 {
            t.mutex_attrs.get(&attr_addr).copied().unwrap_or(0)
        } else {
            0
        };
        t.mutexes.insert(addr, Arc::new(GuestMutex::new(kind)));
        self.mutex_gen.fetch_add(1, Ordering::Release);
    }

    fn destroy_mutex(&self, addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if t.mutexes.remove(&addr).is_some() {
            self.mutex_gen.fetch_add(1, Ordering::Release);
        }
    }

    fn get_or_create_cond(&self, addr: u64, default_clock: i32) -> Arc<GuestCond> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.conds
            .entry(addr)
            .or_insert_with(|| Arc::new(GuestCond::new(default_clock)))
            .clone()
    }

    fn init_cond(&self, addr: u64, attr_addr: u64, default_clock: i32) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let clk = if attr_addr != 0 {
            t.cond_attrs
                .get(&attr_addr)
                .copied()
                .unwrap_or(default_clock)
        } else {
            default_clock
        };
        t.conds.insert(addr, Arc::new(GuestCond::new(clk)));
    }

    fn destroy_cond(&self, addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.conds.remove(&addr);
    }

    fn get_or_create_rwlock(&self, addr: u64) -> Arc<GuestRwLock> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.rwlocks
            .entry(addr)
            .or_insert_with(|| Arc::new(GuestRwLock::new()))
            .clone()
    }

    fn init_rwlock(&self, addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.rwlocks.insert(addr, Arc::new(GuestRwLock::new()));
    }

    fn destroy_rwlock(&self, addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.rwlocks.remove(&addr);
    }

    fn init_sem(&self, addr: u64, initial: i32) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.sems.insert(addr, Arc::new(GuestSem::new(initial)));
    }

    fn get_or_create_sem(&self, addr: u64) -> Arc<GuestSem> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.sems
            .entry(addr)
            .or_insert_with(|| Arc::new(GuestSem::new(0)))
            .clone()
    }

    fn destroy_sem(&self, addr: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.sems.remove(&addr);
    }

    fn release_owned_by(&self, tid: u64) {
        let mtxs: Vec<Arc<GuestMutex>> = {
            let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            t.mutexes.values().cloned().collect()
        };
        for m in mtxs {
            m.release_if_owned_by(tid);
        }
    }

    fn notify_all(&self) {
        let (mtxs, conds, rws, sems) = {
            let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            (
                t.mutexes.values().cloned().collect::<Vec<_>>(),
                t.conds.values().cloned().collect::<Vec<_>>(),
                t.rwlocks.values().cloned().collect::<Vec<_>>(),
                t.sems.values().cloned().collect::<Vec<_>>(),
            )
        };
        for m in mtxs {
            m.cv.notify_all();
        }
        for c in conds {
            c.broadcast();
        }
        for r in rws {
            r.cv.notify_all();
        }
        for s in sems {
            s.cv.notify_all();
        }
    }
}

struct FdTableInner {
    fds: HashMap<i32, File, FxBuildHasher>,
    next_fd: i32,
    stdio_files: HashMap<u64, File, PtrFxBuildHasher<3>>,
    stdio_eof: HashSet<u64, PtrFxBuildHasher<3>>,
}

struct FdTable {
    inner: Mutex<FdTableInner>,
}

impl FdTable {
    fn new() -> Self {
        Self {
            inner: Mutex::new(FdTableInner {
                fds: HashMap::with_hasher(FxBuildHasher),
                next_fd: 3,
                stdio_files: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                stdio_eof: HashSet::with_hasher(PtrFxBuildHasher::<3>),
            }),
        }
    }

    fn clone_fd(&self, fd: i32) -> Option<File> {
        let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.fds.get(&fd).and_then(|f| f.try_clone().ok())
    }

    fn contains_fd(&self, fd: i32) -> bool {
        let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.fds.contains_key(&fd)
    }

    fn insert_next_fd(&self, file: File) -> i32 {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let fd = t.next_fd;
        t.next_fd += 1;
        t.fds.insert(fd, file);
        fd
    }

    fn insert_next_fd_min(&self, file: File, min_fd: i32) -> i32 {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let fd = t.next_fd.max(min_fd);
        t.next_fd = fd + 1;
        t.fds.insert(fd, file);
        fd
    }

    fn insert_at_fd(&self, fd: i32, file: File) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.fds.insert(fd, file);
        t.next_fd = t.next_fd.max(fd + 1);
    }

    fn remove_fd(&self, fd: i32) -> Option<File> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.fds.remove(&fd)
    }

    fn insert_stdio(&self, handle: u64, file: File) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.stdio_files.insert(handle, file);
    }

    fn clone_stdio(&self, handle: u64) -> Option<File> {
        let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.stdio_files.get(&handle).and_then(|f| f.try_clone().ok())
    }

    fn mark_stdio_eof(&self, handle: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.stdio_eof.insert(handle);
    }

    fn clear_stdio_eof(&self, handle: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.stdio_eof.remove(&handle);
    }

    fn remove_stdio(&self, handle: u64) -> Option<File> {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        t.stdio_eof.remove(&handle);
        t.stdio_files.remove(&handle)
    }
}

const TLS_INLINE_KEYS: usize = 128;
const TLS_INLINE_THREADS: usize = 32;
const TLS_FLAT_KEYS: usize = 1024;
const TLS_FLAT_TIDS: usize = 128;

struct TlsKeyTableOverflow {
    flat: Vec<Vec<u64>>,
    overflow: HashMap<u64, HashMap<u64, u64, FxBuildHasher>, FxBuildHasher>,
}

struct TlsKeyTable {
    /// Lock-free O(1) flat table indexed **thread-major** by `tid * TLS_INLINE_KEYS + key`
    /// for `tid < TLS_INLINE_THREADS && key < TLS_INLINE_KEYS`.
    /// Allocated once in a `Box<[AtomicU64]>` so per-thread row pointers stay valid for the
    /// entire lifetime of the owning `PosixCoreRuntime`.
    fast: Box<[AtomicU64]>,
    next_tls_key: AtomicU64,
    has_overflow: AtomicBool,
    inner: Mutex<TlsKeyTableOverflow>,
}

impl TlsKeyTable {
    fn new() -> Self {
        let fast: Box<[AtomicU64]> = (0..TLS_INLINE_THREADS * TLS_INLINE_KEYS)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            fast,
            next_tls_key: AtomicU64::new(1),
            has_overflow: AtomicBool::new(false),
            inner: Mutex::new(TlsKeyTableOverflow {
                flat: Vec::new(),
                overflow: HashMap::with_hasher(FxBuildHasher),
            }),
        }
    }

    #[inline]
    pub fn thread_row_ptr(&self, tid: u32) -> (*const AtomicU64, usize) {
        if (tid as usize) < TLS_INLINE_THREADS {
            // SAFETY: `tid < TLS_INLINE_THREADS` guarantees the entire row of
            // `TLS_INLINE_KEYS` slots lies within `self.fast`. The boxed slice is
            // never reallocated or replaced after construction.
            let row = unsafe { self.fast.as_ptr().add(tid as usize * TLS_INLINE_KEYS) };
            (row, TLS_INLINE_KEYS)
        } else {
            (std::ptr::null(), 0)
        }
    }

    #[inline]
    fn create_key(&self) -> u64 {
        self.next_tls_key.fetch_add(1, Ordering::Relaxed)
    }

    fn delete_key(&self, key: u64) {
        if key < TLS_INLINE_KEYS as u64 {
            let k = key as usize;
            for tid in 0..TLS_INLINE_THREADS {
                self.fast[tid * TLS_INLINE_KEYS + k].store(0, Ordering::Release);
            }
        }
        if self.has_overflow.load(Ordering::Acquire) {
            let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if key < TLS_FLAT_KEYS as u64 {
                if let Some(row) = t.flat.get_mut(key as usize) {
                    row.clear();
                }
            }
            if !t.overflow.is_empty() {
                t.overflow.remove(&key);
            }
        }
    }

    #[inline]
    fn get(&self, key: u64, tid: u64) -> u64 {
        if key < TLS_INLINE_KEYS as u64 && tid < TLS_INLINE_THREADS as u64 {
            return self.fast[tid as usize * TLS_INLINE_KEYS + key as usize]
                .load(Ordering::Acquire);
        }
        self.get_slow(key, tid)
    }

    #[cold]
    #[inline(never)]
    fn get_slow(&self, key: u64, tid: u64) -> u64 {
        let t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if key < TLS_FLAT_KEYS as u64 && tid < TLS_FLAT_TIDS as u64 {
            return t
                .flat
                .get(key as usize)
                .and_then(|row| row.get(tid as usize))
                .copied()
                .unwrap_or(0);
        }
        t.overflow
            .get(&key)
            .and_then(|m| m.get(&tid))
            .copied()
            .unwrap_or(0)
    }

    #[inline]
    fn set(&self, key: u64, tid: u64, val: u64) {
        if key < TLS_INLINE_KEYS as u64 && tid < TLS_INLINE_THREADS as u64 {
            self.fast[tid as usize * TLS_INLINE_KEYS + key as usize]
                .store(val, Ordering::Release);
            return;
        }
        self.set_slow(key, tid, val);
    }

    #[cold]
    #[inline(never)]
    fn set_slow(&self, key: u64, tid: u64, val: u64) {
        let mut t = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.has_overflow.store(true, Ordering::Release);
        if key < TLS_FLAT_KEYS as u64 && tid < TLS_FLAT_TIDS as u64 {
            let k = key as usize;
            let ti = tid as usize;
            if t.flat.len() <= k {
                t.flat.resize_with(k + 1, Vec::new);
            }
            let row = &mut t.flat[k];
            if row.len() <= ti {
                row.resize(ti + 1, 0);
            }
            row[ti] = val;
            return;
        }
        t.overflow
            .entry(key)
            .or_insert_with(|| HashMap::with_hasher(FxBuildHasher))
            .insert(tid, val);
    }
}

struct SignalTable {
    actions: Mutex<HashMap<i32, SignalAction, FxBuildHasher>>,
}

impl SignalTable {
    fn new() -> Self {
        Self {
            actions: Mutex::new(HashMap::with_hasher(FxBuildHasher)),
        }
    }

    fn set_action(&self, sig: i32, action: SignalAction) -> SignalAction {
        let mut map = self.actions.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(sig, action).unwrap_or_default()
    }

    fn get_action(&self, sig: i32) -> SignalAction {
        let map = self.actions.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&sig).copied().unwrap_or_default()
    }

    fn set(&self, sig: i32, handler: u64) -> u64 {
        self.set_action(
            sig,
            SignalAction {
                handler,
                mask: 0,
                flags: 0,
            },
        )
        .handler
    }

    fn get(&self, sig: i32) -> Option<u64> {
        self.get_action(sig).callable_handler()
    }
}

struct OnceTable {
    cells: Mutex<HashMap<u64, Arc<OnceCellState>, PtrFxBuildHasher<2>>>,
}

impl OnceTable {
    fn new() -> Self {
        Self {
            cells: Mutex::new(HashMap::with_hasher(PtrFxBuildHasher::<2>)),
        }
    }

    fn get_or_create(&self, once_ctrl: u64) -> Arc<OnceCellState> {
        let mut map = self.cells.lock().unwrap_or_else(|e| e.into_inner());
        map.entry(once_ctrl)
            .or_insert_with(|| Arc::new(OnceCellState::new()))
            .clone()
    }

    fn notify_all(&self) {
        let cells: Vec<Arc<OnceCellState>> = {
            let map = self.cells.lock().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        for c in cells {
            c.cv.notify_all();
        }
    }
}

struct VirtualDirState {
    entries: Vec<(String, u8)>,
    idx: usize,
    dirent_buf: u64,
}

struct MiscStateInner {
    stack_chk_guard_addr: u64,
    atexit_handlers: Vec<(u64, u64, u64)>,
    guards: HashMap<u64, u8, PtrFxBuildHasher<3>>,
    locale_dummy: u64,
    lconv_dummy: u64,
    time_buf: u64,
    log_buffer: Vec<String>,
    main_stack_base: u64,
    main_stack_size: u64,
    thread_stacks: HashMap<u64, (u64, u64), FxBuildHasher>,
    pthread_attrs: HashMap<u64, (u64, u64), PtrFxBuildHasher<3>>,
    virtual_dirs: HashMap<u64, VirtualDirState, PtrFxBuildHasher<3>>,
    safepoints: Option<Arc<SafepointRegistry>>,
}

struct MiscState {
    inner: Mutex<MiscStateInner>,
}

impl MiscState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(MiscStateInner {
                stack_chk_guard_addr: 0,
                atexit_handlers: Vec::new(),
                guards: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                locale_dummy: 0,
                lconv_dummy: 0,
                time_buf: 0,
                log_buffer: Vec::new(),
                main_stack_base: 0,
                main_stack_size: 0,
                thread_stacks: HashMap::with_hasher(FxBuildHasher),
                pthread_attrs: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                virtual_dirs: HashMap::with_hasher(PtrFxBuildHasher::<3>),
                safepoints: None,
            }),
        }
    }
}

/// Core POSIX runtime backing ELF64 Android Bionic and Mach-O 64 Darwin ARM64 guests.
///
/// Thread-safe (`Send + Sync`): all shared tables use fine-grained leaf locks so
/// multiple vCPU threads can invoke [`Self::dispatch_stub_for_thread`] concurrently.
pub struct PosixCoreRuntime {
    profile: AbiProfile,
    guest_root: Option<PathBuf>,
    extra_roots: Vec<PathBuf>,
    fds: FdTable,
    sync: SyncTable,
    tls_keys: TlsKeyTable,
    signals: SignalTable,
    once_table: OnceTable,
    misc: MiscState,
    start_instant: Instant,
    active_threads: AtomicUsize,
    shutdown: AtomicBool,
    default_thread: Mutex<ThreadExecContext>,
}

impl PosixCoreRuntime {
    pub fn new(profile_kind: AbiProfileKind, guest_root: Option<PathBuf>) -> Self {
        let canonical_root = guest_root.and_then(|p| p.canonicalize().ok());
        let extra_roots = load_env_extra_roots();
        Self {
            profile: AbiProfile::for_kind(profile_kind),
            guest_root: canonical_root,
            extra_roots,
            fds: FdTable::new(),
            sync: SyncTable::new(),
            tls_keys: TlsKeyTable::new(),
            signals: SignalTable::new(),
            once_table: OnceTable::new(),
            misc: MiscState::new(),
            start_instant: Instant::now(),
            active_threads: AtomicUsize::new(1),
            shutdown: AtomicBool::new(false),
            default_thread: Mutex::new(ThreadExecContext::new(1)),
        }
    }

    /// Register an additional host directory root that guest absolute paths may access
    /// (for example `Application.persistentDataPath`). Non-absolute or filesystem-root
    /// paths are ignored to preserve confinement.
    pub fn add_extra_root(&mut self, root: PathBuf) {
        if root.is_absolute() && root.parent().is_some() {
            self.extra_roots.push(root);
        }
    }

    pub fn notify_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        self.sync.notify_all();
        self.once_table.notify_all();
    }

    pub fn release_mutexes_owned_by(&self, tid: u64) {
        self.sync.release_owned_by(tid);
    }

    pub fn active_thread_count(&self) -> usize {
        self.active_threads.load(Ordering::Acquire)
    }

    pub fn inc_active_threads(&self) {
        self.active_threads.fetch_add(1, Ordering::AcqRel);
    }

    pub fn dec_active_threads(&self) {
        self.active_threads.fetch_sub(1, Ordering::AcqRel);
    }

    /// Returns a stable raw pointer to `tid`'s contiguous inline TLS slot row and its
    /// slot count (`TLS_INLINE_KEYS`), or `(null, 0)` when `tid >= TLS_INLINE_THREADS`.
    /// The returned pointer remains valid for the lifetime of this `PosixCoreRuntime`.
    #[inline]
    pub fn tls_thread_row_ptr(&self, tid: u32) -> (*const AtomicU64, usize) {
        self.tls_keys.thread_row_ptr(tid)
    }

    pub fn signal_handler(&self, sig: i32) -> Option<u64> {
        self.signals.get(sig)
    }

    pub fn set_signal_handler(&self, sig: i32, handler: u64) -> u64 {
        self.signals.set(sig, handler)
    }

    pub fn signal_action(&self, sig: i32) -> SignalAction {
        self.signals.get_action(sig)
    }

    pub fn set_signal_action(&self, sig: i32, action: SignalAction) -> SignalAction {
        self.signals.set_action(sig, action)
    }

    pub fn set_safepoints(&self, reg: Arc<SafepointRegistry>) {
        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.safepoints = Some(reg);
    }

    pub fn register_thread_stack(&self, tid: u64, base: u64, size: u64) {
        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.thread_stacks.insert(tid, (base, size));
    }

    pub fn unregister_thread_stack(&self, tid: u64) {
        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.thread_stacks.remove(&tid);
    }

    pub fn thread_stack(&self, tid: u64) -> Option<(u64, u64)> {
        let m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.thread_stacks.get(&tid).copied()
    }

    pub fn set_main_stack(&self, base: u64, size: u64) {
        {
            let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
            m.main_stack_base = base;
            m.main_stack_size = size;
            m.thread_stacks.insert(1, (base, size));
        }
        let mut dt = self.default_thread.lock().unwrap_or_else(|e| e.into_inner());
        dt.stack_base = base;
        dt.stack_size = size;
    }

    pub fn main_stack(&self) -> (u64, u64) {
        let m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        (m.main_stack_base, m.main_stack_size)
    }

    pub fn set_errno_for_thread(
        &self,
        mem: &GuestMemory,
        tctx: &mut ThreadExecContext,
        val: i32,
    ) {
        self.set_errno(mem, tctx, val);
    }

    fn send_signal_to_tid(
        &self,
        target_tid: u64,
        sig: i32,
        tctx: &ThreadExecContext,
    ) -> Result<(), i32> {
        let max_sig = match self.profile.kind {
            AbiProfileKind::AndroidBionic => 64,
            AbiProfileKind::DarwinArm64 => 32,
        };
        if sig < 0 || sig > max_sig {
            return Err(self.profile.einval);
        }
        let sps = self
            .misc
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .safepoints
            .clone();
        let ok = if let Some(sps) = sps {
            if sig == 0 {
                sps.is_live(target_tid)
            } else {
                sps.request_signal(target_tid, sig)
            }
        } else {
            target_tid == tctx.tid
        };
        if ok {
            Ok(())
        } else {
            Err(POSIX_ESRCH)
        }
    }

    /// Read a guest `sigset_t` according to the active ABI profile (64-bit Bionic, 32-bit Darwin).
    pub fn read_guest_sigset(&self, mem: &GuestMemory, addr: u64) -> u64 {
        if addr == 0 {
            return 0;
        }
        match self.profile.kind {
            AbiProfileKind::AndroidBionic => mem.read_u64(addr).unwrap_or(0),
            AbiProfileKind::DarwinArm64 => mem.read_u32(addr).unwrap_or(0) as u64,
        }
    }

    /// Write a guest `sigset_t` according to the active ABI profile.
    pub fn write_guest_sigset(&self, mem: &GuestMemory, addr: u64, mask: u64) {
        if addr == 0 {
            return;
        }
        match self.profile.kind {
            AbiProfileKind::AndroidBionic => {
                let _ = mem.write_u64(addr, mask);
            }
            AbiProfileKind::DarwinArm64 => {
                let _ = mem.write_u32(addr, mask as u32);
            }
        }
    }

    /// Phase 1 of cooperative `pthread_cond_wait` / `pthread_cond_timedwait`:
    /// atomically snapshots the condition sequence and unlocks `mtx_addr`.
    pub fn cond_begin_wait(&self, cond_addr: u64, mtx_addr: u64) -> (u64, u32) {
        let cond = self.sync.get_or_create_cond(cond_addr, 0);
        let mtx = self.sync.get_or_create_mutex(mtx_addr);
        cond.begin_wait(&mtx)
    }

    /// Compute an absolute wait deadline for `pthread_cond_timedwait`.
    pub fn cond_abs_deadline(&self, cond_addr: u64, mem: &GuestMemory, ts_addr: u64) -> Instant {
        let cond = self.sync.get_or_create_cond(cond_addr, 0);
        let clk = cond.clock_id.load(Ordering::Acquire);
        let timeout = read_abs_timeout_duration(
            mem,
            ts_addr,
            clk == self.profile.clock_monotonic,
            self.start_instant,
        );
        Instant::now() + timeout
    }

    /// Phase 2 of cooperative `pthread_cond_wait` / `pthread_cond_timedwait`:
    /// waits on `cond_addr` while NOT holding the mutex; returns `SignalPending`
    /// immediately if a deliverable guest signal arrives.
    pub fn cond_wait_step(
        &self,
        cond_addr: u64,
        start_seq: u64,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
        deadline: Option<Instant>,
    ) -> CondWaitStep {
        let cond = self.sync.get_or_create_cond(cond_addr, 0);
        cond.wait_step(start_seq, sp, regs, deadline, &self.shutdown)
    }

    /// Phase 3 of cooperative `pthread_cond_wait` / `pthread_cond_timedwait`:
    /// re-acquires `mtx_addr` with `saved_rec`, returning `false` if interrupted by a
    /// deliverable guest signal before acquiring.
    pub fn mutex_relock_step(
        &self,
        mtx_addr: u64,
        tid: u64,
        saved_rec: u32,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
    ) -> bool {
        if self.shutdown.load(Ordering::Acquire) {
            return true;
        }
        let mtx = self.sync.get_or_create_mutex(mtx_addr);
        mtx.relock_step(tid, saved_rec, sp, regs, &self.shutdown)
    }

    pub fn once_is_done(&self, once_ctrl: u64) -> bool {
        let cell = self.once_table.get_or_create(once_ctrl);
        let st = *cell.state.lock().unwrap_or_else(|e| e.into_inner());
        st == 2
    }

    pub fn begin_once(
        &self,
        once_ctrl: u64,
        sp: Option<&VcpuSafepoint>,
        regs: &[u64; 32],
    ) -> OnceAction {
        let cell = self.once_table.get_or_create(once_ctrl);
        let mut st = cell.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match *st {
                2 => return OnceAction::AlreadyDone,
                1 => {
                    let _guard = SafepointGuard::enter(sp, regs);
                    let _cv_guard = WaitCvGuard::enter(sp, &cell.cv);
                    while *st == 1 {
                        if self.shutdown.load(Ordering::Acquire) {
                            return OnceAction::AlreadyDone;
                        }
                        if let Some(s) = sp {
                            if s.pending_signal_relaxed() != 0 {
                                return OnceAction::Interrupted;
                            }
                            let (next, _) = cell
                                .cv
                                .wait_timeout(st, Duration::from_millis(2))
                                .unwrap_or_else(|e| e.into_inner());
                            st = next;
                            if self.shutdown.load(Ordering::Acquire) {
                                return OnceAction::AlreadyDone;
                            }
                            if *st == 1 && s.pending_signal_relaxed() != 0 {
                                return OnceAction::Interrupted;
                            }
                        } else {
                            st = cell.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                }
                _ => {
                    *st = 1;
                    return OnceAction::RunInit;
                }
            }
        }
    }

    pub fn finish_once(&self, once_ctrl: u64, mem: &GuestMemory) {
        let _ = mem.write_u32(once_ctrl, 1);
        let cell = self.once_table.get_or_create(once_ctrl);
        let mut st = cell.state.lock().unwrap_or_else(|e| e.into_inner());
        *st = 2;
        cell.cv.notify_all();
    }

    pub fn abort_once(&self, once_ctrl: u64) {
        let cell = self.once_table.get_or_create(once_ctrl);
        let mut st = cell.state.lock().unwrap_or_else(|e| e.into_inner());
        if *st == 1 {
            *st = 0;
            cell.cv.notify_all();
        }
    }

    pub fn mark_once_done(&self, once_ctrl: u64, mem: &GuestMemory) {
        self.finish_once(once_ctrl, mem);
    }

    pub fn profile(&self) -> &AbiProfile {
        &self.profile
    }

    /// Snapshot of output written to stdout/stderr or log APIs.
    pub fn log_buffer(&self) -> Vec<String> {
        let m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        m.log_buffer.clone()
    }

    /// Allocate and initialize guest TLS for a thread, returning `(tls_base, tls_static_addr)`.
    pub fn init_tls_for_thread(
        &self,
        mem: &GuestMemory,
        img: &LoadedImage,
    ) -> Result<(u64, u64), String> {
        let (tpl_data, tpl_memsz, tpl_align) = match &img.tls_template {
            Some(t) => (
                t.data.as_slice(),
                t.mem_size.max(t.data.len() as u64),
                t.align.max(8),
            ),
            None => (&[][..], 0u64, 16u64),
        };

        match img.kind {
            BinaryKind::Elf64Arm64 => {
                let data_off = align_up(ELF_TCB_SIZE, tpl_align);
                let total = data_off.saturating_add(tpl_memsz).max(64);
                let tcb = mem.alloc(total, tpl_align.max(16))?;
                let zeros = vec![0u8; total as usize];
                mem.write_bytes(tcb, &zeros)?;
                if !tpl_data.is_empty() {
                    mem.write_bytes(tcb + data_off, tpl_data)?;
                }
                Ok((tcb, tcb + data_off))
            }
            _ => {
                let total = tpl_memsz.max(64);
                let buf = mem.alloc(total, tpl_align.max(16))?;
                let zeros = vec![0u8; total as usize];
                mem.write_bytes(buf, &zeros)?;
                if !tpl_data.is_empty() {
                    mem.write_bytes(buf, tpl_data)?;
                }
                Ok((buf, buf))
            }
        }
    }

    /// Backward-compatible single-thread TLS initializer returning `tpidr_el0`.
    pub fn init_tls(&mut self, mem: &mut GuestMemory, img: &LoadedImage) -> Result<u64, String> {
        let (base, static_addr) = self.init_tls_for_thread(mem, img)?;
        let dt = self.default_thread.get_mut().unwrap_or_else(|e| e.into_inner());
        dt.tls_base = base;
        dt.tls_static_addr = static_addr;
        Ok(base)
    }

    fn ensure_errno_addr(&self, mem: &GuestMemory, tctx: &mut ThreadExecContext) -> Result<u64, String> {
        if tctx.errno_addr == 0 {
            let addr = mem.alloc(8, 8)?;
            mem.write_u32(addr, tctx.errno_val as u32)?;
            tctx.errno_addr = addr;
        }
        Ok(tctx.errno_addr)
    }

    fn set_errno(&self, mem: &GuestMemory, tctx: &mut ThreadExecContext, val: i32) {
        tctx.errno_val = val;
        if let Ok(addr) = self.ensure_errno_addr(mem, tctx) {
            let _ = mem.write_u32(addr, val as u32);
        }
    }

    fn ensure_stack_guard(&self, mem: &GuestMemory) -> Result<u64, String> {
        {
            let m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
            if m.stack_chk_guard_addr != 0 {
                return Ok(m.stack_chk_guard_addr);
            }
        }
        let addr = mem.alloc(8, 8)?;
        mem.write_u64(addr, STACK_CHK_CANARY)?;
        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
        if m.stack_chk_guard_addr == 0 {
            m.stack_chk_guard_addr = addr;
            Ok(addr)
        } else {
            let existing = m.stack_chk_guard_addr;
            drop(m);
            let _ = mem.free(addr);
            Ok(existing)
        }
    }

    /// Normalize Darwin / fortified symbol aliases into canonical POSIX names.
    #[inline]
    fn canonical_symbol<'a>(symbol: &'a str) -> &'a str {
        let bytes = symbol.as_bytes();
        let s = match bytes.iter().position(|&b| b == b'$') {
            Some(pos) => &symbol[..pos],
            None => symbol,
        };
        let sb = s.as_bytes();
        if sb.len() >= 2 && sb[0] == b'_' && sb[1] == b'_' {
            if sb.len() >= 3 && sb[2] == b'_' {
                match &sb[3..] {
                    b"error" => return "__error",
                    b"stack_chk_fail" => return "__stack_chk_fail",
                    b"stack_chk_guard" => return "__stack_chk_guard",
                    b"memcpy_chk" => return "memcpy",
                    b"memmove_chk" => return "memmove",
                    b"memset_chk" => return "memset",
                    b"strlen_chk" => return "strlen",
                    b"strcpy_chk" => return "strcpy",
                    b"strncpy_chk" => return "strncpy",
                    b"strcat_chk" => return "strcat",
                    b"snprintf_chk" => return "__snprintf_chk",
                    b"cxa_atexit" => return "__cxa_atexit",
                    b"cxa_finalize" => return "__cxa_finalize",
                    b"cxa_guard_acquire" => return "__cxa_guard_acquire",
                    b"cxa_guard_release" => return "__cxa_guard_release",
                    b"cxa_guard_abort" => return "__cxa_guard_abort",
                    _ => {}
                }
            }
            return match sb {
                b"__memcpy_chk" => "memcpy",
                b"__memmove_chk" => "memmove",
                b"__memset_chk" => "memset",
                b"__strlen_chk" => "strlen",
                b"__strcpy_chk" => "strcpy",
                b"__strncpy_chk" => "strncpy",
                b"__strcat_chk" => "strcat",
                _ => s,
            };
        }
        if sb == b"_tlv_bootstrap" {
            return "__tlv_bootstrap";
        }
        s
    }

    /// Backward-compatible single-thread dispatcher.
    pub fn dispatch_stub(
        &mut self,
        symbol: &str,
        cpu: &mut IrCpuState,
        mem: &mut GuestMemory,
        img: &LoadedImage,
    ) -> StubResult {
        let mut tctx = self
            .default_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let res = self.dispatch_stub_for_thread(symbol, cpu, mem, img, &mut tctx);
        *self
            .default_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = tctx;
        res
    }

    #[inline]
    fn with_cached_mutex<R>(
        &self,
        addr: u64,
        cache: &mut ThreadMutexCache,
        f: impl FnOnce(&GuestMutex) -> R,
    ) -> R {
        let gen = self.sync.mutex_gen.load(Ordering::Acquire);
        let slot = ThreadMutexCache::slot(addr);
        if cache.gen == gen {
            if let (cached_addr, Some(ref mtx)) = cache.entries[slot] {
                if cached_addr == addr {
                    return f(mtx);
                }
            }
        }
        self.with_cached_mutex_miss(addr, cache, slot, f)
    }

    #[cold]
    #[inline(never)]
    fn with_cached_mutex_miss<R>(
        &self,
        addr: u64,
        cache: &mut ThreadMutexCache,
        slot: usize,
        f: impl FnOnce(&GuestMutex) -> R,
    ) -> R {
        let (mtx, gen) = self.sync.get_or_create_mutex_with_gen(addr);
        if cache.gen != gen {
            cache.clear(gen);
        }
        let res = f(&mtx);
        cache.entries[slot] = (addr, Some(mtx));
        res
    }

    /// Typed fast path for `pthread_getspecific(key)` (zero string dispatch, zero `IrCpuState`).
    #[inline]
    pub fn fast_pthread_getspecific(&self, key: u64, tid: u64) -> u64 {
        self.tls_keys.get(key, tid)
    }

    /// Typed fast path for `pthread_setspecific(key, val)`.
    #[inline]
    pub fn fast_pthread_setspecific(&self, key: u64, tid: u64, val: u64) {
        self.tls_keys.set(key, tid, val);
    }

    /// Typed fast path for `pthread_mutex_lock(mtx)`.
    /// Returns `true` on lock acquisition (or shutdown) and `false` if interrupted by a
    /// deliverable guest signal (caller must deliver pending signals and retry).
    #[inline]
    pub fn fast_pthread_mutex_lock(
        &self,
        addr: u64,
        tctx: &mut ThreadExecContext,
        regs: &[u64; 32],
    ) -> bool {
        let tid = tctx.tid;
        let sp = tctx.safepoint.as_deref();
        self.with_cached_mutex(addr, &mut tctx.mutex_cache, |mtx| {
            mtx.lock(tid, sp, regs, &self.shutdown)
        })
    }

    /// Typed fast path for `pthread_mutex_unlock(mtx)`.
    #[inline]
    pub fn fast_pthread_mutex_unlock(&self, addr: u64, tctx: &mut ThreadExecContext) {
        let tid = tctx.tid;
        self.with_cached_mutex(addr, &mut tctx.mutex_cache, |mtx| {
            mtx.unlock(tid);
        });
    }

    /// Typed fast path for `pthread_mutex_trylock(mtx)`.
    /// Returns `0` on acquisition or `EBUSY` otherwise.
    #[inline]
    pub fn fast_pthread_mutex_trylock(&self, addr: u64, tctx: &mut ThreadExecContext) -> u64 {
        let tid = tctx.tid;
        let recursive_val = match self.profile.kind {
            AbiProfileKind::AndroidBionic => PTHREAD_MUTEX_RECURSIVE_LINUX,
            AbiProfileKind::DarwinArm64 => PTHREAD_MUTEX_RECURSIVE_DARWIN,
        };
        let ok = self.with_cached_mutex(addr, &mut tctx.mutex_cache, |mtx| {
            mtx.trylock(tid, recursive_val)
        });
        if ok {
            0
        } else {
            self.profile.ebusy as u64
        }
    }

    /// Typed fast path for `malloc(size)`.
    #[inline]
    pub fn fast_malloc(&self, mem: &GuestMemory, tctx: &mut ThreadExecContext, size: u64) -> u64 {
        match mem.alloc(size.max(1), 16) {
            Ok(ptr) => ptr,
            Err(_) => {
                self.set_errno(mem, tctx, self.profile.enomem);
                0
            }
        }
    }

    /// Typed fast path for `free(ptr)`.
    #[inline]
    pub fn fast_free(&self, mem: &GuestMemory, ptr: u64) -> u64 {
        if ptr != 0 {
            let _ = mem.free(ptr);
        }
        0
    }

    /// Typed fast path for `calloc(nmemb, size)`.
    #[inline]
    pub fn fast_calloc(
        &self,
        mem: &GuestMemory,
        tctx: &mut ThreadExecContext,
        nmemb: u64,
        size: u64,
    ) -> u64 {
        let total = match nmemb.checked_mul(size) {
            Some(t) => t,
            None => {
                self.set_errno(mem, tctx, self.profile.enomem);
                return 0;
            }
        };
        match mem.alloc(total.max(1), 16) {
            Ok(ptr) => {
                if total > 0 {
                    self.fast_memset(mem, ptr, 0, total as usize);
                }
                ptr
            }
            Err(_) => {
                self.set_errno(mem, tctx, self.profile.enomem);
                0
            }
        }
    }

    /// Typed fast path for `realloc(ptr, size)`.
    #[inline]
    pub fn fast_realloc(
        &self,
        mem: &GuestMemory,
        tctx: &mut ThreadExecContext,
        ptr: u64,
        size: u64,
    ) -> u64 {
        if ptr == 0 {
            return self.fast_malloc(mem, tctx, size);
        }
        if size == 0 {
            let _ = mem.free(ptr);
            return 0;
        }
        let old_size = mem.size_of_alloc(ptr).unwrap_or(0);
        match mem.alloc(size, 16) {
            Ok(new_ptr) => {
                let copy_len = old_size.min(size) as usize;
                if copy_len > 0 {
                    self.fast_memcpy(mem, new_ptr, ptr, copy_len);
                }
                let _ = mem.free(ptr);
                new_ptr
            }
            Err(_) => {
                self.set_errno(mem, tctx, self.profile.enomem);
                0
            }
        }
    }

    /// Typed fast path for `memcpy(dst, src, n)` and `memmove(dst, src, n)`.
    /// Uses direct flat-arena `ptr::copy` on single-page copies and falls back to
    /// `GuestMemory::copy_within_guest` for multi-page or sparse ranges.
    #[inline]
    pub fn fast_memcpy(&self, mem: &GuestMemory, dst: u64, src: u64, n: usize) -> u64 {
        if n == 0 || dst == src {
            return dst;
        }
        let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
        if flat_size > 0 && src < flat_size && dst < flat_size {
            let off_s = (src & (PAGE_SIZE - 1)) as usize;
            let off_d = (dst & (PAGE_SIZE - 1)) as usize;
            if n <= PAGE_SIZE as usize - off_s && n <= PAGE_SIZE as usize - off_d {
                // SAFETY: `src < flat_size` and `dst < flat_size` keep `(addr >> 12)` in
                // bounds of `flat_perm`, and READ/WRITE perms guarantee valid host pages.
                let (ps, pd) = unsafe {
                    let ps = std::sync::atomic::AtomicU8::from_ptr(
                        flat_perm.add((src >> 12) as usize) as *mut u8,
                    )
                    .load(Ordering::Acquire);
                    let pd = std::sync::atomic::AtomicU8::from_ptr(
                        flat_perm.add((dst >> 12) as usize) as *mut u8,
                    )
                    .load(Ordering::Acquire);
                    (ps, pd)
                };
                if (ps & Perm::READ.0) != 0 && (pd & Perm::WRITE.0) != 0 {
                    unsafe {
                        std::ptr::copy(
                            flat_base.add(src as usize),
                            flat_base.add(dst as usize),
                            n,
                        );
                    }
                    return dst;
                }
            }
        }
        let _ = mem.copy_within_guest(dst, src, n);
        dst
    }

    /// Typed fast path for `memset(dst, byte, n)`.
    #[inline]
    pub fn fast_memset(&self, mem: &GuestMemory, dst: u64, byte: u8, n: usize) -> u64 {
        if n == 0 {
            return dst;
        }
        let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
        if flat_size > 0 && dst < flat_size {
            let off = (dst & (PAGE_SIZE - 1)) as usize;
            if n <= PAGE_SIZE as usize - off {
                // SAFETY: `dst < flat_size` keeps `(dst >> 12)` in bounds of `flat_perm`,
                // and WRITE perm guarantees a writable host page.
                let pd = unsafe {
                    std::sync::atomic::AtomicU8::from_ptr(
                        flat_perm.add((dst >> 12) as usize) as *mut u8,
                    )
                    .load(Ordering::Acquire)
                };
                if (pd & Perm::WRITE.0) != 0 {
                    unsafe {
                        std::ptr::write_bytes(flat_base.add(dst as usize), byte, n);
                    }
                    return dst;
                }
            }
        }
        let _ = mem.fill_guest(dst, byte, n);
        dst
    }

    /// Typed fast path for `memcmp(a, b, n)`.
    #[inline]
    pub fn fast_memcmp(&self, mem: &GuestMemory, a: u64, b: u64, n: usize) -> u64 {
        if n == 0 || a == b {
            return 0;
        }
        let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
        if flat_size > 0 && a < flat_size && b < flat_size {
            let off_a = (a & (PAGE_SIZE - 1)) as usize;
            let off_b = (b & (PAGE_SIZE - 1)) as usize;
            if n <= PAGE_SIZE as usize - off_a && n <= PAGE_SIZE as usize - off_b {
                // SAFETY: `a < flat_size` and `b < flat_size` keep `(addr >> 12)` in
                // bounds of `flat_perm`, and READ perms guarantee readable host pages.
                let (pa, pb) = unsafe {
                    let pa = std::sync::atomic::AtomicU8::from_ptr(
                        flat_perm.add((a >> 12) as usize) as *mut u8,
                    )
                    .load(Ordering::Acquire);
                    let pb = std::sync::atomic::AtomicU8::from_ptr(
                        flat_perm.add((b >> 12) as usize) as *mut u8,
                    )
                    .load(Ordering::Acquire);
                    (pa, pb)
                };
                if (pa & Perm::READ.0) != 0 && (pb & Perm::READ.0) != 0 {
                    #[cfg(unix)]
                    {
                        let r = unsafe {
                            libc::memcmp(
                                flat_base.add(a as usize) as *const libc::c_void,
                                flat_base.add(b as usize) as *const libc::c_void,
                                n,
                            )
                        };
                        return if r < 0 {
                            (-1i64) as u64
                        } else if r > 0 {
                            1
                        } else {
                            0
                        };
                    }
                    #[cfg(not(unix))]
                    {
                        let (sa, sb) = unsafe {
                            (
                                std::slice::from_raw_parts(flat_base.add(a as usize), n),
                                std::slice::from_raw_parts(flat_base.add(b as usize), n),
                            )
                        };
                        return ord_to_c_int(sa.cmp(sb));
                    }
                }
            }
        }
        let ord = mem
            .compare_guest(a, b, n)
            .unwrap_or(std::cmp::Ordering::Equal);
        ord_to_c_int(ord)
    }

    /// Typed fast path for `strlen(s)`.
    #[inline]
    pub fn fast_strlen(&self, mem: &GuestMemory, s: u64) -> u64 {
        if s == 0 {
            return 0;
        }
        const MAX_LEN: usize = 1 << 20;
        let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
        if flat_size > 0 && s < flat_size {
            // SAFETY: `s < flat_size` keeps `(s >> 12)` in bounds of `flat_perm`, and
            // READ perm guarantees a readable host page up to the page boundary.
            let perm = unsafe {
                std::sync::atomic::AtomicU8::from_ptr(flat_perm.add((s >> 12) as usize) as *mut u8)
                    .load(Ordering::Acquire)
            };
            if (perm & Perm::READ.0) != 0 {
                let off = (s & (PAGE_SIZE - 1)) as usize;
                let chunk = (PAGE_SIZE as usize - off).min(MAX_LEN);
                let ptr = unsafe { flat_base.add(s as usize) };
                #[cfg(unix)]
                {
                    let hit = unsafe { libc::memchr(ptr as *const libc::c_void, 0, chunk) };
                    if !hit.is_null() {
                        return ((hit as usize) - (ptr as usize)) as u64;
                    }
                }
                #[cfg(not(unix))]
                {
                    let slice = unsafe { std::slice::from_raw_parts(ptr, chunk) };
                    if let Some(pos) = slice.iter().position(|&b| b == 0) {
                        return pos as u64;
                    }
                }
            }
        }
        mem.cstr_len_guest(s, MAX_LEN).unwrap_or(0) as u64
    }

    /// Typed fast path for `strcmp(a, b)`.
    #[inline]
    pub fn fast_strcmp(&self, mem: &GuestMemory, a: u64, b: u64) -> u64 {
        ord_to_c_int(compare_cstr_guest(mem, a, b, 1 << 20))
    }

    /// Typed fast path for `strncmp(a, b, n)`.
    #[inline]
    pub fn fast_strncmp(&self, mem: &GuestMemory, a: u64, b: u64, n: usize) -> u64 {
        ord_to_c_int(compare_cstr_guest(mem, a, b, n))
    }

    /// Thread-safe POSIX stub dispatcher usable concurrently from multiple vCPU threads.
    pub fn dispatch_stub_for_thread(
        &self,
        symbol: &str,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        img: &LoadedImage,
        tctx: &mut ThreadExecContext,
    ) -> StubResult {
        let x0 = cpu.gpr[0];
        let x1 = cpu.gpr[1];
        let x2 = cpu.gpr[2];
        // Fast path: match high-frequency exact symbols on raw bytes to avoid
        // `CharSearcher`, symbol normalization, and trace checks.
        match symbol.as_bytes() {
            b"pthread_getspecific" => {
                return StubResult::Return(self.fast_pthread_getspecific(x0, tctx.tid));
            }
            b"pthread_setspecific" => {
                self.fast_pthread_setspecific(x0, tctx.tid, x1);
                return StubResult::Return(0);
            }
            b"pthread_mutex_lock" => {
                if !self.fast_pthread_mutex_lock(x0, tctx, &cpu.gpr) {
                    return StubResult::Interrupted;
                }
                return StubResult::Return(0);
            }
            b"pthread_mutex_unlock" => {
                self.fast_pthread_mutex_unlock(x0, tctx);
                return StubResult::Return(0);
            }
            b"pthread_mutex_trylock" => {
                return StubResult::Return(self.fast_pthread_mutex_trylock(x0, tctx));
            }
            b"malloc" => return StubResult::Return(self.fast_malloc(mem, tctx, x0)),
            b"calloc" => return StubResult::Return(self.fast_calloc(mem, tctx, x0, x1)),
            b"realloc" => return StubResult::Return(self.fast_realloc(mem, tctx, x0, x1)),
            b"free" => return StubResult::Return(self.fast_free(mem, x0)),
            b"memcpy" | b"memmove" => {
                return StubResult::Return(self.fast_memcpy(mem, x0, x1, x2 as usize));
            }
            b"memset" => {
                return StubResult::Return(self.fast_memset(mem, x0, x1 as u8, x2 as usize));
            }
            b"memcmp" => {
                return StubResult::Return(self.fast_memcmp(mem, x0, x1, x2 as usize));
            }
            b"strlen" => return StubResult::Return(self.fast_strlen(mem, x0)),
            b"strcmp" => return StubResult::Return(self.fast_strcmp(mem, x0, x1)),
            b"strncmp" => return StubResult::Return(self.fast_strncmp(mem, x0, x1, x2 as usize)),
            _ => {}
        }

        let sym = Self::canonical_symbol(symbol);
        let x3 = cpu.gpr[3];
        let x4 = cpu.gpr[4];
        let x5 = cpu.gpr[5];

        let res = self.dispatch_stub_inner(sym, symbol, cpu, mem, img, tctx);
        if trace_fs_enabled() {
            match sym {
                "open" | "open64" | "__open_2" | "access" | "stat" | "stat64" | "lstat"
                | "lstat64" | "fopen" | "fopen64" | "mkdir" | "rmdir" | "unlink" | "remove"
                | "opendir" => {
                    let b = read_cstr_bytes(mem, x0, 512);
                    let p = String::from_utf8_lossy(&b);
                    eprintln!("[WIRE-FS] t={} {sym}(\"{p}\") -> {res:?}", tctx.tid);
                }
                "openat" | "openat64" | "__openat_2" | "fstatat" | "fstatat64" | "faccessat"
                | "mkdirat" | "unlinkat" => {
                    let b = read_cstr_bytes(mem, x1, 512);
                    let p = String::from_utf8_lossy(&b);
                    eprintln!(
                        "[WIRE-FS] t={} {sym}(dirfd={}, \"{p}\") -> {res:?}",
                        tctx.tid, x0 as i32
                    );
                }
                "rename" => {
                    let b0 = read_cstr_bytes(mem, x0, 512);
                    let b1 = read_cstr_bytes(mem, x1, 512);
                    eprintln!(
                        "[WIRE-FS] t={} rename(\"{}\", \"{}\") -> {res:?}",
                        tctx.tid,
                        String::from_utf8_lossy(&b0),
                        String::from_utf8_lossy(&b1),
                    );
                }
                "renameat" => {
                    let b0 = read_cstr_bytes(mem, x1, 512);
                    let b1 = read_cstr_bytes(mem, x3, 512);
                    eprintln!(
                        "[WIRE-FS] t={} renameat(oldfd={}, \"{}\", newfd={}, \"{}\") -> {res:?}",
                        tctx.tid,
                        x0 as i32,
                        String::from_utf8_lossy(&b0),
                        x2 as i32,
                        String::from_utf8_lossy(&b1),
                    );
                }
                "fstat" | "fstat64" => eprintln!("[WIRE-FS] t={} {sym}(fd={}) -> {res:?}", tctx.tid, x0 as i32),
                "mmap" | "mmap64" => eprintln!(
                    "[WIRE-FS] t={} {sym}(addr={x0:#x}, len={x1:#x}, prot={x2:#x}, flags={x3:#x}, fd={}, off={:#x}) -> {res:?}",
                    tctx.tid, x4 as i32, x5
                ),
                "dlsym" => {
                    let b = read_cstr_bytes(mem, x1, 256);
                    let n = String::from_utf8_lossy(&b);
                    eprintln!("[WIRE-FS] t={} dlsym(\"{n}\") -> {res:?}", tctx.tid);
                }
                "dlopen" => {
                    let b = read_cstr_bytes(mem, x0, 256);
                    let n = String::from_utf8_lossy(&b);
                    eprintln!("[WIRE-FS] t={} dlopen(\"{n}\") -> {res:?}", tctx.tid);
                }
                "fwrite" | "fprintf" | "vfprintf" => {
                    eprintln!("[WIRE-FS] t={} {sym}(x0={x0:#x}, x1={x1:#x}, x2={x2:#x}, x3={x3:#x}) -> {res:?}", tctx.tid);
                }
                "pthread_create" | "sem_init" | "mprotect" | "syscall" | "dup" | "dup2"
                | "fcntl" => {
                    eprintln!("[WIRE-FS] t={} {sym}(x0={x0:#x}, x1={x1:#x}, x2={x2:#x}) -> {res:?}", tctx.tid);
                }
                _ => {}
            }
        }
        res
    }

    fn dispatch_stub_inner(
        &self,
        sym: &str,
        symbol: &str,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        img: &LoadedImage,
        tctx: &mut ThreadExecContext,
    ) -> StubResult {
        let x0 = cpu.gpr[0];
        let x1 = cpu.gpr[1];
        let x2 = cpu.gpr[2];
        let x3 = cpu.gpr[3];
        let x4 = cpu.gpr[4];
        let x5 = cpu.gpr[5];

        match sym {
            // ---------------- Memory / Heap ----------------
            "malloc" | "_Znwm" | "_Znam" | "_ZnwmSt11align_val_t" => {
                match mem.alloc(x0.max(1), 16) {
                    Ok(ptr) => StubResult::Return(ptr),
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        StubResult::Return(0)
                    }
                }
            }
            "calloc" => {
                let total = match x0.checked_mul(x1) {
                    Some(t) => t,
                    None => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        return StubResult::Return(0);
                    }
                };
                match mem.alloc(total.max(1), 16) {
                    Ok(ptr) => {
                        if total > 0 {
                            let _ = mem.fill_guest(ptr, 0, total as usize);
                        }
                        StubResult::Return(ptr)
                    }
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        StubResult::Return(0)
                    }
                }
            }
            "realloc" => {
                if x0 == 0 {
                    return match mem.alloc(x1.max(1), 16) {
                        Ok(ptr) => StubResult::Return(ptr),
                        Err(_) => {
                            self.set_errno(mem, tctx, self.profile.enomem);
                            StubResult::Return(0)
                        }
                    };
                }
                if x1 == 0 {
                    let _ = mem.free(x0);
                    return StubResult::Return(0);
                }
                let old_size = mem.size_of_alloc(x0).unwrap_or(0);
                match mem.alloc(x1, 16) {
                    Ok(new_ptr) => {
                        let copy_len = old_size.min(x1) as usize;
                        if copy_len > 0 {
                            let _ = mem.copy_within_guest(new_ptr, x0, copy_len);
                        }
                        let _ = mem.free(x0);
                        StubResult::Return(new_ptr)
                    }
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        StubResult::Return(0)
                    }
                }
            }
            "free" | "_ZdlPv" | "_ZdaPv" | "_ZdlPvm" | "_ZdaPvm" => {
                if x0 != 0 {
                    let _ = mem.free(x0);
                }
                StubResult::Return(0)
            }
            "posix_memalign" => {
                let align = x1;
                if align < 8 || !align.is_power_of_two() || (align % 8) != 0 {
                    return StubResult::Return(self.profile.einval as u64);
                }
                match mem.alloc(x2.max(1), align) {
                    Ok(ptr) => {
                        if mem.write_u64(x0, ptr).is_err() {
                            let _ = mem.free(ptr);
                            StubResult::Return(self.profile.einval as u64)
                        } else {
                            StubResult::Return(0)
                        }
                    }
                    Err(_) => StubResult::Return(self.profile.enomem as u64),
                }
            }
            "mmap" | "mmap64" => {
                let len = x1;
                let prot = x2 as i32;
                let flags = x3 as i32;
                let fd = x4 as i32;
                let offset = x5;
                let mut pbits = 0u8;
                if prot & 1 != 0 {
                    pbits |= Perm::READ.0;
                }
                if prot & 2 != 0 {
                    pbits |= Perm::WRITE.0;
                }
                if prot & 4 != 0 {
                    pbits |= Perm::EXEC.0;
                }
                if len == 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let map_anon = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 0x20,
                    AbiProfileKind::DarwinArm64 => 0x1000,
                };
                let is_file_backed = (flags & map_anon) == 0 && fd >= 0;
                let cloned_file = if is_file_backed {
                    match self.fds.clone_fd(fd) {
                        Some(f) => Some(f),
                        None => {
                            self.set_errno(mem, tctx, self.profile.ebadf);
                            return StubResult::Return(u64::MAX);
                        }
                    }
                } else {
                    None
                };
                let is_fixed = (flags & 0x10) != 0; // MAP_FIXED = 0x10 on Linux/Android and Darwin
                match mem.map_region_hint(x0, len, Perm(pbits), is_fixed) {
                    Ok(addr) => {
                        if let Some(mut file) = cloned_file {
                            let saved = file.stream_position().unwrap_or(0);
                            if file.seek(SeekFrom::Start(offset)).is_ok() {
                                let to_read = (len as usize).min(256 * 1024 * 1024);
                                let mut buf = vec![0u8; to_read];
                                let mut total = 0usize;
                                while total < to_read {
                                    match file.read(&mut buf[total..]) {
                                        Ok(0) => break,
                                        Ok(n) => total += n,
                                        Err(_) => break,
                                    }
                                }
                                if total > 0 {
                                    let _ = mem.write_bytes_force(addr, &buf[..total]);
                                }
                            }
                            let _ = file.seek(SeekFrom::Start(saved));
                        }
                        StubResult::Return(addr)
                    }
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "munmap" => match mem.unmap_region(x0, x1) {
                Ok(()) => StubResult::Return(0),
                Err(_) => {
                    self.set_errno(mem, tctx, self.profile.einval);
                    StubResult::Return(u64::MAX)
                }
            },
            "mprotect" => {
                let prot = x2 as i32;
                let mut pbits = 0u8;
                if prot & 1 != 0 {
                    pbits |= Perm::READ.0;
                }
                if prot & 2 != 0 {
                    pbits |= Perm::WRITE.0;
                }
                if prot & 4 != 0 {
                    pbits |= Perm::EXEC.0;
                }
                match mem.set_perm(x0, x1, Perm(pbits)) {
                    Ok(()) => StubResult::Return(0),
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.einval);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "getpagesize" => StubResult::Return(self.profile.page_size),
            "sysconf" => {
                let name = x0 as i64;
                if name == self.profile.sc_pagesize {
                    StubResult::Return(self.profile.page_size)
                } else if name == self.profile.sc_nprocessors_onln {
                    StubResult::Return(
                        std::thread::available_parallelism()
                            .map(|n| n.get() as u64)
                            .unwrap_or(1),
                    )
                } else {
                    StubResult::Return(PAGE_SIZE)
                }
            }

            // ---------------- String / Memory ----------------
            "memcpy" | "memmove" => {
                let n = x2 as usize;
                if n > 0 && x0 != x1 {
                    let _ = mem.copy_within_guest(x0, x1, n);
                }
                StubResult::Return(x0)
            }
            "memset" => {
                let n = x2 as usize;
                if n > 0 {
                    let _ = mem.fill_guest(x0, x1 as u8, n);
                }
                StubResult::Return(x0)
            }
            "bzero" => {
                let n = x1 as usize;
                if n > 0 {
                    let _ = mem.fill_guest(x0, 0, n);
                }
                StubResult::Return(0)
            }
            "memcmp" => {
                let n = x2 as usize;
                let ord = if n == 0 || x0 == x1 {
                    std::cmp::Ordering::Equal
                } else {
                    mem.compare_guest(x0, x1, n)
                        .unwrap_or(std::cmp::Ordering::Equal)
                };
                StubResult::Return(ord_to_c_int(ord))
            }
            "memchr" => {
                let target = x1 as u8;
                let n = x2 as usize;
                StubResult::Return(memchr_guest(mem, x0, target, n).unwrap_or(0))
            }
            "strlen" => {
                let len = if x0 == 0 {
                    0
                } else {
                    mem.cstr_len_guest(x0, 1 << 20).unwrap_or(0)
                };
                StubResult::Return(len as u64)
            }
            "strnlen" => {
                let max_len = (x1 as usize).min(1 << 20);
                let len = if x0 == 0 || max_len == 0 {
                    0
                } else {
                    mem.cstr_len_guest(x0, max_len).unwrap_or(0)
                };
                StubResult::Return(len as u64)
            }
            "strcmp" => StubResult::Return(ord_to_c_int(compare_cstr_guest(mem, x0, x1, 1 << 20))),
            "strncmp" => {
                let n = x2 as usize;
                StubResult::Return(ord_to_c_int(compare_cstr_guest(mem, x0, x1, n)))
            }
            "strcasecmp" => {
                let a: Vec<u8> = read_cstr_bytes(mem, x0, 1 << 20)
                    .into_iter()
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                let b: Vec<u8> = read_cstr_bytes(mem, x1, 1 << 20)
                    .into_iter()
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                StubResult::Return(ord_to_c_int(a.cmp(&b)))
            }
            "strcpy" => {
                if x0 != 0 && x1 != 0 {
                    if let Ok(len) = mem.cstr_len_guest(x1, 1 << 20) {
                        let _ = mem.copy_within_guest(x0, x1, len);
                        let _ = mem.write_u8(x0.wrapping_add(len as u64), 0);
                    }
                }
                StubResult::Return(x0)
            }
            "strncpy" => {
                let n = x2 as usize;
                if n > 0 && x0 != 0 {
                    let copy_len = if x1 == 0 {
                        0
                    } else {
                        mem.cstr_len_guest(x1, n).unwrap_or(0)
                    };
                    if copy_len > 0 {
                        let _ = mem.copy_within_guest(x0, x1, copy_len);
                    }
                    if copy_len < n {
                        let _ = mem.fill_guest(x0.wrapping_add(copy_len as u64), 0, n - copy_len);
                    }
                }
                StubResult::Return(x0)
            }
            "strcat" => {
                if x0 != 0 && x1 != 0 {
                    if let (Ok(dst_len), Ok(src_len)) = (
                        mem.cstr_len_guest(x0, 1 << 20),
                        mem.cstr_len_guest(x1, 1 << 20),
                    ) {
                        let append_at = x0.wrapping_add(dst_len as u64);
                        let _ = mem.copy_within_guest(append_at, x1, src_len);
                        let _ = mem.write_u8(append_at.wrapping_add(src_len as u64), 0);
                    }
                }
                StubResult::Return(x0)
            }
            "strncat" => {
                let n = x2 as usize;
                if n > 0 && x0 != 0 && x1 != 0 {
                    if let (Ok(dst_len), Ok(src_len)) = (
                        mem.cstr_len_guest(x0, 1 << 20),
                        mem.cstr_len_guest(x1, n),
                    ) {
                        let append_at = x0.wrapping_add(dst_len as u64);
                        let _ = mem.copy_within_guest(append_at, x1, src_len);
                        let _ = mem.write_u8(append_at.wrapping_add(src_len as u64), 0);
                    }
                }
                StubResult::Return(x0)
            }
            "strchr" => {
                let target = x1 as u8;
                let s = read_cstr_bytes(mem, x0, 1 << 20);
                if target == 0 {
                    return StubResult::Return(x0 + s.len() as u64);
                }
                match s.iter().position(|&b| b == target) {
                    Some(i) => StubResult::Return(x0 + i as u64),
                    None => StubResult::Return(0),
                }
            }
            "strrchr" => {
                let target = x1 as u8;
                let s = read_cstr_bytes(mem, x0, 1 << 20);
                if target == 0 {
                    return StubResult::Return(x0 + s.len() as u64);
                }
                match s.iter().rposition(|&b| b == target) {
                    Some(i) => StubResult::Return(x0 + i as u64),
                    None => StubResult::Return(0),
                }
            }
            "strstr" => {
                let hay = read_cstr_bytes(mem, x0, 1 << 20);
                let needle = read_cstr_bytes(mem, x1, 1 << 20);
                if needle.is_empty() {
                    return StubResult::Return(x0);
                }
                match hay.windows(needle.len()).position(|w| w == needle.as_slice()) {
                    Some(i) => StubResult::Return(x0 + i as u64),
                    None => StubResult::Return(0),
                }
            }
            "strdup" => {
                let mut s = read_cstr_bytes(mem, x0, 1 << 20);
                s.push(0);
                match mem.alloc(s.len() as u64, 1) {
                    Ok(ptr) => {
                        let _ = mem.write_bytes(ptr, &s);
                        StubResult::Return(ptr)
                    }
                    Err(_) => {
                        self.set_errno(mem, tctx, self.profile.enomem);
                        StubResult::Return(0)
                    }
                }
            }
            "atoi" => {
                let s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 256))
                    .trim_start()
                    .to_string();
                let v = parse_signed_prefix(&s, 10) as i32;
                StubResult::Return(v as i64 as u64)
            }
            "strtol" | "strtoll" => {
                let s = read_cstr_bytes(mem, x0, 256);
                let (val, consumed) = parse_strtol(&s, x2 as i32);
                if x1 != 0 {
                    let _ = mem.write_u64(x1, x0 + consumed as u64);
                }
                StubResult::Return(val as u64)
            }
            "strtoul" | "strtoull" => {
                let s = read_cstr_bytes(mem, x0, 256);
                let (val, consumed) = parse_strtoul(&s, x2 as i32);
                if x1 != 0 {
                    let _ = mem.write_u64(x1, x0 + consumed as u64);
                }
                StubResult::Return(val)
            }
            "snprintf" => {
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x2, 65536)).into_owned();
                let mut args = VarArgs::from_cpu(self.profile.kind, cpu, mem, 3);
                let formatted = format_minimal(&fmt, &mut args, mem);
                let written = write_snprintf_buf(mem, x0, x1 as usize, formatted.as_bytes());
                StubResult::Return(written as u64)
            }
            "__snprintf_chk" => {
                // __snprintf_chk(buf, maxlen, flags, objlen, fmt, ...)
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x4, 65536)).into_owned();
                let mut args = VarArgs::from_cpu(self.profile.kind, cpu, mem, 5);
                let formatted = format_minimal(&fmt, &mut args, mem);
                let written = write_snprintf_buf(mem, x0, x1 as usize, formatted.as_bytes());
                StubResult::Return(written as u64)
            }
            "vsnprintf" => {
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x2, 65536)).into_owned();
                let mut raw_args = Vec::new();
                if x3 != 0 && self.profile.kind == AbiProfileKind::DarwinArm64 {
                    for i in 0..8u64 {
                        if let Ok(v) = mem.read_u64(x3 + i * 8) {
                            raw_args.push(v);
                        }
                    }
                }
                let mut args = VarArgs::from_slice(&raw_args);
                let formatted = format_minimal(&fmt, &mut args, mem);
                let written = write_snprintf_buf(mem, x0, x1 as usize, formatted.as_bytes());
                StubResult::Return(written as u64)
            }

            // ---------------- Math (f64) ----------------
            "sin" => ret_f64(cpu, f0(cpu).sin()),
            "cos" => ret_f64(cpu, f0(cpu).cos()),
            "tan" => ret_f64(cpu, f0(cpu).tan()),
            "asin" => ret_f64(cpu, f0(cpu).asin()),
            "acos" => ret_f64(cpu, f0(cpu).acos()),
            "atan" => ret_f64(cpu, f0(cpu).atan()),
            "atan2" => ret_f64(cpu, f0(cpu).atan2(f1(cpu))),
            "sqrt" => ret_f64(cpu, f0(cpu).sqrt()),
            "pow" => ret_f64(cpu, f0(cpu).powf(f1(cpu))),
            "floor" => ret_f64(cpu, f0(cpu).floor()),
            "ceil" => ret_f64(cpu, f0(cpu).ceil()),
            "round" => ret_f64(cpu, f0(cpu).round()),
            "trunc" => ret_f64(cpu, f0(cpu).trunc()),
            "fmod" => ret_f64(cpu, f0(cpu) % f1(cpu)),
            "log" => ret_f64(cpu, f0(cpu).ln()),
            "log2" => ret_f64(cpu, f0(cpu).log2()),
            "log10" => ret_f64(cpu, f0(cpu).log10()),
            "exp" => ret_f64(cpu, f0(cpu).exp()),
            "fabs" => ret_f64(cpu, f0(cpu).abs()),

            // ---------------- Math (f32) ----------------
            "sinf" => ret_f32(cpu, f0s(cpu).sin()),
            "cosf" => ret_f32(cpu, f0s(cpu).cos()),
            "tanf" => ret_f32(cpu, f0s(cpu).tan()),
            "asinf" => ret_f32(cpu, f0s(cpu).asin()),
            "acosf" => ret_f32(cpu, f0s(cpu).acos()),
            "atanf" => ret_f32(cpu, f0s(cpu).atan()),
            "atan2f" => ret_f32(cpu, f0s(cpu).atan2(f1s(cpu))),
            "sqrtf" => ret_f32(cpu, f0s(cpu).sqrt()),
            "powf" => ret_f32(cpu, f0s(cpu).powf(f1s(cpu))),
            "floorf" => ret_f32(cpu, f0s(cpu).floor()),
            "ceilf" => ret_f32(cpu, f0s(cpu).ceil()),
            "roundf" => ret_f32(cpu, f0s(cpu).round()),
            "truncf" => ret_f32(cpu, f0s(cpu).trunc()),
            "fmodf" => ret_f32(cpu, f0s(cpu) % f1s(cpu)),
            "logf" => ret_f32(cpu, f0s(cpu).ln()),
            "log2f" => ret_f32(cpu, f0s(cpu).log2()),
            "log10f" => ret_f32(cpu, f0s(cpu).log10()),
            "expf" => ret_f32(cpu, f0s(cpu).exp()),
            "fabsf" => ret_f32(cpu, f0s(cpu).abs()),

            // ---------------- Sync / Pthreads ----------------
            "pthread_mutex_init" => {
                self.sync.init_mutex(x0, x1);
                StubResult::Return(0)
            }
            "pthread_mutex_destroy" => {
                self.sync.destroy_mutex(x0);
                StubResult::Return(0)
            }
            "pthread_mutex_lock" => {
                if !self.fast_pthread_mutex_lock(x0, tctx, &cpu.gpr) {
                    StubResult::Interrupted
                } else {
                    StubResult::Return(0)
                }
            }
            "pthread_mutex_trylock" => {
                StubResult::Return(self.fast_pthread_mutex_trylock(x0, tctx))
            }
            "pthread_mutex_unlock" => {
                self.fast_pthread_mutex_unlock(x0, tctx);
                StubResult::Return(0)
            }
            "pthread_mutexattr_init" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.mutex_attrs.insert(x0, 0);
                StubResult::Return(0)
            }
            "pthread_mutexattr_destroy" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.mutex_attrs.remove(&x0);
                StubResult::Return(0)
            }
            "pthread_mutexattr_settype" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.mutex_attrs.insert(x0, x1 as i32);
                StubResult::Return(0)
            }
            "pthread_condattr_init" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.cond_attrs.insert(x0, 0);
                StubResult::Return(0)
            }
            "pthread_condattr_destroy" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.cond_attrs.remove(&x0);
                StubResult::Return(0)
            }
            "pthread_condattr_setclock" => {
                let mut t = self.sync.inner.lock().unwrap_or_else(|e| e.into_inner());
                t.cond_attrs.insert(x0, x1 as i32);
                StubResult::Return(0)
            }
            "pthread_cond_init" => {
                self.sync.init_cond(x0, x1, 0);
                StubResult::Return(0)
            }
            "pthread_cond_destroy" => {
                self.sync.destroy_cond(x0);
                StubResult::Return(0)
            }
            "pthread_cond_wait" => {
                if self.active_thread_count() <= 1 {
                    return StubResult::Return(self.profile.etimedout as u64);
                }
                let cond = self.sync.get_or_create_cond(x0, 0);
                let mtx = self.sync.get_or_create_mutex(x1);
                let _ = cond.wait(
                    &mtx,
                    tctx.tid,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    None,
                    &self.shutdown,
                );
                StubResult::Return(0)
            }
            "pthread_cond_timedwait" => {
                if self.active_thread_count() <= 1 {
                    return StubResult::Return(self.profile.etimedout as u64);
                }
                let cond = self.sync.get_or_create_cond(x0, 0);
                let mtx = self.sync.get_or_create_mutex(x1);
                let clk = cond.clock_id.load(Ordering::Acquire);
                let timeout = read_abs_timeout_duration(
                    mem,
                    x2,
                    clk == self.profile.clock_monotonic,
                    self.start_instant,
                );
                let timed_out = cond.wait(
                    &mtx,
                    tctx.tid,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    Some(timeout),
                    &self.shutdown,
                );
                if timed_out {
                    StubResult::Return(self.profile.etimedout as u64)
                } else {
                    StubResult::Return(0)
                }
            }
            "pthread_cond_signal" => {
                let cond = self.sync.get_or_create_cond(x0, 0);
                cond.signal();
                StubResult::Return(0)
            }
            "pthread_cond_broadcast" => {
                let cond = self.sync.get_or_create_cond(x0, 0);
                cond.broadcast();
                StubResult::Return(0)
            }
            "pthread_rwlock_init" => {
                self.sync.init_rwlock(x0);
                StubResult::Return(0)
            }
            "pthread_rwlock_destroy" => {
                self.sync.destroy_rwlock(x0);
                StubResult::Return(0)
            }
            "pthread_rwlock_rdlock" => {
                let rw = self.sync.get_or_create_rwlock(x0);
                if !rw.rdlock(
                    self.active_thread_count() <= 1,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    &self.shutdown,
                ) {
                    StubResult::Interrupted
                } else {
                    StubResult::Return(0)
                }
            }
            "pthread_rwlock_wrlock" => {
                let rw = self.sync.get_or_create_rwlock(x0);
                if !rw.wrlock(
                    self.active_thread_count() <= 1,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    &self.shutdown,
                ) {
                    StubResult::Interrupted
                } else {
                    StubResult::Return(0)
                }
            }
            "pthread_rwlock_unlock" => {
                let rw = self.sync.get_or_create_rwlock(x0);
                rw.unlock();
                StubResult::Return(0)
            }
            "sem_init" => {
                self.sync.init_sem(x0, x2 as i32);
                StubResult::Return(0)
            }
            "sem_destroy" => {
                self.sync.destroy_sem(x0);
                StubResult::Return(0)
            }
            "sem_post" => {
                let sem = self.sync.get_or_create_sem(x0);
                sem.post();
                StubResult::Return(0)
            }
            "sem_wait" => {
                let sem = self.sync.get_or_create_sem(x0);
                match sem.wait(
                    self.active_thread_count() <= 1,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    &self.shutdown,
                ) {
                    SemWaitResult::Acquired => StubResult::Return(0),
                    SemWaitResult::Interrupted => {
                        self.set_errno(mem, tctx, POSIX_EINTR);
                        if self.shutdown.load(Ordering::Acquire) {
                            StubResult::Return(u64::MAX)
                        } else {
                            StubResult::InterruptedEintr
                        }
                    }
                    SemWaitResult::TimedOut => {
                        self.set_errno(mem, tctx, self.profile.etimedout);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "sem_trywait" => {
                let sem = self.sync.get_or_create_sem(x0);
                if sem.trywait() {
                    StubResult::Return(0)
                } else {
                    self.set_errno(mem, tctx, self.profile.eagain);
                    StubResult::Return(u64::MAX)
                }
            }
            "sem_timedwait" => {
                let sem = self.sync.get_or_create_sem(x0);
                let timeout = read_abs_timeout_duration(mem, x1, false, self.start_instant);
                match sem.timedwait(
                    timeout,
                    tctx.safepoint.as_deref(),
                    &cpu.gpr,
                    &self.shutdown,
                ) {
                    SemWaitResult::Acquired => StubResult::Return(0),
                    SemWaitResult::Interrupted => {
                        self.set_errno(mem, tctx, POSIX_EINTR);
                        if self.shutdown.load(Ordering::Acquire) {
                            StubResult::Return(u64::MAX)
                        } else {
                            StubResult::InterruptedEintr
                        }
                    }
                    SemWaitResult::TimedOut => {
                        self.set_errno(mem, tctx, self.profile.etimedout);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "sem_getvalue" => {
                let sem = self.sync.get_or_create_sem(x0);
                if x1 != 0 {
                    let _ = mem.write_u32(x1, sem.getvalue() as u32);
                }
                StubResult::Return(0)
            }
            "pthread_key_create" => {
                let key = self.tls_keys.create_key();
                if mem.write_u64(x0, key).is_err() {
                    let _ = mem.write_u32(x0, key as u32);
                }
                StubResult::Return(0)
            }
            "pthread_key_delete" => {
                self.tls_keys.delete_key(x0);
                StubResult::Return(0)
            }
            "pthread_getspecific" => StubResult::Return(self.tls_keys.get(x0, tctx.tid)),
            "pthread_setspecific" => {
                self.tls_keys.set(x0, tctx.tid, x1);
                StubResult::Return(0)
            }
            "pthread_once" => match self.begin_once(x0, tctx.safepoint.as_deref(), &cpu.gpr) {
                OnceAction::RunInit => {
                    self.finish_once(x0, mem);
                    StubResult::Return(0)
                }
                OnceAction::AlreadyDone => StubResult::Return(0),
                OnceAction::Interrupted => StubResult::Interrupted,
            },
            "pthread_self" => StubResult::Return(tctx.tid),
            "sched_yield" => {
                std::thread::yield_now();
                StubResult::Return(0)
            }

            // ---------------- TLS ----------------
            "__tlv_bootstrap" | "tlv_get_addr" => {
                if tctx.tls_base == 0 {
                    match self.init_tls_for_thread(mem, img) {
                        Ok((base, static_addr)) => {
                            tctx.tls_base = base;
                            tctx.tls_static_addr = static_addr;
                        }
                        Err(_) => return StubResult::Return(0),
                    }
                }
                let off = mem.read_u64(x0.wrapping_add(16)).unwrap_or(0);
                StubResult::Return(tctx.tls_base.wrapping_add(off))
            }
            "__proscenia_tlsdesc" => {
                let off = mem.read_u64(x0.wrapping_add(8)).unwrap_or(0);
                StubResult::Return(off)
            }

            // ---------------- Time / Errno / Log / Exit ----------------
            "clock_gettime" => {
                let clk = x0 as i32;
                let (sec, nsec) = if clk == self.profile.clock_monotonic {
                    let d = self.start_instant.elapsed();
                    (d.as_secs(), d.subsec_nanos() as u64)
                } else {
                    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
                    (d.as_secs(), d.subsec_nanos() as u64)
                };
                if x1 != 0 {
                    let _ = mem.write_u64(x1, sec);
                    let _ = mem.write_u64(x1 + 8, nsec);
                }
                StubResult::Return(0)
            }
            "gettimeofday" => {
                let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
                if x0 != 0 {
                    let _ = mem.write_u64(x0, d.as_secs());
                    let _ = mem.write_u64(x0 + 8, d.subsec_micros() as u64);
                }
                StubResult::Return(0)
            }
            "mach_absolute_time" => {
                let ns = self.start_instant.elapsed().as_nanos() as u64;
                StubResult::Return(ns)
            }
            "mach_timebase_info" => {
                if x0 != 0 {
                    let _ = mem.write_u32(x0, 1);
                    let _ = mem.write_u32(x0 + 4, 1);
                }
                StubResult::Return(0)
            }
            "nanosleep" => {
                if x0 == 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let sec = mem.read_u64(x0).unwrap_or(0) as i64;
                let nsec = mem.read_u64(x0.wrapping_add(8)).unwrap_or(0) as i64;
                if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let dur = Duration::new(sec as u64, nsec as u32);
                if dur.is_zero() {
                    return StubResult::Return(0);
                }
                if let Some(sp) = tctx.safepoint.as_deref() {
                    if let Some(rem) = sp.sleep_interruptible(dur, &cpu.gpr, &self.shutdown) {
                        if x1 != 0 {
                            let _ = mem.write_u64(x1, rem.as_secs());
                            let _ = mem.write_u64(x1.wrapping_add(8), rem.subsec_nanos() as u64);
                        }
                        self.set_errno(mem, tctx, POSIX_EINTR);
                        if self.shutdown.load(Ordering::Acquire) {
                            return StubResult::Return(u64::MAX);
                        }
                        return StubResult::InterruptedEintr;
                    }
                    StubResult::Return(0)
                } else if self.active_thread_count() > 1 {
                    std::thread::sleep(dur.min(Duration::from_millis(50)));
                    StubResult::Return(0)
                } else {
                    StubResult::Return(0)
                }
            }
            "usleep" => {
                let dur = Duration::from_micros(x0);
                if dur.is_zero() {
                    return StubResult::Return(0);
                }
                if let Some(sp) = tctx.safepoint.as_deref() {
                    if sp
                        .sleep_interruptible(dur, &cpu.gpr, &self.shutdown)
                        .is_some()
                    {
                        self.set_errno(mem, tctx, POSIX_EINTR);
                        if self.shutdown.load(Ordering::Acquire) {
                            return StubResult::Return(u64::MAX);
                        }
                        return StubResult::InterruptedEintr;
                    }
                    StubResult::Return(0)
                } else if self.active_thread_count() > 1 {
                    std::thread::sleep(dur.min(Duration::from_millis(50)));
                    StubResult::Return(0)
                } else {
                    StubResult::Return(0)
                }
            }
            "__errno" | "__error" | "__errno_location" => match self.ensure_errno_addr(mem, tctx) {
                Ok(addr) => StubResult::Return(addr),
                Err(_) => StubResult::Return(0),
            },
            "__android_log_print" => {
                let tag = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 256)).into_owned();
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x2, 4096)).into_owned();
                let mut args = VarArgs::from_cpu(self.profile.kind, cpu, mem, 3);
                let msg = format_minimal(&fmt, &mut args, mem);
                let line = format!("[{tag}] {msg}");
                eprintln!("[ANDROID-LOG] {line}");
                self.misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .log_buffer
                    .push(line);
                StubResult::Return(msg.len() as u64)
            }
            "abort" | "__stack_chk_fail" => {
                eprintln!("[WIRE-POSIX] {sym} called (lr={:#x})", cpu.gpr[30]);
                StubResult::Exit(134)
            }
            "exit" | "_exit" | "_Exit" => StubResult::Exit(x0 as i32),
            "__stack_chk_guard" => match self.ensure_stack_guard(mem) {
                Ok(addr) => StubResult::Return(addr),
                Err(_) => StubResult::Return(STACK_CHK_CANARY),
            },

            // ---------------- GuestFS ----------------
            "open" | "open64" | "__open_2" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let flags = x1 as i32;
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                self.open_resolved_path(&resolved, flags, mem, tctx)
            }
            "openat" | "openat64" | "__openat_2" => {
                let dirfd = x0 as i32;
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let flags = x2 as i32;
                let resolved = match self.confine_path_at(dirfd, &path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                self.open_resolved_path(&resolved, flags, mem, tctx)
            }
            "close" => {
                let fd = x0 as i32;
                if fd >= 0 && fd <= 2 {
                    StubResult::Return(0)
                } else if self.fds.remove_fd(fd).is_some() {
                    StubResult::Return(0)
                } else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    StubResult::Return(u64::MAX)
                }
            }
            "read" => {
                let fd = x0 as i32;
                let count = x2 as usize;
                if fd == 0 {
                    return StubResult::Return(0);
                }
                let Some(mut file) = self.fds.clone_fd(fd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                let mut buf = vec![0u8; count];
                match file.read(&mut buf) {
                    Ok(n) => {
                        let _ = mem.write_bytes(x1, &buf[..n]);
                        StubResult::Return(n as u64)
                    }
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "write" => {
                let fd = x0 as i32;
                let count = x2 as usize;
                let mut buf = vec![0u8; count];
                if count > 0 && mem.read_bytes(x1, &mut buf).is_err() {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                if fd == 1 || fd == 2 {
                    self.misc
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .log_buffer
                        .push(String::from_utf8_lossy(&buf).into_owned());
                    let _ = if fd == 1 {
                        std::io::stdout().write_all(&buf)
                    } else {
                        std::io::stderr().write_all(&buf)
                    };
                    return StubResult::Return(count as u64);
                }
                let Some(mut file) = self.fds.clone_fd(fd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                match file.write(&buf) {
                    Ok(n) => StubResult::Return(n as u64),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "lseek" | "lseek64" => {
                let fd = x0 as i32;
                let offset = x1 as i64;
                let whence = x2 as i32;
                let Some(mut file) = self.fds.clone_fd(fd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                let pos = match whence {
                    0 => {
                        if offset < 0 {
                            self.set_errno(mem, tctx, self.profile.einval);
                            return StubResult::Return(u64::MAX);
                        }
                        SeekFrom::Start(offset as u64)
                    }
                    1 => SeekFrom::Current(offset),
                    2 => SeekFrom::End(offset),
                    _ => {
                        self.set_errno(mem, tctx, self.profile.einval);
                        return StubResult::Return(u64::MAX);
                    }
                };
                match file.seek(pos) {
                    Ok(new_pos) => StubResult::Return(new_pos),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "access" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                match self.confine_path(&path_s) {
                    Ok(p) if p.exists() => StubResult::Return(0),
                    Ok(_) => {
                        self.set_errno(mem, tctx, self.profile.enoent);
                        StubResult::Return(u64::MAX)
                    }
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "faccessat" => {
                let dirfd = x0 as i32;
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                match self.confine_path_at(dirfd, &path_s) {
                    Ok(p) if p.exists() => StubResult::Return(0),
                    Ok(_) => {
                        self.set_errno(mem, tctx, self.profile.enoent);
                        StubResult::Return(u64::MAX)
                    }
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "stat" | "stat64" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                self.stat_resolved_path(&resolved, x1, false, mem, tctx)
            }
            "fstatat" | "fstatat64" => {
                let dirfd = x0 as i32;
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let flags = x3 as i32;
                let resolved = match self.confine_path_at(dirfd, &path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                let at_symlink_nofollow = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 0x100,
                    AbiProfileKind::DarwinArm64 => 0x0020,
                };
                self.stat_resolved_path(
                    &resolved,
                    x2,
                    (flags & at_symlink_nofollow) != 0,
                    mem,
                    tctx,
                )
            }
            "fstat" | "fstat64" => {
                let fd = x0 as i32;
                let Some(file) = self.fds.clone_fd(fd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                match file.metadata() {
                    Ok(meta) => {
                        write_guest_stat(mem, self.profile.kind, x1, meta.is_dir(), meta.len());
                        StubResult::Return(0)
                    }
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }

            // ---------------- Dynamic / C++ ABI ----------------
            "dlopen" => StubResult::Return(0),
            "dlsym" => {
                let name = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 512)).into_owned();
                let clean = if name.as_bytes().first() == Some(&b'_') {
                    &name[1..]
                } else {
                    &name
                };
                if let Some(&addr) = img.exports.get(&name).or_else(|| img.exports.get(clean)) {
                    StubResult::Return(addr)
                } else {
                    StubResult::Return(0)
                }
            }
            "dlclose" => StubResult::Return(0),
            "dladdr" => StubResult::Return(0),
            "dl_iterate_phdr" => StubResult::Return(0),
            "__cxa_atexit" => {
                self.misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .atexit_handlers
                    .push((x0, x1, x2));
                StubResult::Return(0)
            }
            "__cxa_finalize" => {
                self.misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .atexit_handlers
                    .clear();
                StubResult::Return(0)
            }
            "__cxa_guard_acquire" => {
                let state = self
                    .misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .guards
                    .get(&x0)
                    .copied()
                    .unwrap_or(0);
                if state != 0 || mem.read_u8(x0).unwrap_or(0) != 0 {
                    StubResult::Return(0)
                } else {
                    StubResult::Return(1)
                }
            }
            "__cxa_guard_release" => {
                self.misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .guards
                    .insert(x0, 1);
                let _ = mem.write_u8(x0, 1);
                StubResult::Return(0)
            }
            "__cxa_guard_abort" => StubResult::Return(0),

            // ---------------- Additional Bionic / Boehm GC / pthread / signal / sem ----------------
            "memalign" => match mem.alloc(x1.max(1), x0.max(8).next_power_of_two()) {
                Ok(ptr) => StubResult::Return(ptr),
                Err(_) => {
                    self.set_errno(mem, tctx, self.profile.enomem);
                    StubResult::Return(0)
                }
            },
            "sigaction" | "sigaction64" => {
                let sig = x0 as i32;
                let act = x1;
                let oldact = x2;
                // Bionic LP64 `struct sigaction`:
                //   +0:  int sa_flags
                //   +8:  sa_handler / sa_sigaction (8 bytes)
                //   +16: sigset_t sa_mask (8 bytes)
                // Darwin ARM64 `struct sigaction`:
                //   +0:  __sigaction_u (8 bytes)
                //   +8:  sigset_t sa_mask (4 bytes)
                //   +12: int sa_flags (4 bytes)
                let (flags_off, handler_off, mask_off) = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => (0u64, 8u64, 16u64),
                    AbiProfileKind::DarwinArm64 => (12u64, 0u64, 8u64),
                };
                let prev = if act != 0 {
                    let flags = mem.read_u32(act.wrapping_add(flags_off)).unwrap_or(0) as i32;
                    let handler = mem.read_u64(act.wrapping_add(handler_off)).unwrap_or(0);
                    let mask = self.read_guest_sigset(mem, act.wrapping_add(mask_off));
                    self.signals.set_action(
                        sig,
                        SignalAction {
                            handler,
                            mask,
                            flags,
                        },
                    )
                } else {
                    self.signals.get_action(sig)
                };
                if oldact != 0 {
                    let _ = mem.write_u32(oldact.wrapping_add(flags_off), prev.flags as u32);
                    let _ = mem.write_u64(oldact.wrapping_add(handler_off), prev.handler);
                    self.write_guest_sigset(mem, oldact.wrapping_add(mask_off), prev.mask);
                }
                StubResult::Return(0)
            }
            "signal" => {
                let sig = x0 as i32;
                let handler = x1;
                let prev = self.signals.set(sig, handler);
                StubResult::Return(prev)
            }
            "sigemptyset" | "sigemptyset64" => {
                if x0 == 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                self.write_guest_sigset(mem, x0, 0);
                StubResult::Return(0)
            }
            "sigfillset" | "sigfillset64" => {
                if x0 == 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let all = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => u64::MAX,
                    AbiProfileKind::DarwinArm64 => u32::MAX as u64,
                };
                self.write_guest_sigset(mem, x0, all);
                StubResult::Return(0)
            }
            "sigaddset" | "sigaddset64" => {
                let max_sig = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 64,
                    AbiProfileKind::DarwinArm64 => 32,
                };
                let sig = x1 as i32;
                if x0 == 0 || sig < 1 || sig > max_sig {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                if let Some(bit) = signal_bit(sig) {
                    let cur = self.read_guest_sigset(mem, x0);
                    self.write_guest_sigset(mem, x0, cur | bit);
                }
                StubResult::Return(0)
            }
            "sigdelset" | "sigdelset64" => {
                let max_sig = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 64,
                    AbiProfileKind::DarwinArm64 => 32,
                };
                let sig = x1 as i32;
                if x0 == 0 || sig < 1 || sig > max_sig {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                if let Some(bit) = signal_bit(sig) {
                    let cur = self.read_guest_sigset(mem, x0);
                    self.write_guest_sigset(mem, x0, cur & !bit);
                }
                StubResult::Return(0)
            }
            "sigismember" | "sigismember64" => {
                let max_sig = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 64,
                    AbiProfileKind::DarwinArm64 => 32,
                };
                let sig = x1 as i32;
                if x0 == 0 || sig < 1 || sig > max_sig {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let cur = self.read_guest_sigset(mem, x0);
                let is_set = signal_bit(sig).is_some_and(|bit| (cur & bit) != 0);
                StubResult::Return(u64::from(is_set))
            }
            "pthread_sigmask" | "pthread_sigmask64" | "sigprocmask" | "sigprocmask64" => {
                let how = x0 as i32;
                let set_ptr = x1;
                let oldset_ptr = x2;
                let op = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => match how {
                        0 => Some(SigMaskOp::Block),
                        1 => Some(SigMaskOp::Unblock),
                        2 => Some(SigMaskOp::SetMask),
                        _ => None,
                    },
                    AbiProfileKind::DarwinArm64 => match how {
                        1 => Some(SigMaskOp::Block),
                        2 => Some(SigMaskOp::Unblock),
                        3 => Some(SigMaskOp::SetMask),
                        _ => None,
                    },
                };
                let new_bits = if set_ptr != 0 {
                    let Some(op) = op else {
                        if sym.starts_with("sigprocmask") {
                            self.set_errno(mem, tctx, self.profile.einval);
                            return StubResult::Return(u64::MAX);
                        }
                        return StubResult::Return(self.profile.einval as u64);
                    };
                    Some((op, self.read_guest_sigset(mem, set_ptr)))
                } else {
                    None
                };
                let prev = if let Some(sp) = tctx.safepoint.as_deref() {
                    match new_bits {
                        Some((op, bits)) => sp.update_signal_mask(op, Some(bits)),
                        None => sp.signal_mask(),
                    }
                } else {
                    let prev = tctx.sigmask;
                    if let Some((op, bits)) = new_bits {
                        match op {
                            SigMaskOp::Block => tctx.sigmask |= bits,
                            SigMaskOp::Unblock => tctx.sigmask &= !bits,
                            SigMaskOp::SetMask => tctx.sigmask = bits,
                        }
                    }
                    prev
                };
                if oldset_ptr != 0 {
                    self.write_guest_sigset(mem, oldset_ptr, prev);
                }
                StubResult::Return(0)
            }
            "pthread_kill" => {
                // Direct fallback when called outside Arm64Process loop.
                match self.send_signal_to_tid(x0, x1 as i32, tctx) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => StubResult::Return(e as u64),
                }
            }
            "tgkill" => {
                let tgid = x0 as i32;
                let target_tid = x1 as i32;
                let sig = x2 as i32;
                if tgid <= 0 || target_tid <= 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                if tgid != 1000 {
                    self.set_errno(mem, tctx, POSIX_ESRCH);
                    return StubResult::Return(u64::MAX);
                }
                match self.send_signal_to_tid(target_tid as u64, sig, tctx) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, e);
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "raise" => match self.send_signal_to_tid(tctx.tid, x0 as i32, tctx) {
                Ok(()) => StubResult::Return(0),
                Err(e) => {
                    self.set_errno(mem, tctx, e);
                    StubResult::Return(u64::MAX)
                }
            },
            "pthread_exit" => {
                // Fallback when called outside Arm64Process multi-core loop.
                StubResult::Exit(x0 as i32)
            }
            "sigsuspend" | "sigsuspend64" => {
                // Direct fallback when called outside Arm64Process loop.
                if let Some(sp) = tctx.safepoint.as_deref() {
                    let temp_mask = self.read_guest_sigset(mem, x0);
                    if let crate::ir::safepoint::SigSuspendWake::Signal { prev_mask, .. } =
                        sp.park_in_sigsuspend_masked(temp_mask, &cpu.gpr, &self.shutdown)
                    {
                        sp.set_signal_mask(prev_mask);
                    }
                }
                self.set_errno(mem, tctx, POSIX_EINTR);
                StubResult::Return(u64::MAX)
            }
            "madvise" | "msync" | "pthread_atfork" | "pthread_setname_np"
            | "pthread_detach" | "pthread_join" | "android_set_abort_message"
            | "closelog" | "openlog" | "syslog" => StubResult::Return(0),
            "pthread_attr_init" => {
                if x0 != 0 {
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    m.pthread_attrs.remove(&x0);
                    let _ = mem.write_u64(x0, 0);
                    let _ = mem.write_u64(x0.wrapping_add(8), 0);
                }
                StubResult::Return(0)
            }
            "pthread_attr_destroy" => {
                if x0 != 0 {
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    m.pthread_attrs.remove(&x0);
                }
                StubResult::Return(0)
            }
            "pthread_equal" => StubResult::Return(if x0 == x1 { 1 } else { 0 }),
            "pthread_getattr_np" => {
                let target_tid = x0;
                let resolved = self.thread_stack(target_tid).or_else(|| {
                    if target_tid == tctx.tid && tctx.stack_size > 0 {
                        Some((tctx.stack_base, tctx.stack_size))
                    } else {
                        None
                    }
                });
                let (sb, ss) = match resolved {
                    Some(pair) => pair,
                    None => {
                        let sps = self
                            .misc
                            .inner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .safepoints
                            .clone();
                        if let Some(sps) = sps {
                            if target_tid != tctx.tid && !sps.is_live(target_tid) {
                                return StubResult::Return(POSIX_ESRCH as u64);
                            }
                        }
                        self.main_stack()
                    }
                };
                if x1 != 0 {
                    {
                        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                        m.pthread_attrs.insert(x1, (sb, ss));
                    }
                    let _ = mem.write_u64(x1, sb);
                    let _ = mem.write_u64(x1.wrapping_add(8), ss);
                }
                StubResult::Return(0)
            }
            "pthread_attr_getguardsize" => {
                if x1 != 0 {
                    let _ = mem.write_u64(x1, 0);
                }
                StubResult::Return(0)
            }
            "pthread_attr_setstack" => {
                if x0 != 0 {
                    {
                        let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                        m.pthread_attrs.insert(x0, (x1, x2));
                    }
                    let _ = mem.write_u64(x0, x1);
                    let _ = mem.write_u64(x0.wrapping_add(8), x2);
                }
                StubResult::Return(0)
            }
            "pthread_attr_getstack" => {
                let (def_b, def_s) = if tctx.stack_size > 0 {
                    (tctx.stack_base, tctx.stack_size)
                } else {
                    self.main_stack()
                };
                let (sb, ss) = if x0 != 0 {
                    let stored = self
                        .misc
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pthread_attrs
                        .get(&x0)
                        .copied();
                    match stored {
                        Some((b, s)) if s > 0 => (b, s),
                        _ => {
                            let b = mem.read_u64(x0).unwrap_or(def_b);
                            let s = mem.read_u64(x0.wrapping_add(8)).unwrap_or(def_s);
                            if s > 0 { (b, s) } else { (def_b, def_s) }
                        }
                    }
                } else {
                    (def_b, def_s)
                };
                if x1 != 0 {
                    let _ = mem.write_u64(x1, sb);
                }
                if x2 != 0 {
                    let _ = mem.write_u64(x2, ss);
                }
                StubResult::Return(0)
            }
            "pthread_attr_getstacksize" => {
                let (_, def_s) = if tctx.stack_size > 0 {
                    (tctx.stack_base, tctx.stack_size)
                } else {
                    self.main_stack()
                };
                let ss = if x0 != 0 {
                    self.misc
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .pthread_attrs
                        .get(&x0)
                        .map(|&(_, s)| s)
                        .filter(|&s| s > 0)
                        .unwrap_or(def_s)
                } else {
                    def_s
                };
                if x1 != 0 {
                    let _ = mem.write_u64(x1, ss);
                }
                StubResult::Return(0)
            }
            "pthread_attr_setstacksize" => {
                if x0 != 0 {
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    let base = m.pthread_attrs.get(&x0).map(|&(b, _)| b).unwrap_or(0);
                    m.pthread_attrs.insert(x0, (base, x1));
                    let _ = mem.write_u64(x0.wrapping_add(8), x1);
                }
                StubResult::Return(0)
            }
            "pthread_create" => {
                // Fallback when invoked outside Arm64Process multi-core host loop.
                self.set_errno(mem, tctx, self.profile.eagain);
                StubResult::Return(self.profile.eagain as u64)
            }
            "setjmp" | "_setjmp" | "sigsetjmp" => {
                // Save callee-saved GPRs (x19..x30, sp), FPRs (d8..d15), and (for sigsetjmp)
                // savemask flag + thread signal mask into guest `jmp_buf` so both conservative
                // GC root scanning (`GC_with_callee_saves_pushed`) and `longjmp`/`siglongjmp`
                // observe exact state. Total 23 * 8 = 184 bytes (fits both 264B Bionic and
                // 196B Darwin `sigjmp_buf`).
                if x0 != 0 {
                    for i in 0..12u64 {
                        let _ = mem.write_u64(x0 + i * 8, cpu.gpr[19 + i as usize]);
                    }
                    let _ = mem.write_u64(x0 + 12 * 8, cpu.gpr[31]);
                    for i in 0..8u64 {
                        let _ = mem.write_u64(x0 + (13 + i) * 8, cpu.vec[8 + i as usize] as u64);
                    }
                    if sym == "sigsetjmp" && (x1 as i32) != 0 {
                        let cur_mask = tctx
                            .safepoint
                            .as_deref()
                            .map(|sp| sp.signal_mask())
                            .unwrap_or(tctx.sigmask);
                        let _ = mem.write_u64(x0 + 21 * 8, 1);
                        let _ = mem.write_u64(x0 + 22 * 8, cur_mask);
                    } else {
                        let _ = mem.write_u64(x0 + 21 * 8, 0);
                    }
                }
                StubResult::Return(0)
            }
            "longjmp" | "_longjmp" | "siglongjmp" => {
                if x0 != 0 {
                    for i in 0..12u64 {
                        cpu.gpr[19 + i as usize] = mem.read_u64(x0 + i * 8).unwrap_or(0);
                    }
                    cpu.gpr[31] = mem.read_u64(x0 + 12 * 8).unwrap_or(cpu.gpr[31]);
                    for i in 0..8u64 {
                        let lo = mem.read_u64(x0 + (13 + i) * 8).unwrap_or(0);
                        cpu.vec[8 + i as usize] = lo as u128;
                    }
                    cpu.exclusive_addr = None;
                    if sym == "siglongjmp" && mem.read_u64(x0 + 21 * 8).unwrap_or(0) != 0 {
                        let saved_mask = mem.read_u64(x0 + 22 * 8).unwrap_or(0);
                        tctx.sigmask = saved_mask;
                        if let Some(sp) = tctx.safepoint.as_deref() {
                            sp.set_signal_mask(saved_mask);
                        }
                    }
                }
                let raw = x1 as i32;
                let ret = if raw == 0 { 1i64 } else { raw as i64 };
                StubResult::Return(ret as u64)
            }
            "getcontext" => {
                if x0 != 0 {
                    let mask = tctx
                        .safepoint
                        .as_deref()
                        .map(|sp| sp.signal_mask())
                        .unwrap_or(tctx.sigmask);
                    let mut snap = cpu.clone();
                    snap.pc = cpu.gpr[30];
                    let _ = write_guest_ucontext(
                        self.profile.kind,
                        mem,
                        x0,
                        &snap,
                        tctx.stack_base,
                        tctx.stack_size,
                        mask,
                    );
                }
                StubResult::Return(0)
            }

            // ---------------- Stdio (FILE*) ----------------
            "fopen" | "fopen64" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let mode_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 32)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(e) => {
                        self.set_errno(mem, tctx, e);
                        return StubResult::Return(0);
                    }
                };
                let mut opts = OpenOptions::new();
                if mode_s.contains('w') {
                    opts.write(true).create(true).truncate(true);
                    if mode_s.contains('+') { opts.read(true); }
                } else if mode_s.contains('a') {
                    opts.write(true).create(true).append(true);
                    if mode_s.contains('+') { opts.read(true); }
                } else {
                    opts.read(true);
                    if mode_s.contains('+') { opts.write(true); }
                }
                match opts.open(&resolved) {
                    Ok(f) => {
                        let handle = mem.alloc(16, 8).unwrap_or(0);
                        if handle == 0 {
                            return StubResult::Return(0);
                        }
                        self.fds.insert_stdio(handle, f);
                        StubResult::Return(handle)
                    }
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(0)
                    }
                }
            }
            "fread" => {
                // fread(ptr, size, nmemb, stream)
                let total = match x1.checked_mul(x2) {
                    Some(t) => t as usize,
                    None => return StubResult::Return(0),
                };
                if total == 0 || x1 == 0 {
                    return StubResult::Return(0);
                }
                let Some(mut f) = self.fds.clone_stdio(x3) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(0);
                };
                let mut buf = vec![0u8; total];
                let mut got_total = 0usize;
                while got_total < total {
                    match f.read(&mut buf[got_total..]) {
                        Ok(0) => {
                            self.fds.mark_stdio_eof(x3);
                            break;
                        }
                        Ok(n) => got_total += n,
                        Err(_) => break,
                    }
                }
                if got_total > 0 {
                    let _ = mem.write_bytes(x0, &buf[..got_total]);
                }
                StubResult::Return((got_total / x1 as usize) as u64)
            }
            "fwrite" => {
                // fwrite(ptr, size, nmemb, stream)
                let total = match x1.checked_mul(x2) {
                    Some(t) => t as usize,
                    None => return StubResult::Return(0),
                };
                if total == 0 || x1 == 0 {
                    return StubResult::Return(0);
                }
                let mut buf = vec![0u8; total];
                if mem.read_bytes(x0, &mut buf).is_err() {
                    return StubResult::Return(0);
                }
                if let Some(mut f) = self.fds.clone_stdio(x3) {
                    match f.write_all(&buf) {
                        Ok(()) => StubResult::Return(x2),
                        Err(_) => StubResult::Return(0),
                    }
                } else {
                    // Assume stdout/stderr (__sF + offset)
                    let msg = String::from_utf8_lossy(&buf).into_owned();
                    self.misc
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .log_buffer
                        .push(msg);
                    let _ = std::io::stderr().write_all(&buf);
                    StubResult::Return(x2)
                }
            }
            "fseek" | "fseeko" => {
                let offset = x1 as i64;
                let whence = x2 as i32;
                let Some(mut f) = self.fds.clone_stdio(x0) else {
                    return StubResult::Return(u64::MAX);
                };
                let pos = match whence {
                    0 => SeekFrom::Start(offset.max(0) as u64),
                    1 => SeekFrom::Current(offset),
                    2 => SeekFrom::End(offset),
                    _ => return StubResult::Return(u64::MAX),
                };
                match f.seek(pos) {
                    Ok(_) => {
                        self.fds.clear_stdio_eof(x0);
                        StubResult::Return(0)
                    }
                    Err(_) => StubResult::Return(u64::MAX),
                }
            }
            "ftello" => {
                let Some(mut f) = self.fds.clone_stdio(x0) else {
                    return StubResult::Return(u64::MAX);
                };
                match f.stream_position() {
                    Ok(p) => StubResult::Return(p),
                    Err(_) => StubResult::Return(u64::MAX),
                }
            }
            "fclose" => {
                if self.fds.remove_stdio(x0).is_some() {
                    let _ = mem.free(x0);
                }
                StubResult::Return(0)
            }
            "fflush" => StubResult::Return(0),
            "fputc" => StubResult::Return(x0 & 0xFF),
            "fprintf" | "vfprintf" => {
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 65536)).into_owned();
                let mut args = if sym == "fprintf" {
                    VarArgs::from_cpu(self.profile.kind, cpu, mem, 2)
                } else {
                    VarArgs::from_slice(&[])
                };
                let formatted = format_minimal(&fmt, &mut args, mem);
                self.misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .log_buffer
                    .push(formatted.clone());
                let _ = std::io::stderr().write_all(formatted.as_bytes());
                StubResult::Return(formatted.len() as u64)
            }
            "sprintf" => {
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 65536)).into_owned();
                let mut args = VarArgs::from_cpu(self.profile.kind, cpu, mem, 2);
                let formatted = format_minimal(&fmt, &mut args, mem);
                let written = write_snprintf_buf(mem, x0, 65536, formatted.as_bytes());
                StubResult::Return(written as u64)
            }
            "__vsnprintf_chk" => {
                // __vsnprintf_chk(s, maxlen, flag, slen, fmt, va)
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x4, 65536)).into_owned();
                let written = write_snprintf_buf(mem, x0, x1 as usize, fmt.as_bytes());
                StubResult::Return(written as u64)
            }
            "vasprintf" => {
                let fmt = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 65536)).into_owned();
                let mut bytes = fmt.into_bytes();
                let len = bytes.len();
                bytes.push(0);
                if let Ok(p) = mem.alloc(bytes.len() as u64, 1) {
                    let _ = mem.write_bytes(p, &bytes);
                    let _ = mem.write_u64(x0, p);
                    StubResult::Return(len as u64)
                } else {
                    StubResult::Return(u64::MAX)
                }
            }
            "sscanf" | "vsscanf" => StubResult::Return(0),
            "strlcpy" => {
                let src = read_cstr_bytes(mem, x1, 1 << 20);
                let n = x2 as usize;
                if n > 0 {
                    let copy_len = src.len().min(n - 1);
                    let _ = mem.write_bytes(x0, &src[..copy_len]);
                    let _ = mem.write_u8(x0 + copy_len as u64, 0);
                }
                StubResult::Return(src.len() as u64)
            }
            "strerror_r" => {
                let msg = b"error\0";
                if x1 != 0 && x2 > 0 {
                    let copy = msg.len().min(x2 as usize);
                    let _ = mem.write_bytes(x1, &msg[..copy]);
                    let _ = mem.write_u8(x1 + (copy - 1) as u64, 0);
                }
                StubResult::Return(0)
            }
            "atol" => {
                let s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 256))
                    .trim_start()
                    .to_string();
                StubResult::Return(parse_signed_prefix(&s, 10) as u64)
            }
            "strtoll_l" => {
                let s = read_cstr_bytes(mem, x0, 256);
                let (val, consumed) = parse_strtol(&s, x2 as i32);
                if x1 != 0 { let _ = mem.write_u64(x1, x0 + consumed as u64); }
                StubResult::Return(val as u64)
            }
            "strtoull_l" => {
                let s = read_cstr_bytes(mem, x0, 256);
                let (val, consumed) = parse_strtoul(&s, x2 as i32);
                if x1 != 0 { let _ = mem.write_u64(x1, x0 + consumed as u64); }
                StubResult::Return(val)
            }
            "strtod" | "strtold" | "strtold_l" => {
                let s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 256))
                    .trim_start()
                    .to_string();
                let v = s.parse::<f64>().unwrap_or(0.0);
                if x1 != 0 { let _ = mem.write_u64(x1, x0); }
                ret_f64(cpu, v)
            }
            "strtof" => {
                let s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 256))
                    .trim_start()
                    .to_string();
                let v = s.parse::<f32>().unwrap_or(0.0);
                if x1 != 0 { let _ = mem.write_u64(x1, x0); }
                ret_f32(cpu, v)
            }
            "div" => {
                let a = x0 as i32;
                let b = (x1 as i32).max(1);
                let q = (a / b) as u32 as u64;
                let r = (a % b) as u32 as u64;
                StubResult::Return(q | (r << 32))
            }

            // ---------------- Locale / ctype / wide chars (C locale) ----------------
            "newlocale" | "uselocale" => {
                let existing = self
                    .misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .locale_dummy;
                if existing != 0 {
                    return StubResult::Return(existing);
                }
                let addr = mem.alloc(64, 8).unwrap_or(0);
                if addr != 0 {
                    let _ = mem.write_bytes(addr, &[0u8; 64]);
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if m.locale_dummy == 0 {
                        m.locale_dummy = addr;
                        return StubResult::Return(addr);
                    }
                    let prev = m.locale_dummy;
                    drop(m);
                    let _ = mem.free(addr);
                    return StubResult::Return(prev);
                }
                StubResult::Return(0)
            }
            "freelocale" => StubResult::Return(0),
            "setlocale" => {
                let existing = self
                    .misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .locale_dummy;
                if existing != 0 {
                    return StubResult::Return(existing);
                }
                let addr = mem.alloc(64, 8).unwrap_or(0);
                if addr != 0 {
                    let _ = mem.write_bytes(addr, b"C\0");
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if m.locale_dummy == 0 {
                        m.locale_dummy = addr;
                        return StubResult::Return(addr);
                    }
                    let prev = m.locale_dummy;
                    drop(m);
                    let _ = mem.free(addr);
                    return StubResult::Return(prev);
                }
                StubResult::Return(0)
            }
            "localeconv" => {
                let existing = self
                    .misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .lconv_dummy;
                if existing != 0 {
                    return StubResult::Return(existing);
                }
                if let (Ok(p), Ok(dot), Ok(empty)) =
                    (mem.alloc(128, 8), mem.alloc(4, 1), mem.alloc(4, 1))
                {
                    let _ = mem.write_bytes(dot, b".\0");
                    let _ = mem.write_bytes(empty, b"\0");
                    let _ = mem.write_bytes(p, &[0u8; 128]);
                    for i in 0..16u64 {
                        let _ = mem.write_u64(p + i * 8, if i == 0 { dot } else { empty });
                    }
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if m.lconv_dummy == 0 {
                        m.lconv_dummy = p;
                        return StubResult::Return(p);
                    }
                    let prev = m.lconv_dummy;
                    drop(m);
                    let _ = mem.free(p);
                    let _ = mem.free(dot);
                    let _ = mem.free(empty);
                    return StubResult::Return(prev);
                }
                StubResult::Return(0)
            }
            "__ctype_get_mb_cur_max" => StubResult::Return(1),
            "isalpha" | "iswalpha" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_alphabetic()) as u64),
            "islower" | "iswlower" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_lowercase()) as u64),
            "isupper" | "iswupper" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_uppercase()) as u64),
            "isspace" | "iswspace" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_whitespace()) as u64),
            "isxdigit" | "iswxdigit" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_hexdigit()) as u64),
            "iswdigit" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_digit()) as u64),
            "iswblank" => StubResult::Return(matches!(x0 as u32, 0x09 | 0x20) as u64),
            "iswcntrl" => StubResult::Return(((x0 as u32) < 0x20 || (x0 as u32) == 0x7F) as u64),
            "iswprint" => StubResult::Return(((x0 as u32) >= 0x20 && (x0 as u32) < 0x7F) as u64),
            "iswpunct" => StubResult::Return((x0 as u32 <= 127 && (x0 as u8).is_ascii_punctuation()) as u64),
            "tolower" | "towlower" => StubResult::Return(if (x0 as u32) <= 127 { (x0 as u8).to_ascii_lowercase() as u64 } else { x0 }),
            "toupper" | "towupper" => StubResult::Return(if (x0 as u32) <= 127 { (x0 as u8).to_ascii_uppercase() as u64 } else { x0 }),
            "btowc" => StubResult::Return(if (x0 as i32) < 0 || x0 > 127 { u32::MAX as u64 } else { x0 }),
            "wctob" => StubResult::Return(if (x0 as u32) > 127 { u32::MAX as u64 } else { x0 }),
            "strcoll" => {
                let a = read_cstr_bytes(mem, x0, 1 << 20);
                let b = read_cstr_bytes(mem, x1, 1 << 20);
                StubResult::Return((a.cmp(&b) as i32) as i64 as u64)
            }
            "wcslen" => {
                let mut n = 0u64;
                while n < (1 << 20) {
                    if mem.read_u32(x0 + n * 4).unwrap_or(0) == 0 { break; }
                    n += 1;
                }
                StubResult::Return(n)
            }
            "wmemcpy" | "wmemmove" => {
                let bytes_len = (x2 as usize).saturating_mul(4);
                let mut buf = vec![0u8; bytes_len];
                if bytes_len > 0 && mem.read_bytes(x1, &mut buf).is_ok() {
                    let _ = mem.write_bytes(x0, &buf);
                }
                StubResult::Return(x0)
            }
            "wmemset" => {
                let v = x1 as u32;
                for i in 0..x2 {
                    let _ = mem.write_u32(x0 + i * 4, v);
                }
                StubResult::Return(x0)
            }
            "wmemcmp" => {
                for i in 0..x2 {
                    let a = mem.read_u32(x0 + i * 4).unwrap_or(0);
                    let b = mem.read_u32(x1 + i * 4).unwrap_or(0);
                    if a != b {
                        return StubResult::Return((if a < b { -1i32 } else { 1i32 }) as i64 as u64);
                    }
                }
                StubResult::Return(0)
            }
            "wmemchr" => {
                let ch = x1 as u32;
                for i in 0..x2 {
                    let a = mem.read_u32(x0 + i * 4).unwrap_or(0);
                    if a == ch {
                        return StubResult::Return(x0 + i * 4);
                    }
                }
                StubResult::Return(0)
            }
            "mbrlen" | "mbrtowc" | "wcrtomb" | "mbsrtowcs" | "mbsnrtowcs" | "wcsnrtombs"
            | "mbtowc" | "wcscoll" | "wcsxfrm" | "strxfrm" | "swprintf" => StubResult::Return(0),

            // ---------------- Extra Math ----------------
            "sincos" => {
                let v = f0(cpu);
                if x0 != 0 { let _ = mem.write_u64(x0, v.sin().to_bits()); }
                if x1 != 0 { let _ = mem.write_u64(x1, v.cos().to_bits()); }
                StubResult::Return(0)
            }
            "sincosf" => {
                let v = f0s(cpu);
                if x0 != 0 { let _ = mem.write_u32(x0, v.sin().to_bits()); }
                if x1 != 0 { let _ = mem.write_u32(x1, v.cos().to_bits()); }
                StubResult::Return(0)
            }
            "cbrt" => ret_f64(cpu, f0(cpu).cbrt()),
            "hypot" => ret_f64(cpu, f0(cpu).hypot(f1(cpu))),
            "exp2f" => ret_f32(cpu, f0s(cpu).exp2()),
            "logb" => ret_f64(cpu, f0(cpu).abs().log2().floor()),
            "scalbn" => ret_f64(cpu, f0(cpu) * (2.0f64).powi(x0 as i32)),
            "modf" => {
                let v = f0(cpu);
                let i = v.trunc();
                if x0 != 0 { let _ = mem.write_u64(x0, i.to_bits()); }
                ret_f64(cpu, v - i)
            }
            "modff" => {
                let v = f0s(cpu);
                let i = v.trunc();
                if x0 != 0 { let _ = mem.write_u32(x0, i.to_bits()); }
                ret_f32(cpu, v - i)
            }
            "sinh" => ret_f64(cpu, f0(cpu).sinh()),
            "sinhf" => ret_f32(cpu, f0s(cpu).sinh()),
            "cosh" => ret_f64(cpu, f0(cpu).cosh()),
            "coshf" => ret_f32(cpu, f0s(cpu).cosh()),
            "tanh" => ret_f64(cpu, f0(cpu).tanh()),
            "tanhf" => ret_f32(cpu, f0s(cpu).tanh()),
            "acosh" => ret_f64(cpu, f0(cpu).acosh()),
            "asinh" => ret_f64(cpu, f0(cpu).asinh()),
            "atanh" => ret_f64(cpu, f0(cpu).atanh()),

            // ---------------- System / FS / Time / Network safe stubs ----------------
            "getenv" => StubResult::Return(0),
            "setenv" | "unsetenv" | "chdir" | "chmod" | "fchmod" | "ioctl"
            | "isatty" | "pipe" | "futimens" | "utime" | "utimes"
            | "link" | "symlink" | "srand48" => {
                StubResult::Return(0)
            }
            "fsync" | "fdatasync" => {
                let fd = x0 as i32;
                if (0..=2).contains(&fd) {
                    return StubResult::Return(0);
                }
                if let Some(file) = self.fds.clone_fd(fd) {
                    match file.sync_data() {
                        Ok(()) => StubResult::Return(0),
                        Err(e) => {
                            self.set_errno(mem, tctx, self.map_io_err(&e));
                            StubResult::Return(u64::MAX)
                        }
                    }
                } else {
                    StubResult::Return(0)
                }
            }
            "ftruncate" | "ftruncate64" => {
                let fd = x0 as i32;
                let len = x1 as i64;
                if len < 0 {
                    self.set_errno(mem, tctx, self.profile.einval);
                    return StubResult::Return(u64::MAX);
                }
                let Some(file) = self.fds.clone_fd(fd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                match file.set_len(len as u64) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "mkdir" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                match std::fs::create_dir(&resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "mkdirat" => {
                let dirfd = x0 as i32;
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let resolved = match self.confine_path_at(dirfd, &path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                match std::fs::create_dir(&resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "rmdir" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                match std::fs::remove_dir(&resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "unlink" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                match std::fs::remove_file(&resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "unlinkat" => {
                let dirfd = x0 as i32;
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let flags = x2 as i32;
                let resolved = match self.confine_path_at(dirfd, &path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                let at_removedir = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 0x200,
                    AbiProfileKind::DarwinArm64 => 0x0080,
                };
                let res = if (flags & at_removedir) != 0 {
                    std::fs::remove_dir(&resolved)
                } else {
                    std::fs::remove_file(&resolved)
                };
                match res {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "remove" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                let res = match std::fs::symlink_metadata(&resolved) {
                    Ok(meta) if meta.is_dir() => std::fs::remove_dir(&resolved),
                    Ok(_) => std::fs::remove_file(&resolved),
                    Err(e) => Err(e),
                };
                match res {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "rename" => {
                let old_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let new_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let old_resolved = match self.confine_path(&old_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                let new_resolved = match self.confine_path(&new_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&old_resolved) || self.is_allowed_root(&new_resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                match std::fs::rename(&old_resolved, &new_resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "renameat" => {
                let old_dirfd = x0 as i32;
                let old_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x1, 4096)).into_owned();
                let new_dirfd = x2 as i32;
                let new_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x3, 4096)).into_owned();
                let old_resolved = match self.confine_path_at(old_dirfd, &old_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                let new_resolved = match self.confine_path_at(new_dirfd, &new_s) {
                    Ok(p) => p,
                    Err(err) => {
                        self.set_errno(mem, tctx, err);
                        return StubResult::Return(u64::MAX);
                    }
                };
                if self.is_allowed_root(&old_resolved) || self.is_allowed_root(&new_resolved) {
                    self.set_errno(mem, tctx, self.profile.eacces);
                    return StubResult::Return(u64::MAX);
                }
                match std::fs::rename(&old_resolved, &new_resolved) {
                    Ok(()) => StubResult::Return(0),
                    Err(e) => {
                        self.set_errno(mem, tctx, self.map_io_err(&e));
                        StubResult::Return(u64::MAX)
                    }
                }
            }
            "dup" => {
                let oldfd = x0 as i32;
                if let Some(cloned) = self.fds.clone_fd(oldfd) {
                    let newfd = self.fds.insert_next_fd(cloned);
                    StubResult::Return(newfd as i64 as u64)
                } else if (0..=2).contains(&oldfd) {
                    StubResult::Return(oldfd as i64 as u64)
                } else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    StubResult::Return(u64::MAX)
                }
            }
            "dup2" => {
                let oldfd = x0 as i32;
                let newfd = x1 as i32;
                if newfd < 0 {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                }
                if oldfd == newfd {
                    return if (0..=2).contains(&oldfd) || self.fds.contains_fd(oldfd) {
                        StubResult::Return(newfd as i64 as u64)
                    } else {
                        self.set_errno(mem, tctx, self.profile.ebadf);
                        StubResult::Return(u64::MAX)
                    };
                }
                let Some(cloned) = self.fds.clone_fd(oldfd) else {
                    self.set_errno(mem, tctx, self.profile.ebadf);
                    return StubResult::Return(u64::MAX);
                };
                self.fds.insert_at_fd(newfd, cloned);
                StubResult::Return(newfd as i64 as u64)
            }
            "fcntl" => {
                let fd = x0 as i32;
                let cmd = x1 as i32;
                let f_dupfd_cloexec = match self.profile.kind {
                    AbiProfileKind::AndroidBionic => 1030,
                    AbiProfileKind::DarwinArm64 => 67,
                };
                if cmd == 0 || cmd == f_dupfd_cloexec {
                    let min_fd = x2 as i32;
                    let Some(cloned) = self.fds.clone_fd(fd) else {
                        self.set_errno(mem, tctx, self.profile.ebadf);
                        return StubResult::Return(u64::MAX);
                    };
                    let newfd = self.fds.insert_next_fd_min(cloned, min_fd);
                    StubResult::Return(newfd as i64 as u64)
                } else if (1..=4).contains(&cmd) {
                    // F_GETFD / F_SETFD / F_GETFL / F_SETFL
                    StubResult::Return(0)
                } else {
                    StubResult::Return(0)
                }
            }
            "lrand48" => StubResult::Return(12345),
            "getpid" => StubResult::Return(1000),
            "gettid" => StubResult::Return(tctx.tid),
            "geteuid" | "getegid" => StubResult::Return(10000),
            "getcwd" => {
                let cwd = b"/\0";
                if x0 != 0 && x1 >= 2 {
                    let _ = mem.write_bytes(x0, cwd);
                    StubResult::Return(x0)
                } else {
                    StubResult::Return(0)
                }
            }
            "uname" => {
                if x0 != 0 {
                    let zeros = [0u8; 390];
                    let _ = mem.write_bytes(x0, &zeros);
                    let _ = mem.write_bytes(x0, b"Linux\0");
                    let _ = mem.write_bytes(x0 + 65, b"localhost\0");
                    let _ = mem.write_bytes(x0 + 130, b"5.15.0\0");
                    let _ = mem.write_bytes(x0 + 260, b"aarch64\0");
                }
                StubResult::Return(0)
            }
            "lstat" | "lstat64" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let resolved = match self.confine_path(&path_s) {
                    Ok(p) => p,
                    Err(e) => {
                        self.set_errno(mem, tctx, e);
                        return StubResult::Return(u64::MAX);
                    }
                };
                self.stat_resolved_path(&resolved, x1, true, mem, tctx)
            }
            "opendir" => {
                let path_s = String::from_utf8_lossy(&read_cstr_bytes(mem, x0, 4096)).into_owned();
                let trimmed = path_s.trim_end_matches('/');
                let entries: Vec<(String, u8)> =
                    if trimmed == "/proc/self/task" || trimmed == "/proc/1000/task" {
                        let tids = {
                            let sps = self
                                .misc
                                .inner
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .safepoints
                                .clone();
                            match sps {
                                Some(s) => s.live_tids(),
                                None => vec![tctx.tid],
                            }
                        };
                        let mut v = Vec::with_capacity(tids.len() + 2);
                        v.push((".".to_string(), 4));
                        v.push(("..".to_string(), 4));
                        for tid in tids {
                            v.push((tid.to_string(), 4));
                        }
                        v
                    } else {
                        let resolved = match self.confine_path(&path_s) {
                            Ok(p) => p,
                            Err(e) => {
                                self.set_errno(mem, tctx, e);
                                return StubResult::Return(0);
                            }
                        };
                        let rd = match std::fs::read_dir(&resolved) {
                            Ok(rd) => rd,
                            Err(e) => {
                                self.set_errno(mem, tctx, self.map_io_err(&e));
                                return StubResult::Return(0);
                            }
                        };
                        let mut v = vec![(".".to_string(), 4u8), ("..".to_string(), 4u8)];
                        for entry in rd.flatten() {
                            let name = entry.file_name().to_string_lossy().into_owned();
                            let d_type = match entry.file_type() {
                                Ok(ft) if ft.is_dir() => 4,
                                Ok(ft) if ft.is_file() => 8,
                                Ok(ft) if ft.is_symlink() => 10,
                                _ => 0,
                            };
                            v.push((name, d_type));
                        }
                        v
                    };
                if let Ok(dirent_buf) = mem.alloc(280, 8) {
                    let handle = dirent_buf;
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    m.virtual_dirs.insert(
                        handle,
                        VirtualDirState {
                            entries,
                            idx: 0,
                            dirent_buf,
                        },
                    );
                    return StubResult::Return(handle);
                }
                self.set_errno(mem, tctx, self.profile.eagain);
                StubResult::Return(0)
            }
            "readdir" | "readdir64" => {
                let next_entry = {
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(dir) = m.virtual_dirs.get_mut(&x0) {
                        if dir.idx < dir.entries.len() {
                            let idx = dir.idx;
                            dir.idx += 1;
                            let (ref name, d_type) = dir.entries[idx];
                            Some((dir.dirent_buf, idx, name.clone(), d_type))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some((buf, idx, name, d_type)) = next_entry {
                    let _ = mem.write_bytes(buf, &[0u8; 280]);
                    let name_bytes = name.as_bytes();
                    let nlen = name_bytes.len().min(254);
                    let ino = (idx as u64) + 1;
                    match self.profile.kind {
                        AbiProfileKind::AndroidBionic => {
                            // Bionic AArch64 `struct dirent`:
                            //   +0:  uint64_t d_ino
                            //   +8:  int64_t  d_off
                            //   +16: uint16_t d_reclen
                            //   +18: uint8_t  d_type (DT_DIR=4, DT_REG=8, DT_LNK=10)
                            //   +19: char     d_name[256]
                            let _ = mem.write_u64(buf, ino);
                            let _ = mem.write_u64(buf + 8, (idx as u64) + 1);
                            let _ = mem.write_u16(buf + 16, 280);
                            let _ = mem.write_u8(buf + 18, d_type);
                            let _ = mem.write_bytes(buf + 19, &name_bytes[..nlen]);
                            let _ = mem.write_u8(buf + 19 + nlen as u64, 0);
                        }
                        AbiProfileKind::DarwinArm64 => {
                            // Darwin ARM64 `struct dirent` (64-bit inode):
                            //   +0:  uint64_t d_ino
                            //   +8:  uint64_t d_seekoff
                            //   +16: uint16_t d_reclen
                            //   +18: uint16_t d_namlen
                            //   +20: uint8_t  d_type (DT_DIR=4, DT_REG=8, DT_LNK=10)
                            //   +21: char     d_name[...]
                            let _ = mem.write_u64(buf, ino);
                            let _ = mem.write_u64(buf + 8, (idx as u64) + 1);
                            let _ = mem.write_u16(buf + 16, 280);
                            let _ = mem.write_u16(buf + 18, nlen as u16);
                            let _ = mem.write_u8(buf + 20, d_type);
                            let _ = mem.write_bytes(buf + 21, &name_bytes[..nlen]);
                            let _ = mem.write_u8(buf + 21 + nlen as u64, 0);
                        }
                    }
                    return StubResult::Return(buf);
                }
                StubResult::Return(0)
            }
            "closedir" => {
                let removed = {
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    m.virtual_dirs.remove(&x0)
                };
                if let Some(dir) = removed {
                    let _ = mem.free(dir.dirent_buf);
                    return StubResult::Return(0);
                }
                self.set_errno(mem, tctx, self.profile.ebadf);
                StubResult::Return(u64::MAX)
            }
            "readlink" | "poll" | "select" | "sendfile" => {
                self.set_errno(mem, tctx, self.profile.enosys);
                StubResult::Return(u64::MAX)
            }
            "syscall" => {
                if self.profile.kind == AbiProfileKind::AndroidBionic {
                    match x0 {
                        // SYS_tkill (130 = 0x82): syscall(130, tid, sig)
                        130 => {
                            let target_tid = x1 as i32;
                            let sig = x2 as i32;
                            if target_tid <= 0 {
                                self.set_errno(mem, tctx, self.profile.einval);
                                return StubResult::Return(u64::MAX);
                            }
                            return match self.send_signal_to_tid(target_tid as u64, sig, tctx) {
                                Ok(()) => StubResult::Return(0),
                                Err(e) => {
                                    self.set_errno(mem, tctx, e);
                                    StubResult::Return(u64::MAX)
                                }
                            };
                        }
                        // SYS_tgkill (131 = 0x83): syscall(131, tgid, tid, sig)
                        131 => {
                            let tgid = x1 as i32;
                            let target_tid = x2 as i32;
                            let sig = x3 as i32;
                            if tgid <= 0 || target_tid <= 0 {
                                self.set_errno(mem, tctx, self.profile.einval);
                                return StubResult::Return(u64::MAX);
                            }
                            if tgid != 1000 {
                                self.set_errno(mem, tctx, POSIX_ESRCH);
                                return StubResult::Return(u64::MAX);
                            }
                            return match self.send_signal_to_tid(target_tid as u64, sig, tctx) {
                                Ok(()) => StubResult::Return(0),
                                Err(e) => {
                                    self.set_errno(mem, tctx, e);
                                    StubResult::Return(u64::MAX)
                                }
                            };
                        }
                        // SYS_gettid (178 = 0xb2)
                        178 => return StubResult::Return(tctx.tid),
                        // SYS_getpid (172 = 0xac)
                        172 => return StubResult::Return(1000),
                        // SYS_getrandom (278 = 0x116): syscall(278, buf, buflen, flags)
                        278 => {
                            let buf_addr = x1;
                            let len = (x2 as usize).min(64 * 1024);
                            if buf_addr != 0 && len > 0 {
                                let mut state = 0x9E37_79B9_7F4A_7C15u64
                                    ^ (self.start_instant.elapsed().as_nanos() as u64)
                                    ^ tctx.tid;
                                let mut out = vec![0u8; len];
                                for b in &mut out {
                                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                                    let v = (state >> 33) as u8;
                                    *b = if v == 0 { 0x5A } else { v };
                                }
                                let _ = mem.write_bytes(buf_addr, &out);
                            }
                            return StubResult::Return(len as u64);
                        }
                        _ => {}
                    }
                }
                self.set_errno(mem, tctx, self.profile.enosys);
                StubResult::Return(u64::MAX)
            }
            "time" => {
                let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                if x0 != 0 { let _ = mem.write_u64(x0, secs); }
                StubResult::Return(secs)
            }
            "localtime" | "gmtime" => {
                let existing = self
                    .misc
                    .inner
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .time_buf;
                if existing != 0 {
                    return StubResult::Return(existing);
                }
                if let Ok(p) = mem.alloc(64, 8) {
                    let _ = mem.write_bytes(p, &[0u8; 64]);
                    let mut m = self.misc.inner.lock().unwrap_or_else(|e| e.into_inner());
                    if m.time_buf == 0 {
                        m.time_buf = p;
                        return StubResult::Return(p);
                    }
                    let prev = m.time_buf;
                    drop(m);
                    let _ = mem.free(p);
                    return StubResult::Return(prev);
                }
                StubResult::Return(0)
            }
            "mktime" => StubResult::Return(0),
            "difftime" => ret_f64(cpu, f0(cpu) - f1(cpu)),
            "strftime" => {
                if x0 != 0 && x1 > 0 { let _ = mem.write_u8(x0, 0); }
                StubResult::Return(0)
            }
            "clock" => StubResult::Return(self.start_instant.elapsed().as_micros() as u64),
            "clock_getres" => {
                if x1 != 0 {
                    let _ = mem.write_u64(x1, 0);
                    let _ = mem.write_u64(x1 + 8, 1);
                }
                StubResult::Return(0)
            }
            "dlerror" => StubResult::Return(0),
            "socket" | "connect" | "bind" | "listen" | "accept" | "send" | "sendto" | "sendmsg"
            | "recvfrom" | "recvmsg" | "setsockopt" | "getsockopt" | "getaddrinfo"
            | "getnameinfo" | "gethostname" | "shutdown" | "getpeername" | "getsockname"
            | "inet_pton" | "inet_ntop" => {
                self.set_errno(mem, tctx, self.profile.enosys);
                StubResult::Return(if sym == "inet_ntop" { 0 } else { u64::MAX })
            }
            "freeaddrinfo" => StubResult::Return(0),
            "qsort" | "bsearch" => {
                // Handled in Arm64Process when callback needed; safe no-op fallback.
                StubResult::Return(0)
            }

            _ => StubResult::Unhandled(symbol.to_string()),
        }
    }

    fn open_resolved_path(
        &self,
        resolved: &Path,
        flags: i32,
        mem: &GuestMemory,
        tctx: &mut ThreadExecContext,
    ) -> StubResult {
        let access = flags & 3;
        let mut opts = OpenOptions::new();
        if access == self.profile.o_rdonly {
            opts.read(true);
        } else if access == self.profile.o_wronly {
            opts.write(true);
        } else if access == self.profile.o_rdwr {
            opts.read(true).write(true);
        }
        let o_excl = match self.profile.kind {
            AbiProfileKind::AndroidBionic => 0x80,
            AbiProfileKind::DarwinArm64 => 0x0800,
        };
        if flags & self.profile.o_creat != 0 {
            if flags & o_excl != 0 {
                opts.create_new(true);
            } else {
                opts.create(true);
            }
        }
        if flags & self.profile.o_trunc != 0 {
            opts.truncate(true);
        }
        if flags & self.profile.o_append != 0 {
            opts.append(true);
        }
        match opts.open(resolved) {
            Ok(file) => {
                let fd = self.fds.insert_next_fd(file);
                StubResult::Return(fd as i64 as u64)
            }
            Err(e) => {
                self.set_errno(mem, tctx, self.map_io_err(&e));
                StubResult::Return(u64::MAX)
            }
        }
    }

    fn stat_resolved_path(
        &self,
        resolved: &Path,
        stat_buf: u64,
        nofollow: bool,
        mem: &GuestMemory,
        tctx: &mut ThreadExecContext,
    ) -> StubResult {
        let meta = if nofollow {
            std::fs::symlink_metadata(resolved)
        } else {
            std::fs::metadata(resolved)
        };
        match meta {
            Ok(meta) => {
                write_guest_stat(mem, self.profile.kind, stat_buf, meta.is_dir(), meta.len());
                StubResult::Return(0)
            }
            Err(e) => {
                self.set_errno(mem, tctx, self.map_io_err(&e));
                StubResult::Return(u64::MAX)
            }
        }
    }

    /// Collect all canonicalized existing host directories that guest absolute paths may access:
    /// `guest_root`, any explicitly configured extra roots (`WIRE_EXTRA_ROOTS`, `WIRE_ALLOWED_PATHS`,
    /// `PROSCENIA_PERSISTENT_DATA_PATH`, or `add_extra_root`), and existing host Proscenia app-data
    /// directories (never `/`).
    fn collect_allowed_roots(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut push_unique = |p: PathBuf| {
            if p.parent().is_some() && !out.contains(&p) {
                out.push(p);
            }
        };
        if let Some(ref root) = self.guest_root {
            push_unique(root.clone());
        }
        for candidate in self
            .extra_roots
            .iter()
            .cloned()
            .chain(default_proscenia_data_roots())
        {
            if !candidate.is_absolute() || candidate.parent().is_none() {
                continue;
            }
            if let Ok(canon) = candidate.canonicalize() {
                if canon.is_dir() && canon.parent().is_some() {
                    push_unique(canon);
                }
            }
        }
        out
    }

    fn is_allowed_root(&self, path: &Path) -> bool {
        let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        self.collect_allowed_roots().iter().any(|r| r == &canon)
    }

    /// Resolve a clean absolute path (containing NO `ParentDir` components) against `allowed_roots`.
    ///
    /// - Returns `Ok(Some(resolved))` if the deepest existing ancestor canonicalizes strictly
    ///   underneath an allowed root (allowing new files/subdirs such as `SaveFile.es3.tmp` to be
    ///   created without falling back to `<guest_root>/Users/...`).
    /// - Returns `Err(EACCES)` if any ancestor traversed through an allowed root and escaped via a
    ///   symlink (including dangling symlinks inside an allowed root).
    /// - Returns `Ok(None)` if the path does not target any allowed host root (caller falls back to
    ///   guest-relative confinement under `guest_root`).
    fn resolve_clean_abs_against_roots(
        &self,
        norm_path: &Path,
        precomputed_roots: Option<&[PathBuf]>,
    ) -> Result<Option<PathBuf>, i32> {
        let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
        let mut cur: &Path = norm_path;
        let (real_ancestor, was_symlink) = loop {
            match std::fs::symlink_metadata(cur) {
                Ok(meta) => {
                    let is_link = meta.file_type().is_symlink();
                    match cur.canonicalize() {
                        Ok(real) => break (Some(real), is_link),
                        Err(_) => break (None, is_link),
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if let Some(name) = cur.file_name() {
                        tail.push(name);
                        cur = match cur.parent() {
                            Some(p) => p,
                            None => return Ok(None),
                        };
                    } else {
                        return Ok(None);
                    }
                }
                Err(e) => {
                    // E.g. ENOTDIR on `<allowed_root>/file.txt/child`: propagate error if parent
                    // lies inside an allowed root, otherwise treat as unrelated guest path.
                    if let Some(parent) = cur.parent() {
                        if let Ok(real_parent) = parent.canonicalize() {
                            let owned_roots;
                            let roots = match precomputed_roots {
                                Some(r) => r,
                                None => {
                                    owned_roots = self.collect_allowed_roots();
                                    &owned_roots
                                }
                            };
                            if roots.iter().any(|r| real_parent.starts_with(r)) {
                                return Err(self.map_io_err(&e));
                            }
                        }
                    }
                    return Ok(None);
                }
            }
        };

        if let Some(real) = real_ancestor {
            if real.parent().is_none() && !was_symlink {
                return Ok(None);
            }
            let owned_roots;
            let roots = match precomputed_roots {
                Some(r) => r,
                None => {
                    owned_roots = self.collect_allowed_roots();
                    &owned_roots
                }
            };
            if roots.iter().any(|r| real.starts_with(r)) {
                let mut out = real;
                for c in tail.into_iter().rev() {
                    out.push(c);
                }
                if roots.iter().any(|r| out.starts_with(r)) {
                    return Ok(Some(out));
                }
                return Err(self.profile.eacces);
            }
            // `real` is outside all allowed roots. Reject with EACCES if any lexical ancestor of
            // `cur` canonicalized inside an allowed root (symlink escape inside allowed root).
            let mut anc = cur.parent();
            while let Some(p) = anc {
                if p.parent().is_none() {
                    break;
                }
                if let Ok(rp) = p.canonicalize() {
                    if roots.iter().any(|r| rp.starts_with(r)) {
                        return Err(self.profile.eacces);
                    }
                }
                anc = p.parent();
            }
            return Ok(None);
        }

        // `canonicalize` failed on an existing entry (e.g. dangling symlink). Reject with EACCES if
        // its parent lives inside an allowed root.
        let owned_roots;
        let roots = match precomputed_roots {
            Some(r) => r,
            None => {
                owned_roots = self.collect_allowed_roots();
                &owned_roots
            }
        };
        let mut anc = cur.parent();
        while let Some(p) = anc {
            if p.parent().is_none() {
                break;
            }
            if let Ok(rp) = p.canonicalize() {
                if roots.iter().any(|r| rp.starts_with(r)) {
                    return Err(self.profile.eacces);
                }
            }
            anc = p.parent();
        }
        Ok(None)
    }

    fn confine_absolute_host_path(&self, raw: &str) -> Result<Option<PathBuf>, i32> {
        let mut has_parent_dir = false;
        for part in Path::new(raw).components() {
            match part {
                std::path::Component::Prefix(_) => return Err(self.profile.eacces),
                std::path::Component::ParentDir => has_parent_dir = true,
                _ => {}
            }
        }
        if !has_parent_dir {
            let mut norm = PathBuf::from("/");
            for part in Path::new(raw).components() {
                if let std::path::Component::Normal(c) = part {
                    norm.push(c);
                }
            }
            return self.resolve_clean_abs_against_roots(&norm, None);
        }

        // Path contains `..`: walk component-by-component and reject any attempt to traverse out
        // of an allowed root once entered.
        let roots = self.collect_allowed_roots();
        let mut cur = PathBuf::from("/");
        let mut entered_root: Option<PathBuf> = None;
        let mut depth_in_root: usize = 0;

        for part in Path::new(raw).components() {
            match part {
                std::path::Component::RootDir | std::path::Component::CurDir => {}
                std::path::Component::Prefix(_) => return Err(self.profile.eacces),
                std::path::Component::Normal(c) => {
                    cur.push(c);
                    if entered_root.is_some() {
                        depth_in_root += 1;
                    } else if let Ok(real) = cur.canonicalize() {
                        if let Some(matched) = roots.iter().find(|r| real.starts_with(r)) {
                            entered_root = Some(matched.clone());
                            depth_in_root = 0;
                        }
                    }
                }
                std::path::Component::ParentDir => {
                    if entered_root.is_some() {
                        if depth_in_root == 0 {
                            return Err(self.profile.eacces);
                        }
                        depth_in_root -= 1;
                        cur.pop();
                    } else if !cur.pop() {
                        // Trying to pop above `/`: let guest-root confinement reject with EACCES.
                        return Ok(None);
                    }
                }
            }
        }

        self.resolve_clean_abs_against_roots(&cur, Some(&roots))
    }

    fn confine_path_at(&self, dirfd: i32, raw: &str) -> Result<PathBuf, i32> {
        if raw.is_empty() || raw.contains('\0') {
            return Err(self.profile.einval);
        }
        if raw.starts_with('/') {
            return self.confine_path(raw);
        }
        let at_fdcwd = match self.profile.kind {
            AbiProfileKind::AndroidBionic => -100,
            AbiProfileKind::DarwinArm64 => -2,
        };
        if dirfd == at_fdcwd {
            self.confine_path(raw)
        } else {
            Err(self.profile.ebadf)
        }
    }

    fn confine_path(&self, raw: &str) -> Result<PathBuf, i32> {
        if raw.is_empty() || raw.contains('\0') {
            return Err(self.profile.einval);
        }
        // If caller passed a host absolute path inside `guest_root` or an allowed extra root
        // (e.g., `il2cpp_set_data_dir` or `Application.persistentDataPath` under Proscenia's
        // app-data directory / `WIRE_EXTRA_ROOTS`), verify confinement strictly under that root.
        if raw.starts_with('/') {
            if let Some(resolved) = self.confine_absolute_host_path(raw)? {
                return Ok(resolved);
            }
        }
        let root = self.guest_root.as_ref().ok_or(self.profile.enoent)?;
        let mut p = root.clone();
        for part in Path::new(raw).components() {
            match part {
                std::path::Component::RootDir | std::path::Component::CurDir => {}
                std::path::Component::ParentDir => {
                    if p == *root {
                        return Err(self.profile.eacces);
                    }
                    p.pop();
                }
                std::path::Component::Normal(c) => p.push(c),
                std::path::Component::Prefix(_) => return Err(self.profile.eacces),
            }
        }
        let mut ancestor = p.as_path();
        loop {
            match std::fs::symlink_metadata(ancestor) {
                Ok(_) => {
                    let real = ancestor.canonicalize().map_err(|e| self.map_io_err(&e))?;
                    if !real.starts_with(root) {
                        return Err(self.profile.eacces);
                    }
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    ancestor = ancestor.parent().ok_or(self.profile.eacces)?;
                }
                Err(e) => return Err(self.map_io_err(&e)),
            }
        }
        if !p.starts_with(root) {
            return Err(self.profile.eacces);
        }
        Ok(p)
    }

    fn map_io_err(&self, e: &std::io::Error) -> i32 {
        match e.kind() {
            std::io::ErrorKind::NotFound => self.profile.enoent,
            std::io::ErrorKind::PermissionDenied => self.profile.eacces,
            std::io::ErrorKind::AlreadyExists => self.profile.eexist,
            std::io::ErrorKind::InvalidInput => self.profile.einval,
            std::io::ErrorKind::NotADirectory => POSIX_ENOTDIR,
            std::io::ErrorKind::IsADirectory => POSIX_EISDIR,
            std::io::ErrorKind::DirectoryNotEmpty => match self.profile.kind {
                AbiProfileKind::AndroidBionic => POSIX_ENOTEMPTY_LINUX,
                AbiProfileKind::DarwinArm64 => POSIX_ENOTEMPTY_DARWIN,
            },
            _ => self.profile.einval,
        }
    }
}

fn parse_extra_roots_var(val: &std::ffi::OsStr) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in std::env::split_paths(val) {
        if p.is_absolute() && p.parent().is_some() {
            out.push(p);
        }
    }
    out
}

fn load_env_extra_roots() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for var in ["WIRE_EXTRA_ROOTS", "WIRE_ALLOWED_PATHS"] {
        if let Some(val) = std::env::var_os(var) {
            out.extend(parse_extra_roots_var(&val));
        }
    }
    if let Some(val) = std::env::var_os("PROSCENIA_PERSISTENT_DATA_PATH") {
        let p = PathBuf::from(val);
        if p.is_absolute() && p.parent().is_some() {
            out.push(p);
        }
    }
    out
}

fn default_proscenia_data_roots_for(
    home: Option<&Path>,
    xdg_data: Option<&Path>,
    xdg_cfg: Option<&Path>,
    xdg_cache: Option<&Path>,
    temp_dir: &Path,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(home_p) = home {
        if home_p.is_absolute() {
            #[cfg(target_os = "macos")]
            {
                candidates.push(home_p.join("Library/Application Support/Proscenia"));
                candidates.push(home_p.join("Library/Caches/Proscenia"));
                candidates.push(home_p.join("Library/Logs/Proscenia"));
            }
            candidates.push(home_p.join(".local/share/Proscenia"));
            candidates.push(home_p.join(".config/unity3d/Proscenia"));
            candidates.push(home_p.join(".cache/Proscenia"));
        }
    }
    if let Some(p) = xdg_data {
        if p.is_absolute() {
            candidates.push(p.join("Proscenia"));
        }
    }
    if let Some(p) = xdg_cfg {
        if p.is_absolute() {
            candidates.push(p.join("unity3d/Proscenia"));
        }
    }
    if let Some(p) = xdg_cache {
        if p.is_absolute() {
            candidates.push(p.join("Proscenia"));
        }
    }
    if temp_dir.is_absolute() {
        candidates.push(temp_dir.join("proscenia_runtime"));
    }
    candidates
}

fn default_proscenia_data_roots() -> Vec<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    let xdg_data = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from);
    let xdg_cfg = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from);
    let xdg_cache = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from);
    let tmp = std::env::temp_dir();
    default_proscenia_data_roots_for(
        home.as_deref(),
        xdg_data.as_deref(),
        xdg_cfg.as_deref(),
        xdg_cache.as_deref(),
        &tmp,
    )
}

#[inline]
fn f0(cpu: &IrCpuState) -> f64 {
    f64::from_bits(cpu.vec[0] as u64)
}
#[inline]
fn f1(cpu: &IrCpuState) -> f64 {
    f64::from_bits(cpu.vec[1] as u64)
}
#[inline]
fn f0s(cpu: &IrCpuState) -> f32 {
    f32::from_bits(cpu.vec[0] as u32)
}
#[inline]
fn f1s(cpu: &IrCpuState) -> f32 {
    f32::from_bits(cpu.vec[1] as u32)
}
#[inline]
fn ret_f64(cpu: &mut IrCpuState, v: f64) -> StubResult {
    cpu.vec[0] = v.to_bits() as u128;
    StubResult::ReturnF64(v)
}
#[inline]
fn ret_f32(cpu: &mut IrCpuState, v: f32) -> StubResult {
    cpu.vec[0] = v.to_bits() as u128;
    // Note: Returning ReturnF64 would widen the bit pattern if a caller unconditionally writes
    // v0 from f64::to_bits(); Return(0) keeps exact f32 lane bits in cpu.vec[0] while callers
    // expecting StubResult::ReturnF64 should check float return handling in their dispatcher.
    StubResult::Return(v.to_bits() as u64)
}

#[inline]
fn ord_to_c_int(ord: std::cmp::Ordering) -> u64 {
    match ord {
        std::cmp::Ordering::Less => (-1i64) as u64,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn compare_cstr_guest(mem: &GuestMemory, a: u64, b: u64, max_len: usize) -> std::cmp::Ordering {
    if max_len == 0 || a == b {
        return std::cmp::Ordering::Equal;
    }
    let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
    let page_mask = PAGE_SIZE - 1;
    if flat_size > 0 && a != 0 && b != 0 && a < flat_size && b < flat_size {
        let mut offset = 0usize;
        while offset < max_len {
            let addr_a = a.wrapping_add(offset as u64);
            let addr_b = b.wrapping_add(offset as u64);
            if addr_a >= flat_size || addr_b >= flat_size {
                break;
            }
            let off_a = (addr_a & page_mask) as usize;
            let off_b = (addr_b & page_mask) as usize;
            let chunk = (max_len - offset)
                .min(PAGE_SIZE as usize - off_a)
                .min(PAGE_SIZE as usize - off_b);
            // SAFETY: `addr_a < flat_size` and `addr_b < flat_size`, so `(addr >> 12)` is in bounds
            // of `flat_perm`, and `Perm::READ` guarantees the host page is at least `PROT_READ`.
            let (pa_ok, pb_ok) = unsafe {
                let pa = std::sync::atomic::AtomicU8::from_ptr(
                    flat_perm.add((addr_a >> 12) as usize) as *mut u8,
                )
                .load(Ordering::Acquire);
                let pb = std::sync::atomic::AtomicU8::from_ptr(
                    flat_perm.add((addr_b >> 12) as usize) as *mut u8,
                )
                .load(Ordering::Acquire);
                ((pa & Perm::READ.0) != 0, (pb & Perm::READ.0) != 0)
            };
            match (pa_ok, pb_ok) {
                (true, true) => {
                    let ptr_a = unsafe { flat_base.add(addr_a as usize) };
                    let ptr_b = unsafe { flat_base.add(addr_b as usize) };
                    // Fast 1-byte pre-check rejects mismatched strings without FFI call.
                    let ca0 = unsafe { *ptr_a };
                    let cb0 = unsafe { *ptr_b };
                    if ca0 != cb0 {
                        return ca0.cmp(&cb0);
                    }
                    if ca0 == 0 {
                        return std::cmp::Ordering::Equal;
                    }
                    if chunk > 1 {
                        #[cfg(unix)]
                        {
                            let p_a = unsafe { ptr_a.add(1) };
                            let p_b = unsafe { ptr_b.add(1) };
                            let rem = chunk - 1;
                            let r = unsafe {
                                libc::strncmp(
                                    p_a as *const libc::c_char,
                                    p_b as *const libc::c_char,
                                    rem,
                                )
                            };
                            if r != 0 {
                                return if r < 0 {
                                    std::cmp::Ordering::Less
                                } else {
                                    std::cmp::Ordering::Greater
                                };
                            }
                            if !unsafe { libc::memchr(p_a as *const libc::c_void, 0, rem) }
                                .is_null()
                            {
                                return std::cmp::Ordering::Equal;
                            }
                        }
                        #[cfg(not(unix))]
                        {
                            let (slice_a, slice_b) = unsafe {
                                (
                                    std::slice::from_raw_parts(ptr_a.add(1), chunk - 1),
                                    std::slice::from_raw_parts(ptr_b.add(1), chunk - 1),
                                )
                            };
                            for i in 0..slice_a.len() {
                                let ca = slice_a[i];
                                let cb = slice_b[i];
                                if ca != cb {
                                    return ca.cmp(&cb);
                                }
                                if ca == 0 {
                                    return std::cmp::Ordering::Equal;
                                }
                            }
                        }
                    }
                }
                (true, false) => {
                    let slice_a =
                        unsafe { std::slice::from_raw_parts(flat_base.add(addr_a as usize), chunk) };
                    let ca = slice_a[0];
                    return ca.cmp(&0);
                }
                (false, true) => {
                    let slice_b =
                        unsafe { std::slice::from_raw_parts(flat_base.add(addr_b as usize), chunk) };
                    let cb = slice_b[0];
                    return 0u8.cmp(&cb);
                }
                (false, false) => return std::cmp::Ordering::Equal,
            }
            offset += chunk;
        }
        if offset >= max_len {
            return std::cmp::Ordering::Equal;
        }
        // Remaining tail crossed above `flat_size`: continue on sparse fallback.
        return compare_cstr_guest_sparse(
            mem,
            a.wrapping_add(offset as u64),
            b.wrapping_add(offset as u64),
            max_len - offset,
        );
    }
    compare_cstr_guest_sparse(mem, a, b, max_len)
}

fn compare_cstr_guest_sparse(
    mem: &GuestMemory,
    a: u64,
    b: u64,
    max_len: usize,
) -> std::cmp::Ordering {
    const CHUNK: usize = 256;
    let page_mask = PAGE_SIZE - 1;
    let mut buf_a = [0u8; CHUNK];
    let mut buf_b = [0u8; CHUNK];
    let mut cached_pb_a = u64::MAX;
    let mut cached_page_a: Option<Arc<PageCell>> = None;
    let mut cached_pb_b = u64::MAX;
    let mut cached_page_b: Option<Arc<PageCell>> = None;

    let mut offset = 0usize;
    while offset < max_len {
        let addr_a = a.wrapping_add(offset as u64);
        let addr_b = b.wrapping_add(offset as u64);
        let pb_a = addr_a & !page_mask;
        let off_a = (addr_a & page_mask) as usize;
        let pb_b = addr_b & !page_mask;
        let off_b = (addr_b & page_mask) as usize;

        if pb_a != cached_pb_a {
            cached_pb_a = pb_a;
            cached_page_a = if a == 0 {
                None
            } else {
                mem.lookup_page(pb_a).filter(|p| p.perm().can_read())
            };
        }
        if pb_b != cached_pb_b {
            cached_pb_b = pb_b;
            cached_page_b = if b == 0 {
                None
            } else {
                mem.lookup_page(pb_b).filter(|p| p.perm().can_read())
            };
        }

        let rem_a = PAGE_SIZE as usize - off_a;
        let rem_b = PAGE_SIZE as usize - off_b;
        let chunk = (max_len - offset).min(CHUNK).min(rem_a).min(rem_b);

        let (slice_a, slice_b) = (&mut buf_a[..chunk], &mut buf_b[..chunk]);
        match (&cached_page_a, &cached_page_b) {
            (Some(pa), Some(pb)) => {
                pa.read_slice(off_a, slice_a);
                pb.read_slice(off_b, slice_b);
            }
            (Some(pa), None) => {
                pa.read_slice(off_a, slice_a);
                slice_b.fill(0);
            }
            (None, Some(pb)) => {
                slice_a.fill(0);
                pb.read_slice(off_b, slice_b);
            }
            (None, None) => return std::cmp::Ordering::Equal,
        }

        for i in 0..chunk {
            let ca = slice_a[i];
            let cb = slice_b[i];
            if ca != cb {
                return ca.cmp(&cb);
            }
            if ca == 0 {
                return std::cmp::Ordering::Equal;
            }
        }
        offset += chunk;
    }
    std::cmp::Ordering::Equal
}

fn memchr_guest(mem: &GuestMemory, addr: u64, target: u8, n: usize) -> Option<u64> {
    if addr == 0 || n == 0 {
        return None;
    }
    let page_mask = PAGE_SIZE - 1;
    let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
    let mut offset = 0usize;
    if flat_size > 0 && addr < flat_size {
        while offset < n {
            let cur = addr.checked_add(offset as u64)?;
            if cur >= flat_size {
                break;
            }
            let off = (cur & page_mask) as usize;
            let chunk = (n - offset).min(PAGE_SIZE as usize - off);
            // SAFETY: `cur < flat_size` guarantees `(cur >> 12)` is in bounds of `flat_perm`,
            // and `Perm::READ` guarantees the host page is at least `PROT_READ`.
            let perm = unsafe {
                std::sync::atomic::AtomicU8::from_ptr(
                    flat_perm.add((cur >> 12) as usize) as *mut u8,
                )
                .load(Ordering::Acquire)
            };
            if (perm & Perm::READ.0) == 0 {
                return None;
            }
            let slice = unsafe { std::slice::from_raw_parts(flat_base.add(cur as usize), chunk) };
            if let Some(pos) = slice.iter().position(|&b| b == target) {
                return Some(cur + pos as u64);
            }
            offset += chunk;
        }
        if offset >= n {
            return None;
        }
    }
    const CHUNK: usize = 256;
    let mut buf = [0u8; CHUNK];
    let mut cached_pb = u64::MAX;
    let mut cached_page: Option<Arc<PageCell>> = None;
    while offset < n {
        let cur = addr.checked_add(offset as u64)?;
        let pb = cur & !page_mask;
        let off = (cur & page_mask) as usize;
        if pb != cached_pb {
            cached_pb = pb;
            cached_page = mem.lookup_page(pb).filter(|p| p.perm().can_read());
        }
        let page = cached_page.as_ref()?;
        let rem = PAGE_SIZE as usize - off;
        let chunk = (n - offset).min(CHUNK).min(rem);
        let slice = &mut buf[..chunk];
        page.read_slice(off, slice);
        if let Some(pos) = slice.iter().position(|&b| b == target) {
            return Some(cur + pos as u64);
        }
        offset += chunk;
    }
    None
}

fn read_cstr_bytes(mem: &GuestMemory, addr: u64, max_len: usize) -> Vec<u8> {
    if addr == 0 || max_len == 0 {
        return Vec::new();
    }
    let page_mask = PAGE_SIZE - 1;
    let (flat_base, flat_perm, flat_size) = mem.flat_arena_ptrs();
    let mut out = Vec::new();
    let mut offset = 0usize;
    if flat_size > 0 && addr < flat_size {
        while offset < max_len {
            let cur = addr.wrapping_add(offset as u64);
            if cur >= flat_size {
                break;
            }
            let off = (cur & page_mask) as usize;
            let chunk = (max_len - offset).min(PAGE_SIZE as usize - off);
            // SAFETY: `cur < flat_size` guarantees `(cur >> 12)` is in bounds of `flat_perm`,
            // and `Perm::READ` guarantees the host page is at least `PROT_READ`.
            let perm = unsafe {
                std::sync::atomic::AtomicU8::from_ptr(
                    flat_perm.add((cur >> 12) as usize) as *mut u8,
                )
                .load(Ordering::Acquire)
            };
            if (perm & Perm::READ.0) == 0 {
                return out;
            }
            let slice = unsafe { std::slice::from_raw_parts(flat_base.add(cur as usize), chunk) };
            if let Some(pos) = slice.iter().position(|&b| b == 0) {
                out.extend_from_slice(&slice[..pos]);
                return out;
            }
            out.extend_from_slice(slice);
            offset += chunk;
        }
        if offset >= max_len {
            return out;
        }
    }
    for i in offset..max_len {
        match mem.read_u8(addr.wrapping_add(i as u64)) {
            Ok(0) | Err(_) => break,
            Ok(b) => out.push(b),
        }
    }
    out
}

fn parse_signed_prefix(s: &str, radix: u32) -> i64 {
    let bytes = s.as_bytes();
    let (neg, rest) = if let Some(r) = bytes.strip_prefix(b"-") {
        (true, r)
    } else if let Some(r) = bytes.strip_prefix(b"+") {
        (false, r)
    } else {
        (false, bytes)
    };
    let mut acc = 0i64;
    for &b in rest {
        let Some(d) = (b as char).to_digit(radix) else {
            break;
        };
        acc = acc.saturating_mul(radix as i64).saturating_add(d as i64);
    }
    if neg {
        acc.saturating_neg()
    } else {
        acc
    }
}

fn parse_strtol(raw: &[u8], base: i32) -> (i64, usize) {
    let mut i = 0usize;
    while i < raw.len() && raw[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < raw.len() && (raw[i] == b'-' || raw[i] == b'+') {
        neg = raw[i] == b'-';
        i += 1;
    }
    let radix = if base == 0 {
        if i + 1 < raw.len() && raw[i] == b'0' && (raw[i + 1] == b'x' || raw[i + 1] == b'X') {
            i += 2;
            16
        } else if i < raw.len() && raw[i] == b'0' {
            8
        } else {
            10
        }
    } else if base == 16 && i + 1 < raw.len() && raw[i] == b'0' && (raw[i + 1] == b'x' || raw[i + 1] == b'X') {
        i += 2;
        16
    } else {
        base.clamp(2, 36) as u32
    };
    let start = i;
    let mut acc = 0i64;
    while i < raw.len() {
        let Some(d) = (raw[i] as char).to_digit(radix) else {
            break;
        };
        acc = acc.saturating_mul(radix as i64).saturating_add(d as i64);
        i += 1;
    }
    if i == start {
        return (0, 0);
    }
    (if neg { acc.saturating_neg() } else { acc }, i)
}

fn parse_strtoul(raw: &[u8], base: i32) -> (u64, usize) {
    let mut i = 0usize;
    while i < raw.len() && raw[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut neg = false;
    if i < raw.len() && (raw[i] == b'-' || raw[i] == b'+') {
        neg = raw[i] == b'-';
        i += 1;
    }
    let radix = if base == 0 {
        if i + 1 < raw.len() && raw[i] == b'0' && (raw[i + 1] == b'x' || raw[i + 1] == b'X') {
            i += 2;
            16
        } else if i < raw.len() && raw[i] == b'0' {
            8
        } else {
            10
        }
    } else if base == 16 && i + 1 < raw.len() && raw[i] == b'0' && (raw[i + 1] == b'x' || raw[i + 1] == b'X') {
        i += 2;
        16
    } else {
        base.clamp(2, 36) as u32
    };
    let start = i;
    let mut acc = 0u64;
    while i < raw.len() {
        let Some(d) = (raw[i] as char).to_digit(radix) else {
            break;
        };
        acc = acc.saturating_mul(radix as u64).saturating_add(d as u64);
        i += 1;
    }
    if i == start {
        return (0, 0);
    }
    (if neg { acc.wrapping_neg() } else { acc }, i)
}

struct VarArgs {
    gp_regs: [u64; 8],
    gp_idx: usize,
    fp_regs: [u64; 8],
    fp_idx: usize,
    stack: Vec<u64>,
    stack_idx: usize,
    unified_stack: bool,
}

impl VarArgs {
    fn from_cpu(
        kind: AbiProfileKind,
        cpu: &IrCpuState,
        mem: &GuestMemory,
        first_gp_reg: usize,
    ) -> Self {
        let sp = cpu.gpr[31];
        let mut stack = Vec::new();
        for i in 0..16u64 {
            if let Ok(v) = mem.read_u64(sp.wrapping_add(i * 8)) {
                stack.push(v);
            } else {
                break;
            }
        }
        match kind {
            AbiProfileKind::DarwinArm64 => Self {
                gp_regs: [0; 8],
                gp_idx: 8,
                fp_regs: [0; 8],
                fp_idx: 8,
                stack,
                stack_idx: 0,
                unified_stack: true,
            },
            AbiProfileKind::AndroidBionic => {
                let mut fp_regs = [0u64; 8];
                for (i, slot) in fp_regs.iter_mut().enumerate() {
                    *slot = cpu.vec[i] as u64;
                }
                Self {
                    gp_regs: [
                        cpu.gpr[0], cpu.gpr[1], cpu.gpr[2], cpu.gpr[3],
                        cpu.gpr[4], cpu.gpr[5], cpu.gpr[6], cpu.gpr[7],
                    ],
                    gp_idx: first_gp_reg.min(8),
                    fp_regs,
                    fp_idx: 0,
                    stack,
                    stack_idx: 0,
                    unified_stack: false,
                }
            }
        }
    }

    fn from_slice(args: &[u64]) -> Self {
        Self {
            gp_regs: [0; 8],
            gp_idx: 8,
            fp_regs: [0; 8],
            fp_idx: 8,
            stack: args.to_vec(),
            stack_idx: 0,
            unified_stack: true,
        }
    }

    fn next_int(&mut self) -> u64 {
        if !self.unified_stack && self.gp_idx < 8 {
            let v = self.gp_regs[self.gp_idx];
            self.gp_idx += 1;
            return v;
        }
        let v = self.stack.get(self.stack_idx).copied().unwrap_or(0);
        self.stack_idx += 1;
        v
    }

    fn next_f64(&mut self) -> f64 {
        let bits = if !self.unified_stack && self.fp_idx < 8 {
            let v = self.fp_regs[self.fp_idx];
            self.fp_idx += 1;
            v
        } else {
            let v = self.stack.get(self.stack_idx).copied().unwrap_or(0);
            self.stack_idx += 1;
            v
        };
        f64::from_bits(bits)
    }
}

fn format_c_float(
    val: f64,
    spec: u8,
    prec: Option<usize>,
    alt: bool,
    plus: bool,
    space: bool,
) -> String {
    let upper = matches!(spec, b'E' | b'F' | b'G');
    let neg = val.is_sign_negative();
    let sign = if neg {
        "-"
    } else if plus {
        "+"
    } else if space {
        " "
    } else {
        ""
    };
    if val.is_nan() {
        return format!("{sign}{}", if upper { "NAN" } else { "nan" });
    }
    if val.is_infinite() {
        return format!("{sign}{}", if upper { "INF" } else { "inf" });
    }
    let abs = val.abs();
    let p = prec.unwrap_or(6).min(128);

    let format_exp = |v: f64, frac_digits: usize, keep_alt: bool| -> String {
        let raw = format!("{v:.frac_digits$e}");
        let (mant, exp_str) = raw.split_once('e').unwrap_or((&raw, "0"));
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let mut mant_s = mant.to_string();
        if keep_alt && frac_digits == 0 && !mant_s.contains('.') {
            mant_s.push('.');
        }
        let exp_ch = if upper { 'E' } else { 'e' };
        format!("{mant_s}{exp_ch}{exp:+03}")
    };

    let format_fixed = |v: f64, frac_digits: usize, keep_alt: bool| -> String {
        let mut s = format!("{v:.frac_digits$}");
        if keep_alt && frac_digits == 0 && !s.contains('.') {
            s.push('.');
        }
        s
    };

    let trim_frac_zeros = |s: &mut String| {
        if let Some(dot) = s.find('.') {
            while s.len() > dot + 1 && s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
    };

    let body = match spec {
        b'f' | b'F' => format_fixed(abs, p, alt),
        b'e' | b'E' => format_exp(abs, p, alt),
        b'g' | b'G' => {
            let sig = p.max(1);
            let probe = format_exp(abs, sig - 1, false);
            let exp_ch = if upper { 'E' } else { 'e' };
            let (mant_part, exp_part) = probe.split_once(exp_ch).unwrap_or((&probe, "+00"));
            let exp: i32 = exp_part.parse().unwrap_or(0);
            if exp < -4 || exp >= sig as i32 {
                let mut m = mant_part.to_string();
                if !alt {
                    trim_frac_zeros(&mut m);
                } else if !m.contains('.') {
                    m.push('.');
                }
                format!("{m}{exp_ch}{exp_part}")
            } else {
                let frac = (sig as i32 - 1 - exp).max(0) as usize;
                let mut s = format_fixed(abs, frac, alt);
                if !alt {
                    trim_frac_zeros(&mut s);
                }
                s
            }
        }
        _ => String::new(),
    };
    format!("{sign}{body}")
}

fn format_minimal(fmt: &str, args: &mut VarArgs, mem: &GuestMemory) -> String {
    let mut out = String::new();
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            out.push(bytes[i] as char);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }
        let mut left_align = false;
        let mut plus = false;
        let mut space = false;
        let mut alt = false;
        let mut zero_pad = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left_align = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                b'0' => zero_pad = true,
                _ => break,
            }
            i += 1;
        }
        let mut width: usize = 0;
        if i < bytes.len() && bytes[i] == b'*' {
            let w = args.next_int() as i32;
            if w < 0 {
                left_align = true;
                width = w.unsigned_abs() as usize;
            } else {
                width = w as usize;
            }
            i += 1;
        } else {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                width = width.saturating_mul(10).saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
        }
        let mut precision: Option<usize> = None;
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                let p = args.next_int() as i32;
                precision = if p < 0 { None } else { Some(p as usize) };
                i += 1;
            } else {
                let mut p: usize = 0;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p.saturating_mul(10).saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                precision = Some(p);
            }
        }
        let mut is_long = false;
        while i < bytes.len()
            && matches!(bytes[i], b'l' | b'z' | b'h' | b'j' | b't' | b'L')
        {
            if matches!(bytes[i], b'l' | b'z' | b'j' | b't') {
                is_long = true;
            }
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let spec = bytes[i];
        i += 1;
        let is_float = matches!(spec, b'f' | b'F' | b'e' | b'E' | b'g' | b'G');
        let piece = if is_float {
            let v = args.next_f64();
            format_c_float(v, spec, precision, alt, plus, space)
        } else {
            let val = args.next_int();
            match spec {
                b'd' | b'i' => {
                    if is_long {
                        format!("{}", val as i64)
                    } else {
                        format!("{}", val as i32)
                    }
                }
                b'u' => {
                    if is_long {
                        format!("{val}")
                    } else {
                        format!("{}", val as u32)
                    }
                }
                b'o' => {
                    let v = if is_long { val } else { val as u32 as u64 };
                    if alt && v != 0 {
                        format!("0{v:o}")
                    } else {
                        format!("{v:o}")
                    }
                }
                b'x' => {
                    let v = if is_long { val } else { val as u32 as u64 };
                    if alt && v != 0 {
                        format!("0x{v:x}")
                    } else {
                        format!("{v:x}")
                    }
                }
                b'X' => {
                    let v = if is_long { val } else { val as u32 as u64 };
                    if alt && v != 0 {
                        format!("0X{v:X}")
                    } else {
                        format!("{v:X}")
                    }
                }
                b'p' => format!("{val:#x}"),
                b'c' => ((val as u8) as char).to_string(),
                b's' => {
                    if val == 0 {
                        "(null)".to_string()
                    } else {
                        let s = String::from_utf8_lossy(&read_cstr_bytes(mem, val, 4096)).into_owned();
                        if let Some(max_len) = precision {
                            s.chars().take(max_len).collect()
                        } else {
                            s
                        }
                    }
                }
                other => {
                    let mut s = String::with_capacity(2);
                    s.push('%');
                    s.push(other as char);
                    s
                }
            }
        };
        if width > piece.len() {
            let pad = width - piece.len();
            if left_align {
                out.push_str(&piece);
                for _ in 0..pad {
                    out.push(' ');
                }
            } else if zero_pad && (!is_float || !piece.contains('n') && !piece.contains('N')) {
                let sign_len = if piece.starts_with('-') || piece.starts_with('+') || piece.starts_with(' ') {
                    1
                } else {
                    0
                };
                out.push_str(&piece[..sign_len]);
                for _ in 0..pad {
                    out.push('0');
                }
                out.push_str(&piece[sign_len..]);
            } else {
                for _ in 0..pad {
                    out.push(' ');
                }
                out.push_str(&piece);
            }
        } else {
            out.push_str(&piece);
        }
    }
    out
}

fn write_snprintf_buf(mem: &GuestMemory, dst: u64, cap: usize, bytes: &[u8]) -> usize {
    if dst != 0 && cap > 0 {
        let n = bytes.len().min(cap - 1);
        if n > 0 {
            let _ = mem.write_bytes(dst, &bytes[..n]);
        }
        let _ = mem.write_u8(dst + n as u64, 0);
    }
    bytes.len()
}

fn read_abs_timeout_duration(
    mem: &GuestMemory,
    ts_addr: u64,
    monotonic: bool,
    start_instant: Instant,
) -> Duration {
    if ts_addr == 0 {
        return Duration::ZERO;
    }
    let sec = mem.read_u64(ts_addr).unwrap_or(0) as i64;
    let nsec = mem.read_u64(ts_addr + 8).unwrap_or(0) as i64;
    if sec < 0 || nsec < 0 {
        return Duration::ZERO;
    }
    let target = Duration::new(sec as u64, (nsec as u32).min(999_999_999));
    let now = if monotonic {
        start_instant.elapsed()
    } else {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
    };
    target.saturating_sub(now)
}

fn trace_fs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("WIRE_TRACE_FS").is_some())
}

/// Size in bytes reserved on the guest stack for an ABI-accurate `ucontext_t`
/// (including spilled GPRs `x0..x30`, `sp`, `pc`, `pstate`, and SIMD/FP `v0..v31`).
pub const GUEST_UCONTEXT_FRAME_BYTES: u64 = 1024;
/// Size in bytes reserved on the guest stack for `siginfo_t`.
pub const GUEST_SIGINFO_FRAME_BYTES: u64 = 128;

/// Write a zero-initialized `siginfo_t` with `si_signo` and `si_code = SI_TKILL (-6)`.
pub fn write_guest_siginfo(mem: &GuestMemory, info_addr: u64, sig: i32) -> Result<(), String> {
    let zeros = [0u8; GUEST_SIGINFO_FRAME_BYTES as usize];
    mem.write_bytes(info_addr, &zeros)?;
    mem.write_u32(info_addr, sig as u32)?;
    mem.write_u32(info_addr + 8, (-6i32) as u32)?;
    Ok(())
}

/// Write an ABI-accurate AArch64 `ucontext_t` into guest memory so BOTH:
/// 1. Conservative Boehm GC stack scanning (`[stop_info.stack_ptr, stack_end]`) sees every
///    interrupted guest GPR (`x0..x30`), `sp`, `pc`, and SIMD register (`v0..v31`), AND
/// 2. Any `SA_SIGINFO` signal handler or `getcontext` caller reading `ucontext_t->uc_mcontext`
///    reads exact AArch64 register offsets for Android Bionic LP64 or Darwin ARM64.
pub fn write_guest_ucontext(
    kind: AbiProfileKind,
    mem: &GuestMemory,
    uctx_addr: u64,
    cpu: &IrCpuState,
    stack_base: u64,
    stack_size: u64,
    sigmask: u64,
) -> Result<(), String> {
    let zeros = [0u8; GUEST_UCONTEXT_FRAME_BYTES as usize];
    mem.write_bytes(uctx_addr, &zeros)?;
    match kind {
        AbiProfileKind::AndroidBionic => {
            // Linux/Bionic AArch64 `ucontext_t`:
            //   +0:   unsigned long uc_flags
            //   +8:   struct ucontext *uc_link
            //   +16:  stack_t uc_stack { ss_sp(+16), ss_flags(+24), ss_size(+32) }
            //   +40:  sigset_t uc_sigmask (128-byte kernel slot; first 8 bytes = mask)
            //   +176: struct sigcontext uc_mcontext (16-byte aligned):
            //         +176 (+0x00): fault_address
            //         +184 (+0x08): regs[0..31] (x0..x30)
            //         +432 (+0x100): sp
            //         +440 (+0x108): pc
            //         +448 (+0x110): pstate
            //         +464 (+0x120): __reserved -> fpsimd_context (magic=0x46508001, size=528, vregs[32])
            mem.write_u64(uctx_addr + 16, stack_base)?;
            mem.write_u64(uctx_addr + 32, stack_size)?;
            mem.write_u64(uctx_addr + 40, sigmask)?;
            let mc = uctx_addr + 176;
            for r in 0..31u64 {
                mem.write_u64(mc + 8 + r * 8, cpu.gpr[r as usize])?;
            }
            mem.write_u64(mc + 256, cpu.gpr[31])?;
            mem.write_u64(mc + 264, cpu.pc)?;
            mem.write_u64(mc + 272, cpu.nzcv as u64)?;
            let fp = mc + 288;
            mem.write_u32(fp, 0x4650_8001)?; // FPSIMD_MAGIC
            mem.write_u32(fp + 4, 528)?; // sizeof(struct fpsimd_context)
            for v in 0..32u64 {
                let bits = cpu.vec[v as usize];
                mem.write_u64(fp + 16 + v * 16, bits as u64)?;
                mem.write_u64(fp + 16 + v * 16 + 8, (bits >> 64) as u64)?;
            }
        }
        AbiProfileKind::DarwinArm64 => {
            // Darwin ARM64 `ucontext_t` (64 bytes) followed inline by `__darwin_mcontext64`:
            //   +16: uc_sigmask (u32)
            //   +24: uc_stack { ss_sp(+24), ss_size(+32), ss_flags(+40) }
            //   +48: uc_mcontext -> uctx_addr + 64
            //   __darwin_mcontext64 at +64:
            //     +0..16:   __es (__darwin_arm_exception_state64)
            //     +16..288: __ss (__darwin_arm_thread_state64: x[0..29], fp(29), lr(30), sp, pc, cpsr)
            //     +288..816: __ns (__darwin_arm_neon_state64: __v[0..32])
            mem.write_u32(uctx_addr + 16, sigmask as u32)?;
            mem.write_u64(uctx_addr + 24, stack_base)?;
            mem.write_u64(uctx_addr + 32, stack_size)?;
            let mc = uctx_addr + 64;
            mem.write_u64(uctx_addr + 48, mc)?;
            let ss = mc + 16;
            for r in 0..31u64 {
                mem.write_u64(ss + r * 8, cpu.gpr[r as usize])?;
            }
            mem.write_u64(ss + 31 * 8, cpu.gpr[31])?;
            mem.write_u64(ss + 32 * 8, cpu.pc)?;
            mem.write_u32(ss + 33 * 8, cpu.nzcv)?;
            let ns = mc + 288;
            for v in 0..32u64 {
                let bits = cpu.vec[v as usize];
                mem.write_u64(ns + v * 16, bits as u64)?;
                mem.write_u64(ns + v * 16 + 8, (bits >> 64) as u64)?;
            }
        }
    }
    Ok(())
}

fn write_guest_stat(mem: &GuestMemory, kind: AbiProfileKind, buf: u64, is_dir: bool, size: u64) {
    if buf == 0 {
        return;
    }
    let mode: u32 = if is_dir { 0o040755 } else { 0o100644 };
    match kind {
        AbiProfileKind::AndroidBionic => {
            // Linux AArch64 struct stat is 128 bytes: st_mode @ 16 (u32), st_size @ 48 (i64), st_blksize @ 56 (i32)
            let zeros = [0u8; 128];
            let _ = mem.write_bytes(buf, &zeros);
            let _ = mem.write_u32(buf + 16, mode);
            let _ = mem.write_u64(buf + 48, size);
            let _ = mem.write_u32(buf + 56, 4096);
        }
        AbiProfileKind::DarwinArm64 => {
            // Darwin 64-bit struct stat (inode64) is 144 bytes: st_mode @ 4 (u16), st_size @ 96 (i64)
            let zeros = [0u8; 144];
            let _ = mem.write_bytes(buf, &zeros);
            let _ = mem.write_u16(buf + 4, mode as u16);
            let _ = mem.write_u64(buf + 96, size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::TlsTemplate;

    #[test]
    fn heap_string_and_snprintf_bionic() {
        let mut mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let mut cpu = IrCpuState::new();

        // malloc(64)
        cpu.gpr[0] = 64;
        let StubResult::Return(p) = rt.dispatch_stub("malloc", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        assert_ne!(p, 0);

        // snprintf(p, 64, "hi %s %d %04x", "wire", 42, 0xab)
        let fmt = mem.alloc(32, 1).unwrap();
        mem.write_bytes(fmt, b"hi %s %d %04x\0").unwrap();
        let arg_s = mem.alloc(16, 1).unwrap();
        mem.write_bytes(arg_s, b"wire\0").unwrap();
        cpu.gpr[0] = p;
        cpu.gpr[1] = 64;
        cpu.gpr[2] = fmt;
        cpu.gpr[3] = arg_s;
        cpu.gpr[4] = 42;
        cpu.gpr[5] = 0xAB;
        let StubResult::Return(n) = rt.dispatch_stub("snprintf", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        assert_eq!(n, 15);
        assert_eq!(mem.read_cstr(p, 64).unwrap(), "hi wire 42 00ab");

        // free(p)
        cpu.gpr[0] = p;
        assert_eq!(
            rt.dispatch_stub("free", &mut cpu, &mut mem, &img),
            StubResult::Return(0)
        );
    }

    #[test]
    fn snprintf_float_and_double_to_number_format() {
        let mut mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let mut cpu = IrCpuState::new();

        let buf = mem.alloc(128, 8).unwrap();
        let fmt = mem.alloc(32, 1).unwrap();
        mem.write_bytes(fmt, b"%.40e\0").unwrap();

        // Exact sequence used by IL2CPP System.Number::DoubleToNumber:
        // snprintf(buf, 50, "%.40e", value) with value in d0 (AAPCS64).
        let cases: &[(f64, &str)] = &[
            (1.0, "1.0000000000000000000000000000000000000000e+00"),
            (-1.0, "-1.0000000000000000000000000000000000000000e+00"),
            (0.0, "0.0000000000000000000000000000000000000000e+00"),
            (-0.0, "-0.0000000000000000000000000000000000000000e+00"),
            (0.5, "5.0000000000000000000000000000000000000000e-01"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for &(val, expected) in cases {
            cpu.gpr[0] = buf;
            cpu.gpr[1] = 50;
            cpu.gpr[2] = fmt;
            cpu.vec[0] = val.to_bits() as u128;
            let StubResult::Return(n) = rt.dispatch_stub("snprintf", &mut cpu, &mut mem, &img)
            else {
                panic!("expected Return");
            };
            assert_eq!(n, expected.len() as u64);
            assert_eq!(mem.read_cstr(buf, 64).unwrap(), expected);
        }

        // Verify tiny exponent formatting (>= 2 digits, explicit sign) and rounding.
        cpu.gpr[0] = buf;
        cpu.gpr[1] = 50;
        cpu.gpr[2] = fmt;
        cpu.vec[0] = 1e-100f64.to_bits() as u128;
        let StubResult::Return(_) = rt.dispatch_stub("snprintf", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        let tiny = mem.read_cstr(buf, 64).unwrap();
        assert!(tiny.starts_with("1.0000000000000000"), "got {tiny}");
        assert!(tiny.ends_with("e-100"), "got {tiny}");

        // Mixed GPR + FPR varargs under AAPCS64 (independent register banks).
        let mix_fmt = mem.alloc(64, 1).unwrap();
        let label = mem.alloc(16, 1).unwrap();
        mem.write_bytes(mix_fmt, b"%s=%.3f %d %.2f %g %.*f\0").unwrap();
        mem.write_bytes(label, b"a\0").unwrap();
        cpu.gpr[0] = buf;
        cpu.gpr[1] = 128;
        cpu.gpr[2] = mix_fmt;
        cpu.gpr[3] = label;
        cpu.gpr[4] = 7;
        cpu.gpr[5] = 1; // precision for %.*f
        cpu.vec[0] = 1.0f64.to_bits() as u128;
        cpu.vec[1] = 2.5f64.to_bits() as u128;
        cpu.vec[2] = 0.000123f64.to_bits() as u128;
        cpu.vec[3] = 3.25f64.to_bits() as u128;
        let StubResult::Return(_) = rt.dispatch_stub("snprintf", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        assert_eq!(mem.read_cstr(buf, 128).unwrap(), "a=1.000 7 2.50 0.000123 3.2");

        // DarwinArm64 passes all varargs sequentially on the stack.
        let mut rt_d = PosixCoreRuntime::new(AbiProfileKind::DarwinArm64, None);
        let sp = mem.alloc(64, 16).unwrap();
        mem.write_u64(sp, label).unwrap();
        mem.write_u64(sp + 8, 1.0f64.to_bits()).unwrap();
        mem.write_u64(sp + 16, 7).unwrap();
        mem.write_u64(sp + 24, 2.5f64.to_bits()).unwrap();
        mem.write_u64(sp + 32, 0.000123f64.to_bits()).unwrap();
        mem.write_u64(sp + 40, 1).unwrap();
        mem.write_u64(sp + 48, 3.25f64.to_bits()).unwrap();
        cpu.gpr[0] = buf;
        cpu.gpr[1] = 128;
        cpu.gpr[2] = mix_fmt;
        cpu.gpr[31] = sp;
        let StubResult::Return(_) = rt_d.dispatch_stub("snprintf", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        assert_eq!(mem.read_cstr(buf, 128).unwrap(), "a=1.000 7 2.50 0.000123 3.2");
    }

    #[test]
    fn pthread_mutex_tls_keys_and_tlv_bootstrap() {
        let mut mem = GuestMemory::new();
        let mut img = LoadedImage::new(BinaryKind::MachO64Arm64);
        img.tls_template = Some(TlsTemplate {
            data: 0x1234_5678_9ABC_DEF0u64.to_le_bytes().to_vec(),
            mem_size: 16,
            align: 8,
        });
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::DarwinArm64, None);
        let tlv_base = rt.init_tls(&mut mem, &img).expect("init_tls");
        let mut cpu = IrCpuState::new();

        // TLV descriptor pointing to offset 0
        let desc = mem.alloc(24, 8).unwrap();
        mem.write_u64(desc + 16, 0).unwrap();
        cpu.gpr[0] = desc;
        let StubResult::Return(slot) = rt.dispatch_stub("__tlv_bootstrap", &mut cpu, &mut mem, &img) else {
            panic!("expected Return");
        };
        assert_eq!(slot, tlv_base);
        assert_eq!(mem.read_u64(slot).unwrap(), 0x1234_5678_9ABC_DEF0);

        // Recursive mutex lock/trylock/unlock
        let attr = mem.alloc(16, 8).unwrap();
        let mtx = mem.alloc(64, 8).unwrap();
        cpu.gpr[0] = attr;
        rt.dispatch_stub("pthread_mutexattr_init", &mut cpu, &mut mem, &img);
        cpu.gpr[1] = PTHREAD_MUTEX_RECURSIVE_DARWIN as u64;
        rt.dispatch_stub("pthread_mutexattr_settype", &mut cpu, &mut mem, &img);
        cpu.gpr[0] = mtx;
        cpu.gpr[1] = attr;
        rt.dispatch_stub("pthread_mutex_init", &mut cpu, &mut mem, &img);
        cpu.gpr[0] = mtx;
        assert_eq!(rt.dispatch_stub("pthread_mutex_lock", &mut cpu, &mut mem, &img), StubResult::Return(0));
        assert_eq!(rt.dispatch_stub("pthread_mutex_trylock", &mut cpu, &mut mem, &img), StubResult::Return(0));
        assert_eq!(rt.dispatch_stub("pthread_mutex_unlock", &mut cpu, &mut mem, &img), StubResult::Return(0));
        assert_eq!(rt.dispatch_stub("pthread_mutex_unlock", &mut cpu, &mut mem, &img), StubResult::Return(0));

        // pthread_key_create / setspecific / getspecific
        let key_ptr = mem.alloc(8, 8).unwrap();
        cpu.gpr[0] = key_ptr;
        rt.dispatch_stub("pthread_key_create", &mut cpu, &mut mem, &img);
        let key = mem.read_u64(key_ptr).unwrap();
        cpu.gpr[0] = key;
        cpu.gpr[1] = 0xCAFE_BABE;
        rt.dispatch_stub("pthread_setspecific", &mut cpu, &mut mem, &img);
        cpu.gpr[0] = key;
        assert_eq!(
            rt.dispatch_stub("pthread_getspecific", &mut cpu, &mut mem, &img),
            StubResult::Return(0xCAFE_BABE)
        );
    }

    #[test]
    fn tls_thread_row_ptr_thread_major_and_bounds() {
        let rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let (row1, len1) = rt.tls_thread_row_ptr(1);
        let (row2, len2) = rt.tls_thread_row_ptr(2);
        assert!(!row1.is_null());
        assert!(!row2.is_null());
        assert_eq!(len1, TLS_INLINE_KEYS);
        assert_eq!(len2, TLS_INLINE_KEYS);
        assert_eq!(
            unsafe { row2.offset_from(row1) },
            TLS_INLINE_KEYS as isize,
            "rows must be contiguous thread-major slices"
        );

        let (oob_ptr, oob_len) = rt.tls_thread_row_ptr(TLS_INLINE_THREADS as u32);
        assert!(oob_ptr.is_null());
        assert_eq!(oob_len, 0);

        rt.tls_keys.set(0, 1, 0x1111);
        rt.tls_keys.set(127, 1, 0x2222);
        rt.tls_keys.set(0, 2, 0x3333);
        rt.tls_keys.set(128, 1, 0x4444); // overflow key
        unsafe {
            assert_eq!((*row1.add(0)).load(Ordering::Acquire), 0x1111);
            assert_eq!((*row1.add(127)).load(Ordering::Acquire), 0x2222);
            assert_eq!((*row2.add(0)).load(Ordering::Acquire), 0x3333);
        }
        assert_eq!(rt.tls_keys.get(128, 1), 0x4444);

        rt.tls_keys.delete_key(127);
        unsafe {
            assert_eq!((*row1.add(127)).load(Ordering::Acquire), 0);
        }
        assert_eq!(rt.tls_keys.get(0, 1), 0x1111);
        assert_eq!(rt.tls_keys.get(0, 2), 0x3333);
    }

    #[test]
    fn elf_tlsdesc_and_math_stubs() {
        let mut mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let mut cpu = IrCpuState::new();

        let desc = mem.alloc(16, 8).unwrap();
        mem.write_u64(desc + 8, 24).unwrap();
        cpu.gpr[0] = desc;
        assert_eq!(
            rt.dispatch_stub("__proscenia_tlsdesc", &mut cpu, &mut mem, &img),
            StubResult::Return(24)
        );

        cpu.vec[0] = 9.0f64.to_bits() as u128;
        assert_eq!(
            rt.dispatch_stub("sqrt", &mut cpu, &mut mem, &img),
            StubResult::ReturnF64(3.0)
        );
        assert_eq!(f64::from_bits(cpu.vec[0] as u64), 3.0);
    }

    #[test]
    fn guest_fs_io_stat_and_confinement() {
        let root = std::env::temp_dir().join(format!("proscenia_wire_fs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let mut mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::MachO64Arm64);
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::DarwinArm64, Some(root.clone()));
        let mut cpu = IrCpuState::new();

        // Escape attempt must fail with -1 (EACCES)
        let esc = mem.alloc(32, 1).unwrap();
        mem.write_bytes(esc, b"../escape.txt\0").unwrap();
        cpu.gpr[0] = esc;
        cpu.gpr[1] = 0; // O_RDONLY
        assert_eq!(
            rt.dispatch_stub("open", &mut cpu, &mut mem, &img),
            StubResult::Return(u64::MAX)
        );

        // Create and write hello.txt inside guest_root
        let path_ptr = mem.alloc(32, 1).unwrap();
        mem.write_bytes(path_ptr, b"/hello.txt\0").unwrap();
        let data_ptr = mem.alloc(32, 1).unwrap();
        mem.write_bytes(data_ptr, b"hello wire").unwrap();
        cpu.gpr[0] = path_ptr;
        cpu.gpr[1] = (rt.profile().o_rdwr | rt.profile().o_creat | rt.profile().o_trunc) as u64;
        cpu.gpr[2] = 0o644;
        let StubResult::Return(fd) = rt.dispatch_stub("open", &mut cpu, &mut mem, &img) else {
            panic!("expected fd");
        };
        assert_ne!(fd, u64::MAX);

        cpu.gpr[0] = fd;
        cpu.gpr[1] = data_ptr;
        cpu.gpr[2] = 10;
        assert_eq!(rt.dispatch_stub("write", &mut cpu, &mut mem, &img), StubResult::Return(10));

        // lseek back to 0 and read
        cpu.gpr[0] = fd;
        cpu.gpr[1] = 0;
        cpu.gpr[2] = 0; // SEEK_SET
        assert_eq!(rt.dispatch_stub("lseek", &mut cpu, &mut mem, &img), StubResult::Return(0));
        let rd_buf = mem.alloc(32, 1).unwrap();
        cpu.gpr[0] = fd;
        cpu.gpr[1] = rd_buf;
        cpu.gpr[2] = 10;
        assert_eq!(rt.dispatch_stub("read", &mut cpu, &mut mem, &img), StubResult::Return(10));
        let mut out = [0u8; 10];
        mem.read_bytes(rd_buf, &mut out).unwrap();
        assert_eq!(&out, b"hello wire");

        // stat checks Darwin st_size @ 96
        let st_buf = mem.alloc(144, 8).unwrap();
        cpu.gpr[0] = path_ptr;
        cpu.gpr[1] = st_buf;
        assert_eq!(rt.dispatch_stub("stat$INODE64", &mut cpu, &mut mem, &img), StubResult::Return(0));
        assert_eq!(mem.read_u64(st_buf + 96).unwrap(), 10);

        cpu.gpr[0] = fd;
        assert_eq!(rt.dispatch_stub("close", &mut cpu, &mut mem, &img), StubResult::Return(0));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dup_dup2_fcntl_and_file_backed_mmap() {
        let root = std::env::temp_dir().join(format!("proscenia_wire_mmap_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        // Build a 16 KiB test file with distinct bytes across page boundaries.
        let mut payload = vec![0u8; 16384];
        for (i, b) in payload.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        std::fs::write(root.join("data.bin"), &payload).unwrap();

        for (kind, bin_kind, f_dupfd_cloexec) in [
            (AbiProfileKind::AndroidBionic, BinaryKind::Elf64Arm64, 1030u64),
            (AbiProfileKind::DarwinArm64, BinaryKind::MachO64Arm64, 67u64),
        ] {
            let mut mem = GuestMemory::new();
            let img = LoadedImage::new(bin_kind);
            let mut rt = PosixCoreRuntime::new(kind, Some(root.clone()));
            let mut cpu = IrCpuState::new();

            let path_ptr = mem.alloc(32, 1).unwrap();
            mem.write_bytes(path_ptr, b"/data.bin\0").unwrap();
            cpu.gpr[0] = path_ptr;
            cpu.gpr[1] = rt.profile().o_rdonly as u64;
            cpu.gpr[2] = 0;
            let StubResult::Return(fd) = rt.dispatch_stub("open", &mut cpu, &mut mem, &img) else {
                panic!("expected fd");
            };
            assert_ne!(fd, u64::MAX);

            // dup
            cpu.gpr[0] = fd;
            let StubResult::Return(dup_fd) = rt.dispatch_stub("dup", &mut cpu, &mut mem, &img) else {
                panic!("expected dup fd");
            };
            assert_ne!(dup_fd, u64::MAX);
            assert_ne!(dup_fd, fd);

            // dup2 to explicit slot 12
            cpu.gpr[0] = dup_fd;
            cpu.gpr[1] = 12;
            assert_eq!(rt.dispatch_stub("dup2", &mut cpu, &mut mem, &img), StubResult::Return(12));
            // dup2 onto same fd succeeds
            cpu.gpr[0] = 12;
            cpu.gpr[1] = 12;
            assert_eq!(rt.dispatch_stub("dup2", &mut cpu, &mut mem, &img), StubResult::Return(12));
            // dup2 with negative newfd fails with EBADF
            cpu.gpr[0] = 12;
            cpu.gpr[1] = (-1i32) as i64 as u64;
            assert_eq!(rt.dispatch_stub("dup2", &mut cpu, &mut mem, &img), StubResult::Return(u64::MAX));

            // fcntl F_DUPFD (0) with min_fd = 20
            cpu.gpr[0] = 12;
            cpu.gpr[1] = 0;
            cpu.gpr[2] = 20;
            let StubResult::Return(fdup_fd) = rt.dispatch_stub("fcntl", &mut cpu, &mut mem, &img) else {
                panic!("expected fcntl F_DUPFD fd");
            };
            assert!(fdup_fd >= 20 && fdup_fd != u64::MAX);

            // fcntl F_DUPFD_CLOEXEC with min_fd = 30
            cpu.gpr[0] = fdup_fd;
            cpu.gpr[1] = f_dupfd_cloexec;
            cpu.gpr[2] = 30;
            let StubResult::Return(fdup_clo_fd) = rt.dispatch_stub("fcntl", &mut cpu, &mut mem, &img) else {
                panic!("expected fcntl F_DUPFD_CLOEXEC fd");
            };
            assert!(fdup_clo_fd >= 30 && fdup_clo_fd != u64::MAX);

            // File-backed mmap at non-zero offset (4096), PROT_READ (1), MAP_PRIVATE (2)
            let mmap_sym = if kind == AbiProfileKind::AndroidBionic { "mmap64" } else { "mmap" };
            cpu.gpr[0] = 0; // addr
            cpu.gpr[1] = 5000; // len (spans two guest pages)
            cpu.gpr[2] = 1; // PROT_READ
            cpu.gpr[3] = 2; // MAP_PRIVATE (not MAP_ANON)
            cpu.gpr[4] = fdup_clo_fd;
            cpu.gpr[5] = 4096; // offset
            let StubResult::Return(mapped) = rt.dispatch_stub(mmap_sym, &mut cpu, &mut mem, &img) else {
                panic!("expected mmap addr");
            };
            assert_ne!(mapped, u64::MAX);
            let mut got = vec![0u8; 5000];
            mem.read_bytes(mapped, &mut got).unwrap();
            assert_eq!(got, payload[4096..4096 + 5000]);

            // File-backed mmap with unaligned non-zero offset (1234)
            cpu.gpr[0] = 0;
            cpu.gpr[1] = 600;
            cpu.gpr[2] = 1;
            cpu.gpr[3] = 2;
            cpu.gpr[4] = fd;
            cpu.gpr[5] = 1234;
            let StubResult::Return(mapped2) = rt.dispatch_stub("mmap", &mut cpu, &mut mem, &img) else {
                panic!("expected mmap addr");
            };
            assert_ne!(mapped2, u64::MAX);
            let mut got2 = vec![0u8; 600];
            mem.read_bytes(mapped2, &mut got2).unwrap();
            assert_eq!(got2, payload[1234..1234 + 600]);

            // File-backed mmap with invalid fd fails with EBADF
            cpu.gpr[0] = 0;
            cpu.gpr[1] = 4096;
            cpu.gpr[2] = 1;
            cpu.gpr[3] = 2;
            cpu.gpr[4] = 999;
            cpu.gpr[5] = 0;
            assert_eq!(rt.dispatch_stub("mmap", &mut cpu, &mut mem, &img), StubResult::Return(u64::MAX));

            // Close all fds
            for f in [fd, dup_fd, 12, fdup_fd, fdup_clo_fd] {
                cpu.gpr[0] = f;
                assert_eq!(rt.dispatch_stub("close", &mut cpu, &mut mem, &img), StubResult::Return(0));
            }
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn pthread_cond_wait_returns_etimedout() {
        let mut mem = GuestMemory::new();
        let mut cpu = IrCpuState::new();

        for (kind, bin_kind, expected_etimedout) in [
            (AbiProfileKind::AndroidBionic, BinaryKind::Elf64Arm64, 110u64),
            (AbiProfileKind::DarwinArm64, BinaryKind::MachO64Arm64, 60u64),
        ] {
            let img = LoadedImage::new(bin_kind);
            let mut rt = PosixCoreRuntime::new(kind, None);
            assert_eq!(rt.profile().etimedout as u64, expected_etimedout);
            cpu.gpr[0] = 0x1000;
            cpu.gpr[1] = 0x2000;
            assert_eq!(
                rt.dispatch_stub("pthread_cond_wait", &mut cpu, &mut mem, &img),
                StubResult::Return(expected_etimedout)
            );
            assert_eq!(
                rt.dispatch_stub("pthread_cond_timedwait", &mut cpu, &mut mem, &img),
                StubResult::Return(expected_etimedout)
            );
        }
    }

    #[test]
    fn sigaction_handler_offset_matches_abi() {
        let mut mem = GuestMemory::new();
        let act = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        let old = act + 128;
        let mut cpu = IrCpuState::new();

        // Android Bionic LP64: sa_flags at +0, sa_handler/sa_sigaction at +8.
        let mut rt_bionic = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let img_elf = LoadedImage::new(BinaryKind::Elf64Arm64);
        mem.write_u32(act, 4).unwrap(); // SA_SIGINFO
        mem.write_u64(act + 8, 0x400E_A39C).unwrap();
        cpu.gpr[0] = 30;
        cpu.gpr[1] = act;
        cpu.gpr[2] = old;
        assert_eq!(
            rt_bionic.dispatch_stub("sigaction", &mut cpu, &mut mem, &img_elf),
            StubResult::Return(0)
        );
        assert_eq!(rt_bionic.signal_handler(30), Some(0x400E_A39C));
        cpu.gpr[1] = 0;
        assert_eq!(
            rt_bionic.dispatch_stub("sigaction", &mut cpu, &mut mem, &img_elf),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(old + 8).unwrap(), 0x400E_A39C);

        // Darwin ARM64: __sigaction_u at +0.
        let mut rt_darwin = PosixCoreRuntime::new(AbiProfileKind::DarwinArm64, None);
        let img_macho = LoadedImage::new(BinaryKind::MachO64Arm64);
        mem.write_u64(act, 0x1000_2000).unwrap();
        cpu.gpr[0] = 30;
        cpu.gpr[1] = act;
        cpu.gpr[2] = old;
        assert_eq!(
            rt_darwin.dispatch_stub("sigaction", &mut cpu, &mut mem, &img_macho),
            StubResult::Return(0)
        );
        assert_eq!(rt_darwin.signal_handler(30), Some(0x1000_2000));
    }

    #[test]
    fn hle_bulk_memory_and_string_edge_cases() {
        let mut mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let mut rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let mut cpu = IrCpuState::new();

        let region = mem.map_region(0, PAGE_SIZE * 4, Perm::RW).unwrap();
        let p0 = region;
        let p1 = region + PAGE_SIZE;
        let p2 = region + PAGE_SIZE * 2;
        let p3 = region + PAGE_SIZE * 3;

        // Cross-page memset (with truncated high bits in int val)
        cpu.gpr[0] = p0 + PAGE_SIZE - 100;
        cpu.gpr[1] = 0x1AA;
        cpu.gpr[2] = 600;
        assert_eq!(
            rt.dispatch_stub("memset", &mut cpu, &mut mem, &img),
            StubResult::Return(p0 + PAGE_SIZE - 100)
        );
        let mut check = vec![0u8; 600];
        mem.read_bytes(p0 + PAGE_SIZE - 100, &mut check).unwrap();
        assert!(check.iter().all(|&b| b == 0xAA));

        // Cross-page memcpy
        let pattern: Vec<u8> = (0..5000).map(|i| ((i * 17 + 5) & 0xFF) as u8).collect();
        let src_start = p0 + 123;
        let dst_start = p1 + 3500;
        mem.write_bytes(src_start, &pattern).unwrap();
        cpu.gpr[0] = dst_start;
        cpu.gpr[1] = src_start;
        cpu.gpr[2] = pattern.len() as u64;
        assert_eq!(
            rt.dispatch_stub("memcpy", &mut cpu, &mut mem, &img),
            StubResult::Return(dst_start)
        );
        let mut got = vec![0u8; pattern.len()];
        mem.read_bytes(dst_start, &mut got).unwrap();
        assert_eq!(got, pattern);

        // Overlapping backward memmove (dst > src) across page boundary
        let ov_base = p1 - 300;
        let ov_data: Vec<u8> = (0..700).map(|i| ((i * 3 + 1) & 0xFF) as u8).collect();
        mem.write_bytes(ov_base, &ov_data).unwrap();
        cpu.gpr[0] = ov_base + 150;
        cpu.gpr[1] = ov_base;
        cpu.gpr[2] = 700;
        assert_eq!(
            rt.dispatch_stub("memmove", &mut cpu, &mut mem, &img),
            StubResult::Return(ov_base + 150)
        );
        let mut got_ov = vec![0u8; 700];
        mem.read_bytes(ov_base + 150, &mut got_ov).unwrap();
        assert_eq!(got_ov, ov_data);

        // Overlapping forward memmove (dst < src) across page boundary
        let ov_fwd_src = p2 - 200;
        let ov_fwd_data: Vec<u8> = (0..650).map(|i| ((i * 11 + 7) & 0xFF) as u8).collect();
        mem.write_bytes(ov_fwd_src, &ov_fwd_data).unwrap();
        cpu.gpr[0] = ov_fwd_src - 120;
        cpu.gpr[1] = ov_fwd_src;
        cpu.gpr[2] = 650;
        assert_eq!(
            rt.dispatch_stub("memmove", &mut cpu, &mut mem, &img),
            StubResult::Return(ov_fwd_src - 120)
        );
        let mut got_fwd = vec![0u8; 650];
        mem.read_bytes(ov_fwd_src - 120, &mut got_fwd).unwrap();
        assert_eq!(got_fwd, ov_fwd_data);

        // Cross-page memcmp including unsigned byte ordering (0x80 > 0x7F, 0xFF > 0x01)
        let a_addr = p0 + PAGE_SIZE - 10;
        let b_addr = p2 + PAGE_SIZE - 10;
        let mut bytes_a = vec![b'x'; 64];
        let mut bytes_b = vec![b'x'; 64];
        mem.write_bytes(a_addr, &bytes_a).unwrap();
        mem.write_bytes(b_addr, &bytes_b).unwrap();
        cpu.gpr[0] = a_addr;
        cpu.gpr[1] = b_addr;
        cpu.gpr[2] = 64;
        assert_eq!(rt.dispatch_stub("memcmp", &mut cpu, &mut mem, &img), StubResult::Return(0));

        bytes_a[40] = 0x80;
        bytes_b[40] = 0x7F;
        mem.write_bytes(a_addr, &bytes_a).unwrap();
        mem.write_bytes(b_addr, &bytes_b).unwrap();
        assert_eq!(rt.dispatch_stub("memcmp", &mut cpu, &mut mem, &img), StubResult::Return(1));
        cpu.gpr[0] = b_addr;
        cpu.gpr[1] = a_addr;
        assert_eq!(
            rt.dispatch_stub("memcmp", &mut cpu, &mut mem, &img),
            StubResult::Return((-1i64) as u64)
        );

        // Cross-page memchr (found on second page, not found, high bits truncated)
        let mc_base = p1 - 30;
        let mut mc_buf = vec![b'a'; 600];
        mc_buf[400] = 0xFE;
        mem.write_bytes(mc_base, &mc_buf).unwrap();
        cpu.gpr[0] = mc_base;
        cpu.gpr[1] = 0x1FE; // truncates to 0xFE
        cpu.gpr[2] = 600;
        assert_eq!(
            rt.dispatch_stub("memchr", &mut cpu, &mut mem, &img),
            StubResult::Return(mc_base + 400)
        );
        cpu.gpr[1] = 0xFD;
        assert_eq!(rt.dispatch_stub("memchr", &mut cpu, &mut mem, &img), StubResult::Return(0));
        // Stops on match without touching unmapped trailing page
        let edge_base = p3 + PAGE_SIZE - 8;
        mem.write_bytes(edge_base, b"abZdefgh").unwrap();
        cpu.gpr[0] = edge_base;
        cpu.gpr[1] = b'Z' as u64;
        cpu.gpr[2] = 100;
        assert_eq!(
            rt.dispatch_stub("memchr", &mut cpu, &mut mem, &img),
            StubResult::Return(edge_base + 2)
        );

        // Cross-page strlen & strnlen (> 256 byte chunks)
        let s_base = p0 + PAGE_SIZE - 50;
        let mut long_str = vec![b'A'; 700];
        long_str[500] = 0x81;
        long_str.push(0);
        mem.write_bytes(s_base, &long_str).unwrap();
        cpu.gpr[0] = s_base;
        assert_eq!(rt.dispatch_stub("strlen", &mut cpu, &mut mem, &img), StubResult::Return(700));
        cpu.gpr[1] = 300;
        assert_eq!(rt.dispatch_stub("strnlen", &mut cpu, &mut mem, &img), StubResult::Return(300));
        cpu.gpr[1] = 900;
        assert_eq!(rt.dispatch_stub("strnlen", &mut cpu, &mut mem, &img), StubResult::Return(700));

        // Cross-page strcmp & strncmp (unsigned bytes and stopping at NUL)
        let s2_base = p2 + PAGE_SIZE - 50;
        let mut long_str2 = long_str.clone();
        long_str2[500] = 0x7F;
        mem.write_bytes(s2_base, &long_str2).unwrap();
        cpu.gpr[0] = s_base;
        cpu.gpr[1] = s2_base;
        assert_eq!(rt.dispatch_stub("strcmp", &mut cpu, &mut mem, &img), StubResult::Return(1));
        cpu.gpr[0] = s2_base;
        cpu.gpr[1] = s_base;
        assert_eq!(
            rt.dispatch_stub("strcmp", &mut cpu, &mut mem, &img),
            StubResult::Return((-1i64) as u64)
        );
        cpu.gpr[2] = 500;
        assert_eq!(rt.dispatch_stub("strncmp", &mut cpu, &mut mem, &img), StubResult::Return(0));
        cpu.gpr[2] = 501;
        assert_eq!(
            rt.dispatch_stub("strncmp", &mut cpu, &mut mem, &img),
            StubResult::Return((-1i64) as u64)
        );

        // Short strings equal even with differing bytes after NUL
        let st_a = p0 + 16;
        let st_b = p0 + 64;
        mem.write_bytes(st_a, b"hi\0ZZZ").unwrap();
        mem.write_bytes(st_b, b"hi\0AAA").unwrap();
        cpu.gpr[0] = st_a;
        cpu.gpr[1] = st_b;
        assert_eq!(rt.dispatch_stub("strcmp", &mut cpu, &mut mem, &img), StubResult::Return(0));
        cpu.gpr[2] = 6;
        assert_eq!(rt.dispatch_stub("strncmp", &mut cpu, &mut mem, &img), StubResult::Return(0));

        // Cross-page strcpy & strncpy (with NUL padding and exact-length no-padding)
        let cp_dst = p1 + PAGE_SIZE - 40;
        cpu.gpr[0] = cp_dst;
        cpu.gpr[1] = s_base;
        assert_eq!(
            rt.dispatch_stub("strcpy", &mut cpu, &mut mem, &img),
            StubResult::Return(cp_dst)
        );
        let mut cp_out = vec![0xFFu8; 701];
        mem.read_bytes(cp_dst, &mut cp_out).unwrap();
        assert_eq!(cp_out, long_str);

        let np_dst = p2 + 100;
        mem.fill_guest(np_dst, 0xCC, 16).unwrap();
        let short_src = p0 + 128;
        mem.write_bytes(short_src, b"wire\0").unwrap();
        cpu.gpr[0] = np_dst;
        cpu.gpr[1] = short_src;
        cpu.gpr[2] = 10;
        assert_eq!(
            rt.dispatch_stub("strncpy", &mut cpu, &mut mem, &img),
            StubResult::Return(np_dst)
        );
        let mut np_out = [0u8; 12];
        mem.read_bytes(np_dst, &mut np_out).unwrap();
        assert_eq!(&np_out, b"wire\0\0\0\0\0\0\xCC\xCC");

        // strncpy when src >= n: no NUL appended
        mem.fill_guest(np_dst, 0xDD, 8).unwrap();
        cpu.gpr[0] = np_dst;
        cpu.gpr[1] = short_src;
        cpu.gpr[2] = 3;
        rt.dispatch_stub("strncpy", &mut cpu, &mut mem, &img);
        let mut np_trunc = [0u8; 5];
        mem.read_bytes(np_dst, &mut np_trunc).unwrap();
        assert_eq!(&np_trunc, b"wir\xDD\xDD");

        // strcat & strncat
        let cat_dst = p3 + 100;
        mem.write_bytes(cat_dst, b"pro\0XXXXXX").unwrap();
        let cat_src = p3 + 200;
        mem.write_bytes(cat_src, b"scenia!\0").unwrap();
        cpu.gpr[0] = cat_dst;
        cpu.gpr[1] = cat_src;
        cpu.gpr[2] = 6;
        assert_eq!(
            rt.dispatch_stub("strncat", &mut cpu, &mut mem, &img),
            StubResult::Return(cat_dst)
        );
        assert_eq!(mem.read_cstr(cat_dst, 32).unwrap(), "proscenia");
        cpu.gpr[0] = cat_dst;
        cpu.gpr[1] = cat_src + 6; // "!\0"
        assert_eq!(
            rt.dispatch_stub("strcat", &mut cpu, &mut mem, &img),
            StubResult::Return(cat_dst)
        );
        assert_eq!(mem.read_cstr(cat_dst, 32).unwrap(), "proscenia!");
    }

    #[test]
    fn sigset_sigaction_mask_and_pthread_sigmask_roundtrip() {
        let mem = GuestMemory::new();
        let page = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        let set_addr = page;
        let old_addr = page + 16;
        let act_addr = page + 64;
        let oldact_addr = page + 128;
        let mut cpu = IrCpuState::new();

        // Android Bionic LP64: 64-bit sigset_t, SIG_BLOCK=0, SIG_UNBLOCK=1, SIG_SETMASK=2,
        // struct sigaction { sa_flags(+0), sa_handler(+8), sa_mask(+16) }.
        let rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let sp = Arc::new(VcpuSafepoint::new(1));
        let mut tctx = ThreadExecContext::new(1);
        tctx.safepoint = Some(Arc::clone(&sp));

        cpu.gpr[0] = set_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigfillset", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(set_addr).unwrap(), u64::MAX);

        // Remove SIGXCPU (24) from full mask, matching Boehm GC suspend_handler_mask.
        cpu.gpr[0] = set_addr;
        cpu.gpr[1] = 24;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigdelset", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(
            rt.dispatch_stub_for_thread("sigismember", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        cpu.gpr[1] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigismember", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(1)
        );

        // sigaction saves and restores sa_flags, sa_handler, and sa_mask.
        let expected_mask = mem.read_u64(set_addr).unwrap();
        mem.write_u32(act_addr, 0x1000_0004).unwrap(); // SA_RESTART | SA_SIGINFO
        mem.write_u64(act_addr + 8, 0x4000_1234).unwrap();
        mem.write_u64(act_addr + 16, expected_mask).unwrap();
        cpu.gpr[0] = 30;
        cpu.gpr[1] = act_addr;
        cpu.gpr[2] = oldact_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigaction", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        let stored = rt.signal_action(30);
        assert_eq!(stored.handler, 0x4000_1234);
        assert_eq!(stored.mask, expected_mask);
        assert_eq!(stored.flags, 0x1000_0004);
        cpu.gpr[1] = 0;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigaction", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u32(oldact_addr).unwrap(), 0x1000_0004);
        assert_eq!(mem.read_u64(oldact_addr + 8).unwrap(), 0x4000_1234);
        assert_eq!(mem.read_u64(oldact_addr + 16).unwrap(), expected_mask);

        // pthread_sigmask blocks/unblocks signal 30 on VcpuSafepoint.
        cpu.gpr[0] = set_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigemptyset", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        cpu.gpr[1] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("sigaddset", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        cpu.gpr[0] = 0; // SIG_BLOCK (Bionic)
        cpu.gpr[1] = set_addr;
        cpu.gpr[2] = old_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_sigmask", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(old_addr).unwrap(), 0);
        assert!(sp.request_signal(30));
        assert_eq!(sp.pending_signal(), 0, "blocked SIGPWR must not be deliverable");

        cpu.gpr[0] = 1; // SIG_UNBLOCK (Bionic)
        cpu.gpr[1] = set_addr;
        cpu.gpr[2] = old_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_sigmask", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(old_addr).unwrap(), 1u64 << 29);
        assert_eq!(sp.pending_signal(), 30, "unblocking must reveal queued SIGPWR");

        // Darwin ARM64: 32-bit sigset_t and SIG_BLOCK=1.
        let rt_d = PosixCoreRuntime::new(AbiProfileKind::DarwinArm64, None);
        let img_d = LoadedImage::new(BinaryKind::MachO64Arm64);
        let mut tctx_d = ThreadExecContext::new(1);
        cpu.gpr[0] = set_addr;
        assert_eq!(
            rt_d.dispatch_stub_for_thread("sigemptyset", &mut cpu, &mem, &img_d, &mut tctx_d),
            StubResult::Return(0)
        );
        cpu.gpr[1] = 30;
        assert_eq!(
            rt_d.dispatch_stub_for_thread("sigaddset", &mut cpu, &mem, &img_d, &mut tctx_d),
            StubResult::Return(0)
        );
        cpu.gpr[0] = 1; // SIG_BLOCK (Darwin)
        cpu.gpr[1] = set_addr;
        cpu.gpr[2] = old_addr;
        assert_eq!(
            rt_d.dispatch_stub_for_thread("pthread_sigmask", &mut cpu, &mem, &img_d, &mut tctx_d),
            StubResult::Return(0)
        );
        assert_eq!(tctx_d.sigmask, 1u64 << 29);
    }

    #[test]
    fn pthread_getattr_np_per_thread_stack_and_ucontext_roots() {
        let mem = GuestMemory::new();
        let page = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        let attr = page;
        let sb_out = page + 64;
        let ss_out = page + 72;
        let jmp_buf = page + 128;
        let uctx = page + 512;

        let rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        rt.set_main_stack(0x8_0000_0000, 0x20_0000);
        rt.register_thread_stack(2, 0x9_0000_0000, 0x20_0000);

        let mut cpu = IrCpuState::new();
        let mut tctx = ThreadExecContext::new(1);
        tctx.stack_base = 0x8_0000_0000;
        tctx.stack_size = 0x20_0000;

        // Pre-fill attr with garbage, then init and query tid=2 from tid=1.
        mem.write_u64(attr, 0xDEAD_BEEF).unwrap();
        mem.write_u64(attr + 8, 0xBAD0_CAFE).unwrap();
        cpu.gpr[0] = attr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_attr_init", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        cpu.gpr[0] = 2; // target_tid = worker 2
        cpu.gpr[1] = attr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_getattr_np", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        cpu.gpr[0] = attr;
        cpu.gpr[1] = sb_out;
        cpu.gpr[2] = ss_out;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_attr_getstack", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(sb_out).unwrap(), 0x9_0000_0000);
        assert_eq!(mem.read_u64(ss_out).unwrap(), 0x20_0000);

        // Verify _setjmp / getcontext spill GPRs, SP, PC, and FP/SIMD registers accurately.
        cpu.gpr[19] = 0x1111_2222_3333_4444;
        cpu.gpr[21] = 0xCAFE_BABE_DEAD_BEEF;
        cpu.gpr[30] = 0x4000_8000;
        cpu.gpr[31] = 0x8_001F_FF00;
        cpu.vec[8] = 0x5555_6666_7777_8888u128;
        cpu.gpr[0] = jmp_buf;
        assert_eq!(
            rt.dispatch_stub_for_thread("_setjmp", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(jmp_buf).unwrap(), 0x1111_2222_3333_4444);
        assert_eq!(mem.read_u64(jmp_buf + 2 * 8).unwrap(), 0xCAFE_BABE_DEAD_BEEF);
        assert_eq!(mem.read_u64(jmp_buf + 12 * 8).unwrap(), 0x8_001F_FF00);
        assert_eq!(mem.read_u64(jmp_buf + 13 * 8).unwrap(), 0x5555_6666_7777_8888);

        cpu.gpr[0] = uctx;
        assert_eq!(
            rt.dispatch_stub_for_thread("getcontext", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        // Bionic AArch64 ucontext_t: uc_mcontext @ +176, regs[i] @ +184 + i*8, sp @ +432, pc @ +440.
        assert_eq!(mem.read_u64(uctx + 184 + 21 * 8).unwrap(), 0xCAFE_BABE_DEAD_BEEF);
        assert_eq!(mem.read_u64(uctx + 432).unwrap(), 0x8_001F_FF00);
        assert_eq!(mem.read_u64(uctx + 440).unwrap(), 0x4000_8000);
        assert_eq!(mem.read_u32(uctx + 464).unwrap(), 0x4650_8001);
        assert_eq!(mem.read_u64(uctx + 464 + 16 + 8 * 16).unwrap(), 0x5555_6666_7777_8888);
    }

    #[test]
    fn gettid_tgkill_proc_self_task_and_siglongjmp_roundtrip() {
        let mem = GuestMemory::new();
        let page = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        let rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);

        let reg = Arc::new(SafepointRegistry::new());
        let sp1 = Arc::new(VcpuSafepoint::new(1));
        let sp2 = Arc::new(VcpuSafepoint::new(2));
        let sp3 = Arc::new(VcpuSafepoint::new(3));
        reg.register(Arc::clone(&sp1));
        reg.register(Arc::clone(&sp2));
        reg.register(Arc::clone(&sp3));
        // Mark tid=3 as exited so /proc/self/task and pthread_getattr_np exclude it.
        assert!(sp3.mark_exited(&[0u64; 32]));
        rt.set_safepoints(Arc::clone(&reg));
        rt.set_main_stack(0x8_0000_0000, 0x20_0000);
        rt.register_thread_stack(2, 0x9_0000_0000, 0x20_0000);

        let mut cpu = IrCpuState::new();
        let mut tctx = ThreadExecContext::new(1);
        tctx.stack_base = 0x8_0000_0000;
        tctx.stack_size = 0x20_0000;
        tctx.safepoint = Some(Arc::clone(&sp1));

        // Direct gettid() and tgkill() + syscall(SYS_tgkill=131 / SYS_tkill=130).
        assert_eq!(
            rt.dispatch_stub_for_thread("gettid", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(1)
        );
        // tgkill(1000, 2, 30) delivers SIGPWR=30 to tid=2.
        cpu.gpr[0] = 1000;
        cpu.gpr[1] = 2;
        cpu.gpr[2] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("tgkill", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(sp2.take_pending_signal(), 30);

        // tgkill with wrong tgid returns -1 (ESRCH); exited tid=3 returns -1 (ESRCH); bad sig returns EINVAL.
        cpu.gpr[0] = 9999;
        cpu.gpr[1] = 2;
        cpu.gpr[2] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("tgkill", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(u64::MAX)
        );
        assert_eq!(tctx.errno_val, POSIX_ESRCH);

        cpu.gpr[0] = 1000;
        cpu.gpr[1] = 3;
        cpu.gpr[2] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("tgkill", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(u64::MAX)
        );
        assert_eq!(tctx.errno_val, POSIX_ESRCH);

        // syscall(SYS_tgkill=131, 1000, 2, 24) and syscall(SYS_tkill=130, 2, 30).
        cpu.gpr[0] = 131;
        cpu.gpr[1] = 1000;
        cpu.gpr[2] = 2;
        cpu.gpr[3] = 24;
        assert_eq!(
            rt.dispatch_stub_for_thread("syscall", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(sp2.take_pending_signal(), 24);

        cpu.gpr[0] = 130;
        cpu.gpr[1] = 2;
        cpu.gpr[2] = 30;
        assert_eq!(
            rt.dispatch_stub_for_thread("syscall", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(sp2.take_pending_signal(), 30);

        // pthread_kill rejects out-of-range signal with EINVAL.
        cpu.gpr[0] = 2;
        cpu.gpr[1] = 99;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_kill", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(rt.profile().einval as u64)
        );

        // pthread_getattr_np returns ESRCH for exited tid=3, and pthread_attr_getguardsize returns 0.
        let attr = page;
        cpu.gpr[0] = 3;
        cpu.gpr[1] = attr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_getattr_np", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(POSIX_ESRCH as u64)
        );
        let guard_out = page + 64;
        mem.write_u64(guard_out, 0xDEAD).unwrap();
        cpu.gpr[0] = attr;
        cpu.gpr[1] = guard_out;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_attr_getguardsize", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        assert_eq!(mem.read_u64(guard_out).unwrap(), 0);

        // opendir("/proc/self/task") + readdir + closedir enumerates live TIDs (1, 2) without exited 3.
        let path_addr = page + 128;
        mem.write_bytes(path_addr, b"/proc/self/task\0").unwrap();
        cpu.gpr[0] = path_addr;
        let StubResult::Return(dirp) =
            rt.dispatch_stub_for_thread("opendir", &mut cpu, &mem, &img, &mut tctx)
        else {
            panic!("expected Return from opendir");
        };
        assert_ne!(dirp, 0);
        let mut names = Vec::new();
        loop {
            cpu.gpr[0] = dirp;
            let StubResult::Return(ent) =
                rt.dispatch_stub_for_thread("readdir", &mut cpu, &mem, &img, &mut tctx)
            else {
                panic!("expected Return from readdir");
            };
            if ent == 0 {
                break;
            }
            let raw = read_cstr_bytes(&mem, ent + 19, 64);
            names.push(String::from_utf8_lossy(&raw).into_owned());
        }
        assert_eq!(names, vec![".", "..", "1", "2"]);
        cpu.gpr[0] = dirp;
        assert_eq!(
            rt.dispatch_stub_for_thread("closedir", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );

        // sigsetjmp(env, 1) + siglongjmp(env, 0) restores callee-saved regs, signal mask, and returns 1.
        let env = page + 256;
        sp1.set_signal_mask(1u64 << 9);
        cpu.gpr[19] = 0xAAAA_BBBB_CCCC_DDDD;
        cpu.gpr[30] = 0x4000_1234;
        cpu.gpr[31] = 0x8_001F_F000;
        cpu.vec[9] = 0x1234_5678_9ABC_DEF0u128;
        cpu.gpr[0] = env;
        cpu.gpr[1] = 1; // savemask = true
        assert_eq!(
            rt.dispatch_stub_for_thread("sigsetjmp", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(0)
        );
        // Clobber registers and signal mask before siglongjmp(env, 0).
        sp1.set_signal_mask(0xFFFF);
        cpu.gpr[19] = 0;
        cpu.gpr[30] = 0;
        cpu.gpr[31] = 0x8_001E_0000;
        cpu.vec[9] = 0;
        cpu.gpr[0] = env;
        cpu.gpr[1] = 0;
        assert_eq!(
            rt.dispatch_stub_for_thread("siglongjmp", &mut cpu, &mem, &img, &mut tctx),
            StubResult::Return(1)
        );
        assert_eq!(cpu.gpr[19], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.gpr[30], 0x4000_1234);
        assert_eq!(cpu.gpr[31], 0x8_001F_F000);
        assert_eq!(cpu.vec[9] as u64, 0x1234_5678_9ABC_DEF0);
        assert_eq!(sp1.signal_mask(), 1u64 << 9);
    }

    #[test]
    fn extra_root_persistent_data_atomic_save_and_confinement() {
        let base = std::env::temp_dir().join(format!(
            "proscenia_wire_w26_save_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);
        let guest_root = base.join("assets/bin/Data");
        let save_root = base.join("persistent/Proscenia");
        let outside_dir = base.join("outside_secret");
        std::fs::create_dir_all(&guest_root).unwrap();
        std::fs::create_dir_all(&save_root).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();
        let secret_file = outside_dir.join("secret.txt");
        std::fs::write(&secret_file, b"TOP_SECRET").unwrap();

        // Unit-test env parsing helper (ignores `/`, empty, and relative entries).
        let joined = std::env::join_paths([
            Path::new("/"),
            Path::new("relative/dir"),
            save_root.as_path(),
            guest_root.as_path(),
        ])
        .unwrap();
        let parsed = parse_extra_roots_var(&joined);
        assert_eq!(parsed, vec![save_root.clone(), guest_root.clone()]);

        // Unit-test automatic Proscenia app-data candidate generation.
        let candidates = default_proscenia_data_roots_for(
            Some(Path::new("/Users/tester")),
            Some(Path::new("/xdg/data")),
            Some(Path::new("/xdg/cfg")),
            Some(Path::new("/xdg/cache")),
            Path::new("/tmp"),
        );
        assert!(candidates.contains(&PathBuf::from("/Users/tester/.local/share/Proscenia")));
        assert!(candidates.contains(&PathBuf::from("/xdg/data/Proscenia")));
        assert!(candidates.contains(&PathBuf::from("/tmp/proscenia_runtime")));
        #[cfg(target_os = "macos")]
        assert!(candidates.contains(&PathBuf::from(
            "/Users/tester/Library/Application Support/Proscenia"
        )));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let _ = symlink(&secret_file, save_root.join("escape_leaf_link"));
            let _ = symlink(&outside_dir, save_root.join("escape_dir_link"));
            let _ = symlink(
                outside_dir.join("nonexistent_target"),
                save_root.join("dangling_escape_link"),
            );
        }

        let write_cstr = |mem: &GuestMemory, addr: u64, s: &str| {
            let mut bytes = s.as_bytes().to_vec();
            bytes.push(0);
            mem.write_bytes(addr, &bytes).unwrap();
        };

        for (kind, bin_kind, at_fdcwd, stat_size_off, dirent_type_off, dirent_name_off) in [
            (
                AbiProfileKind::AndroidBionic,
                BinaryKind::Elf64Arm64,
                -100i32,
                48u64,
                18u64,
                19u64,
            ),
            (
                AbiProfileKind::DarwinArm64,
                BinaryKind::MachO64Arm64,
                -2i32,
                96u64,
                20u64,
                21u64,
            ),
        ] {
            let mut mem = GuestMemory::new();
            let img = LoadedImage::new(bin_kind);
            let mut rt = PosixCoreRuntime::new(kind, Some(guest_root.clone()));
            rt.add_extra_root(save_root.clone());
            // Attempting to add `/` or relative path must be silently ignored.
            rt.add_extra_root(PathBuf::from("/"));
            rt.add_extra_root(PathBuf::from("rel/path"));

            let mut cpu = IrCpuState::new();
            let p1 = mem.alloc(1024, 8).unwrap();
            let p2 = mem.alloc(1024, 8).unwrap();
            let data_buf = mem.alloc(256, 8).unwrap();
            let st_buf = mem.alloc(160, 8).unwrap();

            // 1. Traversal attacks must be strictly rejected with EACCES (never opening host files).
            for bad in [
                "../../../etc/passwd".to_string(),
                "/../../../etc/passwd".to_string(),
                format!("{}/../outside_secret/secret.txt", save_root.display()),
                format!(
                    "{}/android_koroni/../../outside_secret/secret.txt",
                    save_root.display()
                ),
                format!("{}/../../../outside_secret/secret.txt", guest_root.display()),
            ] {
                write_cstr(&mem, p1, &bad);
                cpu.gpr[0] = p1;
                cpu.gpr[1] = rt.profile().o_rdonly as u64;
                assert_eq!(
                    rt.dispatch_stub("open", &mut cpu, &mut mem, &img),
                    StubResult::Return(u64::MAX),
                    "traversal path must fail: {bad}"
                );
                let errno_val = rt.default_thread.lock().unwrap().errno_val;
                assert_eq!(
                    errno_val,
                    rt.profile().eacces,
                    "traversal path must yield EACCES: {bad}"
                );
            }

            // Arbitrary host file outside guest_root and extra_roots must never be readable.
            write_cstr(&mem, p1, &secret_file.to_string_lossy());
            cpu.gpr[0] = p1;
            cpu.gpr[1] = rt.profile().o_rdonly as u64;
            assert_eq!(
                rt.dispatch_stub("open", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );

            // Symlink escapes inside save_root must be rejected with EACCES.
            #[cfg(unix)]
            for sym_escape in [
                save_root.join("escape_leaf_link"),
                save_root.join("escape_dir_link/secret.txt"),
                save_root.join("escape_dir_link/new_file.tmp"),
                save_root.join("dangling_escape_link"),
            ] {
                write_cstr(&mem, p1, &sym_escape.to_string_lossy());
                cpu.gpr[0] = p1;
                cpu.gpr[1] = (rt.profile().o_rdwr | rt.profile().o_creat) as u64;
                assert_eq!(
                    rt.dispatch_stub("open", &mut cpu, &mut mem, &img),
                    StubResult::Return(u64::MAX),
                    "symlink escape must fail: {}",
                    sym_escape.display()
                );
                let errno_val = rt.default_thread.lock().unwrap().errno_val;
                assert_eq!(
                    errno_val,
                    rt.profile().eacces,
                    "symlink escape must yield EACCES: {}",
                    sym_escape.display()
                );
            }

            // 2. Full ES3.Save flow inside allowed persistentDataPath:
            //    mkdir -> open(.tmp) -> write -> ftruncate -> fsync -> close -> rename -> stat -> read -> opendir -> unlink -> rmdir
            let game_dir = save_root.join(format!("android_koroni_{:?}", kind));
            let tmp_path = game_dir.join("SaveFile.es3.tmp");
            let final_path = game_dir.join("SaveFile.es3");

            // mkdir creates subdirectory; second mkdir returns EEXIST.
            write_cstr(&mem, p1, &game_dir.to_string_lossy());
            cpu.gpr[0] = p1;
            cpu.gpr[1] = 0o755;
            assert_eq!(
                rt.dispatch_stub("mkdir", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            assert_eq!(
                rt.dispatch_stub("mkdir", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );
            assert_eq!(rt.default_thread.lock().unwrap().errno_val, rt.profile().eexist);

            // openat(AT_FDCWD, SaveFile.es3.tmp, O_RDWR|O_CREAT|O_TRUNC)
            write_cstr(&mem, p1, &tmp_path.to_string_lossy());
            cpu.gpr[0] = at_fdcwd as i64 as u64;
            cpu.gpr[1] = p1;
            cpu.gpr[2] = (rt.profile().o_rdwr | rt.profile().o_creat | rt.profile().o_trunc) as u64;
            cpu.gpr[3] = 0o644;
            let StubResult::Return(fd) = rt.dispatch_stub("openat", &mut cpu, &mut mem, &img)
            else {
                panic!("expected fd from openat");
            };
            assert_ne!(fd, u64::MAX);

            let payload_v1 = b"{\"bgm\":0.8,\"se\":0.6}EXTRA";
            mem.write_bytes(data_buf, payload_v1).unwrap();
            cpu.gpr[0] = fd;
            cpu.gpr[1] = data_buf;
            cpu.gpr[2] = payload_v1.len() as u64;
            assert_eq!(
                rt.dispatch_stub("write", &mut cpu, &mut mem, &img),
                StubResult::Return(payload_v1.len() as u64)
            );

            // ftruncate removes trailing "EXTRA" + fsync + close.
            let trimmed_len = payload_v1.len() - 5;
            cpu.gpr[0] = fd;
            cpu.gpr[1] = trimmed_len as u64;
            assert_eq!(
                rt.dispatch_stub("ftruncate", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            cpu.gpr[0] = fd;
            assert_eq!(
                rt.dispatch_stub("fsync", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            cpu.gpr[0] = fd;
            assert_eq!(
                rt.dispatch_stub("close", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // Atomic rename SaveFile.es3.tmp -> SaveFile.es3.
            write_cstr(&mem, p1, &tmp_path.to_string_lossy());
            write_cstr(&mem, p2, &final_path.to_string_lossy());
            cpu.gpr[0] = p1;
            cpu.gpr[1] = p2;
            assert_eq!(
                rt.dispatch_stub("rename", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // .tmp must be gone, SaveFile.es3 must exist with exact size via stat/lstat/access.
            cpu.gpr[0] = p1;
            assert_eq!(
                rt.dispatch_stub("access", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );
            cpu.gpr[0] = p2;
            assert_eq!(
                rt.dispatch_stub("access", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            cpu.gpr[0] = p2;
            cpu.gpr[1] = st_buf;
            assert_eq!(
                rt.dispatch_stub("stat", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            assert_eq!(mem.read_u64(st_buf + stat_size_off).unwrap(), trimmed_len as u64);

            cpu.gpr[0] = p2;
            cpu.gpr[1] = st_buf;
            assert_eq!(
                rt.dispatch_stub("lstat", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            assert_eq!(mem.read_u64(st_buf + stat_size_off).unwrap(), trimmed_len as u64);

            // Second atomic overwrite: write v2 to .tmp and rename over existing SaveFile.es3.
            let payload_v2 = b"{\"bgm\":1.0}";
            write_cstr(&mem, p1, &tmp_path.to_string_lossy());
            cpu.gpr[0] = p1;
            cpu.gpr[1] = (rt.profile().o_wronly | rt.profile().o_creat | rt.profile().o_trunc) as u64;
            let StubResult::Return(fd2) = rt.dispatch_stub("open", &mut cpu, &mut mem, &img) else {
                panic!("expected fd2");
            };
            assert_ne!(fd2, u64::MAX);
            mem.write_bytes(data_buf, payload_v2).unwrap();
            cpu.gpr[0] = fd2;
            cpu.gpr[1] = data_buf;
            cpu.gpr[2] = payload_v2.len() as u64;
            assert_eq!(
                rt.dispatch_stub("write", &mut cpu, &mut mem, &img),
                StubResult::Return(payload_v2.len() as u64)
            );
            cpu.gpr[0] = fd2;
            assert_eq!(
                rt.dispatch_stub("close", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            cpu.gpr[0] = p1;
            cpu.gpr[1] = p2;
            assert_eq!(
                rt.dispatch_stub("rename", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // Read back overwritten SaveFile.es3 and verify exact v2 bytes.
            cpu.gpr[0] = p2;
            cpu.gpr[1] = rt.profile().o_rdonly as u64;
            let StubResult::Return(rd_fd) = rt.dispatch_stub("open", &mut cpu, &mut mem, &img)
            else {
                panic!("expected rd_fd");
            };
            assert_ne!(rd_fd, u64::MAX);
            cpu.gpr[0] = rd_fd;
            cpu.gpr[1] = data_buf;
            cpu.gpr[2] = 64;
            assert_eq!(
                rt.dispatch_stub("read", &mut cpu, &mut mem, &img),
                StubResult::Return(payload_v2.len() as u64)
            );
            let mut got = vec![0u8; payload_v2.len()];
            mem.read_bytes(data_buf, &mut got).unwrap();
            assert_eq!(&got, payload_v2);
            cpu.gpr[0] = rd_fd;
            assert_eq!(
                rt.dispatch_stub("close", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // opendir + readdir + closedir sees SaveFile.es3 with DT_REG (8).
            write_cstr(&mem, p1, &game_dir.to_string_lossy());
            cpu.gpr[0] = p1;
            let StubResult::Return(dirp) = rt.dispatch_stub("opendir", &mut cpu, &mut mem, &img)
            else {
                panic!("expected dirp");
            };
            assert_ne!(dirp, 0);
            let mut found_save = false;
            loop {
                cpu.gpr[0] = dirp;
                let StubResult::Return(ent) =
                    rt.dispatch_stub("readdir", &mut cpu, &mut mem, &img)
                else {
                    panic!("expected dirent");
                };
                if ent == 0 {
                    break;
                }
                let d_type = mem.read_u8(ent + dirent_type_off).unwrap();
                let name = String::from_utf8_lossy(&read_cstr_bytes(
                    &mem,
                    ent + dirent_name_off,
                    64,
                ))
                .into_owned();
                if name == "SaveFile.es3" {
                    assert_eq!(d_type, 8, "SaveFile.es3 must report DT_REG=8");
                    found_save = true;
                }
            }
            assert!(found_save, "opendir/readdir must enumerate SaveFile.es3");
            cpu.gpr[0] = dirp;
            assert_eq!(
                rt.dispatch_stub("closedir", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // unlink SaveFile.es3 and rmdir game_dir.
            cpu.gpr[0] = p2;
            assert_eq!(
                rt.dispatch_stub("unlink", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );
            cpu.gpr[0] = p2;
            assert_eq!(
                rt.dispatch_stub("access", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );
            write_cstr(&mem, p1, &game_dir.to_string_lossy());
            cpu.gpr[0] = p1;
            assert_eq!(
                rt.dispatch_stub("rmdir", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // Cannot delete an allowed root itself.
            write_cstr(&mem, p1, &save_root.to_string_lossy());
            cpu.gpr[0] = p1;
            assert_eq!(
                rt.dispatch_stub("rmdir", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );
            assert_eq!(rt.default_thread.lock().unwrap().errno_val, rt.profile().eacces);
        }

        // 3. Automatic host Proscenia runtime directory (<temp_dir>/proscenia_runtime) works
        //    without explicit add_extra_root, and rejects `..` escape with EACCES.
        let auto_root = std::env::temp_dir().join("proscenia_runtime");
        let existed_before = auto_root.exists();
        let auto_sub = auto_root.join(format!("wire_w26_auto_{}", std::process::id()));
        std::fs::create_dir_all(&auto_sub).unwrap();
        {
            let mut mem = GuestMemory::new();
            let img = LoadedImage::new(BinaryKind::Elf64Arm64);
            let mut rt =
                PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, Some(guest_root.clone()));
            let mut cpu = IrCpuState::new();
            let p1 = mem.alloc(512, 8).unwrap();

            let auto_file = auto_sub.join("auto_save.es3");
            write_cstr(&mem, p1, &auto_file.to_string_lossy());
            cpu.gpr[0] = p1;
            cpu.gpr[1] = (rt.profile().o_rdwr | rt.profile().o_creat | rt.profile().o_trunc) as u64;
            let StubResult::Return(fd) = rt.dispatch_stub("open", &mut cpu, &mut mem, &img) else {
                panic!("expected fd for auto Proscenia runtime dir");
            };
            assert_ne!(fd, u64::MAX);
            cpu.gpr[0] = fd;
            assert_eq!(
                rt.dispatch_stub("close", &mut cpu, &mut mem, &img),
                StubResult::Return(0)
            );

            // Escaping auto_root via `..` must fail with EACCES.
            let auto_escape = format!("{}/../should_never_escape.txt", auto_root.display());
            write_cstr(&mem, p1, &auto_escape);
            cpu.gpr[0] = p1;
            cpu.gpr[1] = (rt.profile().o_rdwr | rt.profile().o_creat) as u64;
            assert_eq!(
                rt.dispatch_stub("open", &mut cpu, &mut mem, &img),
                StubResult::Return(u64::MAX)
            );
            assert_eq!(rt.default_thread.lock().unwrap().errno_val, rt.profile().eacces);
        }
        let _ = std::fs::remove_dir_all(&auto_sub);
        if !existed_before {
            let _ = std::fs::remove_dir(&auto_root);
        }

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn fast_mutex_cache_invalidation_recursion_and_contention() {
        let rt = Arc::new(PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None));
        let mem = GuestMemory::new();
        let img = LoadedImage::new(BinaryKind::Elf64Arm64);
        let mtx_addr = 0x1000_0040u64;
        let attr_addr = 0x1000_0080u64;
        let regs = [0u64; 32];
        let mut t1 = ThreadExecContext::new(1);

        // 1. Default mutex: lock -> trylock returns EBUSY -> unlock -> trylock succeeds -> unlock
        assert!(rt.fast_pthread_mutex_lock(mtx_addr, &mut t1, &regs));
        assert_eq!(
            rt.fast_pthread_mutex_trylock(mtx_addr, &mut t1),
            rt.profile().ebusy as u64
        );
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);
        assert_eq!(rt.fast_pthread_mutex_trylock(mtx_addr, &mut t1), 0);
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);

        // 2. Re-initialize same address as RECURSIVE via pthread_mutex_init:
        //    must bump `mutex_gen` and invalidate `t1.mutex_cache` immediately.
        let mut cpu = IrCpuState::new();
        cpu.gpr[0] = attr_addr;
        cpu.gpr[1] = PTHREAD_MUTEX_RECURSIVE_LINUX as u64;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_mutexattr_settype", &mut cpu, &mem, &img, &mut t1),
            StubResult::Return(0)
        );
        cpu.gpr[0] = mtx_addr;
        cpu.gpr[1] = attr_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_mutex_init", &mut cpu, &mem, &img, &mut t1),
            StubResult::Return(0)
        );
        assert!(rt.fast_pthread_mutex_lock(mtx_addr, &mut t1, &regs));
        assert_eq!(rt.fast_pthread_mutex_trylock(mtx_addr, &mut t1), 0);
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);

        // 3. Multi-thread contention with waiters bit + wake + handoff.
        assert!(rt.fast_pthread_mutex_lock(mtx_addr, &mut t1, &regs));
        let rt2 = Arc::clone(&rt);
        let acquired = Arc::new(AtomicBool::new(false));
        let acquired2 = Arc::clone(&acquired);
        let handle = std::thread::spawn(move || {
            let mut t2 = ThreadExecContext::new(2);
            let regs2 = [0u64; 32];
            assert_eq!(
                rt2.fast_pthread_mutex_trylock(mtx_addr, &mut t2),
                rt2.profile().ebusy as u64
            );
            assert!(rt2.fast_pthread_mutex_lock(mtx_addr, &mut t2, &regs2));
            acquired2.store(true, Ordering::Release);
            rt2.fast_pthread_mutex_unlock(mtx_addr, &mut t2);
        });
        std::thread::sleep(Duration::from_millis(5));
        assert!(!acquired.load(Ordering::Acquire));
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);
        handle.join().unwrap();
        assert!(acquired.load(Ordering::Acquire));

        // 4. Destroy invalidates cache and drops old state cleanly.
        cpu.gpr[0] = mtx_addr;
        assert_eq!(
            rt.dispatch_stub_for_thread("pthread_mutex_destroy", &mut cpu, &mem, &img, &mut t1),
            StubResult::Return(0)
        );
        assert!(rt.fast_pthread_mutex_lock(mtx_addr, &mut t1, &regs));
        assert_eq!(
            rt.fast_pthread_mutex_trylock(mtx_addr, &mut t1),
            rt.profile().ebusy as u64
        );
        rt.release_mutexes_owned_by(1);
        assert_eq!(rt.fast_pthread_mutex_trylock(mtx_addr, &mut t1), 0);
        rt.fast_pthread_mutex_unlock(mtx_addr, &mut t1);
    }

    #[test]
    fn fast_libc_flat_arena_single_and_cross_page_ops() {
        let rt = PosixCoreRuntime::new(AbiProfileKind::AndroidBionic, None);
        let mem = GuestMemory::new();
        let mut tctx = ThreadExecContext::new(1);

        // Single-page malloc/calloc/realloc/free + memset/memcpy/memmove/memcmp/strlen/strcmp/strncmp.
        let p = rt.fast_calloc(&mem, &mut tctx, 1, 64);
        assert_ne!(p, 0);
        let mut z = [1u8; 64];
        mem.read_bytes(p, &mut z).unwrap();
        assert!(z.iter().all(|&b| b == 0));

        assert_eq!(rt.fast_memset(&mem, p, b'A', 16), p);
        let p2 = rt.fast_malloc(&mem, &mut tctx, 64);
        assert_ne!(p2, 0);
        assert_eq!(rt.fast_memcpy(&mem, p2, p, 16), p2);
        assert_eq!(rt.fast_memcmp(&mem, p, p2, 16), 0);

        // Overlapping memmove inside single page.
        mem.write_bytes(p, b"0123456789\0").unwrap();
        assert_eq!(rt.fast_memcpy(&mem, p + 2, p, 6), p + 2);
        let mut ov = [0u8; 10];
        mem.read_bytes(p, &mut ov).unwrap();
        assert_eq!(&ov, b"0101234589");

        // Realloc preserves content.
        mem.write_bytes(p, b"hello_wire\0").unwrap();
        let p3 = rt.fast_realloc(&mem, &mut tctx, p, 128);
        assert_ne!(p3, 0);
        assert_eq!(rt.fast_strlen(&mem, p3), 10);

        // Unsigned high-bit byte comparison in fast_strcmp, fast_strncmp, fast_memcmp.
        mem.write_bytes(p2, &[b'a', 0xff, 0]).unwrap();
        mem.write_bytes(p3, &[b'a', 0x01, 0]).unwrap();
        assert_eq!(rt.fast_strcmp(&mem, p2, p3), 1);
        assert_eq!(rt.fast_strcmp(&mem, p3, p2), u64::MAX);
        assert_eq!(rt.fast_strncmp(&mem, p2, p3, 1), 0);
        assert_eq!(rt.fast_strncmp(&mem, p2, p3, 2), 1);
        assert_eq!(rt.fast_memcmp(&mem, p2, p3, 2), 1);
        assert_eq!(rt.fast_memcmp(&mem, p3, p2, 2), u64::MAX);

        // Cross-page boundary tests (spanning 4 KiB page edge inside flat arena).
        let big = rt.fast_malloc(&mem, &mut tctx, 12_288);
        assert_ne!(big, 0);
        let page_edge = (big + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let s_a = page_edge - 5;
        let s_b = page_edge + PAGE_SIZE - 5;
        mem.write_bytes(s_a, b"cross_page_equal\0").unwrap();
        mem.write_bytes(s_b, b"cross_page_equal\0").unwrap();
        assert_eq!(rt.fast_strlen(&mem, s_a), 16);
        assert_eq!(rt.fast_strcmp(&mem, s_a, s_b), 0);
        assert_eq!(rt.fast_memcmp(&mem, s_a, s_b, 17), 0);

        mem.write_bytes(s_b, b"cross_page_equaz\0").unwrap();
        assert_eq!(rt.fast_strcmp(&mem, s_a, s_b), u64::MAX);
        assert_eq!(rt.fast_strncmp(&mem, s_a, s_b, 15), 0);
        assert_eq!(rt.fast_strncmp(&mem, s_a, s_b, 16), u64::MAX);

        assert_eq!(rt.fast_free(&mem, big), 0);
        assert_eq!(rt.fast_free(&mem, p2), 0);
        assert_eq!(rt.fast_free(&mem, p3), 0);
    }
}
