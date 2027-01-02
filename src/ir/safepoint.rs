//! Cooperative Boehm GC Stop-The-World (STW) safepoint coordinator.
//!
//! Pure safe Rust (`std::sync` + `Condvar` + atomics). Uses zero host OS signals
//! (`SIGUSR1`/`SIGUSR2`/`pthread_kill` to host threads), keeping execution 100%
//! compatible with iOS App Store No-JIT sandboxing.
//!
//! Lock hierarchy (strict DAG — zero cycles):
//!   - `SafepointRegistry::inner` is strictly a leaf lock: clone the `Arc<VcpuSafepoint>`
//!     and drop `inner` before touching any lock on `VcpuSafepoint`.
//!   - `VcpuSafepoint::park_mutex`, `VcpuSafepoint::active_wait_cv`, and
//!     `VcpuSafepoint::regs_snapshot` are leaf locks and never acquire any other lock.
//!   - Blocking POSIX wait primitives (`GuestMutex`, `GuestCond`, `GuestRwLock`,
//!     `GuestSem`, `OnceCellState`, `ThreadRecord`) may register their `Arc<Condvar>`
//!     into `active_wait_cv` while holding their own state mutex; `wake_active_waiter()`
//!     clones the `Arc<Condvar>`, drops `active_wait_cv`, and calls `notify_all()` with
//!     zero locks held.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// POSIX signal mask update operation (`SIG_BLOCK`, `SIG_UNBLOCK`, `SIG_SETMASK`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SigMaskOp {
    Block,
    Unblock,
    SetMask,
}

/// Outcome of parking in `sigsuspend`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SigSuspendWake {
    /// Woken by an unmasked pending signal `sig` (already removed from `pending_signals`).
    /// The thread's active mask is currently `temp_mask`; after invoking `sig`'s handler,
    /// the caller MUST restore `prev_mask`.
    Signal {
        sig: i32,
        prev_mask: u64,
        temp_mask: u64,
    },
    /// Woken by an explicit host `request_resume()` call (`prev_mask` already restored).
    Resumed,
    /// Woken by process shutdown (`prev_mask` already restored).
    Shutdown,
}

#[derive(Default)]
struct ParkState {
    parked: bool,
    exited: bool,
    resume_requested: bool,
    /// Cooperative Win32-style suspend nesting depth (`SuspendThread` / `ResumeThread`).
    suspend_count: u32,
    /// Bit `(sig - 1)` is set when signal `sig` (`1..=64`) is pending.
    pending_signals: u64,
    /// Bit `(sig - 1)` is set when signal `sig` (`1..=64`) is blocked.
    signal_mask: u64,
}

#[inline]
pub fn signal_bit(sig: i32) -> Option<u64> {
    if (1..=64).contains(&sig) {
        Some(1u64 << ((sig - 1) as u32))
    } else {
        None
    }
}

#[inline]
fn lowest_deliverable(pending_signals: u64, signal_mask: u64) -> i32 {
    let unmasked = pending_signals & !signal_mask;
    if unmasked == 0 {
        0
    } else {
        unmasked.trailing_zeros() as i32 + 1
    }
}

/// Fast-path `deliverable_signal` value polled by both `IrInterpreter` and the AArch64 JIT:
/// - `> 0`: lowest unmasked POSIX signal number (`1..=64`).
/// - `-1`: cooperative Win32-style suspension (`suspend_count > 0`) with no POSIX signal pending.
/// - `0`: no safepoint interruption pending.
#[inline]
fn effective_deliverable(st: &ParkState) -> i32 {
    let sig = lowest_deliverable(st.pending_signals, st.signal_mask);
    if sig != 0 {
        sig
    } else if st.suspend_count > 0 {
        -1
    } else {
        0
    }
}

/// Per-vCPU safepoint and cooperative POSIX/Win32 suspend/signal-delivery state.
pub struct VcpuSafepoint {
    tid: u64,
    /// Fast-path cached lowest unmasked pending signal (`> 0`), cooperative suspend
    /// sentinel (`-1`), or `0` when active. Polled directly by both `IrInterpreter`
    /// and the AArch64 JIT without acquiring any lock.
    deliverable_signal: AtomicI32,
    suspend_count: AtomicU32,
    in_safepoint: AtomicBool,
    exited: AtomicBool,
    regs_snapshot: Mutex<[u64; 32]>,
    stack_ptr_snapshot: AtomicU64,
    /// Leaf lock holding the `Condvar` of any blocking POSIX/Win32 primitive this vCPU is
    /// currently parked on so `request_signal` / `request_suspend` wakes blocked waiters immediately.
    active_wait_cv: Mutex<Option<Arc<Condvar>>>,
    park_mutex: Mutex<ParkState>,
    park_cv: Condvar,
}

impl VcpuSafepoint {
    pub fn new(tid: u64) -> Self {
        Self::with_signal_mask(tid, 0)
    }

    pub fn with_signal_mask(tid: u64, initial_mask: u64) -> Self {
        Self {
            tid,
            deliverable_signal: AtomicI32::new(0),
            suspend_count: AtomicU32::new(0),
            in_safepoint: AtomicBool::new(false),
            exited: AtomicBool::new(false),
            regs_snapshot: Mutex::new([0u64; 32]),
            stack_ptr_snapshot: AtomicU64::new(0),
            active_wait_cv: Mutex::new(None),
            park_mutex: Mutex::new(ParkState {
                signal_mask: initial_mask,
                ..ParkState::default()
            }),
            park_cv: Condvar::new(),
        }
    }

    #[inline]
    pub fn tid(&self) -> u64 {
        self.tid
    }

    /// Fast relaxed load for the `IrInterpreter` block-entry poll and blocking wait checks.
    #[inline]
    pub fn pending_signal_relaxed(&self) -> i32 {
        self.deliverable_signal.load(Ordering::Relaxed)
    }

    /// Raw pointer to the deliverable-signal atomic for direct inline polling by the AArch64 JIT.
    #[inline]
    pub fn pending_ptr(&self) -> *const AtomicI32 {
        &self.deliverable_signal as *const AtomicI32
    }

    #[inline]
    pub fn pending_signal(&self) -> i32 {
        self.deliverable_signal.load(Ordering::Acquire)
    }

    /// Atomically claim and clear the lowest unmasked pending signal, updating the
    /// fast-path `deliverable_signal` cache.
    pub fn take_pending_signal(&self) -> i32 {
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let sig = lowest_deliverable(st.pending_signals, st.signal_mask);
        if sig != 0 {
            if let Some(bit) = signal_bit(sig) {
                st.pending_signals &= !bit;
            }
        }
        let next = effective_deliverable(&st);
        self.deliverable_signal.store(next, Ordering::Release);
        sig
    }

    /// Current POSIX signal mask (`bit (sig - 1) == 1` means blocked).
    pub fn signal_mask(&self) -> u64 {
        self.park_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .signal_mask
    }

    /// Replace the thread's signal mask and return the previous mask.
    /// If unblocking reveals a pending signal, wakes `park_cv` and any active waiter.
    pub fn set_signal_mask(&self, new_mask: u64) -> u64 {
        self.update_signal_mask(SigMaskOp::SetMask, Some(new_mask))
    }

    /// POSIX `pthread_sigmask` / `sigprocmask` update, returning the previous mask.
    pub fn update_signal_mask(&self, op: SigMaskOp, set: Option<u64>) -> u64 {
        let (prev, newly_deliverable) = {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            let prev = st.signal_mask;
            if let Some(bits) = set {
                match op {
                    SigMaskOp::Block => st.signal_mask |= bits,
                    SigMaskOp::Unblock => st.signal_mask &= !bits,
                    SigMaskOp::SetMask => st.signal_mask = bits,
                }
            }
            let deliv = effective_deliverable(&st);
            self.deliverable_signal.store(deliv, Ordering::Release);
            if deliv != 0 {
                self.park_cv.notify_all();
            }
            (prev, deliv != 0)
        };
        if newly_deliverable {
            self.wake_active_waiter();
        }
        prev
    }

    #[inline]
    pub fn is_in_safepoint(&self) -> bool {
        self.in_safepoint.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    #[inline]
    pub fn suspend_count(&self) -> u32 {
        self.suspend_count.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_suspended(&self) -> bool {
        self.suspend_count.load(Ordering::Acquire) > 0
    }

    /// Increment the cooperative Win32-style suspend count and wake the vCPU out of
    /// active execution (via `deliverable_signal = -1`) or blocking waits.
    /// Returns `Some(previous_count)` or `None` if the vCPU has already exited.
    pub fn request_suspend(&self) -> Option<u32> {
        let prev = {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if st.exited {
                return None;
            }
            let prev = st.suspend_count;
            st.suspend_count = prev.saturating_add(1);
            self.suspend_count.store(st.suspend_count, Ordering::Release);
            self.deliverable_signal
                .store(effective_deliverable(&st), Ordering::Release);
            self.park_cv.notify_all();
            prev
        };
        self.wake_active_waiter();
        Some(prev)
    }

    /// Decrement the cooperative Win32-style suspend count, waking `park_while_suspended`
    /// once the count reaches zero. Returns `Some(previous_count)` or `None` if exited.
    pub fn release_suspend(&self) -> Option<u32> {
        let (prev, wake) = {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if st.exited {
                return None;
            }
            let prev = st.suspend_count;
            st.suspend_count = prev.saturating_sub(1);
            self.suspend_count.store(st.suspend_count, Ordering::Release);
            self.deliverable_signal
                .store(effective_deliverable(&st), Ordering::Release);
            self.park_cv.notify_all();
            (prev, prev > 0 && st.suspend_count == 0)
        };
        if wake {
            self.wake_active_waiter();
        }
        Some(prev)
    }

    /// Synchronize the cooperative suspend count directly (e.g. from Win32 `SuspendThread` /
    /// `ResumeThread` / `CREATE_SUSPENDED`). Returns `false` if the vCPU has already exited.
    pub fn set_suspend_count(&self, count: u32) -> bool {
        let should_wake = {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if st.exited {
                return false;
            }
            let prev = st.suspend_count;
            st.suspend_count = count;
            self.suspend_count.store(count, Ordering::Release);
            self.deliverable_signal
                .store(effective_deliverable(&st), Ordering::Release);
            self.park_cv.notify_all();
            (prev == 0 && count > 0) || (prev > 0 && count == 0)
        };
        if should_wake {
            self.wake_active_waiter();
        }
        true
    }

    /// Park this vCPU in a cooperative safepoint while `suspend_count > 0`, returning `true`
    /// if resumed normally or `false` if woken by process `shutdown`.
    pub fn park_while_suspended(&self, regs: &[u64; 32], shutdown: &AtomicBool) -> bool {
        self.snapshot_regs(regs);
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if st.suspend_count == 0 || shutdown.load(Ordering::Acquire) {
            return !shutdown.load(Ordering::Acquire);
        }
        let was_in = st.parked;
        self.in_safepoint.store(true, Ordering::Release);
        st.parked = true;
        self.park_cv.notify_all();

        while st.suspend_count > 0 && !shutdown.load(Ordering::Acquire) {
            st = self.park_cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }

        if !was_in {
            self.in_safepoint.store(false, Ordering::Release);
            st.parked = false;
            self.park_cv.notify_all();
        }
        !shutdown.load(Ordering::Acquire)
    }

    /// Unconditionally transition this vCPU into the exited state (used by Win64 thread
    /// termination where POSIX signal ack retries do not apply).
    pub fn mark_exited_force(&self, regs: &[u64; 32]) {
        self.snapshot_regs(regs);
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        st.exited = true;
        st.parked = true;
        st.suspend_count = 0;
        self.suspend_count.store(0, Ordering::Release);
        self.exited.store(true, Ordering::Release);
        self.in_safepoint.store(true, Ordering::Release);
        self.deliverable_signal.store(0, Ordering::Release);
        self.park_cv.notify_all();
    }

    pub fn is_resume_requested(&self) -> bool {
        self.park_mutex
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resume_requested
    }

    pub fn clear_resume_requested(&self) {
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        st.resume_requested = false;
    }

    /// Snapshot guest GPRs (`x0..x30`, `sp`) for conservative GC stack/register scanning.
    pub fn snapshot_regs(&self, regs: &[u64; 32]) {
        {
            let mut guard = self.regs_snapshot.lock().unwrap_or_else(|e| e.into_inner());
            *guard = *regs;
        }
        self.stack_ptr_snapshot.store(regs[31], Ordering::Release);
    }

    pub fn load_regs_snapshot(&self) -> [u64; 32] {
        *self.regs_snapshot.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    pub fn stack_ptr_snapshot(&self) -> u64 {
        self.stack_ptr_snapshot.load(Ordering::Acquire)
    }

    /// Wake any blocking POSIX sync primitive currently registered by this vCPU.
    pub fn wake_active_waiter(&self) {
        let cv = self
            .active_wait_cv
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(cv) = cv {
            cv.notify_all();
        }
    }

    fn set_active_wait_cv(&self, cv: Option<Arc<Condvar>>) -> Option<Arc<Condvar>> {
        let mut slot = self
            .active_wait_cv
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut *slot, cv)
    }

    /// Mark this vCPU as having entered a safepoint (blocking wait, `sigsuspend`, or host callback).
    pub fn enter_safepoint(&self, regs: &[u64; 32]) {
        self.snapshot_regs(regs);
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.in_safepoint.store(true, Ordering::Release);
        st.parked = true;
        self.park_cv.notify_all();
    }

    /// Mark this vCPU as having left a safepoint and resumed active execution.
    pub fn exit_safepoint(&self) {
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.in_safepoint.store(false, Ordering::Release);
        st.parked = false;
        self.park_cv.notify_all();
    }

    /// Atomically transition this vCPU into the exited state if no unmasked signal is
    /// currently pending.
    ///
    /// Returns `false` if a signal arrived just before thread exit (meaning `pthread_kill`
    /// returned `0` to the caller, e.g., Boehm GC's `GC_stop_world` now expects an ack);
    /// the caller must deliver that pending signal and call `mark_exited` again.
    pub fn mark_exited(&self, regs: &[u64; 32]) -> bool {
        self.snapshot_regs(regs);
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if lowest_deliverable(st.pending_signals, st.signal_mask) != 0 {
            return false;
        }
        st.exited = true;
        st.parked = true;
        st.suspend_count = 0;
        self.suspend_count.store(0, Ordering::Release);
        self.exited.store(true, Ordering::Release);
        self.in_safepoint.store(true, Ordering::Release);
        self.deliverable_signal.store(0, Ordering::Release);
        self.park_cv.notify_all();
        true
    }

    /// Deliver a cooperative guest signal (e.g. from `pthread_kill`), waking `sigsuspend`,
    /// `nanosleep`, or any blocking POSIX wait primitive.
    ///
    /// Returns `false` if this vCPU has already transitioned to exited (so `pthread_kill`
    /// returns `ESRCH`).
    pub fn request_signal(&self, sig: i32) -> bool {
        let should_wake_waiter = {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if st.exited {
                return false;
            }
            st.resume_requested = false;
            if let Some(bit) = signal_bit(sig) {
                st.pending_signals |= bit;
            }
            let deliv = effective_deliverable(&st);
            self.deliverable_signal.store(deliv, Ordering::Release);
            self.park_cv.notify_all();
            deliv != 0
        };
        if should_wake_waiter {
            self.wake_active_waiter();
        }
        true
    }

    /// Explicitly resume a suspended vCPU (clears pending signals and suspend count, waking waiters).
    pub fn request_resume(&self) {
        {
            let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            st.pending_signals = 0;
            st.suspend_count = 0;
            st.resume_requested = true;
            self.suspend_count.store(0, Ordering::Release);
            self.deliverable_signal.store(0, Ordering::Release);
            self.park_cv.notify_all();
        }
        self.wake_active_waiter();
    }

    /// Wake any thread blocked inside `sigsuspend`, `nanosleep`, or a blocking wait
    /// (e.g. during process shutdown).
    pub fn notify_waiters(&self) {
        {
            let _st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
            self.park_cv.notify_all();
        }
        self.wake_active_waiter();
    }

    /// Wait until this vCPU reports `in_safepoint == true` or `timeout` elapses.
    pub fn wait_for_safepoint(&self, timeout: Duration) -> bool {
        if self.in_safepoint.load(Ordering::Acquire) {
            return true;
        }
        let deadline = Instant::now() + timeout;
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        while !st.parked && !self.in_safepoint.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let wait_dur = deadline.saturating_duration_since(now);
            let (next_guard, res) = self
                .park_cv
                .wait_timeout(st, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            st = next_guard;
            if res.timed_out() && !st.parked && !self.in_safepoint.load(Ordering::Acquire) {
                return false;
            }
        }
        true
    }

    /// POSIX `sigsuspend(temp_mask)` with exact temporary signal-mask semantics.
    ///
    /// Atomically replaces the thread's signal mask with `temp_mask`, advertises
    /// `in_safepoint = true`, and blocks until an unmasked signal arrives, `request_resume()`
    /// is called, or `shutdown` is set.
    ///
    /// When woken by a signal, returns `SigSuspendWake::Signal { sig, prev_mask, temp_mask }`
    /// with `sig` already dequeued and `temp_mask` still active so the caller can invoke
    /// `sig`'s handler and then restore `prev_mask` via `set_signal_mask(prev_mask)`.
    pub fn park_in_sigsuspend_masked(
        &self,
        temp_mask: u64,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> SigSuspendWake {
        self.snapshot_regs(regs);
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let prev_mask = st.signal_mask;
        st.signal_mask = temp_mask;
        let mut wake_sig = lowest_deliverable(st.pending_signals, temp_mask);
        self.deliverable_signal.store(wake_sig, Ordering::Release);

        let was_in = st.parked;
        if wake_sig == 0 && !st.resume_requested && !shutdown.load(Ordering::Acquire) {
            self.in_safepoint.store(true, Ordering::Release);
            st.parked = true;
            self.park_cv.notify_all();

            loop {
                wake_sig = lowest_deliverable(st.pending_signals, temp_mask);
                if wake_sig != 0 || st.resume_requested || shutdown.load(Ordering::Acquire) {
                    break;
                }
                st = self.park_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }

            if !was_in {
                self.in_safepoint.store(false, Ordering::Release);
                st.parked = false;
                self.park_cv.notify_all();
            }
        }

        if shutdown.load(Ordering::Acquire) {
            st.signal_mask = prev_mask;
            let deliv = lowest_deliverable(st.pending_signals, st.signal_mask);
            self.deliverable_signal.store(deliv, Ordering::Release);
            return SigSuspendWake::Shutdown;
        }

        if wake_sig != 0 {
            if let Some(bit) = signal_bit(wake_sig) {
                st.pending_signals &= !bit;
            }
            let deliv = lowest_deliverable(st.pending_signals, st.signal_mask);
            self.deliverable_signal.store(deliv, Ordering::Release);
            return SigSuspendWake::Signal {
                sig: wake_sig,
                prev_mask,
                temp_mask,
            };
        }

        st.resume_requested = false;
        st.signal_mask = prev_mask;
        let deliv = lowest_deliverable(st.pending_signals, st.signal_mask);
        self.deliverable_signal.store(deliv, Ordering::Release);
        SigSuspendWake::Resumed
    }

    /// Simplified `sigsuspend(0)` wrapper returning `-1` (`EINTR` semantics) and restoring
    /// the prior signal mask.
    pub fn park_in_sigsuspend(&self, regs: &[u64; 32], shutdown: &AtomicBool) -> i32 {
        if let SigSuspendWake::Signal { prev_mask, .. } =
            self.park_in_sigsuspend_masked(0, regs, shutdown)
        {
            self.set_signal_mask(prev_mask);
        }
        -1
    }

    /// Interruptible sleep (`nanosleep`/`usleep`) while advertising `in_safepoint = true`.
    ///
    /// Returns `None` if the full duration elapsed, or `Some(remaining)` if interrupted
    /// early by an unmasked pending signal or `shutdown`.
    pub fn sleep_interruptible(
        &self,
        dur: Duration,
        regs: &[u64; 32],
        shutdown: &AtomicBool,
    ) -> Option<Duration> {
        if dur.is_zero() {
            return None;
        }
        self.snapshot_regs(regs);
        let deadline = Instant::now() + dur;
        let mut st = self.park_mutex.lock().unwrap_or_else(|e| e.into_inner());
        if lowest_deliverable(st.pending_signals, st.signal_mask) != 0
            || shutdown.load(Ordering::Acquire)
        {
            return Some(dur);
        }

        let was_in = st.parked;
        self.in_safepoint.store(true, Ordering::Release);
        st.parked = true;
        self.park_cv.notify_all();

        let interrupted_rem = loop {
            if lowest_deliverable(st.pending_signals, st.signal_mask) != 0
                || shutdown.load(Ordering::Acquire)
            {
                break Some(deadline.saturating_duration_since(Instant::now()));
            }
            let now = Instant::now();
            if now >= deadline {
                break None;
            }
            let wait_dur = deadline.saturating_duration_since(now);
            let (next_guard, res) = self
                .park_cv
                .wait_timeout(st, wait_dur)
                .unwrap_or_else(|e| e.into_inner());
            st = next_guard;
            if lowest_deliverable(st.pending_signals, st.signal_mask) != 0
                || shutdown.load(Ordering::Acquire)
            {
                break Some(deadline.saturating_duration_since(Instant::now()));
            }
            if res.timed_out() && Instant::now() >= deadline {
                break None;
            }
        };

        if !was_in {
            self.in_safepoint.store(false, Ordering::Release);
            st.parked = false;
            self.park_cv.notify_all();
        }
        interrupted_rem
    }
}

/// Process-wide registry of live vCPU safepoint handles.
pub struct SafepointRegistry {
    inner: Mutex<HashMap<u64, Arc<VcpuSafepoint>>>,
}

impl Default for SafepointRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl SafepointRegistry {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
        }
    }

    pub fn register(&self, sp: Arc<VcpuSafepoint>) {
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(sp.tid(), sp);
    }

    pub fn unregister(&self, tid: u64) -> Option<Arc<VcpuSafepoint>> {
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        map.remove(&tid)
    }

    pub fn get(&self, tid: u64) -> Option<Arc<VcpuSafepoint>> {
        let map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        map.get(&tid).cloned()
    }

    pub fn is_live(&self, tid: u64) -> bool {
        let Some(sp) = self.get(tid) else {
            return false;
        };
        !sp.is_exited()
    }

    pub fn request_signal(&self, tid: u64, sig: i32) -> bool {
        let Some(sp) = self.get(tid) else {
            return false;
        };
        sp.request_signal(sig)
    }

    pub fn wait_for_safepoint(&self, tid: u64, timeout: Duration) -> bool {
        let Some(sp) = self.get(tid) else {
            return true;
        };
        sp.wait_for_safepoint(timeout)
    }

    pub fn resume_thread(&self, tid: u64) -> bool {
        let Some(sp) = self.get(tid) else {
            return false;
        };
        sp.request_resume();
        true
    }

    /// Cooperatively suspend `tid` (Win32 `SuspendThread` / STW pause) and wait until it
    /// enters a safepoint or `timeout` elapses. Returns `false` if `tid` is unknown/exited
    /// or did not reach a safepoint within `timeout`.
    pub fn suspend_thread(&self, tid: u64, timeout: Duration) -> bool {
        let Some(sp) = self.get(tid) else {
            return false;
        };
        if sp.request_suspend().is_none() {
            return false;
        }
        sp.wait_for_safepoint(timeout)
    }

    /// Decrement `tid`'s cooperative suspend count (Win32 `ResumeThread`).
    pub fn resume_suspended_thread(&self, tid: u64) -> Option<u32> {
        let sp = self.get(tid)?;
        sp.release_suspend()
    }

    /// Set `tid`'s exact cooperative suspend count.
    pub fn set_suspend_count(&self, tid: u64, count: u32) -> bool {
        let Some(sp) = self.get(tid) else {
            return false;
        };
        sp.set_suspend_count(count)
    }

    pub fn mark_entered_safepoint(&self, tid: u64, regs: &[u64; 32]) {
        if let Some(sp) = self.get(tid) {
            sp.enter_safepoint(regs);
        }
    }

    pub fn mark_exited_safepoint(&self, tid: u64) {
        if let Some(sp) = self.get(tid) {
            sp.exit_safepoint();
        }
    }

    pub fn active_tids(&self) -> Vec<u64> {
        let map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        map.keys().copied().collect()
    }

    /// Return all registered non-exited guest TIDs (sorted for deterministic `/proc/self/task` scans).
    pub fn live_tids(&self) -> Vec<u64> {
        let mut tids: Vec<u64> = {
            let map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            map.values()
                .filter(|sp| !sp.is_exited())
                .map(|sp| sp.tid())
                .collect()
        };
        tids.sort_unstable();
        tids
    }

    pub fn notify_all(&self) {
        let all: Vec<Arc<VcpuSafepoint>> = {
            let map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        for sp in all {
            sp.notify_waiters();
        }
    }
}

/// Re-entrant RAII guard marking a vCPU as inside a safepoint while executing
/// a blocking POSIX wait/join/mutex/cond/sem or host callback.
pub struct SafepointGuard<'a> {
    sp: Option<&'a VcpuSafepoint>,
    was_in_safepoint: bool,
}

impl<'a> SafepointGuard<'a> {
    pub fn enter(sp: Option<&'a VcpuSafepoint>, regs: &[u64; 32]) -> Self {
        match sp {
            Some(s) => {
                let was_in = s.is_in_safepoint();
                if !was_in {
                    s.enter_safepoint(regs);
                } else {
                    s.snapshot_regs(regs);
                }
                Self {
                    sp: Some(s),
                    was_in_safepoint: was_in,
                }
            }
            None => Self {
                sp: None,
                was_in_safepoint: false,
            },
        }
    }
}

impl Drop for SafepointGuard<'_> {
    fn drop(&mut self) {
        if !self.was_in_safepoint {
            if let Some(s) = self.sp {
                s.exit_safepoint();
            }
        }
    }
}

/// RAII guard registering a blocking primitive's `Arc<Condvar>` with `VcpuSafepoint`
/// so `request_signal` wakes blocked waits immediately without waiting for poll timeout.
pub struct WaitCvGuard<'a> {
    sp: Option<&'a VcpuSafepoint>,
    prev: Option<Arc<Condvar>>,
}

impl<'a> WaitCvGuard<'a> {
    pub fn enter(sp: Option<&'a VcpuSafepoint>, cv: &Arc<Condvar>) -> Self {
        match sp {
            Some(s) => {
                let prev = s.set_active_wait_cv(Some(Arc::clone(cv)));
                Self { sp: Some(s), prev }
            }
            None => Self {
                sp: None,
                prev: None,
            },
        }
    }
}

impl Drop for WaitCvGuard<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.sp {
            s.set_active_wait_cv(self.prev.take());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_and_registry_round_trip() {
        let reg = SafepointRegistry::new();
        let sp = Arc::new(VcpuSafepoint::new(7));
        reg.register(Arc::clone(&sp));
        assert_eq!(reg.active_tids(), vec![7]);
        assert!(!sp.is_in_safepoint());

        let mut regs = [0u64; 32];
        regs[0] = 0x1234;
        regs[31] = 0x8_0010_0000;
        {
            let _g1 = SafepointGuard::enter(Some(&sp), &regs);
            assert!(sp.is_in_safepoint());
            assert_eq!(sp.stack_ptr_snapshot(), 0x8_0010_0000);
            assert_eq!(sp.load_regs_snapshot()[0], 0x1234);
            {
                let _g2 = SafepointGuard::enter(Some(&sp), &regs);
                assert!(sp.is_in_safepoint());
            }
            // Nested guard must preserve safepoint state.
            assert!(sp.is_in_safepoint());
        }
        assert!(!sp.is_in_safepoint());
        assert!(reg.unregister(7).is_some());
        assert!(reg.active_tids().is_empty());
    }

    #[test]
    fn sigsuspend_and_resume_handshake() {
        let reg = Arc::new(SafepointRegistry::new());
        let sp = Arc::new(VcpuSafepoint::new(2));
        let shutdown = Arc::new(AtomicBool::new(false));
        reg.register(Arc::clone(&sp));

        let sp_t = Arc::clone(&sp);
        let sd_t = Arc::clone(&shutdown);
        let h = std::thread::spawn(move || {
            let mut regs = [0u64; 32];
            regs[19] = 0xDEAD_BEEF;
            regs[31] = 0x9_0000;
            sp_t.park_in_sigsuspend(&regs, &sd_t)
        });

        assert!(reg.wait_for_safepoint(2, Duration::from_secs(2)));
        assert_eq!(sp.load_regs_snapshot()[19], 0xDEAD_BEEF);
        assert!(reg.request_signal(2, 30));
        assert_eq!(h.join().unwrap(), -1);
        assert!(!sp.is_in_safepoint());
    }

    #[test]
    fn signal_mask_blocks_and_unblocks_delivery_and_sigsuspend_filters() {
        let sp = Arc::new(VcpuSafepoint::new(3));
        let shutdown = Arc::new(AtomicBool::new(false));
        let sig_suspend = 30;
        let sig_restart = 24;

        // Block SIG_SUSPEND via pthread_sigmask equivalent.
        let prev = sp.update_signal_mask(SigMaskOp::Block, signal_bit(sig_suspend));
        assert_eq!(prev, 0);
        assert!(sp.request_signal(sig_suspend));
        assert_eq!(sp.pending_signal(), 0, "masked signal must not be deliverable");

        // Unblock SIG_SUSPEND: becomes deliverable immediately.
        sp.update_signal_mask(SigMaskOp::Unblock, signal_bit(sig_suspend));
        assert_eq!(sp.pending_signal(), sig_suspend);
        assert_eq!(sp.take_pending_signal(), sig_suspend);
        assert_eq!(sp.pending_signal(), 0);

        // In sigsuspend with all signals blocked EXCEPT SIG_THR_RESTART:
        // a duplicate SIG_SUSPEND must NOT wake sigsuspend, while SIG_THR_RESTART must.
        let suspend_handler_mask = !signal_bit(sig_restart).unwrap();
        let sp_t = Arc::clone(&sp);
        let sd_t = Arc::clone(&shutdown);
        let h = std::thread::spawn(move || {
            let regs = [0u64; 32];
            sp_t.park_in_sigsuspend_masked(suspend_handler_mask, &regs, &sd_t)
        });

        assert!(sp.wait_for_safepoint(Duration::from_secs(2)));
        assert!(sp.request_signal(sig_suspend));
        std::thread::sleep(Duration::from_millis(15));
        assert!(sp.is_in_safepoint(), "blocked SIG_SUSPEND must not wake sigsuspend");

        assert!(sp.request_signal(sig_restart));
        let wake = h.join().unwrap();
        assert_eq!(
            wake,
            SigSuspendWake::Signal {
                sig: sig_restart,
                prev_mask: 0,
                temp_mask: suspend_handler_mask,
            }
        );
        // Restoring prev_mask (0) exposes the queued SIG_SUSPEND.
        sp.set_signal_mask(0);
        assert_eq!(sp.take_pending_signal(), sig_suspend);
    }

    #[test]
    fn sleep_interruptible_wakes_immediately_on_signal() {
        let sp = Arc::new(VcpuSafepoint::new(4));
        let shutdown = Arc::new(AtomicBool::new(false));
        let sp_t = Arc::clone(&sp);
        let sd_t = Arc::clone(&shutdown);
        let start = Instant::now();
        let h = std::thread::spawn(move || {
            let regs = [0u64; 32];
            sp_t.sleep_interruptible(Duration::from_secs(5), &regs, &sd_t)
        });
        assert!(sp.wait_for_safepoint(Duration::from_secs(2)));
        assert!(sp.request_signal(30));
        let rem = h.join().unwrap();
        assert!(rem.is_some(), "sleep must return remaining duration on signal");
        assert!(
            start.elapsed() < Duration::from_secs(1),
            "sleep must wake promptly instead of waiting 5s"
        );
    }

    #[test]
    fn mark_exited_closes_signal_race_window() {
        let sp = VcpuSafepoint::new(5);
        let regs = [0u64; 32];
        assert!(sp.request_signal(30));
        assert!(
            !sp.mark_exited(&regs),
            "cannot mark exited while deliverable signal is pending"
        );
        assert_eq!(sp.take_pending_signal(), 30);
        assert!(sp.mark_exited(&regs));
        assert!(
            !sp.request_signal(30),
            "signals after mark_exited must return false (ESRCH)"
        );
    }

    #[test]
    fn cooperative_suspend_resume_nesting_and_shutdown() {
        let reg = Arc::new(SafepointRegistry::new());
        let sp = Arc::new(VcpuSafepoint::new(9));
        let shutdown = Arc::new(AtomicBool::new(false));
        reg.register(Arc::clone(&sp));

        let sp_w = Arc::clone(&sp);
        let sd_w = Arc::clone(&shutdown);
        let counter = Arc::new(AtomicU64::new(0));
        let ctr_w = Arc::clone(&counter);
        let h = std::thread::spawn(move || {
            let mut regs = [0u64; 32];
            regs[13] = 0x1337_C0DE;
            regs[31] = 0x7FE0_0000_1000;
            while !sd_w.load(Ordering::Acquire) {
                if sp_w.pending_signal_relaxed() != 0 && sp_w.is_suspended() {
                    if !sp_w.park_while_suspended(&regs, &sd_w) {
                        break;
                    }
                }
                ctr_w.fetch_add(1, Ordering::Relaxed);
                std::thread::yield_now();
            }
        });

        while counter.load(Ordering::Relaxed) < 10 {
            std::thread::yield_now();
        }
        // Nested suspend (count 0 -> 1 -> 2): worker must stop and remain stopped until count == 0.
        assert!(reg.suspend_thread(9, Duration::from_secs(2)));
        assert_eq!(sp.suspend_count(), 1);
        assert_eq!(sp.load_regs_snapshot()[13], 0x1337_C0DE);
        assert_eq!(sp.stack_ptr_snapshot(), 0x7FE0_0000_1000);
        let frozen = counter.load(Ordering::Relaxed);
        assert_eq!(sp.request_suspend(), Some(1));
        assert_eq!(sp.suspend_count(), 2);

        // First release drops 2 -> 1: worker MUST remain suspended.
        assert_eq!(reg.resume_suspended_thread(9), Some(2));
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(counter.load(Ordering::Relaxed), frozen);
        assert!(sp.is_in_safepoint());

        // Second release drops 1 -> 0: worker resumes making progress.
        assert_eq!(reg.resume_suspended_thread(9), Some(1));
        let deadline = Instant::now() + Duration::from_secs(2);
        while counter.load(Ordering::Relaxed) == frozen && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(counter.load(Ordering::Relaxed) > frozen);

        // Suspend again, then shut down while suspended: must wake immediately without hanging.
        assert!(reg.suspend_thread(9, Duration::from_secs(2)));
        shutdown.store(true, Ordering::Release);
        reg.notify_all();
        h.join().unwrap();
    }
}
