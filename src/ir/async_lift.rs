//! Background speculative IR block lifter for `WireIR`.
//!
//! Pure safe Rust with zero `unsafe`, zero `RWX`, zero `MAP_JIT`, and zero
//! `PROT_EXEC` — fully compatible with iOS App Store No-JIT requirements.
//!
//! The guest thread submits cold/branch-target seed PCs via non-blocking
//! [`AsyncLifter::submit`]. A single bounded worker thread performs bounded BFS
//! over reachable static control-flow targets, lifts each block with the
//! caller-provided [`BlockLifter`], and publishes completed `Arc<IrBlock>`
//! entries into [`SharedBlockCache`] (guarding against concurrent cache
//! invalidation via cache epoch checks).

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use super::FxBuildHasher;
use crate::ir::interp::{BlockLifter, SharedBlockCache};
use crate::ir::memory::GuestMemory;
use crate::ir::ops::BlockTerm;

/// Default maximum number of distinct PCs retained in the submission dedup set
/// before clearing (prevents unbounded memory growth across long sessions).
const MIN_SEEN_CAP: usize = 4096;
const MAX_SEEN_CAP: usize = 262_144;

struct SeenSet {
    epoch: u64,
    cap: usize,
    pcs: HashSet<u64, FxBuildHasher>,
}

impl SeenSet {
    fn new(epoch: u64, cap: usize) -> Self {
        Self {
            epoch,
            cap,
            pcs: HashSet::with_capacity_and_hasher(cap.min(1024), FxBuildHasher),
        }
    }

    /// Returns `true` if `pc` was newly inserted, `false` if already seen in this epoch.
    fn insert(&mut self, epoch: u64, pc: u64) -> bool {
        if epoch != self.epoch || self.pcs.len() >= self.cap {
            self.pcs.clear();
            self.epoch = epoch;
        }
        self.pcs.insert(pc)
    }
}

/// Extract static successor PCs from a block terminator for speculative BFS.
#[inline]
fn push_static_targets(term: &BlockTerm, out: &mut [u64; 2]) -> usize {
    match *term {
        BlockTerm::Fallthrough(next) => {
            out[0] = next;
            1
        }
        BlockTerm::Jump(target) => {
            out[0] = target;
            1
        }
        BlockTerm::BranchCond {
            target,
            fallthrough,
            ..
        }
        | BlockTerm::BranchZero {
            target,
            fallthrough,
            ..
        }
        | BlockTerm::BranchBit {
            target,
            fallthrough,
            ..
        }
        | BlockTerm::CmpBranch {
            target,
            fallthrough,
            ..
        }
        | BlockTerm::TstBranch {
            target,
            fallthrough,
            ..
        }
        | BlockTerm::LoadBranchZero {
            target,
            fallthrough,
            ..
        } => {
            out[0] = target;
            out[1] = fallthrough;
            2
        }
        BlockTerm::CallDirect { target, ret_pc, .. } => {
            out[0] = target;
            out[1] = ret_pc;
            2
        }
        BlockTerm::IndirectJump(_)
        | BlockTerm::CallIndirect { .. }
        | BlockTerm::Return(_)
        | BlockTerm::HostStub(_)
        | BlockTerm::Trap(_) => 0,
    }
}

/// Bounded background speculative block lifter publishing into a [`SharedBlockCache`].
pub struct AsyncLifter {
    cache: Arc<SharedBlockCache>,
    mem: Arc<GuestMemory>,
    tx: Option<SyncSender<u64>>,
    seen: Mutex<SeenSet>,
    stop: Arc<AtomicBool>,
    pending: Arc<AtomicUsize>,
    lifted_blocks: Arc<AtomicU64>,
    dropped_seeds: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
}

impl AsyncLifter {
    /// Spawn a background lifting worker thread.
    ///
    /// - `queue_cap`: bounded channel capacity for queued seed PCs (clamped to `>= 1`).
    /// - `max_blocks_per_seed`: maximum blocks lifted per submitted seed PC during BFS.
    pub fn spawn<L, F>(
        mem: Arc<GuestMemory>,
        cache: Arc<SharedBlockCache>,
        make_lifter: F,
        queue_cap: usize,
        max_blocks_per_seed: usize,
    ) -> Self
    where
        L: BlockLifter + 'static,
        F: FnOnce() -> L + Send + 'static,
    {
        let cap = queue_cap.max(1);
        let seen_cap = cap.saturating_mul(16).clamp(MIN_SEEN_CAP, MAX_SEEN_CAP);
        let (tx, rx) = mpsc::sync_channel::<u64>(cap);
        let stop = Arc::new(AtomicBool::new(false));
        let pending = Arc::new(AtomicUsize::new(0));
        let lifted_blocks = Arc::new(AtomicU64::new(0));
        let dropped_seeds = Arc::new(AtomicU64::new(0));

        let w_mem = Arc::clone(&mem);
        let w_cache = Arc::clone(&cache);
        let w_stop = Arc::clone(&stop);
        let w_pending = Arc::clone(&pending);
        let w_lifted = Arc::clone(&lifted_blocks);

        let worker = thread::Builder::new()
            .name("wire-async-lift".to_string())
            .spawn(move || {
                let mut lifter = make_lifter();
                let mut bfs_queue: VecDeque<u64> = VecDeque::with_capacity(max_blocks_per_seed.min(256));
                let mut visited: HashSet<u64, FxBuildHasher> =
                    HashSet::with_capacity_and_hasher(max_blocks_per_seed.min(256), FxBuildHasher);
                let max_visited = max_blocks_per_seed.saturating_mul(4).max(max_blocks_per_seed);
                let mut targets = [0u64; 2];

                while let Ok(seed_pc) = rx.recv() {
                    w_pending.fetch_sub(1, Ordering::Relaxed);
                    if w_stop.load(Ordering::Acquire) {
                        break;
                    }
                    if max_blocks_per_seed == 0 {
                        continue;
                    }

                    bfs_queue.clear();
                    visited.clear();
                    if visited.insert(seed_pc) {
                        bfs_queue.push_back(seed_pc);
                    }
                    let mut lifted_for_seed = 0usize;

                    while let Some(cur_pc) = bfs_queue.pop_front() {
                        if w_stop.load(Ordering::Acquire) || lifted_for_seed >= max_blocks_per_seed {
                            break;
                        }
                        if cur_pc == 0 || (cur_pc & 3) != 0 {
                            continue;
                        }
                        if !w_mem.page_perm(cur_pc).is_some_and(|p| p.can_exec()) {
                            continue;
                        }

                        // If already cached, walk its static successors without re-lifting.
                        let term = if let Some(existing) = w_cache.get(cur_pc) {
                            existing.term
                        } else {
                            let epoch_before = w_cache.epoch();
                            let block = match lifter.lift_block(&w_mem, cur_pc) {
                                Ok(b) if b.guest_insns > 0 => b,
                                _ => continue,
                            };
                            let term = block.term;
                            // Skip publishing if cache was invalidated while lifting this block.
                            if w_cache.epoch() == epoch_before && !w_cache.contains_key(cur_pc) {
                                w_cache.insert(cur_pc, Arc::new(block));
                                w_lifted.fetch_add(1, Ordering::Relaxed);
                                lifted_for_seed += 1;
                            }
                            term
                        };

                        if lifted_for_seed >= max_blocks_per_seed {
                            break;
                        }
                        let n = push_static_targets(&term, &mut targets);
                        for &succ in &targets[..n] {
                            if visited.len() >= max_visited {
                                break;
                            }
                            if succ != 0 && (succ & 3) == 0 && visited.insert(succ) {
                                bfs_queue.push_back(succ);
                            }
                        }
                    }
                }
            })
            .ok();

        Self {
            cache,
            mem,
            tx: if worker.is_some() { Some(tx) } else { None },
            seen: Mutex::new(SeenSet::new(0, seen_cap)),
            stop,
            pending,
            lifted_blocks,
            dropped_seeds,
            worker,
        }
    }

    /// Submit a seed PC for non-blocking speculative BFS lifting.
    ///
    /// Returns `true` if queued, or `false` if stopped, non-executable,
    /// already cached, deduplicated, or the bounded queue is full.
    pub fn submit(&self, pc: u64) -> bool {
        if pc == 0 || (pc & 3) != 0 || self.stop.load(Ordering::Acquire) {
            return false;
        }
        let Some(ref tx) = self.tx else {
            return false;
        };
        if self.cache.contains_key(pc) {
            return false;
        }
        if !self.mem.page_perm(pc).is_some_and(|p| p.can_exec()) {
            return false;
        }

        let epoch = self.cache.epoch();
        let inserted = match self.seen.try_lock() {
            Ok(mut seen) => seen.insert(epoch, pc),
            Err(_) => return false,
        };
        if !inserted {
            return false;
        }

        match tx.try_send(pc) {
            Ok(()) => {
                self.pending.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(TrySendError::Full(_)) => {
                self.dropped_seeds.fetch_add(1, Ordering::Relaxed);
                false
            }
            Err(TrySendError::Disconnected(_)) => false,
        }
    }

    /// Number of seed PCs currently queued (not yet popped by the worker).
    #[inline]
    pub fn pending(&self) -> usize {
        self.pending.load(Ordering::Relaxed)
    }

    /// Total number of blocks inserted into `SharedBlockCache` by the worker.
    #[inline]
    pub fn lifted_blocks(&self) -> u64 {
        self.lifted_blocks.load(Ordering::Relaxed)
    }

    /// Shared handle to the lifted-block counter for lightweight telemetry.
    #[inline]
    pub fn lifted_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.lifted_blocks)
    }

    /// Total number of seeds dropped because the bounded channel was full.
    #[inline]
    pub fn dropped_seeds(&self) -> u64 {
        self.dropped_seeds.load(Ordering::Relaxed)
    }

    /// Combined count of queued seed PCs plus already-lifted blocks.
    #[inline]
    pub fn pending_or_lifted(&self) -> usize {
        self.pending()
            .saturating_add(self.lifted_blocks() as usize)
    }

    /// Returns `true` if [`Self::shutdown`] has been initiated.
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Signal the worker to stop, drop the channel sender, and join cleanly.
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.tx.take();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AsyncLifter {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::ir::memory::Perm;
    use crate::ir::ops::{Cond, IrBlock, WireOp};

    struct SyntheticLifter {
        blocks: HashMap<u64, IrBlock>,
    }

    impl BlockLifter for SyntheticLifter {
        fn lift_block(&mut self, _mem: &GuestMemory, pc: u64) -> Result<IrBlock, String> {
            self.blocks
                .get(&pc)
                .cloned()
                .ok_or_else(|| format!("unliftable pc {pc:#x}"))
        }
    }

    fn make_block(pc: u64, term: BlockTerm) -> IrBlock {
        IrBlock {
            start_pc: pc,
            end_pc: pc + 4,
            guest_insns: 1,
            ops: vec![WireOp::Nop],
            term,
            fault_sites: None,
        }
    }

    #[test]
    fn bfs_prelifts_reachable_static_targets_and_skips_faults() {
        let mem = Arc::new(GuestMemory::new());
        let cache = Arc::new(SharedBlockCache::new());

        let code_base = 0x10_0000u64;
        mem.map_region(code_base, 0x2000, Perm::RX).unwrap();

        let data_base = 0x20_0000u64;
        mem.map_region(data_base, 0x1000, Perm::RW).unwrap();

        let mut blocks = HashMap::new();
        // code_base -> BranchCond(code_base + 0x10, code_base + 0x04)
        blocks.insert(
            code_base,
            make_block(
                code_base,
                BlockTerm::BranchCond {
                    cond: Cond::Eq,
                    target: code_base + 0x10,
                    fallthrough: code_base + 0x04,
                },
            ),
        );
        // code_base + 0x04 -> CallDirect(code_base + 0x20, code_base + 0x08)
        blocks.insert(
            code_base + 0x04,
            make_block(
                code_base + 0x04,
                BlockTerm::CallDirect {
                    target: code_base + 0x20,
                    ret_pc: code_base + 0x08,
                    link_reg: 30,
                },
            ),
        );
        // code_base + 0x08 -> Jump to unmapped address (must be skipped safely)
        blocks.insert(
            code_base + 0x08,
            make_block(code_base + 0x08, BlockTerm::Jump(0xdead_0000)),
        );
        // code_base + 0x10 -> Fallthrough to code_base + 0x14 (self-loop via Jump)
        blocks.insert(
            code_base + 0x10,
            make_block(code_base + 0x10, BlockTerm::Fallthrough(code_base + 0x14)),
        );
        blocks.insert(
            code_base + 0x14,
            make_block(code_base + 0x14, BlockTerm::Jump(code_base + 0x10)),
        );
        // code_base + 0x20 -> Return
        blocks.insert(
            code_base + 0x20,
            make_block(code_base + 0x20, BlockTerm::Return(30)),
        );

        let mut lifter =
            AsyncLifter::spawn(Arc::clone(&mem), Arc::clone(&cache), move || SyntheticLifter { blocks }, 32, 32);

        // Unmapped and non-exec seeds must be rejected cleanly without panicking.
        assert!(!lifter.submit(0xdead_beef_0000));
        assert!(!lifter.submit(data_base));
        assert!(!lifter.submit(0));
        assert!(!lifter.submit(code_base + 2)); // unaligned

        // First submit succeeds; duplicate submit is deduplicated.
        assert!(lifter.submit(code_base));
        assert!(!lifter.submit(code_base));

        let deadline = Instant::now() + Duration::from_secs(2);
        while lifter.lifted_blocks() < 6 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }

        assert_eq!(lifter.lifted_blocks(), 6);
        assert!(lifter.pending_or_lifted() >= 6);
        for off in [0x00u64, 0x04, 0x08, 0x10, 0x14, 0x20] {
            assert!(
                cache.contains_key(code_base + off),
                "expected block at {:#x} in SharedBlockCache",
                code_base + off
            );
        }
        assert!(!cache.contains_key(0xdead_0000));

        // Explicit shutdown + subsequent Drop must both be safe and idempotent.
        lifter.shutdown();
        assert!(lifter.is_stopped());
        assert!(!lifter.submit(code_base + 0x100));
        drop(lifter);
    }

    #[test]
    fn respects_max_blocks_per_seed_and_drops_on_drop() {
        let mem = Arc::new(GuestMemory::new());
        let cache = Arc::new(SharedBlockCache::new());
        let code_base = 0x30_0000u64;
        mem.map_region(code_base, 0x1000, Perm::RX).unwrap();

        let mut blocks = HashMap::new();
        for i in 0..10u64 {
            let pc = code_base + i * 4;
            blocks.insert(pc, make_block(pc, BlockTerm::Fallthrough(pc + 4)));
        }

        let lifter = AsyncLifter::spawn(
            Arc::clone(&mem),
            Arc::clone(&cache),
            move || SyntheticLifter { blocks },
            8,
            3,
        );
        assert!(lifter.submit(code_base));

        let deadline = Instant::now() + Duration::from_secs(2);
        while lifter.lifted_blocks() < 3 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(lifter.lifted_blocks(), 3);
        assert!(cache.contains_key(code_base));
        assert!(cache.contains_key(code_base + 4));
        assert!(cache.contains_key(code_base + 8));
        assert!(!cache.contains_key(code_base + 12));
        // Clean shutdown via Drop only.
    }
}
