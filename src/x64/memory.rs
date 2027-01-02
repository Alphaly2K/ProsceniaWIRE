//! Sparse, checked low-canonical AMD64 user address space. Host data is never executable.
use std::{
    cell::{Cell, OnceCell, RefCell},
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
mod diagnostics;
mod pages;
mod vm;
pub use diagnostics::{ExecKind, InstrClass, TranslationDiagnosticsSummary};
pub const PAGE: u64 = 4096;
pub const READ: u8 = 1;
pub const WRITE: u8 = 2;
pub const EXECUTE: u8 = 4;
const USER_END: u64 = 1 << 47;
const COMMIT_BYTE_LIMIT: u64 = 2 * 1024 * 1024 * 1024;
const MAPPING_BYTE_LIMIT: u64 = 256 * 1024 * 1024;

/// High-address Win64X64 `FlatArena` guest base (`> u32::MAX`):
/// - Desktop/macOS/Linux/Android (4 GiB `FLAT_ARENA_SIZE`): `[0x1_0000_0000, 0x2_0000_0000)`
///   covers `VirtualAlloc(NULL)` (`0x1_1000_0000+`), `main.exe` (`0x1_4000_0000`),
///   `GameAssembly.dll` (`0x1_8000_0000`), and `Pages::allocate` heap (`0x1_C000_0000+`).
/// - iOS (2 GiB `FLAT_ARENA_SIZE`): `[0x1_4000_0000, 0x1_C000_0000)` covers `main.exe`,
///   `VirtualAlloc(NULL)` (`0x1_5000_0000+`), `GameAssembly.dll` (`0x1_8000_0000`),
///   and `Pages::allocate` heap (`0x1_B100_0000+`).
#[cfg(not(target_os = "ios"))]
pub const X64_FLAT_GUEST_BASE: u64 = 0x1_0000_0000;
#[cfg(target_os = "ios")]
pub const X64_FLAT_GUEST_BASE: u64 = 0x1_4000_0000;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TranslationCacheLayout {
    Direct16K,
    Direct32K,
    Direct64K,
    Direct128K,
    Direct256K,
    Direct512K,
    FourWay16K,
}

// Experiments use separate frozen builds. The chosen direct layout uses a
// constant mask without associative probing or runtime layout branches.
pub(crate) const BUILD_DIAGNOSTICS_V2: bool = option_env!("WIRE_X64_DIAGNOSTICS_V2").is_some();
pub(crate) const BUILD_CHECKED_SEGMENTS: bool =
    option_env!("WIRE_X64_NO_CHECKED_SEGMENTS").is_none();
const BUILD_REUSE: bool = option_env!("WIRE_X64_NO_REUSE").is_none();
const REUSE_WAYS: usize = 2;
const REUSE_SLOTS: usize = if option_env!("WIRE_X64_REUSE_4K").is_some() {
    4096
} else if option_env!("WIRE_X64_REUSE_16K").is_some() {
    16384
} else if option_env!("WIRE_X64_REUSE_32K").is_some() {
    32768
} else {
    // Also selected when WIRE_X64_REUSE_64K is set.
    65536
};
const REUSE_SETS: usize = REUSE_SLOTS / REUSE_WAYS;
const BUILD_FOUR_WAY: bool = option_env!("WIRE_X64_CACHE_FOUR_WAY").is_some();
const BUILD_16K: bool = option_env!("WIRE_X64_CACHE_16K").is_some() || BUILD_FOUR_WAY;
const BUILD_32K: bool = option_env!("WIRE_X64_CACHE_32K").is_some();
const BUILD_64K: bool = option_env!("WIRE_X64_CACHE_64K").is_some();
const BUILD_128K: bool = option_env!("WIRE_X64_CACHE_128K").is_some();
const BUILD_512K: bool = option_env!("WIRE_X64_CACHE_512K").is_some();
const BUILD_256K: bool = option_env!("WIRE_X64_CACHE_256K").is_some()
    || !(BUILD_16K || BUILD_32K || BUILD_64K || BUILD_128K || BUILD_512K);
const BUILD_OLD_HASH: bool = option_env!("WIRE_X64_CACHE_OLD_HASH").is_some();
const BUILD_SLOTS: usize = if BUILD_16K {
    16384
} else if BUILD_512K {
    524288
} else if BUILD_256K {
    262144
} else if BUILD_128K {
    131072
} else if BUILD_64K {
    65536
} else {
    32768
};
impl Default for TranslationCacheLayout {
    fn default() -> Self {
        if BUILD_FOUR_WAY {
            Self::FourWay16K
        } else if BUILD_16K {
            Self::Direct16K
        } else if BUILD_512K {
            Self::Direct512K
        } else if BUILD_256K {
            Self::Direct256K
        } else if BUILD_128K {
            Self::Direct128K
        } else if BUILD_64K {
            Self::Direct64K
        } else {
            Self::Direct32K
        }
    }
}
struct TranslationSlot {
    validation_epoch: Cell<u64>,
    pc: Cell<u64>,
    ir: Cell<super::cpu::ir::ScalarIr>,
}
impl TranslationSlot {
    #[inline(always)]
    fn get_ir(&self) -> Option<super::cpu::ir::ScalarIr> {
        self.ir.get().into_option()
    }
    #[inline(always)]
    fn set_ir(&self, ir: Option<super::cpu::ir::ScalarIr>) {
        self.ir.set(super::cpu::ir::ScalarIr::from_option(ir));
    }
}
const LINK_NONE: (u64, u32, u32) = (u64::MAX, u32::MAX, 0);
type ReuseBucket = [Option<SavedTranslation>; REUSE_WAYS];
struct TranslationCache {
    // Scalar hits only touch densely packed PC/epoch/IR records. The larger
    // iced records are retained in a separate, equally bounded cold array.
    slots: Box<[TranslationSlot]>,
    instructions: Box<[Cell<iced_x86::Instruction>]>,
    generations: Box<[Cell<(u64, u64, u64)>]>, // Second 0 means a single-page instruction.
    segments: Box<[SegmentCell]>,
    links: Box<[Cell<(u64, u32, u32)>]>,
    reuse: OnceCell<RefCell<Box<[ReuseBucket]>>>,
    // Four-way set order, MRU in the low two bits; empty for direct layouts.
    order: Box<[Cell<u8>]>,
}
struct SavedTranslation {
    pc: u64,
    validation_epoch: u64,
    ir: super::cpu::ir::ScalarIr,
    instruction: iced_x86::Instruction,
    generations: (u64, u64),
    segment: SegmentState,
    link: (u64, u32, u32),
}
// Tagged-pointer segment state: 0 = Unbuilt, 1 = Single, 2 = NoChecked,
// (ptr | 0) = Checked(Box<CheckedSegment>), (ptr | 1) = Ready(Box<RegisterSegment>).
// Pointer alignment >= 4 guarantees low 2 bits are zero for every heap Box.
const SEG_UNBUILT: usize = 0;
const SEG_SINGLE: usize = 1;
const SEG_NO_CHECKED: usize = 2;
const SEG_TAG_READY: usize = 1;
const _: () = assert!(
    std::mem::align_of::<super::cpu::ir::CheckedSegment>() >= 4
        && std::mem::align_of::<super::cpu::ir::RegisterSegment>() >= 4
);

struct SegmentState(usize);
impl SegmentState {
    #[inline(always)]
    const fn unbuilt() -> Self {
        Self(SEG_UNBUILT)
    }
    #[inline(always)]
    const fn single() -> Self {
        Self(SEG_SINGLE)
    }
    #[inline(always)]
    const fn no_checked() -> Self {
        Self(SEG_NO_CHECKED)
    }
    #[inline(always)]
    fn ready(seg: Box<super::cpu::ir::RegisterSegment>) -> Self {
        let ptr = Box::into_raw(seg) as usize;
        debug_assert!(ptr >= 4 && ptr & 3 == 0);
        Self(ptr | SEG_TAG_READY)
    }
    #[inline(always)]
    fn checked(seg: Box<super::cpu::ir::CheckedSegment>) -> Self {
        let ptr = Box::into_raw(seg) as usize;
        debug_assert!(ptr >= 4 && ptr & 3 == 0);
        Self(ptr)
    }
    #[inline(always)]
    fn is_checked_raw(raw: usize) -> bool {
        raw >= 4 && raw & SEG_TAG_READY == 0
    }
    #[inline(always)]
    fn is_ready_raw(raw: usize) -> bool {
        raw >= 4 && raw & SEG_TAG_READY != 0
    }
    #[inline(always)]
    fn checked_ptr_raw(raw: usize) -> *const super::cpu::ir::CheckedSegment {
        if Self::is_checked_raw(raw) {
            raw as *const super::cpu::ir::CheckedSegment
        } else {
            std::ptr::null()
        }
    }
    #[inline(always)]
    fn into_raw(self) -> usize {
        let raw = self.0;
        std::mem::forget(self);
        raw
    }
    #[inline(always)]
    fn is_checked(&self) -> bool {
        Self::is_checked_raw(self.0)
    }
    #[inline(always)]
    fn is_ready(&self) -> bool {
        Self::is_ready_raw(self.0)
    }
}
impl Drop for SegmentState {
    fn drop(&mut self) {
        let raw = self.0;
        if raw < 4 {
            return;
        }
        unsafe {
            if raw & SEG_TAG_READY != 0 {
                drop(Box::from_raw(
                    (raw & !SEG_TAG_READY) as *mut super::cpu::ir::RegisterSegment,
                ));
            } else {
                drop(Box::from_raw(raw as *mut super::cpu::ir::CheckedSegment));
            }
        }
    }
}

struct SegmentCell(Cell<usize>);
impl SegmentCell {
    #[inline(always)]
    fn unbuilt() -> Self {
        Self(Cell::new(SEG_UNBUILT))
    }
    #[inline(always)]
    fn raw(&self) -> usize {
        self.0.get()
    }
    #[inline(always)]
    fn replace(&self, next: SegmentState) -> SegmentState {
        SegmentState(self.0.replace(next.into_raw()))
    }
    /// SAFETY: Caller must guarantee this cell is not mutated/replaced while
    /// the returned reference is alive.
    #[inline(always)]
    unsafe fn as_ready(&self) -> Option<&super::cpu::ir::RegisterSegment> {
        let raw = self.0.get();
        if SegmentState::is_ready_raw(raw) {
            Some(unsafe { &*((raw & !SEG_TAG_READY) as *const super::cpu::ir::RegisterSegment) })
        } else {
            None
        }
    }
}
impl Drop for SegmentCell {
    fn drop(&mut self) {
        drop(SegmentState(*self.0.get_mut()));
    }
}
impl TranslationCache {
    fn reuse_hash(mut pc: u64) -> usize {
        pc = (pc ^ (pc >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        pc = (pc ^ (pc >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((pc ^ (pc >> 31)) as usize) & (REUSE_SETS - 1)
    }
    fn advance_identity(&self, slot: usize) -> u64 {
        let old = self.generations[slot].get().2;
        if old >= u32::MAX as u64 {
            // Full wrap is a cold global link invalidation, never an ABA reuse.
            for link in &self.links {
                link.set(LINK_NONE);
            }
            if let Some(reuse) = self.reuse.get() {
                for bucket in reuse.borrow_mut().iter_mut() {
                    for entry in bucket.iter_mut().flatten() {
                        entry.link = LINK_NONE;
                    }
                }
            }
            1
        } else {
            old + 1
        }
    }
    fn save(&self, slot: usize, decode_epoch: u64, pages: &pages::Pages, replacing_pc: u64) {
        if !BUILD_REUSE {
            return;
        }
        let entry = &self.slots[slot];
        let pc = entry.pc.get();
        if pc == u64::MAX || pc == replacing_pc {
            return;
        }
        let validation_epoch = entry.validation_epoch.get();
        let (g, g2, _) = self.generations[slot].get();
        if validation_epoch != decode_epoch {
            let base = pc & !(PAGE - 1);
            let live = pages.peek(base).is_some_and(|p| p.generation == g)
                && (g2 == 0
                    || base
                        .checked_add(PAGE)
                        .and_then(|b| pages.peek(b))
                        .is_some_and(|p| p.generation == g2));
            if !live {
                // Drop stale segments instead of letting dead entries evict live victims.
                let old = self.segments[slot].replace(SegmentState::unbuilt());
                drop(old);
                return;
            }
        }
        let saved = SavedTranslation {
            pc,
            validation_epoch,
            ir: entry.ir.get(),
            instruction: self.instructions[slot].get(),
            generations: (g, g2),
            segment: self.segments[slot].replace(SegmentState::unbuilt()),
            link: self.links[slot].get(),
        };
        let index = Self::reuse_hash(saved.pc);
        let reuse = self.reuse.get_or_init(|| {
            RefCell::new(
                (0..REUSE_SETS)
                    .map(|_| [None, None])
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            )
        });
        let evicted = {
            let mut reuse = reuse.borrow_mut();
            let bucket = &mut reuse[index];
            if bucket[0].as_ref().is_some_and(|s| s.pc == saved.pc) {
                bucket[0].replace(saved)
            } else if bucket[1].as_ref().is_some_and(|s| s.pc == saved.pc) {
                let ev = bucket[1].take();
                bucket[1] = bucket[0].take();
                bucket[0] = Some(saved);
                ev
            } else if bucket[0].is_none() {
                bucket[0] = Some(saved);
                None
            } else {
                let old0 = bucket[0].take();
                let ev = std::mem::replace(&mut bucket[1], old0);
                bucket[0] = Some(saved);
                ev
            }
        };
        if let Some(ev) = evicted {
            drop(ev.segment);
        }
    }
    fn hash(address: u64) -> usize {
        if BUILD_OLD_HASH {
            return (address ^ (address >> 16) ^ (address >> 32)) as usize;
        }
        // Preserve intra-64KB layout for cache-line locality and collision-free
        // small regions while mixing the 64KB slab index across all slot bits
        // so adjacent JIT slabs and DLL sections do not alias 1-2 bytes apart.
        let mixed = (address >> 16).wrapping_mul(0x9e3779b97f4a7c15);
        (address ^ (mixed >> 32)) as usize
    }
    fn touch(&self, slot: usize) {
        let order = &self.order[slot / 4];
        let way = (slot & 3) as u8;
        let old = order.get();
        if old & 3 == way {
            return;
        }
        let rank = (1..4).find(|n| (old >> (n * 2)) & 3 == way).unwrap();
        let before = (1u16 << (rank * 2)) - 1;
        let through = (1u16 << ((rank + 1) * 2)) - 1;
        order.set(((old as u16 & !through) | ((old as u16 & before) << 2) | way as u16) as u8);
    }
    #[inline(always)]
    fn find(&self, address: u64) -> Option<usize> {
        let hash = Self::hash(address);
        if !BUILD_FOUR_WAY {
            let slot = hash & (BUILD_SLOTS - 1);
            let entry = &self.slots[slot];
            return (entry.pc.get() == address).then_some(slot);
        }
        self.find_four_way(address)
    }
    #[inline(never)]
    fn find_four_way(&self, address: u64) -> Option<usize> {
        let start = (Self::hash(address) & (self.order.len() - 1)) * 4;
        let order = self.order[start / 4].get();
        for rank in 0..4 {
            let slot = start + ((order >> (rank * 2)) & 3) as usize;
            let entry = &self.slots[slot];
            if entry.pc.get() == address {
                self.touch(slot);
                return Some(slot);
            }
        }
        None
    }
    fn replacement(&self, address: u64) -> usize {
        let hash = Self::hash(address);
        if !BUILD_FOUR_WAY {
            return hash & (BUILD_SLOTS - 1);
        }
        let start = (hash & (self.order.len() - 1)) * 4;
        let slot = (start..start + 4)
            .find(|&s| self.slots[s].pc.get() == address)
            .or_else(|| (start..start + 4).find(|&s| self.slots[s].pc.get() == u64::MAX))
            .unwrap_or_else(|| start + (self.order[start / 4].get() >> 6) as usize);
        self.touch(slot);
        slot
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutionStats {
    pub ir_steps: u64,
    pub fallback_steps: u64,
    pub translations: u64,
    pub invalidations: u64,
}
const TLB_SIZE: usize = 1024;
pub(crate) const TLB_MASK: usize = TLB_SIZE - 1;
const EXEC_TLB_SIZE: usize = 256;
const EXEC_TLB_MASK: usize = EXEC_TLB_SIZE - 1;

#[derive(Clone, Copy)]
pub(crate) struct TlbEntry {
    pub(crate) base: u64,
    pub(crate) ptr: *mut u8,
}
impl TlbEntry {
    const EMPTY: Self = Self {
        base: u64::MAX,
        ptr: std::ptr::null_mut(),
    };
}
pub(crate) enum NoncodeStoreResult {
    Ok,
    Bail,
    Fault(String),
}
// Shared immutable zero page backing unallocated zeroed `PageData` entries.
// `read_tlb` may reference `ZERO_PAGE`; `write_tlb` MUST NEVER point here.
static ZERO_PAGE: [u8; 4096] = [0u8; 4096];

// Backing 4 KiB page storage: either a lazily heap-allocated sparse buffer
// (`Sparse(null)` = shared immutable `ZERO_PAGE`) for addresses `>= FLAT_ARENA_SIZE`
// (or when flat arena is disabled), or a zero-copy pointer directly into
// `Memory::flat: Arc<FlatArena>` for addresses `< FLAT_ARENA_SIZE`.
// Raw pointers avoid Stacked/Tree Borrows aliasing with software TLBs.
pub(super) enum PageData {
    Sparse(*mut [u8; 4096]),
    Flat(*mut [u8; 4096]),
}
impl PageData {
    #[inline(always)]
    pub(super) fn new_zeroed() -> Self {
        Self::Sparse(std::ptr::null_mut())
    }
    #[inline(always)]
    pub(super) fn from_flat(ptr: *mut u8) -> Self {
        debug_assert!(!ptr.is_null() && ((ptr as usize) & 4095) == 0);
        Self::Flat(ptr as *mut [u8; 4096])
    }
    #[inline(always)]
    pub(super) fn is_allocated(&self) -> bool {
        match *self {
            Self::Sparse(p) => !p.is_null(),
            Self::Flat(_) => true,
        }
    }
    #[inline(always)]
    pub(super) fn is_flat(&self) -> bool {
        matches!(self, Self::Flat(_))
    }
    #[inline(always)]
    pub(super) fn as_read_ptr(&self) -> *const u8 {
        match *self {
            Self::Sparse(p) if p.is_null() => ZERO_PAGE.as_ptr(),
            Self::Sparse(p) | Self::Flat(p) => p as *const u8,
        }
    }
    /// Ensures a writable 4KB backing buffer is available.
    /// Returns `(ptr, was_zero)` where `was_zero` is true iff a sparse zero page
    /// was just heap-allocated.
    #[inline(always)]
    pub(super) fn ensure_allocated(&mut self) -> (*mut u8, bool) {
        match self {
            Self::Sparse(p) => {
                if p.is_null() {
                    let ptr = Box::into_raw(Box::new([0u8; 4096]));
                    *p = ptr;
                    (ptr as *mut u8, true)
                } else {
                    (*p as *mut u8, false)
                }
            }
            Self::Flat(p) => (*p as *mut u8, false),
        }
    }
}
impl Drop for PageData {
    fn drop(&mut self) {
        if let Self::Sparse(p) = *self {
            if !p.is_null() {
                unsafe {
                    drop(Box::from_raw(p));
                }
            }
        }
    }
}
impl std::ops::Deref for PageData {
    type Target = [u8; 4096];
    #[inline(always)]
    fn deref(&self) -> &[u8; 4096] {
        match *self {
            Self::Sparse(p) if p.is_null() => &ZERO_PAGE,
            Self::Sparse(p) | Self::Flat(p) => unsafe { &*p },
        }
    }
}
impl std::ops::DerefMut for PageData {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        let (ptr, _) = self.ensure_allocated();
        unsafe { &mut *(ptr as *mut [u8; 4096]) }
    }
}
impl PartialEq for PageData {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}
impl Eq for PageData {}
impl std::fmt::Debug for PageData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Sparse(p) => f.debug_tuple("PageData::Sparse").field(&p).finish(),
            Self::Flat(p) => f.debug_tuple("PageData::Flat").field(&p).finish(),
        }
    }
}

struct Page {
    data: PageData,
    permissions: u8,
    protection: Cell<u32>,
    // Nonzero also remembers formerly executable pages. Writes while NX must
    // invalidate their old translations before EXECUTE can be restored.
    generation: u64,
}
#[derive(Clone, Copy)]
struct Allocation {
    end: u64,
    protection: u32,
    kind: u32,
    guest: bool,
    protection_locked: bool,
}
pub struct Memory {
    pages: pages::Pages,
    // Ordered addresses are only needed by VirtualQuery over reserved holes.
    // Checked reads/writes use the hash table; neither index owns host pointers.
    page_addresses: BTreeSet<u64>,
    allocations: BTreeMap<u64, Allocation>,
    decode_epoch: u64,
    aot_mapping_epoch: u64,
    aot_inv_ring: [(u64, u64); 16],
    decoded: OnceCell<TranslationCache>,
    checked_execute_page: Cell<Option<u64>>,
    exec_tlb: Box<[Cell<u64>; EXEC_TLB_SIZE]>,
    read_tlb: Box<[Cell<TlbEntry>; TLB_SIZE]>,
    write_tlb: Box<[Cell<TlbEntry>; TLB_SIZE]>,
    execution_stats: Option<Cell<ExecutionStats>>,
    diagnostics: Option<RefCell<diagnostics::Diagnostics>>,
    code_images: BTreeMap<u64, String>,
    // Declared AFTER `pages` so `PageData::Flat` drops before `FlatArena::munmap`.
    flat: Option<Arc<crate::ir::memory::FlatArena>>,
}
impl Default for Memory {
    fn default() -> Self {
        Self {
            pages: pages::Pages::default(),
            page_addresses: BTreeSet::new(),
            allocations: BTreeMap::new(),
            decode_epoch: 0,
            aot_mapping_epoch: 0,
            aot_inv_ring: [(0, 0); 16],
            decoded: OnceCell::new(),
            checked_execute_page: Cell::new(None),
            exec_tlb: Box::new(std::array::from_fn(|_| Cell::new(u64::MAX))),
            read_tlb: Box::new(std::array::from_fn(|_| Cell::new(TlbEntry::EMPTY))),
            write_tlb: Box::new(std::array::from_fn(|_| Cell::new(TlbEntry::EMPTY))),
            execution_stats: None,
            diagnostics: None,
            code_images: BTreeMap::new(),
            flat: crate::ir::memory::FlatArena::with_guest_base(X64_FLAT_GUEST_BASE)
                .ok()
                .map(Arc::new),
        }
    }
}
impl Memory {
    /// Return `(flat_mem_base, flat_perm_base, flat_arena_size)` for direct lock-free
    /// flat-arena access in the shared WireIR interpreter, JIT, and BCL HLE fast paths.
    /// Returns `(null, null, 0)` if the flat arena fell back to sparse-only mode.
    #[inline]
    pub fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        match &self.flat {
            Some(arena) => arena.flat_arena_ptrs(),
            None => (std::ptr::null_mut(), std::ptr::null(), 0),
        }
    }

    /// Guest virtual base address corresponding to `flat_arena_ptrs().0` (`0` if disabled).
    #[inline]
    pub fn flat_guest_base(&self) -> u64 {
        self.flat.as_ref().map_or(0, |a| a.guest_base())
    }

    /// Borrow the underlying shared `FlatArena`, if active.
    #[inline]
    pub fn flat_arena(&self) -> Option<&Arc<crate::ir::memory::FlatArena>> {
        self.flat.as_ref()
    }

    #[inline]
    pub(super) fn flat_bounds(&self) -> Option<(u64, u64)> {
        let arena = self.flat.as_ref()?;
        let size = arena.size();
        if size == 0 {
            None
        } else {
            Some((arena.guest_base(), arena.guest_end()))
        }
    }

    #[inline]
    pub(super) fn flat_intersect(&self, start: u64, end: u64) -> Option<(u64, u64)> {
        let (lo, hi) = self.flat_bounds()?;
        let s = start.max(lo);
        let e = end.min(hi);
        (s < e).then_some((s, e))
    }

    /// Dedicated high-address (`> u32::MAX`) `FlatArena` heap window for Win64 `Pages::allocate`
    /// (`HeapAlloc` / `LocalAlloc` / `CoTaskMemAlloc` / `SysAllocString`), placed cleanly above
    /// `GameAssembly.dll` (`0x1_8000_0000`) and test DLL bases (`0x1_A000_0000`/`0x1_B000_0000`).
    #[inline]
    pub(crate) fn flat_heap_window(&self) -> Option<(u64, u64)> {
        let (lo, hi) = self.flat_bounds()?;
        let size = hi - lo;
        #[cfg(not(target_os = "ios"))]
        {
            let start = lo.checked_add(0xC000_0000)?;
            let end = hi.checked_sub(0x1000_0000)?;
            (size >= 0xE000_0000 && start < end).then_some((start, end))
        }
        #[cfg(target_os = "ios")]
        {
            let start = lo.checked_add(0x7100_0000)?;
            let end = hi.checked_sub(0x0200_0000)?;
            (size >= 0x7400_0000 && start < end).then_some((start, end))
        }
    }

    /// Compute the fast-path `FlatArena::perm_table` byte for a Win64 guest page:
    /// - `PAGE_GUARD` or `PAGE_NOACCESS` (`permissions == 0`) -> `0` so ALL fast-path
    ///   accesses miss and hit `x64::Memory`'s exact one-shot guard / fault semantics.
    /// - Executable or formerly-executable pages (`generation != 0` or `EXECUTE != 0`)
    ///   strip `WRITE` so flat fast-path writes ALWAYS miss and route through the SMC
    ///   slow path (`jit_code_epoch` / `TranslationCache` invalidation).
    /// - Non-code pages mirror exact `READ` / `WRITE` bits.
    #[inline]
    pub(super) fn flat_perm_for_page(permissions: u8, protection: u32, generation: u64) -> u8 {
        if (protection & crate::mem::PAGE_GUARD) != 0 || permissions == 0 {
            return 0;
        }
        let mut bits = permissions & (READ | WRITE | EXECUTE);
        if generation != 0 || (bits & EXECUTE) != 0 {
            bits &= !WRITE;
        }
        bits
    }

    /// Compute the host-backing permission bits for `FlatArena` (`mprotect` never maps `PROT_EXEC`).
    #[inline]
    pub(super) fn flat_host_perm_for_page(permissions: u8) -> u8 {
        permissions & (READ | WRITE | EXECUTE)
    }

    #[inline]
    pub(super) fn make_page_data(&self, page_base: u64) -> PageData {
        if let Some(arena) = &self.flat {
            if let Some(ptr) = arena.page_ptr(page_base) {
                return PageData::from_flat(ptr);
            }
        }
        PageData::new_zeroed()
    }

    /// Update `FlatArena` protections across an already-validated mapped page range
    /// `[start, end)`, coalescing contiguous runs with identical `(fast_perm, host_perm)`.
    pub(super) fn protect_flat_range(
        &self,
        start: u64,
        end: u64,
        permissions: u8,
        protection: u32,
    ) -> Result<(), String> {
        let Some((flat_start, flat_end)) = self.flat_intersect(start, end) else {
            return Ok(());
        };
        let arena = self.flat.as_ref().unwrap();
        let host_perm = Self::flat_host_perm_for_page(permissions);
        let mut run_start = flat_start;
        let first_gen = self.pages[&flat_start].generation;
        let mut run_fast = Self::flat_perm_for_page(permissions, protection, first_gen);
        let mut p = flat_start + PAGE;
        while p < flat_end {
            let page_gen = self.pages[&p].generation;
            let fast = Self::flat_perm_for_page(permissions, protection, page_gen);
            if fast != run_fast {
                arena.protect_pages_with_host(run_start, p - run_start, run_fast, host_perm)?;
                run_start = p;
                run_fast = fast;
            }
            p += PAGE;
        }
        arena.protect_pages_with_host(run_start, flat_end - run_start, run_fast, host_perm)
    }
    /// Select an experimental layout before execution; never reinterpret live slots.
    pub fn set_translation_cache_layout(
        &mut self,
        layout: TranslationCacheLayout,
    ) -> Result<(), String> {
        if self.decoded.get().is_some() {
            return Err("AMD64 translation cache layout is already initialized".into());
        }
        let built = TranslationCacheLayout::default();
        if layout != built {
            return Err(format!("AMD64 cache layout {layout:?} requires a separate build; this binary uses {built:?}"));
        }
        Ok(())
    }
    /// Expensive history/opcode counters. Enable only for diagnostic replays.
    pub fn enable_execution_diagnostics(&mut self) {
        self.enable_execution_stats();
        self.diagnostics = Some(RefCell::new(diagnostics::Diagnostics::default()));
    }
    pub fn translation_diagnostics(&self) -> Option<TranslationDiagnosticsSummary> {
        self.diagnostics.as_ref().map(|d| d.borrow().summary)
    }
    pub fn execution_diagnostics_report(&self) -> Option<String> {
        self.diagnostics
            .as_ref()
            .map(|d| d.borrow().report(&self.code_images))
    }
    pub fn register_code_image(&mut self, base: u64, name: String) {
        self.code_images.insert(base, name);
    }
    fn code_origin(&self, address: u64) -> (u64, u32) {
        self.allocations
            .range(..=address)
            .next_back()
            .filter(|(_, allocation)| address < allocation.end)
            .map_or((address & !(PAGE - 1), 0), |(&base, a)| (base, a.kind))
    }
    pub(crate) fn record_fallback(&self, instruction: &iced_x86::Instruction) {
        if let Some(d) = &self.diagnostics {
            let mut diag = d.borrow_mut();
            let origin = self.code_origin(instruction.ip());
            diag.fallback(instruction, origin);
            diag.record_work(
                instruction.ip(),
                origin,
                1,
                ExecKind::Fallback,
                diagnostics::classify_fallback(instruction),
            );
        }
    }
    #[inline(always)]
    pub(crate) fn has_diagnostics(&self) -> bool {
        self.diagnostics.is_some()
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn record_ir_work(&self, pc: u64, work: u64, kind: ExecKind, class: InstrClass) {
        if let Some(d) = &self.diagnostics {
            d.borrow_mut()
                .record_work(pc, self.code_origin(pc), work, kind, class);
        }
    }
    #[cold]
    #[inline(never)]
    fn record_segment_work(
        &self,
        pc: u64,
        kind: ExecKind,
        instructions: &[super::cpu::ir::ScalarIr],
    ) {
        if let Some(d) = &self.diagnostics {
            d.borrow_mut().record_segment_classes(
                pc,
                self.code_origin(pc),
                kind,
                instructions
                    .iter()
                    .map(|ir| (ir.len as u64, ir.instr_class())),
            );
        }
    }
    pub fn enable_execution_stats(&mut self) {
        self.execution_stats = Some(Cell::new(ExecutionStats::default()));
    }
    pub fn execution_stats(&self) -> Option<ExecutionStats> {
        self.execution_stats.as_ref().map(Cell::get)
    }
    pub(crate) fn record_execution(&self, ir: bool) {
        self.record_executions(ir, 1);
    }
    pub(crate) fn record_executions(&self, ir: bool, work: u64) {
        if let Some(stats) = &self.execution_stats {
            let mut value = stats.get();
            if ir {
                value.ir_steps += work;
            } else {
                value.fallback_steps += work;
            }
            stats.set(value);
        }
    }
    #[inline(always)]
    fn tlb_index(base: u64) -> usize {
        ((base >> 12) as usize) & TLB_MASK
    }
    #[inline(always)]
    fn exec_tlb_index(base: u64) -> usize {
        ((base >> 12) as usize) & EXEC_TLB_MASK
    }
    fn clear_exec_tlb(&self) {
        self.checked_execute_page.set(None);
        for e in self.exec_tlb.iter() {
            e.set(u64::MAX);
        }
    }
    fn clear_read_tlb(&self) {
        for e in self.read_tlb.iter() {
            e.set(TlbEntry::EMPTY);
        }
    }
    fn clear_write_tlb(&self) {
        for e in self.write_tlb.iter() {
            e.set(TlbEntry::EMPTY);
        }
    }
    fn clear_tlb_range(&self, start: u64, end: u64) {
        let pages = end.saturating_sub(start) / PAGE;
        if pages >= (TLB_SIZE as u64 / 2) {
            self.clear_read_tlb();
            self.clear_write_tlb();
            return;
        }
        let mut p = start & !(PAGE - 1);
        while p < end {
            let idx = Self::tlb_index(p);
            if self.read_tlb[idx].get().base == p {
                self.read_tlb[idx].set(TlbEntry::EMPTY);
            }
            if self.write_tlb[idx].get().base == p {
                self.write_tlb[idx].set(TlbEntry::EMPTY);
            }
            p = p.saturating_add(PAGE);
        }
    }
    fn invalidate_decode(&mut self) -> u64 {
        self.clear_exec_tlb();
        if let Some(stats) = &self.execution_stats {
            let mut value = stats.get();
            value.invalidations += 1;
            stats.set(value);
        }
        self.decode_epoch = self.decode_epoch.wrapping_add(1);
        if self.decode_epoch == 0 {
            self.record_aot_invalidation(0, u64::MAX);
            self.clear_write_tlb();
            self.decoded.take();
            // Clear all cached records and restart every live page at one.
            // Zero remains reserved for pages with no executable history.
            let flat = self.flat.as_deref();
            for (addr, page, cached) in self.pages.entries_mut_cached() {
                page.generation = 1;
                cached.set(false);
                if let Some(arena) = flat {
                    if arena.contains_addr(addr) {
                        arena.set_fast_perm_byte(
                            addr,
                            Self::flat_perm_for_page(page.permissions, page.protection.get(), 1),
                        );
                    }
                }
            }
            self.decode_epoch = 1;
        }
        self.decode_epoch
    }
    fn invalidate_mapping(&mut self, executable_changed: bool) {
        self.clear_read_tlb();
        self.clear_write_tlb();
        self.record_aot_invalidation(0, u64::MAX);
        self.invalidate_mapping_inner(executable_changed);
    }
    fn invalidate_mapping_range(&mut self, start: u64, end: u64, executable_changed: bool) {
        self.clear_tlb_range(start, end);
        self.record_aot_invalidation(start, end);
        self.invalidate_mapping_inner(executable_changed);
    }
    fn record_aot_invalidation(&mut self, start: u64, end: u64) {
        let idx = (self.aot_mapping_epoch as usize) & 15;
        self.aot_inv_ring[idx] = (start, end);
        self.aot_mapping_epoch = self.aot_mapping_epoch.wrapping_add(1);
    }
    /// Variant for operations that strictly insert brand-new unmapped pages
    /// (`map`/`merge`/`commit`), leaving every existing TLB entry valid.
    fn invalidate_mapping_new_pages(&mut self, executable_changed: bool) {
        self.invalidate_mapping_inner(executable_changed);
    }
    fn invalidate_mapping_inner(&mut self, executable_changed: bool) {
        // Every mapping/guard change discards the execution proof. Assign a
        // fresh identity only to new executable pages: existing bytes remain
        // reusable, but live permission/guard checks still precede execution.
        if executable_changed {
            self.clear_write_tlb();
            if let Some(d) = &self.diagnostics {
                d.borrow_mut().summary.mapping_invalidations += 1;
            }
            let generation = self.invalidate_decode();
            for page in self.pages.values_mut() {
                if page.permissions & EXECUTE != 0 && page.generation == 0 {
                    page.generation = generation;
                }
            }
        } else {
            self.clear_exec_tlb();
        }
    }
    #[inline(always)]
    fn translation(&self, address: u64) -> Option<(usize, &TranslationSlot)> {
        self.translation_kind(address, 0)
    }
    #[inline(always)]
    fn translation_kind(&self, address: u64, kind: u8) -> Option<(usize, &TranslationSlot)> {
        let result = self.translation_lookup(address);
        self.diagnostic_request(kind, address, result.is_some());
        result
    }
    #[inline(always)]
    fn diagnostic_request(&self, kind: u8, address: u64, hit: bool) {
        if BUILD_DIAGNOSTICS_V2 {
            if let Some(d) = &self.diagnostics {
                let mut d = d.borrow_mut();
                let generations = if d.recording() {
                    let base = address & !(PAGE - 1);
                    let generation = self.pages.peek(base).map_or(0, |p| p.generation);
                    let second = if d.crossing(address) {
                        base.checked_add(PAGE)
                            .and_then(|b| self.pages.peek(b))
                            .map_or(0, |p| p.generation)
                    } else {
                        0
                    };
                    (generation, second)
                } else {
                    (0, 0)
                };
                d.request(kind, address, hit, self.decode_epoch, generations);
            }
        }
    }
    #[inline(always)]
    pub(crate) fn diagnostic_operands(&self, memory: bool) {
        if BUILD_DIAGNOSTICS_V2 {
            if let Some(d) = &self.diagnostics {
                d.borrow_mut().operands(memory);
            }
        }
    }
    #[inline(always)]
    fn diagnostic_data(&self, kind: usize, addr: u64, width: usize) {
        if BUILD_DIAGNOSTICS_V2 {
            if let Some(d) = &self.diagnostics {
                d.borrow_mut().data(
                    kind,
                    width,
                    width as u64 > PAGE - (addr & (PAGE - 1)),
                    self.pages.recent_hit(addr & !(PAGE - 1)),
                );
            }
        }
    }
    #[inline(always)]
    fn diagnostic_segment(&self, event: usize) {
        if BUILD_DIAGNOSTICS_V2 {
            if let Some(d) = &self.diagnostics {
                let mut d = d.borrow_mut();
                if event == 12 {
                    d.segment_attempt();
                } else if event >= 13 {
                    d.link(event - 13);
                } else {
                    d.segment_reject(event);
                }
            }
        }
    }
    #[inline(always)]
    fn translation_lookup(&self, address: u64) -> Option<(usize, &TranslationSlot)> {
        let cache = self.decoded.get()?;
        let Some(slot) = cache.find(address) else {
            return self.reuse_translation(address, cache);
        };
        let entry = &cache.slots[slot];
        if entry.validation_epoch.get() == self.decode_epoch
            || self.refresh_translation(address, slot, entry)
        {
            return Some((slot, entry));
        }
        self.reuse_translation(address, cache)
    }
    #[inline(never)]
    fn reuse_translation<'a>(
        &self,
        address: u64,
        cache: &'a TranslationCache,
    ) -> Option<(usize, &'a TranslationSlot)> {
        if !BUILD_REUSE {
            return None;
        }
        let reuse = cache.reuse.get()?;
        let SavedTranslation {
            pc: _,
            validation_epoch,
            ir,
            instruction,
            generations,
            segment,
            mut link,
        } = {
            let mut reuse = reuse.borrow_mut();
            let bucket = &mut reuse[TranslationCache::reuse_hash(address)];
            if bucket[0].as_ref().is_some_and(|s| s.pc == address) {
                bucket[0].take()?
            } else if bucket[1].as_ref().is_some_and(|s| s.pc == address) {
                bucket[1].take()?
            } else {
                return None;
            }
        };
        if validation_epoch != self.decode_epoch {
            let base = address & !(PAGE - 1);
            if !self
                .pages
                .get(&base)
                .is_some_and(|p| p.generation == generations.0)
                || generations.1 != 0
                    && !self
                        .pages
                        .get(&(base + PAGE))
                        .is_some_and(|p| p.generation == generations.1)
            {
                drop(segment);
                return None;
            }
        }
        let slot = cache.replacement(address);
        cache.save(slot, self.decode_epoch, &self.pages, address);
        let identity = cache.advance_identity(slot);
        if cache.generations[slot].get().2 >= u32::MAX as u64 {
            link = LINK_NONE;
        }
        let entry = &cache.slots[slot];
        entry.pc.set(address);
        entry.validation_epoch.set(self.decode_epoch);
        entry.ir.set(ir);
        cache.instructions[slot].set(instruction);
        cache.generations[slot].set((generations.0, generations.1, identity));
        let old = cache.segments[slot].replace(segment);
        drop(old);
        cache.links[slot].set(link);
        self.diagnostic_request(5, address, true);
        Some((slot, entry))
    }
    #[inline(never)]
    fn refresh_translation(&self, address: u64, slot: usize, entry: &TranslationSlot) -> bool {
        let base = address & !(PAGE - 1);
        let Some(page) = self.pages.get(&base) else {
            return false;
        };
        let (generation, second, _) = self.decoded.get().unwrap().generations[slot].get();
        if generation != page.generation {
            return false;
        }
        if second != 0
            && !self
                .pages
                .get(&(base + PAGE))
                .is_some_and(|p| p.generation == second)
        {
            return false;
        }
        entry.validation_epoch.set(self.decode_epoch);
        true
    }
    #[inline(always)]
    fn check_cached_execute(&self, address: u64, len: usize) -> Result<(), String> {
        let base = address & !(PAGE - 1);
        let single_page = len != 0 && len as u64 <= PAGE - (address - base);
        if single_page {
            if self.checked_execute_page.get() == Some(base) {
                return Ok(());
            }
            if self.exec_tlb[Self::exec_tlb_index(base)].get() == base {
                self.checked_execute_page.set(Some(base));
                return Ok(());
            }
        }
        self.check_cached_execute_slow(address, len, base, single_page)
    }
    #[inline(never)]
    fn check_cached_execute_slow(
        &self,
        address: u64,
        len: usize,
        base: u64,
        single_page: bool,
    ) -> Result<(), String> {
        self.check(address, len, EXECUTE)?;
        // This proof is only reused by cached translations in this Memory.
        // There is one cooperative host CPU; every mapping/protection/code
        // mutation clears it. A guarded page is never cached before success,
        // and a crossing instruction always checks both pages again.
        if single_page {
            self.checked_execute_page.set(Some(base));
            self.exec_tlb[Self::exec_tlb_index(base)].set(base);
        }
        Ok(())
    }
    #[inline(always)]
    pub(crate) fn cached_ir(
        &self,
        address: u64,
    ) -> Result<Option<super::cpu::ir::ScalarIr>, String> {
        let Some(ir) = self
            .translation(address)
            .and_then(|(_, entry)| entry.get_ir())
        else {
            return Ok(None);
        };
        self.check_cached_execute(address, ir.len as usize)?;
        Ok(Some(ir))
    }
    pub(crate) fn cached_instruction(
        &self,
        address: u64,
    ) -> Result<Option<iced_x86::Instruction>, String> {
        let Some((slot, _)) = self.translation_kind(address, 1) else {
            return Ok(None);
        };
        let instruction = self.decoded.get().unwrap().instructions[slot].get();
        self.check_cached_execute(address, instruction.len())?;
        Ok(Some(instruction))
    }
    /// Called only after cached_ir has checked execution permissions. Its
    /// immutable borrow guarantees no mapping/code mutation during the segment.
    pub(crate) fn try_register_segment(
        &self,
        cpu: &mut super::cpu::Cpu64,
        remaining: u64,
        mut allowed: impl FnMut(u64, u64) -> bool,
    ) -> bool {
        self.diagnostic_segment(12);
        if option_env!("WIRE_X64_NO_SEGMENTS").is_some() || remaining < 2 {
            self.diagnostic_segment(1);
            return false;
        }
        let pc = cpu.rip;
        let Some((mut slot, _)) = self.translation_kind(pc, 2) else {
            return false;
        };
        let cache = self.decoded.get().unwrap();
        let base = pc & !(PAGE - 1);
        let before = cpu.work;
        let mut left = remaining;
        loop {
            let pc = cpu.rip;
            let source_identity = cache.generations[slot].get().2;
            if cache.segments[slot].raw() == SEG_UNBUILT {
                let base = pc & !(PAGE - 1);
                let page = &self.pages[&base];
                if BUILD_DIAGNOSTICS_V2 {
                    if let Some(d) = &self.diagnostics {
                        d.borrow_mut()
                            .segment_build(&page.data[(pc - base) as usize..], pc);
                    }
                }
                let next_state =
                    super::cpu::ir::RegisterSegment::lower(&page.data[(pc - base) as usize..], pc)
                        .map_or_else(SegmentState::single, |s| SegmentState::ready(Box::new(s)));
                let is_single = !next_state.is_ready();
                let old = cache.segments[slot].replace(next_state);
                drop(old);
                if is_single {
                    // One-time negative caching retains the ordinary scalar hit
                    // cost for an isolated register operation in a memory loop.
                    let entry = &cache.slots[slot];
                    entry.set_ir(
                        entry
                            .get_ir()
                            .map(super::cpu::ir::ScalarIr::without_segment),
                    );
                }
            }
            if let Some(segment) = unsafe { cache.segments[slot].as_ready() } {
                if segment.work() <= left && allowed(pc, pc + segment.bytes) {
                    segment.execute(cpu);
                    if self.has_diagnostics() {
                        self.record_segment_work(
                            pc,
                            ExecKind::RegisterSegment,
                            segment.instructions(),
                        );
                    }
                    if BUILD_DIAGNOSTICS_V2 {
                        if let Some(d) = &self.diagnostics {
                            d.borrow_mut().segment_run(segment.work() as usize);
                        }
                    }
                    left -= segment.work();
                } else {
                    self.diagnostic_segment(if segment.work() > left { 1 } else { 2 });
                    break;
                }
            } else {
                break;
            }
            let next = cpu.rip;
            if option_env!("WIRE_X64_NO_LINKS").is_some() || left < 2 || next & !(PAGE - 1) != base
            {
                break;
            }
            let (linked_pc, linked_slot, linked_identity) = cache.links[slot].get();
            if linked_pc == next
                && linked_slot == u32::MAX
                && linked_identity == self.decode_epoch as u32
            {
                self.diagnostic_segment(15);
                self.diagnostic_request(6, next, false);
                break;
            }
            if linked_pc != next {
                self.diagnostic_segment(14);
            }
            let target = if linked_pc == next
                && linked_slot != u32::MAX
                && cache.slots[linked_slot as usize].pc.get() == next
                && cache.generations[linked_slot as usize].get().2 == linked_identity as u64
            {
                let ls = linked_slot as usize;
                let entry = &cache.slots[ls];
                (entry.validation_epoch.get() == self.decode_epoch
                    || self.refresh_translation(next, ls, entry))
                .then_some((ls, entry))
            } else {
                if linked_pc == next {
                    self.diagnostic_segment(16);
                }
                self.translation_lookup(next)
            };
            self.diagnostic_request(3, next, target.is_some());
            if target.is_some() {
                self.diagnostic_segment(13);
            }
            let Some((target, entry)) = target else {
                break;
            };
            // Promotion can evict the source into the victim store when both
            // entrances collide. Never attach its link to the replacement PC.
            let source_still_live = cache.slots[slot].pc.get() == pc
                && cache.generations[slot].get().2 == source_identity;
            if !entry.get_ir().is_some_and(|ir| ir.register_only()) {
                if source_still_live {
                    cache.links[slot].set((next, u32::MAX, self.decode_epoch as u32));
                }
                break;
            }
            if source_still_live {
                cache.links[slot].set((next, target as u32, cache.generations[target].get().2 as u32));
            }
            slot = target;
        }
        let work = cpu.work - before;
        self.record_executions(true, work);
        work != 0
    }
    // Former code pages remain excluded even while NX, so a successful store
    // cannot invalidate this sequence.
    #[inline(always)]
    pub(crate) fn owned_noncode_access(&self, address: u64, size: usize) -> bool {
        let base = address & !(PAGE - 1);
        let start = (address - base) as usize;
        if start + size <= 4096 {
            if self.write_tlb[Self::tlb_index(base)].get().base == base {
                return true;
            }
            return self.owned_noncode_access_slow(base);
        }
        false
    }
    #[inline(never)]
    fn owned_noncode_access_slow(&self, base: u64) -> bool {
        self.pages.get(&base).is_some_and(|p| p.generation == 0)
    }
    #[inline(never)]
    pub(crate) fn try_checked_segment(
        &mut self,
        cpu: &mut super::cpu::Cpu64,
        remaining: u64,
        mut allowed: impl FnMut(u64, u64) -> bool,
    ) -> Result<bool, String> {
        if option_env!("WIRE_X64_NO_SEGMENTS").is_some()
            || option_env!("WIRE_X64_NO_CHECKED_SEGMENTS").is_some()
            || remaining < 2
        {
            return Ok(false);
        }
        let pc = cpu.rip;
        let (seg_ptr, seg_bytes) = {
            let Some((slot, _)) = self.translation_kind(pc, 2) else {
                return Ok(false);
            };
            let cache = self.decoded.get().unwrap();
            let raw = cache.segments[slot].raw();
            if raw == SEG_UNBUILT || raw == SEG_SINGLE {
                let base = pc & !(PAGE - 1);
                let page = &self.pages[&base];
                let next_state = super::cpu::ir::CheckedSegment::lower(
                    &page.data[(pc - base) as usize..],
                    pc,
                    self.has_diagnostics(),
                )
                .map_or_else(SegmentState::no_checked, |s| {
                    SegmentState::checked(Box::new(s))
                });
                let is_no_checked = !next_state.is_checked();
                let old = cache.segments[slot].replace(next_state);
                drop(old);
                if is_no_checked {
                    let entry = &cache.slots[slot];
                    entry.set_ir(
                        entry
                            .get_ir()
                            .map(super::cpu::ir::ScalarIr::without_checked_segment),
                    );
                }
            }
            let p = SegmentState::checked_ptr_raw(cache.segments[slot].raw());
            if p.is_null() {
                return Ok(false);
            }
            (p, unsafe { (*p).bytes })
        }; // Release cache/page borrows before the checked writes.
        if !allowed(pc, pc + seg_bytes) {
            return Ok(false);
        }
        let before = cpu.work;
        // SAFETY: `CheckedSegment::execute` checks `owned_noncode_access` before
        // every store, so it never writes to a code page or invalidates `self.decoded`.
        let result = unsafe { (&*seg_ptr).execute(cpu, self, remaining) };
        let work = cpu.work - before;
        self.record_executions(true, work);
        if self.has_diagnostics() && work != 0 {
            let instructions = unsafe { (&*seg_ptr).instructions() };
            let count = (work as usize).min(instructions.len());
            self.record_segment_work(pc, ExecKind::CheckedSegment, &instructions[..count]);
        }
        if BUILD_DIAGNOSTICS_V2 && work != 0 {
            if let Some(d) = &self.diagnostics {
                d.borrow_mut().checked_segment_run(work as usize);
            }
        }
        result.map(|()| work != 0)
    }
    pub(crate) fn cache_instruction(&self, instruction: iced_x86::Instruction, bytes: &[u8]) {
        let base = instruction.ip() & !(PAGE - 1);
        let generation = self
            .pages
            .mark_cached(&base)
            .expect("checked owned AMD64 page")
            .generation;
        debug_assert!(generation != 0);
        let second_generation = if instruction.len() as u64 > PAGE - (instruction.ip() - base) {
            let second = self
                .pages
                .mark_cached(&(base + PAGE))
                .expect("checked owned AMD64 page")
                .generation;
            debug_assert!(second != 0);
            second
        } else {
            0
        };
        if let Some(d) = &self.diagnostics {
            d.borrow_mut().translated(
                instruction.ip(),
                (generation, second_generation),
                bytes,
                self.code_origin(instruction.ip()),
            );
        }
        let cache = self.decoded.get_or_init(|| TranslationCache {
            slots: (0..BUILD_SLOTS)
                .map(|_| TranslationSlot {
                    validation_epoch: Cell::new(0),
                    pc: Cell::new(u64::MAX),
                    ir: Cell::new(super::cpu::ir::ScalarIr::NONE),
                })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            instructions: (0..BUILD_SLOTS)
                .map(|_| Cell::new(iced_x86::Instruction::default()))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            generations: (0..BUILD_SLOTS)
                .map(|_| Cell::new((0, 0, 0)))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            segments: (0..BUILD_SLOTS)
                .map(|_| SegmentCell::unbuilt())
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            links: (0..BUILD_SLOTS)
                .map(|_| Cell::new(LINK_NONE))
                .collect::<Vec<_>>()
                .into_boxed_slice(),
            reuse: OnceCell::new(),
            order: if BUILD_FOUR_WAY {
                (0..4096)
                    .map(|_| Cell::new(0b11100100))
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            } else {
                Vec::new().into_boxed_slice()
            },
        });
        let slot = cache.replacement(instruction.ip());
        let entry = &cache.slots[slot];
        self.diagnostic_request(4, entry.pc.get(), false);
        cache.save(slot, self.decode_epoch, &self.pages, instruction.ip());
        let identity = cache.advance_identity(slot);
        entry.pc.set(instruction.ip());
        entry.validation_epoch.set(self.decode_epoch);
        cache.generations[slot].set((generation, second_generation, identity));
        let old = cache.segments[slot].replace(SegmentState::unbuilt());
        drop(old);
        cache.links[slot].set(LINK_NONE);
        cache.instructions[slot].set(instruction);
        let ir = super::cpu::ir::ScalarIr::lower(&instruction);
        entry.set_ir(ir);
        if let Some(stats) = &self.execution_stats {
            let mut value = stats.get();
            value.translations += 1;
            stats.set(value);
        }
    }
    pub fn available(&self, addr: u64, len: u64) -> bool {
        if !addr.is_multiple_of(PAGE) || len == 0 || !len.is_multiple_of(PAGE) {
            return false;
        }
        Self::range(addr, len as usize).is_ok_and(|range| self.free_range(range.start, range.end))
    }
    pub fn merge(&mut self, mut other: Memory) -> Result<(), String> {
        if !Self::commit_capacity(self.pages.len(), other.pages.len())
            || other
                .allocations
                .iter()
                .any(|(&base, allocation)| !self.free_range(base, allocation.end))
        {
            return Err("AMD64 image mapping overlaps or exceeds capacity".into());
        }
        let executable_changed = other.pages.values().any(|p| p.permissions & EXECUTE != 0);
        let other_flat = other.flat.clone();
        let self_flat = self.flat.clone();
        let mut buf = [0u8; 4096];
        let mut committed_flat = Vec::new();
        let mut migrated = Vec::with_capacity(other.pages.len());

        let result: Result<(), String> = (|| {
            for (address, mut page) in other.pages.into_entries() {
                page.generation = 0;
                let prot = page.protection.get();
                let fast_perm = Self::flat_perm_for_page(page.permissions, prot, 0);
                let host_perm = Self::flat_host_perm_for_page(page.permissions);
                if self_flat.as_ref().is_some_and(|a| a.contains_addr(address)) {
                    let dst_arena = self_flat.as_ref().unwrap();
                    dst_arena.commit_pages_with_host(address, PAGE, fast_perm, host_perm)?;
                    committed_flat.push(address);
                    if page.data.is_flat() {
                        let src_arena = other_flat
                            .as_ref()
                            .expect("flat PageData requires FlatArena");
                        src_arena.read_bytes_force(address, &mut buf)?;
                        if buf.iter().any(|&b| b != 0) {
                            dst_arena.write_bytes_force(address, &buf)?;
                        }
                    } else if page.data.is_allocated() {
                        dst_arena.write_bytes_force(address, &*page.data)?;
                    }
                    page.data = PageData::from_flat(dst_arena.page_ptr(address).unwrap());
                } else if page.data.is_flat() {
                    let src_arena = other_flat
                        .as_ref()
                        .expect("flat PageData requires FlatArena");
                    src_arena.read_bytes_force(address, &mut buf)?;
                    let mut sparse = PageData::new_zeroed();
                    if buf.iter().any(|&b| b != 0) {
                        let (ptr, _) = sparse.ensure_allocated();
                        unsafe {
                            std::ptr::copy_nonoverlapping(buf.as_ptr(), ptr, 4096);
                        }
                    }
                    page.data = sparse;
                }
                migrated.push((address, page));
            }
            Ok(())
        })();

        if let Err(err) = result {
            if let Some(dst_arena) = &self_flat {
                for addr in committed_flat {
                    let _ = dst_arena.decommit_pages(addr, PAGE);
                }
            }
            return Err(err);
        }

        for (address, page) in migrated {
            self.pages.insert(address, page);
        }
        self.page_addresses.append(&mut other.page_addresses);
        self.allocations.append(&mut other.allocations);
        self.invalidate_mapping_new_pages(executable_changed);
        Ok(())
    }
    #[inline(always)]
    fn range(addr: u64, len: usize) -> Result<std::ops::Range<u64>, String> {
        let end = addr
            .checked_add(len as u64)
            .ok_or("AMD64 address overflow")?;
        if addr >= USER_END || end > USER_END {
            return Err(format!("noncanonical/user address {addr:#x}"));
        }
        Ok(addr..end)
    }
    fn commit_capacity(used: usize, additional: usize) -> bool {
        let limit = (COMMIT_BYTE_LIMIT / PAGE) as usize;
        additional <= limit && used <= limit - additional
    }
    pub fn map(&mut self, addr: u64, len: u64, permissions: u8) -> Result<(), String> {
        if !addr.is_multiple_of(PAGE)
            || len == 0
            || !len.is_multiple_of(PAGE)
            || permissions & !7 != 0
        {
            return Err("invalid AMD64 mapping".into());
        }
        let range = Self::range(addr, usize::try_from(len).map_err(|_| "mapping too large")?)?;
        if len > MAPPING_BYTE_LIMIT
            || !Self::commit_capacity(self.pages.len(), (len / PAGE) as usize)
        {
            return Err("AMD64 mapping capacity exceeded".into());
        }
        if !self.free_range(range.start, range.end) {
            return Err("overlapping AMD64 mapping".into());
        }
        let protection = Self::windows_protection(permissions);
        if let Some((flat_start, flat_end)) = self.flat_intersect(range.start, range.end) {
            let arena = self.flat.as_ref().unwrap();
            let fast_perm = Self::flat_perm_for_page(permissions, protection, 0);
            let host_perm = Self::flat_host_perm_for_page(permissions);
            arena.commit_pages_with_host(
                flat_start,
                flat_end - flat_start,
                fast_perm,
                host_perm,
            )?;
        }
        for p in range.step_by(PAGE as usize) {
            let data = self.make_page_data(p);
            self.page_addresses.insert(p);
            self.pages.insert(
                p,
                Page {
                    data,
                    permissions,
                    protection: Cell::new(protection),
                    generation: 0,
                },
            );
        }
        self.allocations.insert(
            addr,
            Allocation {
                end: addr + len,
                protection,
                kind: crate::mem::MEM_PRIVATE,
                guest: false,
                protection_locked: false,
            },
        );
        self.invalidate_mapping_new_pages(permissions & EXECUTE != 0);
        Ok(())
    }
    pub fn map_image(&mut self, addr: u64, len: u64, permissions: u8) -> Result<(), String> {
        self.map(addr, len, permissions)?;
        self.allocations.get_mut(&addr).unwrap().kind = crate::mem::MEM_IMAGE;
        Ok(())
    }
    pub fn protect(&mut self, addr: u64, len: u64, permissions: u8) -> Result<(), String> {
        if !addr.is_multiple_of(PAGE)
            || !len.is_multiple_of(PAGE)
            || len == 0
            || permissions & !7 != 0
        {
            return Err("invalid AMD64 protection".into());
        }
        let range = Self::range(
            addr,
            usize::try_from(len).map_err(|_| "protection too large")?,
        )?;
        if range
            .clone()
            .step_by(PAGE as usize)
            .any(|p| !self.pages.contains_key(&p))
        {
            return Err("unmapped AMD64 protection".into());
        }
        let protection = Self::windows_protection(permissions);
        let inv_start = range.start;
        let inv_end = range.end;
        self.protect_flat_range(inv_start, inv_end, permissions, protection)?;
        let mut executable_changed = permissions & EXECUTE != 0;
        for p in range.step_by(PAGE as usize) {
            let page = self.pages.get_mut(&p).unwrap();
            executable_changed |= page.permissions & EXECUTE != 0;
            page.permissions = permissions;
            page.protection.set(protection);
        }
        self.invalidate_mapping_range(inv_start, inv_end, executable_changed);
        Ok(())
    }
    pub fn check(&self, addr: u64, len: usize, access: u8) -> Result<(), String> {
        let range = Self::range(addr, len)?;
        if range.is_empty() {
            return Ok(());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if start + len <= 4096 {
            if access == WRITE && self.write_tlb[Self::tlb_index(base)].get().base == base {
                return Ok(());
            }
            if access == READ && self.read_tlb[Self::tlb_index(base)].get().base == base {
                return Ok(());
            }
        }
        for p in (base..=(range.end - 1) & !(PAGE - 1)).step_by(PAGE as usize) {
            let page = self
                .pages
                .get(&p)
                .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
            Self::check_page(self.flat.as_deref(), page, p, addr, access)?;
        }
        Ok(())
    }
    #[inline(always)]
    fn check_page(
        flat: Option<&crate::ir::memory::FlatArena>,
        page: &Page,
        base: u64,
        address: u64,
        access: u8,
    ) -> Result<(), String> {
        if page.protection.get() & crate::mem::PAGE_GUARD != 0 {
            let cleared = page.protection.get() & !crate::mem::PAGE_GUARD;
            page.protection.set(cleared);
            if let Some(arena) = flat {
                if arena.contains_addr(base) {
                    arena.set_fast_perm_byte(
                        base,
                        Self::flat_perm_for_page(page.permissions, cleared, page.generation),
                    );
                }
            }
            return Err(format!("AMD64 guard-page fault at {base:#x}"));
        }
        if page.permissions & access != access {
            return Err(format!("AMD64 access {access} denied at {address:#x}"));
        }
        Ok(())
    }
    pub fn unmap(&mut self, addr: u64, len: u64) -> Result<(), String> {
        if !addr.is_multiple_of(PAGE) || len == 0 || !len.is_multiple_of(PAGE) {
            return Err("invalid AMD64 unmap".into());
        }
        let range = Self::range(addr, usize::try_from(len).map_err(|_| "unmap too large")?)?;
        if self
            .allocations
            .get(&addr)
            .is_none_or(|allocation| allocation.end != range.end || allocation.guest)
        {
            return Err("AMD64 runtime unmap must match its owned allocation".into());
        }
        if range
            .clone()
            .step_by(PAGE as usize)
            .any(|p| !self.pages.contains_key(&p))
        {
            return Err("unmapped AMD64 unmap".into());
        }
        let mut executable_changed = false;
        let inv_start = range.start;
        let inv_end = range.end;
        for p in range.step_by(PAGE as usize) {
            executable_changed |= self.pages.remove(&p).unwrap().permissions & EXECUTE != 0;
            self.page_addresses.remove(&p);
        }
        self.allocations.remove(&addr);
        if let Some((flat_start, flat_end)) = self.flat_intersect(inv_start, inv_end) {
            let arena = self.flat.as_ref().unwrap();
            let _ = arena.decommit_pages(flat_start, flat_end - flat_start);
        }
        self.invalidate_mapping_range(inv_start, inv_end, executable_changed);
        Ok(())
    }
    pub fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.read_access(addr, out, READ)
    }
    /// Diagnostic data read. Reject guarded/unreadable ranges without consuming
    /// their faults, changing guest state, or partially changing the output.
    pub fn observe(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        let range = Self::range(addr, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        for base in (addr & !(PAGE - 1)..=(range.end - 1) & !(PAGE - 1)).step_by(PAGE as usize) {
            let page = self
                .pages
                .get(&base)
                .ok_or_else(|| format!("unmapped AMD64 observation {addr:#x}"))?;
            if page.protection.get() & crate::mem::PAGE_GUARD != 0 {
                return Err(format!("guarded AMD64 observation at {base:#x}"));
            }
            if page.permissions & READ == 0 {
                return Err(format!("unreadable AMD64 observation at {addr:#x}"));
            }
        }
        let mut offset = 0;
        while offset < out.len() {
            let at = addr + offset as u64;
            let start = (at & (PAGE - 1)) as usize;
            let n = (4096 - start).min(out.len() - offset);
            out[offset..offset + n]
                .copy_from_slice(&self.pages[&(at & !(PAGE - 1))].data[start..start + n]);
            offset += n;
        }
        Ok(())
    }
    pub fn fetch(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        self.read_access(addr, out, EXECUTE)
    }
    #[inline(always)]
    fn refresh_read_tlb_if_allocated(&self, base: u64, ptr: *mut u8, was_zero: bool) {
        if was_zero {
            let idx = Self::tlb_index(base);
            if self.read_tlb[idx].get().base == base {
                self.read_tlb[idx].set(TlbEntry { base, ptr });
            }
        }
    }
    #[inline(always)]
    fn is_zero_int(size: usize, value: u64) -> bool {
        match size {
            1 => value as u8 == 0,
            2 => value as u16 == 0,
            4 => value as u32 == 0,
            _ => value == 0,
        }
    }
    fn read_access(&self, addr: u64, out: &mut [u8], access: u8) -> Result<(), String> {
        if BUILD_DIAGNOSTICS_V2 && access == READ {
            self.diagnostic_data(0, addr, out.len());
        }
        if out.is_empty() {
            Self::range(addr, 0)?;
            return Ok(());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if out.len() <= 4096 - start {
            if access == READ && !BUILD_DIAGNOSTICS_V2 {
                let e = self.read_tlb[Self::tlb_index(base)].get();
                if e.base == base {
                    unsafe {
                        std::ptr::copy_nonoverlapping(e.ptr.add(start), out.as_mut_ptr(), out.len());
                    }
                    return Ok(());
                }
            }
            Self::range(addr, out.len())?;
            let page = self
                .pages
                .get(&base)
                .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
            Self::check_page(self.flat.as_deref(), page, base, addr, access)?;
            if access == READ {
                self.read_tlb[Self::tlb_index(base)].set(TlbEntry {
                    base,
                    ptr: page.data.as_read_ptr() as *mut u8,
                });
            }
            out.copy_from_slice(&page.data[start..start + out.len()]);
            return Ok(());
        }
        Self::range(addr, out.len())?;
        self.check(addr, out.len(), access)?;
        let mut offset = 0;
        while offset < out.len() {
            let at = addr + offset as u64;
            let start = (at & (PAGE - 1)) as usize;
            let n = (4096 - start).min(out.len() - offset);
            out[offset..offset + n]
                .copy_from_slice(&self.pages[&(at & !(PAGE - 1))].data[start..start + n]);
            offset += n;
        }
        Ok(())
    }
    #[cold]
    #[inline(never)]
    fn write_code_bytes(
        page: &mut Page,
        cached: &Cell<bool>,
        diagnostics: Option<&RefCell<diagnostics::Diagnostics>>,
        base: u64,
        start: usize,
        bytes: &[u8],
    ) -> bool {
        let changed = page.data[start..start + bytes.len()] != *bytes;
        if let Some(d) = diagnostics {
            d.borrow_mut().write(base, changed);
        }
        if changed {
            let (ptr, _) = page.data.ensure_allocated();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(start), bytes.len());
            }
            // Skip decode_epoch bumps when bytes did not change or when no live
            // translation references this page since the last invalidation.
            return cached.get();
        }
        false
    }
    pub fn write(&mut self, addr: u64, bytes: &[u8]) -> Result<(), String> {
        if BUILD_DIAGNOSTICS_V2 {
            self.diagnostic_data(1, addr, bytes.len());
        }
        if bytes.is_empty() {
            Self::range(addr, 0)?;
            return Ok(());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if bytes.len() <= 4096 - start {
            if !BUILD_DIAGNOSTICS_V2 {
                let e = self.write_tlb[Self::tlb_index(base)].get();
                if e.base == base {
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), e.ptr.add(start), bytes.len());
                    }
                    return Ok(());
                }
            }
            Self::range(addr, bytes.len())?;
            let (page, cached) = self
                .pages
                .get_mut_cached(&base)
                .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
            Self::check_page(self.flat.as_deref(), page, base, addr, WRITE)?;
            if page.generation != 0 {
                let was_zero = !page.data.is_allocated();
                let need_invalidate = Self::write_code_bytes(
                    page,
                    cached,
                    self.diagnostics.as_ref(),
                    base,
                    start,
                    bytes,
                );
                let became_alloc = was_zero && page.data.is_allocated();
                let alloc_ptr = if became_alloc {
                    page.data.as_read_ptr() as *mut u8
                } else {
                    std::ptr::null_mut()
                };
                if need_invalidate {
                    let generation = self.invalidate_decode();
                    let (page, cached) = self.pages.get_mut_cached(&base).unwrap();
                    page.generation = generation;
                    cached.set(false);
                } else {
                    self.refresh_read_tlb_if_allocated(base, alloc_ptr, became_alloc);
                }
                return Ok(());
            }
            if !page.data.is_allocated() && bytes.iter().all(|&b| b == 0) {
                return Ok(());
            }
            let (ptr, was_zero) = page.data.ensure_allocated();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(start), bytes.len());
            }
            self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
            self.write_tlb[Self::tlb_index(base)].set(TlbEntry { base, ptr });
            return Ok(());
        }
        Self::range(addr, bytes.len())?;
        self.check(addr, bytes.len(), WRITE)?;
        let mut offset = 0;
        let mut dirty_pages = Vec::new();
        while offset < bytes.len() {
            let at = addr + offset as u64;
            let page_base = at & !(PAGE - 1);
            let start = (at - page_base) as usize;
            let n = (4096 - start).min(bytes.len() - offset);
            let src = &bytes[offset..offset + n];
            let (page, cached) = self.pages.get_mut_cached(&page_base).unwrap();
            let was_zero = !page.data.is_allocated();
            if page.generation != 0 {
                if Self::write_code_bytes(
                    page,
                    cached,
                    self.diagnostics.as_ref(),
                    page_base,
                    start,
                    src,
                ) {
                    dirty_pages.push(page_base);
                } else if was_zero && page.data.is_allocated() {
                    let ptr = page.data.as_read_ptr() as *mut u8;
                    let idx = Self::tlb_index(page_base);
                    if self.read_tlb[idx].get().base == page_base {
                        self.read_tlb[idx].set(TlbEntry {
                            base: page_base,
                            ptr,
                        });
                    }
                }
            } else if !was_zero || src.iter().any(|&b| b != 0) {
                let (ptr, became_alloc) = page.data.ensure_allocated();
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), ptr.add(start), n);
                }
                if became_alloc {
                    let idx = Self::tlb_index(page_base);
                    if self.read_tlb[idx].get().base == page_base {
                        self.read_tlb[idx].set(TlbEntry {
                            base: page_base,
                            ptr,
                        });
                    }
                }
            }
            offset += n;
        }
        if !dirty_pages.is_empty() {
            let generation = self.invalidate_decode();
            for page_base in dirty_pages {
                let (page, cached) = self.pages.get_mut_cached(&page_base).unwrap();
                page.generation = generation;
                cached.set(false);
            }
        }
        Ok(())
    }
    #[inline(always)]
    pub(crate) fn aot_epoch(&self) -> u64 {
        self.aot_mapping_epoch
    }
    #[inline(always)]
    pub(crate) fn jit_code_epoch(&self) -> u64 {
        self.decode_epoch
    }
    #[inline(always)]
    pub(crate) fn aot_inv_range(&self, epoch: u64) -> (u64, u64) {
        self.aot_inv_ring[(epoch as usize) & 15]
    }
    #[inline(always)]
    pub(crate) fn aot_entry_executable(&self, rip: u64) -> bool {
        let base = rip & !(PAGE - 1);
        self.pages.get(&base).is_some_and(|p| {
            p.permissions & EXECUTE != 0
                && p.permissions & WRITE == 0
                && p.protection.get() & crate::mem::PAGE_GUARD == 0
        })
    }
    /// Checked non-consuming read for the optional AOT hybrid backend.
    /// Returns `Some(page_host_ptr)` for single-page readable non-guarded
    /// accesses, `Some(null)` for multi-page reads, or `None` on fault/guard
    /// without mutating guard bits so the interpreter can raise the exact fault.
    pub(crate) fn aot_read_checked(&mut self, addr: u64, out: &mut [u8]) -> Option<*mut u8> {
        let range = Self::range(addr, out.len()).ok()?;
        if out.is_empty() {
            return Some(std::ptr::null_mut());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if out.len() <= 4096 - start {
            let page = self.pages.get_mut(&base)?;
            if page.protection.get() & crate::mem::PAGE_GUARD != 0 || page.permissions & READ == 0 {
                return None;
            }
            out.copy_from_slice(&page.data[start..start + out.len()]);
            if !page.data.is_allocated() {
                // Do not cache ZERO_PAGE in AOT's per-call read TLB (a later AOT
                // write to this page would allocate without invalidating rd_tlb).
                return Some(std::ptr::null_mut());
            }
            return Some(page.data.as_read_ptr() as *mut u8);
        }
        for p in (base..=(range.end - 1) & !(PAGE - 1)).step_by(PAGE as usize) {
            let page = self.pages.get(&p)?;
            if page.protection.get() & crate::mem::PAGE_GUARD != 0 || page.permissions & READ == 0 {
                return None;
            }
        }
        let mut offset = 0;
        while offset < out.len() {
            let at = addr + offset as u64;
            let s = (at & (PAGE - 1)) as usize;
            let n = (4096 - s).min(out.len() - offset);
            out[offset..offset + n]
                .copy_from_slice(&self.pages[&(at & !(PAGE - 1))].data[s..s + n]);
            offset += n;
        }
        Some(std::ptr::null_mut())
    }
    /// Checked non-consuming write for the optional AOT hybrid backend.
    /// Returns `Some(page_host_ptr)` only when the single-page target is a
    /// non-code (`generation == 0`), writable, non-guarded page suitable for
    /// caching in the per-call write TLB.
    pub(crate) fn aot_write_checked(&mut self, addr: u64, bytes: &[u8]) -> Option<*mut u8> {
        let range = Self::range(addr, bytes.len()).ok()?;
        if bytes.is_empty() {
            return Some(std::ptr::null_mut());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if bytes.len() <= 4096 - start {
            let page = self.pages.get_mut(&base)?;
            if page.protection.get() & crate::mem::PAGE_GUARD != 0 || page.permissions & WRITE == 0
            {
                return None;
            }
            if page.generation == 0 {
                if !page.data.is_allocated() && bytes.iter().all(|&b| b == 0) {
                    return Some(std::ptr::null_mut());
                }
                let (ptr, was_zero) = page.data.ensure_allocated();
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(start), bytes.len());
                }
                self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
                return Some(ptr);
            }
            self.write(addr, bytes).ok()?;
            return Some(std::ptr::null_mut());
        }
        for p in (base..=(range.end - 1) & !(PAGE - 1)).step_by(PAGE as usize) {
            let page = self.pages.get(&p)?;
            if page.protection.get() & crate::mem::PAGE_GUARD != 0 || page.permissions & WRITE == 0
            {
                return None;
            }
        }
        self.write(addr, bytes).ok()?;
        Some(std::ptr::null_mut())
    }
    /// Return true iff `[addr, addr + len)` is mapped, writable, non-guarded,
    /// and every touched page is non-code (`generation == 0`). Used by the
    /// unified `WireIR` backend so code-page / SMC / guard writes exit cleanly
    /// to `step_fallback` without mutating memory before the exit.
    pub(crate) fn aot_is_noncode_writable(&self, addr: u64, len: usize) -> bool {
        let Ok(range) = Self::range(addr, len) else {
            return false;
        };
        if len == 0 {
            return true;
        }
        let first = addr & !(PAGE - 1);
        let last = (range.end - 1) & !(PAGE - 1);
        for p in (first..=last).step_by(PAGE as usize) {
            let Some(page) = self.pages.get(&p) else {
                return false;
            };
            if page.protection.get() & crate::mem::PAGE_GUARD != 0
                || page.permissions & WRITE == 0
                || page.generation != 0
            {
                return false;
            }
        }
        true
    }
    /// Return a live host pointer for a single non-guarded page suitable for
    /// caching in `X64WireEngine`'s software TLB (`JitTlbSlot`).
    /// Never caches `PAGE_GUARD` pages, never caches `ZERO_PAGE`, and never
    /// caches executable/SMC pages (`generation != 0`) for writes.
    pub(crate) fn wire_tlb_page_ptr(&mut self, page_base: u64, write: bool) -> *mut u8 {
        let base = page_base & !(PAGE - 1);
        let Some(page) = self.pages.get_mut(&base) else {
            return std::ptr::null_mut();
        };
        if page.protection.get() & crate::mem::PAGE_GUARD != 0 {
            return std::ptr::null_mut();
        }
        if write {
            if page.permissions & WRITE == 0 || page.generation != 0 {
                return std::ptr::null_mut();
            }
        } else if page.permissions & READ == 0 {
            return std::ptr::null_mut();
        }
        let (ptr, was_zero) = page.data.ensure_allocated();
        self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
        ptr
    }
    #[inline(always)]
    pub(crate) fn read_tlb_ptr(&self) -> *const Cell<TlbEntry> {
        self.read_tlb.as_ptr()
    }
    #[inline(always)]
    pub(crate) fn write_tlb_ptr(&self) -> *const Cell<TlbEntry> {
        self.write_tlb.as_ptr()
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn read_int_checked_slow(&self, addr: u64, size: usize) -> Result<u64, String> {
        self.read_int(addr, size)
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn read16_checked_slow(&self, addr: u64) -> Result<[u8; 16], String> {
        let mut out = [0u8; 16];
        self.read(addr, &mut out)?;
        Ok(out)
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn write16_noncode_slow(&mut self, addr: u64, val: &[u8; 16]) -> NoncodeStoreResult {
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if 16 > 4096 - start || Self::range(addr, 16).is_err() {
            return NoncodeStoreResult::Bail;
        }
        self.diagnostic_data(3, addr, 16);
        let Some(page) = self.pages.get_mut(&base) else {
            return NoncodeStoreResult::Bail;
        };
        if page.generation != 0 {
            return NoncodeStoreResult::Bail;
        }
        if let Err(e) = Self::check_page(self.flat.as_deref(), page, base, addr, WRITE) {
            return NoncodeStoreResult::Fault(e);
        }
        if !page.data.is_allocated() && *val == [0u8; 16] {
            return NoncodeStoreResult::Ok;
        }
        let (ptr, was_zero) = page.data.ensure_allocated();
        unsafe {
            std::ptr::copy_nonoverlapping(val.as_ptr(), ptr.add(start), 16);
        }
        if !BUILD_DIAGNOSTICS_V2 {
            self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
            self.write_tlb[Self::tlb_index(base)].set(TlbEntry { base, ptr });
        }
        NoncodeStoreResult::Ok
    }
    /// Single-lookup noncode store slow path for CheckedSegment.
    /// Returns `Bail` (without mutating memory or guard bits) for cross-page,
    /// unmapped, noncanonical, or code/formerly-code pages; returns `Fault` for
    /// mapped noncode pages whose write/guard check fails; otherwise writes and
    /// populates `write_tlb`.
    #[cold]
    #[inline(never)]
    pub(crate) fn write_int_noncode_slow(
        &mut self,
        addr: u64,
        size: usize,
        value: u64,
    ) -> NoncodeStoreResult {
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if size > 4096 - start || Self::range(addr, size).is_err() {
            return NoncodeStoreResult::Bail;
        }
        self.diagnostic_data(3, addr, size);
        let Some(page) = self.pages.get_mut(&base) else {
            return NoncodeStoreResult::Bail;
        };
        if page.generation != 0 {
            return NoncodeStoreResult::Bail;
        }
        if let Err(e) = Self::check_page(self.flat.as_deref(), page, base, addr, WRITE) {
            return NoncodeStoreResult::Fault(e);
        }
        if !page.data.is_allocated() && Self::is_zero_int(size, value) {
            return NoncodeStoreResult::Ok;
        }
        let (ptr, was_zero) = page.data.ensure_allocated();
        unsafe {
            let p = ptr.add(start);
            match size {
                1 => *p = value as u8,
                2 => (p as *mut u16).write_unaligned((value as u16).to_le()),
                4 => (p as *mut u32).write_unaligned((value as u32).to_le()),
                8 => (p as *mut u64).write_unaligned(value.to_le()),
                _ => unreachable!(),
            }
        }
        if !BUILD_DIAGNOSTICS_V2 {
            self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
            self.write_tlb[Self::tlb_index(base)].set(TlbEntry { base, ptr });
        }
        NoncodeStoreResult::Ok
    }
    #[cold]
    #[inline(never)]
    pub(crate) fn modify_int_noncode_slow(
        &mut self,
        addr: u64,
        size: usize,
        update: impl FnOnce(u64) -> u64,
    ) -> NoncodeStoreResult {
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if option_env!("WIRE_X64_NO_RMW").is_some()
            || size > 4096 - start
            || Self::range(addr, size).is_err()
        {
            return NoncodeStoreResult::Bail;
        }
        self.diagnostic_data(4, addr, size);
        let Some(page) = self.pages.get_mut(&base) else {
            return NoncodeStoreResult::Bail;
        };
        if page.generation != 0 {
            return NoncodeStoreResult::Bail;
        }
        if let Err(e) = Self::check_page(self.flat.as_deref(), page, base, addr, READ) {
            return NoncodeStoreResult::Fault(e);
        }
        let old = match size {
            1 => page.data[start] as u64,
            2 => u16::from_le_bytes(page.data[start..start + 2].try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(page.data[start..start + 4].try_into().unwrap()) as u64,
            8 => u64::from_le_bytes(page.data[start..start + 8].try_into().unwrap()),
            _ => unreachable!(),
        };
        let value = update(old);
        if let Err(e) = Self::check_page(self.flat.as_deref(), page, base, addr, WRITE) {
            return NoncodeStoreResult::Fault(e);
        }
        if !page.data.is_allocated() && Self::is_zero_int(size, value) {
            if !BUILD_DIAGNOSTICS_V2 {
                self.read_tlb[Self::tlb_index(base)].set(TlbEntry {
                    base,
                    ptr: page.data.as_read_ptr() as *mut u8,
                });
            }
            return NoncodeStoreResult::Ok;
        }
        let (ptr, _) = page.data.ensure_allocated();
        unsafe {
            let p = ptr.add(start);
            match size {
                1 => *p = value as u8,
                2 => (p as *mut u16).write_unaligned((value as u16).to_le()),
                4 => (p as *mut u32).write_unaligned((value as u32).to_le()),
                8 => (p as *mut u64).write_unaligned(value.to_le()),
                _ => unreachable!(),
            }
        }
        if !BUILD_DIAGNOSTICS_V2 {
            let idx = Self::tlb_index(base);
            self.read_tlb[idx].set(TlbEntry { base, ptr });
            self.write_tlb[idx].set(TlbEntry { base, ptr });
        }
        NoncodeStoreResult::Ok
    }
    #[inline(always)]
    pub fn read_int(&self, addr: u64, size: usize) -> Result<u64, String> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err("invalid AMD64 scalar width".into());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if size <= 4096 - start {
            if !BUILD_DIAGNOSTICS_V2 {
                let e = self.read_tlb[Self::tlb_index(base)].get();
                if e.base == base {
                    let p = unsafe { e.ptr.add(start) };
                    return Ok(match size {
                        1 => unsafe { *p as u64 },
                        2 => unsafe { (p as *const u16).read_unaligned().to_le() as u64 },
                        4 => unsafe { (p as *const u32).read_unaligned().to_le() as u64 },
                        8 => unsafe { (p as *const u64).read_unaligned().to_le() },
                        _ => unreachable!(),
                    });
                }
            }
            return self.read_int_slow(addr, base, start, size);
        }
        let mut bytes = [0; 8];
        self.read(addr, &mut bytes[..size])?;
        Ok(u64::from_le_bytes(bytes))
    }
    #[inline(never)]
    fn read_int_slow(&self, addr: u64, base: u64, start: usize, size: usize) -> Result<u64, String> {
        Self::range(addr, size)?;
        self.diagnostic_data(2, addr, size);
        let page = self
            .pages
            .get(&base)
            .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
        Self::check_page(self.flat.as_deref(), page, base, addr, READ)?;
        let ptr = page.data.as_read_ptr() as *mut u8;
        self.read_tlb[Self::tlb_index(base)].set(TlbEntry { base, ptr });
        Ok(match size {
            1 => page.data[start] as u64,
            2 => u16::from_le_bytes(page.data[start..start + 2].try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(page.data[start..start + 4].try_into().unwrap()) as u64,
            8 => u64::from_le_bytes(page.data[start..start + 8].try_into().unwrap()),
            _ => unreachable!(),
        })
    }
    /// Reuse one owned page lookup while preserving read-before-write checks.
    /// A crossing access retains the original checked all-or-nothing write.
    #[inline(always)]
    pub(crate) fn modify_int(
        &mut self,
        addr: u64,
        size: usize,
        update: impl FnOnce(u64) -> u64,
    ) -> Result<(), String> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err("invalid AMD64 scalar width".into());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if option_env!("WIRE_X64_NO_RMW").is_some() || size > 4096 - start {
            Self::range(addr, size)?;
            let value = self.read_int(addr, size)?;
            return self.write_int(addr, size, update(value));
        }
        if !BUILD_DIAGNOSTICS_V2 {
            let idx = Self::tlb_index(base);
            let we = self.write_tlb[idx].get();
            if we.base == base && self.read_tlb[idx].get().base == base {
                let p = unsafe { we.ptr.add(start) };
                let value = match size {
                    1 => unsafe { *p as u64 },
                    2 => unsafe { (p as *const u16).read_unaligned().to_le() as u64 },
                    4 => unsafe { (p as *const u32).read_unaligned().to_le() as u64 },
                    _ => unsafe { (p as *const u64).read_unaligned().to_le() },
                };
                let result = update(value);
                match size {
                    1 => unsafe { *p = result as u8 },
                    2 => unsafe { (p as *mut u16).write_unaligned((result as u16).to_le()) },
                    4 => unsafe { (p as *mut u32).write_unaligned((result as u32).to_le()) },
                    _ => unsafe { (p as *mut u64).write_unaligned(result.to_le()) },
                }
                return Ok(());
            }
        }
        Self::range(addr, size)?;
        self.diagnostic_data(4, addr, size);
        let (page, cached) = self
            .pages
            .get_mut_cached(&base)
            .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
        Self::check_page(self.flat.as_deref(), page, base, addr, READ)?;
        let value = match size {
            1 => page.data[start] as u64,
            2 => u16::from_le_bytes(page.data[start..start + 2].try_into().unwrap()) as u64,
            4 => u32::from_le_bytes(page.data[start..start + 4].try_into().unwrap()) as u64,
            _ => u64::from_le_bytes(page.data[start..start + 8].try_into().unwrap()),
        };
        let result = update(value);
        Self::check_page(self.flat.as_deref(), page, base, addr, WRITE)?;
        if page.generation != 0 {
            let was_zero = !page.data.is_allocated();
            let bytes = result.to_le_bytes();
            let need_invalidate = Self::write_code_bytes(
                page,
                cached,
                self.diagnostics.as_ref(),
                base,
                start,
                &bytes[..size],
            );
            let became_alloc = was_zero && page.data.is_allocated();
            let alloc_ptr = if became_alloc {
                page.data.as_read_ptr() as *mut u8
            } else {
                std::ptr::null_mut()
            };
            if need_invalidate {
                let generation = self.invalidate_decode();
                let (page, cached) = self.pages.get_mut_cached(&base).unwrap();
                page.generation = generation;
                cached.set(false);
            } else {
                self.refresh_read_tlb_if_allocated(base, alloc_ptr, became_alloc);
            }
            return Ok(());
        }
        if !page.data.is_allocated() && Self::is_zero_int(size, result) {
            self.read_tlb[Self::tlb_index(base)].set(TlbEntry {
                base,
                ptr: page.data.as_read_ptr() as *mut u8,
            });
            return Ok(());
        }
        let (ptr, _) = page.data.ensure_allocated();
        unsafe {
            let p = ptr.add(start);
            match size {
                1 => *p = result as u8,
                2 => (p as *mut u16).write_unaligned((result as u16).to_le()),
                4 => (p as *mut u32).write_unaligned((result as u32).to_le()),
                8 => (p as *mut u64).write_unaligned(result.to_le()),
                _ => unreachable!(),
            }
        }
        let idx = Self::tlb_index(base);
        self.read_tlb[idx].set(TlbEntry { base, ptr });
        self.write_tlb[idx].set(TlbEntry { base, ptr });
        Ok(())
    }
    #[inline(always)]
    pub fn write_int(&mut self, addr: u64, size: usize, value: u64) -> Result<(), String> {
        if !matches!(size, 1 | 2 | 4 | 8) {
            return Err("invalid AMD64 scalar width".into());
        }
        let base = addr & !(PAGE - 1);
        let start = (addr - base) as usize;
        if size <= 4096 - start {
            if !BUILD_DIAGNOSTICS_V2 {
                let e = self.write_tlb[Self::tlb_index(base)].get();
                if e.base == base {
                    let p = unsafe { e.ptr.add(start) };
                    match size {
                        1 => unsafe { *p = value as u8 },
                        2 => unsafe { (p as *mut u16).write_unaligned((value as u16).to_le()) },
                        4 => unsafe { (p as *mut u32).write_unaligned((value as u32).to_le()) },
                        8 => unsafe { (p as *mut u64).write_unaligned(value.to_le()) },
                        _ => unreachable!(),
                    }
                    return Ok(());
                }
            }
            return self.write_int_slow(addr, base, start, size, value);
        }
        Self::range(addr, size)?;
        self.write(addr, &value.to_le_bytes()[..size])
    }
    #[inline(never)]
    fn write_int_slow(
        &mut self,
        addr: u64,
        base: u64,
        start: usize,
        size: usize,
        value: u64,
    ) -> Result<(), String> {
        Self::range(addr, size)?;
        self.diagnostic_data(3, addr, size);
        let (page, cached) = self
            .pages
            .get_mut_cached(&base)
            .ok_or_else(|| format!("unmapped AMD64 address {addr:#x}"))?;
        Self::check_page(self.flat.as_deref(), page, base, addr, WRITE)?;
        if page.generation != 0 {
            let was_zero = !page.data.is_allocated();
            let bytes = value.to_le_bytes();
            let need_invalidate = Self::write_code_bytes(
                page,
                cached,
                self.diagnostics.as_ref(),
                base,
                start,
                &bytes[..size],
            );
            let became_alloc = was_zero && page.data.is_allocated();
            let alloc_ptr = if became_alloc {
                page.data.as_read_ptr() as *mut u8
            } else {
                std::ptr::null_mut()
            };
            if need_invalidate {
                let generation = self.invalidate_decode();
                let (page, cached) = self.pages.get_mut_cached(&base).unwrap();
                page.generation = generation;
                cached.set(false);
            } else {
                self.refresh_read_tlb_if_allocated(base, alloc_ptr, became_alloc);
            }
            return Ok(());
        }
        if !page.data.is_allocated() && Self::is_zero_int(size, value) {
            return Ok(());
        }
        let (ptr, was_zero) = page.data.ensure_allocated();
        unsafe {
            let p = ptr.add(start);
            match size {
                1 => *p = value as u8,
                2 => (p as *mut u16).write_unaligned((value as u16).to_le()),
                4 => (p as *mut u32).write_unaligned((value as u32).to_le()),
                8 => (p as *mut u64).write_unaligned(value.to_le()),
                _ => unreachable!(),
            }
        }
        self.refresh_read_tlb_if_allocated(base, ptr, was_zero);
        self.write_tlb[Self::tlb_index(base)].set(TlbEntry { base, ptr });
        Ok(())
    }
    /// Only forward, non-overlapping, single-page strings on ordinary data.
    /// Probes consume no guard and report no speculative fault. The caller
    /// falls back to one checked element whenever a proof is unavailable.
    pub(crate) fn try_string_chunk(
        &mut self,
        dest: u64,
        source: Option<u64>,
        size: usize,
        count: u64,
        value: u64,
    ) -> Result<Option<u64>, String> {
        let boundary = |at: u64| (PAGE - (at & (PAGE - 1))) / size as u64;
        let mut count = count.min(64).min(boundary(dest));
        if let Some(at) = source {
            count = count.min(boundary(at));
        }
        if count < 2 {
            return Ok(None);
        }
        let len = count as usize * size;
        if Self::range(dest, len).is_err() {
            return Ok(None);
        }
        let Some(page) = self.pages.get(&(dest & !(PAGE - 1))) else {
            return Ok(None);
        };
        if page.permissions & WRITE == 0
            || page.generation != 0
            || page.protection.get() & crate::mem::PAGE_GUARD != 0
        {
            return Ok(None);
        }
        if let Some(at) = source {
            if Self::range(at, len).is_err() || (dest < at + len as u64 && at < dest + len as u64) {
                return Ok(None);
            }
            let Some(page) = self.pages.get(&(at & !(PAGE - 1))) else {
                return Ok(None);
            };
            if page.permissions & READ == 0 || page.protection.get() & crate::mem::PAGE_GUARD != 0 {
                return Ok(None);
            }
        }
        let mut bytes = [0; 512];
        if let Some(at) = source {
            self.read(at, &mut bytes[..len])?;
        } else {
            for element in bytes[..len].chunks_exact_mut(size) {
                element.copy_from_slice(&value.to_le_bytes()[..size]);
            }
        }
        self.write(dest, &bytes[..len])?;
        Ok(Some(count))
    }
}

#[cfg(test)]
mod generation_tests {
    use super::*;
    use crate::x64::cpu::Cpu64;
    #[test]
    fn committed_capacity_rejects_overflow_and_oversized_mappings_without_partial_state() {
        let pages = (COMMIT_BYTE_LIMIT / PAGE) as usize;
        assert!(Memory::commit_capacity(pages, 0));
        assert!(Memory::commit_capacity(pages - 1, 1));
        assert!(!Memory::commit_capacity(pages, 1));
        assert!(!Memory::commit_capacity(usize::MAX, 1));
        assert!(!Memory::commit_capacity(1, usize::MAX));
        let mut mem = Memory::default();
        let base = 0x600000000;
        let span = MAPPING_BYTE_LIMIT + PAGE;
        let status = mem.memory_status();
        assert!(mem.map(base, span, READ | WRITE).is_err());
        assert_eq!(mem.virtual_alloc(base, span, 0x3000, 4), Err(8));
        assert_eq!(mem.memory_status(), status);
        assert!(mem.available(base, span));
        assert!(mem.read_int(base, 1).is_err());
    }
    #[test]
    fn generation_wrap_discards_every_translation_and_segment() {
        let pc = 0x140000000;
        let mut mem = Memory::default();
        mem.map(pc, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(pc, &[0xb8, 1, 0, 0, 0, 0x90]).unwrap();
        let mut cpu = Cpu64::new(pc, 0);
        cpu.step_with_budget(&mut mem, 2).unwrap();
        cpu.rip = pc;
        cpu.step_with_budget(&mut mem, 2).unwrap();
        mem.enable_execution_stats();
        mem.decode_epoch = u64::MAX;
        mem.write(pc + 1, &[2]).unwrap();
        assert_eq!(mem.decode_epoch, 1);
        assert!(mem.decoded.get().is_none());
        assert!(mem.pages.values().all(|p| p.generation != 0));
        assert!(mem
            .pages
            .entries_mut_cached()
            .all(|(_, _, cached)| !cached.get()));
        // Cached flags were cleared by wrap-around: writing before executing does
        // not bump decode_epoch again until the page is actually re-cached.
        let before_invalidations = mem.execution_stats().unwrap().invalidations;
        mem.write(pc + 1, &[3]).unwrap();
        assert_eq!(mem.decode_epoch, 1);
        assert_eq!(
            mem.execution_stats().unwrap().invalidations,
            before_invalidations
        );
        cpu.rip = pc;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 3);
        mem.write(pc + 1, &[4]).unwrap();
        assert_eq!(mem.decode_epoch, 2);
        assert_eq!(
            mem.execution_stats().unwrap().invalidations,
            before_invalidations + 1
        );
        cpu.rip = pc;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 4);
    }
    #[test]
    fn modify_int_burst_and_unchanged_writes_follow_cached_flag() {
        let pc = 0x140000000;
        let mut mem = Memory::default();
        mem.map(pc, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(pc, &[0xb8, 1, 0, 0, 0]).unwrap();
        mem.enable_execution_stats();
        let mut cpu = Cpu64::new(pc, 0);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 1);
        mem.modify_int(pc + 1, 4, |v| v).unwrap();
        assert_eq!(mem.execution_stats().unwrap().invalidations, 0);
        mem.modify_int(pc + 1, 4, |v| v + 1).unwrap();
        mem.modify_int(pc + 1, 4, |v| v + 1).unwrap();
        mem.modify_int(pc + 1, 4, |v| v + 1).unwrap();
        assert_eq!(mem.execution_stats().unwrap().invalidations, 1);
        cpu.rip = pc;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 4);
    }
    #[test]
    fn reused_rmw_page_lookup_keeps_read_write_guard_and_cross_page_fault_order() {
        let base = 0x200000000;
        for first in [1, 2, 4, 0x104, 0x20, 0x40] {
            for second in [1, 2, 4, 0x104, 0x20, 0x40] {
                for size in [1, 2, 4, 8] {
                    for offset in [0, 4096 - size, 4095] {
                        let setup = || {
                            let mut m = Memory::default();
                            m.map(base, 8192, READ | WRITE).unwrap();
                            m.write(base, &[0x55; 8192]).unwrap();
                            m.virtual_protect(base, 4096, first).unwrap();
                            m.virtual_protect(base + 4096, 4096, second).unwrap();
                            m
                        };
                        let mut fast = setup();
                        let mut slow = setup();
                        let called = Cell::new(false);
                        let result = fast.modify_int(base + offset as u64, size, |v| {
                            called.set(true);
                            v.wrapping_add(0x123456789)
                        });
                        let read = slow.read_int(base + offset as u64, size);
                        let read_ok = read.is_ok();
                        let expected = read.and_then(|v| {
                            slow.write_int(base + offset as u64, size, v.wrapping_add(0x123456789))
                        });
                        assert_eq!(
                            result, expected,
                            "offset={offset} size={size} protect={first:x}/{second:x}"
                        );
                        assert_eq!(called.get(), read_ok);
                        for at in [base, base + PAGE] {
                            let a = &fast.pages[&at];
                            let b = &slow.pages[&at];
                            assert_eq!(a.data, b.data);
                            assert_eq!(a.protection.get(), b.protection.get());
                            assert_eq!(a.generation, b.generation);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    use crate::x64::cpu::Cpu64;
    const PC: u64 = 0x140002000;
    #[test]
    fn twenty_colliding_entrances_reuse_translation_without_skipping_live_guards_or_changes() {
        let other = PC + 0x20002;
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.map(other & !(PAGE - 1), PAGE, READ | WRITE | EXECUTE)
            .unwrap();
        for base in [PC, other] {
            mem.write(base, &[0x48, 0x83, 0xc0, 1].repeat(10)).unwrap();
        }
        mem.enable_execution_stats();
        let mut cpu = Cpu64::new(PC, 0);
        for _ in 0..1000 {
            for n in 0..10 {
                for base in [PC, other] {
                    cpu.rip = base + n * 4;
                    cpu.step(&mut mem).unwrap();
                }
            }
        }
        assert_eq!(cpu.regs[0], 20000);
        assert_eq!(cpu.retired, 20000);
        if BUILD_REUSE {
            assert_eq!(mem.execution_stats().unwrap().translations, 20);
        }
        mem.virtual_protect(PC, PAGE, 0x140).unwrap();
        cpu.rip = PC;
        let before = cpu.clone();
        assert!(cpu.step(&mut mem).unwrap_err().contains("guard"));
        assert_eq!(cpu, before);
        cpu.step(&mut mem).unwrap();
        mem.virtual_protect(PC, PAGE, 0x40).unwrap();
        mem.write(PC + 3, &[2]).unwrap();
        cpu.rip = PC;
        let value = cpu.regs[0];
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], value + 2);
        mem.unmap(PC, PAGE).unwrap();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(PC, &[0x48, 0x83, 0xc0, 3]).unwrap();
        cpu.rip = PC;
        let value = cpu.regs[0];
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], value + 3);
    }
    #[test]
    fn victim_reuse_validates_second_code_page_and_retains_checked_fallback_descriptors() {
        let a = PC + PAGE - 2;
        let b = a + 0x20002;
        let mut mem = Memory::default();
        mem.map(PC, PAGE * 2, READ | WRITE | EXECUTE).unwrap();
        mem.map(b & !(PAGE - 1), PAGE, READ | WRITE | EXECUTE)
            .unwrap();
        mem.write(a, &[0x48, 0x89, 0xd8]).unwrap();
        mem.write(b, &[0x48, 0x89, 0xd8]).unwrap();
        mem.enable_execution_stats();
        let mut cpu = Cpu64::new(a, 0);
        cpu.regs[3] = 17;
        for _ in 0..10 {
            for pc in [a, b] {
                cpu.rip = pc;
                cpu.step(&mut mem).unwrap();
                assert_eq!(cpu.regs[0], 17);
            }
        }
        if BUILD_REUSE {
            assert_eq!(mem.execution_stats().unwrap().translations, 2);
        }
        mem.virtual_protect(PC + PAGE, PAGE, 0x140).unwrap();
        cpu.rip = a;
        let before = cpu.clone();
        assert!(cpu.step(&mut mem).unwrap_err().contains("guard"));
        assert_eq!(cpu, before);
        mem.virtual_protect(PC + PAGE, PAGE, 0x40).unwrap();
        mem.write(PC + PAGE, &[0xc8]).unwrap();
        cpu.regs[1] = 29;
        cpu.rip = a;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 29);
        mem.write(a, &[0x0f, 0xa2]).unwrap();
        mem.write(b, &[0x0f, 0xa2]).unwrap();
        let before = mem.execution_stats().unwrap().translations;
        for _ in 0..10 {
            for pc in [a, b] {
                cpu.rip = pc;
                cpu.regs[0] = 0;
                cpu.step(&mut mem).unwrap();
                assert_eq!(cpu.regs[3], u32::from_le_bytes(*b"Wire") as u64);
            }
        }
        if BUILD_REUSE {
            assert_eq!(mem.execution_stats().unwrap().translations - before, 2);
        }
    }
    #[test]
    fn link_identity_wrap_clears_live_and_saved_handles() {
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(PC, &[0x90]).unwrap();
        let cpu = Cpu64::new(PC, 0);
        cpu.decode(&mem).unwrap();
        let cache = mem.decoded.get().unwrap();
        let slot = cache.find(PC).unwrap();
        let (g, g2, _) = cache.generations[slot].get();
        cache.generations[slot].set((g, g2, u32::MAX as u64));
        cache.links[slot].set((PC, slot as u32, 1));
        cache.save(slot, mem.decode_epoch, &mem.pages, u64::MAX);
        assert_eq!(cache.advance_identity(slot), 1);
        assert!(cache.links.iter().all(|l| l.get() == LINK_NONE));
        if let Some(reuse) = cache.reuse.get() {
            assert!(reuse
                .borrow()
                .iter()
                .flatten()
                .flatten()
                .all(|s| s.link == LINK_NONE));
        }
    }
    #[test]
    fn save_skips_stale_entries_and_two_way_victim_retains_colliding_pair() {
        let mut mem = Memory::default();
        mem.map(PC, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(PC, &[0x90]).unwrap();
        let target_bucket = TranslationCache::reuse_hash(PC);
        let mut colliding = vec![PC];
        let mut probe = PC + 1;
        while colliding.len() < 3 {
            if TranslationCache::reuse_hash(probe) == target_bucket
                && colliding.iter().all(|&p| {
                    (TranslationCache::hash(p) & (BUILD_SLOTS - 1))
                        != (TranslationCache::hash(probe) & (BUILD_SLOTS - 1))
                })
            {
                let page = probe & !(PAGE - 1);
                if !mem.pages.contains_key(&page) {
                    mem.map(page, PAGE, READ | WRITE | EXECUTE).unwrap();
                }
                mem.write(probe, &[0x90]).unwrap();
                colliding.push(probe);
            }
            probe += 1;
        }
        let mut cpu = Cpu64::new(colliding[0], 0);
        for &pc in &colliding {
            cpu.rip = pc;
            cpu.decode(&mem).unwrap();
        }
        let cache = mem.decoded.get().unwrap();
        let s0 = cache.find(colliding[0]).unwrap();
        let s1 = cache.find(colliding[1]).unwrap();
        let s2 = cache.find(colliding[2]).unwrap();
        cache.save(s0, mem.decode_epoch, &mem.pages, u64::MAX);
        cache.save(s1, mem.decode_epoch, &mem.pages, u64::MAX);
        {
            let reuse = cache.reuse.get().unwrap().borrow();
            let pcs: Vec<Option<u64>> = reuse[target_bucket]
                .iter()
                .map(|o| o.as_ref().map(|s| s.pc))
                .collect();
            assert_eq!(pcs, vec![Some(colliding[1]), Some(colliding[0])]);
        }
        // Third colliding entry evicts LRU (colliding[0]) and keeps MRU (colliding[1]).
        cache.save(s2, mem.decode_epoch, &mem.pages, u64::MAX);
        {
            let reuse = cache.reuse.get().unwrap().borrow();
            let pcs: Vec<Option<u64>> = reuse[target_bucket]
                .iter()
                .map(|o| o.as_ref().map(|s| s.pc))
                .collect();
            assert_eq!(pcs, vec![Some(colliding[2]), Some(colliding[1])]);
        }
        // Invalidate PC's page and save a stale slot: it must not overwrite live victims.
        let dead_pc = colliding[0];
        let dead_slot = cache.find(dead_pc).unwrap();
        let old_epoch = mem.decode_epoch;
        mem.write(dead_pc, &[0xc3]).unwrap();
        assert!(mem.decode_epoch > old_epoch);
        let cache = mem.decoded.get().unwrap();
        cache.save(dead_slot, mem.decode_epoch, &mem.pages, u64::MAX);
        let reuse = cache.reuse.get().unwrap().borrow();
        let pcs: Vec<Option<u64>> = reuse[target_bucket]
            .iter()
            .map(|o| o.as_ref().map(|s| s.pc))
            .collect();
        assert_eq!(pcs, vec![Some(colliding[2]), Some(colliding[1])]);
    }
    #[test]
    fn lazy_zero_pages_elide_zero_writes_and_refresh_read_tlb() {
        let mut mem = Memory::default();
        let base = 0x5_0000_0000;
        let code_base = 0x5_0001_0000;
        let multi_base = 0x5_0002_0000;
        mem.map(base, PAGE, READ | WRITE).unwrap();
        mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.map(multi_base, PAGE * 2, READ | WRITE).unwrap();

        // Untouched page starts unallocated; reading populates read_tlb with ZERO_PAGE.
        assert!(!mem.pages.get(&base).unwrap().data.is_allocated());
        assert_eq!(mem.read_int(base + 16, 8).unwrap(), 0);
        assert!(!mem.pages.get(&base).unwrap().data.is_allocated());
        assert_eq!(
            mem.read_tlb[Memory::tlb_index(base)].get().base,
            base
        );
        assert_eq!(
            mem.read_tlb[Memory::tlb_index(base)].get().ptr as *const u8,
            ZERO_PAGE.as_ptr()
        );
        assert_ne!(
            mem.write_tlb[Memory::tlb_index(base)].get().base,
            base
        );

        // Zero writes (including truncated upper bits) do not allocate or populate write_tlb.
        mem.write(base + 8, &[0u8; 32]).unwrap();
        mem.write_int(base + 16, 1, 0x100).unwrap();
        mem.write_int(base + 16, 4, 0x1_0000_0000).unwrap();
        assert!(matches!(
            mem.write_int_noncode_slow(base + 24, 2, 0x1_0000),
            NoncodeStoreResult::Ok
        ));
        assert!(matches!(
            mem.write16_noncode_slow(base + 32, &[0u8; 16]),
            NoncodeStoreResult::Ok
        ));
        mem.modify_int(base + 48, 8, |v| v).unwrap();
        assert!(matches!(
            mem.modify_int_noncode_slow(base + 56, 4, |v| v),
            NoncodeStoreResult::Ok
        ));
        assert!(!mem.pages.get(&base).unwrap().data.is_allocated());
        assert_ne!(
            mem.write_tlb[Memory::tlb_index(base)].get().base,
            base
        );

        // Non-zero write allocates AND refreshes read_tlb so the next read sees the new bytes.
        mem.write_int(base + 16, 8, 0x1122_3344_5566_7788).unwrap();
        assert!(mem.pages.get(&base).unwrap().data.is_allocated());
        assert_ne!(
            mem.read_tlb[Memory::tlb_index(base)].get().ptr as *const u8,
            ZERO_PAGE.as_ptr()
        );
        assert_eq!(mem.read_int(base + 16, 8).unwrap(), 0x1122_3344_5566_7788);
        assert_eq!(
            mem.write_tlb[Memory::tlb_index(base)].get().base,
            base
        );

        // Multi-page zero write does not allocate; non-zero allocates and refreshes read_tlb.
        assert_eq!(mem.read_int(multi_base + PAGE + 4, 4).unwrap(), 0);
        mem.write(multi_base + PAGE - 8, &[0u8; 16]).unwrap();
        assert!(!mem.pages.get(&multi_base).unwrap().data.is_allocated());
        assert!(
            !mem.pages
                .get(&(multi_base + PAGE))
                .unwrap()
                .data
                .is_allocated()
        );
        let mut span = [0u8; 16];
        span[12] = 0xAB;
        mem.write(multi_base + PAGE - 8, &span).unwrap();
        assert!(!mem.pages.get(&multi_base).unwrap().data.is_allocated());
        assert!(
            mem.pages
                .get(&(multi_base + PAGE))
                .unwrap()
                .data
                .is_allocated()
        );
        assert_eq!(mem.read_int(multi_base + PAGE + 4, 4).unwrap(), 0xAB);

        // Code page zero write stays unallocated; non-zero allocates and refreshes read_tlb.
        assert_eq!(mem.read_int(code_base, 1).unwrap(), 0);
        mem.write(code_base, &[0u8; 4]).unwrap();
        assert!(!mem.pages.get(&code_base).unwrap().data.is_allocated());
        mem.write(code_base, &[0x90]).unwrap();
        assert!(mem.pages.get(&code_base).unwrap().data.is_allocated());
        assert_eq!(mem.read_int(code_base, 1).unwrap(), 0x90);
        assert_ne!(
            mem.write_tlb[Memory::tlb_index(code_base)].get().base,
            code_base
        );

        // Zero write to a guarded page still faults without allocating.
        let guard_base = 0x5_0004_0000;
        mem.map(guard_base, PAGE, READ | WRITE).unwrap();
        mem.virtual_protect(
            guard_base,
            PAGE,
            crate::mem::PAGE_READWRITE | crate::mem::PAGE_GUARD,
        )
        .unwrap();
        assert!(mem.write_int(guard_base, 8, 0).is_err());
        assert!(!mem.pages.get(&guard_base).unwrap().data.is_allocated());
    }
}

#[cfg(test)]
mod flat_arena_tests {
    use super::*;
    use crate::ir::memory::{FLAT_ARENA_SIZE, PROT_R, PROT_W, PROT_X};
    use crate::mem::{MEM_COMMIT, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE};
    use crate::x64::cpu::Cpu64;

    #[test]
    fn flat_arena_backing_mirrors_win32_protections_and_smc_write_stripping() {
        let mut mem = Memory::default();
        let (base_ptr, perm_ptr, arena_size) = mem.flat_arena_ptrs();
        if arena_size == 0 {
            assert!(base_ptr.is_null() && perm_ptr.is_null());
            assert!(mem.flat_arena().is_none());
            return;
        }
        assert!(!base_ptr.is_null() && !perm_ptr.is_null());
        assert_eq!(arena_size, FLAT_ARENA_SIZE);
        let gbase = mem.flat_guest_base();
        assert_eq!(gbase, X64_FLAT_GUEST_BASE);
        assert!(gbase > u32::MAX as u64);
        let arena = Arc::clone(mem.flat_arena().expect("active flat arena"));

        // 4 x 4 KiB pages sharing a single 16 KiB Apple Silicon host page inside high-base window.
        let base = gbase + 0x2000_0000u64;
        assert_eq!(
            mem.virtual_alloc(base, 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .unwrap(),
            base
        );
        for i in 0..4u64 {
            let p = base + i * PAGE;
            assert!(mem.pages[&p].data.is_flat());
            assert_eq!(arena.perm_byte(p), PROT_R | PROT_W);
            mem.write_int(p + 16, 8, 0xA000_0000_0000_0000 | i).unwrap();
        }

        // Direct FlatArena reads/writes share the exact same physical bytes (zero copy).
        let mut buf = [0u8; 8];
        arena.read_bytes(base + 16, &mut buf).unwrap();
        assert_eq!(u64::from_le_bytes(buf), 0xA000_0000_0000_0000);
        arena
            .write_bytes(base + 16, &0x1122_3344_5566_7788u64.to_le_bytes())
            .unwrap();
        assert_eq!(mem.read_int(base + 16, 8).unwrap(), 0x1122_3344_5566_7788);

        // Protect sibling subpages independently within the same 16 KiB host page:
        // p0 = RW, p1 = RO, p2 = NOACCESS, p3 = RW.
        let p0 = base;
        let p1 = base + PAGE;
        let p2 = base + 2 * PAGE;
        let p3 = base + 3 * PAGE;
        mem.virtual_protect(p1, PAGE, PAGE_READONLY).unwrap();
        mem.virtual_protect(p2, PAGE, PAGE_NOACCESS).unwrap();
        assert_eq!(arena.perm_byte(p0), PROT_R | PROT_W);
        assert_eq!(arena.perm_byte(p1), PROT_R);
        assert_eq!(arena.perm_byte(p2), 0);
        assert_eq!(arena.perm_byte(p3), PROT_R | PROT_W);
        assert!(arena.write_bytes(p1, &[1]).is_err());
        assert!(arena.read_bytes(p2, &mut buf).is_err());
        assert!(mem.read_int(p2, 8).is_err());
        // Sibling p0 must retain full RW.
        mem.write_int(p0 + 32, 8, 0xCAFE_BABEu64).unwrap();
        assert_eq!(mem.read_int(p0 + 32, 8).unwrap(), 0xCAFE_BABEu64);

        // Decommit p3 while p0 (RW), p1 (RO), and p2 (NOACCESS) remain mapped in the
        // same 16 KiB host page: p2's bytes MUST survive intact and recommitted p3 MUST be zeroed.
        mem.virtual_free(p3, PAGE, 0x4000).unwrap();
        assert_eq!(arena.perm_byte(p3), 0);
        assert_eq!(mem.read_int(p0 + 32, 8).unwrap(), 0xCAFE_BABEu64);
        assert_eq!(mem.read_int(p1 + 16, 8).unwrap(), 0xA000_0000_0000_0001);
        mem.virtual_protect(p2, PAGE, PAGE_READWRITE).unwrap();
        assert_eq!(arena.perm_byte(p2), PROT_R | PROT_W);
        assert_eq!(mem.read_int(p2 + 16, 8).unwrap(), 0xA000_0000_0000_0002);
        mem.virtual_alloc(p3, PAGE, MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        assert_eq!(arena.perm_byte(p3), PROT_R | PROT_W);
        assert_eq!(mem.read_int(p3 + 16, 8).unwrap(), 0);

        // PAGE_EXECUTE / PAGE_EXECUTE_READ / PAGE_EXECUTE_READWRITE alignment & SMC safety:
        let code = gbase + 0x2001_0000u64;
        mem.virtual_alloc(code, PAGE, MEM_RESERVE | MEM_COMMIT, 0x10)
            .unwrap();
        assert_eq!(arena.perm_byte(code), PROT_X);
        assert!(mem.read_int(code, 1).is_err());
        assert!(mem.write_int(code, 1, 0x90).is_err());
        assert!(mem.fetch(code, &mut [0u8; 1]).is_ok());

        mem.virtual_protect(code, PAGE, 0x20).unwrap();
        assert_eq!(arena.perm_byte(code), PROT_R | PROT_X);
        assert!(mem.read_int(code, 1).is_ok());
        assert!(mem.write_int(code, 1, 0x90).is_err());

        mem.virtual_protect(code, PAGE, 0x40).unwrap();
        // SMC safety: WRITE bit is stripped in perm_table so flat fast-path writes route
        // through slow path, while Memory::write still succeeds directly into FlatArena.
        assert_eq!(arena.perm_byte(code), PROT_R | PROT_X);
        assert!(arena.write_bytes(code, &[0x90]).is_err());
        mem.write(code, &[0xb8, 7, 0, 0, 0]).unwrap();
        let mut cpu = Cpu64::new(code, 0);
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 7);
        // Even after switching formerly-executable page back to PAGE_READWRITE, generation != 0
        // keeps PROT_W stripped in perm_table so SMC writes never bypass decode invalidation.
        mem.virtual_protect(code, PAGE, PAGE_READWRITE).unwrap();
        assert_eq!(arena.perm_byte(code), PROT_R);
        mem.write(code + 1, &[42]).unwrap();
        mem.virtual_protect(code, PAGE, 0x20).unwrap();
        cpu.rip = code;
        cpu.step(&mut mem).unwrap();
        assert_eq!(cpu.regs[0], 42);
    }

    #[test]
    fn page_guard_forces_flat_miss_and_preserves_one_shot_semantics() {
        let mut mem = Memory::default();
        let Some(arena) = mem.flat_arena().cloned() else {
            return;
        };
        let gbase = mem.flat_guest_base();
        let base = gbase + 0x2100_0000u64;
        mem.virtual_alloc(base, PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        mem.write_int(base + 64, 8, 0xDEAD_BEEF_CAFE_BABEu64)
            .unwrap();
        assert_eq!(arena.perm_byte(base), PROT_R | PROT_W);

        // Arming PAGE_GUARD MUST zero perm_table so all flat fast paths miss.
        mem.virtual_protect(base, PAGE, PAGE_READWRITE | PAGE_GUARD)
            .unwrap();
        assert_eq!(arena.perm_byte(base), 0);
        let mut tmp = [0u8; 8];
        assert!(arena.read_bytes(base + 64, &mut tmp).is_err());
        assert!(arena.write_bytes(base + 64, &tmp).is_err());

        // Non-consuming probes must NOT consume PAGE_GUARD or alter perm_table.
        assert!(mem.observe(base + 64, &mut tmp).is_err());
        assert!(mem.aot_read_checked(base + 64, &mut tmp).is_none());
        assert!(mem.aot_write_checked(base + 64, &tmp).is_none());
        assert!(mem.wire_tlb_page_ptr(base, false).is_null());
        assert!(mem.wire_tlb_page_ptr(base, true).is_null());
        let qi = mem.virtual_query(base).unwrap();
        assert_eq!(
            u32::from_le_bytes(qi[36..40].try_into().unwrap()),
            PAGE_READWRITE | PAGE_GUARD
        );
        assert_eq!(arena.perm_byte(base), 0);

        // First checked guest access delivers exact one-shot guard fault and restores perm_table.
        assert!(mem
            .read_int(base + 64, 8)
            .unwrap_err()
            .contains("guard-page"));
        assert_eq!(arena.perm_byte(base), PROT_R | PROT_W);
        assert_eq!(mem.read_int(base + 64, 8).unwrap(), 0xDEAD_BEEF_CAFE_BABEu64);
        arena.read_bytes(base + 64, &mut tmp).unwrap();
        assert_eq!(u64::from_le_bytes(tmp), 0xDEAD_BEEF_CAFE_BABEu64);

        // Guarded RWX page restores PROT_R | PROT_X (NOT PROT_W) after one-shot clear.
        mem.virtual_protect(base, PAGE, 0x40 | PAGE_GUARD).unwrap();
        assert_eq!(arena.perm_byte(base), 0);
        assert!(mem.read_int(base, 1).unwrap_err().contains("guard-page"));
        assert_eq!(arena.perm_byte(base), PROT_R | PROT_X);
    }

    #[test]
    fn flat_and_sparse_cross_boundary_read_write_protect_unmap_and_merge() {
        let mut mem = Memory::default();
        let Some(arena) = mem.flat_arena().cloned() else {
            return;
        };
        let gbase = mem.flat_guest_base();
        let gend = gbase + FLAT_ARENA_SIZE;
        let lo = gend - PAGE;
        let hi = gend;
        mem.map(lo, 2 * PAGE, READ | WRITE).unwrap();
        assert!(mem.pages[&lo].data.is_flat());
        assert!(!mem.pages[&hi].data.is_flat());
        assert_eq!(arena.perm_byte(lo), PROT_R | PROT_W);

        // Cross-boundary write & read straddling `guest_base + FLAT_ARENA_SIZE`.
        let payload: [u8; 32] = std::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(3));
        mem.write(hi - 16, &payload).unwrap();
        let mut out = [0u8; 32];
        mem.read(hi - 16, &mut out).unwrap();
        assert_eq!(out, payload);

        let mut flat_half = [0u8; 16];
        arena.read_bytes(hi - 16, &mut flat_half).unwrap();
        assert_eq!(flat_half, payload[..16]);

        // Cross-boundary modify_int straddling upper arena edge.
        let before = mem.read_int(hi - 4, 8).unwrap();
        mem.modify_int(hi - 4, 8, |v| v.wrapping_add(0x0102_0304_0506_0708))
            .unwrap();
        assert_eq!(
            mem.read_int(hi - 4, 8).unwrap(),
            before.wrapping_add(0x0102_0304_0506_0708)
        );

        // Making the sparse upper page RO makes cross-boundary writes fail atomically
        // without mutating the lower flat page.
        mem.protect(hi, PAGE, READ).unwrap();
        let lo_before = mem.read_int(hi - 8, 8).unwrap();
        assert!(mem.write(hi - 8, &[0xFF; 16]).is_err());
        assert_eq!(mem.read_int(hi - 8, 8).unwrap(), lo_before);

        // Unmap across the upper boundary clears flat perm byte and removes both pages.
        mem.unmap(lo, 2 * PAGE).unwrap();
        assert_eq!(arena.perm_byte(lo), 0);
        assert!(mem.read_int(lo, 1).is_err());
        assert!(mem.read_int(hi, 1).is_err());

        // Cross-boundary mapping straddling the LOWER `guest_base` edge (`[gbase - PAGE, gbase + PAGE)`).
        let below = gbase - PAGE;
        mem.map(below, 2 * PAGE, READ | WRITE).unwrap();
        assert!(!mem.pages[&below].data.is_flat());
        assert!(mem.pages[&gbase].data.is_flat());
        assert_eq!(arena.perm_byte(below), 0);
        assert_eq!(arena.perm_byte(gbase), PROT_R | PROT_W);
        mem.write(gbase - 16, &payload).unwrap();
        mem.read(gbase - 16, &mut out).unwrap();
        assert_eq!(out, payload);
        arena.read_bytes(gbase, &mut flat_half).unwrap();
        assert_eq!(flat_half, payload[16..]);
        mem.unmap(below, 2 * PAGE).unwrap();
        assert_eq!(arena.perm_byte(gbase), 0);

        // Merge from another Memory containing both flat (RW + NOACCESS) and sparse pages;
        // dropping `other` must never leave dangling pointers in `mem`.
        let mut other = Memory::default();
        let other_flat_rw = gbase + 0x2200_0000u64;
        let other_flat_na = gbase + 0x2200_1000u64;
        let other_sparse = gend + 0x20000;
        other.map(other_flat_rw, 2 * PAGE, READ | WRITE).unwrap();
        other.write_int(other_flat_rw + 8, 8, 0xABCD_1234).unwrap();
        other.write_int(other_flat_na + 8, 8, 0x5678_EF01).unwrap();
        other
            .virtual_protect(other_flat_na, PAGE, PAGE_NOACCESS)
            .unwrap();
        other.map(other_sparse, PAGE, READ | WRITE).unwrap();
        other.write_int(other_sparse + 16, 8, 0x9988_7766).unwrap();

        mem.merge(other).unwrap();
        assert!(mem.pages[&other_flat_rw].data.is_flat());
        assert_eq!(arena.perm_byte(other_flat_rw), PROT_R | PROT_W);
        assert_eq!(arena.perm_byte(other_flat_na), 0);
        assert_eq!(mem.read_int(other_flat_rw + 8, 8).unwrap(), 0xABCD_1234);
        assert!(mem.read_int(other_flat_na + 8, 8).is_err());
        mem.virtual_protect(other_flat_na, PAGE, PAGE_READWRITE)
            .unwrap();
        assert_eq!(mem.read_int(other_flat_na + 8, 8).unwrap(), 0x5678_EF01);
        assert_eq!(mem.read_int(other_sparse + 16, 8).unwrap(), 0x9988_7766);
    }

    #[test]
    fn default_virtual_alloc_uses_flat_window_while_high_addresses_use_sparse() {
        let mut mem = Memory::default();
        let Some(arena) = mem.flat_arena().cloned() else {
            return;
        };
        let gbase = mem.flat_guest_base();
        let flat_lo = gbase + 0x1000_0000u64;
        let flat_mid = gbase + (FLAT_ARENA_SIZE / 2);

        // VirtualAlloc(NULL) lands > u32::MAX inside the flat window and is FlatArena-backed.
        let va = mem
            .virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
            .unwrap();
        assert!(va > u32::MAX as u64);
        assert!(va >= flat_lo && va + 8192 <= flat_mid);
        assert!(mem.pages[&va].data.is_flat());
        assert_eq!(arena.perm_byte(va), PROT_R | PROT_W);

        // Standard Win64 GameAssembly.dll image base (0x1_8000_0000) is inside the flat window!
        let game_asm = 0x1_8000_0000u64;
        mem.map_image(game_asm, PAGE, READ | EXECUTE).unwrap();
        assert!(mem.pages[&game_asm].data.is_flat());
        assert_eq!(arena.perm_byte(game_asm), PROT_R | PROT_X);

        // Explicit caller address < guest_base (low 32-bit) AND >= guest_end use sparse fallback.
        let low = 0x2000_0000u64;
        assert_eq!(
            mem.virtual_alloc(low, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .unwrap(),
            low
        );
        assert!(!mem.pages[&low].data.is_flat());
        mem.write_int(low + 8, 8, 0x1337).unwrap();
        assert_eq!(mem.read_int(low + 8, 8).unwrap(), 0x1337);

        let high = 0x4_0000_0000u64;
        assert_eq!(
            mem.virtual_alloc(high, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
                .unwrap(),
            high
        );
        assert!(!mem.pages[&high].data.is_flat());
        mem.write_int(high + 8, 8, 0x4242).unwrap();
        assert_eq!(mem.read_int(high + 8, 8).unwrap(), 0x4242);

        // MEM_TOP_DOWN still allocates near USER_END (>= guest_end).
        let top = mem.virtual_alloc(0, PAGE, 0x103000, PAGE_READWRITE).unwrap();
        assert!(top >= gbase + FLAT_ARENA_SIZE);
        assert!(!mem.pages[&top].data.is_flat());

        // File view in flat window stays > u32::MAX and RO for guest while update_file_view succeeds.
        let view = mem.map_file_view(0, b"hello world").unwrap();
        assert!(view > u32::MAX as u64);
        assert!(view >= flat_lo && view < flat_mid);
        assert_eq!(arena.perm_byte(view), PROT_R);
        assert!(mem.write_int(view, 1, b'X' as u64).is_err());
        mem.update_file_view(view, 6, b"WIRE!").unwrap();
        assert_eq!(arena.perm_byte(view), PROT_R);
        let mut s = [0u8; 11];
        mem.read(view, &mut s).unwrap();
        assert_eq!(&s, b"hello WIRE!");
    }
}
