use std::alloc::{handle_alloc_error, Layout};
use std::cell::UnsafeCell;
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU16, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::ops::AtomicRmwKind;

/// Fast bijective hasher for aligned integer guest addresses (`page_base`, slab base, alloc ptr).
///
/// `hashbrown` indexes buckets with the low bits (`h1`) and stores the top 7 bits as the SIMD tag
/// (`h2`). Rotating out the alignment zero bits before Fibonacci multiplication prevents every
/// 4 KiB-aligned page (or 64 KiB-aligned slab) from collapsing into bucket 0.
#[derive(Default)]
struct RotFxHasher<const ROT: u32>(u64);

impl<const ROT: u32> std::hash::Hasher for RotFxHasher<ROT> {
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
struct RotFxBuildHasher<const ROT: u32>;

impl<const ROT: u32> std::hash::BuildHasher for RotFxBuildHasher<ROT> {
    type Hasher = RotFxHasher<ROT>;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        RotFxHasher(0)
    }
}

pub const PAGE_SIZE: u64 = 4096;
const PAGE_SIZE_USIZE: usize = PAGE_SIZE as usize;
const PAGE_MASK: u64 = PAGE_SIZE - 1;

/// Default hard cap on mapped guest memory (2 GiB = 524,288 x 4 KiB pages).
/// Overridable via `WIRE_MAX_GUEST_MB` (clamped to >= 64 MiB).
pub const DEFAULT_MAX_GUEST_PAGES: usize = (2 * 1024 * 1024 * 1024) / PAGE_SIZE_USIZE;
const MIN_GUEST_PAGES_ENV: usize = (64 * 1024 * 1024) / PAGE_SIZE_USIZE;

fn configured_max_guest_pages() -> usize {
    std::env::var("WIRE_MAX_GUEST_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|mb| mb.saturating_mul((1024 * 1024) / PAGE_SIZE_USIZE).max(MIN_GUEST_PAGES_ENV))
        .unwrap_or(DEFAULT_MAX_GUEST_PAGES)
}

/// Default flat guest arena virtual size:
/// - 4 GiB (`0x1_0000_0000`) on 64-bit macOS / Linux / Android
/// - 2 GiB (`0x8000_0000`) on iOS (`target_os = "ios"`)
#[cfg(target_os = "ios")]
pub const FLAT_ARENA_SIZE: u64 = 0x0000_0000_8000_0000;
#[cfg(not(target_os = "ios"))]
pub const FLAT_ARENA_SIZE: u64 = 0x0000_0001_0000_0000;

/// Unmapped null-pointer guard `[0, GUEST_NULL_GUARD_END)`.
pub const GUEST_NULL_GUARD_END: u64 = 0x0001_0000;

/// Default load base for AArch64 ELF64 images inside the flat arena.
pub const DEFAULT_ELF_BASE: u64 = 0x0100_0000;

/// Default load base for AArch64 Mach-O 64 images inside the flat arena (distinct from ELF).
#[cfg(target_os = "ios")]
pub const DEFAULT_MACHO_BASE: u64 = 0x0900_0000;
#[cfg(not(target_os = "ios"))]
pub const DEFAULT_MACHO_BASE: u64 = 0x1100_0000;

#[cfg(target_os = "ios")]
pub const MAP_ARENA_START: u64 = 0x1000_0000;
#[cfg(target_os = "ios")]
pub const MAP_ARENA_END: u64 = 0x4800_0000;
#[cfg(target_os = "ios")]
pub const HEAP_ARENA_START: u64 = 0x4800_0000;
#[cfg(target_os = "ios")]
pub const HEAP_ARENA_END: u64 = 0x7C00_0000;
#[cfg(target_os = "ios")]
pub const DEFAULT_MAIN_STACK_BASE: u64 = 0x7E00_0000;

#[cfg(not(target_os = "ios"))]
pub const MAP_ARENA_START: u64 = 0x2000_0000;
#[cfg(not(target_os = "ios"))]
pub const MAP_ARENA_END: u64 = 0x9000_0000;
#[cfg(not(target_os = "ios"))]
pub const HEAP_ARENA_START: u64 = 0x9000_0000;
#[cfg(not(target_os = "ios"))]
pub const HEAP_ARENA_END: u64 = 0xF800_0000;
#[cfg(not(target_os = "ios"))]
pub const DEFAULT_MAIN_STACK_BASE: u64 = 0xFE00_0000;

const _: () = {
    assert!(GUEST_NULL_GUARD_END <= DEFAULT_ELF_BASE);
    assert!(DEFAULT_ELF_BASE < DEFAULT_MACHO_BASE);
    assert!(DEFAULT_MACHO_BASE < MAP_ARENA_START);
    assert!(MAP_ARENA_START < MAP_ARENA_END);
    assert!(MAP_ARENA_END <= HEAP_ARENA_START);
    assert!(HEAP_ARENA_START < HEAP_ARENA_END);
    assert!(HEAP_ARENA_END < DEFAULT_MAIN_STACK_BASE);
    assert!(DEFAULT_MAIN_STACK_BASE + 2 * 1024 * 1024 <= FLAT_ARENA_SIZE);
    assert!((MAP_ARENA_START & 0xFFFF) == 0);
    assert!((MAP_ARENA_END & 0xFFFF) == 0);
    assert!((HEAP_ARENA_START & 0xFFFF) == 0);
    assert!((HEAP_ARENA_END & 0xFFFF) == 0);
};

const FAST_BIN_CLASSES: [u64; 16] = [
    16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
];
const FAST_BIN_SLAB_SIZE: u64 = 64 * 1024;
const FAST_BIN_SLAB_MASK: u64 = FAST_BIN_SLAB_SIZE - 1;
const SLOT_FREE_SENTINEL: u16 = u16::MAX;

const TLB_SIZE: usize = 512;
const TLB_MASK: usize = TLB_SIZE - 1;
const TLB_INVALID_TAG: u64 = u64::MAX;

/// Software page permissions. Strictly emulated in memory; never maps host RWX/JIT pages.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Perm(pub u8);

impl Perm {
    pub const NONE: Perm = Perm(0);
    pub const READ: Perm = Perm(1);
    pub const WRITE: Perm = Perm(2);
    pub const EXEC: Perm = Perm(4);
    pub const RW: Perm = Perm(3);
    pub const RX: Perm = Perm(5);
    pub const RWX: Perm = Perm(7);

    #[inline]
    pub const fn can_read(self) -> bool {
        (self.0 & Self::READ.0) != 0
    }

    #[inline]
    pub const fn can_write(self) -> bool {
        (self.0 & Self::WRITE.0) != 0
    }

    #[inline]
    pub const fn can_exec(self) -> bool {
        (self.0 & Self::EXEC.0) != 0
    }

    #[inline]
    pub const fn contains(self, other: Perm) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// 16-byte aligned 4 KiB pure-RW guest page buffer (zero host RWX/MAP_JIT).
#[repr(align(16))]
pub struct AlignedPage(UnsafeCell<[u8; PAGE_SIZE_USIZE]>);

// SAFETY: Concurrent accesses to `AlignedPage` bytes use atomic operations
// (`AtomicU{8,16,32,64}::from_ptr`) on naturally aligned in-bounds addresses.
unsafe impl Send for AlignedPage {}
unsafe impl Sync for AlignedPage {}

impl AlignedPage {
    fn new_zeroed() -> Box<Self> {
        let layout = Layout::new::<Self>();
        // SAFETY: `AlignedPage` is 4096 bytes, 16-byte aligned; all-zero is a valid `[u8; 4096]`.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut Self };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        // SAFETY: `ptr` was allocated with `layout` and initialized to zero.
        unsafe { Box::from_raw(ptr) }
    }

    #[inline]
    fn as_ptr(&self) -> *mut u8 {
        self.0.get() as *mut u8
    }
}

pub const PROT_NONE: u8 = Perm::NONE.0;
pub const PROT_R: u8 = Perm::READ.0;
pub const PROT_W: u8 = Perm::WRITE.0;
pub const PROT_X: u8 = Perm::EXEC.0;

fn alloc_zeroed_atomic_u8_slice(len: usize) -> Box<[AtomicU8]> {
    if len == 0 {
        return Vec::new().into_boxed_slice();
    }
    let layout = Layout::array::<AtomicU8>(len).expect("perm_table layout");
    // SAFETY: `AtomicU8` has size 1, align 1, and all-zero is a valid `AtomicU8::new(0)`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut AtomicU8 };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    // SAFETY: `ptr` was allocated with `layout` for `len` initialized `AtomicU8` elements.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }
}

fn alloc_zeroed_u8_slice(len: usize) -> Box<[u8]> {
    if len == 0 {
        return Vec::new().into_boxed_slice();
    }
    let layout = Layout::array::<u8>(len).expect("page_state layout");
    // SAFETY: all-zero is valid for `[u8]`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    // SAFETY: `ptr` was allocated with `layout` for `len` initialized `u8` elements.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }
}

fn alloc_zeroed_u64_slice(len: usize) -> Box<[u64]> {
    if len == 0 {
        return Vec::new().into_boxed_slice();
    }
    let layout = Layout::array::<u64>(len).expect("bitmap layout");
    // SAFETY: all-zero is valid for `[u64]`.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut u64 };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    // SAFETY: `ptr` was allocated with `layout` for `len` initialized `u64` elements.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }
}

const FLAT_STATE_MAPPED: u8 = 0x80;
const FLAT_STATE_PROT_MASK: u8 = 0x07;

struct FlatArenaMeta {
    /// Per-4 KiB-page state: bit 7 (`FLAT_STATE_MAPPED`) marks a committed/mapped guest
    /// page (distinct from unmapped pages even when perms are `0`, e.g. `Perm::NONE` /
    /// `PAGE_NOACCESS` / `PAGE_GUARD`), and bits 0..2 record the host-backing permission
    /// bits (`PROT_R`/`PROT_W`/`PROT_X`, never mapped host `PROT_EXEC`) used to compute
    /// the exact union `mprotect` across 16 KiB Apple Silicon host pages.
    page_state: Box<[u8]>,
}

/// Contiguous pure-RW virtual address window reserved with `PROT_NONE` (strictly No-JIT:
/// NEVER uses `PROT_EXEC`, `RWX`, or `MAP_JIT`). Shared by `GuestMemory` (ARM64) and
/// `x64::Memory` (Win64 x86-64).
pub struct FlatArena {
    /// Base pointer of the `mmap` reservation (`null_mut()` when disabled).
    base: *mut u8,
    /// 4 KiB-aligned guest virtual base address corresponding to `base + 0` (`0` for ARM64,
    /// non-zero e.g. `0x1_0000_0000` for Win64X64 high-address window).
    guest_base: u64,
    /// Virtual size in bytes (`0` when disabled, otherwise `FLAT_ARENA_SIZE`).
    size: u64,
    /// Host OS page size in bytes (`4096` on Linux/x86_64, `16384` on Apple Silicon / iOS).
    #[cfg_attr(not(unix), allow(dead_code))]
    host_page_size: usize,
    /// 1-byte-per-4 KiB-page fast-path permission table (`bit 0 = R, bit 1 = W, bit 2 = X`).
    perm_table: Box<[AtomicU8]>,
    /// Serializes `mprotect` / `madvise` / `page_state` transitions across sibling 4 KiB
    /// guest pages sharing a host page (e.g. 16 KiB Apple Silicon pages). Never taken on
    /// fast-path reads or writes.
    meta: Mutex<FlatArenaMeta>,
}

// SAFETY: `base` owns a private anonymous virtual mapping for the lifetime of `FlatArena`;
// all concurrent guest accesses are guarded by `perm_table` and atomic/synchronized operations.
unsafe impl Send for FlatArena {}
unsafe impl Sync for FlatArena {}

impl FlatArena {
    fn disabled() -> Self {
        Self {
            base: std::ptr::null_mut(),
            guest_base: 0,
            size: 0,
            host_page_size: PAGE_SIZE_USIZE,
            perm_table: Vec::new().into_boxed_slice(),
            meta: Mutex::new(FlatArenaMeta {
                page_state: Vec::new().into_boxed_slice(),
            }),
        }
    }

    /// Reserve a new zero-based contiguous pure-RW flat arena of `FLAT_ARENA_SIZE` bytes
    /// using `PROT_NONE | MAP_PRIVATE | MAP_ANON` (zero RSS, zero `PROT_EXEC` / `MAP_JIT`).
    pub fn new() -> Result<Self, String> {
        Self::with_guest_base(0)
    }

    /// Reserve a new contiguous pure-RW flat arena covering `[guest_base, guest_base + FLAT_ARENA_SIZE)`
    /// using `PROT_NONE | MAP_PRIVATE | MAP_ANON` (zero RSS, zero `PROT_EXEC` / `MAP_JIT`).
    /// `guest_base` MUST be 4 KiB page-aligned and `guest_base + FLAT_ARENA_SIZE` must not overflow.
    pub fn with_guest_base(guest_base: u64) -> Result<Self, String> {
        if (guest_base & PAGE_MASK) != 0 {
            return Err(format!(
                "flat arena guest_base {guest_base:#x} is not 4 KiB aligned"
            ));
        }
        if guest_base.checked_add(FLAT_ARENA_SIZE).is_none() {
            return Err(format!(
                "flat arena range [{guest_base:#x}, +{FLAT_ARENA_SIZE:#x}) overflows u64"
            ));
        }
        #[cfg(unix)]
        {
            // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
            let raw_ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let host_page_size = if raw_ps > 0
                && (raw_ps as usize).is_power_of_two()
                && (raw_ps as usize) >= PAGE_SIZE_USIZE
            {
                raw_ps as usize
            } else {
                PAGE_SIZE_USIZE
            };
            let size = FLAT_ARENA_SIZE;
            let size_usize = usize::try_from(size)
                .map_err(|_| format!("flat arena size {size:#x} exceeds host usize"))?;
            if size_usize == 0 || (size_usize % host_page_size) != 0 {
                return Err(format!(
                    "flat arena size {size:#x} is not a multiple of host page size {host_page_size}"
                ));
            }
            // STRICT NO-JIT: ONLY `PROT_NONE` + `MAP_PRIVATE | MAP_ANON` (zero RSS, NEVER `PROT_EXEC` or `MAP_JIT`).
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    size_usize,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err(format!(
                    "flat arena mmap({size:#x}, PROT_NONE) failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            let page_count = (size / PAGE_SIZE) as usize;
            Ok(Self {
                base: ptr as *mut u8,
                guest_base,
                size,
                host_page_size,
                perm_table: alloc_zeroed_atomic_u8_slice(page_count),
                meta: Mutex::new(FlatArenaMeta {
                    page_state: alloc_zeroed_u8_slice(page_count),
                }),
            })
        }
        #[cfg(not(unix))]
        {
            Err("flat arena requires a unix mmap backend".to_string())
        }
    }

    fn try_new() -> Self {
        Self::new().unwrap_or_else(|_| Self::disabled())
    }

    /// Guest virtual base address mapped to `base_ptr() + 0` (`0` for zero-based ARM64 arenas).
    #[inline]
    pub fn guest_base(&self) -> u64 {
        self.guest_base
    }

    /// Exclusive upper guest virtual address `guest_base() + size()` (`0` if disabled).
    #[inline]
    pub fn guest_end(&self) -> u64 {
        self.guest_base.saturating_add(self.size)
    }

    /// Virtual size of the flat arena in bytes (`0` if disabled).
    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Returns `true` iff `ea` lies inside `[guest_base, guest_base + size)`.
    #[inline]
    pub fn contains_addr(&self, ea: u64) -> bool {
        ea.checked_sub(self.guest_base)
            .is_some_and(|off| off < self.size)
    }

    /// Translate guest address `ea` into an arena byte offset `[0, self.size)`.
    #[inline]
    fn translate_addr(&self, ea: u64) -> Option<u64> {
        let off = ea.checked_sub(self.guest_base)?;
        if off < self.size {
            Some(off)
        } else {
            None
        }
    }

    #[inline]
    fn translate_range(&self, addr: u64, len: u64, op: &str) -> Result<(u64, u64), String> {
        let off = addr.checked_sub(self.guest_base).ok_or_else(|| {
            format!(
                "flat arena {op}: addr {addr:#x} below guest_base {:#x}",
                self.guest_base
            )
        })?;
        let end_off = off
            .checked_add(len)
            .ok_or_else(|| format!("flat arena {op}: overflow addr={addr:#x} len={len:#x}"))?;
        if end_off > self.size {
            return Err(format!(
                "flat arena {op}: range [{addr:#x}, {:#x}) exceeds arena [{:#x}, {:#x})",
                addr.wrapping_add(len),
                self.guest_base,
                self.guest_end()
            ));
        }
        Ok((off, end_off))
    }

    /// Base host pointer of the flat arena (`null_mut()` if disabled).
    #[inline]
    pub fn base_ptr(&self) -> *mut u8 {
        self.base
    }

    /// Return `(flat_mem_base, flat_perm_base, flat_arena_size)` for direct lock-free
    /// flat-arena access in the interpreter, JIT, and HLE fast paths.
    #[inline]
    pub fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        if self.size == 0 {
            (std::ptr::null_mut(), std::ptr::null(), 0)
        } else {
            (
                self.base,
                self.perm_table.as_ptr() as *const u8,
                self.size,
            )
        }
    }

    /// Return the direct host pointer for a 4 KiB-aligned guest page inside
    /// `[guest_base, guest_base + size)`.
    #[inline]
    pub fn page_ptr(&self, page_base: u64) -> Option<*mut u8> {
        if (page_base & PAGE_MASK) != 0 {
            return None;
        }
        let off = self.translate_addr(page_base)?;
        // SAFETY: `off < self.size` lies inside the mmap reservation.
        Some(unsafe { self.base.add(off as usize) })
    }

    /// Lock-free load of the fast-path permission byte for `page_base` (`0` if out of bounds).
    #[inline]
    pub fn perm_byte(&self, page_base: u64) -> u8 {
        if let Some(off) = self.translate_addr(page_base) {
            let idx = (off >> 12) as usize;
            // SAFETY: `off < self.size` implies `idx < self.perm_table.len()`.
            unsafe { self.perm_table.get_unchecked(idx).load(Ordering::Acquire) }
        } else {
            0
        }
    }

    /// Update only the fast-path permission byte for a single page whose host backing
    /// protection already covers `fast_perm` (e.g. clearing one-shot `PAGE_GUARD` on read).
    #[inline]
    pub fn set_fast_perm_byte(&self, page_base: u64, fast_perm: u8) {
        if let Some(off) = self.translate_addr(page_base) {
            let idx = (off >> 12) as usize;
            // SAFETY: `off < self.size` implies `idx < self.perm_table.len()`.
            unsafe {
                self.perm_table
                    .get_unchecked(idx)
                    .store(fast_perm & FLAT_STATE_PROT_MASK, Ordering::Release);
            }
        }
    }

    #[inline]
    fn checked_page_range(&self, addr: u64, len: u64, op: &str) -> Result<(usize, usize), String> {
        if (addr & PAGE_MASK) != 0 || (len & PAGE_MASK) != 0 {
            return Err(format!(
                "flat arena {op}: unaligned range addr={addr:#x} len={len:#x}"
            ));
        }
        let (off, end_off) = self.translate_range(addr, len, op)?;
        Ok(((off >> 12) as usize, (end_off >> 12) as usize))
    }

    #[cfg(unix)]
    #[inline]
    fn host_prot_from_bits(bits: u8) -> libc::c_int {
        // STRICT NO-JIT: NEVER emit `PROT_EXEC`!
        if (bits & PROT_W) != 0 {
            libc::PROT_READ | libc::PROT_WRITE
        } else if (bits & (PROT_R | PROT_X)) != 0 {
            libc::PROT_READ
        } else {
            libc::PROT_NONE
        }
    }

    #[cfg(unix)]
    #[inline]
    fn mprotect_host_pages(
        &self,
        start_hp: usize,
        hp_count: usize,
        prot: libc::c_int,
    ) -> Result<(), String> {
        if hp_count == 0 {
            return Ok(());
        }
        let byte_off = start_hp * self.host_page_size;
        let byte_len = hp_count * self.host_page_size;
        // SAFETY: `start_hp..start_hp+hp_count` is host-page-aligned inside `[0, self.size)`.
        let rc = unsafe {
            libc::mprotect(
                self.base.add(byte_off) as *mut libc::c_void,
                byte_len,
                prot,
            )
        };
        if rc != 0 {
            return Err(format!(
                "flat arena mprotect({byte_off:#x}, {byte_len:#x}, {prot}) failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    #[cfg(unix)]
    #[inline]
    fn current_host_page_bits(&self, meta: &FlatArenaMeta, hp_idx: usize) -> u8 {
        let sub = self.host_page_size / PAGE_SIZE_USIZE;
        let g_start = hp_idx * sub;
        let g_end = g_start + sub;
        let mut bits = 0u8;
        for g in g_start..g_end {
            let st = meta.page_state[g];
            if (st & FLAT_STATE_MAPPED) != 0 {
                bits |= st & FLAT_STATE_PROT_MASK;
            }
        }
        bits
    }

    /// Upgrade host `mprotect` on host pages covering `[start_page, end_page)` BEFORE
    /// publishing wider guest permissions in `perm_table` (prevents any reader/writer race).
    fn upgrade_host_prot_locked(
        &self,
        meta: &FlatArenaMeta,
        start_page: usize,
        end_page: usize,
        new_host_bits: u8,
    ) -> Result<(), String> {
        if self.size == 0 || start_page >= end_page {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let target_new_bits = new_host_bits & FLAT_STATE_PROT_MASK;
            if (target_new_bits & (PROT_R | PROT_W | PROT_X)) == 0 {
                return Ok(());
            }
            let sub = self.host_page_size / PAGE_SIZE_USIZE;
            let start_hp = start_page / sub;
            let end_hp = (end_page + sub - 1) / sub;
            if (target_new_bits & PROT_W) != 0 {
                // Fast coalesced path: all touched host pages need RW.
                return self.mprotect_host_pages(
                    start_hp,
                    end_hp - start_hp,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
            }
            // Adding READ/EXEC only: upgrade any host page currently PROT_NONE to PROT_READ,
            // preserving PROT_READ|PROT_WRITE on host pages that already have a writable sibling.
            let mut run_start: Option<usize> = None;
            for hp in start_hp..end_hp {
                let cur_prot = Self::host_prot_from_bits(self.current_host_page_bits(meta, hp));
                if cur_prot == libc::PROT_NONE {
                    if run_start.is_none() {
                        run_start = Some(hp);
                    }
                } else if let Some(rs) = run_start.take() {
                    self.mprotect_host_pages(rs, hp - rs, libc::PROT_READ)?;
                }
            }
            if let Some(rs) = run_start {
                self.mprotect_host_pages(rs, end_hp - rs, libc::PROT_READ)?;
            }
        }
        #[cfg(not(unix))]
        let _ = (meta, new_host_bits);
        Ok(())
    }

    /// Synchronize host `mprotect` on host pages covering `[start_page, end_page)` to the
    /// exact union of mapped guest host-perms (called AFTER lowering perms).
    fn sync_host_prot_exact_locked(
        &self,
        meta: &FlatArenaMeta,
        start_page: usize,
        end_page: usize,
    ) -> Result<(), String> {
        if self.size == 0 || start_page >= end_page {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let sub = self.host_page_size / PAGE_SIZE_USIZE;
            let start_hp = start_page / sub;
            let end_hp = (end_page + sub - 1) / sub;
            let mut run_start = start_hp;
            let mut run_prot =
                Self::host_prot_from_bits(self.current_host_page_bits(meta, start_hp));
            for hp in (start_hp + 1)..end_hp {
                let p = Self::host_prot_from_bits(self.current_host_page_bits(meta, hp));
                if p != run_prot {
                    self.mprotect_host_pages(run_start, hp - run_start, run_prot)?;
                    run_start = hp;
                    run_prot = p;
                }
            }
            self.mprotect_host_pages(run_start, end_hp - run_start, run_prot)?;
        }
        #[cfg(not(unix))]
        let _ = meta;
        Ok(())
    }

    /// Reclaim / zero unmapped guest pages in `[start_page, end_page)` AFTER clearing
    /// `perm_table` and `FLAT_STATE_MAPPED`.
    /// - Fully unmapped host pages: `madvise(MADV_DONTNEED)` + `PROT_NONE` (and on Darwin,
    ///   `mmap(MAP_FIXED | MAP_PRIVATE | MAP_ANON, PROT_NONE)` so future remaps are guaranteed zeroed).
    /// - Partially unmapped 16 KiB host pages with surviving siblings: zero only the unmapped
    ///   4 KiB sub-pages and re-sync the host page's exact protection.
    fn release_unmapped_pages_locked(
        &self,
        meta: &FlatArenaMeta,
        start_page: usize,
        end_page: usize,
    ) -> Result<(), String> {
        if self.size == 0 || start_page >= end_page {
            return Ok(());
        }
        #[cfg(unix)]
        {
            let sub = self.host_page_size / PAGE_SIZE_USIZE;
            let start_hp = start_page / sub;
            let end_hp = (end_page + sub - 1) / sub;

            let flush_full_run = |run_start: usize, run_end: usize| -> Result<(), String> {
                if run_start >= run_end {
                    return Ok(());
                }
                let byte_off = run_start * self.host_page_size;
                let byte_len = (run_end - run_start) * self.host_page_size;
                // SAFETY: `byte_off..byte_off+byte_len` is host-page-aligned inside `[0, self.size)`.
                unsafe {
                    let ptr = self.base.add(byte_off) as *mut libc::c_void;
                    let _ = libc::madvise(ptr, byte_len, libc::MADV_DONTNEED);
                    #[cfg(any(target_os = "macos", target_os = "ios"))]
                    {
                        // On Darwin, `MADV_DONTNEED` does not guarantee zero-fill on next fault;
                        // replacing the anonymous range with a fresh `PROT_NONE` demand-zero
                        // mapping guarantees both immediate RSS release and clean zero-fill.
                        let r = libc::mmap(
                            ptr,
                            byte_len,
                            libc::PROT_NONE,
                            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_FIXED,
                            -1,
                            0,
                        );
                        if r == libc::MAP_FAILED {
                            let rc = libc::mprotect(ptr, byte_len, libc::PROT_NONE);
                            if rc != 0 {
                                return Err(format!(
                                    "flat arena unmap mprotect failed: {}",
                                    std::io::Error::last_os_error()
                                ));
                            }
                        }
                    }
                    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
                    {
                        let rc = libc::mprotect(ptr, byte_len, libc::PROT_NONE);
                        if rc != 0 {
                            return Err(format!(
                                "flat arena unmap mprotect failed: {}",
                                std::io::Error::last_os_error()
                            ));
                        }
                    }
                }
                Ok(())
            };

            let mut full_run_start: Option<usize> = None;
            for hp in start_hp..end_hp {
                let g_start = hp * sub;
                let g_end = g_start + sub;
                let mut any_mapped = false;
                for g in g_start..g_end {
                    if (meta.page_state[g] & FLAT_STATE_MAPPED) != 0 {
                        any_mapped = true;
                        break;
                    }
                }
                if !any_mapped {
                    if full_run_start.is_none() {
                        full_run_start = Some(hp);
                    }
                } else {
                    if let Some(rs) = full_run_start.take() {
                        flush_full_run(rs, hp)?;
                    }
                    // Sibling guest page(s) in this host page are still mapped: zero only the
                    // newly unmapped 4 KiB sub-pages, then restore exact sibling protection.
                    self.mprotect_host_pages(hp, 1, libc::PROT_READ | libc::PROT_WRITE)?;
                    let z_start = g_start.max(start_page);
                    let z_end = g_end.min(end_page);
                    for g in z_start..z_end {
                        if (meta.page_state[g] & FLAT_STATE_MAPPED) == 0 {
                            // SAFETY: `g` is unmapped (perm=0) and host page `hp` is currently RW.
                            unsafe {
                                std::ptr::write_bytes(
                                    self.base.add(g * PAGE_SIZE_USIZE),
                                    0,
                                    PAGE_SIZE_USIZE,
                                );
                            }
                        }
                    }
                    let exact_prot =
                        Self::host_prot_from_bits(self.current_host_page_bits(meta, hp));
                    self.mprotect_host_pages(hp, 1, exact_prot)?;
                }
            }
            if let Some(rs) = full_run_start {
                flush_full_run(rs, end_hp)?;
            }
        }
        #[cfg(not(unix))]
        let _ = meta;
        Ok(())
    }

    /// Commit `[addr, addr + len)` with identical fast-path and host-backing permissions.
    /// Existing mapped pages keep their contents and have their permissions updated.
    pub fn commit_pages(&self, addr: u64, len: u64, perm: u8) -> Result<(), String> {
        let bits = perm & FLAT_STATE_PROT_MASK;
        self.commit_pages_inner(addr, len, bits, bits, None)?;
        Ok(())
    }

    /// Commit `[addr, addr + len)` with distinct fast-path `perm_table` bits (`fast_perm`)
    /// and host-backing permission bits (`host_perm`, never mapped `PROT_EXEC`).
    pub fn commit_pages_with_host(
        &self,
        addr: u64,
        len: u64,
        fast_perm: u8,
        host_perm: u8,
    ) -> Result<(), String> {
        self.commit_pages_inner(
            addr,
            len,
            fast_perm & FLAT_STATE_PROT_MASK,
            host_perm & FLAT_STATE_PROT_MASK,
            None,
        )?;
        Ok(())
    }

    /// Internal commit returning `(perm_changed_needing_epoch, epoch_already_bumped)`.
    fn commit_pages_inner(
        &self,
        addr: u64,
        len: u64,
        fast_perm: u8,
        host_perm: u8,
        epoch: Option<&AtomicU64>,
    ) -> Result<bool, String> {
        if len == 0 {
            return Ok(false);
        }
        let (start_page, end_page) = self.checked_page_range(addr, len, "commit_pages")?;
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        // Upgrade host mprotect BEFORE widening perm_table.
        self.upgrade_host_prot_locked(&meta, start_page, end_page, host_perm)?;
        let new_state = FLAT_STATE_MAPPED | host_perm;
        let mut perm_changed = false;
        let mut downgraded = false;
        for g in start_page..end_page {
            let old_state = meta.page_state[g];
            let was_mapped = (old_state & FLAT_STATE_MAPPED) != 0;
            let old_host = old_state & FLAT_STATE_PROT_MASK;
            meta.page_state[g] = new_state;
            let old_fast = self.perm_table[g].swap(fast_perm, Ordering::Release);
            if was_mapped {
                if old_fast != fast_perm {
                    perm_changed = true;
                }
                if (old_host & !host_perm) != 0 || (old_fast & !fast_perm) != 0 {
                    downgraded = true;
                }
            }
        }
        if downgraded {
            if let Some(ep) = epoch {
                ep.fetch_add(1, Ordering::Release);
                perm_changed = false;
            }
            self.sync_host_prot_exact_locked(&meta, start_page, end_page)?;
        }
        Ok(perm_changed)
    }

    /// Update permissions on already-committed pages `[addr, addr + len)`.
    pub fn protect_pages(&self, addr: u64, len: u64, perm: u8) -> Result<(), String> {
        let bits = perm & FLAT_STATE_PROT_MASK;
        self.protect_pages_inner(addr, len, bits, bits, None)
    }

    /// Update fast-path and host-backing permissions on already-committed pages `[addr, addr + len)`.
    pub fn protect_pages_with_host(
        &self,
        addr: u64,
        len: u64,
        fast_perm: u8,
        host_perm: u8,
    ) -> Result<(), String> {
        self.protect_pages_inner(
            addr,
            len,
            fast_perm & FLAT_STATE_PROT_MASK,
            host_perm & FLAT_STATE_PROT_MASK,
            None,
        )
    }

    fn protect_pages_inner(
        &self,
        addr: u64,
        len: u64,
        fast_perm: u8,
        host_perm: u8,
        epoch: Option<&AtomicU64>,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let (start_page, end_page) = self.checked_page_range(addr, len, "protect_pages")?;
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        for g in start_page..end_page {
            if (meta.page_state[g] & FLAT_STATE_MAPPED) == 0 {
                return Err(format!(
                    "flat arena protect_pages: unmapped page {:#x}",
                    self.guest_base + ((g as u64) << 12)
                ));
            }
        }
        // Upgrade host protection BEFORE widening perm_table.
        self.upgrade_host_prot_locked(&meta, start_page, end_page, host_perm)?;
        let new_state = FLAT_STATE_MAPPED | host_perm;
        let mut needs_downgrade_sync = false;
        for g in start_page..end_page {
            let old_host = meta.page_state[g] & FLAT_STATE_PROT_MASK;
            meta.page_state[g] = new_state;
            self.perm_table[g].store(fast_perm, Ordering::Release);
            if (old_host & !host_perm) != 0 {
                needs_downgrade_sync = true;
            }
        }
        if let Some(ep) = epoch {
            ep.fetch_add(1, Ordering::Release);
        }
        if needs_downgrade_sync {
            self.sync_host_prot_exact_locked(&meta, start_page, end_page)?;
        }
        Ok(())
    }

    /// Decommit / unmap `[addr, addr + len)`, clearing permissions and safely reclaiming
    /// or zeroing 4 KiB subpages without affecting mapped siblings on 16 KiB host pages.
    pub fn decommit_pages(&self, addr: u64, len: u64) -> Result<(), String> {
        let _ = self.decommit_pages_inner(addr, len, None)?;
        Ok(())
    }

    fn decommit_pages_inner(
        &self,
        addr: u64,
        len: u64,
        epoch: Option<&AtomicU64>,
    ) -> Result<bool, String> {
        if len == 0 {
            return Ok(false);
        }
        let (start_page, end_page) = self.checked_page_range(addr, len, "decommit_pages")?;
        let mut meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed_any = false;
        for g in start_page..end_page {
            self.perm_table[g].store(0, Ordering::Release);
            if (meta.page_state[g] & FLAT_STATE_MAPPED) != 0 {
                meta.page_state[g] = 0;
                removed_any = true;
            }
        }
        if !removed_any {
            return Ok(false);
        }
        if let Some(ep) = epoch {
            ep.fetch_add(1, Ordering::Release);
        }
        self.release_unmapped_pages_locked(&meta, start_page, end_page)?;
        Ok(true)
    }

    /// Lock-free checked read directly from `[addr, addr + out.len())` inside the flat arena.
    pub fn read_bytes(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        let len = out.len();
        if len == 0 {
            return Ok(());
        }
        let (off, end_off) = self.translate_range(addr, len as u64, "read")?;
        let first_page = (off >> 12) as usize;
        let last_page = ((end_off - 1) >> 12) as usize;
        for p in first_page..=last_page {
            // SAFETY: `end_off <= self.size` guarantees `p < self.perm_table.len()`.
            let perm = unsafe { self.perm_table.get_unchecked(p).load(Ordering::Acquire) };
            if (perm & PROT_R) == 0 {
                let fault_addr = if p == first_page {
                    addr
                } else {
                    self.guest_base + ((p as u64) << 12)
                };
                return Err(format!("flat arena read fault at {fault_addr:#x}"));
            }
        }
        // SAFETY: Every touched page has `PROT_R` (host `PROT_READ`+) inside `[0, self.size)`.
        unsafe {
            std::ptr::copy_nonoverlapping(self.base.add(off as usize), out.as_mut_ptr(), len);
        }
        Ok(())
    }

    /// Lock-free checked atomic write directly into `[addr, addr + data.len())` inside the flat arena.
    /// Validates every touched page BEFORE writing a single byte.
    pub fn write_bytes(&self, addr: u64, data: &[u8]) -> Result<(), String> {
        let len = data.len();
        if len == 0 {
            return Ok(());
        }
        let (off, end_off) = self.translate_range(addr, len as u64, "write")?;
        let first_page = (off >> 12) as usize;
        let last_page = ((end_off - 1) >> 12) as usize;
        for p in first_page..=last_page {
            // SAFETY: `end_off <= self.size` guarantees `p < self.perm_table.len()`.
            let perm = unsafe { self.perm_table.get_unchecked(p).load(Ordering::Acquire) };
            if (perm & PROT_W) == 0 {
                let fault_addr = if p == first_page {
                    addr
                } else {
                    self.guest_base + ((p as u64) << 12)
                };
                return Err(format!("flat arena write fault at {fault_addr:#x}"));
            }
        }
        // SAFETY: Every touched page has `PROT_W` (host `PROT_READ|PROT_WRITE`) inside `[0, self.size)`.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(off as usize), len);
        }
        Ok(())
    }

    /// Read bytes from mapped flat-arena pages ignoring guest permissions (e.g. `Memory::merge`
    /// copying `PAGE_NOACCESS` pages). Temporarily upgrades `PROT_NONE` host pages to `PROT_READ`
    /// under `self.meta` and restores exact host protections immediately after.
    pub fn read_bytes_force(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        let len = out.len();
        if len == 0 {
            return Ok(());
        }
        let (off, end_off) = self.translate_range(addr, len as u64, "read_force")?;
        let start_page = (page_align_down(off) >> 12) as usize;
        let end_page = (page_align_up(end_off)? >> 12) as usize;
        let meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        for g in start_page..end_page {
            if (meta.page_state[g] & FLAT_STATE_MAPPED) == 0 {
                return Err(format!(
                    "flat arena read_force: unmapped page {:#x}",
                    self.guest_base + ((g as u64) << 12)
                ));
            }
        }
        self.upgrade_host_prot_locked(&meta, start_page, end_page, PROT_R)?;
        // SAFETY: `[off, end_off)` is mapped inside flat arena and host-readable under `meta` lock.
        unsafe {
            std::ptr::copy_nonoverlapping(self.base.add(off as usize), out.as_mut_ptr(), len);
        }
        self.sync_host_prot_exact_locked(&meta, start_page, end_page)?;
        Ok(())
    }

    /// Write bytes to mapped flat-arena pages ignoring guest permissions (e.g. loaders /
    /// section file view updates). Temporarily upgrades host pages to RW under `self.meta`
    /// and restores exact host protections immediately after.
    pub fn write_bytes_force(&self, addr: u64, data: &[u8]) -> Result<(), String> {
        let len = data.len();
        if len == 0 {
            return Ok(());
        }
        let (off, end_off) = self.translate_range(addr, len as u64, "write_force")?;
        let start_page = (page_align_down(off) >> 12) as usize;
        let end_page = (page_align_up(end_off)? >> 12) as usize;
        let meta = self.meta.lock().unwrap_or_else(|e| e.into_inner());
        for g in start_page..end_page {
            if (meta.page_state[g] & FLAT_STATE_MAPPED) == 0 {
                return Err(format!(
                    "flat arena write_force: unmapped page {:#x}",
                    self.guest_base + ((g as u64) << 12)
                ));
            }
        }
        self.upgrade_host_prot_locked(&meta, start_page, end_page, PROT_R | PROT_W)?;
        // SAFETY: `[off, end_off)` is mapped inside flat arena and temporarily host-RW under `meta` lock.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.base.add(off as usize), len);
        }
        self.sync_host_prot_exact_locked(&meta, start_page, end_page)?;
        Ok(())
    }
}

impl Drop for FlatArena {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.base.is_null() && self.size > 0 {
            // SAFETY: `self.base` and `self.size` were returned by `libc::mmap` in `new`.
            unsafe {
                libc::munmap(self.base as *mut libc::c_void, self.size as usize);
            }
            self.base = std::ptr::null_mut();
            self.size = 0;
        }
    }
}

#[inline(always)]
unsafe fn raw_read_u8(ptr: *mut u8) -> u8 {
    AtomicU8::from_ptr(ptr).load(Ordering::Relaxed)
}

#[inline(always)]
unsafe fn raw_write_u8(ptr: *mut u8, val: u8) {
    AtomicU8::from_ptr(ptr).store(val, Ordering::Relaxed);
}

#[inline(always)]
unsafe fn raw_read_u16(ptr: *mut u8) -> u16 {
    if (ptr as usize & 1) == 0 {
        return u16::from_le(AtomicU16::from_ptr(ptr as *mut u16).load(Ordering::Relaxed));
    }
    u16::from_le_bytes([raw_read_u8(ptr), raw_read_u8(ptr.add(1))])
}

#[inline(always)]
unsafe fn raw_write_u16(ptr: *mut u8, val: u16) {
    if (ptr as usize & 1) == 0 {
        AtomicU16::from_ptr(ptr as *mut u16).store(val.to_le(), Ordering::Relaxed);
        return;
    }
    let b = val.to_le_bytes();
    raw_write_u8(ptr, b[0]);
    raw_write_u8(ptr.add(1), b[1]);
}

#[inline(always)]
unsafe fn raw_read_u32(ptr: *mut u8) -> u32 {
    if (ptr as usize & 3) == 0 {
        return u32::from_le(AtomicU32::from_ptr(ptr as *mut u32).load(Ordering::Relaxed));
    }
    let mut b = [0u8; 4];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = raw_read_u8(ptr.add(i));
    }
    u32::from_le_bytes(b)
}

#[inline(always)]
unsafe fn raw_write_u32(ptr: *mut u8, val: u32) {
    if (ptr as usize & 3) == 0 {
        AtomicU32::from_ptr(ptr as *mut u32).store(val.to_le(), Ordering::Relaxed);
        return;
    }
    let b = val.to_le_bytes();
    for (i, &byte) in b.iter().enumerate() {
        raw_write_u8(ptr.add(i), byte);
    }
}

#[inline(always)]
unsafe fn raw_read_u64(ptr: *mut u8) -> u64 {
    if (ptr as usize & 7) == 0 {
        return u64::from_le(AtomicU64::from_ptr(ptr as *mut u64).load(Ordering::Relaxed));
    }
    let mut b = [0u8; 8];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = raw_read_u8(ptr.add(i));
    }
    u64::from_le_bytes(b)
}

#[inline(always)]
unsafe fn raw_write_u64(ptr: *mut u8, val: u64) {
    if (ptr as usize & 7) == 0 {
        AtomicU64::from_ptr(ptr as *mut u64).store(val.to_le(), Ordering::Relaxed);
        return;
    }
    let b = val.to_le_bytes();
    for (i, &byte) in b.iter().enumerate() {
        raw_write_u8(ptr.add(i), byte);
    }
}

#[inline(always)]
unsafe fn raw_read_u128(ptr: *mut u8) -> u128 {
    if (ptr as usize & 7) == 0 {
        let lo = raw_read_u64(ptr) as u128;
        let hi = raw_read_u64(ptr.add(8)) as u128;
        return lo | (hi << 64);
    }
    let mut b = [0u8; 16];
    for (i, slot) in b.iter_mut().enumerate() {
        *slot = raw_read_u8(ptr.add(i));
    }
    u128::from_le_bytes(b)
}

#[inline(always)]
unsafe fn raw_write_u128(ptr: *mut u8, val: u128) {
    if (ptr as usize & 7) == 0 {
        raw_write_u64(ptr, val as u64);
        raw_write_u64(ptr.add(8), (val >> 64) as u64);
        return;
    }
    let b = val.to_le_bytes();
    for (i, &byte) in b.iter().enumerate() {
        raw_write_u8(ptr.add(i), byte);
    }
}

#[inline(always)]
unsafe fn raw_atomic_cas_8(ptr: *mut u8, expected: u64, desired: u64) -> u64 {
    match AtomicU8::from_ptr(ptr).compare_exchange(
        expected as u8,
        desired as u8,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(old) | Err(old) => old as u64,
    }
}

#[inline(always)]
unsafe fn raw_atomic_cas_16(ptr: *mut u8, expected: u64, desired: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 1, 0);
    match AtomicU16::from_ptr(ptr as *mut u16).compare_exchange(
        (expected as u16).to_le(),
        (desired as u16).to_le(),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(old) | Err(old) => u16::from_le(old) as u64,
    }
}

#[inline(always)]
unsafe fn raw_atomic_cas_32(ptr: *mut u8, expected: u64, desired: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 3, 0);
    match AtomicU32::from_ptr(ptr as *mut u32).compare_exchange(
        (expected as u32).to_le(),
        (desired as u32).to_le(),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(old) | Err(old) => u32::from_le(old) as u64,
    }
}

#[inline(always)]
unsafe fn raw_atomic_cas_64(ptr: *mut u8, expected: u64, desired: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 7, 0);
    match AtomicU64::from_ptr(ptr as *mut u64).compare_exchange(
        expected.to_le(),
        desired.to_le(),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(old) | Err(old) => u64::from_le(old),
    }
}

#[inline(always)]
unsafe fn raw_atomic_rmw_8(ptr: *mut u8, kind: AtomicRmwKind, operand: u64) -> u64 {
    let op = operand as u8;
    let atom = AtomicU8::from_ptr(ptr);
    let old = match kind {
        AtomicRmwKind::Add => atom.fetch_add(op, Ordering::AcqRel),
        AtomicRmwKind::And => atom.fetch_and(op, Ordering::AcqRel),
        AtomicRmwKind::Or => atom.fetch_or(op, Ordering::AcqRel),
        AtomicRmwKind::Xor => atom.fetch_xor(op, Ordering::AcqRel),
        AtomicRmwKind::Swp => atom.swap(op, Ordering::AcqRel),
    };
    old as u64
}

#[inline(always)]
unsafe fn raw_atomic_rmw_16(ptr: *mut u8, kind: AtomicRmwKind, operand: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 1, 0);
    let op = operand as u16;
    let atom = AtomicU16::from_ptr(ptr as *mut u16);
    let old = if cfg!(target_endian = "little") {
        match kind {
            AtomicRmwKind::Add => atom.fetch_add(op, Ordering::AcqRel),
            AtomicRmwKind::And => atom.fetch_and(op, Ordering::AcqRel),
            AtomicRmwKind::Or => atom.fetch_or(op, Ordering::AcqRel),
            AtomicRmwKind::Xor => atom.fetch_xor(op, Ordering::AcqRel),
            AtomicRmwKind::Swp => atom.swap(op, Ordering::AcqRel),
        }
    } else {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let v = u16::from_le(cur);
            let next = apply_rmw(v as u64, op as u64, kind) as u16;
            match atom.compare_exchange_weak(cur, next.to_le(), Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => break prev,
                Err(actual) => cur = actual,
            }
        }
    };
    u16::from_le(old) as u64
}

#[inline(always)]
unsafe fn raw_atomic_rmw_32(ptr: *mut u8, kind: AtomicRmwKind, operand: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 3, 0);
    let op = operand as u32;
    let atom = AtomicU32::from_ptr(ptr as *mut u32);
    let old = if cfg!(target_endian = "little") {
        match kind {
            AtomicRmwKind::Add => atom.fetch_add(op, Ordering::AcqRel),
            AtomicRmwKind::And => atom.fetch_and(op, Ordering::AcqRel),
            AtomicRmwKind::Or => atom.fetch_or(op, Ordering::AcqRel),
            AtomicRmwKind::Xor => atom.fetch_xor(op, Ordering::AcqRel),
            AtomicRmwKind::Swp => atom.swap(op, Ordering::AcqRel),
        }
    } else {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let v = u32::from_le(cur);
            let next = apply_rmw(v as u64, op as u64, kind) as u32;
            match atom.compare_exchange_weak(cur, next.to_le(), Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => break prev,
                Err(actual) => cur = actual,
            }
        }
    };
    u32::from_le(old) as u64
}

#[inline(always)]
unsafe fn raw_atomic_rmw_64(ptr: *mut u8, kind: AtomicRmwKind, operand: u64) -> u64 {
    debug_assert_eq!(ptr as usize & 7, 0);
    let atom = AtomicU64::from_ptr(ptr as *mut u64);
    let old = if cfg!(target_endian = "little") {
        match kind {
            AtomicRmwKind::Add => atom.fetch_add(operand, Ordering::AcqRel),
            AtomicRmwKind::And => atom.fetch_and(operand, Ordering::AcqRel),
            AtomicRmwKind::Or => atom.fetch_or(operand, Ordering::AcqRel),
            AtomicRmwKind::Xor => atom.fetch_xor(operand, Ordering::AcqRel),
            AtomicRmwKind::Swp => atom.swap(operand, Ordering::AcqRel),
        }
    } else {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let v = u64::from_le(cur);
            let next = apply_rmw(v, operand, kind);
            match atom.compare_exchange_weak(cur, next.to_le(), Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(prev) => break prev,
                Err(actual) => cur = actual,
            }
        }
    };
    u64::from_le(old)
}

/// Thread-safe 4 KiB guest page with atomic permissions and data-race-free accessors.
/// Supports both owned sparse `AlignedPage` storage and zero-copy views into `FlatArena`.
pub struct PageCell {
    ptr: *mut u8,
    local_perm: AtomicU8,
    flat_perm_ptr: *const AtomicU8,
    _owned: Option<Box<AlignedPage>>,
    _arena: Option<Arc<FlatArena>>,
}

// SAFETY: `ptr` and `flat_perm_ptr` are kept valid by either `_owned` or `_arena`, and all
// concurrent accesses use atomic operations on naturally aligned in-bounds addresses.
unsafe impl Send for PageCell {}
unsafe impl Sync for PageCell {}

impl PageCell {
    pub fn new(perm: Perm) -> Self {
        let data = AlignedPage::new_zeroed();
        let ptr = data.as_ptr();
        Self {
            ptr,
            local_perm: AtomicU8::new(perm.0),
            flat_perm_ptr: std::ptr::null(),
            _owned: Some(data),
            _arena: None,
        }
    }

    #[inline]
    fn from_flat(arena: Arc<FlatArena>, page_base: u64) -> Self {
        let off = page_base
            .checked_sub(arena.guest_base)
            .expect("page_base >= arena.guest_base");
        debug_assert!(off < arena.size && (off & PAGE_MASK) == 0);
        let page_idx = (off >> 12) as usize;
        // SAFETY: `off < arena.size` guarantees both `base + off` and `perm_table[page_idx]` are in bounds.
        let ptr = unsafe { arena.base.add(off as usize) };
        let flat_perm_ptr = &arena.perm_table[page_idx] as *const AtomicU8;
        Self {
            ptr,
            local_perm: AtomicU8::new(0),
            flat_perm_ptr,
            _owned: None,
            _arena: Some(arena),
        }
    }

    #[inline]
    pub fn perm(&self) -> Perm {
        if !self.flat_perm_ptr.is_null() {
            // SAFETY: `_arena` keeps `FlatArena` and its `perm_table` alive.
            Perm(unsafe { (*self.flat_perm_ptr).load(Ordering::Acquire) })
        } else {
            Perm(self.local_perm.load(Ordering::Acquire))
        }
    }

    #[inline]
    pub fn set_perm(&self, perm: Perm) {
        if !self.flat_perm_ptr.is_null() {
            // SAFETY: `_arena` keeps `FlatArena` and its `perm_table` alive.
            unsafe { (*self.flat_perm_ptr).store(perm.0, Ordering::Release) };
        } else {
            self.local_perm.store(perm.0, Ordering::Release);
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn read_u8(&self, off: usize) -> u8 {
        debug_assert!(off < PAGE_SIZE_USIZE);
        unsafe { raw_read_u8(self.ptr.add(off)) }
    }

    #[inline]
    pub fn write_u8(&self, off: usize, val: u8) {
        debug_assert!(off < PAGE_SIZE_USIZE);
        unsafe { raw_write_u8(self.ptr.add(off), val) }
    }

    #[inline]
    pub fn read_u16(&self, off: usize) -> u16 {
        debug_assert!(off + 2 <= PAGE_SIZE_USIZE);
        unsafe { raw_read_u16(self.ptr.add(off)) }
    }

    #[inline]
    pub fn write_u16(&self, off: usize, val: u16) {
        debug_assert!(off + 2 <= PAGE_SIZE_USIZE);
        unsafe { raw_write_u16(self.ptr.add(off), val) }
    }

    #[inline]
    pub fn read_u32(&self, off: usize) -> u32 {
        debug_assert!(off + 4 <= PAGE_SIZE_USIZE);
        unsafe { raw_read_u32(self.ptr.add(off)) }
    }

    #[inline]
    pub fn write_u32(&self, off: usize, val: u32) {
        debug_assert!(off + 4 <= PAGE_SIZE_USIZE);
        unsafe { raw_write_u32(self.ptr.add(off), val) }
    }

    #[inline]
    pub fn read_u64(&self, off: usize) -> u64 {
        debug_assert!(off + 8 <= PAGE_SIZE_USIZE);
        unsafe { raw_read_u64(self.ptr.add(off)) }
    }

    #[inline]
    pub fn write_u64(&self, off: usize, val: u64) {
        debug_assert!(off + 8 <= PAGE_SIZE_USIZE);
        unsafe { raw_write_u64(self.ptr.add(off), val) }
    }

    #[inline]
    pub fn read_u128(&self, off: usize) -> u128 {
        debug_assert!(off + 16 <= PAGE_SIZE_USIZE);
        unsafe { raw_read_u128(self.ptr.add(off)) }
    }

    #[inline]
    pub fn write_u128(&self, off: usize, val: u128) {
        debug_assert!(off + 16 <= PAGE_SIZE_USIZE);
        unsafe { raw_write_u128(self.ptr.add(off), val) }
    }

    #[inline]
    pub fn atomic_cas_8(&self, off: usize, expected: u64, desired: u64) -> u64 {
        debug_assert!(off < PAGE_SIZE_USIZE);
        unsafe { raw_atomic_cas_8(self.ptr.add(off), expected, desired) }
    }

    #[inline]
    pub fn atomic_cas_16(&self, off: usize, expected: u64, desired: u64) -> Option<u64> {
        debug_assert!(off + 2 <= PAGE_SIZE_USIZE);
        if (off & 1) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_cas_16(self.ptr.add(off), expected, desired) })
    }

    #[inline]
    pub fn atomic_cas_32(&self, off: usize, expected: u64, desired: u64) -> Option<u64> {
        debug_assert!(off + 4 <= PAGE_SIZE_USIZE);
        if (off & 3) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_cas_32(self.ptr.add(off), expected, desired) })
    }

    #[inline]
    pub fn atomic_cas_64(&self, off: usize, expected: u64, desired: u64) -> Option<u64> {
        debug_assert!(off + 8 <= PAGE_SIZE_USIZE);
        if (off & 7) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_cas_64(self.ptr.add(off), expected, desired) })
    }

    #[inline]
    pub fn atomic_rmw_8(&self, off: usize, kind: AtomicRmwKind, operand: u64) -> u64 {
        debug_assert!(off < PAGE_SIZE_USIZE);
        unsafe { raw_atomic_rmw_8(self.ptr.add(off), kind, operand) }
    }

    #[inline]
    pub fn atomic_rmw_16(&self, off: usize, kind: AtomicRmwKind, operand: u64) -> Option<u64> {
        debug_assert!(off + 2 <= PAGE_SIZE_USIZE);
        if (off & 1) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_rmw_16(self.ptr.add(off), kind, operand) })
    }

    #[inline]
    pub fn atomic_rmw_32(&self, off: usize, kind: AtomicRmwKind, operand: u64) -> Option<u64> {
        debug_assert!(off + 4 <= PAGE_SIZE_USIZE);
        if (off & 3) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_rmw_32(self.ptr.add(off), kind, operand) })
    }

    #[inline]
    pub fn atomic_rmw_64(&self, off: usize, kind: AtomicRmwKind, operand: u64) -> Option<u64> {
        debug_assert!(off + 8 <= PAGE_SIZE_USIZE);
        if (off & 7) != 0 {
            return None;
        }
        Some(unsafe { raw_atomic_rmw_64(self.ptr.add(off), kind, operand) })
    }

    /// Data-race-free bulk read from `[off, off + out.len())` within this page.
    #[inline]
    pub fn read_slice(&self, off: usize, out: &mut [u8]) {
        let len = out.len();
        debug_assert!(off + len <= PAGE_SIZE_USIZE);
        if len == 0 {
            return;
        }
        let mut i = 0usize;
        let head = ((8 - (off & 7)) & 7).min(len);
        while i < head {
            out[i] = self.read_u8(off + i);
            i += 1;
        }
        let base = self.ptr;
        let out_ptr = out.as_mut_ptr();
        while i + 32 <= len {
            unsafe {
                let v0 = AtomicU64::from_ptr(base.add(off + i) as *mut u64).load(Ordering::Relaxed);
                let v1 =
                    AtomicU64::from_ptr(base.add(off + i + 8) as *mut u64).load(Ordering::Relaxed);
                let v2 =
                    AtomicU64::from_ptr(base.add(off + i + 16) as *mut u64).load(Ordering::Relaxed);
                let v3 =
                    AtomicU64::from_ptr(base.add(off + i + 24) as *mut u64).load(Ordering::Relaxed);
                (out_ptr.add(i) as *mut u64).write_unaligned(v0);
                (out_ptr.add(i + 8) as *mut u64).write_unaligned(v1);
                (out_ptr.add(i + 16) as *mut u64).write_unaligned(v2);
                (out_ptr.add(i + 24) as *mut u64).write_unaligned(v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            unsafe {
                let v = AtomicU64::from_ptr(base.add(off + i) as *mut u64).load(Ordering::Relaxed);
                (out_ptr.add(i) as *mut u64).write_unaligned(v);
            }
            i += 8;
        }
        while i < len {
            out[i] = self.read_u8(off + i);
            i += 1;
        }
    }

    /// Data-race-free bulk write to `[off, off + data.len())` within this page.
    #[inline]
    pub fn write_slice(&self, off: usize, data: &[u8]) {
        let len = data.len();
        debug_assert!(off + len <= PAGE_SIZE_USIZE);
        if len == 0 {
            return;
        }
        let mut i = 0usize;
        let head = ((8 - (off & 7)) & 7).min(len);
        while i < head {
            self.write_u8(off + i, data[i]);
            i += 1;
        }
        let base = self.ptr;
        let data_ptr = data.as_ptr();
        while i + 32 <= len {
            unsafe {
                let v0 = (data_ptr.add(i) as *const u64).read_unaligned();
                let v1 = (data_ptr.add(i + 8) as *const u64).read_unaligned();
                let v2 = (data_ptr.add(i + 16) as *const u64).read_unaligned();
                let v3 = (data_ptr.add(i + 24) as *const u64).read_unaligned();
                AtomicU64::from_ptr(base.add(off + i) as *mut u64).store(v0, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 8) as *mut u64)
                    .store(v1, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 16) as *mut u64)
                    .store(v2, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 24) as *mut u64)
                    .store(v3, Ordering::Relaxed);
            }
            i += 32;
        }
        while i + 8 <= len {
            unsafe {
                let v = (data_ptr.add(i) as *const u64).read_unaligned();
                AtomicU64::from_ptr(base.add(off + i) as *mut u64).store(v, Ordering::Relaxed);
            }
            i += 8;
        }
        while i < len {
            self.write_u8(off + i, data[i]);
            i += 1;
        }
    }

    /// Data-race-free fill of `[off, off + len)` within this page with `byte`.
    #[inline]
    pub fn fill_slice(&self, off: usize, len: usize, byte: u8) {
        debug_assert!(off + len <= PAGE_SIZE_USIZE);
        if len == 0 {
            return;
        }
        let mut i = 0usize;
        let head = ((8 - (off & 7)) & 7).min(len);
        while i < head {
            self.write_u8(off + i, byte);
            i += 1;
        }
        let pat = u64::from_ne_bytes([byte; 8]);
        let base = self.ptr;
        while i + 32 <= len {
            unsafe {
                AtomicU64::from_ptr(base.add(off + i) as *mut u64).store(pat, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 8) as *mut u64)
                    .store(pat, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 16) as *mut u64)
                    .store(pat, Ordering::Relaxed);
                AtomicU64::from_ptr(base.add(off + i + 24) as *mut u64)
                    .store(pat, Ordering::Relaxed);
            }
            i += 32;
        }
        while i + 8 <= len {
            unsafe {
                AtomicU64::from_ptr(base.add(off + i) as *mut u64).store(pat, Ordering::Relaxed);
            }
            i += 8;
        }
        while i < len {
            self.write_u8(off + i, byte);
            i += 1;
        }
    }
}

#[inline]
fn apply_rmw(old: u64, operand: u64, kind: AtomicRmwKind) -> u64 {
    match kind {
        AtomicRmwKind::Add => old.wrapping_add(operand),
        AtomicRmwKind::And => old & operand,
        AtomicRmwKind::Or => old | operand,
        AtomicRmwKind::Xor => old ^ operand,
        AtomicRmwKind::Swp => operand,
    }
}

struct PageTable {
    /// Sparse fallback for guest addresses `>= arena.size` (or all addresses if flat arena disabled).
    pages: HashMap<u64, Arc<PageCell>, RotFxBuildHasher<12>>,
    /// 1-bit-per-4 KiB-page occupancy bitmap for `[0, arena.size)` so `Perm::NONE` mappings
    /// remain distinct from unmapped pages without polluting `FlatArena::perm_table` bits.
    arena_mapped_bits: Box<[u64]>,
    /// Exact count of mapped 4 KiB pages inside `[0, arena.size)`.
    arena_mapped_pages: usize,
    map_cursor: u64,
}

impl PageTable {
    fn new(arena_size: u64) -> Self {
        let total_pages = (arena_size / PAGE_SIZE) as usize;
        let words = (total_pages + 63) / 64;
        Self {
            pages: HashMap::with_hasher(RotFxBuildHasher::<12>),
            arena_mapped_bits: alloc_zeroed_u64_slice(words),
            arena_mapped_pages: 0,
            map_cursor: MAP_ARENA_START,
        }
    }

    #[inline]
    fn total_mapped_pages(&self) -> usize {
        self.arena_mapped_pages + self.pages.len()
    }

    #[inline]
    fn is_arena_mapped(&self, page_idx: usize) -> bool {
        let word = page_idx >> 6;
        let bit = 1u64 << (page_idx & 63);
        (self.arena_mapped_bits[word] & bit) != 0
    }

    /// Mark `page_idx` mapped in the flat arena. Returns `true` if it was newly mapped.
    #[inline]
    fn set_arena_mapped(&mut self, page_idx: usize) -> bool {
        let word = page_idx >> 6;
        let bit = 1u64 << (page_idx & 63);
        let slot = &mut self.arena_mapped_bits[word];
        if (*slot & bit) == 0 {
            *slot |= bit;
            self.arena_mapped_pages += 1;
            true
        } else {
            false
        }
    }

    /// Mark `page_idx` unmapped in the flat arena. Returns `true` if it was previously mapped.
    #[inline]
    fn clear_arena_mapped(&mut self, page_idx: usize) -> bool {
        let word = page_idx >> 6;
        let bit = 1u64 << (page_idx & 63);
        let slot = &mut self.arena_mapped_bits[word];
        if (*slot & bit) != 0 {
            *slot &= !bit;
            self.arena_mapped_pages -= 1;
            true
        } else {
            false
        }
    }

    #[inline]
    fn is_page_mapped(&self, page_base: u64, arena_size: u64) -> bool {
        if page_base < arena_size {
            self.is_arena_mapped((page_base >> 12) as usize)
        } else {
            self.pages.contains_key(&page_base)
        }
    }

    fn scan_free_range_in_window(
        &self,
        start_from: u64,
        limit_end: u64,
        aligned_size: u64,
        arena_size: u64,
    ) -> Option<u64> {
        let mut candidate = start_from;
        loop {
            let end = candidate.checked_add(aligned_size)?;
            if end > limit_end {
                return None;
            }
            let mut collision = None;
            let mut p = candidate;
            while p < end {
                if self.is_page_mapped(p, arena_size) {
                    collision = Some(p);
                    break;
                }
                p += PAGE_SIZE;
            }
            match collision {
                None => return Some(candidate),
                Some(hit) => {
                    candidate = hit.checked_add(PAGE_SIZE)?;
                }
            }
        }
    }

    fn find_free_map_range(&self, aligned_size: u64, arena_size: u64) -> Result<u64, String> {
        let cursor = page_align_up(self.map_cursor.max(MAP_ARENA_START))?;
        let start = if cursor < MAP_ARENA_START || cursor >= MAP_ARENA_END {
            MAP_ARENA_START
        } else {
            cursor
        };
        if let Some(found) =
            self.scan_free_range_in_window(start, MAP_ARENA_END, aligned_size, arena_size)
        {
            return Ok(found);
        }
        // Wrap around to reuse unmapped space below `map_cursor`.
        if start > MAP_ARENA_START {
            if let Some(found) =
                self.scan_free_range_in_window(MAP_ARENA_START, start, aligned_size, arena_size)
            {
                return Ok(found);
            }
        }
        Err("map arena exhausted".to_string())
    }

    fn map_rw_range(&mut self, arena: &FlatArena, start: u64, end: u64) -> Result<(), String> {
        if start >= end {
            return Ok(());
        }
        let arena_end = end.min(arena.size);
        if start < arena_end {
            arena.commit_pages(start, arena_end - start, Perm::RW.0)?;
            let start_page = (start >> 12) as usize;
            let end_page = (arena_end >> 12) as usize;
            for g in start_page..end_page {
                self.set_arena_mapped(g);
            }
        }
        let sparse_start = start.max(arena.size);
        if sparse_start < end {
            let page_count = ((end - sparse_start) / PAGE_SIZE) as usize;
            self.pages.reserve(page_count);
            let mut page_addr = sparse_start;
            while page_addr < end {
                self.pages
                    .entry(page_addr)
                    .or_insert_with(|| Arc::new(PageCell::new(Perm::RW)));
                page_addr += PAGE_SIZE;
            }
        }
        Ok(())
    }
}

struct AllocMeta {
    block_start: u64,
    block_size: u64,
    user_size: u64,
}

#[derive(Copy, Clone)]
struct FreeSlot {
    addr: u64,
    slab_idx: u32,
    slot_idx: u16,
}

struct FastBinSlab {
    base: u64,
    class_idx: u8,
    slot_sizes: Box<[u16]>,
}

/// Segregated fast-bin heap with 64 KiB slabs + coalescing `BTreeMap` fallback.
///
/// Strict lock order: acquire `GuestHeap` mutex BEFORE `PageTable` RwLock.
struct GuestHeap {
    heap_mapped_end: u64,
    /// Segregated O(1) free lists for sizes in `FAST_BIN_CLASSES`.
    bins: [Vec<FreeSlot>; FAST_BIN_CLASSES.len()],
    /// Allocated 64 KiB fast-bin slabs.
    slabs: Vec<FastBinSlab>,
    /// Maps 64 KiB-aligned slab base address -> index in `slabs`.
    slab_map: HashMap<u64, usize, RotFxBuildHasher<16>>,
    /// Free blocks inside `[HEAP_ARENA_START, heap_mapped_end)` for large/over-aligned allocs.
    free_blocks: BTreeMap<u64, u64>,
    /// Active large/over-aligned heap allocations keyed by returned user address.
    large_allocs: HashMap<u64, AllocMeta, RotFxBuildHasher<4>>,
}

impl GuestHeap {
    fn new() -> Self {
        Self {
            heap_mapped_end: HEAP_ARENA_START,
            bins: std::array::from_fn(|_| Vec::new()),
            slabs: Vec::new(),
            slab_map: HashMap::with_hasher(RotFxBuildHasher::<16>),
            free_blocks: BTreeMap::new(),
            large_allocs: HashMap::with_hasher(RotFxBuildHasher::<4>),
        }
    }

    #[inline]
    fn class_for_size(backed_size: u64) -> Option<usize> {
        if backed_size > 4096 {
            return None;
        }
        for (idx, &cls) in FAST_BIN_CLASSES.iter().enumerate() {
            if backed_size <= cls {
                return Some(idx);
            }
        }
        None
    }

    #[inline]
    fn class_align(class_size: u64) -> u64 {
        1u64 << class_size.trailing_zeros()
    }

    fn grow_slab(
        &mut self,
        class_idx: usize,
        arena: &FlatArena,
        page_table: &RwLock<PageTable>,
        max_pages: usize,
    ) -> Result<(), String> {
        let class_size = FAST_BIN_CLASSES[class_idx];
        let grow_base = self.heap_mapped_end;
        let slab_base = align_up(grow_base, FAST_BIN_SLAB_SIZE)?;
        let new_mapped_end = slab_base
            .checked_add(FAST_BIN_SLAB_SIZE)
            .ok_or_else(|| "heap arena overflow".to_string())?;
        if new_mapped_end > HEAP_ARENA_END {
            return Err("heap arena exhausted".to_string());
        }

        {
            let mut pt = page_table.write().unwrap_or_else(|e| e.into_inner());
            let needed = ((new_mapped_end - grow_base) / PAGE_SIZE) as usize;
            if pt.total_mapped_pages().saturating_add(needed) > max_pages {
                return Err("guest memory limit exceeded".to_string());
            }
            pt.map_rw_range(arena, grow_base, new_mapped_end)?;
        }
        self.heap_mapped_end = new_mapped_end;

        // Preserve any alignment gap before `slab_base` for large/coalescing allocations.
        if slab_base > grow_base {
            self.insert_free_and_coalesce(grow_base, slab_base - grow_base);
        }

        let slot_count = (FAST_BIN_SLAB_SIZE / class_size) as usize;
        let slab_idx_usize = self.slabs.len();
        let slab_idx = u32::try_from(slab_idx_usize)
            .map_err(|_| "fast-bin slab index overflow".to_string())?;
        self.slabs.push(FastBinSlab {
            base: slab_base,
            class_idx: class_idx as u8,
            slot_sizes: vec![SLOT_FREE_SENTINEL; slot_count].into_boxed_slice(),
        });
        self.slab_map.insert(slab_base, slab_idx_usize);

        let bin = &mut self.bins[class_idx];
        bin.reserve(slot_count);
        for slot_idx in (0..slot_count).rev() {
            bin.push(FreeSlot {
                addr: slab_base + (slot_idx as u64) * class_size,
                slab_idx,
                slot_idx: slot_idx as u16,
            });
        }
        Ok(())
    }

    fn alloc(
        &mut self,
        size: u64,
        align: u64,
        arena: &FlatArena,
        page_table: &RwLock<PageTable>,
        max_pages: usize,
    ) -> Result<u64, String> {
        let eff_align = if align == 0 {
            16
        } else {
            align
                .checked_next_power_of_two()
                .ok_or_else(|| format!("invalid alignment {align}"))?
                .max(16)
        };
        let backed_size = align_up(size.max(16), 16)?;

        // Fast path: segregated O(1) fast-bin slab allocator.
        if let Some(class_idx) = Self::class_for_size(backed_size) {
            let class_size = FAST_BIN_CLASSES[class_idx];
            if eff_align <= Self::class_align(class_size) {
                if self.bins[class_idx].is_empty() {
                    self.grow_slab(class_idx, arena, page_table, max_pages)?;
                }
                let slot = self.bins[class_idx]
                    .pop()
                    .expect("slab growth pushed free slots");
                self.slabs[slot.slab_idx as usize].slot_sizes[slot.slot_idx as usize] = size as u16;
                return Ok(slot.addr);
            }
        }

        // Slow path: first-fit coalescing BTreeMap free list.
        let mut chosen: Option<(u64, u64, u64)> = None; // (block_start, block_size, user_addr)
        for (&bstart, &bsize) in &self.free_blocks {
            let bend = bstart.saturating_add(bsize);
            let aligned_addr = match align_up(bstart, eff_align) {
                Ok(a) => a,
                Err(_) => continue,
            };
            let req_end = match aligned_addr.checked_add(backed_size) {
                Some(e) => e,
                None => continue,
            };
            if req_end <= bend {
                chosen = Some((bstart, bsize, aligned_addr));
                break;
            }
        }

        if let Some((bstart, bsize, user_addr)) = chosen {
            self.free_blocks.remove(&bstart);
            let bend = bstart + bsize;
            let user_end = user_addr + backed_size;
            let block_start;
            let block_size;
            if user_addr > bstart {
                let lead = user_addr - bstart;
                if lead >= 16 {
                    self.free_blocks.insert(bstart, lead);
                    block_start = user_addr;
                } else {
                    block_start = bstart;
                }
            } else {
                block_start = bstart;
            }
            if bend > user_end && (bend - user_end) >= 16 {
                self.free_blocks.insert(user_end, bend - user_end);
                block_size = user_end - block_start;
            } else {
                block_size = bend - block_start;
            }

            self.large_allocs.insert(
                user_addr,
                AllocMeta {
                    block_start,
                    block_size,
                    user_size: size,
                },
            );
            return Ok(user_addr);
        }

        // Grow the heap arena by mapping new RW pages.
        let grow_base = self.heap_mapped_end;
        let user_addr = align_up(grow_base, eff_align)?;
        let req_end = user_addr
            .checked_add(backed_size)
            .ok_or_else(|| "heap arena overflow".to_string())?;
        let new_mapped_end = page_align_up(req_end)?;
        if new_mapped_end > HEAP_ARENA_END {
            return Err("heap arena exhausted".to_string());
        }

        {
            let mut pt = page_table.write().unwrap_or_else(|e| e.into_inner());
            let needed = ((new_mapped_end - grow_base) / PAGE_SIZE) as usize;
            if pt.total_mapped_pages().saturating_add(needed) > max_pages {
                return Err("guest memory limit exceeded".to_string());
            }
            pt.map_rw_range(arena, grow_base, new_mapped_end)?;
        }
        self.heap_mapped_end = new_mapped_end;

        let block_start = if user_addr > grow_base && (user_addr - grow_base) >= 16 {
            self.insert_free_and_coalesce(grow_base, user_addr - grow_base);
            user_addr
        } else {
            grow_base
        };
        let block_size = if new_mapped_end > req_end && (new_mapped_end - req_end) >= 16 {
            self.insert_free_and_coalesce(req_end, new_mapped_end - req_end);
            req_end - block_start
        } else {
            new_mapped_end - block_start
        };

        self.large_allocs.insert(
            user_addr,
            AllocMeta {
                block_start,
                block_size,
                user_size: size,
            },
        );
        Ok(user_addr)
    }

    fn free(&mut self, addr: u64) -> Result<(), String> {
        if addr == 0 {
            return Ok(());
        }
        let slab_base = addr & !FAST_BIN_SLAB_MASK;
        if let Some(&slab_idx) = self.slab_map.get(&slab_base) {
            let slab = &mut self.slabs[slab_idx];
            let class_idx = slab.class_idx as usize;
            let class_size = FAST_BIN_CLASSES[class_idx];
            let rel = addr - slab.base;
            if (rel % class_size) != 0 {
                return Err(format!("free on misaligned slab pointer {addr:#x}"));
            }
            let slot_idx = (rel / class_size) as usize;
            if slot_idx >= slab.slot_sizes.len() || slab.slot_sizes[slot_idx] == SLOT_FREE_SENTINEL {
                return Err(format!(
                    "free on invalid or already-freed address {addr:#x}"
                ));
            }
            slab.slot_sizes[slot_idx] = SLOT_FREE_SENTINEL;
            self.bins[class_idx].push(FreeSlot {
                addr,
                slab_idx: slab_idx as u32,
                slot_idx: slot_idx as u16,
            });
            return Ok(());
        }

        let meta = self
            .large_allocs
            .remove(&addr)
            .ok_or_else(|| format!("free on invalid or already-freed address {addr:#x}"))?;
        self.insert_free_and_coalesce(meta.block_start, meta.block_size);
        Ok(())
    }

    fn size_of_alloc(&self, addr: u64) -> Option<u64> {
        if addr == 0 {
            return None;
        }
        let slab_base = addr & !FAST_BIN_SLAB_MASK;
        if let Some(&slab_idx) = self.slab_map.get(&slab_base) {
            let slab = &self.slabs[slab_idx];
            let class_size = FAST_BIN_CLASSES[slab.class_idx as usize];
            let rel = addr - slab.base;
            if (rel % class_size) != 0 {
                return None;
            }
            let slot_idx = (rel / class_size) as usize;
            let sz = *slab.slot_sizes.get(slot_idx)?;
            if sz == SLOT_FREE_SENTINEL {
                return None;
            }
            return Some(sz as u64);
        }
        self.large_allocs.get(&addr).map(|m| m.user_size)
    }

    fn insert_free_and_coalesce(&mut self, mut start: u64, mut size: u64) {
        if size == 0 {
            return;
        }
        if let Some((&prev_start, &prev_size)) = self.free_blocks.range(..start).next_back() {
            if prev_start.saturating_add(prev_size) == start {
                self.free_blocks.remove(&prev_start);
                start = prev_start;
                size = size.saturating_add(prev_size);
            }
        }
        let end = start.saturating_add(size);
        if let Some(&next_size) = self.free_blocks.get(&end) {
            self.free_blocks.remove(&end);
            size = size.saturating_add(next_size);
        }
        self.free_blocks.insert(start, size);
    }
}

/// Concurrent-friendly 4 KiB guest address space backed by a contiguous pure-RW
/// `FlatArena` (`PROT_NONE` reservation + `PROT_READ`/`PROT_WRITE` `mprotect`, zero
/// `PROT_EXEC` / `MAP_JIT`) with transparent sparse `PageTable` fallback for addresses
/// `>= FLAT_ARENA_SIZE`.
pub struct GuestMemory {
    arena: Arc<FlatArena>,
    heap: Mutex<GuestHeap>,
    page_table: RwLock<PageTable>,
    /// Incremented with `Ordering::Release` on `unmap_region`, `set_perm`, and permission overwrites.
    epoch: AtomicU64,
    /// Hard upper bound on mapped 4 KiB pages to prevent runaway guest allocations from OOMing the host.
    max_pages: AtomicUsize,
    /// Fallback mutex strictly for unaligned or cross-page atomic CAS/RMW operations.
    unaligned_atomic_lock: Mutex<()>,
}

// All fields are synchronized (`Arc<FlatArena>`/`Mutex`/`RwLock`/`AtomicU64`), so `GuestMemory` is `Send + Sync`.

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn page_align_down(addr: u64) -> u64 {
    addr & !PAGE_MASK
}

#[inline]
fn page_align_up(addr: u64) -> Result<u64, String> {
    addr.checked_add(PAGE_MASK)
        .map(|v| v & !PAGE_MASK)
        .ok_or_else(|| format!("address overflow aligning up {addr:#x}"))
}

#[inline]
fn align_up(val: u64, align: u64) -> Result<u64, String> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| format!("address overflow aligning {val:#x} to {align:#x}"))
}

impl GuestMemory {
    pub fn new() -> Self {
        let arena = Arc::new(FlatArena::try_new());
        let arena_size = arena.size;
        Self {
            arena,
            heap: Mutex::new(GuestHeap::new()),
            page_table: RwLock::new(PageTable::new(arena_size)),
            epoch: AtomicU64::new(0),
            max_pages: AtomicUsize::new(configured_max_guest_pages()),
            unaligned_atomic_lock: Mutex::new(()),
        }
    }

    /// Return `(flat_mem_base, flat_perm_base, flat_arena_size)` for direct lock-free
    /// flat-arena access in the interpreter, JIT, and POSIX memory stubs.
    /// Returns `(null, null, 0)` if flat arena reservation fell back to sparse mode.
    #[inline]
    pub fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        self.arena.flat_arena_ptrs()
    }

    #[inline]
    pub fn set_max_pages(&self, max_pages: usize) {
        self.max_pages.store(max_pages, Ordering::Release);
    }

    #[inline]
    pub fn mapped_page_count(&self) -> usize {
        self.page_table
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .total_mapped_pages()
    }

    /// Monotonic invalidation epoch for per-vCPU software TLBs.
    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    /// Look up the `Arc<PageCell>` backing `page_base` (must be page-aligned).
    /// Lock-free O(1) for accessible pages inside the flat arena.
    #[inline]
    pub fn lookup_page(&self, page_base: u64) -> Option<Arc<PageCell>> {
        if page_base < self.arena.size && (page_base & PAGE_MASK) == 0 {
            let page_idx = (page_base >> 12) as usize;
            // SAFETY: `page_base < self.arena.size` implies `page_idx < self.arena.perm_table.len()`.
            let p = unsafe { self.arena.perm_table.get_unchecked(page_idx).load(Ordering::Acquire) };
            if p != 0 {
                return Some(Arc::new(PageCell::from_flat(
                    Arc::clone(&self.arena),
                    page_base,
                )));
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            return if pt.is_arena_mapped(page_idx) {
                Some(Arc::new(PageCell::from_flat(
                    Arc::clone(&self.arena),
                    page_base,
                )))
            } else {
                None
            };
        }
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        pt.pages.get(&page_base).cloned()
    }

    #[cold]
    #[inline(never)]
    fn arena_fault_err(&self, addr: u64, op_name: &str, perm_label: &str) -> String {
        let page_idx = (addr >> 12) as usize;
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        if !pt.is_arena_mapped(page_idx) {
            format!("{op_name} fault: unmapped address {addr:#x}")
        } else {
            let perm = Perm(self.arena.perm_table[page_idx].load(Ordering::Acquire));
            format!("{op_name} fault: address {addr:#x} lacks {perm_label} permission (perm={perm:?})")
        }
    }

    /// Map `[base, base + size)` with `perm`. If `base == 0`, allocate a page-aligned region
    /// from the mmap arena starting at `MAP_ARENA_START`.
    /// Existing pages in the range keep their contents and have their permissions updated.
    pub fn map_region(&self, base: u64, size: u64, perm: Perm) -> Result<u64, String> {
        let mut pt = self.page_table.write().unwrap_or_else(|e| e.into_inner());
        if size == 0 {
            return Ok(if base == 0 {
                pt.map_cursor
            } else {
                page_align_down(base)
            });
        }

        let arena_size = self.arena.size;
        let (start, end) = if base == 0 {
            let aligned_size = page_align_up(size)?;
            let found = pt.find_free_map_range(aligned_size, arena_size)?;
            let end = found
                .checked_add(aligned_size)
                .ok_or_else(|| "map_region arena overflow".to_string())?;
            pt.map_cursor = end;
            (found, end)
        } else {
            let start = page_align_down(base);
            let raw_end = base
                .checked_add(size)
                .ok_or_else(|| format!("map_region overflow: base={base:#x} size={size:#x}"))?;
            let end = page_align_up(raw_end)?;
            (start, end)
        };

        let max_pages = self.max_pages.load(Ordering::Acquire);
        let mut new_pages = 0usize;
        let mut check_addr = start;
        while check_addr < end {
            if !pt.is_page_mapped(check_addr, arena_size) {
                new_pages += 1;
            }
            check_addr = check_addr
                .checked_add(PAGE_SIZE)
                .ok_or_else(|| "map_region page walk overflow".to_string())?;
        }
        if pt.total_mapped_pages().saturating_add(new_pages) > max_pages {
            return Err("guest memory limit exceeded".to_string());
        }

        let mut perm_changed = false;

        // Portion inside flat arena: [start, arena_end)
        let arena_end = end.min(arena_size);
        if start < arena_end {
            let bits = perm.0 & FLAT_STATE_PROT_MASK;
            perm_changed |= self.arena.commit_pages_inner(
                start,
                arena_end - start,
                bits,
                bits,
                Some(&self.epoch),
            )?;
            let start_page = (start >> 12) as usize;
            let end_page = (arena_end >> 12) as usize;
            for g in start_page..end_page {
                pt.set_arena_mapped(g);
            }
        }

        // Portion in sparse fallback: [sparse_start, end)
        let sparse_start = start.max(arena_size);
        if sparse_start < end {
            let sparse_new = ((end - sparse_start) / PAGE_SIZE) as usize;
            pt.pages.reserve(sparse_new);
            let mut page_addr = sparse_start;
            while page_addr < end {
                match pt.pages.get(&page_addr) {
                    Some(p) => {
                        if p.perm() != perm {
                            p.set_perm(perm);
                            perm_changed = true;
                        }
                    }
                    None => {
                        pt.pages.insert(page_addr, Arc::new(PageCell::new(perm)));
                    }
                }
                page_addr = page_addr
                    .checked_add(PAGE_SIZE)
                    .ok_or_else(|| "map_region page walk overflow".to_string())?;
            }
        }

        if perm_changed {
            self.epoch.fetch_add(1, Ordering::Release);
        }
        Ok(start)
    }

    /// Map `size` bytes honoring `hint` strictly when `fixed` (`MAP_FIXED`).
    /// When `!fixed`, uses `hint` only if page-aligned `hint >= 0x10000` and
    /// every page in `[h_start, h_end)` is completely free; otherwise allocates
    /// a fresh non-overlapping range from the `mmap` arena.
    pub fn map_region_hint(
        &self,
        hint: u64,
        size: u64,
        perm: Perm,
        fixed: bool,
    ) -> Result<u64, String> {
        if fixed {
            return self.map_region(hint, size, perm);
        }
        let mut pt = self.page_table.write().unwrap_or_else(|e| e.into_inner());
        if size == 0 {
            return Ok(if hint == 0 {
                pt.map_cursor
            } else {
                page_align_down(hint)
            });
        }
        let arena_size = self.arena.size;
        let aligned_size = page_align_up(size)?;
        let (start, end) = if hint >= GUEST_NULL_GUARD_END {
            let h_start = page_align_down(hint);
            let h_raw_end = hint
                .checked_add(size)
                .ok_or_else(|| format!("map_region_hint overflow: hint={hint:#x} size={size:#x}"))?;
            let h_end = page_align_up(h_raw_end)?;
            let mut free = true;
            let mut p = h_start;
            while p < h_end {
                if pt.is_page_mapped(p, arena_size) {
                    free = false;
                    break;
                }
                p = p
                    .checked_add(PAGE_SIZE)
                    .ok_or_else(|| "map_region_hint page walk overflow".to_string())?;
            }
            if free {
                if h_start >= MAP_ARENA_START && h_end <= MAP_ARENA_END && h_end > pt.map_cursor {
                    pt.map_cursor = h_end;
                }
                (h_start, h_end)
            } else {
                let found = pt.find_free_map_range(aligned_size, arena_size)?;
                let end = found
                    .checked_add(aligned_size)
                    .ok_or_else(|| "map_region_hint arena overflow".to_string())?;
                pt.map_cursor = end;
                (found, end)
            }
        } else {
            let found = pt.find_free_map_range(aligned_size, arena_size)?;
            let end = found
                .checked_add(aligned_size)
                .ok_or_else(|| "map_region_hint arena overflow".to_string())?;
            pt.map_cursor = end;
            (found, end)
        };

        let max_pages = self.max_pages.load(Ordering::Acquire);
        let new_pages = ((end - start) / PAGE_SIZE) as usize;
        if pt.total_mapped_pages().saturating_add(new_pages) > max_pages {
            return Err("guest memory limit exceeded".to_string());
        }

        let arena_end = end.min(arena_size);
        if start < arena_end {
            self.arena.commit_pages(start, arena_end - start, perm.0)?;
            let start_page = (start >> 12) as usize;
            let end_page = (arena_end >> 12) as usize;
            for g in start_page..end_page {
                pt.set_arena_mapped(g);
            }
        }
        let sparse_start = start.max(arena_size);
        if sparse_start < end {
            pt.pages.reserve(((end - sparse_start) / PAGE_SIZE) as usize);
            let mut page_addr = sparse_start;
            while page_addr < end {
                pt.pages.insert(page_addr, Arc::new(PageCell::new(perm)));
                page_addr = page_addr
                    .checked_add(PAGE_SIZE)
                    .ok_or_else(|| "map_region_hint page walk overflow".to_string())?;
            }
        }
        Ok(start)
    }

    pub fn unmap_region(&self, base: u64, size: u64) -> Result<(), String> {
        if size == 0 {
            return Ok(());
        }
        let start = page_align_down(base);
        let raw_end = base
            .checked_add(size)
            .ok_or_else(|| format!("unmap_region overflow: base={base:#x} size={size:#x}"))?;
        let end = page_align_up(raw_end)?;

        let mut pt = self.page_table.write().unwrap_or_else(|e| e.into_inner());
        let arena_size = self.arena.size;
        let mut removed_any = false;
        let mut removed_arena = false;

        let arena_end = end.min(arena_size);
        if start < arena_end {
            let start_page = (start >> 12) as usize;
            let end_page = (arena_end >> 12) as usize;
            for g in start_page..end_page {
                if pt.clear_arena_mapped(g) {
                    removed_any = true;
                    removed_arena = true;
                }
            }
        }

        let sparse_start = start.max(arena_size);
        if sparse_start < end {
            let mut page_addr = sparse_start;
            while page_addr < end {
                if pt.pages.remove(&page_addr).is_some() {
                    removed_any = true;
                }
                if page_addr == u64::MAX - PAGE_MASK {
                    break;
                }
                page_addr += PAGE_SIZE;
            }
        }

        if removed_arena {
            self.arena.decommit_pages_inner(
                start,
                arena_end - start,
                Some(&self.epoch),
            )?;
        } else if removed_any {
            self.epoch.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    pub fn set_perm(&self, base: u64, size: u64, perm: Perm) -> Result<(), String> {
        if size == 0 {
            return Ok(());
        }
        let start = page_align_down(base);
        let raw_end = base
            .checked_add(size)
            .ok_or_else(|| format!("set_perm overflow: base={base:#x} size={size:#x}"))?;
        let end = page_align_up(raw_end)?;

        let pt = self.page_table.write().unwrap_or_else(|e| e.into_inner());
        let arena_size = self.arena.size;

        // Validate every page is mapped before modifying any permissions.
        let mut check_addr = start;
        while check_addr < end {
            if !pt.is_page_mapped(check_addr, arena_size) {
                return Err(format!("set_perm on unmapped page {check_addr:#x}"));
            }
            if check_addr == u64::MAX - PAGE_MASK {
                break;
            }
            check_addr += PAGE_SIZE;
        }

        let arena_end = end.min(arena_size);
        let sparse_start = start.max(arena_size);
        if sparse_start < end {
            let mut page_addr = sparse_start;
            while page_addr < end {
                let page = pt.pages.get(&page_addr).expect("page validated above");
                page.set_perm(perm);
                if page_addr == u64::MAX - PAGE_MASK {
                    break;
                }
                page_addr += PAGE_SIZE;
            }
        }

        if start < arena_end {
            let bits = perm.0 & FLAT_STATE_PROT_MASK;
            self.arena.protect_pages_inner(
                start,
                arena_end - start,
                bits,
                bits,
                Some(&self.epoch),
            )?;
        } else {
            self.epoch.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    #[inline]
    pub fn is_mapped(&self, addr: u64) -> bool {
        if addr < self.arena.size {
            let page_idx = (addr >> 12) as usize;
            // SAFETY: `addr < self.arena.size` implies `page_idx < self.arena.perm_table.len()`.
            if unsafe { self.arena.perm_table.get_unchecked(page_idx).load(Ordering::Acquire) } != 0
            {
                return true;
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            return pt.is_arena_mapped(page_idx);
        }
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        pt.pages.contains_key(&page_align_down(addr))
    }

    #[inline]
    pub fn page_perm(&self, addr: u64) -> Option<Perm> {
        if addr < self.arena.size {
            let page_idx = (addr >> 12) as usize;
            // SAFETY: `addr < self.arena.size` implies `page_idx < self.arena.perm_table.len()`.
            let p = unsafe { self.arena.perm_table.get_unchecked(page_idx).load(Ordering::Acquire) };
            if p != 0 {
                return Some(Perm(p));
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            return if pt.is_arena_mapped(page_idx) {
                Some(Perm::NONE)
            } else {
                None
            };
        }
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        pt.pages.get(&page_align_down(addr)).map(|p| p.perm())
    }

    /// Aligned malloc-style allocator in the heap arena starting at `HEAP_ARENA_START`.
    /// Uses O(1) segregated fast-bin slabs for sizes `<= 4096` and falls back to coalescing
    /// `BTreeMap` free list for larger or over-aligned allocations.
    pub fn alloc(&self, size: u64, align: u64) -> Result<u64, String> {
        let max_pages = self.max_pages.load(Ordering::Acquire);
        let mut heap = self.heap.lock().unwrap_or_else(|e| e.into_inner());
        heap.alloc(size, align, &self.arena, &self.page_table, max_pages)
    }

    pub fn free(&self, addr: u64) -> Result<(), String> {
        if addr == 0 {
            return Ok(());
        }
        let mut heap = self.heap.lock().unwrap_or_else(|e| e.into_inner());
        heap.free(addr)
    }

    pub fn size_of_alloc(&self, addr: u64) -> Option<u64> {
        let heap = self.heap.lock().unwrap_or_else(|e| e.into_inner());
        heap.size_of_alloc(addr)
    }

    /// Lock-free permission validation for a range entirely inside `[0, self.arena.size)`.
    #[inline]
    fn check_arena_range_perm(
        &self,
        addr: u64,
        end: u64,
        required_mask: u8,
        op_name: &str,
        perm_label: &str,
    ) -> Result<(), String> {
        debug_assert!(addr < end && end <= self.arena.size);
        let first_page = (addr >> 12) as usize;
        let last_page = ((end - 1) >> 12) as usize;
        for p in first_page..=last_page {
            // SAFETY: `end <= self.arena.size` guarantees `p < self.arena.perm_table.len()`.
            let perm = unsafe { self.arena.perm_table.get_unchecked(p).load(Ordering::Acquire) };
            if (perm & required_mask) != required_mask {
                let fault_addr = if p == first_page {
                    addr
                } else {
                    (p as u64) << 12
                };
                return Err(self.arena_fault_err(fault_addr, op_name, perm_label));
            }
        }
        Ok(())
    }

    fn validate_range_locked(
        &self,
        pt: &PageTable,
        addr: u64,
        len: usize,
        need_read: bool,
        need_write: bool,
        op_name: &str,
    ) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let arena_size = self.arena.size;
        let mut cur_addr = addr;
        let mut remaining = len;
        while remaining > 0 {
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let perm = if page_base < arena_size {
                let page_idx = (page_base >> 12) as usize;
                if !pt.is_arena_mapped(page_idx) {
                    return Err(format!("{op_name} fault: unmapped address {cur_addr:#x}"));
                }
                Perm(self.arena.perm_table[page_idx].load(Ordering::Acquire))
            } else {
                let page = pt
                    .pages
                    .get(&page_base)
                    .ok_or_else(|| format!("{op_name} fault: unmapped address {cur_addr:#x}"))?;
                page.perm()
            };
            if need_read && !perm.can_read() {
                return Err(format!(
                    "{op_name} fault: address {cur_addr:#x} lacks READ permission (perm={perm:?})"
                ));
            }
            if need_write && !perm.can_write() {
                return Err(format!(
                    "{op_name} fault: address {cur_addr:#x} lacks WRITE permission (perm={perm:?})"
                ));
            }
            let chunk = remaining.min(PAGE_SIZE_USIZE - page_off);
            remaining -= chunk;
            if remaining > 0 {
                cur_addr = cur_addr
                    .checked_add(chunk as u64)
                    .ok_or_else(|| format!("{op_name} fault: address overflow at {cur_addr:#x}"))?;
            }
        }
        Ok(())
    }

    pub fn read_bytes(&self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        let len = out.len();
        if len == 0 {
            return Ok(());
        }
        let end = addr
            .checked_add(len as u64)
            .ok_or_else(|| format!("read fault: address overflow at {addr:#x}"))?;
        if end <= self.arena.size {
            self.check_arena_range_perm(addr, end, Perm::READ.0, "read", "READ")?;
            // SAFETY: every touched page in `[addr, end)` is mapped with READ (`PROT_READ`+)
            // inside `[0, self.arena.size)`, and `out` is a disjoint uniquely borrowed host buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.arena.base.add(addr as usize),
                    out.as_mut_ptr(),
                    len,
                );
            }
            return Ok(());
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let arena_size = self.arena.size;
        let mut cur_addr = addr;
        let mut offset = 0usize;
        while offset < len {
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let chunk = (len - offset).min(PAGE_SIZE_USIZE - page_off);
            if page_base < arena_size {
                let page_idx = (page_base >> 12) as usize;
                if !pt.is_arena_mapped(page_idx) {
                    return Err(format!("read fault: unmapped address {cur_addr:#x}"));
                }
                let perm = Perm(self.arena.perm_table[page_idx].load(Ordering::Acquire));
                if !perm.can_read() {
                    return Err(format!(
                        "read fault: address {cur_addr:#x} lacks READ permission (perm={perm:?})"
                    ));
                }
                // SAFETY: page is mapped with READ inside flat arena.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.arena.base.add(cur_addr as usize),
                        out.as_mut_ptr().add(offset),
                        chunk,
                    );
                }
            } else {
                let page = pt
                    .pages
                    .get(&page_base)
                    .ok_or_else(|| format!("read fault: unmapped address {cur_addr:#x}"))?;
                let perm = page.perm();
                if !perm.can_read() {
                    return Err(format!(
                        "read fault: address {cur_addr:#x} lacks READ permission (perm={perm:?})"
                    ));
                }
                page.read_slice(page_off, &mut out[offset..offset + chunk]);
            }
            offset += chunk;
            if offset < len {
                cur_addr = cur_addr
                    .checked_add(chunk as u64)
                    .ok_or_else(|| format!("read fault: address overflow at {cur_addr:#x}"))?;
            }
        }
        Ok(())
    }

    pub fn write_bytes(&self, addr: u64, data: &[u8]) -> Result<(), String> {
        let len = data.len();
        if len == 0 {
            return Ok(());
        }
        let end = addr
            .checked_add(len as u64)
            .ok_or_else(|| format!("write fault: address overflow at {addr:#x}"))?;
        if end <= self.arena.size {
            // Validate ALL touched pages BEFORE writing a single byte (atomic cross-page fault).
            self.check_arena_range_perm(addr, end, Perm::WRITE.0, "write", "WRITE")?;
            // SAFETY: every touched page in `[addr, end)` is mapped with WRITE (`PROT_READ|PROT_WRITE`)
            // inside `[0, self.arena.size)`, and `data` is a valid host slice.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    self.arena.base.add(addr as usize),
                    len,
                );
            }
            return Ok(());
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        self.validate_range_locked(&pt, addr, len, false, true, "write")?;

        let arena_size = self.arena.size;
        let mut cur_addr = addr;
        let mut offset = 0usize;
        while offset < len {
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let chunk = (len - offset).min(PAGE_SIZE_USIZE - page_off);
            if page_base < arena_size {
                // SAFETY: page validated above with WRITE inside flat arena.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr().add(offset),
                        self.arena.base.add(cur_addr as usize),
                        chunk,
                    );
                }
            } else {
                let page = pt.pages.get(&page_base).expect("page validated above");
                page.write_slice(page_off, &data[offset..offset + chunk]);
            }
            offset += chunk;
            if offset < len {
                cur_addr += chunk as u64;
            }
        }
        Ok(())
    }

    /// Write bytes to mapped pages ignoring software permissions (used by loaders writing
    /// pre-relocated segments that were already marked RX/READ).
    pub fn write_bytes_force(&self, addr: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let end = addr
            .checked_add(data.len() as u64)
            .ok_or_else(|| format!("write_force fault: overflow at {addr:#x}"))?;
        let arena_size = self.arena.size;

        if addr < arena_size {
            // Take write lock so temporary host RW upgrade/restore cannot race with mprotect/unmap.
            let pt = self.page_table.write().unwrap_or_else(|e| e.into_inner());
            let mut cur_addr = addr;
            let mut remaining = data.len();
            while remaining > 0 {
                let page_base = page_align_down(cur_addr);
                let page_off = (cur_addr - page_base) as usize;
                if !pt.is_page_mapped(page_base, arena_size) {
                    return Err(format!("write_force fault: unmapped address {cur_addr:#x}"));
                }
                let chunk = remaining.min(PAGE_SIZE_USIZE - page_off);
                remaining -= chunk;
                if remaining > 0 {
                    cur_addr += chunk as u64;
                }
            }

            let arena_end = end.min(arena_size);
            let arena_bytes = (arena_end - addr) as usize;
            self.arena.write_bytes_force(addr, &data[..arena_bytes])?;

            if arena_bytes < data.len() {
                let mut cur_addr = arena_end;
                let mut offset = arena_bytes;
                while offset < data.len() {
                    let page_base = page_align_down(cur_addr);
                    let page_off = (cur_addr - page_base) as usize;
                    let page = pt.pages.get(&page_base).expect("page validated above");
                    let chunk = (data.len() - offset).min(PAGE_SIZE_USIZE - page_off);
                    page.write_slice(page_off, &data[offset..offset + chunk]);
                    offset += chunk;
                    if offset < data.len() {
                        cur_addr += chunk as u64;
                    }
                }
            }
            return Ok(());
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let mut cur_addr = addr;
        let mut offset = 0usize;
        while offset < data.len() {
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("write_force fault: unmapped address {cur_addr:#x}"))?;
            let chunk = (data.len() - offset).min(PAGE_SIZE_USIZE - page_off);
            page.write_slice(page_off, &data[offset..offset + chunk]);
            offset += chunk;
            if offset < data.len() {
                cur_addr = cur_addr
                    .checked_add(chunk as u64)
                    .ok_or_else(|| format!("write_force fault: overflow at {cur_addr:#x}"))?;
            }
        }
        Ok(())
    }

    /// Copy `len` bytes from `src` to `dst` within guest memory, handling overlapping ranges
    /// safely like `memmove`.
    pub fn copy_within_guest(&self, dst: u64, src: u64, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let src_end = src
            .checked_add(len as u64)
            .ok_or_else(|| format!("copy_src fault: address overflow at {src:#x}"))?;
        let dst_end = dst
            .checked_add(len as u64)
            .ok_or_else(|| format!("copy_dst fault: address overflow at {dst:#x}"))?;
        if src_end <= self.arena.size && dst_end <= self.arena.size {
            self.check_arena_range_perm(src, src_end, Perm::READ.0, "copy_src", "READ")?;
            self.check_arena_range_perm(dst, dst_end, Perm::WRITE.0, "copy_dst", "WRITE")?;
            if dst == src {
                return Ok(());
            }
            // SAFETY: both ranges are validated inside `[0, self.arena.size)` with READ/WRITE;
            // `std::ptr::copy` handles overlapping `memmove` safely in one native SIMD pass.
            unsafe {
                std::ptr::copy(
                    self.arena.base.add(src as usize),
                    self.arena.base.add(dst as usize),
                    len,
                );
            }
            return Ok(());
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        self.validate_range_locked(&pt, src, len, true, false, "copy_src")?;
        self.validate_range_locked(&pt, dst, len, false, true, "copy_dst")?;
        if dst == src {
            return Ok(());
        }

        let arena_size = self.arena.size;
        let overlap_backward = dst > src && dst < src_end;
        let mut tmp = [0u8; PAGE_SIZE_USIZE];

        if !overlap_backward {
            let mut copied = 0usize;
            while copied < len {
                let s_addr = src + copied as u64;
                let d_addr = dst + copied as u64;
                let s_pb = page_align_down(s_addr);
                let s_off = (s_addr - s_pb) as usize;
                let d_pb = page_align_down(d_addr);
                let d_off = (d_addr - d_pb) as usize;
                let chunk = (len - copied)
                    .min(PAGE_SIZE_USIZE - s_off)
                    .min(PAGE_SIZE_USIZE - d_off);
                let s_ptr = if s_pb < arena_size {
                    unsafe { self.arena.base.add(s_addr as usize) }
                } else {
                    unsafe { pt.pages.get(&s_pb).expect("src validated").as_ptr().add(s_off) }
                };
                let d_ptr = if d_pb < arena_size {
                    unsafe { self.arena.base.add(d_addr as usize) }
                } else {
                    unsafe { pt.pages.get(&d_pb).expect("dst validated").as_ptr().add(d_off) }
                };
                if s_pb == d_pb {
                    // SAFETY: both slices lie in the same validated page.
                    unsafe {
                        std::ptr::copy_nonoverlapping(s_ptr, tmp.as_mut_ptr(), chunk);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), d_ptr, chunk);
                    }
                } else {
                    // SAFETY: distinct validated pages cannot overlap.
                    unsafe {
                        std::ptr::copy_nonoverlapping(s_ptr, d_ptr, chunk);
                    }
                }
                copied += chunk;
            }
        } else {
            let mut remaining = len;
            while remaining > 0 {
                let s_end = src + remaining as u64;
                let d_end = dst + remaining as u64;
                let s_end_off = (s_end & PAGE_MASK) as usize;
                let d_end_off = (d_end & PAGE_MASK) as usize;
                let s_avail = if s_end_off == 0 {
                    PAGE_SIZE_USIZE
                } else {
                    s_end_off
                };
                let d_avail = if d_end_off == 0 {
                    PAGE_SIZE_USIZE
                } else {
                    d_end_off
                };
                let chunk = remaining.min(s_avail).min(d_avail);
                let s_addr = s_end - chunk as u64;
                let d_addr = d_end - chunk as u64;
                let s_pb = page_align_down(s_addr);
                let s_off = (s_addr - s_pb) as usize;
                let d_pb = page_align_down(d_addr);
                let d_off = (d_addr - d_pb) as usize;
                let s_ptr = if s_pb < arena_size {
                    unsafe { self.arena.base.add(s_addr as usize) }
                } else {
                    unsafe { pt.pages.get(&s_pb).expect("src validated").as_ptr().add(s_off) }
                };
                let d_ptr = if d_pb < arena_size {
                    unsafe { self.arena.base.add(d_addr as usize) }
                } else {
                    unsafe { pt.pages.get(&d_pb).expect("dst validated").as_ptr().add(d_off) }
                };
                if s_pb == d_pb {
                    unsafe {
                        std::ptr::copy_nonoverlapping(s_ptr, tmp.as_mut_ptr(), chunk);
                        std::ptr::copy_nonoverlapping(tmp.as_ptr(), d_ptr, chunk);
                    }
                } else {
                    unsafe {
                        std::ptr::copy_nonoverlapping(s_ptr, d_ptr, chunk);
                    }
                }
                remaining -= chunk;
            }
        }
        Ok(())
    }

    /// Fill `[dst, dst + len)` in guest memory with `byte`.
    pub fn fill_guest(&self, dst: u64, byte: u8, len: usize) -> Result<(), String> {
        if len == 0 {
            return Ok(());
        }
        let end = dst
            .checked_add(len as u64)
            .ok_or_else(|| format!("fill fault: address overflow at {dst:#x}"))?;
        if end <= self.arena.size {
            self.check_arena_range_perm(dst, end, Perm::WRITE.0, "fill", "WRITE")?;
            // SAFETY: every touched page in `[dst, end)` is mapped with WRITE inside flat arena.
            unsafe {
                std::ptr::write_bytes(self.arena.base.add(dst as usize), byte, len);
            }
            return Ok(());
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        self.validate_range_locked(&pt, dst, len, false, true, "fill")?;

        let arena_size = self.arena.size;
        let mut cur_addr = dst;
        let mut remaining = len;
        while remaining > 0 {
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let chunk = remaining.min(PAGE_SIZE_USIZE - page_off);
            if page_base < arena_size {
                unsafe {
                    std::ptr::write_bytes(self.arena.base.add(cur_addr as usize), byte, chunk);
                }
            } else {
                let page = pt.pages.get(&page_base).expect("page validated");
                page.fill_slice(page_off, chunk, byte);
            }
            remaining -= chunk;
            if remaining > 0 {
                cur_addr += chunk as u64;
            }
        }
        Ok(())
    }

    /// Lexicographically compare `[a, a + len)` and `[b, b + len)` in guest memory.
    pub fn compare_guest(&self, a: u64, b: u64, len: usize) -> Result<CmpOrdering, String> {
        if len == 0 {
            return Ok(CmpOrdering::Equal);
        }
        let arena_size = self.arena.size;
        let mut offset = 0usize;
        if arena_size > 0 && a < arena_size && b < arena_size {
            while offset < len {
                let addr_a = a
                    .checked_add(offset as u64)
                    .ok_or_else(|| format!("compare fault: overflow at {a:#x}"))?;
                let addr_b = b
                    .checked_add(offset as u64)
                    .ok_or_else(|| format!("compare fault: overflow at {b:#x}"))?;
                if addr_a >= arena_size || addr_b >= arena_size {
                    break;
                }
                let off_a = (addr_a & PAGE_MASK) as usize;
                let off_b = (addr_b & PAGE_MASK) as usize;
                let pa = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr_a >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (pa & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr_a, "compare", "READ"));
                }
                let pb = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr_b >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (pb & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr_b, "compare", "READ"));
                }
                let chunk = (len - offset)
                    .min(PAGE_SIZE_USIZE - off_a)
                    .min(PAGE_SIZE_USIZE - off_b);
                // SAFETY: both pages are validated READ inside flat arena.
                let (sa, sb) = unsafe {
                    (
                        std::slice::from_raw_parts(self.arena.base.add(addr_a as usize), chunk),
                        std::slice::from_raw_parts(self.arena.base.add(addr_b as usize), chunk),
                    )
                };
                match sa.cmp(sb) {
                    CmpOrdering::Equal => {}
                    ord => return Ok(ord),
                }
                offset += chunk;
            }
            if offset >= len {
                return Ok(CmpOrdering::Equal);
            }
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let mut buf_a = [0u8; PAGE_SIZE_USIZE];
        let mut buf_b = [0u8; PAGE_SIZE_USIZE];
        while offset < len {
            let addr_a = a
                .checked_add(offset as u64)
                .ok_or_else(|| format!("compare fault: overflow at {a:#x}"))?;
            let addr_b = b
                .checked_add(offset as u64)
                .ok_or_else(|| format!("compare fault: overflow at {b:#x}"))?;
            let pb_a = page_align_down(addr_a);
            let off_a = (addr_a - pb_a) as usize;
            let pb_b = page_align_down(addr_b);
            let off_b = (addr_b - pb_b) as usize;
            let chunk = (len - offset)
                .min(PAGE_SIZE_USIZE - off_a)
                .min(PAGE_SIZE_USIZE - off_b);

            if pb_a < arena_size {
                let page_idx = (pb_a >> 12) as usize;
                if !pt.is_arena_mapped(page_idx) {
                    return Err(format!("compare fault: unmapped address {addr_a:#x}"));
                }
                if (self.arena.perm_table[page_idx].load(Ordering::Acquire) & Perm::READ.0) == 0 {
                    return Err(format!(
                        "compare fault: address {addr_a:#x} lacks READ permission"
                    ));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.arena.base.add(addr_a as usize),
                        buf_a.as_mut_ptr(),
                        chunk,
                    );
                }
            } else {
                let page_a = pt
                    .pages
                    .get(&pb_a)
                    .ok_or_else(|| format!("compare fault: unmapped address {addr_a:#x}"))?;
                if !page_a.perm().can_read() {
                    return Err(format!(
                        "compare fault: address {addr_a:#x} lacks READ permission"
                    ));
                }
                page_a.read_slice(off_a, &mut buf_a[..chunk]);
            }

            if pb_b < arena_size {
                let page_idx = (pb_b >> 12) as usize;
                if !pt.is_arena_mapped(page_idx) {
                    return Err(format!("compare fault: unmapped address {addr_b:#x}"));
                }
                if (self.arena.perm_table[page_idx].load(Ordering::Acquire) & Perm::READ.0) == 0 {
                    return Err(format!(
                        "compare fault: address {addr_b:#x} lacks READ permission"
                    ));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.arena.base.add(addr_b as usize),
                        buf_b.as_mut_ptr(),
                        chunk,
                    );
                }
            } else {
                let page_b = pt
                    .pages
                    .get(&pb_b)
                    .ok_or_else(|| format!("compare fault: unmapped address {addr_b:#x}"))?;
                if !page_b.perm().can_read() {
                    return Err(format!(
                        "compare fault: address {addr_b:#x} lacks READ permission"
                    ));
                }
                page_b.read_slice(off_b, &mut buf_b[..chunk]);
            }

            if buf_a[..chunk] != buf_b[..chunk] {
                return Ok(buf_a[..chunk].cmp(&buf_b[..chunk]));
            }
            offset += chunk;
        }
        Ok(CmpOrdering::Equal)
    }

    /// Return the length (excluding the NUL terminator) of the C string at `addr`, capped at `max_len`.
    pub fn cstr_len_guest(&self, addr: u64, max_len: usize) -> Result<usize, String> {
        if max_len == 0 {
            return Ok(0);
        }
        let arena_size = self.arena.size;
        let mut scanned = 0usize;
        if arena_size > 0 && addr < arena_size {
            while scanned < max_len {
                let cur_addr = addr
                    .checked_add(scanned as u64)
                    .ok_or_else(|| format!("cstr_len fault: overflow at {addr:#x}"))?;
                if cur_addr >= arena_size {
                    break;
                }
                let page_off = (cur_addr & PAGE_MASK) as usize;
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((cur_addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(cur_addr, "cstr_len", "READ"));
                }
                let chunk = (max_len - scanned).min(PAGE_SIZE_USIZE - page_off);
                // SAFETY: page is validated READ inside flat arena.
                let ptr = unsafe { self.arena.base.add(cur_addr as usize) };
                #[cfg(unix)]
                {
                    let hit = unsafe { libc::memchr(ptr as *const libc::c_void, 0, chunk) };
                    if !hit.is_null() {
                        let pos = (hit as usize) - (ptr as usize);
                        return Ok(scanned + pos);
                    }
                }
                #[cfg(not(unix))]
                {
                    let slice = unsafe { std::slice::from_raw_parts(ptr, chunk) };
                    if let Some(pos) = slice.iter().position(|&b| b == 0) {
                        return Ok(scanned + pos);
                    }
                }
                scanned += chunk;
            }
            if scanned >= max_len {
                return Ok(max_len);
            }
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let mut buf = [0u8; PAGE_SIZE_USIZE];
        while scanned < max_len {
            let cur_addr = addr
                .checked_add(scanned as u64)
                .ok_or_else(|| format!("cstr_len fault: overflow at {addr:#x}"))?;
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("cstr_len fault: unmapped address {cur_addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!(
                    "cstr_len fault: address {cur_addr:#x} lacks READ permission"
                ));
            }
            let chunk = (max_len - scanned).min(PAGE_SIZE_USIZE - page_off);
            page.read_slice(page_off, &mut buf[..chunk]);
            if let Some(pos) = buf[..chunk].iter().position(|&b| b == 0) {
                return Ok(scanned + pos);
            }
            scanned += chunk;
        }
        Ok(max_len)
    }

    /// Fetch a 32-bit little-endian instruction word from mapped memory.
    /// Permits any mapped page with `READ` or `EXEC` permission.
    pub fn read_insn_u32(&self, addr: u64) -> Result<u32, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 4 <= PAGE_SIZE_USIZE && addr < self.arena.size {
            let page_idx = (addr >> 12) as usize;
            let perm = unsafe {
                self.arena
                    .perm_table
                    .get_unchecked(page_idx)
                    .load(Ordering::Acquire)
            };
            if (perm & (Perm::EXEC.0 | Perm::READ.0)) == 0 {
                return Err(self.arena_fault_err(addr, "fetch", "EXEC/READ"));
            }
            // SAFETY: page is mapped with READ or EXEC (host `PROT_READ`+) and `page_off + 4 <= 4096`.
            return Ok(unsafe { raw_read_u32(self.arena.base.add(addr as usize)) });
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let arena_size = self.arena.size;
        let page_base = page_align_down(addr);
        if page_off + 4 <= PAGE_SIZE_USIZE {
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("fetch fault: unmapped address {addr:#x}"))?;
            let perm = page.perm();
            if !(perm.can_exec() || perm.can_read()) {
                return Err(format!(
                    "fetch fault: address {addr:#x} lacks EXEC/READ permission (perm={perm:?})"
                ));
            }
            return Ok(page.read_u32(page_off));
        }

        let mut buf = [0u8; 4];
        for (i, slot) in buf.iter_mut().enumerate() {
            let a = addr
                .checked_add(i as u64)
                .ok_or_else(|| format!("fetch fault: overflow at {addr:#x}"))?;
            let pb = page_align_down(a);
            let po = (a - pb) as usize;
            if pb < arena_size {
                let page_idx = (pb >> 12) as usize;
                if !pt.is_arena_mapped(page_idx) {
                    return Err(format!("fetch fault: unmapped address {a:#x}"));
                }
                let perm = Perm(self.arena.perm_table[page_idx].load(Ordering::Acquire));
                if !(perm.can_exec() || perm.can_read()) {
                    return Err(format!(
                        "fetch fault: address {a:#x} lacks EXEC/READ permission (perm={perm:?})"
                    ));
                }
                *slot = unsafe { raw_read_u8(self.arena.base.add(a as usize)) };
            } else {
                let page = pt
                    .pages
                    .get(&pb)
                    .ok_or_else(|| format!("fetch fault: unmapped address {a:#x}"))?;
                let perm = page.perm();
                if !(perm.can_exec() || perm.can_read()) {
                    return Err(format!(
                        "fetch fault: address {a:#x} lacks EXEC/READ permission (perm={perm:?})"
                    ));
                }
                *slot = page.read_u8(po);
            }
        }
        Ok(u32::from_le_bytes(buf))
    }

    #[inline]
    pub fn read_u8(&self, addr: u64) -> Result<u8, String> {
        if addr < self.arena.size {
            let page_idx = (addr >> 12) as usize;
            let perm = unsafe {
                self.arena
                    .perm_table
                    .get_unchecked(page_idx)
                    .load(Ordering::Acquire)
            };
            if (perm & Perm::READ.0) == 0 {
                return Err(self.arena_fault_err(addr, "read", "READ"));
            }
            return Ok(unsafe { raw_read_u8(self.arena.base.add(addr as usize)) });
        }
        let page_base = page_align_down(addr);
        let page_off = (addr - page_base) as usize;
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let page = pt
            .pages
            .get(&page_base)
            .ok_or_else(|| format!("read fault: unmapped address {addr:#x}"))?;
        if !page.perm().can_read() {
            return Err(format!("read fault: address {addr:#x} lacks READ permission"));
        }
        Ok(page.read_u8(page_off))
    }

    #[inline]
    pub fn read_u16(&self, addr: u64) -> Result<u16, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 2 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr, "read", "READ"));
                }
                return Ok(unsafe { raw_read_u16(self.arena.base.add(addr as usize)) });
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("read fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!("read fault: address {addr:#x} lacks READ permission"));
            }
            return Ok(page.read_u16(page_off));
        }
        let mut buf = [0u8; 2];
        self.read_bytes(addr, &mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    #[inline]
    pub fn read_u32(&self, addr: u64) -> Result<u32, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 4 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr, "read", "READ"));
                }
                return Ok(unsafe { raw_read_u32(self.arena.base.add(addr as usize)) });
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("read fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!("read fault: address {addr:#x} lacks READ permission"));
            }
            return Ok(page.read_u32(page_off));
        }
        let mut buf = [0u8; 4];
        self.read_bytes(addr, &mut buf)?;
        Ok(u32::from_le_bytes(buf))
    }

    #[inline]
    pub fn read_u64(&self, addr: u64) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 8 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr, "read", "READ"));
                }
                return Ok(unsafe { raw_read_u64(self.arena.base.add(addr as usize)) });
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("read fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!("read fault: address {addr:#x} lacks READ permission"));
            }
            return Ok(page.read_u64(page_off));
        }
        let mut buf = [0u8; 8];
        self.read_bytes(addr, &mut buf)?;
        Ok(u64::from_le_bytes(buf))
    }

    #[inline]
    pub fn read_u128(&self, addr: u64) -> Result<u128, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 16 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(addr, "read", "READ"));
                }
                return Ok(unsafe { raw_read_u128(self.arena.base.add(addr as usize)) });
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("read fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!("read fault: address {addr:#x} lacks READ permission"));
            }
            return Ok(page.read_u128(page_off));
        }
        let mut buf = [0u8; 16];
        self.read_bytes(addr, &mut buf)?;
        Ok(u128::from_le_bytes(buf))
    }

    #[inline]
    pub fn write_u8(&self, addr: u64, val: u8) -> Result<(), String> {
        if addr < self.arena.size {
            let perm = unsafe {
                self.arena
                    .perm_table
                    .get_unchecked((addr >> 12) as usize)
                    .load(Ordering::Acquire)
            };
            if (perm & Perm::WRITE.0) == 0 {
                return Err(self.arena_fault_err(addr, "write", "WRITE"));
            }
            unsafe { raw_write_u8(self.arena.base.add(addr as usize), val) };
            return Ok(());
        }
        let page_base = page_align_down(addr);
        let page_off = (addr - page_base) as usize;
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let page = pt
            .pages
            .get(&page_base)
            .ok_or_else(|| format!("write fault: unmapped address {addr:#x}"))?;
        if !page.perm().can_write() {
            return Err(format!("write fault: address {addr:#x} lacks WRITE permission"));
        }
        page.write_u8(page_off, val);
        Ok(())
    }

    #[inline]
    pub fn write_u16(&self, addr: u64, val: u16) -> Result<(), String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 2 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::WRITE.0) == 0 {
                    return Err(self.arena_fault_err(addr, "write", "WRITE"));
                }
                unsafe { raw_write_u16(self.arena.base.add(addr as usize), val) };
                return Ok(());
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("write fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_write() {
                return Err(format!("write fault: address {addr:#x} lacks WRITE permission"));
            }
            page.write_u16(page_off, val);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_le_bytes())
    }

    #[inline]
    pub fn write_u32(&self, addr: u64, val: u32) -> Result<(), String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 4 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::WRITE.0) == 0 {
                    return Err(self.arena_fault_err(addr, "write", "WRITE"));
                }
                unsafe { raw_write_u32(self.arena.base.add(addr as usize), val) };
                return Ok(());
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("write fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_write() {
                return Err(format!("write fault: address {addr:#x} lacks WRITE permission"));
            }
            page.write_u32(page_off, val);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_le_bytes())
    }

    #[inline]
    pub fn write_u64(&self, addr: u64, val: u64) -> Result<(), String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 8 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::WRITE.0) == 0 {
                    return Err(self.arena_fault_err(addr, "write", "WRITE"));
                }
                unsafe { raw_write_u64(self.arena.base.add(addr as usize), val) };
                return Ok(());
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("write fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_write() {
                return Err(format!("write fault: address {addr:#x} lacks WRITE permission"));
            }
            page.write_u64(page_off, val);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_le_bytes())
    }

    #[inline]
    pub fn write_u128(&self, addr: u64, val: u128) -> Result<(), String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 16 <= PAGE_SIZE_USIZE {
            if addr < self.arena.size {
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::WRITE.0) == 0 {
                    return Err(self.arena_fault_err(addr, "write", "WRITE"));
                }
                unsafe { raw_write_u128(self.arena.base.add(addr as usize), val) };
                return Ok(());
            }
            let page_base = page_align_down(addr);
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("write fault: unmapped address {addr:#x}"))?;
            if !page.perm().can_write() {
                return Err(format!("write fault: address {addr:#x} lacks WRITE permission"));
            }
            page.write_u128(page_off, val);
            return Ok(());
        }
        self.write_bytes(addr, &val.to_le_bytes())
    }

    #[inline]
    fn require_rw_page<'a>(
        pt: &'a PageTable,
        addr: u64,
        op_name: &str,
    ) -> Result<(&'a PageCell, usize), String> {
        let page_base = page_align_down(addr);
        let page_off = (addr - page_base) as usize;
        let page = pt
            .pages
            .get(&page_base)
            .ok_or_else(|| format!("{op_name} fault: unmapped address {addr:#x}"))?;
        let perm = page.perm();
        if !(perm.can_read() && perm.can_write()) {
            return Err(format!(
                "{op_name} fault: address {addr:#x} lacks RW permission (perm={perm:?})"
            ));
        }
        Ok((page.as_ref(), page_off))
    }

    #[inline]
    fn require_arena_rw_ptr(&self, addr: u64, op_name: &str) -> Result<*mut u8, String> {
        debug_assert!(addr < self.arena.size);
        let perm = unsafe {
            self.arena
                .perm_table
                .get_unchecked((addr >> 12) as usize)
                .load(Ordering::Acquire)
        };
        if (perm & Perm::RW.0) != Perm::RW.0 {
            return Err(self.arena_fault_err(addr, op_name, "RW"));
        }
        Ok(unsafe { self.arena.base.add(addr as usize) })
    }

    pub fn atomic_cas_8(&self, addr: u64, expected: u64, desired: u64) -> Result<u64, String> {
        if addr < self.arena.size {
            let ptr = self.require_arena_rw_ptr(addr, "atomic_cas")?;
            return Ok(unsafe { raw_atomic_cas_8(ptr, expected, desired) });
        }
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let (page, off) = Self::require_rw_page(&pt, addr, "atomic_cas")?;
        Ok(page.atomic_cas_8(off, expected, desired))
    }

    pub fn atomic_cas_16(&self, addr: u64, expected: u64, desired: u64) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 2 <= PAGE_SIZE_USIZE && (page_off & 1) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_cas")?;
                return Ok(unsafe { raw_atomic_cas_16(ptr, expected, desired) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_cas")?;
            return Ok(page.atomic_cas_16(off, expected, desired).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u16(addr)? as u64;
        if old == (expected & 0xFFFF) {
            self.write_u16(addr, desired as u16)?;
        }
        Ok(old)
    }

    pub fn atomic_cas_32(&self, addr: u64, expected: u64, desired: u64) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 4 <= PAGE_SIZE_USIZE && (page_off & 3) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_cas")?;
                return Ok(unsafe { raw_atomic_cas_32(ptr, expected, desired) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_cas")?;
            return Ok(page.atomic_cas_32(off, expected, desired).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u32(addr)? as u64;
        if old == (expected & 0xFFFF_FFFF) {
            self.write_u32(addr, desired as u32)?;
        }
        Ok(old)
    }

    pub fn atomic_cas_64(&self, addr: u64, expected: u64, desired: u64) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 8 <= PAGE_SIZE_USIZE && (page_off & 7) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_cas")?;
                return Ok(unsafe { raw_atomic_cas_64(ptr, expected, desired) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_cas")?;
            return Ok(page.atomic_cas_64(off, expected, desired).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u64(addr)?;
        if old == expected {
            self.write_u64(addr, desired)?;
        }
        Ok(old)
    }

    pub fn atomic_rmw_8(&self, addr: u64, kind: AtomicRmwKind, operand: u64) -> Result<u64, String> {
        if addr < self.arena.size {
            let ptr = self.require_arena_rw_ptr(addr, "atomic_rmw")?;
            return Ok(unsafe { raw_atomic_rmw_8(ptr, kind, operand) });
        }
        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let (page, off) = Self::require_rw_page(&pt, addr, "atomic_rmw")?;
        Ok(page.atomic_rmw_8(off, kind, operand))
    }

    pub fn atomic_rmw_16(
        &self,
        addr: u64,
        kind: AtomicRmwKind,
        operand: u64,
    ) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 2 <= PAGE_SIZE_USIZE && (page_off & 1) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_rmw")?;
                return Ok(unsafe { raw_atomic_rmw_16(ptr, kind, operand) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_rmw")?;
            return Ok(page.atomic_rmw_16(off, kind, operand).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u16(addr)? as u64;
        self.write_u16(addr, apply_rmw(old, operand, kind) as u16)?;
        Ok(old)
    }

    pub fn atomic_rmw_32(
        &self,
        addr: u64,
        kind: AtomicRmwKind,
        operand: u64,
    ) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 4 <= PAGE_SIZE_USIZE && (page_off & 3) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_rmw")?;
                return Ok(unsafe { raw_atomic_rmw_32(ptr, kind, operand) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_rmw")?;
            return Ok(page.atomic_rmw_32(off, kind, operand).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u32(addr)? as u64;
        self.write_u32(addr, apply_rmw(old, operand, kind) as u32)?;
        Ok(old)
    }

    pub fn atomic_rmw_64(
        &self,
        addr: u64,
        kind: AtomicRmwKind,
        operand: u64,
    ) -> Result<u64, String> {
        let page_off = (addr & PAGE_MASK) as usize;
        if page_off + 8 <= PAGE_SIZE_USIZE && (page_off & 7) == 0 {
            if addr < self.arena.size {
                let ptr = self.require_arena_rw_ptr(addr, "atomic_rmw")?;
                return Ok(unsafe { raw_atomic_rmw_64(ptr, kind, operand) });
            }
            let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
            let (page, off) = Self::require_rw_page(&pt, addr, "atomic_rmw")?;
            return Ok(page.atomic_rmw_64(off, kind, operand).expect("aligned"));
        }
        let _guard = self
            .unaligned_atomic_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = self.read_u64(addr)?;
        self.write_u64(addr, apply_rmw(old, operand, kind))?;
        Ok(old)
    }

    /// Read a NUL-terminated string up to `max_len` bytes (excluding terminator).
    pub fn read_cstr(&self, addr: u64, max_len: usize) -> Result<String, String> {
        if max_len == 0 {
            return Ok(String::new());
        }
        let arena_size = self.arena.size;
        let mut bytes = Vec::with_capacity(max_len.min(64));
        let mut scanned = 0usize;
        if arena_size > 0 && addr < arena_size {
            while scanned < max_len {
                let cur_addr = addr
                    .checked_add(scanned as u64)
                    .ok_or_else(|| format!("read_cstr overflow at {addr:#x}"))?;
                if cur_addr >= arena_size {
                    break;
                }
                let page_off = (cur_addr & PAGE_MASK) as usize;
                let perm = unsafe {
                    self.arena
                        .perm_table
                        .get_unchecked((cur_addr >> 12) as usize)
                        .load(Ordering::Acquire)
                };
                if (perm & Perm::READ.0) == 0 {
                    return Err(self.arena_fault_err(cur_addr, "read", "READ"));
                }
                let chunk = (max_len - scanned).min(PAGE_SIZE_USIZE - page_off);
                let slice = unsafe {
                    std::slice::from_raw_parts(self.arena.base.add(cur_addr as usize), chunk)
                };
                if let Some(pos) = slice.iter().position(|&b| b == 0) {
                    bytes.extend_from_slice(&slice[..pos]);
                    return Ok(String::from_utf8_lossy(&bytes).into_owned());
                }
                bytes.extend_from_slice(slice);
                scanned += chunk;
            }
            if scanned >= max_len {
                return Ok(String::from_utf8_lossy(&bytes).into_owned());
            }
        }

        let pt = self.page_table.read().unwrap_or_else(|e| e.into_inner());
        let mut buf = [0u8; 256];
        while scanned < max_len {
            let cur_addr = addr
                .checked_add(scanned as u64)
                .ok_or_else(|| format!("read_cstr overflow at {addr:#x}"))?;
            let page_base = page_align_down(cur_addr);
            let page_off = (cur_addr - page_base) as usize;
            let page = pt
                .pages
                .get(&page_base)
                .ok_or_else(|| format!("read fault: unmapped address {cur_addr:#x}"))?;
            if !page.perm().can_read() {
                return Err(format!(
                    "read fault: address {cur_addr:#x} lacks READ permission"
                ));
            }
            let chunk = (max_len - scanned)
                .min(PAGE_SIZE_USIZE - page_off)
                .min(buf.len());
            page.read_slice(page_off, &mut buf[..chunk]);
            if let Some(pos) = buf[..chunk].iter().position(|&b| b == 0) {
                bytes.extend_from_slice(&buf[..pos]);
                break;
            }
            bytes.extend_from_slice(&buf[..chunk]);
            scanned += chunk;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

struct TlbEntry {
    tag: u64,
    perm: u8,
    page: Option<Arc<PageCell>>,
}

impl TlbEntry {
    #[inline]
    fn empty() -> Self {
        Self {
            tag: TLB_INVALID_TAG,
            perm: 0,
            page: None,
        }
    }
}

/// Per-vCPU 512-entry direct-mapped software TLB caching `Arc<PageCell>` references.
///
/// On a hit, borrows `&PageCell` directly with zero `RwLock` acquisition and zero `Arc::clone`.
/// Invalidated automatically whenever `GuestMemory::epoch()` changes.
pub struct TlbCache {
    entries: Box<[TlbEntry; TLB_SIZE]>,
    epoch: u64,
}

impl Default for TlbCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TlbCache {
    pub fn new() -> Self {
        let vec: Vec<TlbEntry> = (0..TLB_SIZE).map(|_| TlbEntry::empty()).collect();
        let entries: Box<[TlbEntry; TLB_SIZE]> = vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("TLB size matches");
        Self { entries, epoch: 0 }
    }

    #[inline]
    pub fn invalidate_all(&mut self) {
        for e in self.entries.iter_mut() {
            e.tag = TLB_INVALID_TAG;
            e.perm = 0;
            e.page = None;
        }
    }

    #[inline]
    pub fn sync_epoch(&mut self, mem: &GuestMemory) {
        let cur = mem.epoch();
        if cur != self.epoch {
            self.invalidate_all();
            self.epoch = cur;
        }
    }

    #[cold]
    #[inline(never)]
    fn fill_entry(
        &mut self,
        mem: &GuestMemory,
        idx: usize,
        page_base: u64,
        addr: u64,
        kind: &str,
    ) -> Result<(), String> {
        let cur_epoch = mem.epoch();
        if cur_epoch != self.epoch {
            self.invalidate_all();
            self.epoch = cur_epoch;
        }
        let page = mem
            .lookup_page(page_base)
            .ok_or_else(|| format!("{kind} fault: unmapped address {addr:#x}"))?;
        let perm = page.perm().0;
        let slot = &mut self.entries[idx];
        slot.tag = page_base;
        slot.perm = perm;
        slot.page = Some(page);
        Ok(())
    }

    #[inline]
    pub fn resolve_read(
        &mut self,
        mem: &GuestMemory,
        addr: u64,
    ) -> Result<(&PageCell, usize), String> {
        let page_base = addr & !PAGE_MASK;
        let page_off = (addr & PAGE_MASK) as usize;
        let idx = ((page_base >> 12) as usize) & TLB_MASK;
        if self.entries[idx].tag != page_base {
            self.fill_entry(mem, idx, page_base, addr, "read")?;
        }
        let entry = &self.entries[idx];
        if (entry.perm & Perm::READ.0) != 0 {
            Ok((entry.page.as_deref().unwrap(), page_off))
        } else {
            Err(format!(
                "read fault: address {addr:#x} lacks READ permission"
            ))
        }
    }

    #[inline]
    pub fn resolve_write(
        &mut self,
        mem: &GuestMemory,
        addr: u64,
    ) -> Result<(&PageCell, usize), String> {
        let page_base = addr & !PAGE_MASK;
        let page_off = (addr & PAGE_MASK) as usize;
        let idx = ((page_base >> 12) as usize) & TLB_MASK;
        if self.entries[idx].tag != page_base {
            self.fill_entry(mem, idx, page_base, addr, "write")?;
        }
        let entry = &self.entries[idx];
        if (entry.perm & Perm::WRITE.0) != 0 {
            Ok((entry.page.as_deref().unwrap(), page_off))
        } else {
            Err(format!(
                "write fault: address {addr:#x} lacks WRITE permission"
            ))
        }
    }

    #[inline]
    pub fn resolve_exec(
        &mut self,
        mem: &GuestMemory,
        addr: u64,
    ) -> Result<(&PageCell, usize), String> {
        let page_base = addr & !PAGE_MASK;
        let page_off = (addr & PAGE_MASK) as usize;
        let idx = ((page_base >> 12) as usize) & TLB_MASK;
        if self.entries[idx].tag != page_base {
            self.fill_entry(mem, idx, page_base, addr, "fetch")?;
        }
        let entry = &self.entries[idx];
        if (entry.perm & (Perm::EXEC.0 | Perm::READ.0)) != 0 {
            Ok((entry.page.as_deref().unwrap(), page_off))
        } else {
            Err(format!(
                "fetch fault: address {addr:#x} lacks EXEC/READ permission"
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn guest_memory_is_send_sync() {
        assert_send_sync::<GuestMemory>();
        assert_send_sync::<PageCell>();
        assert_send_sync::<AlignedPage>();
    }

    #[test]
    fn tlb_epoch_invalidation_on_unmap_and_set_perm() {
        let mem = GuestMemory::new();
        let mut tlb = TlbCache::new();
        let base = mem.map_region(0, PAGE_SIZE * 2, Perm::RW).unwrap();
        mem.write_u64(base, 0xCAFE_BABE_1234_5678).unwrap();

        let epoch0 = mem.epoch();
        let (p, off) = tlb.resolve_read(&mem, base).unwrap();
        assert_eq!(p.read_u64(off), 0xCAFE_BABE_1234_5678);
        assert!(tlb.resolve_write(&mem, base).is_ok());

        // Mapping a brand new page must NOT bump epoch.
        let _extra = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        assert_eq!(mem.epoch(), epoch0);

        // Removing WRITE permission must bump epoch and invalidate TLB on sync.
        mem.set_perm(base, PAGE_SIZE, Perm::READ).unwrap();
        let epoch1 = mem.epoch();
        assert!(epoch1 > epoch0);
        tlb.sync_epoch(&mem);
        assert!(tlb.resolve_write(&mem, base).is_err());
        assert!(tlb.resolve_read(&mem, base).is_ok());
        assert!(tlb.resolve_exec(&mem, base).is_ok());

        // EXEC-only page permits resolve_exec but rejects read/write.
        mem.set_perm(base, PAGE_SIZE, Perm::EXEC).unwrap();
        tlb.sync_epoch(&mem);
        assert!(tlb.resolve_exec(&mem, base).is_ok());
        assert!(tlb.resolve_read(&mem, base).is_err());
        assert!(tlb.resolve_write(&mem, base).is_err());

        // Unmap must bump epoch and cause TLB lookup to fault after sync.
        let epoch2 = mem.epoch();
        mem.unmap_region(base, PAGE_SIZE).unwrap();
        assert!(mem.epoch() > epoch2);
        tlb.sync_epoch(&mem);
        assert!(tlb.resolve_read(&mem, base).is_err());
        assert!(tlb.resolve_exec(&mem, base).is_err());
    }

    #[test]
    fn fast_bin_alloc_free_reuse_and_large_coalesce() {
        let mem = GuestMemory::new();

        // Fast-bin reuse returns LIFO slot for the same size class.
        let a = mem.alloc(24, 16).unwrap(); // class 32
        let b = mem.alloc(32, 16).unwrap(); // class 32
        assert_ne!(a, b);
        assert_eq!(mem.size_of_alloc(a), Some(24));
        assert_eq!(mem.size_of_alloc(b), Some(32));
        mem.free(a).unwrap();
        assert_eq!(mem.size_of_alloc(a), None);
        assert!(mem.free(a).is_err()); // double free rejected
        let c = mem.alloc(20, 16).unwrap(); // reuses `a`
        assert_eq!(c, a);
        assert_eq!(mem.size_of_alloc(c), Some(20));

        // Large block coalescing (before any partial page tails enter `free_blocks`).
        let l1 = mem.alloc(8192, 16).unwrap();
        let l2 = mem.alloc(8192, 16).unwrap();
        let l3 = mem.alloc(8192, 16).unwrap();
        mem.free(l1).unwrap();
        mem.free(l3).unwrap();
        mem.free(l2).unwrap(); // bridges l1 and l3
        let merged = mem.alloc(24576, 16).unwrap();
        assert_eq!(merged, l1);
        mem.free(merged).unwrap();

        // Over-aligned small alloc falls back to BTreeMap free list.
        let over = mem.alloc(32, 128).unwrap();
        assert_eq!(over % 128, 0);
        assert_eq!(mem.size_of_alloc(over), Some(32));
        mem.free(over).unwrap();

        // Clean up fast-bin slots.
        mem.free(b).unwrap();
        mem.free(c).unwrap();
        mem.free(0).unwrap();

        // Check zero-size allocation and class boundaries up to 4096.
        for &sz in &[0u64, 1, 16, 48, 96, 192, 384, 768, 1536, 3072, 4096] {
            let p = mem.alloc(sz, 16).unwrap();
            assert_eq!(mem.size_of_alloc(p), Some(sz));
            assert_eq!(p % 16, 0);
            mem.free(p).unwrap();
        }
    }

    #[test]
    fn bulk_copy_fill_compare_and_cstr_len() {
        let mem = GuestMemory::new();
        let base = mem.map_region(0, PAGE_SIZE * 4, Perm::RW).unwrap();

        // Fill across page boundary.
        mem.fill_guest(base + PAGE_SIZE - 10, 0xAB, 32).unwrap();
        let mut buf = [0u8; 32];
        mem.read_bytes(base + PAGE_SIZE - 10, &mut buf).unwrap();
        assert!(buf.iter().all(|&x| x == 0xAB));

        // Seed ascending pattern spanning two pages.
        let pattern: Vec<u8> = (0..(PAGE_SIZE as usize + 256)).map(|i| (i & 0xFF) as u8).collect();
        mem.write_bytes(base, &pattern).unwrap();

        // Overlapping forward copy (dst < src).
        mem.copy_within_guest(base, base + 17, 128).unwrap();
        let mut fwd = [0u8; 128];
        mem.read_bytes(base, &mut fwd).unwrap();
        assert_eq!(&fwd[..], &pattern[17..17 + 128]);

        // Re-seed and test overlapping backward copy (dst > src) across page boundary.
        mem.write_bytes(base, &pattern).unwrap();
        let cross_src = base + PAGE_SIZE - 32;
        mem.copy_within_guest(cross_src + 19, cross_src, 128).unwrap();
        let mut bwd = [0u8; 128];
        mem.read_bytes(cross_src + 19, &mut bwd).unwrap();
        let s_idx = (PAGE_SIZE as usize) - 32;
        assert_eq!(&bwd[..], &pattern[s_idx..s_idx + 128]);

        // Compare guest regions.
        let dst2 = base + PAGE_SIZE * 2;
        mem.copy_within_guest(dst2, base, 500).unwrap();
        assert_eq!(mem.compare_guest(base, dst2, 500).unwrap(), CmpOrdering::Equal);
        mem.write_u8(dst2 + 250, mem.read_u8(dst2 + 250).unwrap().wrapping_add(1))
            .unwrap();
        if mem.read_u8(base + 250).unwrap() < mem.read_u8(dst2 + 250).unwrap() {
            assert_eq!(
                mem.compare_guest(base, dst2, 500).unwrap(),
                CmpOrdering::Less
            );
        } else {
            assert_eq!(
                mem.compare_guest(base, dst2, 500).unwrap(),
                CmpOrdering::Greater
            );
        }

        // C string length across page boundary and capped at max_len.
        let s_addr = base + PAGE_SIZE * 3 - 5;
        mem.write_bytes(s_addr, b"hello_wire\0tail").unwrap();
        assert_eq!(mem.cstr_len_guest(s_addr, 64).unwrap(), 10);
        assert_eq!(mem.cstr_len_guest(s_addr, 4).unwrap(), 4);
        assert_eq!(mem.read_cstr(s_addr, 64).unwrap(), "hello_wire");
    }

    #[test]
    fn atomic_cas_and_rmw_all_widths_and_unaligned() {
        let mem = GuestMemory::new();
        let base = mem.map_region(0, PAGE_SIZE * 2, Perm::RW).unwrap();

        // 8-bit
        mem.write_u8(base, 10).unwrap();
        assert_eq!(mem.atomic_cas_8(base, 9, 20).unwrap(), 10);
        assert_eq!(mem.read_u8(base).unwrap(), 10);
        assert_eq!(mem.atomic_cas_8(base, 10, 20).unwrap(), 10);
        assert_eq!(mem.atomic_rmw_8(base, AtomicRmwKind::Add, 5).unwrap(), 20);
        assert_eq!(mem.read_u8(base).unwrap(), 25);

        // 16-bit
        let a16 = base + 8;
        mem.write_u16(a16, 0x0F0F).unwrap();
        assert_eq!(mem.atomic_rmw_16(a16, AtomicRmwKind::Or, 0x00F0).unwrap(), 0x0F0F);
        assert_eq!(mem.atomic_cas_16(a16, 0x0FFF, 0x1234).unwrap(), 0x0FFF);
        assert_eq!(mem.read_u16(a16).unwrap(), 0x1234);

        // 32-bit
        let a32 = base + 16;
        mem.write_u32(a32, 0xAA55_00FF).unwrap();
        assert_eq!(mem.atomic_rmw_32(a32, AtomicRmwKind::And, 0xFFFF_00FF).unwrap(), 0xAA55_00FF);
        assert_eq!(mem.atomic_rmw_32(a32, AtomicRmwKind::Xor, 0x0000_00FF).unwrap(), 0xAA55_00FF);
        assert_eq!(mem.atomic_rmw_32(a32, AtomicRmwKind::Swp, 0xDEAD_BEEF).unwrap(), 0xAA55_0000);
        assert_eq!(mem.atomic_cas_32(a32, 0xDEAD_BEEF, 7).unwrap(), 0xDEAD_BEEF);
        assert_eq!(mem.read_u32(a32).unwrap(), 7);

        // 64-bit
        let a64 = base + 32;
        mem.write_u64(a64, 100).unwrap();
        assert_eq!(mem.atomic_cas_64(a64, 99, 200).unwrap(), 100);
        assert_eq!(mem.atomic_cas_64(a64, 100, 200).unwrap(), 100);
        assert_eq!(mem.atomic_rmw_64(a64, AtomicRmwKind::Add, 42).unwrap(), 200);
        assert_eq!(mem.read_u64(a64).unwrap(), 242);

        // Unaligned & cross-page fallback
        let cross = base + PAGE_SIZE - 3;
        mem.write_u64(cross, 55).unwrap();
        assert_eq!(mem.atomic_cas_64(cross, 55, 77).unwrap(), 55);
        assert_eq!(mem.atomic_rmw_64(cross, AtomicRmwKind::Add, 3).unwrap(), 77);
        assert_eq!(mem.read_u64(cross).unwrap(), 80);

        // Read-only page rejects atomics.
        mem.set_perm(base, PAGE_SIZE, Perm::READ).unwrap();
        assert!(mem.atomic_cas_64(a64, 242, 0).is_err());
        assert!(mem.atomic_rmw_32(a32, AtomicRmwKind::Add, 1).is_err());
    }

    #[test]
    fn guest_memory_hard_page_cap_enforced() {
        let mem = GuestMemory::new();
        mem.set_max_pages(20);
        let a = mem.map_region(0, PAGE_SIZE * 4, Perm::RW).unwrap();
        assert_eq!(mem.mapped_page_count(), 4);
        assert!(mem.map_region(0, PAGE_SIZE * 17, Perm::RW).is_err());
        assert_eq!(mem.mapped_page_count(), 4);
        // Fast-bin slab needs 16 pages (64 KiB): 4 + 16 = 20 fits.
        let p = mem.alloc(32, 16).unwrap();
        assert_eq!(mem.mapped_page_count(), 20);
        // Next large alloc beyond cap must fail cleanly without growing page count.
        assert!(mem.alloc(8192, 16).is_err());
        assert_eq!(mem.mapped_page_count(), 20);
        // Freeing and unmapping still succeed.
        mem.free(p).unwrap();
        mem.unmap_region(a, PAGE_SIZE * 4).unwrap();
        assert_eq!(mem.mapped_page_count(), 16);
    }

    #[test]
    fn mmap_hint_never_aliases_existing_pages() {
        let mem = GuestMemory::new();
        let first = mem.map_region_hint(0, PAGE_SIZE * 2, Perm::RW, false).unwrap();
        mem.write_u64(first, 0xCAFE_BABE_1234_5678).unwrap();

        // Non-fixed hint overlapping existing mapping must return a fresh range.
        let second = mem
            .map_region_hint(first, PAGE_SIZE * 2, Perm::RW, false)
            .unwrap();
        assert_ne!(second, first);
        assert!(second >= first + PAGE_SIZE * 2 || second + PAGE_SIZE * 2 <= first);
        assert_eq!(mem.read_u64(first).unwrap(), 0xCAFE_BABE_1234_5678);
        assert_eq!(mem.read_u64(second).unwrap(), 0);

        // Fixed mapping still honors the exact address.
        let fixed_addr = mem
            .map_region_hint(first, PAGE_SIZE, Perm::READ, true)
            .unwrap();
        assert_eq!(fixed_addr, first);
        assert_eq!(mem.read_u64(first).unwrap(), 0xCAFE_BABE_1234_5678);
    }

    #[test]
    fn flat_arena_rw_ro_none_perms_and_mprotect() {
        let mem = GuestMemory::new();
        let (base_ptr, perm_ptr, arena_size) = mem.flat_arena_ptrs();
        assert!(!base_ptr.is_null(), "flat arena must reserve on 64-bit unix");
        assert!(!perm_ptr.is_null());
        assert_eq!(arena_size, FLAT_ARENA_SIZE);

        let va = mem.map_region(0, PAGE_SIZE * 4, Perm::RW).unwrap();
        assert!(va >= MAP_ARENA_START && va + PAGE_SIZE * 4 <= MAP_ARENA_END);
        assert!(va + PAGE_SIZE * 4 <= arena_size);

        // Verify perm_table reflects exact Perm bits (bit 0 = R, bit 1 = W, bit 2 = X).
        let page_idx = (va >> 12) as usize;
        assert_eq!(
            unsafe { *perm_ptr.add(page_idx) },
            Perm::RW.0
        );

        // Scalar RW across all widths.
        mem.write_u8(va, 0x5A).unwrap();
        mem.write_u16(va + 2, 0x1234).unwrap();
        mem.write_u32(va + 4, 0xDEAD_BEEF).unwrap();
        mem.write_u64(va + 8, 0x0123_4567_89AB_CDEF).unwrap();
        mem.write_u128(va + 16, 0xFEDC_BA98_7654_3210_1122_3344_5566_7788).unwrap();
        assert_eq!(mem.read_u8(va).unwrap(), 0x5A);
        assert_eq!(mem.read_u16(va + 2).unwrap(), 0x1234);
        assert_eq!(mem.read_u32(va + 4).unwrap(), 0xDEAD_BEEF);
        assert_eq!(mem.read_u64(va + 8).unwrap(), 0x0123_4567_89AB_CDEF);
        assert_eq!(
            mem.read_u128(va + 16).unwrap(),
            0xFEDC_BA98_7654_3210_1122_3344_5566_7788
        );

        // Transition RW -> READ: reads work, writes fault, perm_table == Perm::READ.0.
        let ep0 = mem.epoch();
        mem.set_perm(va, PAGE_SIZE * 4, Perm::READ).unwrap();
        assert!(mem.epoch() > ep0);
        assert_eq!(unsafe { *perm_ptr.add(page_idx) }, Perm::READ.0);
        assert_eq!(mem.read_u64(va + 8).unwrap(), 0x0123_4567_89AB_CDEF);
        assert!(mem.write_u8(va, 1).is_err());
        assert!(mem.write_u64(va + 8, 0).is_err());

        // write_bytes_force still succeeds on RO/RX pages and keeps software/host RO afterward.
        mem.write_bytes_force(va + 64, &[0xAA, 0xBB, 0xCC, 0xDD]).unwrap();
        assert_eq!(mem.read_u32(va + 64).unwrap(), 0xDDCC_BBAA);
        assert!(mem.write_u32(va + 64, 0).is_err());

        // Transition READ -> NONE: mapped with Perm::NONE, perm_table == 0, both R & W fault.
        let ep1 = mem.epoch();
        mem.set_perm(va, PAGE_SIZE * 4, Perm::NONE).unwrap();
        assert!(mem.epoch() > ep1);
        assert!(mem.is_mapped(va));
        assert_eq!(mem.page_perm(va), Some(Perm::NONE));
        assert_eq!(unsafe { *perm_ptr.add(page_idx) }, 0);
        assert!(mem.read_u8(va).is_err());
        assert!(mem.write_u8(va, 1).is_err());

        // Transition NONE -> RW: data preserved across PROT_NONE!
        mem.set_perm(va, PAGE_SIZE * 4, Perm::RW).unwrap();
        assert_eq!(unsafe { *perm_ptr.add(page_idx) }, Perm::RW.0);
        assert_eq!(mem.read_u64(va + 8).unwrap(), 0x0123_4567_89AB_CDEF);
        mem.write_u64(va + 8, 0x4242).unwrap();
        assert_eq!(mem.read_u64(va + 8).unwrap(), 0x4242);
    }

    #[test]
    fn flat_arena_unmap_madv_dontneed_and_remap_zeroed() {
        let mem = GuestMemory::new();
        let (_, perm_ptr, _) = mem.flat_arena_ptrs();

        // 1. Sub-host-page unmap (two adjacent 4 KiB pages sharing a 16 KiB Apple Silicon host page).
        let base = mem.map_region(0x0010_0000, PAGE_SIZE * 2, Perm::RW).unwrap();
        mem.fill_guest(base, 0x33, PAGE_SIZE_USIZE).unwrap();
        mem.fill_guest(base + PAGE_SIZE, 0x77, PAGE_SIZE_USIZE).unwrap();
        assert_eq!(mem.mapped_page_count(), 2);

        let ep0 = mem.epoch();
        mem.unmap_region(base + PAGE_SIZE, PAGE_SIZE).unwrap();
        assert!(mem.epoch() > ep0);
        assert_eq!(mem.mapped_page_count(), 1);
        assert!(!mem.is_mapped(base + PAGE_SIZE));
        assert_eq!(unsafe { *perm_ptr.add(((base + PAGE_SIZE) >> 12) as usize) }, 0);
        assert!(mem.read_u8(base + PAGE_SIZE).is_err());
        // Sibling page must be completely untouched.
        assert_eq!(mem.read_u8(base).unwrap(), 0x33);
        assert_eq!(mem.read_u8(base + PAGE_SIZE - 1).unwrap(), 0x33);

        // Remapping the unmapped 4 KiB sub-page must return clean zeroes.
        mem.map_region(base + PAGE_SIZE, PAGE_SIZE, Perm::RW).unwrap();
        let mut check = [0xFFu8; 64];
        mem.read_bytes(base + PAGE_SIZE, &mut check).unwrap();
        assert!(check.iter().all(|&b| b == 0));

        // 2. Full host-page region unmap (64 KiB = 4 x 16 KiB host pages -> MADV_DONTNEED + PROT_NONE).
        let big = mem.map_region(0x0020_0000, 64 * 1024, Perm::RW).unwrap();
        mem.fill_guest(big, 0xEE, 64 * 1024).unwrap();
        let ep1 = mem.epoch();
        mem.unmap_region(big, 64 * 1024).unwrap();
        assert!(mem.epoch() > ep1);
        assert!(!mem.is_mapped(big));
        assert!(mem.read_u64(big).is_err());
        assert!(mem.write_u64(big, 1).is_err());
        assert_eq!(unsafe { *perm_ptr.add((big >> 12) as usize) }, 0);

        // Remapping the same 64 KiB address must yield fresh zero pages.
        mem.map_region(big, 64 * 1024, Perm::RW).unwrap();
        let mut big_check = vec![0xAAu8; 64 * 1024];
        mem.read_bytes(big, &mut big_check).unwrap();
        assert!(big_check.iter().all(|&b| b == 0));
    }

    #[test]
    fn flat_arena_cross_page_rw_to_ro_fault_is_atomic() {
        let mem = GuestMemory::new();
        let base = mem.map_region(0, PAGE_SIZE * 2, Perm::RW).unwrap();
        let p0 = base;
        let p1 = base + PAGE_SIZE;

        mem.fill_guest(p0, 0x11, PAGE_SIZE_USIZE).unwrap();
        mem.fill_guest(p1, 0x22, PAGE_SIZE_USIZE).unwrap();
        mem.set_perm(p1, PAGE_SIZE, Perm::READ).unwrap();

        // Cross-page read spanning RW -> RO succeeds cleanly.
        let cross = p1 - 4;
        let mut buf = [0u8; 8];
        mem.read_bytes(cross, &mut buf).unwrap();
        assert_eq!(buf, [0x11, 0x11, 0x11, 0x11, 0x22, 0x22, 0x22, 0x22]);
        assert_eq!(mem.read_u64(cross).unwrap(), u64::from_le_bytes(buf));

        // Cross-page writes spanning RW -> RO must fault WITHOUT partially mutating p0.
        assert!(mem.write_bytes(cross, &[0x99; 8]).is_err());
        assert!(mem.write_u64(cross, 0x9999_9999_9999_9999).is_err());
        assert!(mem.fill_guest(cross, 0x88, 8).is_err());
        assert!(mem.copy_within_guest(cross, p0, 8).is_err());
        assert_eq!(mem.read_u32(cross).unwrap(), 0x1111_1111);
        assert_eq!(mem.read_u32(p1).unwrap(), 0x2222_2222);

        // Cross-page read into unmapped page faults cleanly.
        mem.unmap_region(p1, PAGE_SIZE).unwrap();
        assert!(mem.read_bytes(cross, &mut buf).is_err());
        assert!(mem.read_u64(cross).is_err());
    }

    #[test]
    fn flat_arena_atomics_multithreaded_and_all_widths() {
        let mem = Arc::new(GuestMemory::new());
        let base = mem.map_region(0, PAGE_SIZE, Perm::RW).unwrap();
        mem.write_u64(base, 0).unwrap();

        let mut threads = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&mem);
            threads.push(std::thread::spawn(move || {
                for _ in 0..10_000 {
                    m.atomic_rmw_64(base, AtomicRmwKind::Add, 1).unwrap();
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(mem.read_u64(base).unwrap(), 40_000);
        assert_eq!(mem.atomic_cas_64(base, 40_000, 99_999).unwrap(), 40_000);
        assert_eq!(mem.read_u64(base).unwrap(), 99_999);
    }

    #[test]
    fn sparse_fallback_above_arena_size_and_boundary_crossing() {
        let mem = GuestMemory::new();
        let (_, _, arena_size) = mem.flat_arena_ptrs();
        assert_eq!(arena_size, FLAT_ARENA_SIZE);

        // 1. Pure sparse high address (>= FLAT_ARENA_SIZE), e.g. legacy 32 GiB test address.
        let high = 0x0000_0008_0000_0000u64;
        assert!(high >= arena_size);
        mem.map_region(high, PAGE_SIZE * 2, Perm::RW).unwrap();
        mem.write_u64(high + 8, 0xABCD_1234_5678_EF01).unwrap();
        assert_eq!(mem.read_u64(high + 8).unwrap(), 0xABCD_1234_5678_EF01);
        assert_eq!(mem.atomic_rmw_64(high + 8, AtomicRmwKind::Add, 1).unwrap(), 0xABCD_1234_5678_EF01);
        assert_eq!(mem.read_u64(high + 8).unwrap(), 0xABCD_1234_5678_EF02);
        mem.set_perm(high, PAGE_SIZE, Perm::READ).unwrap();
        assert!(mem.write_u64(high + 8, 0).is_err());
        assert_eq!(mem.read_u64(high + 8).unwrap(), 0xABCD_1234_5678_EF02);

        // 2. Region spanning exact flat-arena -> sparse boundary (`arena_size - PAGE_SIZE .. arena_size + PAGE_SIZE`).
        let boundary = arena_size - PAGE_SIZE;
        mem.map_region(boundary, PAGE_SIZE * 2, Perm::RW).unwrap();
        let cross = arena_size - 6;
        mem.write_bytes(cross, b"flat->sparse\0").unwrap();
        assert_eq!(mem.cstr_len_guest(cross, 32).unwrap(), 12);
        assert_eq!(mem.read_cstr(cross, 32).unwrap(), "flat->sparse");
        let mut out = [0u8; 12];
        mem.read_bytes(cross, &mut out).unwrap();
        assert_eq!(&out, b"flat->sparse");
        mem.copy_within_guest(cross + 64, cross, 12).unwrap();
        assert_eq!(
            mem.compare_guest(cross, cross + 64, 12).unwrap(),
            CmpOrdering::Equal
        );
        mem.fill_guest(cross, 0x55, 16).unwrap();
        assert_eq!(mem.read_u8(arena_size - 1).unwrap(), 0x55);
        assert_eq!(mem.read_u8(arena_size).unwrap(), 0x55);

        mem.unmap_region(boundary, PAGE_SIZE * 2).unwrap();
        assert!(!mem.is_mapped(boundary));
        assert!(!mem.is_mapped(arena_size));
        mem.unmap_region(high, PAGE_SIZE * 2).unwrap();
        assert_eq!(mem.mapped_page_count(), 0);
    }

    #[test]
    fn flat_arena_drop_cleanliness_and_layout_bounds() {
        for i in 0..64u64 {
            let mem = GuestMemory::new();
            let (_, _, arena_size) = mem.flat_arena_ptrs();
            assert_eq!(arena_size, FLAT_ARENA_SIZE);
            let m = mem.map_region(0, PAGE_SIZE * 2, Perm::RW).unwrap();
            let h = mem.alloc(128, 16).unwrap();
            assert!(m >= GUEST_NULL_GUARD_END && m + PAGE_SIZE * 2 <= arena_size);
            assert!(h >= GUEST_NULL_GUARD_END && h + 128 <= arena_size);
            mem.write_u64(m, i).unwrap();
            mem.write_u64(h, i ^ 0x55AA).unwrap();
            assert_eq!(mem.read_u64(m).unwrap(), i);
            assert_eq!(mem.read_u64(h).unwrap(), i ^ 0x55AA);
        }
    }

    #[test]
    fn flat_arena_with_nonzero_guest_base_and_16k_siblings() {
        // Validation guards: misaligned or overflowing guest_base must fail cleanly.
        assert!(FlatArena::with_guest_base(0x1_0000_0001).is_err());
        assert!(FlatArena::with_guest_base(0x1_0000_0800).is_err());
        assert!(FlatArena::with_guest_base(u64::MAX - PAGE_SIZE + 1).is_err());

        let gbase = 0x1_0000_0000u64;
        let arena = FlatArena::with_guest_base(gbase).unwrap();
        assert_eq!(arena.guest_base(), gbase);
        assert_eq!(arena.size(), FLAT_ARENA_SIZE);
        assert_eq!(arena.guest_end(), gbase + FLAT_ARENA_SIZE);

        // Addresses below guest_base or >= guest_end must return None / 0 / Err.
        assert!(!arena.contains_addr(0));
        assert!(!arena.contains_addr(gbase - PAGE_SIZE));
        assert!(arena.contains_addr(gbase));
        assert!(arena.contains_addr(gbase + FLAT_ARENA_SIZE - 1));
        assert!(!arena.contains_addr(gbase + FLAT_ARENA_SIZE));
        assert!(arena.page_ptr(0).is_none());
        assert!(arena.page_ptr(gbase - PAGE_SIZE).is_none());
        assert!(arena.page_ptr(gbase + FLAT_ARENA_SIZE).is_none());
        assert!(arena.page_ptr(gbase + 16).is_none()); // unaligned
        assert_eq!(arena.perm_byte(gbase - PAGE_SIZE), 0);
        assert_eq!(arena.perm_byte(gbase + FLAT_ARENA_SIZE), 0);
        assert!(arena.commit_pages(gbase - PAGE_SIZE, PAGE_SIZE, PROT_R | PROT_W).is_err());
        assert!(arena.commit_pages(gbase + FLAT_ARENA_SIZE, PAGE_SIZE, PROT_R | PROT_W).is_err());

        // 4 x 4 KiB pages sharing a single 16 KiB Apple Silicon host page inside high VA window.
        let p0 = gbase + 0x4000_0000;
        let p1 = p0 + PAGE_SIZE;
        let p2 = p0 + 2 * PAGE_SIZE;
        let p3 = p0 + 3 * PAGE_SIZE;
        arena.commit_pages(p0, 4 * PAGE_SIZE, PROT_R | PROT_W).unwrap();
        assert!(arena.page_ptr(p0).is_some());
        for (i, p) in [p0, p1, p2, p3].into_iter().enumerate() {
            assert_eq!(arena.perm_byte(p), PROT_R | PROT_W);
            let val = (0xCAFE_0000_0000_0000u64 | (i as u64)).to_le_bytes();
            arena.write_bytes(p + 16, &val).unwrap();
        }

        // Independent per-4 KiB protection inside the same 16 KiB host page:
        // p0=RW, p1=RO, p2=NONE, p3=RW.
        arena.protect_pages(p1, PAGE_SIZE, PROT_R).unwrap();
        arena.protect_pages(p2, PAGE_SIZE, PROT_NONE).unwrap();
        assert_eq!(arena.perm_byte(p0), PROT_R | PROT_W);
        assert_eq!(arena.perm_byte(p1), PROT_R);
        assert_eq!(arena.perm_byte(p2), 0);
        assert_eq!(arena.perm_byte(p3), PROT_R | PROT_W);
        assert!(arena.write_bytes(p1 + 16, &[1, 2, 3, 4]).is_err());
        let mut buf = [0u8; 8];
        assert!(arena.read_bytes(p2 + 16, &mut buf).is_err());
        // Force-read & force-write across NOACCESS/RO pages preserve exact host prot afterwards.
        arena.read_bytes_force(p2 + 16, &mut buf).unwrap();
        assert_eq!(u64::from_le_bytes(buf), 0xCAFE_0000_0000_0002);
        arena.write_bytes_force(p1 + 32, &[0xDE, 0xAD, 0xBE, 0xEF]).unwrap();
        assert!(arena.write_bytes(p1 + 32, &[0]).is_err());
        let mut w4 = [0u8; 4];
        arena.read_bytes(p1 + 32, &mut w4).unwrap();
        assert_eq!(w4, [0xDE, 0xAD, 0xBE, 0xEF]);

        // Decommit p3 while siblings p0..p2 stay mapped -> p3 zeros cleanly, siblings survive.
        arena.decommit_pages(p3, PAGE_SIZE).unwrap();
        assert_eq!(arena.perm_byte(p3), 0);
        arena.read_bytes(p0 + 16, &mut buf).unwrap();
        assert_eq!(u64::from_le_bytes(buf), 0xCAFE_0000_0000_0000);
        arena.read_bytes_force(p2 + 16, &mut buf).unwrap();
        assert_eq!(u64::from_le_bytes(buf), 0xCAFE_0000_0000_0002);
        arena.commit_pages(p3, PAGE_SIZE, PROT_R | PROT_W).unwrap();
        arena.read_bytes(p3 + 16, &mut buf).unwrap();
        assert_eq!(u64::from_le_bytes(buf), 0);

        // `set_fast_perm_byte` updates fast-path perm only when inside [guest_base, guest_end).
        arena.set_fast_perm_byte(p0, PROT_R);
        assert_eq!(arena.perm_byte(p0), PROT_R);
        assert!(arena.write_bytes(p0 + 16, &[1]).is_err());
        arena.set_fast_perm_byte(p0, PROT_R | PROT_W);
        assert_eq!(arena.perm_byte(p0), PROT_R | PROT_W);
        arena.set_fast_perm_byte(gbase - PAGE_SIZE, PROT_R); // out-of-bounds no-op
        assert_eq!(arena.perm_byte(gbase - PAGE_SIZE), 0);
    }
}
