//! Optional native AArch64 dynamic recompiler (Dynarec JIT) for ProsceniaWIRE.
//!
//! Disabled on iOS and non-AArch64 hosts (strict zero-JIT compliance). On macOS,
//! Linux, and Android AArch64 hosts it compiles hot guest basic blocks into W^X
//! executable memory with:
//! - separated TLB epoch vs executable/SMC code epoch (no spurious cache wipes),
//! - reusable AArch64 inline dispatcher trampoline with 65536-slot direct cache,
//! - hoisted block-level budget checks and zero prologue/epilogue per block,
//! - inline 2048-entry software TLB lookups preserving `PAGE_GUARD` & SMC safety,
//! - dead-flag elimination and exact interpreter fallback on unsupported ops.

use std::collections::HashMap;
use std::ffi::c_void;

use iced_x86::Mnemonic;

use super::cpu::Cpu64;
use super::memory::Memory;

const EXIT_CHAIN: u32 = 0;
const EXIT_BUDGET: u32 = 1;
const EXIT_FALLBACK: u32 = 2;
const EXIT_FAULT: u32 = 3;

const TLB_ENTRIES: usize = 2048;
const TLB_MASK: usize = TLB_ENTRIES - 1;
const ENTRY_CACHE_SIZE: usize = 65536;
const ENTRY_CACHE_MASK: usize = ENTRY_CACHE_SIZE - 1;
const ARITH_RFLAGS: u64 = 0x08d5;
const PAGE_MASK: u64 = !0xfff;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct V128Bits {
    lo: u64,
    hi: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct TlbSlot {
    page: u64,
    host: *mut u8,
}

impl Default for TlbSlot {
    fn default() -> Self {
        Self {
            page: u64::MAX,
            host: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(super) struct CacheSlot {
    pub(super) rip: u64,
    pub(super) code: *const u8,
}

impl Default for CacheSlot {
    fn default() -> Self {
        Self {
            rip: u64::MAX,
            code: std::ptr::null(),
        }
    }
}

#[repr(C)]
struct JitState {
    gprs: [u64; 16],
    xmms: [V128Bits; 16],
    rip: u64,
    gs_base: u64,
    flags: u8,
    smc_exit: u8,
    _pad0: [u8; 6],
    exit_target: u64,
    fault_rip: u64,
    retired: u64,
    budget: u64,
    mem_ctx: *mut c_void,
    chained: u64,
    ymm_zero_mask: u16,
    _pad1: [u8; 6],
}

#[repr(C)]
struct JitMemOps {
    read: extern "C" fn(*mut c_void, u64, u32, *mut u64) -> i32,
    write: extern "C" fn(*mut c_void, u64, u32, u64) -> i32,
    read128: extern "C" fn(*mut c_void, u64, *mut V128Bits) -> i32,
    write128: extern "C" fn(*mut c_void, u64, V128Bits) -> i32,
    rd_tlb: *mut TlbSlot,
    wr_tlb: *mut TlbSlot,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
type JitEnterFn =
    extern "C" fn(*mut JitState, *const JitMemOps, *const CacheSlot, *const u8) -> u32;

const _: () = assert!(std::mem::size_of::<CacheSlot>() == 16);
const _: () = assert!(std::mem::size_of::<[[u8; 16]; 16]>() == std::mem::size_of::<[V128Bits; 16]>());
const _: () = assert!(std::mem::offset_of!(JitState, gprs) == 0);
const _: () = assert!(std::mem::offset_of!(JitState, xmms) == 128);
const _: () = assert!(std::mem::offset_of!(JitState, rip) == 384);
const _: () = assert!(std::mem::offset_of!(JitState, gs_base) == 392);
const _: () = assert!(std::mem::offset_of!(JitState, flags) == 400);
const _: () = assert!(std::mem::offset_of!(JitState, smc_exit) == 401);
const _: () = assert!(std::mem::offset_of!(JitState, exit_target) == 408);
const _: () = assert!(std::mem::offset_of!(JitState, fault_rip) == 416);
const _: () = assert!(std::mem::offset_of!(JitState, retired) == 424);
const _: () = assert!(std::mem::offset_of!(JitState, budget) == 432);
const _: () = assert!(std::mem::offset_of!(JitState, mem_ctx) == 440);
const _: () = assert!(std::mem::offset_of!(JitState, chained) == 448);
const _: () = assert!(std::mem::offset_of!(JitState, ymm_zero_mask) == 456);
const _: () = assert!(std::mem::offset_of!(JitMemOps, rd_tlb) == 32);
const _: () = assert!(std::mem::offset_of!(JitMemOps, wr_tlb) == 40);

#[inline]
fn tlb_index(page: u64) -> usize {
    (((page >> 12) ^ (page >> 23)) as usize) & TLB_MASK
}

#[inline]
fn cache_index(rip: u64) -> usize {
    ((rip ^ (rip >> 4)) as usize) & ENTRY_CACHE_MASK
}

#[inline]
fn rflags_to_flags(rflags: u64) -> u8 {
    let mut f = 0u8;
    if rflags & (1 << 0) != 0 {
        f |= 1 << 0;
    }
    if rflags & (1 << 2) != 0 {
        f |= 1 << 1;
    }
    if rflags & (1 << 4) != 0 {
        f |= 1 << 2;
    }
    if rflags & (1 << 6) != 0 {
        f |= 1 << 3;
    }
    if rflags & (1 << 7) != 0 {
        f |= 1 << 4;
    }
    if rflags & (1 << 11) != 0 {
        f |= 1 << 5;
    }
    f
}

#[inline]
fn flags_to_rflags(flags: u8) -> u64 {
    let mut r = 0u64;
    if flags & (1 << 0) != 0 {
        r |= 1 << 0;
    }
    if flags & (1 << 1) != 0 {
        r |= 1 << 2;
    }
    if flags & (1 << 2) != 0 {
        r |= 1 << 4;
    }
    if flags & (1 << 3) != 0 {
        r |= 1 << 6;
    }
    if flags & (1 << 4) != 0 {
        r |= 1 << 7;
    }
    if flags & (1 << 5) != 0 {
        r |= 1 << 11;
    }
    r
}

struct MemCtx<'a> {
    mem: &'a mut Memory,
    rd_tlb: *mut TlbSlot,
    wr_tlb: *mut TlbSlot,
    code_epoch: u64,
    misses: u64,
}

extern "C" fn read_cb(ctx: *mut c_void, addr: u64, size: u32, out: *mut u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut MemCtx<'_>) };
    ctx.misses += 1;
    let sz = size as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let mut buf = [0u8; 8];
    let Some(host_page) = ctx.mem.aot_read_checked(addr, &mut buf[..sz]) else {
        return 0;
    };
    if !host_page.is_null() {
        let page = addr & PAGE_MASK;
        unsafe {
            *ctx.rd_tlb.add(tlb_index(page)) = TlbSlot {
                page,
                host: host_page,
            };
        }
    }
    unsafe {
        *out = u64::from_le_bytes(buf);
    }
    1
}

extern "C" fn write_cb(ctx: *mut c_void, addr: u64, size: u32, val: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut MemCtx<'_>) };
    ctx.misses += 1;
    let sz = size as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let buf = val.to_le_bytes();
    let Some(host_page) = ctx.mem.aot_write_checked(addr, &buf[..sz]) else {
        return 0;
    };
    if !host_page.is_null() {
        let page = addr & PAGE_MASK;
        unsafe {
            *ctx.wr_tlb.add(tlb_index(page)) = TlbSlot {
                page,
                host: host_page,
            };
        }
    }
    if ctx.mem.jit_code_epoch() != ctx.code_epoch {
        return 2;
    }
    1
}

extern "C" fn read128_cb(ctx: *mut c_void, addr: u64, out: *mut V128Bits) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut MemCtx<'_>) };
    ctx.misses += 1;
    let mut buf = [0u8; 16];
    let Some(host_page) = ctx.mem.aot_read_checked(addr, &mut buf) else {
        return 0;
    };
    if !host_page.is_null() {
        let page = addr & PAGE_MASK;
        unsafe {
            *ctx.rd_tlb.add(tlb_index(page)) = TlbSlot {
                page,
                host: host_page,
            };
        }
    }
    unsafe {
        *out = V128Bits {
            lo: u64::from_le_bytes(buf[..8].try_into().unwrap()),
            hi: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        };
    }
    1
}

extern "C" fn write128_cb(ctx: *mut c_void, addr: u64, val: V128Bits) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut MemCtx<'_>) };
    ctx.misses += 1;
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&val.lo.to_le_bytes());
    buf[8..16].copy_from_slice(&val.hi.to_le_bytes());
    let Some(host_page) = ctx.mem.aot_write_checked(addr, &buf) else {
        return 0;
    };
    if !host_page.is_null() {
        let page = addr & PAGE_MASK;
        unsafe {
            *ctx.wr_tlb.add(tlb_index(page)) = TlbSlot {
                page,
                host: host_page,
            };
        }
    }
    if ctx.mem.jit_code_epoch() != ctx.code_epoch {
        return 2;
    }
    1
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_invalidated: u64,
    pub calls: u64,
    pub chained_calls: u64,
    pub retired: u64,
    pub patched_links: u64,
    pub faults: u64,
    pub tlb_misses: u64,
    pub compile_failures: u64,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod aarch64;

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod codebuf {
    use std::ffi::c_void;

    const SLAB_SIZE: usize = 16 * 1024 * 1024;

    struct Slab {
        ptr: *mut u8,
        len: usize,
        used: usize,
    }

    unsafe impl Send for Slab {}

    impl Drop for Slab {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    libc::munmap(self.ptr.cast::<c_void>(), self.len);
                }
            }
        }
    }

    pub(super) struct CodeBuffer {
        slabs: Vec<Slab>,
        default_slab_size: usize,
    }

    #[cfg(target_os = "macos")]
    extern "C" {
        fn pthread_jit_write_protect_np(enabled: libc::c_int);
        fn sys_icache_invalidate(start: *mut c_void, len: usize);
    }

    #[cfg(target_os = "macos")]
    struct JitWriteGuard;
    #[cfg(target_os = "macos")]
    impl JitWriteGuard {
        fn enter() -> Self {
            unsafe { pthread_jit_write_protect_np(0) };
            Self
        }
    }
    #[cfg(target_os = "macos")]
    impl Drop for JitWriteGuard {
        fn drop(&mut self) {
            unsafe { pthread_jit_write_protect_np(1) };
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe fn flush_icache_aarch64(ptr: *const u8, len: usize) {
        let step = 64usize;
        let mut p = (ptr as usize) & !(step - 1);
        let end = (ptr as usize) + len;
        while p < end {
            core::arch::asm!("dc cvau, {p}", p = in(reg) p, options(nostack, preserves_flags));
            p += step;
        }
        core::arch::asm!("dsb ish", options(nostack, preserves_flags));
        p = (ptr as usize) & !(step - 1);
        while p < end {
            core::arch::asm!("ic ivau, {p}", p = in(reg) p, options(nostack, preserves_flags));
            p += step;
        }
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }

    impl CodeBuffer {
        pub(super) fn new() -> Self {
            Self::with_slab_size(SLAB_SIZE)
        }

        pub(super) fn with_slab_size(default_slab_size: usize) -> Self {
            Self {
                slabs: Vec::new(),
                default_slab_size,
            }
        }

        pub(super) fn clear(&mut self) {
            if self.slabs.len() > 1 {
                self.slabs.truncate(1);
            }
            if let Some(s) = self.slabs.first_mut() {
                s.used = 0;
            }
        }

        fn alloc_slab(&mut self, min_bytes: usize) -> Result<(), String> {
            let len = min_bytes.max(self.default_slab_size).next_multiple_of(4096);
            #[cfg(target_os = "macos")]
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                    libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT,
                    -1,
                    0,
                )
            };
            #[cfg(any(target_os = "linux", target_os = "android"))]
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            };
            if ptr == libc::MAP_FAILED || ptr.is_null() {
                return Err("JIT mmap failed".into());
            }
            self.slabs.push(Slab {
                ptr: ptr.cast::<u8>(),
                len,
                used: 0,
            });
            Ok(())
        }

        pub(super) fn emit_words(&mut self, words: &[u32]) -> Result<*const u8, String> {
            let nbytes = words.len() * 4;
            let aligned = nbytes.next_multiple_of(16);
            if self
                .slabs
                .last()
                .is_none_or(|s| s.used.saturating_add(aligned) > s.len)
            {
                self.alloc_slab(aligned)?;
            }
            let slab = self.slabs.last_mut().unwrap();
            let dst = unsafe { slab.ptr.add(slab.used) };

            #[cfg(target_os = "macos")]
            {
                let _guard = JitWriteGuard::enter();
                unsafe {
                    std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, dst, nbytes);
                    sys_icache_invalidate(dst.cast::<c_void>(), nbytes);
                }
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            unsafe {
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_WRITE,
                );
                std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, dst, nbytes);
                flush_icache_aarch64(dst, nbytes);
                let _ = libc::mprotect(
                    slab.ptr.cast::<c_void>(),
                    slab.len,
                    libc::PROT_READ | libc::PROT_EXEC,
                );
            }
            slab.used += aligned;
            Ok(dst)
        }

        /// Patch an emitted unconditional `B` instruction in place to jump directly to `target`.
        /// Returns `false` if `target` is out of ±128MB signed 26-bit branch range.
        pub(super) fn patch_branch(&self, branch_ptr: *mut u32, target: *const u8) -> bool {
            let diff_bytes = (target as isize).wrapping_sub(branch_ptr as isize);
            if (diff_bytes & 3) != 0 {
                return false;
            }
            let diff_words = diff_bytes >> 2;
            if !(-(1 << 25)..(1 << 25)).contains(&diff_words) {
                return false;
            }
            let insn: u32 = 0x1400_0000 | ((diff_words as u32) & 0x03ff_ffff);
            #[cfg(target_os = "macos")]
            {
                let _guard = JitWriteGuard::enter();
                unsafe {
                    branch_ptr.write(insn);
                    sys_icache_invalidate(branch_ptr.cast::<c_void>(), 4);
                }
                true
            }
            #[cfg(any(target_os = "linux", target_os = "android"))]
            {
                let addr = branch_ptr as usize;
                let Some(slab) = self
                    .slabs
                    .iter()
                    .find(|s| addr >= s.ptr as usize && addr + 4 <= s.ptr as usize + s.len)
                else {
                    return false;
                };
                unsafe {
                    let _ = libc::mprotect(
                        slab.ptr.cast::<c_void>(),
                        slab.len,
                        libc::PROT_READ | libc::PROT_WRITE,
                    );
                    branch_ptr.write(insn);
                    flush_icache_aarch64(branch_ptr.cast::<u8>(), 4);
                    let _ = libc::mprotect(
                        slab.ptr.cast::<c_void>(),
                        slab.len,
                        libc::PROT_READ | libc::PROT_EXEC,
                    );
                }
                true
            }
        }
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
struct BlockEntry {
    code: *const u8,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
pub struct JitRuntime {
    // Dedicated slab for the reusable entry trampoline & inline dispatcher so
    // `codebuf.clear()` never wipes it on SMC invalidation.
    _tramp_buf: codebuf::CodeBuffer,
    enter_fn: Option<JitEnterFn>,
    codebuf: codebuf::CodeBuffer,
    blocks: HashMap<u64, BlockEntry>,
    cold_hits: HashMap<u64, u16>,
    failed: HashMap<u64, ()>,
    pending_links: HashMap<u64, Vec<*mut u32>>,
    fail_mnemonics: HashMap<Mnemonic, u64>,
    cache: Box<[CacheSlot; ENTRY_CACHE_SIZE]>,
    rd_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    wr_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    tlb_epoch: u64,
    code_epoch: u64,
    code_epoch_init: bool,
    hot_threshold: u16,
    stats: JitStats,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
impl JitRuntime {
    pub fn is_supported() -> bool {
        true
    }

    pub fn new() -> Self {
        let hot_threshold = std::env::var("WIRE_JIT_THRESHOLD")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(16);
        let mut tramp_buf = codebuf::CodeBuffer::with_slab_size(4096);
        let tramp = aarch64::emit_trampoline();
        let enter_fn = tramp_buf.emit_words(&tramp.code_words).ok().map(|base| unsafe {
            std::mem::transmute::<*const u8, JitEnterFn>(base.add(tramp.entry_offset * 4))
        });
        Self {
            _tramp_buf: tramp_buf,
            enter_fn,
            codebuf: codebuf::CodeBuffer::new(),
            blocks: HashMap::with_capacity(8192),
            cold_hits: HashMap::with_capacity(8192),
            failed: HashMap::new(),
            pending_links: HashMap::new(),
            fail_mnemonics: HashMap::new(),
            cache: vec![CacheSlot::default(); ENTRY_CACHE_SIZE]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            rd_tlb: vec![TlbSlot::default(); TLB_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            wr_tlb: vec![TlbSlot::default(); TLB_ENTRIES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            tlb_epoch: 0,
            code_epoch: 0,
            code_epoch_init: false,
            hot_threshold,
            stats: JitStats::default(),
        }
    }

    pub fn set_hot_threshold(&mut self, threshold: u16) {
        self.hot_threshold = threshold;
    }

    pub fn stats(&self) -> JitStats {
        self.stats
    }

    pub fn format_fail_histogram(&self) -> String {
        let mut entries: Vec<(Mnemonic, u64)> =
            self.fail_mnemonics.iter().map(|(&m, &c)| (m, c)).collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1));
        entries
            .into_iter()
            .take(12)
            .map(|(m, c)| format!("{m:?}={c}"))
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn invalidate_all_code(&mut self) {
        self.stats.blocks_invalidated += self.blocks.len() as u64;
        self.blocks.clear();
        self.cache.fill(CacheSlot::default());
        self.failed.clear();
        self.pending_links.clear();
        self.cold_hits.clear();
        self.codebuf.clear();
    }

    fn sync_epoch(&mut self, mem: &Memory) {
        // 1. TLB epoch tracks all mapping/guard changes; never wipes compiled code!
        let epoch = mem.aot_epoch();
        if epoch != self.tlb_epoch {
            let delta = epoch.wrapping_sub(self.tlb_epoch);
            let mut full = delta == 0 || delta > 16;
            if !full {
                let mut total_pages = 0u64;
                for step in 0..delta {
                    let (s, e) = mem.aot_inv_range(self.tlb_epoch.wrapping_add(step));
                    if (s == 0 && e == u64::MAX) || e <= s {
                        full = true;
                        break;
                    }
                    let p0 = s & PAGE_MASK;
                    let p1 = e.saturating_add(4095) & PAGE_MASK;
                    total_pages = total_pages.saturating_add((p1 - p0) / 4096);
                    if total_pages > 64 {
                        full = true;
                        break;
                    }
                }
                if !full {
                    for step in 0..delta {
                        let (s, e) = mem.aot_inv_range(self.tlb_epoch.wrapping_add(step));
                        let mut p = s & PAGE_MASK;
                        let end = e.saturating_add(4095) & PAGE_MASK;
                        while p < end {
                            let idx = tlb_index(p);
                            if self.rd_tlb[idx].page == p {
                                self.rd_tlb[idx] = TlbSlot::default();
                            }
                            if self.wr_tlb[idx].page == p {
                                self.wr_tlb[idx] = TlbSlot::default();
                            }
                            p = p.wrapping_add(4096);
                        }
                    }
                }
            }
            if full {
                self.rd_tlb.fill(TlbSlot::default());
                self.wr_tlb.fill(TlbSlot::default());
            }
            self.tlb_epoch = epoch;
        }

        // 2. Code epoch tracks strictly executable mapping changes and SMC writes.
        let ce = mem.jit_code_epoch();
        if !self.code_epoch_init {
            self.code_epoch = ce;
            self.code_epoch_init = true;
        } else if ce != self.code_epoch {
            self.invalidate_all_code();
            self.code_epoch = ce;
        }
    }

    #[inline(always)]
    fn lookup_cached(&mut self, rip: u64) -> Option<*const u8> {
        let slot = cache_index(rip);
        if self.cache[slot].rip == rip {
            return Some(self.cache[slot].code);
        }
        let entry = self.blocks.get(&rip)?;
        self.cache[slot] = CacheSlot {
            rip,
            code: entry.code,
        };
        Some(entry.code)
    }

    fn get_or_compile(
        &mut self,
        rip: u64,
        mem: &mut Memory,
        is_boundary: &impl Fn(u64) -> bool,
    ) -> Option<*const u8> {
        if let Some(code) = self.lookup_cached(rip) {
            return Some(code);
        }
        if self.failed.contains_key(&rip) {
            return None;
        }
        if !mem.aot_entry_executable(rip) {
            return None;
        }
        if self.hot_threshold > 0 {
            let cnt = self.cold_hits.entry(rip).or_insert(0);
            *cnt = cnt.saturating_add(1);
            if *cnt < self.hot_threshold {
                return None;
            }
            self.cold_hits.remove(&rip);
        }
        let page_end = (rip & PAGE_MASK) + 4096;
        let max_len = (page_end - rip) as usize;
        let mut buf = [0u8; 4096];
        let slice = &mut buf[..max_len];
        if mem.aot_read_checked(rip, slice).is_none() {
            return None;
        }
        let meta = match aarch64::compile_block(rip, slice, is_boundary) {
            Ok(m) => m,
            Err(fail_mnem) => {
                self.failed.insert(rip, ());
                self.stats.compile_failures += 1;
                if let Some(mnem) = fail_mnem {
                    *self.fail_mnemonics.entry(mnem).or_insert(0) += 1;
                }
                return None;
            }
        };
        let code_ptr = match self.codebuf.emit_words(&meta.code_words) {
            Ok(p) => p,
            Err(_) => {
                self.failed.insert(rip, ());
                self.stats.compile_failures += 1;
                return None;
            }
        };
        self.blocks.insert(rip, BlockEntry { code: code_ptr });
        self.cache[cache_index(rip)] = CacheSlot {
            rip,
            code: code_ptr,
        };
        self.stats.blocks_compiled += 1;

        // Patch outgoing static exits (including self-loops now that `rip` is in `self.blocks`).
        for ex in meta.direct_exits {
            if is_boundary(ex.target_rip) {
                continue;
            }
            let branch_ptr = unsafe { (code_ptr as *mut u32).add(ex.branch_word_idx) };
            if let Some(target_entry) = self.blocks.get(&ex.target_rip) {
                if self.codebuf.patch_branch(branch_ptr, target_entry.code) {
                    self.stats.patched_links += 1;
                }
            } else {
                self.pending_links
                    .entry(ex.target_rip)
                    .or_default()
                    .push(branch_ptr);
            }
        }
        // Patch any previously compiled blocks waiting for `rip`.
        if let Some(waiters) = self.pending_links.remove(&rip) {
            for branch_ptr in waiters {
                if self.codebuf.patch_branch(branch_ptr, code_ptr) {
                    self.stats.patched_links += 1;
                }
            }
        }
        Some(code_ptr)
    }

    /// Returns:
    /// - `None` when `cpu.rip` is not compiled/hot yet (caller runs interpreter).
    /// - `Some(false)` when JIT executed >= 1 instruction cleanly.
    /// - `Some(true)` when JIT hit a memory fault / `PAGE_GUARD` / `#DE` or unsupported
    ///   instruction at exact `cpu.rip` (caller must invoke `cpu.step_fallback(mem)`).
    pub fn try_execute(
        &mut self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
        is_boundary: impl Fn(u64) -> bool,
    ) -> Option<bool> {
        let enter_fn = self.enter_fn?;
        let rip = cpu.rip;
        if is_boundary(rip) {
            return None;
        }
        self.sync_epoch(mem);
        let first_code = self.get_or_compile(rip, mem, &is_boundary)?;

        let mut state = JitState {
            gprs: cpu.regs,
            xmms: [V128Bits::default(); 16],
            rip,
            gs_base: cpu.gs_base,
            flags: rflags_to_flags(cpu.rflags),
            smc_exit: 0,
            _pad0: [0; 6],
            exit_target: 0,
            fault_rip: 0,
            retired: 0,
            budget: remaining.clamp(1, u64::MAX / 2),
            mem_ctx: std::ptr::null_mut(),
            chained: 0,
            ymm_zero_mask: 0,
            _pad1: [0; 6],
        };
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(
                cpu.xmm.as_ptr() as *const u8,
                state.xmms.as_mut_ptr() as *mut u8,
                16 * 16,
            );
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, src) in state.xmms.iter_mut().zip(cpu.xmm.iter()) {
            *dst = V128Bits {
                lo: u64::from_le_bytes(src[..8].try_into().unwrap()),
                hi: u64::from_le_bytes(src[8..16].try_into().unwrap()),
            };
        }

        let rd_tlb_ptr = self.rd_tlb.as_mut_ptr();
        let wr_tlb_ptr = self.wr_tlb.as_mut_ptr();
        let mut ctx = MemCtx {
            mem,
            rd_tlb: rd_tlb_ptr,
            wr_tlb: wr_tlb_ptr,
            code_epoch: self.code_epoch,
            misses: 0,
        };
        state.mem_ctx = (&mut ctx as *mut MemCtx<'_>).cast();
        let ops = JitMemOps {
            read: read_cb,
            write: write_cb,
            read128: read128_cb,
            write128: write128_cb,
            rd_tlb: rd_tlb_ptr,
            wr_tlb: wr_tlb_ptr,
        };

        let mut cur_code = first_code;
        let mut needs_fallback = false;
        let final_rip = loop {
            let rc = enter_fn(&mut state, &ops, self.cache.as_ptr(), cur_code);
            match rc {
                EXIT_CHAIN => {
                    let next = state.exit_target;
                    let smc = state.smc_exit != 0;
                    state.smc_exit = 0;
                    if smc {
                        let mem_ptr: *const Memory = ctx.mem;
                        unsafe { self.sync_epoch(&*mem_ptr) };
                        ctx.code_epoch = self.code_epoch;
                    }
                    if state.retired >= state.budget || is_boundary(next) {
                        break next;
                    }
                    // If `enter_fn` exited because `next` wasn't cached (or SMC cleared code),
                    // try compiling/fetching directly without round-tripping through Cpu64!
                    let mem_ref: &mut Memory = unsafe { &mut *(ctx.mem as *mut Memory) };
                    let mem_ro: *const Memory = mem_ref;
                    unsafe { self.sync_epoch(&*mem_ro) };
                    ctx.code_epoch = self.code_epoch;
                    let Some(next_code) = self.get_or_compile(next, mem_ref, &is_boundary) else {
                        break next;
                    };
                    state.rip = next;
                    cur_code = next_code;
                    state.chained = state.chained.wrapping_add(1);
                }
                EXIT_BUDGET => {
                    if state.retired == 0 {
                        let end_mem: *const Memory = ctx.mem;
                        unsafe {
                            self.sync_epoch(&*end_mem);
                        }
                        self.stats.tlb_misses += ctx.misses;
                        return None;
                    }
                    break state.rip;
                }
                EXIT_FAULT => {
                    self.stats.faults += 1;
                    needs_fallback = true;
                    break state.fault_rip;
                }
                EXIT_FALLBACK | _ => {
                    needs_fallback = true;
                    break state.rip;
                }
            }
        };
        let tlb_misses = ctx.misses;
        let end_mem: *const Memory = ctx.mem;
        unsafe {
            self.sync_epoch(&*end_mem);
        }

        cpu.regs = state.gprs;
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(
                state.xmms.as_ptr() as *const u8,
                cpu.xmm.as_mut_ptr() as *mut u8,
                16 * 16,
            );
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, src) in cpu.xmm.iter_mut().zip(state.xmms.iter()) {
            dst[..8].copy_from_slice(&src.lo.to_le_bytes());
            dst[8..16].copy_from_slice(&src.hi.to_le_bytes());
        }
        cpu.gs_base = state.gs_base;
        if state.ymm_zero_mask != 0 {
            let mut m = state.ymm_zero_mask;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                cpu.ymm_hi[idx] = [0u8; 16];
                m &= m - 1;
            }
        }
        cpu.rflags = (cpu.rflags & !ARITH_RFLAGS) | flags_to_rflags(state.flags);
        cpu.retired += state.retired;
        cpu.work += state.retired;
        cpu.rip = final_rip;

        self.stats.calls += 1;
        self.stats.chained_calls += state.chained;
        self.stats.retired += state.retired;
        self.stats.tlb_misses += tlb_misses;

        Some(needs_fallback)
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
pub struct JitRuntime;

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
impl JitRuntime {
    pub fn is_supported() -> bool {
        false
    }
    pub fn new() -> Self {
        Self
    }
    pub fn set_hot_threshold(&mut self, _threshold: u16) {}
    pub fn stats(&self) -> JitStats {
        JitStats::default()
    }
    pub fn format_fail_histogram(&self) -> String {
        String::new()
    }
    pub fn try_execute(
        &mut self,
        _cpu: &mut Cpu64,
        _mem: &mut Memory,
        _remaining: u64,
        _is_boundary: impl Fn(u64) -> bool,
    ) -> Option<bool> {
        None
    }
}

impl Default for JitRuntime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, PAGE, READ, WRITE};

    fn run_diff_with_budget(
        code: &[u8],
        init_regs: [u64; 16],
        init_xmm: [[u8; 16]; 16],
        init_rflags: u64,
        budget_step: u64,
    ) {
        if !JitRuntime::is_supported() {
            return;
        }
        let code_base = 0x10_0000u64;
        let stack_base = 0x20_0000u64;
        let data_base = 0x30_0000u64;
        let stop_rip = code_base + code.len() as u64;

        let setup = |regs: [u64; 16], xmms: [[u8; 16]; 16], rf: u64| {
            let mut mem = Memory::default();
            mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
            mem.write(code_base, code).unwrap();
            mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
            mem.map(stack_base, PAGE * 2, READ | WRITE).unwrap();
            mem.map(data_base, PAGE * 2, READ | WRITE).unwrap();
            let mut cpu = Cpu64::new(code_base, stack_base + PAGE + 0x800);
            cpu.regs = regs;
            cpu.regs[4] = stack_base + PAGE + 0x800;
            cpu.xmm = xmms;
            cpu.rflags = rf;
            (cpu, mem)
        };

        let (mut cpu_i, mut mem_i) = setup(init_regs, init_xmm, init_rflags);
        let mut steps = 0;
        while cpu_i.rip != stop_rip && steps < 400 {
            cpu_i.step_fallback(&mut mem_i).unwrap();
            steps += 1;
        }
        assert_eq!(cpu_i.rip, stop_rip, "interpreter did not reach stop_rip");

        let (mut cpu_j, mut mem_j) = setup(init_regs, init_xmm, init_rflags);
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        let mut jsteps = 0;
        while cpu_j.rip != stop_rip && jsteps < 400 {
            match jit.try_execute(&mut cpu_j, &mut mem_j, budget_step, |pc| pc == stop_rip) {
                Some(true) => cpu_j.step_fallback(&mut mem_j).unwrap(),
                Some(false) => {}
                None => cpu_j.step_fallback(&mut mem_j).unwrap(),
            }
            jsteps += 1;
        }
        assert_eq!(cpu_j.rip, stop_rip, "JIT did not reach stop_rip");
        assert_eq!(cpu_j.regs, cpu_i.regs, "GPR mismatch:\n  jit={:?}\n  int={:?}", cpu_j.regs, cpu_i.regs);
        assert_eq!(cpu_j.xmm, cpu_i.xmm, "XMM mismatch:\n  jit={:?}\n  int={:?}", cpu_j.xmm, cpu_i.xmm);
        assert_eq!(
            cpu_j.rflags & ARITH_RFLAGS,
            cpu_i.rflags & ARITH_RFLAGS,
            "RFLAGS mismatch: jit={:#x} interp={:#x}",
            cpu_j.rflags & ARITH_RFLAGS,
            cpu_i.rflags & ARITH_RFLAGS
        );
        assert_eq!(cpu_j.retired, cpu_i.retired, "retired mismatch");
        assert!(jit.stats().blocks_compiled >= 1);
    }

    fn run_diff(code: &[u8], init_regs: [u64; 16], init_xmm: [[u8; 16]; 16], init_rflags: u64) {
        run_diff_with_budget(code, init_regs, init_xmm, init_rflags, 500);
    }

    #[test]
    fn jit_matches_interp_alu_flags_shifts_imul() {
        let code: &[u8] = &[
            0xb8, 0xff, 0xff, 0xff, 0x7f, // mov eax, 0x7fffffff
            0x83, 0xc0, 0x01, // add eax, 1
            0x48, 0xff, 0xc0, // inc rax
            0x48, 0xff, 0xc8, // dec rax
            0x48, 0x29, 0xcb, // sub rbx, rcx
            0x48, 0xc1, 0xe2, 0x03, // shl rdx, 3
            0x48, 0xc1, 0xfe, 0x02, // sar rsi, 2
            0x48, 0x6b, 0xfb, 0x07, // imul rdi, rbx, 7
            0x41, 0x0f, 0xc8, // bswap r8d
            0x48, 0x99, // cqo
            0x4d, 0x0f, 0x45, 0xca, // cmovne r9, r10
            0x48, 0x85, 0xc0, // test rax, rax
        ];
        let mut regs = [0u64; 16];
        regs[1] = 20;
        regs[3] = 5;
        regs[2] = 0x1234;
        regs[6] = (-40i64) as u64;
        regs[8] = 0xdead_beef_1234_5678;
        regs[9] = 111;
        regs[10] = 999;
        run_diff(code, regs, [[0; 16]; 16], 0x202);
        // Verify exact block-budget boundary splitting as well.
        run_diff_with_budget(code, regs, [[0; 16]; 16], 0x202, 5);
    }

    #[test]
    fn jit_matches_interp_call_ret_and_stack() {
        let code: &[u8] = &[
            0xe8, 0x06, 0x00, 0x00, 0x00, // 0x00: call +6 -> 0x0b
            0x48, 0x83, 0xc0, 0x0a, // 0x05: add rax, 10
            0xeb, 0x0d, // 0x09: jmp +13 -> 0x18 (end)
            0x53, // 0x0b: push rbx
            0x48, 0xc7, 0xc3, 0x20, 0x00, 0x00, 0x00, // 0x0c: mov rbx, 32
            0x48, 0x01, 0xd8, // 0x13: add rax, rbx
            0x5b, // 0x16: pop rbx
            0xc3, // 0x17: ret
        ];
        let mut regs = [0u64; 16];
        regs[0] = 100;
        regs[3] = 777;
        run_diff(code, regs, [[0; 16]; 16], 0x202);
    }

    #[test]
    fn jit_matches_interp_sse_fp_and_ucomisd() {
        let code: &[u8] = &[
            0xf2, 0x0f, 0x58, 0xc1, // addsd xmm0, xmm1
            0xf2, 0x0f, 0x59, 0xc2, // mulsd xmm0, xmm2
            0xf2, 0x0f, 0x5a, 0xd8, // cvtsd2ss xmm3, xmm0
            0x66, 0x0f, 0x2e, 0xc1, // ucomisd xmm0, xmm1
            0x0f, 0x97, 0xc0, // seta al
        ];
        let mut xmms = [[0u8; 16]; 16];
        xmms[0][..8].copy_from_slice(&3.5f64.to_le_bytes());
        xmms[1][..8].copy_from_slice(&1.25f64.to_le_bytes());
        xmms[2][..8].copy_from_slice(&2.0f64.to_le_bytes());
        run_diff(code, [0u64; 16], xmms, 0x202);
    }

    #[test]
    fn jit_matches_interp_extended_sse_and_bitops() {
        let code: &[u8] = &[
            0x66, 0x48, 0x0f, 0x6e, 0xc3, // movq xmm0, rbx
            0x66, 0x0f, 0x6e, 0xc8, // movd xmm1, eax
            0x66, 0x0f, 0xef, 0xd2, // pxor xmm2, xmm2
            0x66, 0x0f, 0xeb, 0xd0, // por xmm2, xmm0
            0x66, 0x0f, 0xdb, 0xd0, // pand xmm2, xmm0
            0x66, 0x0f, 0xdf, 0xd1, // pandn xmm2, xmm1
            0xf2, 0x0f, 0x51, 0xdb, // sqrtsd xmm3, xmm3
            0xf2, 0x0f, 0x5d, 0xdc, // minsd xmm3, xmm4
            0xf2, 0x0f, 0x5f, 0xdd, // maxsd xmm3, xmm5
            0xf2, 0x0f, 0x2c, 0xf3, // cvttsd2si esi, xmm3
            0xf2, 0x48, 0x0f, 0x2c, 0xfd, // cvttsd2si rdi, xmm5
            0x48, 0xc1, 0xc0, 0x05, // rol rax, 5
            0x48, 0xc1, 0xc9, 0x03, // ror rcx, 3
            0x4c, 0x0f, 0xa3, 0xca, // bt rdx, r9
            0xf3, 0x4d, 0x0f, 0xb8, 0xd0, // popcnt r10, r8
            0x4d, 0x0f, 0xbc, 0xd8, // bsf r11, r8
            0x4d, 0x0f, 0xbd, 0xe0, // bsr r12, r8
            0x4c, 0x87, 0xeb, // xchg rbx, r13
            0x48, 0x0f, 0xc1, 0xc6, // xadd rsi, rax
            0x48, 0x0f, 0xb1, 0xf7, // cmpxchg rdi, rsi
            0x0f, 0x2f, 0xc1, // comiss xmm0, xmm1
        ];
        let mut regs = [0u64; 16];
        regs[0] = 0x1234_5678_9abc_def0;
        regs[1] = 0xf0e1_d2c3_b4a5_9687;
        regs[2] = 0b1010_0101;
        regs[3] = 0x4022_0000_0000_0000;
        regs[8] = 0x00f0_0010_0000_0100;
        regs[9] = 5;
        regs[13] = 0x4242;
        let mut xmms = [[0u8; 16]; 16];
        xmms[3][..8].copy_from_slice(&9.0f64.to_le_bytes());
        xmms[4][..8].copy_from_slice(&2.5f64.to_le_bytes());
        xmms[5][..8].copy_from_slice(&f64::NAN.to_le_bytes());
        run_diff(code, regs, xmms, 0x202);
    }

    #[test]
    fn jit_matches_interp_mul_div_idiv_and_de_fallback() {
        // Test MUL, DIV, IDIV normal cases.
        let code: &[u8] = &[
            0x48, 0xf7, 0xe3, // mul rbx
            0x48, 0x31, 0xd2, // xor rdx, rdx
            0x48, 0xf7, 0xf1, // div rcx
            0x48, 0x99, // cqo
            0x48, 0xf7, 0xfe, // idiv rsi
        ];
        let mut regs = [0u64; 16];
        regs[0] = 12345;
        regs[3] = 6789;
        regs[1] = 17;
        regs[6] = (-7i64) as u64;
        run_diff(code, regs, [[0; 16]; 16], 0x202);

        // Divide by zero must trigger fault fallback at exact RIP.
        if !JitRuntime::is_supported() {
            return;
        }
        let code_base = 0x10_0000u64;
        let div0: &[u8] = &[0x48, 0xf7, 0xf1]; // div rcx
        let mut mem = Memory::default();
        mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(code_base, div0).unwrap();
        mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
        let mut cpu = Cpu64::new(code_base, 0x20_0000);
        cpu.regs[0] = 10;
        cpu.regs[1] = 0;
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        let res = jit.try_execute(&mut cpu, &mut mem, 10, |pc| pc == code_base + 3);
        assert_eq!(res, Some(true));
        assert_eq!(cpu.rip, code_base);
        assert!(cpu.step_fallback(&mut mem).is_err());
    }

    #[test]
    fn jit_preserves_page_guard_fault_and_invalidates_smc() {
        if !JitRuntime::is_supported() {
            return;
        }
        let code_base = 0x10_0000u64;
        let data_base = 0x30_0000u64;
        // mov rax, [rdi]
        let code: &[u8] = &[0x48, 0x8b, 0x07];
        let mut mem = Memory::default();
        mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
        mem.write(code_base, code).unwrap();
        mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
        mem.map(data_base, PAGE, READ | WRITE).unwrap();
        mem.virtual_protect(
            data_base,
            PAGE,
            crate::mem::PAGE_READWRITE | crate::mem::PAGE_GUARD,
        )
        .unwrap();

        let mut cpu = Cpu64::new(code_base, 0x20_0000);
        cpu.regs[7] = data_base;
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        let res = jit.try_execute(&mut cpu, &mut mem, 10, |pc| pc == code_base + 3);
        assert_eq!(res, Some(true), "expected fallback on PAGE_GUARD");
        assert_eq!(cpu.rip, code_base, "fault_rip must remain exact");
        let err = cpu.step_fallback(&mut mem).unwrap_err();
        assert!(err.contains("guard-page"), "expected guard fault, got {err}");

        // Non-exec data page map/unmap must NOT invalidate compiled blocks!
        let compiled_before = jit.stats().blocks_compiled;
        let inv_before = jit.stats().blocks_invalidated;
        let scratch = 0x50_0000u64;
        mem.map(scratch, PAGE, READ | WRITE).unwrap();
        mem.unmap(scratch, PAGE).unwrap();
        jit.sync_epoch(&mem);
        assert_eq!(jit.stats().blocks_invalidated, inv_before, "data unmap must not wipe code cache");
        assert!(compiled_before >= 1);

        // Self-modifying code invalidation test:
        mem.protect(code_base, PAGE, READ | WRITE).unwrap();
        mem.write(code_base, &[0xb8, 42, 0, 0, 0]).unwrap(); // mov eax, 42
        mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
        cpu.rip = code_base;
        cpu.regs[0] = 0;
        let res2 = jit.try_execute(&mut cpu, &mut mem, 10, |pc| pc == code_base + 5);
        assert_eq!(res2, Some(false));
        assert_eq!(cpu.regs[0], 42);
        assert!(jit.stats().blocks_invalidated >= 1);
    }

    #[test]
    fn jit_matches_interp_packed_fp_simd() {
        let code: &[u8] = &[
            0x0f, 0x58, 0xc1, // addps xmm0, xmm1
            0x0f, 0x5c, 0xc2, // subps xmm0, xmm2
            0x0f, 0x59, 0xc3, // mulps xmm0, xmm3
            0x0f, 0x5e, 0xc2, // divps xmm0, xmm2
            0x0f, 0x51, 0xe0, // sqrtps xmm4, xmm0
            0x0f, 0x5d, 0xeb, // minps xmm5, xmm3
            0x0f, 0x5f, 0xf3, // maxps xmm6, xmm3
            0x66, 0x0f, 0x58, 0xf9, // addpd xmm7, xmm1
            0x66, 0x0f, 0x59, 0xfa, // mulpd xmm7, xmm2
            0x66, 0x0f, 0x5d, 0xfc, // minpd xmm7, xmm4
            0x66, 0x0f, 0x5f, 0xfd, // maxpd xmm7, xmm5
        ];
        let mut xmms = [[0u8; 16]; 16];
        let put_f32s = |slot: &mut [u8; 16], vals: [f32; 4]| {
            for (k, v) in vals.iter().enumerate() {
                slot[k * 4..k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        };
        let put_f64s = |slot: &mut [u8; 16], vals: [f64; 2]| {
            slot[0..8].copy_from_slice(&vals[0].to_le_bytes());
            slot[8..16].copy_from_slice(&vals[1].to_le_bytes());
        };
        put_f32s(&mut xmms[0], [1.0, 4.0, 9.0, 16.0]);
        put_f32s(&mut xmms[1], [3.0, 2.0, 1.0, 4.0]);
        put_f32s(&mut xmms[2], [2.0, 2.0, 2.0, 2.0]);
        put_f32s(&mut xmms[3], [2.5, -0.0, f32::NAN, 5.0]);
        put_f32s(&mut xmms[5], [1.0, 0.0, 3.0, 7.0]);
        put_f32s(&mut xmms[6], [1.0, 0.0, 3.0, 7.0]);
        put_f64s(&mut xmms[7], [3.25, -0.0]);
        put_f64s(&mut xmms[4], [f64::NAN, 0.0]);
        run_diff(code, [0u64; 16], xmms, 0x202);
    }

    #[test]
    fn jit_matches_interp_shuffles_unpacks_converts_and_int_simd() {
        let code: &[u8] = &[
            0x0f, 0xc6, 0xc1, 0xb1, // shufps xmm0, xmm1, 0xb1
            0x66, 0x0f, 0xc6, 0xd3, 0x02, // shufpd xmm2, xmm3, 0x02
            0x66, 0x0f, 0x70, 0xe1, 0x1b, // pshufd xmm4, xmm1, 0x1b
            0x0f, 0x14, 0xc1, // unpcklps xmm0, xmm1
            0x0f, 0x15, 0xd3, // unpckhps xmm2, xmm3
            0x66, 0x0f, 0x14, 0xe1, // unpcklpd xmm4, xmm1
            0x66, 0x0f, 0x60, 0xe9, // punpcklbw xmm5, xmm1
            0x66, 0x0f, 0x69, 0xf2, // punpckhwd xmm6, xmm2
            0x0f, 0x16, 0xc5, // movlhps xmm0, xmm5
            0x0f, 0x12, 0xd6, // movhlps xmm2, xmm6
            0x0f, 0x5b, 0xfb, // cvtdq2ps xmm7, xmm3
            0xf3, 0x0f, 0x5b, 0xc7, // cvttps2dq xmm0, xmm7
            0x0f, 0x5a, 0xcf, // cvtps2pd xmm1, xmm7
            0x66, 0x0f, 0x5a, 0xd1, // cvtpd2ps xmm2, xmm1
            0xf3, 0x0f, 0xe6, 0xd8, // cvtdq2pd xmm3, xmm0
            0x66, 0x0f, 0x73, 0xd8, 0x03, // psrldq xmm0, 3
            0x66, 0x0f, 0x73, 0xf8, 0x05, // pslldq xmm0, 5
            0x66, 0x0f, 0x72, 0xf4, 0x04, // pslld xmm4, 4
            0x66, 0x0f, 0x72, 0xd4, 0x02, // psrld xmm4, 2
            0x66, 0x0f, 0x72, 0xe4, 0x03, // psrad xmm4, 3
            0x66, 0x0f, 0xfe, 0xc4, // paddd xmm0, xmm4
            0x66, 0x0f, 0xfa, 0xc5, // psubd xmm0, xmm5
            0x66, 0x0f, 0x74, 0xc6, // pcmpeqb xmm0, xmm6
            0x66, 0x0f, 0xd7, 0xc0, // pmovmskb eax, xmm0
        ];
        let mut xmms = [[0u8; 16]; 16];
        xmms[0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        xmms[1] = [
            0x80, 0x01, 0xfe, 0x03, 0x7f, 0x81, 0x00, 0xff, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60,
            0x70, 0x90,
        ];
        xmms[2] = [0xaa; 16];
        xmms[3] = [
            0x00, 0x00, 0x80, 0xbf, 0xff, 0xff, 0xff, 0x7f, 0x01, 0x00, 0x00, 0x80, 0x00, 0x00,
            0x40, 0x41,
        ];
        xmms[5] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 9, 10, 11, 12, 13, 14, 15, 16];
        xmms[6] = xmms[5];
        xmms[7][0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        xmms[7][4..8].copy_from_slice(&(-3.7f32).to_le_bytes());
        xmms[7][8..12].copy_from_slice(&(2147483648.0f32).to_le_bytes());
        xmms[7][12..16].copy_from_slice(&(42.25f32).to_le_bytes());
        run_diff(code, [0u64; 16], xmms, 0x202);
    }

    #[test]
    fn jit_matches_interp_bt_bts_btr_btc_and_lock_ops() {
        let data_addr = 0x30_0040u64;
        // Initialize [data_addr] = 0x0f0f, [data_addr - 8] = 0x1234, test reg & signed mem offsets + LOCK ops.
        let code: &[u8] = &[
            0x48, 0xc7, 0x07, 0x0f, 0x0f, 0x00, 0x00, // mov qword [rdi], 0x0f0f
            0x48, 0xc7, 0x47, 0xf8, 0x34, 0x12, 0x00, 0x00, // mov qword [rdi-8], 0x1234
            0x48, 0x0f, 0xab, 0xc3, // bts rbx, rax
            0x48, 0x0f, 0xb3, 0xc3, // btr rbx, rax
            0x48, 0x0f, 0xbb, 0xc3, // btc rbx, rax
            0xf0, 0x48, 0x0f, 0xab, 0x0f, // lock bts [rdi], rcx (negative offset!)
            0xf0, 0x48, 0x0f, 0xb3, 0x17, // lock btr [rdi], rdx
            0xf0, 0x48, 0x0f, 0xbb, 0x37, // lock btc [rdi], rsi
            0xf0, 0x48, 0x0f, 0xb1, 0x07, // lock cmpxchg [rdi], rax
            0xf0, 0x48, 0x0f, 0xc1, 0x17, // lock xadd [rdi], rdx
            0xf0, 0x48, 0x83, 0x0c, 0x24, 0x00, // lock or qword [rsp], 0
        ];
        let mut regs = [0u64; 16];
        regs[0] = 5;
        regs[1] = (-62i64) as u64; // hits [rdi - 8], bit 2
        regs[2] = 1;
        regs[3] = 0x10;
        regs[6] = 3;
        regs[7] = data_addr;
        run_diff(code, regs, [[0; 16]; 16], 0x202);
    }

    #[test]
    fn jit_matches_interp_direct_chaining_loop() {
        if !JitRuntime::is_supported() {
            return;
        }
        // Tight countdown loop calling a helper and branching back directly:
        // 0x00: call +8 (0x0d)
        // 0x05: dec rcx
        // 0x08: jnz -10 (0x00)
        // 0x0a: jmp +6 (0x12 end)
        // 0x0d: add rax, rbx
        // 0x10: ret
        let code: &[u8] = &[
            0xe8, 0x07, 0x00, 0x00, 0x00, // 0x00: call 0x0c
            0x48, 0xff, 0xc9, // 0x05: dec rcx
            0x75, 0xf6, // 0x08: jnz 0x00
            0xeb, 0x05, // 0x0a: jmp 0x11 (stop)
            0x48, 0x01, 0xd8, // 0x0c: add rax, rbx
            0xc3, // 0x0f: ret
            0x90, // 0x10: nop
        ];
        let code_base = 0x10_0000u64;
        let stack_base = 0x20_0000u64;
        let stop_rip = code_base + code.len() as u64;
        let setup = || {
            let mut mem = Memory::default();
            mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
            mem.write(code_base, code).unwrap();
            mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
            mem.map(stack_base, PAGE * 2, READ | WRITE).unwrap();
            let mut cpu = Cpu64::new(code_base, stack_base + PAGE + 0x800);
            cpu.regs[0] = 5;
            cpu.regs[1] = 25;
            cpu.regs[3] = 7;
            cpu.rflags = 0x202;
            (cpu, mem)
        };
        let (mut cpu_i, mut mem_i) = setup();
        while cpu_i.rip != stop_rip {
            cpu_i.step_fallback(&mut mem_i).unwrap();
        }
        let (mut cpu_j, mut mem_j) = setup();
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        while cpu_j.rip != stop_rip {
            match jit.try_execute(&mut cpu_j, &mut mem_j, 500, |pc| pc == stop_rip) {
                Some(true) | None => cpu_j.step_fallback(&mut mem_j).unwrap(),
                Some(false) => {}
            }
        }
        assert_eq!(cpu_j.regs, cpu_i.regs);
        assert_eq!(cpu_j.rflags & ARITH_RFLAGS, cpu_i.rflags & ARITH_RFLAGS);
        assert_eq!(cpu_j.retired, cpu_i.retired);
        assert!(
            jit.stats().patched_links >= 2,
            "expected direct patched links >= 2, got {}",
            jit.stats().patched_links
        );
    }

    #[test]
    fn jit_matches_interp_8_16_bit_shifts_and_flags() {
        let code: &[u8] = &[
            0xc0, 0xe0, 0x01, // shl al, 1
            0xc0, 0xe8, 0x02, // shr al, 2
            0xc0, 0xfb, 0x03, // sar bl, 3
            0x66, 0xc1, 0xe2, 0x01, // shl dx, 1
            0x66, 0xc1, 0xfe, 0x04, // sar si, 4
            0x66, 0xd3, 0xef, // shr di, cl
            0x48, 0x01, 0xd8, // add rax, rbx
            0x48, 0x29, 0xd1, // sub rcx, rdx
            0x48, 0x39, 0xf7, // cmp rdi, rsi
            0x48, 0xff, 0xc0, // inc rax
            0x48, 0xff, 0xc9, // dec rcx
        ];
        let mut regs = [0u64; 16];
        regs[0] = 0x1122_3344_5566_77c5;
        regs[1] = 2; // CL
        regs[2] = 0x9ab0;
        regs[3] = 0x80; // BL
        regs[6] = 0xf080;
        regs[7] = 0x8123;
        run_diff(code, regs, [[0; 16]; 16], 0x202);
    }

    #[test]
    fn jit_matches_interp_avx128_fma_and_ymm_zeroing() {
        if !JitRuntime::is_supported() {
            return;
        }
        let code: &[u8] = &[
            0xc5, 0xf9, 0xef, 0xc0, // vpxor xmm0, xmm0, xmm0
            0xc5, 0xf3, 0x59, 0xda, // vmulsd xmm3, xmm1, xmm2
            0xc4, 0xe2, 0xf1, 0xa9, 0xe2, // vfmadd213sd xmm4, xmm1, xmm2
            0xc4, 0xe2, 0xf1, 0xb9, 0xea, // vfmadd231sd xmm5, xmm1, xmm2
            0xc4, 0xe2, 0xf1, 0xab, 0xf2, // vfmsub213sd xmm6, xmm1, xmm2
            0xc5, 0xf3, 0x5c, 0xf9, // vsubsd xmm7, xmm1, xmm1
            0xc5, 0xeb, 0x10, 0xc1, // vmovsd xmm0, xmm2, xmm1
            0xc4, 0xe1, 0xf9, 0x6e, 0xc8, // vmovq xmm1, rax
        ];
        let code_base = 0x10_0000u64;
        let stack_base = 0x20_0000u64;
        let stop_rip = code_base + code.len() as u64;
        let setup = || {
            let mut mem = Memory::default();
            mem.map(code_base, PAGE, READ | WRITE | EXECUTE).unwrap();
            mem.write(code_base, code).unwrap();
            mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
            mem.map(stack_base, PAGE * 2, READ | WRITE).unwrap();
            let mut cpu = Cpu64::new(code_base, stack_base + PAGE + 0x800);
            cpu.regs[0] = 0x0123_4567_89ab_cdef;
            for r in 0..16 {
                cpu.ymm_hi[r] = [0xaa; 16];
            }
            cpu.xmm[1][0..8].copy_from_slice(&3.5f64.to_le_bytes());
            cpu.xmm[1][8..16].copy_from_slice(&0x1122334455667788u64.to_le_bytes());
            cpu.xmm[2][0..8].copy_from_slice(&2.25f64.to_le_bytes());
            cpu.xmm[2][8..16].copy_from_slice(&0x99aabbccddeeff00u64.to_le_bytes());
            cpu.xmm[4][0..8].copy_from_slice(&1.5f64.to_le_bytes());
            cpu.xmm[5][0..8].copy_from_slice(&4.0f64.to_le_bytes());
            cpu.xmm[6][0..8].copy_from_slice(&1.5f64.to_le_bytes());
            (cpu, mem)
        };
        let (mut cpu_i, mut mem_i) = setup();
        while cpu_i.rip != stop_rip {
            cpu_i.step_fallback(&mut mem_i).unwrap();
        }
        let (mut cpu_j, mut mem_j) = setup();
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        while cpu_j.rip != stop_rip {
            match jit.try_execute(&mut cpu_j, &mut mem_j, 500, |pc| pc == stop_rip) {
                Some(true) | None => cpu_j.step_fallback(&mut mem_j).unwrap(),
                Some(false) => {}
            }
        }
        assert_eq!(cpu_j.xmm, cpu_i.xmm, "XMM mismatch");
        assert_eq!(cpu_j.ymm_hi, cpu_i.ymm_hi, "YMM_HI zeroing mismatch");
        assert_eq!(cpu_j.ymm_hi[2], [0xaa; 16], "untouched ymm_hi[2] must be preserved");
        assert_eq!(cpu_j.ymm_hi[0], [0; 16], "written ymm_hi[0] must be zeroed");
        assert_eq!(cpu_j.ymm_hi[4], [0; 16], "written ymm_hi[4] must be zeroed");
    }
}
