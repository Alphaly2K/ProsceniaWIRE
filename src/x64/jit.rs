//! Optional native AArch64 dynamic recompiler (Dynarec JIT) for ProsceniaWIRE.
//!
//! Disabled on iOS and non-AArch64 hosts (strict zero-JIT compliance). On macOS,
//! Linux, and Android AArch64 hosts it compiles hot guest basic blocks into W^X
//! executable memory with inline 2048-entry software TLB lookups, dead-flag
//! elimination, block chaining, self-modifying-code invalidation, and exact
//! interpreter fallback for unsupported instructions or `PAGE_GUARD` faults.

use std::collections::HashMap;
use std::ffi::c_void;

use super::cpu::Cpu64;
use super::memory::Memory;

const EXIT_CHAIN: u32 = 0;
const EXIT_BUDGET: u32 = 1;
const EXIT_FALLBACK: u32 = 2;
const EXIT_FAULT: u32 = 3;

const TLB_ENTRIES: usize = 2048;
const TLB_MASK: usize = TLB_ENTRIES - 1;
const ENTRY_CACHE_SIZE: usize = 16384;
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
struct JitState {
    gprs: [u64; 16],
    xmms: [V128Bits; 16],
    rip: u64,
    gs_base: u64,
    flags: u8,
    _pad0: [u8; 7],
    exit_target: u64,
    fault_rip: u64,
    retired: u64,
    budget: u64,
    mem_ctx: *mut c_void,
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

type JitBlockFn = extern "C" fn(*mut JitState, *const JitMemOps) -> u32;

const _: () = assert!(std::mem::offset_of!(JitState, gprs) == 0);
const _: () = assert!(std::mem::offset_of!(JitState, xmms) == 128);
const _: () = assert!(std::mem::offset_of!(JitState, rip) == 384);
const _: () = assert!(std::mem::offset_of!(JitState, gs_base) == 392);
const _: () = assert!(std::mem::offset_of!(JitState, flags) == 400);
const _: () = assert!(std::mem::offset_of!(JitState, exit_target) == 408);
const _: () = assert!(std::mem::offset_of!(JitState, fault_rip) == 416);
const _: () = assert!(std::mem::offset_of!(JitState, retired) == 424);
const _: () = assert!(std::mem::offset_of!(JitState, budget) == 432);
const _: () = assert!(std::mem::offset_of!(JitState, mem_ctx) == 440);
const _: () = assert!(std::mem::offset_of!(JitMemOps, rd_tlb) == 32);
const _: () = assert!(std::mem::offset_of!(JitMemOps, wr_tlb) == 40);

#[inline]
fn tlb_index(page: u64) -> usize {
    (((page >> 12) ^ (page >> 23)) as usize) & TLB_MASK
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
    1
}

#[derive(Clone, Copy, Debug, Default)]
pub struct JitStats {
    pub blocks_compiled: u64,
    pub blocks_invalidated: u64,
    pub calls: u64,
    pub chained_calls: u64,
    pub retired: u64,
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
            Self { slabs: Vec::new() }
        }

        fn alloc_slab(&mut self, min_bytes: usize) -> Result<(), String> {
            let len = min_bytes.max(SLAB_SIZE).next_multiple_of(4096);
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
    }
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
struct BlockEntry {
    rip: u64,
    func: JitBlockFn,
    end_rip: u64,
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
pub struct JitRuntime {
    codebuf: codebuf::CodeBuffer,
    blocks: HashMap<u64, BlockEntry>,
    cold_hits: HashMap<u64, u16>,
    failed: HashMap<u64, ()>,
    cache: Box<[Option<(u64, JitBlockFn)>; ENTRY_CACHE_SIZE]>,
    rd_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    wr_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    tlb_epoch: u64,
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
            .unwrap_or(4);
        Self {
            codebuf: codebuf::CodeBuffer::new(),
            blocks: HashMap::with_capacity(4096),
            cold_hits: HashMap::with_capacity(4096),
            failed: HashMap::new(),
            cache: vec![None; ENTRY_CACHE_SIZE]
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

    fn sync_epoch(&mut self, mem: &Memory) {
        let epoch = mem.aot_epoch();
        if epoch == self.tlb_epoch {
            return;
        }
        let delta = epoch.wrapping_sub(self.tlb_epoch);
        let mut full = delta > 16;
        if !full {
            for step in 0..delta {
                let (s, e) = mem.aot_inv_range(self.tlb_epoch.wrapping_add(step));
                if (s == 0 && e == u64::MAX) || e <= s {
                    full = true;
                    break;
                }
                let p0 = s & PAGE_MASK;
                let p1 = e.saturating_add(4095) & PAGE_MASK;
                if (p1 - p0) / 4096 > 64 {
                    full = true;
                    break;
                }
                let mut p = p0;
                while p < p1 {
                    let idx = tlb_index(p);
                    if self.rd_tlb[idx].page == p {
                        self.rd_tlb[idx] = TlbSlot::default();
                    }
                    if self.wr_tlb[idx].page == p {
                        self.wr_tlb[idx] = TlbSlot::default();
                    }
                    p = p.wrapping_add(4096);
                }
                let prev = self.blocks.len();
                self.blocks.retain(|_, b| b.end_rip <= s || b.rip >= e);
                if self.blocks.len() != prev {
                    self.stats.blocks_invalidated += (prev - self.blocks.len()) as u64;
                    self.cache.fill(None);
                }
                self.failed.retain(|&r, _| r < s || r >= e);
                self.cold_hits.retain(|&r, _| r < s || r >= e);
            }
        }
        if full {
            self.rd_tlb.fill(TlbSlot::default());
            self.wr_tlb.fill(TlbSlot::default());
            self.stats.blocks_invalidated += self.blocks.len() as u64;
            self.blocks.clear();
            self.cache.fill(None);
            self.failed.clear();
            self.cold_hits.clear();
        }
        self.tlb_epoch = epoch;
    }

    #[inline(always)]
    fn lookup_cached(&mut self, rip: u64) -> Option<JitBlockFn> {
        let slot = (rip as usize) & ENTRY_CACHE_MASK;
        if let Some((cached_rip, f)) = self.cache[slot] {
            if cached_rip == rip {
                return Some(f);
            }
        }
        let entry = self.blocks.get(&rip)?;
        self.cache[slot] = Some((rip, entry.func));
        Some(entry.func)
    }

    fn get_or_compile(
        &mut self,
        rip: u64,
        mem: &mut Memory,
        is_boundary: &impl Fn(u64) -> bool,
    ) -> Option<JitBlockFn> {
        if let Some(f) = self.lookup_cached(rip) {
            return Some(f);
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
        let mut buf = vec![0u8; max_len];
        if mem.aot_read_checked(rip, &mut buf).is_none() {
            return None;
        }
        let meta = match aarch64::compile_block(rip, &buf, is_boundary) {
            Some(m) => m,
            None => {
                self.failed.insert(rip, ());
                self.stats.compile_failures += 1;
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
        let func: JitBlockFn = unsafe { std::mem::transmute(code_ptr) };
        self.blocks.insert(
            rip,
            BlockEntry {
                rip,
                func,
                end_rip: meta.end_rip,
            },
        );
        self.cache[(rip as usize) & ENTRY_CACHE_MASK] = Some((rip, func));
        self.stats.blocks_compiled += 1;
        Some(func)
    }

    /// Returns:
    /// - `None` when `cpu.rip` is not compiled/hot yet (caller runs interpreter).
    /// - `Some(false)` when JIT executed >= 1 instruction cleanly.
    /// - `Some(true)` when JIT hit a memory fault / `PAGE_GUARD` at exact `cpu.rip`
    ///   (caller must invoke `cpu.step_fallback(mem)`).
    pub fn try_execute(
        &mut self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
        is_boundary: impl Fn(u64) -> bool,
    ) -> Option<bool> {
        let rip = cpu.rip;
        if is_boundary(rip) {
            return None;
        }
        self.sync_epoch(mem);
        let first_fn = self.get_or_compile(rip, mem, &is_boundary)?;

        let mut xmms = [V128Bits::default(); 16];
        for (dst, src) in xmms.iter_mut().zip(cpu.xmm.iter()) {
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
            misses: 0,
        };
        let mut state = JitState {
            gprs: cpu.regs,
            xmms,
            rip,
            gs_base: cpu.gs_base,
            flags: rflags_to_flags(cpu.rflags),
            _pad0: [0; 7],
            exit_target: 0,
            fault_rip: 0,
            retired: 0,
            budget: remaining.clamp(1, u64::MAX / 2),
            mem_ctx: (&mut ctx as *mut MemCtx<'_>).cast(),
        };
        let ops = JitMemOps {
            read: read_cb,
            write: write_cb,
            read128: read128_cb,
            write128: write128_cb,
            rd_tlb: rd_tlb_ptr,
            wr_tlb: wr_tlb_ptr,
        };

        let mut cur_fn = first_fn;
        let mut needs_fallback = false;
        let final_rip = loop {
            match cur_fn(&mut state, &ops) {
                EXIT_CHAIN => {
                    let next = state.exit_target;
                    if state.retired >= state.budget || is_boundary(next) {
                        break next;
                    }
                    // Only chain to already-compiled blocks without leaving the fast loop
                    // if the epoch hasn't changed due to self-modifying code.
                    let epoch_now = ctx.mem.aot_epoch();
                    if epoch_now != self.tlb_epoch {
                        break next;
                    }
                    let Some(next_fn) = self.lookup_cached(next) else {
                        break next;
                    };
                    state.rip = next;
                    cur_fn = next_fn;
                    self.stats.chained_calls += 1;
                }
                EXIT_BUDGET => break state.rip,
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
        for (dst, src) in cpu.xmm.iter_mut().zip(state.xmms.iter()) {
            dst[..8].copy_from_slice(&src.lo.to_le_bytes());
            dst[8..16].copy_from_slice(&src.hi.to_le_bytes());
        }
        cpu.gs_base = state.gs_base;
        cpu.rflags = (cpu.rflags & !ARITH_RFLAGS) | flags_to_rflags(state.flags);
        cpu.retired += state.retired;
        cpu.work += state.retired;
        cpu.rip = final_rip;

        self.stats.calls += 1;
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

    fn run_diff(code: &[u8], init_regs: [u64; 16], init_xmm: [[u8; 16]; 16], init_rflags: u64) {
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
        while cpu_i.rip != stop_rip && steps < 200 {
            cpu_i.step_fallback(&mut mem_i).unwrap();
            steps += 1;
        }
        assert_eq!(cpu_i.rip, stop_rip, "interpreter did not reach stop_rip");

        let (mut cpu_j, mut mem_j) = setup(init_regs, init_xmm, init_rflags);
        let mut jit = JitRuntime::new();
        jit.set_hot_threshold(0);
        let mut jsteps = 0;
        while cpu_j.rip != stop_rip && jsteps < 200 {
            match jit.try_execute(&mut cpu_j, &mut mem_j, 500, |pc| pc == stop_rip) {
                Some(true) => cpu_j.step_fallback(&mut mem_j).unwrap(),
                Some(false) => {}
                None => cpu_j.step_fallback(&mut mem_j).unwrap(),
            }
            jsteps += 1;
        }
        assert_eq!(cpu_j.rip, stop_rip, "JIT did not reach stop_rip");
        assert_eq!(cpu_j.regs, cpu_i.regs, "GPR mismatch");
        assert_eq!(cpu_j.xmm, cpu_i.xmm, "XMM mismatch");
        assert_eq!(
            cpu_j.rflags & ARITH_RFLAGS,
            cpu_i.rflags & ARITH_RFLAGS,
            "RFLAGS mismatch: jit={:#x} interp={:#x}",
            cpu_j.rflags & ARITH_RFLAGS,
            cpu_i.rflags & ARITH_RFLAGS
        );
        assert!(jit.stats().blocks_compiled >= 1);
    }

    #[test]
    fn jit_matches_interp_alu_flags_shifts_imul() {
        // mov eax, 0x7fffffff; add eax, 1; inc rax; dec rax; sub rbx, rcx;
        // shl rdx, 3; sar rsi, 2; imul rdi, rbx, 7; bswap r8d; cqo; cmovne r9, r10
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
    }

    #[test]
    fn jit_matches_interp_call_ret_and_stack() {
        // call +5 (to helper), add rax, 10, jmp end
        // helper: push rbx; mov rbx, 32; add rax, rbx; pop rbx; ret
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

        // Self-modifying code invalidation test:
        mem.protect(code_base, PAGE, READ | WRITE).unwrap();
        // Rewrite to mov eax, 42
        mem.write(code_base, &[0xb8, 42, 0, 0, 0]).unwrap();
        mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
        cpu.rip = code_base;
        cpu.regs[0] = 0;
        let res2 = jit.try_execute(&mut cpu, &mut mem, 10, |pc| pc == code_base + 5);
        assert_eq!(res2, Some(false));
        assert_eq!(cpu.regs[0], 42);
        assert!(jit.stats().blocks_invalidated >= 1);
    }
}
