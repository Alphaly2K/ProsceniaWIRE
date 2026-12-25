//! Optional `dlopen` hybrid execution loader for precompiled `wire-ir` AOT `.dylib` modules.
//!
//! Disabled by default; enabled explicitly via `--aot-dylib PATH`. Keeps zero
//! Cargo dependency on `crates/wire-ir` and falls back seamlessly to the
//! interpreter on indirect/external exits, faults, guard pages, or traps.

use std::ffi::{c_void, CStr, CString};
use std::path::Path;

use super::cpu::Cpu64;
use super::memory::Memory;

const EXIT_RETURN: u32 = 0;
const EXIT_CALL: u32 = 1;
const EXIT_JUMP_IND: u32 = 2;
const EXIT_TRAP: u32 = 3;
const EXIT_FAULT: u32 = 4;
const EXIT_BUDGET: u32 = 5;

const TLB_ENTRIES: usize = 2048;
const TLB_MASK: usize = TLB_ENTRIES - 1;
const ENTRY_CACHE_SIZE: usize = 8192;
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
#[derive(Clone, Copy)]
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
struct AotState {
    gprs: [u64; 16],
    xmms: [V128Bits; 16],
    rip: u64,
    gs_base: u64,
    flags: u8,
    _pad0: [u8; 7],
    exit_target: u64,
    exit_return_rip: u64,
    fault_addr: u64,
    fault_rip: u64,
    fault_retired: u64,
    blocks: u64,
    retired: u64,
    budget: u64,
    call_depth: u32,
    max_call_depth: u32,
    mem_ctx: *mut c_void,
}

#[repr(C)]
struct AotMemOps {
    flat_base: *mut u8,
    flat_origin: u64,
    flat_size: u64,
    read: extern "C" fn(*mut c_void, u64, u32, *mut u64) -> i32,
    write: extern "C" fn(*mut c_void, u64, u32, u64) -> i32,
    read128: extern "C" fn(*mut c_void, u64, *mut V128Bits) -> i32,
    write128: extern "C" fn(*mut c_void, u64, V128Bits) -> i32,
    rd_tlb: *mut TlbSlot,
    wr_tlb: *mut TlbSlot,
}

type AotEntryFn = extern "C" fn(*mut AotState, *const AotMemOps) -> u32;

#[repr(C)]
struct AotEntry {
    guest_rip: u64,
    func: Option<AotEntryFn>,
}

type LookupFn = extern "C" fn(u64) -> *const AotEntry;

struct MemCtx<'a> {
    mem: &'a mut Memory,
    rd_tlb: *mut TlbSlot,
    wr_tlb: *mut TlbSlot,
    misses: u64,
}

#[inline]
fn tlb_index(page: u64) -> usize {
    (((page >> 12) ^ (page >> 23)) as usize) & TLB_MASK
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

#[inline]
fn rflags_to_flags(rflags: u64) -> u8 {
    let mut f = 0u8;
    if rflags & (1 << 0) != 0 {
        f |= 1 << 0; // CF
    }
    if rflags & (1 << 2) != 0 {
        f |= 1 << 1; // PF
    }
    if rflags & (1 << 4) != 0 {
        f |= 1 << 2; // AF
    }
    if rflags & (1 << 6) != 0 {
        f |= 1 << 3; // ZF
    }
    if rflags & (1 << 7) != 0 {
        f |= 1 << 4; // SF
    }
    if rflags & (1 << 11) != 0 {
        f |= 1 << 5; // OF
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

/// Execution telemetry collected while an AOT `.dylib` is active.
#[derive(Clone, Copy, Debug, Default)]
pub struct AotStats {
    pub entry_count: u32,
    pub calls: u64,
    pub chained_calls: u64,
    pub retired: u64,
    pub exits_return: u64,
    pub exits_call: u64,
    pub exits_jump_ind: u64,
    pub exits_trap: u64,
    pub exits_fault: u64,
    pub exits_budget: u64,
    pub tlb_misses: u64,
    pub tlb_invalidations: u64,
    pub top_traps: [(u64, u64); 8],
    pub top_misses: [(u64, u64); 16],
}

fn record_top_n<const N: usize>(table: &mut [(u64, u64); N], rip: u64) {
    if let Some(slot) = table.iter_mut().find(|(r, _)| *r == rip) {
        slot.1 += 1;
        return;
    }
    if let Some(empty) = table.iter_mut().find(|(_, c)| *c == 0) {
        *empty = (rip, 1);
        return;
    }
    if let Some(min_slot) = table.iter_mut().min_by_key(|(_, c)| *c) {
        if min_slot.1 <= 1 {
            *min_slot = (rip, 1);
        } else {
            min_slot.1 -= 1;
        }
    }
}

fn miss_profile_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("WIRE_AOT_MISS_PROFILE").is_some())
}

/// Loaded native ARM64 AOT module with a fast page filter and per-call TLBs.
pub struct AotRuntime {
    handle: *mut c_void,
    lookup: LookupFn,
    min_rip: u64,
    max_rip: u64,
    page_bloom: [u64; 64],
    entry_cache: Box<[(u64, Option<AotEntryFn>); ENTRY_CACHE_SIZE]>,
    rd_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    wr_tlb: Box<[TlbSlot; TLB_ENTRIES]>,
    tlb_epoch: u64,
    last_exec_page: u64,
    pub stats: AotStats,
}

// Safety: loaded code and exported table are immutable after dlopen; TLB/stats
// are exclusively owned by Process64.
unsafe impl Send for AotRuntime {}

impl Drop for AotRuntime {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl AotRuntime {
    pub fn load(path: &Path) -> Result<Self, String> {
        let c_path = CString::new(path.to_str().ok_or("non-UTF8 AOT dylib path")?)
            .map_err(|e| e.to_string())?;
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err = unsafe {
                let p = libc::dlerror();
                if p.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen {}: {err}", path.display()));
        }
        unsafe {
            let lookup_sym = libc::dlsym(handle, c"wire_aot_lookup".as_ptr());
            let count_sym = libc::dlsym(handle, c"wire_aot_entry_count".as_ptr());
            let entries_sym = libc::dlsym(handle, c"wire_aot_entries".as_ptr());
            if lookup_sym.is_null() || count_sym.is_null() || entries_sym.is_null() {
                libc::dlclose(handle);
                return Err(
                    "missing wire_aot_lookup / wire_aot_entry_count / wire_aot_entries symbol"
                        .into(),
                );
            }
            let lookup: LookupFn = std::mem::transmute(lookup_sym);
            let entry_count = *(count_sym as *const u32);
            let entries =
                std::slice::from_raw_parts(entries_sym as *const AotEntry, entry_count as usize);
            let mut min_rip = u64::MAX;
            let mut max_rip = 0u64;
            let mut page_bloom = [0u64; 64];
            for e in entries {
                min_rip = min_rip.min(e.guest_rip);
                max_rip = max_rip.max(e.guest_rip);
                let p = e.guest_rip >> 12;
                let word = ((p >> 6) as usize) & 63;
                page_bloom[word] |= 1u64 << (p & 63);
            }
            Ok(Self {
                handle,
                lookup,
                min_rip,
                max_rip,
                page_bloom,
                entry_cache: Box::new([(u64::MAX, None); ENTRY_CACHE_SIZE]),
                rd_tlb: Box::new([TlbSlot::default(); TLB_ENTRIES]),
                wr_tlb: Box::new([TlbSlot::default(); TLB_ENTRIES]),
                tlb_epoch: u64::MAX,
                last_exec_page: u64::MAX,
                stats: AotStats {
                    entry_count,
                    ..AotStats::default()
                },
            })
        }
    }

    #[inline(always)]
    pub fn may_contain(&self, rip: u64) -> bool {
        if rip < self.min_rip || rip > self.max_rip {
            return false;
        }
        let p = rip >> 12;
        let word = ((p >> 6) as usize) & 63;
        (self.page_bloom[word] & (1u64 << (p & 63))) != 0
    }

    #[inline(always)]
    fn lookup_cached(&mut self, rip: u64) -> Option<AotEntryFn> {
        let idx = (((rip >> 2) ^ (rip >> 12)) as usize) & ENTRY_CACHE_MASK;
        let cached = self.entry_cache[idx];
        if cached.0 == rip {
            return cached.1;
        }
        let entry = (self.lookup)(rip);
        let func = if entry.is_null() {
            None
        } else {
            unsafe { (*entry).func }
        };
        self.entry_cache[idx] = (rip, func);
        func
    }

    fn sync_tlb_epoch(&mut self, mem: &Memory) {
        let epoch = mem.aot_epoch();
        if self.tlb_epoch == epoch {
            return;
        }
        self.stats.tlb_invalidations += 1;
        let delta = epoch.wrapping_sub(self.tlb_epoch);
        let mut full = self.tlb_epoch == u64::MAX || delta == 0 || delta > 16;
        if !full {
            let mut total_pages = 0u64;
            for step in 0..delta {
                let (s, e) = mem.aot_inv_range(self.tlb_epoch.wrapping_add(step));
                if s == 0 && e == u64::MAX || e <= s {
                    full = true;
                    break;
                }
                let p0 = s & PAGE_MASK;
                let p1 = e.saturating_add(4095) & PAGE_MASK;
                let count = (p1 - p0) / 4096;
                total_pages = total_pages.saturating_add(count);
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
                        if self.last_exec_page == p {
                            self.last_exec_page = u64::MAX;
                        }
                        p = p.wrapping_add(4096);
                    }
                }
            }
        }
        if full {
            self.rd_tlb.fill(TlbSlot::default());
            self.wr_tlb.fill(TlbSlot::default());
            self.last_exec_page = u64::MAX;
        }
        self.tlb_epoch = epoch;
    }

    /// Attempts to execute natively starting at `cpu.rip`.
    /// Returns:
    /// - `None` when `cpu.rip` is not an eligible AOT entry.
    /// - `Some(false)` when AOT exited cleanly (`RETURN`/`CALL`/`JUMP_IND`/`BUDGET`).
    /// - `Some(true)` when AOT exited via `FAULT` or `TRAP` at exact `cpu.rip`
    ///   and the caller must run `cpu.step_fallback(mem)` to handle it.
    pub fn try_execute(
        &mut self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
    ) -> Option<bool> {
        let rip = cpu.rip;
        if !self.may_contain(rip) {
            return None;
        }
        let func = self.lookup_cached(rip)?;

        // Invalidate TLBs and the cached RX page proof whenever Memory's
        // mapping, protection, or executable-page generation changes.
        self.sync_tlb_epoch(mem);
        let page = rip & PAGE_MASK;
        if self.last_exec_page != page {
            if !mem.aot_entry_executable(rip) {
                return None;
            }
            self.last_exec_page = page;
        }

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
        let mut state = AotState {
            gprs: cpu.regs,
            xmms,
            rip,
            gs_base: cpu.gs_base,
            flags: rflags_to_flags(cpu.rflags),
            _pad0: [0; 7],
            exit_target: 0,
            exit_return_rip: 0,
            fault_addr: 0,
            fault_rip: 0,
            fault_retired: 0,
            blocks: 0,
            retired: 0,
            budget: remaining.clamp(1, u64::MAX / 2),
            call_depth: 0,
            max_call_depth: 256,
            mem_ctx: (&mut ctx as *mut MemCtx<'_>).cast(),
        };
        let ops = AotMemOps {
            flat_base: std::ptr::null_mut(),
            flat_origin: 0,
            flat_size: 0,
            read: read_cb,
            write: write_cb,
            read128: read128_cb,
            write128: write128_cb,
            rd_tlb: rd_tlb_ptr,
            wr_tlb: wr_tlb_ptr,
        };

        let mut cur_func = func;
        let mut needs_fallback = false;
        let profile_misses = miss_profile_enabled();
        let last_exit_target = loop {
            let next_target = match cur_func(&mut state, &ops) {
                EXIT_RETURN => {
                    self.stats.exits_return += 1;
                    state.exit_target
                }
                EXIT_CALL => {
                    self.stats.exits_call += 1;
                    state.exit_target
                }
                EXIT_JUMP_IND => {
                    self.stats.exits_jump_ind += 1;
                    state.exit_target
                }
                EXIT_BUDGET => {
                    self.stats.exits_budget += 1;
                    break state.rip;
                }
                EXIT_TRAP => {
                    self.stats.exits_trap += 1;
                    record_top_n(&mut self.stats.top_traps, state.fault_rip);
                    needs_fallback = true;
                    break state.fault_rip;
                }
                EXIT_FAULT => {
                    self.stats.exits_fault += 1;
                    needs_fallback = true;
                    break state.fault_rip;
                }
                _ => {
                    self.stats.exits_budget += 1;
                    break state.rip;
                }
            };

            if state.retired >= state.budget || !self.may_contain(next_target) {
                if profile_misses && state.retired < state.budget {
                    record_top_n(&mut self.stats.top_misses, next_target);
                }
                break next_target;
            }
            let Some(next_fn) = self.lookup_cached(next_target) else {
                if profile_misses {
                    record_top_n(&mut self.stats.top_misses, next_target);
                }
                break next_target;
            };
            let next_page = next_target & PAGE_MASK;
            if self.last_exec_page != next_page {
                if !ctx.mem.aot_entry_executable(next_target) {
                    break next_target;
                }
                self.last_exec_page = next_page;
            }
            // Chain directly inside AotState without marshaling GPR/XMM/RFLAGS
            // through Cpu64 or Process64's outer loop.
            state.rip = next_target;
            state.blocks = 0;
            cur_func = next_fn;
            self.stats.chained_calls += 1;
        };
        let tlb_misses = ctx.misses;
        // If a self-modifying write inside AOT bumped aot_mapping_epoch, sync now.
        let end_mem: *const Memory = ctx.mem;
        unsafe {
            self.sync_tlb_epoch(&*end_mem);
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
        cpu.rip = last_exit_target;

        self.stats.calls += 1;
        self.stats.retired += state.retired;
        self.stats.tlb_misses += tlb_misses;

        Some(needs_fallback)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, PAGE, READ, WRITE};

    #[test]
    fn rflags_round_trip_covers_all_six_arith_flags() {
        for bits in 0u8..64 {
            let rf = flags_to_rflags(bits);
            assert_eq!(rf & !ARITH_RFLAGS, 0);
            assert_eq!(rflags_to_flags(rf), bits);
        }
        assert_eq!(rflags_to_flags(0x202), 0);
        assert_eq!(flags_to_rflags(0x3f), ARITH_RFLAGS);
    }

    #[test]
    fn aot_memory_checks_preserve_guard_and_exclude_code_pages_from_wr_tlb() {
        let mut mem = Memory::default();
        let data_addr = 0x10_0000u64;
        let code_addr = 0x20_0000u64;
        mem.map(data_addr, PAGE, READ | WRITE).unwrap();
        mem.map(code_addr, PAGE, READ | EXECUTE).unwrap();
        mem.write(data_addr, &42u64.to_le_bytes()).unwrap();

        assert!(mem.aot_entry_executable(code_addr));
        assert!(!mem.aot_entry_executable(data_addr));

        // Data read/write return a non-null host page pointer for TLB caching.
        let mut buf = [0u8; 8];
        let rptr = mem.aot_read_checked(data_addr, &mut buf).unwrap();
        assert!(!rptr.is_null());
        assert_eq!(u64::from_le_bytes(buf), 42);
        let wptr = mem
            .aot_write_checked(data_addr, &99u64.to_le_bytes())
            .unwrap();
        assert!(!wptr.is_null());
        assert_eq!(mem.read_int(data_addr, 8).unwrap(), 99);

        // Executable page rejects write and refuses entry if made writable.
        assert!(mem.aot_write_checked(code_addr, &[0x90]).is_none());
        mem.protect(code_addr, PAGE, READ | WRITE | EXECUTE)
            .unwrap();
        assert!(!mem.aot_entry_executable(code_addr));
        // Code page write succeeds (generation != 0) but must NOT enter wr_tlb.
        let cptr = mem.aot_write_checked(code_addr, &[0x90]).unwrap();
        assert!(cptr.is_null());

        // PAGE_GUARD returns None without consuming the guard bit.
        mem.virtual_protect(
            data_addr,
            PAGE,
            crate::mem::PAGE_READWRITE | crate::mem::PAGE_GUARD,
        )
        .unwrap();
        assert!(mem.aot_read_checked(data_addr, &mut buf).is_none());
        assert!(mem.aot_write_checked(data_addr, &[1]).is_none());
        // The interpreter's real check still observes the guard fault!
        let err = mem.read_int(data_addr, 8).unwrap_err();
        assert!(
            err.contains("guard-page"),
            "expected guard fault, got {err}"
        );
    }
}
