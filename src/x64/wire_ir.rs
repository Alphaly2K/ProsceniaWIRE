//! Unified `WireIR` execution engine for Win32 x86-64 `Process64`.
//!
//! Bridges `x86-64 -> X64Lifter -> WireIR -> IrInterpreter (iOS No-JIT) /
//! SharedJitCache (non-iOS ARM64 JIT)` while preserving exact `PAGE_GUARD` /
//! SEH fault RIPs and SMC `jit_code_epoch` safety.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Arc;

use super::cpu::Cpu64;
use super::lifter::{
    lift_x64_block_with_scratch, materialize_x64_flags, LiftScratch, X64_LF_A, X64_LF_B,
    X64_LF_OP, X64_LF_RES,
};
use super::memory::{Memory, PAGE, X64_FLAT_GUEST_BASE};
use crate::ir::bcl_hle::{
    bcl_hle_jit_trampoline, dispatch as dispatch_bcl_hle, BclHleEntry, FlatMemView, HleResult,
    SparseReadFn,
};
use crate::ir::interp::{
    exec_chain_on_bus_hle, CachedBlock, ChainStop, IrCpuState, IrMemBus, SharedBlockCache,
};
use crate::ir::jit_arm64::{
    JitCpuFrame, JitHelpers, JitTlbSlot, SharedJitCache, JIT_EXIT_BUDGET, JIT_EXIT_FAULT,
    JIT_EXIT_HLE_FALLBACK, JIT_EXIT_SAFEPOINT, TLB_ENTRIES, TLB_INVALID_TAG,
};
use crate::ir::FxBuildHasher;

const PAGE_MASK: u64 = !(PAGE - 1);
const TLB_MASK: usize = TLB_ENTRIES - 1;
const L1_SIZE: usize = 32768;
const L1_MASK: usize = L1_SIZE - 1;
const L1_INVALID_RIP: u64 = u64::MAX;

#[inline]
fn tlb_index(addr: u64) -> usize {
    ((addr >> 12) as usize) & TLB_MASK
}

#[inline]
fn l1_index(rip: u64) -> usize {
    ((rip ^ (rip >> 13)) as usize) & L1_MASK
}

struct L1Entry {
    rip: u64,
    block: Option<Arc<CachedBlock>>,
}

#[inline]
fn clear_l1(l1: &mut [L1Entry; L1_SIZE]) {
    for entry in l1.iter_mut() {
        entry.rip = L1_INVALID_RIP;
        entry.block = None;
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct X64WireStats {
    pub blocks_lifted: u64,
    pub jit_blocks_compiled: u64,
    pub retired: u64,
    pub faults: u64,
    pub fallbacks: u64,
}

#[derive(Default)]
struct X64WireDetailStats {
    try_exec: u64,
    jit_entries: u64,
    cold_entries: u64,
    l1_misses: u64,
    lift_failed_hits: u64,
    jit_failed_hits: u64,
    lift_failed_rips: HashMap<u64, u64, FxBuildHasher>,
}

impl X64WireDetailStats {
    fn new() -> Self {
        Self {
            lift_failed_rips: HashMap::with_hasher(FxBuildHasher),
            ..Self::default()
        }
    }

    #[inline]
    fn record_lift_failed(&mut self, rip: u64) {
        self.lift_failed_hits += 1;
        *self.lift_failed_rips.entry(rip).or_insert(0) += 1;
    }

    fn dump(&self, stats: &X64WireStats) {
        eprintln!(
            "WIRE_X64_STATS: try_exec={} jit_entries={} cold_entries={} l1_misses={} \
             lift_failed_hits={} jit_failed_hits={} blocks_lifted={} jit_compiled={} \
             retired={} faults={} fallbacks={}",
            self.try_exec,
            self.jit_entries,
            self.cold_entries,
            self.l1_misses,
            self.lift_failed_hits,
            self.jit_failed_hits,
            stats.blocks_lifted,
            stats.jit_blocks_compiled,
            stats.retired,
            stats.faults,
            stats.fallbacks,
        );
        if !self.lift_failed_rips.is_empty() {
            let mut top: Vec<(u64, u64)> =
                self.lift_failed_rips.iter().map(|(&r, &c)| (r, c)).collect();
            top.sort_unstable_by_key(|&(_, c)| std::cmp::Reverse(c));
            eprintln!("WIRE_X64_STATS top lift_failed RIPs:");
            for (rip, count) in top.into_iter().take(10) {
                eprintln!("  {rip:#018x}  {count}");
            }
        }
    }
}

#[repr(C)]
struct X64JitCtx {
    mem: *mut Memory,
    code_epoch: u64,
    smc_hit: bool,
}

/// Fail-closed sparse memory read callback for `.NET BCL` HLE (`Win64X64` heap/stack
/// addresses `>= FLAT_ARENA_SIZE`). Uses `Memory::observe` so `PAGE_GUARD` / `PAGE_NOACCESS`
/// and unmapped pages return `false` without consuming guard bits or mutating guest state.
unsafe extern "C" fn x64_hle_sparse_read(
    ctx: *const c_void,
    addr: u64,
    out: *mut u8,
    len: usize,
) -> bool {
    if ctx.is_null() {
        return false;
    }
    if len == 0 {
        return true;
    }
    if out.is_null() {
        return false;
    }
    let mem = &*(ctx as *const Memory);
    let dst = std::slice::from_raw_parts_mut(out, len);
    mem.observe(addr, dst).is_ok()
}

extern "C" fn x64_mem_read_slow(
    ctx: *mut c_void,
    addr: u64,
    width: u32,
    signed: u32,
    out: *mut u64,
) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let sz = width as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let mut buf = [0u8; 8];
    if unsafe { (*ctx.mem).aot_read_checked(addr, &mut buf[..sz]).is_none() } {
        return 0;
    }
    let val = match sz {
        1 => {
            if signed != 0 {
                (buf[0] as i8 as i64) as u64
            } else {
                buf[0] as u64
            }
        }
        2 => {
            let v = u16::from_le_bytes([buf[0], buf[1]]);
            if signed != 0 {
                (v as i16 as i64) as u64
            } else {
                v as u64
            }
        }
        4 => {
            let v = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
            if signed != 0 {
                (v as i32 as i64) as u64
            } else {
                v as u64
            }
        }
        8 => u64::from_le_bytes(buf),
        _ => unreachable!(),
    };
    unsafe {
        *out = val;
    }
    1
}

extern "C" fn x64_mem_write_slow(ctx: *mut c_void, addr: u64, width: u32, val: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let sz = width as usize;
    if !matches!(sz, 1 | 2 | 4 | 8) {
        return 0;
    }
    let mem = unsafe { &mut *ctx.mem };
    // Never mutate code / guarded / unmapped pages inside a JIT block; return 0
    // so JIT exits cleanly to `step_fallback` and executes the write once.
    if !mem.aot_is_noncode_writable(addr, sz) {
        return 0;
    }
    let buf = val.to_le_bytes();
    if mem.aot_write_checked(addr, &buf[..sz]).is_none() {
        return 0;
    }
    if mem.jit_code_epoch() != ctx.code_epoch {
        ctx.smc_hit = true;
    }
    1
}

extern "C" fn x64_mem_read_u128_slow(ctx: *mut c_void, addr: u64, out: *mut u128) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let mut buf = [0u8; 16];
    if unsafe { (*ctx.mem).aot_read_checked(addr, &mut buf).is_none() } {
        return 0;
    }
    unsafe {
        *out = u128::from_le_bytes(buf);
    }
    1
}

extern "C" fn x64_mem_write_u128_slow(
    ctx: *mut c_void,
    addr: u64,
    val_lo: u64,
    val_hi: u64,
) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let mem = unsafe { &mut *ctx.mem };
    if !mem.aot_is_noncode_writable(addr, 16) {
        return 0;
    }
    let val = (val_lo as u128) | ((val_hi as u128) << 64);
    let buf = val.to_le_bytes();
    if mem.aot_write_checked(addr, &buf).is_none() {
        return 0;
    }
    if mem.jit_code_epoch() != ctx.code_epoch {
        ctx.smc_hit = true;
    }
    1
}

extern "C" fn x64_tlb_fill_rd(ctx: *mut c_void, tlb_state: *mut c_void, addr: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let page_base = addr & PAGE_MASK;
    let ptr = unsafe { (*ctx.mem).wire_tlb_page_ptr(page_base, false) };
    if ptr.is_null() {
        return 0;
    }
    let slots = tlb_state as *mut JitTlbSlot;
    let slot = unsafe { &mut *slots.add(tlb_index(addr)) };
    let keep_wr = slot.tag_wr == page_base && slot.page_ptr == ptr;
    *slot = JitTlbSlot {
        tag_rd: page_base,
        tag_wr: if keep_wr {
            page_base
        } else {
            TLB_INVALID_TAG
        },
        page_ptr: ptr,
        _pad: 0,
    };
    1
}

extern "C" fn x64_tlb_fill_wr(ctx: *mut c_void, tlb_state: *mut c_void, addr: u64) -> i32 {
    let ctx = unsafe { &mut *(ctx as *mut X64JitCtx) };
    let page_base = addr & PAGE_MASK;
    let ptr = unsafe { (*ctx.mem).wire_tlb_page_ptr(page_base, true) };
    if ptr.is_null() {
        return 0;
    }
    let slots = tlb_state as *mut JitTlbSlot;
    let slot = unsafe { &mut *slots.add(tlb_index(addr)) };
    let keep_rd = slot.tag_rd == page_base && slot.page_ptr == ptr;
    *slot = JitTlbSlot {
        tag_rd: if keep_rd {
            page_base
        } else {
            TLB_INVALID_TAG
        },
        tag_wr: page_base,
        page_ptr: ptr,
        _pad: 0,
    };
    1
}

static X64_JIT_HELPERS: JitHelpers = JitHelpers {
    mem_read_slow: x64_mem_read_slow,
    mem_write_slow: x64_mem_write_slow,
    mem_read_u128_slow: x64_mem_read_u128_slow,
    mem_write_u128_slow: x64_mem_write_u128_slow,
    tlb_fill_rd: x64_tlb_fill_rd,
    tlb_fill_wr: x64_tlb_fill_wr,
};

struct X64MemBus<'a> {
    mem: &'a mut Memory,
    tlb: &'a mut [JitTlbSlot; TLB_ENTRIES],
    code_epoch: u64,
    smc_hit: bool,
}

impl<'a> X64MemBus<'a> {
    #[inline]
    fn new(mem: &'a mut Memory, tlb: &'a mut [JitTlbSlot; TLB_ENTRIES], code_epoch: u64) -> Self {
        Self {
            mem,
            tlb,
            code_epoch,
            smc_hit: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn read_slow<const N: usize>(&mut self, addr: u64, same_page: bool) -> Result<[u8; N], String> {
        if same_page {
            let page_base = addr & PAGE_MASK;
            let offset = (addr & 0xFFF) as usize;
            let ptr = self.mem.wire_tlb_page_ptr(page_base, false);
            if !ptr.is_null() {
                let slot = &mut self.tlb[tlb_index(page_base)];
                let keep_wr = slot.tag_wr == page_base && slot.page_ptr == ptr;
                *slot = JitTlbSlot {
                    tag_rd: page_base,
                    tag_wr: if keep_wr {
                        page_base
                    } else {
                        TLB_INVALID_TAG
                    },
                    page_ptr: ptr,
                    _pad: 0,
                };
                return Ok(unsafe { std::ptr::read_unaligned(ptr.add(offset) as *const [u8; N]) });
            }
        }
        let mut buf = [0u8; N];
        if self.mem.aot_read_checked(addr, &mut buf).is_some() {
            Ok(buf)
        } else {
            Err(format!("AMD64 checked read fault at {addr:#x}"))
        }
    }

    #[inline]
    fn read_checked<const N: usize>(&mut self, addr: u64) -> Result<[u8; N], String> {
        let offset = (addr & 0xFFF) as usize;
        let same_page = offset <= (4096 - N);
        if same_page {
            let page_base = addr & PAGE_MASK;
            let slot = &self.tlb[tlb_index(page_base)];
            if slot.tag_rd == page_base && !slot.page_ptr.is_null() {
                return Ok(unsafe {
                    std::ptr::read_unaligned(slot.page_ptr.add(offset) as *const [u8; N])
                });
            }
        }
        self.read_slow::<N>(addr, same_page)
    }

    #[cold]
    #[inline(never)]
    fn write_slow<const N: usize>(
        &mut self,
        addr: u64,
        bytes: [u8; N],
        same_page: bool,
    ) -> Result<(), String> {
        if same_page {
            let page_base = addr & PAGE_MASK;
            let offset = (addr & 0xFFF) as usize;
            let ptr = self.mem.wire_tlb_page_ptr(page_base, true);
            if !ptr.is_null() {
                let slot = &mut self.tlb[tlb_index(page_base)];
                let keep_rd = slot.tag_rd == page_base && slot.page_ptr == ptr;
                *slot = JitTlbSlot {
                    tag_rd: if keep_rd {
                        page_base
                    } else {
                        TLB_INVALID_TAG
                    },
                    tag_wr: page_base,
                    page_ptr: ptr,
                    _pad: 0,
                };
                unsafe {
                    std::ptr::write_unaligned(ptr.add(offset) as *mut [u8; N], bytes);
                }
                return Ok(());
            }
        }
        if !self.mem.aot_is_noncode_writable(addr, N) {
            return Err(format!("AMD64 checked write fault/SMC at {addr:#x}"));
        }
        if self.mem.aot_write_checked(addr, &bytes).is_some() {
            if self.mem.jit_code_epoch() != self.code_epoch {
                self.smc_hit = true;
            }
            Ok(())
        } else {
            Err(format!("AMD64 checked write fault at {addr:#x}"))
        }
    }

    #[inline]
    fn write_checked<const N: usize>(&mut self, addr: u64, bytes: [u8; N]) -> Result<(), String> {
        let offset = (addr & 0xFFF) as usize;
        let same_page = offset <= (4096 - N);
        if same_page {
            let page_base = addr & PAGE_MASK;
            let slot = &self.tlb[tlb_index(page_base)];
            if slot.tag_wr == page_base && !slot.page_ptr.is_null() {
                unsafe {
                    std::ptr::write_unaligned(slot.page_ptr.add(offset) as *mut [u8; N], bytes);
                }
                return Ok(());
            }
        }
        self.write_slow::<N>(addr, bytes, same_page)
    }
}

impl IrMemBus for X64MemBus<'_> {
    #[inline]
    fn read_u8(&mut self, addr: u64) -> Result<u8, String> {
        Ok(self.read_checked::<1>(addr)?[0])
    }

    #[inline]
    fn read_u16(&mut self, addr: u64) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_checked::<2>(addr)?))
    }

    #[inline]
    fn read_u32(&mut self, addr: u64) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_checked::<4>(addr)?))
    }

    #[inline]
    fn read_u64(&mut self, addr: u64) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_checked::<8>(addr)?))
    }

    #[inline]
    fn read_u128(&mut self, addr: u64) -> Result<u128, String> {
        Ok(u128::from_le_bytes(self.read_checked::<16>(addr)?))
    }

    #[inline]
    fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), String> {
        self.write_checked::<1>(addr, [val])
    }

    #[inline]
    fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), String> {
        self.write_checked::<2>(addr, val.to_le_bytes())
    }

    #[inline]
    fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), String> {
        self.write_checked::<4>(addr, val.to_le_bytes())
    }

    #[inline]
    fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), String> {
        self.write_checked::<8>(addr, val.to_le_bytes())
    }

    #[inline]
    fn write_u128(&mut self, addr: u64, val: u128) -> Result<(), String> {
        self.write_checked::<16>(addr, val.to_le_bytes())
    }

    #[inline]
    fn smc_invalidated(&self) -> bool {
        self.smc_hit
    }

    #[inline(always)]
    fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        self.mem.flat_arena_ptrs()
    }

    #[inline(always)]
    fn flat_guest_base(&self) -> u64 {
        self.mem.flat_guest_base()
    }

    #[inline(always)]
    fn hle_sparse_read(&self) -> Option<(SparseReadFn, *const c_void)> {
        Some((
            x64_hle_sparse_read,
            (self.mem as &Memory) as *const Memory as *const c_void,
        ))
    }
}

/// Pack x86-64 `RFLAGS` (`CF=1, ZF=64, SF=128, OF=2048`) into canonical ARM64
/// `SUBS`-convention `NZCV` (`N=SF, Z=ZF, C=!CF, V=OF`).
#[inline]
fn pack_canonical_nzcv(rflags: u64) -> u32 {
    let n = ((rflags >> 7) & 1) as u32;
    let z = ((rflags >> 6) & 1) as u32;
    let c = (((rflags & 1) ^ 1) & 1) as u32;
    let v = ((rflags >> 11) & 1) as u32;
    (n << 31) | (z << 30) | (c << 29) | (v << 28)
}

#[inline]
fn sync_in_core(cpu: &Cpu64, ir: &mut IrCpuState) {
    ir.gpr[..16].copy_from_slice(&cpu.regs);
    ir.gpr[X64_LF_OP as usize] = 0;
    ir.gpr[X64_LF_A as usize] = 0;
    ir.gpr[X64_LF_B as usize] = 0;
    ir.gpr[X64_LF_RES as usize] = 0;
    ir.zero_reg = 0;
    ir.tpidr_el0 = cpu.gs_base;
    ir.pc = cpu.rip;
    ir.nzcv = pack_canonical_nzcv(cpu.rflags);
    ir.retired = 0;
}

#[inline]
fn sync_xmm_in(cpu: &Cpu64, ir: &mut IrCpuState) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            cpu.xmm.as_ptr() as *const u8,
            ir.vec.as_mut_ptr() as *mut u8,
            16 * 16,
        );
    }
    #[cfg(not(target_endian = "little"))]
    for (dst, src) in ir.vec[..16].iter_mut().zip(cpu.xmm.iter()) {
        *dst = u128::from_le_bytes(*src);
    }
}

#[inline]
fn sync_xmm_out(ir: &IrCpuState, cpu: &mut Cpu64) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            ir.vec.as_ptr() as *const u8,
            cpu.xmm.as_mut_ptr() as *mut u8,
            16 * 16,
        );
    }
    #[cfg(not(target_endian = "little"))]
    for (dst, src) in cpu.xmm.iter_mut().zip(ir.vec[..16].iter()) {
        *dst = src.to_le_bytes();
    }
}

#[inline]
fn sync_out(ir: &IrCpuState, cpu: &mut Cpu64, xmm_synced: bool) {
    cpu.regs.copy_from_slice(&ir.gpr[..16]);
    if xmm_synced {
        sync_xmm_out(ir, cpu);
    }
    let lf_op = ir.gpr[X64_LF_OP as usize];
    if lf_op != 0 {
        materialize_x64_flags(
            cpu,
            lf_op,
            ir.gpr[X64_LF_A as usize],
            ir.gpr[X64_LF_B as usize],
            ir.gpr[X64_LF_RES as usize],
        );
    }
    cpu.rip = ir.pc;
    cpu.retired += ir.retired;
    cpu.work += ir.retired;
}

#[inline]
fn sync_in_jit_frame(cpu: &Cpu64, frame: &mut JitCpuFrame) {
    frame.gpr[..16].copy_from_slice(&cpu.regs);
    frame.gpr[X64_LF_OP as usize] = 0;
    frame.gpr[X64_LF_A as usize] = 0;
    frame.gpr[X64_LF_B as usize] = 0;
    frame.gpr[X64_LF_RES as usize] = 0;
    frame.tpidr_el0 = cpu.gs_base;
    frame.pc = cpu.rip;
    frame.nzcv = pack_canonical_nzcv(cpu.rflags);
    frame.retired = 0;
}

#[inline]
fn sync_xmm_in_jit_frame(cpu: &Cpu64, frame: &mut JitCpuFrame) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            cpu.xmm.as_ptr() as *const u8,
            frame.vec.as_mut_ptr() as *mut u8,
            16 * 16,
        );
    }
    #[cfg(not(target_endian = "little"))]
    for (dst, src) in frame.vec[..16].iter_mut().zip(cpu.xmm.iter()) {
        *dst = u128::from_le_bytes(*src);
    }
}

#[inline]
fn sync_xmm_out_jit_frame(frame: &JitCpuFrame, cpu: &mut Cpu64) {
    #[cfg(target_endian = "little")]
    unsafe {
        std::ptr::copy_nonoverlapping(
            frame.vec.as_ptr() as *const u8,
            cpu.xmm.as_mut_ptr() as *mut u8,
            16 * 16,
        );
    }
    #[cfg(not(target_endian = "little"))]
    for (dst, src) in cpu.xmm.iter_mut().zip(frame.vec[..16].iter()) {
        *dst = src.to_le_bytes();
    }
}

#[inline]
fn sync_out_jit_frame(frame: &JitCpuFrame, cpu: &mut Cpu64, xmm_synced: bool) {
    cpu.regs.copy_from_slice(&frame.gpr[..16]);
    if xmm_synced {
        sync_xmm_out_jit_frame(frame, cpu);
    }
    let lf_op = frame.gpr[X64_LF_OP as usize];
    if lf_op != 0 {
        materialize_x64_flags(
            cpu,
            lf_op,
            frame.gpr[X64_LF_A as usize],
            frame.gpr[X64_LF_B as usize],
            frame.gpr[X64_LF_RES as usize],
        );
    }
    cpu.rip = frame.pc;
    cpu.retired += frame.retired;
    cpu.work += frame.retired;
}

#[inline]
fn copy_frame_to_ir(frame: &JitCpuFrame, ir: &mut IrCpuState, xmm_synced: bool) {
    ir.gpr[..20].copy_from_slice(&frame.gpr[..20]);
    if xmm_synced {
        ir.vec[..16].copy_from_slice(&frame.vec[..16]);
    }
    ir.zero_reg = 0;
    ir.tpidr_el0 = frame.tpidr_el0;
    ir.pc = frame.pc;
    ir.nzcv = frame.nzcv;
    ir.retired = frame.retired;
}

#[inline]
fn copy_ir_to_frame(ir: &IrCpuState, frame: &mut JitCpuFrame, xmm_synced: bool) {
    frame.gpr[..20].copy_from_slice(&ir.gpr[..20]);
    if xmm_synced {
        frame.vec[..16].copy_from_slice(&ir.vec[..16]);
    }
    frame.tpidr_el0 = ir.tpidr_el0;
    frame.pc = ir.pc;
    frame.nzcv = ir.nzcv;
    frame.retired = ir.retired;
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_l1(
    l1: &mut [L1Entry; L1_SIZE],
    shared_blocks: &SharedBlockCache,
    lift_failed: &mut HashSet<u64, FxBuildHasher>,
    cache_any_xmm: &mut bool,
    scratch: &mut LiftScratch,
    stats: &mut X64WireStats,
    detail: &mut Option<Box<X64WireDetailStats>>,
    fast_fp: bool,
    rip: u64,
    mem: &mut Memory,
    is_boundary: &impl Fn(u64) -> bool,
) -> bool {
    if rip == L1_INVALID_RIP {
        return false;
    }
    if let Some(d) = detail.as_deref_mut() {
        d.l1_misses += 1;
    }
    let idx = l1_index(rip);
    if let Some(block) = shared_blocks.get_cached(rip) {
        if block.touches_xmm {
            *cache_any_xmm = true;
        }
        l1[idx] = L1Entry {
            rip,
            block: Some(block),
        };
        return true;
    }
    if lift_failed.contains(&rip) {
        if let Some(d) = detail.as_deref_mut() {
            d.record_lift_failed(rip);
        }
        return false;
    }
    if !mem.aot_entry_executable(rip) {
        return false;
    }
    let page_end = (rip & PAGE_MASK).checked_add(PAGE);
    let page_rem = page_end
        .map(|pe| ((pe - rip) as usize).min(512))
        .unwrap_or(512);
    let mut buf = [0u8; 512];
    let max_len = if page_end.is_some_and(|pe| mem.aot_entry_executable(pe)) {
        if mem.aot_read_checked(rip, &mut buf[..512]).is_some() {
            512
        } else if mem.aot_read_checked(rip, &mut buf[..page_rem]).is_some() {
            page_rem
        } else {
            return false;
        }
    } else if mem.aot_read_checked(rip, &mut buf[..page_rem]).is_some() {
        page_rem
    } else {
        return false;
    };
    let slice = &buf[..max_len];
    let Some(block) = lift_x64_block_with_scratch(rip, slice, is_boundary, scratch, fast_fp) else {
        lift_failed.insert(rip);
        if let Some(d) = detail.as_deref_mut() {
            d.record_lift_failed(rip);
        }
        return false;
    };
    let cached = shared_blocks.insert_cached(rip, block);
    if cached.touches_xmm {
        *cache_any_xmm = true;
    }
    stats.blocks_lifted += 1;
    l1[idx] = L1Entry {
        rip,
        block: Some(cached),
    };
    true
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sync_epoch_split_slow(
    mem: &Memory,
    l1: &mut [L1Entry; L1_SIZE],
    shared_blocks: &SharedBlockCache,
    jit_cache: Option<&Arc<SharedJitCache>>,
    lift_failed: &mut HashSet<u64, FxBuildHasher>,
    jit_failed: &mut HashSet<u64, FxBuildHasher>,
    cold_hits: &mut HashMap<u64, u16, FxBuildHasher>,
    cache_any_xmm: &mut bool,
    jit_any_xmm: &mut bool,
    jit_tlb: &mut [JitTlbSlot; TLB_ENTRIES],
    tlb_epoch: &mut u64,
    code_epoch: &mut u64,
    code_epoch_init: &mut bool,
    blocks_epoch: &mut u64,
) {
    let epoch = mem.aot_epoch();
    if epoch != *tlb_epoch {
        let delta = epoch.wrapping_sub(*tlb_epoch);
        let mut full = delta == 0 || delta > 16;
        if !full {
            let mut total_pages = 0u64;
            for step in 0..delta {
                let (s, e) = mem.aot_inv_range(tlb_epoch.wrapping_add(step));
                if (s == 0 && e == u64::MAX) || e <= s {
                    full = true;
                    break;
                }
                let p0 = s & PAGE_MASK;
                let p1 = e.saturating_add(PAGE - 1) & PAGE_MASK;
                total_pages = total_pages.saturating_add((p1 - p0) / PAGE);
                if total_pages > 64 {
                    full = true;
                    break;
                }
            }
            if !full {
                for step in 0..delta {
                    let (s, e) = mem.aot_inv_range(tlb_epoch.wrapping_add(step));
                    let mut p = s & PAGE_MASK;
                    let end = e.saturating_add(PAGE - 1) & PAGE_MASK;
                    while p < end {
                        let idx = tlb_index(p);
                        let slot = &mut jit_tlb[idx];
                        if slot.tag_rd == p || slot.tag_wr == p {
                            *slot = JitTlbSlot::default();
                        }
                        p = p.wrapping_add(PAGE);
                    }
                }
            }
        }
        if full {
            jit_tlb.fill(JitTlbSlot::default());
        }
        *tlb_epoch = epoch;
    }

    let ce = mem.jit_code_epoch();
    if !*code_epoch_init {
        *code_epoch = ce;
        *code_epoch_init = true;
    } else if ce != *code_epoch {
        shared_blocks.invalidate_all();
        if let Some(jc) = jit_cache {
            jc.invalidate_all();
        }
        lift_failed.clear();
        jit_failed.clear();
        cold_hits.clear();
        clear_l1(l1);
        jit_tlb.fill(JitTlbSlot::default());
        *cache_any_xmm = false;
        *jit_any_xmm = false;
        *code_epoch = ce;
        *blocks_epoch = shared_blocks.epoch();
    }

    let be = shared_blocks.epoch();
    if be != *blocks_epoch {
        clear_l1(l1);
        lift_failed.clear();
        jit_failed.clear();
        *blocks_epoch = be;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sync_epoch_split(
    mem: &Memory,
    l1: &mut [L1Entry; L1_SIZE],
    shared_blocks: &SharedBlockCache,
    jit_cache: Option<&Arc<SharedJitCache>>,
    lift_failed: &mut HashSet<u64, FxBuildHasher>,
    jit_failed: &mut HashSet<u64, FxBuildHasher>,
    cold_hits: &mut HashMap<u64, u16, FxBuildHasher>,
    cache_any_xmm: &mut bool,
    jit_any_xmm: &mut bool,
    jit_tlb: &mut [JitTlbSlot; TLB_ENTRIES],
    tlb_epoch: &mut u64,
    code_epoch: &mut u64,
    code_epoch_init: &mut bool,
    blocks_epoch: &mut u64,
) {
    if mem.aot_epoch() != *tlb_epoch
        || !*code_epoch_init
        || mem.jit_code_epoch() != *code_epoch
        || shared_blocks.epoch() != *blocks_epoch
    {
        sync_epoch_split_slow(
            mem,
            l1,
            shared_blocks,
            jit_cache,
            lift_failed,
            jit_failed,
            cold_hits,
            cache_any_xmm,
            jit_any_xmm,
            jit_tlb,
            tlb_epoch,
            code_epoch,
            code_epoch_init,
            blocks_epoch,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn get_or_compile_hot_split(
    jc: &SharedJitCache,
    l1: &mut [L1Entry; L1_SIZE],
    shared_blocks: &SharedBlockCache,
    lift_failed: &mut HashSet<u64, FxBuildHasher>,
    jit_failed: &mut HashSet<u64, FxBuildHasher>,
    cold_hits: &mut HashMap<u64, u16, FxBuildHasher>,
    cache_any_xmm: &mut bool,
    jit_any_xmm: &mut bool,
    scratch: &mut LiftScratch,
    stats: &mut X64WireStats,
    detail: &mut Option<Box<X64WireDetailStats>>,
    fast_fp: bool,
    hot_threshold: u16,
    rip: u64,
    mem: &mut Memory,
    is_boundary: &impl Fn(u64) -> bool,
) -> Option<*const u8> {
    if let Some(ptr) = jc.lookup_fast(rip) {
        return Some(ptr);
    }
    if lift_failed.contains(&rip) {
        if let Some(d) = detail.as_deref_mut() {
            d.record_lift_failed(rip);
        }
        return None;
    }
    if jit_failed.contains(&rip) {
        if let Some(d) = detail.as_deref_mut() {
            d.jit_failed_hits += 1;
        }
        return None;
    }
    if !mem.aot_entry_executable(rip) {
        return None;
    }
    if hot_threshold > 0 {
        let cnt = cold_hits.entry(rip).or_insert(0);
        *cnt = cnt.saturating_add(1);
        if *cnt < hot_threshold {
            return None;
        }
        cold_hits.remove(&rip);
    }
    let idx = l1_index(rip);
    if rip == L1_INVALID_RIP || l1[idx].rip != rip {
        if !fill_l1(
            l1,
            shared_blocks,
            lift_failed,
            cache_any_xmm,
            scratch,
            stats,
            detail,
            fast_fp,
            rip,
            mem,
            is_boundary,
        ) {
            return None;
        }
    }
    let cached = l1[idx].block.as_ref()?;
    match jc.get_or_compile(&cached.ir) {
        Some(ptr) => {
            if cached.touches_xmm {
                *jit_any_xmm = true;
            }
            stats.jit_blocks_compiled += 1;
            Some(ptr)
        }
        None => {
            jit_failed.insert(rip);
            if let Some(d) = detail.as_deref_mut() {
                d.jit_failed_hits += 1;
            }
            None
        }
    }
}

pub struct X64WireEngine {
    jit_frame: JitCpuFrame,
    ir_cpu: IrCpuState,
    scratch: LiftScratch,
    l1: Box<[L1Entry; L1_SIZE]>,
    shared_blocks: Arc<SharedBlockCache>,
    jit_cache: Option<Arc<SharedJitCache>>,
    jit_tlb: Box<[JitTlbSlot; TLB_ENTRIES]>,
    tlb_epoch: u64,
    code_epoch: u64,
    code_epoch_init: bool,
    blocks_epoch: u64,
    hot_threshold: u16,
    fast_fp: bool,
    cold_hits: HashMap<u64, u16, FxBuildHasher>,
    lift_failed: HashSet<u64, FxBuildHasher>,
    jit_failed: HashSet<u64, FxBuildHasher>,
    cache_any_xmm: bool,
    jit_any_xmm: bool,
    stats: X64WireStats,
    detail_stats: Option<Box<X64WireDetailStats>>,
}

impl Drop for X64WireEngine {
    fn drop(&mut self) {
        if let Some(ref d) = self.detail_stats {
            d.dump(&self.stats);
        }
    }
}

impl Default for X64WireEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl X64WireEngine {
    pub fn new() -> Self {
        Self::with_shared_blocks(Arc::new(SharedBlockCache::new()))
    }

    pub fn with_shared_blocks(shared_blocks: Arc<SharedBlockCache>) -> Self {
        let l1: Box<[L1Entry; L1_SIZE]> = (0..L1_SIZE)
            .map(|_| L1Entry {
                rip: L1_INVALID_RIP,
                block: None,
            })
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("L1 size");
        let jit_tlb: Box<[JitTlbSlot; TLB_ENTRIES]> = vec![JitTlbSlot::default(); TLB_ENTRIES]
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("TLB size");
        let hot_threshold = std::env::var("WIRE_JIT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<u16>().ok())
            .unwrap_or(8);
        let detail_stats = (std::env::var("WIRE_X64_STATS").as_deref() == Ok("1"))
            .then(|| Box::new(X64WireDetailStats::new()));
        let blocks_epoch = shared_blocks.epoch();
        Self {
            jit_frame: JitCpuFrame::zeroed(),
            ir_cpu: IrCpuState::new(),
            scratch: LiftScratch::new(),
            l1,
            shared_blocks,
            jit_cache: None,
            jit_tlb,
            tlb_epoch: 0,
            code_epoch: 0,
            code_epoch_init: false,
            blocks_epoch,
            hot_threshold,
            fast_fp: false,
            cold_hits: HashMap::with_hasher(FxBuildHasher),
            lift_failed: HashSet::with_hasher(FxBuildHasher),
            jit_failed: HashSet::with_hasher(FxBuildHasher),
            cache_any_xmm: false,
            jit_any_xmm: false,
            stats: X64WireStats::default(),
            detail_stats,
        }
    }

    pub fn set_hot_threshold(&mut self, threshold: u16) {
        self.hot_threshold = threshold;
    }

    pub fn set_fast_fp(&mut self, enabled: bool) {
        if self.fast_fp != enabled {
            self.fast_fp = enabled;
            self.shared_blocks.invalidate_all();
            if let Some(jc) = self.jit_cache.as_ref() {
                jc.invalidate_all();
            }
            self.lift_failed.clear();
            self.jit_failed.clear();
            self.cold_hits.clear();
            clear_l1(&mut self.l1);
            self.cache_any_xmm = false;
            self.jit_any_xmm = false;
            self.blocks_epoch = self.shared_blocks.epoch();
        }
    }

    /// Enable or disable the ARM64 JIT backend. Strictly returns `false` and
    /// leaves `jit_cache == None` on iOS and non-AArch64 hosts (`No-JIT`).
    pub fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        if enabled && SharedJitCache::is_supported() {
            if self.jit_cache.is_none() {
                let jc = Arc::new(SharedJitCache::with_flat_guest_base(X64_FLAT_GUEST_BASE));
                for (guest_pc, entry) in self.shared_blocks.all_hle_entries() {
                    jc.install_bcl_hle_stub(
                        guest_pc,
                        entry.pack(),
                        Arc::clone(self.shared_blocks.hle_stats()),
                        bcl_hle_jit_trampoline,
                    );
                }
                self.jit_cache = Some(jc);
                self.jit_any_xmm = false;
                self.jit_failed.clear();
                self.cold_hits.clear();
            }
            true
        } else {
            self.jit_cache = None;
            self.jit_any_xmm = false;
            self.jit_failed.clear();
            self.cold_hits.clear();
            false
        }
    }

    /// Register (or update) a standard `.NET BCL` native HLE binding at `addr`
    /// for BOTH No-JIT (`SharedBlockCache` `PK_BCL_HLE`) and JIT (`SharedJitCache` pinned stub).
    pub fn register_bcl_hle(&self, addr: u64, entry: BclHleEntry) {
        if addr == 0 {
            return;
        }
        self.shared_blocks.register_hle(addr, entry);
        if let Some(jc) = self.jit_cache.as_ref() {
            jc.install_bcl_hle_stub(
                addr,
                entry.pack(),
                Arc::clone(self.shared_blocks.hle_stats()),
                bcl_hle_jit_trampoline,
            );
        }
    }

    #[inline]
    pub fn hle_hits(&self) -> u64 {
        self.shared_blocks.hle_hits()
    }

    #[inline]
    pub fn hle_fallbacks(&self) -> u64 {
        self.shared_blocks.hle_fallbacks()
    }

    #[inline]
    pub fn jit_enabled(&self) -> bool {
        self.jit_cache.is_some()
    }

    #[inline]
    pub fn stats(&self) -> X64WireStats {
        self.stats
    }

    #[inline]
    pub fn jit_cache_stats(&self) -> Option<crate::ir::jit_arm64::JitStats> {
        self.jit_cache.as_ref().map(|jc| jc.stats())
    }

    #[inline(always)]
    fn sync_epoch(&mut self, mem: &Memory) {
        sync_epoch_split(
            mem,
            &mut self.l1,
            &self.shared_blocks,
            self.jit_cache.as_ref(),
            &mut self.lift_failed,
            &mut self.jit_failed,
            &mut self.cold_hits,
            &mut self.cache_any_xmm,
            &mut self.jit_any_xmm,
            &mut self.jit_tlb,
            &mut self.tlb_epoch,
            &mut self.code_epoch,
            &mut self.code_epoch_init,
            &mut self.blocks_epoch,
        );
    }

    /// Execute guest x86-64 instructions starting at `cpu.rip` through `WireIR`.
    ///
    /// Returns:
    /// - `None`: no progress possible without fallback (boundary PC, unliftable entry, or budget < block).
    /// - `Some(false)`: retired >= 1 instruction cleanly.
    /// - `Some(true)`: hit a memory fault / `PAGE_GUARD` / SMC write at exact `cpu.rip`
    ///   (caller must invoke `cpu.step_fallback(mem)`).
    pub fn try_execute(
        &mut self,
        cpu: &mut Cpu64,
        mem: &mut Memory,
        remaining: u64,
        sentinel_floor: u64,
        is_boundary: impl Fn(u64) -> bool,
    ) -> Option<bool> {
        if remaining == 0 || is_boundary(cpu.rip) {
            return None;
        }
        self.sync_epoch(mem);

        let jit_cache = self
            .jit_cache
            .as_ref()
            .filter(|_| SharedJitCache::is_supported() && remaining >= 64)
            .cloned();

        let shared_multi = Arc::strong_count(&self.shared_blocks) > 1;
        let stub_range = (sentinel_floor, u64::MAX);
        let mut needs_fallback = false;
        let mut xmm_synced = false;

        let Self {
            jit_frame,
            ir_cpu,
            scratch,
            l1,
            shared_blocks,
            jit_cache: jit_cache_ref,
            jit_tlb,
            tlb_epoch,
            code_epoch,
            code_epoch_init,
            blocks_epoch,
            hot_threshold,
            fast_fp,
            cold_hits,
            lift_failed,
            jit_failed,
            cache_any_xmm,
            jit_any_xmm,
            stats,
            detail_stats,
        } = self;

        if let Some(d) = detail_stats.as_deref_mut() {
            d.try_exec += 1;
        }

        if let Some(jc) = jit_cache {
            sync_in_jit_frame(cpu, jit_frame);
            let mut ir_epoch = shared_blocks.epoch();
            let mut skip_hle_once = false;
            while jit_frame.retired < remaining && !is_boundary(jit_frame.pc) {
                let prev_pc = jit_frame.pc;
                let prev_retired = jit_frame.retired;

                let jit_entry = if skip_hle_once {
                    None
                } else {
                    get_or_compile_hot_split(
                        &jc,
                        l1,
                        shared_blocks,
                        lift_failed,
                        jit_failed,
                        cold_hits,
                        cache_any_xmm,
                        jit_any_xmm,
                        scratch,
                        stats,
                        detail_stats,
                        *fast_fp,
                        *hot_threshold,
                        jit_frame.pc,
                        mem,
                        &is_boundary,
                    )
                };

                if let Some(entry_ptr) = jit_entry {
                    if !xmm_synced && *jit_any_xmm {
                        sync_xmm_in_jit_frame(cpu, jit_frame);
                        xmm_synced = true;
                    }
                    if let Some(d) = detail_stats.as_deref_mut() {
                        d.jit_entries += 1;
                    }
                    let (flat_mem_base, flat_perm_base, flat_arena_size) = mem.flat_arena_ptrs();
                    jit_frame.flat_mem_base = flat_mem_base;
                    jit_frame.flat_perm_base = flat_perm_base;
                    jit_frame.flat_arena_size = flat_arena_size;
                    jit_frame.flat_guest_base = mem.flat_guest_base();
                    let mut ctx = X64JitCtx {
                        mem: mem as *mut Memory,
                        code_epoch: *code_epoch,
                        smc_hit: false,
                    };
                    jit_frame.hle_sparse_read = Some(x64_hle_sparse_read);
                    jit_frame.hle_sparse_ctx = ctx.mem as *const c_void;
                    let tlb_ptr = jit_tlb.as_mut_ptr();
                    let exit_code = jc.run_jit_frame_custom(
                        jit_frame,
                        tlb_ptr,
                        tlb_ptr as *mut c_void,
                        &X64_JIT_HELPERS,
                        &mut ctx as *mut X64JitCtx as *mut c_void,
                        entry_ptr,
                        sentinel_floor,
                        stub_range,
                        remaining,
                        None,
                    );
                    jit_frame.hle_sparse_ctx = std::ptr::null();
                    let smc_hit = ctx.smc_hit;
                    sync_epoch_split(
                        mem,
                        l1,
                        shared_blocks,
                        jit_cache_ref.as_ref(),
                        lift_failed,
                        jit_failed,
                        cold_hits,
                        cache_any_xmm,
                        jit_any_xmm,
                        jit_tlb,
                        tlb_epoch,
                        code_epoch,
                        code_epoch_init,
                        blocks_epoch,
                    );
                    ir_epoch = shared_blocks.epoch();

                    match exit_code {
                        JIT_EXIT_FAULT => {
                            stats.faults += 1;
                            stats.fallbacks += 1;
                            needs_fallback = true;
                            break;
                        }
                        JIT_EXIT_HLE_FALLBACK => {
                            skip_hle_once = true;
                            continue;
                        }
                        JIT_EXIT_BUDGET | JIT_EXIT_SAFEPOINT => break,
                        _ => {
                            if smc_hit
                                || is_boundary(jit_frame.pc)
                                || jit_frame.retired >= remaining
                                || (jit_frame.pc == prev_pc && jit_frame.retired == prev_retired)
                            {
                                break;
                            }
                        }
                    }
                } else {
                    let was_hle_fallback = skip_hle_once;
                    skip_hle_once = false;
                    // Cold block below `hot_threshold`, `jit_failed`, or `JIT_EXIT_HLE_FALLBACK`:
                    // execute in-place via packed 2-way chained interpreter without full 2 KB copies.
                    let idx = l1_index(jit_frame.pc);
                    if jit_frame.pc == L1_INVALID_RIP || l1[idx].rip != jit_frame.pc {
                        if !fill_l1(
                            l1,
                            shared_blocks,
                            lift_failed,
                            cache_any_xmm,
                            scratch,
                            stats,
                            detail_stats,
                            *fast_fp,
                            jit_frame.pc,
                            mem,
                            &is_boundary,
                        ) {
                            if was_hle_fallback {
                                needs_fallback = true;
                            } else if let Some(entry) = shared_blocks.lookup_hle(jit_frame.pc) {
                                let (fmem, fperm, fsize) = mem.flat_arena_ptrs();
                                let view = FlatMemView::from_raw_with_base_and_sparse(
                                    fmem as *const u8,
                                    fperm,
                                    fsize,
                                    mem.flat_guest_base(),
                                    Some((
                                        x64_hle_sparse_read,
                                        (mem as &Memory) as *const Memory as *const c_void,
                                    )),
                                );
                                if let HleResult::Handled { ret_pc } = dispatch_bcl_hle(
                                    entry,
                                    &mut jit_frame.gpr,
                                    view,
                                    Some(shared_blocks.hle_stats().as_ref()),
                                ) {
                                    jit_frame.retired = jit_frame.retired.saturating_add(1);
                                    jit_frame.pc = ret_pc;
                                    continue;
                                }
                            }
                            break;
                        }
                    }
                    let cached = l1[idx].block.as_deref().unwrap();
                    if was_hle_fallback {
                        let _ = jc.compile_hle_fallback_target(&cached.ir);
                        if cached.touches_xmm {
                            *jit_any_xmm = true;
                        }
                    }
                    let block_insns = cached.ir.guest_insns.max(1) as u64;
                    if jit_frame.retired.saturating_add(block_insns) > remaining {
                        break;
                    }
                    if let Some(d) = detail_stats.as_deref_mut() {
                        d.cold_entries += 1;
                    }
                    copy_frame_to_ir(jit_frame, ir_cpu, xmm_synced);
                    if !xmm_synced && (cached.touches_xmm || *cache_any_xmm || shared_multi) {
                        sync_xmm_in(cpu, ir_cpu);
                        xmm_synced = true;
                    }
                    let rem_total = remaining - ir_cpu.retired;
                    let cold_start_pc = ir_cpu.pc;
                    let is_jit_failed = jit_failed.contains(&cold_start_pc);
                    let cold_budget = if is_jit_failed {
                        rem_total
                    } else {
                        rem_total.min(64)
                    };
                    let mut bus = X64MemBus::new(mem, jit_tlb, *code_epoch);
                    let stop = exec_chain_on_bus_hle(
                        shared_blocks,
                        ir_epoch,
                        cached,
                        ir_cpu,
                        &mut bus,
                        cold_budget,
                        u64::MAX,
                        !was_hle_fallback,
                        |pc| {
                            is_boundary(pc)
                                || jc.lookup_fast(pc).is_some()
                                || (!is_jit_failed && pc == cold_start_pc)
                        },
                    );
                    let smc_hit = bus.smc_invalidated();
                    copy_ir_to_frame(ir_cpu, jit_frame, xmm_synced);
                    if bus.mem.aot_epoch() != *tlb_epoch
                        || bus.mem.jit_code_epoch() != *code_epoch
                        || shared_blocks.epoch() != *blocks_epoch
                    {
                        sync_epoch_split(
                            bus.mem,
                            l1,
                            shared_blocks,
                            jit_cache_ref.as_ref(),
                            lift_failed,
                            jit_failed,
                            cold_hits,
                            cache_any_xmm,
                            jit_any_xmm,
                            bus.tlb,
                            tlb_epoch,
                            code_epoch,
                            code_epoch_init,
                            blocks_epoch,
                        );
                        ir_epoch = shared_blocks.epoch();
                    }
                    match stop {
                        ChainStop::Fault(_) => {
                            stats.faults += 1;
                            stats.fallbacks += 1;
                            needs_fallback = true;
                            break;
                        }
                        ChainStop::StopPc(_) | ChainStop::Budget(_) | ChainStop::Miss(_) => {
                            if smc_hit
                                || is_boundary(jit_frame.pc)
                                || jit_frame.retired >= remaining
                                || (jit_frame.pc == prev_pc && jit_frame.retired == prev_retired)
                            {
                                break;
                            }
                        }
                    }
                }
            }

            if needs_fallback {
                stats.retired += jit_frame.retired;
                sync_out_jit_frame(jit_frame, cpu, xmm_synced);
                return Some(true);
            }
            if jit_frame.retired == 0 {
                return None;
            }
            stats.retired += jit_frame.retired;
            sync_out_jit_frame(jit_frame, cpu, xmm_synced);
            return Some(false);
        }

        sync_in_core(cpu, ir_cpu);
        {
            let mut bus = X64MemBus::new(mem, jit_tlb, *code_epoch);
            let mut ir_epoch = shared_blocks.epoch();
            while ir_cpu.retired < remaining && !is_boundary(ir_cpu.pc) {
                let prev_pc = ir_cpu.pc;
                let prev_retired = ir_cpu.retired;

                let idx = l1_index(ir_cpu.pc);
                if ir_cpu.pc == L1_INVALID_RIP || l1[idx].rip != ir_cpu.pc {
                    if !fill_l1(
                        l1,
                        shared_blocks,
                        lift_failed,
                        cache_any_xmm,
                        scratch,
                        stats,
                        detail_stats,
                        *fast_fp,
                        ir_cpu.pc,
                        bus.mem,
                        &is_boundary,
                    ) {
                        if let Some(entry) = shared_blocks.lookup_hle(ir_cpu.pc) {
                            let (fmem, fperm, fsize) = bus.mem.flat_arena_ptrs();
                            let view = FlatMemView::from_raw_with_base_and_sparse(
                                fmem as *const u8,
                                fperm,
                                fsize,
                                bus.mem.flat_guest_base(),
                                Some((
                                    x64_hle_sparse_read,
                                    (bus.mem as &Memory) as *const Memory as *const c_void,
                                )),
                            );
                            if let HleResult::Handled { ret_pc } = dispatch_bcl_hle(
                                entry,
                                &mut ir_cpu.gpr,
                                view,
                                Some(shared_blocks.hle_stats().as_ref()),
                            ) {
                                ir_cpu.retired = ir_cpu.retired.saturating_add(1);
                                ir_cpu.pc = ret_pc;
                                continue;
                            }
                        }
                        break;
                    }
                }
                let cached = l1[idx].block.as_deref().unwrap();
                let block_insns = cached.ir.guest_insns.max(1) as u64;
                if ir_cpu.retired.saturating_add(block_insns) > remaining {
                    break;
                }
                if !xmm_synced && (cached.touches_xmm || *cache_any_xmm || shared_multi) {
                    sync_xmm_in(cpu, ir_cpu);
                    xmm_synced = true;
                }
                let stop = exec_chain_on_bus_hle(
                    shared_blocks,
                    ir_epoch,
                    cached,
                    ir_cpu,
                    &mut bus,
                    remaining - ir_cpu.retired,
                    u64::MAX,
                    true,
                    &is_boundary,
                );
                let smc_hit = bus.smc_invalidated();
                if bus.mem.aot_epoch() != *tlb_epoch
                    || bus.mem.jit_code_epoch() != *code_epoch
                    || shared_blocks.epoch() != *blocks_epoch
                {
                    sync_epoch_split(
                        bus.mem,
                        l1,
                        shared_blocks,
                        jit_cache_ref.as_ref(),
                        lift_failed,
                        jit_failed,
                        cold_hits,
                        cache_any_xmm,
                        jit_any_xmm,
                        bus.tlb,
                        tlb_epoch,
                        code_epoch,
                        code_epoch_init,
                        blocks_epoch,
                    );
                    bus.code_epoch = *code_epoch;
                    ir_epoch = shared_blocks.epoch();
                }
                match stop {
                    ChainStop::Fault(_) => {
                        stats.faults += 1;
                        stats.fallbacks += 1;
                        needs_fallback = true;
                        break;
                    }
                    ChainStop::StopPc(_) | ChainStop::Budget(_) => break,
                    ChainStop::Miss(_) => {
                        if smc_hit || (ir_cpu.pc == prev_pc && ir_cpu.retired == prev_retired) {
                            break;
                        }
                    }
                }
            }
        }

        if needs_fallback {
            stats.retired += ir_cpu.retired;
            sync_out(ir_cpu, cpu, xmm_synced);
            return Some(true);
        }
        if ir_cpu.retired == 0 {
            return None;
        }
        stats.retired += ir_cpu.retired;
        sync_out(ir_cpu, cpu, xmm_synced);
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::memory::{EXECUTE, READ, WRITE};

    const CODE_BASE: u64 = 0x10_0000;
    const STACK_BASE: u64 = 0x30_0000;

    fn make_mem(code_pages: u64, start: u64, code: &[u8]) -> Memory {
        let mut mem = Memory::default();
        mem.map(CODE_BASE, code_pages * PAGE, READ | WRITE).unwrap();
        mem.write(start, code).unwrap();
        mem.protect(CODE_BASE, code_pages * PAGE, READ | EXECUTE)
            .unwrap();
        mem.map(STACK_BASE, PAGE * 2, READ | WRITE).unwrap();
        mem
    }

    fn run_ref(mut cpu: Cpu64, mut mem: Memory, stop: u64, max_steps: usize) -> Cpu64 {
        for _ in 0..max_steps {
            if cpu.rip == stop {
                break;
            }
            cpu.step_fallback(&mut mem).unwrap();
        }
        assert_eq!(cpu.rip, stop, "reference did not reach stop");
        cpu
    }

    fn run_wire(
        mut cpu: Cpu64,
        mut mem: Memory,
        stop: u64,
        jit: bool,
        boundaries: &[u64],
    ) -> (Cpu64, X64WireStats) {
        let mut engine = X64WireEngine::new();
        engine.set_hot_threshold(0);
        let enabled = engine.set_jit_enabled(jit);
        if !jit {
            assert!(!enabled);
        }
        let is_boundary = |pc: u64| pc == stop || boundaries.contains(&pc);
        let mut guard = 0usize;
        while cpu.rip != stop && guard < 1000 {
            guard += 1;
            match engine.try_execute(&mut cpu, &mut mem, 256, 0xF000_0000_0000_0000, is_boundary) {
                Some(false) => {}
                Some(true) => cpu.step_fallback(&mut mem).unwrap(),
                None => cpu.step_fallback(&mut mem).unwrap(),
            }
        }
        assert_eq!(cpu.rip, stop, "wire (jit={jit}) did not reach stop");
        (cpu, engine.stats())
    }

    fn assert_wire_both(
        code: &[u8],
        start: u64,
        stop: u64,
        code_pages: u64,
        init_cpu: Cpu64,
        boundaries: &[u64],
    ) {
        let ref_cpu = run_ref(
            init_cpu.clone(),
            make_mem(code_pages, start, code),
            stop,
            256,
        );
        for &jit in &[false, true] {
            if jit && !SharedJitCache::is_supported() {
                continue;
            }
            let (got, stats) = run_wire(
                init_cpu.clone(),
                make_mem(code_pages, start, code),
                stop,
                jit,
                boundaries,
            );
            assert!(
                stats.blocks_lifted > 0,
                "expected at least one lifted block (jit={jit})"
            );
            assert_eq!(got.regs, ref_cpu.regs, "GPR mismatch (jit={jit})");
            assert_eq!(
                got.rflags, ref_cpu.rflags,
                "RFLAGS mismatch (jit={jit}): got={:#x} ref={:#x}",
                got.rflags, ref_cpu.rflags
            );
            assert_eq!(got.retired, ref_cpu.retired, "retired mismatch (jit={jit})");
        }
    }

    #[test]
    fn cross_page_instruction_lifting() {
        // Place a 10-byte `mov rax, 0x1122334455667788` starting 2 bytes before the 4 KB page boundary.
        let start = CODE_BASE + PAGE - 2;
        let code: &[u8] = &[
            0x48, 0xB8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // mov rax, imm64
            0x48, 0x83, 0xC0, 0x10, // add rax, 0x10
        ];
        let stop = start + code.len() as u64;
        let cpu = Cpu64::new(start, STACK_BASE + PAGE);
        assert_wire_both(code, start, stop, 2, cpu, &[]);

        // Non-executable second page must fall back cleanly without lifting across the boundary.
        let mut mem = Memory::default();
        mem.map(CODE_BASE, PAGE, READ | WRITE).unwrap();
        mem.write(start, &code[..2]).unwrap();
        mem.protect(CODE_BASE, PAGE, READ | EXECUTE).unwrap();
        mem.map(CODE_BASE + PAGE, PAGE, READ | WRITE).unwrap(); // NX!
        mem.write(CODE_BASE + PAGE, &code[2..]).unwrap();
        let mut cpu = Cpu64::new(start, STACK_BASE + PAGE);
        let mut engine = X64WireEngine::new();
        assert!(
            engine
                .try_execute(
                    &mut cpu,
                    &mut mem,
                    64,
                    0xF000_0000_0000_0000,
                    |pc| pc == stop
                )
                .is_none(),
            "must not lift across non-executable page boundary"
        );
    }

    #[test]
    fn cross_block_canonical_nzcv_cmp_add_test_and_entry() {
        // 1. CMP -> JNE -> MOV; CMOVB / CMOVGE / SETB / JGE across block boundaries.
        let code_cmp: &[u8] = &[
            0x48, 0x39, 0xD8, // +0: cmp rax, rbx
            0x75, 0x02, // +3: jne +2 (-> +7)
            0x90, 0x90, // +5: nop; nop
            0x48, 0x89, 0xF1, // +7: mov rcx, rsi  (boundary forces CMOV into new block!)
            0x0F, 0x42, 0xD9, // +10: cmovb ebx, ecx
            0x0F, 0x4D, 0xC3, // +13: cmovge eax, ebx
            0x0F, 0x92, 0xC2, // +16: setb dl
            0x7D, 0x03, // +19: jge +3 (-> +24)
            0x49, 0xFF, 0xC0, // +21: inc r8 (only when <)
            // +24: stop
        ];
        let stop_cmp = CODE_BASE + code_cmp.len() as u64;
        for &(a, b) in &[
            (1u64, 5u64),
            (5, 5),
            (10, 5),
            (0xFFFF_FFFF_FFFF_FFFF, 1),
            (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF),
        ] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            cpu.regs[6] = 0x42;
            cpu.regs[8] = 100;
            // Force block boundary right before `cmovb` (CODE_BASE + 10) and `setb` (+16).
            assert_wire_both(
                code_cmp,
                CODE_BASE,
                stop_cmp,
                1,
                cpu,
                &[CODE_BASE + 10, CODE_BASE + 16],
            );
        }

        // 2. ADD -> cross-block CMOVB / CMOVAE / CMOVO / CMOVA / CMOVBE.
        let code_add: &[u8] = &[
            0x48, 0x01, 0xD8, // +0: add rax, rbx
            0x48, 0x0F, 0x42, 0xCE, // +3: cmovb rcx, rsi  (CF=1)
            0x48, 0x0F, 0x43, 0xD7, // +7: cmovae rdx, rdi (CF=0)
            0x4C, 0x0F, 0x40, 0xC6, // +11: cmovo r8, rsi  (OF=1)
            0x4C, 0x0F, 0x47, 0xCF, // +15: cmova r9, rdi  (CF=0 && ZF=0)
            0x4C, 0x0F, 0x46, 0xD6, // +19: cmovbe r10, rsi (CF=1 || ZF=1)
        ];
        let stop_add = CODE_BASE + code_add.len() as u64;
        for &(a, b) in &[
            (0u64, 0u64),
            (1, 2),
            (u64::MAX, 1),
            (0x7FFF_FFFF_FFFF_FFFF, 1),
            (0x8000_0000_0000_0000, 0x8000_0000_0000_0000),
        ] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            cpu.regs[6] = 0x1111;
            cpu.regs[7] = 0x2222;
            assert_wire_both(code_add, CODE_BASE, stop_add, 1, cpu, &[CODE_BASE + 3]);
        }

        // 3. TEST (+ fused TEST/JE) -> cross-block CMOVB / CMOVAE / CMOVE / CMOVNE / CMOVA / CMOVBE.
        let code_test: &[u8] = &[
            0x48, 0x85, 0xD8, // +0: test rax, rbx
            0x74, 0x02, // +3: je +2 (-> +7)
            0x90, 0x90, // +5: nop; nop
            0x48, 0x0F, 0x42, 0xCE, // +7: cmovb rcx, rsi  (must be FALSE since TEST clears CF!)
            0x48, 0x0F, 0x43, 0xD7, // +11: cmovae rdx, rdi (must be TRUE!)
            0x4C, 0x0F, 0x44, 0xC6, // +15: cmove r8, rsi
            0x4C, 0x0F, 0x45, 0xCF, // +19: cmovne r9, rdi
            0x4C, 0x0F, 0x47, 0xD6, // +23: cmova r10, rsi
            0x4C, 0x0F, 0x46, 0xDF, // +27: cmovbe r11, rdi
        ];
        let stop_test = CODE_BASE + code_test.len() as u64;
        for &(a, b) in &[(0u64, 1u64), (1, 1), (0x8000_0000_0000_0000, u64::MAX)] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            cpu.regs[6] = 0xAAAA;
            cpu.regs[7] = 0xBBBB;
            assert_wire_both(code_test, CODE_BASE, stop_test, 1, cpu, &[CODE_BASE + 7]);
        }

        // 4. Block-entry CMOVB / CMOVGE / SETB / JGE directly from initial `cpu.rflags`!
        let code_entry: &[u8] = &[
            0x0F, 0x42, 0xD9, // cmovb ebx, ecx
            0x0F, 0x4D, 0xC6, // cmovge eax, esi
            0x0F, 0x92, 0xC2, // setb dl
            0x7D, 0x03, // jge +3
            0x49, 0xFF, 0xC0, // inc r8
        ];
        let stop_entry = CODE_BASE + code_entry.len() as u64;
        for rf in [0u64, 1, 64, 128, 2048, 1 | 64, 128 | 2048, 1 | 128] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = 10;
            cpu.regs[1] = 20;
            cpu.regs[3] = 30;
            cpu.regs[6] = 40;
            cpu.rflags = (cpu.rflags & !(1 | 4 | 16 | 64 | 128 | 2048)) | rf;
            assert_wire_both(code_entry, CODE_BASE, stop_entry, 1, cpu, &[]);
        }

        // 5. 8-bit CMP + JNE -> cross-block CMOVS / CMOVL / CMOVB / CMOVO.
        let code_cmp8: &[u8] = &[
            0x38, 0xD8, // +0: cmp al, bl
            0x75, 0x00, // +2: jne +0 (-> +4)
            0x48, 0x0F, 0x48, 0xCE, // +4: cmovs rcx, rsi
            0x48, 0x0F, 0x4C, 0xD7, // +8: cmovl rdx, rdi
            0x4C, 0x0F, 0x42, 0xC6, // +12: cmovb r8, rsi
            0x4C, 0x0F, 0x40, 0xCF, // +16: cmovo r9, rdi
        ];
        let stop_cmp8 = CODE_BASE + code_cmp8.len() as u64;
        for &(a, b) in &[(0x80u64, 0x01u64), (0x01, 0x80), (0xFF, 0x01), (0x05, 0x05)] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            cpu.regs[6] = 0x5555;
            cpu.regs[7] = 0x6666;
            assert_wire_both(code_cmp8, CODE_BASE, stop_cmp8, 1, cpu, &[CODE_BASE + 4]);
        }

        // 6. SHL/SHR/SAR & IMUL -> cross-block CMOVB / CMOVO / CMOVS / CMOVE.
        let code_si: &[u8] = &[
            0x48, 0xC1, 0xE0, 0x04, // +0: shl rax, 4 (preserves OF!)
            0x48, 0x0F, 0x42, 0xCE, // +4: cmovb rcx, rsi
            0x48, 0x0F, 0x40, 0xD7, // +8: cmovo rdx, rdi
            0x4C, 0x0F, 0x48, 0xC6, // +12: cmovs r8, rsi
            0x4C, 0x0F, 0x44, 0xCF, // +16: cmove r9, rdi
        ];
        let stop_si = CODE_BASE + code_si.len() as u64;
        for &(a, init_of) in &[(0x1000_0000_0000_0000u64, 2048u64), (0x0800_0000_0000_0000, 0)] {
            let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
            cpu.regs[0] = a;
            cpu.regs[6] = 0x7777;
            cpu.regs[7] = 0x8888;
            cpu.rflags = (cpu.rflags & !2048) | init_of;
            assert_wire_both(code_si, CODE_BASE, stop_si, 1, cpu, &[CODE_BASE + 4]);
        }
    }

    #[test]
    fn x64_wire_engine_bcl_hle_hit_fallback_and_sparse_both_modes() {
        use crate::ir::bcl_hle::{BclAbi, BclHleEntry, BclHleKind, BclLayout};

        const LAYOUT: BclLayout = BclLayout::il2cpp_64();
        const DATA_FLAT: u64 = 0x0040_0000;
        const DATA_HIGH: u64 = 0x0000_7FF0_0001_0000;
        const HIGH_STACK: u64 = 0x0000_7FF0_0002_0000;

        fn write_il2cpp_string(mem: &mut Memory, addr: u64, s: &str) {
            let units: Vec<u16> = s.encode_utf16().collect();
            let lo = LAYOUT.string_len_off as u64;
            let co = LAYOUT.string_chars_off as u64;
            mem.write(addr + lo, &(units.len() as i32).to_le_bytes())
                .unwrap();
            for (i, &u) in units.iter().enumerate() {
                mem.write(addr + co + (i as u64) * 2, &u.to_le_bytes())
                    .unwrap();
            }
        }

        // Caller at CODE_BASE+0x00:
        //   0x00: call +0x10 (-> callee at CODE_BASE+0x15)
        //   0x05: add rax, 100
        //   0x09: nop (stop = CODE_BASE+0x09)
        // Callee at CODE_BASE+0x15 (runs ONLY on HLE fallback!):
        //   0x15: mov eax, 0x7777
        //   0x1A: ret
        let mut code = [0x90u8; 0x30];
        code[0x00..0x05].copy_from_slice(&[0xE8, 0x10, 0x00, 0x00, 0x00]); // call +0x10 -> +0x15
        code[0x05..0x09].copy_from_slice(&[0x48, 0x83, 0xC0, 0x64]); // add rax, 100
        code[0x15..0x1A].copy_from_slice(&[0xB8, 0x77, 0x77, 0x00, 0x00]); // mov eax, 0x7777
        code[0x1A] = 0xC3; // ret

        let stop = CODE_BASE + 0x09;
        let callee = CODE_BASE + 0x15;

        for &jit in &[false, true] {
            if jit && !SharedJitCache::is_supported() {
                continue;
            }
            let mut mem = make_mem(1, CODE_BASE, &code);
            mem.map(DATA_FLAT, PAGE, READ | WRITE).unwrap();
            mem.map(DATA_HIGH, PAGE, READ | WRITE).unwrap();
            mem.map(HIGH_STACK, PAGE * 2, READ | WRITE).unwrap();

            let s_flat = DATA_FLAT + 0x40;
            let s_high = DATA_HIGH + 0x40;
            write_il2cpp_string(&mut mem, s_flat, "Hello Win64 World");
            write_il2cpp_string(&mut mem, s_high, "win64");

            let mut engine = X64WireEngine::new();
            engine.set_hot_threshold(0);
            let _ = engine.set_jit_enabled(jit);
            engine.register_bcl_hle(
                callee,
                BclHleEntry::new_with_abi(
                    BclHleKind::StrIndexOfValueSc,
                    LAYOUT,
                    BclAbi::Win64X64,
                ),
            );

            // 1. Handled hit with flat haystack + sparse high-heap needle + sparse high stack
            //    and 5th stack arg `[RSP+0x28]` = OrdinalIgnoreCase (5).
            //    Before `CALL`, caller puts 5th arg at `[RSP+0x20]`, and `CALL` pushes ret_pc
            //    (decrementing RSP by 8) so at callee entry `[RSP+0x28]` == 5!
            let init_rsp = HIGH_STACK + PAGE;
            mem.write(init_rsp + 0x20, &5u64.to_le_bytes()).unwrap();
            let mut cpu = Cpu64::new(CODE_BASE, init_rsp);
            cpu.regs[1] = s_flat; // RCX = this
            cpu.regs[2] = s_high; // RDX = value (sparse >= 4 GiB)
            cpu.regs[8] = 0; // R8 = startIndex
            cpu.regs[9] = 17; // R9 = count
            let mut guard = 0;
            while cpu.rip != stop && guard < 100 {
                guard += 1;
                match engine.try_execute(&mut cpu, &mut mem, 256, 0xF000_0000_0000_0000, |pc| {
                    pc == stop
                }) {
                    Some(false) => {}
                    Some(true) | None => cpu.step_fallback(&mut mem).unwrap(),
                }
            }
            assert_eq!(cpu.rip, stop, "HLE hit did not reach stop (jit={jit})");
            assert_eq!(cpu.regs[0], 106, "expected index 6 + 100 (jit={jit})");
            assert_eq!(cpu.regs[4], init_rsp, "RSP must be balanced after CALL+HLE pop (jit={jit})");
            assert_eq!(engine.hle_hits(), 1, "expected 1 HLE hit (jit={jit})");
            assert_eq!(engine.hle_fallbacks(), 0, "expected 0 HLE fallbacks (jit={jit})");

            // 2. Fail-closed fallback (null `this` in RCX): MUST execute real guest callee
            //    (`mov eax, 0x7777; ret`), returning 0x7777 + 100!
            let mut cpu_fb = Cpu64::new(CODE_BASE, init_rsp);
            cpu_fb.regs[1] = 0; // RCX = null -> fail-closed fallback!
            cpu_fb.regs[2] = s_high;
            cpu_fb.regs[8] = 0;
            cpu_fb.regs[9] = 5;
            let mut guard = 0;
            while cpu_fb.rip != stop && guard < 100 {
                guard += 1;
                match engine.try_execute(&mut cpu_fb, &mut mem, 256, 0xF000_0000_0000_0000, |pc| {
                    pc == stop
                }) {
                    Some(false) => {}
                    Some(true) | None => cpu_fb.step_fallback(&mut mem).unwrap(),
                }
            }
            assert_eq!(cpu_fb.rip, stop, "HLE fallback did not reach stop (jit={jit})");
            assert_eq!(
                cpu_fb.regs[0],
                0x7777 + 100,
                "fallback must execute real guest callee (jit={jit})"
            );
            assert_eq!(cpu_fb.regs[4], init_rsp, "RSP balanced after fallback (jit={jit})");
            assert_eq!(engine.hle_hits(), 1, "hits unchanged on fallback (jit={jit})");
            assert_eq!(engine.hle_fallbacks(), 1, "expected 1 fallback (jit={jit})");

            // 3. Second fallback exercises direct compiled fallback chaining in JIT mode!
            let mut cpu_fb2 = Cpu64::new(CODE_BASE, init_rsp);
            cpu_fb2.regs[1] = 0;
            cpu_fb2.regs[2] = s_high;
            cpu_fb2.regs[8] = 0;
            cpu_fb2.regs[9] = 5;
            let mut guard = 0;
            while cpu_fb2.rip != stop && guard < 100 {
                guard += 1;
                match engine.try_execute(&mut cpu_fb2, &mut mem, 256, 0xF000_0000_0000_0000, |pc| {
                    pc == stop
                }) {
                    Some(false) => {}
                    Some(true) | None => cpu_fb2.step_fallback(&mut mem).unwrap(),
                }
            }
            assert_eq!(cpu_fb2.rip, stop, "second fallback did not reach stop (jit={jit})");
            assert_eq!(cpu_fb2.regs[0], 0x7777 + 100);
            assert_eq!(cpu_fb2.regs[4], init_rsp);
            assert_eq!(engine.hle_fallbacks(), 2, "expected 2 fallbacks (jit={jit})");
        }
    }

    #[test]
    fn x64_wire_engine_high_base_flat_arena_code_and_data_both_modes() {
        // Place code at GameAssembly.dll-style 0x1_8000_0000 and data in VirtualAlloc(NULL)
        // (> u32::MAX, inside high-base FlatArena), verifying both No-JIT and JIT paths!
        let code_base = 0x1_8000_0000u64;
        // mov rax, [rcx]
        // add rax, rdx
        // mov [rcx + 8], rax
        // nop
        let code: &[u8] = &[
            0x48, 0x8B, 0x01, // mov rax, [rcx]
            0x48, 0x01, 0xD0, // add rax, rdx
            0x48, 0x89, 0x41, 0x08, // mov [rcx+8], rax
            0x90,
        ];
        let stop = code_base + code.len() as u64;
        for &jit in &[false, true] {
            if jit && !SharedJitCache::is_supported() {
                continue;
            }
            let mut mem = Memory::default();
            mem.map_image(code_base, PAGE, READ | WRITE).unwrap();
            mem.write(code_base, code).unwrap();
            mem.protect(code_base, PAGE, READ | EXECUTE).unwrap();
            let data = mem
                .virtual_alloc(0, PAGE, crate::mem::MEM_RESERVE | crate::mem::MEM_COMMIT, 4)
                .unwrap();
            assert!(data > u32::MAX as u64);
            mem.write_int(data, 8, 0x1000_0000_0000_0020).unwrap();

            let mut cpu = Cpu64::new(code_base, data + 0x800);
            cpu.regs[1] = data; // RCX
            cpu.regs[2] = 0x22; // RDX
            let (got, stats) = run_wire(cpu, mem, stop, jit, &[]);
            assert!(stats.blocks_lifted > 0);
            assert_eq!(got.regs[0], 0x1000_0000_0000_0042);
        }
    }
}
