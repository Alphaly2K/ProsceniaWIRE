use std::collections::HashMap;
use std::sync::atomic::{fence, AtomicBool, AtomicI32, AtomicPtr, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use super::bcl_hle::{
    dispatch as dispatch_bcl_hle, BclHleEntry, BclHleStats, FlatMemView, HleResult,
};
use super::FxBuildHasher;
use crate::ir::jit_arm64::{
    JitCpuFrame, JitHelpers, JitTlbSlot, JitTlbState, SharedJitCache, JIT_EXIT_BUDGET,
    JIT_EXIT_FAULT, JIT_EXIT_HLE_FALLBACK, JIT_EXIT_HOST_STUB, JIT_EXIT_SAFEPOINT, TLB_ENTRIES,
    TLB_INVALID_TAG,
};
use crate::ir::memory::{GuestMemory, TlbCache, PAGE_SIZE};
use crate::ir::ops::{
    flat_gpr_slot, is_fp_reg_id, reg_from_flat_slot, AtomicRmwKind, BlockTerm, Cond, IrBlock,
    PackedOp, PackedTerm, RegId, SysReg, VecOpKind, Width, WireOp, FLAT_REG_COUNT, FP_BASE, PK_ADD,
    PK_ADD64, PK_ADDS, PK_ADDS_IMM, PK_ADD_IMM, PK_ADD_IMM64, PK_AND, PK_AND64, PK_ANDS,
    PK_ANDS_IMM, PK_AND_IMM, PK_ASR, PK_ASR_IMM, PK_BCL_HLE, PK_BFM, PK_CSEL, PK_CSET, PK_EXT,
    PK_FABS, PK_FADD, PK_FCMP, PK_FDIV, PK_FLAG_FP1, PK_FLAG_FP2, PK_FLAG_IMM_B, PK_FLAG_IS64,
    PK_FLAG_SIGNED, PK_FMOV_FP_TO_GPR, PK_FMOV_GPR_TO_FP, PK_FMUL, PK_FNEG, PK_FRINT, PK_FSQRT,
    PK_FSUB, PK_LOAD, PK_LOAD32, PK_LOAD64, PK_LOAD_ABS, PK_LOAD_PAIR, PK_LOAD_PAIR64,
    PK_LOAD_SIGNED, PK_LSL, PK_LSL_IMM, PK_LSR, PK_LSR_IMM, PK_MOV_IMM, PK_MOV_REG, PK_MUL, PK_NOP,
    PK_OR, PK_OR64, PK_OR_IMM, PK_SET_LAZY_FLAGS, PK_SET_NZCV, PK_STORE, PK_STORE32, PK_STORE64,
    PK_STORE_PAIR, PK_STORE_PAIR64, PK_SUB, PK_SUB64, PK_SUBS, PK_SUBS_IMM, PK_SUBS_IMM64,
    PK_SUB_IMM, PK_SUB_IMM64, PK_SXT, PK_XOR, PK_XOR64, PK_XOR_IMM, PK_ZXT, PT_BRANCH_BIT,
    PT_BRANCH_COND, PT_BRANCH_ZERO32, PT_CALL_DIRECT, PT_CALL_INDIRECT, PT_CBNZ64, PT_CBZ64,
    PT_CMP_BRANCH, PT_JUMP, PT_LOAD_BRANCH_ZERO, PT_RET, PT_TST_BRANCH, TMP_BASE, ZERO_REG,
    ZERO_SLOT,
};
use crate::ir::safepoint::VcpuSafepoint;

static ZERO_SAFEPOINT: AtomicI32 = AtomicI32::new(0);

const PAGE_SIZE_USIZE: usize = PAGE_SIZE as usize;
const PAGE_MASK: u64 = PAGE_SIZE - 1;
const L1_CACHE_SIZE: usize = 16384;
const L1_CACHE_MASK: usize = L1_CACHE_SIZE - 1;
const L1_INVALID_PC: u64 = u64::MAX;

pub const NZCV_N: u32 = 1 << 31;
pub const NZCV_Z: u32 = 1 << 30;
pub const NZCV_C: u32 = 1 << 29;
pub const NZCV_V: u32 = 1 << 28;

const DEFAULT_CNTFRQ_EL0: u64 = 24_000_000;

/// Architectural + scratch state for the unified `WireIR` interpreter.
///
/// The first 49 `u64` words (`gpr[0..32]`, `tmp[0..16]`, `zero_reg`) are guaranteed
/// contiguous at offset 0 so `flat_regs`/`flat_regs_mut` provide branchless slot indexing.
#[repr(C)]
#[derive(Clone, Debug)]
pub struct IrCpuState {
    pub gpr: [u64; 32],
    pub tmp: [u64; 16],
    pub zero_reg: u64,
    pub vec: [u128; 32],
    pub pc: u64,
    pub nzcv: u32,
    pub tpidr_el0: u64,
    pub tpidrro_el0: u64,
    pub fpcr: u32,
    pub fpsr: u32,
    pub retired: u64,
    pub exclusive_addr: Option<u64>,
    pub exclusive_val: u64,
}

const _: () = assert!(std::mem::offset_of!(IrCpuState, gpr) == 0);
const _: () = assert!(std::mem::offset_of!(IrCpuState, tmp) == 32 * 8);
const _: () = assert!(std::mem::offset_of!(IrCpuState, zero_reg) == 48 * 8);
const _: () = assert!(std::mem::size_of::<[u64; FLAT_REG_COUNT]>() == 49 * 8);

impl Default for IrCpuState {
    fn default() -> Self {
        Self::new()
    }
}

impl IrCpuState {
    pub fn new() -> Self {
        Self {
            gpr: [0; 32],
            tmp: [0; 16],
            zero_reg: 0,
            vec: [0; 32],
            pc: 0,
            nzcv: 0,
            tpidr_el0: 0,
            tpidrro_el0: 0,
            fpcr: 0,
            fpsr: 0,
            retired: 0,
            exclusive_addr: None,
            exclusive_val: 0,
        }
    }

    /// Borrow the contiguous `[gpr; 32] ++ [tmp; 16] ++ [zero_reg; 1]` register table.
    #[inline(always)]
    pub fn flat_regs(&self) -> &[u64; FLAT_REG_COUNT] {
        // SAFETY: `#[repr(C)] IrCpuState` starts with contiguous `gpr: [u64; 32]`,
        // `tmp: [u64; 16]`, `zero_reg: u64` (verified by compile-time assertions).
        // Pointer derived from `self` covers all 49 `u64`s with matching alignment.
        unsafe { &*((self as *const Self).cast::<[u64; FLAT_REG_COUNT]>()) }
    }

    /// Mutably borrow the contiguous `[gpr; 32] ++ [tmp; 16] ++ [zero_reg; 1]` register table.
    /// Callers writing to `ZERO_SLOT` must reset `regs[ZERO_SLOT as usize] = 0`.
    #[inline(always)]
    pub fn flat_regs_mut(&mut self) -> &mut [u64; FLAT_REG_COUNT] {
        // SAFETY: Same contiguous prefix layout; `&mut self` guarantees exclusive access.
        unsafe { &mut *((self as *mut Self).cast::<[u64; FLAT_REG_COUNT]>()) }
    }

    #[inline]
    pub fn read_gpr(&self, reg: RegId) -> u64 {
        if reg < 32 {
            self.gpr[reg as usize]
        } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
            self.tmp[(reg - TMP_BASE) as usize]
        } else if reg >= FP_BASE && reg < FP_BASE + 32 {
            self.vec[(reg - FP_BASE) as usize] as u64
        } else {
            0
        }
    }

    #[inline]
    pub fn read_gpr_sized(&self, reg: RegId, is_64: bool) -> u64 {
        let v = self.read_gpr(reg);
        if is_64 { v } else { v as u32 as u64 }
    }

    #[inline]
    pub fn write_gpr(&mut self, reg: RegId, val: u64, is_64: bool) {
        if reg == ZERO_REG {
            return;
        }
        let v = if is_64 { val } else { val as u32 as u64 };
        if reg < 32 {
            self.gpr[reg as usize] = v;
        } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
            self.tmp[(reg - TMP_BASE) as usize] = v;
        } else if reg >= FP_BASE && reg < FP_BASE + 32 {
            self.vec[(reg - FP_BASE) as usize] = v as u128;
        }
    }

    #[inline]
    pub fn read_vec(&self, reg: RegId) -> u128 {
        if reg >= FP_BASE && reg < FP_BASE + 32 {
            self.vec[(reg - FP_BASE) as usize]
        } else if reg < 32 {
            self.gpr[reg as usize] as u128
        } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
            self.tmp[(reg - TMP_BASE) as usize] as u128
        } else {
            0
        }
    }

    #[inline]
    pub fn write_vec(&mut self, reg: RegId, val: u128) {
        if reg == ZERO_REG {
            return;
        }
        if reg >= FP_BASE && reg < FP_BASE + 32 {
            self.vec[(reg - FP_BASE) as usize] = val;
        } else if reg < 32 {
            self.gpr[reg as usize] = val as u64;
        } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
            self.tmp[(reg - TMP_BASE) as usize] = val as u64;
        }
    }

    #[inline]
    fn read_f32(&self, reg: RegId) -> f32 {
        f32::from_bits(self.read_vec(reg) as u32)
    }

    #[inline]
    fn write_f32(&mut self, reg: RegId, val: f32) {
        self.write_vec(reg, val.to_bits() as u128);
    }

    #[inline]
    fn read_f64(&self, reg: RegId) -> f64 {
        f64::from_bits(self.read_vec(reg) as u64)
    }

    #[inline]
    fn write_f64(&mut self, reg: RegId, val: f64) {
        self.write_vec(reg, val.to_bits() as u128);
    }
}

/// Reason `IrInterpreter::run` returned control to the caller.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IrOutcome {
    Returned(u64),
    HostStub(u64),
    Syscall(u32),
    Budget,
    Trap(u32, u64),
    Safepoint(i32),
}

/// Architecture frontend trait that lifts guest machine code into `WireIR` blocks.
pub trait BlockLifter {
    fn lift_block(&mut self, mem: &GuestMemory, pc: u64) -> Result<IrBlock, String>;
}

/// Lock-free 2-way direct block-chaining cache embedded inside [`CachedBlock`].
///
/// Write protocol: `pc.store(L1_INVALID_PC, Release)` -> `ptr.store(p, Release)`
/// -> `pc.store(target, Release)` -> `epoch.store(cur_epoch, Release)`.
/// Read protocol: `link.epoch.load(Acquire) == cur_epoch` -> check `pc0`/`pc1 == next_pc`
/// -> dereference non-null `ptr`.
///
/// Memory safety: [`SharedBlockCache`] bumps `epoch` (`Release`) FIRST on
/// invalidation and moves removed `Arc<CachedBlock>` entries into `retired`
/// (dropped only when `SharedBlockCache` itself drops), so `ptr0`/`ptr1` can
/// never dangle across multi-core vCPUs.
pub struct BlockLinks {
    pub epoch: AtomicU64,
    pub pc0: AtomicU64,
    pub ptr0: AtomicPtr<CachedBlock>,
    pub pc1: AtomicU64,
    pub ptr1: AtomicPtr<CachedBlock>,
}

impl Default for BlockLinks {
    fn default() -> Self {
        Self::new()
    }
}

impl BlockLinks {
    pub const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(u64::MAX),
            pc0: AtomicU64::new(L1_INVALID_PC),
            ptr0: AtomicPtr::new(std::ptr::null_mut()),
            pc1: AtomicU64::new(L1_INVALID_PC),
            ptr1: AtomicPtr::new(std::ptr::null_mut()),
        }
    }

    #[inline(always)]
    pub fn lookup(&self, cur_epoch: u64, next_pc: u64) -> Option<*const CachedBlock> {
        if self.epoch.load(Ordering::Acquire) != cur_epoch {
            return None;
        }
        if self.pc0.load(Ordering::Relaxed) == next_pc {
            let p = self.ptr0.load(Ordering::Acquire);
            if !p.is_null() && unsafe { (*p).start_pc } == next_pc {
                return Some(p);
            }
        }
        if self.pc1.load(Ordering::Relaxed) == next_pc {
            let p = self.ptr1.load(Ordering::Acquire);
            if !p.is_null() && unsafe { (*p).start_pc } == next_pc {
                return Some(p);
            }
        }
        None
    }

    /// Targeted single-slot lookup for direct 1-way/2-way branches (`slot == 0` taken,
    /// `slot == 1` fallthrough), avoiding redundant loads of the untaken slot.
    #[inline(always)]
    pub fn lookup_slot(
        &self,
        cur_epoch: u64,
        slot: usize,
        next_pc: u64,
    ) -> Option<*const CachedBlock> {
        if self.epoch.load(Ordering::Acquire) != cur_epoch {
            return None;
        }
        if slot == 0 {
            if self.pc0.load(Ordering::Relaxed) == next_pc {
                let p = self.ptr0.load(Ordering::Acquire);
                if !p.is_null() && unsafe { (*p).start_pc } == next_pc {
                    return Some(p);
                }
            }
        } else if self.pc1.load(Ordering::Relaxed) == next_pc {
            let p = self.ptr1.load(Ordering::Acquire);
            if !p.is_null() && unsafe { (*p).start_pc } == next_pc {
                return Some(p);
            }
        }
        None
    }

    #[inline(always)]
    pub fn update_slot(
        &self,
        slot: usize,
        cur_epoch: u64,
        target_pc: u64,
        target: *const CachedBlock,
    ) {
        let prev_epoch = self.epoch.load(Ordering::Acquire);
        if prev_epoch == cur_epoch {
            let cur_pc = if slot == 0 {
                self.pc0.load(Ordering::Acquire)
            } else {
                self.pc1.load(Ordering::Acquire)
            };
            if cur_pc == target_pc {
                return;
            }
        } else {
            // Clear the sibling slot before bumping this link's epoch so a concurrent
            // reader observing `cur_epoch` can never match a stale target PC.
            if slot == 0 {
                self.pc1.store(L1_INVALID_PC, Ordering::Release);
                self.ptr1.store(std::ptr::null_mut(), Ordering::Release);
            } else {
                self.pc0.store(L1_INVALID_PC, Ordering::Release);
                self.ptr0.store(std::ptr::null_mut(), Ordering::Release);
            }
        }
        if slot == 0 {
            self.pc0.store(L1_INVALID_PC, Ordering::Release);
            self.ptr0
                .store(target as *mut CachedBlock, Ordering::Release);
            self.pc0.store(target_pc, Ordering::Release);
        } else {
            self.pc1.store(L1_INVALID_PC, Ordering::Release);
            self.ptr1
                .store(target as *mut CachedBlock, Ordering::Release);
            self.pc1.store(target_pc, Ordering::Release);
        }
        self.epoch.store(cur_epoch, Ordering::Release);
    }
}

// SAFETY: `CachedBlock` is immutable after publication except for atomic `BlockLinks`,
// and raw pointers stored in `BlockLinks` always reference blocks retained in
// `SharedBlockCache::{inner, retired}` for the lifetime of the owning cache.
unsafe impl Send for BlockLinks {}
unsafe impl Sync for BlockLinks {}

/// Cached `WireIR` block paired with its compact 16-byte [`PackedOp`] stream,
/// pre-decoded [`PackedTerm`], and lock-free 2-way chaining links.
///
/// Hot fields (`packed`, `start_pc`, `packed_term`, `links`) are laid out first so
/// chained No-JIT execution stays within the first two 64-byte cache lines without
/// touching cold `ir: IrBlock` metadata.
pub struct CachedBlock {
    pub packed: Box<[PackedOp]>,
    pub start_pc: u64,
    pub packed_term: PackedTerm,
    pub links: BlockLinks,
    pub hle: Option<BclHleEntry>,
    pub touches_xmm: bool,
    pub ir: IrBlock,
}

impl CachedBlock {
    pub fn new(ir: IrBlock) -> Self {
        Self::new_with_hle(ir, None)
    }

    pub fn new_with_hle(ir: IrBlock, hle: Option<BclHleEntry>) -> Self {
        let start_pc = ir.start_pc;
        let packed_term = PackedTerm::from_block(&ir);
        let (packed, touches_xmm) = compile_packed(&ir);
        let packed = if let Some(entry) = hle {
            if ir.ops.len() <= u16::MAX as usize {
                let mut v = Vec::with_capacity(packed.len() + 1);
                v.push(PackedOp::new(PK_BCL_HLE, 0, 0, 0, 0, 0, 0, entry.pack()));
                v.extend_from_slice(&packed);
                v.into_boxed_slice()
            } else {
                packed
            }
        } else {
            packed
        };
        Self {
            packed,
            start_pc,
            packed_term,
            links: BlockLinks::new(),
            hle,
            touches_xmm,
            ir,
        }
    }
}

#[inline(always)]
fn width_from_flags(flags: u8) -> Width {
    match flags & 0x07 {
        0 => Width::W8,
        1 => Width::W16,
        2 => Width::W32,
        3 => Width::W64,
        _ => Width::W128,
    }
}

#[inline(always)]
fn fp_or_gpr_reg(slot: u8, is_fp: bool) -> RegId {
    if is_fp {
        FP_BASE + slot
    } else {
        reg_from_flat_slot(slot)
    }
}

#[inline]
fn is_tmp_reg_id(reg: RegId) -> bool {
    reg >= TMP_BASE && reg < TMP_BASE + 16
}

#[inline]
fn term_reads_reg(term: BlockTerm, reg: RegId) -> bool {
    match term {
        BlockTerm::Fallthrough(_)
        | BlockTerm::Jump(_)
        | BlockTerm::BranchCond { .. }
        | BlockTerm::CallDirect { .. }
        | BlockTerm::HostStub(_)
        | BlockTerm::Trap(_) => false,
        BlockTerm::BranchZero { reg: r, .. }
        | BlockTerm::BranchBit { reg: r, .. }
        | BlockTerm::IndirectJump(r)
        | BlockTerm::CallIndirect { reg: r, .. }
        | BlockTerm::Return(r) => r == reg,
        BlockTerm::CmpBranch {
            lhs, rhs, is_imm, ..
        }
        | BlockTerm::TstBranch {
            lhs, rhs, is_imm, ..
        } => lhs == reg || (!is_imm && rhs == reg),
        BlockTerm::LoadBranchZero { addr, .. } => addr == reg,
    }
}

/// Conservative liveness check for a scratch temp register `tmp` starting at `block.ops[start..]`.
/// Returns `true` only when `tmp` is provably never read before being overwritten (or before block exit).
fn is_tmp_dead_after(block: &IrBlock, start: usize, tmp: RegId) -> bool {
    if term_reads_reg(block.term, tmp) {
        return false;
    }
    for &op in &block.ops[start..] {
        match op {
            WireOp::Nop | WireOp::MemoryBarrier => {}
            WireOp::MovImm { dst, .. } => {
                if dst == tmp {
                    return true;
                }
            }
            WireOp::MovReg { dst, src, .. }
            | WireOp::Clz { dst, src, .. }
            | WireOp::Rbit { dst, src, .. }
            | WireOp::Rev { dst, src, .. }
            | WireOp::Sxt { dst, src, .. }
            | WireOp::Zxt { dst, src, .. }
            | WireOp::FmovGprToFp { dst, src, .. }
            | WireOp::FmovFpToGpr { dst, src, .. }
            | WireOp::Fsqrt { dst, src, .. }
            | WireOp::Frint { dst, src, .. }
            | WireOp::Fneg { dst, src, .. }
            | WireOp::Fabs { dst, src, .. }
            | WireOp::Fcvt { dst, src, .. }
            | WireOp::IntToFloat { dst, src, .. }
            | WireOp::FloatToInt { dst, src, .. } => {
                if src == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::AddImm { dst, lhs, .. } | WireOp::SubImm { dst, lhs, .. } => {
                if lhs == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Add { dst, lhs, rhs, .. }
            | WireOp::Sub { dst, lhs, rhs, .. }
            | WireOp::Mul { dst, lhs, rhs, .. }
            | WireOp::Smulh { dst, lhs, rhs }
            | WireOp::Umulh { dst, lhs, rhs }
            | WireOp::Sdiv { dst, lhs, rhs, .. }
            | WireOp::Udiv { dst, lhs, rhs, .. }
            | WireOp::And { dst, lhs, rhs, .. }
            | WireOp::Or { dst, lhs, rhs, .. }
            | WireOp::Xor { dst, lhs, rhs, .. }
            | WireOp::Bic { dst, lhs, rhs, .. }
            | WireOp::Orn { dst, lhs, rhs, .. }
            | WireOp::Eon { dst, lhs, rhs, .. }
            | WireOp::Adds { dst, lhs, rhs, .. }
            | WireOp::Subs { dst, lhs, rhs, .. }
            | WireOp::Adc { dst, lhs, rhs, .. }
            | WireOp::Adcs { dst, lhs, rhs, .. }
            | WireOp::Sbc { dst, lhs, rhs, .. }
            | WireOp::Sbcs { dst, lhs, rhs, .. }
            | WireOp::Ands { dst, lhs, rhs, .. }
            | WireOp::Lsl { dst, lhs, rhs, .. }
            | WireOp::Lsr { dst, lhs, rhs, .. }
            | WireOp::Asr { dst, lhs, rhs, .. }
            | WireOp::Ror { dst, lhs, rhs, .. }
            | WireOp::Fadd { dst, lhs, rhs, .. }
            | WireOp::Fsub { dst, lhs, rhs, .. }
            | WireOp::Fmul { dst, lhs, rhs, .. }
            | WireOp::Fdiv { dst, lhs, rhs, .. } => {
                if lhs == tmp || rhs == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Madd {
                dst,
                mul_a,
                mul_b,
                acc,
                ..
            }
            | WireOp::Msub {
                dst,
                mul_a,
                mul_b,
                acc,
                ..
            }
            | WireOp::Smaddl {
                dst,
                mul_a,
                mul_b,
                acc,
            }
            | WireOp::Smsubl {
                dst,
                mul_a,
                mul_b,
                acc,
            }
            | WireOp::Umaddl {
                dst,
                mul_a,
                mul_b,
                acc,
            }
            | WireOp::Umsubl {
                dst,
                mul_a,
                mul_b,
                acc,
            }
            | WireOp::Fmadd {
                dst,
                mul_a,
                mul_b,
                acc,
                ..
            }
            | WireOp::Fmsub {
                dst,
                mul_a,
                mul_b,
                acc,
                ..
            } => {
                if mul_a == tmp || mul_b == tmp || acc == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Extr { dst, hi, lo, .. } => {
                if hi == tmp || lo == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Bfm { dst, src, .. } => {
                if dst == tmp || src == tmp {
                    return false;
                }
            }
            WireOp::Cset { dst, .. } | WireOp::ReadSysReg { dst, .. } => {
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Csel {
                dst,
                when_true,
                when_false,
                ..
            }
            | WireOp::Fcsel {
                dst,
                when_true,
                when_false,
                ..
            } => {
                if when_true == tmp || when_false == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::Ccmp { lhs, rhs, .. } | WireOp::Fcmp { lhs, rhs, .. } => {
                if lhs == tmp || rhs == tmp {
                    return false;
                }
            }
            WireOp::Load { dst, addr, .. }
            | WireOp::LoadSigned { dst, addr, .. }
            | WireOp::LoadExclusive { dst, addr, .. } => {
                if addr == tmp {
                    return false;
                }
                if dst == tmp {
                    return true;
                }
            }
            WireOp::LoadAbs { dst, .. } => {
                if dst == tmp {
                    return true;
                }
            }
            WireOp::LoadPair {
                dst1, dst2, addr, ..
            } => {
                if addr == tmp {
                    return false;
                }
                if dst1 == tmp || dst2 == tmp {
                    return true;
                }
            }
            WireOp::Store { src, addr, .. } => {
                if src == tmp || addr == tmp {
                    return false;
                }
            }
            WireOp::StorePair {
                src1, src2, addr, ..
            } => {
                if src1 == tmp || src2 == tmp || addr == tmp {
                    return false;
                }
            }
            WireOp::SetLazyFlags {
                is_imm_b,
                a,
                b,
                res,
                ..
            } => {
                if a == tmp || (!is_imm_b && b == tmp) || res == tmp {
                    return false;
                }
            }
            WireOp::SetNzcv { src } | WireOp::WriteSysReg { src, .. } => {
                if src == tmp {
                    return false;
                }
            }
            // Conservatively bail out on complex / side-effecting ops.
            WireOp::StoreExclusive { .. }
            | WireOp::AtomicCas { .. }
            | WireOp::AtomicRmw { .. }
            | WireOp::VecOp { .. }
            | WireOp::Syscall(_)
            | WireOp::HostCall(_)
            | WireOp::Trap(_) => return false,
        }
    }
    true
}

/// Try to fuse `MovImm { dst: tmp, imm }` with the immediately following `WireOp`
/// when `tmp` is a scratch temporary (`tmp_reg(0..15)`) dead after the pair.
#[inline]
fn try_fuse_mov_imm_op(
    block: &IrBlock,
    i: usize,
    tmp: RegId,
    imm: u64,
    next: WireOp,
) -> Option<PackedOp> {
    if !is_tmp_reg_id(tmp) {
        return None;
    }
    let next_idx = (i + 1) as u16;
    let check_dead = |dst: RegId| dst == tmp || is_tmp_dead_after(block, i + 2, tmp);
    match next {
        WireOp::Add {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            let pk_op = if is_64 { PK_ADD_IMM64 } else { PK_ADD_IMM };
            Some(pack_alu_imm_pure(pk_op, dst, src, imm, is_64, next_idx))
        }
        WireOp::Sub {
            dst,
            lhs,
            rhs,
            is_64,
        } if rhs == tmp && lhs != tmp => {
            if !check_dead(dst) {
                return None;
            }
            let pk_op = if is_64 { PK_SUB_IMM64 } else { PK_SUB_IMM };
            Some(pack_alu_imm_pure(pk_op, dst, lhs, imm, is_64, next_idx))
        }
        WireOp::Adds {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            Some(pack_alu_imm_flags(PK_ADDS_IMM, dst, src, imm, is_64, next_idx))
        }
        WireOp::Subs {
            dst,
            lhs,
            rhs,
            is_64,
        } if rhs == tmp && lhs != tmp => {
            if !check_dead(dst) {
                return None;
            }
            let pk_op = if is_64 && dst != ZERO_REG {
                PK_SUBS_IMM64
            } else {
                PK_SUBS_IMM
            };
            Some(pack_alu_imm_flags(pk_op, dst, lhs, imm, is_64, next_idx))
        }
        WireOp::And {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            Some(pack_alu_imm_pure(PK_AND_IMM, dst, src, imm, is_64, next_idx))
        }
        WireOp::Ands {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            Some(pack_alu_imm_flags(PK_ANDS_IMM, dst, src, imm, is_64, next_idx))
        }
        WireOp::Or {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            Some(pack_alu_imm_pure(PK_OR_IMM, dst, src, imm, is_64, next_idx))
        }
        WireOp::Xor {
            dst,
            lhs,
            rhs,
            is_64,
        } if (rhs == tmp && lhs != tmp) || (lhs == tmp && rhs != tmp) => {
            if !check_dead(dst) {
                return None;
            }
            let src = if rhs == tmp { lhs } else { rhs };
            Some(pack_alu_imm_pure(PK_XOR_IMM, dst, src, imm, is_64, next_idx))
        }
        WireOp::Lsl {
            dst,
            lhs,
            rhs,
            is_64,
        } if rhs == tmp && lhs != tmp => {
            if !check_dead(dst) {
                return None;
            }
            Some(pack_alu_imm_pure(PK_LSL_IMM, dst, lhs, imm, is_64, next_idx))
        }
        WireOp::Lsr {
            dst,
            lhs,
            rhs,
            is_64,
        } if rhs == tmp && lhs != tmp => {
            if !check_dead(dst) {
                return None;
            }
            Some(pack_alu_imm_pure(PK_LSR_IMM, dst, lhs, imm, is_64, next_idx))
        }
        WireOp::Asr {
            dst,
            lhs,
            rhs,
            is_64,
        } if rhs == tmp && lhs != tmp => {
            if !check_dead(dst) {
                return None;
            }
            Some(pack_alu_imm_pure(PK_ASR_IMM, dst, lhs, imm, is_64, next_idx))
        }
        _ => None,
    }
}

/// Compile an [`IrBlock`] into a compact stream of 16-byte [`PackedOp`]s, fusing
/// `MovImm(tmp) + ALU/Shift/Cmp` pairs into single immediate packed ops while preserving
/// exact original `WireOp` indices in `PackedOp::aux` for fault reporting.
///
/// Returns `(packed_ops, touches_xmm)`. If `block.ops.len() > u16::MAX`, returns an
/// empty slice so executors fall back cleanly to `block.ir.ops`.
pub fn compile_packed(block: &IrBlock) -> (Box<[PackedOp]>, bool) {
    let mut touches_xmm = false;
    if block.ops.len() > u16::MAX as usize {
        for &op in &block.ops {
            if op_touches_xmm(op) {
                touches_xmm = true;
                break;
            }
        }
        return (Box::new([]), touches_xmm);
    }

    let len = block.ops.len();
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        let op = block.ops[i];
        if op_touches_xmm(op) {
            touches_xmm = true;
        }
        // 4-op x64 POP fusion:
        // Load(t_val, rn, 0, W64) + AddImm(t_sp, rn, imm, 64) + MovReg(rn, t_sp, 64) + MovReg(rd, t_val, 64)
        // -> Load(rd, rn, 0, W64) + AddImm(rn, rn, imm, 64) (fault-exact on Load at idx i).
        if i + 3 < len {
            if let (
                WireOp::Load {
                    dst: t_val,
                    addr: rn,
                    offset: 0,
                    width: Width::W64,
                },
                WireOp::AddImm {
                    dst: t_sp,
                    lhs: rn_add,
                    imm,
                    is_64: true,
                },
                WireOp::MovReg {
                    dst: rn_dst,
                    src: t_sp2,
                    is_64: true,
                },
                WireOp::MovReg {
                    dst: rd,
                    src: t_val2,
                    is_64: true,
                },
            ) = (
                op,
                block.ops[i + 1],
                block.ops[i + 2],
                block.ops[i + 3],
            ) {
                if is_tmp_reg_id(t_val)
                    && is_tmp_reg_id(t_sp)
                    && t_sp != t_val
                    && t_sp2 == t_sp
                    && t_val2 == t_val
                    && rn_add == rn
                    && rn_dst == rn
                    && rn != ZERO_REG
                    && rn != t_val
                    && rn != t_sp
                    && rd != rn
                    && rd != t_val
                    && rd != t_sp
                    && flat_gpr_slot(rn).is_some()
                    && flat_gpr_slot(rd).is_some()
                    && is_tmp_dead_after(block, i + 4, t_val)
                    && is_tmp_dead_after(block, i + 4, t_sp)
                {
                    out.push(pack_one_op(
                        WireOp::Load {
                            dst: rd,
                            addr: rn,
                            offset: 0,
                            width: Width::W64,
                        },
                        i as u16,
                    ));
                    out.push(pack_one_op(
                        WireOp::AddImm {
                            dst: rn,
                            lhs: rn,
                            imm,
                            is_64: true,
                        },
                        (i + 2) as u16,
                    ));
                    i += 4;
                    continue;
                }
            }
        }
        // 3-op pre/post-index stack & pair fusions (fault-exact: base register commits after memory op).
        if i + 2 < len {
            match (op, block.ops[i + 1], block.ops[i + 2]) {
                // ARM64 pre-index STP: AddImm(t0, rn, off) + StorePair(s1, s2, t0, 0) + MovReg(rn, t0)
                (
                    WireOp::AddImm {
                        dst: t0,
                        lhs: rn,
                        imm: off,
                        is_64: true,
                    },
                    WireOp::StorePair {
                        src1,
                        src2,
                        addr: t0_a,
                        offset: 0,
                        width,
                    },
                    WireOp::MovReg {
                        dst: rn2,
                        src: t0_b,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(t0)
                    && t0_a == t0
                    && t0_b == t0
                    && rn2 == rn
                    && rn != ZERO_REG
                    && rn != t0
                    && src1 != t0
                    && src2 != t0
                    && flat_gpr_slot(rn).is_some()
                    && is_tmp_dead_after(block, i + 3, t0) =>
                {
                    if op_touches_xmm(block.ops[i + 1]) {
                        touches_xmm = true;
                    }
                    out.push(pack_one_op(
                        WireOp::StorePair {
                            src1,
                            src2,
                            addr: rn,
                            offset: off as i64,
                            width,
                        },
                        (i + 1) as u16,
                    ));
                    out.push(pack_one_op(
                        WireOp::AddImm {
                            dst: rn,
                            lhs: rn,
                            imm: off,
                            is_64: true,
                        },
                        (i + 2) as u16,
                    ));
                    i += 3;
                    continue;
                }
                // ARM64 post-index LDP: MovReg(t0, rn) + LoadPair(d1, d2, t0, 0) + AddImm(rn, t0, off)
                (
                    WireOp::MovReg {
                        dst: t0,
                        src: rn,
                        is_64: true,
                    },
                    WireOp::LoadPair {
                        dst1,
                        dst2,
                        addr: t0_a,
                        offset: 0,
                        width,
                    },
                    WireOp::AddImm {
                        dst: rn2,
                        lhs: t0_b,
                        imm: off,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(t0)
                    && t0_a == t0
                    && t0_b == t0
                    && rn2 == rn
                    && rn != ZERO_REG
                    && rn != t0
                    && dst1 != rn
                    && dst2 != rn
                    && dst1 != t0
                    && dst2 != t0
                    && flat_gpr_slot(rn).is_some()
                    && is_tmp_dead_after(block, i + 3, t0) =>
                {
                    if op_touches_xmm(block.ops[i + 1]) {
                        touches_xmm = true;
                    }
                    out.push(pack_one_op(
                        WireOp::LoadPair {
                            dst1,
                            dst2,
                            addr: rn,
                            offset: 0,
                            width,
                        },
                        (i + 1) as u16,
                    ));
                    out.push(pack_one_op(
                        WireOp::AddImm {
                            dst: rn,
                            lhs: rn,
                            imm: off,
                            is_64: true,
                        },
                        (i + 2) as u16,
                    ));
                    i += 3;
                    continue;
                }
                // x64 PUSH / ARM64 pre-index STR (SubImm): SubImm(t0, rn, imm) + Store(src, t0, 0) + MovReg(rn, t0)
                (
                    WireOp::SubImm {
                        dst: t0,
                        lhs: rn,
                        imm,
                        is_64: true,
                    },
                    WireOp::Store {
                        src,
                        addr: t0_a,
                        offset: 0,
                        width,
                    },
                    WireOp::MovReg {
                        dst: rn2,
                        src: t0_b,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(t0)
                    && t0_a == t0
                    && t0_b == t0
                    && rn2 == rn
                    && rn != ZERO_REG
                    && rn != t0
                    && src != t0
                    && flat_gpr_slot(rn).is_some()
                    && is_tmp_dead_after(block, i + 3, t0) =>
                {
                    if op_touches_xmm(block.ops[i + 1]) {
                        touches_xmm = true;
                    }
                    out.push(pack_one_op(
                        WireOp::Store {
                            src,
                            addr: rn,
                            offset: imm.wrapping_neg() as i64,
                            width,
                        },
                        (i + 1) as u16,
                    ));
                    out.push(pack_one_op(
                        WireOp::SubImm {
                            dst: rn,
                            lhs: rn,
                            imm,
                            is_64: true,
                        },
                        (i + 2) as u16,
                    ));
                    i += 3;
                    continue;
                }
                // ARM64 pre-index STR (AddImm): AddImm(t0, rn, off) + Store(src, t0, 0) + MovReg(rn, t0)
                (
                    WireOp::AddImm {
                        dst: t0,
                        lhs: rn,
                        imm: off,
                        is_64: true,
                    },
                    WireOp::Store {
                        src,
                        addr: t0_a,
                        offset: 0,
                        width,
                    },
                    WireOp::MovReg {
                        dst: rn2,
                        src: t0_b,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(t0)
                    && t0_a == t0
                    && t0_b == t0
                    && rn2 == rn
                    && rn != ZERO_REG
                    && rn != t0
                    && src != t0
                    && flat_gpr_slot(rn).is_some()
                    && is_tmp_dead_after(block, i + 3, t0) =>
                {
                    if op_touches_xmm(block.ops[i + 1]) {
                        touches_xmm = true;
                    }
                    out.push(pack_one_op(
                        WireOp::Store {
                            src,
                            addr: rn,
                            offset: off as i64,
                            width,
                        },
                        (i + 1) as u16,
                    ));
                    out.push(pack_one_op(
                        WireOp::AddImm {
                            dst: rn,
                            lhs: rn,
                            imm: off,
                            is_64: true,
                        },
                        (i + 2) as u16,
                    ));
                    i += 3;
                    continue;
                }
                _ => {}
            }
        }
        if i + 1 < len {
            if let WireOp::MovImm { dst: tmp, imm } = op {
                if let Some(fused) = try_fuse_mov_imm_op(block, i, tmp, imm, block.ops[i + 1]) {
                    if op_touches_xmm(block.ops[i + 1]) {
                        touches_xmm = true;
                    }
                    out.push(fused);
                    i += 2;
                    continue;
                }
            }
            // Dead-temp copy folding: AddImm/SubImm(tmp, lhs, imm, 64) + MovReg(rd, tmp, 64).
            match (op, block.ops[i + 1]) {
                (
                    WireOp::AddImm {
                        dst: tmp,
                        lhs,
                        imm,
                        is_64: true,
                    },
                    WireOp::MovReg {
                        dst: rd,
                        src: tmp2,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(tmp)
                    && tmp2 == tmp
                    && flat_gpr_slot(rd).is_some()
                    && flat_gpr_slot(lhs).is_some()
                    && (rd == tmp || is_tmp_dead_after(block, i + 2, tmp)) =>
                {
                    out.push(pack_alu_imm_pure(
                        PK_ADD_IMM64,
                        rd,
                        lhs,
                        imm,
                        true,
                        (i + 1) as u16,
                    ));
                    i += 2;
                    continue;
                }
                (
                    WireOp::SubImm {
                        dst: tmp,
                        lhs,
                        imm,
                        is_64: true,
                    },
                    WireOp::MovReg {
                        dst: rd,
                        src: tmp2,
                        is_64: true,
                    },
                ) if is_tmp_reg_id(tmp)
                    && tmp2 == tmp
                    && flat_gpr_slot(rd).is_some()
                    && flat_gpr_slot(lhs).is_some()
                    && (rd == tmp || is_tmp_dead_after(block, i + 2, tmp)) =>
                {
                    out.push(pack_alu_imm_pure(
                        PK_SUB_IMM64,
                        rd,
                        lhs,
                        imm,
                        true,
                        (i + 1) as u16,
                    ));
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(pack_one_op(op, i as u16));
        i += 1;
    }
    (out.into_boxed_slice(), touches_xmm)
}

#[inline]
fn op_touches_xmm(op: WireOp) -> bool {
    match op {
        WireOp::FmovGprToFp { .. }
        | WireOp::FmovFpToGpr { .. }
        | WireOp::Fadd { .. }
        | WireOp::Fsub { .. }
        | WireOp::Fmul { .. }
        | WireOp::Fdiv { .. }
        | WireOp::Fsqrt { .. }
        | WireOp::Frint { .. }
        | WireOp::Fmadd { .. }
        | WireOp::Fmsub { .. }
        | WireOp::Fneg { .. }
        | WireOp::Fabs { .. }
        | WireOp::Fcmp { .. }
        | WireOp::Fcsel { .. }
        | WireOp::Fcvt { .. }
        | WireOp::IntToFloat { .. }
        | WireOp::FloatToInt { .. }
        | WireOp::VecOp { .. } => true,
        WireOp::Load { dst, .. } | WireOp::LoadAbs { dst, .. } => is_fp_reg_id(dst),
        WireOp::Store { src, .. } => is_fp_reg_id(src),
        WireOp::LoadPair { dst1, dst2, .. } => is_fp_reg_id(dst1) || is_fp_reg_id(dst2),
        WireOp::StorePair { src1, src2, .. } => is_fp_reg_id(src1) || is_fp_reg_id(src2),
        _ => false,
    }
}

#[inline]
fn pack_one_op(op: WireOp, idx: u16) -> PackedOp {
    let f64_flag = |is_64: bool| if is_64 { PK_FLAG_IS64 } else { 0 };
    match op {
        WireOp::Nop => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
        WireOp::MovImm { dst, imm } => match flat_gpr_slot(dst) {
            Some(ZERO_SLOT) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            Some(rd) => PackedOp::new(PK_MOV_IMM, 0, rd, 0, 0, 0, idx, imm),
            None => PackedOp::ext(idx),
        },
        WireOp::MovReg { dst, src, is_64 } => match (flat_gpr_slot(dst), flat_gpr_slot(src)) {
            (Some(ZERO_SLOT), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            (Some(rd), Some(rs1)) => {
                PackedOp::new(PK_MOV_REG, f64_flag(is_64), rd, rs1, 0, 0, idx, 0)
            }
            _ => PackedOp::ext(idx),
        },
        WireOp::Add {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(if is_64 { PK_ADD64 } else { PK_ADD }, dst, lhs, rhs, is_64, idx),
        WireOp::AddImm {
            dst,
            lhs,
            imm,
            is_64,
        } => pack_alu_imm_pure(
            if is_64 { PK_ADD_IMM64 } else { PK_ADD_IMM },
            dst,
            lhs,
            imm,
            is_64,
            idx,
        ),
        WireOp::Sub {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(if is_64 { PK_SUB64 } else { PK_SUB }, dst, lhs, rhs, is_64, idx),
        WireOp::SubImm {
            dst,
            lhs,
            imm,
            is_64,
        } => pack_alu_imm_pure(
            if is_64 { PK_SUB_IMM64 } else { PK_SUB_IMM },
            dst,
            lhs,
            imm,
            is_64,
            idx,
        ),
        WireOp::Adds {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_flags(PK_ADDS, dst, lhs, rhs, is_64, idx),
        WireOp::Subs {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_flags(PK_SUBS, dst, lhs, rhs, is_64, idx),
        WireOp::And {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(if is_64 { PK_AND64 } else { PK_AND }, dst, lhs, rhs, is_64, idx),
        WireOp::Ands {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_flags(PK_ANDS, dst, lhs, rhs, is_64, idx),
        WireOp::Or {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(if is_64 { PK_OR64 } else { PK_OR }, dst, lhs, rhs, is_64, idx),
        WireOp::Xor {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(if is_64 { PK_XOR64 } else { PK_XOR }, dst, lhs, rhs, is_64, idx),
        WireOp::Lsl {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(PK_LSL, dst, lhs, rhs, is_64, idx),
        WireOp::Lsr {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(PK_LSR, dst, lhs, rhs, is_64, idx),
        WireOp::Asr {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(PK_ASR, dst, lhs, rhs, is_64, idx),
        WireOp::Mul {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_alu3_pure(PK_MUL, dst, lhs, rhs, is_64, idx),
        WireOp::Cset { dst, cond, is_64 } => match flat_gpr_slot(dst) {
            Some(ZERO_SLOT) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            Some(rd) => PackedOp::new(PK_CSET, (cond as u8) | f64_flag(is_64), rd, 0, 0, 0, idx, 0),
            None => PackedOp::ext(idx),
        },
        WireOp::Csel {
            dst,
            cond,
            when_true,
            when_false,
            is_64,
        } => match (
            flat_gpr_slot(dst),
            flat_gpr_slot(when_true),
            flat_gpr_slot(when_false),
        ) {
            (Some(ZERO_SLOT), Some(_), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            (Some(rd), Some(rs1), Some(rs2)) => PackedOp::new(
                PK_CSEL,
                (cond as u8) | f64_flag(is_64),
                rd,
                rs1,
                rs2,
                0,
                idx,
                0,
            ),
            _ => PackedOp::ext(idx),
        },
        WireOp::Sxt {
            dst,
            src,
            from,
            is_64,
        } => match (flat_gpr_slot(dst), flat_gpr_slot(src)) {
            (Some(ZERO_SLOT), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            (Some(rd), Some(rs1)) => {
                PackedOp::new(PK_SXT, (from as u8) | f64_flag(is_64), rd, rs1, 0, 0, idx, 0)
            }
            _ => PackedOp::ext(idx),
        },
        WireOp::Zxt {
            dst,
            src,
            from,
            is_64,
        } => match (flat_gpr_slot(dst), flat_gpr_slot(src)) {
            (Some(ZERO_SLOT), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            (Some(rd), Some(rs1)) => {
                PackedOp::new(PK_ZXT, (from as u8) | f64_flag(is_64), rd, rs1, 0, 0, idx, 0)
            }
            _ => PackedOp::ext(idx),
        },
        WireOp::Bfm {
            dst,
            src,
            immr,
            imms,
            is_64,
        } => match (flat_gpr_slot(dst), flat_gpr_slot(src)) {
            (Some(ZERO_SLOT), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
            (Some(rd), Some(rs1)) => {
                PackedOp::new(PK_BFM, f64_flag(is_64), rd, rs1, immr, imms, idx, 0)
            }
            _ => PackedOp::ext(idx),
        },
        WireOp::Load {
            dst,
            addr,
            offset,
            width,
        } => match flat_gpr_slot(addr) {
            Some(rs1) => {
                if is_fp_reg_id(dst) {
                    PackedOp::new(
                        PK_LOAD,
                        (width as u8) | PK_FLAG_FP1,
                        dst - FP_BASE,
                        rs1,
                        0,
                        0,
                        idx,
                        offset as u64,
                    )
                } else if let Some(rd) = flat_gpr_slot(dst) {
                    let pk_op = if rd != ZERO_SLOT {
                        match width {
                            Width::W64 => PK_LOAD64,
                            Width::W32 => PK_LOAD32,
                            _ => PK_LOAD,
                        }
                    } else {
                        PK_LOAD
                    };
                    PackedOp::new(pk_op, width as u8, rd, rs1, 0, 0, idx, offset as u64)
                } else {
                    PackedOp::ext(idx)
                }
            }
            None => PackedOp::ext(idx),
        },
        WireOp::LoadSigned {
            dst,
            addr,
            offset,
            width,
            is_64,
        } => match (flat_gpr_slot(dst), flat_gpr_slot(addr)) {
            (Some(rd), Some(rs1)) => PackedOp::new(
                PK_LOAD_SIGNED,
                (width as u8) | f64_flag(is_64),
                rd,
                rs1,
                0,
                0,
                idx,
                offset as u64,
            ),
            _ => PackedOp::ext(idx),
        },
        WireOp::LoadAbs {
            dst,
            addr,
            width,
            signed,
            is_64,
        } => {
            let sflag = if signed { PK_FLAG_SIGNED } else { 0 };
            if !signed && is_fp_reg_id(dst) {
                PackedOp::new(
                    PK_LOAD_ABS,
                    (width as u8) | PK_FLAG_FP1 | f64_flag(is_64),
                    dst - FP_BASE,
                    0,
                    0,
                    0,
                    idx,
                    addr,
                )
            } else if let Some(rd) = flat_gpr_slot(dst) {
                PackedOp::new(
                    PK_LOAD_ABS,
                    (width as u8) | sflag | f64_flag(is_64),
                    rd,
                    0,
                    0,
                    0,
                    idx,
                    addr,
                )
            } else {
                PackedOp::ext(idx)
            }
        }
        WireOp::Store {
            src,
            addr,
            offset,
            width,
        } => match flat_gpr_slot(addr) {
            Some(rs2) => {
                if is_fp_reg_id(src) {
                    PackedOp::new(
                        PK_STORE,
                        (width as u8) | PK_FLAG_FP1,
                        0,
                        src - FP_BASE,
                        rs2,
                        0,
                        idx,
                        offset as u64,
                    )
                } else if let Some(rs1) = flat_gpr_slot(src) {
                    let pk_op = match width {
                        Width::W64 => PK_STORE64,
                        Width::W32 => PK_STORE32,
                        _ => PK_STORE,
                    };
                    PackedOp::new(pk_op, width as u8, 0, rs1, rs2, 0, idx, offset as u64)
                } else {
                    PackedOp::ext(idx)
                }
            }
            None => PackedOp::ext(idx),
        },
        WireOp::LoadPair {
            dst1,
            dst2,
            addr,
            offset,
            width,
        } => {
            let Some(rs2) = flat_gpr_slot(addr) else {
                return PackedOp::ext(idx);
            };
            let (d1, fp1) = if is_fp_reg_id(dst1) {
                (dst1 - FP_BASE, PK_FLAG_FP1)
            } else if let Some(s) = flat_gpr_slot(dst1) {
                (s, 0)
            } else {
                return PackedOp::ext(idx);
            };
            let (d2, fp2) = if is_fp_reg_id(dst2) {
                (dst2 - FP_BASE, PK_FLAG_FP2)
            } else if let Some(s) = flat_gpr_slot(dst2) {
                (s, 0)
            } else {
                return PackedOp::ext(idx);
            };
            let pk_op = if width == Width::W64
                && fp1 == 0
                && fp2 == 0
                && d1 != ZERO_SLOT
                && d2 != ZERO_SLOT
            {
                PK_LOAD_PAIR64
            } else {
                PK_LOAD_PAIR
            };
            PackedOp::new(
                pk_op,
                (width as u8) | fp1 | fp2,
                d1,
                d2,
                rs2,
                0,
                idx,
                offset as u64,
            )
        }
        WireOp::StorePair {
            src1,
            src2,
            addr,
            offset,
            width,
        } => {
            let Some(rs3) = flat_gpr_slot(addr) else {
                return PackedOp::ext(idx);
            };
            let (s1, fp1) = if is_fp_reg_id(src1) {
                (src1 - FP_BASE, PK_FLAG_FP1)
            } else if let Some(s) = flat_gpr_slot(src1) {
                (s, 0)
            } else {
                return PackedOp::ext(idx);
            };
            let (s2, fp2) = if is_fp_reg_id(src2) {
                (src2 - FP_BASE, PK_FLAG_FP2)
            } else if let Some(s) = flat_gpr_slot(src2) {
                (s, 0)
            } else {
                return PackedOp::ext(idx);
            };
            let pk_op = if width == Width::W64 && fp1 == 0 && fp2 == 0 {
                PK_STORE_PAIR64
            } else {
                PK_STORE_PAIR
            };
            PackedOp::new(
                pk_op,
                (width as u8) | fp1 | fp2,
                0,
                s1,
                s2,
                rs3,
                idx,
                offset as u64,
            )
        }
        WireOp::SetLazyFlags {
            op_code,
            is_imm_b,
            a,
            b,
            res,
            imm_b,
        } => {
            let (Some(sa), Some(sr)) = (flat_gpr_slot(a), flat_gpr_slot(res)) else {
                return PackedOp::ext(idx);
            };
            if is_imm_b {
                PackedOp::new(
                    PK_SET_LAZY_FLAGS,
                    PK_FLAG_IMM_B,
                    op_code,
                    sa,
                    0,
                    sr,
                    idx,
                    imm_b,
                )
            } else if let Some(sb) = flat_gpr_slot(b) {
                PackedOp::new(PK_SET_LAZY_FLAGS, 0, op_code, sa, sb, sr, idx, 0)
            } else {
                PackedOp::ext(idx)
            }
        }
        WireOp::SetNzcv { src } => match flat_gpr_slot(src) {
            Some(rs1) => PackedOp::new(PK_SET_NZCV, 0, 0, rs1, 0, 0, idx, 0),
            None => PackedOp::ext(idx),
        },
        WireOp::FmovGprToFp { dst, src, width } => {
            if is_fp_reg_id(dst) {
                if let Some(rs1) = flat_gpr_slot(src) {
                    return PackedOp::new(
                        PK_FMOV_GPR_TO_FP,
                        width as u8,
                        dst - FP_BASE,
                        rs1,
                        0,
                        0,
                        idx,
                        0,
                    );
                }
            }
            PackedOp::ext(idx)
        }
        WireOp::FmovFpToGpr { dst, src, width } => {
            if is_fp_reg_id(src) {
                if let Some(rd) = flat_gpr_slot(dst) {
                    return PackedOp::new(
                        PK_FMOV_FP_TO_GPR,
                        width as u8,
                        rd,
                        src - FP_BASE,
                        0,
                        0,
                        idx,
                        0,
                    );
                }
            }
            PackedOp::ext(idx)
        }
        WireOp::Fadd {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_fp3(PK_FADD, dst, lhs, rhs, is_64, idx),
        WireOp::Fsub {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_fp3(PK_FSUB, dst, lhs, rhs, is_64, idx),
        WireOp::Fmul {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_fp3(PK_FMUL, dst, lhs, rhs, is_64, idx),
        WireOp::Fdiv {
            dst,
            lhs,
            rhs,
            is_64,
        } => pack_fp3(PK_FDIV, dst, lhs, rhs, is_64, idx),
        WireOp::Fcmp { lhs, rhs, is_64 } => {
            if is_fp_reg_id(lhs) && is_fp_reg_id(rhs) {
                PackedOp::new(
                    PK_FCMP,
                    f64_flag(is_64),
                    0,
                    lhs - FP_BASE,
                    rhs - FP_BASE,
                    0,
                    idx,
                    0,
                )
            } else {
                PackedOp::ext(idx)
            }
        }
        WireOp::Fabs { dst, src, is_64 } => pack_fp2(PK_FABS, dst, src, 0, is_64, idx),
        WireOp::Fneg { dst, src, is_64 } => pack_fp2(PK_FNEG, dst, src, 0, is_64, idx),
        WireOp::Fsqrt { dst, src, is_64 } => pack_fp2(PK_FSQRT, dst, src, 0, is_64, idx),
        WireOp::Frint {
            dst,
            src,
            is_64,
            mode,
        } => pack_fp2(PK_FRINT, dst, src, mode & 0x07, is_64, idx),
        _ => PackedOp::ext(idx),
    }
}

#[inline(always)]
fn pack_alu3_pure(op: u8, dst: RegId, lhs: RegId, rhs: RegId, is_64: bool, idx: u16) -> PackedOp {
    match (flat_gpr_slot(dst), flat_gpr_slot(lhs), flat_gpr_slot(rhs)) {
        (Some(ZERO_SLOT), Some(_), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
        (Some(rd), Some(rs1), Some(rs2)) => {
            PackedOp::new(op, if is_64 { PK_FLAG_IS64 } else { 0 }, rd, rs1, rs2, 0, idx, 0)
        }
        _ => PackedOp::ext(idx),
    }
}

#[inline(always)]
fn pack_alu3_flags(op: u8, dst: RegId, lhs: RegId, rhs: RegId, is_64: bool, idx: u16) -> PackedOp {
    match (flat_gpr_slot(dst), flat_gpr_slot(lhs), flat_gpr_slot(rhs)) {
        (Some(rd), Some(rs1), Some(rs2)) => {
            PackedOp::new(op, if is_64 { PK_FLAG_IS64 } else { 0 }, rd, rs1, rs2, 0, idx, 0)
        }
        _ => PackedOp::ext(idx),
    }
}

#[inline(always)]
fn pack_alu_imm_pure(op: u8, dst: RegId, lhs: RegId, imm: u64, is_64: bool, idx: u16) -> PackedOp {
    match (flat_gpr_slot(dst), flat_gpr_slot(lhs)) {
        (Some(ZERO_SLOT), Some(_)) => PackedOp::new(PK_NOP, 0, 0, 0, 0, 0, idx, 0),
        (Some(rd), Some(rs1)) => PackedOp::new(
            op,
            if is_64 { PK_FLAG_IS64 } else { 0 },
            rd,
            rs1,
            0,
            0,
            idx,
            imm,
        ),
        _ => PackedOp::ext(idx),
    }
}

#[inline(always)]
fn pack_alu_imm_flags(op: u8, dst: RegId, lhs: RegId, imm: u64, is_64: bool, idx: u16) -> PackedOp {
    match (flat_gpr_slot(dst), flat_gpr_slot(lhs)) {
        (Some(rd), Some(rs1)) => PackedOp::new(
            op,
            if is_64 { PK_FLAG_IS64 } else { 0 },
            rd,
            rs1,
            0,
            0,
            idx,
            imm,
        ),
        _ => PackedOp::ext(idx),
    }
}

#[inline(always)]
fn pack_fp3(op: u8, dst: RegId, lhs: RegId, rhs: RegId, is_64: bool, idx: u16) -> PackedOp {
    if is_fp_reg_id(dst) && is_fp_reg_id(lhs) && is_fp_reg_id(rhs) {
        PackedOp::new(
            op,
            if is_64 { PK_FLAG_IS64 } else { 0 },
            dst - FP_BASE,
            lhs - FP_BASE,
            rhs - FP_BASE,
            0,
            idx,
            0,
        )
    } else {
        PackedOp::ext(idx)
    }
}

#[inline(always)]
fn pack_fp2(op: u8, dst: RegId, src: RegId, extra: u8, is_64: bool, idx: u16) -> PackedOp {
    if is_fp_reg_id(dst) && is_fp_reg_id(src) {
        PackedOp::new(
            op,
            extra | if is_64 { PK_FLAG_IS64 } else { 0 },
            dst - FP_BASE,
            src - FP_BASE,
            0,
            0,
            idx,
            0,
        )
    } else {
        PackedOp::ext(idx)
    }
}

/// Thread-safe L2 block cache shared across multiple `IrInterpreter` vCPUs.
///
/// Removed or overwritten `Arc<CachedBlock>` entries are moved into `retired`
/// (dropped only when `SharedBlockCache` drops) after bumping `epoch` (`Release`),
/// guaranteeing lock-free [`BlockLinks`] pointers never dangle.
pub struct SharedBlockCache {
    inner: RwLock<HashMap<u64, Arc<CachedBlock>, FxBuildHasher>>,
    retired: Mutex<Vec<Arc<CachedBlock>>>,
    epoch: AtomicU64,
    hle_table: RwLock<HashMap<u64, BclHleEntry, FxBuildHasher>>,
    has_hle: AtomicBool,
    hle_stats: Arc<BclHleStats>,
}

impl Default for SharedBlockCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedBlockCache {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(HashMap::with_hasher(FxBuildHasher)),
            retired: Mutex::new(Vec::new()),
            epoch: AtomicU64::new(0),
            hle_table: RwLock::new(HashMap::with_hasher(FxBuildHasher)),
            has_hle: AtomicBool::new(false),
            hle_stats: Arc::new(BclHleStats::new()),
        }
    }

    /// Register (or update) a standard `.NET BCL` native HLE hook at `guest_pc`.
    /// Evicts any previously cached block at `guest_pc` and bumps `epoch` so every vCPU's
    /// L1 cache picks up the HLE-instrumented `CachedBlock` on next dispatch.
    pub fn register_hle(&self, guest_pc: u64, entry: BclHleEntry) {
        {
            let mut tbl = self.hle_table.write().unwrap_or_else(|e| e.into_inner());
            tbl.insert(guest_pc, entry);
            self.has_hle.store(true, Ordering::Release);
        }
        let mut map = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = map.remove(&guest_pc) {
            let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            retired.push(old);
        }
        self.epoch.fetch_add(1, Ordering::Release);
    }

    /// Look up a registered `.NET BCL` HLE entry at `guest_pc`.
    #[inline]
    pub fn lookup_hle(&self, guest_pc: u64) -> Option<BclHleEntry> {
        if !self.has_hle.load(Ordering::Acquire) {
            return None;
        }
        let tbl = self.hle_table.read().unwrap_or_else(|e| e.into_inner());
        tbl.get(&guest_pc).copied()
    }

    /// Snapshot all registered `(guest_pc, BclHleEntry)` pairs (for JIT cache population).
    pub fn all_hle_entries(&self) -> Vec<(u64, BclHleEntry)> {
        if !self.has_hle.load(Ordering::Acquire) {
            return Vec::new();
        }
        let tbl = self.hle_table.read().unwrap_or_else(|e| e.into_inner());
        tbl.iter().map(|(&pc, &e)| (pc, e)).collect()
    }

    #[inline]
    pub fn hle_stats(&self) -> &Arc<BclHleStats> {
        &self.hle_stats
    }

    #[inline]
    pub fn hle_hits(&self) -> u64 {
        self.hle_stats.hits()
    }

    #[inline]
    pub fn hle_fallbacks(&self) -> u64 {
        self.hle_stats.fallbacks()
    }

    #[inline(always)]
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Acquire)
    }

    #[inline(always)]
    fn epoch_ptr(&self) -> *const AtomicU64 {
        &self.epoch as *const AtomicU64
    }

    #[inline]
    pub fn get(&self, pc: u64) -> Option<Arc<IrBlock>> {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        map.get(&pc).map(|cb| Arc::new(cb.ir.clone()))
    }

    #[inline]
    pub fn get_cached(&self, pc: u64) -> Option<Arc<CachedBlock>> {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        map.get(&pc).cloned()
    }

    #[inline]
    fn get_cached_ptr(&self, pc: u64) -> Option<*const CachedBlock> {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Any block present in `inner` stays alive in `inner` or `retired`
        // until `&self` (the owning `SharedBlockCache`) is dropped.
        map.get(&pc).map(Arc::as_ptr)
    }

    pub fn insert(&self, pc: u64, block: Arc<IrBlock>) {
        let ir = Arc::try_unwrap(block).unwrap_or_else(|b| (*b).clone());
        let _ = self.insert_cached(pc, ir);
    }

    pub fn insert_cached(&self, pc: u64, block: IrBlock) -> Arc<CachedBlock> {
        let hle = if self.has_hle.load(Ordering::Acquire) {
            let tbl = self.hle_table.read().unwrap_or_else(|e| e.into_inner());
            tbl.get(&pc).copied()
        } else {
            None
        };
        let cached = Arc::new(CachedBlock::new_with_hle(block, hle));
        let mut map = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = map.insert(pc, Arc::clone(&cached)) {
            let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            retired.push(old);
        }
        cached
    }

    pub fn invalidate_all(&self) {
        let mut map = self.inner.write().unwrap_or_else(|e| e.into_inner());
        // Bump epoch FIRST (Release) so readers stop following cached links immediately.
        self.epoch.fetch_add(1, Ordering::Release);
        if !map.is_empty() {
            let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            retired.extend(map.drain().map(|(_, v)| v));
        }
    }

    pub fn invalidate_range(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        let mut map = self.inner.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<u64> = map
            .iter()
            .filter_map(|(&k, blk)| {
                if blk.ir.start_pc < end && blk.ir.end_pc > start {
                    Some(k)
                } else {
                    None
                }
            })
            .collect();
        if !keys.is_empty() {
            // Bump epoch FIRST (Release) before moving evicted blocks into `retired`.
            self.epoch.fetch_add(1, Ordering::Release);
            let mut retired = self.retired.lock().unwrap_or_else(|e| e.into_inner());
            for k in keys {
                if let Some(old) = map.remove(&k) {
                    retired.push(old);
                }
            }
        }
    }

    pub fn contains_key(&self, pc: u64) -> bool {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        map.contains_key(&pc)
    }

    pub fn is_empty(&self) -> bool {
        let map = self.inner.read().unwrap_or_else(|e| e.into_inner());
        map.is_empty()
    }
}

#[derive(Copy, Clone)]
struct L1BlockEntry {
    pc: u64,
    ptr: *const CachedBlock,
}

// SAFETY: Every non-null `ptr` in `L1BlockEntry` references a `CachedBlock` owned by
// `IrInterpreter::shared` (`SharedBlockCache::{inner, retired}`), which is `Send + Sync`
// and lives at least as long as `IrInterpreter`.
unsafe impl Send for L1BlockEntry {}

impl L1BlockEntry {
    #[inline]
    const fn empty() -> Self {
        Self {
            pc: L1_INVALID_PC,
            ptr: std::ptr::null(),
        }
    }
}

#[inline(always)]
fn l1_index(pc: u64) -> usize {
    ((pc >> 2) as usize) & L1_CACHE_MASK
}

/// Cached flat-arena pointers hoisted once per interpreter run for O(1) lock-free memory access
/// (zero TLB lookup, zero `RwLock`, zero `RWX`/`MAP_JIT` — 100% iOS No-JIT safe).
///
/// `guest_base` is `0` on Wave 1 zero-based arenas (folded away completely by LLVM when
/// constructed via [`FlatArenaView::new_zero_based`]) and ready for Wave 2 high-base
/// Win64X64 flat-arena windows via [`FlatArenaView::from_raw_ptrs_with_base`].
#[derive(Copy, Clone)]
pub struct FlatArenaView {
    pub mem_base: *mut u8,
    pub perm_base: *const u8,
    pub arena_size: u64,
    pub guest_base: u64,
}

impl FlatArenaView {
    #[inline(always)]
    pub fn from_mem(mem: &GuestMemory) -> Self {
        Self::from_raw_ptrs(mem.flat_arena_ptrs())
    }

    #[inline(always)]
    pub fn from_raw_ptrs(ptrs: (*mut u8, *const u8, u64)) -> Self {
        let (mem_base, perm_base, arena_size) = ptrs;
        Self::from_raw_ptrs_with_base(mem_base, perm_base, arena_size, 0)
    }

    /// Construct a zero-based `FlatArenaView` (`guest_base = 0` compile-time constant) so
    /// hot ARM64 / Wave 1 paths pay zero extra instructions for `arena_offset`.
    #[inline(always)]
    pub const fn new_zero_based(mem_base: *mut u8, perm_base: *const u8, arena_size: u64) -> Self {
        Self {
            mem_base,
            perm_base,
            arena_size,
            guest_base: 0,
        }
    }

    /// Construct a `FlatArenaView` covering `[guest_base, guest_base + arena_size)` where
    /// `guest_base` is 4 KiB page-aligned. Disables the view if pointers are null, size is 0,
    /// `guest_base` is misaligned, or `guest_base + arena_size` overflows.
    #[inline(always)]
    pub fn from_raw_ptrs_with_base(
        mem_base: *mut u8,
        perm_base: *const u8,
        arena_size: u64,
        guest_base: u64,
    ) -> Self {
        if mem_base.is_null()
            || perm_base.is_null()
            || arena_size == 0
            || (guest_base & PAGE_MASK) != 0
            || guest_base.checked_add(arena_size).is_none()
        {
            Self {
                mem_base: std::ptr::null_mut(),
                perm_base: std::ptr::null(),
                arena_size: 0,
                guest_base: 0,
            }
        } else {
            Self {
                mem_base,
                perm_base,
                arena_size,
                guest_base,
            }
        }
    }

    /// Translate guest effective address `ea` into a flat-arena byte offset.
    /// Folds to `ea` with zero instructions whenever `self.guest_base == 0` is constant.
    #[inline(always)]
    pub fn arena_offset(self, ea: u64) -> u64 {
        ea.wrapping_sub(self.guest_base)
    }

    #[inline(always)]
    fn perm_byte_off(self, off: u64) -> u8 {
        // SAFETY: Caller verified `off < self.arena_size`. `perm_base` points to
        // `arena_size / 4096` `AtomicU8` bytes valid for the lifetime of the arena.
        unsafe {
            (*(self.perm_base.add((off >> 12) as usize) as *const AtomicU8))
                .load(Ordering::Relaxed)
        }
    }

    #[inline(always)]
    pub fn read_u8(self, ea: u64) -> Option<u8> {
        let off = self.arena_offset(ea);
        if off < self.arena_size && (self.perm_byte_off(off) & 1) != 0 {
            Some(unsafe { *self.mem_base.add(off as usize) })
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_u16(self, ea: u64) -> Option<u16> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 2)
            && (self.perm_byte_off(off) & 1) != 0
        {
            Some(u16::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off as usize) as *const u16)
            }))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_u32(self, ea: u64) -> Option<u32> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 4)
            && (self.perm_byte_off(off) & 1) != 0
        {
            Some(u32::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off as usize) as *const u32)
            }))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_u64(self, ea: u64) -> Option<u64> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 8)
            && (self.perm_byte_off(off) & 1) != 0
        {
            Some(u64::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off as usize) as *const u64)
            }))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_u128(self, ea: u64) -> Option<u128> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 16)
            && (self.perm_byte_off(off) & 1) != 0
        {
            Some(u128::from_le(unsafe {
                std::ptr::read_unaligned(self.mem_base.add(off as usize) as *const u128)
            }))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_pair_u64(self, ea: u64) -> Option<(u64, u64)> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 16)
            && (self.perm_byte_off(off) & 1) != 0
        {
            let p = unsafe { self.mem_base.add(off as usize) as *const u64 };
            Some((
                u64::from_le(unsafe { std::ptr::read_unaligned(p) }),
                u64::from_le(unsafe { std::ptr::read_unaligned(p.add(1)) }),
            ))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn read_pair_u32(self, ea: u64) -> Option<(u64, u64)> {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 8)
            && (self.perm_byte_off(off) & 1) != 0
        {
            let p = unsafe { self.mem_base.add(off as usize) as *const u32 };
            Some((
                u32::from_le(unsafe { std::ptr::read_unaligned(p) }) as u64,
                u32::from_le(unsafe { std::ptr::read_unaligned(p.add(1)) }) as u64,
            ))
        } else {
            None
        }
    }

    #[inline(always)]
    pub fn write_u8(self, ea: u64, val: u8) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size && (self.perm_byte_off(off) & 2) != 0 {
            unsafe { *self.mem_base.add(off as usize) = val };
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_u16(self, ea: u64, val: u16) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 2)
            && (self.perm_byte_off(off) & 2) != 0
        {
            unsafe {
                std::ptr::write_unaligned(
                    self.mem_base.add(off as usize) as *mut u16,
                    val.to_le(),
                );
            }
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_u32(self, ea: u64, val: u32) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 4)
            && (self.perm_byte_off(off) & 2) != 0
        {
            unsafe {
                std::ptr::write_unaligned(
                    self.mem_base.add(off as usize) as *mut u32,
                    val.to_le(),
                );
            }
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_u64(self, ea: u64, val: u64) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 8)
            && (self.perm_byte_off(off) & 2) != 0
        {
            unsafe {
                std::ptr::write_unaligned(
                    self.mem_base.add(off as usize) as *mut u64,
                    val.to_le(),
                );
            }
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_u128(self, ea: u64, val: u128) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 16)
            && (self.perm_byte_off(off) & 2) != 0
        {
            unsafe {
                std::ptr::write_unaligned(
                    self.mem_base.add(off as usize) as *mut u128,
                    val.to_le(),
                );
            }
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_pair_u64(self, ea: u64, v1: u64, v2: u64) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 16)
            && (self.perm_byte_off(off) & 2) != 0
        {
            let p = unsafe { self.mem_base.add(off as usize) as *mut u64 };
            unsafe {
                std::ptr::write_unaligned(p, v1.to_le());
                std::ptr::write_unaligned(p.add(1), v2.to_le());
            }
            true
        } else {
            false
        }
    }

    #[inline(always)]
    pub fn write_pair_u32(self, ea: u64, v1: u32, v2: u32) -> bool {
        let off = self.arena_offset(ea);
        if off < self.arena_size
            && (off & PAGE_MASK) <= (PAGE_SIZE - 8)
            && (self.perm_byte_off(off) & 2) != 0
        {
            let p = unsafe { self.mem_base.add(off as usize) as *mut u32 };
            unsafe {
                std::ptr::write_unaligned(p, v1.to_le());
                std::ptr::write_unaligned(p.add(1), v2.to_le());
            }
            true
        } else {
            false
        }
    }
}

#[inline]
fn sync_cpu_to_jit_frame(cpu: &IrCpuState, frame: &mut JitCpuFrame) {
    frame.gpr = cpu.gpr;
    frame.vec = cpu.vec;
    frame.tmp = cpu.tmp;
    frame.pc = cpu.pc;
    frame.nzcv = cpu.nzcv;
    frame.fpcr = cpu.fpcr;
    frame.fpsr = cpu.fpsr;
    frame.tpidr_el0 = cpu.tpidr_el0;
    frame.tpidrro_el0 = cpu.tpidrro_el0;
    frame.retired = cpu.retired;
}

#[inline]
fn sync_jit_frame_to_cpu(frame: &JitCpuFrame, cpu: &mut IrCpuState) {
    cpu.gpr = frame.gpr;
    cpu.vec = frame.vec;
    cpu.tmp = frame.tmp;
    cpu.pc = frame.pc;
    cpu.nzcv = frame.nzcv;
    cpu.fpcr = frame.fpcr;
    cpu.fpsr = frame.fpsr;
    cpu.tpidr_el0 = frame.tpidr_el0;
    cpu.tpidrro_el0 = frame.tpidrro_el0;
    cpu.retired = frame.retired;
}

#[cfg(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
))]
mod interp_jit_bridge {
    use std::ffi::c_void;
    use std::sync::atomic::AtomicI32;

    use super::{
        GuestMemory, JitCpuFrame, JitHelpers, JitTlbSlot, JitTlbState, SharedJitCache, PAGE_MASK,
        TLB_ENTRIES, TLB_INVALID_TAG,
    };

    const JIT_TLB_MASK: usize = TLB_ENTRIES - 1;

    #[inline]
    fn tlb_index(addr: u64) -> usize {
        ((addr >> 12) as usize) & JIT_TLB_MASK
    }

    extern "C" fn helper_mem_read_slow(
        mem: *mut c_void,
        addr: u64,
        width: u32,
        signed: u32,
        out: *mut u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let res = match width {
            1 => mem.read_u8(addr).map(|v| {
                if signed != 0 {
                    (v as i8 as i64) as u64
                } else {
                    v as u64
                }
            }),
            2 => mem.read_u16(addr).map(|v| {
                if signed != 0 {
                    (v as i16 as i64) as u64
                } else {
                    v as u64
                }
            }),
            4 => mem.read_u32(addr).map(|v| {
                if signed != 0 {
                    (v as i32 as i64) as u64
                } else {
                    v as u64
                }
            }),
            8 => mem.read_u64(addr),
            _ => return 0,
        };
        match res {
            Ok(v) => {
                unsafe { *out = v };
                1
            }
            Err(_) => 0,
        }
    }

    extern "C" fn helper_mem_write_slow(
        mem: *mut c_void,
        addr: u64,
        width: u32,
        val: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let res = match width {
            1 => mem.write_u8(addr, val as u8),
            2 => mem.write_u16(addr, val as u16),
            4 => mem.write_u32(addr, val as u32),
            8 => mem.write_u64(addr, val),
            _ => return 0,
        };
        if res.is_ok() {
            1
        } else {
            0
        }
    }

    extern "C" fn helper_mem_read_u128_slow(
        mem: *mut c_void,
        addr: u64,
        out: *mut u128,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        match mem.read_u128(addr) {
            Ok(v) => {
                unsafe { *out = v };
                1
            }
            Err(_) => 0,
        }
    }

    extern "C" fn helper_mem_write_u128_slow(
        mem: *mut c_void,
        addr: u64,
        val_lo: u64,
        val_hi: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let val = (val_lo as u128) | ((val_hi as u128) << 64);
        if mem.write_u128(addr, val).is_ok() {
            1
        } else {
            0
        }
    }

    extern "C" fn helper_tlb_fill_rd(
        mem: *mut c_void,
        tlb: *mut c_void,
        addr: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let tlb = unsafe { &mut *(tlb as *mut JitTlbState) };
        tlb.sync_epoch(mem);
        let page_base = addr & !PAGE_MASK;
        let Some(page) = mem.lookup_page(page_base) else {
            return 0;
        };
        let perm = page.perm();
        if !perm.can_read() {
            return 0;
        }
        let idx = tlb_index(addr);
        let ptr = page.as_ptr();
        tlb.slots[idx] = JitTlbSlot {
            tag_rd: page_base,
            tag_wr: if perm.can_write() {
                page_base
            } else {
                TLB_INVALID_TAG
            },
            page_ptr: ptr,
            _pad: 0,
        };
        tlb.pins[idx] = Some(page);
        1
    }

    extern "C" fn helper_tlb_fill_wr(
        mem: *mut c_void,
        tlb: *mut c_void,
        addr: u64,
    ) -> i32 {
        let mem = unsafe { &*(mem as *const GuestMemory) };
        let tlb = unsafe { &mut *(tlb as *mut JitTlbState) };
        tlb.sync_epoch(mem);
        let page_base = addr & !PAGE_MASK;
        let Some(page) = mem.lookup_page(page_base) else {
            return 0;
        };
        let perm = page.perm();
        if !perm.can_write() {
            return 0;
        }
        let idx = tlb_index(addr);
        let ptr = page.as_ptr();
        tlb.slots[idx] = JitTlbSlot {
            tag_rd: if perm.can_read() {
                page_base
            } else {
                TLB_INVALID_TAG
            },
            tag_wr: page_base,
            page_ptr: ptr,
            _pad: 0,
        };
        tlb.pins[idx] = Some(page);
        1
    }

    static INTERP_JIT_HELPERS: JitHelpers = JitHelpers {
        mem_read_slow: helper_mem_read_slow,
        mem_write_slow: helper_mem_write_slow,
        mem_read_u128_slow: helper_mem_read_u128_slow,
        mem_write_u128_slow: helper_mem_write_u128_slow,
        tlb_fill_rd: helper_tlb_fill_rd,
        tlb_fill_wr: helper_tlb_fill_wr,
    };

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn exec_jit_frame(
        jc: &SharedJitCache,
        jtlb: &mut JitTlbState,
        frame: &mut JitCpuFrame,
        mem: &GuestMemory,
        entry_ptr: *const u8,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget_limit: u64,
        safepoint_ptr: Option<*const AtomicI32>,
    ) -> u32 {
        jtlb.sync_epoch(mem);
        let (flat_mem_base, flat_perm_base, flat_arena_size) = mem.flat_arena_ptrs();
        frame.flat_mem_base = flat_mem_base;
        frame.flat_perm_base = flat_perm_base;
        frame.flat_arena_size = flat_arena_size;
        frame.flat_guest_base = 0;
        let tlb_slots_ptr = jtlb.slots.as_mut_ptr();
        let tlb_state_ptr = (jtlb as *mut JitTlbState).cast::<c_void>();
        let mem_ctx = (mem as *const GuestMemory as *mut GuestMemory).cast::<c_void>();
        jc.run_jit_frame_custom(
            frame,
            tlb_slots_ptr,
            tlb_state_ptr,
            &INTERP_JIT_HELPERS,
            mem_ctx,
            entry_ptr,
            sentinel_ret_pc,
            stub_range,
            budget_limit,
            safepoint_ptr,
        )
    }

    pub fn describe_jit_fault(
        mem: &GuestMemory,
        pc: u64,
        addr: u64,
        is_write: bool,
    ) -> String {
        let detail = if is_write {
            mem.write_u8(addr, 0).err()
        } else {
            mem.read_u8(addr).err()
        };
        match detail {
            Some(msg) => msg,
            None => format!(
                "{} fault at pc={pc:#x} addr={addr:#x}",
                if is_write { "write" } else { "read" }
            ),
        }
    }
}

#[cfg(not(all(
    target_arch = "aarch64",
    any(target_os = "macos", target_os = "linux", target_os = "android")
)))]
mod interp_jit_bridge {
    use std::sync::atomic::AtomicI32;

    use super::{GuestMemory, JitCpuFrame, JitTlbState, SharedJitCache};

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn exec_jit_frame(
        _jc: &SharedJitCache,
        _jtlb: &mut JitTlbState,
        _frame: &mut JitCpuFrame,
        _mem: &GuestMemory,
        _entry_ptr: *const u8,
        _sentinel_ret_pc: u64,
        _stub_range: (u64, u64),
        _budget_limit: u64,
        _safepoint_ptr: Option<*const AtomicI32>,
    ) -> u32 {
        0
    }

    pub fn describe_jit_fault(
        _mem: &GuestMemory,
        pc: u64,
        addr: u64,
        is_write: bool,
    ) -> String {
        format!(
            "{} fault at pc={pc:#x} addr={addr:#x}",
            if is_write { "write" } else { "read" }
        )
    }
}

use interp_jit_bridge::{describe_jit_fault, exec_jit_frame};

/// Optional instruction/block profile counters (zero overhead when `None`).
#[derive(Default, Debug)]
pub struct IrBlockProfile {
    pub pc_hits: HashMap<u64, u64, FxBuildHasher>,
    pub lr_hits: HashMap<u64, u64, FxBuildHasher>,
    pub interp_pc_hits: HashMap<u64, u64, FxBuildHasher>,
    pub interp_lr_hits: HashMap<u64, u64, FxBuildHasher>,
    pub jit_samples: u64,
    pub interp_blocks: u64,
    pub interp_insns: u64,
    pub total_insns: u64,
}

/// Single unified block-cached `WireIR` interpreter (100% pure safe Rust, iOS No-JIT safe).
pub struct IrInterpreter {
    shared: Arc<SharedBlockCache>,
    l1: Box<[L1BlockEntry; L1_CACHE_SIZE]>,
    l1_epoch: u64,
    tlb: TlbCache,
    safepoint: Option<Arc<VcpuSafepoint>>,
    safepoint_masked: bool,
    jit_cache: Option<Arc<SharedJitCache>>,
    jit_tlb: Option<JitTlbState>,
    jit_frame: JitCpuFrame,
    profile: Option<Box<IrBlockProfile>>,
    profile_stride: u64,
    profile_countdown: u64,
}

impl Default for IrInterpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl IrInterpreter {
    pub fn new() -> Self {
        Self::with_shared_cache(Arc::new(SharedBlockCache::new()))
    }

    pub fn with_shared_cache(shared: Arc<SharedBlockCache>) -> Self {
        let l1_epoch = shared.epoch();
        let vec: Vec<L1BlockEntry> = (0..L1_CACHE_SIZE).map(|_| L1BlockEntry::empty()).collect();
        let l1: Box<[L1BlockEntry; L1_CACHE_SIZE]> = vec
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("L1 block cache size matches");
        Self {
            shared,
            l1,
            l1_epoch,
            tlb: TlbCache::new(),
            safepoint: None,
            safepoint_masked: false,
            jit_cache: None,
            jit_tlb: None,
            jit_frame: JitCpuFrame::zeroed(),
            profile: None,
            profile_stride: 0,
            profile_countdown: 0,
        }
    }

    /// Enable opt-in block/sample profiling with the given JIT sampling stride (in guest insns).
    /// Passing `0` disables profiling and frees its tables.
    pub fn set_profile_stride(&mut self, stride: u64) {
        if stride == 0 {
            self.profile = None;
            self.profile_stride = 0;
            self.profile_countdown = 0;
        } else {
            self.profile = Some(Box::new(IrBlockProfile::default()));
            self.profile_stride = stride;
            self.profile_countdown = stride;
        }
    }

    pub fn profile_stats(&self) -> Option<&IrBlockProfile> {
        self.profile.as_deref()
    }

    #[inline]
    pub fn set_jit_enabled(&mut self, enabled: bool) -> bool {
        if !enabled {
            self.jit_cache = None;
            self.jit_tlb = None;
            return false;
        }
        if !SharedJitCache::is_supported() {
            return false;
        }
        if self.jit_cache.is_none() {
            self.jit_cache = Some(Arc::new(SharedJitCache::new()));
            self.jit_tlb = Some(JitTlbState::new());
        }
        true
    }

    #[inline]
    pub fn set_jit_cache(&mut self, cache: Option<Arc<SharedJitCache>>) -> bool {
        match cache {
            Some(c) if SharedJitCache::is_supported() => {
                self.jit_cache = Some(c);
                if self.jit_tlb.is_none() {
                    self.jit_tlb = Some(JitTlbState::new());
                }
                true
            }
            _ => {
                self.jit_cache = None;
                self.jit_tlb = None;
                false
            }
        }
    }

    #[inline]
    pub fn jit_enabled(&self) -> bool {
        self.jit_cache.is_some()
    }

    #[inline]
    pub fn jit_cache(&self) -> Option<&Arc<SharedJitCache>> {
        self.jit_cache.as_ref()
    }

    /// Populate per-thread inline TLS fast-path metadata on the active `JitCpuFrame`.
    /// When `tls_row_ptr` is null, `tls_inline_keys` is forced to `0` so native fast stubs
    /// always fall back to the host stub path.
    #[inline]
    pub fn set_jit_tls(
        &mut self,
        tls_row_ptr: *const AtomicU64,
        tls_inline_keys: usize,
        guest_tid: u64,
    ) {
        self.jit_frame.tls_row_ptr = tls_row_ptr;
        self.jit_frame.tls_inline_keys = if tls_row_ptr.is_null() {
            0
        } else {
            tls_inline_keys as u64
        };
        self.jit_frame.guest_tid = guest_tid;
    }

    #[inline]
    pub fn set_safepoint(&mut self, safepoint: Option<Arc<VcpuSafepoint>>) {
        self.safepoint = safepoint;
    }

    #[inline]
    pub fn set_safepoint_masked(&mut self, masked: bool) {
        self.safepoint_masked = masked;
    }

    #[inline]
    pub fn safepoint_masked(&self) -> bool {
        self.safepoint_masked
    }

    #[inline]
    pub fn shared_cache(&self) -> &Arc<SharedBlockCache> {
        &self.shared
    }

    fn clear_l1(&mut self) {
        self.l1.fill(L1BlockEntry::empty());
    }

    #[inline]
    fn sync_l1_epoch(&mut self) {
        let cur = self.shared.epoch();
        if cur != self.l1_epoch {
            self.clear_l1();
            self.l1_epoch = cur;
        }
    }

    pub fn invalidate_all(&mut self) {
        self.shared.invalidate_all();
        self.clear_l1();
        self.l1_epoch = self.shared.epoch();
        if let Some(ref jc) = self.jit_cache {
            jc.invalidate_all();
        }
    }

    pub fn invalidate_range(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.shared.invalidate_range(start, len);
        if let Some(ref jc) = self.jit_cache {
            jc.invalidate_range(start, len);
        }
        let end = start.saturating_add(len);
        for e in self.l1.iter_mut() {
            if e.pc != L1_INVALID_PC && !e.ptr.is_null() {
                // SAFETY: `e.ptr` remains valid in `SharedBlockCache::{inner, retired}`.
                let blk = unsafe { &*e.ptr };
                if blk.ir.start_pc < end && blk.ir.end_pc > start {
                    *e = L1BlockEntry::empty();
                }
            }
        }
        self.l1_epoch = self.shared.epoch();
    }

    #[cold]
    #[inline(never)]
    fn fill_l1_block<L: BlockLifter>(
        &mut self,
        lifter: &mut L,
        mem: &GuestMemory,
        idx: usize,
        pc: u64,
    ) -> Result<*const CachedBlock, String> {
        self.sync_l1_epoch();
        let ptr = match self.shared.get_cached_ptr(pc) {
            Some(p) => p,
            None => {
                let lifted = lifter.lift_block(mem, pc)?;
                let arc = self.shared.insert_cached(pc, lifted);
                Arc::as_ptr(&arc)
            }
        };
        self.l1[idx] = L1BlockEntry { pc, ptr };
        Ok(ptr)
    }

    #[inline(always)]
    fn lookup_l1(&self, pc: u64) -> Option<*const CachedBlock> {
        let idx = l1_index(pc);
        // SAFETY: `l1_index` masks with `L1_CACHE_MASK == L1_CACHE_SIZE - 1`.
        let entry = unsafe { *self.l1.get_unchecked(idx) };
        if entry.pc == pc {
            Some(entry.ptr)
        } else {
            None
        }
    }

    #[inline(always)]
    fn resolve_block_ptr<L: BlockLifter>(
        &mut self,
        lifter: &mut L,
        mem: &GuestMemory,
        pc: u64,
    ) -> Result<*const CachedBlock, String> {
        let idx = l1_index(pc);
        // SAFETY: `l1_index` masks with `L1_CACHE_MASK == L1_CACHE_SIZE - 1`.
        let entry = unsafe { *self.l1.get_unchecked(idx) };
        if entry.pc == pc {
            return Ok(entry.ptr);
        }
        self.fill_l1_block(lifter, mem, idx, pc)
    }

    pub fn run<L: BlockLifter>(
        &mut self,
        lifter: &mut L,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget: u64,
    ) -> Result<IrOutcome, String> {
        self.run_with_fast_stubs(
            lifter,
            cpu,
            mem,
            sentinel_ret_pc,
            stub_range,
            budget,
            |_, _| false,
        )
    }

    /// Like `run`, but allows a caller-supplied zero-copy callback to service leaf host stubs
    /// directly on the active `JitCpuFrame` GPRs (`gpr[0]` return, resumes at `gpr[30]`) without
    /// syncing `vec`/`tmp`/sysregs or exiting the JIT frame loop.
    #[allow(clippy::too_many_arguments)]
    pub fn run_with_fast_stubs<L: BlockLifter, F>(
        &mut self,
        lifter: &mut L,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget: u64,
        mut fast_stub: F,
    ) -> Result<IrOutcome, String>
    where
        F: FnMut(u64, &mut [u64; 32]) -> bool,
    {
        self.tlb.sync_epoch(mem);
        self.sync_l1_epoch();

        let mut pc = cpu.pc;
        let mut steps = 0u64;
        let stub_lo = stub_range.0;
        let stub_len = stub_range.1.saturating_sub(stub_range.0);
        let has_stubs = stub_len > 0;
        let sp_arc = if self.safepoint_masked {
            None
        } else {
            self.safepoint.clone()
        };
        let sp = sp_arc.as_deref();

        // Tight dedicated No-JIT path (real iOS path + all non-JIT, non-profiled runs):
        // isolates hot register allocation completely from the JIT trampoline & profiler paths.
        if self.jit_cache.is_none() && self.profile.is_none() {
            return self.run_nojit_with_fast_stubs(
                lifter,
                cpu,
                mem,
                sentinel_ret_pc,
                stub_range,
                budget,
                sp,
                fast_stub,
            );
        }

        let arena = FlatArenaView::from_mem(mem);

        // Keep a cached pointer to the current block for lock-free 2-way direct chaining.
        // SAFETY: Every `CachedBlock` pointer returned by `SharedBlockCache` remains valid
        // in `inner` or `retired` until `self.shared` drops.
        let mut cur_ptr: *const CachedBlock = std::ptr::null();
        let mut cur_epoch = self.l1_epoch;
        let mut in_jit = false;
        let mut skip_hle_once = false;

        loop {
            if let Some(sp) = sp {
                let sig = sp.pending_signal_relaxed();
                if sig != 0 {
                    if in_jit {
                        sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                    } else {
                        cpu.pc = pc;
                    }
                    return Ok(IrOutcome::Safepoint(sig));
                }
            }
            if pc == sentinel_ret_pc {
                if in_jit {
                    sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                } else {
                    cpu.pc = pc;
                }
                return Ok(IrOutcome::Returned(cpu.gpr[0]));
            }
            if has_stubs && pc.wrapping_sub(stub_lo) < stub_len {
                if in_jit && fast_stub(pc, &mut self.jit_frame.gpr) {
                    pc = self.jit_frame.gpr[30];
                    cur_ptr = std::ptr::null();
                    continue;
                }
                if in_jit {
                    sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                } else {
                    cpu.pc = pc;
                }
                return Ok(IrOutcome::HostStub(pc));
            }
            if steps >= budget {
                if in_jit {
                    sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                } else {
                    cpu.pc = pc;
                }
                return Ok(IrOutcome::Budget);
            }

            // Optional native AArch64 JIT fast path (never entered on iOS or when disabled,
            // nor while an exclusive reservation is live).
            if self.jit_cache.is_some() && cpu.exclusive_addr.is_none() {
                let fast_entry = self.jit_cache.as_ref().and_then(|jc| jc.lookup_fast(pc));
                let entry = if fast_entry.is_some() {
                    fast_entry
                } else {
                    let block_ptr = match self.resolve_block_ptr(lifter, mem, pc) {
                        Ok(p) => p,
                        Err(e) => {
                            if in_jit {
                                sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                            } else {
                                cpu.pc = pc;
                            }
                            return Err(e);
                        }
                    };
                    let block_ref = unsafe { &*block_ptr };
                    self.jit_cache
                        .as_ref()
                        .and_then(|jc| jc.get_or_compile(&block_ref.ir))
                };
                if let (Some(entry_ptr), Some(ref jc), Some(ref mut jtlb)) =
                    (entry, &self.jit_cache, &mut self.jit_tlb)
                {
                    if !in_jit {
                        cpu.pc = pc;
                        sync_cpu_to_jit_frame(cpu, &mut self.jit_frame);
                        in_jit = true;
                    }
                    let remaining = budget.saturating_sub(steps);
                    let slice = if self.profile.is_some() {
                        remaining.min(self.profile_countdown.max(1))
                    } else {
                        remaining
                    };
                    let start_retired = self.jit_frame.retired;
                    let budget_limit = start_retired.saturating_add(slice);
                    let exit_code = exec_jit_frame(
                        jc,
                        jtlb,
                        &mut self.jit_frame,
                        mem,
                        entry_ptr,
                        sentinel_ret_pc,
                        stub_range,
                        budget_limit,
                        sp.map(|s| s.pending_ptr()),
                    );
                    let delta = self.jit_frame.retired.saturating_sub(start_retired);
                    steps = steps.saturating_add(delta);
                    pc = self.jit_frame.pc;
                    cur_ptr = std::ptr::null();
                    if let Some(ref mut prof) = self.profile {
                        prof.total_insns = prof.total_insns.saturating_add(delta);
                        if self.profile_countdown <= delta || exit_code == JIT_EXIT_BUDGET {
                            prof.jit_samples = prof.jit_samples.saturating_add(1);
                            *prof.pc_hits.entry(pc).or_insert(0) += 1;
                            *prof.lr_hits.entry(self.jit_frame.gpr[30]).or_insert(0) += 1;
                            self.profile_countdown = self.profile_stride;
                        } else {
                            self.profile_countdown = self.profile_countdown.saturating_sub(delta);
                        }
                    }
                    if exit_code == JIT_EXIT_FAULT {
                        sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                        return Err(describe_jit_fault(
                            mem,
                            self.jit_frame.fault_pc,
                            self.jit_frame.fault_addr,
                            self.jit_frame.fault_is_write != 0,
                        ));
                    }
                    if exit_code == JIT_EXIT_HOST_STUB {
                        if let Some(sp) = sp {
                            let sig = sp.pending_signal_relaxed();
                            if sig != 0 {
                                sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                                return Ok(IrOutcome::Safepoint(sig));
                            }
                        }
                        if has_stubs && fast_stub(pc, &mut self.jit_frame.gpr) {
                            pc = self.jit_frame.gpr[30];
                            cur_ptr = std::ptr::null();
                            continue;
                        }
                        sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                        return Ok(IrOutcome::HostStub(pc));
                    }
                    if exit_code == JIT_EXIT_SAFEPOINT {
                        sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                        let sig = sp.map(|s| s.pending_signal()).unwrap_or(0);
                        return Ok(IrOutcome::Safepoint(sig));
                    }
                    if exit_code == JIT_EXIT_BUDGET {
                        if steps >= budget {
                            sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                            return Ok(IrOutcome::Budget);
                        }
                        continue;
                    }
                    if exit_code == JIT_EXIT_HLE_FALLBACK {
                        sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                        in_jit = false;
                        skip_hle_once = true;
                    } else {
                        continue;
                    }
                }
            }

            if in_jit {
                sync_jit_frame_to_cpu(&self.jit_frame, cpu);
                in_jit = false;
            }

            if cur_ptr.is_null() {
                match self.resolve_block_ptr(lifter, mem, pc) {
                    Ok(p) => {
                        cur_ptr = p;
                        cur_epoch = self.l1_epoch;
                    }
                    Err(e) => {
                        cpu.pc = pc;
                        return Err(e);
                    }
                }
            }

            let block = unsafe { &*cur_ptr };
            let insn_count = block.ir.guest_insns.max(1) as u64;
            let allow_hle = !skip_hle_once;
            if skip_hle_once {
                if let Some(ref jc) = self.jit_cache {
                    let _ = jc.compile_hle_fallback_target(&block.ir);
                }
            }
            skip_hle_once = false;

            let ctrl = if !block.packed.is_empty() || !block.ir.ops.is_empty() {
                let mut env = PackedMemEnv {
                    mem,
                    tlb: &mut self.tlb,
                    hle_stats: Some(self.shared.hle_stats()),
                    allow_hle,
                    arena,
                };
                exec_packed_block_mem_hle(
                    cpu,
                    arena.mem_base,
                    arena.perm_base,
                    arena.arena_size,
                    block,
                    &mut env,
                )
            } else {
                Ok(OpControl::Continue)
            };
            match ctrl {
                Ok(OpControl::Continue) => {}
                Ok(OpControl::HleReturn(ret_pc)) => {
                    cpu.retired = cpu.retired.saturating_add(1);
                    steps = steps.saturating_add(1);
                    if let Some(ref mut prof) = self.profile {
                        prof.interp_blocks = prof.interp_blocks.saturating_add(1);
                        prof.interp_insns = prof.interp_insns.saturating_add(1);
                        prof.total_insns = prof.total_insns.saturating_add(1);
                    }
                    pc = ret_pc;
                    cur_ptr = std::ptr::null();
                    continue;
                }
                Ok(OpControl::Syscall(imm)) => {
                    cpu.retired = cpu.retired.saturating_add(insn_count);
                    cpu.pc = block.ir.end_pc;
                    return Ok(IrOutcome::Syscall(imm));
                }
                Ok(OpControl::HostCall(target)) => {
                    cpu.retired = cpu.retired.saturating_add(insn_count);
                    cpu.pc = pc;
                    return Ok(IrOutcome::HostStub(target));
                }
                Ok(OpControl::Trap(code)) => {
                    cpu.retired = cpu.retired.saturating_add(insn_count);
                    cpu.pc = pc;
                    return Ok(IrOutcome::Trap(code, pc));
                }
                Err(e) => {
                    cpu.pc = pc;
                    return Err(e);
                }
            }

            cpu.retired = cpu.retired.saturating_add(insn_count);
            steps = steps.saturating_add(insn_count);
            if let Some(ref mut prof) = self.profile {
                prof.interp_blocks = prof.interp_blocks.saturating_add(1);
                prof.interp_insns = prof.interp_insns.saturating_add(insn_count);
                prof.total_insns = prof.total_insns.saturating_add(insn_count);
                *prof.interp_pc_hits.entry(pc).or_insert(0) += insn_count;
                *prof.interp_lr_hits.entry(cpu.gpr[30]).or_insert(0) += insn_count;
            }

            let (next_pc, slot) = match eval_term_mem(cpu, mem, arena, &mut self.tlb, block.ir.term)
            {
                Ok(pair) => pair,
                Err(TermErr::HostStub(addr)) => {
                    cpu.pc = pc;
                    return Ok(IrOutcome::HostStub(addr));
                }
                Err(TermErr::Trap(code)) => {
                    cpu.pc = pc;
                    return Ok(IrOutcome::Trap(code, pc));
                }
                Err(TermErr::Fault(e)) => {
                    cpu.pc = pc;
                    return Err(e);
                }
            };

            pc = next_pc;

            // Fast 2-way direct block chaining (lock-free, epoch-validated).
            let live_epoch = self.shared.epoch();
            if live_epoch == cur_epoch {
                if next_pc == block.ir.start_pc {
                    continue;
                }
                if let Some(next_ptr) = block.links.lookup(cur_epoch, next_pc) {
                    cur_ptr = next_ptr;
                    continue;
                }
                // Check exit conditions before lifting/chaining the successor block.
                if next_pc == sentinel_ret_pc
                    || (has_stubs && next_pc.wrapping_sub(stub_lo) < stub_len)
                    || steps >= budget
                {
                    cur_ptr = std::ptr::null();
                    continue;
                }
                match self.resolve_block_ptr(lifter, mem, next_pc) {
                    Ok(next_ptr) => {
                        if self.l1_epoch == cur_epoch {
                            let link_slot = slot_for_term(&block.links, block.ir.term, slot, next_pc);
                            block.links.update_slot(link_slot, cur_epoch, next_pc, next_ptr);
                        } else {
                            cur_epoch = self.l1_epoch;
                        }
                        cur_ptr = next_ptr;
                    }
                    Err(e) => {
                        cpu.pc = next_pc;
                        return Err(e);
                    }
                }
            } else {
                self.clear_l1();
                self.l1_epoch = live_epoch;
                cur_epoch = live_epoch;
                cur_ptr = std::ptr::null();
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn run_nojit_with_fast_stubs<L: BlockLifter, F>(
        &mut self,
        lifter: &mut L,
        cpu: &mut IrCpuState,
        mem: &GuestMemory,
        sentinel_ret_pc: u64,
        stub_range: (u64, u64),
        budget: u64,
        sp: Option<&VcpuSafepoint>,
        fast_stub: F,
    ) -> Result<IrOutcome, String>
    where
        F: FnMut(u64, &mut [u64; 32]) -> bool,
    {
        let arena = FlatArenaView::from_mem(mem);
        let shared_arc = Arc::clone(&self.shared);
        let shared_epoch_ptr = shared_arc.epoch_ptr();
        let hle_stats_arc = Arc::clone(shared_arc.hle_stats());
        let sp_pending_ptr = sp
            .map(|s| s.pending_ptr())
            .unwrap_or(&ZERO_SAFEPOINT as *const AtomicI32);
        let initial_slice = budget.min(i64::MAX as u64) as i64;
        let cur_epoch = self.l1_epoch;

        let mut env = ChainMemEnv {
            interp: self,
            lifter,
            mem,
            shared: &shared_arc,
            hle_stats: &hle_stats_arc,
            fast_stub,
            arena,
            sentinel_ret_pc,
            stub_lo: stub_range.0,
            stub_len: stub_range.1.saturating_sub(stub_range.0),
            cur_epoch,
            shared_epoch_ptr,
            sp_pending_ptr,
            budget,
            total_steps: 0,
            start_steps_left: initial_slice,
            steps_left_scratch: initial_slice,
            outcome: None,
        };

        let start_pc = cpu.pc;
        let mut first_block = env.resolve_from_pc_cold(cpu, start_pc);
        if first_block.is_null() {
            return env.outcome.take().unwrap_or(Ok(IrOutcome::Budget));
        }
        if cpu.exclusive_addr.is_some() {
            first_block = env.run_exclusive_until_clear(cpu, first_block, false);
            if first_block.is_null() {
                return env.outcome.take().unwrap_or(Ok(IrOutcome::Budget));
            }
        }
        let steps_left = env.steps_left_scratch;
        run_packed_chain_mem_hle(
            cpu,
            arena.mem_base,
            arena.perm_base,
            arena.arena_size,
            first_block,
            steps_left,
            &mut env,
        );
        env.outcome.take().unwrap_or(Ok(IrOutcome::Budget))
    }
}

enum TermErr {
    HostStub(u64),
    Trap(u32),
    Fault(String),
}

#[inline(always)]
fn slot_for_term(links: &BlockLinks, term: BlockTerm, suggested: usize, next_pc: u64) -> usize {
    match term {
        BlockTerm::IndirectJump(_) | BlockTerm::Return(_) | BlockTerm::CallIndirect { .. } => {
            let p0 = links.pc0.load(Ordering::Acquire);
            if p0 == L1_INVALID_PC || p0 == next_pc {
                0
            } else {
                1
            }
        }
        _ => suggested,
    }
}

#[inline(always)]
fn eval_term_mem(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    arena: FlatArenaView,
    tlb: &mut TlbCache,
    term: BlockTerm,
) -> Result<(u64, usize), TermErr> {
    match term {
        BlockTerm::Fallthrough(next) | BlockTerm::Jump(next) => Ok((next, 0)),
        BlockTerm::BranchCond {
            cond,
            target,
            fallthrough,
        } => {
            if eval_cond(cpu.nzcv, cond) {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::BranchZero {
            reg,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let is_zero = cpu.read_gpr_sized(reg, is_64) == 0;
            if is_zero != nonzero {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::BranchBit {
            reg,
            bit,
            nonzero,
            target,
            fallthrough,
        } => {
            let set = ((cpu.read_gpr(reg) >> (bit & 63)) & 1) != 0;
            if set == nonzero {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::CmpBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            cond,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let (_, nzcv) = sub_flags(cpu.read_gpr(lhs), r, is_64);
            cpu.nzcv = nzcv;
            if eval_cond(nzcv, cond) {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::TstBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let nzcv = logic_flags(cpu.read_gpr(lhs) & r, is_64);
            cpu.nzcv = nzcv;
            let is_zero = (nzcv & NZCV_Z) != 0;
            if is_zero != nonzero {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::LoadBranchZero {
            reg,
            addr,
            offset,
            width,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            let fast_v = match width {
                Width::W64 => arena.read_u64(ea),
                Width::W32 => arena.read_u32(ea).map(|x| x as u64),
                Width::W16 => arena.read_u16(ea).map(|x| x as u64),
                Width::W8 => arena.read_u8(ea).map(|x| x as u64),
                Width::W128 => arena.read_u128(ea).map(|x| x as u64),
            };
            let v = match fast_v {
                Some(v) => v,
                None => mem_read_u64(tlb, mem, ea, width).map_err(TermErr::Fault)?,
            };
            cpu.write_gpr(reg, v, true);
            let check = if is_64 { v } else { v as u32 as u64 };
            if (check == 0) != nonzero {
                Ok((target, 0))
            } else {
                Ok((fallthrough, 1))
            }
        }
        BlockTerm::IndirectJump(reg) | BlockTerm::Return(reg) => Ok((cpu.read_gpr(reg), 2)),
        BlockTerm::CallDirect {
            target,
            ret_pc,
            link_reg,
        } => {
            cpu.write_gpr(link_reg, ret_pc, true);
            Ok((target, 0))
        }
        BlockTerm::CallIndirect {
            reg,
            ret_pc,
            link_reg,
        } => {
            let target = cpu.read_gpr(reg);
            cpu.write_gpr(link_reg, ret_pc, true);
            Ok((target, 2))
        }
        BlockTerm::HostStub(addr) => Err(TermErr::HostStub(addr)),
        BlockTerm::Trap(code) => Err(TermErr::Trap(code)),
    }
}

#[inline(always)]
fn exec_packed_pure(cpu: &mut IrCpuState, op: &PackedOp) {
    let hdr = op.hdr;
    let imm = op.imm;
    let flags = PackedOp::hdr_flags(hdr);
    let rd = PackedOp::hdr_rd(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let rs2 = PackedOp::hdr_rs2(hdr);
    let rs3 = PackedOp::hdr_rs3(hdr);
    match PackedOp::hdr_op(hdr) {
        PK_NOP => {}
        PK_MOV_IMM => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = imm;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_MOV_REG => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADD64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1].wrapping_add(regs[rs2]);
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADD_IMM64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1].wrapping_add(imm);
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUB64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1].wrapping_sub(regs[rs2]);
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUB_IMM64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1].wrapping_sub(imm);
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUBS_IMM64 => {
            let (res, nzcv) = sub_flags64(cpu.flat_regs()[rs1], imm);
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_XOR64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1] ^ regs[rs2];
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_AND64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1] & regs[rs2];
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_OR64 => {
            let regs = cpu.flat_regs_mut();
            regs[rd] = regs[rs1] | regs[rs2];
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADD => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1].wrapping_add(regs[rs2]);
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADD_IMM => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1].wrapping_add(imm);
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUB => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1].wrapping_sub(regs[rs2]);
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUB_IMM => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1].wrapping_sub(imm);
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADDS => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                add_with_carry(regs[rs1], regs[rs2], 0, is_64)
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ADDS_IMM => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                add_with_carry(regs[rs1], imm, 0, is_64)
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUBS => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                sub_flags(regs[rs1], regs[rs2], is_64)
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SUBS_IMM => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                sub_flags(regs[rs1], imm, is_64)
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_AND => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] & regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_AND_IMM => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] & imm;
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ANDS => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                let raw = regs[rs1] & regs[rs2];
                let res = if is_64 { raw } else { raw as u32 as u64 };
                (res, logic_flags(res, is_64))
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ANDS_IMM => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let (res, nzcv) = {
                let regs = cpu.flat_regs();
                let raw = regs[rs1] & imm;
                let res = if is_64 { raw } else { raw as u32 as u64 };
                (res, logic_flags(res, is_64))
            };
            cpu.nzcv = nzcv;
            let regs = cpu.flat_regs_mut();
            regs[rd] = res;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_OR => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] | regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_OR_IMM => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] | imm;
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_XOR => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] ^ regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_XOR_IMM => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1] ^ imm;
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_LSL => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            let r = regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                l << (r & 63)
            } else {
                ((l as u32) << (r & 31)) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_LSL_IMM => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                l << (imm & 63)
            } else {
                ((l as u32) << (imm & 31)) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_LSR => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            let r = regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                l >> (r & 63)
            } else {
                ((l as u32) >> (r & 31)) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_LSR_IMM => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                l >> (imm & 63)
            } else {
                ((l as u32) >> (imm & 31)) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ASR => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            let r = regs[rs2];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                ((l as i64) >> (r & 63)) as u64
            } else {
                (((l as u32 as i32) >> (r & 31)) as u32) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ASR_IMM => {
            let regs = cpu.flat_regs_mut();
            let l = regs[rs1];
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                ((l as i64) >> (imm & 63)) as u64
            } else {
                (((l as u32 as i32) >> (imm & 31)) as u32) as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_MUL => {
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1].wrapping_mul(regs[rs2]);
            regs[rd] = if (flags & PK_FLAG_IS64) != 0 {
                v
            } else {
                v as u32 as u64
            };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_CSET => {
            let cond = Cond::from_u8(flags);
            let v = u64::from(eval_cond(cpu.nzcv, cond));
            let regs = cpu.flat_regs_mut();
            regs[rd] = v;
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_CSEL => {
            let cond = Cond::from_u8(flags);
            let take = eval_cond(cpu.nzcv, cond);
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let regs = cpu.flat_regs_mut();
            let v = if take { regs[rs1] } else { regs[rs2] };
            regs[rd] = if is_64 { v } else { v as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SXT => {
            let from = width_from_flags(flags);
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let regs = cpu.flat_regs_mut();
            let v = regs[rs1];
            let res = match from {
                Width::W8 => (v as u8 as i8 as i64) as u64,
                Width::W16 => (v as u16 as i16 as i64) as u64,
                Width::W32 => (v as u32 as i32 as i64) as u64,
                Width::W64 | Width::W128 => v,
            };
            regs[rd] = if is_64 { res } else { res as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_ZXT => {
            let from = width_from_flags(flags);
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let regs = cpu.flat_regs_mut();
            let res = regs[rs1] & width_mask(from);
            regs[rd] = if is_64 { res } else { res as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_BFM => {
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let w: u32 = if is_64 { 64 } else { 32 };
            let w_mask = if is_64 { u64::MAX } else { u32::MAX as u64 };
            let r = (rs2 as u32) & (w - 1);
            let s = (rs3 as u32) & (w - 1);
            let regs = cpu.flat_regs_mut();
            let d = regs[rd] & w_mask;
            let src_v = regs[rs1] & w_mask;
            let res = if s >= r {
                let width = s - r + 1;
                let mask = if width == w {
                    w_mask
                } else {
                    (1u64 << width) - 1
                };
                let rotated = if is_64 {
                    src_v.rotate_right(r)
                } else {
                    (src_v as u32).rotate_right(r) as u64
                };
                (d & !mask) | (rotated & mask)
            } else {
                let lsb = w - r;
                let width = s + 1;
                let src_mask = if width == w {
                    w_mask
                } else {
                    (1u64 << width) - 1
                };
                let dst_mask = (src_mask << lsb) & w_mask;
                (d & !dst_mask) | (((src_v & src_mask) << lsb) & w_mask)
            };
            regs[rd] = if is_64 { res } else { res as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_SET_LAZY_FLAGS => {
            let regs = cpu.flat_regs_mut();
            let va = regs[rs1];
            let vb = if (flags & PK_FLAG_IMM_B) != 0 {
                imm
            } else {
                regs[rs2]
            };
            let vr = regs[rs3];
            regs[16] = rd as u64;
            regs[17] = va;
            regs[18] = vb;
            regs[19] = vr;
        }
        PK_SET_NZCV => {
            cpu.nzcv = (cpu.flat_regs()[rs1] as u32) & 0xF000_0000;
        }
        PK_FMOV_GPR_TO_FP => {
            let width = width_from_flags(flags);
            let v = cpu.flat_regs()[rs1] & width_mask(width);
            cpu.vec[rd] = v as u128;
        }
        PK_FMOV_FP_TO_GPR => {
            let width = width_from_flags(flags);
            let v = (cpu.vec[rs1] as u64) & width_mask(width);
            let is_64 = matches!(width, Width::W64 | Width::W128);
            let regs = cpu.flat_regs_mut();
            regs[rd] = if is_64 { v } else { v as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
        }
        PK_FADD => {
            if (flags & PK_FLAG_IS64) != 0 {
                let a = f64::from_bits(cpu.vec[rs1] as u64);
                let b = f64::from_bits(cpu.vec[rs2] as u64);
                cpu.vec[rd] = (a + b).to_bits() as u128;
            } else {
                let a = f32::from_bits(cpu.vec[rs1] as u32);
                let b = f32::from_bits(cpu.vec[rs2] as u32);
                cpu.vec[rd] = (a + b).to_bits() as u128;
            }
        }
        PK_FSUB => {
            if (flags & PK_FLAG_IS64) != 0 {
                let a = f64::from_bits(cpu.vec[rs1] as u64);
                let b = f64::from_bits(cpu.vec[rs2] as u64);
                cpu.vec[rd] = (a - b).to_bits() as u128;
            } else {
                let a = f32::from_bits(cpu.vec[rs1] as u32);
                let b = f32::from_bits(cpu.vec[rs2] as u32);
                cpu.vec[rd] = (a - b).to_bits() as u128;
            }
        }
        PK_FMUL => {
            if (flags & PK_FLAG_IS64) != 0 {
                let a = f64::from_bits(cpu.vec[rs1] as u64);
                let b = f64::from_bits(cpu.vec[rs2] as u64);
                cpu.vec[rd] = (a * b).to_bits() as u128;
            } else {
                let a = f32::from_bits(cpu.vec[rs1] as u32);
                let b = f32::from_bits(cpu.vec[rs2] as u32);
                cpu.vec[rd] = (a * b).to_bits() as u128;
            }
        }
        PK_FDIV => {
            if (flags & PK_FLAG_IS64) != 0 {
                let a = f64::from_bits(cpu.vec[rs1] as u64);
                let b = f64::from_bits(cpu.vec[rs2] as u64);
                cpu.vec[rd] = (a / b).to_bits() as u128;
            } else {
                let a = f32::from_bits(cpu.vec[rs1] as u32);
                let b = f32::from_bits(cpu.vec[rs2] as u32);
                cpu.vec[rd] = (a / b).to_bits() as u128;
            }
        }
        PK_FCMP => {
            let (a, b) = if (flags & PK_FLAG_IS64) != 0 {
                (
                    f64::from_bits(cpu.vec[rs1] as u64),
                    f64::from_bits(cpu.vec[rs2] as u64),
                )
            } else {
                (
                    f32::from_bits(cpu.vec[rs1] as u32) as f64,
                    f32::from_bits(cpu.vec[rs2] as u32) as f64,
                )
            };
            cpu.nzcv = if a.is_nan() || b.is_nan() {
                pack_nzcv(false, false, true, true)
            } else if a == b {
                pack_nzcv(false, true, true, false)
            } else if a < b {
                pack_nzcv(true, false, false, false)
            } else {
                pack_nzcv(false, false, true, false)
            };
        }
        PK_FABS => {
            if (flags & PK_FLAG_IS64) != 0 {
                let v = f64::from_bits(cpu.vec[rs1] as u64);
                cpu.vec[rd] = v.abs().to_bits() as u128;
            } else {
                let v = f32::from_bits(cpu.vec[rs1] as u32);
                cpu.vec[rd] = v.abs().to_bits() as u128;
            }
        }
        PK_FNEG => {
            if (flags & PK_FLAG_IS64) != 0 {
                let v = f64::from_bits(cpu.vec[rs1] as u64);
                cpu.vec[rd] = (-v).to_bits() as u128;
            } else {
                let v = f32::from_bits(cpu.vec[rs1] as u32);
                cpu.vec[rd] = (-v).to_bits() as u128;
            }
        }
        PK_FSQRT => {
            if (flags & PK_FLAG_IS64) != 0 {
                let v = f64::from_bits(cpu.vec[rs1] as u64);
                cpu.vec[rd] = v.sqrt().to_bits() as u128;
            } else {
                let v = f32::from_bits(cpu.vec[rs1] as u32);
                cpu.vec[rd] = v.sqrt().to_bits() as u128;
            }
        }
        PK_FRINT => {
            let mode = flags & 0x07;
            if (flags & PK_FLAG_IS64) != 0 {
                let v = f64::from_bits(cpu.vec[rs1] as u64);
                let r = match mode {
                    0 => v.round_ties_even(),
                    1 => v.ceil(),
                    2 => v.floor(),
                    3 => v.trunc(),
                    4 => v.round(),
                    _ => v.round_ties_even(),
                };
                cpu.vec[rd] = r.to_bits() as u128;
            } else {
                let v = f32::from_bits(cpu.vec[rs1] as u32);
                let r = match mode {
                    0 => v.round_ties_even(),
                    1 => v.ceil(),
                    2 => v.floor(),
                    3 => v.trunc(),
                    4 => v.round(),
                    _ => v.round_ties_even(),
                };
                cpu.vec[rd] = r.to_bits() as u128;
            }
        }
        _ => unreachable!("non-pure PackedOp handled by caller"),
    }
}

/// Cold fallback context bundled into a single pointer register so `exec_packed_block_mem_hle`
/// keeps all hot interpreter state (`cpu_ptr`, `mem_base`, `perm_base`, `arena_size`, `nzcv`,
/// `op_ptr`, `op_end`, `block`, `env`) inside ARM64 callee-saved registers with zero spills.
struct PackedMemEnv<'a> {
    mem: &'a GuestMemory,
    tlb: &'a mut TlbCache,
    hle_stats: Option<&'a BclHleStats>,
    allow_hle: bool,
    arena: FlatArenaView,
}

#[inline(always)]
unsafe fn flat_reg_ptr(cpu: *mut IrCpuState) -> *mut u64 {
    // SAFETY: `#[repr(C)] IrCpuState` begins with contiguous `[gpr; 32] ++ [tmp; 16] ++ [zero_reg; 1]`
    // (verified by compile-time assertions). Deriving a fresh `*mut u64` from `cpu` uses the exact
    // same register as `cpu` (`offset_of!(IrCpuState, gpr) == 0`) with zero aliasing violations.
    cpu.cast::<u64>()
}

/// Shared hot pure-ALU/shift/cond/bitfield packed-op dispatch macro so `exec_packed_block_mem_hle`,
/// `run_packed_chain_mem_hle`, and `run_packed_chain_bus` emit identical compact jump tables with
/// zero duplication and zero extra call overhead.
macro_rules! dispatch_packed_op {
    (
        $op:expr, $hdr:expr, $imm:expr, $cpu_ptr:expr, $nzcv:expr,
        load64 => $load64:block,
        store64 => $store64:block,
        load32 => $load32:block,
        store32 => $store32:block,
        extra => { $($extra_pat:pat => $extra_body:block)* },
        rare => $rare:block
    ) => {
        match PackedOp::hdr_op($hdr) {
            PK_NOP => {}
            PK_MOV_IMM => unsafe {
                let rd = PackedOp::hdr_rd($hdr);
                debug_assert!(rd < ZERO_SLOT as usize);
                *flat_reg_ptr($cpu_ptr).add(rd) = $imm;
            },
            PK_MOV_REG => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let rd = PackedOp::hdr_rd($hdr);
                let rs1 = PackedOp::hdr_rs1($hdr);
                debug_assert!(rd < ZERO_SLOT as usize);
                debug_assert!(rs1 < FLAT_REG_COUNT);
                let v = *regs.add(rs1);
                *regs.add(rd) = if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                    v
                } else {
                    v as u32 as u64
                };
            },
            PK_ADD64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) = (*regs.add(PackedOp::hdr_rs1($hdr)))
                    .wrapping_add(*regs.add(PackedOp::hdr_rs2($hdr)));
            },
            PK_ADD_IMM64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    (*regs.add(PackedOp::hdr_rs1($hdr))).wrapping_add($imm);
            },
            PK_SUB64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) = (*regs.add(PackedOp::hdr_rs1($hdr)))
                    .wrapping_sub(*regs.add(PackedOp::hdr_rs2($hdr)));
            },
            PK_SUB_IMM64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    (*regs.add(PackedOp::hdr_rs1($hdr))).wrapping_sub($imm);
            },
            PK_SUBS_IMM64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let (res, f) = sub_flags64(*regs.add(PackedOp::hdr_rs1($hdr)), $imm);
                $nzcv = f;
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
            },
            PK_XOR64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    *regs.add(PackedOp::hdr_rs1($hdr)) ^ *regs.add(PackedOp::hdr_rs2($hdr));
            },
            PK_AND64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    *regs.add(PackedOp::hdr_rs1($hdr)) & *regs.add(PackedOp::hdr_rs2($hdr));
            },
            PK_OR64 => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    *regs.add(PackedOp::hdr_rs1($hdr)) | *regs.add(PackedOp::hdr_rs2($hdr));
            },
            PK_LOAD64 => $load64,
            PK_STORE64 => $store64,
            PK_LOAD32 => $load32,
            PK_STORE32 => $store32,
            PK_ADD => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = (*regs.add(PackedOp::hdr_rs1($hdr)))
                    .wrapping_add(*regs.add(PackedOp::hdr_rs2($hdr)));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_ADD_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = (*regs.add(PackedOp::hdr_rs1($hdr))).wrapping_add($imm);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_SUB => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = (*regs.add(PackedOp::hdr_rs1($hdr)))
                    .wrapping_sub(*regs.add(PackedOp::hdr_rs2($hdr)));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_SUB_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = (*regs.add(PackedOp::hdr_rs1($hdr))).wrapping_sub($imm);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_ADDS => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let (res, f) = add_with_carry(
                    *regs.add(PackedOp::hdr_rs1($hdr)),
                    *regs.add(PackedOp::hdr_rs2($hdr)),
                    0,
                    (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0,
                );
                $nzcv = f;
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_ADDS_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let (res, f) = add_with_carry(
                    *regs.add(PackedOp::hdr_rs1($hdr)),
                    $imm,
                    0,
                    (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0,
                );
                $nzcv = f;
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_SUBS => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let (res, f) = sub_flags(
                    *regs.add(PackedOp::hdr_rs1($hdr)),
                    *regs.add(PackedOp::hdr_rs2($hdr)),
                    (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0,
                );
                $nzcv = f;
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_SUBS_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let (res, f) = sub_flags(
                    *regs.add(PackedOp::hdr_rs1($hdr)),
                    $imm,
                    (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0,
                );
                $nzcv = f;
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_AND => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) & *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_AND_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) & $imm;
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_ANDS => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let is_64 = (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0;
                let raw = *regs.add(PackedOp::hdr_rs1($hdr)) & *regs.add(PackedOp::hdr_rs2($hdr));
                let res = if is_64 { raw } else { raw as u32 as u64 };
                $nzcv = logic_flags(res, is_64);
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_ANDS_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let is_64 = (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0;
                let raw = *regs.add(PackedOp::hdr_rs1($hdr)) & $imm;
                let res = if is_64 { raw } else { raw as u32 as u64 };
                $nzcv = logic_flags(res, is_64);
                *regs.add(PackedOp::hdr_rd($hdr)) = res;
                *regs.add(ZERO_SLOT as usize) = 0;
            },
            PK_OR => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) | *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_OR_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) | $imm;
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_XOR => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) ^ *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_XOR_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr)) ^ $imm;
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_LSL => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                let r = *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        l << (r & 63)
                    } else {
                        ((l as u32) << (r & 31)) as u64
                    };
            },
            PK_LSL_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        l << ($imm & 63)
                    } else {
                        ((l as u32) << ($imm & 31)) as u64
                    };
            },
            PK_LSR => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                let r = *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        l >> (r & 63)
                    } else {
                        ((l as u32) >> (r & 31)) as u64
                    };
            },
            PK_LSR_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        l >> ($imm & 63)
                    } else {
                        ((l as u32) >> ($imm & 31)) as u64
                    };
            },
            PK_ASR => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                let r = *regs.add(PackedOp::hdr_rs2($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        ((l as i64) >> (r & 63)) as u64
                    } else {
                        (((l as u32 as i32) >> (r & 31)) as u32) as u64
                    };
            },
            PK_ASR_IMM => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let l = *regs.add(PackedOp::hdr_rs1($hdr));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        ((l as i64) >> ($imm & 63)) as u64
                    } else {
                        (((l as u32 as i32) >> ($imm & 31)) as u32) as u64
                    };
            },
            PK_MUL => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let v = (*regs.add(PackedOp::hdr_rs1($hdr)))
                    .wrapping_mul(*regs.add(PackedOp::hdr_rs2($hdr)));
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    if (PackedOp::hdr_flags($hdr) & PK_FLAG_IS64) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
            },
            PK_CSEL => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let flags = PackedOp::hdr_flags($hdr);
                let take = eval_cond($nzcv, Cond::from_u8(flags));
                let v = if take {
                    *regs.add(PackedOp::hdr_rs1($hdr))
                } else {
                    *regs.add(PackedOp::hdr_rs2($hdr))
                };
                *regs.add(PackedOp::hdr_rd($hdr)) = if (flags & PK_FLAG_IS64) != 0 {
                    v
                } else {
                    v as u32 as u64
                };
            },
            PK_CSET => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                *regs.add(PackedOp::hdr_rd($hdr)) =
                    u64::from(eval_cond($nzcv, Cond::from_u8(PackedOp::hdr_flags($hdr))));
            },
            PK_SXT => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let flags = PackedOp::hdr_flags($hdr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr));
                let res = match flags & 0x07 {
                    0 => (v as u8 as i8 as i64) as u64,
                    1 => (v as u16 as i16 as i64) as u64,
                    2 => (v as u32 as i32 as i64) as u64,
                    _ => v,
                };
                *regs.add(PackedOp::hdr_rd($hdr)) = if (flags & PK_FLAG_IS64) != 0 {
                    res
                } else {
                    res as u32 as u64
                };
            },
            PK_ZXT => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let flags = PackedOp::hdr_flags($hdr);
                let v = *regs.add(PackedOp::hdr_rs1($hdr));
                let res = match flags & 0x07 {
                    0 => v & 0xFF,
                    1 => v & 0xFFFF,
                    2 => v & 0xFFFF_FFFF,
                    _ => v,
                };
                *regs.add(PackedOp::hdr_rd($hdr)) = if (flags & PK_FLAG_IS64) != 0 {
                    res
                } else {
                    res as u32 as u64
                };
            },
            PK_BFM => unsafe {
                exec_packed_bfm(flat_reg_ptr($cpu_ptr), $op);
            },
            PK_SET_LAZY_FLAGS => unsafe {
                let regs = flat_reg_ptr($cpu_ptr);
                let va = *regs.add(PackedOp::hdr_rs1($hdr));
                let vb = if (PackedOp::hdr_flags($hdr) & PK_FLAG_IMM_B) != 0 {
                    $imm
                } else {
                    *regs.add(PackedOp::hdr_rs2($hdr))
                };
                let vr = *regs.add(PackedOp::hdr_rs3($hdr));
                *regs.add(16) = PackedOp::hdr_rd($hdr) as u64;
                *regs.add(17) = va;
                *regs.add(18) = vb;
                *regs.add(19) = vr;
            },
            PK_SET_NZCV => unsafe {
                $nzcv = (*flat_reg_ptr($cpu_ptr).add(PackedOp::hdr_rs1($hdr)) as u32) & 0xF000_0000;
            },
            $($extra_pat => $extra_body)*
            _ => $rare,
        }
    };
}

#[cold]
#[inline(never)]
fn exec_packed_rare_mem(
    cpu: &mut IrCpuState,
    env: &mut PackedMemEnv<'_>,
    block: &CachedBlock,
    op: &PackedOp,
) -> Result<OpControl, String> {
    let arena = env.arena;
    let hdr = op.hdr;
    let imm = op.imm;
    let flags = PackedOp::hdr_flags(hdr);
    let rd = PackedOp::hdr_rd(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let rs2 = PackedOp::hdr_rs2(hdr);
    let rs3 = PackedOp::hdr_rs3(hdr);
    match PackedOp::hdr_op(hdr) {
        PK_BCL_HLE => {
            if !env.allow_hle {
                return Ok(OpControl::Continue);
            }
            if let Some(entry) = BclHleEntry::unpack(imm) {
                let view = FlatMemView::from_raw(
                    arena.mem_base as *const u8,
                    arena.perm_base,
                    arena.arena_size,
                );
                if let HleResult::Handled { ret_pc } =
                    dispatch_bcl_hle(entry, &mut cpu.gpr, view, env.hle_stats)
                {
                    return Ok(OpControl::HleReturn(ret_pc));
                }
            }
            Ok(OpControl::Continue)
        }
        PK_LOAD_SIGNED => {
            let ea = cpu.flat_regs()[rs1].wrapping_add(imm);
            let width = width_from_flags(flags);
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let v = match width {
                Width::W8 => (tlb_read_u8(env.tlb, env.mem, ea)? as i8 as i64) as u64,
                Width::W16 => (tlb_read_u16(env.tlb, env.mem, ea)? as i16 as i64) as u64,
                Width::W32 => (tlb_read_u32(env.tlb, env.mem, ea)? as i32 as i64) as u64,
                Width::W64 => tlb_read_u64(env.tlb, env.mem, ea)?,
                Width::W128 => tlb_read_u128(env.tlb, env.mem, ea)? as u64,
            };
            let regs = cpu.flat_regs_mut();
            regs[rd] = if is_64 { v } else { v as u32 as u64 };
            regs[ZERO_SLOT as usize] = 0;
            Ok(OpControl::Continue)
        }
        PK_LOAD_ABS => {
            let width = width_from_flags(flags);
            let signed = (flags & PK_FLAG_SIGNED) != 0;
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let addr = imm;
            if (flags & PK_FLAG_FP1) != 0 {
                let fast = match width {
                    Width::W64 => arena.read_u64(addr).map(|x| x as u128),
                    Width::W32 => arena.read_u32(addr).map(|x| x as u128),
                    Width::W128 => arena.read_u128(addr),
                    Width::W16 => arena.read_u16(addr).map(|x| x as u128),
                    Width::W8 => arena.read_u8(addr).map(|x| x as u128),
                };
                if let Some(v) = fast {
                    cpu.vec[rd] = v;
                    return Ok(OpControl::Continue);
                }
            } else {
                let fast = if signed {
                    match width {
                        Width::W8 => arena.read_u8(addr).map(|x| (x as i8 as i64) as u64),
                        Width::W16 => arena.read_u16(addr).map(|x| (x as i16 as i64) as u64),
                        Width::W32 => arena.read_u32(addr).map(|x| (x as i32 as i64) as u64),
                        Width::W64 => arena.read_u64(addr),
                        Width::W128 => arena.read_u128(addr).map(|x| x as u64),
                    }
                } else {
                    match width {
                        Width::W8 => arena.read_u8(addr).map(|x| x as u64),
                        Width::W16 => arena.read_u16(addr).map(|x| x as u64),
                        Width::W32 => arena.read_u32(addr).map(|x| x as u64),
                        Width::W64 => arena.read_u64(addr),
                        Width::W128 => arena.read_u128(addr).map(|x| x as u64),
                    }
                };
                if let Some(v) = fast {
                    let regs = cpu.flat_regs_mut();
                    regs[rd] = if is_64 { v } else { v as u32 as u64 };
                    regs[ZERO_SLOT as usize] = 0;
                    return Ok(OpControl::Continue);
                }
            }
            let dst = fp_or_gpr_reg(rd as u8, (flags & PK_FLAG_FP1) != 0);
            exec_load_abs(cpu, env.mem, env.tlb, dst, addr, width, signed, is_64)?;
            Ok(OpControl::Continue)
        }
        PK_LOAD_PAIR | PK_LOAD_PAIR64 => {
            let width = width_from_flags(flags);
            let dst1 = fp_or_gpr_reg(rd as u8, (flags & PK_FLAG_FP1) != 0);
            let dst2 = fp_or_gpr_reg(rs1 as u8, (flags & PK_FLAG_FP2) != 0);
            let addr = reg_from_flat_slot(rs2 as u8);
            exec_load_pair(cpu, env.mem, env.tlb, dst1, dst2, addr, imm as i64, width)?;
            Ok(OpControl::Continue)
        }
        PK_STORE_PAIR | PK_STORE_PAIR64 => {
            let width = width_from_flags(flags);
            let src1 = fp_or_gpr_reg(rs1 as u8, (flags & PK_FLAG_FP1) != 0);
            let src2 = fp_or_gpr_reg(rs2 as u8, (flags & PK_FLAG_FP2) != 0);
            let addr = reg_from_flat_slot(rs3 as u8);
            exec_store_pair(cpu, env.mem, env.tlb, src1, src2, addr, imm as i64, width)?;
            Ok(OpControl::Continue)
        }
        PK_EXT => {
            let orig = block.ir.ops[PackedOp::hdr_aux(hdr) as usize];
            exec_op(cpu, env.mem, env.tlb, orig)
        }
        _ => {
            exec_packed_pure(cpu, op);
            Ok(OpControl::Continue)
        }
    }
}

#[cold]
#[inline(never)]
fn exec_packed_slow_load_mem(
    cpu: &mut IrCpuState,
    env: &mut PackedMemEnv<'_>,
    op: &PackedOp,
    ea: u64,
) -> Result<(), String> {
    let arena = env.arena;
    let hdr = op.hdr;
    let flags = PackedOp::hdr_flags(hdr);
    let rd = PackedOp::hdr_rd(hdr);
    let width = width_from_flags(flags);
    if (flags & PK_FLAG_FP1) != 0 {
        let fast = match width {
            Width::W64 => arena.read_u64(ea).map(|x| x as u128),
            Width::W32 => arena.read_u32(ea).map(|x| x as u128),
            Width::W128 => arena.read_u128(ea),
            Width::W16 => arena.read_u16(ea).map(|x| x as u128),
            Width::W8 => arena.read_u8(ea).map(|x| x as u128),
        };
        let v = match fast {
            Some(v) => v,
            None => match width {
                Width::W8 => tlb_read_u8(env.tlb, env.mem, ea)? as u128,
                Width::W16 => tlb_read_u16(env.tlb, env.mem, ea)? as u128,
                Width::W32 => tlb_read_u32(env.tlb, env.mem, ea)? as u128,
                Width::W64 => tlb_read_u64(env.tlb, env.mem, ea)? as u128,
                Width::W128 => tlb_read_u128(env.tlb, env.mem, ea)?,
            },
        };
        cpu.vec[rd] = v;
    } else {
        let v = mem_read_u64(env.tlb, env.mem, ea, width)?;
        let regs = cpu.flat_regs_mut();
        regs[rd] = v;
        regs[ZERO_SLOT as usize] = 0;
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn exec_packed_slow_store_mem(
    cpu: &mut IrCpuState,
    env: &mut PackedMemEnv<'_>,
    op: &PackedOp,
    ea: u64,
) -> Result<(), String> {
    let arena = env.arena;
    let hdr = op.hdr;
    let flags = PackedOp::hdr_flags(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let width = width_from_flags(flags);
    if (flags & PK_FLAG_FP1) != 0 {
        let v = cpu.vec[rs1];
        let hit = match width {
            Width::W64 => arena.write_u64(ea, v as u64),
            Width::W32 => arena.write_u32(ea, v as u32),
            Width::W128 => arena.write_u128(ea, v),
            Width::W16 => arena.write_u16(ea, v as u16),
            Width::W8 => arena.write_u8(ea, v as u8),
        };
        if !hit {
            match width {
                Width::W8 => tlb_write_u8(env.tlb, env.mem, ea, v as u8)?,
                Width::W16 => tlb_write_u16(env.tlb, env.mem, ea, v as u16)?,
                Width::W32 => tlb_write_u32(env.tlb, env.mem, ea, v as u32)?,
                Width::W64 => tlb_write_u64(env.tlb, env.mem, ea, v as u64)?,
                Width::W128 => tlb_write_u128(env.tlb, env.mem, ea, v)?,
            }
        }
    } else {
        let v = cpu.flat_regs()[rs1];
        mem_write_u64(env.tlb, env.mem, ea, v, width)?;
    }
    Ok(())
}

/// Cold exclusive-aware packed-op executor entered ONLY when an active `LDXR` reservation
/// (`cpu.exclusive_addr.is_some()`) exists, keeping every hot `PK_STORE*` path 100% free
/// of `has_exclusive` branches while preserving exact ARM64 LL/SC semantics.
#[cold]
#[inline(never)]
fn exec_packed_tail_exclusive_mem(
    cpu: &mut IrCpuState,
    env: &mut PackedMemEnv<'_>,
    block: &CachedBlock,
    ops: &[PackedOp],
) -> Result<OpControl, String> {
    for op in ops {
        let hdr = op.hdr;
        match PackedOp::hdr_op(hdr) {
            PK_LOAD64 | PK_LOAD32 | PK_LOAD => {
                let ea = cpu.flat_regs()[PackedOp::hdr_rs1(hdr)].wrapping_add(op.imm);
                exec_packed_slow_load_mem(cpu, env, op, ea)?;
            }
            PK_STORE64 | PK_STORE32 | PK_STORE => {
                let ea = cpu.flat_regs()[PackedOp::hdr_rs2(hdr)].wrapping_add(op.imm);
                exec_packed_slow_store_mem(cpu, env, op, ea)?;
                if cpu.exclusive_addr == Some(ea) {
                    cpu.exclusive_addr = None;
                }
            }
            _ => {
                let ctrl = exec_packed_rare_mem(cpu, env, block, op)?;
                if !matches!(ctrl, OpControl::Continue) {
                    return Ok(ctrl);
                }
            }
        }
    }
    Ok(OpControl::Continue)
}

#[cold]
#[inline(never)]
unsafe fn exec_packed_bfm(regs: *mut u64, op: &PackedOp) {
    let hdr = op.hdr;
    let is_64 = (PackedOp::hdr_flags(hdr) & PK_FLAG_IS64) != 0;
    let w: u32 = if is_64 { 64 } else { 32 };
    let w_mask = if is_64 { u64::MAX } else { u32::MAX as u64 };
    let r = (PackedOp::hdr_rs2(hdr) as u32) & (w - 1);
    let s = (PackedOp::hdr_rs3(hdr) as u32) & (w - 1);
    let rd = PackedOp::hdr_rd(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let d = *regs.add(rd) & w_mask;
    let src_v = *regs.add(rs1) & w_mask;
    let res = if s >= r {
        let width = s - r + 1;
        let mask = if width == w {
            w_mask
        } else {
            (1u64 << width) - 1
        };
        let rotated = if is_64 {
            src_v.rotate_right(r)
        } else {
            (src_v as u32).rotate_right(r) as u64
        };
        (d & !mask) | (rotated & mask)
    } else {
        let lsb = w - r;
        let width = s + 1;
        let src_mask = if width == w {
            w_mask
        } else {
            (1u64 << width) - 1
        };
        let dst_mask = (src_mask << lsb) & w_mask;
        (d & !dst_mask) | (((src_v & src_mask) << lsb) & w_mask)
    };
    *regs.add(rd) = if is_64 { res } else { res as u32 as u64 };
}

#[cold]
#[inline(never)]
fn exec_unpacked_block_mem_hle(
    cpu: &mut IrCpuState,
    block: &CachedBlock,
    env: &mut PackedMemEnv<'_>,
) -> Result<OpControl, String> {
    if env.allow_hle {
        if let Some(entry) = block.hle {
            let view = FlatMemView::from_raw(
                env.arena.mem_base as *const u8,
                env.arena.perm_base,
                env.arena.arena_size,
            );
            if let HleResult::Handled { ret_pc } =
                dispatch_bcl_hle(entry, &mut cpu.gpr, view, env.hle_stats)
            {
                return Ok(OpControl::HleReturn(ret_pc));
            }
        }
    }
    for &op in &block.ir.ops {
        let ctrl = exec_op(cpu, env.mem, env.tlb, op)?;
        if !matches!(ctrl, OpControl::Continue) {
            return Ok(ctrl);
        }
    }
    Ok(OpControl::Continue)
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline(always)]
fn exec_packed_block_mem(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    arena: FlatArenaView,
    tlb: &mut TlbCache,
    block: &CachedBlock,
) -> Result<OpControl, String> {
    let mut env = PackedMemEnv {
        mem,
        tlb,
        hle_stats: None,
        allow_hle: false,
        arena,
    };
    exec_packed_block_mem_hle(
        cpu,
        arena.mem_base,
        arena.perm_base,
        arena.arena_size,
        block,
        &mut env,
    )
}

#[inline(never)]
fn exec_packed_block_mem_hle(
    cpu: &mut IrCpuState,
    mem_base: *mut u8,
    perm_base: *const u8,
    arena_size: u64,
    block: &CachedBlock,
    env: &mut PackedMemEnv<'_>,
) -> Result<OpControl, String> {
    if block.packed.is_empty() {
        if !block.ir.ops.is_empty() {
            return exec_unpacked_block_mem_hle(cpu, block, env);
        }
        return Ok(OpControl::Continue);
    }
    if cpu.exclusive_addr.is_some() {
        return exec_packed_tail_exclusive_mem(cpu, env, block, &block.packed);
    }

    let arena = FlatArenaView::new_zero_based(mem_base, perm_base, arena_size);
    let mut nzcv = cpu.nzcv;
    let cpu_ptr: *mut IrCpuState = cpu;
    let mut op_ptr = block.packed.as_ptr();
    let op_end = unsafe { op_ptr.add(block.packed.len()) };

    while op_ptr != op_end {
        let op = unsafe { &*op_ptr };
        op_ptr = unsafe { op_ptr.add(1) };
        let hdr = op.hdr;
        let imm = op.imm;
        dispatch_packed_op!(
            op, hdr, imm, cpu_ptr, nzcv,
            load64 => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                };
                if let Some(v) = arena.read_u64(ea) {
                    unsafe {
                        *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v;
                    }
                } else {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    exec_packed_slow_load_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                }
            },
            store64 => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                };
                if !arena.write_u64(ea, unsafe {
                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                }) {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    exec_packed_slow_store_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                }
            },
            load32 => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                };
                if let Some(v) = arena.read_u32(ea) {
                    unsafe {
                        *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v as u64;
                    }
                } else {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    exec_packed_slow_load_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                }
            },
            store32 => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                };
                if !arena.write_u32(ea, unsafe {
                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                }) {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    exec_packed_slow_store_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                }
            },
            extra => {
                PK_LOAD_PAIR64 => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                    };
                    if let Some((v1, v2)) = arena.read_pair_u64(ea) {
                        unsafe {
                            let regs = flat_reg_ptr(cpu_ptr);
                            *regs.add(PackedOp::hdr_rd(hdr)) = v1;
                            *regs.add(PackedOp::hdr_rs1(hdr)) = v2;
                        }
                    } else {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_rare_mem(unsafe { &mut *cpu_ptr }, env, block, op)?;
                    }
                }
                PK_STORE_PAIR64 => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs3(hdr))).wrapping_add(imm)
                    };
                    let (v1, v2) = unsafe {
                        let regs = flat_reg_ptr(cpu_ptr);
                        (
                            *regs.add(PackedOp::hdr_rs1(hdr)),
                            *regs.add(PackedOp::hdr_rs2(hdr)),
                        )
                    };
                    if !arena.write_pair_u64(ea, v1, v2) {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_rare_mem(unsafe { &mut *cpu_ptr }, env, block, op)?;
                    }
                }
                PK_LOAD => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                    };
                    let hit = match PackedOp::hdr_flags(hdr) {
                        3 => arena.read_u64(ea),
                        2 => arena.read_u32(ea).map(|v| v as u64),
                        1 => arena.read_u16(ea).map(|v| v as u64),
                        0 => arena.read_u8(ea).map(|v| v as u64),
                        _ => None,
                    };
                    if let Some(v) = hit {
                        unsafe {
                            let regs = flat_reg_ptr(cpu_ptr);
                            *regs.add(PackedOp::hdr_rd(hdr)) = v;
                            *regs.add(ZERO_SLOT as usize) = 0;
                        }
                    } else {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_slow_load_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                    }
                }
                PK_LOAD_SIGNED => {
                    let flags = PackedOp::hdr_flags(hdr);
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                    };
                    let hit = match flags & 0x07 {
                        0 => arena.read_u8(ea).map(|v| (v as i8 as i64) as u64),
                        1 => arena.read_u16(ea).map(|v| (v as i16 as i64) as u64),
                        2 => arena.read_u32(ea).map(|v| (v as i32 as i64) as u64),
                        3 => arena.read_u64(ea),
                        _ => None,
                    };
                    if let Some(v) = hit {
                        unsafe {
                            let regs = flat_reg_ptr(cpu_ptr);
                            *regs.add(PackedOp::hdr_rd(hdr)) = if (flags & PK_FLAG_IS64) != 0 {
                                v
                            } else {
                                v as u32 as u64
                            };
                            *regs.add(ZERO_SLOT as usize) = 0;
                        }
                    } else {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_rare_mem(unsafe { &mut *cpu_ptr }, env, block, op)?;
                    }
                }
                PK_STORE => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                    };
                    let hit = match PackedOp::hdr_flags(hdr) {
                        3 => arena.write_u64(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                        }),
                        2 => arena.write_u32(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                        }),
                        1 => arena.write_u16(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u16
                        }),
                        0 => arena.write_u8(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u8
                        }),
                        _ => false,
                    };
                    if !hit {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_slow_store_mem(unsafe { &mut *cpu_ptr }, env, op, ea)?;
                    }
                }
                PK_LOAD_PAIR => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                    };
                    let hit = match PackedOp::hdr_flags(hdr) {
                        3 => arena.read_pair_u64(ea),
                        2 => arena.read_pair_u32(ea),
                        _ => None,
                    };
                    if let Some((v1, v2)) = hit {
                        unsafe {
                            let regs = flat_reg_ptr(cpu_ptr);
                            *regs.add(PackedOp::hdr_rd(hdr)) = v1;
                            *regs.add(PackedOp::hdr_rs1(hdr)) = v2;
                            *regs.add(ZERO_SLOT as usize) = 0;
                        }
                    } else {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_rare_mem(unsafe { &mut *cpu_ptr }, env, block, op)?;
                    }
                }
                PK_STORE_PAIR => {
                    let ea = unsafe {
                        (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs3(hdr))).wrapping_add(imm)
                    };
                    let hit = match PackedOp::hdr_flags(hdr) {
                        3 => {
                            let (v1, v2) = unsafe {
                                let regs = flat_reg_ptr(cpu_ptr);
                                (
                                    *regs.add(PackedOp::hdr_rs1(hdr)),
                                    *regs.add(PackedOp::hdr_rs2(hdr)),
                                )
                            };
                            arena.write_pair_u64(ea, v1, v2)
                        }
                        2 => {
                            let (v1, v2) = unsafe {
                                let regs = flat_reg_ptr(cpu_ptr);
                                (
                                    *regs.add(PackedOp::hdr_rs1(hdr)),
                                    *regs.add(PackedOp::hdr_rs2(hdr)),
                                )
                            };
                            arena.write_pair_u32(ea, v1 as u32, v2 as u32)
                        }
                        _ => false,
                    };
                    if !hit {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        exec_packed_rare_mem(unsafe { &mut *cpu_ptr }, env, block, op)?;
                    }
                }
            },
            rare => {
                let cpu_mut = unsafe { &mut *cpu_ptr };
                cpu_mut.nzcv = nzcv;
                let ctrl = exec_packed_rare_mem(cpu_mut, env, block, op)?;
                nzcv = cpu_mut.nzcv;
                if !matches!(ctrl, OpControl::Continue) {
                    return Ok(ctrl);
                }
                if cpu_mut.exclusive_addr.is_some() {
                    let rem = unsafe {
                        std::slice::from_raw_parts(
                            op_ptr,
                            op_end.offset_from(op_ptr) as usize,
                        )
                    };
                    return exec_packed_tail_exclusive_mem(cpu_mut, env, block, rem);
                }
            }
        );
    }
    unsafe { (*cpu_ptr).nzcv = nzcv; }
    Ok(OpControl::Continue)
}

/// Cold context bundled into a single pointer register (`x28`) for `run_packed_chain_mem_hle`,
/// keeping all hot state (`cpu_ptr`, `mem_base`, `perm_base`, `arena_size`, `nzcv`, `cur_block`,
/// `steps_left`, `op_ptr`, `op_end`, `env`) pinned in ARM64 callee-saved registers across
/// chained basic blocks with zero per-block call overhead and zero stack spills.
struct ChainMemEnv<'a, L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool> {
    interp: &'a mut IrInterpreter,
    lifter: &'a mut L,
    mem: &'a GuestMemory,
    shared: &'a SharedBlockCache,
    hle_stats: &'a BclHleStats,
    fast_stub: F,
    arena: FlatArenaView,
    sentinel_ret_pc: u64,
    stub_lo: u64,
    stub_len: u64,
    cur_epoch: u64,
    shared_epoch_ptr: *const AtomicU64,
    sp_pending_ptr: *const AtomicI32,
    budget: u64,
    total_steps: u64,
    start_steps_left: i64,
    steps_left_scratch: i64,
    outcome: Option<Result<IrOutcome, String>>,
}

enum RareMemAction {
    Continue,
    BlockOpsDone,
    JumpBlock(*const CachedBlock),
    Exit,
}

impl<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool> ChainMemEnv<'_, L, F> {
    #[inline(always)]
    fn flush_retired(&mut self, cpu: &mut IrCpuState, steps_left: i64) {
        let delta = (self.start_steps_left as u64).wrapping_sub(steps_left as u64);
        cpu.retired = cpu.retired.saturating_add(delta);
        self.total_steps = self.total_steps.saturating_add(delta);
        self.start_steps_left = steps_left;
        self.steps_left_scratch = steps_left;
    }

    #[cold]
    #[inline(never)]
    fn resolve_from_pc_cold(&mut self, cpu: &mut IrCpuState, mut pc: u64) -> *const CachedBlock {
        loop {
            let sig = unsafe { (*self.sp_pending_ptr).load(Ordering::Relaxed) };
            if sig != 0 {
                cpu.pc = pc;
                self.outcome = Some(Ok(IrOutcome::Safepoint(sig)));
                return std::ptr::null();
            }
            if pc == self.sentinel_ret_pc {
                cpu.pc = pc;
                self.outcome = Some(Ok(IrOutcome::Returned(cpu.gpr[0])));
                return std::ptr::null();
            }
            if pc.wrapping_sub(self.stub_lo) < self.stub_len {
                if (self.fast_stub)(pc, &mut cpu.gpr) {
                    pc = cpu.gpr[30];
                    continue;
                }
                cpu.pc = pc;
                self.outcome = Some(Ok(IrOutcome::HostStub(pc)));
                return std::ptr::null();
            }
            if self.total_steps >= self.budget {
                cpu.pc = pc;
                self.outcome = Some(Ok(IrOutcome::Budget));
                return std::ptr::null();
            }
            if self.steps_left_scratch <= 0 {
                let rem = self
                    .budget
                    .saturating_sub(self.total_steps)
                    .min(i64::MAX as u64) as i64;
                self.start_steps_left = rem;
                self.steps_left_scratch = rem;
            }
            match self.interp.resolve_block_ptr(self.lifter, self.mem, pc) {
                Ok(p) => {
                    self.cur_epoch = self.interp.l1_epoch;
                    return p;
                }
                Err(e) => {
                    cpu.pc = pc;
                    self.outcome = Some(Err(e));
                    return std::ptr::null();
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn run_exclusive_until_clear(
        &mut self,
        cpu: &mut IrCpuState,
        mut cur_block: *const CachedBlock,
        mut current_block_ops_done: bool,
    ) -> *const CachedBlock {
        while !cur_block.is_null() {
            let blk = unsafe { &*cur_block };
            if !current_block_ops_done {
                let ctrl = if !blk.packed.is_empty() {
                    let mut penv = PackedMemEnv {
                        mem: self.mem,
                        tlb: &mut self.interp.tlb,
                        hle_stats: Some(self.hle_stats),
                        allow_hle: true,
                        arena: self.arena,
                    };
                    exec_packed_tail_exclusive_mem(cpu, &mut penv, blk, &blk.packed)
                } else if !blk.ir.ops.is_empty() {
                    let mut penv = PackedMemEnv {
                        mem: self.mem,
                        tlb: &mut self.interp.tlb,
                        hle_stats: Some(self.hle_stats),
                        allow_hle: true,
                        arena: self.arena,
                    };
                    exec_unpacked_block_mem_hle(cpu, blk, &mut penv)
                } else {
                    Ok(OpControl::Continue)
                };
                match ctrl {
                    Ok(OpControl::Continue) => {}
                    Ok(OpControl::HleReturn(ret_pc)) => {
                        cpu.retired = cpu.retired.saturating_add(1);
                        self.total_steps = self.total_steps.saturating_add(1);
                        self.steps_left_scratch -= 1;
                        self.start_steps_left = self.steps_left_scratch;
                        cur_block = self.resolve_from_pc_cold(cpu, ret_pc);
                        current_block_ops_done = false;
                        if cur_block.is_null() || cpu.exclusive_addr.is_none() {
                            return cur_block;
                        }
                        continue;
                    }
                    Ok(OpControl::Syscall(imm)) => {
                        let insns = blk.packed_term.insns as u64;
                        cpu.retired = cpu.retired.saturating_add(insns);
                        cpu.pc = blk.ir.end_pc;
                        self.outcome = Some(Ok(IrOutcome::Syscall(imm)));
                        return std::ptr::null();
                    }
                    Ok(OpControl::HostCall(target)) => {
                        let insns = blk.packed_term.insns as u64;
                        cpu.retired = cpu.retired.saturating_add(insns);
                        cpu.pc = blk.start_pc;
                        self.outcome = Some(Ok(IrOutcome::HostStub(target)));
                        return std::ptr::null();
                    }
                    Ok(OpControl::Trap(code)) => {
                        let insns = blk.packed_term.insns as u64;
                        cpu.retired = cpu.retired.saturating_add(insns);
                        cpu.pc = blk.start_pc;
                        self.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
                        return std::ptr::null();
                    }
                    Err(e) => {
                        cpu.pc = blk.start_pc;
                        self.outcome = Some(Err(e));
                        return std::ptr::null();
                    }
                }
            }
            current_block_ops_done = false;

            let insns = blk.packed_term.insns as u64;
            cpu.retired = cpu.retired.saturating_add(insns);
            self.total_steps = self.total_steps.saturating_add(insns);
            self.steps_left_scratch -= insns as i64;
            self.start_steps_left = self.steps_left_scratch;

            let (next_pc, _) = match eval_term_mem(
                cpu,
                self.mem,
                self.arena,
                &mut self.interp.tlb,
                blk.ir.term,
            ) {
                Ok(pair) => pair,
                Err(TermErr::HostStub(addr)) => {
                    cpu.pc = blk.start_pc;
                    self.outcome = Some(Ok(IrOutcome::HostStub(addr)));
                    return std::ptr::null();
                }
                Err(TermErr::Trap(code)) => {
                    cpu.pc = blk.start_pc;
                    self.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
                    return std::ptr::null();
                }
                Err(TermErr::Fault(e)) => {
                    cpu.pc = blk.start_pc;
                    self.outcome = Some(Err(e));
                    return std::ptr::null();
                }
            };

            if next_pc == self.sentinel_ret_pc {
                cpu.pc = next_pc;
                self.outcome = Some(Ok(IrOutcome::Returned(cpu.gpr[0])));
                return std::ptr::null();
            }
            if next_pc.wrapping_sub(self.stub_lo) < self.stub_len {
                let sig = unsafe { (*self.sp_pending_ptr).load(Ordering::Relaxed) };
                if sig != 0 {
                    cpu.pc = next_pc;
                    self.outcome = Some(Ok(IrOutcome::Safepoint(sig)));
                    return std::ptr::null();
                }
                if (self.fast_stub)(next_pc, &mut cpu.gpr) {
                    cur_block = self.resolve_from_pc_cold(cpu, cpu.gpr[30]);
                } else {
                    cpu.pc = next_pc;
                    self.outcome = Some(Ok(IrOutcome::HostStub(next_pc)));
                    return std::ptr::null();
                }
            } else if self.total_steps >= self.budget {
                cpu.pc = next_pc;
                self.outcome = Some(Ok(IrOutcome::Budget));
                return std::ptr::null();
            } else {
                cur_block = self.resolve_from_pc_cold(cpu, next_pc);
            }

            if cur_block.is_null() || cpu.exclusive_addr.is_none() {
                return cur_block;
            }
        }
        std::ptr::null()
    }
}

#[cold]
#[inline(never)]
fn handle_slow_load_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    ea: u64,
    steps_left: i64,
) -> bool {
    let mut penv = PackedMemEnv {
        mem: env.mem,
        tlb: &mut env.interp.tlb,
        hle_stats: Some(env.hle_stats),
        allow_hle: true,
        arena: env.arena,
    };
    if let Err(e) = exec_packed_slow_load_mem(cpu, &mut penv, op, ea) {
        env.flush_retired(cpu, steps_left);
        cpu.pc = blk.start_pc;
        env.outcome = Some(Err(e));
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn handle_slow_store_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    ea: u64,
    steps_left: i64,
) -> bool {
    let mut penv = PackedMemEnv {
        mem: env.mem,
        tlb: &mut env.interp.tlb,
        hle_stats: Some(env.hle_stats),
        allow_hle: true,
        arena: env.arena,
    };
    if let Err(e) = exec_packed_slow_store_mem(cpu, &mut penv, op, ea) {
        env.flush_retired(cpu, steps_left);
        cpu.pc = blk.start_pc;
        env.outcome = Some(Err(e));
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn handle_slow_mem_rare<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    steps_left: i64,
) -> bool {
    let mut penv = PackedMemEnv {
        mem: env.mem,
        tlb: &mut env.interp.tlb,
        hle_stats: Some(env.hle_stats),
        allow_hle: true,
        arena: env.arena,
    };
    if let Err(e) = exec_packed_rare_mem(cpu, &mut penv, blk, op) {
        env.flush_retired(cpu, steps_left);
        cpu.pc = blk.start_pc;
        env.outcome = Some(Err(e));
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn handle_rare_op_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    rest_ops: &[PackedOp],
    steps_left: i64,
) -> RareMemAction {
    // Flush retired BEFORE running `PK_EXT` so `ReadSysReg(CntvctEl0)` sees exact `cpu.retired`.
    env.flush_retired(cpu, steps_left);
    let ctrl = {
        let mut penv = PackedMemEnv {
            mem: env.mem,
            tlb: &mut env.interp.tlb,
            hle_stats: Some(env.hle_stats),
            allow_hle: true,
            arena: env.arena,
        };
        exec_packed_rare_mem(cpu, &mut penv, blk, op)
    };
    match ctrl {
        Ok(OpControl::Continue) => {
            if cpu.exclusive_addr.is_some() {
                let tail_ctrl = {
                    let mut penv = PackedMemEnv {
                        mem: env.mem,
                        tlb: &mut env.interp.tlb,
                        hle_stats: Some(env.hle_stats),
                        allow_hle: true,
                        arena: env.arena,
                    };
                    exec_packed_tail_exclusive_mem(cpu, &mut penv, blk, rest_ops)
                };
                match tail_ctrl {
                    Ok(OpControl::Continue) => {
                        if cpu.exclusive_addr.is_some() {
                            let next = env.run_exclusive_until_clear(cpu, blk, true);
                            if next.is_null() {
                                RareMemAction::Exit
                            } else {
                                RareMemAction::JumpBlock(next)
                            }
                        } else {
                            RareMemAction::BlockOpsDone
                        }
                    }
                    Ok(OpControl::HleReturn(ret_pc)) => {
                        cpu.retired = cpu.retired.saturating_add(1);
                        env.total_steps = env.total_steps.saturating_add(1);
                        env.steps_left_scratch -= 1;
                        env.start_steps_left = env.steps_left_scratch;
                        let mut next = env.resolve_from_pc_cold(cpu, ret_pc);
                        if !next.is_null() && cpu.exclusive_addr.is_some() {
                            next = env.run_exclusive_until_clear(cpu, next, false);
                        }
                        if next.is_null() {
                            RareMemAction::Exit
                        } else {
                            RareMemAction::JumpBlock(next)
                        }
                    }
                    Ok(OpControl::Syscall(imm)) => {
                        cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
                        cpu.pc = blk.ir.end_pc;
                        env.outcome = Some(Ok(IrOutcome::Syscall(imm)));
                        RareMemAction::Exit
                    }
                    Ok(OpControl::HostCall(target)) => {
                        cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
                        cpu.pc = blk.start_pc;
                        env.outcome = Some(Ok(IrOutcome::HostStub(target)));
                        RareMemAction::Exit
                    }
                    Ok(OpControl::Trap(code)) => {
                        cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
                        cpu.pc = blk.start_pc;
                        env.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
                        RareMemAction::Exit
                    }
                    Err(e) => {
                        cpu.pc = blk.start_pc;
                        env.outcome = Some(Err(e));
                        RareMemAction::Exit
                    }
                }
            } else {
                RareMemAction::Continue
            }
        }
        Ok(OpControl::HleReturn(ret_pc)) => {
            cpu.retired = cpu.retired.saturating_add(1);
            env.total_steps = env.total_steps.saturating_add(1);
            env.steps_left_scratch -= 1;
            env.start_steps_left = env.steps_left_scratch;
            let next = env.resolve_from_pc_cold(cpu, ret_pc);
            if next.is_null() {
                RareMemAction::Exit
            } else {
                RareMemAction::JumpBlock(next)
            }
        }
        Ok(OpControl::Syscall(imm)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.ir.end_pc;
            env.outcome = Some(Ok(IrOutcome::Syscall(imm)));
            RareMemAction::Exit
        }
        Ok(OpControl::HostCall(target)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::HostStub(target)));
            RareMemAction::Exit
        }
        Ok(OpControl::Trap(code)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
            RareMemAction::Exit
        }
        Err(e) => {
            cpu.pc = blk.start_pc;
            env.outcome = Some(Err(e));
            RareMemAction::Exit
        }
    }
}

#[cold]
#[inline(never)]
fn handle_unpacked_block_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    steps_left: i64,
) -> RareMemAction {
    env.flush_retired(cpu, steps_left);
    let ctrl = {
        let mut penv = PackedMemEnv {
            mem: env.mem,
            tlb: &mut env.interp.tlb,
            hle_stats: Some(env.hle_stats),
            allow_hle: true,
            arena: env.arena,
        };
        exec_unpacked_block_mem_hle(cpu, blk, &mut penv)
    };
    match ctrl {
        Ok(OpControl::Continue) => {
            if cpu.exclusive_addr.is_some() {
                let next = env.run_exclusive_until_clear(cpu, blk, true);
                if next.is_null() {
                    RareMemAction::Exit
                } else {
                    RareMemAction::JumpBlock(next)
                }
            } else {
                RareMemAction::Continue
            }
        }
        Ok(OpControl::HleReturn(ret_pc)) => {
            cpu.retired = cpu.retired.saturating_add(1);
            env.total_steps = env.total_steps.saturating_add(1);
            env.steps_left_scratch -= 1;
            env.start_steps_left = env.steps_left_scratch;
            let next = env.resolve_from_pc_cold(cpu, ret_pc);
            if next.is_null() {
                RareMemAction::Exit
            } else {
                RareMemAction::JumpBlock(next)
            }
        }
        Ok(OpControl::Syscall(imm)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.ir.end_pc;
            env.outcome = Some(Ok(IrOutcome::Syscall(imm)));
            RareMemAction::Exit
        }
        Ok(OpControl::HostCall(target)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::HostStub(target)));
            RareMemAction::Exit
        }
        Ok(OpControl::Trap(code)) => {
            cpu.retired = cpu.retired.saturating_add(blk.packed_term.insns as u64);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
            RareMemAction::Exit
        }
        Err(e) => {
            cpu.pc = blk.start_pc;
            env.outcome = Some(Err(e));
            RareMemAction::Exit
        }
    }
}

#[cold]
#[inline(never)]
fn eval_term_slow_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    blk: &CachedBlock,
    steps_left: i64,
) -> Option<(u64, usize)> {
    match eval_term_mem(cpu, env.mem, env.arena, &mut env.interp.tlb, blk.ir.term) {
        Ok(pair) => Some(pair),
        Err(TermErr::HostStub(addr)) => {
            env.flush_retired(cpu, steps_left);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::HostStub(addr)));
            None
        }
        Err(TermErr::Trap(code)) => {
            env.flush_retired(cpu, steps_left);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Ok(IrOutcome::Trap(code, blk.start_pc)));
            None
        }
        Err(TermErr::Fault(e)) => {
            env.flush_retired(cpu, steps_left);
            cpu.pc = blk.start_pc;
            env.outcome = Some(Err(e));
            None
        }
    }
}

#[cold]
#[inline(never)]
fn handle_exit_or_stub_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    next_pc: u64,
    steps_left: i64,
) -> *const CachedBlock {
    env.flush_retired(cpu, steps_left);
    if next_pc == env.sentinel_ret_pc {
        cpu.pc = next_pc;
        env.outcome = Some(Ok(IrOutcome::Returned(cpu.gpr[0])));
        return std::ptr::null();
    }
    if next_pc.wrapping_sub(env.stub_lo) < env.stub_len {
        let sig = unsafe { (*env.sp_pending_ptr).load(Ordering::Relaxed) };
        if sig != 0 {
            cpu.pc = next_pc;
            env.outcome = Some(Ok(IrOutcome::Safepoint(sig)));
            return std::ptr::null();
        }
        if (env.fast_stub)(next_pc, &mut cpu.gpr) {
            return env.resolve_from_pc_cold(cpu, cpu.gpr[30]);
        }
        cpu.pc = next_pc;
        env.outcome = Some(Ok(IrOutcome::HostStub(next_pc)));
        return std::ptr::null();
    }
    if env.total_steps >= env.budget {
        cpu.pc = next_pc;
        env.outcome = Some(Ok(IrOutcome::Budget));
        return std::ptr::null();
    }
    // Budget > i64::MAX slice refill.
    let rem = env
        .budget
        .saturating_sub(env.total_steps)
        .min(i64::MAX as u64) as i64;
    env.start_steps_left = rem;
    env.steps_left_scratch = rem;
    env.resolve_from_pc_cold(cpu, next_pc)
}

#[cold]
#[inline(never)]
fn handle_safepoint_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    next_pc: u64,
    steps_left: i64,
    sig: i32,
) {
    env.flush_retired(cpu, steps_left);
    cpu.pc = next_pc;
    env.outcome = Some(Ok(IrOutcome::Safepoint(sig)));
}

#[cold]
#[inline(never)]
fn handle_epoch_reload_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    next_pc: u64,
    steps_left: i64,
) -> *const CachedBlock {
    env.flush_retired(cpu, steps_left);
    let live_epoch = env.shared.epoch();
    env.interp.clear_l1();
    env.interp.l1_epoch = live_epoch;
    env.cur_epoch = live_epoch;
    env.resolve_from_pc_cold(cpu, next_pc)
}

#[cold]
#[inline(never)]
fn resolve_and_link_mem<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainMemEnv<'_, L, F>,
    prev_blk: &CachedBlock,
    slot: usize,
    next_pc: u64,
    steps_left: i64,
) -> *const CachedBlock {
    let live_epoch = env.shared.epoch();
    if live_epoch != env.cur_epoch {
        env.flush_retired(cpu, steps_left);
        env.interp.clear_l1();
        env.interp.l1_epoch = live_epoch;
        env.cur_epoch = live_epoch;
        return env.resolve_from_pc_cold(cpu, next_pc);
    }
    if let Some(next_ptr) = env.interp.lookup_l1(next_pc) {
        let link_slot = slot_for_term(&prev_blk.links, prev_blk.ir.term, slot, next_pc);
        prev_blk
            .links
            .update_slot(link_slot, env.cur_epoch, next_pc, next_ptr);
        return next_ptr;
    }
    let idx = l1_index(next_pc);
    match env.interp.fill_l1_block(env.lifter, env.mem, idx, next_pc) {
        Ok(next_ptr) => {
            if env.interp.l1_epoch == env.cur_epoch {
                let link_slot = slot_for_term(&prev_blk.links, prev_blk.ir.term, slot, next_pc);
                prev_blk
                    .links
                    .update_slot(link_slot, env.cur_epoch, next_pc, next_ptr);
            } else {
                env.cur_epoch = env.interp.l1_epoch;
            }
            next_ptr
        }
        Err(e) => {
            env.flush_retired(cpu, steps_left);
            cpu.pc = next_pc;
            env.outcome = Some(Err(e));
            std::ptr::null()
        }
    }
}

/// Cohesive `#[inline(never)]` chained No-JIT interpreter hot loop for ARM64 `GuestMemory`.
///
/// Pins `cpu_ptr` (== `regs`), `mem_base`, `perm_base`, `arena_size`, `nzcv`, `cur_block`,
/// `steps_left`, `op_ptr`, `op_end`, and `env` inside ARM64 callee-saved registers (`x19..x28`)
/// across chained basic blocks, evaluating hot terminators and 2-way `BlockLinks` / L1 dispatch
/// directly in-loop with zero per-block call overhead and zero `has_exclusive` store branches.
#[inline(never)]
fn run_packed_chain_mem_hle<L: BlockLifter, F: FnMut(u64, &mut [u64; 32]) -> bool>(
    cpu: &mut IrCpuState,
    mem_base: *mut u8,
    perm_base: *const u8,
    arena_size: u64,
    first_block: *const CachedBlock,
    mut steps_left: i64,
    env: &mut ChainMemEnv<'_, L, F>,
) {
    let arena = FlatArenaView::new_zero_based(mem_base, perm_base, arena_size);
    let mut nzcv = cpu.nzcv;
    let cpu_ptr: *mut IrCpuState = cpu;
    let mut cur_block = first_block;

    'block_loop: loop {
        let blk = unsafe { &*cur_block };
        let mut op_ptr = blk.packed.as_ptr();
        let op_end = unsafe { op_ptr.add(blk.packed.len()) };

        if op_ptr == op_end {
            if !blk.ir.ops.is_empty() {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                match handle_unpacked_block_mem(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                    RareMemAction::Continue | RareMemAction::BlockOpsDone => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        steps_left = env.steps_left_scratch;
                    }
                    RareMemAction::JumpBlock(next_ptr) => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        steps_left = env.steps_left_scratch;
                        cur_block = next_ptr;
                        continue 'block_loop;
                    }
                    RareMemAction::Exit => return,
                }
            }
        } else {
            while op_ptr != op_end {
                let op = unsafe { &*op_ptr };
                op_ptr = unsafe { op_ptr.add(1) };
                let hdr = op.hdr;
                let imm = op.imm;
                dispatch_packed_op!(
                    op, hdr, imm, cpu_ptr, nzcv,
                    load64 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                        };
                        if let Some(v) = arena.read_u64(ea) {
                            unsafe {
                                *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v;
                            }
                        } else {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_load_mem(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    store64 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                        };
                        if !arena.write_u64(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                        }) {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_store_mem(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    load32 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                        };
                        if let Some(v) = arena.read_u32(ea) {
                            unsafe {
                                *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v as u64;
                            }
                        } else {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_load_mem(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    store32 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                        };
                        if !arena.write_u32(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                        }) {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_store_mem(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    extra => {
                        PK_LOAD_PAIR64 => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr)))
                                    .wrapping_add(imm)
                            };
                            if let Some((v1, v2)) = arena.read_pair_u64(ea) {
                                unsafe {
                                    let regs = flat_reg_ptr(cpu_ptr);
                                    *regs.add(PackedOp::hdr_rd(hdr)) = v1;
                                    *regs.add(PackedOp::hdr_rs1(hdr)) = v2;
                                }
                            } else {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_mem_rare(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_STORE_PAIR64 => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs3(hdr)))
                                    .wrapping_add(imm)
                            };
                            let (v1, v2) = unsafe {
                                let regs = flat_reg_ptr(cpu_ptr);
                                (
                                    *regs.add(PackedOp::hdr_rs1(hdr)),
                                    *regs.add(PackedOp::hdr_rs2(hdr)),
                                )
                            };
                            if !arena.write_pair_u64(ea, v1, v2) {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_mem_rare(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_LOAD => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => arena.read_u64(ea),
                                2 => arena.read_u32(ea).map(|v| v as u64),
                                1 => arena.read_u16(ea).map(|v| v as u64),
                                0 => arena.read_u8(ea).map(|v| v as u64),
                                _ => None,
                            };
                            if let Some(v) = hit {
                                unsafe {
                                    let regs = flat_reg_ptr(cpu_ptr);
                                    *regs.add(PackedOp::hdr_rd(hdr)) = v;
                                    *regs.add(ZERO_SLOT as usize) = 0;
                                }
                            } else {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_load_mem(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    ea,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_LOAD_SIGNED => {
                            let flags = PackedOp::hdr_flags(hdr);
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match flags & 0x07 {
                                0 => arena.read_u8(ea).map(|v| (v as i8 as i64) as u64),
                                1 => arena.read_u16(ea).map(|v| (v as i16 as i64) as u64),
                                2 => arena.read_u32(ea).map(|v| (v as i32 as i64) as u64),
                                3 => arena.read_u64(ea),
                                _ => None,
                            };
                            if let Some(v) = hit {
                                unsafe {
                                    let regs = flat_reg_ptr(cpu_ptr);
                                    *regs.add(PackedOp::hdr_rd(hdr)) = if (flags & PK_FLAG_IS64) != 0 {
                                        v
                                    } else {
                                        v as u32 as u64
                                    };
                                    *regs.add(ZERO_SLOT as usize) = 0;
                                }
                            } else {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_mem_rare(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_STORE => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => arena.write_u64(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                                }),
                                2 => arena.write_u32(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                                }),
                                1 => arena.write_u16(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u16
                                }),
                                0 => arena.write_u8(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u8
                                }),
                                _ => false,
                            };
                            if !hit {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_store_mem(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    ea,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_LOAD_PAIR => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => arena.read_pair_u64(ea),
                                2 => arena.read_pair_u32(ea),
                                _ => None,
                            };
                            if let Some((v1, v2)) = hit {
                                unsafe {
                                    let regs = flat_reg_ptr(cpu_ptr);
                                    *regs.add(PackedOp::hdr_rd(hdr)) = v1;
                                    *regs.add(PackedOp::hdr_rs1(hdr)) = v2;
                                    *regs.add(ZERO_SLOT as usize) = 0;
                                }
                            } else {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_mem_rare(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_STORE_PAIR => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs3(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => {
                                    let (v1, v2) = unsafe {
                                        let regs = flat_reg_ptr(cpu_ptr);
                                        (
                                            *regs.add(PackedOp::hdr_rs1(hdr)),
                                            *regs.add(PackedOp::hdr_rs2(hdr)),
                                        )
                                    };
                                    arena.write_pair_u64(ea, v1, v2)
                                }
                                2 => {
                                    let (v1, v2) = unsafe {
                                        let regs = flat_reg_ptr(cpu_ptr);
                                        (
                                            *regs.add(PackedOp::hdr_rs1(hdr)),
                                            *regs.add(PackedOp::hdr_rs2(hdr)),
                                        )
                                    };
                                    arena.write_pair_u32(ea, v1 as u32, v2 as u32)
                                }
                                _ => false,
                            };
                            if !hit {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_mem_rare(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                    },
                    rare => {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        let rem = unsafe {
                            std::slice::from_raw_parts(
                                op_ptr,
                                op_end.offset_from(op_ptr) as usize,
                            )
                        };
                        match handle_rare_op_mem(
                            unsafe { &mut *cpu_ptr },
                            env,
                            blk,
                            op,
                            rem,
                            steps_left,
                        ) {
                            RareMemAction::Continue => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                            }
                            RareMemAction::BlockOpsDone => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                                break;
                            }
                            RareMemAction::JumpBlock(next_ptr) => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                                steps_left = env.steps_left_scratch;
                                cur_block = next_ptr;
                                continue 'block_loop;
                            }
                            RareMemAction::Exit => return,
                        }
                    }
                );
            }
        }

        // Hot in-loop terminator evaluation + 2-way direct block chaining (nzcv & regs stay in registers).
        let term = &blk.packed_term;
        steps_left -= term.insns as i64;

        let (next_pc, slot): (u64, usize) = match term.kind {
            PT_JUMP => (term.target0, 0),
            PT_BRANCH_COND => {
                if eval_cond(nzcv, Cond::from_u8(term.flags)) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CBZ64 => {
                if unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } == 0 {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CBNZ64 => {
                if unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } != 0 {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CALL_DIRECT => {
                unsafe {
                    *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) = term.target1;
                }
                (term.target0, 0)
            }
            PT_RET => (unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) }, 2),
            PT_CMP_BRANCH => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let l = unsafe { *regs.add(term.r0 as usize) };
                let r = if (term.flags & 0x40) != 0 {
                    term.imm
                } else {
                    unsafe { *regs.add(term.r1 as usize) }
                };
                let (_, f) = sub_flags(l, r, (term.flags & 0x80) != 0);
                nzcv = f;
                if eval_cond(nzcv, Cond::from_u8(term.flags)) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_TST_BRANCH => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let l = unsafe { *regs.add(term.r0 as usize) };
                let r = if (term.flags & 0x40) != 0 {
                    term.imm
                } else {
                    unsafe { *regs.add(term.r1 as usize) }
                };
                let is_64 = (term.flags & 0x80) != 0;
                let raw = l & r;
                let res = if is_64 { raw } else { raw as u32 as u64 };
                nzcv = logic_flags(res, is_64);
                if ((nzcv & NZCV_Z) != 0) != ((term.flags & 1) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_LOAD_BRANCH_ZERO => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(term.r1 as usize)).wrapping_add(term.imm)
                };
                let fast_v = match term.flags & 0x07 {
                    3 => arena.read_u64(ea),
                    2 => arena.read_u32(ea).map(|x| x as u64),
                    _ => None,
                };
                if let Some(v) = fast_v {
                    unsafe {
                        let regs = flat_reg_ptr(cpu_ptr);
                        *regs.add(term.r0 as usize) = v;
                        *regs.add(ZERO_SLOT as usize) = 0;
                    }
                    let check = if (term.flags & 0x80) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
                    if (check == 0) != ((term.flags & 0x40) != 0) {
                        (term.target0, 0)
                    } else {
                        (term.target1, 1)
                    }
                } else {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    match eval_term_slow_mem(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                        Some(pair) => {
                            nzcv = unsafe { (*cpu_ptr).nzcv };
                            pair
                        }
                        None => return,
                    }
                }
            }
            PT_BRANCH_ZERO32 => {
                let v = unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } as u32;
                if (v == 0) != ((term.flags & 1) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_BRANCH_BIT => {
                let set =
                    ((unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } >> (term.flags & 63))
                        & 1)
                        != 0;
                if set == ((term.flags & 0x80) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CALL_INDIRECT => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let target = unsafe { *regs.add(term.r0 as usize) };
                if term.r1 < ZERO_SLOT {
                    unsafe {
                        *regs.add(term.r1 as usize) = term.target1;
                    }
                }
                (target, 2)
            }
            _ => {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                match eval_term_slow_mem(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                    Some(pair) => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        pair
                    }
                    None => return,
                }
            }
        };

        // Combined fast exit/stub/budget check (exact priority enforced inside cold helper).
        if steps_left <= 0
            || next_pc == env.sentinel_ret_pc
            || next_pc.wrapping_sub(env.stub_lo) < env.stub_len
        {
            unsafe { (*cpu_ptr).nzcv = nzcv; }
            let next_ptr =
                handle_exit_or_stub_mem(unsafe { &mut *cpu_ptr }, env, next_pc, steps_left);
            if next_ptr.is_null() {
                return;
            }
            steps_left = env.steps_left_scratch;
            cur_block = next_ptr;
            continue 'block_loop;
        }

        // Direct forward edges (`slot != 2 && next_pc > blk.start_pc`): skip safepoint & epoch
        // polls and chain directly through L1D-resident 2-way `blk.links`.
        if slot != 2 && next_pc > blk.start_pc {
            if let Some(next_ptr) = blk.links.lookup_slot(env.cur_epoch, slot, next_pc) {
                cur_block = next_ptr;
                continue 'block_loop;
            }
        } else {
            // Back-edge or indirect exit (`RET`/`BLR`/`BR`): poll safepoint + epoch so GC STW
            // and `mprotect` invalidation remain immediately responsive.
            let sig = unsafe { (*env.sp_pending_ptr).load(Ordering::Relaxed) };
            if sig != 0 {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                handle_safepoint_mem(unsafe { &mut *cpu_ptr }, env, next_pc, steps_left, sig);
                return;
            }
            if unsafe { (*env.shared_epoch_ptr).load(Ordering::Acquire) } != env.cur_epoch {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                let next_ptr =
                    handle_epoch_reload_mem(unsafe { &mut *cpu_ptr }, env, next_pc, steps_left);
                if next_ptr.is_null() {
                    return;
                }
                steps_left = env.steps_left_scratch;
                cur_block = next_ptr;
                continue 'block_loop;
            }
            if next_pc == blk.start_pc {
                continue 'block_loop;
            }
            if slot != 2 {
                if let Some(next_ptr) = blk.links.lookup_slot(env.cur_epoch, slot, next_pc) {
                    cur_block = next_ptr;
                    continue 'block_loop;
                }
            } else {
                if let Some(next_ptr) = blk.links.lookup(env.cur_epoch, next_pc) {
                    cur_block = next_ptr;
                    continue 'block_loop;
                }
                // Polymorphic `RET` / `BR` / `BLR` fast path: inline private 16K L1 hit.
                if let Some(next_ptr) = env.interp.lookup_l1(next_pc) {
                    cur_block = next_ptr;
                    continue 'block_loop;
                }
            }
        }

        // Cold link miss: look up / lift successor and populate `blk.links`.
        unsafe { (*cpu_ptr).nzcv = nzcv; }
        let next_ptr = resolve_and_link_mem(
            unsafe { &mut *cpu_ptr },
            env,
            blk,
            slot,
            next_pc,
            steps_left,
        );
        if next_ptr.is_null() {
            return;
        }
        cur_block = next_ptr;
    }
}

enum OpControl {
    Continue,
    HleReturn(u64),
    Syscall(u32),
    HostCall(u64),
    Trap(u32),
}

#[inline(always)]
pub fn pack_nzcv(n: bool, z: bool, c: bool, v: bool) -> u32 {
    ((n as u32) << 31) | ((z as u32) << 30) | ((c as u32) << 29) | ((v as u32) << 28)
}

/// Branchless ARM64 condition-code lookup table.
/// Bit `f = nzcv >> 28 = (N << 3) | (Z << 2) | (C << 1) | V` in `COND_LUT[cond]` is 1 iff `cond` holds.
const COND_LUT: [u16; 16] = [
    0xF0F0, // Eq (0): Z
    0x0F0F, // Ne (1): !Z
    0xCCCC, // Cs (2): C
    0x3333, // Cc (3): !C
    0xFF00, // Mi (4): N
    0x00FF, // Pl (5): !N
    0xAAAA, // Vs (6): V
    0x5555, // Vc (7): !V
    0x0C0C, // Hi (8): C && !Z
    0xF3F3, // Ls (9): !C || Z
    0xAA55, // Ge (10): N == V
    0x55AA, // Lt (11): N != V
    0x0A05, // Gt (12): !Z && (N == V)
    0xF5FA, // Le (13): Z || (N != V)
    0xFFFF, // Al (14): true
    0xFFFF, // Nv (15): true
];

#[inline(always)]
pub fn eval_cond(nzcv: u32, cond: Cond) -> bool {
    ((COND_LUT[(cond as usize) & 0xF] >> ((nzcv >> 28) & 0xF)) & 1) != 0
}

#[inline(always)]
fn add_with_carry(lhs: u64, rhs: u64, carry_in: u64, is_64: bool) -> (u64, u32) {
    let cin = carry_in & 1;
    if is_64 {
        let usum = (lhs as u128) + (rhs as u128) + (cin as u128);
        let res = usum as u64;
        let ssum = (lhs as i64 as i128) + (rhs as i64 as i128) + (cin as i128);
        let n = (res >> 63) != 0;
        let z = res == 0;
        let c = (usum >> 64) != 0;
        let v = (res as i64 as i128) != ssum;
        (res, pack_nzcv(n, z, c, v))
    } else {
        let l = lhs as u32;
        let r = rhs as u32;
        let usum = (l as u64) + (r as u64) + cin;
        let res = usum as u32;
        let ssum = (l as i32 as i64) + (r as i32 as i64) + (cin as i64);
        let n = (res >> 31) != 0;
        let z = res == 0;
        let c = (usum >> 32) != 0;
        let v = (res as i32 as i64) != ssum;
        (res as u64, pack_nzcv(n, z, c, v))
    }
}

#[inline(always)]
fn sub_flags64(lhs: u64, rhs: u64) -> (u64, u32) {
    let (res, borrow) = lhs.overflowing_sub(rhs);
    let (_, v) = (lhs as i64).overflowing_sub(rhs as i64);
    let n = (res >> 63) != 0;
    let z = res == 0;
    (res, pack_nzcv(n, z, !borrow, v))
}

#[inline(always)]
fn sub_flags(lhs: u64, rhs: u64, is_64: bool) -> (u64, u32) {
    if is_64 {
        sub_flags64(lhs, rhs)
    } else {
        let l = lhs as u32;
        let r = rhs as u32;
        let (res, borrow) = l.overflowing_sub(r);
        let (_, v) = (l as i32).overflowing_sub(r as i32);
        let n = (res >> 31) != 0;
        let z = res == 0;
        (res as u64, pack_nzcv(n, z, !borrow, v))
    }
}

#[inline(always)]
fn logic_flags(res: u64, is_64: bool) -> u32 {
    if is_64 {
        pack_nzcv((res >> 63) != 0, res == 0, false, false)
    } else {
        let r = res as u32;
        pack_nzcv((r >> 31) != 0, r == 0, false, false)
    }
}

#[inline]
fn width_mask(width: Width) -> u64 {
    match width {
        Width::W8 => 0xFF,
        Width::W16 => 0xFFFF,
        Width::W32 => 0xFFFF_FFFF,
        Width::W64 | Width::W128 => u64::MAX,
    }
}

#[inline]
fn effective_addr(cpu: &IrCpuState, addr_reg: RegId, offset: i64) -> u64 {
    cpu.read_gpr(addr_reg).wrapping_add(offset as u64)
}

#[inline]
fn tlb_read_u8(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64) -> Result<u8, String> {
    let (page, off) = tlb.resolve_read(mem, addr)?;
    Ok(page.read_u8(off))
}

#[inline]
fn tlb_read_u16(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64) -> Result<u16, String> {
    if (addr & PAGE_MASK) as usize + 2 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_read(mem, addr)?;
        return Ok(page.read_u16(off));
    }
    mem.read_u16(addr)
}

#[inline]
fn tlb_read_u32(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64) -> Result<u32, String> {
    if (addr & PAGE_MASK) as usize + 4 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_read(mem, addr)?;
        return Ok(page.read_u32(off));
    }
    mem.read_u32(addr)
}

#[inline]
fn tlb_read_u64(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64) -> Result<u64, String> {
    if (addr & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_read(mem, addr)?;
        return Ok(page.read_u64(off));
    }
    mem.read_u64(addr)
}

#[inline]
fn tlb_read_u128(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64) -> Result<u128, String> {
    if (addr & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_read(mem, addr)?;
        return Ok(page.read_u128(off));
    }
    mem.read_u128(addr)
}

#[inline]
fn tlb_write_u8(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64, val: u8) -> Result<(), String> {
    let (page, off) = tlb.resolve_write(mem, addr)?;
    page.write_u8(off, val);
    Ok(())
}

#[inline]
fn tlb_write_u16(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64, val: u16) -> Result<(), String> {
    if (addr & PAGE_MASK) as usize + 2 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_write(mem, addr)?;
        page.write_u16(off, val);
        return Ok(());
    }
    mem.write_u16(addr, val)
}

#[inline]
fn tlb_write_u32(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64, val: u32) -> Result<(), String> {
    if (addr & PAGE_MASK) as usize + 4 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_write(mem, addr)?;
        page.write_u32(off, val);
        return Ok(());
    }
    mem.write_u32(addr, val)
}

#[inline]
fn tlb_write_u64(tlb: &mut TlbCache, mem: &GuestMemory, addr: u64, val: u64) -> Result<(), String> {
    if (addr & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_write(mem, addr)?;
        page.write_u64(off, val);
        return Ok(());
    }
    mem.write_u64(addr, val)
}

#[inline]
fn tlb_write_u128(
    tlb: &mut TlbCache,
    mem: &GuestMemory,
    addr: u64,
    val: u128,
) -> Result<(), String> {
    if (addr & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
        let (page, off) = tlb.resolve_write(mem, addr)?;
        page.write_u128(off, val);
        return Ok(());
    }
    mem.write_u128(addr, val)
}

#[inline]
fn mem_read_u64(
    tlb: &mut TlbCache,
    mem: &GuestMemory,
    addr: u64,
    width: Width,
) -> Result<u64, String> {
    match width {
        Width::W8 => tlb_read_u8(tlb, mem, addr).map(|v| v as u64),
        Width::W16 => tlb_read_u16(tlb, mem, addr).map(|v| v as u64),
        Width::W32 => tlb_read_u32(tlb, mem, addr).map(|v| v as u64),
        Width::W64 => tlb_read_u64(tlb, mem, addr),
        Width::W128 => tlb_read_u128(tlb, mem, addr).map(|v| v as u64),
    }
}

#[inline]
fn mem_write_u64(
    tlb: &mut TlbCache,
    mem: &GuestMemory,
    addr: u64,
    val: u64,
    width: Width,
) -> Result<(), String> {
    match width {
        Width::W8 => tlb_write_u8(tlb, mem, addr, val as u8),
        Width::W16 => tlb_write_u16(tlb, mem, addr, val as u16),
        Width::W32 => tlb_write_u32(tlb, mem, addr, val as u32),
        Width::W64 => tlb_write_u64(tlb, mem, addr, val),
        Width::W128 => tlb_write_u128(tlb, mem, addr, val as u128),
    }
}

fn float_to_int_sat(val: f64, signed: bool, int_is_64: bool) -> u64 {
    if val.is_nan() {
        return 0;
    }
    let t = val.trunc();
    if signed {
        if int_is_64 {
            if t >= 9_223_372_036_854_775_808.0 {
                i64::MAX as u64
            } else if t < -9_223_372_036_854_775_808.0 {
                i64::MIN as u64
            } else {
                (t as i64) as u64
            }
        } else if t >= i32::MAX as f64 {
            (i32::MAX as u32) as u64
        } else if t <= i32::MIN as f64 {
            (i32::MIN as u32) as u64
        } else {
            ((t as i32) as u32) as u64
        }
    } else if int_is_64 {
        if t <= 0.0 {
            0
        } else if t >= 18_446_744_073_709_551_616.0 {
            u64::MAX
        } else {
            t as u64
        }
    } else if t <= 0.0 {
        0
    } else if t >= u32::MAX as f64 {
        u32::MAX as u64
    } else {
        (t as u32) as u64
    }
}

#[inline(always)]
fn exec_load_pair(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    tlb: &mut TlbCache,
    dst1: RegId,
    dst2: RegId,
    addr: RegId,
    offset: i64,
    width: Width,
) -> Result<(), String> {
    let ea1 = effective_addr(cpu, addr, offset);
    let any_fp = (dst1 >= FP_BASE && dst1 < FP_BASE + 32) || (dst2 >= FP_BASE && dst2 < FP_BASE + 32);
    if !any_fp {
        let (v1, v2) = match width {
            Width::W64 => {
                if (ea1 & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_read(mem, ea1)?;
                    (page.read_u64(off), page.read_u64(off + 8))
                } else {
                    let v1 = tlb_read_u64(tlb, mem, ea1)?;
                    let v2 = tlb_read_u64(tlb, mem, ea1.wrapping_add(8))?;
                    (v1, v2)
                }
            }
            Width::W32 => {
                if (ea1 & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_read(mem, ea1)?;
                    (page.read_u32(off) as u64, page.read_u32(off + 4) as u64)
                } else {
                    let v1 = tlb_read_u32(tlb, mem, ea1)? as u64;
                    let v2 = tlb_read_u32(tlb, mem, ea1.wrapping_add(4))? as u64;
                    (v1, v2)
                }
            }
            _ => {
                let ea2 = ea1.wrapping_add(width.bytes() as u64);
                let v1 = mem_read_u64(tlb, mem, ea1, width)?;
                let v2 = mem_read_u64(tlb, mem, ea2, width)?;
                (v1, v2)
            }
        };
        cpu.write_gpr(dst1, v1, true);
        cpu.write_gpr(dst2, v2, true);
        return Ok(());
    }

    let (v1, v2): (u128, u128) = match width {
        Width::W128 => {
            if (ea1 & PAGE_MASK) as usize + 32 <= PAGE_SIZE_USIZE {
                let (page, off) = tlb.resolve_read(mem, ea1)?;
                (page.read_u128(off), page.read_u128(off + 16))
            } else {
                let v1 = tlb_read_u128(tlb, mem, ea1)?;
                let v2 = tlb_read_u128(tlb, mem, ea1.wrapping_add(16))?;
                (v1, v2)
            }
        }
        Width::W64 => {
            if (ea1 & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
                let (page, off) = tlb.resolve_read(mem, ea1)?;
                (page.read_u64(off) as u128, page.read_u64(off + 8) as u128)
            } else {
                let v1 = tlb_read_u64(tlb, mem, ea1)? as u128;
                let v2 = tlb_read_u64(tlb, mem, ea1.wrapping_add(8))? as u128;
                (v1, v2)
            }
        }
        Width::W32 => {
            if (ea1 & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
                let (page, off) = tlb.resolve_read(mem, ea1)?;
                (page.read_u32(off) as u128, page.read_u32(off + 4) as u128)
            } else {
                let v1 = tlb_read_u32(tlb, mem, ea1)? as u128;
                let v2 = tlb_read_u32(tlb, mem, ea1.wrapping_add(4))? as u128;
                (v1, v2)
            }
        }
        _ => {
            let ea2 = ea1.wrapping_add(width.bytes() as u64);
            let v1 = mem_read_u64(tlb, mem, ea1, width)? as u128;
            let v2 = mem_read_u64(tlb, mem, ea2, width)? as u128;
            (v1, v2)
        }
    };
    cpu.write_vec(dst1, v1);
    cpu.write_vec(dst2, v2);
    Ok(())
}

#[inline(always)]
fn exec_store_pair(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    tlb: &mut TlbCache,
    src1: RegId,
    src2: RegId,
    addr: RegId,
    offset: i64,
    width: Width,
) -> Result<(), String> {
    let ea1 = effective_addr(cpu, addr, offset);
    let ea2 = ea1.wrapping_add(width.bytes() as u64);
    let any_fp = (src1 >= FP_BASE && src1 < FP_BASE + 32) || (src2 >= FP_BASE && src2 < FP_BASE + 32);
    if !any_fp {
        let v1 = cpu.read_gpr(src1);
        let v2 = cpu.read_gpr(src2);
        match width {
            Width::W64 => {
                if (ea1 & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_write(mem, ea1)?;
                    page.write_u64(off, v1);
                    page.write_u64(off + 8, v2);
                } else {
                    tlb_write_u64(tlb, mem, ea1, v1)?;
                    tlb_write_u64(tlb, mem, ea2, v2)?;
                }
            }
            Width::W32 => {
                if (ea1 & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_write(mem, ea1)?;
                    page.write_u32(off, v1 as u32);
                    page.write_u32(off + 4, v2 as u32);
                } else {
                    tlb_write_u32(tlb, mem, ea1, v1 as u32)?;
                    tlb_write_u32(tlb, mem, ea2, v2 as u32)?;
                }
            }
            _ => {
                mem_write_u64(tlb, mem, ea1, v1, width)?;
                mem_write_u64(tlb, mem, ea2, v2, width)?;
            }
        }
    } else {
        let v1 = cpu.read_vec(src1);
        let v2 = cpu.read_vec(src2);
        match width {
            Width::W128 => {
                if (ea1 & PAGE_MASK) as usize + 32 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_write(mem, ea1)?;
                    page.write_u128(off, v1);
                    page.write_u128(off + 16, v2);
                } else {
                    tlb_write_u128(tlb, mem, ea1, v1)?;
                    tlb_write_u128(tlb, mem, ea2, v2)?;
                }
            }
            Width::W64 => {
                if (ea1 & PAGE_MASK) as usize + 16 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_write(mem, ea1)?;
                    page.write_u64(off, v1 as u64);
                    page.write_u64(off + 8, v2 as u64);
                } else {
                    tlb_write_u64(tlb, mem, ea1, v1 as u64)?;
                    tlb_write_u64(tlb, mem, ea2, v2 as u64)?;
                }
            }
            Width::W32 => {
                if (ea1 & PAGE_MASK) as usize + 8 <= PAGE_SIZE_USIZE {
                    let (page, off) = tlb.resolve_write(mem, ea1)?;
                    page.write_u32(off, v1 as u32);
                    page.write_u32(off + 4, v2 as u32);
                } else {
                    tlb_write_u32(tlb, mem, ea1, v1 as u32)?;
                    tlb_write_u32(tlb, mem, ea2, v2 as u32)?;
                }
            }
            _ => {
                mem_write_u64(tlb, mem, ea1, v1 as u64, width)?;
                mem_write_u64(tlb, mem, ea2, v2 as u64, width)?;
            }
        }
    }
    if let Some(ex) = cpu.exclusive_addr {
        if ex == ea1 || ex == ea2 {
            cpu.exclusive_addr = None;
        }
    }
    Ok(())
}

#[inline(always)]
fn exec_load_abs(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    tlb: &mut TlbCache,
    dst: RegId,
    addr: u64,
    width: Width,
    signed: bool,
    is_64: bool,
) -> Result<(), String> {
    if signed {
        let v = match width {
            Width::W8 => (tlb_read_u8(tlb, mem, addr)? as i8 as i64) as u64,
            Width::W16 => (tlb_read_u16(tlb, mem, addr)? as i16 as i64) as u64,
            Width::W32 => (tlb_read_u32(tlb, mem, addr)? as i32 as i64) as u64,
            Width::W64 => tlb_read_u64(tlb, mem, addr)?,
            Width::W128 => tlb_read_u128(tlb, mem, addr)? as u64,
        };
        cpu.write_gpr(dst, v, is_64);
    } else if dst >= FP_BASE && dst < FP_BASE + 32 {
        let v = match width {
            Width::W8 => tlb_read_u8(tlb, mem, addr)? as u128,
            Width::W16 => tlb_read_u16(tlb, mem, addr)? as u128,
            Width::W32 => tlb_read_u32(tlb, mem, addr)? as u128,
            Width::W64 => tlb_read_u64(tlb, mem, addr)? as u128,
            Width::W128 => tlb_read_u128(tlb, mem, addr)?,
        };
        cpu.write_vec(dst, v);
    } else {
        let v = mem_read_u64(tlb, mem, addr, width)?;
        cpu.write_gpr(dst, v, is_64);
    }
    Ok(())
}

/// Custom memory bus interface for executing `WireIR` blocks against non-`GuestMemory`
/// address spaces (such as Win32 x86-64 `x64::memory::Memory`).
pub trait IrMemBus {
    fn read_u8(&mut self, addr: u64) -> Result<u8, String>;
    fn read_u16(&mut self, addr: u64) -> Result<u16, String>;
    fn read_u32(&mut self, addr: u64) -> Result<u32, String>;
    fn read_u64(&mut self, addr: u64) -> Result<u64, String>;
    fn read_u128(&mut self, addr: u64) -> Result<u128, String>;
    fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), String>;
    fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), String>;
    fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), String>;
    fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), String>;
    fn write_u128(&mut self, addr: u64, val: u128) -> Result<(), String>;
    fn smc_invalidated(&self) -> bool {
        false
    }
    /// Optional `FlatArena` view `(mem_base, perm_base, arena_size)` for O(1) inline
    /// No-JIT loads/stores and BCL HLE reads. Defaults to disabled `(null, null, 0)`.
    #[inline(always)]
    fn flat_arena_ptrs(&self) -> (*mut u8, *const u8, u64) {
        (std::ptr::null_mut(), std::ptr::null(), 0)
    }
    /// Optional 4 KiB-aligned guest base VA corresponding to `flat_arena_ptrs().0`.
    /// Defaults to `0` (zero-based ARM64 arena); non-zero for high-base Win64X64 windows.
    #[inline(always)]
    fn flat_guest_base(&self) -> u64 {
        0
    }
    /// Optional sparse memory read callback for `bcl_hle` when an access misses
    /// `FlatArena` (e.g. Win64 high heap/stack addresses `>= FLAT_ARENA_SIZE`).
    #[inline(always)]
    fn hle_sparse_read(
        &self,
    ) -> Option<(super::bcl_hle::SparseReadFn, *const std::ffi::c_void)> {
        None
    }
}

/// Fault metadata returned by [`exec_block_on_bus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrBusFault {
    pub pc: u64,
    pub insns_before: u32,
    pub message: String,
}

#[inline]
fn bus_read_u64<B: IrMemBus>(bus: &mut B, addr: u64, width: Width) -> Result<u64, String> {
    match width {
        Width::W8 => bus.read_u8(addr).map(|v| v as u64),
        Width::W16 => bus.read_u16(addr).map(|v| v as u64),
        Width::W32 => bus.read_u32(addr).map(|v| v as u64),
        Width::W64 => bus.read_u64(addr),
        Width::W128 => bus.read_u128(addr).map(|v| v as u64),
    }
}

#[inline]
fn bus_write_u64<B: IrMemBus>(
    bus: &mut B,
    addr: u64,
    val: u64,
    width: Width,
) -> Result<(), String> {
    match width {
        Width::W8 => bus.write_u8(addr, val as u8),
        Width::W16 => bus.write_u16(addr, val as u16),
        Width::W32 => bus.write_u32(addr, val as u32),
        Width::W64 => bus.write_u64(addr, val),
        Width::W128 => bus.write_u128(addr, val as u128),
    }
}

#[inline]
fn exec_load_pair_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    bus: &mut B,
    dst1: RegId,
    dst2: RegId,
    addr: RegId,
    offset: i64,
    width: Width,
) -> Result<(), String> {
    let ea1 = effective_addr(cpu, addr, offset);
    let ea2 = ea1.wrapping_add(width.bytes() as u64);
    let any_fp =
        (dst1 >= FP_BASE && dst1 < FP_BASE + 32) || (dst2 >= FP_BASE && dst2 < FP_BASE + 32);
    if !any_fp {
        let v1 = bus_read_u64(bus, ea1, width)?;
        let v2 = bus_read_u64(bus, ea2, width)?;
        cpu.write_gpr(dst1, v1, true);
        cpu.write_gpr(dst2, v2, true);
    } else {
        let (v1, v2) = match width {
            Width::W128 => (bus.read_u128(ea1)?, bus.read_u128(ea2)?),
            _ => (
                bus_read_u64(bus, ea1, width)? as u128,
                bus_read_u64(bus, ea2, width)? as u128,
            ),
        };
        cpu.write_vec(dst1, v1);
        cpu.write_vec(dst2, v2);
    }
    Ok(())
}

#[inline]
fn exec_store_pair_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    bus: &mut B,
    src1: RegId,
    src2: RegId,
    addr: RegId,
    offset: i64,
    width: Width,
) -> Result<(), String> {
    let ea1 = effective_addr(cpu, addr, offset);
    let ea2 = ea1.wrapping_add(width.bytes() as u64);
    let any_fp =
        (src1 >= FP_BASE && src1 < FP_BASE + 32) || (src2 >= FP_BASE && src2 < FP_BASE + 32);
    if !any_fp {
        let v1 = cpu.read_gpr(src1);
        let v2 = cpu.read_gpr(src2);
        bus_write_u64(bus, ea1, v1, width)?;
        bus_write_u64(bus, ea2, v2, width)?;
    } else {
        let v1 = cpu.read_vec(src1);
        let v2 = cpu.read_vec(src2);
        match width {
            Width::W128 => {
                bus.write_u128(ea1, v1)?;
                bus.write_u128(ea2, v2)?;
            }
            _ => {
                bus_write_u64(bus, ea1, v1 as u64, width)?;
                bus_write_u64(bus, ea2, v2 as u64, width)?;
            }
        }
    }
    if let Some(ex) = cpu.exclusive_addr {
        if ex == ea1 || ex == ea2 {
            cpu.exclusive_addr = None;
        }
    }
    Ok(())
}

#[inline]
fn exec_load_abs_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    bus: &mut B,
    dst: RegId,
    addr: u64,
    width: Width,
    signed: bool,
    is_64: bool,
) -> Result<(), String> {
    if signed {
        let v = match width {
            Width::W8 => (bus.read_u8(addr)? as i8 as i64) as u64,
            Width::W16 => (bus.read_u16(addr)? as i16 as i64) as u64,
            Width::W32 => (bus.read_u32(addr)? as i32 as i64) as u64,
            Width::W64 => bus.read_u64(addr)?,
            Width::W128 => bus.read_u128(addr)? as u64,
        };
        cpu.write_gpr(dst, v, is_64);
    } else if dst >= FP_BASE && dst < FP_BASE + 32 {
        let v = match width {
            Width::W8 => bus.read_u8(addr)? as u128,
            Width::W16 => bus.read_u16(addr)? as u128,
            Width::W32 => bus.read_u32(addr)? as u128,
            Width::W64 => bus.read_u64(addr)? as u128,
            Width::W128 => bus.read_u128(addr)?,
        };
        cpu.write_vec(dst, v);
    } else {
        let v = bus_read_u64(bus, addr, width)?;
        cpu.write_gpr(dst, v, is_64);
    }
    Ok(())
}

#[inline]
fn exec_op_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    bus: &mut B,
    op: WireOp,
) -> Result<OpControl, String> {
    match op {
        WireOp::Load {
            dst,
            addr,
            offset,
            width,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            if dst >= FP_BASE && dst < FP_BASE + 32 {
                let v = match width {
                    Width::W8 => bus.read_u8(ea)? as u128,
                    Width::W16 => bus.read_u16(ea)? as u128,
                    Width::W32 => bus.read_u32(ea)? as u128,
                    Width::W64 => bus.read_u64(ea)? as u128,
                    Width::W128 => bus.read_u128(ea)?,
                };
                cpu.write_vec(dst, v);
            } else {
                let v = bus_read_u64(bus, ea, width)?;
                cpu.write_gpr(dst, v, true);
            }
            Ok(OpControl::Continue)
        }
        WireOp::LoadPair {
            dst1,
            dst2,
            addr,
            offset,
            width,
        } => {
            exec_load_pair_bus(cpu, bus, dst1, dst2, addr, offset, width)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadAbs {
            dst,
            addr,
            width,
            signed,
            is_64,
        } => {
            exec_load_abs_bus(cpu, bus, dst, addr, width, signed, is_64)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadSigned {
            dst,
            addr,
            offset,
            width,
            is_64,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            let v = match width {
                Width::W8 => (bus.read_u8(ea)? as i8 as i64) as u64,
                Width::W16 => (bus.read_u16(ea)? as i16 as i64) as u64,
                Width::W32 => (bus.read_u32(ea)? as i32 as i64) as u64,
                Width::W64 => bus.read_u64(ea)?,
                Width::W128 => bus.read_u128(ea)? as u64,
            };
            cpu.write_gpr(dst, v, is_64);
            Ok(OpControl::Continue)
        }
        WireOp::Store {
            src,
            addr,
            offset,
            width,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            if src >= FP_BASE && src < FP_BASE + 32 {
                let v = cpu.read_vec(src);
                match width {
                    Width::W8 => bus.write_u8(ea, v as u8)?,
                    Width::W16 => bus.write_u16(ea, v as u16)?,
                    Width::W32 => bus.write_u32(ea, v as u32)?,
                    Width::W64 => bus.write_u64(ea, v as u64)?,
                    Width::W128 => bus.write_u128(ea, v)?,
                }
            } else {
                bus_write_u64(bus, ea, cpu.read_gpr(src), width)?;
            }
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::StorePair {
            src1,
            src2,
            addr,
            offset,
            width,
        } => {
            exec_store_pair_bus(cpu, bus, src1, src2, addr, offset, width)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadExclusive { dst, addr, width } => {
            let ea = cpu.read_gpr(addr);
            let v = bus_read_u64(bus, ea, width)?;
            cpu.exclusive_addr = Some(ea);
            cpu.exclusive_val = v;
            cpu.write_gpr(dst, v, true);
            Ok(OpControl::Continue)
        }
        WireOp::StoreExclusive {
            status,
            src,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let ok = if cpu.exclusive_addr == Some(ea) {
                let val = cpu.read_gpr(src);
                let mask = width_mask(width);
                let exp = cpu.exclusive_val & mask;
                let old = bus_read_u64(bus, ea, width)?;
                if (old & mask) == exp {
                    bus_write_u64(bus, ea, val, width)?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            cpu.exclusive_addr = None;
            cpu.write_gpr(status, u64::from(!ok), false);
            Ok(OpControl::Continue)
        }
        WireOp::AtomicCas {
            dst,
            expected,
            desired,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let mask = width_mask(width);
            let exp = cpu.read_gpr(expected) & mask;
            let des = cpu.read_gpr(desired);
            let old = bus_read_u64(bus, ea, width)?;
            if (old & mask) == exp {
                bus_write_u64(bus, ea, des, width)?;
            }
            cpu.write_gpr(dst, old, true);
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::AtomicRmw {
            kind,
            dst,
            value,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let rhs = cpu.read_gpr(value);
            let mask = width_mask(width);
            let old = bus_read_u64(bus, ea, width)?;
            let new_val = match kind {
                AtomicRmwKind::Add => old.wrapping_add(rhs) & mask,
                AtomicRmwKind::And => (old & rhs) & mask,
                AtomicRmwKind::Or => (old | rhs) & mask,
                AtomicRmwKind::Xor => (old ^ rhs) & mask,
                AtomicRmwKind::Swp => rhs & mask,
            };
            bus_write_u64(bus, ea, new_val, width)?;
            cpu.write_gpr(dst, old, true);
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::MemoryBarrier => {
            fence(Ordering::SeqCst);
            Ok(OpControl::Continue)
        }
        other => exec_pure_op(cpu, other),
    }
}

/// Outcome returned by [`exec_chain_on_bus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChainStop {
    StopPc(u64),
    Budget(u64),
    Miss(u64),
    Fault(IrBusFault),
}

#[inline(always)]
fn eval_term_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    bus: &mut B,
    block: &IrBlock,
) -> Result<(u64, usize), IrBusFault> {
    let insn_count = block.guest_insns.max(1) as u64;
    let pair = match block.term {
        BlockTerm::Fallthrough(next) | BlockTerm::Jump(next) => (next, 0),
        BlockTerm::BranchCond {
            cond,
            target,
            fallthrough,
        } => {
            if eval_cond(cpu.nzcv, cond) {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::BranchZero {
            reg,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let is_zero = cpu.read_gpr_sized(reg, is_64) == 0;
            if is_zero != nonzero {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::BranchBit {
            reg,
            bit,
            nonzero,
            target,
            fallthrough,
        } => {
            let set = ((cpu.read_gpr(reg) >> (bit & 63)) & 1) != 0;
            if set == nonzero {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::CmpBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            cond,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let (_, nzcv) = sub_flags(cpu.read_gpr(lhs), r, is_64);
            cpu.nzcv = nzcv;
            if eval_cond(nzcv, cond) {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::TstBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let nzcv = logic_flags(cpu.read_gpr(lhs) & r, is_64);
            cpu.nzcv = nzcv;
            if ((nzcv & NZCV_Z) != 0) != nonzero {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::LoadBranchZero {
            reg,
            addr,
            offset,
            width,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            let v = match bus_read_u64(bus, ea, width) {
                Ok(v) => v,
                Err(message) => {
                    cpu.pc = block.start_pc;
                    cpu.retired = cpu.retired.saturating_add(insn_count);
                    return Err(IrBusFault {
                        pc: block.start_pc,
                        insns_before: block.guest_insns,
                        message,
                    });
                }
            };
            cpu.write_gpr(reg, v, true);
            let check = if is_64 { v } else { v as u32 as u64 };
            if (check == 0) != nonzero {
                (target, 0)
            } else {
                (fallthrough, 1)
            }
        }
        BlockTerm::IndirectJump(reg) | BlockTerm::Return(reg) => (cpu.read_gpr(reg), 0),
        BlockTerm::CallDirect {
            target,
            ret_pc,
            link_reg,
        } => {
            cpu.write_gpr(link_reg, ret_pc, true);
            (target, 0)
        }
        BlockTerm::CallIndirect {
            reg,
            ret_pc,
            link_reg,
        } => {
            let target = cpu.read_gpr(reg);
            cpu.write_gpr(link_reg, ret_pc, true);
            (target, 0)
        }
        BlockTerm::HostStub(addr) => {
            cpu.pc = block.start_pc;
            cpu.retired = cpu.retired.saturating_add(insn_count);
            return Err(IrBusFault {
                pc: block.start_pc,
                insns_before: block.guest_insns,
                message: format!("HostStub({addr:#x}) not supported on IrMemBus"),
            });
        }
        BlockTerm::Trap(code) => {
            cpu.pc = block.start_pc;
            cpu.retired = cpu.retired.saturating_add(insn_count);
            return Err(IrBusFault {
                pc: block.start_pc,
                insns_before: block.guest_insns,
                message: format!("Trap({code:#x}) not supported on IrMemBus"),
            });
        }
    };
    Ok(pair)
}

/// Cold fallback context bundled into a single pointer register so bus cold helpers
/// stay compact (`x0..x4`, zero stack arguments).
struct PackedBusEnv<'a, B: IrMemBus> {
    bus: &'a mut B,
    hle_stats: Option<&'a BclHleStats>,
    allow_hle: bool,
    arena: FlatArenaView,
}

#[cold]
#[inline(never)]
fn exec_packed_rare_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    env: &mut PackedBusEnv<'_, B>,
    block: &CachedBlock,
    op: &PackedOp,
) -> Result<Option<u64>, IrBusFault> {
    let arena = env.arena;
    let hdr = op.hdr;
    let imm = op.imm;
    let flags = PackedOp::hdr_flags(hdr);
    let rd = PackedOp::hdr_rd(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let rs2 = PackedOp::hdr_rs2(hdr);
    let rs3 = PackedOp::hdr_rs3(hdr);
    let op_idx = PackedOp::hdr_aux(hdr) as usize;
    let make_fault = |cpu: &mut IrCpuState, idx: usize, message: String| {
        let (fault_pc, insns_before) = block.ir.fault_info_for_op(idx);
        cpu.pc = fault_pc;
        cpu.retired = cpu.retired.saturating_add(insns_before as u64);
        IrBusFault {
            pc: fault_pc,
            insns_before,
            message,
        }
    };
    match PackedOp::hdr_op(hdr) {
        PK_BCL_HLE => {
            if !env.allow_hle {
                return Ok(None);
            }
            if let Some(entry) = BclHleEntry::unpack(imm) {
                let view = FlatMemView::from_raw_with_base_and_sparse(
                    arena.mem_base as *const u8,
                    arena.perm_base,
                    arena.arena_size,
                    arena.guest_base,
                    env.bus.hle_sparse_read(),
                );
                if let HleResult::Handled { ret_pc } =
                    dispatch_bcl_hle(entry, &mut cpu.gpr, view, env.hle_stats)
                {
                    return Ok(Some(ret_pc));
                }
            }
            Ok(None)
        }
        PK_LOAD_SIGNED => {
            let ea = cpu.flat_regs()[rs1].wrapping_add(imm);
            let width = width_from_flags(flags);
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let fast = match width {
                Width::W8 => arena.read_u8(ea).map(|x| (x as i8 as i64) as u64),
                Width::W16 => arena.read_u16(ea).map(|x| (x as i16 as i64) as u64),
                Width::W32 => arena.read_u32(ea).map(|x| (x as i32 as i64) as u64),
                Width::W64 => arena.read_u64(ea),
                Width::W128 => arena.read_u128(ea).map(|x| x as u64),
            };
            let v = match fast {
                Some(v) => v,
                None => match width {
                    Width::W8 => env.bus.read_u8(ea).map(|x| (x as i8 as i64) as u64),
                    Width::W16 => env.bus.read_u16(ea).map(|x| (x as i16 as i64) as u64),
                    Width::W32 => env.bus.read_u32(ea).map(|x| (x as i32 as i64) as u64),
                    Width::W64 => env.bus.read_u64(ea),
                    Width::W128 => env.bus.read_u128(ea).map(|x| x as u64),
                }
                .map_err(|m| make_fault(cpu, op_idx, m))?,
            };
            let regs = cpu.flat_regs_mut();
            if rd != ZERO_SLOT as usize {
                regs[rd] = if is_64 { v } else { v as u32 as u64 };
            }
            Ok(None)
        }
        PK_LOAD_ABS => {
            let width = width_from_flags(flags);
            let signed = (flags & PK_FLAG_SIGNED) != 0;
            let is_64 = (flags & PK_FLAG_IS64) != 0;
            let addr = imm;
            if (flags & PK_FLAG_FP1) != 0 {
                let fast = match width {
                    Width::W64 => arena.read_u64(addr).map(|x| x as u128),
                    Width::W32 => arena.read_u32(addr).map(|x| x as u128),
                    Width::W128 => arena.read_u128(addr),
                    Width::W16 => arena.read_u16(addr).map(|x| x as u128),
                    Width::W8 => arena.read_u8(addr).map(|x| x as u128),
                };
                if let Some(v) = fast {
                    cpu.vec[rd] = v;
                    return Ok(None);
                }
            } else {
                let fast = if signed {
                    match width {
                        Width::W8 => arena.read_u8(addr).map(|x| (x as i8 as i64) as u64),
                        Width::W16 => arena.read_u16(addr).map(|x| (x as i16 as i64) as u64),
                        Width::W32 => arena.read_u32(addr).map(|x| (x as i32 as i64) as u64),
                        Width::W64 => arena.read_u64(addr),
                        Width::W128 => arena.read_u128(addr).map(|x| x as u64),
                    }
                } else {
                    match width {
                        Width::W8 => arena.read_u8(addr).map(|x| x as u64),
                        Width::W16 => arena.read_u16(addr).map(|x| x as u64),
                        Width::W32 => arena.read_u32(addr).map(|x| x as u64),
                        Width::W64 => arena.read_u64(addr),
                        Width::W128 => arena.read_u128(addr).map(|x| x as u64),
                    }
                };
                if let Some(v) = fast {
                    let regs = cpu.flat_regs_mut();
                    if rd != ZERO_SLOT as usize {
                        regs[rd] = if is_64 { v } else { v as u32 as u64 };
                    }
                    return Ok(None);
                }
            }
            let dst = fp_or_gpr_reg(rd as u8, (flags & PK_FLAG_FP1) != 0);
            exec_load_abs_bus(cpu, env.bus, dst, addr, width, signed, is_64)
                .map_err(|m| make_fault(cpu, op_idx, m))?;
            Ok(None)
        }
        PK_LOAD_PAIR | PK_LOAD_PAIR64 => {
            let width = width_from_flags(flags);
            let dst1 = fp_or_gpr_reg(rd as u8, (flags & PK_FLAG_FP1) != 0);
            let dst2 = fp_or_gpr_reg(rs1 as u8, (flags & PK_FLAG_FP2) != 0);
            let addr = reg_from_flat_slot(rs2 as u8);
            exec_load_pair_bus(cpu, env.bus, dst1, dst2, addr, imm as i64, width)
                .map_err(|m| make_fault(cpu, op_idx, m))?;
            Ok(None)
        }
        PK_STORE_PAIR | PK_STORE_PAIR64 => {
            let width = width_from_flags(flags);
            let src1 = fp_or_gpr_reg(rs1 as u8, (flags & PK_FLAG_FP1) != 0);
            let src2 = fp_or_gpr_reg(rs2 as u8, (flags & PK_FLAG_FP2) != 0);
            let addr = reg_from_flat_slot(rs3 as u8);
            exec_store_pair_bus(cpu, env.bus, src1, src2, addr, imm as i64, width)
                .map_err(|m| make_fault(cpu, op_idx, m))?;
            Ok(None)
        }
        PK_EXT => {
            let orig_idx = op_idx;
            let orig = block.ir.ops[orig_idx];
            match exec_op_bus(cpu, env.bus, orig) {
                Ok(OpControl::Continue) => Ok(None),
                Ok(OpControl::HleReturn(ret_pc)) => Ok(Some(ret_pc)),
                Ok(OpControl::Syscall(imm)) => Err(make_fault(
                    cpu,
                    orig_idx,
                    format!("Syscall({imm:#x}) not supported on IrMemBus"),
                )),
                Ok(OpControl::HostCall(target)) => Err(make_fault(
                    cpu,
                    orig_idx,
                    format!("HostCall({target:#x}) not supported on IrMemBus"),
                )),
                Ok(OpControl::Trap(code)) => Err(make_fault(
                    cpu,
                    orig_idx,
                    format!("Trap({code:#x}) not supported on IrMemBus"),
                )),
                Err(msg) => Err(make_fault(cpu, orig_idx, msg)),
            }
        }
        _ => {
            exec_packed_pure(cpu, op);
            Ok(None)
        }
    }
}

#[cold]
#[inline(never)]
fn exec_packed_slow_load_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    env: &mut PackedBusEnv<'_, B>,
    block: &CachedBlock,
    op: &PackedOp,
    ea: u64,
) -> Result<(), IrBusFault> {
    let arena = env.arena;
    let hdr = op.hdr;
    let flags = PackedOp::hdr_flags(hdr);
    let rd = PackedOp::hdr_rd(hdr);
    let op_idx = PackedOp::hdr_aux(hdr) as usize;
    let make_fault = |cpu: &mut IrCpuState, message: String| {
        let (fault_pc, insns_before) = block.ir.fault_info_for_op(op_idx);
        cpu.pc = fault_pc;
        cpu.retired = cpu.retired.saturating_add(insns_before as u64);
        IrBusFault {
            pc: fault_pc,
            insns_before,
            message,
        }
    };
    let width = width_from_flags(flags);
    if (flags & PK_FLAG_FP1) != 0 {
        let fast = match width {
            Width::W64 => arena.read_u64(ea).map(|x| x as u128),
            Width::W32 => arena.read_u32(ea).map(|x| x as u128),
            Width::W128 => arena.read_u128(ea),
            Width::W16 => arena.read_u16(ea).map(|x| x as u128),
            Width::W8 => arena.read_u8(ea).map(|x| x as u128),
        };
        let v = match fast {
            Some(v) => v,
            None => match width {
                Width::W8 => env.bus.read_u8(ea).map(|x| x as u128),
                Width::W16 => env.bus.read_u16(ea).map(|x| x as u128),
                Width::W32 => env.bus.read_u32(ea).map(|x| x as u128),
                Width::W64 => env.bus.read_u64(ea).map(|x| x as u128),
                Width::W128 => env.bus.read_u128(ea),
            }
            .map_err(|m| make_fault(cpu, m))?,
        };
        cpu.vec[rd] = v;
    } else {
        let fast = match width {
            Width::W64 => arena.read_u64(ea),
            Width::W32 => arena.read_u32(ea).map(|x| x as u64),
            Width::W16 => arena.read_u16(ea).map(|x| x as u64),
            Width::W8 => arena.read_u8(ea).map(|x| x as u64),
            Width::W128 => arena.read_u128(ea).map(|x| x as u64),
        };
        let v = match fast {
            Some(v) => v,
            None => bus_read_u64(env.bus, ea, width).map_err(|m| make_fault(cpu, m))?,
        };
        let regs = cpu.flat_regs_mut();
        if rd != ZERO_SLOT as usize {
            regs[rd] = v;
        }
    }
    Ok(())
}

#[cold]
#[inline(never)]
fn exec_packed_slow_store_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    env: &mut PackedBusEnv<'_, B>,
    block: &CachedBlock,
    op: &PackedOp,
    ea: u64,
) -> Result<(), IrBusFault> {
    let arena = env.arena;
    let hdr = op.hdr;
    let flags = PackedOp::hdr_flags(hdr);
    let rs1 = PackedOp::hdr_rs1(hdr);
    let op_idx = PackedOp::hdr_aux(hdr) as usize;
    let make_fault = |cpu: &mut IrCpuState, message: String| {
        let (fault_pc, insns_before) = block.ir.fault_info_for_op(op_idx);
        cpu.pc = fault_pc;
        cpu.retired = cpu.retired.saturating_add(insns_before as u64);
        IrBusFault {
            pc: fault_pc,
            insns_before,
            message,
        }
    };
    let width = width_from_flags(flags);
    if (flags & PK_FLAG_FP1) != 0 {
        let v = cpu.vec[rs1];
        let hit = match width {
            Width::W64 => arena.write_u64(ea, v as u64),
            Width::W32 => arena.write_u32(ea, v as u32),
            Width::W128 => arena.write_u128(ea, v),
            Width::W16 => arena.write_u16(ea, v as u16),
            Width::W8 => arena.write_u8(ea, v as u8),
        };
        if !hit {
            match width {
                Width::W8 => env.bus.write_u8(ea, v as u8),
                Width::W16 => env.bus.write_u16(ea, v as u16),
                Width::W32 => env.bus.write_u32(ea, v as u32),
                Width::W64 => env.bus.write_u64(ea, v as u64),
                Width::W128 => env.bus.write_u128(ea, v),
            }
            .map_err(|m| make_fault(cpu, m))?;
        }
    } else {
        let v = cpu.flat_regs()[rs1];
        let hit = match width {
            Width::W64 => arena.write_u64(ea, v),
            Width::W32 => arena.write_u32(ea, v as u32),
            Width::W16 => arena.write_u16(ea, v as u16),
            Width::W8 => arena.write_u8(ea, v as u8),
            Width::W128 => arena.write_u128(ea, v as u128),
        };
        if !hit {
            bus_write_u64(env.bus, ea, v, width).map_err(|m| make_fault(cpu, m))?;
        }
    }
    Ok(())
}

/// Cold exclusive-aware packed-op executor for `IrMemBus`, entered ONLY when an active
/// `LDXR` reservation (`cpu.exclusive_addr.is_some()`) exists.
#[cold]
#[inline(never)]
fn exec_packed_tail_exclusive_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    env: &mut PackedBusEnv<'_, B>,
    block: &CachedBlock,
    ops: &[PackedOp],
) -> Result<Option<u64>, IrBusFault> {
    for op in ops {
        let hdr = op.hdr;
        match PackedOp::hdr_op(hdr) {
            PK_LOAD64 | PK_LOAD32 | PK_LOAD => {
                let ea = cpu.flat_regs()[PackedOp::hdr_rs1(hdr)].wrapping_add(op.imm);
                exec_packed_slow_load_bus(cpu, env, block, op, ea)?;
            }
            PK_STORE64 | PK_STORE32 | PK_STORE => {
                let ea = cpu.flat_regs()[PackedOp::hdr_rs2(hdr)].wrapping_add(op.imm);
                exec_packed_slow_store_bus(cpu, env, block, op, ea)?;
                if cpu.exclusive_addr == Some(ea) {
                    cpu.exclusive_addr = None;
                }
            }
            _ => {
                if let Some(ret_pc) = exec_packed_rare_bus(cpu, env, block, op)? {
                    return Ok(Some(ret_pc));
                }
            }
        }
    }
    Ok(None)
}

#[cold]
#[inline(never)]
fn exec_unpacked_block_bus<B: IrMemBus>(
    cpu: &mut IrCpuState,
    block: &CachedBlock,
    env: &mut PackedBusEnv<'_, B>,
) -> Result<Option<u64>, IrBusFault> {
    let make_fault = |cpu: &mut IrCpuState, op_idx: usize, message: String| {
        let (fault_pc, insns_before) = block.ir.fault_info_for_op(op_idx);
        cpu.pc = fault_pc;
        cpu.retired = cpu.retired.saturating_add(insns_before as u64);
        IrBusFault {
            pc: fault_pc,
            insns_before,
            message,
        }
    };
    if env.allow_hle {
        if let Some(entry) = block.hle {
            let view = FlatMemView::from_raw_with_base_and_sparse(
                env.arena.mem_base as *const u8,
                env.arena.perm_base,
                env.arena.arena_size,
                env.arena.guest_base,
                env.bus.hle_sparse_read(),
            );
            if let HleResult::Handled { ret_pc } =
                dispatch_bcl_hle(entry, &mut cpu.gpr, view, env.hle_stats)
            {
                return Ok(Some(ret_pc));
            }
        }
    }
    for (op_idx, &op) in block.ir.ops.iter().enumerate() {
        match exec_op_bus(cpu, env.bus, op) {
            Ok(OpControl::Continue) => {}
            Ok(OpControl::HleReturn(ret_pc)) => return Ok(Some(ret_pc)),
            Ok(OpControl::Syscall(imm)) => {
                return Err(make_fault(
                    cpu,
                    op_idx,
                    format!("Syscall({imm:#x}) not supported on IrMemBus"),
                ));
            }
            Ok(OpControl::HostCall(target)) => {
                return Err(make_fault(
                    cpu,
                    op_idx,
                    format!("HostCall({target:#x}) not supported on IrMemBus"),
                ));
            }
            Ok(OpControl::Trap(code)) => {
                return Err(make_fault(
                    cpu,
                    op_idx,
                    format!("Trap({code:#x}) not supported on IrMemBus"),
                ));
            }
            Err(msg) => return Err(make_fault(cpu, op_idx, msg)),
        }
    }
    Ok(None)
}

/// Cold context bundled into a single pointer register (`x28`) for `run_packed_chain_bus`,
/// keeping all hot state (`cpu_ptr`, `mem_base`, `perm_base`, `arena_size`, `nzcv`, `cur_block`,
/// `steps_left`, `op_ptr`, `op_end`, `env`) pinned in ARM64 callee-saved registers across
/// chained Win64X64 / bus basic blocks with zero per-block call overhead and zero stack spills.
struct ChainBusEnv<'a, B: IrMemBus, F: Fn(u64) -> bool> {
    cache: &'a SharedBlockCache,
    shared_epoch_ptr: *const AtomicU64,
    epoch: u64,
    bus: &'a mut B,
    hle_stats: Option<&'a BclHleStats>,
    arena: FlatArenaView,
    sentinel_pc: u64,
    is_stop: F,
    budget: u64,
    total_steps: u64,
    start_steps_left: i64,
    steps_left_scratch: i64,
    allow_hle: bool,
    stop: Option<ChainStop>,
}

enum RareBusAction {
    Continue,
    BlockOpsDone,
    JumpBlock(*const CachedBlock),
    Exit,
}

impl<B: IrMemBus, F: Fn(u64) -> bool> ChainBusEnv<'_, B, F> {
    #[inline(always)]
    fn flush_retired(&mut self, cpu: &mut IrCpuState, steps_left: i64) {
        let delta = (self.start_steps_left as u64).wrapping_sub(steps_left as u64);
        cpu.retired = cpu.retired.saturating_add(delta);
        self.total_steps = self.total_steps.saturating_add(delta);
        self.start_steps_left = steps_left;
        self.steps_left_scratch = steps_left;
    }

    #[cold]
    #[inline(never)]
    fn finish_hle_return(&mut self, cpu: &mut IrCpuState, ret_pc: u64) -> *const CachedBlock {
        cpu.retired = cpu.retired.saturating_add(1);
        self.total_steps = self.total_steps.saturating_add(1);
        self.steps_left_scratch -= 1;
        self.start_steps_left = self.steps_left_scratch;
        cpu.pc = ret_pc;

        if self.bus.smc_invalidated() || self.cache.epoch() != self.epoch {
            self.stop = Some(ChainStop::Miss(ret_pc));
            return std::ptr::null();
        }
        if ret_pc == self.sentinel_pc || (self.is_stop)(ret_pc) {
            self.stop = Some(ChainStop::StopPc(ret_pc));
            return std::ptr::null();
        }
        if self.total_steps >= self.budget {
            self.stop = Some(ChainStop::Budget(ret_pc));
            return std::ptr::null();
        }
        if self.steps_left_scratch <= 0 {
            let rem = self
                .budget
                .saturating_sub(self.total_steps)
                .min(i64::MAX as u64) as i64;
            self.start_steps_left = rem;
            self.steps_left_scratch = rem;
        }
        if let Some(next_ptr) = self.cache.get_cached_ptr(ret_pc) {
            if self.cache.epoch() == self.epoch {
                return next_ptr;
            }
        }
        self.stop = Some(ChainStop::Miss(ret_pc));
        std::ptr::null()
    }

    #[cold]
    #[inline(never)]
    fn run_exclusive_until_clear(
        &mut self,
        cpu: &mut IrCpuState,
        mut cur_block: *const CachedBlock,
        mut current_block_ops_done: bool,
    ) -> *const CachedBlock {
        while !cur_block.is_null() {
            let blk = unsafe { &*cur_block };
            if !current_block_ops_done {
                let allow_hle = self.allow_hle;
                self.allow_hle = true;
                let hle_ret = if !blk.packed.is_empty() {
                    let mut penv = PackedBusEnv {
                        bus: self.bus,
                        hle_stats: self.hle_stats,
                        allow_hle,
                        arena: self.arena,
                    };
                    exec_packed_tail_exclusive_bus(cpu, &mut penv, blk, &blk.packed)
                } else if !blk.ir.ops.is_empty() {
                    let mut penv = PackedBusEnv {
                        bus: self.bus,
                        hle_stats: self.hle_stats,
                        allow_hle,
                        arena: self.arena,
                    };
                    exec_unpacked_block_bus(cpu, blk, &mut penv)
                } else {
                    Ok(None)
                };
                match hle_ret {
                    Ok(Some(ret_pc)) => {
                        cur_block = self.finish_hle_return(cpu, ret_pc);
                        current_block_ops_done = false;
                        if cur_block.is_null() || cpu.exclusive_addr.is_none() {
                            return cur_block;
                        }
                        continue;
                    }
                    Ok(None) => {}
                    Err(fault) => {
                        self.stop = Some(ChainStop::Fault(fault));
                        return std::ptr::null();
                    }
                }
            }
            current_block_ops_done = false;

            let (next_pc, slot) = match eval_term_bus(cpu, self.bus, &blk.ir) {
                Ok(pair) => pair,
                Err(fault) => {
                    self.stop = Some(ChainStop::Fault(fault));
                    return std::ptr::null();
                }
            };
            let insns = blk.packed_term.insns as u64;
            cpu.retired = cpu.retired.saturating_add(insns);
            self.total_steps = self.total_steps.saturating_add(insns);
            self.steps_left_scratch -= insns as i64;
            self.start_steps_left = self.steps_left_scratch;
            cpu.pc = next_pc;

            if self.bus.smc_invalidated() || self.cache.epoch() != self.epoch {
                self.stop = Some(ChainStop::Miss(next_pc));
                return std::ptr::null();
            }
            if next_pc == self.sentinel_pc || (self.is_stop)(next_pc) {
                self.stop = Some(ChainStop::StopPc(next_pc));
                return std::ptr::null();
            }
            if self.total_steps >= self.budget {
                self.stop = Some(ChainStop::Budget(next_pc));
                return std::ptr::null();
            }
            if self.steps_left_scratch <= 0 {
                let rem = self
                    .budget
                    .saturating_sub(self.total_steps)
                    .min(i64::MAX as u64) as i64;
                self.start_steps_left = rem;
                self.steps_left_scratch = rem;
            }
            let next_ptr = if next_pc == blk.start_pc {
                blk.links.update_slot(slot, self.epoch, next_pc, cur_block);
                cur_block
            } else if let Some(p) = blk.links.lookup(self.epoch, next_pc) {
                p
            } else if let Some(p) = self.cache.get_cached_ptr(next_pc) {
                if self.cache.epoch() == self.epoch {
                    let link_slot = slot_for_term(&blk.links, blk.ir.term, slot, next_pc);
                    blk.links.update_slot(link_slot, self.epoch, next_pc, p);
                    p
                } else {
                    self.stop = Some(ChainStop::Miss(next_pc));
                    return std::ptr::null();
                }
            } else {
                self.stop = Some(ChainStop::Miss(next_pc));
                return std::ptr::null();
            };
            cur_block = next_ptr;
            if cpu.exclusive_addr.is_none() {
                return cur_block;
            }
        }
        std::ptr::null()
    }
}

#[cold]
#[inline(never)]
fn handle_slow_load_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    ea: u64,
    steps_left: i64,
) -> bool {
    env.flush_retired(cpu, steps_left);
    let mut penv = PackedBusEnv {
        bus: env.bus,
        hle_stats: env.hle_stats,
        allow_hle: true,
        arena: env.arena,
    };
    if let Err(fault) = exec_packed_slow_load_bus(cpu, &mut penv, blk, op, ea) {
        env.stop = Some(ChainStop::Fault(fault));
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn handle_slow_store_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    ea: u64,
    steps_left: i64,
) -> bool {
    env.flush_retired(cpu, steps_left);
    let mut penv = PackedBusEnv {
        bus: env.bus,
        hle_stats: env.hle_stats,
        allow_hle: true,
        arena: env.arena,
    };
    if let Err(fault) = exec_packed_slow_store_bus(cpu, &mut penv, blk, op, ea) {
        env.stop = Some(ChainStop::Fault(fault));
        return false;
    }
    true
}

#[cold]
#[inline(never)]
fn handle_rare_op_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    blk: &CachedBlock,
    op: &PackedOp,
    rest_ops: &[PackedOp],
    steps_left: i64,
) -> RareBusAction {
    env.flush_retired(cpu, steps_left);
    let res = {
        let mut penv = PackedBusEnv {
            bus: env.bus,
            hle_stats: env.hle_stats,
            allow_hle: true,
            arena: env.arena,
        };
        exec_packed_rare_bus(cpu, &mut penv, blk, op)
    };
    match res {
        Ok(Some(ret_pc)) => {
            let next = env.finish_hle_return(cpu, ret_pc);
            if next.is_null() {
                RareBusAction::Exit
            } else {
                RareBusAction::JumpBlock(next)
            }
        }
        Ok(None) => {
            if cpu.exclusive_addr.is_some() {
                let tail_res = {
                    let mut penv = PackedBusEnv {
                        bus: env.bus,
                        hle_stats: env.hle_stats,
                        allow_hle: true,
                        arena: env.arena,
                    };
                    exec_packed_tail_exclusive_bus(cpu, &mut penv, blk, rest_ops)
                };
                match tail_res {
                    Ok(Some(ret_pc)) => {
                        let mut next = env.finish_hle_return(cpu, ret_pc);
                        if !next.is_null() && cpu.exclusive_addr.is_some() {
                            next = env.run_exclusive_until_clear(cpu, next, false);
                        }
                        if next.is_null() {
                            RareBusAction::Exit
                        } else {
                            RareBusAction::JumpBlock(next)
                        }
                    }
                    Ok(None) => {
                        if cpu.exclusive_addr.is_some() {
                            let next = env.run_exclusive_until_clear(cpu, blk, true);
                            if next.is_null() {
                                RareBusAction::Exit
                            } else {
                                RareBusAction::JumpBlock(next)
                            }
                        } else {
                            RareBusAction::BlockOpsDone
                        }
                    }
                    Err(fault) => {
                        env.stop = Some(ChainStop::Fault(fault));
                        RareBusAction::Exit
                    }
                }
            } else {
                RareBusAction::Continue
            }
        }
        Err(fault) => {
            env.stop = Some(ChainStop::Fault(fault));
            RareBusAction::Exit
        }
    }
}

#[cold]
#[inline(never)]
fn handle_unpacked_block_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    blk: &CachedBlock,
    steps_left: i64,
) -> RareBusAction {
    env.flush_retired(cpu, steps_left);
    let allow_hle = env.allow_hle;
    env.allow_hle = true;
    let res = {
        let mut penv = PackedBusEnv {
            bus: env.bus,
            hle_stats: env.hle_stats,
            allow_hle,
            arena: env.arena,
        };
        exec_unpacked_block_bus(cpu, blk, &mut penv)
    };
    match res {
        Ok(Some(ret_pc)) => {
            let next = env.finish_hle_return(cpu, ret_pc);
            if next.is_null() {
                RareBusAction::Exit
            } else {
                RareBusAction::JumpBlock(next)
            }
        }
        Ok(None) => {
            if cpu.exclusive_addr.is_some() {
                let next = env.run_exclusive_until_clear(cpu, blk, true);
                if next.is_null() {
                    RareBusAction::Exit
                } else {
                    RareBusAction::JumpBlock(next)
                }
            } else {
                RareBusAction::Continue
            }
        }
        Err(fault) => {
            env.stop = Some(ChainStop::Fault(fault));
            RareBusAction::Exit
        }
    }
}

#[cold]
#[inline(never)]
fn eval_term_slow_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    blk: &CachedBlock,
    steps_left_after_term: i64,
) -> Option<(u64, usize)> {
    // Flush all previously completed blocks BEFORE calling `eval_term_bus` because
    // `eval_term_bus` adds `blk.ir.guest_insns.max(1)` to `cpu.retired` on `Err`.
    let steps_before_term = steps_left_after_term + blk.packed_term.insns as i64;
    env.flush_retired(cpu, steps_before_term);
    match eval_term_bus(cpu, env.bus, &blk.ir) {
        Ok(pair) => Some(pair),
        Err(fault) => {
            env.stop = Some(ChainStop::Fault(fault));
            None
        }
    }
}

#[cold]
#[inline(never)]
fn handle_bus_exit_or_refill<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    next_pc: u64,
    steps_left: i64,
) -> bool {
    env.flush_retired(cpu, steps_left);
    cpu.pc = next_pc;
    if env.bus.smc_invalidated() || env.cache.epoch() != env.epoch {
        env.stop = Some(ChainStop::Miss(next_pc));
        return false;
    }
    if next_pc == env.sentinel_pc || (env.is_stop)(next_pc) {
        env.stop = Some(ChainStop::StopPc(next_pc));
        return false;
    }
    if env.total_steps >= env.budget {
        env.stop = Some(ChainStop::Budget(next_pc));
        return false;
    }
    let rem = env
        .budget
        .saturating_sub(env.total_steps)
        .min(i64::MAX as u64) as i64;
    env.start_steps_left = rem;
    env.steps_left_scratch = rem;
    true
}

#[cold]
#[inline(never)]
fn update_self_link_bus(blk: &CachedBlock, epoch: u64, slot: usize, next_pc: u64) {
    let link_slot = slot_for_term(&blk.links, blk.ir.term, slot, next_pc);
    blk.links
        .update_slot(link_slot, epoch, next_pc, blk as *const CachedBlock);
}

#[cold]
#[inline(never)]
fn resolve_and_link_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    env: &mut ChainBusEnv<'_, B, F>,
    prev_blk: &CachedBlock,
    slot: usize,
    next_pc: u64,
    steps_left: i64,
) -> *const CachedBlock {
    if let Some(next_ptr) = env.cache.get_cached_ptr(next_pc) {
        if env.cache.epoch() == env.epoch {
            let link_slot = slot_for_term(&prev_blk.links, prev_blk.ir.term, slot, next_pc);
            prev_blk
                .links
                .update_slot(link_slot, env.epoch, next_pc, next_ptr);
            return next_ptr;
        }
    }
    env.flush_retired(cpu, steps_left);
    cpu.pc = next_pc;
    env.stop = Some(ChainStop::Miss(next_pc));
    std::ptr::null()
}

/// Cohesive `#[inline(never)]` chained No-JIT interpreter hot loop for Win64X64 / `IrMemBus`.
///
/// Pins `cpu_ptr` (== `regs`), `mem_base`, `perm_base`, `arena_size`, `nzcv`, `cur_block`,
/// `steps_left`, `op_ptr`, `op_end`, and `env` in ARM64 callee-saved registers (`x19..x28`)
/// across chained basic blocks, evaluating hot terminators and 2-way `BlockLinks` directly
/// in-loop with zero per-block call overhead and zero `has_exclusive` store branches.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_packed_chain_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cpu: &mut IrCpuState,
    mem_base: *mut u8,
    perm_base: *const u8,
    arena_size: u64,
    first_block: *const CachedBlock,
    mut steps_left: i64,
    skip_first_hle: bool,
    env: &mut ChainBusEnv<'_, B, F>,
) {
    let arena = FlatArenaView {
        mem_base,
        perm_base,
        arena_size,
        guest_base: env.arena.guest_base,
    };
    let mut nzcv = cpu.nzcv;
    let cpu_ptr: *mut IrCpuState = cpu;
    let mut cur_block = first_block;

    let first_blk = unsafe { &*cur_block };
    let mut op_ptr = first_blk.packed.as_ptr();
    let mut op_end = unsafe { op_ptr.add(first_blk.packed.len()) };
    if skip_first_hle {
        if op_ptr != op_end && unsafe { (&*op_ptr).op() } == PK_BCL_HLE {
            op_ptr = unsafe { op_ptr.add(1) };
        } else if op_ptr == op_end {
            env.allow_hle = false;
        }
    }

    'block_loop: loop {
        let blk = unsafe { &*cur_block };

        if op_ptr == op_end {
            if !blk.ir.ops.is_empty() && blk.packed.is_empty() {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                match handle_unpacked_block_bus(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                    RareBusAction::Continue | RareBusAction::BlockOpsDone => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        steps_left = env.steps_left_scratch;
                    }
                    RareBusAction::JumpBlock(next_ptr) => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        steps_left = env.steps_left_scratch;
                        cur_block = next_ptr;
                        let nb = unsafe { &*cur_block };
                        op_ptr = nb.packed.as_ptr();
                        op_end = unsafe { op_ptr.add(nb.packed.len()) };
                        continue 'block_loop;
                    }
                    RareBusAction::Exit => return,
                }
            }
        } else {
            while op_ptr != op_end {
                let op = unsafe { &*op_ptr };
                op_ptr = unsafe { op_ptr.add(1) };
                let hdr = op.hdr;
                let imm = op.imm;
                dispatch_packed_op!(
                    op, hdr, imm, cpu_ptr, nzcv,
                    load64 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                        };
                        if let Some(v) = arena.read_u64(ea) {
                            unsafe {
                                *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v;
                            }
                        } else {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_load_bus(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    store64 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                        };
                        if !arena.write_u64(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                        }) {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_store_bus(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    load32 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))).wrapping_add(imm)
                        };
                        if let Some(v) = arena.read_u32(ea) {
                            unsafe {
                                *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rd(hdr)) = v as u64;
                            }
                        } else {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_load_bus(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    store32 => {
                        let ea = unsafe {
                            (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr))).wrapping_add(imm)
                        };
                        if !arena.write_u32(ea, unsafe {
                            *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                        }) {
                            unsafe { (*cpu_ptr).nzcv = nzcv; }
                            if !handle_slow_store_bus(
                                unsafe { &mut *cpu_ptr },
                                env,
                                blk,
                                op,
                                ea,
                                steps_left,
                            ) {
                                return;
                            }
                        }
                    },
                    extra => {
                        PK_LOAD => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => arena.read_u64(ea),
                                2 => arena.read_u32(ea).map(|v| v as u64),
                                1 => arena.read_u16(ea).map(|v| v as u64),
                                0 => arena.read_u8(ea).map(|v| v as u64),
                                _ => None,
                            };
                            if let Some(v) = hit {
                                unsafe {
                                    let regs = flat_reg_ptr(cpu_ptr);
                                    *regs.add(PackedOp::hdr_rd(hdr)) = v;
                                    *regs.add(ZERO_SLOT as usize) = 0;
                                }
                            } else {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_load_bus(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    ea,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                        PK_STORE => {
                            let ea = unsafe {
                                (*flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs2(hdr)))
                                    .wrapping_add(imm)
                            };
                            let hit = match PackedOp::hdr_flags(hdr) {
                                3 => arena.write_u64(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr))
                                }),
                                2 => arena.write_u32(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u32
                                }),
                                1 => arena.write_u16(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u16
                                }),
                                0 => arena.write_u8(ea, unsafe {
                                    *flat_reg_ptr(cpu_ptr).add(PackedOp::hdr_rs1(hdr)) as u8
                                }),
                                _ => false,
                            };
                            if !hit {
                                unsafe { (*cpu_ptr).nzcv = nzcv; }
                                if !handle_slow_store_bus(
                                    unsafe { &mut *cpu_ptr },
                                    env,
                                    blk,
                                    op,
                                    ea,
                                    steps_left,
                                ) {
                                    return;
                                }
                            }
                        }
                    },
                    rare => {
                        unsafe { (*cpu_ptr).nzcv = nzcv; }
                        let rem = unsafe {
                            std::slice::from_raw_parts(
                                op_ptr,
                                op_end.offset_from(op_ptr) as usize,
                            )
                        };
                        match handle_rare_op_bus(
                            unsafe { &mut *cpu_ptr },
                            env,
                            blk,
                            op,
                            rem,
                            steps_left,
                        ) {
                            RareBusAction::Continue => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                            }
                            RareBusAction::BlockOpsDone => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                                break;
                            }
                            RareBusAction::JumpBlock(next_ptr) => {
                                nzcv = unsafe { (*cpu_ptr).nzcv };
                                steps_left = env.steps_left_scratch;
                                cur_block = next_ptr;
                                let nb = unsafe { &*cur_block };
                                op_ptr = nb.packed.as_ptr();
                                op_end = unsafe { op_ptr.add(nb.packed.len()) };
                                continue 'block_loop;
                            }
                            RareBusAction::Exit => return,
                        }
                    }
                );
            }
        }

        // Hot in-loop terminator evaluation + 2-way direct block chaining.
        let term = &blk.packed_term;
        steps_left -= term.insns as i64;

        let (next_pc, slot): (u64, usize) = match term.kind {
            PT_JUMP => (term.target0, 0),
            PT_BRANCH_COND => {
                if eval_cond(nzcv, Cond::from_u8(term.flags)) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CBZ64 => {
                if unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } == 0 {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CBNZ64 => {
                if unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } != 0 {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CALL_DIRECT => {
                unsafe {
                    *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) = term.target1;
                }
                (term.target0, 0)
            }
            PT_RET => (unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) }, 2),
            PT_CMP_BRANCH => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let l = unsafe { *regs.add(term.r0 as usize) };
                let r = if (term.flags & 0x40) != 0 {
                    term.imm
                } else {
                    unsafe { *regs.add(term.r1 as usize) }
                };
                let (_, f) = sub_flags(l, r, (term.flags & 0x80) != 0);
                nzcv = f;
                if eval_cond(nzcv, Cond::from_u8(term.flags)) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_TST_BRANCH => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let l = unsafe { *regs.add(term.r0 as usize) };
                let r = if (term.flags & 0x40) != 0 {
                    term.imm
                } else {
                    unsafe { *regs.add(term.r1 as usize) }
                };
                let is_64 = (term.flags & 0x80) != 0;
                let raw = l & r;
                let res = if is_64 { raw } else { raw as u32 as u64 };
                nzcv = logic_flags(res, is_64);
                if ((nzcv & NZCV_Z) != 0) != ((term.flags & 1) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_LOAD_BRANCH_ZERO => {
                let ea = unsafe {
                    (*flat_reg_ptr(cpu_ptr).add(term.r1 as usize)).wrapping_add(term.imm)
                };
                let fast_v = match term.flags & 0x07 {
                    3 => arena.read_u64(ea),
                    2 => arena.read_u32(ea).map(|x| x as u64),
                    _ => None,
                };
                if let Some(v) = fast_v {
                    unsafe {
                        let regs = flat_reg_ptr(cpu_ptr);
                        *regs.add(term.r0 as usize) = v;
                        *regs.add(ZERO_SLOT as usize) = 0;
                    }
                    let check = if (term.flags & 0x80) != 0 {
                        v
                    } else {
                        v as u32 as u64
                    };
                    if (check == 0) != ((term.flags & 0x40) != 0) {
                        (term.target0, 0)
                    } else {
                        (term.target1, 1)
                    }
                } else {
                    unsafe { (*cpu_ptr).nzcv = nzcv; }
                    match eval_term_slow_bus(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                        Some(pair) => {
                            nzcv = unsafe { (*cpu_ptr).nzcv };
                            pair
                        }
                        None => return,
                    }
                }
            }
            PT_BRANCH_ZERO32 => {
                let v = unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } as u32;
                if (v == 0) != ((term.flags & 1) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_BRANCH_BIT => {
                let set =
                    ((unsafe { *flat_reg_ptr(cpu_ptr).add(term.r0 as usize) } >> (term.flags & 63))
                        & 1)
                        != 0;
                if set == ((term.flags & 0x80) != 0) {
                    (term.target0, 0)
                } else {
                    (term.target1, 1)
                }
            }
            PT_CALL_INDIRECT => {
                let regs = unsafe { flat_reg_ptr(cpu_ptr) };
                let target = unsafe { *regs.add(term.r0 as usize) };
                if term.r1 < ZERO_SLOT {
                    unsafe {
                        *regs.add(term.r1 as usize) = term.target1;
                    }
                }
                (target, 2)
            }
            _ => {
                unsafe { (*cpu_ptr).nzcv = nzcv; }
                match eval_term_slow_bus(unsafe { &mut *cpu_ptr }, env, blk, steps_left) {
                    Some(pair) => {
                        nzcv = unsafe { (*cpu_ptr).nzcv };
                        pair
                    }
                    None => return,
                }
            }
        };

        if env.bus.smc_invalidated()
            || unsafe { (*env.shared_epoch_ptr).load(Ordering::Acquire) } != env.epoch
            || next_pc == env.sentinel_pc
            || (env.is_stop)(next_pc)
            || steps_left <= 0
        {
            unsafe { (*cpu_ptr).nzcv = nzcv; }
            if !handle_bus_exit_or_refill(unsafe { &mut *cpu_ptr }, env, next_pc, steps_left) {
                return;
            }
            steps_left = env.steps_left_scratch;
        }

        if next_pc == blk.start_pc {
            // Populate self-link once (on first iteration) so `BlockLinks::lookup` sees it.
            if blk.links.epoch.load(Ordering::Relaxed) != env.epoch
                || (blk.links.pc0.load(Ordering::Relaxed) != next_pc
                    && blk.links.pc1.load(Ordering::Relaxed) != next_pc)
            {
                update_self_link_bus(blk, env.epoch, slot, next_pc);
            }
            op_ptr = blk.packed.as_ptr();
            op_end = unsafe { op_ptr.add(blk.packed.len()) };
            continue 'block_loop;
        }

        let linked = if slot != 2 {
            blk.links.lookup_slot(env.epoch, slot, next_pc)
        } else {
            blk.links.lookup(env.epoch, next_pc)
        };
        if let Some(next_ptr) = linked {
            cur_block = next_ptr;
            let nb = unsafe { &*cur_block };
            op_ptr = nb.packed.as_ptr();
            op_end = unsafe { op_ptr.add(nb.packed.len()) };
            continue 'block_loop;
        }

        unsafe { (*cpu_ptr).nzcv = nzcv; }
        let next_ptr = resolve_and_link_bus(
            unsafe { &mut *cpu_ptr },
            env,
            blk,
            slot,
            next_pc,
            steps_left,
        );
        if next_ptr.is_null() {
            return;
        }
        cur_block = next_ptr;
        let nb = unsafe { &*cur_block };
        op_ptr = nb.packed.as_ptr();
        op_end = unsafe { op_ptr.add(nb.packed.len()) };
    }
}

/// Execute a chain of compact `PackedOp` [`CachedBlock`]s directly on an [`IrMemBus`]
/// using each block's lock-free 2-way [`BlockLinks`] cache.
///
/// `start` must belong to `cache` at `epoch`. On return, `cpu.pc` holds the next
/// guest PC and `cpu.retired` has been incremented by all completed blocks (plus
/// `insns_before` if a fault occurred).
#[inline]
pub fn exec_chain_on_bus<B: IrMemBus, F: Fn(u64) -> bool>(
    cache: &SharedBlockCache,
    epoch: u64,
    start: &CachedBlock,
    cpu: &mut IrCpuState,
    bus: &mut B,
    budget: u64,
    sentinel_pc: u64,
    is_stop: F,
) -> ChainStop {
    exec_chain_on_bus_hle(cache, epoch, start, cpu, bus, budget, sentinel_pc, true, is_stop)
}

/// Variant of [`exec_chain_on_bus`] allowing callers (such as JIT `JIT_EXIT_HLE_FALLBACK`
/// handlers) to bypass `PK_BCL_HLE` once on the initial block so the real guest entry runs.
#[allow(clippy::too_many_arguments)]
pub fn exec_chain_on_bus_hle<B: IrMemBus, F: Fn(u64) -> bool>(
    cache: &SharedBlockCache,
    epoch: u64,
    start: &CachedBlock,
    cpu: &mut IrCpuState,
    bus: &mut B,
    budget: u64,
    sentinel_pc: u64,
    allow_hle_first: bool,
    is_stop: F,
) -> ChainStop {
    if budget == 0 {
        cpu.pc = start.start_pc;
        return ChainStop::Budget(start.start_pc);
    }

    let (mem_base, perm_base, arena_size) = bus.flat_arena_ptrs();
    let arena = FlatArenaView::from_raw_ptrs_with_base(
        mem_base,
        perm_base,
        arena_size,
        bus.flat_guest_base(),
    );
    let hle_stats = Some(cache.hle_stats().as_ref());
    let initial_slice = budget.min(i64::MAX as u64) as i64;

    let mut env = ChainBusEnv {
        cache,
        shared_epoch_ptr: cache.epoch_ptr(),
        epoch,
        bus,
        hle_stats,
        arena,
        sentinel_pc,
        is_stop,
        budget,
        total_steps: 0,
        start_steps_left: initial_slice,
        steps_left_scratch: initial_slice,
        allow_hle: allow_hle_first,
        stop: None,
    };

    let mut first_block: *const CachedBlock = start;
    let mut skip_first_hle = !allow_hle_first;
    if cpu.exclusive_addr.is_some() {
        first_block = env.run_exclusive_until_clear(cpu, first_block, false);
        if first_block.is_null() {
            return env.stop.take().unwrap_or(ChainStop::Budget(cpu.pc));
        }
        skip_first_hle = false;
    }

    let steps_left = env.steps_left_scratch;
    run_packed_chain_bus(
        cpu,
        arena.mem_base,
        arena.perm_base,
        arena.arena_size,
        first_block,
        steps_left,
        skip_first_hle,
        &mut env,
    );
    env.stop.take().unwrap_or(ChainStop::Budget(cpu.pc))
}

/// Execute a single `WireIR` basic block against an arbitrary [`IrMemBus`],
/// reporting exact per-op fault locations via `IrBlock::fault_info_for_op`.
pub fn exec_block_on_bus<B: IrMemBus>(
    block: &IrBlock,
    cpu: &mut IrCpuState,
    bus: &mut B,
) -> Result<u64, IrBusFault> {
    for (op_idx, &op) in block.ops.iter().enumerate() {
        match exec_op_bus(cpu, bus, op) {
            Ok(OpControl::Continue | OpControl::HleReturn(_)) => {}
            Ok(OpControl::Syscall(imm)) => {
                let (fault_pc, insns_before) = block.fault_info_for_op(op_idx);
                cpu.pc = fault_pc;
                cpu.retired = cpu.retired.saturating_add(insns_before as u64);
                return Err(IrBusFault {
                    pc: fault_pc,
                    insns_before,
                    message: format!("Syscall({imm:#x}) not supported on IrMemBus"),
                });
            }
            Ok(OpControl::HostCall(target)) => {
                let (fault_pc, insns_before) = block.fault_info_for_op(op_idx);
                cpu.pc = fault_pc;
                cpu.retired = cpu.retired.saturating_add(insns_before as u64);
                return Err(IrBusFault {
                    pc: fault_pc,
                    insns_before,
                    message: format!("HostCall({target:#x}) not supported on IrMemBus"),
                });
            }
            Ok(OpControl::Trap(code)) => {
                let (fault_pc, insns_before) = block.fault_info_for_op(op_idx);
                cpu.pc = fault_pc;
                cpu.retired = cpu.retired.saturating_add(insns_before as u64);
                return Err(IrBusFault {
                    pc: fault_pc,
                    insns_before,
                    message: format!("Trap({code:#x}) not supported on IrMemBus"),
                });
            }
            Err(message) => {
                let (fault_pc, insns_before) = block.fault_info_for_op(op_idx);
                cpu.pc = fault_pc;
                cpu.retired = cpu.retired.saturating_add(insns_before as u64);
                return Err(IrBusFault {
                    pc: fault_pc,
                    insns_before,
                    message,
                });
            }
        }
    }

    let insn_count = block.guest_insns.max(1) as u64;
    let next_pc = match block.term {
        BlockTerm::Fallthrough(next) | BlockTerm::Jump(next) => next,
        BlockTerm::BranchCond {
            cond,
            target,
            fallthrough,
        } => {
            if eval_cond(cpu.nzcv, cond) {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::BranchZero {
            reg,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let is_zero = cpu.read_gpr_sized(reg, is_64) == 0;
            if is_zero != nonzero {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::BranchBit {
            reg,
            bit,
            nonzero,
            target,
            fallthrough,
        } => {
            let set = ((cpu.read_gpr(reg) >> (bit & 63)) & 1) != 0;
            if set == nonzero {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::CmpBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            cond,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let (_, nzcv) = sub_flags(cpu.read_gpr(lhs), r, is_64);
            cpu.nzcv = nzcv;
            if eval_cond(nzcv, cond) {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::TstBranch {
            lhs,
            rhs,
            imm,
            is_imm,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let r = if is_imm { imm } else { cpu.read_gpr(rhs) };
            let nzcv = logic_flags(cpu.read_gpr(lhs) & r, is_64);
            cpu.nzcv = nzcv;
            let is_zero = (nzcv & NZCV_Z) != 0;
            if is_zero != nonzero {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::LoadBranchZero {
            reg,
            addr,
            offset,
            width,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            let v = match bus_read_u64(bus, ea, width) {
                Ok(v) => v,
                Err(message) => {
                    cpu.pc = block.start_pc;
                    cpu.retired = cpu.retired.saturating_add(insn_count);
                    return Err(IrBusFault {
                        pc: block.start_pc,
                        insns_before: block.guest_insns,
                        message,
                    });
                }
            };
            cpu.write_gpr(reg, v, true);
            let check = if is_64 { v } else { v as u32 as u64 };
            let is_zero = check == 0;
            if is_zero != nonzero {
                target
            } else {
                fallthrough
            }
        }
        BlockTerm::IndirectJump(reg) | BlockTerm::Return(reg) => cpu.read_gpr(reg),
        BlockTerm::CallDirect {
            target,
            ret_pc,
            link_reg,
        } => {
            cpu.write_gpr(link_reg, ret_pc, true);
            target
        }
        BlockTerm::CallIndirect {
            reg,
            ret_pc,
            link_reg,
        } => {
            let target = cpu.read_gpr(reg);
            cpu.write_gpr(link_reg, ret_pc, true);
            target
        }
        BlockTerm::HostStub(addr) => {
            cpu.pc = block.start_pc;
            cpu.retired = cpu.retired.saturating_add(insn_count);
            return Err(IrBusFault {
                pc: block.start_pc,
                insns_before: block.guest_insns,
                message: format!("HostStub({addr:#x}) not supported on IrMemBus"),
            });
        }
        BlockTerm::Trap(code) => {
            cpu.pc = block.start_pc;
            cpu.retired = cpu.retired.saturating_add(insn_count);
            return Err(IrBusFault {
                pc: block.start_pc,
                insns_before: block.guest_insns,
                message: format!("Trap({code:#x}) not supported on IrMemBus"),
            });
        }
    };

    cpu.retired = cpu.retired.saturating_add(insn_count);
    cpu.pc = next_pc;
    Ok(next_pc)
}

#[inline(always)]
fn exec_pure_op(cpu: &mut IrCpuState, op: WireOp) -> Result<OpControl, String> {
    match op {
        WireOp::MovImm { dst, imm } => {
            cpu.write_gpr(dst, imm, true);
        }
        WireOp::MovReg { dst, src, is_64 } => {
            let v = cpu.read_gpr_sized(src, is_64);
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Add {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let v = cpu.read_gpr(lhs).wrapping_add(cpu.read_gpr(rhs));
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::AddImm {
            dst,
            lhs,
            imm,
            is_64,
        } => {
            let v = cpu.read_gpr(lhs).wrapping_add(imm);
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Sub {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let v = cpu.read_gpr(lhs).wrapping_sub(cpu.read_gpr(rhs));
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::SubImm {
            dst,
            lhs,
            imm,
            is_64,
        } => {
            let v = cpu.read_gpr(lhs).wrapping_sub(imm);
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Mul {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let v = cpu.read_gpr(lhs).wrapping_mul(cpu.read_gpr(rhs));
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Madd {
            dst,
            mul_a,
            mul_b,
            acc,
            is_64,
        } => {
            let v = cpu
                .read_gpr(acc)
                .wrapping_add(cpu.read_gpr(mul_a).wrapping_mul(cpu.read_gpr(mul_b)));
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Msub {
            dst,
            mul_a,
            mul_b,
            acc,
            is_64,
        } => {
            let v = cpu
                .read_gpr(acc)
                .wrapping_sub(cpu.read_gpr(mul_a).wrapping_mul(cpu.read_gpr(mul_b)));
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Smaddl {
            dst,
            mul_a,
            mul_b,
            acc,
        } => {
            let a = (cpu.read_gpr(mul_a) as u32 as i32) as i64;
            let b = (cpu.read_gpr(mul_b) as u32 as i32) as i64;
            let c = cpu.read_gpr(acc) as i64;
            cpu.write_gpr(dst, c.wrapping_add(a.wrapping_mul(b)) as u64, true);
        }
        WireOp::Smsubl {
            dst,
            mul_a,
            mul_b,
            acc,
        } => {
            let a = (cpu.read_gpr(mul_a) as u32 as i32) as i64;
            let b = (cpu.read_gpr(mul_b) as u32 as i32) as i64;
            let c = cpu.read_gpr(acc) as i64;
            cpu.write_gpr(dst, c.wrapping_sub(a.wrapping_mul(b)) as u64, true);
        }
        WireOp::Umaddl {
            dst,
            mul_a,
            mul_b,
            acc,
        } => {
            let a = cpu.read_gpr(mul_a) as u32 as u64;
            let b = cpu.read_gpr(mul_b) as u32 as u64;
            let c = cpu.read_gpr(acc);
            cpu.write_gpr(dst, c.wrapping_add(a.wrapping_mul(b)), true);
        }
        WireOp::Umsubl {
            dst,
            mul_a,
            mul_b,
            acc,
        } => {
            let a = cpu.read_gpr(mul_a) as u32 as u64;
            let b = cpu.read_gpr(mul_b) as u32 as u64;
            let c = cpu.read_gpr(acc);
            cpu.write_gpr(dst, c.wrapping_sub(a.wrapping_mul(b)), true);
        }
        WireOp::Smulh { dst, lhs, rhs } => {
            let a = (cpu.read_gpr(lhs) as i64) as i128;
            let b = (cpu.read_gpr(rhs) as i64) as i128;
            cpu.write_gpr(dst, ((a.wrapping_mul(b)) >> 64) as u64, true);
        }
        WireOp::Umulh { dst, lhs, rhs } => {
            let a = cpu.read_gpr(lhs) as u128;
            let b = cpu.read_gpr(rhs) as u128;
            cpu.write_gpr(dst, (a.wrapping_mul(b) >> 64) as u64, true);
        }
        WireOp::Sdiv {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                let a = cpu.read_gpr(lhs) as i64;
                let b = cpu.read_gpr(rhs) as i64;
                if b == 0 {
                    0
                } else {
                    a.wrapping_div(b) as u64
                }
            } else {
                let a = cpu.read_gpr(lhs) as u32 as i32;
                let b = cpu.read_gpr(rhs) as u32 as i32;
                if b == 0 {
                    0
                } else {
                    (a.wrapping_div(b) as u32) as u64
                }
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Udiv {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                let a = cpu.read_gpr(lhs);
                let b = cpu.read_gpr(rhs);
                if b == 0 { 0 } else { a / b }
            } else {
                let a = cpu.read_gpr(lhs) as u32;
                let b = cpu.read_gpr(rhs) as u32;
                if b == 0 { 0 } else { (a / b) as u64 }
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::And {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) & cpu.read_gpr(rhs), is_64);
        }
        WireOp::Or {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) | cpu.read_gpr(rhs), is_64);
        }
        WireOp::Xor {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) ^ cpu.read_gpr(rhs), is_64);
        }
        WireOp::Bic {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) & !cpu.read_gpr(rhs), is_64);
        }
        WireOp::Orn {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) | !cpu.read_gpr(rhs), is_64);
        }
        WireOp::Eon {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            cpu.write_gpr(dst, cpu.read_gpr(lhs) ^ !cpu.read_gpr(rhs), is_64);
        }
        WireOp::Adds {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let (res, nzcv) = add_with_carry(cpu.read_gpr(lhs), cpu.read_gpr(rhs), 0, is_64);
            cpu.nzcv = nzcv;
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Subs {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let (res, nzcv) = sub_flags(cpu.read_gpr(lhs), cpu.read_gpr(rhs), is_64);
            cpu.nzcv = nzcv;
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Adc {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let cin = u64::from((cpu.nzcv & NZCV_C) != 0);
            let (res, _) = add_with_carry(cpu.read_gpr(lhs), cpu.read_gpr(rhs), cin, is_64);
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Adcs {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let cin = u64::from((cpu.nzcv & NZCV_C) != 0);
            let (res, nzcv) = add_with_carry(cpu.read_gpr(lhs), cpu.read_gpr(rhs), cin, is_64);
            cpu.nzcv = nzcv;
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Sbc {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let cin = u64::from((cpu.nzcv & NZCV_C) != 0);
            let (res, _) = add_with_carry(cpu.read_gpr(lhs), !cpu.read_gpr(rhs), cin, is_64);
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Sbcs {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let cin = u64::from((cpu.nzcv & NZCV_C) != 0);
            let (res, nzcv) = add_with_carry(cpu.read_gpr(lhs), !cpu.read_gpr(rhs), cin, is_64);
            cpu.nzcv = nzcv;
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Ands {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let raw = cpu.read_gpr(lhs) & cpu.read_gpr(rhs);
            let res = if is_64 { raw } else { raw as u32 as u64 };
            cpu.nzcv = logic_flags(res, is_64);
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Lsl {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                cpu.read_gpr(lhs) << (cpu.read_gpr(rhs) & 63)
            } else {
                ((cpu.read_gpr(lhs) as u32) << (cpu.read_gpr(rhs) & 31)) as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Lsr {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                cpu.read_gpr(lhs) >> (cpu.read_gpr(rhs) & 63)
            } else {
                ((cpu.read_gpr(lhs) as u32) >> (cpu.read_gpr(rhs) & 31)) as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Asr {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                ((cpu.read_gpr(lhs) as i64) >> (cpu.read_gpr(rhs) & 63)) as u64
            } else {
                (((cpu.read_gpr(lhs) as u32 as i32) >> (cpu.read_gpr(rhs) & 31)) as u32) as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Ror {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            let res = if is_64 {
                cpu.read_gpr(lhs).rotate_right((cpu.read_gpr(rhs) & 63) as u32)
            } else {
                ((cpu.read_gpr(lhs) as u32).rotate_right((cpu.read_gpr(rhs) & 31) as u32)) as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Clz { dst, src, is_64 } => {
            let res = if is_64 {
                cpu.read_gpr(src).leading_zeros() as u64
            } else {
                (cpu.read_gpr(src) as u32).leading_zeros() as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Rbit { dst, src, is_64 } => {
            let res = if is_64 {
                cpu.read_gpr(src).reverse_bits()
            } else {
                (cpu.read_gpr(src) as u32).reverse_bits() as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Rev {
            dst,
            src,
            kind,
            is_64,
        } => {
            let v = cpu.read_gpr(src);
            let res = match (kind, is_64) {
                (Width::W16, true) => {
                    let b = v.to_le_bytes();
                    u64::from_le_bytes([b[1], b[0], b[3], b[2], b[5], b[4], b[7], b[6]])
                }
                (Width::W16, false) => {
                    let b = (v as u32).to_le_bytes();
                    u32::from_le_bytes([b[1], b[0], b[3], b[2]]) as u64
                }
                (Width::W32, true) => {
                    let b = v.to_le_bytes();
                    u64::from_le_bytes([b[3], b[2], b[1], b[0], b[7], b[6], b[5], b[4]])
                }
                (Width::W32, false) | (Width::W64, false) => (v as u32).swap_bytes() as u64,
                (Width::W64, true) => v.swap_bytes(),
                _ => v,
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Sxt {
            dst,
            src,
            from,
            is_64,
        } => {
            let v = cpu.read_gpr(src);
            let res = match from {
                Width::W8 => (v as u8 as i8 as i64) as u64,
                Width::W16 => (v as u16 as i16 as i64) as u64,
                Width::W32 => (v as u32 as i32 as i64) as u64,
                Width::W64 | Width::W128 => v,
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Zxt {
            dst,
            src,
            from,
            is_64,
        } => {
            let v = cpu.read_gpr(src) & width_mask(from);
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Extr {
            dst,
            hi,
            lo,
            lsb,
            is_64,
        } => {
            let res = if is_64 {
                let s = (lsb & 63) as u32;
                let concat = ((cpu.read_gpr(hi) as u128) << 64) | (cpu.read_gpr(lo) as u128);
                (concat >> s) as u64
            } else {
                let s = (lsb & 31) as u32;
                let concat =
                    (((cpu.read_gpr(hi) as u32) as u64) << 32) | ((cpu.read_gpr(lo) as u32) as u64);
                (concat >> s) as u32 as u64
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Bfm {
            dst,
            src,
            immr,
            imms,
            is_64,
        } => {
            let w: u32 = if is_64 { 64 } else { 32 };
            let w_mask = if is_64 { u64::MAX } else { u32::MAX as u64 };
            let r = (immr as u32) & (w - 1);
            let s = (imms as u32) & (w - 1);
            let d = cpu.read_gpr(dst) & w_mask;
            let src_v = cpu.read_gpr(src) & w_mask;
            let res = if s >= r {
                let width = s - r + 1;
                let mask = if width == w {
                    w_mask
                } else {
                    (1u64 << width) - 1
                };
                let rotated = if is_64 {
                    src_v.rotate_right(r)
                } else {
                    (src_v as u32).rotate_right(r) as u64
                };
                (d & !mask) | (rotated & mask)
            } else {
                let lsb = w - r;
                let width = s + 1;
                let src_mask = if width == w {
                    w_mask
                } else {
                    (1u64 << width) - 1
                };
                let dst_mask = (src_mask << lsb) & w_mask;
                (d & !dst_mask) | (((src_v & src_mask) << lsb) & w_mask)
            };
            cpu.write_gpr(dst, res, is_64);
        }
        WireOp::Cset { dst, cond, is_64 } => {
            cpu.write_gpr(dst, u64::from(eval_cond(cpu.nzcv, cond)), is_64);
        }
        WireOp::Csel {
            dst,
            cond,
            when_true,
            when_false,
            is_64,
        } => {
            let v = if eval_cond(cpu.nzcv, cond) {
                cpu.read_gpr_sized(when_true, is_64)
            } else {
                cpu.read_gpr_sized(when_false, is_64)
            };
            cpu.write_gpr(dst, v, is_64);
        }
        WireOp::Ccmp {
            cond,
            lhs,
            rhs,
            nzcv_imm,
            is_64,
        } => {
            if eval_cond(cpu.nzcv, cond) {
                let (_, nzcv) = sub_flags(cpu.read_gpr(lhs), cpu.read_gpr(rhs), is_64);
                cpu.nzcv = nzcv;
            } else {
                cpu.nzcv = ((nzcv_imm & 0xF) as u32) << 28;
            }
        }
        WireOp::Load { .. }
        | WireOp::LoadPair { .. }
        | WireOp::LoadAbs { .. }
        | WireOp::LoadSigned { .. }
        | WireOp::Store { .. }
        | WireOp::StorePair { .. }
        | WireOp::LoadExclusive { .. }
        | WireOp::StoreExclusive { .. }
        | WireOp::AtomicCas { .. }
        | WireOp::AtomicRmw { .. }
        | WireOp::MemoryBarrier => unreachable!("memory ops handled by caller"),
        WireOp::FmovGprToFp { dst, src, width } => {
            let v = cpu.read_gpr(src) & width_mask(width);
            cpu.write_vec(dst, v as u128);
        }
        WireOp::FmovFpToGpr { dst, src, width } => {
            let v = (cpu.read_vec(src) as u64) & width_mask(width);
            cpu.write_gpr(dst, v, matches!(width, Width::W64 | Width::W128));
        }
        WireOp::Fadd {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(lhs) + cpu.read_f64(rhs));
            } else {
                cpu.write_f32(dst, cpu.read_f32(lhs) + cpu.read_f32(rhs));
            }
        }
        WireOp::Fsub {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(lhs) - cpu.read_f64(rhs));
            } else {
                cpu.write_f32(dst, cpu.read_f32(lhs) - cpu.read_f32(rhs));
            }
        }
        WireOp::Fmul {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(lhs) * cpu.read_f64(rhs));
            } else {
                cpu.write_f32(dst, cpu.read_f32(lhs) * cpu.read_f32(rhs));
            }
        }
        WireOp::Fdiv {
            dst,
            lhs,
            rhs,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(lhs) / cpu.read_f64(rhs));
            } else {
                cpu.write_f32(dst, cpu.read_f32(lhs) / cpu.read_f32(rhs));
            }
        }
        WireOp::Fsqrt { dst, src, is_64 } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(src).sqrt());
            } else {
                cpu.write_f32(dst, cpu.read_f32(src).sqrt());
            }
        }
        WireOp::Frint {
            dst,
            src,
            is_64,
            mode,
        } => {
            if is_64 {
                let v = cpu.read_f64(src);
                let r = match mode {
                    0 => v.round_ties_even(),
                    1 => v.ceil(),
                    2 => v.floor(),
                    3 => v.trunc(),
                    4 => v.round(),
                    _ => v.round_ties_even(),
                };
                cpu.write_f64(dst, r);
            } else {
                let v = cpu.read_f32(src);
                let r = match mode {
                    0 => v.round_ties_even(),
                    1 => v.ceil(),
                    2 => v.floor(),
                    3 => v.trunc(),
                    4 => v.round(),
                    _ => v.round_ties_even(),
                };
                cpu.write_f32(dst, r);
            }
        }
        WireOp::Fmadd {
            dst,
            mul_a,
            mul_b,
            acc,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(
                    dst,
                    cpu.read_f64(mul_a)
                        .mul_add(cpu.read_f64(mul_b), cpu.read_f64(acc)),
                );
            } else {
                cpu.write_f32(
                    dst,
                    cpu.read_f32(mul_a)
                        .mul_add(cpu.read_f32(mul_b), cpu.read_f32(acc)),
                );
            }
        }
        WireOp::Fmsub {
            dst,
            mul_a,
            mul_b,
            acc,
            is_64,
        } => {
            if is_64 {
                cpu.write_f64(
                    dst,
                    (-cpu.read_f64(mul_a)).mul_add(cpu.read_f64(mul_b), cpu.read_f64(acc)),
                );
            } else {
                cpu.write_f32(
                    dst,
                    (-cpu.read_f32(mul_a)).mul_add(cpu.read_f32(mul_b), cpu.read_f32(acc)),
                );
            }
        }
        WireOp::Fneg { dst, src, is_64 } => {
            if is_64 {
                cpu.write_f64(dst, -cpu.read_f64(src));
            } else {
                cpu.write_f32(dst, -cpu.read_f32(src));
            }
        }
        WireOp::Fabs { dst, src, is_64 } => {
            if is_64 {
                cpu.write_f64(dst, cpu.read_f64(src).abs());
            } else {
                cpu.write_f32(dst, cpu.read_f32(src).abs());
            }
        }
        WireOp::Fcmp { lhs, rhs, is_64 } => {
            let (a, b) = if is_64 {
                (cpu.read_f64(lhs), cpu.read_f64(rhs))
            } else {
                (cpu.read_f32(lhs) as f64, cpu.read_f32(rhs) as f64)
            };
            cpu.nzcv = if a.is_nan() || b.is_nan() {
                pack_nzcv(false, false, true, true)
            } else if a == b {
                pack_nzcv(false, true, true, false)
            } else if a < b {
                pack_nzcv(true, false, false, false)
            } else {
                pack_nzcv(false, false, true, false)
            };
        }
        WireOp::Fcsel {
            dst,
            cond,
            when_true,
            when_false,
            is_64,
        } => {
            if is_64 {
                let v = if eval_cond(cpu.nzcv, cond) {
                    cpu.read_f64(when_true)
                } else {
                    cpu.read_f64(when_false)
                };
                cpu.write_f64(dst, v);
            } else {
                let v = if eval_cond(cpu.nzcv, cond) {
                    cpu.read_f32(when_true)
                } else {
                    cpu.read_f32(when_false)
                };
                cpu.write_f32(dst, v);
            }
        }
        WireOp::Fcvt {
            dst,
            src,
            dst_is_64,
            src_is_64,
        } => match (dst_is_64, src_is_64) {
            (true, false) => cpu.write_f64(dst, cpu.read_f32(src) as f64),
            (false, true) => cpu.write_f32(dst, cpu.read_f64(src) as f32),
            (true, true) => cpu.write_f64(dst, cpu.read_f64(src)),
            (false, false) => cpu.write_f32(dst, cpu.read_f32(src)),
        },
        WireOp::IntToFloat {
            dst,
            src,
            signed,
            float_is_64,
            int_is_64,
        } => {
            let v = cpu.read_gpr(src);
            let f = match (signed, int_is_64) {
                (true, true) => (v as i64) as f64,
                (true, false) => (v as u32 as i32) as f64,
                (false, true) => v as f64,
                (false, false) => (v as u32) as f64,
            };
            if float_is_64 {
                cpu.write_f64(dst, f);
            } else {
                let fs = match (signed, int_is_64) {
                    (true, true) => (v as i64) as f32,
                    (true, false) => (v as u32 as i32) as f32,
                    (false, true) => v as f32,
                    (false, false) => (v as u32) as f32,
                };
                cpu.write_f32(dst, fs);
            }
        }
        WireOp::FloatToInt {
            dst,
            src,
            signed,
            float_is_64,
            int_is_64,
        } => {
            let f = if float_is_64 {
                cpu.read_f64(src)
            } else {
                cpu.read_f32(src) as f64
            };
            let res = float_to_int_sat(f, signed, int_is_64);
            cpu.write_gpr(dst, res, int_is_64);
        }
        WireOp::VecOp {
            kind,
            dst,
            lhs,
            rhs,
            elem,
            is_128,
            imm,
            index,
        } => {
            exec_vec_op(cpu, kind, dst, lhs, rhs, elem, is_128, imm, index);
        }
        WireOp::SetLazyFlags {
            op_code,
            is_imm_b,
            a,
            b,
            res,
            imm_b,
        } => {
            let va = cpu.read_gpr(a);
            let vb = if is_imm_b { imm_b } else { cpu.read_gpr(b) };
            let vr = cpu.read_gpr(res);
            cpu.gpr[16] = op_code as u64;
            cpu.gpr[17] = va;
            cpu.gpr[18] = vb;
            cpu.gpr[19] = vr;
        }
        WireOp::SetNzcv { src } => {
            cpu.nzcv = (cpu.read_gpr(src) as u32) & 0xF000_0000;
        }
        WireOp::ReadSysReg { dst, reg } => {
            let val = match reg {
                SysReg::TpidrEl0 => cpu.tpidr_el0,
                SysReg::TpidrroEl0 => cpu.tpidrro_el0,
                SysReg::CntvctEl0 => cpu.retired,
                SysReg::CntfrqEl0 => DEFAULT_CNTFRQ_EL0,
                SysReg::Fpcr => cpu.fpcr as u64,
                SysReg::Fpsr => cpu.fpsr as u64,
            };
            cpu.write_gpr(dst, val, true);
        }
        WireOp::WriteSysReg { reg, src } => {
            let val = cpu.read_gpr(src);
            match reg {
                SysReg::TpidrEl0 => cpu.tpidr_el0 = val,
                SysReg::TpidrroEl0 => cpu.tpidrro_el0 = val,
                SysReg::Fpcr => cpu.fpcr = val as u32,
                SysReg::Fpsr => cpu.fpsr = val as u32,
                SysReg::CntvctEl0 | SysReg::CntfrqEl0 => {}
            }
        }
        WireOp::Nop => {}
        WireOp::Syscall(imm) => return Ok(OpControl::Syscall(imm)),
        WireOp::HostCall(target) => return Ok(OpControl::HostCall(target)),
        WireOp::Trap(code) => return Ok(OpControl::Trap(code)),
    }
    Ok(OpControl::Continue)
}

fn exec_op(
    cpu: &mut IrCpuState,
    mem: &GuestMemory,
    tlb: &mut TlbCache,
    op: WireOp,
) -> Result<OpControl, String> {
    match op {
        WireOp::Load {
            dst,
            addr,
            offset,
            width,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            if dst >= FP_BASE && dst < FP_BASE + 32 {
                let v = match width {
                    Width::W8 => tlb_read_u8(tlb, mem, ea)? as u128,
                    Width::W16 => tlb_read_u16(tlb, mem, ea)? as u128,
                    Width::W32 => tlb_read_u32(tlb, mem, ea)? as u128,
                    Width::W64 => tlb_read_u64(tlb, mem, ea)? as u128,
                    Width::W128 => tlb_read_u128(tlb, mem, ea)?,
                };
                cpu.write_vec(dst, v);
            } else {
                let v = mem_read_u64(tlb, mem, ea, width)?;
                cpu.write_gpr(dst, v, true);
            }
            Ok(OpControl::Continue)
        }
        WireOp::LoadPair {
            dst1,
            dst2,
            addr,
            offset,
            width,
        } => {
            exec_load_pair(cpu, mem, tlb, dst1, dst2, addr, offset, width)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadAbs {
            dst,
            addr,
            width,
            signed,
            is_64,
        } => {
            exec_load_abs(cpu, mem, tlb, dst, addr, width, signed, is_64)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadSigned {
            dst,
            addr,
            offset,
            width,
            is_64,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            let v = match width {
                Width::W8 => (tlb_read_u8(tlb, mem, ea)? as i8 as i64) as u64,
                Width::W16 => (tlb_read_u16(tlb, mem, ea)? as i16 as i64) as u64,
                Width::W32 => (tlb_read_u32(tlb, mem, ea)? as i32 as i64) as u64,
                Width::W64 => tlb_read_u64(tlb, mem, ea)?,
                Width::W128 => tlb_read_u128(tlb, mem, ea)? as u64,
            };
            cpu.write_gpr(dst, v, is_64);
            Ok(OpControl::Continue)
        }
        WireOp::Store {
            src,
            addr,
            offset,
            width,
        } => {
            let ea = effective_addr(cpu, addr, offset);
            if src >= FP_BASE && src < FP_BASE + 32 {
                let v = cpu.read_vec(src);
                match width {
                    Width::W8 => tlb_write_u8(tlb, mem, ea, v as u8)?,
                    Width::W16 => tlb_write_u16(tlb, mem, ea, v as u16)?,
                    Width::W32 => tlb_write_u32(tlb, mem, ea, v as u32)?,
                    Width::W64 => tlb_write_u64(tlb, mem, ea, v as u64)?,
                    Width::W128 => tlb_write_u128(tlb, mem, ea, v)?,
                }
            } else {
                mem_write_u64(tlb, mem, ea, cpu.read_gpr(src), width)?;
            }
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::StorePair {
            src1,
            src2,
            addr,
            offset,
            width,
        } => {
            exec_store_pair(cpu, mem, tlb, src1, src2, addr, offset, width)?;
            Ok(OpControl::Continue)
        }
        WireOp::LoadExclusive { dst, addr, width } => {
            let ea = cpu.read_gpr(addr);
            let v = mem_read_u64(tlb, mem, ea, width)?;
            cpu.exclusive_addr = Some(ea);
            cpu.exclusive_val = v;
            cpu.write_gpr(dst, v, true);
            Ok(OpControl::Continue)
        }
        WireOp::StoreExclusive {
            status,
            src,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let ok = if cpu.exclusive_addr == Some(ea) {
                let val = cpu.read_gpr(src);
                let exp = cpu.exclusive_val & width_mask(width);
                let old = match width {
                    Width::W8 => mem.atomic_cas_8(ea, exp, val)?,
                    Width::W16 => mem.atomic_cas_16(ea, exp, val)?,
                    Width::W32 => mem.atomic_cas_32(ea, exp, val)?,
                    Width::W64 => mem.atomic_cas_64(ea, exp, val)?,
                    Width::W128 => {
                        let old = mem.atomic_cas_64(ea, exp, val)?;
                        old
                    }
                };
                (old & width_mask(width)) == exp
            } else {
                false
            };
            cpu.exclusive_addr = None;
            cpu.write_gpr(status, u64::from(!ok), false);
            Ok(OpControl::Continue)
        }
        WireOp::AtomicCas {
            dst,
            expected,
            desired,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let exp = cpu.read_gpr(expected);
            let des = cpu.read_gpr(desired);
            let old = match width {
                Width::W8 => mem.atomic_cas_8(ea, exp, des)?,
                Width::W16 => mem.atomic_cas_16(ea, exp, des)?,
                Width::W32 => mem.atomic_cas_32(ea, exp, des)?,
                Width::W64 | Width::W128 => mem.atomic_cas_64(ea, exp, des)?,
            };
            cpu.write_gpr(dst, old, true);
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::AtomicRmw {
            kind,
            dst,
            value,
            addr,
            width,
        } => {
            let ea = cpu.read_gpr(addr);
            let rhs = cpu.read_gpr(value);
            let old = match width {
                Width::W8 => mem.atomic_rmw_8(ea, kind, rhs)?,
                Width::W16 => mem.atomic_rmw_16(ea, kind, rhs)?,
                Width::W32 => mem.atomic_rmw_32(ea, kind, rhs)?,
                Width::W64 | Width::W128 => mem.atomic_rmw_64(ea, kind, rhs)?,
            };
            cpu.write_gpr(dst, old, true);
            if cpu.exclusive_addr == Some(ea) {
                cpu.exclusive_addr = None;
            }
            Ok(OpControl::Continue)
        }
        WireOp::MemoryBarrier => {
            fence(Ordering::SeqCst);
            tlb.sync_epoch(mem);
            Ok(OpControl::Continue)
        }
        other => exec_pure_op(cpu, other),
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = (h >> 10) & 0x1F;
    let frac = (h & 0x3FF) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // subnormal
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (frac << 13)
    } else {
        sign | (((exp as u32) + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;
    if exp == 0xFF {
        let hfrac = if frac != 0 { 0x200 } else { 0 };
        return (sign << 15) | (0x1F << 10) | hfrac;
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 0x1F {
        return (sign << 15) | (0x1F << 10);
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign << 15;
        }
        let m = (frac | 0x80_0000) >> (1 - new_exp);
        let rounded = (m + 0x1000) >> 13;
        return (sign << 15) | (rounded as u16);
    }
    let rounded = (frac + 0x1000) >> 13;
    if rounded == 0x400 {
        return (sign << 15) | (((new_exp as u16) + 1) << 10);
    }
    (sign << 15) | ((new_exp as u16) << 10) | (rounded as u16)
}

#[allow(clippy::too_many_arguments)]
fn exec_vec_op(
    cpu: &mut IrCpuState,
    kind: VecOpKind,
    dst: RegId,
    lhs: RegId,
    rhs: RegId,
    elem: Width,
    is_128: bool,
    imm: u64,
    index: u8,
) {
    let total_bytes = if is_128 { 16 } else { 8 };
    let eb = elem.bytes().min(8);
    let lanes = total_bytes / eb;
    let mask128 = if is_128 {
        u128::MAX
    } else {
        u64::MAX as u128
    };

    let get_lane_u64 = |v: [u8; 16], i: usize, w: usize| -> u64 {
        let mut b = [0u8; 8];
        let start = i * w;
        if start + w <= 16 {
            b[..w].copy_from_slice(&v[start..start + w]);
        }
        u64::from_le_bytes(b)
    };
    let set_lane_u64 = |out: &mut [u8; 16], i: usize, w: usize, val: u64| {
        let b = val.to_le_bytes();
        let start = i * w;
        if start + w <= 16 {
            out[start..start + w].copy_from_slice(&b[..w]);
        }
    };

    let a_raw = cpu.read_vec(lhs);
    let b_raw = cpu.read_vec(rhs);
    let d_raw = cpu.read_vec(dst);
    let a = a_raw.to_le_bytes();
    let b = b_raw.to_le_bytes();
    let mut out = [0u8; 16];

    match kind {
        VecOpKind::And => cpu.write_vec(dst, (a_raw & b_raw) & mask128),
        VecOpKind::Or => cpu.write_vec(dst, (a_raw | b_raw) & mask128),
        VecOpKind::Xor => cpu.write_vec(dst, (a_raw ^ b_raw) & mask128),
        VecOpKind::Bic => cpu.write_vec(dst, (a_raw & !b_raw) & mask128),
        VecOpKind::Not => cpu.write_vec(dst, (!a_raw) & mask128),
        VecOpKind::Bit => {
            cpu.write_vec(dst, ((d_raw & !b_raw) | (a_raw & b_raw)) & mask128);
        }
        VecOpKind::Bsl => {
            cpu.write_vec(dst, ((a_raw & d_raw) | (b_raw & !d_raw)) & mask128);
        }
        VecOpKind::Add | VecOpKind::Sub | VecOpKind::Mul | VecOpKind::Cmeq => {
            for i in 0..lanes {
                let la = get_lane_u64(a, i, eb);
                let lb = get_lane_u64(b, i, eb);
                let emask = if eb == 8 { u64::MAX } else { (1u64 << (eb * 8)) - 1 };
                let r = match kind {
                    VecOpKind::Add => la.wrapping_add(lb) & emask,
                    VecOpKind::Sub => la.wrapping_sub(lb) & emask,
                    VecOpKind::Mul => la.wrapping_mul(lb) & emask,
                    VecOpKind::Cmeq => {
                        if (la & emask) == (lb & emask) {
                            emask
                        } else {
                            0
                        }
                    }
                    _ => unreachable!(),
                };
                set_lane_u64(&mut out, i, eb, r);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Fadd | VecOpKind::Fsub | VecOpKind::Fmul | VecOpKind::Fdiv => {
            match elem {
                Width::W64 => {
                    let flanes = total_bytes / 8;
                    for i in 0..flanes {
                        let fa = f64::from_bits(get_lane_u64(a, i, 8));
                        let fb = f64::from_bits(get_lane_u64(b, i, 8));
                        let fr = match kind {
                            VecOpKind::Fadd => fa + fb,
                            VecOpKind::Fsub => fa - fb,
                            VecOpKind::Fmul => fa * fb,
                            VecOpKind::Fdiv => fa / fb,
                            _ => unreachable!(),
                        };
                        set_lane_u64(&mut out, i, 8, fr.to_bits());
                    }
                }
                _ => {
                    let flanes = total_bytes / 4;
                    for i in 0..flanes {
                        let fa = f32::from_bits(get_lane_u64(a, i, 4) as u32);
                        let fb = f32::from_bits(get_lane_u64(b, i, 4) as u32);
                        let fr = match kind {
                            VecOpKind::Fadd => fa + fb,
                            VecOpKind::Fsub => fa - fb,
                            VecOpKind::Fmul => fa * fb,
                            VecOpKind::Fdiv => fa / fb,
                            _ => unreachable!(),
                        };
                        set_lane_u64(&mut out, i, 4, fr.to_bits() as u64);
                    }
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::FmulElem | VecOpKind::FmlaElem | VecOpKind::FmlsElem => {
            let acc = d_raw.to_le_bytes();
            match elem {
                Width::W64 => {
                    let fb = f64::from_bits(get_lane_u64(b, index as usize, 8));
                    let flanes = total_bytes / 8;
                    for i in 0..flanes {
                        let fa = f64::from_bits(get_lane_u64(a, i, 8));
                        let fd = f64::from_bits(get_lane_u64(acc, i, 8));
                        let fr = match kind {
                            VecOpKind::FmulElem => fa * fb,
                            VecOpKind::FmlaElem => fd + fa * fb,
                            VecOpKind::FmlsElem => fd - fa * fb,
                            _ => unreachable!(),
                        };
                        set_lane_u64(&mut out, i, 8, fr.to_bits());
                    }
                }
                _ => {
                    let fb = f32::from_bits(get_lane_u64(b, index as usize, 4) as u32);
                    let flanes = total_bytes / 4;
                    for i in 0..flanes {
                        let fa = f32::from_bits(get_lane_u64(a, i, 4) as u32);
                        let fd = f32::from_bits(get_lane_u64(acc, i, 4) as u32);
                        let fr = match kind {
                            VecOpKind::FmulElem => fa * fb,
                            VecOpKind::FmlaElem => fd + fa * fb,
                            VecOpKind::FmlsElem => fd - fa * fb,
                            _ => unreachable!(),
                        };
                        set_lane_u64(&mut out, i, 4, fr.to_bits() as u64);
                    }
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::MulElem | VecOpKind::MlaElem | VecOpKind::MlsElem => {
            let acc = d_raw.to_le_bytes();
            let sb = get_lane_u64(b, index as usize, eb);
            for i in 0..lanes {
                let la = get_lane_u64(a, i, eb);
                let ld = get_lane_u64(acc, i, eb);
                let prod = la.wrapping_mul(sb);
                let r = match kind {
                    VecOpKind::MulElem => prod,
                    VecOpKind::MlaElem => ld.wrapping_add(prod),
                    VecOpKind::MlsElem => ld.wrapping_sub(prod),
                    _ => unreachable!(),
                };
                set_lane_u64(&mut out, i, eb, r);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Fcvtl => {
            // Widens lower (is_128=false) or upper (is_128=true) half of lhs: f32->f64 or f16->f32.
            match elem {
                Width::W32 => {
                    let base = if is_128 { 2 } else { 0 };
                    for i in 0..2 {
                        let fa = f32::from_bits(get_lane_u64(a, base + i, 4) as u32);
                        set_lane_u64(&mut out, i, 8, (fa as f64).to_bits());
                    }
                }
                Width::W16 => {
                    let base = if is_128 { 4 } else { 0 };
                    for i in 0..4 {
                        let h = get_lane_u64(a, base + i, 2) as u16;
                        set_lane_u64(&mut out, i, 4, f16_to_f32(h).to_bits() as u64);
                    }
                }
                _ => {}
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Fcvtn => {
            // Narrows lhs into lower (is_128=false) or upper (is_128=true) half of dst: f64->f32 or f32->f16.
            if is_128 {
                out = d_raw.to_le_bytes();
            }
            match elem {
                Width::W32 => {
                    let base = if is_128 { 2 } else { 0 };
                    for i in 0..2 {
                        let fa = f64::from_bits(get_lane_u64(a, i, 8));
                        set_lane_u64(&mut out, base + i, 4, (fa as f32).to_bits() as u64);
                    }
                }
                Width::W16 => {
                    let base = if is_128 { 4 } else { 0 };
                    for i in 0..4 {
                        let fa = f32::from_bits(get_lane_u64(a, i, 4) as u32);
                        set_lane_u64(&mut out, base + i, 2, f32_to_f16(fa) as u64);
                    }
                }
                _ => {}
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Fcvtzs | VecOpKind::Fcvtzu => {
            match elem {
                Width::W64 => {
                    let flanes = total_bytes / 8;
                    for i in 0..flanes {
                        let fa = f64::from_bits(get_lane_u64(a, i, 8));
                        let r = if fa.is_nan() {
                            0u64
                        } else if kind == VecOpKind::Fcvtzs {
                            (fa.trunc() as i64) as u64
                        } else {
                            fa.trunc() as u64
                        };
                        set_lane_u64(&mut out, i, 8, r);
                    }
                }
                _ => {
                    let flanes = total_bytes / 4;
                    for i in 0..flanes {
                        let fa = f32::from_bits(get_lane_u64(a, i, 4) as u32);
                        let r = if fa.is_nan() {
                            0u64
                        } else if kind == VecOpKind::Fcvtzs {
                            (fa.trunc() as i32) as u32 as u64
                        } else {
                            (fa.trunc() as u32) as u64
                        };
                        set_lane_u64(&mut out, i, 4, r);
                    }
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Scvtf | VecOpKind::Ucvtf => {
            match elem {
                Width::W64 => {
                    let flanes = total_bytes / 8;
                    for i in 0..flanes {
                        let raw = get_lane_u64(a, i, 8);
                        let f = if kind == VecOpKind::Scvtf {
                            (raw as i64) as f64
                        } else {
                            raw as f64
                        };
                        set_lane_u64(&mut out, i, 8, f.to_bits());
                    }
                }
                _ => {
                    let flanes = total_bytes / 4;
                    for i in 0..flanes {
                        let raw = get_lane_u64(a, i, 4) as u32;
                        let f = if kind == VecOpKind::Scvtf {
                            (raw as i32) as f32
                        } else {
                            raw as f32
                        };
                        set_lane_u64(&mut out, i, 4, f.to_bits() as u64);
                    }
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Fabs | VecOpKind::Fneg => {
            match elem {
                Width::W64 => {
                    let flanes = total_bytes / 8;
                    let mask = if kind == VecOpKind::Fabs {
                        !(1u64 << 63)
                    } else {
                        1u64 << 63
                    };
                    for i in 0..flanes {
                        let bits = get_lane_u64(a, i, 8);
                        let r = if kind == VecOpKind::Fabs {
                            bits & mask
                        } else {
                            bits ^ mask
                        };
                        set_lane_u64(&mut out, i, 8, r);
                    }
                }
                _ => {
                    let flanes = total_bytes / 4;
                    let mask = if kind == VecOpKind::Fabs {
                        !(1u32 << 31)
                    } else {
                        1u32 << 31
                    };
                    for i in 0..flanes {
                        let bits = get_lane_u64(a, i, 4) as u32;
                        let r = if kind == VecOpKind::Fabs {
                            bits & mask
                        } else {
                            bits ^ mask
                        };
                        set_lane_u64(&mut out, i, 4, r as u64);
                    }
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Abs | VecOpKind::Neg => {
            let bits = (eb * 8) as u32;
            let emask = if eb == 8 { u64::MAX } else { (1u64 << bits) - 1 };
            let sign_shift = 64 - bits;
            for i in 0..lanes {
                let la = get_lane_u64(a, i, eb) & emask;
                let signed = ((la << sign_shift) as i64) >> sign_shift;
                let r = match kind {
                    VecOpKind::Neg => signed.wrapping_neg() as u64 & emask,
                    VecOpKind::Abs => signed.wrapping_abs() as u64 & emask,
                    _ => unreachable!(),
                };
                set_lane_u64(&mut out, i, eb, r);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Dup => {
            let scalar = if lhs >= FP_BASE && lhs < FP_BASE + 32 {
                get_lane_u64(a, index as usize, eb)
            } else {
                cpu.read_gpr(lhs)
            };
            for i in 0..lanes {
                set_lane_u64(&mut out, i, eb, scalar);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::MovI => {
            for i in 0..lanes {
                set_lane_u64(&mut out, i, eb, imm);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Zip1 => {
            let half = lanes / 2;
            for i in 0..half {
                set_lane_u64(&mut out, i * 2, eb, get_lane_u64(a, i, eb));
                set_lane_u64(&mut out, i * 2 + 1, eb, get_lane_u64(b, i, eb));
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Zip2 => {
            let half = lanes / 2;
            for i in 0..half {
                set_lane_u64(&mut out, i * 2, eb, get_lane_u64(a, half + i, eb));
                set_lane_u64(&mut out, i * 2 + 1, eb, get_lane_u64(b, half + i, eb));
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Uzp1 => {
            let half = lanes / 2;
            for i in 0..half {
                set_lane_u64(&mut out, i, eb, get_lane_u64(a, i * 2, eb));
                set_lane_u64(&mut out, half + i, eb, get_lane_u64(b, i * 2, eb));
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Uzp2 => {
            let half = lanes / 2;
            for i in 0..half {
                set_lane_u64(&mut out, i, eb, get_lane_u64(a, i * 2 + 1, eb));
                set_lane_u64(&mut out, half + i, eb, get_lane_u64(b, i * 2 + 1, eb));
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Ext => {
            let shift = (index as usize) % total_bytes;
            let mut concat = [0u8; 32];
            concat[..total_bytes].copy_from_slice(&a[..total_bytes]);
            concat[total_bytes..total_bytes * 2].copy_from_slice(&b[..total_bytes]);
            out[..total_bytes].copy_from_slice(&concat[shift..shift + total_bytes]);
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Shl | VecOpKind::ShrU | VecOpKind::ShrS => {
            let bits = (eb * 8) as u32;
            let emask = if eb == 8 { u64::MAX } else { (1u64 << bits) - 1 };
            for i in 0..lanes {
                let la = get_lane_u64(a, i, eb) & emask;
                let sh = if rhs == ZERO_REG {
                    imm
                } else {
                    get_lane_u64(b, i, eb)
                };
                let r = if sh >= bits as u64 {
                    match kind {
                        VecOpKind::ShrS => {
                            let sign = (la >> (bits - 1)) != 0;
                            if sign { emask } else { 0 }
                        }
                        _ => 0,
                    }
                } else {
                    let s = sh as u32;
                    match kind {
                        VecOpKind::Shl => (la << s) & emask,
                        VecOpKind::ShrU => (la >> s) & emask,
                        VecOpKind::ShrS => {
                            let shift_s = 64 - bits;
                            let signed = ((la << shift_s) as i64) >> shift_s;
                            ((signed >> s) as u64) & emask
                        }
                        _ => unreachable!(),
                    }
                };
                set_lane_u64(&mut out, i, eb, r);
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Ins => {
            out = d_raw.to_le_bytes();
            let val = if lhs >= FP_BASE && lhs < FP_BASE + 32 {
                get_lane_u64(a, imm as usize, eb)
            } else {
                cpu.read_gpr(lhs)
            };
            set_lane_u64(&mut out, index as usize, eb, val);
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Umov => {
            let val = get_lane_u64(a, index as usize, eb);
            cpu.write_gpr(dst, val, eb == 8);
        }
        VecOpKind::Smov => {
            let raw = get_lane_u64(a, index as usize, eb);
            let sext = match eb {
                1 => (raw as u8 as i8 as i64) as u64,
                2 => (raw as u16 as i16 as i64) as u64,
                4 => (raw as u32 as i32 as i64) as u64,
                _ => raw,
            };
            cpu.write_gpr(dst, sext, is_128);
        }
        VecOpKind::Cnt => {
            for i in 0..total_bytes {
                out[i] = a[i].count_ones() as u8;
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
        VecOpKind::Rev64 => {
            let containers = if is_128 { 2 } else { 1 };
            let esz = match elem {
                Width::W8 => 1usize,
                Width::W16 => 2usize,
                Width::W32 => 4usize,
                _ => 8usize,
            };
            for c in 0..containers {
                let base = c * 8;
                let lanes = 8 / esz;
                for l in 0..lanes {
                    let src_off = base + l * esz;
                    let dst_off = base + (lanes - 1 - l) * esz;
                    out[dst_off..dst_off + esz].copy_from_slice(&a[src_off..src_off + esz]);
                }
            }
            cpu.write_vec(dst, u128::from_le_bytes(out));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::memory::{HEAP_ARENA_START, MAP_ARENA_START, PAGE_SIZE, Perm};
    use crate::ir::ops::fp_reg;

    struct MapLifter {
        blocks: HashMap<u64, IrBlock>,
    }

    impl BlockLifter for MapLifter {
        fn lift_block(&mut self, _mem: &GuestMemory, pc: u64) -> Result<IrBlock, String> {
            self.blocks
                .get(&pc)
                .cloned()
                .ok_or_else(|| format!("missing test block at {pc:#x}"))
        }
    }

    #[test]
    fn guest_memory_map_perm_cross_page_and_heap() {
        let mem = GuestMemory::new();
        let base = mem.map_region(0, PAGE_SIZE * 2, Perm::RW).unwrap();
        assert!(base >= MAP_ARENA_START);
        assert!(mem.is_mapped(base));
        assert!(mem.is_mapped(base + PAGE_SIZE));

        // Cross-page u128 read/write.
        let cross = base + PAGE_SIZE - 5;
        let val = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10u128;
        mem.write_u128(cross, val).unwrap();
        assert_eq!(mem.read_u128(cross).unwrap(), val);

        // Permission check.
        mem.set_perm(base, PAGE_SIZE, Perm::RX).unwrap();
        assert!(mem.write_u32(base, 0x1234).is_err());
        assert_eq!(mem.read_insn_u32(base).unwrap(), 0);
        assert_eq!(mem.read_u32(base).unwrap(), 0);

        // Unmap.
        mem.unmap_region(base, PAGE_SIZE).unwrap();
        assert!(!mem.is_mapped(base));
        assert!(mem.read_u8(base).is_err());

        // C string read.
        mem.write_bytes(base + PAGE_SIZE, b"proscenia\0junk").unwrap();
        assert_eq!(mem.read_cstr(base + PAGE_SIZE, 64).unwrap(), "proscenia");

        // Heap alloc/free/coalesce/size_of_alloc/alignment.
        let p1 = mem.alloc(100, 64).unwrap();
        assert!(p1 >= HEAP_ARENA_START);
        assert_eq!(p1 % 64, 0);
        assert_eq!(mem.size_of_alloc(p1), Some(100));
        let p2 = mem.alloc(200, 16).unwrap();
        assert_ne!(p1, p2);
        mem.free(p1).unwrap();
        assert_eq!(mem.size_of_alloc(p1), None);
        assert!(mem.free(p1).is_err()); // double free rejected
        mem.free(0).unwrap(); // NULL free is no-op
        mem.free(p2).unwrap();
        let p3 = mem.alloc(256, 32).unwrap();
        assert_eq!(p3 % 32, 0);
        assert_eq!(mem.size_of_alloc(p3), Some(256));
    }

    #[test]
    fn flags_carry_overflow_32_and_64() {
        let mut cpu = IrCpuState::new();
        let mem = GuestMemory::new();
        let mut tlb = TlbCache::new();

        // 64-bit signed overflow: i64::MAX + 1 -> N=1, Z=0, C=0, V=1
        cpu.gpr[0] = i64::MAX as u64;
        cpu.gpr[1] = 1;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Adds {
                dst: 2,
                lhs: 0,
                rhs: 1,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[2], i64::MIN as u64);
        assert_eq!(cpu.nzcv, NZCV_N | NZCV_V);
        assert!(eval_cond(cpu.nzcv, Cond::Ge)); // N == V
        assert!(!eval_cond(cpu.nzcv, Cond::Lt));

        // 32-bit unsigned carry: 0xFFFF_FFFF + 1 -> N=0, Z=1, C=1, V=0
        cpu.gpr[0] = 0xFFFF_FFFF;
        cpu.gpr[1] = 1;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Adds {
                dst: 2,
                lhs: 0,
                rhs: 1,
                is_64: false,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[2], 0);
        assert_eq!(cpu.nzcv, NZCV_Z | NZCV_C);
        assert!(eval_cond(cpu.nzcv, Cond::Eq));
        assert!(eval_cond(cpu.nzcv, Cond::Cs));
        assert!(!eval_cond(cpu.nzcv, Cond::Hi));

        // 32-bit subtraction borrow vs no borrow
        cpu.gpr[0] = 5;
        cpu.gpr[1] = 10;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Subs {
                dst: ZERO_REG,
                lhs: 0,
                rhs: 1,
                is_64: false,
            },
        )
        .unwrap();
        assert_eq!(cpu.nzcv, NZCV_N);
        assert!(eval_cond(cpu.nzcv, Cond::Cc));
        assert!(eval_cond(cpu.nzcv, Cond::Lt));
        assert!(eval_cond(cpu.nzcv, Cond::Le));
    }

    #[test]
    fn fp_and_neon_ops() {
        let mut cpu = IrCpuState::new();
        let mem = GuestMemory::new();
        let mut tlb = TlbCache::new();

        cpu.write_f64(fp_reg(0), 2.5);
        cpu.write_f64(fp_reg(1), 4.0);
        cpu.write_f64(fp_reg(2), 1.0);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Fmadd {
                dst: fp_reg(3),
                mul_a: fp_reg(0),
                mul_b: fp_reg(1),
                acc: fp_reg(2),
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.read_f64(fp_reg(3)), 11.0);

        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Fcmp {
                lhs: fp_reg(3),
                rhs: fp_reg(1),
                is_64: true,
            },
        )
        .unwrap();
        assert!(eval_cond(cpu.nzcv, Cond::Gt));

        // NaN comparison -> unordered (C=1, V=1)
        cpu.write_f64(fp_reg(4), f64::NAN);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Fcmp {
                lhs: fp_reg(4),
                rhs: fp_reg(1),
                is_64: true,
            },
        )
        .unwrap();
        assert!(eval_cond(cpu.nzcv, Cond::Vs));

        // NEON f32x4 Add + Dup + Umov + Zip1
        let a = u128::from_le_bytes(
            [1.0f32, 2.0, 3.0, 4.0]
                .map(f32::to_le_bytes)
                .concat()
                .try_into()
                .unwrap(),
        );
        cpu.vec[0] = a;
        cpu.gpr[0] = 10.0f32.to_bits() as u64;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Dup,
                dst: fp_reg(1),
                lhs: 0,
                rhs: ZERO_REG,
                elem: Width::W32,
                is_128: true,
                imm: 0,
                index: 0,
            },
        )
        .unwrap();
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Fadd,
                dst: fp_reg(2),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                elem: Width::W32,
                is_128: true,
                imm: 0,
                index: 0,
            },
        )
        .unwrap();
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Umov,
                dst: 5,
                lhs: fp_reg(2),
                rhs: ZERO_REG,
                elem: Width::W32,
                is_128: false,
                imm: 0,
                index: 2,
            },
        )
        .unwrap();
        assert_eq!(f32::from_bits(cpu.gpr[5] as u32), 13.0);

        // CNT per byte
        cpu.vec[5] = 0xFF00_0F01u128;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Cnt,
                dst: fp_reg(6),
                lhs: fp_reg(5),
                rhs: ZERO_REG,
                elem: Width::W8,
                is_128: false,
                imm: 0,
                index: 0,
            },
        )
        .unwrap();
        assert_eq!((cpu.vec[6] as u32).to_le_bytes(), [1, 4, 0, 8]);
    }

    #[test]
    fn atomics_and_exclusives() {
        let mut cpu = IrCpuState::new();
        let mem = GuestMemory::new();
        let mut tlb = TlbCache::new();
        let addr = mem.alloc(64, 8).unwrap();
        mem.write_u64(addr, 42).unwrap();
        cpu.gpr[0] = addr;

        // Exclusive success
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::LoadExclusive {
                dst: 1,
                addr: 0,
                width: Width::W64,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[1], 42);
        cpu.gpr[2] = 99;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::StoreExclusive {
                status: 3,
                src: 2,
                addr: 0,
                width: Width::W64,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[3], 0);
        assert_eq!(mem.read_u64(addr).unwrap(), 99);

        // Exclusive failure without preceding load
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::StoreExclusive {
                status: 3,
                src: 1,
                addr: 0,
                width: Width::W64,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[3], 1);
        assert_eq!(mem.read_u64(addr).unwrap(), 99);

        // Atomic CAS match & mismatch
        cpu.gpr[4] = 99;
        cpu.gpr[5] = 123;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::AtomicCas {
                dst: 6,
                expected: 4,
                desired: 5,
                addr: 0,
                width: Width::W64,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[6], 99);
        assert_eq!(mem.read_u64(addr).unwrap(), 123);

        // Atomic RMW Add
        cpu.gpr[7] = 7;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::AtomicRmw {
                kind: AtomicRmwKind::Add,
                dst: 8,
                value: 7,
                addr: 0,
                width: Width::W64,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[8], 123);
        assert_eq!(mem.read_u64(addr).unwrap(), 130);
    }

    #[test]
    fn interpreter_branches_stub_sentinel_and_budget() {
        let sentinel = 0xDEAD_0000;
        let stub_range = (0xBEEF_0000, 0xBEEF_1000);
        let mut blocks = HashMap::new();
        // 0x1000: loop x1 from 3 down to 0, adding 10 to x0; then call stub 0xBEEF_0010, then return.
        blocks.insert(
            0x1000,
            IrBlock {
                start_pc: 0x1000,
                end_pc: 0x100C,
                guest_insns: 3,
                ops: vec![
                    WireOp::AddImm {
                        dst: 0,
                        lhs: 0,
                        imm: 10,
                        is_64: true,
                    },
                    WireOp::SubImm {
                        dst: 1,
                        lhs: 1,
                        imm: 1,
                        is_64: true,
                    },
                ],
                term: BlockTerm::BranchZero {
                    reg: 1,
                    is_64: true,
                    nonzero: true,
                    target: 0x1000,
                    fallthrough: 0x100C,
                },
                fault_sites: None,
            },
        );
        blocks.insert(
            0x100C,
            IrBlock {
                start_pc: 0x100C,
                end_pc: 0x1010,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::CallDirect {
                    target: 0xBEEF_0010,
                    ret_pc: 0x1010,
                    link_reg: 30,
                },
                fault_sites: None,
            },
        );
        blocks.insert(
            0x1010,
            IrBlock {
                start_pc: 0x1010,
                end_pc: 0x1014,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        );

        let mut lifter = MapLifter { blocks };
        let mut interp = IrInterpreter::new();
        let mut mem = GuestMemory::new();
        let mut cpu = IrCpuState::new();
        cpu.pc = 0x1000;
        cpu.gpr[1] = 3;
        cpu.gpr[30] = sentinel;

        // Budget exhausted after 1 block (3 insns < budget 4, next block brings it to 6 >= 4).
        let out = interp
            .run(&mut lifter, &mut cpu, &mut mem, sentinel, stub_range, 4)
            .unwrap();
        assert_eq!(out, IrOutcome::Budget);
        assert_eq!(cpu.gpr[0], 20);

        // Resume hits HostStub.
        let out = interp
            .run(&mut lifter, &mut cpu, &mut mem, sentinel, stub_range, 100)
            .unwrap();
        assert_eq!(out, IrOutcome::HostStub(0xBEEF_0010));
        assert_eq!(cpu.gpr[0], 30);
        assert_eq!(cpu.gpr[30], 0x1010);

        // Stub adds 5 and returns to 0x1010; restore outer sentinel in x30.
        cpu.gpr[0] += 5;
        cpu.pc = cpu.gpr[30];
        cpu.gpr[30] = sentinel;
        let out = interp
            .run(&mut lifter, &mut cpu, &mut mem, sentinel, stub_range, 100)
            .unwrap();
        assert_eq!(out, IrOutcome::Returned(35));

        // Immediate sentinel return.
        assert_eq!(
            interp
                .run(&mut lifter, &mut cpu, &mut mem, sentinel, stub_range, 0)
                .unwrap(),
            IrOutcome::Returned(35)
        );

        // Cache invalidation removes overlapping block.
        assert!(interp.shared.contains_key(0x1000));
        interp.invalidate_range(0x1004, 4);
        assert!(!interp.shared.contains_key(0x1000));
        interp.invalidate_all();
        assert!(interp.shared.is_empty());
    }

    #[test]
    fn bitfield_rev_ccmp_and_more_neon() {
        let mut cpu = IrCpuState::new();
        let mem = GuestMemory::new();
        let mut tlb = TlbCache::new();

        // BFI: insert low 8 bits of 0xAB into dst[8..16], preserving other bits.
        cpu.gpr[0] = 0x1122_3344;
        cpu.gpr[1] = 0x0000_00AB;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Bfm {
                dst: 0,
                src: 1,
                immr: 24, // 32 - 8
                imms: 7,  // width - 1
                is_64: false,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[0], 0x1122_AB44);

        // BFXIL: extract src[8..16] into dst[0..8], preserving upper bits.
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Bfm {
                dst: 0,
                src: 0,
                immr: 8,
                imms: 15,
                is_64: false,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[0], 0x1122_ABAB);

        // REV16 / REV32 / REV64
        cpu.gpr[2] = 0x0102_0304_0506_0708;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Rev {
                dst: 3,
                src: 2,
                kind: Width::W16,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[3], 0x0201_0403_0605_0807);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Rev {
                dst: 3,
                src: 2,
                kind: Width::W32,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[3], 0x0403_0201_0807_0605);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Rev {
                dst: 3,
                src: 2,
                kind: Width::W64,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[3], 0x0807_0605_0403_0201);

        // CCMP false branch loads immediate nzcv; true branch compares.
        cpu.nzcv = NZCV_Z;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Ccmp {
                cond: Cond::Ne,
                lhs: 0,
                rhs: 1,
                nzcv_imm: 0b0101, // Z | V
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.nzcv, NZCV_Z | NZCV_V);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::Ccmp {
                cond: Cond::Eq,
                lhs: 1,
                rhs: 1,
                nzcv_imm: 0,
                is_64: true,
            },
        )
        .unwrap();
        assert_eq!(cpu.nzcv, NZCV_Z | NZCV_C);

        // Zip1 / Uzp1 / Ext / ShrS / Ins / Smov / Bit / Bsl
        cpu.vec[0] = u128::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0]);
        cpu.vec[1] = u128::from_le_bytes([10, 11, 12, 13, 14, 15, 16, 17, 0, 0, 0, 0, 0, 0, 0, 0]);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Zip1,
                dst: fp_reg(2),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                elem: Width::W8,
                is_128: false,
                imm: 0,
                index: 0,
            },
        )
        .unwrap();
        assert_eq!(
            &cpu.vec[2].to_le_bytes()[..8],
            &[0, 10, 1, 11, 2, 12, 3, 13]
        );
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Ext,
                dst: fp_reg(3),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                elem: Width::W8,
                is_128: false,
                imm: 0,
                index: 6,
            },
        )
        .unwrap();
        assert_eq!(
            &cpu.vec[3].to_le_bytes()[..8],
            &[6, 7, 10, 11, 12, 13, 14, 15]
        );
        cpu.vec[4] = (-8i32 as u32) as u128;
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::ShrS,
                dst: fp_reg(5),
                lhs: fp_reg(4),
                rhs: ZERO_REG,
                elem: Width::W32,
                is_128: false,
                imm: 1,
                index: 0,
            },
        )
        .unwrap();
        assert_eq!(cpu.vec[5] as u32 as i32, -4);
        exec_op(
            &mut cpu,
            &mem,
            &mut tlb,
            WireOp::VecOp {
                kind: VecOpKind::Smov,
                dst: 6,
                lhs: fp_reg(5),
                rhs: ZERO_REG,
                elem: Width::W32,
                is_128: true,
                imm: 0,
                index: 0,
            },
        )
        .unwrap();
        assert_eq!(cpu.gpr[6] as i64, -4);
    }

    #[test]
    fn shared_block_cache_epoch_and_l1_sync() {
        let shared = Arc::new(SharedBlockCache::new());
        let mut vcpu1 = IrInterpreter::with_shared_cache(Arc::clone(&shared));
        let mut vcpu2 = IrInterpreter::with_shared_cache(Arc::clone(&shared));

        let sentinel = 0xDEAD_0000;
        let mut blocks = HashMap::new();
        blocks.insert(
            0x2000,
            IrBlock {
                start_pc: 0x2000,
                end_pc: 0x2004,
                guest_insns: 1,
                ops: vec![WireOp::MovImm { dst: 0, imm: 11 }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        );
        let mut lifter = MapLifter { blocks };
        let mem = GuestMemory::new();

        let mut cpu1 = IrCpuState::new();
        cpu1.pc = 0x2000;
        cpu1.gpr[30] = sentinel;
        assert_eq!(
            vcpu1
                .run(&mut lifter, &mut cpu1, &mem, sentinel, (0, 0), 10)
                .unwrap(),
            IrOutcome::Returned(11)
        );
        assert!(shared.contains_key(0x2000));

        // vcpu2 warms its L1 directly from the shared L2 cache.
        let mut cpu2 = IrCpuState::new();
        cpu2.pc = 0x2000;
        cpu2.gpr[30] = sentinel;
        assert_eq!(
            vcpu2
                .run(&mut lifter, &mut cpu2, &mem, sentinel, (0, 0), 10)
                .unwrap(),
            IrOutcome::Returned(11)
        );

        // Replace lifted code and invalidate via vcpu1; vcpu2 must observe new epoch and re-lift.
        lifter.blocks.insert(
            0x2000,
            IrBlock {
                start_pc: 0x2000,
                end_pc: 0x2004,
                guest_insns: 1,
                ops: vec![WireOp::MovImm { dst: 0, imm: 29 }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        );
        vcpu1.invalidate_range(0x2000, 4);

        cpu2.pc = 0x2000;
        cpu2.gpr[30] = sentinel;
        assert_eq!(
            vcpu2
                .run(&mut lifter, &mut cpu2, &mem, sentinel, (0, 0), 10)
                .unwrap(),
            IrOutcome::Returned(29)
        );
    }

    struct VecBus {
        base: u64,
        data: Vec<u8>,
        invalidated: bool,
    }

    impl VecBus {
        fn new(base: u64, size: usize) -> Self {
            Self {
                base,
                data: vec![0u8; size],
                invalidated: false,
            }
        }
        fn off(&self, addr: u64, len: usize) -> Result<usize, String> {
            let rel = addr
                .checked_sub(self.base)
                .ok_or_else(|| format!("unmapped {addr:#x}"))? as usize;
            if rel.saturating_add(len) > self.data.len() {
                return Err(format!("oob {addr:#x}"));
            }
            Ok(rel)
        }
    }

    impl IrMemBus for VecBus {
        fn read_u8(&mut self, addr: u64) -> Result<u8, String> {
            let o = self.off(addr, 1)?;
            Ok(self.data[o])
        }
        fn read_u16(&mut self, addr: u64) -> Result<u16, String> {
            let o = self.off(addr, 2)?;
            Ok(u16::from_le_bytes(self.data[o..o + 2].try_into().unwrap()))
        }
        fn read_u32(&mut self, addr: u64) -> Result<u32, String> {
            let o = self.off(addr, 4)?;
            Ok(u32::from_le_bytes(self.data[o..o + 4].try_into().unwrap()))
        }
        fn read_u64(&mut self, addr: u64) -> Result<u64, String> {
            let o = self.off(addr, 8)?;
            Ok(u64::from_le_bytes(self.data[o..o + 8].try_into().unwrap()))
        }
        fn read_u128(&mut self, addr: u64) -> Result<u128, String> {
            let o = self.off(addr, 16)?;
            Ok(u128::from_le_bytes(
                self.data[o..o + 16].try_into().unwrap(),
            ))
        }
        fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), String> {
            let o = self.off(addr, 1)?;
            self.data[o] = val;
            Ok(())
        }
        fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), String> {
            let o = self.off(addr, 2)?;
            self.data[o..o + 2].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), String> {
            let o = self.off(addr, 4)?;
            self.data[o..o + 4].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), String> {
            let o = self.off(addr, 8)?;
            self.data[o..o + 8].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn write_u128(&mut self, addr: u64, val: u128) -> Result<(), String> {
            let o = self.off(addr, 16)?;
            self.data[o..o + 16].copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        fn smc_invalidated(&self) -> bool {
            self.invalidated
        }
    }

    #[test]
    fn packed_op_size_flat_regs_and_full_equivalence() {
        use crate::ir::ops::tmp_reg;
        assert_eq!(std::mem::size_of::<PackedOp>(), 16);
        assert_eq!(std::mem::align_of::<PackedOp>(), 8);
        let probe = PackedOp::new(0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x789A, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(probe.op(), 0xA1);
        assert_eq!(probe.flags(), 0xB2);
        assert_eq!(probe.rd(), 0xC3);
        assert_eq!(probe.rs1(), 0xD4);
        assert_eq!(probe.rs2(), 0xE5);
        assert_eq!(probe.rs3(), 0xF6);
        assert_eq!(probe.aux(), 0x789A);
        assert_eq!(probe.imm, 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(PackedOp::hdr_op(probe.hdr), 0xA1);
        assert_eq!(PackedOp::hdr_flags(probe.hdr), 0xB2);
        assert_eq!(PackedOp::hdr_rd(probe.hdr), 0xC3);
        assert_eq!(PackedOp::hdr_rs1(probe.hdr), 0xD4);
        assert_eq!(PackedOp::hdr_rs2(probe.hdr), 0xE5);
        assert_eq!(PackedOp::hdr_rs3(probe.hdr), 0xF6);
        assert_eq!(PackedOp::hdr_aux(probe.hdr), 0x789A);
        let ext_probe = PackedOp::ext(0xBEEF);
        assert_eq!(ext_probe.op(), PK_EXT);
        assert_eq!(ext_probe.aux(), 0xBEEF);

        let mem_base = 0x10_0000u64;
        let mem = GuestMemory::new();
        mem.map_region(mem_base, 0x1000, crate::ir::memory::Perm::RW)
            .unwrap();
        let mem_ref = GuestMemory::new();
        mem_ref
            .map_region(mem_base, 0x1000, crate::ir::memory::Perm::RW)
            .unwrap();

        let ops = vec![
            WireOp::MovImm { dst: 0, imm: 12345 },
            WireOp::MovReg {
                dst: tmp_reg(0),
                src: 0,
                is_64: true,
            },
            WireOp::Add {
                dst: 1,
                lhs: 0,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::AddImm {
                dst: 2,
                lhs: 1,
                imm: 77,
                is_64: false,
            },
            WireOp::Sub {
                dst: 3,
                lhs: 2,
                rhs: 0,
                is_64: true,
            },
            WireOp::SubImm {
                dst: 4,
                lhs: 3,
                imm: 9,
                is_64: true,
            },
            WireOp::Adds {
                dst: 5,
                lhs: 4,
                rhs: ZERO_REG,
                is_64: true,
            },
            WireOp::Subs {
                dst: ZERO_REG,
                lhs: 5,
                rhs: 4,
                is_64: true,
            },
            WireOp::Cset {
                dst: 6,
                cond: Cond::Eq,
                is_64: true,
            },
            WireOp::Csel {
                dst: 7,
                cond: Cond::Ne,
                when_true: 1,
                when_false: 2,
                is_64: true,
            },
            WireOp::And {
                dst: 8,
                lhs: 2,
                rhs: 1,
                is_64: true,
            },
            WireOp::Ands {
                dst: 9,
                lhs: 8,
                rhs: 8,
                is_64: false,
            },
            WireOp::Or {
                dst: 10,
                lhs: 9,
                rhs: 6,
                is_64: true,
            },
            WireOp::Xor {
                dst: 11,
                lhs: 10,
                rhs: 3,
                is_64: true,
            },
            WireOp::MovImm { dst: 12, imm: 3 },
            WireOp::Lsl {
                dst: 13,
                lhs: 11,
                rhs: 12,
                is_64: true,
            },
            WireOp::Lsr {
                dst: 14,
                lhs: 13,
                rhs: 12,
                is_64: true,
            },
            WireOp::MovImm {
                dst: 15,
                imm: (-128i64) as u64,
            },
            WireOp::Asr {
                dst: 15,
                lhs: 15,
                rhs: 12,
                is_64: true,
            },
            WireOp::Mul {
                dst: 20,
                lhs: 14,
                rhs: 12,
                is_64: true,
            },
            WireOp::Sxt {
                dst: 21,
                src: 15,
                from: Width::W8,
                is_64: true,
            },
            WireOp::Zxt {
                dst: 22,
                src: 15,
                from: Width::W16,
                is_64: true,
            },
            WireOp::Bfm {
                dst: 23,
                src: 2,
                immr: 4,
                imms: 11,
                is_64: true,
            },
            // Write/read memory + pair + signed + abs
            WireOp::MovImm {
                dst: 24,
                imm: mem_base,
            },
            WireOp::Store {
                src: 1,
                addr: 24,
                offset: 0,
                width: Width::W64,
            },
            WireOp::Load {
                dst: 25,
                addr: 24,
                offset: 0,
                width: Width::W64,
            },
            WireOp::StorePair {
                src1: 1,
                src2: 2,
                addr: 24,
                offset: 16,
                width: Width::W64,
            },
            WireOp::LoadPair {
                dst1: 26,
                dst2: 27,
                addr: 24,
                offset: 16,
                width: Width::W64,
            },
            WireOp::LoadSigned {
                dst: 28,
                addr: 24,
                offset: 16,
                width: Width::W16,
                is_64: true,
            },
            WireOp::LoadAbs {
                dst: 29,
                addr: mem_base,
                width: Width::W32,
                signed: true,
                is_64: true,
            },
            // SetLazyFlags with aliasing & imm_b
            WireOp::SetLazyFlags {
                op_code: 5,
                is_imm_b: true,
                a: 1,
                b: ZERO_REG,
                res: 2,
                imm_b: 0xABCD,
            },
            WireOp::SetLazyFlags {
                op_code: 11,
                is_imm_b: false,
                a: 19,
                b: 17,
                res: 16,
                imm_b: 0,
            },
            // PK_EXT rare op
            WireOp::Clz {
                dst: tmp_reg(1),
                src: 1,
                is_64: true,
            },
            // Zero slot must ignore writes
            WireOp::MovImm {
                dst: ZERO_REG,
                imm: 0xFFFF_FFFF_FFFF_FFFF,
            },
        ];
        let int_blk = IrBlock {
            start_pc: 0x1000,
            end_pc: 0x1040,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Fallthrough(0x1040),
            fault_sites: None,
        };
        let cached_int = CachedBlock::new(int_blk.clone());
        assert!(!cached_int.touches_xmm);
        assert_eq!(cached_int.packed.len(), int_blk.ops.len());
        assert!(cached_int.packed.iter().any(|p| p.op() == PK_EXT));

        let mut cpu_ref = IrCpuState::new();
        let mut tlb_ref = TlbCache::new();
        for &op in &int_blk.ops {
            exec_op(&mut cpu_ref, &mem_ref, &mut tlb_ref, op).unwrap();
        }
        let mut cpu_pk = IrCpuState::new();
        let mut tlb_pk = TlbCache::new();
        let arena_pk = FlatArenaView::from_mem(&mem);
        exec_packed_block_mem(&mut cpu_pk, &mem, arena_pk, &mut tlb_pk, &cached_int).unwrap();

        assert_eq!(cpu_pk.zero_reg, 0);
        assert_eq!(cpu_pk.gpr, cpu_ref.gpr);
        assert_eq!(cpu_pk.tmp, cpu_ref.tmp);
        assert_eq!(cpu_pk.nzcv, cpu_ref.nzcv);

        // FP block must report touches_xmm == true and match exec_op bit-for-bit.
        let fp_ops = vec![
            WireOp::MovImm {
                dst: 0,
                imm: 3.5f64.to_bits(),
            },
            WireOp::MovImm {
                dst: 1,
                imm: (-2.25f64).to_bits(),
            },
            WireOp::FmovGprToFp {
                dst: fp_reg(0),
                src: 0,
                width: Width::W64,
            },
            WireOp::FmovGprToFp {
                dst: fp_reg(1),
                src: 1,
                width: Width::W64,
            },
            WireOp::Fadd {
                dst: fp_reg(2),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                is_64: true,
            },
            WireOp::Fsub {
                dst: fp_reg(3),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                is_64: true,
            },
            WireOp::Fmul {
                dst: fp_reg(4),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                is_64: true,
            },
            WireOp::Fdiv {
                dst: fp_reg(5),
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                is_64: true,
            },
            WireOp::Fabs {
                dst: fp_reg(6),
                src: fp_reg(1),
                is_64: true,
            },
            WireOp::Fneg {
                dst: fp_reg(7),
                src: fp_reg(0),
                is_64: true,
            },
            WireOp::Fsqrt {
                dst: fp_reg(8),
                src: fp_reg(6),
                is_64: true,
            },
            WireOp::Frint {
                dst: fp_reg(9),
                src: fp_reg(0),
                is_64: true,
                mode: 2,
            },
            WireOp::Fcmp {
                lhs: fp_reg(0),
                rhs: fp_reg(1),
                is_64: true,
            },
            WireOp::FmovFpToGpr {
                dst: 2,
                src: fp_reg(9),
                width: Width::W64,
            },
        ];
        let fp_blk = IrBlock {
            start_pc: 0x2000,
            end_pc: 0x2020,
            guest_insns: fp_ops.len() as u32,
            ops: fp_ops,
            term: BlockTerm::Fallthrough(0x2020),
            fault_sites: None,
        };
        let cached_fp = CachedBlock::new(fp_blk.clone());
        assert!(cached_fp.touches_xmm);
        assert!(cached_fp.packed.iter().all(|p| p.op() != PK_EXT));

        let mut cpu_fp_ref = IrCpuState::new();
        for &op in &fp_blk.ops {
            exec_op(&mut cpu_fp_ref, &mem_ref, &mut tlb_ref, op).unwrap();
        }
        let mut cpu_fp_pk = IrCpuState::new();
        exec_packed_block_mem(&mut cpu_fp_pk, &mem, arena_pk, &mut tlb_pk, &cached_fp).unwrap();
        assert_eq!(cpu_fp_pk.vec, cpu_fp_ref.vec);
        assert_eq!(cpu_fp_pk.gpr, cpu_fp_ref.gpr);
        assert_eq!(cpu_fp_pk.nzcv, cpu_fp_ref.nzcv);
    }

    #[test]
    fn exec_chain_on_bus_2way_links_and_epoch_retirement() {
        use crate::ir::ops::FaultSite;

        let cache = SharedBlockCache::new();
        let data_base = 0x5000_0000u64;
        let sentinel = 0xFFFF_0000u64;

        // Loop at 0x1000: r1 += r0; r0 -= 1; if r0 != 0 goto 0x1000 else 0x2000
        let loop_blk = cache.insert_cached(
            0x1000,
            IrBlock {
                start_pc: 0x1000,
                end_pc: 0x1010,
                guest_insns: 3,
                ops: vec![
                    WireOp::Add {
                        dst: 1,
                        lhs: 1,
                        rhs: 0,
                        is_64: true,
                    },
                    WireOp::SubImm {
                        dst: 0,
                        lhs: 0,
                        imm: 1,
                        is_64: true,
                    },
                ],
                term: BlockTerm::BranchZero {
                    reg: 0,
                    is_64: true,
                    nonzero: true,
                    target: 0x1000,
                    fallthrough: 0x2000,
                },
                fault_sites: None,
            },
        );
        // Exit block at 0x2000: store r1 -> [data_base]; jump sentinel
        let _exit_blk = cache.insert_cached(
            0x2000,
            IrBlock {
                start_pc: 0x2000,
                end_pc: 0x2008,
                guest_insns: 2,
                ops: vec![WireOp::Store {
                    src: 1,
                    addr: 2,
                    offset: 0,
                    width: Width::W64,
                }],
                term: BlockTerm::Jump(sentinel),
                fault_sites: None,
            },
        );

        let epoch = cache.epoch();
        let mut bus = VecBus::new(data_base, 0x100);
        let mut cpu = IrCpuState::new();
        cpu.gpr[0] = 100;
        cpu.gpr[2] = data_base;

        let stop = exec_chain_on_bus(&cache, epoch, &loop_blk, &mut cpu, &mut bus, 10_000, sentinel, |_| {
            false
        });
        assert_eq!(stop, ChainStop::StopPc(sentinel));
        assert_eq!(cpu.gpr[1], 5050);
        assert_eq!(bus.read_u64(data_base).unwrap(), 5050);
        assert_eq!(cpu.retired, 100 * 3 + 2);
        // Both arms of the conditional branch must be cached in the 2-way BlockLinks!
        assert_eq!(loop_blk.links.lookup(epoch, 0x1000), Some(Arc::as_ptr(&loop_blk)));
        assert!(loop_blk.links.lookup(epoch, 0x2000).is_some());
        // Stale epoch must miss.
        assert_eq!(loop_blk.links.lookup(epoch + 1, 0x1000), None);

        // Invalidate range must bump epoch FIRST and retain evicted block in `retired`.
        cache.invalidate_range(0x2000, 8);
        assert!(cache.epoch() > epoch);
        assert!(!cache.contains_key(0x2000));
        assert!(cache.contains_key(0x1000));
        assert_eq!(cache.retired.lock().unwrap().len(), 1);

        // Exact fault site reporting through PK_EXT & packed loads.
        let fault_blk = cache.insert_cached(
            0x3000,
            IrBlock {
                start_pc: 0x3000,
                end_pc: 0x300C,
                guest_insns: 2,
                ops: vec![
                    WireOp::Nop,
                    WireOp::Load {
                        dst: 3,
                        addr: ZERO_REG,
                        offset: 0x1234,
                        width: Width::W64,
                    },
                ],
                term: BlockTerm::Jump(sentinel),
                fault_sites: Some(Box::new([FaultSite {
                    op_idx: 1,
                    guest_pc: 0x3005,
                    insns_before: 1,
                }])),
            },
        );
        let mut fcpu = IrCpuState::new();
        let fstop = exec_chain_on_bus(
            &cache,
            cache.epoch(),
            &fault_blk,
            &mut fcpu,
            &mut bus,
            100,
            sentinel,
            |_| false,
        );
        match fstop {
            ChainStop::Fault(f) => {
                assert_eq!(f.pc, 0x3005);
                assert_eq!(f.insns_before, 1);
                assert_eq!(fcpu.retired, 1);
            }
            other => panic!("expected fault, got {other:?}"),
        }
    }

    #[test]
    fn nojit_flat_arena_all_widths_fusion_and_fast_stubs() {
        use crate::ir::memory::Perm;
        use crate::ir::ops::tmp_reg;

        // 1. Exhaustive verification of branchless COND_LUT across all 16 NZCV x 16 Conds.
        for f in 0u32..16 {
            let nzcv = f << 28;
            let n = (f & 8) != 0;
            let z = (f & 4) != 0;
            let c = (f & 2) != 0;
            let v = (f & 1) != 0;
            let expected = [
                z,
                !z,
                c,
                !c,
                n,
                !n,
                v,
                !v,
                c && !z,
                !c || z,
                n == v,
                n != v,
                !z && (n == v),
                z || (n != v),
                true,
                true,
            ];
            for (ci, &exp) in expected.iter().enumerate() {
                assert_eq!(
                    eval_cond(nzcv, Cond::from_u8(ci as u8)),
                    exp,
                    "cond={ci} f={f:#x}"
                );
            }
        }

        // 2. Flat-arena all widths (W8/W16/W32/W64 + S8/S16/S32 + LDP/STP) + cross-page fallback.
        let base = 0x0040_0000u64;
        let mem = GuestMemory::new();
        mem.map_region(base, 0x2000, Perm::RW).unwrap();
        let mem_ref = GuestMemory::new();
        mem_ref.map_region(base, 0x2000, Perm::RW).unwrap();

        let ops = vec![
            WireOp::MovImm { dst: 0, imm: base },
            WireOp::MovImm {
                dst: 1,
                imm: 0xDEAD_BEEF_CAFE_BABEu64,
            },
            WireOp::MovImm {
                dst: 2,
                imm: 0x8000_FFFF_8000_FF80u64,
            },
            // Stores of W8/W16/W32/W64 + StorePair W64/W32
            WireOp::Store {
                src: 2,
                addr: 0,
                offset: 0,
                width: Width::W8,
            },
            WireOp::Store {
                src: 2,
                addr: 0,
                offset: 2,
                width: Width::W16,
            },
            WireOp::Store {
                src: 2,
                addr: 0,
                offset: 4,
                width: Width::W32,
            },
            WireOp::Store {
                src: 1,
                addr: 0,
                offset: 8,
                width: Width::W64,
            },
            WireOp::StorePair {
                src1: 1,
                src2: 2,
                addr: 0,
                offset: 16,
                width: Width::W64,
            },
            WireOp::StorePair {
                src1: 1,
                src2: 2,
                addr: 0,
                offset: 32,
                width: Width::W32,
            },
            // Cross-page Store/Load (straddling 4096 boundary)
            WireOp::Store {
                src: 1,
                addr: 0,
                offset: 4092,
                width: Width::W64,
            },
            WireOp::StorePair {
                src1: 1,
                src2: 2,
                addr: 0,
                offset: 4088,
                width: Width::W64,
            },
            // Loads: W8/W16/W32/W64 + S8/S16/S32 (32 & 64) + LoadPair W64/W32 + cross-page
            WireOp::Load {
                dst: 3,
                addr: 0,
                offset: 0,
                width: Width::W8,
            },
            WireOp::Load {
                dst: 4,
                addr: 0,
                offset: 2,
                width: Width::W16,
            },
            WireOp::Load {
                dst: 5,
                addr: 0,
                offset: 4,
                width: Width::W32,
            },
            WireOp::Load {
                dst: 6,
                addr: 0,
                offset: 8,
                width: Width::W64,
            },
            WireOp::LoadSigned {
                dst: 7,
                addr: 0,
                offset: 0,
                width: Width::W8,
                is_64: true,
            },
            WireOp::LoadSigned {
                dst: 8,
                addr: 0,
                offset: 0,
                width: Width::W8,
                is_64: false,
            },
            WireOp::LoadSigned {
                dst: 9,
                addr: 0,
                offset: 2,
                width: Width::W16,
                is_64: true,
            },
            WireOp::LoadSigned {
                dst: 10,
                addr: 0,
                offset: 4,
                width: Width::W32,
                is_64: true,
            },
            WireOp::LoadPair {
                dst1: 11,
                dst2: 12,
                addr: 0,
                offset: 16,
                width: Width::W64,
            },
            WireOp::LoadPair {
                dst1: 13,
                dst2: 14,
                addr: 0,
                offset: 32,
                width: Width::W32,
            },
            WireOp::Load {
                dst: 15,
                addr: 0,
                offset: 4092,
                width: Width::W64,
            },
            WireOp::LoadPair {
                dst1: 16,
                dst2: 17,
                addr: 0,
                offset: 4088,
                width: Width::W64,
            },
            // Load into ZERO_REG must discard value cleanly
            WireOp::Load {
                dst: ZERO_REG,
                addr: 0,
                offset: 8,
                width: Width::W64,
            },
            // Fused MovImm(tmp) + Subs/Adds/And/Ands/Or/Xor/Lsl/Lsr/Asr pairs
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 1,
            },
            WireOp::Subs {
                dst: 18,
                lhs: 6,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0xFF00,
            },
            WireOp::And {
                dst: 19,
                lhs: 6,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0x0055,
            },
            WireOp::Or {
                dst: 20,
                lhs: 19,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0xFFFF,
            },
            WireOp::Xor {
                dst: 21,
                lhs: 20,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 4,
            },
            WireOp::Lsl {
                dst: 22,
                lhs: 21,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 2,
            },
            WireOp::Lsr {
                dst: 23,
                lhs: 22,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 3,
            },
            WireOp::Asr {
                dst: 24,
                lhs: 7,
                rhs: tmp_reg(0),
                is_64: true,
            },
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0xF0,
            },
            WireOp::Ands {
                dst: ZERO_REG,
                lhs: 23,
                rhs: tmp_reg(0),
                is_64: true,
            },
        ];

        let blk = IrBlock {
            start_pc: 0x1000,
            end_pc: 0x1080,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Fallthrough(0x1080),
            fault_sites: None,
        };
        let cached = CachedBlock::new(blk.clone());
        // Verify MovImm(tmp)+Op fusion compacted the 8 immediate pairs.
        assert_eq!(cached.packed.len(), blk.ops.len() - 8);
        assert!(cached
            .packed
            .iter()
            .any(|p| p.op() == PK_SUBS_IMM || p.op() == PK_SUBS_IMM64));
        assert!(cached.packed.iter().any(|p| p.op() == PK_AND_IMM));
        assert!(cached.packed.iter().any(|p| p.op() == PK_ANDS_IMM));
        assert!(cached.packed.iter().any(|p| p.op() == PK_LSL_IMM));

        let mut cpu_ref = IrCpuState::new();
        let mut tlb_ref = TlbCache::new();
        for &op in &blk.ops {
            exec_op(&mut cpu_ref, &mem_ref, &mut tlb_ref, op).unwrap();
        }
        let mut cpu_pk = IrCpuState::new();
        let mut tlb_pk = TlbCache::new();
        let arena = FlatArenaView::from_mem(&mem);
        exec_packed_block_mem(&mut cpu_pk, &mem, arena, &mut tlb_pk, &cached).unwrap();

        assert_eq!(cpu_pk.zero_reg, 0);
        assert_eq!(cpu_pk.gpr, cpu_ref.gpr);
        assert_eq!(cpu_pk.nzcv, cpu_ref.nzcv);

        // 3. RO write fault must fall back cleanly to GuestMemory and report Err.
        let ro_page = base + 0x4000;
        mem.map_region(ro_page, 0x1000, Perm::READ).unwrap();
        let fault_blk = CachedBlock::new(IrBlock {
            start_pc: 0x2000,
            end_pc: 0x2004,
            guest_insns: 1,
            ops: vec![WireOp::Store {
                src: 1,
                addr: 0,
                offset: 0,
                width: Width::W64,
            }],
            term: BlockTerm::Fallthrough(0x2004),
            fault_sites: None,
        });
        let mut fault_cpu = IrCpuState::new();
        fault_cpu.gpr[0] = ro_page;
        let err = exec_packed_block_mem(&mut fault_cpu, &mem, arena, &mut tlb_pk, &fault_blk);
        assert!(err.is_err(), "writing to RO flat-arena page must fault");

        // 4. Tight run_nojit_with_fast_stubs: fast_stub + LoadBranchZero + CallDirect/Return + Safepoint.
        struct MapLifter(HashMap<u64, IrBlock>);
        impl BlockLifter for MapLifter {
            fn lift_block(&mut self, _mem: &GuestMemory, pc: u64) -> Result<IrBlock, String> {
                self.0
                    .get(&pc)
                    .cloned()
                    .ok_or_else(|| format!("missing block {pc:#x}"))
            }
        }

        const STUB_LO: u64 = 0x5000_0000;
        const STUB_FAST: u64 = STUB_LO + 0x10;
        const STUB_SLOW: u64 = STUB_LO + 0x20;
        const STUB_HI: u64 = STUB_LO + 0x100;
        const SENTINEL: u64 = 0xDEAD_0000;

        mem.write_u64(base + 0x100, 42).unwrap();
        let mut blocks = HashMap::new();
        // 0x1000: LoadBranchZero [x0 + 0x100] -> non-zero calls STUB_FAST, else sentinel
        blocks.insert(
            0x1000,
            IrBlock {
                start_pc: 0x1000,
                end_pc: 0x1008,
                guest_insns: 2,
                ops: vec![],
                term: BlockTerm::LoadBranchZero {
                    reg: 1,
                    addr: 0,
                    offset: 0x100,
                    width: Width::W64,
                    is_64: true,
                    nonzero: true,
                    target: 0x1008,
                    fallthrough: SENTINEL,
                },
                fault_sites: None,
            },
        );
        // 0x1008: CallDirect STUB_FAST, ret_pc = 0x1010
        blocks.insert(
            0x1008,
            IrBlock {
                start_pc: 0x1008,
                end_pc: 0x1010,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::CallDirect {
                    target: STUB_FAST,
                    ret_pc: 0x1010,
                    link_reg: 30,
                },
                fault_sites: None,
            },
        );
        // 0x1010: CallDirect 0x1020 (callee returning via Return(30)), ret_pc = 0x1018
        blocks.insert(
            0x1010,
            IrBlock {
                start_pc: 0x1010,
                end_pc: 0x1018,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::CallDirect {
                    target: 0x1020,
                    ret_pc: 0x1018,
                    link_reg: 30,
                },
                fault_sites: None,
            },
        );
        blocks.insert(
            0x1020,
            IrBlock {
                start_pc: 0x1020,
                end_pc: 0x1028,
                guest_insns: 1,
                ops: vec![WireOp::AddImm {
                    dst: 0,
                    lhs: 0,
                    imm: 7,
                    is_64: true,
                }],
                term: BlockTerm::Return(30),
                fault_sites: None,
            },
        );
        blocks.insert(
            0x1018,
            IrBlock {
                start_pc: 0x1018,
                end_pc: 0x101C,
                guest_insns: 1,
                ops: vec![],
                term: BlockTerm::Jump(STUB_SLOW),
                fault_sites: None,
            },
        );

        let mut lifter = MapLifter(blocks);
        let mut interp = IrInterpreter::new();
        let sp = Arc::new(VcpuSafepoint::new(1));
        interp.set_safepoint(Some(Arc::clone(&sp)));
        let mut cpu = IrCpuState::new();
        cpu.pc = 0x1000;
        cpu.gpr[0] = base;

        let mut fast_stub_hits = 0u32;
        let out = interp
            .run_with_fast_stubs(
                &mut lifter,
                &mut cpu,
                &mem,
                SENTINEL,
                (STUB_LO, STUB_HI),
                1000,
                |addr, gpr| {
                    if addr == STUB_FAST {
                        fast_stub_hits += 1;
                        gpr[0] = gpr[1] + 100;
                        true
                    } else {
                        false
                    }
                },
            )
            .unwrap();
        assert_eq!(out, IrOutcome::HostStub(STUB_SLOW));
        assert_eq!(fast_stub_hits, 1);
        assert_eq!(cpu.gpr[0], 149); // 42 + 100 + 7
    }

    #[test]
    fn nojit_chain_exclusive_soundness_and_stack_fusions() {
        use crate::ir::memory::Perm;
        use crate::ir::ops::{tmp_reg, FaultSite, PK_LOAD32, PK_STORE32};

        // 1. Verify PK_LOAD32 / PK_STORE32 + stack/pair fusions against reference `exec_op`.
        let base = 0x0040_0000u64;
        let mem = GuestMemory::new();
        mem.map_region(base, 0x2000, Perm::RW).unwrap();
        let mem_ref = GuestMemory::new();
        mem_ref.map_region(base, 0x2000, Perm::RW).unwrap();

        let sp_init = base + 0x1000;
        let ops = vec![
            WireOp::MovImm { dst: 31, imm: sp_init },
            WireOp::MovImm { dst: 1, imm: 0x1111_2222_3333_4444 },
            WireOp::MovImm { dst: 2, imm: 0x5555_6666_7777_8888 },
            // ARM64 pre-index STP (3 ops -> 2 ops)
            WireOp::AddImm { dst: tmp_reg(0), lhs: 31, imm: (-16i64) as u64, is_64: true },
            WireOp::StorePair { src1: 1, src2: 2, addr: tmp_reg(0), offset: 0, width: Width::W64 },
            WireOp::MovReg { dst: 31, src: tmp_reg(0), is_64: true },
            // x64 PUSH (3 ops -> 2 ops)
            WireOp::SubImm { dst: tmp_reg(0), lhs: 31, imm: 8, is_64: true },
            WireOp::Store { src: 1, addr: tmp_reg(0), offset: 0, width: Width::W64 },
            WireOp::MovReg { dst: 31, src: tmp_reg(0), is_64: true },
            // x64 POP (4 ops -> 2 ops)
            WireOp::Load { dst: tmp_reg(0), addr: 31, offset: 0, width: Width::W64 },
            WireOp::AddImm { dst: tmp_reg(1), lhs: 31, imm: 8, is_64: true },
            WireOp::MovReg { dst: 31, src: tmp_reg(1), is_64: true },
            WireOp::MovReg { dst: 3, src: tmp_reg(0), is_64: true },
            // ARM64 post-index LDP (3 ops -> 2 ops)
            WireOp::MovReg { dst: tmp_reg(0), src: 31, is_64: true },
            WireOp::LoadPair { dst1: 4, dst2: 5, addr: tmp_reg(0), offset: 0, width: Width::W64 },
            WireOp::AddImm { dst: 31, lhs: tmp_reg(0), imm: 16, is_64: true },
            // Dead-temp AddImm + MovReg (2 ops -> 1 op)
            WireOp::AddImm { dst: tmp_reg(0), lhs: 4, imm: 99, is_64: true },
            WireOp::MovReg { dst: 6, src: tmp_reg(0), is_64: true },
            // 32-bit fast load/store (PK_STORE32 / PK_LOAD32)
            WireOp::Store { src: 6, addr: 31, offset: -32, width: Width::W32 },
            WireOp::Load { dst: 7, addr: 31, offset: -32, width: Width::W32 },
        ];
        let blk = IrBlock {
            start_pc: 0x1000,
            end_pc: 0x1050,
            guest_insns: ops.len() as u32,
            ops,
            term: BlockTerm::Fallthrough(0x1050),
            fault_sites: None,
        };
        let cached = CachedBlock::new(blk.clone());
        // 3->2 (STP), 3->2 (PUSH), 4->2 (POP), 3->2 (LDP), 2->1 (AddImm+MovReg) = 6 ops saved!
        assert_eq!(cached.packed.len(), blk.ops.len() - 6);
        assert!(cached.packed.iter().any(|p| p.op() == PK_STORE32));
        assert!(cached.packed.iter().any(|p| p.op() == PK_LOAD32));

        let mut cpu_ref = IrCpuState::new();
        let mut tlb_ref = TlbCache::new();
        for &op in &blk.ops {
            exec_op(&mut cpu_ref, &mem_ref, &mut tlb_ref, op).unwrap();
        }
        let mut cpu_pk = IrCpuState::new();
        let mut tlb_pk = TlbCache::new();
        exec_packed_block_mem(&mut cpu_pk, &mem, FlatArenaView::from_mem(&mem), &mut tlb_pk, &cached)
            .unwrap();
        assert_eq!(cpu_pk.gpr, cpu_ref.gpr);
        assert_eq!(cpu_pk.gpr[31], sp_init);
        assert_eq!(cpu_pk.gpr[3], 0x1111_2222_3333_4444);
        assert_eq!(cpu_pk.gpr[4], 0x1111_2222_3333_4444);
        assert_eq!(cpu_pk.gpr[5], 0x5555_6666_7777_8888);
        assert_eq!(cpu_pk.gpr[7], (cpu_pk.gpr[6] as u32) as u64);

        // 2. Same-block AND cross-block LDXR/Store/STXR soundness with zero-has_exclusive hot stores!
        struct MapLifter(HashMap<u64, IrBlock>);
        impl BlockLifter for MapLifter {
            fn lift_block(&mut self, _mem: &GuestMemory, pc: u64) -> Result<IrBlock, String> {
                self.0
                    .get(&pc)
                    .cloned()
                    .ok_or_else(|| format!("missing block {pc:#x}"))
            }
        }

        const SENTINEL: u64 = 0xDEAD_0000;
        let addr_a = base + 0x100;
        let addr_b = base + 0x108;
        mem.write_u64(addr_a, 10).unwrap();
        mem.write_u64(addr_b, 20).unwrap();

        let mut blocks = HashMap::new();
        // Block 0x1000: same-block LDXR(addr_a) -> Store(addr_b, 99) -> STXR(addr_a, 11) (MUST SUCCEED: x3 == 0)
        blocks.insert(
            0x1000,
            IrBlock {
                start_pc: 0x1000,
                end_pc: 0x1010,
                guest_insns: 3,
                ops: vec![
                    WireOp::LoadExclusive { dst: 2, addr: 0, width: Width::W64 },
                    WireOp::Store { src: 10, addr: 1, offset: 0, width: Width::W64 },
                    WireOp::StoreExclusive { status: 3, src: 11, addr: 0, width: Width::W64 },
                ],
                term: BlockTerm::Jump(0x1010),
                fault_sites: None,
            },
        );
        // Block 0x1010: same-block LDXR(addr_a) -> Store(addr_a, 77) -> STXR(addr_a, 12) (MUST FAIL: x4 == 1)
        blocks.insert(
            0x1010,
            IrBlock {
                start_pc: 0x1010,
                end_pc: 0x1020,
                guest_insns: 3,
                ops: vec![
                    WireOp::LoadExclusive { dst: 2, addr: 0, width: Width::W64 },
                    WireOp::Store { src: 12, addr: 0, offset: 0, width: Width::W64 },
                    WireOp::StoreExclusive { status: 4, src: 13, addr: 0, width: Width::W64 },
                ],
                term: BlockTerm::Jump(0x1020),
                fault_sites: None,
            },
        );
        // Block 0x1020 -> 0x1030 -> 0x1040: cross-block LDXR -> Store(addr_a) -> STXR (MUST FAIL: x5 == 1)
        blocks.insert(
            0x1020,
            IrBlock {
                start_pc: 0x1020,
                end_pc: 0x1024,
                guest_insns: 1,
                ops: vec![WireOp::LoadExclusive { dst: 2, addr: 0, width: Width::W64 }],
                term: BlockTerm::Jump(0x1030),
                fault_sites: None,
            },
        );
        blocks.insert(
            0x1030,
            IrBlock {
                start_pc: 0x1030,
                end_pc: 0x1034,
                guest_insns: 1,
                ops: vec![WireOp::Store { src: 14, addr: 0, offset: 0, width: Width::W64 }],
                term: BlockTerm::Jump(0x1040),
                fault_sites: None,
            },
        );
        blocks.insert(
            0x1040,
            IrBlock {
                start_pc: 0x1040,
                end_pc: 0x1048,
                guest_insns: 2,
                ops: vec![
                    WireOp::StoreExclusive { status: 5, src: 15, addr: 0, width: Width::W64 },
                    // Normal store after reservation clears must re-enter fast path cleanly.
                    WireOp::Store { src: 15, addr: 1, offset: 0, width: Width::W32 },
                ],
                term: BlockTerm::Jump(SENTINEL),
                fault_sites: None,
            },
        );

        let mut lifter = MapLifter(blocks.clone());
        let mut interp = IrInterpreter::new();
        let mut cpu = IrCpuState::new();
        cpu.pc = 0x1000;
        cpu.gpr[0] = addr_a;
        cpu.gpr[1] = addr_b;
        cpu.gpr[10] = 99;
        cpu.gpr[11] = 11;
        cpu.gpr[12] = 77;
        cpu.gpr[13] = 12;
        cpu.gpr[14] = 88;
        cpu.gpr[15] = 0xABCD;

        let out = interp.run(&mut lifter, &mut cpu, &mem, SENTINEL, (0, 0), 1000).unwrap();
        assert_eq!(out, IrOutcome::Returned(addr_a));
        assert_eq!(cpu.gpr[3], 0, "unrelated store must not clear LDXR reservation");
        assert_eq!(cpu.gpr[4], 1, "same-block store to reserved addr must clear LDXR");
        assert_eq!(cpu.gpr[5], 1, "cross-block store to reserved addr must clear LDXR");
        assert_eq!(mem.read_u64(addr_a).unwrap(), 88);
        assert_eq!(mem.read_u32(addr_b).unwrap(), 0xABCD);
        assert_eq!(cpu.retired, 3 + 3 + 1 + 1 + 2);
        assert!(cpu.exclusive_addr.is_none());

        // 3. Same cross-block LDXR/Store/STXR soundness on `exec_chain_on_bus` + exact PUSH fault site!
        let cache = SharedBlockCache::new();
        for (&pc, b) in &blocks {
            cache.insert_cached(pc, b.clone());
        }
        let mut bus = VecBus::new(base, 0x2000);
        bus.write_u64(addr_a, 10).unwrap();
        bus.write_u64(addr_b, 20).unwrap();
        let mut bcpu = IrCpuState::new();
        bcpu.gpr[0] = addr_a;
        bcpu.gpr[1] = addr_b;
        bcpu.gpr[10] = 99;
        bcpu.gpr[11] = 11;
        bcpu.gpr[12] = 77;
        bcpu.gpr[13] = 12;
        bcpu.gpr[14] = 88;
        bcpu.gpr[15] = 0xABCD;
        let start = cache.get_cached(0x1000).unwrap();
        let stop = exec_chain_on_bus(
            &cache,
            cache.epoch(),
            &start,
            &mut bcpu,
            &mut bus,
            1000,
            SENTINEL,
            |_| false,
        );
        assert_eq!(stop, ChainStop::StopPc(SENTINEL));
        assert_eq!(bcpu.gpr[3], 0);
        assert_eq!(bcpu.gpr[4], 1);
        assert_eq!(bcpu.gpr[5], 1);
        assert_eq!(bus.read_u64(addr_a).unwrap(), 88);
        assert_eq!(bus.read_u32(addr_b).unwrap(), 0xABCD);
        assert_eq!(bcpu.retired, 10);

        // Faulting fused x64 PUSH must leave RSP untouched and report exact FaultSite.
        let push_fault_blk = cache.insert_cached(
            0x4000,
            IrBlock {
                start_pc: 0x4000,
                end_pc: 0x4004,
                guest_insns: 1,
                ops: vec![
                    WireOp::SubImm { dst: tmp_reg(0), lhs: 4, imm: 8, is_64: true },
                    WireOp::Store { src: 1, addr: tmp_reg(0), offset: 0, width: Width::W64 },
                    WireOp::MovReg { dst: 4, src: tmp_reg(0), is_64: true },
                ],
                term: BlockTerm::Jump(SENTINEL),
                fault_sites: Some(Box::new([FaultSite {
                    op_idx: 1,
                    guest_pc: 0x4000,
                    insns_before: 0,
                }])),
            },
        );
        assert_eq!(push_fault_blk.packed.len(), 2);
        let mut pcpu = IrCpuState::new();
        pcpu.gpr[4] = 0x100; // unmapped stack pointer
        let pstop = exec_chain_on_bus(
            &cache,
            cache.epoch(),
            &push_fault_blk,
            &mut pcpu,
            &mut bus,
            100,
            SENTINEL,
            |_| false,
        );
        match pstop {
            ChainStop::Fault(f) => {
                assert_eq!(f.pc, 0x4000);
                assert_eq!(f.insns_before, 0);
                assert_eq!(pcpu.gpr[4], 0x100, "RSP must stay unchanged when fused PUSH faults");
            }
            other => panic!("expected fault, got {other:?}"),
        }
    }

    #[test]
    fn flat_arena_view_nonzero_guest_base() {
        let mut backing = vec![0u8; 0x2000];
        let perms = [AtomicU8::new(3), AtomicU8::new(1)]; // page 0 RW, page 1 RO
        let high_base = 0x0000_7FF6_0000_0000u64;
        let view = FlatArenaView::from_raw_ptrs_with_base(
            backing.as_mut_ptr(),
            perms.as_ptr().cast::<u8>(),
            backing.len() as u64,
            high_base,
        );
        assert_eq!(view.guest_base, high_base);
        assert!(view.write_u64(high_base + 0x10, 0x1122_3344_5566_7788));
        assert_eq!(view.read_u64(high_base + 0x10), Some(0x1122_3344_5566_7788));
        assert!(view.write_u32(high_base + 0x20, 0xCAFE_BABE));
        assert_eq!(view.read_u32(high_base + 0x20), Some(0xCAFE_BABE));
        assert!(view.write_pair_u64(high_base + 0x40, 0xAAAA, 0xBBBB));
        assert_eq!(view.read_pair_u64(high_base + 0x40), Some((0xAAAA, 0xBBBB)));
        // Below base and above end must miss cleanly.
        assert_eq!(view.read_u64(high_base - 8), None);
        assert_eq!(view.read_u64(high_base + 0x2000), None);
        // RO page 1 must reject writes and allow reads.
        assert!(!view.write_u32(high_base + 0x1000, 1));
        assert_eq!(view.read_u32(high_base + 0x1000), Some(0));
        // Misaligned or overflowing base must disable view cleanly.
        let bad_align = FlatArenaView::from_raw_ptrs_with_base(
            backing.as_mut_ptr(),
            perms.as_ptr().cast::<u8>(),
            backing.len() as u64,
            high_base + 4,
        );
        assert_eq!(bad_align.arena_size, 0);
        let bad_ovf = FlatArenaView::from_raw_ptrs_with_base(
            backing.as_mut_ptr(),
            perms.as_ptr().cast::<u8>(),
            0x2000,
            u64::MAX - 0x0FFF,
        );
        assert_eq!(bad_ovf.arena_size, 0);
    }
}
