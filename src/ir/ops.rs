/// Virtual register identifier for `WireIR`:
/// - `0..=30`: General-purpose registers `x0..=x30` (64-bit; `x30` is typically link register)
/// - `31`: Stack pointer `SP` (`SP_REG`)
/// - `32..=63`: 128-bit vector/floating-point registers `v0..=v31` (`FP_BASE + n`)
/// - `64..=79`: Scratch temporaries `t0..=t15` (`TMP_BASE + n`, 64-bit)
/// - `255`: `ZERO_REG` (reads 0, discards all writes)
pub type RegId = u8;

pub const SP_REG: RegId = 31;
pub const FP_BASE: RegId = 32;
pub const TMP_BASE: RegId = 64;
pub const ZERO_REG: RegId = 255;

/// Flat register-file slot index for `ZERO_REG` inside `IrCpuState::flat_regs` (`0..32` GPR, `32..48` TMP, `48` ZERO).
pub const ZERO_SLOT: u8 = 48;
pub const FLAT_REG_COUNT: usize = 49;

/// Map a GPR / TMP / ZERO `RegId` to its flat slot in `0..=48`.
/// Returns `None` for FP registers (`32..64`) or invalid register IDs.
#[inline(always)]
pub const fn flat_gpr_slot(reg: RegId) -> Option<u8> {
    if reg < 32 {
        Some(reg)
    } else if reg >= TMP_BASE && reg < TMP_BASE + 16 {
        Some(32 + (reg - TMP_BASE))
    } else if reg == ZERO_REG {
        Some(ZERO_SLOT)
    } else {
        None
    }
}

/// Convert a flat slot (`0..=48`) back to its `RegId`.
#[inline(always)]
pub const fn reg_from_flat_slot(slot: u8) -> RegId {
    if slot < 32 {
        slot
    } else if slot < 48 {
        TMP_BASE + (slot - 32)
    } else {
        ZERO_REG
    }
}

#[inline(always)]
pub const fn is_fp_reg_id(reg: RegId) -> bool {
    reg >= FP_BASE && reg < FP_BASE + 32
}

#[inline]
pub const fn fp_reg(n: u8) -> RegId {
    debug_assert!(n < 32);
    FP_BASE + n
}

#[inline]
pub const fn tmp_reg(n: u8) -> RegId {
    debug_assert!(n < 16);
    TMP_BASE + n
}

/// Standard ARM64 condition codes (discriminants match AArch64 encoding `0..=15`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
    Nv = 15,
}

impl Cond {
    #[inline]
    pub const fn from_u8(v: u8) -> Self {
        match v & 0xF {
            0 => Cond::Eq,
            1 => Cond::Ne,
            2 => Cond::Cs,
            3 => Cond::Cc,
            4 => Cond::Mi,
            5 => Cond::Pl,
            6 => Cond::Vs,
            7 => Cond::Vc,
            8 => Cond::Hi,
            9 => Cond::Ls,
            10 => Cond::Ge,
            11 => Cond::Lt,
            12 => Cond::Gt,
            13 => Cond::Le,
            14 => Cond::Al,
            _ => Cond::Nv,
        }
    }
}

/// Operand / element / memory transfer width.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Width {
    W8,
    W16,
    W32,
    W64,
    W128,
}

impl Width {
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Width::W8 => 1,
            Width::W16 => 2,
            Width::W32 => 4,
            Width::W64 => 8,
            Width::W128 => 16,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            Width::W8 => 8,
            Width::W16 => 16,
            Width::W32 => 32,
            Width::W64 => 64,
            Width::W128 => 128,
        }
    }
}

/// Supported guest system registers.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SysReg {
    TpidrEl0,
    TpidrroEl0,
    CntvctEl0,
    CntfrqEl0,
    Fpcr,
    Fpsr,
}

/// Vector / NEON operation kinds.
///
/// Field usage in `WireOp::VecOp { kind, dst, lhs, rhs, elem, is_128, imm, index }`:
/// - `Add`/`Sub`/`Mul`/`Cmeq`/`Fadd`/`Fsub`/`Fmul`/`Fdiv`: lane-wise `dst = op(lhs, rhs)` at `elem` width.
/// - `And`/`Or`/`Xor`/`Bic`: bitwise across 64-bit (`!is_128`) or 128-bit (`is_128`).
/// - `Bit`: `dst = (dst & !rhs) | (lhs & rhs)` (ARM64 `BIT Vd, Vn, Vm`).
/// - `Bsl`: `dst = (lhs & dst) | (rhs & !dst)` (ARM64 `BSL Vd, Vn, Vm`).
/// - `Not`: `dst = !lhs`.
/// - `Dup`: replicate scalar `lhs` (low `elem` bits if GPR/TMP/ZERO; lane `index` if FP/Vec) into all lanes of `dst`.
/// - `MovI`: replicate `imm` (truncated to `elem` width) into all lanes of `dst`.
/// - `Zip1`/`Zip2`/`Uzp1`/`Uzp2`: interleave/de-interleave `lhs` and `rhs` at `elem` granularity.
/// - `Ext`: extract bytes starting at byte `index` from `[rhs : lhs]` (ARM64 `EXT Vd, Vn, Vm, #imm4`).
/// - `Shl`/`ShrU`/`ShrS`: shift lanes of `lhs` by `imm` if `rhs == ZERO_REG`, else by corresponding lane of `rhs`.
/// - `Ins`: insert element from `lhs` (low `elem` bits if GPR/TMP/ZERO; lane `imm as u8` if FP/Vec) into lane `index` of `dst`.
/// - `Umov`: zero-extend lane `index` (width `elem`) of vector `lhs` into GPR/TMP `dst`.
/// - `Smov`: sign-extend lane `index` (width `elem`) of vector `lhs` into GPR/TMP `dst` (`is_128` = 64-bit dst, else 32-bit).
/// - `Cnt`: per-byte popcount of `lhs`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VecOpKind {
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Bit,
    Bsl,
    Bic,
    Not,
    Dup,
    MovI,
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
    Ext,
    Shl,
    ShrU,
    ShrS,
    Cmeq,
    Fadd,
    Fsub,
    Fmul,
    Fdiv,
    FmulElem,
    FmlaElem,
    FmlsElem,
    MulElem,
    MlaElem,
    MlsElem,
    Fcvtl,
    Fcvtn,
    Fcvtzs,
    Fcvtzu,
    Scvtf,
    Ucvtf,
    Fabs,
    Fneg,
    Abs,
    Neg,
    Ins,
    Umov,
    Smov,
    Cnt,
    Rev64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AtomicRmwKind {
    Add,
    And,
    Or,
    Xor,
    Swp,
}

/// Unified middle-tier IR operations executed by `IrInterpreter`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WireOp {
    // Integer / Move
    MovImm {
        dst: RegId,
        imm: u64,
    },
    MovReg {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    Add {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    AddImm {
        dst: RegId,
        lhs: RegId,
        imm: u64,
        is_64: bool,
    },
    Sub {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    SubImm {
        dst: RegId,
        lhs: RegId,
        imm: u64,
        is_64: bool,
    },
    Mul {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Madd {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
        is_64: bool,
    },
    Msub {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
        is_64: bool,
    },
    Smaddl {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
    },
    Smsubl {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
    },
    Umaddl {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
    },
    Umsubl {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
    },
    Smulh {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    },
    Umulh {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
    },
    Sdiv {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Udiv {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    And {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Or {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Xor {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Bic {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Orn {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Eon {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },

    // Flag-setting & carry arithmetic (NZCV: N=31, Z=30, C=29, V=28)
    Adds {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Subs {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Adc {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Adcs {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Sbc {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Sbcs {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Ands {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },

    // Shift / Rotate / Bitfield
    Lsl {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Lsr {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Asr {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Ror {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Clz {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    Rbit {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    /// Byte-reverse within `kind` chunks: `W16` = REV16, `W32` = REV32, `W64` = full REV.
    Rev {
        dst: RegId,
        src: RegId,
        kind: Width,
        is_64: bool,
    },
    Sxt {
        dst: RegId,
        src: RegId,
        from: Width,
        is_64: bool,
    },
    Zxt {
        dst: RegId,
        src: RegId,
        from: Width,
        is_64: bool,
    },
    Extr {
        dst: RegId,
        hi: RegId,
        lo: RegId,
        lsb: u8,
        is_64: bool,
    },
    /// ARM64 `BFM` (preserves unselected bits of `dst`).
    Bfm {
        dst: RegId,
        src: RegId,
        immr: u8,
        imms: u8,
        is_64: bool,
    },

    // Conditional
    Cset {
        dst: RegId,
        cond: Cond,
        is_64: bool,
    },
    Csel {
        dst: RegId,
        cond: Cond,
        when_true: RegId,
        when_false: RegId,
        is_64: bool,
    },
    /// If `cond` holds, sets NZCV from `SUBS(lhs, rhs)`; otherwise sets NZCV = `nzcv_imm << 28`.
    Ccmp {
        cond: Cond,
        lhs: RegId,
        rhs: RegId,
        nzcv_imm: u8,
        is_64: bool,
    },

    // Memory (supports both GPR/TMP and FP/Vec registers)
    Load {
        dst: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
    },
    LoadPair {
        dst1: RegId,
        dst2: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
    },
    LoadAbs {
        dst: RegId,
        addr: u64,
        width: Width,
        signed: bool,
        is_64: bool,
    },
    LoadSigned {
        dst: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
        is_64: bool,
    },
    Store {
        src: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
    },
    StorePair {
        src1: RegId,
        src2: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
    },
    LoadExclusive {
        dst: RegId,
        addr: RegId,
        width: Width,
    },
    StoreExclusive {
        status: RegId,
        src: RegId,
        addr: RegId,
        width: Width,
    },
    AtomicCas {
        dst: RegId,
        expected: RegId,
        desired: RegId,
        addr: RegId,
        width: Width,
    },
    AtomicRmw {
        kind: AtomicRmwKind,
        dst: RegId,
        value: RegId,
        addr: RegId,
        width: Width,
    },

    // Scalar Floating-Point
    FmovGprToFp {
        dst: RegId,
        src: RegId,
        width: Width,
    },
    FmovFpToGpr {
        dst: RegId,
        src: RegId,
        width: Width,
    },
    Fadd {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Fsub {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Fmul {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Fdiv {
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Fsqrt {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    /// Scalar floating-point round to integral value (`mode`: 0=N, 1=P, 2=M, 3=Z, 4=A).
    Frint {
        dst: RegId,
        src: RegId,
        is_64: bool,
        mode: u8,
    },
    Fmadd {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
        is_64: bool,
    },
    Fmsub {
        dst: RegId,
        mul_a: RegId,
        mul_b: RegId,
        acc: RegId,
        is_64: bool,
    },
    Fneg {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    Fabs {
        dst: RegId,
        src: RegId,
        is_64: bool,
    },
    Fcmp {
        lhs: RegId,
        rhs: RegId,
        is_64: bool,
    },
    Fcsel {
        dst: RegId,
        cond: Cond,
        when_true: RegId,
        when_false: RegId,
        is_64: bool,
    },
    Fcvt {
        dst: RegId,
        src: RegId,
        dst_is_64: bool,
        src_is_64: bool,
    },
    IntToFloat {
        dst: RegId,
        src: RegId,
        signed: bool,
        float_is_64: bool,
        int_is_64: bool,
    },
    FloatToInt {
        dst: RegId,
        src: RegId,
        signed: bool,
        float_is_64: bool,
        int_is_64: bool,
    },

    // Vector / NEON
    VecOp {
        kind: VecOpKind,
        dst: RegId,
        lhs: RegId,
        rhs: RegId,
        elem: Width,
        is_128: bool,
        imm: u64,
        index: u8,
    },

    /// Record x86 lazy-flag operands into `gpr[16..=19]` (reads `a`, `b`, `res` before writing):
    /// `gpr[16] = op_code as u64`, `gpr[17] = read_gpr(a)`,
    /// `gpr[18] = if is_imm_b { imm_b } else { read_gpr(b) }`, `gpr[19] = read_gpr(res)`.
    SetLazyFlags {
        op_code: u8,
        is_imm_b: bool,
        a: RegId,
        b: RegId,
        res: RegId,
        imm_b: u64,
    },

    /// Load ARM64-layout NZCV flags directly from bits `31:28` of `src` (`MSR NZCV, Xn`).
    SetNzcv {
        src: RegId,
    },

    // System
    ReadSysReg {
        dst: RegId,
        reg: SysReg,
    },
    WriteSysReg {
        reg: SysReg,
        src: RegId,
    },
    MemoryBarrier,
    Syscall(u32),
    HostCall(u64),
    Trap(u32),
    Nop,
}

/// Control-flow terminator at the end of an `IrBlock`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BlockTerm {
    Fallthrough(u64),
    Jump(u64),
    BranchCond {
        cond: Cond,
        target: u64,
        fallthrough: u64,
    },
    BranchZero {
        reg: RegId,
        is_64: bool,
        nonzero: bool,
        target: u64,
        fallthrough: u64,
    },
    BranchBit {
        reg: RegId,
        bit: u8,
        nonzero: bool,
        target: u64,
        fallthrough: u64,
    },
    CmpBranch {
        lhs: RegId,
        rhs: RegId,
        imm: u64,
        is_imm: bool,
        is_64: bool,
        cond: Cond,
        target: u64,
        fallthrough: u64,
    },
    TstBranch {
        lhs: RegId,
        rhs: RegId,
        imm: u64,
        is_imm: bool,
        is_64: bool,
        nonzero: bool,
        target: u64,
        fallthrough: u64,
    },
    LoadBranchZero {
        reg: RegId,
        addr: RegId,
        offset: i64,
        width: Width,
        is_64: bool,
        nonzero: bool,
        target: u64,
        fallthrough: u64,
    },
    IndirectJump(RegId),
    CallDirect {
        target: u64,
        ret_pc: u64,
        link_reg: RegId,
    },
    CallIndirect {
        reg: RegId,
        ret_pc: u64,
        link_reg: RegId,
    },
    Return(RegId),
    HostStub(u64),
    Trap(u32),
}

/// Optional exact fault metadata for a single IR op (used by architectures like
/// x86-64 where faults/SEH/PAGE_GUARD require exact per-instruction RIP & retired count).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FaultSite {
    pub op_idx: u32,
    pub guest_pc: u64,
    pub insns_before: u32,
}

/// Lifted basic block in `WireIR`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrBlock {
    pub start_pc: u64,
    pub end_pc: u64,
    pub guest_insns: u32,
    pub ops: Vec<WireOp>,
    pub term: BlockTerm,
    /// Optional sorted table mapping memory-op indices to exact `(guest_pc, insns_before)`.
    /// Always `None` for fixed-width frontends like ARM64 (zero overhead).
    pub fault_sites: Option<Box<[FaultSite]>>,
}

impl IrBlock {
    #[inline]
    pub fn fault_info_for_op(&self, op_idx: usize) -> (u64, u32) {
        if let Some(ref sites) = self.fault_sites {
            let idx = op_idx as u32;
            if let Ok(pos) = sites.binary_search_by_key(&idx, |s| s.op_idx) {
                return (sites[pos].guest_pc, sites[pos].insns_before);
            }
        }
        (self.start_pc, 0)
    }
}

// ---------------------------------------------------------------------------
// Compact 16-byte PackedOp representation for fast flat-indexed No-JIT dispatch
// ---------------------------------------------------------------------------

pub const PK_FLAG_IMM_B: u8 = 1 << 0;
pub const PK_FLAG_FP1: u8 = 1 << 4;
pub const PK_FLAG_FP2: u8 = 1 << 5;
pub const PK_FLAG_SIGNED: u8 = 1 << 6;
pub const PK_FLAG_IS64: u8 = 1 << 7;

pub const PK_NOP: u8 = 0;
pub const PK_MOV_IMM: u8 = 1;
pub const PK_MOV_REG: u8 = 2;
pub const PK_ADD64: u8 = 3;
pub const PK_ADD_IMM64: u8 = 4;
pub const PK_SUB64: u8 = 5;
pub const PK_SUB_IMM64: u8 = 6;
pub const PK_SUBS_IMM64: u8 = 7;
pub const PK_XOR64: u8 = 8;
pub const PK_AND64: u8 = 9;
pub const PK_OR64: u8 = 10;
pub const PK_LOAD64: u8 = 11;
pub const PK_STORE64: u8 = 12;
pub const PK_LOAD32: u8 = 13;
pub const PK_STORE32: u8 = 14;
pub const PK_LOAD_PAIR64: u8 = 15;
pub const PK_STORE_PAIR64: u8 = 16;
pub const PK_ADD: u8 = 17;
pub const PK_ADD_IMM: u8 = 18;
pub const PK_SUB: u8 = 19;
pub const PK_SUB_IMM: u8 = 20;
pub const PK_ADDS: u8 = 21;
pub const PK_ADDS_IMM: u8 = 22;
pub const PK_SUBS: u8 = 23;
pub const PK_SUBS_IMM: u8 = 24;
pub const PK_AND: u8 = 25;
pub const PK_AND_IMM: u8 = 26;
pub const PK_ANDS: u8 = 27;
pub const PK_ANDS_IMM: u8 = 28;
pub const PK_OR: u8 = 29;
pub const PK_OR_IMM: u8 = 30;
pub const PK_XOR: u8 = 31;
pub const PK_XOR_IMM: u8 = 32;
pub const PK_LSL: u8 = 33;
pub const PK_LSL_IMM: u8 = 34;
pub const PK_LSR: u8 = 35;
pub const PK_LSR_IMM: u8 = 36;
pub const PK_ASR: u8 = 37;
pub const PK_ASR_IMM: u8 = 38;
pub const PK_MUL: u8 = 39;
pub const PK_CSEL: u8 = 40;
pub const PK_CSET: u8 = 41;
pub const PK_SXT: u8 = 42;
pub const PK_ZXT: u8 = 43;
pub const PK_BFM: u8 = 44;
pub const PK_LOAD: u8 = 45;
pub const PK_LOAD_SIGNED: u8 = 46;
pub const PK_STORE: u8 = 47;
pub const PK_LOAD_PAIR: u8 = 48;
pub const PK_STORE_PAIR: u8 = 49;
pub const PK_SET_LAZY_FLAGS: u8 = 50;
pub const PK_SET_NZCV: u8 = 51;
// Cold / rare packed ops (handled outside the hot integer/memory jump table)
pub const PK_LOAD_ABS: u8 = 52;
pub const PK_FMOV_GPR_TO_FP: u8 = 53;
pub const PK_FMOV_FP_TO_GPR: u8 = 54;
pub const PK_FADD: u8 = 55;
pub const PK_FSUB: u8 = 56;
pub const PK_FMUL: u8 = 57;
pub const PK_FDIV: u8 = 58;
pub const PK_FCMP: u8 = 59;
pub const PK_FABS: u8 = 60;
pub const PK_FNEG: u8 = 61;
pub const PK_FSQRT: u8 = 62;
pub const PK_FRINT: u8 = 63;
/// Registered standard `.NET BCL` native HLE entry check (imm = packed `BclHleEntry`).
pub const PK_BCL_HLE: u8 = 254;
/// Delegates to `block.ir.ops[aux as usize]`.
pub const PK_EXT: u8 = 255;

// ---------------------------------------------------------------------------
// Compact 32-byte PackedTerm representation for in-loop terminator chaining
// ---------------------------------------------------------------------------

pub const PT_JUMP: u8 = 0;
pub const PT_BRANCH_COND: u8 = 1;
pub const PT_CBZ64: u8 = 2;
pub const PT_CBNZ64: u8 = 3;
pub const PT_CALL_DIRECT: u8 = 4;
pub const PT_RET: u8 = 5;
pub const PT_CMP_BRANCH: u8 = 6;
pub const PT_TST_BRANCH: u8 = 7;
pub const PT_LOAD_BRANCH_ZERO: u8 = 8;
pub const PT_BRANCH_ZERO32: u8 = 9;
pub const PT_BRANCH_BIT: u8 = 10;
pub const PT_CALL_INDIRECT: u8 = 11;
pub const PT_SLOW: u8 = 12;

/// Compact 32-byte pre-decoded block terminator with flat register slots and cached
/// instruction count (`insns = guest_insns.max(1)`), enabling zero-call terminator
/// evaluation and 2-way direct block chaining inside the packed interpreter loop.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedTerm {
    pub kind: u8,
    pub flags: u8,
    pub r0: u8,
    pub r1: u8,
    pub insns: u32,
    pub target0: u64,
    pub target1: u64,
    pub imm: u64,
}

const _: () = assert!(std::mem::size_of::<PackedTerm>() == 32);

impl PackedTerm {
    pub const fn from_block(block: &IrBlock) -> Self {
        let insns = if block.guest_insns == 0 {
            1
        } else {
            block.guest_insns
        };
        let slow = Self {
            kind: PT_SLOW,
            flags: 0,
            r0: 0,
            r1: 0,
            insns,
            target0: 0,
            target1: 0,
            imm: 0,
        };
        match block.term {
            BlockTerm::Fallthrough(next) | BlockTerm::Jump(next) => Self {
                kind: PT_JUMP,
                flags: 0,
                r0: 0,
                r1: 0,
                insns,
                target0: next,
                target1: 0,
                imm: 0,
            },
            BlockTerm::BranchCond {
                cond,
                target,
                fallthrough,
            } => Self {
                kind: PT_BRANCH_COND,
                flags: cond as u8,
                r0: 0,
                r1: 0,
                insns,
                target0: target,
                target1: fallthrough,
                imm: 0,
            },
            BlockTerm::BranchZero {
                reg,
                is_64,
                nonzero,
                target,
                fallthrough,
            } => match flat_gpr_slot(reg) {
                Some(r0) => {
                    if is_64 {
                        Self {
                            kind: if nonzero { PT_CBNZ64 } else { PT_CBZ64 },
                            flags: 0,
                            r0,
                            r1: 0,
                            insns,
                            target0: target,
                            target1: fallthrough,
                            imm: 0,
                        }
                    } else {
                        Self {
                            kind: PT_BRANCH_ZERO32,
                            flags: if nonzero { 1 } else { 0 },
                            r0,
                            r1: 0,
                            insns,
                            target0: target,
                            target1: fallthrough,
                            imm: 0,
                        }
                    }
                }
                None => slow,
            },
            BlockTerm::BranchBit {
                reg,
                bit,
                nonzero,
                target,
                fallthrough,
            } => match flat_gpr_slot(reg) {
                Some(r0) => Self {
                    kind: PT_BRANCH_BIT,
                    flags: (bit & 63) | if nonzero { 0x80 } else { 0 },
                    r0,
                    r1: 0,
                    insns,
                    target0: target,
                    target1: fallthrough,
                    imm: 0,
                },
                None => slow,
            },
            BlockTerm::CallDirect {
                target,
                ret_pc,
                link_reg,
            } => match flat_gpr_slot(link_reg) {
                Some(ZERO_SLOT) => Self {
                    kind: PT_JUMP,
                    flags: 0,
                    r0: 0,
                    r1: 0,
                    insns,
                    target0: target,
                    target1: 0,
                    imm: 0,
                },
                Some(r0) => Self {
                    kind: PT_CALL_DIRECT,
                    flags: 0,
                    r0,
                    r1: 0,
                    insns,
                    target0: target,
                    target1: ret_pc,
                    imm: 0,
                },
                None => slow,
            },
            BlockTerm::IndirectJump(reg) | BlockTerm::Return(reg) => match flat_gpr_slot(reg) {
                Some(r0) => Self {
                    kind: PT_RET,
                    flags: 0,
                    r0,
                    r1: 0,
                    insns,
                    target0: 0,
                    target1: 0,
                    imm: 0,
                },
                None => slow,
            },
            BlockTerm::CallIndirect {
                reg,
                ret_pc,
                link_reg,
            } => match (flat_gpr_slot(reg), flat_gpr_slot(link_reg)) {
                (Some(r0), Some(r1)) => Self {
                    kind: PT_CALL_INDIRECT,
                    flags: 0,
                    r0,
                    r1,
                    insns,
                    target0: 0,
                    target1: ret_pc,
                    imm: 0,
                },
                _ => slow,
            },
            BlockTerm::CmpBranch {
                lhs,
                rhs,
                imm,
                is_imm,
                is_64,
                cond,
                target,
                fallthrough,
            } => match flat_gpr_slot(lhs) {
                Some(r0) => {
                    let r1 = if is_imm {
                        0
                    } else {
                        match flat_gpr_slot(rhs) {
                            Some(s) => s,
                            None => return slow,
                        }
                    };
                    Self {
                        kind: PT_CMP_BRANCH,
                        flags: (cond as u8)
                            | if is_imm { 0x40 } else { 0 }
                            | if is_64 { 0x80 } else { 0 },
                        r0,
                        r1,
                        insns,
                        target0: target,
                        target1: fallthrough,
                        imm,
                    }
                }
                None => slow,
            },
            BlockTerm::TstBranch {
                lhs,
                rhs,
                imm,
                is_imm,
                is_64,
                nonzero,
                target,
                fallthrough,
            } => match flat_gpr_slot(lhs) {
                Some(r0) => {
                    let r1 = if is_imm {
                        0
                    } else {
                        match flat_gpr_slot(rhs) {
                            Some(s) => s,
                            None => return slow,
                        }
                    };
                    Self {
                        kind: PT_TST_BRANCH,
                        flags: (if nonzero { 1 } else { 0 })
                            | if is_imm { 0x40 } else { 0 }
                            | if is_64 { 0x80 } else { 0 },
                        r0,
                        r1,
                        insns,
                        target0: target,
                        target1: fallthrough,
                        imm,
                    }
                }
                None => slow,
            },
            BlockTerm::LoadBranchZero {
                reg,
                addr,
                offset,
                width,
                is_64,
                nonzero,
                target,
                fallthrough,
            } => match (flat_gpr_slot(reg), flat_gpr_slot(addr)) {
                (Some(r0), Some(r1)) => Self {
                    kind: PT_LOAD_BRANCH_ZERO,
                    flags: (width as u8)
                        | if nonzero { 0x40 } else { 0 }
                        | if is_64 { 0x80 } else { 0 },
                    r0,
                    r1,
                    insns,
                    target0: target,
                    target1: fallthrough,
                    imm: offset as u64,
                },
                _ => slow,
            },
            BlockTerm::HostStub(_) | BlockTerm::Trap(_) => slow,
        }
    }
}

/// Compact 16-byte flat-indexed `WireIR` instruction.
///
/// Stored as two `u64` words (`hdr` + `imm`) so LLVM loads each instruction directly
/// into two GPRs (`ldp`) and extracts sub-fields via register shifts/masks (`ubfx`/`and`),
/// avoiding ARM64 `ldr q0` -> `str q0, [sp]` -> `ldrb [sp]` store-to-load forwarding stalls.
///
/// Bit layout of `hdr` (little-endian byte-aligned):
/// - `[0..8)`   `op: u8`
/// - `[8..16)`  `flags: u8`
/// - `[16..24)` `rd: u8`
/// - `[24..32)` `rs1: u8`
/// - `[32..40)` `rs2: u8`
/// - `[40..48)` `rs3: u8`
/// - `[48..64)` `aux: u16`
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedOp {
    pub hdr: u64,
    pub imm: u64,
}

const _: () = assert!(std::mem::size_of::<PackedOp>() == 16);

impl PackedOp {
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        op: u8,
        flags: u8,
        rd: u8,
        rs1: u8,
        rs2: u8,
        rs3: u8,
        aux: u16,
        imm: u64,
    ) -> Self {
        let hdr = (op as u64)
            | ((flags as u64) << 8)
            | ((rd as u64) << 16)
            | ((rs1 as u64) << 24)
            | ((rs2 as u64) << 32)
            | ((rs3 as u64) << 40)
            | ((aux as u64) << 48);
        Self { hdr, imm }
    }

    #[inline(always)]
    pub const fn ext(orig_idx: u16) -> Self {
        Self::new(PK_EXT, 0, 0, 0, 0, 0, orig_idx, 0)
    }

    #[inline(always)]
    pub const fn op(&self) -> u8 {
        Self::hdr_op(self.hdr)
    }

    #[inline(always)]
    pub const fn flags(&self) -> u8 {
        Self::hdr_flags(self.hdr)
    }

    #[inline(always)]
    pub const fn rd(&self) -> u8 {
        (self.hdr >> 16) as u8
    }

    #[inline(always)]
    pub const fn rs1(&self) -> u8 {
        (self.hdr >> 24) as u8
    }

    #[inline(always)]
    pub const fn rs2(&self) -> u8 {
        (self.hdr >> 32) as u8
    }

    #[inline(always)]
    pub const fn rs3(&self) -> u8 {
        (self.hdr >> 40) as u8
    }

    #[inline(always)]
    pub const fn aux(&self) -> u16 {
        Self::hdr_aux(self.hdr)
    }

    #[inline(always)]
    pub const fn hdr_op(hdr: u64) -> u8 {
        hdr as u8
    }

    #[inline(always)]
    pub const fn hdr_flags(hdr: u64) -> u8 {
        (hdr >> 8) as u8
    }

    #[inline(always)]
    pub const fn hdr_rd(hdr: u64) -> usize {
        ((hdr >> 16) & 0xFF) as usize
    }

    #[inline(always)]
    pub const fn hdr_rs1(hdr: u64) -> usize {
        ((hdr >> 24) & 0xFF) as usize
    }

    #[inline(always)]
    pub const fn hdr_rs2(hdr: u64) -> usize {
        ((hdr >> 32) & 0xFF) as usize
    }

    #[inline(always)]
    pub const fn hdr_rs3(hdr: u64) -> usize {
        ((hdr >> 40) & 0xFF) as usize
    }

    #[inline(always)]
    pub const fn hdr_aux(hdr: u64) -> u16 {
        (hdr >> 48) as u16
    }
}
