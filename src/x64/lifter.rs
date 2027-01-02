//! `x86-64 -> WireIR` frontend (`lift_x64_block`).
//!
//! Register map between `Cpu64` and `IrCpuState`:
//! - `gpr[0..16]`: `RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8..R15`
//! - `gpr[16..20]`: lazy RFLAGS `(op, a, b, res)`
//! - `vec[0..16]`: `XMM0..XMM15` (`fp_reg(0..16)`)
//! - `tpidr_el0`: `Cpu64.gs_base` (read via `WireOp::ReadSysReg { reg: SysReg::TpidrEl0 }`)
//! - `tmp_reg(0..15)`: per-instruction scratch temporaries
//!
//! Behavioral basis: AMD64 Architecture Programmer's Manual / Intel SDM Vol. 2,
//! cross-checked bit-for-bit against `crate::x64::cpu::Cpu64::step_fallback`.

use iced_x86::{
    Decoder, DecoderOptions, Instruction, Mnemonic as M, OpKind, Register as R,
};

use crate::ir::ops::{
    fp_reg, tmp_reg, AtomicRmwKind, BlockTerm, Cond, FaultSite, IrBlock, RegId, SysReg, VecOpKind,
    Width, WireOp, ZERO_REG,
};

/// Lazy RFLAGS slot indices in `IrCpuState.gpr`.
pub const X64_LF_OP: RegId = 16;
pub const X64_LF_A: RegId = 17;
pub const X64_LF_B: RegId = 18;
pub const X64_LF_RES: RegId = 19;

#[cfg(test)]
const LF_NONE: u64 = 0;
const LF_ADD64: u64 = 1;
const LF_ADD32: u64 = 2;
const LF_ADD16: u64 = 3;
const LF_ADD8: u64 = 4;
const LF_SUB64: u64 = 5;
const LF_SUB32: u64 = 6;
const LF_SUB16: u64 = 7;
const LF_SUB8: u64 = 8;
const LF_LOGIC64: u64 = 9;
const LF_LOGIC32: u64 = 10;
const LF_LOGIC16: u64 = 11;
const LF_LOGIC8: u64 = 12;
const LF_SHL64: u64 = 13;
const LF_SHL32: u64 = 14;
const LF_SHR64: u64 = 15;
const LF_SHR32: u64 = 16;
const LF_SAR64: u64 = 17;
const LF_SAR32: u64 = 18;
const LF_IMUL64: u64 = 19;
const LF_IMUL32: u64 = 20;
const LF_INC64: u64 = 21;
const LF_INC32: u64 = 22;
const LF_DEC64: u64 = 23;
const LF_DEC32: u64 = 24;
const LF_SHL16: u64 = 25;
const LF_SHL8: u64 = 26;
const LF_SHR16: u64 = 27;
const LF_SHR8: u64 = 28;
const LF_SAR16: u64 = 29;
const LF_SAR8: u64 = 30;
/// Low 6 bits of `X64_LF_OP` hold the base `LF_*` code (`0..=63`);
/// bits `7:6` hold an optional `CF` override from `BT`/`BTS`/`BTR`/`BTC`:
/// `0` = none, `1` = force `CF=0`, `2` = force `CF=1`.
const LF_OP_MASK: u64 = 0x3F;
const LF_CF_OVERRIDE_SHIFT: u64 = 6;

const CF: u64 = 1;
const PF: u64 = 4;
const AF: u64 = 16;
const ZF: u64 = 64;
const SF: u64 = 128;
const OF: u64 = 2048;
const ARITH: u64 = CF | PF | AF | ZF | SF | OF;

const RAX_REG: RegId = 0;
const RCX_REG: RegId = 1;
const RDX_REG: RegId = 2;
const RSP_REG: RegId = 4;

const MAX_INSNS: usize = 48;
const MAX_OPS: usize = 192;

/// Materialize lazy x86-64 arithmetic flags `(op, a, b, res)` into `cpu.rflags`.
/// Matches `Cpu64::flags` and `Cpu64::step_fallback` bit-for-bit:
/// - `ADD`/`SUB` compute `CF | PF | AF | ZF | SF | OF`
/// - `INC`/`DEC` compute `PF | AF | ZF | SF | OF` and preserve `CF` from `b & 1`
/// - `AND`/`OR`/`XOR`/`TEST` (`Logic*`) compute `PF | ZF | SF` and clear `CF`, `OF`, and `AF`
/// - `SHL`/`SHR`/`SAR` compute `CF | PF | ZF | SF` (and `OF` only when `count == 1`), preserving `AF`
/// - `IMUL` computes `CF | OF`, preserving `PF | AF | ZF | SF`
/// - Bits `7:6` of `op` optionally override `CF` (`1` => `CF=0`, `2` => `CF=1`) after the base op
///   so `BT`/`BTS`/`BTR`/`BTC` preserve every other flag bit across arbitrary sequences
/// - `0` (or unknown) leaves `cpu.rflags` untouched.
#[inline]
pub fn materialize_x64_flags(
    cpu: &mut crate::x64::cpu::Cpu64,
    op: u64,
    a: u64,
    b: u64,
    res: u64,
) {
    let cf_override = (op >> LF_CF_OVERRIDE_SHIFT) & 3;
    let base_op = op & LF_OP_MASK;
    if base_op != 0 {
        materialize_x64_flags_base(cpu, base_op, a, b, res);
    }
    if cf_override == 1 {
        cpu.rflags &= !CF;
    } else if cf_override == 2 {
        cpu.rflags |= CF;
    }
}

#[inline]
fn materialize_x64_flags_base(
    cpu: &mut crate::x64::cpu::Cpu64,
    op: u64,
    a: u64,
    b: u64,
    res: u64,
) {
    match op {
        LF_SHL64 | LF_SHL32 | LF_SHL16 | LF_SHL8 | LF_SHR64 | LF_SHR32 | LF_SHR16 | LF_SHR8
        | LF_SAR64 | LF_SAR32 | LF_SAR16 | LF_SAR8 => {
            let bits: u32 = match op {
                LF_SHL64 | LF_SHR64 | LF_SAR64 => 64,
                LF_SHL32 | LF_SHR32 | LF_SAR32 => 32,
                LF_SHL16 | LF_SHR16 | LF_SAR16 => 16,
                _ => 8,
            };
            let count = (b & if bits == 64 { 63 } else { 31 }) as u32;
            if count == 0 {
                return;
            }
            let m = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let sign = 1u64 << (bits - 1);
            let a = a & m;
            let r = res & m;
            let (c, o) = match op {
                LF_SHL64 | LF_SHL32 | LF_SHL16 | LF_SHL8 => {
                    let c = count <= bits && (a & (1u64 << (bits - count))) != 0;
                    (c, ((r & sign) != 0) ^ c)
                }
                LF_SHR64 | LF_SHR32 | LF_SHR16 | LF_SHR8 => {
                    let c = count <= bits && (a & (1u64 << (count - 1))) != 0;
                    (c, (a & sign) != 0)
                }
                _ => {
                    let c = if count >= bits {
                        (a & sign) != 0
                    } else {
                        (a & (1u64 << (count - 1))) != 0
                    };
                    (c, false)
                }
            };
            let rb = r as u8;
            let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
            let zf = if r == 0 { ZF } else { 0 };
            let sf = if (r & sign) != 0 { SF } else { 0 };
            let mut clear = CF | SF | ZF | PF;
            let mut set = (c as u64) | sf | zf | pf;
            if count == 1 {
                clear |= OF;
                if o {
                    set |= OF;
                }
            }
            cpu.rflags = (cpu.rflags & !clear) | set;
            return;
        }
        LF_INC64 | LF_INC32 | LF_DEC64 | LF_DEC32 => {
            let bits: u32 = if matches!(op, LF_INC64 | LF_DEC64) {
                64
            } else {
                32
            };
            let is_dec = matches!(op, LF_DEC64 | LF_DEC32);
            let m = if bits == 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            let sign = 1u64 << (bits - 1);
            let a = a & m;
            let r = res & m;
            let old_cf = b & 1;
            let rb = r as u8;
            let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
            let zf = if r == 0 { ZF } else { 0 };
            let sf = if (r & sign) != 0 { SF } else { 0 };
            let o = if is_dec {
                ((a ^ 1) & (a ^ r) & sign) != 0
            } else {
                (!(a ^ 1) & (a ^ r) & sign) != 0
            };
            let af = if ((a ^ 1 ^ r) & 16) != 0 { AF } else { 0 };
            cpu.rflags = (cpu.rflags & !ARITH) | old_cf | pf | af | zf | sf | if o { OF } else { 0 };
            return;
        }
        LF_IMUL64 => {
            let prod = (a as i64 as i128) * (b as i64 as i128);
            let overflow = prod != (prod as i64 as i128);
            cpu.rflags = (cpu.rflags & !(CF | OF)) | if overflow { CF | OF } else { 0 };
            return;
        }
        LF_IMUL32 => {
            let prod = (a as u32 as i32 as i64) * (b as u32 as i32 as i64);
            let overflow = prod != (prod as i32 as i64);
            cpu.rflags = (cpu.rflags & !(CF | OF)) | if overflow { CF | OF } else { 0 };
            return;
        }
        _ => {}
    }
    let (bits, kind) = match op {
        LF_ADD64 => (64u32, 0u8),
        LF_ADD32 => (32, 0),
        LF_ADD16 => (16, 0),
        LF_ADD8 => (8, 0),
        LF_SUB64 => (64, 1),
        LF_SUB32 => (32, 1),
        LF_SUB16 => (16, 1),
        LF_SUB8 => (8, 1),
        LF_LOGIC64 => (64, 2),
        LF_LOGIC32 => (32, 2),
        LF_LOGIC16 => (16, 2),
        LF_LOGIC8 => (8, 2),
        _ => return,
    };
    let m = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let sign = 1u64 << (bits - 1);
    let r = res & m;
    let rb = r as u8;
    let pf = (((0x9669u32 >> ((rb ^ (rb >> 4)) & 0x0f)) & 1) as u64) << 2;
    let zf = if r == 0 { ZF } else { 0 };
    let sf = if (r & sign) != 0 { SF } else { 0 };
    let flags = if kind == 2 {
        // Matches Cpu64::step_fallback: AND/OR/XOR/TEST clear CF, OF, and AF.
        pf | zf | sf
    } else {
        let a = a & m;
        let b = b & m;
        let (c, o) = if kind == 1 {
            (a < b, ((a ^ b) & (a ^ r) & sign) != 0)
        } else {
            (r < a, (!(a ^ b) & (a ^ r) & sign) != 0)
        };
        let af = if ((a ^ b ^ r) & 16) != 0 { AF } else { 0 };
        (c as u64) | pf | af | zf | sf | if o { OF } else { 0 }
    };
    cpu.rflags = (cpu.rflags & !ARITH) | flags;
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FlagKind {
    Sub64,
    Sub32,
    Add64,
    Add32,
    Logic64,
    Logic32,
}

impl FlagKind {
    #[inline]
    fn from_add_sub(sub: bool, bits: u32) -> Option<Self> {
        match (sub, bits) {
            (true, 64) => Some(Self::Sub64),
            (true, 32) => Some(Self::Sub32),
            (false, 64) => Some(Self::Add64),
            (false, 32) => Some(Self::Add32),
            _ => None,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum X86Cond {
    E,
    Ne,
    B,
    Ae,
    Be,
    A,
    L,
    Ge,
    Le,
    G,
    S,
    Ns,
    O,
    No,
}

#[inline]
fn jcc_cond(m: M) -> Option<X86Cond> {
    Some(match m {
        M::Je => X86Cond::E,
        M::Jne => X86Cond::Ne,
        M::Jb => X86Cond::B,
        M::Jae => X86Cond::Ae,
        M::Jbe => X86Cond::Be,
        M::Ja => X86Cond::A,
        M::Jl => X86Cond::L,
        M::Jge => X86Cond::Ge,
        M::Jle => X86Cond::Le,
        M::Jg => X86Cond::G,
        M::Js => X86Cond::S,
        M::Jns => X86Cond::Ns,
        M::Jo => X86Cond::O,
        M::Jno => X86Cond::No,
        _ => return None,
    })
}

#[inline]
fn cmov_cond(m: M) -> Option<X86Cond> {
    Some(match m {
        M::Cmove => X86Cond::E,
        M::Cmovne => X86Cond::Ne,
        M::Cmovb => X86Cond::B,
        M::Cmovae => X86Cond::Ae,
        M::Cmovbe => X86Cond::Be,
        M::Cmova => X86Cond::A,
        M::Cmovl => X86Cond::L,
        M::Cmovge => X86Cond::Ge,
        M::Cmovle => X86Cond::Le,
        M::Cmovg => X86Cond::G,
        M::Cmovs => X86Cond::S,
        M::Cmovns => X86Cond::Ns,
        M::Cmovo => X86Cond::O,
        M::Cmovno => X86Cond::No,
        _ => return None,
    })
}

#[inline]
fn setcc_cond(m: M) -> Option<X86Cond> {
    Some(match m {
        M::Sete => X86Cond::E,
        M::Setne => X86Cond::Ne,
        M::Setb => X86Cond::B,
        M::Setae => X86Cond::Ae,
        M::Setbe => X86Cond::Be,
        M::Seta => X86Cond::A,
        M::Setl => X86Cond::L,
        M::Setge => X86Cond::Ge,
        M::Setle => X86Cond::Le,
        M::Setg => X86Cond::G,
        M::Sets => X86Cond::S,
        M::Setns => X86Cond::Ns,
        M::Seto => X86Cond::O,
        M::Setno => X86Cond::No,
        _ => return None,
    })
}

/// Map an x86 condition code to an exact ARM64 `Cond` given the `FlagKind` that set `NZCV`.
/// Returns `None` when no single ARM64 condition is mathematically equivalent (e.g., `Add` + `Ja`/`Jbe`).
#[inline]
fn map_cond(c: X86Cond, kind: FlagKind) -> Option<Cond> {
    match kind {
        FlagKind::Sub64 | FlagKind::Sub32 => Some(match c {
            X86Cond::E => Cond::Eq,
            X86Cond::Ne => Cond::Ne,
            X86Cond::B => Cond::Cc,  // x86 CF=1 <=> ARM64 C=0 (borrow)
            X86Cond::Ae => Cond::Cs, // x86 CF=0 <=> ARM64 C=1 (no borrow)
            X86Cond::Be => Cond::Ls, // x86 CF=1 || ZF=1 <=> ARM64 C=0 || Z=1
            X86Cond::A => Cond::Hi,  // x86 CF=0 && ZF=0 <=> ARM64 C=1 && Z=0
            X86Cond::L => Cond::Lt,
            X86Cond::Ge => Cond::Ge,
            X86Cond::Le => Cond::Le,
            X86Cond::G => Cond::Gt,
            X86Cond::S => Cond::Mi,
            X86Cond::Ns => Cond::Pl,
            X86Cond::O => Cond::Vs,
            X86Cond::No => Cond::Vc,
        }),
        FlagKind::Add64 | FlagKind::Add32 => match c {
            X86Cond::E => Some(Cond::Eq),
            X86Cond::Ne => Some(Cond::Ne),
            X86Cond::B => Some(Cond::Cs),  // x86 CF=1 <=> ARM64 C=1 (carry out)
            X86Cond::Ae => Some(Cond::Cc), // x86 CF=0 <=> ARM64 C=0
            X86Cond::Be | X86Cond::A => None,
            X86Cond::L => Some(Cond::Lt),
            X86Cond::Ge => Some(Cond::Ge),
            X86Cond::Le => Some(Cond::Le),
            X86Cond::G => Some(Cond::Gt),
            X86Cond::S => Some(Cond::Mi),
            X86Cond::Ns => Some(Cond::Pl),
            X86Cond::O => Some(Cond::Vs),
            X86Cond::No => Some(Cond::Vc),
        },
        FlagKind::Logic64 | FlagKind::Logic32 => Some(match c {
            // Logic ops set C=0, V=0 in ARM64 NZCV (matching CF=0, OF=0 in x86).
            X86Cond::E | X86Cond::Be => Cond::Eq,
            X86Cond::Ne | X86Cond::A => Cond::Ne,
            X86Cond::B => Cond::Cs,  // always false (C=0)
            X86Cond::Ae => Cond::Cc, // always true (C=0)
            X86Cond::L => Cond::Lt,  // N != 0
            X86Cond::Ge => Cond::Ge, // N == 0
            X86Cond::Le => Cond::Le, // Z || N
            X86Cond::G => Cond::Gt,  // !Z && !N
            X86Cond::S => Cond::Mi,
            X86Cond::Ns => Cond::Pl,
            X86Cond::O => Cond::Vs,  // always false (V=0)
            X86Cond::No => Cond::Vc, // always true (V=0)
        }),
    }
}

#[inline]
fn width_from_bits(bits: u32) -> Option<Width> {
    match bits {
        8 => Some(Width::W8),
        16 => Some(Width::W16),
        32 => Some(Width::W32),
        64 => Some(Width::W64),
        128 => Some(Width::W128),
        _ => None,
    }
}

#[inline]
fn width_mask(w: Width) -> u64 {
    match w {
        Width::W8 => 0xFF,
        Width::W16 => 0xFFFF,
        Width::W32 => 0xFFFF_FFFF,
        Width::W64 | Width::W128 => u64::MAX,
    }
}

#[inline]
fn is_high8(r: R) -> bool {
    matches!(r, R::AH | R::BH | R::CH | R::DH)
}

#[inline]
fn is_gpr32(r: R) -> bool {
    matches!(
        r,
        R::EAX
            | R::ECX
            | R::EDX
            | R::EBX
            | R::ESP
            | R::EBP
            | R::ESI
            | R::EDI
            | R::R8D
            | R::R9D
            | R::R10D
            | R::R11D
            | R::R12D
            | R::R13D
            | R::R14D
            | R::R15D
    )
}

#[inline]
fn map_gpr(r: R) -> Option<(RegId, Width)> {
    if is_high8(r) {
        return None;
    }
    let idx: RegId = match r.full_register() {
        R::RAX => 0,
        R::RCX => 1,
        R::RDX => 2,
        R::RBX => 3,
        R::RSP => 4,
        R::RBP => 5,
        R::RSI => 6,
        R::RDI => 7,
        R::R8 => 8,
        R::R9 => 9,
        R::R10 => 10,
        R::R11 => 11,
        R::R12 => 12,
        R::R13 => 13,
        R::R14 => 14,
        R::R15 => 15,
        _ => return None,
    };
    let w = width_from_bits((r.size() * 8) as u32)?;
    Some((idx, w))
}

#[inline]
fn map_xmm(r: R) -> Option<RegId> {
    if (R::XMM0..=R::XMM15).contains(&r) {
        Some(fp_reg((r as usize - R::XMM0 as usize) as u8))
    } else {
        None
    }
}

#[inline]
fn op_width(insn: &Instruction, op: u32) -> Option<Width> {
    match insn.op_kind(op) {
        OpKind::Register => {
            if is_high8(insn.op_register(op)) {
                return None;
            }
            width_from_bits((insn.op_register(op).size() * 8) as u32)
        }
        OpKind::Memory => width_from_bits((insn.memory_size().size() * 8) as u32),
        _ => None,
    }
}

#[inline]
fn read_imm(insn: &Instruction, op: u32) -> Option<u64> {
    Some(match insn.op_kind(op) {
        OpKind::Immediate8 => insn.immediate8() as u64,
        OpKind::Immediate16 => insn.immediate16() as u64,
        OpKind::Immediate32 => insn.immediate32() as u64,
        OpKind::Immediate64 => insn.immediate64(),
        OpKind::Immediate8to16 => insn.immediate8to16() as u16 as u64,
        OpKind::Immediate8to32 => insn.immediate8to32() as u32 as u64,
        OpKind::Immediate8to64 => insn.immediate8to64() as u64,
        OpKind::Immediate32to64 => insn.immediate32to64() as u64,
        OpKind::NearBranch64 => insn.near_branch64(),
        _ => return None,
    })
}

#[inline]
fn lf_code_add(w: Width) -> u64 {
    match w {
        Width::W64 => LF_ADD64,
        Width::W32 => LF_ADD32,
        Width::W16 => LF_ADD16,
        _ => LF_ADD8,
    }
}

#[inline]
fn lf_code_sub(w: Width) -> u64 {
    match w {
        Width::W64 => LF_SUB64,
        Width::W32 => LF_SUB32,
        Width::W16 => LF_SUB16,
        _ => LF_SUB8,
    }
}

#[inline]
fn lf_code_logic(w: Width) -> u64 {
    match w {
        Width::W64 => LF_LOGIC64,
        Width::W32 => LF_LOGIC32,
        Width::W16 => LF_LOGIC16,
        _ => LF_LOGIC8,
    }
}

#[inline]
fn lf_code_shift(m: M, w: Width) -> u64 {
    match (m, w) {
        (M::Shl | M::Sal, Width::W64) => LF_SHL64,
        (M::Shl | M::Sal, Width::W32) => LF_SHL32,
        (M::Shl | M::Sal, Width::W16) => LF_SHL16,
        (M::Shl | M::Sal, _) => LF_SHL8,
        (M::Shr, Width::W64) => LF_SHR64,
        (M::Shr, Width::W32) => LF_SHR32,
        (M::Shr, Width::W16) => LF_SHR16,
        (M::Shr, _) => LF_SHR8,
        (M::Sar, Width::W64) => LF_SAR64,
        (M::Sar, Width::W32) => LF_SAR32,
        (M::Sar, Width::W16) => LF_SAR16,
        _ => LF_SAR8,
    }
}

#[inline]
fn lf_code_inc_dec(is_dec: bool, w: Width) -> u64 {
    match (is_dec, w) {
        (false, Width::W64) => LF_INC64,
        (false, _) => LF_INC32,
        (true, Width::W64) => LF_DEC64,
        (true, _) => LF_DEC32,
    }
}

#[inline]
fn lf_code_imul(w: Width) -> u64 {
    match w {
        Width::W64 => LF_IMUL64,
        _ => LF_IMUL32,
    }
}

#[inline]
fn insn_is_terminator(m: M) -> bool {
    m == M::Jmp || m == M::Call || m == M::Ret || jcc_cond(m).is_some()
}

#[inline]
fn insn_has_memory_operand(insn: &Instruction) -> bool {
    let m = insn.mnemonic();
    if matches!(
        m,
        M::Prefetchw | M::Prefetcht0 | M::Prefetcht1 | M::Prefetcht2 | M::Prefetchnta
    ) {
        return false;
    }
    (0..insn.op_count()).any(|k| insn.op_kind(k) == OpKind::Memory)
        || matches!(m, M::Push | M::Pop | M::Call | M::Ret)
}

#[inline]
fn insn_reads_flags(insn: &Instruction) -> bool {
    let m = insn.mnemonic();
    jcc_cond(m).is_some() || cmov_cond(m).is_some() || setcc_cond(m).is_some()
}

#[inline]
fn cond_reads_cf(c: X86Cond) -> bool {
    matches!(c, X86Cond::B | X86Cond::Ae | X86Cond::Be | X86Cond::A)
}

#[inline]
fn insn_reads_cf(insn: &Instruction) -> bool {
    let m = insn.mnemonic();
    jcc_cond(m)
        .or_else(|| cmov_cond(m))
        .or_else(|| setcc_cond(m))
        .is_some_and(cond_reads_cf)
}

#[inline]
fn insn_writes_all_arith(insn: &Instruction) -> bool {
    matches!(
        insn.mnemonic(),
        M::Add | M::Sub | M::Cmp | M::And | M::Or | M::Xor | M::Test | M::Neg | M::Xadd | M::Cmpxchg
    )
}

/// Quick structural check before including an instruction in the candidate list.
fn insn_is_liftable(insn: &Instruction, fast_fp: bool) -> bool {
    let m = insn.mnemonic();
    if insn.has_lock_prefix()
        && (!matches!(
            m,
            M::Xchg
                | M::Cmpxchg
                | M::Xadd
                | M::Bts
                | M::Btr
                | M::Btc
                | M::Or
                | M::And
                | M::Xor
                | M::Add
        ) || insn.op0_kind() != OpKind::Memory
            || (matches!(m, M::Or | M::And | M::Xor | M::Add)
                && !matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))))
    {
        return false;
    }
    if (insn.has_rep_prefix() || insn.has_repne_prefix()) && !matches!(m, M::Ret | M::Pause) {
        return false;
    }
    // Reject FS segment on non-LEA memory operands (matches Cpu64).
    if m != M::Lea && insn.segment_prefix() == R::FS {
        return false;
    }
    // Reject high-8-bit registers and unsupported segment bases in operands.
    for k in 0..insn.op_count() {
        match insn.op_kind(k) {
            OpKind::Register => {
                let r = insn.op_register(k);
                if is_high8(r) {
                    return false;
                }
            }
            OpKind::Memory => {
                let base = insn.memory_base();
                let idx = insn.memory_index();
                if base != R::None && !insn.is_ip_rel_memory_operand() && map_gpr(base).is_none() {
                    return false;
                }
                if idx != R::None && map_gpr(idx).is_none() {
                    return false;
                }
                // Match Cpu64::address strictly: avoid ambiguous 32-bit index without base.
                if base == R::None && is_gpr32(idx) {
                    return false;
                }
                if insn.memory_displ_size() != 0
                    && !insn.is_ip_rel_memory_operand()
                    && base == R::None
                    && idx == R::None
                    && insn.memory_displacement64() >= (1u64 << 48)
                {
                    return false;
                }
            }
            _ => {}
        }
    }

    match m {
        M::Nop
        | M::Endbr64
        | M::Pause
        | M::Prefetchw
        | M::Prefetcht0
        | M::Prefetcht1
        | M::Prefetcht2
        | M::Prefetchnta
        | M::Cdqe
        | M::Cwde
        | M::Cdq
        | M::Cqo => true,
        M::Xchg => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                && op_width(insn, 1) == Some(w)
                && ((insn.op0_kind() == OpKind::Register
                    && map_gpr(insn.op0_register()).is_some()
                    && ((insn.op1_kind() == OpKind::Register
                        && map_gpr(insn.op1_register()).is_some())
                        || insn.op1_kind() == OpKind::Memory))
                    || (insn.op0_kind() == OpKind::Memory
                        && insn.op1_kind() == OpKind::Register
                        && map_gpr(insn.op1_register()).is_some()))
        }
        M::Xadd | M::Cmpxchg => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                && op_width(insn, 1) == Some(w)
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
                && insn.op1_kind() == OpKind::Register
                && map_gpr(insn.op1_register()).is_some()
        }
        M::Bts | M::Btr | M::Btc | M::Bt => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W32 | Width::W64)
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
                && ((insn.op1_kind() == OpKind::Register
                    && map_gpr(insn.op1_register()).is_some()
                    && op_width(insn, 1) == Some(w))
                    || insn.op1_kind() == OpKind::Immediate8)
        }
        M::Bswap => {
            insn.op_count() == 1
                && insn.op0_kind() == OpKind::Register
                && matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))
        }
        M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W32 | Width::W64)
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && op_width(insn, 1) == Some(w)
                && ((insn.op1_kind() == OpKind::Register && map_gpr(insn.op1_register()).is_some())
                    || insn.op1_kind() == OpKind::Memory)
        }
        M::Mov => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                    || read_imm(insn, 1).is_some())
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
                && (insn.op1_kind() != OpKind::Register || map_gpr(insn.op1_register()).is_some())
        }
        M::Movzx | M::Movsx | M::Movsxd => {
            insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && matches!(op_width(insn, 0), Some(Width::W16 | Width::W32 | Width::W64))
                && matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op1_kind() != OpKind::Register || map_gpr(insn.op1_register()).is_some())
                && matches!(op_width(insn, 1), Some(Width::W8 | Width::W16 | Width::W32))
        }
        M::Lea => {
            insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && insn.op1_kind() == OpKind::Memory
                && matches!(op_width(insn, 0), Some(Width::W16 | Width::W32 | Width::W64))
        }
        M::Push => {
            insn.op_count() == 1
                && insn.stack_pointer_increment() == -8
                && (matches!(insn.op0_kind(), OpKind::Memory)
                    || (insn.op0_kind() == OpKind::Register
                        && map_gpr(insn.op0_register()).is_some()
                        && op_width(insn, 0) == Some(Width::W64))
                    || read_imm(insn, 0).is_some())
        }
        M::Pop => {
            insn.op_count() == 1
                && op_width(insn, 0) == Some(Width::W64)
                && (insn.op0_kind() == OpKind::Memory
                    || (insn.op0_kind() == OpKind::Register
                        && map_gpr(insn.op0_register()).is_some()))
        }
        M::Add | M::Sub | M::Cmp | M::And | M::Or | M::Xor | M::Test => {
            if insn.op_count() != 2 {
                return false;
            }
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            matches!(w, Width::W8 | Width::W16 | Width::W32 | Width::W64)
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                    || read_imm(insn, 1).is_some())
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
                && (insn.op1_kind() != OpKind::Register || map_gpr(insn.op1_register()).is_some())
        }
        M::Inc | M::Dec => {
            insn.op_count() == 1
                && matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
        }
        M::Neg => {
            insn.op_count() == 1
                && matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
        }
        M::Not => {
            insn.op_count() == 1
                && matches!(
                    op_width(insn, 0),
                    Some(Width::W8 | Width::W16 | Width::W32 | Width::W64)
                )
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
        }
        M::Imul => {
            (insn.op_count() == 2 || insn.op_count() == 3)
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))
                && if insn.op_count() == 2 {
                    (matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                        && (insn.op1_kind() != OpKind::Register
                            || map_gpr(insn.op1_register()).is_some()))
                        || read_imm(insn, 1).is_some()
                } else {
                    matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                        && (insn.op1_kind() != OpKind::Register
                            || map_gpr(insn.op1_register()).is_some())
                        && read_imm(insn, 2).is_some()
                }
        }
        M::Shl | M::Sal | M::Shr | M::Sar | M::Ror => {
            let Some(w) = op_width(insn, 0) else {
                return false;
            };
            if insn.op_count() != 2 {
                return false;
            }
            if !matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                || (insn.op0_kind() == OpKind::Register && map_gpr(insn.op0_register()).is_none())
            {
                return false;
            }
            if insn.op1_kind() == OpKind::Register && insn.op1_register() == R::CL {
                return matches!(w, Width::W32 | Width::W64);
            }
            if insn.op1_kind() != OpKind::Immediate8 {
                return false;
            }
            if m == M::Ror && !matches!(w, Width::W32 | Width::W64) {
                return false;
            }
            if !matches!(w, Width::W8 | Width::W16 | Width::W32 | Width::W64) {
                return false;
            }
            let mask = if w == Width::W64 { 63 } else { 31 };
            (insn.immediate8() & mask) != 0
        }
        M::Jmp | M::Call => {
            insn.op_count() == 1
                && (insn.op0_kind() == OpKind::NearBranch64
                    || (insn.op0_kind() == OpKind::Register
                        && op_width(insn, 0) == Some(Width::W64)
                        && map_gpr(insn.op0_register()).is_some())
                    || (insn.op0_kind() == OpKind::Memory && op_width(insn, 0) == Some(Width::W64)))
        }
        M::Ret => {
            insn.op_count() == 0
                || (insn.op_count() == 1 && insn.op0_kind() == OpKind::Immediate16)
        }
        m if jcc_cond(m).is_some() => {
            insn.op_count() == 1 && insn.op0_kind() == OpKind::NearBranch64
        }
        m if cmov_cond(m).is_some() => {
            insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && matches!(op_width(insn, 0), Some(Width::W16 | Width::W32 | Width::W64))
                && matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op1_kind() != OpKind::Register || map_gpr(insn.op1_register()).is_some())
        }
        m if setcc_cond(m).is_some() => {
            insn.op_count() == 1
                && op_width(insn, 0) == Some(Width::W8)
                && matches!(insn.op0_kind(), OpKind::Register | OpKind::Memory)
                && (insn.op0_kind() != OpKind::Register || map_gpr(insn.op0_register()).is_some())
        }
        // SSE: strictly upper-lane-exact operations only!
        M::Movd | M::Movq => {
            if insn.op_count() != 2 {
                return false;
            }
            let op0_xmm = insn.op0_kind() == OpKind::Register && map_xmm(insn.op0_register()).is_some();
            let op1_xmm = insn.op1_kind() == OpKind::Register && map_xmm(insn.op1_register()).is_some();
            let op0_ok = op0_xmm
                || (insn.op0_kind() == OpKind::Register && map_gpr(insn.op0_register()).is_some())
                || insn.op0_kind() == OpKind::Memory;
            let op1_ok = op1_xmm
                || (insn.op1_kind() == OpKind::Register && map_gpr(insn.op1_register()).is_some())
                || insn.op1_kind() == OpKind::Memory;
            (op0_xmm || op1_xmm) && op0_ok && op1_ok
        }
        M::Xorps
        | M::Xorpd
        | M::Pxor
        | M::Andps
        | M::Andpd
        | M::Pand
        | M::Orps
        | M::Orpd
        | M::Por
        | M::Unpcklps
        | M::Unpcklpd
        | M::Punpcklqdq
        | M::Unpckhpd
        | M::Punpckhqdq
        | M::Movlhps
        | M::Movhlps => {
            insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && map_xmm(insn.op0_register()).is_some()
                && map_xmm(insn.op1_register()).is_some()
        }
        M::Shufps => {
            insn.op_count() == 3
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Register
                && insn.op2_kind() == OpKind::Immediate8
                && map_xmm(insn.op0_register()).is_some()
                && map_xmm(insn.op1_register()).is_some()
        }
        M::Psrldq => {
            insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && insn.op1_kind() == OpKind::Immediate8
                && map_xmm(insn.op0_register()).is_some()
        }
        M::Movaps | M::Movups | M::Movapd | M::Movupd | M::Movdqa | M::Movdqu => {
            if insn.op_count() != 2 {
                return false;
            }
            let op0_xmm = insn.op0_kind() == OpKind::Register && map_xmm(insn.op0_register()).is_some();
            let op1_xmm = insn.op1_kind() == OpKind::Register && map_xmm(insn.op1_register()).is_some();
            (op0_xmm && (op1_xmm || insn.op1_kind() == OpKind::Memory))
                || (insn.op0_kind() == OpKind::Memory && op1_xmm)
        }
        M::Movss | M::Movsd => {
            // Reject string MOVSD (MemoryESRDI/MemoryESEDI).
            if insn.op_count() != 2 {
                return false;
            }
            let op0_xmm = insn.op0_kind() == OpKind::Register && map_xmm(insn.op0_register()).is_some();
            let op1_xmm = insn.op1_kind() == OpKind::Register && map_xmm(insn.op1_register()).is_some();
            (op0_xmm && (op1_xmm || insn.op1_kind() == OpKind::Memory))
                || (insn.op0_kind() == OpKind::Memory && op1_xmm)
        }
        // Fast scalar SSE FP ops (gated behind `fast_fp == true`).
        M::Addss
        | M::Subss
        | M::Mulss
        | M::Divss
        | M::Sqrtss
        | M::Addsd
        | M::Subsd
        | M::Mulsd
        | M::Divsd
        | M::Sqrtsd
        | M::Cvtss2sd
        | M::Cvtsd2ss => {
            fast_fp
                && insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_xmm(insn.op0_register()).is_some()
                && ((insn.op1_kind() == OpKind::Register
                    && map_xmm(insn.op1_register()).is_some())
                    || insn.op1_kind() == OpKind::Memory)
        }
        M::Cvtsi2ss | M::Cvtsi2sd => {
            fast_fp
                && insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_xmm(insn.op0_register()).is_some()
                && matches!(op_width(insn, 1), Some(Width::W32 | Width::W64))
                && ((insn.op1_kind() == OpKind::Register
                    && map_gpr(insn.op1_register()).is_some())
                    || insn.op1_kind() == OpKind::Memory)
        }
        M::Cvttss2si | M::Cvttsd2si => {
            fast_fp
                && insn.op_count() == 2
                && insn.op0_kind() == OpKind::Register
                && map_gpr(insn.op0_register()).is_some()
                && matches!(op_width(insn, 0), Some(Width::W32 | Width::W64))
                && ((insn.op1_kind() == OpKind::Register
                    && map_xmm(insn.op1_register()).is_some())
                    || insn.op1_kind() == OpKind::Memory)
        }
        _ => false,
    }
}

/// Peek up to 8 instructions starting at `target_rip` and return `true` if all
/// reachable paths strictly overwrite every arithmetic flag (`CF|PF|AF|ZF|SF|OF`)
/// before any flag read, memory access, boundary, terminator, or invalid/unliftable op.
fn successor_kills_arith_flags(
    base_rip: u64,
    bytes: &[u8],
    target_rip: u64,
    fast_fp: bool,
    is_boundary: &impl Fn(u64) -> bool,
) -> bool {
    let Some(end_rip) = base_rip.checked_add(bytes.len() as u64) else {
        return false;
    };
    if target_rip < base_rip || target_rip >= end_rip || is_boundary(target_rip) {
        return false;
    }
    let mut offset = (target_rip - base_rip) as usize;
    let mut cur_rip = target_rip;
    let mut decoder = Decoder::with_ip(64, &bytes[offset..], cur_rip, DecoderOptions::NONE);
    for step in 0..8 {
        if offset >= bytes.len() || !decoder.can_decode() {
            return false;
        }
        if step > 0 && is_boundary(cur_rip) {
            return false;
        }
        let insn = decoder.decode();
        if insn.is_invalid() {
            return false;
        }
        let len = insn.len();
        if len == 0 || offset + len > bytes.len() || !insn_is_liftable(&insn, fast_fp) {
            return false;
        }
        if insn_reads_flags(&insn) || insn_has_memory_operand(&insn) {
            return false;
        }
        if insn_writes_all_arith(&insn) {
            return true;
        }
        if insn_is_terminator(insn.mnemonic()) {
            return false;
        }
        offset += len;
        cur_rip = insn.next_ip();
    }
    false
}

#[derive(Copy, Clone, Debug, Default)]
struct FlagLiveness {
    lf_live: bool,
    cf_live: bool,
    nzcv_needed: bool,
}

/// Backward flag liveness pass over a decoded instruction slice.
/// Returns `FlagLiveness` after each instruction:
/// - `lf_live`: lazy `X64_LF_*` must be materialized (`exit_lf_live` at block exit, and
///   conservatively `true` before any memory operand).
/// - `cf_live`: `CF` specifically may be observed before being overwritten.
/// - `nzcv_needed`: a later instruction in the same block or a succeeding block reads `NZCV`.
fn compute_flag_liveness(insns: &[Instruction], exit_lf_live: bool) -> Vec<FlagLiveness> {
    let n = insns.len();
    let mut out = vec![FlagLiveness::default(); n];
    let mut lf_live = exit_lf_live;
    let mut cf_live = exit_lf_live;
    // Canonical NZCV must be valid at block exit whenever exit_lf_live is true.
    let mut nzcv_live = exit_lf_live;
    for i in (0..n).rev() {
        let insn = &insns[i];
        out[i] = FlagLiveness {
            lf_live,
            cf_live,
            nzcv_needed: nzcv_live,
        };
        if insn_writes_all_arith(insn) {
            lf_live = false;
            cf_live = false;
            nzcv_live = false;
        } else if matches!(insn.mnemonic(), M::Shl | M::Sal | M::Shr | M::Sar) {
            // Non-zero imm8 with count == 1 overwrites all 4 of N, Z, C, V.
            // count > 1 preserves V (OF), so keep nzcv_live unchanged.
            let is_cl = insn.op1_kind() == OpKind::Register && insn.op1_register() == R::CL;
            if is_cl {
                nzcv_live = false;
            } else if let Some(w) = op_width(insn, 0) {
                let mask = if w == Width::W64 { 63 } else { 31 };
                if (insn.immediate8() & mask) == 1 {
                    nzcv_live = false;
                }
            }
        } else if matches!(
            insn.mnemonic(),
            M::Ror | M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt
        ) {
            nzcv_live = false;
        }
        if matches!(insn.mnemonic(), M::Inc | M::Dec) && cf_live {
            // INC/DEC read old CF from NZCV when preserving CF for later readers/exits.
            nzcv_live = true;
        }
        if insn_reads_flags(insn) {
            lf_live = true;
            nzcv_live = true;
            if insn_reads_cf(insn) {
                cf_live = true;
            }
        }
        if insn_has_memory_operand(insn) {
            lf_live = true;
            cf_live = true;
        }
    }
    out
}

/// Reusable scratch buffers for [`lift_x64_block_with_scratch`] to eliminate
/// per-block heap allocations during lifting.
#[derive(Default)]
pub struct LiftScratch {
    insns: Vec<Instruction>,
    ops: Vec<WireOp>,
    sites: Vec<FaultSite>,
}

impl LiftScratch {
    pub fn new() -> Self {
        Self {
            insns: Vec::with_capacity(MAX_INSNS),
            ops: Vec::with_capacity(64),
            sites: Vec::with_capacity(16),
        }
    }
}

struct Emitter<'a> {
    ops: &'a mut Vec<WireOp>,
    sites: &'a mut Vec<FaultSite>,
    next_tmp: u8,
}

impl<'a> Emitter<'a> {
    fn new(ops: &'a mut Vec<WireOp>, sites: &'a mut Vec<FaultSite>) -> Self {
        ops.clear();
        sites.clear();
        Self {
            ops,
            sites,
            next_tmp: 0,
        }
    }

    #[inline]
    fn reset_tmps(&mut self) {
        self.next_tmp = 0;
    }

    #[inline]
    fn alloc_tmp(&mut self) -> RegId {
        let id = self.next_tmp;
        debug_assert!(id < 16, "x64 lifter ran out of tmp registers");
        self.next_tmp = id + 1;
        tmp_reg(id)
    }

    #[inline]
    fn push(&mut self, op: WireOp) {
        self.ops.push(op);
    }

    #[inline]
    fn record_fault(&mut self, guest_pc: u64, insns_before: u32) {
        self.sites.push(FaultSite {
            op_idx: self.ops.len() as u32,
            guest_pc,
            insns_before,
        });
    }

    #[inline]
    fn emit_mov_imm(&mut self, dst: RegId, imm: u64) {
        self.push(WireOp::MovImm { dst, imm });
    }

    #[inline]
    fn emit_mov_reg(&mut self, dst: RegId, src: RegId, is_64: bool) {
        if dst == src && is_64 {
            return;
        }
        self.push(WireOp::MovReg { dst, src, is_64 });
    }

    /// Write `src` into x86 GPR `dst` at width `w` (32-bit zero-extends, 8/16-bit preserves upper bits).
    #[inline]
    fn emit_write_gpr_sized(&mut self, dst: RegId, src: RegId, w: Width) {
        match w {
            Width::W64 => self.emit_mov_reg(dst, src, true),
            Width::W32 => self.emit_mov_reg(dst, src, false),
            Width::W16 => self.push(WireOp::Bfm {
                dst,
                src,
                immr: 0,
                imms: 15,
                is_64: true,
            }),
            Width::W8 => self.push(WireOp::Bfm {
                dst,
                src,
                immr: 0,
                imms: 7,
                is_64: true,
            }),
            Width::W128 => unreachable!(),
        }
    }

    /// Read x86 GPR `src` at width `w` into a fresh temp (zero-extended to 64 bits).
    #[inline]
    fn emit_read_gpr_sized(&mut self, src: RegId, w: Width) -> RegId {
        let t = self.alloc_tmp();
        match w {
            Width::W64 => self.emit_mov_reg(t, src, true),
            Width::W32 => self.emit_mov_reg(t, src, false),
            Width::W16 => self.push(WireOp::Zxt {
                dst: t,
                src,
                from: Width::W16,
                is_64: false,
            }),
            Width::W8 => self.push(WireOp::Zxt {
                dst: t,
                src,
                from: Width::W8,
                is_64: false,
            }),
            Width::W128 => unreachable!(),
        }
        t
    }

    /// Compute effective address `(base_reg, offset)` matching `Cpu64::address`.
    /// When `rsp_override` is `Some(r)`, any reference to `RSP` uses `r` instead
    /// (used for fault-atomic `POP [rsp+...]`).
    fn emit_ea(&mut self, insn: &Instruction, rsp_override: Option<RegId>) -> (RegId, i64) {
        let use_gs = insn.mnemonic() != M::Lea && insn.segment_prefix() == R::GS;
        let map_addr_reg = |r: R| -> RegId {
            let (id, _) = map_gpr(r).expect("validated addr reg");
            if id == RSP_REG {
                if let Some(ov) = rsp_override {
                    return ov;
                }
            }
            id
        };

        if insn.is_ip_rel_memory_operand() {
            let addr = insn.ip_rel_memory_address();
            if use_gs {
                let t = self.alloc_tmp();
                self.push(WireOp::ReadSysReg {
                    dst: t,
                    reg: SysReg::TpidrEl0,
                });
                return (t, addr as i64);
            }
            let t = self.alloc_tmp();
            self.emit_mov_imm(t, addr);
            return (t, 0);
        }

        let base_r = insn.memory_base();
        let idx_r = insn.memory_index();
        let scale = insn.memory_index_scale();
        let disp = insn.memory_displacement64();
        let addr32 = is_gpr32(base_r);

        // Simple `[base + disp]` without 32-bit truncation or GS prefix.
        if idx_r == R::None && !addr32 && !use_gs {
            if base_r == R::None {
                let t = self.alloc_tmp();
                self.emit_mov_imm(t, disp);
                return (t, 0);
            }
            return (map_addr_reg(base_r), disp as i64);
        }

        let mut acc: Option<RegId> = None;
        if base_r != R::None {
            let b = map_addr_reg(base_r);
            let t = self.alloc_tmp();
            self.emit_mov_reg(t, b, true);
            acc = Some(t);
        }
        if idx_r != R::None {
            let raw_idx = map_addr_reg(idx_r);
            let idx_val = if scale == 1 {
                raw_idx
            } else {
                let sh = self.alloc_tmp();
                self.emit_mov_imm(sh, scale.trailing_zeros() as u64);
                let scaled = self.alloc_tmp();
                self.push(WireOp::Lsl {
                    dst: scaled,
                    lhs: raw_idx,
                    rhs: sh,
                    is_64: true,
                });
                scaled
            };
            acc = Some(match acc {
                None => {
                    if idx_val == raw_idx {
                        let t = self.alloc_tmp();
                        self.emit_mov_reg(t, idx_val, true);
                        t
                    } else {
                        idx_val
                    }
                }
                Some(a) => {
                    self.push(WireOp::Add {
                        dst: a,
                        lhs: a,
                        rhs: idx_val,
                        is_64: true,
                    });
                    a
                }
            });
        }

        let ea = match acc {
            Some(a) => a,
            None => {
                let t = self.alloc_tmp();
                self.emit_mov_imm(t, disp);
                if addr32 {
                    self.push(WireOp::MovReg {
                        dst: t,
                        src: t,
                        is_64: false,
                    });
                }
                if use_gs {
                    let gs = self.alloc_tmp();
                    self.push(WireOp::ReadSysReg {
                        dst: gs,
                        reg: SysReg::TpidrEl0,
                    });
                    self.push(WireOp::Add {
                        dst: t,
                        lhs: t,
                        rhs: gs,
                        is_64: true,
                    });
                }
                return (t, 0);
            }
        };

        if addr32 {
            if disp != 0 {
                self.push(WireOp::AddImm {
                    dst: ea,
                    lhs: ea,
                    imm: disp,
                    is_64: true,
                });
            }
            self.push(WireOp::MovReg {
                dst: ea,
                src: ea,
                is_64: false,
            });
            if use_gs {
                let gs = self.alloc_tmp();
                self.push(WireOp::ReadSysReg {
                    dst: gs,
                    reg: SysReg::TpidrEl0,
                });
                self.push(WireOp::Add {
                    dst: ea,
                    lhs: ea,
                    rhs: gs,
                    is_64: true,
                });
            }
            return (ea, 0);
        }

        if use_gs {
            let gs = self.alloc_tmp();
            self.push(WireOp::ReadSysReg {
                dst: gs,
                reg: SysReg::TpidrEl0,
            });
            self.push(WireOp::Add {
                dst: ea,
                lhs: ea,
                rhs: gs,
                is_64: true,
            });
        }
        (ea, disp as i64)
    }

    #[inline]
    fn emit_ea_reg(&mut self, insn: &Instruction, rsp_override: Option<RegId>) -> RegId {
        let (base, offset) = self.emit_ea(insn, rsp_override);
        if offset == 0 {
            base
        } else {
            let t = self.alloc_tmp();
            self.push(WireOp::AddImm {
                dst: t,
                lhs: base,
                imm: offset as u64,
                is_64: true,
            });
            t
        }
    }

    #[inline]
    fn emit_load_ea(
        &mut self,
        insn: &Instruction,
        dst: RegId,
        w: Width,
        guest_pc: u64,
        insns_before: u32,
    ) {
        let use_gs = insn.mnemonic() != M::Lea && insn.segment_prefix() == R::GS;
        if insn.is_ip_rel_memory_operand() && !use_gs {
            self.record_fault(guest_pc, insns_before);
            self.push(WireOp::LoadAbs {
                dst,
                addr: insn.ip_rel_memory_address(),
                width: w,
                signed: false,
                is_64: true,
            });
            return;
        }
        let (addr, offset) = self.emit_ea(insn, None);
        self.record_fault(guest_pc, insns_before);
        self.push(WireOp::Load {
            dst,
            addr,
            offset,
            width: w,
        });
    }

    /// Emit reading operand `op` into a temp register (zero-extended to 64 bits).
    fn emit_read_operand(
        &mut self,
        insn: &Instruction,
        op: u32,
        w: Width,
        guest_pc: u64,
        insns_before: u32,
    ) -> RegId {
        match insn.op_kind(op) {
            OpKind::Register => {
                let (r, rw) = map_gpr(insn.op_register(op)).expect("validated gpr");
                self.emit_read_gpr_sized(r, rw)
            }
            OpKind::Memory => {
                let t = self.alloc_tmp();
                self.emit_load_ea(insn, t, w, guest_pc, insns_before);
                t
            }
            _ => {
                let imm = read_imm(insn, op).expect("validated imm") & width_mask(w);
                let t = self.alloc_tmp();
                self.emit_mov_imm(t, imm);
                t
            }
        }
    }

    /// Emit reading operand `op`, returning the architectural `RegId` directly for
    /// 32/64-bit GPR operands and a zero-extended scratch temp otherwise.
    fn emit_read_operand_direct(
        &mut self,
        insn: &Instruction,
        op: u32,
        w: Width,
        guest_pc: u64,
        insns_before: u32,
    ) -> RegId {
        match insn.op_kind(op) {
            OpKind::Register => {
                let (r, rw) = map_gpr(insn.op_register(op)).expect("validated gpr");
                if matches!(rw, Width::W32 | Width::W64) {
                    r
                } else {
                    self.emit_read_gpr_sized(r, rw)
                }
            }
            OpKind::Memory => {
                let t = self.alloc_tmp();
                self.emit_load_ea(insn, t, w, guest_pc, insns_before);
                t
            }
            _ => {
                let imm = read_imm(insn, op).expect("validated imm") & width_mask(w);
                let t = self.alloc_tmp();
                self.emit_mov_imm(t, imm);
                t
            }
        }
    }

    #[inline]
    fn emit_lazy_arith(&mut self, op_code: u64, a_reg: RegId, b_reg: RegId, res_reg: RegId) {
        self.push(WireOp::SetLazyFlags {
            op_code: op_code as u8,
            is_imm_b: false,
            a: a_reg,
            b: b_reg,
            res: res_reg,
            imm_b: 0,
        });
    }

    #[inline]
    fn emit_lazy_arith_imm(&mut self, op_code: u64, a_reg: RegId, b_imm: u64, res_reg: RegId) {
        self.push(WireOp::SetLazyFlags {
            op_code: op_code as u8,
            is_imm_b: true,
            a: a_reg,
            b: ZERO_REG,
            res: res_reg,
            imm_b: b_imm,
        });
    }

    #[inline]
    fn emit_lazy_logic(&mut self, op_code: u64, res_reg: RegId) {
        self.push(WireOp::SetLazyFlags {
            op_code: op_code as u8,
            is_imm_b: true,
            a: ZERO_REG,
            b: ZERO_REG,
            res: res_reg,
            imm_b: 0,
        });
    }

    /// Convert ARM64 `ADDS` flags in PSTATE `NZCV` (`N=SF, Z=ZF, C=CF, V=OF`)
    /// into canonical x86 `NZCV` (`N=SF, Z=ZF, C=!CF, V=OF`).
    fn emit_canonicalize_add_nzcv(&mut self) {
        let t_acc = self.alloc_tmp();
        let t_bit = self.alloc_tmp();
        let t_sh = self.alloc_tmp();
        self.emit_mov_imm(t_sh, 1);
        self.push(WireOp::Cset {
            dst: t_acc,
            cond: Cond::Mi,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_bit,
            cond: Cond::Eq,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_bit,
            cond: Cond::Cc,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_bit,
            cond: Cond::Vs,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        self.emit_mov_imm(t_sh, 28);
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::SetNzcv { src: t_acc });
    }

    /// Ensure current `NZCV` is canonical `(N=SF, Z=ZF, C=!CF, V=OF)` before
    /// reading preserved bits for partial-flag instructions (`IMUL`, `SHL/SHR/SAR`).
    #[inline]
    fn ensure_canonical_nzcv(&mut self, in_block_nzcv: &mut Option<FlagKind>) {
        if matches!(*in_block_nzcv, Some(FlagKind::Add64 | FlagKind::Add32)) {
            self.emit_canonicalize_add_nzcv();
            *in_block_nzcv = Some(FlagKind::Sub64);
        }
    }

    /// Emit exact canonical `NZCV` for 8/16-bit `ADD`/`SUB`/`CMP`/`XADD`/`CMPXCHG`/`NEG`.
    fn emit_canonical_nzcv_8_16(
        &mut self,
        is_sub: bool,
        w: Width,
        a_reg: RegId,
        b_reg: RegId,
        res_reg: RegId,
    ) {
        let bits = w.bits();
        let mask = width_mask(w);
        let t_a = self.alloc_tmp();
        let t_b = self.alloc_tmp();
        let t_r = self.alloc_tmp();
        let t_m = self.alloc_tmp();
        self.emit_mov_imm(t_m, mask);
        self.push(WireOp::And {
            dst: t_a,
            lhs: a_reg,
            rhs: t_m,
            is_64: false,
        });
        self.push(WireOp::And {
            dst: t_b,
            lhs: b_reg,
            rhs: t_m,
            is_64: false,
        });
        self.push(WireOp::And {
            dst: t_r,
            lhs: res_reg,
            rhs: t_m,
            is_64: false,
        });
        let t_sh = self.alloc_tmp();
        self.emit_mov_imm(t_sh, (bits - 1) as u64);
        let t_acc = self.alloc_tmp();
        self.push(WireOp::Lsr {
            dst: t_acc,
            lhs: t_r,
            rhs: t_sh,
            is_64: false,
        });
        let t_bit = self.alloc_tmp();
        let t_one = self.alloc_tmp();
        self.emit_mov_imm(t_one, 1);
        self.push(WireOp::Subs {
            dst: ZERO_REG,
            lhs: t_r,
            rhs: ZERO_REG,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_bit,
            cond: Cond::Eq,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        if is_sub {
            self.push(WireOp::Subs {
                dst: ZERO_REG,
                lhs: t_a,
                rhs: t_b,
                is_64: false,
            });
        } else {
            self.push(WireOp::Subs {
                dst: ZERO_REG,
                lhs: t_r,
                rhs: t_a,
                is_64: false,
            });
        }
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_bit,
            cond: Cond::Cs,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        // Reuse t_m for (a ^ b) and t_r for (a ^ r) — no longer needed after this.
        self.push(WireOp::Xor {
            dst: t_m,
            lhs: t_a,
            rhs: t_b,
            is_64: false,
        });
        self.push(WireOp::Xor {
            dst: t_r,
            lhs: t_a,
            rhs: t_r,
            is_64: false,
        });
        if is_sub {
            self.push(WireOp::And {
                dst: t_bit,
                lhs: t_m,
                rhs: t_r,
                is_64: false,
            });
        } else {
            self.push(WireOp::Bic {
                dst: t_bit,
                lhs: t_r,
                rhs: t_m,
                is_64: false,
            });
        }
        self.push(WireOp::Lsr {
            dst: t_bit,
            lhs: t_bit,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_bit,
            is_64: false,
        });
        self.emit_mov_imm(t_sh, 28);
        self.push(WireOp::Lsl {
            dst: t_acc,
            lhs: t_acc,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::SetNzcv { src: t_acc });
    }

    /// Emit exact canonical `NZCV` for 8/16-bit logical ops (`AND`/`OR`/`XOR`/`TEST`).
    fn emit_canonical_nzcv_8_16_logic(&mut self, w: Width, res_reg: RegId) {
        let t_s = self.alloc_tmp();
        self.push(WireOp::Sxt {
            dst: t_s,
            src: res_reg,
            from: w,
            is_64: false,
        });
        self.push(WireOp::Subs {
            dst: ZERO_REG,
            lhs: t_s,
            rhs: ZERO_REG,
            is_64: false,
        });
    }

    /// Pack canonical `NZCV` after `Adds`/`Subs` for `INC`/`DEC`, preserving `t_old_cf` (0 or 1).
    fn emit_canonical_nzcv_inc_dec(&mut self, t_old_cf: RegId) {
        let t_n = self.alloc_tmp();
        let t_z = self.alloc_tmp();
        let t_v = self.alloc_tmp();
        let t_one = self.alloc_tmp();
        self.emit_mov_imm(t_one, 1);
        self.push(WireOp::Cset {
            dst: t_n,
            cond: Cond::Mi,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_z,
            cond: Cond::Eq,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_v,
            cond: Cond::Vs,
            is_64: false,
        });
        let t_nc = self.alloc_tmp();
        self.push(WireOp::Xor {
            dst: t_nc,
            lhs: t_old_cf,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_z,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_nc,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_v,
            is_64: false,
        });
        self.emit_mov_imm(t_one, 28);
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::SetNzcv { src: t_n });
    }

    /// Update canonical `NZCV` bit 29 (`C = !CF`) and/or `X64_LF_OP` bits `7:6`
    /// (`CF` override: `1 => CF=0`, `2 => CF=1`) for `BT`/`BTS`/`BTR`/`BTC`,
    /// preserving all other flag bits (`PF`/`AF`/`ZF`/`SF`/`OF`).
    /// Caller must pass `t_cf` as a dedicated register that will not be clobbered by tmps
    /// (typically `tmp_reg(0)` with `self.next_tmp = 1`).
    fn emit_bt_flags(
        &mut self,
        t_cf: RegId,
        lf_live: bool,
        nzcv_needed: bool,
        in_block_nzcv: &mut Option<FlagKind>,
    ) {
        if nzcv_needed {
            self.ensure_canonical_nzcv(in_block_nzcv);
            let t_n = self.alloc_tmp();
            let t_z = self.alloc_tmp();
            let t_v = self.alloc_tmp();
            let t_one = self.alloc_tmp();
            self.emit_mov_imm(t_one, 1);
            self.push(WireOp::Cset {
                dst: t_n,
                cond: Cond::Mi,
                is_64: false,
            });
            self.push(WireOp::Cset {
                dst: t_z,
                cond: Cond::Eq,
                is_64: false,
            });
            self.push(WireOp::Cset {
                dst: t_v,
                cond: Cond::Vs,
                is_64: false,
            });
            let t_nc = self.alloc_tmp();
            self.push(WireOp::Xor {
                dst: t_nc,
                lhs: t_cf,
                rhs: t_one,
                is_64: false,
            });
            self.push(WireOp::Lsl {
                dst: t_n,
                lhs: t_n,
                rhs: t_one,
                is_64: false,
            });
            self.push(WireOp::Or {
                dst: t_n,
                lhs: t_n,
                rhs: t_z,
                is_64: false,
            });
            self.push(WireOp::Lsl {
                dst: t_n,
                lhs: t_n,
                rhs: t_one,
                is_64: false,
            });
            self.push(WireOp::Or {
                dst: t_n,
                lhs: t_n,
                rhs: t_nc,
                is_64: false,
            });
            self.push(WireOp::Lsl {
                dst: t_n,
                lhs: t_n,
                rhs: t_one,
                is_64: false,
            });
            self.push(WireOp::Or {
                dst: t_n,
                lhs: t_n,
                rhs: t_v,
                is_64: false,
            });
            self.emit_mov_imm(t_one, 28);
            self.push(WireOp::Lsl {
                dst: t_n,
                lhs: t_n,
                rhs: t_one,
                is_64: false,
            });
            self.push(WireOp::SetNzcv { src: t_n });
            *in_block_nzcv = Some(FlagKind::Sub64);
        } else {
            *in_block_nzcv = None;
        }
        if lf_live {
            let t_base = self.alloc_tmp();
            let t_mask = self.alloc_tmp();
            self.emit_mov_imm(t_mask, LF_OP_MASK);
            self.push(WireOp::And {
                dst: t_base,
                lhs: X64_LF_OP,
                rhs: t_mask,
                is_64: false,
            });
            let t_ov = self.alloc_tmp();
            self.push(WireOp::AddImm {
                dst: t_ov,
                lhs: t_cf,
                imm: 1,
                is_64: false,
            });
            self.emit_mov_imm(t_mask, LF_CF_OVERRIDE_SHIFT);
            self.push(WireOp::Lsl {
                dst: t_ov,
                lhs: t_ov,
                rhs: t_mask,
                is_64: false,
            });
            self.push(WireOp::Or {
                dst: X64_LF_OP,
                lhs: t_base,
                rhs: t_ov,
                is_64: false,
            });
        }
    }

    /// Emit exact canonical `NZCV` for non-zero imm8 `SHL`/`SAL`/`SHR`/`SAR` (8/16/32/64-bit).
    /// When `imm_cnt > 1`, preserves incoming canonical `V` (`OF`).
    fn emit_canonical_nzcv_shift(
        &mut self,
        m: M,
        bits: u32,
        old_a: RegId,
        imm_cnt: u64,
        res_reg: RegId,
        in_block_nzcv: &mut Option<FlagKind>,
    ) {
        let is_64 = bits == 64;
        let bits_u64 = bits as u64;
        let t_v = if imm_cnt > 1 {
            self.ensure_canonical_nzcv(in_block_nzcv);
            let tv = self.alloc_tmp();
            self.push(WireOp::Cset {
                dst: tv,
                cond: Cond::Vs,
                is_64: false,
            });
            Some(tv)
        } else {
            None
        };
        let t_sh = self.alloc_tmp();
        let t_one = self.alloc_tmp();
        self.emit_mov_imm(t_one, 1);
        // N = (res >> (bits - 1)) & 1
        self.emit_mov_imm(t_sh, bits_u64 - 1);
        let t_n = self.alloc_tmp();
        self.push(WireOp::Lsr {
            dst: t_n,
            lhs: res_reg,
            rhs: t_sh,
            is_64,
        });
        if bits < 32 {
            self.push(WireOp::And {
                dst: t_n,
                lhs: t_n,
                rhs: t_one,
                is_64: false,
            });
        }
        // Z = (res == 0) (caller ensures `res_reg` is zero-extended for 8/16-bit)
        self.push(WireOp::Subs {
            dst: ZERO_REG,
            lhs: res_reg,
            rhs: ZERO_REG,
            is_64,
        });
        let t_z = self.alloc_tmp();
        self.push(WireOp::Cset {
            dst: t_z,
            cond: Cond::Eq,
            is_64: false,
        });
        // CF from pre-shift `old_a` (matching Cpu64 for count >= bits)
        let t_c = self.alloc_tmp();
        let c_bit_pos = match m {
            M::Shl | M::Sal => {
                if imm_cnt <= bits_u64 {
                    Some(bits_u64 - imm_cnt)
                } else {
                    None
                }
            }
            M::Shr => {
                if imm_cnt <= bits_u64 {
                    Some(imm_cnt - 1)
                } else {
                    None
                }
            }
            _ => {
                if imm_cnt >= bits_u64 {
                    Some(bits_u64 - 1)
                } else {
                    Some(imm_cnt - 1)
                }
            }
        };
        if let Some(pos) = c_bit_pos {
            self.emit_mov_imm(t_sh, pos);
            self.push(WireOp::Lsr {
                dst: t_c,
                lhs: old_a,
                rhs: t_sh,
                is_64,
            });
            self.push(WireOp::And {
                dst: t_c,
                lhs: t_c,
                rhs: t_one,
                is_64: false,
            });
        } else {
            self.emit_mov_imm(t_c, 0);
        }
        // OF for count == 1
        let t_v_reg = match t_v {
            Some(tv) => tv,
            None => {
                let tv = self.alloc_tmp();
                match m {
                    M::Shl | M::Sal => {
                        self.push(WireOp::Xor {
                            dst: tv,
                            lhs: t_n,
                            rhs: t_c,
                            is_64: false,
                        });
                    }
                    M::Shr => {
                        self.emit_mov_imm(t_sh, bits_u64 - 1);
                        self.push(WireOp::Lsr {
                            dst: tv,
                            lhs: old_a,
                            rhs: t_sh,
                            is_64,
                        });
                        if bits < 32 {
                            self.push(WireOp::And {
                                dst: tv,
                                lhs: tv,
                                rhs: t_one,
                                is_64: false,
                            });
                        }
                    }
                    _ => {
                        self.emit_mov_imm(tv, 0);
                    }
                }
                tv
            }
        };
        // Pack: (N << 31) | (Z << 30) | ((!CF) << 29) | (V << 28)
        self.push(WireOp::Xor {
            dst: t_c,
            lhs: t_c,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_z,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_c,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_v_reg,
            is_64: false,
        });
        self.emit_mov_imm(t_sh, 28);
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_sh,
            is_64: false,
        });
        self.push(WireOp::SetNzcv { src: t_n });
    }

    /// Emit exact canonical `NZCV` for 2-op/3-op `IMUL` (32/64-bit).
    /// Preserves incoming canonical `N` (`SF`) and `Z` (`ZF`); sets `C = !ov, V = ov`.
    fn emit_canonical_nzcv_imul(
        &mut self,
        is_64: bool,
        a_reg: RegId,
        b_reg: RegId,
        res_reg: RegId,
        in_block_nzcv: &mut Option<FlagKind>,
    ) {
        self.ensure_canonical_nzcv(in_block_nzcv);
        let t_n = self.alloc_tmp();
        let t_z = self.alloc_tmp();
        self.push(WireOp::Cset {
            dst: t_n,
            cond: Cond::Mi,
            is_64: false,
        });
        self.push(WireOp::Cset {
            dst: t_z,
            cond: Cond::Eq,
            is_64: false,
        });
        let t_p = self.alloc_tmp();
        let t_s = self.alloc_tmp();
        if is_64 {
            self.push(WireOp::Smulh {
                dst: t_p,
                lhs: a_reg,
                rhs: b_reg,
            });
            let t_sh = self.alloc_tmp();
            self.emit_mov_imm(t_sh, 63);
            self.push(WireOp::Asr {
                dst: t_s,
                lhs: res_reg,
                rhs: t_sh,
                is_64: true,
            });
        } else {
            self.push(WireOp::Smaddl {
                dst: t_p,
                mul_a: a_reg,
                mul_b: b_reg,
                acc: ZERO_REG,
            });
            self.push(WireOp::Sxt {
                dst: t_s,
                src: t_p,
                from: Width::W32,
                is_64: true,
            });
        }
        self.push(WireOp::Subs {
            dst: ZERO_REG,
            lhs: t_p,
            rhs: t_s,
            is_64: true,
        });
        let t_ov = self.alloc_tmp();
        self.push(WireOp::Cset {
            dst: t_ov,
            cond: Cond::Ne,
            is_64: false,
        });
        let t_one = self.alloc_tmp();
        self.emit_mov_imm(t_one, 1);
        let t_nc = self.alloc_tmp();
        self.push(WireOp::Xor {
            dst: t_nc,
            lhs: t_ov,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_z,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_nc,
            is_64: false,
        });
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::Or {
            dst: t_n,
            lhs: t_n,
            rhs: t_ov,
            is_64: false,
        });
        self.emit_mov_imm(t_one, 28);
        self.push(WireOp::Lsl {
            dst: t_n,
            lhs: t_n,
            rhs: t_one,
            is_64: false,
        });
        self.push(WireOp::SetNzcv { src: t_n });
    }

    /// Emit one instruction. Returns:
    /// - `Ok(Some(term))` if this instruction terminated the block (may also consume `next_insn` if fused).
    /// - `Ok(None)` to continue with the next instruction.
    /// - `Err(())` if this instruction cannot be lifted under the current state (truncate block before it).
    #[allow(clippy::too_many_arguments)]
    fn emit_insn(
        &mut self,
        insn: &Instruction,
        next_insn: Option<&Instruction>,
        insns_before: u32,
        live: FlagLiveness,
        next_lf_live: bool,
        in_block_nzcv: &mut Option<FlagKind>,
    ) -> Result<Option<(BlockTerm, bool)>, ()> {
        let lf_live = live.lf_live;
        let nzcv_needed = live.nzcv_needed;
        self.reset_tmps();
        let m = insn.mnemonic();
        let guest_pc = insn.ip();

        match m {
            M::Nop
            | M::Endbr64
            | M::Pause
            | M::Prefetchw
            | M::Prefetcht0
            | M::Prefetcht1
            | M::Prefetcht2
            | M::Prefetchnta => Ok(None),

            M::Cdq => {
                let t_sh = self.alloc_tmp();
                self.emit_mov_imm(t_sh, 31);
                self.push(WireOp::Asr {
                    dst: RDX_REG,
                    lhs: RAX_REG,
                    rhs: t_sh,
                    is_64: false,
                });
                Ok(None)
            }
            M::Cqo => {
                let t_sh = self.alloc_tmp();
                self.emit_mov_imm(t_sh, 63);
                self.push(WireOp::Asr {
                    dst: RDX_REG,
                    lhs: RAX_REG,
                    rhs: t_sh,
                    is_64: true,
                });
                Ok(None)
            }

            M::Xchg => {
                let w = op_width(insn, 0).ok_or(())?;
                if insn.op0_kind() == OpKind::Register && insn.op1_kind() == OpKind::Register {
                    let (r0, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let (r1, _) = map_gpr(insn.op1_register()).ok_or(())?;
                    if r0 == r1 {
                        if w == Width::W32 {
                            self.emit_mov_reg(r0, r0, false);
                        }
                    } else {
                        let t0 = self.emit_read_gpr_sized(r0, w);
                        let t1 = self.emit_read_gpr_sized(r1, w);
                        self.emit_write_gpr_sized(r0, t1, w);
                        self.emit_write_gpr_sized(r1, t0, w);
                    }
                } else {
                    let reg_op = if insn.op0_kind() == OpKind::Memory { 1 } else { 0 };
                    let (r, _) = map_gpr(insn.op_register(reg_op)).ok_or(())?;
                    let ea_reg = self.emit_ea_reg(insn, None);
                    let t_val = self.emit_read_gpr_sized(r, w);
                    let t_old = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::AtomicRmw {
                        kind: AtomicRmwKind::Swp,
                        dst: t_old,
                        value: t_val,
                        addr: ea_reg,
                        width: w,
                    });
                    self.emit_write_gpr_sized(r, t_old, w);
                }
                Ok(None)
            }

            M::Xadd => {
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let (r_src, _) = map_gpr(insn.op1_register()).ok_or(())?;
                let (t_old, t_b) = if insn.op0_kind() == OpKind::Memory {
                    let ea_reg = self.emit_ea_reg(insn, None);
                    let t_b = self.emit_read_gpr_sized(r_src, w);
                    let t_old = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::AtomicRmw {
                        kind: AtomicRmwKind::Add,
                        dst: t_old,
                        value: t_b,
                        addr: ea_reg,
                        width: w,
                    });
                    self.emit_write_gpr_sized(r_src, t_old, w);
                    (t_old, t_b)
                } else {
                    let (r_dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let t_old = self.emit_read_gpr_sized(r_dst, w);
                    let t_b = self.emit_read_gpr_sized(r_src, w);
                    let t_sum = self.alloc_tmp();
                    self.push(WireOp::Add {
                        dst: t_sum,
                        lhs: t_old,
                        rhs: t_b,
                        is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                    });
                    // Match Cpu64::execute: write op0 first, then op1 (matters for xadd r, r).
                    self.emit_write_gpr_sized(r_dst, t_sum, w);
                    self.emit_write_gpr_sized(r_src, t_old, w);
                    (t_old, t_b)
                };
                let set_nzcv = nzcv_needed && matches!(w, Width::W32 | Width::W64);
                let set_nzcv_8_16 = nzcv_needed && matches!(w, Width::W8 | Width::W16);
                if lf_live || set_nzcv || set_nzcv_8_16 {
                    let t_sum = self.alloc_tmp();
                    if set_nzcv {
                        self.push(WireOp::Adds {
                            dst: t_sum,
                            lhs: t_old,
                            rhs: t_b,
                            is_64,
                        });
                        *in_block_nzcv = FlagKind::from_add_sub(false, w.bits());
                    } else {
                        self.push(WireOp::Add {
                            dst: t_sum,
                            lhs: t_old,
                            rhs: t_b,
                            is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                        });
                        if set_nzcv_8_16 {
                            self.emit_canonical_nzcv_8_16(false, w, t_old, t_b, t_sum);
                            *in_block_nzcv = Some(FlagKind::Sub64);
                        } else {
                            *in_block_nzcv = None;
                        }
                    }
                    if lf_live {
                        self.emit_lazy_arith(lf_code_add(w), t_old, t_b, t_sum);
                    }
                } else {
                    *in_block_nzcv = None;
                }
                Ok(None)
            }

            M::Cmpxchg => {
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let (r_src, _) = map_gpr(insn.op1_register()).ok_or(())?;
                let t_exp = self.emit_read_gpr_sized(RAX_REG, w);
                let t_des = self.emit_read_gpr_sized(r_src, w);
                let t_old = self.alloc_tmp();
                let t_sub = self.alloc_tmp();
                if insn.op0_kind() == OpKind::Memory {
                    let ea_reg = self.emit_ea_reg(insn, None);
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::AtomicCas {
                        dst: t_old,
                        expected: t_exp,
                        desired: t_des,
                        addr: ea_reg,
                        width: w,
                    });
                    self.push(WireOp::Subs {
                        dst: t_sub,
                        lhs: t_exp,
                        rhs: t_old,
                        is_64,
                    });
                } else {
                    let (r_dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let cur = self.emit_read_gpr_sized(r_dst, w);
                    self.emit_mov_reg(t_old, cur, true);
                    self.push(WireOp::Subs {
                        dst: t_sub,
                        lhs: t_exp,
                        rhs: t_old,
                        is_64,
                    });
                    let t_dst_new = self.alloc_tmp();
                    self.push(WireOp::Csel {
                        dst: t_dst_new,
                        cond: Cond::Eq,
                        when_true: t_des,
                        when_false: t_old,
                        is_64: true,
                    });
                    self.emit_write_gpr_sized(r_dst, t_dst_new, w);
                }
                // On mismatch: RAX receives old value (W32 zero-extends, W8/W16 preserve upper bits).
                // On match: RAX is unchanged (even for W32, upper 32 bits are preserved!).
                if matches!(w, Width::W8 | Width::W16) {
                    let t_merged = self.alloc_tmp();
                    self.emit_mov_reg(t_merged, RAX_REG, true);
                    self.push(WireOp::Bfm {
                        dst: t_merged,
                        src: t_old,
                        immr: 0,
                        imms: if w == Width::W8 { 7 } else { 15 },
                        is_64: true,
                    });
                    self.push(WireOp::Csel {
                        dst: RAX_REG,
                        cond: Cond::Eq,
                        when_true: RAX_REG,
                        when_false: t_merged,
                        is_64: true,
                    });
                } else {
                    self.push(WireOp::Csel {
                        dst: RAX_REG,
                        cond: Cond::Eq,
                        when_true: RAX_REG,
                        when_false: t_old,
                        is_64: true,
                    });
                }
                if lf_live {
                    self.emit_lazy_arith(lf_code_sub(w), t_exp, t_old, t_sub);
                }
                if nzcv_needed && matches!(w, Width::W8 | Width::W16) {
                    self.emit_canonical_nzcv_8_16(true, w, t_exp, t_old, t_sub);
                    *in_block_nzcv = Some(FlagKind::Sub64);
                } else {
                    *in_block_nzcv = FlagKind::from_add_sub(true, w.bits());
                }
                Ok(None)
            }

            M::Bts | M::Btr | M::Btc | M::Bt => {
                // Bit test/modify instructions only update CF, preserving PF/AF/ZF/SF/OF.
                // When flags are live, update canonical NZCV bit 29 and X64_LF_OP bits 7:6.
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let bit_mask = if is_64 { 63u64 } else { 31u64 };
                let need_cf = lf_live || nzcv_needed;
                if insn.op0_kind() == OpKind::Memory {
                    let ea_base = self.emit_ea_reg(insn, None);
                    let (ea_reg, t_val, t_bit) = if insn.op1_kind() == OpKind::Register {
                        let (idx_r, _) = map_gpr(insn.op1_register()).ok_or(())?;
                        let t_ea = self.alloc_tmp();
                        let t_work = self.alloc_tmp();
                        let t_sh = self.alloc_tmp();
                        if is_64 {
                            self.emit_mov_reg(t_work, idx_r, true);
                        } else {
                            self.push(WireOp::Sxt {
                                dst: t_work,
                                src: idx_r,
                                from: Width::W32,
                                is_64: true,
                            });
                        }
                        self.emit_mov_imm(t_sh, if is_64 { 6 } else { 5 });
                        self.push(WireOp::Asr {
                            dst: t_work,
                            lhs: t_work,
                            rhs: t_sh,
                            is_64: true,
                        });
                        self.emit_mov_imm(t_sh, if is_64 { 3 } else { 2 });
                        self.push(WireOp::Lsl {
                            dst: t_work,
                            lhs: t_work,
                            rhs: t_sh,
                            is_64: true,
                        });
                        self.push(WireOp::Add {
                            dst: t_ea,
                            lhs: ea_base,
                            rhs: t_work,
                            is_64: true,
                        });
                        let t_bit = if m == M::Bt && !need_cf {
                            ZERO_REG
                        } else {
                            let tb = self.alloc_tmp();
                            self.emit_mov_imm(t_sh, bit_mask);
                            self.push(WireOp::And {
                                dst: tb,
                                lhs: idx_r,
                                rhs: t_sh,
                                is_64,
                            });
                            tb
                        };
                        let t_val = if m == M::Bt {
                            ZERO_REG
                        } else {
                            self.emit_mov_imm(t_sh, 1);
                            self.push(WireOp::Lsl {
                                dst: t_work,
                                lhs: t_sh,
                                rhs: t_bit,
                                is_64,
                            });
                            if m == M::Btr {
                                self.push(WireOp::Eon {
                                    dst: t_work,
                                    lhs: ZERO_REG,
                                    rhs: t_work,
                                    is_64,
                                });
                            }
                            t_work
                        };
                        (t_ea, t_val, t_bit)
                    } else {
                        let bit = (insn.immediate8() as u64) & bit_mask;
                        let t_bit = if need_cf {
                            let tb = self.alloc_tmp();
                            self.emit_mov_imm(tb, bit);
                            tb
                        } else {
                            ZERO_REG
                        };
                        let t_val = if m == M::Bt {
                            ZERO_REG
                        } else {
                            let mask_val = 1u64 << bit;
                            let val = if m == M::Btr {
                                (!mask_val) & width_mask(w)
                            } else {
                                mask_val
                            };
                            let t_v = self.alloc_tmp();
                            self.emit_mov_imm(t_v, val);
                            t_v
                        };
                        (ea_base, t_val, t_bit)
                    };
                    let t_old = if need_cf || m == M::Bt {
                        self.alloc_tmp()
                    } else {
                        ZERO_REG
                    };
                    self.record_fault(guest_pc, insns_before);
                    if m == M::Bt {
                        self.push(WireOp::Load {
                            dst: t_old,
                            addr: ea_reg,
                            offset: 0,
                            width: w,
                        });
                    } else {
                        let kind = match m {
                            M::Bts => AtomicRmwKind::Or,
                            M::Btr => AtomicRmwKind::And,
                            M::Btc => AtomicRmwKind::Xor,
                            _ => unreachable!(),
                        };
                        self.push(WireOp::AtomicRmw {
                            kind,
                            dst: t_old,
                            value: t_val,
                            addr: ea_reg,
                            width: w,
                        });
                    }
                    if need_cf {
                        self.push(WireOp::Lsr {
                            dst: t_old,
                            lhs: t_old,
                            rhs: t_bit,
                            is_64,
                        });
                        let t_one = self.alloc_tmp();
                        self.emit_mov_imm(t_one, 1);
                        self.push(WireOp::And {
                            dst: tmp_reg(0),
                            lhs: t_old,
                            rhs: t_one,
                            is_64: false,
                        });
                        self.next_tmp = 1;
                        self.emit_bt_flags(tmp_reg(0), lf_live, nzcv_needed, in_block_nzcv);
                    } else {
                        *in_block_nzcv = None;
                    }
                } else {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let t_bit = if insn.op1_kind() == OpKind::Register {
                        let (idx_r, _) = map_gpr(insn.op1_register()).ok_or(())?;
                        let tb = self.alloc_tmp();
                        let t_sh = self.alloc_tmp();
                        self.emit_mov_imm(t_sh, bit_mask);
                        self.push(WireOp::And {
                            dst: tb,
                            lhs: idx_r,
                            rhs: t_sh,
                            is_64,
                        });
                        tb
                    } else {
                        let bit = (insn.immediate8() as u64) & bit_mask;
                        let tb = self.alloc_tmp();
                        self.emit_mov_imm(tb, bit);
                        tb
                    };
                    // Extract old bit BEFORE mutating dst (handles `bts rax, rax`).
                    let t_cf = if need_cf {
                        let tc = self.alloc_tmp();
                        let t_one = self.alloc_tmp();
                        self.push(WireOp::Lsr {
                            dst: tc,
                            lhs: dst,
                            rhs: t_bit,
                            is_64,
                        });
                        self.emit_mov_imm(t_one, 1);
                        self.push(WireOp::And {
                            dst: tc,
                            lhs: tc,
                            rhs: t_one,
                            is_64: false,
                        });
                        Some(tc)
                    } else {
                        None
                    };
                    if m != M::Bt {
                        let t_mask = self.alloc_tmp();
                        if insn.op1_kind() == OpKind::Register {
                            let t_one = self.alloc_tmp();
                            self.emit_mov_imm(t_one, 1);
                            self.push(WireOp::Lsl {
                                dst: t_mask,
                                lhs: t_one,
                                rhs: t_bit,
                                is_64,
                            });
                        } else {
                            let bit = (insn.immediate8() as u64) & bit_mask;
                            self.emit_mov_imm(t_mask, 1u64 << bit);
                        }
                        match m {
                            M::Bts => self.push(WireOp::Or {
                                dst,
                                lhs: dst,
                                rhs: t_mask,
                                is_64,
                            }),
                            M::Btr => self.push(WireOp::Bic {
                                dst,
                                lhs: dst,
                                rhs: t_mask,
                                is_64,
                            }),
                            M::Btc => self.push(WireOp::Xor {
                                dst,
                                lhs: dst,
                                rhs: t_mask,
                                is_64,
                            }),
                            _ => unreachable!(),
                        }
                    }
                    if let Some(tc) = t_cf {
                        self.emit_mov_reg(tmp_reg(0), tc, false);
                        self.next_tmp = 1;
                        self.emit_bt_flags(tmp_reg(0), lf_live, nzcv_needed, in_block_nzcv);
                    } else {
                        *in_block_nzcv = None;
                    }
                }
                Ok(None)
            }

            M::Cdqe => {
                self.push(WireOp::Sxt {
                    dst: RAX_REG,
                    src: RAX_REG,
                    from: Width::W32,
                    is_64: true,
                });
                Ok(None)
            }
            M::Cwde => {
                self.push(WireOp::Sxt {
                    dst: RAX_REG,
                    src: RAX_REG,
                    from: Width::W16,
                    is_64: false,
                });
                Ok(None)
            }
            M::Bswap => {
                let (r, w) = map_gpr(insn.op0_register()).ok_or(())?;
                let is_64 = w == Width::W64;
                self.push(WireOp::Rev {
                    dst: r,
                    src: r,
                    kind: if is_64 { Width::W64 } else { Width::W32 },
                    is_64,
                });
                Ok(None)
            }

            M::Bsf | M::Bsr | M::Tzcnt | M::Lzcnt => {
                // BSF/BSR modify ZF (rest undef); TZCNT/LZCNT modify CF/ZF (rest undef).
                // Lift strictly when flags are dead.
                if lf_live {
                    return Err(());
                }
                let (dst, w) = map_gpr(insn.op0_register()).ok_or(())?;
                let is_64 = w == Width::W64;
                let t_src = self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before);
                match m {
                    M::Tzcnt => {
                        let t_r = self.alloc_tmp();
                        self.push(WireOp::Rbit {
                            dst: t_r,
                            src: t_src,
                            is_64,
                        });
                        self.push(WireOp::Clz {
                            dst,
                            src: t_r,
                            is_64,
                        });
                    }
                    M::Lzcnt => {
                        self.push(WireOp::Clz {
                            dst,
                            src: t_src,
                            is_64,
                        });
                    }
                    M::Bsf | M::Bsr => {
                        let t_idx = self.alloc_tmp();
                        if m == M::Bsf {
                            let t_r = self.alloc_tmp();
                            self.push(WireOp::Rbit {
                                dst: t_r,
                                src: t_src,
                                is_64,
                            });
                            self.push(WireOp::Clz {
                                dst: t_idx,
                                src: t_r,
                                is_64,
                            });
                        } else {
                            let t_clz = self.alloc_tmp();
                            self.push(WireOp::Clz {
                                dst: t_clz,
                                src: t_src,
                                is_64,
                            });
                            let t_max = self.alloc_tmp();
                            self.emit_mov_imm(t_max, if is_64 { 63 } else { 31 });
                            self.push(WireOp::Sub {
                                dst: t_idx,
                                lhs: t_max,
                                rhs: t_clz,
                                is_64,
                            });
                        }
                        // x86 BSF/BSR preserve `dst` unchanged when `src == 0`
                        // (including upper 32 bits for 32-bit operand width!).
                        self.push(WireOp::Ands {
                            dst: ZERO_REG,
                            lhs: t_src,
                            rhs: t_src,
                            is_64,
                        });
                        self.push(WireOp::Csel {
                            dst,
                            cond: Cond::Ne,
                            when_true: t_idx,
                            when_false: dst,
                            is_64: true,
                        });
                    }
                    _ => unreachable!(),
                }
                *in_block_nzcv = None;
                Ok(None)
            }

            M::Mov => {
                let w = op_width(insn, 0).ok_or(())?;
                if insn.op0_kind() == OpKind::Register {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    match insn.op1_kind() {
                        OpKind::Register => {
                            let (src, _) = map_gpr(insn.op1_register()).ok_or(())?;
                            self.emit_write_gpr_sized(dst, src, w);
                        }
                        OpKind::Memory => {
                            if matches!(w, Width::W32 | Width::W64) {
                                self.emit_load_ea(insn, dst, w, guest_pc, insns_before);
                            } else {
                                let t = self.alloc_tmp();
                                self.emit_load_ea(insn, t, w, guest_pc, insns_before);
                                self.emit_write_gpr_sized(dst, t, w);
                            }
                        }
                        _ => {
                            let imm = read_imm(insn, 1).ok_or(())? & width_mask(w);
                            if matches!(w, Width::W32 | Width::W64) {
                                self.emit_mov_imm(dst, imm);
                            } else {
                                let t = self.alloc_tmp();
                                self.emit_mov_imm(t, imm);
                                self.emit_write_gpr_sized(dst, t, w);
                            }
                        }
                    }
                } else {
                    // Store to memory.
                    let src = match insn.op1_kind() {
                        OpKind::Register => map_gpr(insn.op1_register()).ok_or(())?.0,
                        _ => {
                            let imm = read_imm(insn, 1).ok_or(())? & width_mask(w);
                            let t = self.alloc_tmp();
                            self.emit_mov_imm(t, imm);
                            t
                        }
                    };
                    let (addr, offset) = self.emit_ea(insn, None);
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src,
                        addr,
                        offset,
                        width: w,
                    });
                }
                Ok(None)
            }

            M::Movzx | M::Movsx | M::Movsxd => {
                let (dst, dst_w) = map_gpr(insn.op0_register()).ok_or(())?;
                let src_w = op_width(insn, 1).ok_or(())?;
                let signed = m != M::Movzx;
                let dst_is_64 = dst_w == Width::W64;
                let val = if insn.op1_kind() == OpKind::Memory {
                    let t = self.alloc_tmp();
                    let use_gs = insn.segment_prefix() == R::GS;
                    if insn.is_ip_rel_memory_operand() && !use_gs {
                        self.record_fault(guest_pc, insns_before);
                        self.push(WireOp::LoadAbs {
                            dst: t,
                            addr: insn.ip_rel_memory_address(),
                            width: src_w,
                            signed,
                            is_64: dst_is_64,
                        });
                    } else {
                        let (addr, offset) = self.emit_ea(insn, None);
                        self.record_fault(guest_pc, insns_before);
                        if signed {
                            self.push(WireOp::LoadSigned {
                                dst: t,
                                addr,
                                offset,
                                width: src_w,
                                is_64: dst_is_64,
                            });
                        } else {
                            self.push(WireOp::Load {
                                dst: t,
                                addr,
                                offset,
                                width: src_w,
                            });
                        }
                    }
                    t
                } else {
                    let (src, _) = map_gpr(insn.op1_register()).ok_or(())?;
                    let t = self.alloc_tmp();
                    if signed {
                        self.push(WireOp::Sxt {
                            dst: t,
                            src,
                            from: src_w,
                            is_64: dst_is_64,
                        });
                    } else {
                        self.push(WireOp::Zxt {
                            dst: t,
                            src,
                            from: src_w,
                            is_64: dst_is_64,
                        });
                    }
                    t
                };
                self.emit_write_gpr_sized(dst, val, dst_w);
                Ok(None)
            }

            M::Lea => {
                let (dst, dst_w) = map_gpr(insn.op0_register()).ok_or(())?;
                let (base, offset) = self.emit_ea(insn, None);
                let val = if offset == 0 {
                    base
                } else {
                    let t = self.alloc_tmp();
                    self.push(WireOp::AddImm {
                        dst: t,
                        lhs: base,
                        imm: offset as u64,
                        is_64: true,
                    });
                    t
                };
                self.emit_write_gpr_sized(dst, val, dst_w);
                Ok(None)
            }

            M::Push => {
                let val = match insn.op0_kind() {
                    OpKind::Register => {
                        let (r, _) = map_gpr(insn.op0_register()).ok_or(())?;
                        r
                    }
                    OpKind::Memory => {
                        let t = self.alloc_tmp();
                        self.emit_load_ea(insn, t, Width::W64, guest_pc, insns_before);
                        t
                    }
                    _ => {
                        let imm = read_imm(insn, 0).ok_or(())?;
                        let t = self.alloc_tmp();
                        self.emit_mov_imm(t, imm);
                        t
                    }
                };
                let t_sp = self.alloc_tmp();
                self.push(WireOp::SubImm {
                    dst: t_sp,
                    lhs: RSP_REG,
                    imm: 8,
                    is_64: true,
                });
                // Store old `val` (handles `PUSH RSP`!) BEFORE mutating `RSP`.
                self.record_fault(guest_pc, insns_before);
                self.push(WireOp::Store {
                    src: val,
                    addr: t_sp,
                    offset: 0,
                    width: Width::W64,
                });
                self.emit_mov_reg(RSP_REG, t_sp, true);
                Ok(None)
            }

            M::Pop => {
                let t_val = self.alloc_tmp();
                self.record_fault(guest_pc, insns_before);
                self.push(WireOp::Load {
                    dst: t_val,
                    addr: RSP_REG,
                    offset: 0,
                    width: Width::W64,
                });
                let t_sp = self.alloc_tmp();
                self.push(WireOp::AddImm {
                    dst: t_sp,
                    lhs: RSP_REG,
                    imm: 8,
                    is_64: true,
                });
                if insn.op0_kind() == OpKind::Register {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    if dst == RSP_REG {
                        self.emit_mov_reg(RSP_REG, t_val, true);
                    } else {
                        self.emit_mov_reg(RSP_REG, t_sp, true);
                        self.emit_mov_reg(dst, t_val, true);
                    }
                } else {
                    // Per x86-64: effective address sees post-increment RSP; commit RSP only after store succeeds.
                    let (addr, offset) = self.emit_ea(insn, Some(t_sp));
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_val,
                        addr,
                        offset,
                        width: Width::W64,
                    });
                    self.emit_mov_reg(RSP_REG, t_sp, true);
                }
                Ok(None)
            }

            M::Add | M::Sub | M::Cmp => {
                let w = op_width(insn, 0).ok_or(())?;
                let bits = w.bits();
                let is_64 = w == Width::W64;
                let is_sub = m != M::Add;
                let is_cmp = m == M::Cmp;
                let op_code = if is_sub {
                    lf_code_sub(w)
                } else {
                    lf_code_add(w)
                };

                if insn.has_lock_prefix() {
                    if is_sub || !matches!(w, Width::W32 | Width::W64) {
                        return Err(());
                    }
                    let ea_reg = self.emit_ea_reg(insn, None);
                    let rhs_is_imm = !matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory);
                    let rhs_imm = if rhs_is_imm {
                        read_imm(insn, 1).ok_or(())? & width_mask(w)
                    } else {
                        0
                    };
                    let t_b = if rhs_is_imm {
                        let tr = self.alloc_tmp();
                        self.emit_mov_imm(tr, rhs_imm);
                        tr
                    } else {
                        self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before)
                    };
                    let t_old = if lf_live || nzcv_needed {
                        self.alloc_tmp()
                    } else {
                        ZERO_REG
                    };
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::AtomicRmw {
                        kind: AtomicRmwKind::Add,
                        dst: t_old,
                        value: t_b,
                        addr: ea_reg,
                        width: w,
                    });
                    if lf_live || nzcv_needed {
                        let t_res = self.alloc_tmp();
                        if nzcv_needed {
                            self.push(WireOp::Adds {
                                dst: t_res,
                                lhs: t_old,
                                rhs: t_b,
                                is_64,
                            });
                            *in_block_nzcv = FlagKind::from_add_sub(false, bits);
                        } else {
                            self.push(WireOp::Add {
                                dst: t_res,
                                lhs: t_old,
                                rhs: t_b,
                                is_64,
                            });
                            *in_block_nzcv = None;
                        }
                        if lf_live {
                            if rhs_is_imm {
                                self.emit_lazy_arith_imm(op_code, t_old, rhs_imm, t_res);
                            } else {
                                self.emit_lazy_arith(op_code, t_old, t_b, t_res);
                            }
                        }
                    } else {
                        *in_block_nzcv = None;
                    }
                    return Ok(None);
                }

                // Check fused CMP + Jcc immediately.
                if is_cmp {
                    if let Some(next) = next_insn {
                        if let Some(c) = jcc_cond(next.mnemonic()) {
                            return self.emit_fused_cmp_jcc(
                                insn,
                                next,
                                w,
                                c,
                                guest_pc,
                                insns_before,
                                next_lf_live,
                            );
                        }
                    }
                }

                let dst_mem = !is_cmp && insn.op0_kind() == OpKind::Memory;

                // Fuse `ADD/SUB reg32/64, imm/reg/mem` + `JE/JNE` -> `BlockTerm::BranchZero`.
                if !is_cmp && !dst_mem && matches!(w, Width::W32 | Width::W64) {
                    if let Some(next) = next_insn {
                        if matches!(next.mnemonic(), M::Je | M::Jne) {
                            let (dst_reg, _) = map_gpr(insn.op0_register()).ok_or(())?;
                            let nonzero = next.mnemonic() == M::Jne;
                            let target = next.near_branch64();
                            let fallthrough = next.next_ip();
                            let rhs_is_imm =
                                !matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory);
                            let rhs_imm = if rhs_is_imm {
                                read_imm(insn, 1).ok_or(())? & width_mask(w)
                            } else {
                                0
                            };
                            // Load any memory op1 FIRST for fault atomicity.
                            let t_b = if rhs_is_imm {
                                None
                            } else {
                                Some(self.emit_read_operand_direct(
                                    insn,
                                    1,
                                    w,
                                    guest_pc,
                                    insns_before,
                                ))
                            };
                            let saved_a = if next_lf_live {
                                let t_old = self.alloc_tmp();
                                self.emit_mov_reg(t_old, dst_reg, true);
                                Some(t_old)
                            } else {
                                None
                            };
                            if next_lf_live {
                                let rhs_reg = match t_b {
                                    Some(rb) => rb,
                                    None => {
                                        let tr = self.alloc_tmp();
                                        self.emit_mov_imm(tr, rhs_imm);
                                        tr
                                    }
                                };
                                if is_sub {
                                    self.push(WireOp::Subs {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        rhs: rhs_reg,
                                        is_64,
                                    });
                                } else {
                                    self.push(WireOp::Adds {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        rhs: rhs_reg,
                                        is_64,
                                    });
                                    self.emit_canonicalize_add_nzcv();
                                }
                            } else {
                                match (is_sub, t_b) {
                                    (true, Some(rb)) => self.push(WireOp::Sub {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        rhs: rb,
                                        is_64,
                                    }),
                                    (true, None) => self.push(WireOp::SubImm {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        imm: rhs_imm,
                                        is_64,
                                    }),
                                    (false, Some(rb)) => self.push(WireOp::Add {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        rhs: rb,
                                        is_64,
                                    }),
                                    (false, None) => self.push(WireOp::AddImm {
                                        dst: dst_reg,
                                        lhs: dst_reg,
                                        imm: rhs_imm,
                                        is_64,
                                    }),
                                }
                            }
                            if let Some(t_old) = saved_a {
                                match t_b {
                                    Some(rb) => {
                                        let b_reg = if rb == dst_reg { t_old } else { rb };
                                        self.emit_lazy_arith(op_code, t_old, b_reg, dst_reg);
                                    }
                                    None => {
                                        self.emit_lazy_arith_imm(op_code, t_old, rhs_imm, dst_reg);
                                    }
                                }
                            }
                            *in_block_nzcv = if next_lf_live {
                                Some(FlagKind::Sub64)
                            } else {
                                None
                            };
                            return Ok(Some((
                                BlockTerm::BranchZero {
                                    reg: dst_reg,
                                    is_64,
                                    nonzero,
                                    target,
                                    fallthrough,
                                },
                                true,
                            )));
                        }
                    }

                    // Zero-copy direct GPR dest for 32/64-bit ADD/SUB.
                    let (dst_reg, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let rhs_is_imm = !matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory);
                    let rhs_imm = if rhs_is_imm {
                        read_imm(insn, 1).ok_or(())? & width_mask(w)
                    } else {
                        0
                    };
                    // Load any memory op1 FIRST for fault atomicity.
                    let t_b = if rhs_is_imm {
                        None
                    } else {
                        Some(self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before))
                    };
                    let saved_a = if lf_live {
                        let t_old = self.alloc_tmp();
                        self.emit_mov_reg(t_old, dst_reg, true);
                        Some(t_old)
                    } else {
                        None
                    };
                    let set_nzcv = nzcv_needed;
                    if set_nzcv {
                        let rhs_reg = match t_b {
                            Some(r) => r,
                            None => {
                                let tr = self.alloc_tmp();
                                self.emit_mov_imm(tr, rhs_imm);
                                tr
                            }
                        };
                        if is_sub {
                            self.push(WireOp::Subs {
                                dst: dst_reg,
                                lhs: dst_reg,
                                rhs: rhs_reg,
                                is_64,
                            });
                        } else {
                            self.push(WireOp::Adds {
                                dst: dst_reg,
                                lhs: dst_reg,
                                rhs: rhs_reg,
                                is_64,
                            });
                        }
                        *in_block_nzcv = FlagKind::from_add_sub(is_sub, bits);
                    } else {
                        match (is_sub, t_b) {
                            (true, Some(rb)) => self.push(WireOp::Sub {
                                dst: dst_reg,
                                lhs: dst_reg,
                                rhs: rb,
                                is_64,
                            }),
                            (true, None) => self.push(WireOp::SubImm {
                                dst: dst_reg,
                                lhs: dst_reg,
                                imm: rhs_imm,
                                is_64,
                            }),
                            (false, Some(rb)) => self.push(WireOp::Add {
                                dst: dst_reg,
                                lhs: dst_reg,
                                rhs: rb,
                                is_64,
                            }),
                            (false, None) => self.push(WireOp::AddImm {
                                dst: dst_reg,
                                lhs: dst_reg,
                                imm: rhs_imm,
                                is_64,
                            }),
                        }
                        *in_block_nzcv = None;
                    }
                    if let Some(t_old) = saved_a {
                        match t_b {
                            Some(rb) => {
                                let b_reg = if rb == dst_reg { t_old } else { rb };
                                self.emit_lazy_arith(op_code, t_old, b_reg, dst_reg);
                            }
                            None => {
                                self.emit_lazy_arith_imm(op_code, t_old, rhs_imm, dst_reg);
                            }
                        }
                    }
                    return Ok(None);
                }

                let (mem_addr, mem_off) = if dst_mem {
                    let (a, o) = self.emit_ea(insn, None);
                    (Some(a), o)
                } else {
                    (None, 0)
                };

                let t_a = if dst_mem {
                    let t = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                    t
                } else {
                    self.emit_read_operand_direct(insn, 0, w, guest_pc, insns_before)
                };

                let rhs_is_imm = !matches!(insn.op1_kind(), OpKind::Register | OpKind::Memory);
                let rhs_imm = if rhs_is_imm {
                    read_imm(insn, 1).ok_or(())? & width_mask(w)
                } else {
                    0
                };
                let t_b = if rhs_is_imm {
                    None
                } else {
                    Some(self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before))
                };

                let set_nzcv = nzcv_needed && matches!(w, Width::W32 | Width::W64);
                let set_nzcv_8_16 = nzcv_needed && matches!(w, Width::W8 | Width::W16);
                let t_res = self.alloc_tmp();
                if set_nzcv {
                    let rhs_reg = match t_b {
                        Some(r) => r,
                        None => {
                            let tr = self.alloc_tmp();
                            self.emit_mov_imm(tr, rhs_imm);
                            tr
                        }
                    };
                    if is_sub {
                        self.push(WireOp::Subs {
                            dst: t_res,
                            lhs: t_a,
                            rhs: rhs_reg,
                            is_64,
                        });
                    } else {
                        self.push(WireOp::Adds {
                            dst: t_res,
                            lhs: t_a,
                            rhs: rhs_reg,
                            is_64,
                        });
                    }
                    *in_block_nzcv = FlagKind::from_add_sub(is_sub, bits);
                } else {
                    match (is_sub, t_b) {
                        (true, Some(rb)) => self.push(WireOp::Sub {
                            dst: t_res,
                            lhs: t_a,
                            rhs: rb,
                            is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                        }),
                        (true, None) => self.push(WireOp::SubImm {
                            dst: t_res,
                            lhs: t_a,
                            imm: rhs_imm,
                            is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                        }),
                        (false, Some(rb)) => self.push(WireOp::Add {
                            dst: t_res,
                            lhs: t_a,
                            rhs: rb,
                            is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                        }),
                        (false, None) => self.push(WireOp::AddImm {
                            dst: t_res,
                            lhs: t_a,
                            imm: rhs_imm,
                            is_64: is_64 || matches!(w, Width::W8 | Width::W16),
                        }),
                    }
                    if set_nzcv_8_16 {
                        let rhs_reg = match t_b {
                            Some(r) => r,
                            None => {
                                let tr = self.alloc_tmp();
                                self.emit_mov_imm(tr, rhs_imm);
                                tr
                            }
                        };
                        self.emit_canonical_nzcv_8_16(is_sub, w, t_a, rhs_reg, t_res);
                        *in_block_nzcv = Some(FlagKind::Sub64);
                    } else {
                        *in_block_nzcv = None;
                    }
                }

                // Commit destination BEFORE updating lazy flags (fault atomicity for RMW!).
                if !is_cmp {
                    if dst_mem {
                        self.record_fault(guest_pc, insns_before);
                        self.push(WireOp::Store {
                            src: t_res,
                            addr: mem_addr.unwrap(),
                            offset: mem_off,
                            width: w,
                        });
                    } else {
                        let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                        self.emit_write_gpr_sized(dst, t_res, w);
                    }
                }

                if lf_live {
                    match t_b {
                        Some(rb) => self.emit_lazy_arith(op_code, t_a, rb, t_res),
                        None => self.emit_lazy_arith_imm(op_code, t_a, rhs_imm, t_res),
                    }
                }
                Ok(None)
            }

            M::And | M::Or | M::Xor | M::Test => {
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let is_test = m == M::Test;
                let op_code = lf_code_logic(w);

                if insn.has_lock_prefix() {
                    if is_test || !matches!(w, Width::W32 | Width::W64) {
                        return Err(());
                    }
                    let ea_reg = self.emit_ea_reg(insn, None);
                    let t_b = self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before);
                    let t_old = if lf_live || nzcv_needed {
                        self.alloc_tmp()
                    } else {
                        ZERO_REG
                    };
                    let kind = match m {
                        M::And => AtomicRmwKind::And,
                        M::Or => AtomicRmwKind::Or,
                        M::Xor => AtomicRmwKind::Xor,
                        _ => unreachable!(),
                    };
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::AtomicRmw {
                        kind,
                        dst: t_old,
                        value: t_b,
                        addr: ea_reg,
                        width: w,
                    });
                    if lf_live || nzcv_needed {
                        let t_res = self.alloc_tmp();
                        match m {
                            M::And => self.push(WireOp::And {
                                dst: t_res,
                                lhs: t_old,
                                rhs: t_b,
                                is_64,
                            }),
                            M::Or => self.push(WireOp::Or {
                                dst: t_res,
                                lhs: t_old,
                                rhs: t_b,
                                is_64,
                            }),
                            M::Xor => self.push(WireOp::Xor {
                                dst: t_res,
                                lhs: t_old,
                                rhs: t_b,
                                is_64,
                            }),
                            _ => unreachable!(),
                        }
                        if nzcv_needed {
                            self.push(WireOp::Subs {
                                dst: ZERO_REG,
                                lhs: t_res,
                                rhs: ZERO_REG,
                                is_64,
                            });
                            *in_block_nzcv = Some(FlagKind::Sub64);
                        } else {
                            *in_block_nzcv = None;
                        }
                        if lf_live {
                            self.emit_lazy_logic(op_code, t_res);
                        }
                    } else {
                        *in_block_nzcv = None;
                    }
                    return Ok(None);
                }

                // Check fused TEST + Jcc immediately.
                if is_test {
                    if let Some(next) = next_insn {
                        if let Some(c) = jcc_cond(next.mnemonic()) {
                            return self.emit_fused_test_jcc(
                                insn,
                                next,
                                w,
                                c,
                                guest_pc,
                                insns_before,
                                next_lf_live,
                            );
                        }
                    }
                }

                let dst_mem = !is_test && insn.op0_kind() == OpKind::Memory;
                let set_nzcv = nzcv_needed && matches!(w, Width::W32 | Width::W64);
                let set_nzcv_8_16 = nzcv_needed && matches!(w, Width::W8 | Width::W16);

                // Fast path: `XOR r, r` (only when register dst and no memory op).
                let is_xor_self = m == M::Xor
                    && insn.op0_kind() == OpKind::Register
                    && insn.op1_kind() == OpKind::Register
                    && insn.op0_register() == insn.op1_register();

                if is_xor_self {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    if matches!(w, Width::W32 | Width::W64) {
                        self.emit_mov_imm(dst, 0);
                    } else {
                        let t_res = self.alloc_tmp();
                        self.emit_mov_imm(t_res, 0);
                        self.emit_write_gpr_sized(dst, t_res, w);
                    }
                    if nzcv_needed {
                        // Exact canonical NZCV for zero: N=0, Z=1, C=1 (!CF), V=0 (OF).
                        self.push(WireOp::Subs {
                            dst: ZERO_REG,
                            lhs: ZERO_REG,
                            rhs: ZERO_REG,
                            is_64,
                        });
                        *in_block_nzcv = Some(FlagKind::Sub64);
                    } else {
                        *in_block_nzcv = None;
                    }
                    if lf_live {
                        self.emit_lazy_logic(op_code, ZERO_REG);
                    }
                    return Ok(None);
                }

                // Zero-copy direct GPR dest for 32/64-bit AND/OR/XOR.
                if !is_test && !dst_mem && matches!(w, Width::W32 | Width::W64) {
                    let (dst_reg, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    // Load any memory op1 FIRST for fault atomicity.
                    let t_b = self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before);
                    match m {
                        M::And => self.push(WireOp::And {
                            dst: dst_reg,
                            lhs: dst_reg,
                            rhs: t_b,
                            is_64,
                        }),
                        M::Or => self.push(WireOp::Or {
                            dst: dst_reg,
                            lhs: dst_reg,
                            rhs: t_b,
                            is_64,
                        }),
                        M::Xor => self.push(WireOp::Xor {
                            dst: dst_reg,
                            lhs: dst_reg,
                            rhs: t_b,
                            is_64,
                        }),
                        _ => unreachable!(),
                    }
                    if set_nzcv {
                        // Exact canonical NZCV: N=SF, Z=ZF, C=1 (!CF), V=0 (OF).
                        self.push(WireOp::Subs {
                            dst: ZERO_REG,
                            lhs: dst_reg,
                            rhs: ZERO_REG,
                            is_64,
                        });
                        *in_block_nzcv = Some(FlagKind::Sub64);
                    } else {
                        *in_block_nzcv = None;
                    }
                    if lf_live {
                        self.emit_lazy_logic(op_code, dst_reg);
                    }
                    return Ok(None);
                }

                let (mem_addr, mem_off) = if dst_mem {
                    let (a, o) = self.emit_ea(insn, None);
                    (Some(a), o)
                } else {
                    (None, 0)
                };

                let t_res = self.alloc_tmp();
                let t_a = if dst_mem {
                    let t = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                    t
                } else {
                    self.emit_read_operand_direct(insn, 0, w, guest_pc, insns_before)
                };
                let t_b = self.emit_read_operand_direct(insn, 1, w, guest_pc, insns_before);

                match m {
                    M::And | M::Test => self.push(WireOp::And {
                        dst: t_res,
                        lhs: t_a,
                        rhs: t_b,
                        is_64,
                    }),
                    M::Or => self.push(WireOp::Or {
                        dst: t_res,
                        lhs: t_a,
                        rhs: t_b,
                        is_64,
                    }),
                    M::Xor => self.push(WireOp::Xor {
                        dst: t_res,
                        lhs: t_a,
                        rhs: t_b,
                        is_64,
                    }),
                    _ => unreachable!(),
                }
                if set_nzcv {
                    self.push(WireOp::Subs {
                        dst: ZERO_REG,
                        lhs: t_res,
                        rhs: ZERO_REG,
                        is_64,
                    });
                    *in_block_nzcv = Some(FlagKind::Sub64);
                } else if set_nzcv_8_16 {
                    self.emit_canonical_nzcv_8_16_logic(w, t_res);
                    *in_block_nzcv = Some(FlagKind::Sub64);
                } else {
                    *in_block_nzcv = None;
                }

                if !is_test {
                    if dst_mem {
                        self.record_fault(guest_pc, insns_before);
                        self.push(WireOp::Store {
                            src: t_res,
                            addr: mem_addr.unwrap(),
                            offset: mem_off,
                            width: w,
                        });
                    } else {
                        let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                        self.emit_write_gpr_sized(dst, t_res, w);
                    }
                }
                if lf_live {
                    self.emit_lazy_logic(op_code, t_res);
                }
                Ok(None)
            }

            M::Inc | M::Dec => {
                // INC/DEC preserve CF; when CF is live, snapshot old_cf from current NZCV
                // (`C=CF` after ADDS, `C=!CF` in canonical SUBS convention) into LF_INC*/DEC*
                // and rebuild canonical NZCV preserving old_cf.
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let is_dec = m == M::Dec;
                let preserve_cf = live.cf_live && (lf_live || nzcv_needed);
                let op_code = if preserve_cf {
                    lf_code_inc_dec(is_dec, w)
                } else if is_dec {
                    lf_code_sub(w)
                } else {
                    lf_code_add(w)
                };
                let t_old_cf = if preserve_cf {
                    let cf_cond = if matches!(*in_block_nzcv, Some(FlagKind::Add64 | FlagKind::Add32))
                    {
                        Cond::Cs
                    } else {
                        Cond::Cc
                    };
                    let tc = self.alloc_tmp();
                    self.push(WireOp::Cset {
                        dst: tc,
                        cond: cf_cond,
                        is_64: false,
                    });
                    Some(tc)
                } else {
                    None
                };
                if insn.op0_kind() == OpKind::Memory {
                    let (addr, offset) = self.emit_ea(insn, None);
                    let t_old = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t_old,
                        addr,
                        offset,
                        width: w,
                    });
                    let t_new = self.alloc_tmp();
                    if is_dec {
                        self.push(WireOp::SubImm {
                            dst: t_new,
                            lhs: t_old,
                            imm: 1,
                            is_64,
                        });
                    } else {
                        self.push(WireOp::AddImm {
                            dst: t_new,
                            lhs: t_old,
                            imm: 1,
                            is_64,
                        });
                    }
                    // Commit memory store BEFORE updating NZCV or lazy flags (fault atomicity).
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_new,
                        addr,
                        offset,
                        width: w,
                    });
                    if nzcv_needed {
                        let t_one = self.alloc_tmp();
                        self.emit_mov_imm(t_one, 1);
                        if is_dec {
                            self.push(WireOp::Subs {
                                dst: ZERO_REG,
                                lhs: t_old,
                                rhs: t_one,
                                is_64,
                            });
                        } else {
                            self.push(WireOp::Adds {
                                dst: ZERO_REG,
                                lhs: t_old,
                                rhs: t_one,
                                is_64,
                            });
                        }
                        if let Some(tc) = t_old_cf {
                            self.emit_canonical_nzcv_inc_dec(tc);
                            *in_block_nzcv = Some(FlagKind::Sub64);
                        } else {
                            *in_block_nzcv = FlagKind::from_add_sub(is_dec, w.bits());
                        }
                    } else {
                        *in_block_nzcv = None;
                    }
                    if lf_live {
                        if let Some(tc) = t_old_cf {
                            self.emit_lazy_arith(op_code, t_old, tc, t_new);
                        } else {
                            self.emit_lazy_arith_imm(op_code, t_old, 1, t_new);
                        }
                    }
                } else {
                    let (r, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let saved_a = if lf_live {
                        let t_old = self.alloc_tmp();
                        self.emit_mov_reg(t_old, r, true);
                        Some(t_old)
                    } else {
                        None
                    };
                    if nzcv_needed {
                        let t_one = self.alloc_tmp();
                        self.emit_mov_imm(t_one, 1);
                        if is_dec {
                            self.push(WireOp::Subs {
                                dst: r,
                                lhs: r,
                                rhs: t_one,
                                is_64,
                            });
                        } else {
                            self.push(WireOp::Adds {
                                dst: r,
                                lhs: r,
                                rhs: t_one,
                                is_64,
                            });
                        }
                        if let Some(tc) = t_old_cf {
                            self.emit_canonical_nzcv_inc_dec(tc);
                            *in_block_nzcv = Some(FlagKind::Sub64);
                        } else {
                            *in_block_nzcv = FlagKind::from_add_sub(is_dec, w.bits());
                        }
                    } else {
                        if is_dec {
                            self.push(WireOp::SubImm {
                                dst: r,
                                lhs: r,
                                imm: 1,
                                is_64,
                            });
                        } else {
                            self.push(WireOp::AddImm {
                                dst: r,
                                lhs: r,
                                imm: 1,
                                is_64,
                            });
                        }
                        *in_block_nzcv = None;
                    }
                    if let Some(t_old) = saved_a {
                        if let Some(tc) = t_old_cf {
                            self.emit_lazy_arith(op_code, t_old, tc, r);
                        } else {
                            self.emit_lazy_arith_imm(op_code, t_old, 1, r);
                        }
                    }
                }
                Ok(None)
            }

            M::Neg => {
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                let dst_mem = insn.op0_kind() == OpKind::Memory;
                let (mem_addr, mem_off) = if dst_mem {
                    let (a, o) = self.emit_ea(insn, None);
                    (Some(a), o)
                } else {
                    (None, 0)
                };
                let t_a = if dst_mem {
                    let t = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                    t
                } else {
                    let (r, rw) = map_gpr(insn.op0_register()).ok_or(())?;
                    self.emit_read_gpr_sized(r, rw)
                };
                let t_res = self.alloc_tmp();
                if nzcv_needed {
                    self.push(WireOp::Subs {
                        dst: t_res,
                        lhs: ZERO_REG,
                        rhs: t_a,
                        is_64,
                    });
                    *in_block_nzcv = Some(if is_64 {
                        FlagKind::Sub64
                    } else {
                        FlagKind::Sub32
                    });
                } else {
                    self.push(WireOp::Sub {
                        dst: t_res,
                        lhs: ZERO_REG,
                        rhs: t_a,
                        is_64,
                    });
                    *in_block_nzcv = None;
                }
                if dst_mem {
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_res,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                } else {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    self.emit_write_gpr_sized(dst, t_res, w);
                }
                if lf_live {
                    self.emit_lazy_arith(lf_code_sub(w), ZERO_REG, t_a, t_res);
                }
                Ok(None)
            }

            M::Not => {
                let w = op_width(insn, 0).ok_or(())?;
                let is_64 = w == Width::W64;
                if insn.op0_kind() == OpKind::Memory {
                    let (addr, offset) = self.emit_ea(insn, None);
                    let t_old = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t_old,
                        addr,
                        offset,
                        width: w,
                    });
                    let t_new = self.alloc_tmp();
                    self.push(WireOp::Eon {
                        dst: t_new,
                        lhs: ZERO_REG,
                        rhs: t_old,
                        is_64,
                    });
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_new,
                        addr,
                        offset,
                        width: w,
                    });
                } else {
                    let (r, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    let t_new = self.alloc_tmp();
                    self.push(WireOp::Eon {
                        dst: t_new,
                        lhs: ZERO_REG,
                        rhs: r,
                        is_64,
                    });
                    self.emit_write_gpr_sized(r, t_new, w);
                }
                Ok(None)
            }

            M::Imul => {
                let (dst, w) = map_gpr(insn.op0_register()).ok_or(())?;
                let is_64 = w == Width::W64;
                let (lhs, rhs) = if insn.op_count() == 2 {
                    let a = self.emit_read_gpr_sized(dst, w);
                    let b = self.emit_read_operand(insn, 1, w, guest_pc, insns_before);
                    (a, b)
                } else {
                    let a = self.emit_read_operand(insn, 1, w, guest_pc, insns_before);
                    let b = self.emit_read_operand(insn, 2, w, guest_pc, insns_before);
                    (a, b)
                };
                self.push(WireOp::Mul {
                    dst,
                    lhs,
                    rhs,
                    is_64,
                });
                if lf_live {
                    if nzcv_needed {
                        self.emit_canonical_nzcv_imul(is_64, lhs, rhs, dst, in_block_nzcv);
                        *in_block_nzcv = Some(FlagKind::Sub64);
                    } else {
                        *in_block_nzcv = None;
                    }
                    self.emit_lazy_arith(lf_code_imul(w), lhs, rhs, dst);
                } else {
                    *in_block_nzcv = None;
                }
                Ok(None)
            }

            M::Shl | M::Sal | M::Shr | M::Sar | M::Ror => {
                let w = op_width(insn, 0).ok_or(())?;
                let bits = w.bits();
                let is_64 = w == Width::W64;
                let is_narrow = matches!(w, Width::W8 | Width::W16);
                let mask = if is_64 { 63u64 } else { 31u64 };
                let is_cl = insn.op1_kind() == OpKind::Register && insn.op1_register() == R::CL;
                let imm_cnt = if is_cl {
                    0
                } else {
                    (insn.immediate8() as u64) & mask
                };
                if !is_cl && imm_cnt == 0 {
                    return Err(());
                }
                if is_narrow && (is_cl || m == M::Ror) {
                    return Err(());
                }
                // ROR / CL-shifts require all flags dead. Non-zero imm8 SHL/SAL/SHR/SAR
                // (8/16/32/64-bit) lift even when CF/OF are live using exact LF_SHL/SHR/SAR
                // + canonical NZCV.
                let live_exact_ok = !is_cl && imm_cnt != 0 && m != M::Ror;
                if lf_live && !live_exact_ok {
                    return Err(());
                }
                let dst_mem = insn.op0_kind() == OpKind::Memory;
                let (mem_addr, mem_off) = if dst_mem {
                    let (a, o) = self.emit_ea(insn, None);
                    (Some(a), o)
                } else {
                    (None, 0)
                };
                let t_a = if dst_mem {
                    let t = self.alloc_tmp();
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Load {
                        dst: t,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                    t
                } else {
                    let (r, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    if is_narrow {
                        self.emit_read_gpr_sized(r, w)
                    } else {
                        r
                    }
                };
                let old_a = if lf_live {
                    if dst_mem || is_narrow {
                        t_a
                    } else {
                        let t_old = self.alloc_tmp();
                        self.emit_mov_reg(t_old, t_a, is_64);
                        t_old
                    }
                } else {
                    ZERO_REG
                };
                let t_res = if dst_mem || is_narrow {
                    self.alloc_tmp()
                } else {
                    map_gpr(insn.op0_register()).ok_or(())?.0
                };
                if !is_cl && is_narrow {
                    let bits_u64 = bits as u64;
                    match m {
                        M::Shl | M::Sal => {
                            if imm_cnt >= bits_u64 {
                                self.emit_mov_imm(t_res, 0);
                            } else {
                                let t_c = self.alloc_tmp();
                                self.emit_mov_imm(t_c, imm_cnt);
                                self.push(WireOp::Lsl {
                                    dst: t_res,
                                    lhs: t_a,
                                    rhs: t_c,
                                    is_64: false,
                                });
                                self.push(WireOp::Zxt {
                                    dst: t_res,
                                    src: t_res,
                                    from: w,
                                    is_64: false,
                                });
                            }
                        }
                        M::Shr => {
                            if imm_cnt >= bits_u64 {
                                self.emit_mov_imm(t_res, 0);
                            } else {
                                let t_c = self.alloc_tmp();
                                self.emit_mov_imm(t_c, imm_cnt);
                                self.push(WireOp::Lsr {
                                    dst: t_res,
                                    lhs: t_a,
                                    rhs: t_c,
                                    is_64: false,
                                });
                            }
                        }
                        M::Sar => {
                            let t_s = self.alloc_tmp();
                            let t_c = self.alloc_tmp();
                            self.push(WireOp::Sxt {
                                dst: t_s,
                                src: t_a,
                                from: w,
                                is_64: false,
                            });
                            self.emit_mov_imm(t_c, imm_cnt.min(bits_u64 - 1));
                            self.push(WireOp::Asr {
                                dst: t_res,
                                lhs: t_s,
                                rhs: t_c,
                                is_64: false,
                            });
                            self.push(WireOp::Zxt {
                                dst: t_res,
                                src: t_res,
                                from: w,
                                is_64: false,
                            });
                        }
                        _ => unreachable!(),
                    }
                } else {
                    let t_c = self.alloc_tmp();
                    if is_cl {
                        let t_m = self.alloc_tmp();
                        self.emit_mov_imm(t_m, mask);
                        self.push(WireOp::And {
                            dst: t_c,
                            lhs: RCX_REG,
                            rhs: t_m,
                            is_64: true,
                        });
                    } else {
                        self.emit_mov_imm(t_c, imm_cnt);
                    }
                    let op = match m {
                        M::Shl | M::Sal => WireOp::Lsl {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_c,
                            is_64,
                        },
                        M::Shr => WireOp::Lsr {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_c,
                            is_64,
                        },
                        M::Sar => WireOp::Asr {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_c,
                            is_64,
                        },
                        M::Ror => WireOp::Ror {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_c,
                            is_64,
                        },
                        _ => unreachable!(),
                    };
                    self.push(op);
                }
                if dst_mem {
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_res,
                        addr: mem_addr.unwrap(),
                        offset: mem_off,
                        width: w,
                    });
                } else if is_narrow {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    self.emit_write_gpr_sized(dst, t_res, w);
                }
                if lf_live {
                    if nzcv_needed {
                        // Compact live values into t0/t1 so emit_canonical_nzcv_shift always has
                        // plenty of scratch tmps even for complex memory EAs.
                        let (flag_old, flag_res) = if dst_mem || is_narrow {
                            self.emit_mov_reg(tmp_reg(0), old_a, is_64);
                            self.emit_mov_reg(tmp_reg(1), t_res, is_64);
                            self.next_tmp = 2;
                            (tmp_reg(0), tmp_reg(1))
                        } else {
                            (old_a, t_res)
                        };
                        self.emit_canonical_nzcv_shift(
                            m,
                            bits,
                            flag_old,
                            imm_cnt,
                            flag_res,
                            in_block_nzcv,
                        );
                        *in_block_nzcv = Some(FlagKind::Sub64);
                        self.emit_lazy_arith_imm(lf_code_shift(m, w), flag_old, imm_cnt, flag_res);
                    } else {
                        *in_block_nzcv = None;
                        self.emit_lazy_arith_imm(lf_code_shift(m, w), old_a, imm_cnt, t_res);
                    }
                } else {
                    *in_block_nzcv = None;
                }
                Ok(None)
            }

            m if cmov_cond(m).is_some() => {
                let xc = cmov_cond(m).unwrap();
                let cond = match *in_block_nzcv {
                    None => map_cond(xc, FlagKind::Sub64).ok_or(())?,
                    Some(kind) => match map_cond(xc, kind) {
                        Some(c) => c,
                        None => {
                            self.ensure_canonical_nzcv(in_block_nzcv);
                            map_cond(xc, FlagKind::Sub64).ok_or(())?
                        }
                    },
                };
                let (dst, dst_w) = map_gpr(insn.op0_register()).ok_or(())?;
                // x86 CMOV always reads its memory operand unconditionally (matching Cpu64).
                let src = self.emit_read_operand(insn, 1, dst_w, guest_pc, insns_before);
                if dst_w == Width::W16 {
                    let t_res = self.alloc_tmp();
                    self.push(WireOp::Csel {
                        dst: t_res,
                        cond,
                        when_true: src,
                        when_false: dst,
                        is_64: false,
                    });
                    self.emit_write_gpr_sized(dst, t_res, Width::W16);
                } else {
                    self.push(WireOp::Csel {
                        dst,
                        cond,
                        when_true: src,
                        when_false: dst,
                        is_64: dst_w == Width::W64,
                    });
                }
                Ok(None)
            }

            m if setcc_cond(m).is_some() => {
                let xc = setcc_cond(m).unwrap();
                let cond = match *in_block_nzcv {
                    None => map_cond(xc, FlagKind::Sub64).ok_or(())?,
                    Some(kind) => match map_cond(xc, kind) {
                        Some(c) => c,
                        None => {
                            self.ensure_canonical_nzcv(in_block_nzcv);
                            map_cond(xc, FlagKind::Sub64).ok_or(())?
                        }
                    },
                };
                let t_val = self.alloc_tmp();
                self.push(WireOp::Cset {
                    dst: t_val,
                    cond,
                    is_64: false,
                });
                if insn.op0_kind() == OpKind::Register {
                    let (dst, _) = map_gpr(insn.op0_register()).ok_or(())?;
                    self.emit_write_gpr_sized(dst, t_val, Width::W8);
                } else {
                    let (addr, offset) = self.emit_ea(insn, None);
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: t_val,
                        addr,
                        offset,
                        width: Width::W8,
                    });
                }
                Ok(None)
            }

            M::Jmp => {
                if insn.op0_kind() == OpKind::NearBranch64 {
                    Ok(Some((BlockTerm::Jump(insn.near_branch64()), false)))
                } else {
                    let t_tgt =
                        self.emit_read_operand(insn, 0, Width::W64, guest_pc, insns_before);
                    Ok(Some((BlockTerm::IndirectJump(t_tgt), false)))
                }
            }

            M::Call => {
                let ret_pc = insn.next_ip();
                let direct = insn.op0_kind() == OpKind::NearBranch64;
                let t_tgt = if direct {
                    None
                } else {
                    Some(self.emit_read_operand(insn, 0, Width::W64, guest_pc, insns_before))
                };
                let t_ret = self.alloc_tmp();
                self.emit_mov_imm(t_ret, ret_pc);
                let t_sp = self.alloc_tmp();
                self.push(WireOp::SubImm {
                    dst: t_sp,
                    lhs: RSP_REG,
                    imm: 8,
                    is_64: true,
                });
                self.record_fault(guest_pc, insns_before);
                self.push(WireOp::Store {
                    src: t_ret,
                    addr: t_sp,
                    offset: 0,
                    width: Width::W64,
                });
                self.emit_mov_reg(RSP_REG, t_sp, true);
                let term = match t_tgt {
                    None => BlockTerm::Jump(insn.near_branch64()),
                    Some(r) => BlockTerm::IndirectJump(r),
                };
                Ok(Some((term, false)))
            }

            M::Ret => {
                let t_ret = self.alloc_tmp();
                self.record_fault(guest_pc, insns_before);
                self.push(WireOp::Load {
                    dst: t_ret,
                    addr: RSP_REG,
                    offset: 0,
                    width: Width::W64,
                });
                let pop_bytes = 8u64
                    + if insn.op_count() == 0 {
                        0
                    } else {
                        insn.immediate16() as u64
                    };
                self.push(WireOp::AddImm {
                    dst: RSP_REG,
                    lhs: RSP_REG,
                    imm: pop_bytes,
                    is_64: true,
                });
                Ok(Some((BlockTerm::Return(t_ret), false)))
            }

            m if jcc_cond(m).is_some() => {
                let xc = jcc_cond(m).unwrap();
                let cond = match *in_block_nzcv {
                    None => map_cond(xc, FlagKind::Sub64).ok_or(())?,
                    Some(kind) => {
                        if next_lf_live && matches!(kind, FlagKind::Add64 | FlagKind::Add32) {
                            self.ensure_canonical_nzcv(in_block_nzcv);
                            map_cond(xc, FlagKind::Sub64).ok_or(())?
                        } else {
                            match map_cond(xc, kind) {
                                Some(c) => c,
                                None => {
                                    self.ensure_canonical_nzcv(in_block_nzcv);
                                    map_cond(xc, FlagKind::Sub64).ok_or(())?
                                }
                            }
                        }
                    }
                };
                Ok(Some((
                    BlockTerm::BranchCond {
                        cond,
                        target: insn.near_branch64(),
                        fallthrough: insn.next_ip(),
                    },
                    false,
                )))
            }

            // SSE: strictly upper-lane-exact!
            M::Movd | M::Movq => {
                let w = if m == M::Movd {
                    Width::W32
                } else {
                    Width::W64
                };
                let op0_xmm = insn.op0_kind() == OpKind::Register
                    && map_xmm(insn.op0_register()).is_some();
                let op1_xmm = insn.op1_kind() == OpKind::Register
                    && map_xmm(insn.op1_register()).is_some();
                if op0_xmm {
                    let xd = map_xmm(insn.op0_register()).ok_or(())?;
                    if op1_xmm {
                        let xs = map_xmm(insn.op1_register()).ok_or(())?;
                        let t = self.alloc_tmp();
                        self.push(WireOp::FmovFpToGpr {
                            dst: t,
                            src: xs,
                            width: w,
                        });
                        self.push(WireOp::FmovGprToFp {
                            dst: xd,
                            src: t,
                            width: w,
                        });
                    } else if insn.op1_kind() == OpKind::Memory {
                        self.emit_load_ea(insn, xd, w, guest_pc, insns_before);
                    } else {
                        let (gs, _) = map_gpr(insn.op1_register()).ok_or(())?;
                        self.push(WireOp::FmovGprToFp {
                            dst: xd,
                            src: gs,
                            width: w,
                        });
                    }
                } else {
                    let xs = map_xmm(insn.op1_register()).ok_or(())?;
                    if insn.op0_kind() == OpKind::Memory {
                        let (addr, offset) = self.emit_ea(insn, None);
                        self.record_fault(guest_pc, insns_before);
                        self.push(WireOp::Store {
                            src: xs,
                            addr,
                            offset,
                            width: w,
                        });
                    } else {
                        let (gd, _) = map_gpr(insn.op0_register()).ok_or(())?;
                        self.push(WireOp::FmovFpToGpr {
                            dst: gd,
                            src: xs,
                            width: w,
                        });
                    }
                }
                Ok(None)
            }

            M::Xorps
            | M::Xorpd
            | M::Pxor
            | M::Andps
            | M::Andpd
            | M::Pand
            | M::Orps
            | M::Orpd
            | M::Por => {
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let xs = map_xmm(insn.op1_register()).ok_or(())?;
                if matches!(m, M::Xorps | M::Xorpd | M::Pxor) && xd == xs {
                    self.push(WireOp::FmovGprToFp {
                        dst: xd,
                        src: ZERO_REG,
                        width: Width::W64,
                    });
                } else {
                    let kind = match m {
                        M::Xorps | M::Xorpd | M::Pxor => VecOpKind::Xor,
                        M::Andps | M::Andpd | M::Pand => VecOpKind::And,
                        M::Orps | M::Orpd | M::Por => VecOpKind::Or,
                        _ => unreachable!(),
                    };
                    self.push(WireOp::VecOp {
                        kind,
                        dst: xd,
                        lhs: xd,
                        rhs: xs,
                        elem: Width::W64,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                }
                Ok(None)
            }

            M::Unpcklps | M::Unpcklpd | M::Punpcklqdq | M::Unpckhpd | M::Punpckhqdq => {
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let xs = map_xmm(insn.op1_register()).ok_or(())?;
                let (kind, elem) = match m {
                    M::Unpcklps => (VecOpKind::Zip1, Width::W32),
                    M::Unpcklpd | M::Punpcklqdq => (VecOpKind::Zip1, Width::W64),
                    M::Unpckhpd | M::Punpckhqdq => (VecOpKind::Zip2, Width::W64),
                    _ => unreachable!(),
                };
                self.push(WireOp::VecOp {
                    kind,
                    dst: xd,
                    lhs: xd,
                    rhs: xs,
                    elem,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Movlhps | M::Movhlps => {
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let xs = map_xmm(insn.op1_register()).ok_or(())?;
                let (imm, index) = if m == M::Movlhps { (0, 1) } else { (1, 0) };
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: xd,
                    lhs: xs,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm,
                    index,
                });
                Ok(None)
            }

            M::Shufps => {
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let xs = map_xmm(insn.op1_register()).ok_or(())?;
                let imm = insn.immediate8() as u64;
                // Use hidden vector scratch `fp_reg(17)` (outside XMM0..15) so aliasing `xd == xs` is exact.
                let t_out = fp_reg(17);
                for lane in 0..4u8 {
                    let src = if lane < 2 { xd } else { xs };
                    let sel = (imm >> (lane * 2)) & 3;
                    self.push(WireOp::VecOp {
                        kind: VecOpKind::Ins,
                        dst: t_out,
                        lhs: src,
                        rhs: ZERO_REG,
                        elem: Width::W32,
                        is_128: true,
                        imm: sel,
                        index: lane,
                    });
                }
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Or,
                    dst: xd,
                    lhs: t_out,
                    rhs: t_out,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Psrldq => {
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let count = insn.immediate8();
                if count == 0 {
                    return Ok(None);
                }
                if count >= 16 {
                    self.push(WireOp::FmovGprToFp {
                        dst: xd,
                        src: ZERO_REG,
                        width: Width::W64,
                    });
                } else {
                    // Use hidden vector scratch `fp_reg(16)` zeroed as upper 128 bits for Ext.
                    let t_zero = fp_reg(16);
                    self.push(WireOp::FmovGprToFp {
                        dst: t_zero,
                        src: ZERO_REG,
                        width: Width::W64,
                    });
                    self.push(WireOp::VecOp {
                        kind: VecOpKind::Ext,
                        dst: xd,
                        lhs: xd,
                        rhs: t_zero,
                        elem: Width::W8,
                        is_128: true,
                        imm: 0,
                        index: count,
                    });
                }
                Ok(None)
            }

            M::Movaps | M::Movups | M::Movapd | M::Movupd | M::Movdqa | M::Movdqu => {
                if insn.op0_kind() == OpKind::Register {
                    let xd = map_xmm(insn.op0_register()).ok_or(())?;
                    if insn.op1_kind() == OpKind::Memory {
                        self.emit_load_ea(insn, xd, Width::W128, guest_pc, insns_before);
                    } else {
                        let xs = map_xmm(insn.op1_register()).ok_or(())?;
                        self.push(WireOp::VecOp {
                            kind: VecOpKind::Or,
                            dst: xd,
                            lhs: xs,
                            rhs: xs,
                            elem: Width::W64,
                            is_128: true,
                            imm: 0,
                            index: 0,
                        });
                    }
                } else {
                    let xs = map_xmm(insn.op1_register()).ok_or(())?;
                    let (addr, offset) = self.emit_ea(insn, None);
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: xs,
                        addr,
                        offset,
                        width: Width::W128,
                    });
                }
                Ok(None)
            }

            M::Movss | M::Movsd => {
                let w = if m == M::Movss {
                    Width::W32
                } else {
                    Width::W64
                };
                if insn.op0_kind() == OpKind::Register {
                    let xd = map_xmm(insn.op0_register()).ok_or(())?;
                    if insn.op1_kind() == OpKind::Register {
                        // XMM <- XMM: preserves upper 96/64 bits.
                        let xs = map_xmm(insn.op1_register()).ok_or(())?;
                        self.push(WireOp::VecOp {
                            kind: VecOpKind::Ins,
                            dst: xd,
                            lhs: xs,
                            rhs: ZERO_REG,
                            elem: w,
                            is_128: true,
                            imm: 0,
                            index: 0,
                        });
                    } else if insn.op1_kind() == OpKind::Memory {
                        // XMM <- mem: zeros upper lanes per x86 ISA.
                        self.emit_load_ea(insn, xd, w, guest_pc, insns_before);
                    } else {
                        return Err(());
                    }
                } else {
                    let xs = map_xmm(insn.op1_register()).ok_or(())?;
                    let (addr, offset) = self.emit_ea(insn, None);
                    self.record_fault(guest_pc, insns_before);
                    self.push(WireOp::Store {
                        src: xs,
                        addr,
                        offset,
                        width: w,
                    });
                }
                Ok(None)
            }

            // Fast scalar SSE FP ops (gated behind `fast_fp == true` in `insn_is_liftable`).
            M::Addss
            | M::Subss
            | M::Mulss
            | M::Divss
            | M::Addsd
            | M::Subsd
            | M::Mulsd
            | M::Divsd => {
                let is_64 = matches!(m, M::Addsd | M::Subsd | M::Mulsd | M::Divsd);
                let w = if is_64 { Width::W64 } else { Width::W32 };
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let rhs = if insn.op1_kind() == OpKind::Register {
                    map_xmm(insn.op1_register()).ok_or(())?
                } else {
                    let t = fp_reg(17);
                    self.emit_load_ea(insn, t, w, guest_pc, insns_before);
                    t
                };
                let t_res = fp_reg(16);
                let op = match m {
                    M::Addss | M::Addsd => WireOp::Fadd {
                        dst: t_res,
                        lhs: xd,
                        rhs,
                        is_64,
                    },
                    M::Subss | M::Subsd => WireOp::Fsub {
                        dst: t_res,
                        lhs: xd,
                        rhs,
                        is_64,
                    },
                    M::Mulss | M::Mulsd => WireOp::Fmul {
                        dst: t_res,
                        lhs: xd,
                        rhs,
                        is_64,
                    },
                    M::Divss | M::Divsd => WireOp::Fdiv {
                        dst: t_res,
                        lhs: xd,
                        rhs,
                        is_64,
                    },
                    _ => unreachable!(),
                };
                self.push(op);
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: xd,
                    lhs: t_res,
                    rhs: ZERO_REG,
                    elem: w,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Sqrtss | M::Sqrtsd => {
                let is_64 = m == M::Sqrtsd;
                let w = if is_64 { Width::W64 } else { Width::W32 };
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let src = if insn.op1_kind() == OpKind::Register {
                    map_xmm(insn.op1_register()).ok_or(())?
                } else {
                    let t = fp_reg(17);
                    self.emit_load_ea(insn, t, w, guest_pc, insns_before);
                    t
                };
                let t_res = fp_reg(16);
                self.push(WireOp::Fsqrt {
                    dst: t_res,
                    src,
                    is_64,
                });
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: xd,
                    lhs: t_res,
                    rhs: ZERO_REG,
                    elem: w,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Cvtsi2ss | M::Cvtsi2sd => {
                let float_is_64 = m == M::Cvtsi2sd;
                let dst_w = if float_is_64 { Width::W64 } else { Width::W32 };
                let src_w = op_width(insn, 1).ok_or(())?;
                let int_is_64 = src_w == Width::W64;
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let src_gpr = self.emit_read_operand_direct(insn, 1, src_w, guest_pc, insns_before);
                let t_res = fp_reg(16);
                self.push(WireOp::IntToFloat {
                    dst: t_res,
                    src: src_gpr,
                    signed: true,
                    float_is_64,
                    int_is_64,
                });
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: xd,
                    lhs: t_res,
                    rhs: ZERO_REG,
                    elem: dst_w,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Cvtss2sd | M::Cvtsd2ss => {
                let widening = m == M::Cvtss2sd;
                let (src_w, dst_w, src_is_64, dst_is_64) = if widening {
                    (Width::W32, Width::W64, false, true)
                } else {
                    (Width::W64, Width::W32, true, false)
                };
                let xd = map_xmm(insn.op0_register()).ok_or(())?;
                let src = if insn.op1_kind() == OpKind::Register {
                    map_xmm(insn.op1_register()).ok_or(())?
                } else {
                    let t = fp_reg(17);
                    self.emit_load_ea(insn, t, src_w, guest_pc, insns_before);
                    t
                };
                let t_res = fp_reg(16);
                self.push(WireOp::Fcvt {
                    dst: t_res,
                    src,
                    dst_is_64,
                    src_is_64,
                });
                self.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: xd,
                    lhs: t_res,
                    rhs: ZERO_REG,
                    elem: dst_w,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                Ok(None)
            }

            M::Cvttss2si | M::Cvttsd2si => {
                let float_is_64 = m == M::Cvttsd2si;
                let src_w = if float_is_64 { Width::W64 } else { Width::W32 };
                let (dst_gpr, dst_w) = map_gpr(insn.op0_register()).ok_or(())?;
                let int_is_64 = dst_w == Width::W64;
                let src = if insn.op1_kind() == OpKind::Register {
                    map_xmm(insn.op1_register()).ok_or(())?
                } else {
                    let t = fp_reg(17);
                    self.emit_load_ea(insn, t, src_w, guest_pc, insns_before);
                    t
                };
                self.push(WireOp::FloatToInt {
                    dst: dst_gpr,
                    src,
                    signed: true,
                    float_is_64,
                    int_is_64,
                });
                Ok(None)
            }

            _ => Err(()),
        }
    }

    /// Emit `CMP` fused with immediately following `Jcc`.
    /// Emits lazy `X64_LF_*` BEFORE the terminator when `lf_live` is `true` so `cpu.rflags` is exact at both targets.
    #[allow(clippy::too_many_arguments)]
    fn emit_fused_cmp_jcc(
        &mut self,
        cmp: &Instruction,
        jcc: &Instruction,
        w: Width,
        c: X86Cond,
        guest_pc: u64,
        insns_before: u32,
        lf_live: bool,
    ) -> Result<Option<(BlockTerm, bool)>, ()> {
        let target = jcc.near_branch64();
        let fallthrough = jcc.next_ip();
        let is_64 = w == Width::W64;
        let op_code = lf_code_sub(w);

        let t_a = self.emit_read_operand_direct(cmp, 0, w, guest_pc, insns_before);
        let rhs_is_imm = !matches!(cmp.op1_kind(), OpKind::Register | OpKind::Memory);

        if matches!(w, Width::W32 | Width::W64) {
            let cond = map_cond(c, FlagKind::Sub64).ok_or(())?;
            if rhs_is_imm {
                let imm = read_imm(cmp, 1).ok_or(())? & width_mask(w);
                if lf_live {
                    let t_res = self.alloc_tmp();
                    self.push(WireOp::SubImm {
                        dst: t_res,
                        lhs: t_a,
                        imm,
                        is_64,
                    });
                    self.emit_lazy_arith_imm(op_code, t_a, imm, t_res);
                }
                Ok(Some((
                    BlockTerm::CmpBranch {
                        lhs: t_a,
                        rhs: ZERO_REG,
                        imm,
                        is_imm: true,
                        is_64,
                        cond,
                        target,
                        fallthrough,
                    },
                    true,
                )))
            } else {
                let t_b = self.emit_read_operand_direct(cmp, 1, w, guest_pc, insns_before);
                if lf_live {
                    let t_res = self.alloc_tmp();
                    self.push(WireOp::Sub {
                        dst: t_res,
                        lhs: t_a,
                        rhs: t_b,
                        is_64,
                    });
                    self.emit_lazy_arith(op_code, t_a, t_b, t_res);
                }
                Ok(Some((
                    BlockTerm::CmpBranch {
                        lhs: t_a,
                        rhs: t_b,
                        imm: 0,
                        is_imm: false,
                        is_64,
                        cond,
                        target,
                        fallthrough,
                    },
                    true,
                )))
            }
        } else {
            // 8/16-bit CMP:
            // When flags are live out, emit exact canonical NZCV via SetNzcv + BranchCond.
            // Otherwise use zero-/sign-extended 32-bit CmpBranch for unsigned/eq/signed order.
            if lf_live {
                let t_b = self.emit_read_operand(cmp, 1, w, guest_pc, insns_before);
                let t_res = self.alloc_tmp();
                self.push(WireOp::Sub {
                    dst: t_res,
                    lhs: t_a,
                    rhs: t_b,
                    is_64: false,
                });
                self.emit_canonical_nzcv_8_16(true, w, t_a, t_b, t_res);
                self.emit_lazy_arith(op_code, t_a, t_b, t_res);
                let cond = map_cond(c, FlagKind::Sub64).ok_or(())?;
                return Ok(Some((
                    BlockTerm::BranchCond {
                        cond,
                        target,
                        fallthrough,
                    },
                    true,
                )));
            }
            let signed_order = matches!(c, X86Cond::L | X86Cond::Ge | X86Cond::Le | X86Cond::G);
            if !signed_order
                && !matches!(
                    c,
                    X86Cond::E | X86Cond::Ne | X86Cond::B | X86Cond::Ae | X86Cond::Be | X86Cond::A
                )
            {
                return Err(());
            }
            let cond = map_cond(c, FlagKind::Sub32).ok_or(())?;
            let t_b = self.emit_read_operand(cmp, 1, w, guest_pc, insns_before);
            let (cmp_a, cmp_b) = if signed_order {
                let sa = self.alloc_tmp();
                let sb = self.alloc_tmp();
                self.push(WireOp::Sxt {
                    dst: sa,
                    src: t_a,
                    from: w,
                    is_64: false,
                });
                self.push(WireOp::Sxt {
                    dst: sb,
                    src: t_b,
                    from: w,
                    is_64: false,
                });
                (sa, sb)
            } else {
                (t_a, t_b)
            };
            Ok(Some((
                BlockTerm::CmpBranch {
                    lhs: cmp_a,
                    rhs: cmp_b,
                    imm: 0,
                    is_imm: false,
                    is_64: false,
                    cond,
                    target,
                    fallthrough,
                },
                true,
            )))
        }
    }

    /// Emit `TEST` fused with immediately following `Jcc`.
    /// Emits lazy `X64_LF_*` BEFORE the terminator when `lf_live` is `true` so `cpu.rflags` is exact at both targets.
    #[allow(clippy::too_many_arguments)]
    fn emit_fused_test_jcc(
        &mut self,
        test: &Instruction,
        jcc: &Instruction,
        w: Width,
        c: X86Cond,
        guest_pc: u64,
        insns_before: u32,
        lf_live: bool,
    ) -> Result<Option<(BlockTerm, bool)>, ()> {
        let target = jcc.near_branch64();
        let fallthrough = jcc.next_ip();
        let is_64 = w == Width::W64;
        let op_code = lf_code_logic(w);

        let t_a = self.emit_read_operand_direct(test, 0, w, guest_pc, insns_before);
        let rhs_is_imm = !matches!(test.op1_kind(), OpKind::Register | OpKind::Memory);
        let use_tst_branch = matches!(c, X86Cond::E | X86Cond::Ne | X86Cond::Be | X86Cond::A);

        if lf_live {
            // Canonical NZCV requires C=1 (!CF) and V=0 (OF). `TstBranch` / `ANDS` set C=0,
            // so when flags are live out emit `And` + `Subs(ZR, res, ZR)` + `BranchCond`.
            let t_b = if rhs_is_imm {
                let imm = read_imm(test, 1).ok_or(())? & width_mask(w);
                let t_imm = self.alloc_tmp();
                self.emit_mov_imm(t_imm, imm);
                t_imm
            } else {
                self.emit_read_operand_direct(test, 1, w, guest_pc, insns_before)
            };
            let t_res = self.alloc_tmp();
            self.push(WireOp::And {
                dst: t_res,
                lhs: t_a,
                rhs: t_b,
                is_64,
            });
            if matches!(w, Width::W32 | Width::W64) {
                self.push(WireOp::Subs {
                    dst: ZERO_REG,
                    lhs: t_res,
                    rhs: ZERO_REG,
                    is_64,
                });
            } else {
                self.emit_canonical_nzcv_8_16_logic(w, t_res);
            }
            self.emit_lazy_logic(op_code, t_res);
            let cond = map_cond(c, FlagKind::Sub64).ok_or(())?;
            return Ok(Some((
                BlockTerm::BranchCond {
                    cond,
                    target,
                    fallthrough,
                },
                true,
            )));
        }

        if matches!(w, Width::W32 | Width::W64) {
            if use_tst_branch {
                let nonzero = matches!(c, X86Cond::Ne | X86Cond::A);
                if rhs_is_imm {
                    let imm = read_imm(test, 1).ok_or(())? & width_mask(w);
                    if lf_live {
                        let t_imm = self.alloc_tmp();
                        self.emit_mov_imm(t_imm, imm);
                        let t_res = self.alloc_tmp();
                        self.push(WireOp::And {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_imm,
                            is_64,
                        });
                        self.emit_lazy_logic(op_code, t_res);
                    }
                    Ok(Some((
                        BlockTerm::TstBranch {
                            lhs: t_a,
                            rhs: ZERO_REG,
                            imm,
                            is_imm: true,
                            is_64,
                            nonzero,
                            target,
                            fallthrough,
                        },
                        true,
                    )))
                } else {
                    let t_b = self.emit_read_operand_direct(test, 1, w, guest_pc, insns_before);
                    if lf_live {
                        let t_res = self.alloc_tmp();
                        self.push(WireOp::And {
                            dst: t_res,
                            lhs: t_a,
                            rhs: t_b,
                            is_64,
                        });
                        self.emit_lazy_logic(op_code, t_res);
                    }
                    Ok(Some((
                        BlockTerm::TstBranch {
                            lhs: t_a,
                            rhs: t_b,
                            imm: 0,
                            is_imm: false,
                            is_64,
                            nonzero,
                            target,
                            fallthrough,
                        },
                        true,
                    )))
                }
            } else {
                let cond = map_cond(c, FlagKind::Logic64).ok_or(())?;
                let t_b = self.emit_read_operand_direct(test, 1, w, guest_pc, insns_before);
                let t_res = if lf_live { self.alloc_tmp() } else { ZERO_REG };
                self.push(WireOp::Ands {
                    dst: t_res,
                    lhs: t_a,
                    rhs: t_b,
                    is_64,
                });
                if lf_live {
                    self.emit_lazy_logic(op_code, t_res);
                }
                Ok(Some((
                    BlockTerm::BranchCond {
                        cond,
                        target,
                        fallthrough,
                    },
                    true,
                )))
            }
        } else {
            let t_b = self.emit_read_operand(test, 1, w, guest_pc, insns_before);
            if use_tst_branch {
                if lf_live {
                    let t_res = self.alloc_tmp();
                    self.push(WireOp::And {
                        dst: t_res,
                        lhs: t_a,
                        rhs: t_b,
                        is_64: false,
                    });
                    self.emit_lazy_logic(op_code, t_res);
                }
                let nonzero = matches!(c, X86Cond::Ne | X86Cond::A);
                Ok(Some((
                    BlockTerm::TstBranch {
                        lhs: t_a,
                        rhs: t_b,
                        imm: 0,
                        is_imm: false,
                        is_64: false,
                        nonzero,
                        target,
                        fallthrough,
                    },
                    true,
                )))
            } else {
                let t_res = self.alloc_tmp();
                self.push(WireOp::And {
                    dst: t_res,
                    lhs: t_a,
                    rhs: t_b,
                    is_64: false,
                });
                if lf_live {
                    self.emit_lazy_logic(op_code, t_res);
                }
                let cond = map_cond(c, FlagKind::Logic32).ok_or(())?;
                let t_chk = if matches!(
                    c,
                    X86Cond::S | X86Cond::Ns | X86Cond::L | X86Cond::Ge | X86Cond::Le | X86Cond::G
                ) {
                    let s = self.alloc_tmp();
                    self.push(WireOp::Sxt {
                        dst: s,
                        src: t_res,
                        from: w,
                        is_64: false,
                    });
                    s
                } else {
                    t_res
                };
                self.push(WireOp::Ands {
                    dst: ZERO_REG,
                    lhs: t_chk,
                    rhs: t_chk,
                    is_64: false,
                });
                Ok(Some((
                    BlockTerm::BranchCond {
                        cond,
                        target,
                        fallthrough,
                    },
                    true,
                )))
            }
        }
    }
}

/// Lift an x86-64 basic block starting at `rip` from `bytes`.
/// Stops cleanly at `is_boundary(cur_rip)`, terminators, unsupported instructions,
/// `max_insns = 48`, or `max_ops = 192`.
/// Returns `None` if `is_boundary(rip)` is true or zero instructions could be lifted.
pub fn lift_x64_block(
    rip: u64,
    bytes: &[u8],
    is_boundary: &impl Fn(u64) -> bool,
) -> Option<IrBlock> {
    let mut scratch = LiftScratch::default();
    lift_x64_block_with_scratch(rip, bytes, is_boundary, &mut scratch, false)
}

/// Lift an x86-64 basic block using reusable [`LiftScratch`] buffers.
pub fn lift_x64_block_with_scratch(
    rip: u64,
    bytes: &[u8],
    is_boundary: &impl Fn(u64) -> bool,
    scratch: &mut LiftScratch,
    fast_fp: bool,
) -> Option<IrBlock> {
    if is_boundary(rip) || bytes.is_empty() {
        return None;
    }

    // Phase 1: Decode candidate instructions up to MAX_INSNS using a single Decoder.
    let insns = &mut scratch.insns;
    insns.clear();
    let mut offset = 0usize;
    let mut cur_rip = rip;
    let mut decoder = Decoder::with_ip(64, bytes, rip, DecoderOptions::NONE);
    while insns.len() < MAX_INSNS && offset < bytes.len() && decoder.can_decode() {
        if !insns.is_empty() && is_boundary(cur_rip) {
            break;
        }
        let insn = decoder.decode();
        if insn.is_invalid() {
            break;
        }
        let len = insn.len();
        if len == 0 || offset + len > bytes.len() {
            break;
        }
        if !insn_is_liftable(&insn, fast_fp) {
            break;
        }
        let is_term = insn_is_terminator(insn.mnemonic());
        insns.push(insn);
        offset += len;
        cur_rip = insn.next_ip();
        if is_term {
            break;
        }
    }

    if insns.is_empty() {
        return None;
    }

    // Phase 2+3: Backward dead-flag liveness + emission.
    // If an instruction forces early truncation (e.g., dead-flag violation, missing in-block
    // NZCV, or MAX_OPS cap), truncate `insns` and re-run liveness so the new block exit
    // always preserves exact RFLAGS!
    // When all successor targets inside `bytes` unconditionally overwrite all arithmetic
    // flags, re-run once with `exit_lf_live = false` to drop dead exit lazy-flag updates.
    let mut exit_lf_live = true;
    loop {
        if insns.is_empty() {
            return None;
        }
        let liveness = compute_flag_liveness(insns, exit_lf_live);
        let mut em = Emitter::new(&mut scratch.ops, &mut scratch.sites);
        let mut in_block_nzcv: Option<FlagKind> = None;
        let mut emitted_insns = 0usize;
        let mut term: Option<BlockTerm> = None;
        let mut truncate_to: Option<usize> = None;

        let mut i = 0usize;
        while i < insns.len() {
            let ops_before = em.ops.len();
            let sites_before = em.sites.len();
            let insn = &insns[i];
            let next = insns.get(i + 1);
            let next_lf_live = liveness.get(i + 1).map(|l| l.lf_live).unwrap_or(exit_lf_live);
            // When checking fused CMP/TEST/ADD/SUB + Jcc, the fused pair replaces both instructions;
            // only fuse when Jcc is the last instruction (true since Jcc terminates decoding).
            match em.emit_insn(
                insn,
                next,
                emitted_insns as u32,
                liveness[i],
                next_lf_live,
                &mut in_block_nzcv,
            ) {
                Ok(Some((t, consumed_next))) => {
                    if em.ops.len() > MAX_OPS && emitted_insns > 0 {
                        em.ops.truncate(ops_before);
                        em.sites.truncate(sites_before);
                        truncate_to = Some(i);
                        break;
                    }
                    emitted_insns += if consumed_next { 2 } else { 1 };
                    term = Some(t);
                    break;
                }
                Ok(None) => {
                    if em.ops.len() > MAX_OPS && emitted_insns > 0 {
                        em.ops.truncate(ops_before);
                        em.sites.truncate(sites_before);
                        truncate_to = Some(i);
                        break;
                    }
                    emitted_insns += 1;
                    i += 1;
                }
                Err(()) => {
                    // Could not emit `insns[i]` (e.g., live flags on INC/DEC/IMUL/shift,
                    // Jcc/CMOVcc/SETcc with no in-block NZCV, or unmappable cond).
                    em.ops.truncate(ops_before);
                    em.sites.truncate(sites_before);
                    if i == 0 {
                        return None;
                    }
                    truncate_to = Some(i);
                    break;
                }
            }
        }

        if let Some(new_len) = truncate_to {
            insns.truncate(new_len);
            exit_lf_live = true;
            continue;
        }

        if emitted_insns == 0 {
            return None;
        }

        if term.is_none()
            && exit_lf_live
            && matches!(in_block_nzcv, Some(FlagKind::Add64 | FlagKind::Add32))
        {
            em.reset_tmps();
            em.emit_canonicalize_add_nzcv();
            if em.ops.len() > MAX_OPS && emitted_insns > 1 {
                insns.truncate(emitted_insns - 1);
                exit_lf_live = true;
                continue;
            }
        }

        let end_pc = insns[emitted_insns - 1].next_ip();
        let final_term = term.unwrap_or(BlockTerm::Fallthrough(end_pc));
        if exit_lf_live {
            let kills = match final_term {
                BlockTerm::Jump(t) => successor_kills_arith_flags(rip, bytes, t, fast_fp, is_boundary),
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
                | BlockTerm::CmpBranch {
                    target,
                    fallthrough,
                    ..
                }
                | BlockTerm::TstBranch {
                    target,
                    fallthrough,
                    ..
                } => {
                    successor_kills_arith_flags(rip, bytes, target, fast_fp, is_boundary)
                        && successor_kills_arith_flags(rip, bytes, fallthrough, fast_fp, is_boundary)
                }
                _ => false,
            };
            if kills {
                exit_lf_live = false;
                continue;
            }
        }
        let fault_sites = if em.sites.is_empty() {
            None
        } else {
            Some(em.sites.as_slice().into())
        };
        return Some(IrBlock {
            start_pc: rip,
            end_pc,
            guest_insns: emitted_insns as u32,
            ops: em.ops.clone(),
            term: final_term,
            fault_sites,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::interp::{exec_block_on_bus, IrBusFault, IrCpuState, IrMemBus};
    use crate::x64::cpu::Cpu64;
    use crate::x64::memory::{Memory, EXECUTE, PAGE, READ, WRITE};

    struct TestMemBus<'a>(&'a mut Memory);

    impl IrMemBus for TestMemBus<'_> {
        fn read_u8(&mut self, addr: u64) -> Result<u8, String> {
            let mut b = [0u8; 1];
            self.0
                .aot_read_checked(addr, &mut b)
                .ok_or_else(|| format!("read fault at {addr:#x}"))?;
            Ok(b[0])
        }
        fn read_u16(&mut self, addr: u64) -> Result<u16, String> {
            let mut b = [0u8; 2];
            self.0
                .aot_read_checked(addr, &mut b)
                .ok_or_else(|| format!("read fault at {addr:#x}"))?;
            Ok(u16::from_le_bytes(b))
        }
        fn read_u32(&mut self, addr: u64) -> Result<u32, String> {
            let mut b = [0u8; 4];
            self.0
                .aot_read_checked(addr, &mut b)
                .ok_or_else(|| format!("read fault at {addr:#x}"))?;
            Ok(u32::from_le_bytes(b))
        }
        fn read_u64(&mut self, addr: u64) -> Result<u64, String> {
            let mut b = [0u8; 8];
            self.0
                .aot_read_checked(addr, &mut b)
                .ok_or_else(|| format!("read fault at {addr:#x}"))?;
            Ok(u64::from_le_bytes(b))
        }
        fn read_u128(&mut self, addr: u64) -> Result<u128, String> {
            let mut buf = [0u8; 16];
            self.0
                .aot_read_checked(addr, &mut buf)
                .ok_or_else(|| format!("read fault at {addr:#x}"))?;
            Ok(u128::from_le_bytes(buf))
        }
        fn write_u8(&mut self, addr: u64, val: u8) -> Result<(), String> {
            self.0
                .aot_write_checked(addr, &[val])
                .ok_or_else(|| format!("write fault at {addr:#x}"))?;
            Ok(())
        }
        fn write_u16(&mut self, addr: u64, val: u16) -> Result<(), String> {
            self.0
                .aot_write_checked(addr, &val.to_le_bytes())
                .ok_or_else(|| format!("write fault at {addr:#x}"))?;
            Ok(())
        }
        fn write_u32(&mut self, addr: u64, val: u32) -> Result<(), String> {
            self.0
                .aot_write_checked(addr, &val.to_le_bytes())
                .ok_or_else(|| format!("write fault at {addr:#x}"))?;
            Ok(())
        }
        fn write_u64(&mut self, addr: u64, val: u64) -> Result<(), String> {
            self.0
                .aot_write_checked(addr, &val.to_le_bytes())
                .ok_or_else(|| format!("write fault at {addr:#x}"))?;
            Ok(())
        }
        fn write_u128(&mut self, addr: u64, val: u128) -> Result<(), String> {
            self.0
                .aot_write_checked(addr, &val.to_le_bytes())
                .ok_or_else(|| format!("write fault at {addr:#x}"))?;
            Ok(())
        }
    }

    const CODE_BASE: u64 = 0x10_0000;
    const DATA_BASE: u64 = 0x20_0000;
    const STACK_BASE: u64 = 0x30_0000;
    const GS_BASE: u64 = 0x40_0000;

    fn make_env(code: &[u8]) -> (Cpu64, Memory) {
        let mut mem = Memory::default();
        mem.map(CODE_BASE, PAGE, READ | WRITE).unwrap();
        mem.write(CODE_BASE, code).unwrap();
        mem.protect(CODE_BASE, PAGE, READ | EXECUTE).unwrap();
        mem.map(DATA_BASE, PAGE * 2, READ | WRITE).unwrap();
        mem.map(STACK_BASE, PAGE * 2, READ | WRITE).unwrap();
        mem.map(GS_BASE, PAGE, READ | WRITE).unwrap();
        let mut cpu = Cpu64::new(CODE_BASE, STACK_BASE + PAGE);
        cpu.gs_base = GS_BASE;
        (cpu, mem)
    }

    fn sync_to_ir(cpu: &Cpu64) -> IrCpuState {
        let mut ir = IrCpuState::new();
        for i in 0..16 {
            ir.gpr[i] = cpu.regs[i];
        }
        for i in 0..16 {
            ir.vec[i] = u128::from_le_bytes(cpu.xmm[i]);
        }
        ir.tpidr_el0 = cpu.gs_base;
        ir.pc = cpu.rip;
        ir.nzcv = ((((cpu.rflags >> 7) & 1) as u32) << 31)
            | ((((cpu.rflags >> 6) & 1) as u32) << 30)
            | (((((cpu.rflags & 1) ^ 1) & 1) as u32) << 29)
            | ((((cpu.rflags >> 11) & 1) as u32) << 28);
        ir.retired = cpu.retired;
        ir
    }

    fn sync_from_ir(cpu: &mut Cpu64, ir: &IrCpuState) {
        for i in 0..16 {
            cpu.regs[i] = ir.gpr[i];
        }
        for i in 0..16 {
            cpu.xmm[i] = ir.vec[i].to_le_bytes();
        }
        if ir.gpr[X64_LF_OP as usize] != LF_NONE {
            materialize_x64_flags(
                cpu,
                ir.gpr[X64_LF_OP as usize],
                ir.gpr[X64_LF_A as usize],
                ir.gpr[X64_LF_B as usize],
                ir.gpr[X64_LF_RES as usize],
            );
        }
        cpu.rip = ir.pc;
        cpu.retired = ir.retired;
    }

    fn clone_test_mem(src: &mut Memory, code: &[u8]) -> Memory {
        let mut dst = Memory::default();
        dst.map(CODE_BASE, PAGE, READ | WRITE).unwrap();
        dst.write(CODE_BASE, code).unwrap();
        dst.protect(CODE_BASE, PAGE, READ | EXECUTE).unwrap();
        dst.map(DATA_BASE, PAGE * 2, READ | WRITE).unwrap();
        dst.map(STACK_BASE, PAGE * 2, READ | WRITE).unwrap();
        dst.map(GS_BASE, PAGE, READ | WRITE).unwrap();
        let mut buf = vec![0u8; PAGE as usize];
        for page in [
            DATA_BASE,
            DATA_BASE + PAGE,
            STACK_BASE,
            STACK_BASE + PAGE,
            GS_BASE,
        ] {
            if src.aot_entry_executable(page) {
                continue;
            }
            if src.aot_read_checked(page, &mut buf).is_some() {
                dst.write(page, &buf).unwrap();
            } else {
                dst.virtual_protect(
                    page,
                    PAGE,
                    crate::mem::PAGE_READWRITE | crate::mem::PAGE_GUARD,
                )
                .unwrap();
            }
        }
        let ro_page = 0x50_0000;
        if src.aot_read_checked(ro_page, &mut buf).is_some() {
            dst.map(ro_page, PAGE, READ | WRITE).unwrap();
            dst.write(ro_page, &buf).unwrap();
            dst.protect(ro_page, PAGE, READ).unwrap();
        }
        dst
    }

    fn assert_equiv(code: &[u8], init_cpu: Cpu64, init_mem: Memory) -> IrBlock {
        assert_equiv_with_boundary(code, init_cpu, init_mem, &|_| false)
    }

    fn assert_equiv_with_boundary(
        code: &[u8],
        init_cpu: Cpu64,
        init_mem: Memory,
        is_boundary: &impl Fn(u64) -> bool,
    ) -> IrBlock {
        let block = lift_x64_block(init_cpu.rip, code, is_boundary)
            .expect("expected block to lift");

        // Reference via Cpu64::step_fallback.
        let mut init_mem = init_mem;
        let mut ref_cpu = init_cpu.clone();
        let mut ref_mem = clone_test_mem(&mut init_mem, code);
        for _ in 0..block.guest_insns {
            ref_cpu.step_fallback(&mut ref_mem).unwrap();
        }

        // Lifted via exec_block_on_bus.
        let mut ir_cpu = init_cpu;
        let mut ir_mem = init_mem;
        let mut ir_state = sync_to_ir(&ir_cpu);
        let next_pc = exec_block_on_bus(&block, &mut ir_state, &mut TestMemBus(&mut ir_mem))
            .expect("lifted block should succeed");
        sync_from_ir(&mut ir_cpu, &ir_state);
        assert_eq!(next_pc, ir_cpu.rip);

        assert_eq!(ir_cpu.rip, ref_cpu.rip, "RIP mismatch");
        assert_eq!(ir_cpu.regs, ref_cpu.regs, "GPR mismatch");
        assert_eq!(ir_cpu.xmm, ref_cpu.xmm, "XMM mismatch");
        assert_eq!(
            ir_cpu.rflags, ref_cpu.rflags,
            "RFLAGS mismatch: ir={:#x} ref={:#x}",
            ir_cpu.rflags, ref_cpu.rflags
        );
        assert_eq!(ir_cpu.retired, ref_cpu.retired, "retired mismatch");

        let mut ref_data = vec![0u8; PAGE as usize];
        let mut ir_data = vec![0u8; PAGE as usize];
        for base in [DATA_BASE, STACK_BASE, GS_BASE] {
            ref_mem.read(base, &mut ref_data).unwrap();
            ir_mem.read(base, &mut ir_data).unwrap();
            assert_eq!(ir_data, ref_data, "memory mismatch at {base:#x}");
        }
        block
    }

    fn assert_fault_equiv(
        code: &[u8],
        init_cpu: Cpu64,
        init_mem: Memory,
        expected_rip: u64,
        expected_insns: u32,
    ) -> IrBusFault {
        let block = lift_x64_block(init_cpu.rip, code, &|_| false).expect("block should lift");

        // Reference via Cpu64::step_fallback until error.
        let mut init_mem = init_mem;
        let mut ref_cpu = init_cpu.clone();
        let mut ref_mem = clone_test_mem(&mut init_mem, code);
        let mut ref_fault = false;
        for _ in 0..block.guest_insns {
            if ref_cpu.step_fallback(&mut ref_mem).is_err() {
                ref_fault = true;
                break;
            }
        }
        assert!(ref_fault, "reference should have faulted");
        assert_eq!(ref_cpu.rip, expected_rip);
        assert_eq!(ref_cpu.retired, init_cpu.retired + expected_insns as u64);

        // Lifted via exec_block_on_bus.
        let mut ir_cpu = init_cpu;
        let mut ir_mem = init_mem;
        let mut ir_state = sync_to_ir(&ir_cpu);
        let err = exec_block_on_bus(&block, &mut ir_state, &mut TestMemBus(&mut ir_mem))
            .expect_err("lifted block should have faulted");
        sync_from_ir(&mut ir_cpu, &ir_state);

        assert_eq!(err.pc, expected_rip, "fault RIP mismatch");
        assert_eq!(err.insns_before, expected_insns, "insns_before mismatch");
        assert_eq!(ir_cpu.rip, ref_cpu.rip, "post-fault RIP mismatch");
        assert_eq!(ir_cpu.regs, ref_cpu.regs, "post-fault GPR mismatch");
        assert_eq!(ir_cpu.rflags, ref_cpu.rflags, "post-fault RFLAGS mismatch");
        assert_eq!(ir_cpu.retired, ref_cpu.retired, "post-fault retired mismatch");
        err
    }

    #[test]
    fn materialize_flags_matches_cpu64_arith_and_logic() {
        let samples: &[(u64, u64)] = &[
            (0, 0),
            (0, 1),
            (1, 1),
            (0x0F, 0x01),
            (0x7F, 0x01),
            (0x80, 0x80),
            (0xFF, 0x01),
            (0x7FFF, 0x0001),
            (0xFFFF, 0x0001),
            (0x7FFF_FFFF, 1),
            (0xFFFF_FFFF, 1),
            (0x7FFF_FFFF_FFFF_FFFF, 1),
            (u64::MAX, 1),
            (0x1234_5678_9ABC_DEF0, 0x0FEDCBA9_8765_4321),
        ];
        for &(a, b) in samples {
            for &(op_add, op_sub, op_log, mask) in &[
                (LF_ADD64, LF_SUB64, LF_LOGIC64, u64::MAX),
                (LF_ADD32, LF_SUB32, LF_LOGIC32, u32::MAX as u64),
                (LF_ADD16, LF_SUB16, LF_LOGIC16, u16::MAX as u64),
                (LF_ADD8, LF_SUB8, LF_LOGIC8, u8::MAX as u64),
            ] {
                let code = match mask {
                    u64::MAX => [0x48, 0x01, 0xD8].as_slice(), // add rax, rbx
                    0xFFFF_FFFF => [0x01, 0xD8].as_slice(),    // add eax, ebx
                    0xFFFF => [0x66, 0x01, 0xD8].as_slice(),   // add ax, bx
                    _ => [0x00, 0xD8].as_slice(),              // add al, bl
                };
                let (mut rc, mut rm) = make_env(code);
                rc.regs[0] = a;
                rc.regs[3] = b;
                rc.rflags |= AF | CF | OF;
                rc.step_fallback(&mut rm).unwrap();
                let mut lc = Cpu64::new(CODE_BASE, STACK_BASE);
                lc.rflags |= AF | CF | OF;
                materialize_x64_flags(&mut lc, op_add, a, b, a.wrapping_add(b));
                assert_eq!(lc.rflags, rc.rflags, "ADD mask={mask:#x} a={a:#x} b={b:#x}");

                let code_sub = match mask {
                    u64::MAX => [0x48, 0x29, 0xD8].as_slice(),
                    0xFFFF_FFFF => [0x29, 0xD8].as_slice(),
                    0xFFFF => [0x66, 0x29, 0xD8].as_slice(),
                    _ => [0x28, 0xD8].as_slice(),
                };
                let (mut rc, mut rm) = make_env(code_sub);
                rc.regs[0] = a;
                rc.regs[3] = b;
                rc.rflags |= AF | CF | OF;
                rc.step_fallback(&mut rm).unwrap();
                let mut lc = Cpu64::new(CODE_BASE, STACK_BASE);
                lc.rflags |= AF | CF | OF;
                materialize_x64_flags(&mut lc, op_sub, a, b, a.wrapping_sub(b));
                assert_eq!(lc.rflags, rc.rflags, "SUB mask={mask:#x} a={a:#x} b={b:#x}");

                let code_and = match mask {
                    u64::MAX => [0x48, 0x21, 0xD8].as_slice(),
                    0xFFFF_FFFF => [0x21, 0xD8].as_slice(),
                    0xFFFF => [0x66, 0x21, 0xD8].as_slice(),
                    _ => [0x20, 0xD8].as_slice(),
                };
                let (mut rc, mut rm) = make_env(code_and);
                rc.regs[0] = a;
                rc.regs[3] = b;
                rc.rflags |= AF | CF | OF; // Verify AF/CF/OF are cleared!
                rc.step_fallback(&mut rm).unwrap();
                let mut lc = Cpu64::new(CODE_BASE, STACK_BASE);
                lc.rflags |= AF | CF | OF;
                materialize_x64_flags(&mut lc, op_log, a, b, a & b);
                assert_eq!(lc.rflags, rc.rflags, "AND mask={mask:#x} a={a:#x} b={b:#x}");
            }
        }
    }

    #[test]
    fn alu_aliasing_and_dead_flag_elimination() {
        // add rax, rax; sub eax, ebx; and rax, rbx; or rax, rcx; xor rdx, rdx; neg rcx; not r8
        let code: &[u8] = &[
            0x48, 0x01, 0xC0, // add rax, rax (aliasing dst == lhs == rhs)
            0x29, 0xD8, // sub eax, ebx (32-bit zero-extends)
            0x48, 0x21, 0xD8, // and rax, rbx
            0x48, 0x09, 0xC8, // or rax, rcx
            0x31, 0xD2, // xor edx, edx
            0x48, 0xF7, 0xD9, // neg rcx
            0x49, 0xF7, 0xD0, // not r8
            0x48, 0x0F, 0xC8, // bswap rax
            0x48, 0x98, // cdqe
        ];
        let (mut cpu, mem) = make_env(code);
        cpu.regs[0] = 0x8000_0000_7FFF_FFFF;
        cpu.regs[1] = 0x1234;
        cpu.regs[2] = 0xDEAD_BEEF_CAFE_BABE;
        cpu.regs[3] = 0x0000_0000_F0F0_0F0F;
        cpu.regs[8] = 0x55AA_55AA_1122_3344;
        cpu.rflags |= AF | CF | OF;
        let blk = assert_equiv(code, cpu, mem);
        // Dead-flag elimination: only `neg rcx` (last flag writer before non-flag `not`/`bswap`/`cdqe`)
        // should emit SetLazyFlags!
        let lf_writes = blk
            .ops
            .iter()
            .filter(|op| matches!(op, WireOp::SetLazyFlags { .. }))
            .count();
        assert_eq!(lf_writes, 1, "expected exactly 1 lazy flag update, got {lf_writes}");
    }

    #[test]
    fn inc_dec_imul_shifts_when_flags_dead_and_blocked_when_live() {
        // inc rax; dec ebx; imul rax, rcx, 7; shl rax, 3; shr rbx, 2; sar rcx, 1; ror r8, 5; add rax, 1
        let code: &[u8] = &[
            0x48, 0xFF, 0xC0, // inc rax
            0xFF, 0xCB, // dec ebx
            0x48, 0x6B, 0xC1, 0x07, // imul rax, rcx, 7
            0x48, 0xC1, 0xE0, 0x03, // shl rax, 3
            0xC1, 0xEB, 0x02, // shr ebx, 2
            0x48, 0xD1, 0xF9, // sar rcx, 1
            0x49, 0xC1, 0xC8, 0x05, // ror r8, 5
            0x48, 0x83, 0xC0, 0x01, // add rax, 1 (kills flags of everything above!)
        ];
        let (mut cpu, mem) = make_env(code);
        cpu.regs[0] = 0x1111;
        cpu.regs[1] = -99i64 as u64;
        cpu.regs[3] = 0x100;
        cpu.regs[8] = 0x8123_4567_89AB_CDEF;
        assert_equiv(code, cpu, mem);

        // Standalone `inc rax` now lifts unconditionally while preserving CF bit-exact!
        let inc_only: &[u8] = &[0x48, 0xFF, 0xC0];
        for &init_cf in &[0u64, CF] {
            let (mut cpu, mem) = make_env(inc_only);
            cpu.regs[0] = u64::MAX;
            cpu.rflags = (cpu.rflags & !ARITH) | init_cf;
            assert_equiv(inc_only, cpu, mem);
        }
    }

    #[test]
    fn mov_movzx_movsx_movsxd_lea_gs_and_addr32() {
        let code: &[u8] = &[
            0x65, 0x48, 0x8B, 0x04, 0x25, 0x10, 0x00, 0x00, 0x00, // mov rax, gs:[0x10]
            0x48, 0x63, 0xC8, // movsxd rcx, eax
            0x48, 0x0F, 0xB6, 0x14, 0x5E, // movzx rdx, byte ptr [rsi + rbx*2]
            0x4C, 0x0F, 0xBF, 0x46, 0x04, // movsx r8, word ptr [rsi + 4]
            0x65, 0x4C, 0x8D, 0x4C, 0x9E, 0x08, // lea r9, gs:[rsi + rbx*4 + 8] (LEA ignores GS!)
            0x67, 0x44, 0x8B, 0x56, 0x04, // mov r10d, [esi + 4] (32-bit addr mask)
            0x4C, 0x8D, 0x1D, 0x00, 0x00, 0x00, 0x00, // lea r11, [rip + 0]
            0x66, 0x41, 0x89, 0xC4, // mov r12w, ax (preserves upper 48 bits)
            0x41, 0x88, 0xC5, // mov r13b, al (preserves upper 56 bits)
        ];
        let (mut cpu, mut mem) = make_env(code);
        mem.write_int(GS_BASE + 0x10, 8, (-42i64) as u64).unwrap();
        mem.write_int(DATA_BASE + 6, 1, 0xFE).unwrap();
        mem.write_int(DATA_BASE + 4, 2, 0x8001).unwrap();
        cpu.regs[6] = DATA_BASE; // rsi
        cpu.regs[3] = 3; // rbx
        cpu.regs[12] = 0xAAAA_BBBB_CCCC_DDDD;
        cpu.regs[13] = 0x1111_2222_3333_4444;
        assert_equiv(code, cpu, mem);
    }

    #[test]
    fn push_pop_call_ret_including_rsp_edge_cases() {
        let code: &[u8] = &[
            0x54, // push rsp (pushes old RSP)
            0x58, // pop rax
            0x48, 0x83, 0xEC, 0x10, // sub rsp, 0x10
            0x48, 0xC7, 0x04, 0x24, 0x78, 0x56, 0x34, 0x12, // mov qword [rsp], 0x12345678
            0x5C, // pop rsp (loads 0x12345678 into RSP without adding 8!)
        ];
        let (cpu, mem) = make_env(code);
        assert_equiv(code, cpu, mem);

        // CALL direct
        let call_dir: &[u8] = &[
            0x48, 0xB8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, // mov rax, imm64
            0xE8, 0x20, 0x00, 0x00, 0x00, // call +0x20
        ];
        let (cpu, mem) = make_env(call_dir);
        assert_equiv(call_dir, cpu, mem);

        // CALL [rsp] (reads target from [rsp] BEFORE decrementing rsp!)
        let call_ind: &[u8] = &[0xFF, 0x14, 0x24]; // call qword ptr [rsp]
        let (cpu, mut mem) = make_env(call_ind);
        mem.write_int(cpu.regs[4], 8, CODE_BASE + 0x80).unwrap();
        assert_equiv(call_ind, cpu, mem);

        // RET imm16
        let ret_imm: &[u8] = &[0xC2, 0x10, 0x00]; // ret 0x10
        let (cpu, mut mem) = make_env(ret_imm);
        mem.write_int(cpu.regs[4], 8, CODE_BASE + 0x40).unwrap();
        assert_equiv(ret_imm, cpu, mem);

        // POP [rsp + 8] (effective address uses post-increment RSP)
        let pop_rsp: &[u8] = &[0x8F, 0x44, 0x24, 0x08]; // pop qword ptr [rsp + 8]
        let (cpu, mut mem) = make_env(pop_rsp);
        mem.write_int(cpu.regs[4], 8, 0xCAFE_BABE_DEAD_BEEF).unwrap();
        assert_equiv(pop_rsp, cpu, mem);
    }

    #[test]
    fn cmp_test_jcc_fusion_and_cmov_setcc() {
        let pairs: &[(u64, u64)] = &[
            (5, 5),
            (5, 10),
            (10, 5),
            ((-5i64) as u64, 5),
            (0, 0xFFFF_FFFF_FFFF_FFFF),
        ];
        // Test all 14 non-parity Jcc with CMP rax, rbx (64-bit)
        let jcc_opcodes: &[u8] = &[
            0x74, 0x75, 0x72, 0x73, 0x76, 0x77, 0x7C, 0x7D, 0x7E, 0x7F, 0x78, 0x79, 0x70, 0x71,
        ];
        for &op in jcc_opcodes {
            let code = [0x48, 0x39, 0xD8, op, 0x10]; // cmp rax, rbx; jcc +0x10
            for &(a, b) in pairs {
                let (mut cpu, mem) = make_env(&code);
                cpu.regs[0] = a;
                cpu.regs[3] = b;
                assert_equiv(&code, cpu, mem);
            }
            // TEST rax, rbx; jcc +0x10
            let tcode = [0x48, 0x85, 0xD8, op, 0x10];
            for &(a, b) in pairs {
                let (mut cpu, mem) = make_env(&tcode);
                cpu.regs[0] = a;
                cpu.regs[3] = b;
                assert_equiv(&tcode, cpu, mem);
            }
        }

        // 8-bit CMP/TEST + Jcc
        let cmp8 = [0x38, 0xD8, 0x7C, 0x10]; // cmp al, bl; jl +0x10
        for &(a, b) in &[(0x7Fu64, 0x80u64), (0x80, 0x7F), (0x10, 0x10)] {
            let (mut cpu, mem) = make_env(&cmp8);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            assert_equiv(&cmp8, cpu, mem);
        }
        let test8 = [0x84, 0xC0, 0x78, 0x10]; // test al, al; js +0x10
        for &a in &[0x00u64, 0x7F, 0x80, 0xFF] {
            let (mut cpu, mem) = make_env(&test8);
            cpu.regs[0] = a;
            assert_equiv(&test8, cpu, mem);
        }

        // CMOVcc (32-bit zero-extends even when false!) + SETcc
        let cmov_code: &[u8] = &[
            0x48, 0x39, 0xD8, // cmp rax, rbx
            0x0F, 0x44, 0xCA, // cmove ecx, edx
            0x66, 0x0F, 0x4F, 0xF3, // cmovg si, bx
            0x41, 0x0F, 0x9C, 0xC0, // setl r8b
        ];
        for &(a, b) in pairs {
            let (mut cpu, mem) = make_env(cmov_code);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            cpu.regs[1] = 0xDEAD_BEEF_1111_2222;
            cpu.regs[2] = 0xCAFE_BABE_3333_4444;
            cpu.regs[6] = 0xAAAA_BBBB_CCCC_DDDD;
            cpu.regs[8] = 0x1111_2222_3333_44FF;
            assert_equiv(cmov_code, cpu, mem);
        }

        // ADD followed by JA now lifts cleanly via canonicalized NZCV + BranchCond(Hi).
        let add_ja = [0x48, 0x01, 0xD8, 0x77, 0x10];
        let blk = lift_x64_block(CODE_BASE, &add_ja, &|_| false).unwrap();
        assert_eq!(blk.guest_insns, 2);
        for &(a, b) in &[(0u64, 0u64), (1, 2), (u64::MAX, 1)] {
            let (mut cpu, mem) = make_env(&add_ja);
            cpu.regs[0] = a;
            cpu.regs[3] = b;
            assert_equiv(&add_ja, cpu, mem);
        }
    }

    #[test]
    fn sse_upper_lane_exactness() {
        let code: &[u8] = &[
            0x66, 0x48, 0x0F, 0x6E, 0xC0, // movq xmm0, rax (zeros upper 64 bits)
            0x66, 0x0F, 0x6E, 0xCB, // movd xmm1, ebx (zeros upper 96 bits)
            0x0F, 0x28, 0xD0, // movaps xmm2, xmm0 (full 128-bit)
            0x0F, 0x11, 0x16, // movups [rsi], xmm2
            0x66, 0x0F, 0x6F, 0x1E, // movdqa xmm3, [rsi]
            0xF3, 0x0F, 0x6F, 0x1E, // movdqu xmm6, [rsi]
            0xF3, 0x0F, 0x10, 0x26, // movss xmm4, [rsi] (zeros upper 96 bits!)
            0xF2, 0x0F, 0x10, 0x6E, 0x08, // movsd xmm5, [rsi+8] (zeros upper 64 bits!)
            0xF3, 0x0F, 0x11, 0x66, 0x10, // movss [rsi+16], xmm4
            0xF2, 0x0F, 0x11, 0x6E, 0x18, // movsd [rsi+24], xmm5
            0x66, 0x48, 0x0F, 0x7E, 0xC9, // movq rcx, xmm1
            0x66, 0x0F, 0x7E, 0xC2, // movd edx, xmm0
        ];
        let (mut cpu, mem) = make_env(code);
        cpu.regs[0] = 0x1122_3344_5566_7788;
        cpu.regs[3] = 0xAABB_CCDD;
        cpu.regs[6] = DATA_BASE;
        for xmm in &mut cpu.xmm {
            *xmm = [0xFF; 16];
        }
        assert_equiv(code, cpu, mem);

        // Reg->reg MOVSS/MOVSD preserve upper lanes bit-for-bit.
        let rr_code: &[u8] = &[
            0xF3, 0x0F, 0x10, 0xC1, // movss xmm0, xmm1
            0xF2, 0x0F, 0x10, 0xD3, // movsd xmm2, xmm3
            0xF3, 0x0F, 0x10, 0xE4, // movss xmm4, xmm4 (aliasing)
        ];
        let (mut rr_cpu, rr_mem) = make_env(rr_code);
        rr_cpu.xmm[0] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x01];
        rr_cpu.xmm[1] = [0xA0, 0xA1, 0xA2, 0xA3, 0xB0, 0xB1, 0xB2, 0xB3, 0xC0, 0xC1, 0xC2, 0xC3, 0xD0, 0xD1, 0xD2, 0xD3];
        rr_cpu.xmm[2] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38];
        rr_cpu.xmm[3] = [0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xF0, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7];
        rr_cpu.xmm[4] = [0x7F, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x8B, 0x8C, 0x8D, 0x8E, 0x8F];
        assert_equiv(rr_code, rr_cpu, rr_mem);
    }

    #[test]
    fn exact_fault_rip_retired_and_atomic_state() {
        // Unmapped load after 2 ALU instructions.
        let code: &[u8] = &[
            0x48, 0x83, 0xC0, 0x05, // add rax, 5 (sets flags -> must survive fault!)
            0x48, 0x83, 0xC3, 0x01, // add rbx, 1 (sets flags -> must survive fault!)
            0x48, 0x8B, 0x09, // mov rcx, [rcx] -> FAULT!
            0x48, 0x83, 0xC0, 0x01, // add rax, 1
        ];
        let (mut cpu, mem) = make_env(code);
        cpu.regs[0] = 10;
        cpu.regs[3] = 20;
        cpu.regs[1] = 0xDEAD_0000; // unmapped
        assert_fault_equiv(code, cpu, mem, CODE_BASE + 8, 2);

        // PAGE_GUARD read fault preserves pre-fault registers and exact RIP.
        let guard_addr = DATA_BASE + PAGE;
        let (mut cpu, mut mem) = make_env(code);
        mem.virtual_protect(
            guard_addr,
            PAGE,
            crate::mem::PAGE_READWRITE | crate::mem::PAGE_GUARD,
        )
        .unwrap();
        cpu.regs[1] = guard_addr;
        assert_fault_equiv(code, cpu, mem, CODE_BASE + 8, 2);

        // Faulting RMW `add [rdx], rax` on read-only page must NOT mutate RFLAGS or [rdx]!
        let rmw: &[u8] = &[
            0x48, 0x83, 0xC0, 0x01, // add rax, 1 (sets flags!)
            0x48, 0x01, 0x02, // add [rdx], rax (loads ok, store faults!)
        ];
        let ro_page = 0x50_0000;
        let (mut cpu, mut mem) = make_env(rmw);
        mem.map(ro_page, PAGE, READ).unwrap();
        cpu.regs[0] = 0x10;
        cpu.regs[2] = ro_page;
        assert_fault_equiv(rmw, cpu, mem, CODE_BASE + 4, 1);

        // Faulting PUSH must NOT decrement RSP!
        let push_fault: &[u8] = &[0x50]; // push rax
        let (mut cpu, mem) = make_env(push_fault);
        cpu.regs[4] = 0xDEAD_1000; // unmapped stack
        assert_fault_equiv(push_fault, cpu, mem, CODE_BASE, 0);

        // Faulting RET must NOT increment RSP!
        let ret_fault: &[u8] = &[0xC3]; // ret
        let (mut cpu, mem) = make_env(ret_fault);
        cpu.regs[4] = 0xDEAD_1000;
        assert_fault_equiv(ret_fault, cpu, mem, CODE_BASE, 0);
    }

    #[test]
    fn boundaries_and_rejections() {
        let code: &[u8] = &[
            0x48, 0x83, 0xC0, 0x01, // 0x100000: add rax, 1
            0x48, 0x83, 0xC3, 0x02, // 0x100004: add rbx, 2
            0x48, 0x83, 0xC1, 0x03, // 0x100008: add rcx, 3
        ];
        // Start PC is boundary -> None.
        assert!(lift_x64_block(CODE_BASE, code, &|pc| pc == CODE_BASE).is_none());
        // Mid-block boundary stops before it and keeps flags exact at truncation point!
        let (cpu, mem) = make_env(code);
        let blk = assert_equiv_with_boundary(code, cpu, mem, &|pc| pc == CODE_BASE + 4);
        assert_eq!(blk.guest_insns, 1);
        assert_eq!(blk.end_pc, CODE_BASE + 4);

        // Reject unsupported LOCK SUB, REP MOVSQ, FS:, AH, and standalone JP.
        assert!(lift_x64_block(CODE_BASE, &[0xF0, 0x48, 0x29, 0x01], &|_| false).is_none());
        assert!(lift_x64_block(CODE_BASE, &[0xF3, 0x48, 0xA5], &|_| false).is_none());
        assert!(lift_x64_block(CODE_BASE, &[0x64, 0x48, 0x8B, 0x00], &|_| false).is_none());
        assert!(lift_x64_block(CODE_BASE, &[0x88, 0xE0], &|_| false).is_none());
        assert!(lift_x64_block(CODE_BASE, &[0x7A, 0x10], &|_| false).is_none());
    }

    #[test]
    fn zero_copy_aliasing_and_add_sub_branch_zero_fusion() {
        // 1. Aliasing zero-copy ops with live flags at exit:
        //    add rax, rax; sub rax, rax; xor rax, rax; add eax, eax
        //    Also test each individually so live lazy-flag saving is verified on aliasing dst == rhs!
        for &(name, code, init_rax) in &[
            (
                "add rax, rax",
                [0x48u8, 0x01, 0xC0].as_slice(),
                0x7FFF_FFFF_FFFF_FFFFu64,
            ),
            (
                "sub rax, rax",
                [0x48u8, 0x29, 0xC0].as_slice(),
                0x8000_0000_0000_0001u64,
            ),
            (
                "xor rax, rax",
                [0x48u8, 0x31, 0xC0].as_slice(),
                0xDEAD_BEEF_CAFE_BABEu64,
            ),
            (
                "add eax, eax",
                [0x01u8, 0xC0].as_slice(),
                0xDEAD_BEEF_8000_0001u64,
            ),
            (
                "sub eax, eax",
                [0x29u8, 0xC0].as_slice(),
                0xDEAD_BEEF_1234_5678u64,
            ),
            (
                "and rax, rax",
                [0x48u8, 0x21, 0xC0].as_slice(),
                0xFEDC_BA98_7654_3210u64,
            ),
            (
                "or eax, eax",
                [0x09u8, 0xC0].as_slice(),
                0xAAAA_BBBB_0000_0000u64,
            ),
        ] {
            let (mut cpu, mem) = make_env(code);
            cpu.regs[0] = init_rax;
            cpu.rflags |= AF | CF | OF;
            let blk = assert_equiv(code, cpu, mem);
            let max_ops = if name.starts_with("add ") { 18 } else { 5 };
            assert!(
                blk.ops.len() <= max_ops,
                "{name} emitted too many ops ({}): {:?}",
                blk.ops.len(),
                blk.ops
            );
        }

        // Combined sequence verifies dead-flag elimination on zero-copy ops (1 op each for first 3).
        let seq: &[u8] = &[
            0x48, 0x01, 0xC0, // add rax, rax
            0x48, 0x29, 0xC0, // sub rax, rax
            0x48, 0x31, 0xC0, // xor rax, rax
            0x01, 0xC0, // add eax, eax
        ];
        let (mut cpu, mem) = make_env(seq);
        cpu.regs[0] = 0x1234_5678_9ABC_DEF0;
        cpu.rflags |= AF | CF | OF;
        let blk = assert_equiv(seq, cpu, mem);
        assert_eq!(
            blk.ops.len(),
            20,
            "expected 1+1+1+3+14(canonicalize_add_nzcv)=20 ops, got {:?}",
            blk.ops
        );

        // 2. 64-bit and 32-bit ADD/SUB + JE/JNE fused to BlockTerm::BranchZero (taken & not-taken + exact rflags).
        let cases: &[(&str, &[u8], bool, bool, u64, u64)] = &[
            // (name, bytes, is_64, nonzero, init_rax, init_rbx)
            ("sub64_imm_jne", &[0x48, 0x83, 0xE8, 0x01, 0x75, 0x10], true, true, 2, 0),
            ("sub64_imm_jne", &[0x48, 0x83, 0xE8, 0x01, 0x75, 0x10], true, true, 1, 0),
            ("sub64_imm_je", &[0x48, 0x83, 0xE8, 0x01, 0x74, 0x10], true, false, 1, 0),
            ("sub64_imm_je", &[0x48, 0x83, 0xE8, 0x01, 0x74, 0x10], true, false, 0, 0),
            ("add64_imm_je", &[0x48, 0x83, 0xC0, 0x01, 0x74, 0x10], true, false, u64::MAX, 0),
            ("add64_imm_jne", &[0x48, 0x83, 0xC0, 0x01, 0x75, 0x10], true, true, u64::MAX, 0),
            ("sub32_imm_jne", &[0x83, 0xE8, 0x01, 0x75, 0x10], false, true, 0xDEAD_0000_0000_0001, 0),
            ("sub32_imm_je", &[0x83, 0xE8, 0x01, 0x74, 0x10], false, false, 0xDEAD_0000_0000_0001, 0),
            ("add32_imm_je", &[0x83, 0xC0, 0x01, 0x74, 0x10], false, false, 0xDEAD_0000_FFFF_FFFF, 0),
            ("add32_imm_jne", &[0x83, 0xC0, 0x01, 0x75, 0x10], false, true, 0xDEAD_0000_FFFF_FFFE, 0),
            ("sub64_self_je", &[0x48, 0x29, 0xC0, 0x74, 0x10], true, false, 0x5555, 0),
            ("add64_reg_jne", &[0x48, 0x01, 0xD8, 0x75, 0x10], true, true, 0x10, (-0x10i64) as u64),
            ("add32_reg_je", &[0x01, 0xD8, 0x74, 0x10], false, false, 0xABCD_0000_8000_0000, 0x1111_0000_8000_0000),
        ];
        for &(name, bytes, is_64, nonzero, init_rax, init_rbx) in cases {
            let (mut cpu, mem) = make_env(bytes);
            cpu.regs[0] = init_rax;
            cpu.regs[3] = init_rbx;
            cpu.rflags |= AF | CF | OF;
            let blk = assert_equiv(bytes, cpu, mem);
            assert!(
                matches!(
                    blk.term,
                    BlockTerm::BranchZero {
                        reg: 0,
                        is_64: b64,
                        nonzero: nz,
                        ..
                    } if b64 == is_64 && nz == nonzero
                ),
                "{name}: expected BranchZero(is_64={is_64}, nonzero={nonzero}), got {:?}",
                blk.term
            );
            assert_eq!(blk.guest_insns, 2, "{name}: expected 2 fused insns");
        }

        // Faulting memory op1 on fused `add rax, [rdx]; jne +0x10` must stay fault-atomic!
        let mem_fused: &[u8] = &[0x48, 0x03, 0x02, 0x75, 0x10]; // add rax, [rdx]; jne +0x10
        let (mut cpu, mem) = make_env(mem_fused);
        cpu.regs[0] = 42;
        cpu.regs[2] = 0xDEAD_0000;
        assert_fault_equiv(mem_fused, cpu, mem, CODE_BASE, 0);

        // 3. Cross-block dead-flag elimination on typical loop:
        //    0x100000: add rbx, rcx     (48 01 CB)
        //    0x100003: add rcx, 7       (48 83 C1 07)
        //    0x100007: sub rax, 1       (48 83 E8 01)
        //    0x10000B: jne 0x100000     (75 F3)
        //    0x10000D: add rdx, 1       (48 83 C2 01) -> kills flags on fallthrough!
        let loop_code: &[u8] = &[
            0x48, 0x01, 0xCB, // add rbx, rcx
            0x48, 0x83, 0xC1, 0x07, // add rcx, 7
            0x48, 0x83, 0xE8, 0x01, // sub rax, 1
            0x75, 0xF3, // jne -13 (0x100000)
            0x48, 0x83, 0xC2, 0x01, // add rdx, 1 (kills flags!)
        ];
        let loop_blk = lift_x64_block(CODE_BASE, loop_code, &|_| false).unwrap();
        assert_eq!(loop_blk.guest_insns, 4);
        assert_eq!(
            loop_blk.ops.len(),
            3,
            "expected 3 IR ops for dead-flag loop, got {:?}",
            loop_blk.ops
        );
        assert!(matches!(
            loop_blk.term,
            BlockTerm::BranchZero {
                reg: 0,
                is_64: true,
                nonzero: true,
                target: CODE_BASE,
                fallthrough,
            } if fallthrough == CODE_BASE + 13
        ));

        // Execute loop + fallthrough block and compare full state (incl. rflags!) vs Cpu64::step_fallback.
        let ft_blk =
            lift_x64_block(CODE_BASE + 13, &loop_code[13..], &|_| false).unwrap();
        let (mut ir_cpu, mut ir_mem) = make_env(loop_code);
        ir_cpu.regs[0] = 5; // rax = iterations
        ir_cpu.regs[1] = 3; // rcx
        ir_cpu.regs[2] = 10; // rdx
        ir_cpu.regs[3] = 1; // rbx
        ir_cpu.rflags |= AF | CF | OF;
        let mut ref_cpu = ir_cpu.clone();
        let mut ref_mem = clone_test_mem(&mut ir_mem, loop_code);
        let mut ir_state = sync_to_ir(&ir_cpu);
        let mut bus = TestMemBus(&mut ir_mem);
        while ir_state.pc != CODE_BASE + 17 {
            let b = if ir_state.pc == CODE_BASE {
                &loop_blk
            } else {
                &ft_blk
            };
            exec_block_on_bus(b, &mut ir_state, &mut bus).unwrap();
        }
        sync_from_ir(&mut ir_cpu, &ir_state);
        while ref_cpu.rip != CODE_BASE + 17 {
            ref_cpu.step_fallback(&mut ref_mem).unwrap();
        }
        assert_eq!(ir_cpu.regs, ref_cpu.regs);
        assert_eq!(ir_cpu.rflags, ref_cpu.rflags);
        assert_eq!(ir_cpu.retired, ref_cpu.retired);

        // When fallthrough is outside `bytes` (unknown exit), lazy flags MUST stay live!
        let loop_only = &loop_code[..13];
        let live_blk = lift_x64_block(CODE_BASE, loop_only, &|_| false).unwrap();
        assert_eq!(
            live_blk.ops.len(),
            6,
            "expected 6 IR ops (with Subs for canonical NZCV) when exit flags are live, got {:?}",
            live_blk.ops
        );
        let (mut cpu, mem) = make_env(loop_only);
        cpu.regs[0] = 2;
        cpu.regs[1] = 3;
        cpu.regs[3] = 1;
        cpu.rflags |= AF | CF | OF;
        assert_equiv(loop_only, cpu, mem);

        // Self-zeroing SSE ops (`xorps/xorpd/pxor xmm0, xmm0`) + `movaps xmm1, xmm0`
        let sse_zero: &[u8] = &[
            0x0f, 0x57, 0xc0, // xorps xmm0, xmm0
            0x0f, 0x28, 0xc8, // movaps xmm1, xmm0
            0x66, 0x0f, 0x57, 0xd2, // xorpd xmm2, xmm2
            0x66, 0x0f, 0xef, 0xdb, // pxor xmm3, xmm3
            0xc3, // ret
        ];
        let (mut zcpu, zmem) = make_env(sse_zero);
        zcpu.xmm[0] = [0xAA; 16];
        zcpu.xmm[1] = [0xBB; 16];
        zcpu.xmm[2] = [0xCC; 16];
        zcpu.xmm[3] = [0xDD; 16];
        assert_equiv(sse_zero, zcpu, zmem);
    }

    #[test]
    fn phase_b_coverage_equiv() {
        // 1. Prefetch hints (pure NOPs, do not disturb flags or fault on unmapped addr) + CDQ/CQO.
        let pref_cdq: &[u8] = &[
            0x0F, 0x0D, 0x09, // prefetchw [rcx] (unmapped!)
            0x0F, 0x18, 0x01, // prefetchnta [rcx]
            0x0F, 0x18, 0x09, // prefetcht0 [rcx]
            0x0F, 0x18, 0x11, // prefetcht1 [rcx]
            0x0F, 0x18, 0x19, // prefetcht2 [rcx]
            0x99, // cdq
            0x48, 0x99, // cqo
        ];
        for &rax in &[0u64, 0x7FFF_FFFF, 0x8000_0000, 0x1_0000_0000, 0xFFFF_FFFF_8000_0000, 0x7FFF_FFFF_FFFF_FFFF] {
            let (mut cpu, mem) = make_env(pref_cdq);
            cpu.regs[0] = rax;
            cpu.regs[1] = 0xDEAD_0000; // unmapped!
            cpu.regs[2] = 0x1122_3344_5566_7788;
            cpu.rflags |= CF | ZF | OF;
            assert_equiv(pref_cdq, cpu, mem);
        }

        // 2. Variable CL shifts/rotates (dead flags, including CL=0, CL=32, CL=64, aliasing RCX/ECX).
        let cl_shifts: &[u8] = &[
            0x48, 0xD3, 0xE0, // shl rax, cl
            0xD3, 0xEB, // shr ebx, cl
            0x48, 0xD3, 0xFA, // sar rdx, cl
            0x49, 0xD3, 0xC8, // ror r8, cl
            0xD3, 0xE9, // shr ecx, cl (aliasing!)
            0x48, 0x01, 0xD8, // add rax, rbx (kills flags)
        ];
        for &cl in &[0u64, 1, 7, 31, 32, 33, 63, 64, 65] {
            let (mut cpu, mem) = make_env(cl_shifts);
            cpu.regs[0] = 0x8123_4567_89AB_CDEF;
            cpu.regs[1] = 0xDEAD_BEEF_0000_0000 | cl;
            cpu.regs[2] = 0xF000_0000_0000_0001;
            cpu.regs[3] = 0xFFFF_FFFF_8765_4321;
            cpu.regs[8] = 0x1357_9BDF_2468_ACE0;
            assert_equiv(cl_shifts, cpu, mem);
        }
        // Standalone CL shift with live exit flags must NOT lift.
        assert!(lift_x64_block(CODE_BASE, &[0x48, 0xD3, 0xE8], &|_| false).is_none());

        // 3. XCHG (reg-reg 8/16/32/64, self-exchange 32-bit zero-ext, mem-reg & LOCK mem-reg, aliasing).
        let xchg_code: &[u8] = &[
            0x48, 0x87, 0xC3, // xchg rax, rbx
            0x87, 0xD2, // xchg edx, edx (32-bit zero-extends!)
            0x66, 0x45, 0x87, 0xC1, // xchg r8w, r9w
            0x41, 0x86, 0xE2, // xchg r10b, spl
            0x48, 0x87, 0x0E, // xchg [rsi], rcx (implicit LOCK)
            0xF0, 0x44, 0x87, 0x5E, 0x08, // lock xchg [rsi + 8], r11d
        ];
        let (mut cpu, mut mem) = make_env(xchg_code);
        cpu.regs[0] = 0x1111_2222_3333_4444;
        cpu.regs[1] = 0xAAAA_BBBB_CCCC_DDDD;
        cpu.regs[2] = 0xDEAD_BEEF_1234_5678;
        cpu.regs[3] = 0x5555_6666_7777_8888;
        cpu.regs[6] = DATA_BASE;
        cpu.regs[8] = 0x0102_0304_0506_0708;
        cpu.regs[9] = 0xF1F2_F3F4_F5F6_F7F8;
        cpu.regs[10] = 0x9999_8888_7777_6655;
        cpu.regs[11] = 0xCAFE_BABE_1122_3344;
        cpu.rflags |= CF | ZF | AF | SF | OF;
        mem.write_int(DATA_BASE, 8, 0x0F0E_0D0C_0B0A_0908).unwrap();
        mem.write_int(DATA_BASE + 8, 4, 0x89AB_CDEF).unwrap();
        assert_equiv(xchg_code, cpu, mem);

        // XCHG faulting on read-only page must preserve registers and flags.
        let xchg_ro: &[u8] = &[0x48, 0x87, 0x02]; // xchg [rdx], rax
        let ro_page = 0x50_0000;
        let (mut cpu, mut mem) = make_env(xchg_ro);
        mem.map(ro_page, PAGE, READ).unwrap();
        cpu.regs[0] = 0x1234;
        cpu.regs[2] = ro_page;
        assert_fault_equiv(xchg_ro, cpu, mem, CODE_BASE, 0);

        // 4. LOCK XADD (32/64-bit, live flags + dead flags, reg-reg aliasing).
        let xadd_code: &[u8] = &[
            0xF0, 0x48, 0x0F, 0xC1, 0x0E, // lock xadd [rsi], rcx
            0xF0, 0x0F, 0xC1, 0x56, 0x08, // lock xadd [rsi + 8], edx
            0x48, 0x0F, 0xC1, 0xC0, // xadd rax, rax (aliasing)
        ];
        let (mut cpu, mut mem) = make_env(xadd_code);
        cpu.regs[0] = 0x42;
        cpu.regs[1] = 0x10;
        cpu.regs[2] = 0xDEAD_0000_0000_0005;
        cpu.regs[6] = DATA_BASE;
        mem.write_int(DATA_BASE, 8, 0x7FFF_FFFF_FFFF_FFF8).unwrap();
        mem.write_int(DATA_BASE + 8, 4, 0xFFFF_FFFC).unwrap();
        assert_equiv(xadd_code, cpu, mem);

        // 5. LOCK CMPXCHG (32/64-bit match & mismatch + fused JE/JNE, plus W8/W16).
        for &(mem_val, init_rax, des) in &[
            (0x100u64, 0xDEAD_0000_0000_0100u64, 0x200u64), // 32-bit match: upper 32 of RAX preserved!
            (0x101u64, 0xDEAD_0000_0000_0100u64, 0x200u64), // 32-bit mismatch: upper 32 of RAX zeroed!
        ] {
            let cas32_jne: &[u8] = &[
                0xF0, 0x0F, 0xB1, 0x16, // lock cmpxchg [rsi], edx
                0x75, 0x10, // jne +0x10
            ];
            let (mut cpu, mut mem) = make_env(cas32_jne);
            cpu.regs[0] = init_rax;
            cpu.regs[2] = des;
            cpu.regs[6] = DATA_BASE;
            mem.write_int(DATA_BASE, 4, mem_val).unwrap();
            assert_equiv(cas32_jne, cpu, mem);
        }
        for &(mem_val, init_rax) in &[(0xAA55u64, 0xAA55u64), (0xBB66u64, 0xAA55u64)] {
            let cas64_je: &[u8] = &[
                0xF0, 0x48, 0x0F, 0xB1, 0x16, // lock cmpxchg [rsi], rdx
                0x74, 0x10, // je +0x10
            ];
            let (mut cpu, mut mem) = make_env(cas64_je);
            cpu.regs[0] = init_rax;
            cpu.regs[2] = 0xCC77;
            cpu.regs[6] = DATA_BASE;
            mem.write_int(DATA_BASE, 8, mem_val).unwrap();
            assert_equiv(cas64_je, cpu, mem);
        }
        // Faulting LOCK CMPXCHG (matching case on RO page) preserves RAX and RFLAGS.
        let cas_ro: &[u8] = &[0xF0, 0x48, 0x0F, 0xB1, 0x16]; // lock cmpxchg [rsi], rdx
        let (mut cpu, mut mem) = make_env(cas_ro);
        mem.map(ro_page, PAGE, READ).unwrap();
        cpu.regs[0] = 0; // matches zero-filled RO page -> store faults!
        cpu.regs[2] = 0x55;
        cpu.regs[6] = ro_page;
        assert_fault_equiv(cas_ro, cpu, mem, CODE_BASE, 0);

        // 6. BTS/BTR/BTC/BT (reg & mem & LOCK mem, imm & reg including negative word offset, dead flags).
        let bt_reg_code: &[u8] = &[
            0x48, 0x0F, 0xBA, 0xE8, 0x05, // bts rax, 5
            0x0F, 0xBA, 0xF3, 0x01, // btr ebx, 1
            0x48, 0x0F, 0xBB, 0xCA, // btc rdx, rcx
            0x48, 0x0F, 0xA3, 0xC8, // bt rax, rcx
            0x48, 0x83, 0xC0, 0x01, // add rax, 1 (kills flags)
        ];
        let (mut cpu, mem) = make_env(bt_reg_code);
        cpu.regs[0] = 0x10;
        cpu.regs[1] = 65;
        cpu.regs[2] = 0x0F;
        cpu.regs[3] = 0xDEAD_0000_0000_000F;
        assert_equiv(bt_reg_code, cpu, mem);

        // Memory LOCK BTS/BTR/BTC and BT (each followed directly by flag-killing `add rax, 1`).
        let bt_mem_cases: &[(&[u8], u64, u64, u64, u64, usize)] = &[
            // (code, rcx, rsi, mem_addr, mem_init, width)
            (&[0xF0, 0x48, 0x0F, 0xAB, 0x0E, 0x48, 0x83, 0xC0, 0x01], 65, DATA_BASE, DATA_BASE + 8, 0, 8),
            (&[0xF0, 0x0F, 0xB3, 0x4E, 0x10, 0x48, 0x83, 0xC0, 0x01], 65, DATA_BASE, DATA_BASE + 0x10 + 8, 0xFFFF_FFFF, 4),
            (&[0xF0, 0x48, 0x0F, 0xBA, 0x7E, 0x20, 0x07, 0x48, 0x83, 0xC0, 0x01], 0, DATA_BASE, DATA_BASE + 0x20, 0x80, 8),
            (&[0xF0, 0x0F, 0xAB, 0x0E, 0x48, 0x83, 0xC0, 0x01], (-1i32 as u32) as u64, DATA_BASE + 0x20, DATA_BASE + 0x1C, 0, 4),
            (&[0x0F, 0xA3, 0x0E, 0x48, 0x83, 0xC0, 0x01], (-1i32 as u32) as u64, DATA_BASE + 0x20, DATA_BASE + 0x1C, 0x8000_0000, 4),
        ];
        for &(code, rcx, rsi, mem_addr, mem_init, w) in bt_mem_cases {
            let (mut cpu, mut mem) = make_env(code);
            cpu.regs[0] = 0x10;
            cpu.regs[1] = rcx;
            cpu.regs[6] = rsi;
            mem.write_int(mem_addr, w, mem_init).unwrap();
            assert_equiv(code, cpu, mem);
        }

        // Faulting memory BT on unmapped address preserves registers/flags and exact RIP.
        let bt_fault: &[u8] = &[0x0F, 0xA3, 0x0E, 0x48, 0x83, 0xC0, 0x01]; // bt [rsi], ecx; add rax, 1
        let (mut cpu, mem) = make_env(bt_fault);
        cpu.regs[1] = 3;
        cpu.regs[6] = 0xDEAD_0000;
        assert_fault_equiv(bt_fault, cpu, mem, CODE_BASE, 0);

        // Standalone BTS and BTS before a memory op now lift unconditionally while preserving all flags!
        let bts_only: &[u8] = &[0x48, 0x0F, 0xBA, 0xE8, 0x05];
        for &init_rf in &[0u64, CF | ZF | OF, SF | PF | AF] {
            let (mut cpu, mem) = make_env(bts_only);
            cpu.regs[0] = 0x20;
            cpu.rflags = (cpu.rflags & !ARITH) | init_rf;
            assert_equiv(bts_only, cpu, mem);
        }
        let bts_mem_add: &[u8] = &[
            0x48, 0x0F, 0xBA, 0xE8, 0x05, // bts rax, 5
            0x48, 0x8B, 0x06, // mov rax, [rsi]
            0x48, 0x83, 0xC0, 0x01, // add rax, 1
        ];
        let (mut cpu, mut mem) = make_env(bts_mem_add);
        cpu.regs[0] = 0x1;
        cpu.regs[6] = DATA_BASE;
        mem.write_int(DATA_BASE, 8, 42).unwrap();
        assert_equiv(bts_mem_add, cpu, mem);

        // 7. Packed SSE bitwise, unpack, shufps (incl. aliasing), psrldq (0, 1..15, >=16).
        let sse_code: &[u8] = &[
            0x0F, 0x57, 0xC1, // xorps xmm0, xmm1
            0x66, 0x0F, 0x57, 0xD3, // xorpd xmm2, xmm3
            0x66, 0x0F, 0xEF, 0xE5, // pxor xmm4, xmm5
            0x0F, 0x54, 0xC2, // andps xmm0, xmm2
            0x66, 0x0F, 0x54, 0xCB, // andpd xmm1, xmm3
            0x66, 0x0F, 0xDB, 0xE0, // pand xmm4, xmm0
            0x0F, 0x56, 0xD4, // orps xmm2, xmm4
            0x66, 0x0F, 0x56, 0xDA, // orpd xmm3, xmm2
            0x66, 0x0F, 0xEB, 0xEA, // por xmm5, xmm2
            0x0F, 0x14, 0xC1, // unpcklps xmm0, xmm1
            0x66, 0x0F, 0x14, 0xD3, // unpcklpd xmm2, xmm3
            0x66, 0x0F, 0x15, 0xE5, // unpckhpd xmm4, xmm5
            0x0F, 0xC6, 0xC1, 0xB4, // shufps xmm0, xmm1, 0xB4
            0x0F, 0xC6, 0xC0, 0x27, // shufps xmm0, xmm0, 0x27 (aliasing!)
            0x66, 0x0F, 0x73, 0xD8, 0x05, // psrldq xmm0, 5
            0x66, 0x0F, 0x73, 0xDA, 0x00, // psrldq xmm2, 0
            0x66, 0x0F, 0x73, 0xDC, 0x10, // psrldq xmm4, 16
        ];
        let (mut cpu, mem) = make_env(sse_code);
        for (i, xmm) in cpu.xmm.iter_mut().enumerate().take(6) {
            for (j, byte) in xmm.iter_mut().enumerate() {
                *byte = ((i as u8).wrapping_mul(37)).wrapping_add((j as u8).wrapping_mul(13));
            }
        }
        assert_equiv(sse_code, cpu, mem);
    }

    #[test]
    fn track2b_new_ops_and_fast_fp_equiv() {
        // 1. cdqe / cwde + movlhps / movhlps (including aliasing xmm0, xmm0).
        let misc: &[u8] = &[
            0x66, 0x98, // cwde (Wait: 0x66 0x98 is CBW; 0x98 is CWDE!)
            0x98, // cwde
            0x48, 0x98, // cdqe
            0x0F, 0x16, 0xC1, // movlhps xmm0, xmm1
            0x0F, 0x12, 0xD3, // movhlps xmm2, xmm3
            0x0F, 0x16, 0xC0, // movlhps xmm0, xmm0 (aliasing!)
            0x0F, 0x12, 0xD2, // movhlps xmm2, xmm2 (aliasing!)
        ];
        // Note: drop the cbw prefix (0x66 0x98 is unsupported cbw).
        let misc = &misc[2..];
        for &rax in &[0xDEAD_BEEF_0000_8001u64, 0x1122_3344_5566_7FFF, 0xFFFF_FFFF_8000_0000] {
            let (mut cpu, mem) = make_env(misc);
            cpu.regs[0] = rax;
            for i in 0..4 {
                for (j, b) in cpu.xmm[i].iter_mut().enumerate() {
                    *b = ((i as u8) * 31).wrapping_add(j as u8 * 7 + 3);
                }
            }
            assert_equiv(misc, cpu, mem);
        }

        // 2. inc/dec with CF dead in-block (non-CF consumer before flag kill).
        let inc_cf_dead: &[u8] = &[
            0x48, 0xFF, 0xC0, // inc rax
            0x0F, 0x94, 0xC3, // sete bl
            0xFF, 0xC9, // dec ecx
            0x0F, 0x98, 0xC2, // sets dl
            0x48, 0x01, 0xD8, // add rax, rbx (kills all arith flags incl. CF)
        ];
        for &(rax, rcx) in &[
            (0u64, 0u64),
            (u64::MAX, 1),
            (0x7FFF_FFFF_FFFF_FFFF, 0x8000_0000),
        ] {
            let (mut cpu, mem) = make_env(inc_cf_dead);
            cpu.regs[0] = rax;
            cpu.regs[1] = 0xDEAD_0000_0000_0000 | rcx;
            cpu.regs[2] = 0x1111_2222_3333_4444;
            cpu.regs[3] = 0x5555_6666_7777_8888;
            cpu.rflags |= CF;
            assert_equiv(inc_cf_dead, cpu, mem);
        }
        // inc followed by CF-reading setb now lifts unconditionally and preserves CF!
        let inc_cf_live: &[u8] = &[
            0x48, 0xFF, 0xC0, // inc rax
            0x0F, 0x92, 0xC3, // setb bl (reads preserved CF!)
            0x48, 0x01, 0xD8, // add rax, rbx
        ];
        for &init_cf in &[0u64, CF] {
            let (mut cpu, mem) = make_env(inc_cf_live);
            cpu.regs[0] = u64::MAX;
            cpu.regs[3] = 0;
            cpu.rflags = (cpu.rflags & !ARITH) | init_cf;
            assert_equiv(inc_cf_live, cpu, mem);
        }

        // 3. shl/sal/shr/sar imm8 when CF/OF dead in-block (ZF/SF/PF consumer before kill).
        let shift_cf_of_dead: &[u8] = &[
            0x48, 0xC1, 0xE0, 0x03, // shl rax, 3
            0x0F, 0x94, 0xC3, // sete bl
            0xC1, 0xE9, 0x04, // shr ecx, 4
            0x0F, 0x95, 0xC2, // setne dl
            0x48, 0xC1, 0xF8, 0x01, // sar rax, 1
            0x40, 0x0F, 0x98, 0xC6, // sets sil
            0x48, 0x01, 0xD8, // add rax, rbx (kills all flags)
        ];
        for &(rax, rcx) in &[
            (0u64, 0u64),
            (0x2000_0000_0000_0000, 0x0000_0010),
            (0xF000_0000_0000_0000, 0x0000_000F),
        ] {
            let (mut cpu, mem) = make_env(shift_cf_of_dead);
            cpu.regs[0] = rax;
            cpu.regs[1] = rcx;
            cpu.rflags |= CF | OF | AF;
            assert_equiv(shift_cf_of_dead, cpu, mem);
        }
        // shl followed by OF-reading setl now lifts with exact OF (count==1).
        let shl_of_live: &[u8] = &[
            0x48, 0xC1, 0xE0, 0x01, // shl rax, 1
            0x0F, 0x9C, 0xC3, // setl bl (reads OF!)
            0x48, 0x01, 0xD8, // add rax, rbx
        ];
        for &rax in &[
            0u64,
            0x4000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0xC000_0000_0000_0000,
        ] {
            let (mut cpu, mem) = make_env(shl_of_live);
            cpu.regs[0] = rax;
            assert_equiv(shl_of_live, cpu, mem);
        }

        // 4. bsf/bsr/tzcnt/lzcnt (32/64-bit, zero input preserves dst incl. upper 32 bits, aliasing, mem).
        let bitscan_reg: &[u8] = &[
            0x48, 0x0F, 0xBC, 0xC1, // bsf rax, rcx
            0x0F, 0xBC, 0xDA, // bsf ebx, edx (32-bit zero input preserves upper 32 bits!)
            0x48, 0x0F, 0xBD, 0xC0, // bsr rax, rax (aliasing!)
            0xF3, 0x4C, 0x0F, 0xBC, 0xC1, // tzcnt r8, rcx
            0xF3, 0x44, 0x0F, 0xBC, 0xCA, // tzcnt r9d, edx
            0xF3, 0x4C, 0x0F, 0xBD, 0xD1, // lzcnt r10, rcx
            0xF3, 0x44, 0x0F, 0xBD, 0xDA, // lzcnt r11d, edx
            0x48, 0x83, 0xC0, 0x01, // add rax, 1 (kills flags)
        ];
        let bitscan_mem: &[u8] = &[
            0x0F, 0xBD, 0x36, // bsr esi, [rsi]
            0x48, 0x83, 0xC0, 0x01, // add rax, 1 (kills flags)
        ];
        for &(rcx, rdx, memv) in &[
            (0u64, 0u64, 0u32),
            (0x0000_0000_0001_0000, 0x0000_0000_8000_0000, 0x0040_0000),
            (0x8000_0000_0000_0000, 0x0000_0000_0000_0001, 1),
            (0x0123_4567_89AB_CDEF, 0xDEAD_BEEF_0000_0000, 0x8000_0000),
        ] {
            let (mut cpu, mem) = make_env(bitscan_reg);
            cpu.regs[0] = 0xAAAA_BBBB_CCCC_DDDD;
            cpu.regs[1] = rcx;
            cpu.regs[2] = rdx;
            cpu.regs[3] = 0x1122_3344_5566_7788;
            assert_equiv(bitscan_reg, cpu, mem);

            let (mut cpu, mut mem) = make_env(bitscan_mem);
            cpu.regs[0] = 0x1234;
            cpu.regs[6] = DATA_BASE;
            mem.write_int(DATA_BASE, 4, memv as u64).unwrap();
            assert_equiv(bitscan_mem, cpu, mem);
        }

        // 5. Fast scalar SSE FP ops: strictly disabled when fast_fp == false, exact + upper-lane-preserving when true.
        let fp_code: &[u8] = &[
            0xF3, 0x0F, 0x58, 0xC1, // addss xmm0, xmm1
            0xF3, 0x0F, 0x5C, 0x06, // subss xmm0, [rsi]
            0xF3, 0x0F, 0x59, 0xC2, // mulss xmm0, xmm2
            0xF3, 0x0F, 0x5E, 0xC3, // divss xmm0, xmm3
            0xF3, 0x0F, 0x51, 0xE0, // sqrtss xmm4, xmm0
            0xF2, 0x0F, 0x58, 0xE5, // addsd xmm4, xmm5
            0xF2, 0x0F, 0x5C, 0x66, 0x08, // subsd xmm4, [rsi+8]
            0xF2, 0x0F, 0x59, 0xE6, // mulsd xmm4, xmm6
            0xF2, 0x0F, 0x5E, 0xE7, // divsd xmm4, xmm7
            0xF2, 0x0F, 0x51, 0xE4, // sqrtsd xmm4, xmm4
            0xF3, 0x0F, 0x2A, 0xD0, // cvtsi2ss xmm2, eax
            0xF2, 0x48, 0x0F, 0x2A, 0xD9, // cvtsi2sd xmm3, rcx
            0xF3, 0x0F, 0x5A, 0xCA, // cvtss2sd xmm1, xmm2
            0xF2, 0x0F, 0x5A, 0xCB, // cvtsd2ss xmm1, xmm3
            0xF3, 0x0F, 0x2C, 0xD1, // cvttss2si edx, xmm1
            0xF2, 0x4C, 0x0F, 0x2C, 0xC3, // cvttsd2si r8, xmm3
        ];
        assert!(lift_x64_block(CODE_BASE, fp_code, &|_| false).is_none());

        let mut scratch = LiftScratch::new();
        let fp_blk = lift_x64_block_with_scratch(CODE_BASE, fp_code, &|_| false, &mut scratch, true)
            .expect("fast_fp block should lift");
        let (mut ir_cpu, mut ir_mem) = make_env(fp_code);
        ir_cpu.xmm[0] = ((0xDEAD_BEEF_CAFE_BABE_1111_2222u128 << 32) | (1.5f32.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[1] = ((0xAAAA_BBBB_CCCC_DDDD_3333_4444u128 << 32) | (2.25f32.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[2] = ((0x5555_6666_7777_8888_9999_0000u128 << 32) | (3.0f32.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[3] = ((0x0102_0304_0506_0708_090A_0B0Cu128 << 32) | (1.5f32.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[4] = ((0xF0F1_F2F3_F4F5_F6F7u128 << 64) | (10.0f64.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[5] = ((0xE0E1_E2E3_E4E5_E6E7u128 << 64) | (20.5f64.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[6] = ((0xD0D1_D2D3_D4D5_D6D7u128 << 64) | (4.0f64.to_bits() as u128)).to_le_bytes();
        ir_cpu.xmm[7] = ((0xC0C1_C2C3_C4C5_C6C7u128 << 64) | (2.0f64.to_bits() as u128)).to_le_bytes();
        ir_cpu.regs[0] = (-17i32 as u32) as u64;
        ir_cpu.regs[1] = 123456i64 as u64;
        ir_cpu.regs[6] = DATA_BASE;
        ir_mem.write_int(DATA_BASE, 4, 0.25f32.to_bits() as u64).unwrap();
        ir_mem.write_int(DATA_BASE + 8, 8, 0.5f64.to_bits()).unwrap();

        let mut ref_cpu = ir_cpu.clone();
        let mut ref_mem = clone_test_mem(&mut ir_mem, fp_code);
        ref_mem.write_int(DATA_BASE, 4, 0.25f32.to_bits() as u64).unwrap();
        ref_mem.write_int(DATA_BASE + 8, 8, 0.5f64.to_bits()).unwrap();

        let mut ir_state = sync_to_ir(&ir_cpu);
        let mut bus = TestMemBus(&mut ir_mem);
        exec_block_on_bus(&fp_blk, &mut ir_state, &mut bus).unwrap();
        sync_from_ir(&mut ir_cpu, &ir_state);
        for _ in 0..fp_blk.guest_insns {
            ref_cpu.step_fallback(&mut ref_mem).unwrap();
        }
        assert_eq!(ir_cpu.regs, ref_cpu.regs);
        assert_eq!(ir_cpu.xmm, ref_cpu.xmm);
        assert_eq!(ir_cpu.rflags, ref_cpu.rflags);
        assert_eq!(ir_cpu.retired, ref_cpu.retired);
    }

    #[test]
    fn rip_relative_ea_and_punpckqdq_equiv() {
        let disp32 = |insn_end: u64, target: u64| -> [u8; 4] {
            let d = (target.wrapping_sub(insn_end)) as i64;
            i32::try_from(d).expect("disp fits in i32").to_le_bytes()
        };

        // 1. RIP-relative LEA (+disp/-disp, 16/32/64-bit), MOV load/store, ADD, CMP, GS load,
        //    and PUNPCKLQDQ / PUNPCKHQDQ (incl. aliasing).
        let mut code = Vec::new();
        // lea rax, [rip + 0x20]
        code.extend_from_slice(&[0x48, 0x8D, 0x05, 0x20, 0x00, 0x00, 0x00]);
        // lea rbx, [rip - 0x10]
        code.extend_from_slice(&[0x48, 0x8D, 0x1D, 0xF0, 0xFF, 0xFF, 0xFF]);
        // lea ecx, [rip + 0x100] (32-bit zero-extends)
        code.extend_from_slice(&[0x8D, 0x0D, 0x00, 0x01, 0x00, 0x00]);
        // lea r8d, [rip - 0x20] (32-bit zero-extends)
        code.extend_from_slice(&[0x44, 0x8D, 0x05, 0xE0, 0xFF, 0xFF, 0xFF]);
        // lea r9w, [rip + 0x1234] (16-bit preserves upper 48 bits)
        code.extend_from_slice(&[0x66, 0x44, 0x8D, 0x0D, 0x34, 0x12, 0x00, 0x00]);
        // mov rdx, [rip + disp -> DATA_BASE + 0x00]
        let d = disp32(CODE_BASE + code.len() as u64 + 7, DATA_BASE);
        code.extend_from_slice(&[0x48, 0x8B, 0x15, d[0], d[1], d[2], d[3]]);
        // mov [rip + disp -> DATA_BASE + 0x08], rsi
        let d = disp32(CODE_BASE + code.len() as u64 + 7, DATA_BASE + 0x08);
        code.extend_from_slice(&[0x48, 0x89, 0x35, d[0], d[1], d[2], d[3]]);
        // add rdx, [rip + disp -> DATA_BASE + 0x10]
        let d = disp32(CODE_BASE + code.len() as u64 + 7, DATA_BASE + 0x10);
        code.extend_from_slice(&[0x48, 0x03, 0x15, d[0], d[1], d[2], d[3]]);
        // cmp rdx, [rip + disp -> DATA_BASE + 0x18]
        let d = disp32(CODE_BASE + code.len() as u64 + 7, DATA_BASE + 0x18);
        code.extend_from_slice(&[0x48, 0x3B, 0x15, d[0], d[1], d[2], d[3]]);
        // gs mov r10, [rip + disp -> 0x10] => reads GS_BASE + 0x10
        let d = disp32(CODE_BASE + code.len() as u64 + 8, 0x10);
        code.extend_from_slice(&[0x65, 0x4C, 0x8B, 0x15, d[0], d[1], d[2], d[3]]);
        // punpcklqdq xmm0, xmm1
        code.extend_from_slice(&[0x66, 0x0F, 0x6C, 0xC1]);
        // punpckhqdq xmm2, xmm3
        code.extend_from_slice(&[0x66, 0x0F, 0x6D, 0xD3]);
        // punpcklqdq xmm4, xmm4 (aliasing)
        code.extend_from_slice(&[0x66, 0x0F, 0x6C, 0xE4]);
        // punpckhqdq xmm5, xmm5 (aliasing)
        code.extend_from_slice(&[0x66, 0x0F, 0x6D, 0xED]);

        let (mut cpu, mut mem) = make_env(&code);
        cpu.regs[1] = 0xDEAD_BEEF_1111_2222;
        cpu.regs[6] = 0x0123_4567_89AB_CDEF;
        cpu.regs[8] = 0xAAAA_BBBB_CCCC_DDDD;
        cpu.regs[9] = 0xFEDC_BA98_7654_3210;
        mem.write_int(DATA_BASE, 8, 0x1000).unwrap();
        mem.write_int(DATA_BASE + 0x10, 8, 0x0234).unwrap();
        mem.write_int(DATA_BASE + 0x18, 8, 0x1230).unwrap();
        mem.write_int(GS_BASE + 0x10, 8, 0xCAFE_BABE_1234_5678).unwrap();
        for (i, xmm) in cpu.xmm.iter_mut().enumerate().take(6) {
            for (j, b) in xmm.iter_mut().enumerate() {
                *b = ((i as u8).wrapping_mul(41)).wrapping_add((j as u8).wrapping_mul(11) + 1);
            }
        }
        let blk = assert_equiv(&code, cpu, mem);
        assert_eq!(blk.guest_insns, 14);

        // 2. RIP-relative LEA with negative disp into lower address (no GS), plus RIP-rel CMP imm.
        let mut cmp_imm = Vec::new();
        let d = disp32(CODE_BASE + 8, DATA_BASE + 0x20);
        cmp_imm.extend_from_slice(&[0x48, 0x83, 0x3D, d[0], d[1], d[2], d[3], 0x42]);
        for &val in &[0x41u64, 0x42, 0x43] {
            let (cpu, mut mem) = make_env(&cmp_imm);
            mem.write_int(DATA_BASE + 0x20, 8, val).unwrap();
            assert_equiv(&cmp_imm, cpu, mem);
        }

        // 3. CALL [rip + disp]
        let mut call_rip = Vec::new();
        let d = disp32(CODE_BASE + 6, DATA_BASE + 0x28);
        call_rip.extend_from_slice(&[0xFF, 0x15, d[0], d[1], d[2], d[3]]);
        let (cpu, mut mem) = make_env(&call_rip);
        mem.write_int(DATA_BASE + 0x28, 8, CODE_BASE + 0x120).unwrap();
        let blk = assert_equiv(&call_rip, cpu, mem);
        assert_eq!(blk.guest_insns, 1);

        // 4. JMP [rip + disp]
        let mut jmp_rip = Vec::new();
        let d = disp32(CODE_BASE + 6, DATA_BASE + 0x30);
        jmp_rip.extend_from_slice(&[0xFF, 0x25, d[0], d[1], d[2], d[3]]);
        let (cpu, mut mem) = make_env(&jmp_rip);
        mem.write_int(DATA_BASE + 0x30, 8, CODE_BASE + 0x240).unwrap();
        let blk = assert_equiv(&jmp_rip, cpu, mem);
        assert_eq!(blk.guest_insns, 1);
    }

    #[test]
    fn shifts_and_imul_exact_flags_match_cpu64() {
        // SHL/SAL/SHR/SAR imm8 with count == 1 and count > 1 (64-bit & 32-bit),
        // verifying CF, OF (preserved for count > 1), SF, ZF, PF, AF (preserved).
        let shift_cases: &[&[u8]] = &[
            &[0x48, 0xD1, 0xE0],       // shl rax, 1
            &[0x48, 0xC1, 0xE0, 0x04], // shl rax, 4
            &[0x48, 0xC1, 0xE0, 0x3F], // shl rax, 63
            &[0xD1, 0xE0],             // shl eax, 1
            &[0xC1, 0xE0, 0x05],       // shl eax, 5
            &[0xC1, 0xE0, 0x1F],       // shl eax, 31
            &[0x48, 0xD1, 0xE8],       // shr rax, 1
            &[0x48, 0xC1, 0xE8, 0x04], // shr rax, 4
            &[0x48, 0xC1, 0xE8, 0x3F], // shr rax, 63
            &[0xD1, 0xE8],             // shr eax, 1
            &[0xC1, 0xE8, 0x06],       // shr eax, 6
            &[0x48, 0xD1, 0xF8],       // sar rax, 1
            &[0x48, 0xC1, 0xF8, 0x03], // sar rax, 3
            &[0x48, 0xC1, 0xF8, 0x3F], // sar rax, 63
            &[0xD1, 0xF8],             // sar eax, 1
            &[0xC1, 0xF8, 0x07],       // sar eax, 7
        ];
        let vals: &[u64] = &[
            0,
            1,
            2,
            0x7FFF_FFFF,
            0x8000_0000,
            0xC000_0001,
            0xFFFF_FFFF,
            0x4000_0000_0000_0000,
            0x7FFF_FFFF_FFFF_FFFF,
            0x8000_0000_0000_0000,
            0xC000_0000_0000_0005,
            u64::MAX,
        ];
        let init_flags: &[u64] = &[0, CF | OF | AF | ZF | SF | PF, OF | AF, CF | SF];
        for &code in shift_cases {
            for &v in vals {
                for &rf in init_flags {
                    let (mut cpu, mem) = make_env(code);
                    cpu.regs[0] = v;
                    cpu.rflags = (cpu.rflags & !ARITH) | rf;
                    assert_equiv(code, cpu, mem);
                }
            }
        }

        // Top-10 manosaba pattern: shr r8, 4; movzx r10d, word ptr [rcx + r8*2]
        let shr_mem: &[u8] = &[
            0x49, 0xC1, 0xE8, 0x04, // shr r8, 4
            0x46, 0x0F, 0xB7, 0x14, 0x41, // movzx r10d, word ptr [rcx + r8*2]
        ];
        for &r8 in &[0x00u64, 0x18, 0x2F, 0x35] {
            let (mut cpu, mut mem) = make_env(shr_mem);
            cpu.regs[1] = DATA_BASE; // rcx
            cpu.regs[8] = r8;
            cpu.rflags |= OF | AF;
            mem.write_int(DATA_BASE + ((r8 >> 4) * 2), 2, 0xBEEF)
                .unwrap();
            let blk = assert_equiv(shr_mem, cpu, mem);
            assert_eq!(blk.guest_insns, 2);
        }

        // IMUL 2-op & 3-op (32-bit & 64-bit), including manosaba `imul rax, rbx, 0x1cfaa2db`.
        let imul_cases: &[&[u8]] = &[
            &[0x48, 0x0F, 0xAF, 0xC3],                         // imul rax, rbx
            &[0x0F, 0xAF, 0xC3],                               // imul eax, ebx
            &[0x48, 0x69, 0xC3, 0xDB, 0xA2, 0xFA, 0x1C],       // imul rax, rbx, 0x1cfaa2db
            &[0x69, 0xC3, 0x05, 0x00, 0x00, 0x00],             // imul eax, ebx, 5
            &[0x48, 0x6B, 0xC3, 0xFD],                         // imul rax, rbx, -3
            &[0x48, 0x0F, 0xAF, 0x01],                         // imul rax, [rcx]
        ];
        let pairs: &[(u64, u64)] = &[
            (0, 0),
            (1, 1),
            (7, -3i64 as u64),
            (0x4000_0000, 4),
            (0x7FFF_FFFF, 2),
            (0x8000_0000, 0xFFFF_FFFF),
            (0x1_0000_0000, 0x1_0000_0000),
            (0x7FFF_FFFF_FFFF_FFFF, 2),
            (0x8000_0000_0000_0000, u64::MAX),
            (12345, 6789),
        ];
        for &code in imul_cases {
            for &(a, b) in pairs {
                for &rf in &[0u64, SF | ZF | PF | AF, CF | OF | ZF, SF | AF] {
                    let (mut cpu, mut mem) = make_env(code);
                    cpu.regs[0] = a;
                    cpu.regs[1] = DATA_BASE;
                    cpu.regs[3] = b;
                    cpu.rflags = (cpu.rflags & !ARITH) | rf;
                    mem.write_int(DATA_BASE, 8, b).unwrap();
                    assert_equiv(code, cpu, mem);
                }
            }
        }

        // Top-10 manosaba pattern: sar rcx, 3; imul rcx, rax
        // Verify exact GPRs, CF/OF (per Intel SDM, SF/ZF/PF/AF are undefined after IMUL),
        // and exact canonical NZCV (N/Z from SAR, C=!ov/V=ov from IMUL).
        let sar_imul: &[u8] = &[
            0x48, 0xC1, 0xF9, 0x03, // sar rcx, 3
            0x48, 0x0F, 0xAF, 0xC8, // imul rcx, rax
        ];
        for &(rcx, rax) in &[
            (0u64, 5u64),
            (-16i64 as u64, 3),
            (0x7FFF_FFFF_FFFF_FFFF, 0x100),
            (0x8000_0000_0000_0000, 0x10),
        ] {
            let (mut init_cpu, init_mem) = make_env(sar_imul);
            init_cpu.regs[1] = rcx;
            init_cpu.regs[0] = rax;
            init_cpu.rflags |= OF | AF;
            let blk = lift_x64_block(CODE_BASE, sar_imul, &|_| false).expect("lift failed");
            assert_eq!(blk.guest_insns, 2);

            let mut ref_cpu = init_cpu.clone();
            let mut ref_mem = clone_test_mem(&mut make_env(sar_imul).1, sar_imul);
            for _ in 0..2 {
                ref_cpu.step_fallback(&mut ref_mem).unwrap();
            }
            let mut ir_cpu = init_cpu;
            let mut ir_mem = init_mem;
            let mut ir_state = sync_to_ir(&ir_cpu);
            exec_block_on_bus(&blk, &mut ir_state, &mut TestMemBus(&mut ir_mem)).unwrap();
            sync_from_ir(&mut ir_cpu, &ir_state);
            assert_eq!(ir_cpu.regs, ref_cpu.regs);
            assert_eq!(ir_cpu.rip, ref_cpu.rip);
            assert_eq!(ir_cpu.retired, ref_cpu.retired);
            assert_eq!(ir_cpu.rflags & (CF | OF), ref_cpu.rflags & (CF | OF));
            // Canonical NZCV matches ref's exact SF, ZF, !CF, OF!
            let expected_nzcv = ((((ref_cpu.rflags >> 7) & 1) as u32) << 31)
                | ((((ref_cpu.rflags >> 6) & 1) as u32) << 30)
                | (((((ref_cpu.rflags & 1) ^ 1) & 1) as u32) << 29)
                | ((((ref_cpu.rflags >> 11) & 1) as u32) << 28);
            assert_eq!(ir_state.nzcv, expected_nzcv);
        }
    }

    #[test]
    fn inc_dec_live_cf_and_after_add_sub_match_cpu64() {
        // Standalone & chained inc/dec (32/64-bit, reg & mem) with CF=0 and CF=1.
        let sequences: &[&[u8]] = &[
            &[0x48, 0xFF, 0xC0],                   // inc rax
            &[0xFF, 0xC0],                         // inc eax
            &[0x49, 0xFF, 0xCE],                   // dec r14
            &[0xFF, 0xCE],                         // dec esi
            &[0x48, 0xFF, 0x06],                   // inc qword ptr [rsi]
            &[0xFF, 0x0E],                         // dec dword ptr [rsi]
            &[0x48, 0x01, 0xD8, 0x49, 0xFF, 0xCE], // add rax, rbx; dec r14
            &[0x48, 0x29, 0xD8, 0x48, 0xFF, 0xC1], // sub rax, rbx; inc rcx
            &[0x01, 0xD8, 0xFF, 0xCE],             // add eax, ebx; dec esi
            &[0x29, 0xD8, 0xFF, 0xC1],             // sub eax, ebx; inc ecx
            // Top-10 manosaba patterns: dec r14; mov rcx, r12 / dec esi; mov r8d, edi
            &[0x49, 0xFF, 0xCE, 0x4C, 0x89, 0xE1],
            &[0xFF, 0xCE, 0x41, 0x89, 0xF8],
            // add + dec + memory store + kill (tests nzcv_live propagation through dec!).
            &[
                0x48, 0x01, 0xD8, // add rax, rbx
                0x49, 0xFF, 0xCE, // dec r14
                0x4C, 0x89, 0x37, // mov [rdi], r14
                0x48, 0x83, 0xC0, 0x01, // add rax, 1
            ],
            // add + dec + setb/seta/setbe/setle reading canonical NZCV!
            &[
                0x48, 0x01, 0xD8, // add rax, rbx
                0x49, 0xFF, 0xCE, // dec r14
                0x0F, 0x92, 0xC1, // setb cl
                0x0F, 0x97, 0xC2, // seta dl
                0x44, 0x0F, 0x96, 0xC0, // setbe r8b
                0x44, 0x0F, 0x9E, 0xC9, // setle r9b
            ],
            // Chained inc then dec preserving CF from prior ADD.
            &[
                0x48, 0x01, 0xD8, // add rax, rbx
                0x49, 0xFF, 0xC6, // inc r14
                0x49, 0xFF, 0xCE, // dec r14
                0x0F, 0x92, 0xC1, // setb cl
            ],
        ];
        let vals: &[(u64, u64, u64)] = &[
            (0, 0, 0),
            (u64::MAX, 1, 0x8000_0000_0000_0000),
            (0x7FFF_FFFF_FFFF_FFFF, 1, 1),
            (0x7FFF_FFFF, 2, 0x8000_0000),
            (0xFFFF_FFFF, 1, 0x10),
            (5, 10, 0x0F),
        ];
        for &code in sequences {
            for &(a, b, r14) in vals {
                for &init_rf in &[0u64, CF, OF | AF | PF, CF | ZF | SF] {
                    let (mut cpu, mut mem) = make_env(code);
                    cpu.regs[0] = a;
                    cpu.regs[3] = b;
                    cpu.regs[6] = DATA_BASE;
                    cpu.regs[7] = DATA_BASE + 8;
                    cpu.regs[12] = 0xCAFE_BABE_1234_5678;
                    cpu.regs[14] = r14;
                    cpu.rflags = (cpu.rflags & !ARITH) | init_rf;
                    mem.write_int(DATA_BASE, 8, r14).unwrap();
                    assert_equiv(code, cpu, mem);
                }
            }
        }

        // Faulting store after `add rax, rbx; dec r14` must preserve exact CF and DEC flags!
        let fault_seq: &[u8] = &[
            0x48, 0x01, 0xD8, // add rax, rbx (sets CF=1)
            0x49, 0xFF, 0xCE, // dec r14 (preserves CF=1, updates PF/AF/ZF/SF/OF)
            0x4C, 0x89, 0x37, // mov [rdi], r14 (faults!)
        ];
        let (mut cpu, mem) = make_env(fault_seq);
        cpu.regs[0] = u64::MAX;
        cpu.regs[3] = 1;
        cpu.regs[7] = 0xDEAD_0000;
        cpu.regs[14] = 0x8000_0000_0000_0000;
        assert_fault_equiv(fault_seq, cpu, mem, CODE_BASE + 6, 2);

        // Faulting `dec qword ptr [rdi]` must leave CF and all regs/flags untouched!
        let dec_fault: &[u8] = &[0x48, 0xFF, 0x0F];
        let (mut cpu, mem) = make_env(dec_fault);
        cpu.regs[7] = 0xDEAD_0000;
        cpu.rflags = (cpu.rflags & !ARITH) | CF | OF | AF;
        assert_fault_equiv(dec_fault, cpu, mem, CODE_BASE, 0);
    }

    #[test]
    fn bt_bts_btr_btc_live_flags_match_cpu64() {
        let sequences: &[&[u8]] = &[
            // Register forms (imm8 & reg bit index, incl. self-aliasing `bts rax, rax`)
            &[0x48, 0x0F, 0xBA, 0xE8, 0x05],       // bts rax, 5
            &[0x0F, 0xBA, 0xF0, 0x1F],             // btr eax, 0x1f
            &[0x48, 0x0F, 0xBA, 0xF8, 0x3F],       // btc rax, 63
            &[0x48, 0x0F, 0xBA, 0xE0, 0x07],       // bt rax, 7
            &[0x4C, 0x0F, 0xAB, 0xD2],             // bts rdx, r10
            &[0x48, 0x0F, 0xAB, 0xDA],             // bts rdx, rbx
            &[0x48, 0x0F, 0xAB, 0xC0],             // bts rax, rax
            &[0x0F, 0xB3, 0xC8],                   // btr eax, ecx
            &[0x48, 0x0F, 0xBB, 0xC8],             // btc rax, rcx
            &[0x48, 0x0F, 0xA3, 0xC8],             // bt rax, rcx
            // Top-10 manosaba pattern: btr eax, 0x1f; mov [rbp], eax
            &[0x0F, 0xBA, 0xF0, 0x1F, 0x89, 0x45, 0x00],
            // Memory forms (imm8 & reg bit index, incl. LOCK prefix & negative index)
            &[0xF0, 0x48, 0x0F, 0xAB, 0x16],       // lock bts [rsi], rdx
            &[0xF0, 0x48, 0x0F, 0xBA, 0x2E, 0x09], // lock bts qword ptr [rsi], 9
            &[0xF0, 0x0F, 0xBA, 0x36, 0x1F],       // lock btr dword ptr [rsi], 31
            &[0xF0, 0x48, 0x0F, 0xBB, 0x0E],       // lock btc [rsi], rcx
            &[0x48, 0x0F, 0xA3, 0x0E],             // bt [rsi], rcx
            &[0x0F, 0xB3, 0x0E],                   // btr [rsi], ecx
            // After ADD/SUB (must preserve PF/AF/ZF/SF/OF while overriding CF!)
            &[
                0x48, 0x01, 0xD8, // add rax, rbx
                0x0F, 0xBA, 0xF0, 0x1F, // btr eax, 0x1f
                0x0F, 0x92, 0xC1, // setb cl
                0x0F, 0x97, 0xC2, // seta dl
                0x44, 0x0F, 0x94, 0xC0, // sete r8b
            ],
            // Chained btr then bts preserving base op flags
            &[
                0x48, 0x29, 0xD8, // sub rax, rbx
                0x48, 0x0F, 0xBA, 0xF0, 0x01, // btr rax, 1
                0x48, 0x0F, 0xBA, 0xE8, 0x03, // bts rax, 3
            ],
            // bts followed by dec (dec must read CF set by bts!)
            &[
                0x48, 0x0F, 0xBA, 0xE8, 0x05, // bts rax, 5
                0x49, 0xFF, 0xCE, // dec r14
                0x0F, 0x92, 0xC1, // setb cl
            ],
            // bts followed by ja/jbe (uses both CF from bts and ZF from prior sub!)
            &[
                0x48, 0x29, 0xD8, // sub rax, rbx
                0x48, 0x0F, 0xBA, 0xE8, 0x05, // bts rax, 5
                0x77, 0x02, // ja +2
                0x90, 0x90,
            ],
        ];
        for &code in sequences {
            for &(rax, rcx, mem_val) in &[
                (0x8000_0000_0000_0020u64, 5u64, 0xDEAD_BEEF_CAFE_0208u64),
                (0x0000_0000_0000_0008u64, 65u64, 0x0000_0000_8000_0000u64),
                (0xFFFF_FFFF_FFFF_FFFFu64, (-3i64) as u64, 0x5555_5555_5555_5555u64),
            ] {
                for &init_rf in &[0u64, CF | PF | AF | ZF | SF | OF, ZF | OF, SF | AF] {
                    let (mut cpu, mut mem) = make_env(code);
                    cpu.regs[0] = rax;
                    cpu.regs[1] = rcx;
                    cpu.regs[2] = 13;
                    cpu.regs[3] = 0x0000_0000_0000_0020;
                    cpu.regs[5] = DATA_BASE + 32; // rbp
                    cpu.regs[6] = DATA_BASE + 16; // rsi (room for negative offset)
                    cpu.regs[10] = 63;
                    cpu.regs[14] = 0x10;
                    cpu.rflags = (cpu.rflags & !ARITH) | init_rf;
                    mem.write_int(DATA_BASE + 8, 8, !mem_val).unwrap();
                    mem.write_int(DATA_BASE + 16, 8, mem_val).unwrap();
                    mem.write_int(DATA_BASE + 24, 8, mem_val ^ 0xFF).unwrap();
                    assert_equiv(code, cpu, mem);
                }
            }
        }

        // Faulting store after `add; btr` must preserve base ADD flags with CF overridden!
        let fault_after_btr: &[u8] = &[
            0x48, 0x01, 0xD8, // add rax, rbx
            0x0F, 0xBA, 0xF0, 0x1F, // btr eax, 0x1f (CF=1)
            0x89, 0x45, 0x00, // mov [rbp], eax (faults!)
        ];
        let (mut cpu, mem) = make_env(fault_after_btr);
        cpu.regs[0] = 0x8000_0000;
        cpu.regs[3] = 0;
        cpu.regs[5] = 0xDEAD_0000;
        assert_fault_equiv(fault_after_btr, cpu, mem, CODE_BASE + 7, 2);

        // Faulting `lock bts [rsi], rdx` leaves regs and flags untouched.
        let lock_bts_fault: &[u8] = &[0xF0, 0x48, 0x0F, 0xAB, 0x16];
        let (mut cpu, mem) = make_env(lock_bts_fault);
        cpu.regs[2] = 7;
        cpu.regs[6] = 0xDEAD_0000;
        cpu.rflags = (cpu.rflags & !ARITH) | ZF | OF | AF;
        assert_fault_equiv(lock_bts_fault, cpu, mem, CODE_BASE, 0);
    }

    #[test]
    fn lock_or_and_xor_add_match_cpu64() {
        let sequences: &[&[u8]] = &[
            &[0xF0, 0x83, 0x0C, 0x24, 0x00],       // lock or dword ptr [rsp], 0x0
            &[0xF0, 0x48, 0x83, 0x0E, 0x00],       // lock or qword ptr [rsi], 0x0
            &[0xF0, 0x83, 0x0E, 0x0F],             // lock or dword ptr [rsi], 0xf
            &[0xF0, 0x48, 0x09, 0x06],             // lock or [rsi], rax
            &[0xF0, 0x83, 0x26, 0x0F],             // lock and dword ptr [rsi], 0xf
            &[0xF0, 0x48, 0x21, 0x06],             // lock and [rsi], rax
            &[0xF0, 0x83, 0x36, 0xFF],             // lock xor dword ptr [rsi], -1
            &[0xF0, 0x48, 0x31, 0x06],             // lock xor [rsi], rax
            &[0xF0, 0x83, 0x06, 0x01],             // lock add dword ptr [rsi], 1
            &[0xF0, 0x48, 0x01, 0x06],             // lock add [rsi], rax
            // Followed by Jcc / Setcc to test canonical NZCV!
            &[
                0xF0, 0x83, 0x0C, 0x24, 0x00, // lock or dword ptr [rsp], 0
                0x0F, 0x94, 0xC1, // sete cl
                0x0F, 0x98, 0xC2, // sets dl
            ],
            &[
                0xF0, 0x48, 0x01, 0x06, // lock add [rsi], rax
                0x0F, 0x92, 0xC1, // setb cl
                0x0F, 0x90, 0xC2, // seto dl
            ],
        ];
        for &code in sequences {
            for &(mem_val, rax) in &[
                (0u64, 0u64),
                (0xFFFF_FFFFu64, 1u64),
                (0x7FFF_FFFF_FFFF_FFFFu64, 1u64),
                (0x8000_0000_0000_0005u64, 0x0000_0000_0000_001F),
            ] {
                for &init_rf in &[0u64, CF | OF | AF, ZF | SF | PF] {
                    let (mut cpu, mut mem) = make_env(code);
                    cpu.regs[0] = rax;
                    cpu.regs[6] = DATA_BASE;
                    cpu.rflags = (cpu.rflags & !ARITH) | init_rf;
                    mem.write_int(DATA_BASE, 8, mem_val).unwrap();
                    mem.write_int(STACK_BASE + PAGE, 8, mem_val).unwrap();
                    assert_equiv(code, cpu, mem);
                }
            }
        }

        // Faulting `lock or dword ptr [rsp], 0` leaves regs and flags untouched.
        let lock_fault: &[u8] = &[0xF0, 0x83, 0x0C, 0x24, 0x00];
        let (mut cpu, mem) = make_env(lock_fault);
        cpu.regs[4] = 0xDEAD_0000;
        cpu.rflags = (cpu.rflags & !ARITH) | CF | OF | AF;
        assert_fault_equiv(lock_fault, cpu, mem, CODE_BASE, 0);
    }

    #[test]
    fn narrow_8_16_bit_shifts_match_cpu64() {
        let sequences: &[&[u8]] = &[
            // Top-10 manosaba pattern: shr al, 0x5; and al, 0x1
            &[0xC0, 0xE8, 0x05, 0x24, 0x01],
            // Standalone 8-bit shifts (count = 1, 5, 8, 9, 31)
            &[0xC0, 0xE8, 0x05], // shr al, 5
            &[0xD0, 0xE8],       // shr al, 1
            &[0xC0, 0xE8, 0x08], // shr al, 8
            &[0xC0, 0xE8, 0x09], // shr al, 9
            &[0xD0, 0xE0],       // shl al, 1
            &[0xC0, 0xE0, 0x03], // shl al, 3
            &[0xC0, 0xE0, 0x08], // shl al, 8
            &[0xC0, 0xE0, 0x09], // shl al, 9
            &[0xD0, 0xF8],       // sar al, 1
            &[0xC0, 0xF8, 0x04], // sar al, 4
            &[0xC0, 0xF8, 0x08], // sar al, 8
            &[0xC0, 0xF8, 0x1F], // sar al, 31
            // 16-bit shifts (count = 1, 5, 16, 17)
            &[0x66, 0xD1, 0xE8],       // shr ax, 1
            &[0x66, 0xC1, 0xE8, 0x05], // shr ax, 5
            &[0x66, 0xC1, 0xE8, 0x10], // shr ax, 16
            &[0x66, 0xC1, 0xE8, 0x11], // shr ax, 17
            &[0x66, 0xD1, 0xE0],       // shl ax, 1
            &[0x66, 0xC1, 0xE0, 0x07], // shl ax, 7
            &[0x66, 0xC1, 0xE0, 0x10], // shl ax, 16
            &[0x66, 0xC1, 0xE0, 0x11], // shl ax, 17
            &[0x66, 0xD1, 0xF8],       // sar ax, 1
            &[0x66, 0xC1, 0xF8, 0x09], // sar ax, 9
            &[0x66, 0xC1, 0xF8, 0x10], // sar ax, 16
            &[0x66, 0xC1, 0xF8, 0x1F], // sar ax, 31
            // Memory operands (byte & word)
            &[0xC0, 0x2E, 0x05],       // shr byte ptr [rsi], 5
            &[0x66, 0xC1, 0x26, 0x03], // shl word ptr [rsi], 3
            // In-block consumer reading canonical NZCV (checks CF, OF preserved for cnt>1, ZF, SF)
            &[
                0xC0, 0xE8, 0x05, // shr al, 5
                0x0F, 0x92, 0xC1, // setb cl
                0x0F, 0x94, 0xC2, // sete dl
                0x0F, 0x90, 0xC3, // seto bl
            ],
            &[
                0x66, 0xC1, 0xF8, 0x09, // sar ax, 9
                0x0F, 0x92, 0xC1, // setb cl
                0x0F, 0x98, 0xC2, // sets dl
                0x0F, 0x90, 0xC3, // seto bl
            ],
        ];
        for &code in sequences {
            for &rax in &[
                0xDEAD_BEEF_CAFE_0000u64,
                0xDEAD_BEEF_CAFE_00A5,
                0xDEAD_BEEF_CAFE_8081,
                0xDEAD_BEEF_CAFE_7F40,
                0xDEAD_BEEF_CAFE_FFFF,
            ] {
                for &init_rf in &[0u64, AF | OF, CF | AF, ZF | SF | PF] {
                    let (mut cpu, mut mem) = make_env(code);
                    cpu.regs[0] = rax;
                    cpu.regs[6] = DATA_BASE;
                    cpu.rflags = (cpu.rflags & !ARITH) | init_rf;
                    mem.write_int(DATA_BASE, 8, rax).unwrap();
                    assert_equiv(code, cpu, mem);
                }
            }
        }
    }
}
