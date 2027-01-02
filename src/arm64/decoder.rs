//! AArch64 (ARMv8-A) instruction lifter translating 32-bit guest instructions
//! into `WireIR` basic blocks.
//!
//! References:
//! - Arm Architecture Reference Manual for A-profile architecture (ARM DDI 0487)

use crate::ir::interp::BlockLifter;
use crate::ir::memory::GuestMemory;
use crate::ir::ops::{
    fp_reg, tmp_reg, AtomicRmwKind, BlockTerm, Cond, IrBlock, RegId, SysReg, VecOpKind, Width,
    WireOp, SP_REG, TMP_BASE, ZERO_REG,
};

const MAX_BLOCK_INSNS: u32 = 64;

pub struct Arm64Lifter;

impl Arm64Lifter {
    pub const fn new() -> Self {
        Self
    }
}

impl Default for Arm64Lifter {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn gpr_zr(r: u32) -> RegId {
    let idx = (r & 31) as RegId;
    if idx == 31 {
        ZERO_REG
    } else {
        idx
    }
}

#[inline]
fn gpr_sp(r: u32) -> RegId {
    let idx = (r & 31) as RegId;
    if idx == 31 {
        SP_REG
    } else {
        idx
    }
}

#[inline]
fn vreg(r: u32) -> RegId {
    fp_reg((r & 31) as u8)
}

#[inline]
fn sign_extend(val: u64, bits: u32) -> i64 {
    debug_assert!(bits > 0 && bits <= 64);
    if bits == 64 {
        return val as i64;
    }
    let shift = 64 - bits;
    ((val << shift) as i64) >> shift
}

/// ARM64 `DecodeBitMasks(N, imms, immr, immediate)` for logical immediates.
/// Returns `Some(wmask)` (64-bit replicated pattern) or `None` if reserved.
fn decode_bit_masks(sf: bool, n: u32, imms: u32, immr: u32) -> Option<u64> {
    let combined = (n << 6) | (!imms & 0x3F);
    if combined == 0 {
        return None;
    }
    let len = 31 - combined.leading_zeros();
    if len < 1 {
        return None;
    }
    let levels = (1u32 << len) - 1;
    let s = imms & levels;
    let r = immr & levels;
    if s == levels {
        return None;
    }
    let esize = 1u32 << len;
    if !sf && esize > 32 {
        return None;
    }
    let ones = s + 1;
    let welem: u64 = if ones >= 64 {
        !0u64
    } else {
        (1u64 << ones) - 1
    };
    let elem_mask: u64 = if esize >= 64 {
        !0u64
    } else {
        (1u64 << esize) - 1
    };
    let rot = r % esize;
    let rotated = if rot == 0 {
        welem
    } else {
        ((welem >> rot) | (welem << (esize - rot))) & elem_mask
    };
    // Replicate `esize`-bit pattern across 64 bits.
    let mut result = 0u64;
    let mut shift = 0u32;
    while shift < 64 {
        result |= rotated << shift;
        shift += esize;
    }
    if !sf {
        result &= 0xFFFF_FFFF;
    }
    Some(result)
}

/// ARM64 8-bit floating-point immediate (`VFPExpandImm`).
fn expand_fp_imm8(imm8: u32, is_64: bool) -> u64 {
    let sign = ((imm8 >> 7) & 1) as u64;
    let bit6 = (imm8 >> 6) & 1;
    let exp_low = ((imm8 >> 4) & 0x3) as u64;
    let frac = (imm8 & 0xF) as u64;
    if is_64 {
        let rep = if bit6 != 0 { 0xFFu64 } else { 0u64 };
        let exp = ((bit6 as u64 ^ 1) << 10) | (rep << 2) | exp_low;
        (sign << 63) | (exp << 52) | (frac << 48)
    } else {
        let rep = if bit6 != 0 { 0x1Fu64 } else { 0u64 };
        let exp = ((bit6 as u64 ^ 1) << 7) | (rep << 2) | exp_low;
        (sign << 31) | (exp << 23) | (frac << 19)
    }
}

/// Decode NEON `AdvSIMDExpandImm(op, cmode, abcdefgh)` to a 64-bit replicated pattern.
fn expand_neon_imm(op: u32, cmode: u32, imm8: u64) -> (u64, Width) {
    match cmode >> 1 {
        0 => (imm8, Width::W32),
        1 => (imm8 << 8, Width::W32),
        2 => (imm8 << 16, Width::W32),
        3 => (imm8 << 24, Width::W32),
        4 => (imm8, Width::W16),
        5 => (imm8 << 8, Width::W16),
        6 => {
            if (cmode & 1) == 0 {
                ((imm8 << 8) | 0xFF, Width::W32)
            } else {
                ((imm8 << 16) | 0xFFFF, Width::W32)
            }
        }
        7 => match (cmode & 1, op) {
            (0, 0) => (imm8, Width::W8),
            (0, 1) => {
                // 64-bit byte-expanded mask
                let mut v = 0u64;
                for i in 0..8 {
                    if ((imm8 >> i) & 1) != 0 {
                        v |= 0xFFu64 << (i * 8);
                    }
                }
                (v, Width::W64)
            }
            (1, 0) => (expand_fp_imm8(imm8 as u32, false), Width::W32),
            (1, 1) => (expand_fp_imm8(imm8 as u32, true), Width::W64),
            _ => (imm8, Width::W64),
        },
        _ => (imm8, Width::W64),
    }
}

/// Emit `dst = shifted(rm)` into `dst` (which must be a scratch temp) using `t_sh` for amount.
fn emit_shifted_reg(
    ops: &mut Vec<WireOp>,
    dst: RegId,
    t_sh: RegId,
    rm: RegId,
    shift_kind: u32,
    imm6: u32,
    is_64: bool,
) -> RegId {
    if imm6 == 0 && shift_kind == 0 {
        return rm;
    }
    if rm == ZERO_REG {
        return ZERO_REG;
    }
    let sh = if is_64 { imm6 & 63 } else { imm6 & 31 };
    if sh == 0 {
        return rm;
    }
    ops.push(WireOp::MovImm {
        dst: t_sh,
        imm: sh as u64,
    });
    match shift_kind {
        0 => ops.push(WireOp::Lsl {
            dst,
            lhs: rm,
            rhs: t_sh,
            is_64,
        }),
        1 => ops.push(WireOp::Lsr {
            dst,
            lhs: rm,
            rhs: t_sh,
            is_64,
        }),
        2 => ops.push(WireOp::Asr {
            dst,
            lhs: rm,
            rhs: t_sh,
            is_64,
        }),
        _ => ops.push(WireOp::Ror {
            dst,
            lhs: rm,
            rhs: t_sh,
            is_64,
        }),
    }
    dst
}

/// Emit extended register operand (`UXTB..SXTX` + optional left shift `0..=4`).
fn emit_extended_reg(
    ops: &mut Vec<WireOp>,
    dst: RegId,
    t_sh: RegId,
    rm: RegId,
    option: u32,
    imm3: u32,
    is_64: bool,
) -> RegId {
    if rm == ZERO_REG {
        return ZERO_REG;
    }
    let src_op = match option {
        0 => Some(WireOp::Zxt {
            dst,
            src: rm,
            from: Width::W8,
            is_64,
        }),
        1 => Some(WireOp::Zxt {
            dst,
            src: rm,
            from: Width::W16,
            is_64,
        }),
        2 => Some(WireOp::Zxt {
            dst,
            src: rm,
            from: Width::W32,
            is_64,
        }),
        3 => {
            if imm3 == 0 {
                None
            } else {
                Some(WireOp::MovReg {
                    dst,
                    src: rm,
                    is_64,
                })
            }
        }
        4 => Some(WireOp::Sxt {
            dst,
            src: rm,
            from: Width::W8,
            is_64,
        }),
        5 => Some(WireOp::Sxt {
            dst,
            src: rm,
            from: Width::W16,
            is_64,
        }),
        6 => Some(WireOp::Sxt {
            dst,
            src: rm,
            from: Width::W32,
            is_64,
        }),
        _ => {
            if imm3 == 0 {
                None
            } else {
                Some(WireOp::MovReg {
                    dst,
                    src: rm,
                    is_64,
                })
            }
        }
    };
    let mut cur = match src_op {
        Some(op) => {
            ops.push(op);
            dst
        }
        None => rm,
    };
    if imm3 != 0 {
        let sh = imm3 & 7;
        ops.push(WireOp::MovImm {
            dst: t_sh,
            imm: sh as u64,
        });
        ops.push(WireOp::Lsl {
            dst,
            lhs: cur,
            rhs: t_sh,
            is_64,
        });
        cur = dst;
    }
    cur
}

fn lift_one(insn: u32, pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    // Canonical NOP
    if insn == 0xD503_201F {
        ops.push(WireOp::Nop);
        return None;
    }

    let op0 = (insn >> 25) & 0xF;
    match op0 {
        // 100x: Data processing -- Immediate
        0b1000 | 0b1001 => lift_dp_imm(insn, pc, ops),
        // 101x: Branches, exception generation, system instructions
        0b1010 | 0b1011 => lift_branch_sys(insn, pc, ops),
        // x1x0: Loads and stores
        0b0100 | 0b0110 | 0b1100 | 0b1110 => lift_ldst(insn, pc, ops),
        // x101: Data processing -- Register
        0b0101 | 0b1101 => lift_dp_reg(insn, pc, ops),
        // x111: Data processing -- SIMD and Floating-Point
        0b0111 | 0b1111 => lift_fp_simd(insn, pc, ops),
        _ => Some(BlockTerm::Trap(insn)),
    }
}

fn lift_dp_imm(insn: u32, pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let op_group = (insn >> 23) & 0x7;
    let sf = ((insn >> 31) & 1) != 0;
    let rd_raw = insn & 0x1F;
    let rn_raw = (insn >> 5) & 0x1F;

    match op_group {
        // PC-rel addressing: ADR / ADRP
        0b000 | 0b001 => {
            let is_adrp = ((insn >> 31) & 1) != 0;
            let immlo = (insn >> 29) & 0x3;
            let immhi = (insn >> 5) & 0x7FFFF;
            let imm21 = ((immhi << 2) | immlo) as u64;
            let offset = sign_extend(imm21, 21);
            let target = if is_adrp {
                (pc & !0xFFF).wrapping_add((offset << 12) as u64)
            } else {
                pc.wrapping_add(offset as u64)
            };
            ops.push(WireOp::MovImm {
                dst: gpr_zr(rd_raw),
                imm: target,
            });
            None
        }
        // Add/subtract (immediate)
        0b010 | 0b011 => {
            let is_sub = ((insn >> 30) & 1) != 0;
            let set_flags = ((insn >> 29) & 1) != 0;
            let sh = ((insn >> 22) & 1) != 0;
            let imm12 = ((insn >> 10) & 0xFFF) as u64;
            let imm = if sh { imm12 << 12 } else { imm12 };
            let rn = gpr_sp(rn_raw);
            let rd = if set_flags {
                gpr_zr(rd_raw)
            } else {
                gpr_sp(rd_raw)
            };
            if set_flags {
                let t0 = tmp_reg(0);
                ops.push(WireOp::MovImm { dst: t0, imm });
                if is_sub {
                    ops.push(WireOp::Subs {
                        dst: rd,
                        lhs: rn,
                        rhs: t0,
                        is_64: sf,
                    });
                } else {
                    ops.push(WireOp::Adds {
                        dst: rd,
                        lhs: rn,
                        rhs: t0,
                        is_64: sf,
                    });
                }
            } else if is_sub {
                ops.push(WireOp::SubImm {
                    dst: rd,
                    lhs: rn,
                    imm,
                    is_64: sf,
                });
            } else {
                ops.push(WireOp::AddImm {
                    dst: rd,
                    lhs: rn,
                    imm,
                    is_64: sf,
                });
            }
            None
        }
        // Logical (immediate)
        0b100 => {
            let opc = (insn >> 29) & 0x3;
            let n = (insn >> 22) & 1;
            let immr = (insn >> 16) & 0x3F;
            let imms = (insn >> 10) & 0x3F;
            if !sf && n != 0 {
                return Some(BlockTerm::Trap(insn));
            }
            let Some(imm) = decode_bit_masks(sf, n, imms, immr) else {
                return Some(BlockTerm::Trap(insn));
            };
            let rn = gpr_zr(rn_raw);
            let rd = if opc == 3 {
                gpr_zr(rd_raw)
            } else {
                gpr_sp(rd_raw)
            };
            let t0 = tmp_reg(0);
            ops.push(WireOp::MovImm { dst: t0, imm });
            match opc {
                0 => ops.push(WireOp::And {
                    dst: rd,
                    lhs: rn,
                    rhs: t0,
                    is_64: sf,
                }),
                1 => ops.push(WireOp::Or {
                    dst: rd,
                    lhs: rn,
                    rhs: t0,
                    is_64: sf,
                }),
                2 => ops.push(WireOp::Xor {
                    dst: rd,
                    lhs: rn,
                    rhs: t0,
                    is_64: sf,
                }),
                _ => ops.push(WireOp::Ands {
                    dst: rd,
                    lhs: rn,
                    rhs: t0,
                    is_64: sf,
                }),
            }
            None
        }
        // Move wide (immediate): MOVN / MOVZ / MOVK
        0b101 => {
            let opc = (insn >> 29) & 0x3;
            let hw = ((insn >> 21) & 0x3) as u32;
            if !sf && hw >= 2 {
                return Some(BlockTerm::Trap(insn));
            }
            let shift = hw * 16;
            let imm16 = ((insn >> 5) & 0xFFFF) as u64;
            let rd = gpr_zr(rd_raw);
            match opc {
                // MOVN
                0 => {
                    let mut val = !(imm16 << shift);
                    if !sf {
                        val &= 0xFFFF_FFFF;
                    }
                    ops.push(WireOp::MovImm { dst: rd, imm: val });
                }
                // MOVZ
                2 => {
                    ops.push(WireOp::MovImm {
                        dst: rd,
                        imm: imm16 << shift,
                    });
                }
                // MOVK
                3 => {
                    let mask = !(0xFFFFu64 << shift);
                    let t0 = tmp_reg(0);
                    let t1 = tmp_reg(1);
                    ops.push(WireOp::MovImm { dst: t0, imm: mask });
                    ops.push(WireOp::And {
                        dst: t1,
                        lhs: rd,
                        rhs: t0,
                        is_64: sf,
                    });
                    ops.push(WireOp::MovImm {
                        dst: t0,
                        imm: imm16 << shift,
                    });
                    ops.push(WireOp::Or {
                        dst: rd,
                        lhs: t1,
                        rhs: t0,
                        is_64: sf,
                    });
                }
                _ => return Some(BlockTerm::Trap(insn)),
            }
            None
        }
        // Bitfield: SBFM / BFM / UBFM
        0b110 => {
            let opc = (insn >> 29) & 0x3;
            let immr = ((insn >> 16) & 0x3F) as u8;
            let imms = ((insn >> 10) & 0x3F) as u8;
            let rn = gpr_zr(rn_raw);
            let rd = gpr_zr(rd_raw);
            let width_bits: u8 = if sf { 64 } else { 32 };
            let max_s: u8 = width_bits - 1;
            match opc {
                // SBFM
                0 => {
                    // Fast paths: ASR, SXTB, SXTH, SXTW
                    if imms == max_s {
                        let t0 = tmp_reg(0);
                        ops.push(WireOp::MovImm {
                            dst: t0,
                            imm: immr as u64,
                        });
                        ops.push(WireOp::Asr {
                            dst: rd,
                            lhs: rn,
                            rhs: t0,
                            is_64: sf,
                        });
                    } else if immr == 0 && imms == 7 {
                        ops.push(WireOp::Sxt {
                            dst: rd,
                            src: rn,
                            from: Width::W8,
                            is_64: sf,
                        });
                    } else if immr == 0 && imms == 15 {
                        ops.push(WireOp::Sxt {
                            dst: rd,
                            src: rn,
                            from: Width::W16,
                            is_64: sf,
                        });
                    } else if sf && immr == 0 && imms == 31 {
                        ops.push(WireOp::Sxt {
                            dst: rd,
                            src: rn,
                            from: Width::W32,
                            is_64: true,
                        });
                    } else {
                        let t0 = tmp_reg(0);
                        let t1 = tmp_reg(1);
                        ops.push(WireOp::MovImm { dst: t0, imm: 0 });
                        ops.push(WireOp::Bfm {
                            dst: t0,
                            src: rn,
                            immr,
                            imms,
                            is_64: sf,
                        });
                        let sh = if imms >= immr {
                            width_bits - (imms - immr + 1)
                        } else {
                            immr - imms - 1
                        };
                        if sh > 0 {
                            ops.push(WireOp::MovImm {
                                dst: t1,
                                imm: sh as u64,
                            });
                            ops.push(WireOp::Lsl {
                                dst: t0,
                                lhs: t0,
                                rhs: t1,
                                is_64: sf,
                            });
                            ops.push(WireOp::Asr {
                                dst: rd,
                                lhs: t0,
                                rhs: t1,
                                is_64: sf,
                            });
                        } else {
                            ops.push(WireOp::MovReg {
                                dst: rd,
                                src: t0,
                                is_64: sf,
                            });
                        }
                    }
                }
                // BFM
                1 => {
                    ops.push(WireOp::Bfm {
                        dst: rd,
                        src: rn,
                        immr,
                        imms,
                        is_64: sf,
                    });
                }
                // UBFM
                2 => {
                    if imms == max_s {
                        let t0 = tmp_reg(0);
                        ops.push(WireOp::MovImm {
                            dst: t0,
                            imm: immr as u64,
                        });
                        ops.push(WireOp::Lsr {
                            dst: rd,
                            lhs: rn,
                            rhs: t0,
                            is_64: sf,
                        });
                    } else if imms.wrapping_add(1) == immr && immr != 0 {
                        let lsl_amt = width_bits - immr;
                        let t0 = tmp_reg(0);
                        ops.push(WireOp::MovImm {
                            dst: t0,
                            imm: lsl_amt as u64,
                        });
                        ops.push(WireOp::Lsl {
                            dst: rd,
                            lhs: rn,
                            rhs: t0,
                            is_64: sf,
                        });
                    } else if immr == 0 && imms == 7 {
                        ops.push(WireOp::Zxt {
                            dst: rd,
                            src: rn,
                            from: Width::W8,
                            is_64: sf,
                        });
                    } else if immr == 0 && imms == 15 {
                        ops.push(WireOp::Zxt {
                            dst: rd,
                            src: rn,
                            from: Width::W16,
                            is_64: sf,
                        });
                    } else {
                        let t0 = tmp_reg(0);
                        ops.push(WireOp::MovImm { dst: t0, imm: 0 });
                        ops.push(WireOp::Bfm {
                            dst: t0,
                            src: rn,
                            immr,
                            imms,
                            is_64: sf,
                        });
                        ops.push(WireOp::MovReg {
                            dst: rd,
                            src: t0,
                            is_64: sf,
                        });
                    }
                }
                _ => return Some(BlockTerm::Trap(insn)),
            }
            None
        }
        // Extract: EXTR
        0b111 => {
            let rm = gpr_zr((insn >> 16) & 0x1F);
            let lsb = ((insn >> 10) & 0x3F) as u8;
            let rn = gpr_zr(rn_raw);
            let rd = gpr_zr(rd_raw);
            ops.push(WireOp::Extr {
                dst: rd,
                hi: rn,
                lo: rm,
                lsb,
                is_64: sf,
            });
            None
        }
        _ => Some(BlockTerm::Trap(insn)),
    }
}

fn lift_branch_sys(insn: u32, pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    // Unconditional branch (immediate): B / BL
    if (insn & 0x7C00_0000) == 0x1400_0000 {
        let is_link = ((insn >> 31) & 1) != 0;
        let imm26 = (insn & 0x03FF_FFFF) as u64;
        let target = pc.wrapping_add((sign_extend(imm26, 26) << 2) as u64);
        return if is_link {
            Some(BlockTerm::CallDirect {
                target,
                ret_pc: pc.wrapping_add(4),
                link_reg: 30,
            })
        } else {
            Some(BlockTerm::Jump(target))
        };
    }

    // Compare and branch (immediate): CBZ / CBNZ
    if (insn & 0x7E00_0000) == 0x3400_0000 {
        let is_64 = ((insn >> 31) & 1) != 0;
        let nonzero = ((insn >> 24) & 1) != 0;
        let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
        let target = pc.wrapping_add((sign_extend(imm19, 19) << 2) as u64);
        let rt = gpr_zr(insn & 0x1F);
        return Some(BlockTerm::BranchZero {
            reg: rt,
            is_64,
            nonzero,
            target,
            fallthrough: pc.wrapping_add(4),
        });
    }

    // Test and branch (immediate): TBZ / TBNZ
    if (insn & 0x7E00_0000) == 0x3600_0000 {
        let b5 = (insn >> 31) & 1;
        let nonzero = ((insn >> 24) & 1) != 0;
        let b40 = (insn >> 19) & 0x1F;
        let bit = ((b5 << 5) | b40) as u8;
        let imm14 = ((insn >> 5) & 0x3FFF) as u64;
        let target = pc.wrapping_add((sign_extend(imm14, 14) << 2) as u64);
        let rt = gpr_zr(insn & 0x1F);
        return Some(BlockTerm::BranchBit {
            reg: rt,
            bit,
            nonzero,
            target,
            fallthrough: pc.wrapping_add(4),
        });
    }

    // Conditional branch (immediate): B.cond
    if (insn & 0xFF00_0010) == 0x5400_0000 {
        let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
        let target = pc.wrapping_add((sign_extend(imm19, 19) << 2) as u64);
        let cond = Cond::from_u8((insn & 0xF) as u8);
        return Some(BlockTerm::BranchCond {
            cond,
            target,
            fallthrough: pc.wrapping_add(4),
        });
    }

    // Exception generation: SVC / BRK / HLT
    if (insn & 0xFF00_0000) == 0xD400_0000 {
        let opc = (insn >> 21) & 0x7;
        let imm16 = (insn >> 5) & 0xFFFF;
        let ll = insn & 0x3;
        return match (opc, ll) {
            // SVC #imm16
            (0, 1) => {
                ops.push(WireOp::Syscall(imm16));
                Some(BlockTerm::Fallthrough(pc.wrapping_add(4)))
            }
            // BRK #imm16 / HLT #imm16
            (1, 0) | (2, 0) => Some(BlockTerm::Trap(insn)),
            _ => Some(BlockTerm::Trap(insn)),
        };
    }

    // Unconditional branch (register): BR / BLR / RET (including PAC aliases BRAA/BLRAA/RETAA/RETAB)
    if (insn & 0xFE00_0000) == 0xD600_0000 {
        let opc = (insn >> 21) & 0xF;
        let rn = gpr_zr((insn >> 5) & 0x1F);
        return match opc {
            0b0000 => Some(BlockTerm::IndirectJump(rn)),
            0b0001 => Some(BlockTerm::CallIndirect {
                reg: rn,
                ret_pc: pc.wrapping_add(4),
                link_reg: 30,
            }),
            0b0010 => Some(BlockTerm::Return(rn)),
            // PAC-authenticated return stubs (treat as plain RET in no-PAC software VM)
            0b0100 | 0b0101 => Some(BlockTerm::Return(30)),
            // BRAA / BRAB / BLRAA / BLRAB
            0b1000 | 0b1001 => Some(BlockTerm::IndirectJump(rn)),
            _ => Some(BlockTerm::Trap(insn)),
        };
    }

    // MRS / MSR (register) -- MUST be checked before the 0xD500_0000 HINT/SYS mask!
    if (insn & 0xFFD0_0000) == 0xD510_0000 || (insn & 0xFFD0_0000) == 0xD530_0000 {
        let is_read = ((insn >> 21) & 1) != 0;
        let op0 = (insn >> 19) & 0x3;
        let op1 = (insn >> 16) & 0x7;
        let crn = (insn >> 12) & 0xF;
        let crm = (insn >> 8) & 0xF;
        let op2 = (insn >> 5) & 0x7;
        let rt = gpr_zr(insn & 0x1F);

        let key = (op0, op1, crn, crm, op2);
        let sys_reg = match key {
            (3, 3, 13, 0, 2) => Some(SysReg::TpidrEl0),
            (3, 3, 13, 0, 3) => Some(SysReg::TpidrroEl0),
            (3, 3, 14, 0, 2) => Some(SysReg::CntvctEl0),
            (3, 3, 14, 0, 0) => Some(SysReg::CntfrqEl0),
            (3, 3, 4, 4, 0) => Some(SysReg::Fpcr),
            (3, 3, 4, 4, 1) => Some(SysReg::Fpsr),
            _ => None,
        };

        if let Some(reg) = sys_reg {
            if is_read {
                ops.push(WireOp::ReadSysReg { dst: rt, reg });
            } else {
                ops.push(WireOp::WriteSysReg { reg, src: rt });
            }
        } else if is_read {
            // Safe defaults for common capability probes.
            let val = match key {
                (3, 3, 0, 0, 7) => 0x10u64,        // DCZID_EL0: DZP=1 (DC ZVA disabled)
                (3, 3, 0, 0, 1) => 0x8444_C004u64, // CTR_EL0: 64B cache lines
                _ => 0u64,
            };
            ops.push(WireOp::MovImm { dst: rt, imm: val });
        } else {
            ops.push(WireOp::Nop);
        }
        return None;
    }

    // System instructions
    if (insn & 0xFFC0_0000) == 0xD500_0000 {
        // HINT / NOP / YIELD / WFE / WFI / SEV / SEVL / BTI / XPACLRI
        if (insn & 0xFFFF_F01F) == 0xD503_201F {
            ops.push(WireOp::Nop);
            return None;
        }
        // DMB / DSB / ISB / CLREX
        if (insn & 0xFFFF_F0FF) == 0xD503_30BF
            || (insn & 0xFFFF_F0FF) == 0xD503_309F
            || (insn & 0xFFFF_F0FF) == 0xD503_30DF
        {
            ops.push(WireOp::MemoryBarrier);
            return None;
        }
        if (insn & 0xFFFF_F0FF) == 0xD503_305F {
            // CLREX
            ops.push(WireOp::MemoryBarrier);
            return None;
        }
        // SYS (cache maintenance DC/IC/AT/TLBI) -> treat safely as NOP
        if (insn & 0xFFE0_0000) == 0xD500_0000 {
            ops.push(WireOp::Nop);
            return None;
        }
        // MSR (immediate) / PSTATE -> NOP
        if (insn & 0xFFF8_001F) == 0xD500_401F {
            ops.push(WireOp::Nop);
            return None;
        }
        ops.push(WireOp::Nop);
        return None;
    }

    Some(BlockTerm::Trap(insn))
}

fn lift_dp_reg(insn: u32, _pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let sf = ((insn >> 31) & 1) != 0;
    let op = (insn >> 30) & 1;
    let s = (insn >> 29) & 1;
    let op1 = (insn >> 28) & 1;
    let op2 = (insn >> 21) & 0xF;
    let rd = gpr_zr(insn & 0x1F);
    let rn_raw = (insn >> 5) & 0x1F;
    let rn = gpr_zr(rn_raw);
    let rm = gpr_zr((insn >> 16) & 0x1F);

    if op1 == 0 {
        // Logical (shifted register): op2[3] == 0
        if (op2 & 0b1000) == 0 {
            let opc = (op << 1) | s;
            let shift_kind = (insn >> 22) & 0x3;
            let n = ((insn >> 21) & 1) != 0;
            let imm6 = (insn >> 10) & 0x3F;
            let rhs = emit_shifted_reg(ops, tmp_reg(0), tmp_reg(1), rm, shift_kind, imm6, sf);
            match (opc, n) {
                (0, false) => ops.push(WireOp::And {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (0, true) => ops.push(WireOp::Bic {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (1, false) => ops.push(WireOp::Or {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (1, true) => ops.push(WireOp::Orn {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (2, false) => ops.push(WireOp::Xor {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (2, true) => ops.push(WireOp::Eon {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (3, false) => ops.push(WireOp::Ands {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                // BICS
                (3, true) => {
                    let t2 = tmp_reg(2);
                    ops.push(WireOp::Bic {
                        dst: t2,
                        lhs: rn,
                        rhs,
                        is_64: sf,
                    });
                    ops.push(WireOp::Ands {
                        dst: rd,
                        lhs: t2,
                        rhs: t2,
                        is_64: sf,
                    });
                }
                _ => unreachable!(),
            }
            return None;
        }

        // Add/subtract (shifted register): op2[3] == 1, op2[0] == 0
        if (op2 & 0b1001) == 0b1000 {
            let shift_kind = (insn >> 22) & 0x3;
            let imm6 = (insn >> 10) & 0x3F;
            let rhs = emit_shifted_reg(ops, tmp_reg(0), tmp_reg(1), rm, shift_kind, imm6, sf);
            match (op, s) {
                (0, 0) => ops.push(WireOp::Add {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (0, 1) => ops.push(WireOp::Adds {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                (1, 0) => ops.push(WireOp::Sub {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
                _ => ops.push(WireOp::Subs {
                    dst: rd,
                    lhs: rn,
                    rhs,
                    is_64: sf,
                }),
            }
            return None;
        }

        // Add/subtract (extended register): op2 == 1001
        if op2 == 0b1001 {
            let option = (insn >> 13) & 0x7;
            let imm3 = (insn >> 10) & 0x7;
            let lhs = gpr_sp(rn_raw);
            let dst = if s == 1 {
                rd
            } else {
                gpr_sp(insn & 0x1F)
            };
            let rhs = emit_extended_reg(ops, tmp_reg(0), tmp_reg(1), rm, option, imm3, sf);
            match (op, s) {
                (0, 0) => ops.push(WireOp::Add {
                    dst,
                    lhs,
                    rhs,
                    is_64: sf,
                }),
                (0, 1) => ops.push(WireOp::Adds {
                    dst,
                    lhs,
                    rhs,
                    is_64: sf,
                }),
                (1, 0) => ops.push(WireOp::Sub {
                    dst,
                    lhs,
                    rhs,
                    is_64: sf,
                }),
                _ => ops.push(WireOp::Subs {
                    dst,
                    lhs,
                    rhs,
                    is_64: sf,
                }),
            }
            return None;
        }

        return Some(BlockTerm::Trap(insn));
    }

    // op1 == 1
    // Data-processing (3 source): MADD / MSUB / SMADDL / SMSUBL / SMULH / UMADDL / UMSUBL / UMULH
    if (op2 & 0b1000) != 0 {
        let op54 = (insn >> 29) & 0x3;
        let op31 = (insn >> 21) & 0x7;
        let o0 = (insn >> 15) & 1;
        let ra = gpr_zr((insn >> 10) & 0x1F);
        if op54 != 0 {
            return Some(BlockTerm::Trap(insn));
        }
        match (op31, o0) {
            (0, 0) => ops.push(WireOp::Madd {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
                is_64: sf,
            }),
            (0, 1) => ops.push(WireOp::Msub {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
                is_64: sf,
            }),
            (1, 0) if sf => ops.push(WireOp::Smaddl {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
            }),
            (1, 1) if sf => ops.push(WireOp::Smsubl {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
            }),
            (2, 0) if sf => ops.push(WireOp::Smulh {
                dst: rd,
                lhs: rn,
                rhs: rm,
            }),
            (5, 0) if sf => ops.push(WireOp::Umaddl {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
            }),
            (5, 1) if sf => ops.push(WireOp::Umsubl {
                dst: rd,
                mul_a: rn,
                mul_b: rm,
                acc: ra,
            }),
            (6, 0) if sf => ops.push(WireOp::Umulh {
                dst: rd,
                lhs: rn,
                rhs: rm,
            }),
            _ => return Some(BlockTerm::Trap(insn)),
        }
        return None;
    }

    match op2 {
        // Add/subtract (with carry): ADC / ADCS / SBC / SBCS
        0b0000 => {
            match (op, s) {
                (0, 0) => ops.push(WireOp::Adc {
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    is_64: sf,
                }),
                (0, 1) => ops.push(WireOp::Adcs {
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    is_64: sf,
                }),
                (1, 0) => ops.push(WireOp::Sbc {
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    is_64: sf,
                }),
                _ => ops.push(WireOp::Sbcs {
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    is_64: sf,
                }),
            }
            None
        }
        // Conditional compare (register & immediate): CCMP / CCMN
        0b0010 => {
            let is_imm = ((insn >> 11) & 1) != 0;
            let cond = Cond::from_u8(((insn >> 12) & 0xF) as u8);
            let nzcv_imm = (insn & 0xF) as u8;
            let t0 = tmp_reg(0);
            let mut rhs = if is_imm {
                let imm5 = ((insn >> 16) & 0x1F) as u64;
                ops.push(WireOp::MovImm { dst: t0, imm: imm5 });
                t0
            } else {
                rm
            };
            // CCMN (op == 0) compares `lhs + rhs` == `lhs - (-rhs)` for non-zero rhs.
            if op == 0 {
                let t1 = tmp_reg(1);
                ops.push(WireOp::Sub {
                    dst: t1,
                    lhs: ZERO_REG,
                    rhs,
                    is_64: sf,
                });
                rhs = t1;
            }
            ops.push(WireOp::Ccmp {
                cond,
                lhs: rn,
                rhs,
                nzcv_imm,
                is_64: sf,
            });
            None
        }
        // Conditional select: CSEL / CSINC / CSINV / CSNEG
        0b0100 => {
            let cond = Cond::from_u8(((insn >> 12) & 0xF) as u8);
            let o2 = (insn >> 10) & 1;
            match (op, o2) {
                // CSEL
                (0, 0) => ops.push(WireOp::Csel {
                    dst: rd,
                    cond,
                    when_true: rn,
                    when_false: rm,
                    is_64: sf,
                }),
                // CSINC
                (0, 1) => {
                    let t0 = tmp_reg(0);
                    ops.push(WireOp::AddImm {
                        dst: t0,
                        lhs: rm,
                        imm: 1,
                        is_64: sf,
                    });
                    ops.push(WireOp::Csel {
                        dst: rd,
                        cond,
                        when_true: rn,
                        when_false: t0,
                        is_64: sf,
                    });
                }
                // CSINV
                (1, 0) => {
                    let t0 = tmp_reg(0);
                    ops.push(WireOp::MovImm {
                        dst: t0,
                        imm: if sf { !0u64 } else { 0xFFFF_FFFF },
                    });
                    ops.push(WireOp::Xor {
                        dst: t0,
                        lhs: rm,
                        rhs: t0,
                        is_64: sf,
                    });
                    ops.push(WireOp::Csel {
                        dst: rd,
                        cond,
                        when_true: rn,
                        when_false: t0,
                        is_64: sf,
                    });
                }
                // CSNEG
                _ => {
                    let t0 = tmp_reg(0);
                    ops.push(WireOp::Sub {
                        dst: t0,
                        lhs: ZERO_REG,
                        rhs: rm,
                        is_64: sf,
                    });
                    ops.push(WireOp::Csel {
                        dst: rd,
                        cond,
                        when_true: rn,
                        when_false: t0,
                        is_64: sf,
                    });
                }
            }
            None
        }
        // Data-processing (2 source) / Data-processing (1 source)
        0b0110 => {
            if op == 0 {
                // 2-source: UDIV / SDIV / LSLV / LSRV / ASRV / RORV
                let opcode = (insn >> 10) & 0x3F;
                match opcode {
                    2 => ops.push(WireOp::Udiv {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    3 => ops.push(WireOp::Sdiv {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    8 => ops.push(WireOp::Lsl {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    9 => ops.push(WireOp::Lsr {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    10 => ops.push(WireOp::Asr {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    11 => ops.push(WireOp::Ror {
                        dst: rd,
                        lhs: rn,
                        rhs: rm,
                        is_64: sf,
                    }),
                    _ => return Some(BlockTerm::Trap(insn)),
                }
                None
            } else {
                // 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS
                let opcode = (insn >> 10) & 0x3F;
                match opcode {
                    0 => ops.push(WireOp::Rbit {
                        dst: rd,
                        src: rn,
                        is_64: sf,
                    }),
                    1 => ops.push(WireOp::Rev {
                        dst: rd,
                        src: rn,
                        kind: Width::W16,
                        is_64: sf,
                    }),
                    2 if !sf => ops.push(WireOp::Rev {
                        dst: rd,
                        src: rn,
                        kind: Width::W32,
                        is_64: false,
                    }),
                    2 if sf => ops.push(WireOp::Rev {
                        dst: rd,
                        src: rn,
                        kind: Width::W32,
                        is_64: true,
                    }),
                    3 if sf => ops.push(WireOp::Rev {
                        dst: rd,
                        src: rn,
                        kind: Width::W64,
                        is_64: true,
                    }),
                    4 => ops.push(WireOp::Clz {
                        dst: rd,
                        src: rn,
                        is_64: sf,
                    }),
                    // CLS: count leading sign bits = CLZ((x ^ (x >>a 1)) << 1)
                    5 => {
                        let t0 = tmp_reg(0);
                        let t1 = tmp_reg(1);
                        ops.push(WireOp::MovImm { dst: t0, imm: 1 });
                        ops.push(WireOp::Asr {
                            dst: t1,
                            lhs: rn,
                            rhs: t0,
                            is_64: sf,
                        });
                        ops.push(WireOp::Xor {
                            dst: t1,
                            lhs: t1,
                            rhs: rn,
                            is_64: sf,
                        });
                        ops.push(WireOp::Lsl {
                            dst: t1,
                            lhs: t1,
                            rhs: t0,
                            is_64: sf,
                        });
                        ops.push(WireOp::Clz {
                            dst: rd,
                            src: t1,
                            is_64: sf,
                        });
                    }
                    _ => return Some(BlockTerm::Trap(insn)),
                }
                None
            }
        }
        _ => Some(BlockTerm::Trap(insn)),
    }
}

#[inline]
fn width_from_size(size: u32) -> Width {
    match size & 3 {
        0 => Width::W8,
        1 => Width::W16,
        2 => Width::W32,
        _ => Width::W64,
    }
}

#[inline]
fn fp_width(size: u32, opc_hi: u32) -> Width {
    if opc_hi == 1 && size == 0 {
        Width::W128
    } else {
        width_from_size(size)
    }
}

fn lift_ldst(insn: u32, pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let op0 = (insn >> 28) & 0xF;
    let op1 = (insn >> 26) & 1;
    let op2 = (insn >> 23) & 0x3;
    let rn = gpr_sp((insn >> 5) & 0x1F);
    let rt_raw = insn & 0x1F;
    let rt = gpr_zr(rt_raw);
    let size = (insn >> 30) & 0x3;

    // 1. Load/store exclusive & ordered & LSE atomics
    if op1 == 0 && (op0 & 0b0011) == 0b0000 {
        let width = width_from_size(size);
        let o2 = (insn >> 23) & 1;
        let l = (insn >> 22) & 1;
        let o1 = (insn >> 21) & 1;
        let rs = gpr_zr((insn >> 16) & 0x1F);
        let rt2 = gpr_zr((insn >> 10) & 0x1F);
        // STXR / STLXR / LDXR / LDAXR / LDAR / STLR
        match (o2, l, o1) {
            // STXR / STLXR
            (0, 0, 0) => {
                ops.push(WireOp::StoreExclusive {
                    status: rs,
                    src: rt,
                    addr: rn,
                    width,
                });
                return None;
            }
            // LDXR / LDAXR
            (0, 1, 0) => {
                ops.push(WireOp::LoadExclusive {
                    dst: rt,
                    addr: rn,
                    width,
                });
                return None;
            }
            // STXP / STLXP (pair exclusive)
            (0, 0, 1) => {
                let is_64 = size == 3;
                let pw = if is_64 { Width::W64 } else { Width::W32 };
                let step = pw.bytes() as u64;
                let t0 = tmp_reg(0);
                ops.push(WireOp::StoreExclusive {
                    status: rs,
                    src: rt,
                    addr: rn,
                    width: pw,
                });
                ops.push(WireOp::AddImm {
                    dst: t0,
                    lhs: rn,
                    imm: step,
                    is_64: true,
                });
                ops.push(WireOp::Store {
                    src: rt2,
                    addr: t0,
                    offset: 0,
                    width: pw,
                });
                return None;
            }
            // LDXP / LDAXP
            (0, 1, 1) => {
                let is_64 = size == 3;
                let pw = if is_64 { Width::W64 } else { Width::W32 };
                let step = pw.bytes() as i64;
                ops.push(WireOp::LoadExclusive {
                    dst: rt,
                    addr: rn,
                    width: pw,
                });
                ops.push(WireOp::Load {
                    dst: rt2,
                    addr: rn,
                    offset: step,
                    width: pw,
                });
                return None;
            }
            // STLR / STLLR
            (1, 0, 0) => {
                ops.push(WireOp::MemoryBarrier);
                ops.push(WireOp::Store {
                    src: rt,
                    addr: rn,
                    offset: 0,
                    width,
                });
                return None;
            }
            // LDAR / LDLAR
            (1, 1, 0) => {
                ops.push(WireOp::Load {
                    dst: rt,
                    addr: rn,
                    offset: 0,
                    width,
                });
                ops.push(WireOp::MemoryBarrier);
                return None;
            }
            // CAS / CASA / CASL / CASAL
            (1, _, 1) => {
                ops.push(WireOp::AtomicCas {
                    dst: rs,
                    expected: rs,
                    desired: rt,
                    addr: rn,
                    width,
                });
                return None;
            }
            _ => return Some(BlockTerm::Trap(insn)),
        }
    }

    // 2. Load/store literal (PC-relative)
    if (op0 & 0b0011) == 0b0001 && (op2 & 0b10) == 0 {
        let imm19 = ((insn >> 5) & 0x7FFFF) as u64;
        let target = pc.wrapping_add((sign_extend(imm19, 19) << 2) as u64);
        let t0 = tmp_reg(0);
        ops.push(WireOp::MovImm {
            dst: t0,
            imm: target,
        });
        let opc = (insn >> 30) & 0x3;
        if op1 == 0 {
            match opc {
                0 => ops.push(WireOp::Load {
                    dst: rt,
                    addr: t0,
                    offset: 0,
                    width: Width::W32,
                }),
                1 => ops.push(WireOp::Load {
                    dst: rt,
                    addr: t0,
                    offset: 0,
                    width: Width::W64,
                }),
                2 => ops.push(WireOp::LoadSigned {
                    dst: rt,
                    addr: t0,
                    offset: 0,
                    width: Width::W32,
                    is_64: true,
                }),
                _ => ops.push(WireOp::Nop), // PRFM
            }
        } else {
            let width = match opc {
                0 => Width::W32,
                1 => Width::W64,
                2 => Width::W128,
                _ => return Some(BlockTerm::Trap(insn)),
            };
            ops.push(WireOp::Load {
                dst: vreg(rt_raw),
                addr: t0,
                offset: 0,
                width,
            });
        }
        return None;
    }

    // 3. LDAPR (unordered acquire) and LSE atomic memory operations
    if op1 == 0 && (op0 & 0b0011) == 0b0011 && (op2 & 0b10) == 0b00 && ((insn >> 21) & 1) == 1 {
        let width = width_from_size(size);
        let opc = (insn >> 12) & 0xF;
        let op_type = (insn >> 10) & 0x3;
        // LDAPR: size 111000 10 1 11111 1100 00 Rn Rt
        if ((insn >> 22) & 0x3) == 0b10 && ((insn >> 10) & 0x3F) == 0b1100_00 {
            ops.push(WireOp::Load {
                dst: rt,
                addr: rn,
                offset: 0,
                width,
            });
            ops.push(WireOp::MemoryBarrier);
            return None;
        }
        if op_type == 0 {
            let rs = gpr_zr((insn >> 16) & 0x1F);
            match opc {
                0 => ops.push(WireOp::AtomicRmw {
                    kind: AtomicRmwKind::Add,
                    dst: rt,
                    value: rs,
                    addr: rn,
                    width,
                }),
                1 => {
                    // LDCLR: old & !rs
                    let t0 = tmp_reg(0);
                    ops.push(WireOp::MovImm { dst: t0, imm: !0u64 });
                    ops.push(WireOp::Xor {
                        dst: t0,
                        lhs: rs,
                        rhs: t0,
                        is_64: width == Width::W64,
                    });
                    ops.push(WireOp::AtomicRmw {
                        kind: AtomicRmwKind::And,
                        dst: rt,
                        value: t0,
                        addr: rn,
                        width,
                    });
                }
                2 => ops.push(WireOp::AtomicRmw {
                    kind: AtomicRmwKind::Xor,
                    dst: rt,
                    value: rs,
                    addr: rn,
                    width,
                }),
                3 => ops.push(WireOp::AtomicRmw {
                    kind: AtomicRmwKind::Or,
                    dst: rt,
                    value: rs,
                    addr: rn,
                    width,
                }),
                8 => ops.push(WireOp::AtomicRmw {
                    kind: AtomicRmwKind::Swp,
                    dst: rt,
                    value: rs,
                    addr: rn,
                    width,
                }),
                _ => return Some(BlockTerm::Trap(insn)),
            }
            return None;
        }
    }

    // 4. Load/store register pair: LDP / STP / LDPSW / LDNP / STNP
    if (op0 & 0b0011) == 0b0010 {
        let opc = (insn >> 30) & 0x3;
        let mode = (insn >> 23) & 0x3; // 0=NT, 1=post, 2=signed off, 3=pre
        let is_load = ((insn >> 22) & 1) != 0;
        let imm7 = ((insn >> 15) & 0x7F) as u64;
        let rt2_raw = (insn >> 10) & 0x1F;
        let (width, scale, signed_32) = if op1 == 0 {
            match opc {
                0 => (Width::W32, 4i64, false),
                1 => (Width::W32, 4i64, true),
                2 => (Width::W64, 8i64, false),
                _ => return Some(BlockTerm::Trap(insn)),
            }
        } else {
            match opc {
                0 => (Width::W32, 4i64, false),
                1 => (Width::W64, 8i64, false),
                2 => (Width::W128, 16i64, false),
                _ => return Some(BlockTerm::Trap(insn)),
            }
        };
        let off = sign_extend(imm7, 7) * scale;
        let r1 = if op1 == 1 { vreg(rt_raw) } else { rt };
        let r2 = if op1 == 1 {
            vreg(rt2_raw)
        } else {
            gpr_zr(rt2_raw)
        };

        let t0 = tmp_reg(0);
        let addr_reg = match mode {
            // Pre-index
            3 => {
                ops.push(WireOp::AddImm {
                    dst: t0,
                    lhs: rn,
                    imm: off as u64,
                    is_64: true,
                });
                t0
            }
            // Post-index
            1 => {
                ops.push(WireOp::MovReg {
                    dst: t0,
                    src: rn,
                    is_64: true,
                });
                t0
            }
            // Signed offset / non-temporal
            _ => rn,
        };
        let mem_off = if mode == 1 || mode == 3 { 0 } else { off };

        if is_load {
            if signed_32 {
                ops.push(WireOp::LoadSigned {
                    dst: r1,
                    addr: addr_reg,
                    offset: mem_off,
                    width,
                    is_64: true,
                });
                ops.push(WireOp::LoadSigned {
                    dst: r2,
                    addr: addr_reg,
                    offset: mem_off + scale,
                    width,
                    is_64: true,
                });
            } else {
                ops.push(WireOp::LoadPair {
                    dst1: r1,
                    dst2: r2,
                    addr: addr_reg,
                    offset: mem_off,
                    width,
                });
            }
        } else {
            ops.push(WireOp::StorePair {
                src1: r1,
                src2: r2,
                addr: addr_reg,
                offset: mem_off,
                width,
            });
        }

        match mode {
            3 => ops.push(WireOp::MovReg {
                dst: rn,
                src: t0,
                is_64: true,
            }),
            1 => ops.push(WireOp::AddImm {
                dst: rn,
                lhs: t0,
                imm: off as u64,
                is_64: true,
            }),
            _ => {}
        }
        return None;
    }

    // 5. NEON AdvSIMD load/store multiple/single structures: LD1 / ST1 / LD2 / ST2 / etc.
    if op1 == 1 && (op0 & 0b0011) == 0b0000 {
        return lift_neon_ldst(insn, ops);
    }

    // 6. Load/store register (unscaled, pre/post-index, register offset, unsigned imm)
    if (op0 & 0b0011) == 0b0011 {
        let opc = (insn >> 22) & 0x3;
        let is_unsigned_imm = (op2 & 0b10) != 0;
        let (width, is_load, is_signed, dst_is_64) = if op1 == 0 {
            let w = width_from_size(size);
            if size == 3 && opc == 2 {
                // PRFM (memory prefetch hint) -> NOP
                ops.push(WireOp::Nop);
                return None;
            }
            match opc {
                0 => (w, false, false, false),
                1 => (w, true, false, false),
                2 => (w, true, true, true),  // LDRS* X
                _ => (w, true, true, false), // LDRS* W
            }
        } else {
            let w = fp_width(size, opc >> 1);
            let is_ld = (opc & 1) != 0;
            (w, is_ld, false, false)
        };
        let target_reg = if op1 == 1 { vreg(rt_raw) } else { rt };

        if is_unsigned_imm {
            let imm12 = ((insn >> 10) & 0xFFF) as i64;
            let scale = width.bytes() as i64;
            let off = imm12 * scale;
            emit_ldst_op(ops, target_reg, rn, off, width, is_load, is_signed, dst_is_64);
            return None;
        }

        let sub_mode = (insn >> 10) & 0x3;
        let is_reg_off = ((insn >> 21) & 1) != 0 && sub_mode == 0b10;
        if is_reg_off {
            let rm = gpr_zr((insn >> 16) & 0x1F);
            let option = (insn >> 13) & 0x7;
            let s_bit = (insn >> 12) & 1;
            let shift = if s_bit == 1 {
                width.bytes().trailing_zeros()
            } else {
                0
            };
            let t0 = tmp_reg(0);
            let t1 = tmp_reg(1);
            let off_reg = emit_extended_reg(ops, t0, t1, rm, option, shift, true);
            ops.push(WireOp::Add {
                dst: t0,
                lhs: rn,
                rhs: off_reg,
                is_64: true,
            });
            emit_ldst_op(ops, target_reg, t0, 0, width, is_load, is_signed, dst_is_64);
            return None;
        }

        // Unscaled (00), post-index (01), pre-index (11), unprivileged (10 w/ bit21=0)
        let imm9 = ((insn >> 12) & 0x1FF) as u64;
        let off = sign_extend(imm9, 9);
        match sub_mode {
            // Post-index
            0b01 => {
                let t0 = tmp_reg(0);
                ops.push(WireOp::MovReg {
                    dst: t0,
                    src: rn,
                    is_64: true,
                });
                emit_ldst_op(ops, target_reg, t0, 0, width, is_load, is_signed, dst_is_64);
                ops.push(WireOp::AddImm {
                    dst: rn,
                    lhs: t0,
                    imm: off as u64,
                    is_64: true,
                });
            }
            // Pre-index
            0b11 => {
                let t0 = tmp_reg(0);
                ops.push(WireOp::AddImm {
                    dst: t0,
                    lhs: rn,
                    imm: off as u64,
                    is_64: true,
                });
                emit_ldst_op(ops, target_reg, t0, 0, width, is_load, is_signed, dst_is_64);
                ops.push(WireOp::MovReg {
                    dst: rn,
                    src: t0,
                    is_64: true,
                });
            }
            // LDUR / STUR / LDTR / STTR
            _ => {
                emit_ldst_op(ops, target_reg, rn, off, width, is_load, is_signed, dst_is_64);
            }
        }
        return None;
    }

    Some(BlockTerm::Trap(insn))
}

#[allow(clippy::too_many_arguments)]
fn emit_ldst_op(
    ops: &mut Vec<WireOp>,
    reg: RegId,
    addr: RegId,
    offset: i64,
    width: Width,
    is_load: bool,
    is_signed: bool,
    dst_is_64: bool,
) {
    if is_load {
        if is_signed {
            ops.push(WireOp::LoadSigned {
                dst: reg,
                addr,
                offset,
                width,
                is_64: dst_is_64,
            });
        } else {
            ops.push(WireOp::Load {
                dst: reg,
                addr,
                offset,
                width,
            });
        }
    } else {
        ops.push(WireOp::Store {
            src: reg,
            addr,
            offset,
            width,
        });
    }
}

/// Lift NEON `LD1` / `ST1` multiple structures and single-structure `LD1R` / `LD1` / `ST1` (lane).
fn lift_neon_ldst(insn: u32, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let q = ((insn >> 30) & 1) != 0;
    let is_single = ((insn >> 24) & 1) != 0;
    let is_post = ((insn >> 23) & 1) != 0;
    let is_load = ((insn >> 22) & 1) != 0;
    let rm = (insn >> 16) & 0x1F;
    let rn = gpr_sp((insn >> 5) & 0x1F);
    let rt = insn & 0x1F;

    if is_single {
        let r = ((insn >> 21) & 1) != 0;
        let opc3 = (insn >> 13) & 0x7;
        let s = (insn >> 12) & 1;
        let sz = (insn >> 10) & 0x3;
        let t0 = tmp_reg(0);
        let t1 = tmp_reg(1);

        // LD1R (single element replicated to all lanes): R=0, L=1, opc3=110, S=0
        if is_load && !r && opc3 == 0b110 && s == 0 {
            let ew = width_from_size(sz);
            ops.push(WireOp::MovReg {
                dst: t0,
                src: rn,
                is_64: true,
            });
            ops.push(WireOp::Load {
                dst: t1,
                addr: t0,
                offset: 0,
                width: ew,
            });
            ops.push(WireOp::VecOp {
                kind: VecOpKind::Dup,
                dst: vreg(rt),
                lhs: t1,
                rhs: ZERO_REG,
                elem: ew,
                is_128: q,
                imm: 0,
                index: 0,
            });
            if is_post {
                if rm == 31 {
                    ops.push(WireOp::AddImm {
                        dst: rn,
                        lhs: t0,
                        imm: ew.bytes() as u64,
                        is_64: true,
                    });
                } else {
                    ops.push(WireOp::Add {
                        dst: rn,
                        lhs: t0,
                        rhs: gpr_zr(rm),
                        is_64: true,
                    });
                }
            }
            return None;
        }

        // LD1 / ST1 single lane: R=0, opc3 in {000 (B), 010 (H), 100 (S/D)}
        if !r {
            let q_u = u32::from(q);
            let (ew, lane_idx): (Width, u8) = match opc3 {
                0b000 => (Width::W8, ((q_u << 3) | (s << 2) | sz) as u8),
                0b010 if (sz & 1) == 0 => (Width::W16, ((q_u << 2) | (s << 1) | (sz >> 1)) as u8),
                0b100 if sz == 0b00 => (Width::W32, ((q_u << 1) | s) as u8),
                0b100 if sz == 0b01 && s == 0 => (Width::W64, q_u as u8),
                _ => return Some(BlockTerm::Trap(insn)),
            };
            ops.push(WireOp::MovReg {
                dst: t0,
                src: rn,
                is_64: true,
            });
            if is_load {
                ops.push(WireOp::Load {
                    dst: t1,
                    addr: t0,
                    offset: 0,
                    width: ew,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vreg(rt),
                    lhs: t1,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: 0,
                    index: lane_idx,
                });
            } else {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t1,
                    lhs: vreg(rt),
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: 0,
                    index: lane_idx,
                });
                ops.push(WireOp::Store {
                    src: t1,
                    addr: t0,
                    offset: 0,
                    width: ew,
                });
            }
            if is_post {
                if rm == 31 {
                    ops.push(WireOp::AddImm {
                        dst: rn,
                        lhs: t0,
                        imm: ew.bytes() as u64,
                        is_64: true,
                    });
                } else {
                    ops.push(WireOp::Add {
                        dst: rn,
                        lhs: t0,
                        rhs: gpr_zr(rm),
                        is_64: true,
                    });
                }
            }
            return None;
        }
        return Some(BlockTerm::Trap(insn));
    }

    let opcode = (insn >> 12) & 0xF;
    // Only handle LD1/ST1 multiple structures (1..4 registers).
    let nregs = match opcode {
        0b0111 => 1u32,
        0b1010 => 2u32,
        0b0110 => 3u32,
        0b0010 => 4u32,
        _ => return Some(BlockTerm::Trap(insn)),
    };
    let width = if q { Width::W128 } else { Width::W64 };
    let stride = width.bytes() as i64;
    let t0 = tmp_reg(0);
    ops.push(WireOp::MovReg {
        dst: t0,
        src: rn,
        is_64: true,
    });
    for i in 0..nregs {
        let vr = vreg((rt + i) & 31);
        if is_load {
            ops.push(WireOp::Load {
                dst: vr,
                addr: t0,
                offset: (i as i64) * stride,
                width,
            });
        } else {
            ops.push(WireOp::Store {
                src: vr,
                addr: t0,
                offset: (i as i64) * stride,
                width,
            });
        }
    }
    if is_post {
        if rm == 31 {
            ops.push(WireOp::AddImm {
                dst: rn,
                lhs: t0,
                imm: (nregs as u64) * (stride as u64),
                is_64: true,
            });
        } else {
            ops.push(WireOp::Add {
                dst: rn,
                lhs: t0,
                rhs: gpr_zr(rm),
                is_64: true,
            });
        }
    }
    None
}

fn lift_fp_simd(insn: u32, _pc: u64, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let op0 = (insn >> 28) & 0xF;
    let op1 = (insn >> 24) & 0x3;

    // Standard ARM64 encoding table for DP-SIMD&FP (bits[27:25] == 111):
    // - Bit 28 == 0: Advanced SIMD (vector)
    // - Bit 28 == 1 && Bit 30 == 1: Advanced SIMD (scalar) -> handled by lift_neon
    // - Bit 28 == 1 && Bit 30 == 0: Scalar Floating-Point / FP-int conversion
    if (op0 & 0b0001) != 0 && (op0 & 0b0100) == 0 {
        return lift_scalar_fp(insn, ops);
    }
    let _ = op1;
    lift_neon(insn, ops)
}

fn lift_scalar_fp(insn: u32, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let sf = ((insn >> 31) & 1) != 0;
    let ftype = (insn >> 22) & 0x3;
    let is_64 = ftype == 1;
    let rd_raw = insn & 0x1F;
    let rn_raw = (insn >> 5) & 0x1F;
    let rm_raw = (insn >> 16) & 0x1F;
    let ra_raw = (insn >> 10) & 0x1F;

    // FP data-processing (3 source): FMADD / FMSUB / FNMADD / FNMSUB
    if (insn & 0xFF20_0000) == 0x1F00_0000 {
        let o1 = (insn >> 21) & 1;
        let o0 = (insn >> 15) & 1;
        let vd = vreg(rd_raw);
        let vn = vreg(rn_raw);
        let vm = vreg(rm_raw);
        let va = vreg(ra_raw);
        match (o1, o0) {
            (0, 0) => ops.push(WireOp::Fmadd {
                dst: vd,
                mul_a: vn,
                mul_b: vm,
                acc: va,
                is_64,
            }),
            (0, 1) => ops.push(WireOp::Fmsub {
                dst: vd,
                mul_a: vn,
                mul_b: vm,
                acc: va,
                is_64,
            }),
            (1, 0) => {
                // FNMADD: -(va + vn*vm) -- compute Fmadd first to avoid aliasing vd with vn/vm.
                ops.push(WireOp::Fmadd {
                    dst: vd,
                    mul_a: vn,
                    mul_b: vm,
                    acc: va,
                    is_64,
                });
                ops.push(WireOp::Fneg {
                    dst: vd,
                    src: vd,
                    is_64,
                });
            }
            _ => {
                // FNMSUB: -(va - vn*vm) -- compute Fmsub first to avoid aliasing vd with vn/vm.
                ops.push(WireOp::Fmsub {
                    dst: vd,
                    mul_a: vn,
                    mul_b: vm,
                    acc: va,
                    is_64,
                });
                ops.push(WireOp::Fneg {
                    dst: vd,
                    src: vd,
                    is_64,
                });
            }
        }
        return None;
    }

    // Conversion between FP and integer: SCVTF / UCVTF / FCVTZS / FCVTZU / FMOV (general)
    if (insn & 0x7F20_FC00) == 0x1E20_0000 {
        let rmode = (insn >> 19) & 0x3;
        let opcode = (insn >> 16) & 0x7;
        match (rmode, opcode) {
            // SCVTF Vd, Wn/Xn
            (0, 2) => ops.push(WireOp::IntToFloat {
                dst: vreg(rd_raw),
                src: gpr_zr(rn_raw),
                signed: true,
                float_is_64: is_64,
                int_is_64: sf,
            }),
            // UCVTF Vd, Wn/Xn
            (0, 3) => ops.push(WireOp::IntToFloat {
                dst: vreg(rd_raw),
                src: gpr_zr(rn_raw),
                signed: false,
                float_is_64: is_64,
                int_is_64: sf,
            }),
            // FCVTZS Wd/Xd, Vn
            (3, 0) => ops.push(WireOp::FloatToInt {
                dst: gpr_zr(rd_raw),
                src: vreg(rn_raw),
                signed: true,
                float_is_64: is_64,
                int_is_64: sf,
            }),
            // FCVTZU Wd/Xd, Vn
            (3, 1) => ops.push(WireOp::FloatToInt {
                dst: gpr_zr(rd_raw),
                src: vreg(rn_raw),
                signed: false,
                float_is_64: is_64,
                int_is_64: sf,
            }),
            // FCVT{N,P,M,A}{S,U} Wd/Xd, Sn/Dn (round then truncate-to-int, preserving full 128-bit Vn)
            (0, 0) | (0, 1) | (1, 0) | (1, 1) | (2, 0) | (2, 1) | (0, 4) | (0, 5)
                if ftype <= 1 =>
            {
                let mode = match (rmode, opcode & !1) {
                    (0, 0) => 0u8, // N (ties to even)
                    (1, 0) => 1u8, // P (+inf)
                    (2, 0) => 2u8, // M (-inf)
                    (0, 4) => 4u8, // A (ties away from zero)
                    _ => unreachable!(),
                };
                let signed = (opcode & 1) == 0;
                let vn = vreg(rn_raw);
                let t0 = tmp_reg(0);
                let t1 = tmp_reg(1);
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t0,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t1,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                });
                ops.push(WireOp::Frint {
                    dst: vn,
                    src: vn,
                    is_64,
                    mode,
                });
                ops.push(WireOp::FloatToInt {
                    dst: gpr_zr(rd_raw),
                    src: vn,
                    signed,
                    float_is_64: is_64,
                    int_is_64: sf,
                });
                ops.push(WireOp::FmovGprToFp {
                    dst: vn,
                    src: t0,
                    width: Width::W64,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vn,
                    lhs: t1,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                });
            }
            // FMOV Wd/Xd, Sn/Dn  (opcode=6: 0x1E26xxxx / 0x9E66xxxx)
            (0, 6) => ops.push(WireOp::FmovFpToGpr {
                dst: gpr_zr(rd_raw),
                src: vreg(rn_raw),
                width: if sf { Width::W64 } else { Width::W32 },
            }),
            // FMOV Sd/Dd, Wn/Xn  (opcode=7: 0x1E27xxxx / 0x9E67xxxx)
            (0, 7) => ops.push(WireOp::FmovGprToFp {
                dst: vreg(rd_raw),
                src: gpr_zr(rn_raw),
                width: if sf { Width::W64 } else { Width::W32 },
            }),
            // FMOV Xd, Vn.D[1]   (rmode=1, opcode=6: 0x9EAExxxx)
            (1, 6) if sf && ftype == 2 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Umov,
                dst: gpr_zr(rd_raw),
                lhs: vreg(rn_raw),
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 1,
            }),
            // FMOV Vd.D[1], Xn   (rmode=1, opcode=7: 0x9EAFxxxx)
            (1, 7) if sf && ftype == 2 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Ins,
                dst: vreg(rd_raw),
                lhs: gpr_zr(rn_raw),
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 1,
            }),
            _ => return Some(BlockTerm::Trap(insn)),
        }
        return None;
    }

    // FP data-processing (1 source): FMOV / FABS / FNEG / FSQRT / FCVT
    if (insn & 0xFF20_7C00) == 0x1E20_4000 {
        let opcode = (insn >> 15) & 0x3F;
        let vd = vreg(rd_raw);
        let vn = vreg(rn_raw);
        match opcode {
            // FMOV register
            0 => {
                let t0 = tmp_reg(0);
                let w = if is_64 { Width::W64 } else { Width::W32 };
                ops.push(WireOp::FmovFpToGpr {
                    dst: t0,
                    src: vn,
                    width: w,
                });
                ops.push(WireOp::FmovGprToFp {
                    dst: vd,
                    src: t0,
                    width: w,
                });
            }
            1 => ops.push(WireOp::Fabs {
                dst: vd,
                src: vn,
                is_64,
            }),
            2 => ops.push(WireOp::Fneg {
                dst: vd,
                src: vn,
                is_64,
            }),
            3 => ops.push(WireOp::Fsqrt {
                dst: vd,
                src: vn,
                is_64,
            }),
            // FCVT to single (S)
            4 => ops.push(WireOp::Fcvt {
                dst: vd,
                src: vn,
                dst_is_64: false,
                src_is_64: is_64,
            }),
            // FCVT to double (D)
            5 => ops.push(WireOp::Fcvt {
                dst: vd,
                src: vn,
                dst_is_64: true,
                src_is_64: is_64,
            }),
            // FRINTN / FRINTP / FRINTM / FRINTZ / FRINTA / FRINTX / FRINTI
            8 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 0,
            }),
            9 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 1,
            }),
            10 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 2,
            }),
            11 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 3,
            }),
            12 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 4,
            }),
            14 | 15 => ops.push(WireOp::Frint {
                dst: vd,
                src: vn,
                is_64,
                mode: 0,
            }),
            _ => return Some(BlockTerm::Trap(insn)),
        }
        return None;
    }

    // FP compare: FCMP / FCMPE
    if (insn & 0xFF20_3C07) == 0x1E20_2000 {
        let opcode2 = insn & 0x18;
        let vn = vreg(rn_raw);
        let vm = if (opcode2 & 0x8) != 0 {
            ZERO_REG // #0.0
        } else {
            vreg(rm_raw)
        };
        ops.push(WireOp::Fcmp {
            lhs: vn,
            rhs: vm,
            is_64,
        });
        return None;
    }

    // FP immediate: FMOV Vd, #imm8
    if (insn & 0xFF20_1FE0) == 0x1E20_1000 {
        let imm8 = (insn >> 13) & 0xFF;
        let bits = expand_fp_imm8(imm8, is_64);
        let t0 = tmp_reg(0);
        ops.push(WireOp::MovImm { dst: t0, imm: bits });
        ops.push(WireOp::FmovGprToFp {
            dst: vreg(rd_raw),
            src: t0,
            width: if is_64 { Width::W64 } else { Width::W32 },
        });
        return None;
    }

    // FP conditional compare: FCCMP / FCCMPE
    if (insn & 0xFF20_0C00) == 0x1E20_0400 {
        let cond = Cond::from_u8(((insn >> 12) & 0xF) as u8);
        let nzcv_imm = (insn & 0xF) as u8;
        let t_take = tmp_reg(0);
        let t_res = tmp_reg(1);
        let t_one = tmp_reg(2);
        let t_eq = tmp_reg(3);
        let t_lt = tmp_reg(4);
        let t_gt = tmp_reg(5);
        let t_un = tmp_reg(6);
        let t_imm = tmp_reg(7);
        // Save whether `cond` holds before `Fcmp` overwrites NZCV.
        ops.push(WireOp::MovImm { dst: t_one, imm: 1 });
        ops.push(WireOp::Csel {
            dst: t_take,
            cond,
            when_true: t_one,
            when_false: ZERO_REG,
            is_64: true,
        });
        ops.push(WireOp::Fcmp {
            lhs: vreg(rn_raw),
            rhs: vreg(rm_raw),
            is_64,
        });
        // Materialize exact IEEE-754 NZCV from Fcmp (==: 0110, <: 1000, >: 0010, NaN: 0011).
        ops.push(WireOp::MovImm {
            dst: t_eq,
            imm: 0b0110u64 << 28,
        });
        ops.push(WireOp::MovImm {
            dst: t_lt,
            imm: 0b1000u64 << 28,
        });
        ops.push(WireOp::MovImm {
            dst: t_gt,
            imm: 0b0010u64 << 28,
        });
        ops.push(WireOp::MovImm {
            dst: t_un,
            imm: 0b0011u64 << 28,
        });
        ops.push(WireOp::Csel {
            dst: t_res,
            cond: Cond::Vs,
            when_true: t_un,
            when_false: t_gt,
            is_64: true,
        });
        ops.push(WireOp::Csel {
            dst: t_res,
            cond: Cond::Eq,
            when_true: t_eq,
            when_false: t_res,
            is_64: true,
        });
        ops.push(WireOp::Csel {
            dst: t_res,
            cond: Cond::Mi,
            when_true: t_lt,
            when_false: t_res,
            is_64: true,
        });
        // Select between Fcmp's NZCV (if cond held) and nzcv_imm << 28 (otherwise).
        ops.push(WireOp::Subs {
            dst: ZERO_REG,
            lhs: t_take,
            rhs: ZERO_REG,
            is_64: true,
        });
        ops.push(WireOp::MovImm {
            dst: t_imm,
            imm: (nzcv_imm as u64) << 28,
        });
        ops.push(WireOp::Csel {
            dst: t_res,
            cond: Cond::Ne,
            when_true: t_res,
            when_false: t_imm,
            is_64: true,
        });
        ops.push(WireOp::SetNzcv { src: t_res });
        return None;
    }

    // FP conditional select: FCSEL
    if (insn & 0xFF20_0C00) == 0x1E20_0C00 {
        let cond = Cond::from_u8(((insn >> 12) & 0xF) as u8);
        ops.push(WireOp::Fcsel {
            dst: vreg(rd_raw),
            cond,
            when_true: vreg(rn_raw),
            when_false: vreg(rm_raw),
            is_64,
        });
        return None;
    }

    // FP data-processing (2 source): FMUL / FDIV / FADD / FSUB / FNMUL
    if (insn & 0xFF20_0C00) == 0x1E20_0800 {
        let opcode = (insn >> 12) & 0xF;
        let vd = vreg(rd_raw);
        let vn = vreg(rn_raw);
        let vm = vreg(rm_raw);
        match opcode {
            0 => ops.push(WireOp::Fmul {
                dst: vd,
                lhs: vn,
                rhs: vm,
                is_64,
            }),
            1 => ops.push(WireOp::Fdiv {
                dst: vd,
                lhs: vn,
                rhs: vm,
                is_64,
            }),
            2 => ops.push(WireOp::Fadd {
                dst: vd,
                lhs: vn,
                rhs: vm,
                is_64,
            }),
            3 => ops.push(WireOp::Fsub {
                dst: vd,
                lhs: vn,
                rhs: vm,
                is_64,
            }),
            // FMAX / FMIN / FMAXNM / FMINNM (scalar IEEE compare + select; NaN safe fallback via Fcsel)
            4 | 6 => {
                ops.push(WireOp::Fcmp {
                    lhs: vn,
                    rhs: vm,
                    is_64,
                });
                ops.push(WireOp::Fcsel {
                    dst: vd,
                    cond: Cond::Gt,
                    when_true: vn,
                    when_false: vm,
                    is_64,
                });
            }
            5 | 7 => {
                ops.push(WireOp::Fcmp {
                    lhs: vn,
                    rhs: vm,
                    is_64,
                });
                ops.push(WireOp::Fcsel {
                    dst: vd,
                    cond: Cond::Lt,
                    when_true: vn,
                    when_false: vm,
                    is_64,
                });
            }
            // FNMUL
            8 => {
                ops.push(WireOp::Fmul {
                    dst: vd,
                    lhs: vn,
                    rhs: vm,
                    is_64,
                });
                ops.push(WireOp::Fneg {
                    dst: vd,
                    src: vd,
                    is_64,
                });
            }
            _ => return Some(BlockTerm::Trap(insn)),
        }
        return None;
    }

    Some(BlockTerm::Trap(insn))
}

fn lift_neon(insn: u32, ops: &mut Vec<WireOp>) -> Option<BlockTerm> {
    let q = ((insn >> 30) & 1) != 0;
    let u = ((insn >> 29) & 1) != 0;
    let size = (insn >> 22) & 0x3;
    let elem = width_from_size(size);
    let vd = vreg(insn & 0x1F);
    let vn = vreg((insn >> 5) & 0x1F);
    let vm = vreg((insn >> 16) & 0x1F);

    // Scalar FP absolute difference: FABD Sd/Dd, Sn/Dn, Sm/Dm (0x7EA0_D400 / 0x7EE0_D400)
    if (insn & 0xFFA0_FC00) == 0x7EA0_D400 {
        let is_64 = ((insn >> 22) & 1) != 0;
        ops.push(WireOp::Fsub {
            dst: vd,
            lhs: vn,
            rhs: vm,
            is_64,
        });
        ops.push(WireOp::Fabs {
            dst: vd,
            src: vd,
            is_64,
        });
        return None;
    }

    // Scalar pairwise FP add: FADDP Sd, Vn.2S (0x7E30_D800) / FADDP Dd, Vn.2D (0x7E70_D800)
    if (insn & 0xFFBF_FC00) == 0x7E30_D800 {
        let is_64 = ((insn >> 22) & 1) != 0;
        let fw = if is_64 { Width::W64 } else { Width::W32 };
        let rd_raw = insn & 0x1F;
        let v_tmp = vreg((rd_raw + 1) & 31);
        let t0 = tmp_reg(0);
        let t1 = tmp_reg(1);
        let t2 = tmp_reg(2);
        let t3 = tmp_reg(3);
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t2,
            lhs: vn,
            rhs: ZERO_REG,
            elem: fw,
            is_128: true,
            imm: 0,
            index: 0,
        });
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t3,
            lhs: vn,
            rhs: ZERO_REG,
            elem: fw,
            is_128: true,
            imm: 0,
            index: 1,
        });
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t0,
            lhs: v_tmp,
            rhs: ZERO_REG,
            elem: Width::W64,
            is_128: true,
            imm: 0,
            index: 0,
        });
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t1,
            lhs: v_tmp,
            rhs: ZERO_REG,
            elem: Width::W64,
            is_128: true,
            imm: 0,
            index: 1,
        });
        ops.push(WireOp::FmovGprToFp {
            dst: vd,
            src: t2,
            width: fw,
        });
        ops.push(WireOp::FmovGprToFp {
            dst: v_tmp,
            src: t3,
            width: fw,
        });
        ops.push(WireOp::Fadd {
            dst: vd,
            lhs: vd,
            rhs: v_tmp,
            is_64,
        });
        ops.push(WireOp::FmovGprToFp {
            dst: v_tmp,
            src: t0,
            width: Width::W64,
        });
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Ins,
            dst: v_tmp,
            lhs: t1,
            rhs: ZERO_REG,
            elem: Width::W64,
            is_128: true,
            imm: 0,
            index: 1,
        });
        return None;
    }

    // Scalar pairwise integer add: ADDP Dd, Vn.2D (0x5EF1_B800)
    if (insn & 0xFFFF_FC00) == 0x5EF1_B800 {
        let t0 = tmp_reg(0);
        let t1 = tmp_reg(1);
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t0,
            lhs: vn,
            rhs: ZERO_REG,
            elem: Width::W64,
            is_128: true,
            imm: 0,
            index: 0,
        });
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t1,
            lhs: vn,
            rhs: ZERO_REG,
            elem: Width::W64,
            is_128: true,
            imm: 0,
            index: 1,
        });
        ops.push(WireOp::Add {
            dst: t0,
            lhs: t0,
            rhs: t1,
            is_64: true,
        });
        ops.push(WireOp::FmovGprToFp {
            dst: vd,
            src: t0,
            width: Width::W64,
        });
        return None;
    }

    // 0. AdvSIMD scalar 2-reg misc: SCVTF, UCVTF, FCVTZS, FCVTZU, ABS, NEG
    if (insn & 0xDF3E_0C00) == 0x5E20_0800 {
        let opcode = (insn >> 12) & 0x1F;
        let t0 = tmp_reg(0);
        match (u, opcode) {
            // SCVTF / UCVTF (scalar): size=0 -> s/i32, size=1 -> d/i64
            (signed_flag, 0b11101) if (size & 2) == 0 => {
                let is_64 = (size & 1) != 0;
                let w = if is_64 { Width::W64 } else { Width::W32 };
                ops.push(WireOp::FmovFpToGpr {
                    dst: t0,
                    src: vn,
                    width: w,
                });
                ops.push(WireOp::IntToFloat {
                    dst: vd,
                    src: t0,
                    signed: !signed_flag,
                    float_is_64: is_64,
                    int_is_64: is_64,
                });
                return None;
            }
            // FCVTZS / FCVTZU (scalar): size=2 -> s/i32, size=3 -> d/i64
            (unsigned_flag, 0b11011) if (size & 2) != 0 => {
                let is_64 = (size & 1) != 0;
                let w = if is_64 { Width::W64 } else { Width::W32 };
                ops.push(WireOp::FloatToInt {
                    dst: t0,
                    src: vn,
                    signed: !unsigned_flag,
                    float_is_64: is_64,
                    int_is_64: is_64,
                });
                ops.push(WireOp::FmovGprToFp {
                    dst: vd,
                    src: t0,
                    width: w,
                });
                return None;
            }
            // Scalar integer ABS / NEG (D register, size=3)
            (false, 0b01011) if size == 3 => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Abs,
                    dst: vd,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: false,
                    imm: 0,
                    index: 0,
                });
                return None;
            }
            (true, 0b01011) if size == 3 => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Neg,
                    dst: vd,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: false,
                    imm: 0,
                    index: 0,
                });
                return None;
            }
            _ => return Some(BlockTerm::Trap(insn)),
        }
    }

    // 0b. AdvSIMD scalar copy: DUP <V><d>, <Vn>.<Ts>[index] (0x5E00_0400)
    if (insn & 0xFFE0_FC00) == 0x5E00_0400 {
        let imm5 = (insn >> 16) & 0x1F;
        let tz = imm5.trailing_zeros();
        if tz > 3 {
            return Some(BlockTerm::Trap(insn));
        }
        let ew = width_from_size(tz);
        let index = (imm5 >> (tz + 1)) as u8;
        let t0 = tmp_reg(0);
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Umov,
            dst: t0,
            lhs: vn,
            rhs: ZERO_REG,
            elem: ew,
            is_128: true,
            imm: 0,
            index,
        });
        ops.push(WireOp::FmovGprToFp {
            dst: vd,
            src: t0,
            width: Width::W64,
        });
        return None;
    }

    // 1. AdvSIMD copy: DUP (element/general), INS (general/element), UMOV, SMOV
    if (insn & 0x9FE0_8400) == 0x0E00_0400 {
        let imm5 = (insn >> 16) & 0x1F;
        let imm4 = (insn >> 11) & 0xF;
        let tz = imm5.trailing_zeros();
        if tz > 3 {
            return Some(BlockTerm::Trap(insn));
        }
        let ew = width_from_size(tz);
        let index = (imm5 >> (tz + 1)) as u8;
        let op = (insn >> 29) & 1;

        match (op, imm4) {
            // DUP (element)
            (0, 0b0000) => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Dup,
                    dst: vd,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: q,
                    imm: 0,
                    index,
                });
                return None;
            }
            // DUP (general)
            (0, 0b0001) => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Dup,
                    dst: vd,
                    lhs: gpr_zr((insn >> 5) & 0x1F),
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: q,
                    imm: 0,
                    index: 0,
                });
                return None;
            }
            // SMOV
            (0, 0b0101) => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Smov,
                    dst: gpr_zr(insn & 0x1F),
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: q,
                    imm: 0,
                    index,
                });
                return None;
            }
            // UMOV
            (0, 0b0111) => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: gpr_zr(insn & 0x1F),
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: q,
                    imm: 0,
                    index,
                });
                return None;
            }
            // INS (general)
            (0, 0b0011) => {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: gpr_zr((insn >> 5) & 0x1F),
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: 0,
                    index,
                });
                return None;
            }
            // INS (element)
            (1, _) => {
                let src_idx = (imm4 >> tz) as u8;
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: src_idx as u64,
                    index,
                });
                return None;
            }
            _ => return Some(BlockTerm::Trap(insn)),
        }
    }

    // 2. AdvSIMD modified immediate: MOVI / MVNI / ORR(imm) / BIC(imm) / FMOV(imm)
    if (insn & 0x9FF8_0400) == 0x0F00_0400 {
        let op = (insn >> 29) & 1;
        let cmode = (insn >> 12) & 0xF;
        let abc = (insn >> 16) & 0x7;
        let defgh = (insn >> 5) & 0x1F;
        let imm8 = ((abc << 5) | defgh) as u64;
        let (pattern, ew) = expand_neon_imm(op, cmode, imm8);
        let is_orr_or_bic = (cmode & 0b1100) != 0b1100 && (cmode & 1) == 1;
        let is_mvni = op == 1
            && (((cmode & 0b1100) != 0b1100 && (cmode & 1) == 0)
                || cmode == 0b1100
                || cmode == 0b1101);
        if is_orr_or_bic {
            // ORR (op=0) / BIC (op=1) vector immediate: vd = vd OP pattern (zero high 64b if !q)
            let p64 = match ew {
                Width::W16 => (pattern & 0xFFFF).wrapping_mul(0x0001_0001_0001_0001),
                Width::W32 => {
                    let p = pattern & 0xFFFF_FFFF;
                    p | (p << 32)
                }
                _ => pattern,
            };
            let mask = if op == 1 { !p64 } else { p64 };
            let t0 = tmp_reg(0);
            let t1 = tmp_reg(1);
            let tm = tmp_reg(2);
            ops.push(WireOp::MovImm { dst: tm, imm: mask });
            ops.push(WireOp::VecOp {
                kind: VecOpKind::Umov,
                dst: t0,
                lhs: vd,
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 0,
            });
            ops.push(if op == 1 {
                WireOp::And {
                    dst: t0,
                    lhs: t0,
                    rhs: tm,
                    is_64: true,
                }
            } else {
                WireOp::Or {
                    dst: t0,
                    lhs: t0,
                    rhs: tm,
                    is_64: true,
                }
            });
            if q {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t1,
                    lhs: vd,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                });
                ops.push(if op == 1 {
                    WireOp::And {
                        dst: t1,
                        lhs: t1,
                        rhs: tm,
                        is_64: true,
                    }
                } else {
                    WireOp::Or {
                        dst: t1,
                        lhs: t1,
                        rhs: tm,
                        is_64: true,
                    }
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: t0,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: t1,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                });
            } else {
                ops.push(WireOp::FmovGprToFp {
                    dst: vd,
                    src: t0,
                    width: Width::W64,
                });
            }
        } else {
            let imm = if is_mvni { !pattern } else { pattern };
            ops.push(WireOp::VecOp {
                kind: VecOpKind::MovI,
                dst: vd,
                lhs: ZERO_REG,
                rhs: ZERO_REG,
                elem: ew,
                is_128: q,
                imm,
                index: 0,
            });
        }
        return None;
    }

    // 3. AdvSIMD EXT
    if (insn & 0xBF20_8400) == 0x2E00_0000 {
        let imm4 = ((insn >> 11) & 0xF) as u8;
        ops.push(WireOp::VecOp {
            kind: VecOpKind::Ext,
            dst: vd,
            lhs: vn,
            rhs: vm,
            elem: Width::W8,
            is_128: q,
            imm: 0,
            index: imm4,
        });
        return None;
    }

    // 4. AdvSIMD permute: UZP1 / ZIP1 / UZP2 / ZIP2
    if (insn & 0xBF20_8C00) == 0x0E00_0800 {
        let opcode = (insn >> 12) & 0x7;
        let kind = match opcode {
            1 => VecOpKind::Uzp1,
            3 => VecOpKind::Zip1,
            5 => VecOpKind::Uzp2,
            7 => VecOpKind::Zip2,
            _ => return Some(BlockTerm::Trap(insn)),
        };
        ops.push(WireOp::VecOp {
            kind,
            dst: vd,
            lhs: vn,
            rhs: vm,
            elem: elem,
            is_128: q,
            imm: 0,
            index: 0,
        });
        return None;
    }

    // 5. AdvSIMD 2-reg misc: REV64 / NOT / CNT / CMEQ #0 / ABS / NEG / FCVTL / FCVTN / FABS / FNEG / SCVTF / UCVTF / FCVTZS / FCVTZU
    if (insn & 0x9F3E_0C00) == 0x0E20_0800 {
        let opcode = (insn >> 12) & 0x1F;
        match (u, opcode) {
            // REV64
            (false, 0b00000) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Rev64,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // NOT
            (true, 0b00101) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Not,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: Width::W8,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // CNT
            (false, 0b00101) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Cnt,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: Width::W8,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // CMEQ #0
            (false, 0b01001) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Cmeq,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // ABS (integer)
            (false, 0b01011) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Abs,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // NEG (integer)
            (true, 0b01011) => ops.push(WireOp::VecOp {
                kind: VecOpKind::Neg,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem,
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // FABS (size: 2=f32, 3=f64)
            (false, 0b01111) if (size & 2) != 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fabs,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // FNEG (size: 2=f32, 3=f64)
            (true, 0b01111) if (size & 2) != 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fneg,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // FCVTL / FCVTL2 (size: 0=f16->f32, 1=f32->f64)
            (false, 0b10111) if (size & 2) == 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fcvtl,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if size == 1 { Width::W32 } else { Width::W16 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // FCVTN / FCVTN2 (size: 0=f32->f16, 1=f64->f32)
            (false, 0b10110) if (size & 2) == 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fcvtn,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if size == 1 { Width::W32 } else { Width::W16 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // XTN / XTN2 (size: 0=.8B/.16B, 1=.4H/.8H, 2=.2S/.4S)
            (false, 0b10010) if size < 3 => {
                let t0 = tmp_reg(0);
                if q {
                    // XTN2: preserve vd[0..8], place narrowed vn into vd[8..16] (safe for vd == vn)
                    ops.push(WireOp::VecOp {
                        kind: VecOpKind::Umov,
                        dst: t0,
                        lhs: vd,
                        rhs: ZERO_REG,
                        elem: Width::W64,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                    ops.push(WireOp::VecOp {
                        kind: VecOpKind::Uzp1,
                        dst: vd,
                        lhs: vn,
                        rhs: vn,
                        elem,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                    ops.push(WireOp::VecOp {
                        kind: VecOpKind::Ins,
                        dst: vd,
                        lhs: t0,
                        rhs: ZERO_REG,
                        elem: Width::W64,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                } else {
                    // XTN: place narrowed vn into vd[0..8], zero vd[8..16] (safe for vd == vn)
                    ops.push(WireOp::VecOp {
                        kind: VecOpKind::Uzp1,
                        dst: vd,
                        lhs: vn,
                        rhs: vn,
                        elem,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                    ops.push(WireOp::VecOp {
                        kind: VecOpKind::Umov,
                        dst: t0,
                        lhs: vd,
                        rhs: ZERO_REG,
                        elem: Width::W64,
                        is_128: true,
                        imm: 0,
                        index: 0,
                    });
                    ops.push(WireOp::FmovGprToFp {
                        dst: vd,
                        src: t0,
                        width: Width::W64,
                    });
                }
            }
            // FCVTZS (size: 2=f32->i32, 3=f64->i64)
            (false, 0b11011) if (size & 2) != 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fcvtzs,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // FCVTZU (size: 2=f32->u32, 3=f64->u64)
            (true, 0b11011) if (size & 2) != 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Fcvtzu,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // SCVTF (size: 0=i32->f32, 1=i64->f64)
            (false, 0b11101) if (size & 2) == 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Scvtf,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            // UCVTF (size: 0=u32->f32, 1=u64->f64)
            (true, 0b11101) if (size & 2) == 0 => ops.push(WireOp::VecOp {
                kind: VecOpKind::Ucvtf,
                dst: vd,
                lhs: vn,
                rhs: ZERO_REG,
                elem: if (size & 1) != 0 { Width::W64 } else { Width::W32 },
                is_128: q,
                imm: 0,
                index: 0,
            }),
            _ => return Some(BlockTerm::Trap(insn)),
        }
        return None;
    }

    // 5b. AdvSIMD vector x indexed element: MUL, MLA, MLS, FMUL, FMLA, FMLS
    if (insn & 0x9F00_0400) == 0x0F00_0000 {
        let l = (insn >> 21) & 1;
        let m = (insn >> 20) & 1;
        let h = (insn >> 11) & 1;
        let opcode = (insn >> 12) & 0xF;
        let rm_lo = (insn >> 16) & 0xF;
        let (rm_idx, ew, lane_idx): (u32, Width, u8) = match size {
            0b01 => (rm_lo, Width::W16, ((h << 2) | (l << 1) | m) as u8),
            0b10 => ((m << 4) | rm_lo, Width::W32, ((h << 1) | l) as u8),
            0b11 => ((m << 4) | rm_lo, Width::W64, h as u8),
            _ => return Some(BlockTerm::Trap(insn)),
        };
        let kind = match (u, opcode) {
            (false, 0b0000) => Some(VecOpKind::MlaElem),
            (false, 0b0100) => Some(VecOpKind::MlsElem),
            (false, 0b1000) => Some(VecOpKind::MulElem),
            (false, 0b0001) if size >= 0b10 => Some(VecOpKind::FmlaElem),
            (false, 0b0101) if size >= 0b10 => Some(VecOpKind::FmlsElem),
            (false, 0b1001) if size >= 0b10 => Some(VecOpKind::FmulElem),
            _ => None,
        };
        if let Some(kind) = kind {
            ops.push(WireOp::VecOp {
                kind,
                dst: vd,
                lhs: vn,
                rhs: fp_reg(rm_idx as u8),
                elem: ew,
                is_128: q,
                imm: 0,
                index: lane_idx,
            });
            return None;
        }
        return Some(BlockTerm::Trap(insn));
    }

    // 5c. AdvSIMD scalar x indexed element: FMUL, FMLA, FMLS (S/D)
    // Encoding: 0 | 1 | U | 11111 | size(2) | L | M | Rm(4) | opcode(4) | H | 0 | Rn(5) | Rd(5)
    // ARM DDI 0487 (C4.1.64 Advanced SIMD scalar x indexed element).
    // Note: Scalar result zeroes bits above the scalar width (32..127 for S, 64..127 for D).
    if (insn & 0xDF00_0400) == 0x5F00_0000 {
        let l = (insn >> 21) & 1;
        let m = (insn >> 20) & 1;
        let h = (insn >> 11) & 1;
        let opcode = (insn >> 12) & 0xF;
        let rm_lo = (insn >> 16) & 0xF;
        let (rm_idx, ew, lane_idx): (u32, Width, u8) = match size {
            0b10 => ((m << 4) | rm_lo, Width::W32, ((h << 1) | l) as u8),
            0b11 if l == 0 => ((m << 4) | rm_lo, Width::W64, h as u8),
            _ => return Some(BlockTerm::Trap(insn)),
        };
        let kind = match (u, opcode) {
            (false, 0b0001) => Some(VecOpKind::FmlaElem),
            (false, 0b0101) => Some(VecOpKind::FmlsElem),
            (false, 0b1001) => Some(VecOpKind::FmulElem),
            _ => None,
        };
        if let Some(kind) = kind {
            ops.push(WireOp::VecOp {
                kind,
                dst: vd,
                lhs: vn,
                rhs: fp_reg(rm_idx as u8),
                elem: ew,
                is_128: false,
                imm: 0,
                index: lane_idx,
            });
            // VecOp(is_128=false) writes 64 bits (two W32 lanes); zero bits 32..127 for scalar S.
            if ew == Width::W32 {
                let t0 = tmp_reg(0);
                ops.push(WireOp::FmovFpToGpr {
                    dst: t0,
                    src: vd,
                    width: Width::W32,
                });
                ops.push(WireOp::FmovGprToFp {
                    dst: vd,
                    src: t0,
                    width: Width::W32,
                });
            }
            return None;
        }
        return Some(BlockTerm::Trap(insn));
    }

    // 6. AdvSIMD shift by immediate: SHL / USHR / SSHR
    if (insn & 0x9F80_0400) == 0x0F00_0400 {
        let immh = (insn >> 19) & 0xF;
        let immb = (insn >> 16) & 0x7;
        let opcode = (insn >> 11) & 0x1F;
        if immh != 0 {
            let (ew, esize): (Width, u32) = if (immh & 0b1000) != 0 {
                (Width::W64, 64)
            } else if (immh & 0b0100) != 0 {
                (Width::W32, 32)
            } else if (immh & 0b0010) != 0 {
                (Width::W16, 16)
            } else {
                (Width::W8, 8)
            };
            let immhb = (immh << 3) | immb;
            let kind_amt = match (u, opcode) {
                (false, 0b01010) => Some((VecOpKind::Shl, (immhb - esize) as u64)),
                (true, 0b00000) => Some((VecOpKind::ShrU, ((esize * 2) - immhb) as u64)),
                (false, 0b00000) => Some((VecOpKind::ShrS, ((esize * 2) - immhb) as u64)),
                _ => None,
            };
            if let Some((kind, amt)) = kind_amt {
                ops.push(WireOp::VecOp {
                    kind,
                    dst: vd,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: q,
                    imm: amt,
                    index: 0,
                });
                return None;
            }
        }
    }

    // 6b. AdvSIMD vector/scalar shift by signed register: USHL / SSHL (must precede 3-same)
    let is_vec_shl = (insn & 0x9F20_FC00) == 0x0E20_4400;
    let is_sca_shl = (insn & 0xDFE0_FC00) == 0x5EE0_4400;
    if is_vec_shl || is_sca_shl {
        if is_vec_shl && !q && size == 3 {
            return Some(BlockTerm::Trap(insn));
        }
        let ew = if is_sca_shl { Width::W64 } else { elem };
        let is_vec_128 = is_vec_shl && q;
        let lanes: usize = if is_sca_shl {
            1
        } else {
            (if q { 16 } else { 8 }) / ew.bytes()
        };
        let bits = (ew.bytes() * 8) as u64;
        let lanes_per_64 = (8 / ew.bytes()) as u8;

        // Branchless integer lowering: preserves NZCV and handles vd==vn / vd==vm aliasing.
        let t_lo = tmp_reg(0);
        let t_hi = tmp_reg(1);
        let t_val = tmp_reg(2);
        let t_sh = tmp_reg(3);
        let t_is_neg = tmp_reg(4);
        let t_is_pos = tmp_reg(5);
        let t_tmp = tmp_reg(6);
        let t_l = tmp_reg(7);
        let t_rsh = tmp_reg(8);
        let t_r = tmp_reg(9);
        let t_sign = tmp_reg(10);
        let t_r_oob = tmp_reg(11);
        let t_63 = tmp_reg(12);
        let t_56 = tmp_reg(13);
        let t_all1 = tmp_reg(14);

        ops.push(WireOp::MovImm { dst: t_lo, imm: 0 });
        if is_vec_128 {
            ops.push(WireOp::MovImm { dst: t_hi, imm: 0 });
        }
        ops.push(WireOp::MovImm { dst: t_63, imm: 63 });
        ops.push(WireOp::MovImm { dst: t_56, imm: 56 });
        ops.push(WireOp::MovImm {
            dst: t_all1,
            imm: !0u64,
        });

        for lane in 0..(lanes as u8) {
            let val_kind = if u || ew == Width::W64 {
                VecOpKind::Umov
            } else {
                VecOpKind::Smov
            };
            ops.push(WireOp::VecOp {
                kind: val_kind,
                dst: t_val,
                lhs: vn,
                rhs: ZERO_REG,
                elem: ew,
                is_128: true,
                imm: 0,
                index: lane,
            });
            ops.push(WireOp::VecOp {
                kind: VecOpKind::Umov,
                dst: t_sh,
                lhs: vm,
                rhs: ZERO_REG,
                elem: ew,
                is_128: true,
                imm: 0,
                index: lane,
            });
            // Sign-extend low 8 bits of shift amount (ARM spec: bits<7:0> signed).
            ops.push(WireOp::Lsl {
                dst: t_sh,
                lhs: t_sh,
                rhs: t_56,
                is_64: true,
            });
            ops.push(WireOp::Asr {
                dst: t_sh,
                lhs: t_sh,
                rhs: t_56,
                is_64: true,
            });
            ops.push(WireOp::Asr {
                dst: t_is_neg,
                lhs: t_sh,
                rhs: t_63,
                is_64: true,
            });
            ops.push(WireOp::Xor {
                dst: t_is_pos,
                lhs: t_is_neg,
                rhs: t_all1,
                is_64: true,
            });

            // Left shift path (sh >= 0): valid iff sh < bits.
            ops.push(WireOp::SubImm {
                dst: t_tmp,
                lhs: t_sh,
                imm: bits,
                is_64: true,
            });
            ops.push(WireOp::Asr {
                dst: t_tmp,
                lhs: t_tmp,
                rhs: t_63,
                is_64: true,
            });
            ops.push(WireOp::Lsl {
                dst: t_l,
                lhs: t_val,
                rhs: t_sh,
                is_64: true,
            });
            ops.push(WireOp::And {
                dst: t_l,
                lhs: t_l,
                rhs: t_tmp,
                is_64: true,
            });

            // Right shift path (sh < 0): rsh = -sh, valid iff rsh < bits.
            ops.push(WireOp::Sub {
                dst: t_rsh,
                lhs: ZERO_REG,
                rhs: t_sh,
                is_64: true,
            });
            ops.push(WireOp::SubImm {
                dst: t_tmp,
                lhs: t_rsh,
                imm: bits,
                is_64: true,
            });
            ops.push(WireOp::Asr {
                dst: t_tmp,
                lhs: t_tmp,
                rhs: t_63,
                is_64: true,
            });
            if u {
                ops.push(WireOp::Lsr {
                    dst: t_r,
                    lhs: t_val,
                    rhs: t_rsh,
                    is_64: true,
                });
                ops.push(WireOp::And {
                    dst: t_r,
                    lhs: t_r,
                    rhs: t_tmp,
                    is_64: true,
                });
            } else {
                ops.push(WireOp::Asr {
                    dst: t_sign,
                    lhs: t_val,
                    rhs: t_63,
                    is_64: true,
                });
                ops.push(WireOp::Asr {
                    dst: t_r,
                    lhs: t_val,
                    rhs: t_rsh,
                    is_64: true,
                });
                ops.push(WireOp::And {
                    dst: t_r,
                    lhs: t_r,
                    rhs: t_tmp,
                    is_64: true,
                });
                ops.push(WireOp::Xor {
                    dst: t_r_oob,
                    lhs: t_tmp,
                    rhs: t_all1,
                    is_64: true,
                });
                ops.push(WireOp::And {
                    dst: t_sign,
                    lhs: t_sign,
                    rhs: t_r_oob,
                    is_64: true,
                });
                ops.push(WireOp::Or {
                    dst: t_r,
                    lhs: t_r,
                    rhs: t_sign,
                    is_64: true,
                });
            }

            ops.push(WireOp::And {
                dst: t_l,
                lhs: t_l,
                rhs: t_is_pos,
                is_64: true,
            });
            ops.push(WireOp::And {
                dst: t_r,
                lhs: t_r,
                rhs: t_is_neg,
                is_64: true,
            });
            ops.push(WireOp::Or {
                dst: t_l,
                lhs: t_l,
                rhs: t_r,
                is_64: true,
            });
            if bits < 64 {
                ops.push(WireOp::MovImm {
                    dst: t_tmp,
                    imm: (1u64 << bits) - 1,
                });
                ops.push(WireOp::And {
                    dst: t_l,
                    lhs: t_l,
                    rhs: t_tmp,
                    is_64: true,
                });
            }
            let bit_pos = ((lane % lanes_per_64) as u64) * bits;
            if bit_pos > 0 {
                ops.push(WireOp::MovImm {
                    dst: t_tmp,
                    imm: bit_pos,
                });
                ops.push(WireOp::Lsl {
                    dst: t_l,
                    lhs: t_l,
                    rhs: t_tmp,
                    is_64: true,
                });
            }
            let acc = if lane < lanes_per_64 { t_lo } else { t_hi };
            ops.push(WireOp::Or {
                dst: acc,
                lhs: acc,
                rhs: t_l,
                is_64: true,
            });
        }

        ops.push(WireOp::FmovGprToFp {
            dst: vd,
            src: t_lo,
            width: Width::W64,
        });
        if is_vec_128 {
            ops.push(WireOp::VecOp {
                kind: VecOpKind::Ins,
                dst: vd,
                lhs: t_hi,
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 1,
            });
        }
        return None;
    }

    // 7. AdvSIMD 3-same: ADD, SUB, MUL, AND, BIC, ORR, ORN, EOR, BSL, BIT, CMEQ, FADD, FSUB, FMUL, FDIV, FCMEQ, FCMGE, FCMGT
    if (insn & 0x9F20_0400) == 0x0E20_0400 {
        let opcode = (insn >> 11) & 0x1F;
        // Floating-point vector compare: FCMEQ (u=0,sz1=0), FCMGE (u=1,sz1=0), FCMGT (u=1,sz1=1)
        if opcode == 0b11100 && (u || (size & 2) == 0) {
            let is_f64 = (size & 1) != 0;
            if is_f64 && !q {
                return Some(BlockTerm::Trap(insn));
            }
            let cmp_eq = !u;
            let cmp_gt = u && (size & 2) != 0;
            let ew = if is_f64 { Width::W64 } else { Width::W32 };
            let lanes = if q {
                if is_f64 { 2 } else { 4 }
            } else {
                2
            };
            let abs_mask: u64 = if is_f64 {
                0x7FFF_FFFF_FFFF_FFFF
            } else {
                0x7FFF_FFFF
            };
            let inf_bits: u64 = if is_f64 {
                0x7FF0_0000_0000_0000
            } else {
                0x7F80_0000
            };
            let t_lo = tmp_reg(0);
            let t_hi = tmp_reg(1);
            let t_ua = tmp_reg(2);
            let t_ub = tmp_reg(3);
            let t_ma = tmp_reg(4);
            let t_mb = tmp_reg(5);
            let t_sa = tmp_reg(6);
            let t_sb = tmp_reg(7);
            let t_oa = tmp_reg(8);
            let t_ob = tmp_reg(9);
            let t_nan = tmp_reg(10);
            let t_tmp = tmp_reg(11);
            let t_abs = tmp_reg(12);
            let t_inf = tmp_reg(13);
            let t_all1 = tmp_reg(14);
            let t_63 = tmp_reg(15);

            ops.push(WireOp::MovImm { dst: t_lo, imm: 0 });
            if q {
                ops.push(WireOp::MovImm { dst: t_hi, imm: 0 });
            }
            ops.push(WireOp::MovImm {
                dst: t_abs,
                imm: abs_mask,
            });
            ops.push(WireOp::MovImm {
                dst: t_inf,
                imm: inf_bits,
            });
            ops.push(WireOp::MovImm {
                dst: t_all1,
                imm: !0u64,
            });
            ops.push(WireOp::MovImm { dst: t_63, imm: 63 });

            for lane in 0..lanes {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t_ua,
                    lhs: vn,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: 0,
                    index: lane,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Umov,
                    dst: t_ub,
                    lhs: vm,
                    rhs: ZERO_REG,
                    elem: ew,
                    is_128: true,
                    imm: 0,
                    index: lane,
                });
                // Magnitude (strip sign bit)
                ops.push(WireOp::And {
                    dst: t_ma,
                    lhs: t_ua,
                    rhs: t_abs,
                    is_64: true,
                });
                ops.push(WireOp::And {
                    dst: t_mb,
                    lhs: t_ub,
                    rhs: t_abs,
                    is_64: true,
                });
                // NaN check: (inf_bits - mag) < 0 iff NaN (overflow-free for f32 and f64)
                ops.push(WireOp::Sub {
                    dst: t_nan,
                    lhs: t_inf,
                    rhs: t_ma,
                    is_64: true,
                });
                ops.push(WireOp::Sub {
                    dst: t_tmp,
                    lhs: t_inf,
                    rhs: t_mb,
                    is_64: true,
                });
                ops.push(WireOp::Or {
                    dst: t_nan,
                    lhs: t_nan,
                    rhs: t_tmp,
                    is_64: true,
                });
                ops.push(WireOp::Asr {
                    dst: t_nan,
                    lhs: t_nan,
                    rhs: t_63,
                    is_64: true,
                });
                // not_nan = !nan (-1 if ordered, 0 if unordered)
                ops.push(WireOp::Xor {
                    dst: t_nan,
                    lhs: t_nan,
                    rhs: t_all1,
                    is_64: true,
                });
                // Order-preserving sign-magnitude -> signed two's complement (-0.0 and +0.0 -> 0)
                if is_f64 {
                    ops.push(WireOp::Asr {
                        dst: t_sa,
                        lhs: t_ua,
                        rhs: t_63,
                        is_64: true,
                    });
                    ops.push(WireOp::Asr {
                        dst: t_sb,
                        lhs: t_ub,
                        rhs: t_63,
                        is_64: true,
                    });
                } else {
                    ops.push(WireOp::MovImm { dst: t_sa, imm: 32 });
                    ops.push(WireOp::Lsl {
                        dst: t_oa,
                        lhs: t_ua,
                        rhs: t_sa,
                        is_64: true,
                    });
                    ops.push(WireOp::Lsl {
                        dst: t_ob,
                        lhs: t_ub,
                        rhs: t_sa,
                        is_64: true,
                    });
                    ops.push(WireOp::Asr {
                        dst: t_sa,
                        lhs: t_oa,
                        rhs: t_63,
                        is_64: true,
                    });
                    ops.push(WireOp::Asr {
                        dst: t_sb,
                        lhs: t_ob,
                        rhs: t_63,
                        is_64: true,
                    });
                }
                ops.push(WireOp::Xor {
                    dst: t_oa,
                    lhs: t_ma,
                    rhs: t_sa,
                    is_64: true,
                });
                ops.push(WireOp::Sub {
                    dst: t_oa,
                    lhs: t_oa,
                    rhs: t_sa,
                    is_64: true,
                });
                ops.push(WireOp::Xor {
                    dst: t_ob,
                    lhs: t_mb,
                    rhs: t_sb,
                    is_64: true,
                });
                ops.push(WireOp::Sub {
                    dst: t_ob,
                    lhs: t_ob,
                    rhs: t_sb,
                    is_64: true,
                });
                // Result mask in t_tmp (all-1s or 0)
                if cmp_eq {
                    // is_eq = !((diff | -diff) >> 63)
                    ops.push(WireOp::Xor {
                        dst: t_ma,
                        lhs: t_oa,
                        rhs: t_ob,
                        is_64: true,
                    });
                    ops.push(WireOp::Sub {
                        dst: t_mb,
                        lhs: ZERO_REG,
                        rhs: t_ma,
                        is_64: true,
                    });
                    ops.push(WireOp::Or {
                        dst: t_ma,
                        lhs: t_ma,
                        rhs: t_mb,
                        is_64: true,
                    });
                    ops.push(WireOp::Asr {
                        dst: t_ma,
                        lhs: t_ma,
                        rhs: t_63,
                        is_64: true,
                    });
                    ops.push(WireOp::Xor {
                        dst: t_tmp,
                        lhs: t_ma,
                        rhs: t_all1,
                        is_64: true,
                    });
                } else {
                    // is_gt = ((!oa & ob) | (!(oa ^ ob) & (ob - oa))) >> 63
                    ops.push(WireOp::Xor {
                        dst: t_ma,
                        lhs: t_oa,
                        rhs: t_all1,
                        is_64: true,
                    });
                    ops.push(WireOp::And {
                        dst: t_ma,
                        lhs: t_ma,
                        rhs: t_ob,
                        is_64: true,
                    });
                    ops.push(WireOp::Xor {
                        dst: t_mb,
                        lhs: t_oa,
                        rhs: t_ob,
                        is_64: true,
                    });
                    ops.push(WireOp::Xor {
                        dst: t_mb,
                        lhs: t_mb,
                        rhs: t_all1,
                        is_64: true,
                    });
                    ops.push(WireOp::Sub {
                        dst: t_tmp,
                        lhs: t_ob,
                        rhs: t_oa,
                        is_64: true,
                    });
                    ops.push(WireOp::And {
                        dst: t_mb,
                        lhs: t_mb,
                        rhs: t_tmp,
                        is_64: true,
                    });
                    ops.push(WireOp::Or {
                        dst: t_tmp,
                        lhs: t_ma,
                        rhs: t_mb,
                        is_64: true,
                    });
                    ops.push(WireOp::Asr {
                        dst: t_tmp,
                        lhs: t_tmp,
                        rhs: t_63,
                        is_64: true,
                    });
                    if !cmp_gt {
                        // FCMGE = is_gt | is_eq
                        ops.push(WireOp::Xor {
                            dst: t_ma,
                            lhs: t_oa,
                            rhs: t_ob,
                            is_64: true,
                        });
                        ops.push(WireOp::Sub {
                            dst: t_mb,
                            lhs: ZERO_REG,
                            rhs: t_ma,
                            is_64: true,
                        });
                        ops.push(WireOp::Or {
                            dst: t_ma,
                            lhs: t_ma,
                            rhs: t_mb,
                            is_64: true,
                        });
                        ops.push(WireOp::Asr {
                            dst: t_ma,
                            lhs: t_ma,
                            rhs: t_63,
                            is_64: true,
                        });
                        ops.push(WireOp::Xor {
                            dst: t_ma,
                            lhs: t_ma,
                            rhs: t_all1,
                            is_64: true,
                        });
                        ops.push(WireOp::Or {
                            dst: t_tmp,
                            lhs: t_tmp,
                            rhs: t_ma,
                            is_64: true,
                        });
                    }
                }
                // Apply NaN mask (NaN always yields 0 for FCMEQ/FCMGE/FCMGT).
                ops.push(WireOp::And {
                    dst: t_tmp,
                    lhs: t_tmp,
                    rhs: t_nan,
                    is_64: true,
                });
                // Pack into t_lo / t_hi.
                if is_f64 {
                    let dst_word = if lane == 0 { t_lo } else { t_hi };
                    ops.push(WireOp::Or {
                        dst: dst_word,
                        lhs: dst_word,
                        rhs: t_tmp,
                        is_64: true,
                    });
                } else {
                    ops.push(WireOp::MovImm {
                        dst: t_sa,
                        imm: 0xFFFF_FFFF,
                    });
                    ops.push(WireOp::And {
                        dst: t_tmp,
                        lhs: t_tmp,
                        rhs: t_sa,
                        is_64: true,
                    });
                    let dst_word = if lane < 2 { t_lo } else { t_hi };
                    if (lane & 1) == 1 {
                        ops.push(WireOp::MovImm { dst: t_sa, imm: 32 });
                        ops.push(WireOp::Lsl {
                            dst: t_tmp,
                            lhs: t_tmp,
                            rhs: t_sa,
                            is_64: true,
                        });
                    }
                    ops.push(WireOp::Or {
                        dst: dst_word,
                        lhs: dst_word,
                        rhs: t_tmp,
                        is_64: true,
                    });
                }
            }
            if q {
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: t_lo,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 0,
                });
                ops.push(WireOp::VecOp {
                    kind: VecOpKind::Ins,
                    dst: vd,
                    lhs: t_hi,
                    rhs: ZERO_REG,
                    elem: Width::W64,
                    is_128: true,
                    imm: 0,
                    index: 1,
                });
            } else {
                ops.push(WireOp::FmovGprToFp {
                    dst: vd,
                    src: t_lo,
                    width: Width::W64,
                });
            }
            return None;
        }
        let kind_elem: Option<(VecOpKind, Width)> = match (u, opcode) {
            // Bitwise (size selects op!)
            (false, 0b00011) => match size {
                0 => Some((VecOpKind::And, Width::W64)),
                1 => Some((VecOpKind::Bic, Width::W64)),
                2 => Some((VecOpKind::Or, Width::W64)),
                _ => None, // ORN
            },
            (true, 0b00011) => match size {
                0 => Some((VecOpKind::Xor, Width::W64)),
                1 => Some((VecOpKind::Bsl, Width::W64)),
                2 => Some((VecOpKind::Bit, Width::W64)),
                _ => None, // BIF
            },
            // Integer ADD / SUB / MUL / CMEQ
            (false, 0b10000) => Some((VecOpKind::Add, elem)),
            (true, 0b10000) => Some((VecOpKind::Sub, elem)),
            (false, 0b10011) => Some((VecOpKind::Mul, elem)),
            (true, 0b10001) => Some((VecOpKind::Cmeq, elem)),
            // Floating-point FADD / FSUB / FMUL / FDIV (size[0]==0 -> f32, size[0]==1 -> f64)
            (false, 0b11010) => {
                let fw = if (size & 1) != 0 {
                    Width::W64
                } else {
                    Width::W32
                };
                if (size & 2) == 0 {
                    Some((VecOpKind::Fadd, fw))
                } else {
                    Some((VecOpKind::Fsub, fw))
                }
            }
            (true, 0b11011) if (size & 2) == 0 => {
                let fw = if (size & 1) != 0 {
                    Width::W64
                } else {
                    Width::W32
                };
                Some((VecOpKind::Fmul, fw))
            }
            (true, 0b11111) if (size & 2) == 0 => {
                let fw = if (size & 1) != 0 {
                    Width::W64
                } else {
                    Width::W32
                };
                Some((VecOpKind::Fdiv, fw))
            }
            _ => None,
        };
        if let Some((kind, ew)) = kind_elem {
            ops.push(WireOp::VecOp {
                kind,
                dst: vd,
                lhs: vn,
                rhs: vm,
                elem: ew,
                is_128: q,
                imm: 0,
                index: 0,
            });
            return None;
        }
    }

    Some(BlockTerm::Trap(insn))
}

#[inline]
fn is_tmp_reg(reg: RegId) -> bool {
    reg >= TMP_BASE && reg < TMP_BASE + 16
}

/// Peephole fusion for `ADRP rd, page` followed by `ADD rd2, rd, #imm` or `LDR* rt, [rd, #imm]`.
fn try_fuse_adrp(
    insn: u32,
    ops: &mut Vec<WireOp>,
    op_start: usize,
    prev_adrp: Option<(RegId, u64, usize)>,
) -> Option<(RegId, u64, usize)> {
    if let Some((ard, page, adrp_idx)) = prev_adrp {
        let emitted = &ops[op_start..];
        match *emitted {
            [WireOp::AddImm {
                dst,
                lhs,
                imm,
                is_64: true,
            }] if lhs == ard => {
                let combined = page.wrapping_add(imm);
                if dst == ard && adrp_idx + 1 == op_start {
                    ops[adrp_idx] = WireOp::MovImm { dst, imm: combined };
                    ops.truncate(op_start);
                    return Some((dst, combined, adrp_idx));
                } else {
                    ops[op_start] = WireOp::MovImm { dst, imm: combined };
                    return None;
                }
            }
            [WireOp::Load {
                dst,
                addr,
                offset,
                width,
            }] if addr == ard => {
                let abs_addr = page.wrapping_add(offset as u64);
                let fused = WireOp::LoadAbs {
                    dst,
                    addr: abs_addr,
                    width,
                    signed: false,
                    is_64: true,
                };
                if dst == ard && dst < 31 && adrp_idx + 1 == op_start {
                    ops[adrp_idx] = fused;
                    ops.truncate(op_start);
                } else {
                    ops[op_start] = fused;
                }
                return None;
            }
            [WireOp::LoadSigned {
                dst,
                addr,
                offset,
                width,
                is_64,
            }] if addr == ard => {
                let abs_addr = page.wrapping_add(offset as u64);
                let fused = WireOp::LoadAbs {
                    dst,
                    addr: abs_addr,
                    width,
                    signed: true,
                    is_64,
                };
                if dst == ard && dst < 31 && adrp_idx + 1 == op_start {
                    ops[adrp_idx] = fused;
                    ops.truncate(op_start);
                } else {
                    ops[op_start] = fused;
                }
                return None;
            }
            _ => {}
        }
    }

    if (insn & 0x9F00_0000) == 0x9000_0000 {
        if let [WireOp::MovImm { dst, imm }] = ops[op_start..] {
            if dst < 31 {
                return Some((dst, imm, op_start));
            }
        }
    }
    None
}

/// Peephole fusion of a trailing flag-setting op or GPR load into a branch terminator.
/// All fused terminators preserve exact architectural `nzcv`, register writes, and `guest_insns`.
fn fuse_terminator(ops: &mut Vec<WireOp>, prev_op_start: usize, term: BlockTerm) -> BlockTerm {
    match term {
        BlockTerm::BranchCond {
            cond,
            target,
            fallthrough,
        } => {
            if let Some(&WireOp::Subs {
                dst: ZERO_REG,
                lhs,
                rhs,
                is_64,
            }) = ops.last()
            {
                if ops.len() >= 2 && ops.len() - 2 == prev_op_start {
                    if let WireOp::MovImm { dst: t_imm, imm } = ops[ops.len() - 2] {
                        if t_imm == rhs && is_tmp_reg(t_imm) && lhs != t_imm {
                            ops.truncate(ops.len() - 2);
                            return BlockTerm::CmpBranch {
                                lhs,
                                rhs: ZERO_REG,
                                imm,
                                is_imm: true,
                                is_64,
                                cond,
                                target,
                                fallthrough,
                            };
                        }
                    }
                }
                ops.pop();
                return BlockTerm::CmpBranch {
                    lhs,
                    rhs,
                    imm: 0,
                    is_imm: false,
                    is_64,
                    cond,
                    target,
                    fallthrough,
                };
            }

            if matches!(cond, Cond::Eq | Cond::Ne) {
                if let Some(&WireOp::Ands {
                    dst: ZERO_REG,
                    lhs,
                    rhs,
                    is_64,
                }) = ops.last()
                {
                    let nonzero = cond == Cond::Ne;
                    if ops.len() >= 2 && ops.len() - 2 == prev_op_start {
                        if let WireOp::MovImm { dst: t_imm, imm } = ops[ops.len() - 2] {
                            if t_imm == rhs && is_tmp_reg(t_imm) && lhs != t_imm {
                                ops.truncate(ops.len() - 2);
                                return BlockTerm::TstBranch {
                                    lhs,
                                    rhs: ZERO_REG,
                                    imm,
                                    is_imm: true,
                                    is_64,
                                    nonzero,
                                    target,
                                    fallthrough,
                                };
                            }
                        }
                    }
                    ops.pop();
                    return BlockTerm::TstBranch {
                        lhs,
                        rhs,
                        imm: 0,
                        is_imm: false,
                        is_64,
                        nonzero,
                        target,
                        fallthrough,
                    };
                }
            }
            term
        }
        BlockTerm::BranchZero {
            reg,
            is_64,
            nonzero,
            target,
            fallthrough,
        } => {
            if let Some(&WireOp::Load {
                dst,
                addr,
                offset,
                width,
            }) = ops.last()
            {
                if dst == reg && dst < 31 {
                    ops.pop();
                    return BlockTerm::LoadBranchZero {
                        reg,
                        addr,
                        offset,
                        width,
                        is_64,
                        nonzero,
                        target,
                        fallthrough,
                    };
                }
            }
            term
        }
        _ => term,
    }
}

impl BlockLifter for Arm64Lifter {
    fn lift_block(&mut self, mem: &GuestMemory, start_pc: u64) -> Result<IrBlock, String> {
        let mut ops = Vec::with_capacity(16);
        let mut pc = start_pc;
        let mut guest_insns = 0u32;
        let mut prev_adrp: Option<(RegId, u64, usize)> = None;
        let mut prev_op_start = 0usize;

        loop {
            let insn = mem.read_insn_u32(pc)?;
            guest_insns += 1;
            let op_start = ops.len();
            if let Some(mut term) = lift_one(insn, pc, &mut ops) {
                if ops.len() == op_start {
                    term = fuse_terminator(&mut ops, prev_op_start, term);
                }
                return Ok(IrBlock {
                    start_pc,
                    end_pc: pc.wrapping_add(4),
                    guest_insns,
                    ops,
                    term,
                    fault_sites: None,
                });
            }
            prev_adrp = try_fuse_adrp(insn, &mut ops, op_start, prev_adrp);
            prev_op_start = op_start;
            pc = pc.wrapping_add(4);
            if guest_insns >= MAX_BLOCK_INSNS {
                return Ok(IrBlock {
                    start_pc,
                    end_pc: pc,
                    guest_insns,
                    ops,
                    term: BlockTerm::Fallthrough(pc),
                    fault_sites: None,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::memory::Perm;

    fn lift_insns(insns: &[u32], base: u64) -> IrBlock {
        let mem = GuestMemory::new();
        mem.map_region(base, 0x1000, Perm::RX).unwrap();
        let mut bytes = Vec::with_capacity(insns.len() * 4);
        for &w in insns {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        mem.write_bytes_force(base, &bytes).unwrap();
        let mut lifter = Arm64Lifter::new();
        lifter.lift_block(&mem, base).unwrap()
    }

    #[test]
    fn decode_bitmasks_common_patterns() {
        assert_eq!(decode_bit_masks(true, 1, 0, 0), Some(1));
        assert_eq!(decode_bit_masks(true, 1, 31, 0), Some(0xFFFF_FFFF));
        assert_eq!(decode_bit_masks(false, 0, 7, 0), Some(0xFF));
        // N=0, imms=0b00_0111 => esize=32, ones=8 => 0x0000_00FF_0000_00FF
        assert_eq!(decode_bit_masks(true, 0, 0b00_0111, 0), Some(0x0000_00FF_0000_00FF));
        // N=0, imms=0b10_0000 => esize=16, ones=1 => 0x0001_0001_0001_0001
        assert_eq!(decode_bit_masks(true, 0, 0b10_0000, 0), Some(0x0001_0001_0001_0001));
    }

    #[test]
    fn expand_fp_imm8_exact_values() {
        // 0.5: imm8 = 0x60, 1.0: imm8 = 0x70, 2.0: imm8 = 0x00, -1.5: imm8 = 0xF8
        assert_eq!(f64::from_bits(expand_fp_imm8(0x60, true)), 0.5);
        assert_eq!(f32::from_bits(expand_fp_imm8(0x60, false) as u32), 0.5);
        assert_eq!(f64::from_bits(expand_fp_imm8(0x70, true)), 1.0);
        assert_eq!(f32::from_bits(expand_fp_imm8(0x70, false) as u32), 1.0);
        assert_eq!(f64::from_bits(expand_fp_imm8(0x00, true)), 2.0);
        assert_eq!(f32::from_bits(expand_fp_imm8(0x00, false) as u32), 2.0);
        assert_eq!(f64::from_bits(expand_fp_imm8(0xF8, true)), -1.5);
        assert_eq!(f32::from_bits(expand_fp_imm8(0xF8, false) as u32), -1.5);

        // fmov d1, #0.5 = 0x1E6C_1001, fmov s1, #0.5 = 0x1E2C_1001
        let blk = lift_insns(&[0x1E6C_1001, 0x1E2C_1001, 0xD65F_03C0], 0x4000_0000);
        assert_eq!(
            blk.ops[0],
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0.5f64.to_bits(),
            }
        );
        assert_eq!(
            blk.ops[2],
            WireOp::MovImm {
                dst: tmp_reg(0),
                imm: 0.5f32.to_bits() as u64,
            }
        );
    }

    #[test]
    fn lift_basic_function_prologue_and_ret() {
        // STP x29, x30, [sp, #-16]!  = 0xA9BF7BFD
        // MOV x29, sp                = 0x910003FD
        // ADD x0, x0, #42            = 0x9100A800
        // LDP x29, x30, [sp], #16    = 0xA8C17BFD
        // RET                        = 0xD65F03C0
        let blk = lift_insns(
            &[0xA9BF_7BFD, 0x9100_03FD, 0x9100_A800, 0xA8C1_7BFD, 0xD65F_03C0],
            0x4000_0000,
        );
        assert_eq!(blk.guest_insns, 5);
        assert_eq!(blk.term, BlockTerm::Return(30));
    }

    #[test]
    fn lift_zr_vs_sp_and_unknown_traps_without_panic() {
        // SUBS xzr, x0, #1 = 0xF100041F (Rd=31 MUST be ZERO_REG, Rn=0)
        // RET              = 0xD65F03C0
        let blk = lift_insns(&[0xF100_041F, 0xD65F_03C0], 0x4000_0000);
        assert!(matches!(
            blk.ops[1],
            WireOp::Subs {
                dst: ZERO_REG,
                lhs: 0,
                is_64: true,
                ..
            }
        ));
        // Unknown instruction traps cleanly
        let unk = lift_insns(&[0x0000_0000], 0x4000_0000);
        assert_eq!(unk.term, BlockTerm::Trap(0x0000_0000));
    }

    #[test]
    fn lift_fp_neon_and_sysreg_encodings() {
        // MRS x0, TPIDR_EL0          = 0xD53BD040
        // DMB ISH                    = 0xD5033BBF
        // FMADD s0, s1, s2, s3       = 0x1F020C20
        // FADD v0.4s, v1.4s, v2.4s   = 0x4E22D420
        // BIT v0.16b, v1.16b, v2.16b = 0x6EA21C20
        // DUP v3.4s, w4              = 0x4E040C83
        // LD1 {v4.4s}, [x5]          = 0x4C4070A4
        // ST1 {v4.4s}, [x5], #16     = 0x4C9F70A4
        // RET                        = 0xD65F03C0
        let blk = lift_insns(
            &[
                0xD53B_D040,
                0xD503_3BBF,
                0x1F02_0C20,
                0x4E22_D420,
                0x6EA2_1C20,
                0x4E04_0C83,
                0x4C40_70A4,
                0x4C9F_70A4,
                0xD65F_03C0,
            ],
            0x4000_0000,
        );
        assert_eq!(blk.term, BlockTerm::Return(30));
        assert!(matches!(
            blk.ops[0],
            WireOp::ReadSysReg {
                dst: 0,
                reg: SysReg::TpidrEl0
            }
        ));
        assert_eq!(blk.ops[1], WireOp::MemoryBarrier);
        assert!(matches!(blk.ops[2], WireOp::Fmadd { is_64: false, .. }));
        assert!(matches!(
            blk.ops[3],
            WireOp::VecOp {
                kind: VecOpKind::Fadd,
                elem: Width::W32,
                is_128: true,
                ..
            }
        ));
        assert!(matches!(
            blk.ops[4],
            WireOp::VecOp {
                kind: VecOpKind::Bit,
                is_128: true,
                ..
            }
        ));
        assert!(matches!(
            blk.ops[5],
            WireOp::VecOp {
                kind: VecOpKind::Dup,
                elem: Width::W32,
                is_128: true,
                ..
            }
        ));
        assert!(blk.ops.iter().all(|o| !matches!(o, WireOp::Trap(_))));
    }

    #[test]
    fn lift_atomics_and_cond_select() {
        // CAS x1, x2, [x3]   = 0xC8A17C62 (size=3, L=0, Rs=1, o0=0, Rn=3, Rt=2)
        // LDADD x1, x2, [x3] = 0xF8210062
        // CSEL x0, x1, x2, eq= 0x9A820020
        // CLZ x0, x1         = 0xDAC01020
        // REV x0, x1         = 0xDAC00C20
        // RET                = 0xD65F03C0
        let blk = lift_insns(
            &[
                0xC8A1_7C62,
                0xF821_0062,
                0x9A82_0020,
                0xDAC0_1020,
                0xDAC0_0C20,
                0xD65F_03C0,
            ],
            0x4000_0000,
        );
        assert_eq!(blk.term, BlockTerm::Return(30));
        assert!(matches!(blk.ops[0], WireOp::AtomicCas { width: Width::W64, .. }));
        assert!(matches!(
            blk.ops[1],
            WireOp::AtomicRmw {
                kind: AtomicRmwKind::Add,
                width: Width::W64,
                ..
            }
        ));
        assert!(matches!(
            blk.ops[2],
            WireOp::Csel {
                cond: Cond::Eq,
                is_64: true,
                ..
            }
        ));
        assert!(matches!(blk.ops[3], WireOp::Clz { is_64: true, .. }));
        assert!(matches!(
            blk.ops[4],
            WireOp::Rev {
                kind: Width::W64,
                is_64: true,
                ..
            }
        ));
    }

    // ---- Phase 2a Superinstruction Fusion Tests ----

    use crate::ir::interp::{IrCpuState, IrInterpreter, IrOutcome, NZCV_C, NZCV_N, NZCV_V, NZCV_Z};

    const fn adrp_enc(rd: u32, cur_pc: u64, target_page: u64) -> u32 {
        let imm_pages = ((target_page >> 12) as i64) - ((cur_pc >> 12) as i64);
        let immlo = (imm_pages as u32) & 0x3;
        let immhi = ((imm_pages as u32) >> 2) & 0x7_FFFF;
        0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd & 31)
    }

    const fn add_imm64(rd: u32, rn: u32, imm12: u32) -> u32 {
        0x9100_0000 | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5) | (rd & 31)
    }

    const fn ldr_uoff64(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xF940_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    const fn ldr_uoff32(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xB940_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    const fn ldrb_uoff(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0x3940_0000 | ((byte_off & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    const fn ldrsw_uoff(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xB980_0000 | (((byte_off / 4) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    const fn ldr_d_uoff(rt: u32, rn: u32, byte_off: u32) -> u32 {
        0xFD40_0000 | (((byte_off / 8) & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31)
    }

    const fn ldp_off64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn ldp_pre64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA9C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn ldp_post64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA8C0_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn stp_off64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA900_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn stp_pre64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA980_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn stp_post64(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 8) as u32) & 0x7F;
        0xA880_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn ldp_off32(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 4) as u32) & 0x7F;
        0x2940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn ldpsw_off(rt1: u32, rt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 4) as u32) & 0x7F;
        0x6940_0000 | (imm7 << 15) | ((rt2 & 31) << 10) | ((rn & 31) << 5) | (rt1 & 31)
    }

    const fn ldp_q_off(vt1: u32, vt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 16) as u32) & 0x7F;
        0xAD40_0000 | (imm7 << 15) | ((vt2 & 31) << 10) | ((rn & 31) << 5) | (vt1 & 31)
    }

    const fn stp_q_off(vt1: u32, vt2: u32, rn: u32, byte_off: i32) -> u32 {
        let imm7 = ((byte_off / 16) as u32) & 0x7F;
        0xAD00_0000 | (imm7 << 15) | ((vt2 & 31) << 10) | ((rn & 31) << 5) | (vt1 & 31)
    }

    const fn cmp_reg64(rn: u32, rm: u32) -> u32 {
        0xEB00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
    }

    const fn cmp_imm64(rn: u32, imm12: u32) -> u32 {
        0xF100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
    }

    const fn cmp_imm32(rn: u32, imm12: u32) -> u32 {
        0x7100_001F | ((imm12 & 0xFFF) << 10) | ((rn & 31) << 5)
    }

    const fn tst_reg64(rn: u32, rm: u32) -> u32 {
        0xEA00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
    }

    const fn tst_reg32(rn: u32, rm: u32) -> u32 {
        0x6A00_001F | ((rm & 31) << 16) | ((rn & 31) << 5)
    }

    const fn tst_imm64_lowmask(rn: u32, imms: u32) -> u32 {
        // N=1, immr=0, imms = ones-1 => contiguous low mask
        0xF240_001F | ((imms & 0x3F) << 10) | ((rn & 31) << 5)
    }

    const fn b_cond(cond: u32, off_bytes: i32) -> u32 {
        let imm19 = ((off_bytes >> 2) as u32) & 0x7_FFFF;
        0x5400_0000 | (imm19 << 5) | (cond & 0xF)
    }

    const fn cbz(is_64: bool, rt: u32, off_bytes: i32) -> u32 {
        let sf = if is_64 { 0x8000_0000 } else { 0 };
        let imm19 = ((off_bytes >> 2) as u32) & 0x7_FFFF;
        sf | 0x3400_0000 | (imm19 << 5) | (rt & 31)
    }

    const fn cbnz(is_64: bool, rt: u32, off_bytes: i32) -> u32 {
        let sf = if is_64 { 0x8000_0000 } else { 0 };
        let imm19 = ((off_bytes >> 2) as u32) & 0x7_FFFF;
        sf | 0x3500_0000 | (imm19 << 5) | (rt & 31)
    }

    fn run_insns(
        insns: &[u32],
        code_base: u64,
        setup: impl FnOnce(&mut IrCpuState, &GuestMemory),
    ) -> (IrCpuState, GuestMemory, IrOutcome) {
        const SENTINEL: u64 = 0xDEAD_0000;
        let mem = GuestMemory::new();
        mem.map_region(code_base, 0x1000, Perm::RX).unwrap();
        let mut bytes = Vec::with_capacity(insns.len() * 4);
        for &w in insns {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        mem.write_bytes_force(code_base, &bytes).unwrap();

        let mut cpu = IrCpuState::new();
        cpu.pc = code_base;
        cpu.gpr[30] = SENTINEL;
        setup(&mut cpu, &mem);

        let mut lifter = Arm64Lifter::new();
        let mut interp = IrInterpreter::new();
        let out = interp
            .run(&mut lifter, &mut cpu, &mem, SENTINEL, (0, 0), 1000)
            .unwrap();
        (cpu, mem, out)
    }

    #[test]
    fn fusion_adrp_add_same_and_different_rd() {
        let code = 0x4000_0000;
        let page = 0x4001_0000;

        // rd == rd2 -> single MovImm
        let same = lift_insns(&[adrp_enc(0, code, page), add_imm64(0, 0, 0x40), 0xD65F_03C0], code);
        assert_eq!(same.guest_insns, 3);
        assert_eq!(
            same.ops,
            vec![WireOp::MovImm {
                dst: 0,
                imm: page + 0x40,
            }]
        );

        // rd != rd2 -> keeps ADRP MovImm(rd, page) and folds ADD into MovImm(rd2, page + imm)
        let diff = lift_insns(&[adrp_enc(0, code, page), add_imm64(1, 0, 0x40), 0xD65F_03C0], code);
        assert_eq!(diff.guest_insns, 3);
        assert_eq!(
            diff.ops,
            vec![
                WireOp::MovImm { dst: 0, imm: page },
                WireOp::MovImm {
                    dst: 1,
                    imm: page + 0x40,
                },
            ]
        );

        let (cpu, _, out) = run_insns(
            &[adrp_enc(0, code, page), add_imm64(1, 0, 0x40), 0xD65F_03C0],
            code,
            |_, _| {},
        );
        assert_eq!(out, IrOutcome::Returned(page));
        assert_eq!(cpu.gpr[0], page);
        assert_eq!(cpu.gpr[1], page + 0x40);
    }

    #[test]
    fn fusion_adrp_ldr_same_diff_signed_and_fp() {
        let code = 0x4000_0000;
        let data = 0x4000_2000;

        // rt == rd (GPR) -> single LoadAbs (MovImm omitted)
        let same = lift_insns(&[adrp_enc(0, code, data), ldr_uoff64(0, 0, 0x18), 0xD65F_03C0], code);
        assert_eq!(same.guest_insns, 3);
        assert_eq!(
            same.ops,
            vec![WireOp::LoadAbs {
                dst: 0,
                addr: data + 0x18,
                width: Width::W64,
                signed: false,
                is_64: true,
            }]
        );

        // rt != rd -> keeps MovImm(rd, data) + LoadAbs
        let diff = lift_insns(&[adrp_enc(0, code, data), ldr_uoff32(1, 0, 0x10), 0xD65F_03C0], code);
        assert_eq!(
            diff.ops,
            vec![
                WireOp::MovImm { dst: 0, imm: data },
                WireOp::LoadAbs {
                    dst: 1,
                    addr: data + 0x10,
                    width: Width::W32,
                    signed: false,
                    is_64: true,
                },
            ]
        );

        // LDRSW rt == rd -> single signed LoadAbs
        let sw = lift_insns(&[adrp_enc(2, code, data), ldrsw_uoff(2, 2, 0x8), 0xD65F_03C0], code);
        assert_eq!(
            sw.ops,
            vec![WireOp::LoadAbs {
                dst: 2,
                addr: data + 0x8,
                width: Width::W32,
                signed: true,
                is_64: true,
            }]
        );

        // FP load -> keeps MovImm(rd, data) + LoadAbs(fp_reg(0))
        let fp = lift_insns(&[adrp_enc(0, code, data), ldr_d_uoff(0, 0, 0x20), 0xD65F_03C0], code);
        assert_eq!(
            fp.ops,
            vec![
                WireOp::MovImm { dst: 0, imm: data },
                WireOp::LoadAbs {
                    dst: fp_reg(0),
                    addr: data + 0x20,
                    width: Width::W64,
                    signed: false,
                    is_64: true,
                },
            ]
        );

        // Execute ADRP+LDRSW & ADRP+LDRB & ADRP+LDR D0
        let (cpu, _, out) = run_insns(
            &[
                adrp_enc(0, code, data),
                ldrsw_uoff(0, 0, 0x8),
                adrp_enc(1, code, data),
                ldrb_uoff(1, 1, 0x10),
                adrp_enc(2, code, data),
                ldr_d_uoff(3, 2, 0x20),
                0xD65F_03C0,
            ],
            code,
            |_, mem| {
                mem.map_region(data, 0x1000, Perm::RW).unwrap();
                mem.write_u32(data + 0x8, (-42i32) as u32).unwrap();
                mem.write_u8(data + 0x10, 0xAB).unwrap();
                mem.write_u64(data + 0x20, 3.25f64.to_bits()).unwrap();
            },
        );
        assert_eq!(out, IrOutcome::Returned((-42i64) as u64));
        assert_eq!(cpu.gpr[1], 0xAB);
        assert_eq!(cpu.gpr[2], data);
        assert_eq!(f64::from_bits(cpu.vec[3] as u64), 3.25);

        // ADRP + ADD + LDR chain (same reg) collapses to single LoadAbs
        let chain = lift_insns(
            &[
                adrp_enc(5, code, data),
                add_imm64(5, 5, 0x40),
                ldr_uoff64(5, 5, 0x10),
                0xD65F_03C0,
            ],
            code,
        );
        assert_eq!(chain.guest_insns, 4);
        assert_eq!(
            chain.ops,
            vec![WireOp::LoadAbs {
                dst: 5,
                addr: data + 0x50,
                width: Width::W64,
                signed: false,
                is_64: true,
            }]
        );
    }

    #[test]
    fn fusion_ldp_stp_modes_widths_aliasing_and_cross_page() {
        let code = 0x4000_0000;
        let data = 0x4000_4000;

        // Signed-offset emits single LoadPair / StorePair
        let blk = lift_insns(
            &[
                stp_off64(1, 2, 0, 16),
                ldp_off64(3, 4, 0, 16),
                ldp_off32(5, 6, 0, 8),
                stp_q_off(1, 2, 0, 0),
                ldp_q_off(3, 4, 0, 0),
                0xD65F_03C0,
            ],
            code,
        );
        assert_eq!(
            blk.ops[0],
            WireOp::StorePair {
                src1: 1,
                src2: 2,
                addr: 0,
                offset: 16,
                width: Width::W64,
            }
        );
        assert_eq!(
            blk.ops[1],
            WireOp::LoadPair {
                dst1: 3,
                dst2: 4,
                addr: 0,
                offset: 16,
                width: Width::W64,
            }
        );
        assert_eq!(
            blk.ops[2],
            WireOp::LoadPair {
                dst1: 5,
                dst2: 6,
                addr: 0,
                offset: 8,
                width: Width::W32,
            }
        );
        assert_eq!(
            blk.ops[3],
            WireOp::StorePair {
                src1: fp_reg(1),
                src2: fp_reg(2),
                addr: 0,
                offset: 0,
                width: Width::W128,
            }
        );
        assert_eq!(
            blk.ops[4],
            WireOp::LoadPair {
                dst1: fp_reg(3),
                dst2: fp_reg(4),
                addr: 0,
                offset: 0,
                width: Width::W128,
            }
        );

        // LDPSW keeps two LoadSigned ops
        let sw_blk = lift_insns(&[ldpsw_off(1, 2, 0, 0), 0xD65F_03C0], code);
        assert!(matches!(sw_blk.ops[0], WireOp::LoadSigned { .. }));
        assert!(matches!(sw_blk.ops[1], WireOp::LoadSigned { .. }));

        // Pre/post-index writeback + aliasing (src == addr on post-index STP; dst1 == addr on LDP; dst1 == dst2)
        let (cpu, mem, out) = run_insns(
            &[
                stp_pre64(1, 2, 10, -16),  // writes (x1, x2) to data+0x20, x10 = data+0x20
                stp_post64(10, 2, 10, 16), // writes (old x10, x2) to data+0x20, x10 = data+0x30
                ldp_pre64(3, 4, 10, -16),  // x10 = data+0x20, loads (x3, x4) = (data+0x20, x2)
                ldp_post64(5, 6, 10, 16),  // loads (x5, x6) = (data+0x20, x2), x10 = data+0x30
                ldp_off64(7, 7, 10, -16),  // dst1 == dst2 -> x7 gets second word (x2)
                ldp_off64(8, 9, 8, 0),     // dst1 == rn -> loads both from old x8 before overwriting x8
                0xD65F_03C0,
            ],
            code,
            |cpu, mem| {
                mem.map_region(data, 0x2000, Perm::RW).unwrap();
                cpu.gpr[1] = 0x1111_2222_3333_4444;
                cpu.gpr[2] = 0xAAAA_BBBB_CCCC_DDDD;
                cpu.gpr[10] = data + 0x30;
                cpu.gpr[8] = data + 0x50;
                mem.write_u64(data + 0x50, 0x1010).unwrap();
                mem.write_u64(data + 0x58, 0x2020).unwrap();
            },
        );
        assert!(matches!(out, IrOutcome::Returned(_)));
        assert_eq!(mem.read_u64(data + 0x20).unwrap(), data + 0x20);
        assert_eq!(mem.read_u64(data + 0x28).unwrap(), 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.gpr[3], data + 0x20);
        assert_eq!(cpu.gpr[4], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.gpr[5], data + 0x20);
        assert_eq!(cpu.gpr[6], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.gpr[7], 0xAAAA_BBBB_CCCC_DDDD);
        assert_eq!(cpu.gpr[8], 0x1010);
        assert_eq!(cpu.gpr[9], 0x2020);
        assert_eq!(cpu.gpr[10], data + 0x30);

        // Cross-page 64-bit pair & 128-bit FP pair
        let cross = data + 0x1000 - 8;
        let q1: u128 = 0x0102_0304_0506_0708_1112_1314_1516_1718;
        let q2: u128 = 0x2122_2324_2526_2728_3132_3334_3536_3738;
        let (cpu2, _, _) = run_insns(
            &[
                stp_off64(1, 2, 0, 0),
                ldp_off64(3, 4, 0, 0),
                stp_q_off(1, 2, 5, 0),
                ldp_q_off(3, 4, 5, 0),
                0xD65F_03C0,
            ],
            code,
            |cpu, mem| {
                mem.map_region(data, 0x2000, Perm::RW).unwrap();
                cpu.gpr[0] = cross;
                cpu.gpr[1] = 0xDEAD_BEEF_CAFE_BABE;
                cpu.gpr[2] = 0x0123_4567_89AB_CDEF;
                cpu.gpr[5] = data + 0x1000 - 16;
                cpu.vec[1] = q1;
                cpu.vec[2] = q2;
            },
        );
        assert_eq!(cpu2.gpr[3], 0xDEAD_BEEF_CAFE_BABE);
        assert_eq!(cpu2.gpr[4], 0x0123_4567_89AB_CDEF);
        assert_eq!(cpu2.vec[3], q1);
        assert_eq!(cpu2.vec[4], q2);
    }

    #[test]
    fn fusion_cmp_branch_flags_and_non_fusion() {
        let code = 0x4000_0000;

        // CMP reg + B.LT -> CmpBranch, ops empty, guest_insns == 2
        let blk_reg = lift_insns(&[cmp_reg64(1, 2), b_cond(Cond::Lt as u32, 8)], code);
        assert_eq!(blk_reg.guest_insns, 2);
        assert!(blk_reg.ops.is_empty());
        assert_eq!(
            blk_reg.term,
            BlockTerm::CmpBranch {
                lhs: 1,
                rhs: 2,
                imm: 0,
                is_imm: false,
                is_64: true,
                cond: Cond::Lt,
                target: code + 12,
                fallthrough: code + 8,
            }
        );

        // CMP imm + B.EQ -> CmpBranch with is_imm=true
        let blk_imm = lift_insns(&[cmp_imm64(3, 42), b_cond(Cond::Eq as u32, 8)], code);
        assert_eq!(blk_imm.guest_insns, 2);
        assert!(blk_imm.ops.is_empty());
        assert_eq!(
            blk_imm.term,
            BlockTerm::CmpBranch {
                lhs: 3,
                rhs: ZERO_REG,
                imm: 42,
                is_imm: true,
                is_64: true,
                cond: Cond::Eq,
                target: code + 12,
                fallthrough: code + 8,
            }
        );

        // SUBS x0, x0, #1 + B.NE MUST NOT fuse into CmpBranch (dst != ZERO_REG)
        let non_fused = lift_insns(&[0xF100_0400, b_cond(Cond::Ne as u32, 8)], code);
        assert!(matches!(non_fused.term, BlockTerm::BranchCond { .. }));
        assert_eq!(non_fused.ops.len(), 2);

        // Execute signed overflow: i64::MIN - 1 => N=0, Z=0, C=1, V=1 -> B.LT taken (N != V)!
        let (cpu_lt, _, out_lt) = run_insns(
            &[
                cmp_imm64(1, 1),                // 0: CMP x1, #1
                b_cond(Cond::Lt as u32, 12),    // 4: B.LT taken (16)
                0xD280_0000,                    // 8: MOVZ x0, #0
                0xD65F_03C0,                    // 12: RET
                0xD280_0020,                    // 16: MOVZ x0, #1
                0xD65F_03C0,                    // 20: RET
            ],
            code,
            |cpu, _| {
                cpu.gpr[1] = i64::MIN as u64;
            },
        );
        assert_eq!(out_lt, IrOutcome::Returned(1));
        assert_eq!(cpu_lt.nzcv, NZCV_C | NZCV_V);
        assert_eq!(cpu_lt.retired, 4);

        // Execute 32-bit CMP equal: upper 32 bits differ, lower 32 match -> Z=1, C=1
        let (cpu_eq, _, out_eq) = run_insns(
            &[
                cmp_imm32(1, 7),
                b_cond(Cond::Eq as u32, 12),
                0xD280_0000,
                0xD65F_03C0,
                0xD280_00E0, // MOVZ x0, #7
                0xD65F_03C0,
            ],
            code,
            |cpu, _| {
                cpu.gpr[1] = 0xDEAD_BEEF_0000_0007;
            },
        );
        assert_eq!(out_eq, IrOutcome::Returned(7));
        assert_eq!(cpu_eq.nzcv, NZCV_Z | NZCV_C);
    }

    #[test]
    fn fusion_tst_branch_flags_and_non_fusion() {
        let code = 0x4000_0000;

        // TST reg + B.NE -> TstBranch
        let blk_reg = lift_insns(&[tst_reg64(1, 2), b_cond(Cond::Ne as u32, 8)], code);
        assert_eq!(blk_reg.guest_insns, 2);
        assert!(blk_reg.ops.is_empty());
        assert_eq!(
            blk_reg.term,
            BlockTerm::TstBranch {
                lhs: 1,
                rhs: 2,
                imm: 0,
                is_imm: false,
                is_64: true,
                nonzero: true,
                target: code + 12,
                fallthrough: code + 8,
            }
        );

        // TST imm + B.EQ -> TstBranch with is_imm=true
        let blk_imm = lift_insns(&[tst_imm64_lowmask(1, 7), b_cond(Cond::Eq as u32, 8)], code);
        assert_eq!(blk_imm.guest_insns, 2);
        assert!(blk_imm.ops.is_empty());
        assert_eq!(
            blk_imm.term,
            BlockTerm::TstBranch {
                lhs: 1,
                rhs: ZERO_REG,
                imm: 0xFF,
                is_imm: true,
                is_64: true,
                nonzero: false,
                target: code + 12,
                fallthrough: code + 8,
            }
        );

        // TST + B.MI MUST NOT fuse (only Eq/Ne)
        let non_fused = lift_insns(&[tst_reg64(1, 2), b_cond(Cond::Mi as u32, 8)], code);
        assert!(matches!(non_fused.term, BlockTerm::BranchCond { .. }));

        // Execute 64-bit TST leaving N=1, Z=0, C=0, V=0 (clears prior C/V!)
        let (cpu_ne, _, out_ne) = run_insns(
            &[
                tst_reg64(1, 2),
                b_cond(Cond::Ne as u32, 12),
                0xD280_0000,
                0xD65F_03C0,
                0xD280_0020,
                0xD65F_03C0,
            ],
            code,
            |cpu, _| {
                cpu.nzcv = NZCV_C | NZCV_V | NZCV_Z;
                cpu.gpr[1] = 1u64 << 63;
                cpu.gpr[2] = 1u64 << 63;
            },
        );
        assert_eq!(out_ne, IrOutcome::Returned(1));
        assert_eq!(cpu_ne.nzcv, NZCV_N);

        // Execute 32-bit TST where only bit 32 is set -> Z=1, N=0, C=0, V=0
        let (cpu_eq, _, out_eq) = run_insns(
            &[
                tst_reg32(1, 2),
                b_cond(Cond::Eq as u32, 12),
                0xD280_0000,
                0xD65F_03C0,
                0xD280_0040, // MOVZ x0, #2
                0xD65F_03C0,
            ],
            code,
            |cpu, _| {
                cpu.nzcv = NZCV_N | NZCV_C | NZCV_V;
                cpu.gpr[1] = 1u64 << 32;
                cpu.gpr[2] = 1u64 << 32;
            },
        );
        assert_eq!(out_eq, IrOutcome::Returned(2));
        assert_eq!(cpu_eq.nzcv, NZCV_Z);
    }

    #[test]
    fn fusion_load_branch_zero_and_non_fusion() {
        let code = 0x4000_0000;
        let data = 0x4000_3000;

        // LDR + CBZ -> LoadBranchZero, ops empty, guest_insns == 2
        let blk = lift_insns(&[ldr_uoff64(6, 1, 0x10), cbz(true, 6, 12)], code);
        assert_eq!(blk.guest_insns, 2);
        assert!(blk.ops.is_empty());
        assert_eq!(
            blk.term,
            BlockTerm::LoadBranchZero {
                reg: 6,
                addr: 1,
                offset: 0x10,
                width: Width::W64,
                is_64: true,
                nonzero: false,
                target: code + 16,
                fallthrough: code + 8,
            }
        );

        // Mismatched reg (x6 vs x7) MUST NOT fuse
        let mismatch = lift_insns(&[ldr_uoff64(6, 1, 0), cbz(true, 7, 8)], code);
        assert!(matches!(mismatch.term, BlockTerm::BranchZero { .. }));
        assert_eq!(mismatch.ops.len(), 1);

        // Signed load (LDRSW) MUST NOT fuse
        let signed = lift_insns(&[ldrsw_uoff(6, 1, 0), cbz(true, 6, 8)], code);
        assert!(matches!(signed.term, BlockTerm::BranchZero { .. }));
        assert_eq!(signed.ops.len(), 1);

        // Execute: 64-bit load with upper 32 bits nonzero and lower 32 bits zero,
        // checked with 32-bit CBNZ w6 -> falls through AND preserves full 64-bit value in x6!
        let val = 0x1234_5678_0000_0000u64;
        let (cpu_ft, _, out_ft) = run_insns(
            &[
                ldr_uoff64(6, 1, 0x8),   // 0
                cbnz(false, 6, 12),      // 4: CBNZ w6, taken (16)
                0xD280_0020,             // 8: MOVZ x0, #1
                0xD65F_03C0,             // 12: RET
                0xD280_0040,             // 16: MOVZ x0, #2
                0xD65F_03C0,             // 20: RET
            ],
            code,
            |cpu, mem| {
                mem.map_region(data, 0x1000, Perm::RW).unwrap();
                mem.write_u64(data + 0x8, val).unwrap();
                cpu.gpr[1] = data;
            },
        );
        assert_eq!(out_ft, IrOutcome::Returned(1));
        assert_eq!(cpu_ft.gpr[6], val);
        assert_eq!(cpu_ft.retired, 4);

        // Execute: LDRB + CBNZ taken
        let (cpu_tk, _, out_tk) = run_insns(
            &[
                ldrb_uoff(6, 1, 0x3),
                cbnz(false, 6, 12),
                0xD280_0000,
                0xD65F_03C0,
                0xD280_0120, // MOVZ x0, #9
                0xD65F_03C0,
            ],
            code,
            |cpu, mem| {
                mem.map_region(data, 0x1000, Perm::RW).unwrap();
                mem.write_u8(data + 0x3, 0x5A).unwrap();
                cpu.gpr[1] = data;
            },
        );
        assert_eq!(out_tk, IrOutcome::Returned(9));
        assert_eq!(cpu_tk.gpr[6], 0x5A);
        assert_eq!(cpu_tk.retired, 4);
    }

    #[test]
    fn fmov_general_directions_and_d1_lane() {
        let code = 0x4000_0000;
        let ret = 0xD65F_03C0;

        // 0x1e260100: fmov w0, s8 (zero-extends low 32 bits into x0)
        let blk = lift_insns(&[0x1E26_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::FmovFpToGpr {
                dst: 0,
                src: vreg(8),
                width: Width::W32,
            }
        );
        let (cpu, _, out) = run_insns(&[0x1E26_0100, ret], code, |cpu, _| {
            cpu.gpr[0] = 0xFFFF_FFFF_FFFF_FFFF;
            cpu.vec[8] = 0x1122_3344_5566_7788_99AA_BBCC_3F80_0000;
        });
        assert_eq!(out, IrOutcome::Returned(0x3F80_0000));
        assert_eq!(cpu.gpr[0], 0x0000_0000_3F80_0000);

        // 0x1e270100: fmov s0, w8 (zero-extends low 32 bits into v0)
        let blk = lift_insns(&[0x1E27_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::FmovGprToFp {
                dst: vreg(0),
                src: 8,
                width: Width::W32,
            }
        );
        let (cpu, _, _) = run_insns(&[0x1E27_0100, ret], code, |cpu, _| {
            cpu.gpr[8] = 0xDEAD_BEEF_4000_0000;
            cpu.vec[0] = u128::MAX;
        });
        assert_eq!(cpu.vec[0], 0x4000_0000);

        // 0x9e660100: fmov x0, d8
        let blk = lift_insns(&[0x9E66_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::FmovFpToGpr {
                dst: 0,
                src: vreg(8),
                width: Width::W64,
            }
        );
        let (cpu, _, out) = run_insns(&[0x9E66_0100, ret], code, |cpu, _| {
            cpu.vec[8] = 0x0123_4567_89AB_CDEF_4008_0000_0000_0000;
        });
        assert_eq!(out, IrOutcome::Returned(0x4008_0000_0000_0000));
        assert_eq!(cpu.gpr[0], 0x4008_0000_0000_0000);

        // 0x9e670100: fmov d0, x8 (clears upper 64 bits of v0)
        let blk = lift_insns(&[0x9E67_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::FmovGprToFp {
                dst: vreg(0),
                src: 8,
                width: Width::W64,
            }
        );
        let (cpu, _, _) = run_insns(&[0x9E67_0100, ret], code, |cpu, _| {
            cpu.gpr[8] = 0x4010_0000_0000_0000;
            cpu.vec[0] = u128::MAX;
        });
        assert_eq!(cpu.vec[0], 0x4010_0000_0000_0000);

        // 0x9eae0100: fmov x0, v8.d[1]
        let blk = lift_insns(&[0x9EAE_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::VecOp {
                kind: VecOpKind::Umov,
                dst: 0,
                lhs: vreg(8),
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 1,
            }
        );
        let (cpu, _, out) = run_insns(&[0x9EAE_0100, ret], code, |cpu, _| {
            cpu.vec[8] = (0xCAFE_BABE_DEAD_BEEFu128 << 64) | 0x1111_2222_3333_4444u128;
        });
        assert_eq!(out, IrOutcome::Returned(0xCAFE_BABE_DEAD_BEEF));
        assert_eq!(cpu.gpr[0], 0xCAFE_BABE_DEAD_BEEF);

        // 0x9eaf0100: fmov v0.d[1], x8 (preserves low 64 bits of v0)
        let blk = lift_insns(&[0x9EAF_0100, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::VecOp {
                kind: VecOpKind::Ins,
                dst: vreg(0),
                lhs: 8,
                rhs: ZERO_REG,
                elem: Width::W64,
                is_128: true,
                imm: 0,
                index: 1,
            }
        );
        let (cpu, _, _) = run_insns(&[0x9EAF_0100, ret], code, |cpu, _| {
            cpu.gpr[8] = 0xFEED_FACE_1234_5678;
            cpu.vec[0] = (0xAAAA_BBBB_CCCC_DDDDu128 << 64) | 0x0102_0304_0506_0708u128;
        });
        assert_eq!(
            cpu.vec[0],
            (0xFEED_FACE_1234_5678u128 << 64) | 0x0102_0304_0506_0708u128
        );

        // 0x1e2703e0: fmov s0, wzr — MUST NOT clobber gpr[0], and vec[0] low 32 bits become 0
        let blk = lift_insns(&[0x1E27_03E0, ret], code);
        assert_eq!(
            blk.ops[0],
            WireOp::FmovGprToFp {
                dst: vreg(0),
                src: ZERO_REG,
                width: Width::W32,
            }
        );
        let (cpu, _, out) = run_insns(&[0x1E27_03E0, ret], code, |cpu, _| {
            cpu.gpr[0] = 0x1234_5678_9ABC_DEF0;
            cpu.vec[0] = (0x5555_6666_7777_8888u128 << 64) | 0xAAAA_BBBB_3F80_0000u128;
        });
        assert_eq!(out, IrOutcome::Returned(0x1234_5678_9ABC_DEF0));
        assert_eq!(cpu.gpr[0], 0x1234_5678_9ABC_DEF0);
        assert_eq!(cpu.vec[0] as u32, 0);
        assert_eq!(cpu.vec[0], 0);
    }

    #[test]
    fn frint_scalar_all_modes() {
        let code = 0x4000_0000;
        let ret = 0xD65F_03C0;

        let cases_f32: &[(u32, u8, f32, f32, f32)] = &[
            (0x1E24_400C, 0, 2.5, 2.0, -2.0),  // frintn s12, s0
            (0x1E24_C00C, 1, 2.5, 3.0, -2.0),  // frintp s12, s0
            (0x1E25_400C, 2, 2.5, 2.0, -3.0),  // frintm s12, s0
            (0x1E25_C00C, 3, 2.5, 2.0, -2.0),  // frintz s12, s0
            (0x1E26_400C, 4, 2.5, 3.0, -3.0),  // frinta s12, s0
            (0x1E27_400C, 0, 2.5, 2.0, -2.0),  // frintx s12, s0
            (0x1E27_C00C, 0, 2.5, 2.0, -2.0),  // frinti s12, s0
        ];

        for &(insn, expected_mode, input_pos, expected_pos, expected_neg) in cases_f32 {
            let blk = lift_insns(&[insn, ret], code);
            assert_eq!(
                blk.ops[0],
                WireOp::Frint {
                    dst: vreg(12),
                    src: vreg(0),
                    is_64: false,
                    mode: expected_mode,
                },
                "decode mismatch for {insn:#010x}"
            );

            let (cpu_pos, _, _) = run_insns(&[insn, ret], code, |cpu, _| {
                cpu.vec[0] = input_pos.to_bits() as u128;
            });
            assert_eq!(
                f32::from_bits(cpu_pos.vec[12] as u32),
                expected_pos,
                "positive exec mismatch for {insn:#010x}"
            );

            let (cpu_neg, _, _) = run_insns(&[insn, ret], code, |cpu, _| {
                cpu.vec[0] = (-input_pos).to_bits() as u128;
            });
            assert_eq!(
                f32::from_bits(cpu_neg.vec[12] as u32),
                expected_neg,
                "negative exec mismatch for {insn:#010x}"
            );
        }

        // f64: 0x1e65400c (frintm d12, d0)
        let blk64 = lift_insns(&[0x1E65_400C, ret], code);
        assert_eq!(
            blk64.ops[0],
            WireOp::Frint {
                dst: vreg(12),
                src: vreg(0),
                is_64: true,
                mode: 2,
            }
        );
        let (cpu_pos64, _, _) = run_insns(&[0x1E65_400C, ret], code, |cpu, _| {
            cpu.vec[0] = 2.75f64.to_bits() as u128;
        });
        assert_eq!(f64::from_bits(cpu_pos64.vec[12] as u64), 2.0);
        let (cpu_neg64, _, _) = run_insns(&[0x1E65_400C, ret], code, |cpu, _| {
            cpu.vec[0] = (-2.25f64).to_bits() as u128;
        });
        assert_eq!(f64::from_bits(cpu_neg64.vec[12] as u64), -3.0);
    }

    #[test]
    fn neon_rev64_and_scalar_fabd() {
        let code = 0x4000_0000;
        let ret = 0xD65F_03C0;

        // 0x0ea00840: rev64.2s v0, v2
        let blk_2s = lift_insns(&[0x0EA0_0840, ret], code);
        assert_eq!(
            blk_2s.ops[0],
            WireOp::VecOp {
                kind: VecOpKind::Rev64,
                dst: vreg(0),
                lhs: vreg(2),
                rhs: ZERO_REG,
                elem: Width::W32,
                is_128: false,
                imm: 0,
                index: 0,
            }
        );
        let (cpu_2s, _, _) = run_insns(&[0x0EA0_0840, ret], code, |cpu, _| {
            cpu.vec[2] = 0xAAAA_BBBB_CCCC_DDDD_1111_2222_3333_4444u128;
        });
        assert_eq!(cpu_2s.vec[0], 0x0000_0000_0000_0000_3333_4444_1111_2222u128);

        // 0x4ea00840: rev64.4s v0, v2
        let (cpu_4s, _, _) = run_insns(&[0x4EA0_0840, ret], code, |cpu, _| {
            cpu.vec[2] = 0x1111_1111_2222_2222_3333_3333_4444_4444u128;
        });
        assert_eq!(cpu_4s.vec[0], 0x2222_2222_1111_1111_4444_4444_3333_3333u128);

        // 0x0e600840: rev64.4h v0, v2
        let (cpu_4h, _, _) = run_insns(&[0x0E60_0840, ret], code, |cpu, _| {
            cpu.vec[2] = 0x0004_0003_0002_0001u128;
        });
        assert_eq!(cpu_4h.vec[0], 0x0001_0002_0003_0004u128);

        // 0x0e200840: rev64.8b v0, v2
        let (cpu_8b, _, _) = run_insns(&[0x0E20_0840, ret], code, |cpu, _| {
            cpu.vec[2] = 0x0807_0605_0403_0201u128;
        });
        assert_eq!(cpu_8b.vec[0], 0x0102_0304_0506_0708u128);

        // 0x7eaad521: fabd s1, s9, s10
        let (cpu_fabd32, _, _) = run_insns(&[0x7EAA_D521, ret], code, |cpu, _| {
            cpu.vec[9] = 1.5f32.to_bits() as u128;
            cpu.vec[10] = 4.25f32.to_bits() as u128;
        });
        assert_eq!(f32::from_bits(cpu_fabd32.vec[1] as u32), 2.75f32);

        // 0x7eead521: fabd d1, d9, d10
        let (cpu_fabd64, _, _) = run_insns(&[0x7EEA_D521, ret], code, |cpu, _| {
            cpu.vec[9] = (-3.5f64).to_bits() as u128;
            cpu.vec[10] = 1.25f64.to_bits() as u128;
        });
        assert_eq!(f64::from_bits(cpu_fabd64.vec[1] as u64), 4.75f64);
    }

    #[test]
    fn arm64_scalar_dup_faddp_fcvt_and_ushl() {
        let code = 0x1000u64;
        let ret = 0xD65F_03C0u32;

        // 1. Scalar DUP: B / H / S / D (upper bits zeroed)
        let (cpu_dup_s, _, _) = run_insns(&[0x5E0C_0401, ret], code, |cpu, _| {
            cpu.vec[0] = 0x1122_3344_5566_7788_AABB_CCDD_EEFF_0011u128;
            cpu.vec[1] = !0u128;
        });
        assert_eq!(cpu_dup_s.vec[1], 0xAABB_CCDDu128);

        let (cpu_dup_b, _, _) = run_insns(&[0x5E07_0401, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0000_0000_0000_0000_0000_0000_EF00_0000u128;
            cpu.vec[1] = !0u128;
        });
        assert_eq!(cpu_dup_b.vec[1], 0xEFu128);

        let (cpu_dup_h, _, _) = run_insns(&[0x5E0A_0401, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0000_0000_0000_0000_0000_CAFE_0000_0000u128;
            cpu.vec[1] = !0u128;
        });
        assert_eq!(cpu_dup_h.vec[1], 0xCAFEu128);

        let (cpu_dup_d, _, _) = run_insns(&[0x5E18_0401, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0123_4567_89AB_CDEF_0000_0000_0000_0000u128;
            cpu.vec[1] = !0u128;
        });
        assert_eq!(cpu_dup_d.vec[1], 0x0123_4567_89AB_CDEFu128);

        // 2. Scalar pairwise FADDP.2S / FADDP.2D / ADDP.2D (vd==vn aliasing + neighbor preserved)
        let v4_sentinel = 0xDEAD_BEEF_CAFE_BABE_1122_3344_5566_7788u128;
        let (cpu_faddp_s, _, _) = run_insns(&[0x7E30_D863, ret], code, |cpu, _| {
            let lo = (1.5f32.to_bits() as u128) | ((2.25f32.to_bits() as u128) << 32);
            cpu.vec[3] = lo | (0x9999_9999_8888_8888u128 << 64);
            cpu.vec[4] = v4_sentinel;
        });
        assert_eq!(f32::from_bits(cpu_faddp_s.vec[3] as u32), 3.75f32);
        assert_eq!(cpu_faddp_s.vec[3] >> 32, 0);
        assert_eq!(cpu_faddp_s.vec[4], v4_sentinel);

        let (cpu_faddp_d, _, _) = run_insns(&[0x7E70_D863, ret], code, |cpu, _| {
            cpu.vec[3] = ((-1.25f64).to_bits() as u128) | ((4.5f64.to_bits() as u128) << 64);
            cpu.vec[4] = v4_sentinel;
        });
        assert_eq!(f64::from_bits(cpu_faddp_d.vec[3] as u64), 3.25f64);
        assert_eq!(cpu_faddp_d.vec[3] >> 64, 0);
        assert_eq!(cpu_faddp_d.vec[4], v4_sentinel);

        let (cpu_addp_d, _, _) = run_insns(&[0x5EF1_B863, ret], code, |cpu, _| {
            cpu.vec[3] = 100u128 | (250u128 << 64);
        });
        assert_eq!(cpu_addp_d.vec[3], 350u128);

        // 3. FCVT{N,P,M,A}{S,U} (exact rounding modes + full 128-bit Vn preservation)
        let v8_hi = 0x1357_9BDF_2468_ACE0u128 << 64;
        let fcvt_cases: &[(u32, f32, u64)] = &[
            (0x1E28_0109, 1.2, 2),          // fcvtps w9, s8
            (0x1E28_0109, -1.2, (-1i32) as u32 as u64),
            (0x1E30_0109, 1.8, 1),          // fcvtms w9, s8
            (0x1E30_0109, -1.2, (-2i32) as u32 as u64),
            (0x1E20_0109, 2.5, 2),          // fcvtns w9, s8 (ties to even)
            (0x1E20_0109, 3.5, 4),
            (0x1E24_0109, 2.5, 3),          // fcvtas w9, s8 (ties away)
            (0x1E24_0109, -2.5, (-3i32) as u32 as u64),
            (0x1E29_0109, 1.1, 2),          // fcvtpu w9, s8
        ];
        for &(op, val, expected) in fcvt_cases {
            let init_v8 = (val.to_bits() as u128) | v8_hi;
            let (cpu, _, _) = run_insns(&[op, ret], code, |cpu, _| {
                cpu.vec[8] = init_v8;
            });
            assert_eq!(cpu.gpr[9], expected, "op=0x{op:08x} val={val}");
            assert_eq!(cpu.vec[8], init_v8, "v8 clobbered for op=0x{op:08x}");
        }
        let init_d8 = ((-2.3f64).to_bits() as u128) | v8_hi;
        let (cpu_fcvtps_d, _, _) = run_insns(&[0x9E68_0109, ret], code, |cpu, _| {
            cpu.vec[8] = init_d8;
        });
        assert_eq!(cpu_fcvtps_d.gpr[9] as i64, -2);
        assert_eq!(cpu_fcvtps_d.vec[8], init_d8);

        // 4. USHL / SSHL (vector & scalar, aliasing vd==vm, overflow shifts, NZCV preserved)
        let (cpu_ushl, _, _) = run_insns(&[0x2EA0_4420, ret], code, |cpu, _| {
            cpu.vec[1] = 0x8000_0001u128 | (0x0000_0005u128 << 32) | (0xFFFF_FFFFu128 << 64);
            cpu.vec[0] = (0xFEu128) | (2u128 << 32) | (0x80u128 << 64); // -2, +2, -128
            cpu.nzcv = 0b1010_0000_0000_0000_0000_0000_0000_0000;
        });
        assert_eq!(cpu_ushl.vec[0] as u32, 0x2000_0000);
        assert_eq!((cpu_ushl.vec[0] >> 32) as u32, 20);
        assert_eq!(cpu_ushl.vec[0] >> 64, 0);
        assert_eq!(cpu_ushl.nzcv, 0b1010_0000_0000_0000_0000_0000_0000_0000);

        let (cpu_sshl, _, _) = run_insns(&[0x4EA2_4420, ret], code, |cpu, _| {
            cpu.vec[1] = ((-16i32) as u32 as u128)
                | (((-1i32) as u32 as u128) << 32)
                | (3u128 << 64)
                | (5u128 << 96);
            cpu.vec[2] = (0xFEu128) | (0x80u128 << 32) | (4u128 << 64) | (32u128 << 96);
        });
        assert_eq!(cpu_sshl.vec[0] as u32 as i32, -4);
        assert_eq!((cpu_sshl.vec[0] >> 32) as u32 as i32, -1);
        assert_eq!((cpu_sshl.vec[0] >> 64) as u32, 48);
        assert_eq!((cpu_sshl.vec[0] >> 96) as u32, 0);

        let (cpu_ushl_d, _, _) = run_insns(&[0x7EE2_4420, ret], code, |cpu, _| {
            cpu.vec[1] = 0x8000_0000_0000_0000u128;
            cpu.vec[2] = (-3i8 as u8) as u128;
        });
        assert_eq!(cpu_ushl_d.vec[0], 0x1000_0000_0000_0000u128);

        let (cpu_sshl_d, _, _) = run_insns(&[0x5EE2_4420, ret], code, |cpu, _| {
            cpu.vec[1] = (-16i64) as u64 as u128;
            cpu.vec[2] = (-64i8 as u8) as u128;
        });
        assert_eq!(cpu_sshl_d.vec[0] as u64 as i64, -1);
    }

    #[test]
    fn test_neon_xtn_xtn2_and_modified_imm() {
        let code = 0x5000_0000u64;
        let ret = 0xD65F_03C0u32;

        // 1. Exact trapped instruction from android_koroni: 0x0e612800 = xtn.4h v0, v0
        let v0_4s: u128 = 0x1111_0001u128
            | (0x2222_0002u128 << 32)
            | (0x3333_0003u128 << 64)
            | (0x4444_0004u128 << 96);
        let (cpu, _, _) = run_insns(&[0x0E61_2800, ret], code, |cpu, _| {
            cpu.vec[0] = v0_4s;
        });
        assert_eq!(
            cpu.vec[0], 0x0004_0003_0002_0001u128,
            "xtn.4h v0, v0 must narrow all 4 lanes and zero high 64 bits"
        );

        // XTN .8b (size=00, Q=0): 0x0E21_2820 = xtn v0.8b, v1.8h
        let v1_8h: u128 = 0xAA01_BB02_CC03_DD04u128 | (0x1105_2206_3307_4408u128 << 64);
        let (cpu, _, _) = run_insns(&[0x0E21_2820, ret], code, |cpu, _| {
            cpu.vec[0] = u128::MAX;
            cpu.vec[1] = v1_8h;
        });
        assert_eq!(cpu.vec[0], 0x05_06_07_08_01_02_03_04u128);

        // XTN2 .8h (size=01, Q=1) with vd == vn: 0x4E61_2800 = xtn2 v0.8h, v0.4s
        let (cpu, _, _) = run_insns(&[0x4E61_2800, ret], code, |cpu, _| {
            cpu.vec[0] = v0_4s;
        });
        assert_eq!(
            cpu.vec[0],
            (v0_4s & (u64::MAX as u128)) | (0x0004_0003_0002_0001u128 << 64),
            "xtn2.8h v0, v0 must preserve low 64 bits when vd == vn"
        );

        // XTN2 .4s (size=10, Q=1), distinct regs: 0x4EA1_2820 = xtn2 v0.4s, v1.2d
        let (cpu, _, _) = run_insns(&[0x4EA1_2820, ret], code, |cpu, _| {
            cpu.vec[0] = 0xDEAD_BEEF_CAFE_BABEu128 | (0xFFFF_FFFF_FFFF_FFFFu128 << 64);
            cpu.vec[1] = 0x1111_2222_3333_4444u128 | (0x5555_6666_7777_8888u128 << 64);
        });
        assert_eq!(
            cpu.vec[0],
            0xDEAD_BEEF_CAFE_BABEu128 | (0x7777_8888_3333_4444u128 << 64)
        );

        // XTN .2s (size=10, Q=0): 0x0EA1_2820 = xtn v0.2s, v1.2d
        let (cpu, _, _) = run_insns(&[0x0EA1_2820, ret], code, |cpu, _| {
            cpu.vec[0] = u128::MAX;
            cpu.vec[1] = 0x1111_2222_3333_4444u128 | (0x5555_6666_7777_8888u128 << 64);
        });
        assert_eq!(cpu.vec[0], 0x7777_8888_3333_4444u128);

        // 2. ORR (vector, imm) Q=1: orr v0.4s, #0x12, lsl #8 -> op=0, cmode=0011, imm8=0x12
        let orr_4s = 0x4F00_3640u32; // Q=1, op=0, abc=0, cmode=0011, defgh=0x12 (<<5=0x240), Rd=0
        let (cpu, _, _) = run_insns(&[orr_4s, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0000_0001u128
                | (0x0000_0002u128 << 32)
                | (0x0000_0003u128 << 64)
                | (0x0000_0004u128 << 96);
        });
        assert_eq!(
            cpu.vec[0],
            0x0000_1201u128
                | (0x0000_1202u128 << 32)
                | (0x0000_1203u128 << 64)
                | (0x0000_1204u128 << 96)
        );

        // ORR (vector, imm) Q=0: orr v0.2s, #0x12, lsl #8 -> zeroes high 64 bits
        let orr_2s = 0x0F00_3640u32;
        let (cpu, _, _) = run_insns(&[orr_2s, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0000_0001u128 | (0x0000_0002u128 << 32) | (u64::MAX as u128) << 64;
        });
        assert_eq!(cpu.vec[0], 0x0000_1201u128 | (0x0000_1202u128 << 32));

        // ORR (vector, imm) 16-bit Q=1: orr v0.8h, #0x05, lsl #8 -> op=0, cmode=1011, imm8=0x05
        let orr_8h = 0x4F00_B4A0u32; // defgh=0x05 (<<5=0x0A0)
        let (cpu, _, _) = run_insns(&[orr_8h, ret], code, |cpu, _| {
            cpu.vec[0] = 0x0001_0002_0003_0004u128 | (0x0005_0006_0007_0008u128 << 64);
        });
        assert_eq!(
            cpu.vec[0],
            0x0501_0502_0503_0504u128 | (0x0505_0506_0507_0508u128 << 64)
        );

        // 3. BIC (vector, imm) Q=1: bic v0.4s, #0x0F, lsl #16 -> op=1, cmode=0101, imm8=0x0F
        let bic_4s = 0x6F00_55E0u32; // op=1, cmode=0101, defgh=0b01111 (0x0F << 5 = 0x1E0)
        let (cpu, _, _) = run_insns(&[bic_4s, ret], code, |cpu, _| {
            cpu.vec[0] = u128::MAX;
        });
        assert_eq!(
            cpu.vec[0],
            0xFFF0_FFFFu128
                | (0xFFF0_FFFFu128 << 32)
                | (0xFFF0_FFFFu128 << 64)
                | (0xFFF0_FFFFu128 << 96)
        );

        // 4. MVNI (16-bit, cmode=1000): mvni v0.8h, #0x12 -> op=1, cmode=1000, imm8=0x12
        let mvni_8h = 0x6F00_8640u32; // 0x12 << 5 = 0x240
        let (cpu, _, _) = run_insns(&[mvni_8h, ret], code, |_, _| {});
        assert_eq!(
            cpu.vec[0],
            0xFFED_FFED_FFED_FFEDu128 | (0xFFED_FFED_FFED_FFEDu128 << 64)
        );

        // 5. MVNI (MSL #8, cmode=1100): mvni v0.4s, #0x12, msl #8 -> op=1, cmode=1100, imm8=0x12
        let mvni_msl8 = 0x6F00_C640u32;
        let (cpu, _, _) = run_insns(&[mvni_msl8, ret], code, |_, _| {});
        let exp_msl8 = !0x0000_12FFu32 as u128;
        assert_eq!(
            cpu.vec[0],
            exp_msl8 | (exp_msl8 << 32) | (exp_msl8 << 64) | (exp_msl8 << 96)
        );

        // 6. MVNI (MSL #16, cmode=1101): mvni v0.4s, #0x12, msl #16 -> op=1, cmode=1101, imm8=0x12
        let mvni_msl16 = 0x6F00_D640u32;
        let (cpu, _, _) = run_insns(&[mvni_msl16, ret], code, |_, _| {});
        let exp_msl16 = !0x0012_FFFFu32 as u128;
        assert_eq!(
            cpu.vec[0],
            exp_msl16 | (exp_msl16 << 32) | (exp_msl16 << 64) | (exp_msl16 << 96)
        );

        // 7. MOVI (MSL #16, cmode=1101, op=0): movi v0.4s, #0x12, msl #16
        let movi_msl16 = 0x4F00_D640u32;
        let (cpu, _, _) = run_insns(&[movi_msl16, ret], code, |_, _| {});
        let exp_movi_msl16 = 0x0012_FFFFu32 as u128;
        assert_eq!(
            cpu.vec[0],
            exp_movi_msl16
                | (exp_movi_msl16 << 32)
                | (exp_movi_msl16 << 64)
                | (exp_movi_msl16 << 96)
        );

        // 8. FCCMP (exact trapped instruction from android_koroni Canvas.SendWillRenderCanvases):
        //    0x1e215444 = fccmp s2, s1, #0x4, pl
        let fccmp_pl = 0x1E21_5444u32;
        let cases: &[(u32, f32, f32, u32)] = &[
            (NZCV_N, 1.0, 2.0, NZCV_Z),                 // cond PL false -> #0x4 (Z=1)
            (0, 2.0, 2.0, NZCV_Z | NZCV_C),             // cond PL true, == -> 0110
            (NZCV_C, 1.0, 3.0, NZCV_N),                 // cond PL true, <  -> 1000
            (0, 5.0, 2.0, NZCV_C),                      // cond PL true, >  -> 0010
            (0, f32::NAN, 1.0, NZCV_C | NZCV_V),        // cond PL true, NaN -> 0011
        ];
        for &(init_nzcv, s2, s1, exp_nzcv) in cases {
            let (cpu, _, _) = run_insns(&[fccmp_pl, ret], code, |cpu, _| {
                cpu.nzcv = init_nzcv;
                cpu.vec[2] = s2.to_bits() as u128;
                cpu.vec[1] = s1.to_bits() as u128;
            });
            assert_eq!(
                cpu.nzcv, exp_nzcv,
                "fccmp s2={s2} s1={s1} init_nzcv=0x{init_nzcv:08x}"
            );
        }
        // Double-precision FCCMPE d2, d1, #0xD, eq (0x1E61_045D)
        let fccmpe_d_eq = 0x1E61_045Du32;
        let (cpu, _, _) = run_insns(&[fccmpe_d_eq, ret], code, |cpu, _| {
            cpu.nzcv = 0; // eq false -> 0xD (0b1101 = N|Z|V)
            cpu.vec[2] = 1.0f64.to_bits() as u128;
            cpu.vec[1] = 2.0f64.to_bits() as u128;
        });
        assert_eq!(cpu.nzcv, NZCV_N | NZCV_Z | NZCV_V);
        let (cpu, _, _) = run_insns(&[fccmpe_d_eq, ret], code, |cpu, _| {
            cpu.nzcv = NZCV_Z; // eq true -> compare 1.5 vs 2.5 -> < (N)
            cpu.vec[2] = 1.5f64.to_bits() as u128;
            cpu.vec[1] = 2.5f64.to_bits() as u128;
        });
        assert_eq!(cpu.nzcv, NZCV_N);

        // 9. FCMGT / FCMGE / FCMEQ (exact trapped op: 0x2ea0e422 = fcmgt v2.2s, v1.2s, v0.2s)
        let fcmgt_2s = 0x2EA0_E422u32;
        let nzcv_guard = NZCV_N | NZCV_C;
        let (cpu, _, _) = run_insns(&[fcmgt_2s, ret], code, |cpu, _| {
            cpu.nzcv = nzcv_guard;
            cpu.vec[2] = u128::MAX;
            cpu.vec[1] = (2.0f32.to_bits() as u128) | ((1.0f32.to_bits() as u128) << 32);
            cpu.vec[0] = (1.0f32.to_bits() as u128) | ((1.0f32.to_bits() as u128) << 32);
        });
        assert_eq!(cpu.vec[2], 0x0000_0000_FFFF_FFFFu128);
        assert_eq!(cpu.nzcv, nzcv_guard, "fcmgt must preserve NZCV");

        // NaN, -0.0 vs +0.0, -inf vs +inf on FCMGT / FCMGE / FCMEQ .4s
        let fcmgt_4s = 0x6EA0_E422u32;
        let fcmge_4s = 0x6E20_E422u32;
        let fcmeq_4s = 0x4E20_E422u32;
        let pack4 = |a: f32, b: f32, c: f32, d: f32| {
            (a.to_bits() as u128)
                | ((b.to_bits() as u128) << 32)
                | ((c.to_bits() as u128) << 64)
                | ((d.to_bits() as u128) << 96)
        };
        let v1_4s = pack4(-0.0, -2.0, f32::NAN, f32::INFINITY);
        let v0_4s = pack4(0.0, -1.0, 1.0, f32::NEG_INFINITY);
        let (cpu_gt, _, _) = run_insns(&[fcmgt_4s, ret], code, |cpu, _| {
            cpu.vec[1] = v1_4s;
            cpu.vec[0] = v0_4s;
        });
        assert_eq!(
            cpu_gt.vec[2],
            (0xFFFF_FFFFu128) << 96,
            "fcmgt .4s: only +inf > -inf"
        );
        let (cpu_ge, _, _) = run_insns(&[fcmge_4s, ret], code, |cpu, _| {
            cpu.vec[1] = v1_4s;
            cpu.vec[0] = v0_4s;
        });
        assert_eq!(
            cpu_ge.vec[2],
            0xFFFF_FFFFu128 | ((0xFFFF_FFFFu128) << 96),
            "fcmge .4s: -0.0 >= +0.0 and +inf >= -inf"
        );
        let (cpu_eq, _, _) = run_insns(&[fcmeq_4s, ret], code, |cpu, _| {
            cpu.vec[1] = v1_4s;
            cpu.vec[0] = v0_4s;
        });
        assert_eq!(cpu_eq.vec[2], 0xFFFF_FFFFu128, "fcmeq .4s: -0.0 == +0.0");

        // Double-precision FCMGT .2d (0x6EE0_E422): +inf > -inf, NaN -> 0
        let fcmgt_2d = 0x6EE0_E422u32;
        let (cpu_gt_d, _, _) = run_insns(&[fcmgt_2d, ret], code, |cpu, _| {
            cpu.vec[1] =
                (f64::INFINITY.to_bits() as u128) | ((f64::NAN.to_bits() as u128) << 64);
            cpu.vec[0] =
                (f64::NEG_INFINITY.to_bits() as u128) | ((0.0f64.to_bits() as u128) << 64);
        });
        assert_eq!(cpu_gt_d.vec[2], u64::MAX as u128);
    }

    #[test]
    fn advsimd_scalar_fp_indexed_element_and_mat4_mul() {
        let code = 0x1000u64;
        let ret = 0xD65F_03C0u32;
        let pack4 = |a: f32, b: f32, c: f32, d: f32| {
            (a.to_bits() as u128)
                | ((b.to_bits() as u128) << 32)
                | ((c.to_bits() as u128) << 64)
                | ((d.to_bits() as u128) << 96)
        };
        let pack2 = |a: f64, b: f64| (a.to_bits() as u128) | ((b.to_bits() as u128) << 64);

        // Exact trapped op: 0x5F80905C = fmul s28, s2, v0.s[0]
        // Also verify upper bits [32..127] are cleared.
        let (cpu, _, _) = run_insns(&[0x5F80_905C, ret], code, |cpu, _| {
            cpu.vec[28] = u128::MAX;
            cpu.vec[2] = pack4(3.5, 99.0, 88.0, 77.0);
            cpu.vec[0] = pack4(-2.0, 5.0, 7.0, 11.0);
        });
        assert_eq!(cpu.vec[28], (-7.0f32).to_bits() as u128);

        // Aliasing vd == vn, H=1, L=1: 0x5FA7998C = fmul s12, s12, v7.s[3]
        let (cpu, _, _) = run_insns(&[0x5FA7_998C, ret], code, |cpu, _| {
            cpu.vec[12] = pack4(4.0, 10.0, 20.0, 30.0);
            cpu.vec[7] = pack4(1.0, 2.0, 3.0, 6.25);
        });
        assert_eq!(cpu.vec[12], (25.0f32).to_bits() as u128);

        // High Rm register M=1, L=1: 0x5FB09297 = fmul s23, s20, v16.s[1]
        let (cpu, _, _) = run_insns(&[0x5FB0_9297, ret], code, |cpu, _| {
            cpu.vec[23] = u128::MAX;
            cpu.vec[20] = pack4(2.5, 9.0, 0.0, 0.0);
            cpu.vec[16] = pack4(1.0, 4.0, 3.0, 2.0);
        });
        assert_eq!(cpu.vec[23], (10.0f32).to_bits() as u128);

        // Aliasing vd == v_rm: fmul s0, s2, v0.s[2] (U=0, size=10, L=0, M=0, Rm=0, op=1001, H=1, Rn=2, Rd=0)
        let fmul_alias_rm = 0x5F80_9840u32;
        let (cpu, _, _) = run_insns(&[fmul_alias_rm, ret], code, |cpu, _| {
            cpu.vec[2] = pack4(3.0, 1.0, 1.0, 1.0);
            cpu.vec[0] = pack4(1.0, 2.0, 5.0, 7.0);
        });
        assert_eq!(cpu.vec[0], (15.0f32).to_bits() as u128);

        // FMLA / FMLS scalar .S (upper bits [32..127] must be zeroed)
        // fmla s3, s2, v1.s[2]: 0x5F81_1843
        let (cpu, _, _) = run_insns(&[0x5F81_1843, ret], code, |cpu, _| {
            cpu.vec[3] = pack4(10.0, 99.0, 88.0, 77.0);
            cpu.vec[2] = pack4(2.0, 1.0, 1.0, 1.0);
            cpu.vec[1] = pack4(0.0, 0.0, 4.5, 0.0);
        });
        assert_eq!(cpu.vec[3], (19.0f32).to_bits() as u128);

        // fmls s3, s2, v1.s[3]: 0x5FA1_5843
        let (cpu, _, _) = run_insns(&[0x5FA1_5843, ret], code, |cpu, _| {
            cpu.vec[3] = pack4(10.0, 99.0, 88.0, 77.0);
            cpu.vec[2] = pack4(2.0, 1.0, 1.0, 1.0);
            cpu.vec[1] = pack4(0.0, 0.0, 0.0, 3.5);
        });
        assert_eq!(cpu.vec[3], (3.0f32).to_bits() as u128);

        // Double-precision FMUL / FMLA / FMLS scalar .D (M=1, H=1 -> v16.d[1], upper 64 bits cleared)
        // fmul d2, d1, v16.d[1]: 0x5FD0_9822
        let (cpu, _, _) = run_insns(&[0x5FD0_9822, ret], code, |cpu, _| {
            cpu.vec[2] = u128::MAX;
            cpu.vec[1] = pack2(3.5, 99.0);
            cpu.vec[16] = pack2(1.0, -4.0);
        });
        assert_eq!(cpu.vec[2], (-14.0f64).to_bits() as u128);

        // fmla d3, d1, v2.d[1]: 0x5FC2_1823
        let (cpu, _, _) = run_insns(&[0x5FC2_1823, ret], code, |cpu, _| {
            cpu.vec[3] = pack2(10.0, 42.0);
            cpu.vec[1] = pack2(2.5, 0.0);
            cpu.vec[2] = pack2(0.0, 6.0);
        });
        assert_eq!(cpu.vec[3], (25.0f64).to_bits() as u128);

        // fmls d3, d1, v2.d[0]: 0x5FC2_5023
        let (cpu, _, _) = run_insns(&[0x5FC2_5023, ret], code, |cpu, _| {
            cpu.vec[3] = pack2(10.0, 42.0);
            cpu.vec[1] = pack2(2.5, 0.0);
            cpu.vec[2] = pack2(3.0, 0.0);
        });
        assert_eq!(cpu.vec[3], (2.5f64).to_bits() as u128);

        // Full 106-instruction Unity Matrix4x4 multiply from libil2cpp.so @ 0x339f344..0x339f4ec
        // (including 0x5F80905C at +0x34). Verify all 106 instructions lift & compute exact A*B.
        const MAT4_MUL_INSNS: [u32; 106] = [
            0xD10143FF, 0x6D013BEF, 0x6D0233ED, 0x6D032BEB, 0x6D0423E9, 0x2D400C22,
            0xAD400400, 0x2D421426, 0x2D41102C, 0xAD414007, 0x2D43502D, 0x2D45682E,
            0x2D47782B, 0x5F80905C, 0x5F81907D, 0x5F8090DF, 0x5F8190A8, 0x5F879195,
            0x5F909091, 0x5F8791B6, 0x5F909292, 0x5FA09049, 0x5FA79198, 0x5FB09093,
            0x5FA791B9, 0x5FB09297, 0x5F87998A, 0x5F90989B, 0x5F8799AF, 0x5FA7998C,
            0x5FA799AD, 0x4F8E90EE, 0x4F8B90E7, 0x5F909A8B, 0x5FB09884, 0x5FB09A94,
            0x4F9A921A, 0x4F9E9210, 0x5FA1907E, 0x1E3D2B9C, 0x5FA090DD, 0x1E282BFF,
            0x5FA190A8, 0x1E3E293E, 0x5F809849, 0x1E282BBD, 0x5F819868, 0xBD000FF1,
            0x1E282928, 0x5F8098C9, 0x5F8198B1, 0x5FA09842, 0x5FA19863, 0x1E312931,
            0x1E232842, 0x2D442423, 0x5FA098C6, 0x5FA198A5, 0x1E2528C5, 0x4F839003,
            0x4F899026, 0x4E26D463, 0x4EA11C26, 0x6E1C6406, 0x6E1C6420, 0x1E352B81,
            0x1E362BF5, 0x1E382BD6, 0xFD401838, 0x1E392BB9, 0x1E2C2842, 0x1E2D28A5,
            0x4E04071D, 0x6E1843BD, 0x0EA00B18, 0x4E04071E, 0x6E1843D8, 0x6E3DDC00,
            0xBD400FFD, 0x1E2F2A31, 0x1E242842, 0x1E3428A4, 0x6E38DCC5, 0x1E2A291C,
            0x4E2ED463, 0x1E2B2A31, 0x4E25D400, 0x6D4423E9, 0x6D432BEB, 0x6D4233ED,
            0x6D413BEF, 0x4E27D400, 0x1E3D2821, 0x1E322AB2, 0x1E332AD3, 0x1E372B35,
            0x1E3B2B96, 0x4E3AD463, 0x4E30D400, 0x2D004D01, 0x2D010916, 0x2D025512,
            0x2D031111, 0xAD010103, 0x910143FF, 0xD65F03C0,
        ];
        // Column-major 4x4 matrices A (at x0) and B (at x1), output C (at x8).
        let mat_a: [f32; 16] = [
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0,
        ];
        let mat_b: [f32; 16] = [
            2.0, -1.0, 0.5, 3.0,
            -2.0, 4.0, 1.5, -0.5,
            0.25, 3.0, -1.0, 2.0,
            1.0, 0.0, -3.0, 4.0,
        ];
        let a_addr = 0x3000u64;
        let b_addr = 0x3100u64;
        let c_addr = 0x3200u64;
        let stack_base = 0x8000u64;
        let (_, mem, out) = run_insns(&MAT4_MUL_INSNS, code, |cpu, mem| {
            mem.map_region(a_addr, 0x1000, Perm::RW).unwrap();
            mem.map_region(stack_base, 0x1000, Perm::RW).unwrap();
            cpu.gpr[31] = stack_base + 0x800;
            cpu.gpr[0] = a_addr;
            cpu.gpr[1] = b_addr;
            cpu.gpr[8] = c_addr;
            for (i, &v) in mat_a.iter().enumerate() {
                mem.write_u32(a_addr + (i as u64) * 4, v.to_bits()).unwrap();
            }
            for (i, &v) in mat_b.iter().enumerate() {
                mem.write_u32(b_addr + (i as u64) * 4, v.to_bits()).unwrap();
            }
        });
        assert!(matches!(out, IrOutcome::Returned(_)), "unexpected outcome: {out:?}");
        for col in 0..4 {
            for row in 0..4 {
                let mut expected = 0.0f32;
                for k in 0..4 {
                    expected += mat_a[k * 4 + row] * mat_b[col * 4 + k];
                }
                let got = f32::from_bits(mem.read_u32(c_addr + ((col * 4 + row) as u64) * 4).unwrap());
                assert!(
                    (got - expected).abs() < 1e-4,
                    "mat4[{col}][{row}] got={got} expected={expected}"
                );
            }
        }
    }
}
